use crate::native_timing::timed;
use std::path::{Path, PathBuf};
use std::ptr;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, OnceLock};

use anyhow::{Context, Result, anyhow};
use skippy_ffi::LlamaLoraAdapter;

use crate::decision::bighead_gguf::load_bighead_backend_from_parts;
use crate::decision::bighead_hidden::LlamaHiddenStateProvider;
use crate::decision::bighead_serve::BigHeadModel;
use crate::decision::bighead_serve::{HiddenStateProvider, RenderedQuestion};
use crate::dflash::{DFlashSplitSession, SharedDFlashCapture, SharedDFlashDraft};
use crate::error::stage_error;
use crate::logging::{clear_last_native_error, with_last_native_error, write_native_log_note};
use crate::media::MediaProjector;
use crate::path_cstring::path_to_cstring;
use crate::runtime_events;
use crate::session::StageSession;
use crate::vocabulary::{ensure_in_vocabulary, vocabulary_size};
mod receipt_attention;
mod receipt_glue;
mod receipts;

pub use receipt_attention::{
    ReceiptAttention, ReceiptAttentionOp, ReceiptAttentionWindow, ReceiptStoredRows,
};
pub use receipt_glue::{
    ReceiptGlueInput, ReceiptGlueRequestRef, ReceiptGlueResult, ReceiptGlueTensor,
    ReceiptGlueValues, StoredRowError, receipt_stored_row_error,
};
pub use receipts::{
    ReceiptAnchorRef, ReceiptFlusher, ReceiptMemoryEvent, ReceiptRecorderSink, ReceiptReplayScope,
    ReceiptReplayStepRef, ReceiptReplayer, ReceiptTensorView, ReceiptUbatchView, RecordedUbatch,
    StageIdle, receipt_runtime_source,
};

use crate::{
    ActivationBoundaryDesc, ChatReasoningFormat, ChatTemplateJsonOptions, ChatTemplateJsonResult,
    ChatTemplateMessage, ChatTemplateOptions, LoadedModelCapability, ModelOpenEventQueue,
    ModelStateKind, RuntimeConfig,
};

#[cfg(all(test, not(feature = "dynamic-native-runtime")))]
mod model_open_tests;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ModelWorkload {
    CausalGeneration,
    Embedding,
    Rerank,
    EncoderDecoder,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PoolingType {
    Unspecified,
    None,
    Mean,
    Cls,
    Last,
    Rank,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct WorkloadInfo {
    pub kind: ModelWorkload,
    pub pooling: PoolingType,
    pub output_dimensions: u32,
    pub classifier_outputs: u32,
    pub has_encoder: bool,
    pub has_decoder: bool,
    pub full_model_only: bool,
}

impl TryFrom<skippy::WorkloadInfo> for WorkloadInfo {
    type Error = anyhow::Error;

    /// Translate the facade's workload descriptor and validate pooling and width bounds.
    fn try_from(info: skippy::WorkloadInfo) -> Result<Self> {
        let kind = match info.kind {
            skippy::WorkloadKind::CausalGeneration => ModelWorkload::CausalGeneration,
            skippy::WorkloadKind::Embedding => ModelWorkload::Embedding,
            skippy::WorkloadKind::Rerank => ModelWorkload::Rerank,
            skippy::WorkloadKind::EncoderDecoder => ModelWorkload::EncoderDecoder,
        };
        let pooling = match info.pooling {
            skippy::NativePooling::Unspecified => PoolingType::Unspecified,
            skippy::NativePooling::None => PoolingType::None,
            skippy::NativePooling::Mean => PoolingType::Mean,
            skippy::NativePooling::Cls => PoolingType::Cls,
            skippy::NativePooling::Last => PoolingType::Last,
            skippy::NativePooling::Rank => PoolingType::Rank,
            skippy::NativePooling::Other(other) => {
                return Err(anyhow!("unsupported native pooling mode {other}"));
            }
        };
        let output_dimensions = u32::try_from(info.output_dimensions)
            .context("native workload output dimensions exceed u32")?;
        let classifier_outputs = u32::try_from(info.classifier_outputs)
            .context("native workload classifier outputs exceed u32")?;
        Ok(Self {
            kind,
            pooling,
            output_dimensions,
            classifier_outputs,
            has_encoder: info.has_encoder,
            has_decoder: info.has_decoder,
            full_model_only: true,
        })
    }
}

fn skippy_runtime() -> Result<&'static skippy::Runtime> {
    static RUNTIME: OnceLock<std::result::Result<skippy::Runtime, String>> = OnceLock::new();
    match RUNTIME.get_or_init(|| skippy::Runtime::new().map_err(|err| err.to_string())) {
        Ok(runtime) => Ok(runtime),
        Err(msg) => Err(anyhow!("failed to initialize skippy runtime: {msg}")),
    }
}

fn next_session_id() -> u64 {
    static NEXT_SESSION_ID: AtomicU64 = AtomicU64::new(1);
    NEXT_SESSION_ID.fetch_add(1, Ordering::Relaxed)
}

fn path_to_utf8_string(path: &Path, label: &str) -> Result<String> {
    let text = path
        .to_str()
        .ok_or_else(|| anyhow!("{label} is not valid UTF-8"))?;
    anyhow::ensure!(
        !text.as_bytes().contains(&0),
        "{label} contains an interior NUL byte"
    );
    Ok(text.to_owned())
}

fn probe_workload_info(staged: &skippy::StagedModel<'static>) -> Result<WorkloadInfo> {
    let session = staged.create_session().map_err(stage_error)?;
    let llama_model = staged.llama_model();
    let llama_ctx = session.llama_context();
    let info =
        unsafe { skippy::borrowed_model_workload_info(llama_model.cast(), llama_ctx.cast()) }
            .map_err(|err| anyhow!("{err}"))?;
    WorkloadInfo::try_from(info)
}

pub struct StageModel {
    inner: Arc<StageModelInner>,
    pub(crate) media: Option<MediaProjector>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SystemOneReadSlot {
    pub canvas_position: u32,
    pub label_token_ids: Vec<i32>,
}

pub(crate) struct StageModelInner {
    // Dropped before `staged` so native pinned checkpoint buffers and KV cells are
    // released while the model's llama_context is still valid.
    resident_prefixes: Option<std::sync::Mutex<skippy::ResidentPrefixCache>>,
    source_gguf: Option<PathBuf>,
    stage_index: i32,
    stage_range: skippy::StageLayerRange,
    kv_unified: bool,
    sample_threads: u32,
    terminal_stage: bool,
    lane_count: u32,
    has_stage_plan: bool,
    full_model_only: bool,
    pub(crate) is_inkling: bool,
    input_boundary: Option<skippy::ActivationBoundarySpec>,
    output_boundary: Option<skippy::ActivationBoundarySpec>,
    workload_info: Option<WorkloadInfo>,
    capability: Option<LoadedModelCapability>,
    /// Optional pointer-head artifact embedded in this model's GGUF.
    bighead: Option<BigHeadModel>,
    /// Optional decision-only LoRA adapter beside this model's GGUF.
    bighead_lora: Option<LlamaLoraAdapter>,
    /// External DFlash draft that borrows this model's context. Freed before
    /// the native model.
    dflash: Option<SharedDFlashDraft>,
    /// Target-layer capture for a split DFlash draft on a later stage.
    dflash_capture: Option<SharedDFlashCapture>,
    receipt_recorder: receipts::InstalledRecorder,
    receipt_scratch: Option<skippy::receipts::ReceiptScratch>,
    receipt_stage_input: Option<skippy::receipts::ReceiptStageInput>,
    staged: Option<skippy::StagedModel<'static>>,
}

/// A read-only model handle for vocabulary operations that do not touch a
/// session or its mutable inference context.
#[derive(Clone)]
pub struct StageModelReader {
    inner: Arc<StageModelInner>,
}

// The native model, vocabulary, and loaded LoRA adapter are immutable after
// loading. Session/context mutation is owned by separate handles; llama.cpp
// reads the shared adapter while each context is exclusively mutated.
unsafe impl Send for StageModelInner {}
unsafe impl Sync for StageModelInner {}

// `StageModelInner` holds a staged native model handle whose internal
// chat-template cache is synchronized by `llama_chat_templates_handle::mutex`;
// per-session inference contexts remain externally serialized by `StageSession`.
unsafe impl Send for StageModel {}

fn classify_model_state(recurrent: bool, hybrid: bool, diffusion: bool) -> ModelStateKind {
    if diffusion {
        ModelStateKind::Diffusion
    } else if hybrid {
        ModelStateKind::Hybrid
    } else if recurrent {
        ModelStateKind::Recurrent
    } else {
        ModelStateKind::Dense
    }
}

fn opened_gguf_parts(model: &StageModel, primary: PathBuf) -> Result<Vec<PathBuf>> {
    let numbered = primary
        .file_name()
        .and_then(|name| name.to_str())
        .and_then(skippy_model_ref::split_gguf_shard_info);
    if numbered.is_none() {
        return Ok(vec![primary]);
    }
    // SAFETY: the StageModel owns the opened native model.
    let Some(llama_model) = model.raw_llama_model() else {
        return Ok(vec![primary]);
    };
    // SAFETY: the checked pointer is valid for the lifetime of model.
    let split_count = unsafe { skippy_ffi::llama_model_meta_val_str(llama_model, "split.count") }
        .and_then(|value| value.parse::<u16>().ok());
    if split_count.is_none_or(|count| count <= 1) {
        return Ok(vec![primary]);
    }

    let mut parts = crate::stage_planning::gguf_shard_paths(&primary)?;
    // Preserve the first filename used by the native loader for adapter discovery.
    parts[0] = primary;
    Ok(parts)
}

fn install_bighead_for_parts(model: &mut StageModel, paths: &[impl AsRef<Path>]) -> Result<()> {
    let primary = paths.first().context("no GGUF model parts")?.as_ref();
    let bighead = load_bighead_backend_from_parts(paths)
        .with_context(|| format!("load BigHead backend for {}", primary.display()))?;
    let adapter_path = primary.with_extension("lora.gguf");
    let lora_required = bighead.as_ref().is_some_and(BigHeadModel::lora_required);
    if lora_required && !adapter_path.is_file() {
        return Err(anyhow!(
            "BigHead artifact requires LoRA adapter {}, but it is missing",
            adapter_path.display()
        ));
    }
    let bighead_lora = if bighead.is_some() && adapter_path.is_file() {
        let adapter_path_c = path_to_cstring(&adapter_path, "BigHead LoRA adapter path")?;
        // SAFETY: `model` owns `staged`, and the adapter is loaded for that
        // exact llama_model before the model is shared with serving sessions.
        let llama_model = model
            .raw_llama_model()
            .context("model has no native llama model for BigHead LoRA adapter")?;
        Some(
            unsafe { LlamaLoraAdapter::load(llama_model, &adapter_path_c) }
                .map_err(|error| anyhow!("load BigHead LoRA adapter: {error}"))?,
        )
    } else {
        None
    };
    let inner = Arc::get_mut(&mut model.inner)
        .ok_or_else(|| anyhow!("cannot attach BigHead while model readers are active"))?;
    inner.bighead = bighead;
    if inner.bighead.is_some() && bighead_lora.is_some() {
        write_native_log_note(format!(
            "BigHead LoRA adapter loaded from {}",
            adapter_path.display()
        ));
    }
    inner.bighead_lora = bighead_lora;
    Ok(())
}

fn capability_from_state_probes(
    recurrent: Option<bool>,
    hybrid: Option<bool>,
    diffusion: Option<bool>,
    cache_bits: u32,
) -> Option<LoadedModelCapability> {
    Some(LoadedModelCapability {
        state_kind: classify_model_state(recurrent?, hybrid?, diffusion?),
        cache_capabilities: crate::MemoryCacheCapabilities::from_native_bits(cache_bits),
    })
}

fn loaded_model_capability(staged: &skippy::StagedModel<'static>) -> Option<LoadedModelCapability> {
    let model: *const skippy_ffi::Opaque = staged.llama_model().cast();
    if model.is_null() {
        return None;
    }
    let ctx = staged.llama_context();
    let cache_bits = if ctx.is_null() {
        0
    } else {
        unsafe { skippy::borrowed_context_memory_cache_capabilities(ctx.cast()) }
            .map_or(0, |caps| caps.raw_bits)
    };
    capability_from_state_probes(
        unsafe { skippy_ffi::llama_model_is_recurrent(model) },
        unsafe { skippy_ffi::llama_model_is_hybrid(model) },
        unsafe { skippy_ffi::llama_model_is_diffusion(model) },
        cache_bits,
    )
}

impl StageModel {
    pub fn new_dummy() -> Self {
        Self {
            inner: Arc::new(StageModelInner {
                resident_prefixes: None,
                source_gguf: None,
                stage_index: 0,
                stage_range: skippy::StageLayerRange { start: 0, end: 1 },
                kv_unified: true,
                sample_threads: 0,
                terminal_stage: true,
                lane_count: 1,
                has_stage_plan: false,
                full_model_only: true,
                is_inkling: false,
                input_boundary: None,
                output_boundary: None,
                workload_info: None,
                capability: None,
                bighead: None,
                bighead_lora: None,
                dflash: None,
                dflash_capture: None,
                receipt_recorder: Default::default(),
                receipt_scratch: None,
                receipt_stage_input: None,
                staged: None,
            }),
            media: None,
        }
    }

    /// Whether this handle wraps a real native model. False for the bypass
    /// dummy used when model loading is disabled; callers that mirror
    /// native-side load decisions must skip the dummy, since there is no
    /// native contract to mirror.
    pub fn has_native_model(&self) -> bool {
        self.inner.staged.is_some()
    }

    /// Cells in the native KV pool, the capacity admission shares among the
    /// lanes. The dummy model has no pool.
    pub fn kv_pool_cells(&self) -> Option<u32> {
        self.inner.staged.as_ref().map(|staged| {
            let ctx = staged.llama_context();
            if ctx.is_null() {
                0
            } else {
                unsafe { skippy::borrowed_context_kv_pool_cells(ctx.cast()) }.unwrap_or(0)
            }
        })
    }

    /// Keeps freed recurrent checkpoint buffers for later saves, up to
    /// `max_bytes`, and allocates all of them now. Returns the bytes
    /// then held for reuse: none for the dummy model or without recurrent memory.
    pub fn reserve_resident_checkpoints(&self, max_bytes: u64) -> Result<u64> {
        if !self.has_native_model() {
            return Ok(0);
        }
        let mut cache = self.inner.lock_resident_prefixes()?;
        timed("ResidentPrefixCache::reserve_checkpoints", || {
            cache.reserve_checkpoints(max_bytes)
        })
        .map_err(anyhow::Error::from)
    }

    /// Whether decision requests can use the model's embedded trained head.
    pub fn has_bighead(&self) -> bool {
        self.inner.bighead.is_some()
    }

    /// Whether this model has an adjacent BigHead LoRA loaded for decision reads.
    ///
    /// This is intended for offline feature extraction and provenance checks;
    /// ordinary generation sessions do not apply the decision adapter.
    pub fn has_bighead_lora_adapter(&self) -> bool {
        self.inner.bighead_lora.is_some()
    }

    pub(crate) fn owns_session(&self, session: &StageSession) -> bool {
        session
            .model
            .as_ref()
            .is_some_and(|owner| Arc::ptr_eq(owner, &self.inner))
    }

    /// Collects the option and answer hidden states with the BigHead decision
    /// adapter applied. This uses the same tokenizer, prefill and LoRA path as
    /// production decision serving, while keeping feature vectors off the HTTP API.
    pub fn collect_bighead_hidden_states(
        &self,
        rendered: &mut [RenderedQuestion],
    ) -> Result<Vec<Vec<Vec<f32>>>> {
        let bighead = self
            .inner
            .bighead
            .as_ref()
            .ok_or_else(|| anyhow!("model has no embedded BigHead artifact"))?;
        let mut session = self.create_session()?;
        let mut provider =
            LlamaHiddenStateProvider::capture(self, &mut session, bighead.hidden_size())?;
        provider
            .hidden_states(rendered)
            .map_err(|error| anyhow!("collect BigHead hidden states: {error}"))
    }

    /// The parts an exact checkpoint of this stage carries, or `None` when
    /// only full state checkpoints it, and for the dummy model.
    pub fn checkpoint_shape(&self) -> Option<crate::CheckpointShape> {
        let ctx = self.inner.staged.as_ref()?.llama_context();
        if ctx.is_null() {
            return None;
        }
        unsafe { skippy::borrowed_context_checkpoint_parts(ctx.cast()) }
            .ok()
            .and_then(crate::CheckpointShape::from_part_mask)
    }

    pub fn output_activation_boundary(&self) -> Option<ActivationBoundaryDesc> {
        self.inner
            .staged
            .as_ref()?
            .output_activation_boundary()
            .ok()
            .flatten()
            .and_then(|desc| ActivationBoundaryDesc::from_skippy_boundary(&desc).ok())
    }

    pub fn input_activation_boundary(&self) -> Option<ActivationBoundaryDesc> {
        self.inner
            .staged
            .as_ref()?
            .input_activation_boundary()
            .ok()
            .flatten()
            .and_then(|desc| ActivationBoundaryDesc::from_skippy_boundary(&desc).ok())
    }

    /// Return the loaded model's cached workload, pooling, and output dimensions.
    pub fn workload_info(&self) -> Result<WorkloadInfo> {
        self.inner
            .workload_info
            .ok_or_else(|| anyhow!("an opened native model is required"))
    }

    /// The model's `<arch>.block_count`, the layer count llama.cpp counts
    /// `n_gpu_layers` against, also on a stage that loads only some of the
    /// layers. `None` when the model does not name one.
    pub fn block_count(&self) -> Option<u32> {
        let model: *const skippy_ffi::Opaque = self.inner.staged.as_ref()?.llama_model().cast();
        if model.is_null() {
            return None;
        }
        let architecture =
            unsafe { skippy_ffi::llama_model_meta_val_str(model, "general.architecture") }?;
        let key = format!("{architecture}.block_count");
        unsafe { skippy_ffi::llama_model_meta_val_str(model, &key) }?
            .parse()
            .ok()
    }

    /// A loaded causal graph can read next-token scores without sampling.
    /// This is independent of whether this worker owns the terminal head.
    pub fn supports_causal_readout(&self) -> bool {
        self.inner.supports_causal_readout()
    }

    fn from_opened_staged(
        staged: skippy::StagedModel<'static>,
        source_gguf: Option<PathBuf>,
        config: &RuntimeConfig,
    ) -> Result<Self> {
        let capability = loaded_model_capability(&staged);
        let full_model_only = !config.has_stage_plan() && config.layer_start == 0;
        let stage_index = i32::try_from(config.stage_index).context("stage_index exceeds i32")?;
        let stage_range = skippy::StageLayerRange {
            start: i32::try_from(config.layer_start).context("layer_start exceeds i32")?,
            end: i32::try_from(config.layer_end).context("layer_end exceeds i32")?,
        };
        let kv_unified = config.kv_unified.unwrap_or(true)
            || capability.as_ref().is_some_and(|cap| {
                matches!(
                    cap.state_kind,
                    ModelStateKind::Recurrent | ModelStateKind::Hybrid
                )
            });
        let receipt_stage_input = compute_receipt_stage_input(&staged, config);
        let workload_info = probe_workload_info(&staged)?;
        let is_inkling = unsafe {
            skippy_ffi::llama_model_meta_val_str(
                staged.llama_model().cast(),
                "general.architecture",
            )
        }
        .as_deref()
            == Some("inkling");
        let receipt_scratch = skippy::receipts::ReceiptScratch::new().ok();
        let ctx = staged.llama_context();
        let resident_prefixes = if ctx.is_null() {
            None
        } else {
            Some(std::sync::Mutex::new(
                unsafe {
                    skippy::ResidentPrefixCache::create(ctx.cast(), config.lane_count.max(1))
                }
                .map_err(|error| anyhow!("{error}"))?,
            ))
        };
        // Own the native model before projector loading can fail; otherwise a
        // rejected projector leaks the model's host and accelerator allocations.
        let mut model = Self {
            inner: Arc::new(StageModelInner {
                resident_prefixes,
                source_gguf,
                stage_index,
                stage_range,
                kv_unified,
                sample_threads: config.sample_threads.map_or(0, std::num::NonZeroU32::get),
                terminal_stage: config.is_terminal_stage(),
                lane_count: config.lane_count.max(1),
                has_stage_plan: config.has_stage_plan(),
                full_model_only,
                is_inkling,
                input_boundary: None,
                output_boundary: None,
                workload_info: Some(workload_info),
                capability,
                bighead: None,
                bighead_lora: None,
                dflash: None,
                dflash_capture: None,
                receipt_recorder: Default::default(),
                receipt_scratch,
                receipt_stage_input,
                staged: Some(staged),
            }),
            media: None,
        };
        model.media = config
            .projector_path
            .as_deref()
            .map(|projector_path| {
                let staged = model
                    .inner
                    .staged
                    .as_ref()
                    .ok_or_else(|| anyhow!("model handle is missing during projector load"))?;
                MediaProjector::open(projector_path, staged, config)
            })
            .transpose()?;
        let input_boundary = model
            .input_activation_boundary()
            .as_ref()
            .map(ActivationBoundaryDesc::to_skippy)
            .transpose()?;
        let output_boundary = model
            .output_activation_boundary()
            .as_ref()
            .map(ActivationBoundaryDesc::to_skippy)
            .transpose()?;
        let inner = Arc::get_mut(&mut model.inner).expect("unique StageModelInner during open");
        inner.input_boundary = input_boundary;
        inner.output_boundary = output_boundary;
        Ok(model)
    }

    pub(crate) fn source_gguf(&self) -> Option<&Path> {
        self.inner.source_gguf.as_deref()
    }

    fn open_path_with_optional_event_queue(
        path: impl AsRef<Path>,
        config: &RuntimeConfig,
        event_queue: Option<&Arc<ModelOpenEventQueue>>,
    ) -> Result<Self> {
        let path = path.as_ref();
        skippy_model_ref::validate_gguf_model_path(path).map_err(anyhow::Error::msg)?;
        let source_gguf = std::path::absolute(path)?;
        let use_events = event_queue.is_some() && runtime_events::model_open_events_supported();
        let begin_label = "llama_model_load_from_file_stage begin";
        let end_label = "llama_model_load_from_file_stage returned";
        write_native_log_note(format!(
            "{begin_label} path={} {}",
            path.display(),
            config.native_log_summary()
        ));
        clear_last_native_error();
        let path_str = path_to_utf8_string(&source_gguf, "model path")?;
        let staged_config = config.to_staged_open_config()?;
        let runtime = skippy_runtime()?;
        let open_result = timed("llama_model_load_from_file_stage", || match event_queue {
            Some(queue) if use_events => runtime_events::collect_native_model_open_events(
                queue,
                |callback, user_data| unsafe {
                    runtime.open_staged_model_with_events(
                        &path_str,
                        &staged_config,
                        callback,
                        user_data,
                    )
                },
            ),
            _ => runtime.open_staged_model(&path_str, &staged_config),
        })
        .map_err(stage_error)
        .map_err(with_last_native_error);
        match &open_result {
            Ok(_) => write_native_log_note(format!("{end_label} ok")),
            Err(cause) => write_native_log_note(format!("{end_label} error={cause:#}")),
        }
        let staged = open_result?;
        let mut model = Self::from_opened_staged(staged, Some(source_gguf.clone()), config)?;
        let parts = opened_gguf_parts(&model, source_gguf)?;
        install_bighead_for_parts(&mut model, &parts)?;
        Ok(model)
    }

    fn open_parts_with_optional_event_queue(
        paths: &[impl AsRef<Path>],
        config: &RuntimeConfig,
        event_queue: Option<&Arc<ModelOpenEventQueue>>,
    ) -> Result<Self> {
        if paths.is_empty() {
            return Err(anyhow!("at least one GGUF part path is required"));
        }
        for path in paths {
            skippy_model_ref::validate_gguf_model_path(path.as_ref())
                .map_err(anyhow::Error::msg)?;
        }
        let absolute_paths = paths
            .iter()
            .map(|path| std::path::absolute(path.as_ref()))
            .collect::<std::io::Result<Vec<_>>>()?;
        let use_events = event_queue.is_some() && runtime_events::model_open_events_supported();
        let begin_label = "llama_model_load_from_parts_stage begin";
        let end_label = "llama_model_load_from_parts_stage returned";
        let path_list = paths
            .iter()
            .map(|path| path.as_ref().display().to_string())
            .collect::<Vec<_>>()
            .join(",");
        write_native_log_note(format!(
            "{begin_label} parts={} {}",
            path_list,
            config.native_log_summary()
        ));
        let part_paths = paths
            .iter()
            .map(|path| path_to_utf8_string(path.as_ref(), "part path"))
            .collect::<Result<Vec<_>>>()?;
        let staged_config = config.to_staged_open_config()?;
        let runtime = skippy_runtime()?;
        clear_last_native_error();
        let open_result = timed("llama_model_load_from_parts_stage", || match event_queue {
            Some(queue) if use_events => runtime_events::collect_native_model_open_events(
                queue,
                |callback, user_data| unsafe {
                    runtime.open_staged_model_from_parts_with_events(
                        &part_paths,
                        &staged_config,
                        callback,
                        user_data,
                    )
                },
            ),
            _ => runtime.open_staged_model_from_parts(&part_paths, &staged_config),
        })
        .map_err(stage_error)
        .map_err(with_last_native_error);
        match &open_result {
            Ok(_) => write_native_log_note(format!("{end_label} ok")),
            Err(cause) => write_native_log_note(format!("{end_label} error={cause:#}")),
        }
        let staged = open_result?;
        let mut model = Self::from_opened_staged(staged, None, config)?;
        install_bighead_for_parts(&mut model, &absolute_paths)?;
        Ok(model)
    }

    pub fn open(path: impl AsRef<Path>, config: &RuntimeConfig) -> Result<Self> {
        Self::open_path_with_optional_event_queue(path, config, None)
    }

    /// Opens with native model-open events delivered into `event_queue`.
    ///
    /// The native callback only validates, copies, and pushes into the
    /// queue; the caller drains it on its own thread. The queue's
    /// [`ModelOpenEventQueue::operation_id`] correlates every record. When
    /// the runtime does not support events the legacy open runs and the
    /// queue stays empty. The returned `Result` is authoritative either way.
    pub fn open_with_events(
        path: impl AsRef<Path>,
        config: &RuntimeConfig,
        event_queue: &Arc<ModelOpenEventQueue>,
    ) -> Result<Self> {
        Self::open_path_with_optional_event_queue(path, config, Some(event_queue))
    }

    pub fn open_from_parts(paths: &[impl AsRef<Path>], config: &RuntimeConfig) -> Result<Self> {
        Self::open_parts_with_optional_event_queue(paths, config, None)
    }

    /// Multi-part variant of [`Self::open_with_events`].
    pub fn open_from_parts_with_events(
        paths: &[impl AsRef<Path>],
        config: &RuntimeConfig,
        event_queue: &Arc<ModelOpenEventQueue>,
    ) -> Result<Self> {
        Self::open_parts_with_optional_event_queue(paths, config, Some(event_queue))
    }

    pub fn attach_mtp_draft_model(
        &mut self,
        path: impl AsRef<Path>,
        config: &RuntimeConfig,
    ) -> Result<()> {
        let inner = Arc::get_mut(&mut self.inner).ok_or_else(|| {
            anyhow!("cannot attach MTP draft model while model readers are active")
        })?;
        let staged = inner
            .staged
            .as_mut()
            .ok_or_else(|| anyhow!("cannot attach MTP draft model to a null model"))?;
        let path = path.as_ref();
        write_native_log_note(format!(
            "attach_mtp_draft_model begin path={} {}",
            path.display(),
            config.native_log_summary()
        ));
        let path_str = path_to_utf8_string(path, "MTP draft model path")?;
        let staged_config = config.to_staged_open_config()?;
        let res = staged
            .attach_mtp_draft_model(&path_str, &staged_config)
            .map_err(stage_error);
        write_native_log_note(format!(
            "attach_mtp_draft_model returned ok={}",
            res.is_ok()
        ));
        res
    }

    pub fn create_session(&self) -> Result<StageSession> {
        let staged_model = self
            .inner
            .staged
            .as_ref()
            .ok_or_else(|| anyhow!("cannot create session on a null model"))?;
        write_native_log_note("staged_session_create begin");
        // SAFETY: `StageSession` holds `Arc<StageModelInner>` whose `staged`
        // field drops after `StageSession::staged`, and `attach_mtp_draft_model`
        // requires exclusive `Arc::get_mut` access.
        let staged_model_ref: &'static skippy::StagedModel<'static> =
            unsafe { &*(ptr::from_ref(staged_model) as *const skippy::StagedModel<'static>) };
        let staged_session = staged_model_ref.create_session().map_err(stage_error)?;
        write_native_log_note("staged_session_create returned ok");
        let model_raw: *const skippy_ffi::Opaque = staged_model.llama_model().cast();
        let state = skippy::SessionState::new().map_err(|error| anyhow!("{error}"))?;
        let scratch = skippy::NativeBatchScratch::new().map_err(crate::error::execution_error)?;
        let verify_host = skippy::VerifyWindowHost::new().map_err(crate::error::state_error)?;
        let mut session = StageSession {
            staged: Some(staged_session),
            session_id: next_session_id(),
            model_raw,
            model: Some(Arc::clone(&self.inner)),
            token_count: 0,
            borrowed_prefix_tokens: None,
            terminal_stage: self.inner.terminal_stage,
            full_model_only: self.inner.full_model_only,
            batched_activation_exports: self.supports_batched_activation_exports(),
            dflash: None,
            dflash_split: None,
            signal_history: Vec::new(),
            token_history: Vec::new(),
            state,
            sampler: None,
            sampler_metadata_json: None,
            sampler_policy: None,
            chat_sampler_configured: false,
            scratch: Some(scratch),
            mtp_embd_scratch: Vec::new(),
            verify_host,
        };
        self.link_session_dflash(&mut session)?;
        Ok(session)
    }

    pub fn create_session_from_resident_prefix(
        &self,
        cache_seq_id: i32,
        token_ids: &[i32],
    ) -> Result<StageSession> {
        let mut session = self.create_session()?;
        session.restore_prefix(cache_seq_id, token_ids)?;
        let prefix_len =
            i32::try_from(token_ids.len()).context("resident prefix token count exceeds i32")?;
        let mut state = skippy::SessionState::from_borrowed_prefix(prefix_len)
            .map_err(|error| anyhow!("{error}"))?;
        state
            .restore_token_history(token_ids)
            .map_err(|error| anyhow!("{error}"))?;
        session.borrowed_prefix_tokens = Some(token_ids.len());
        session.state = state;
        Ok(session)
    }

    fn link_session_dflash(&self, session: &mut StageSession) -> Result<()> {
        if let Some(capture) = &self.inner.dflash_capture {
            session.dflash_split = Some(Box::new(DFlashSplitSession::capturing(capture)));
        }
        match &self.inner.dflash {
            Some(draft) => session.link_dflash(draft),
            None => Ok(()),
        }
    }

    pub(crate) fn dflash_capture(&self) -> Option<&SharedDFlashCapture> {
        self.inner.dflash_capture.as_ref()
    }

    pub(crate) fn install_dflash_capture(&mut self, capture: SharedDFlashCapture) -> Result<()> {
        let inner = Arc::get_mut(&mut self.inner).ok_or_else(|| {
            anyhow!("cannot attach DFlash capture while model readers are active")
        })?;
        inner.dflash_capture = Some(capture);
        Ok(())
    }

    pub(crate) fn raw_llama_model(&self) -> Option<*const skippy_ffi::Opaque> {
        let model = self.inner.staged.as_ref()?.llama_model();
        (!model.is_null()).then_some(model.cast())
    }

    pub(crate) fn bighead_backend(&self) -> Option<&BigHeadModel> {
        self.inner.bighead.as_ref()
    }

    pub(crate) fn apply_bighead_lora(&self, session: &StageSession) -> Result<()> {
        let Some(adapter) = &self.inner.bighead_lora else {
            return Ok(());
        };
        let context = session.llama_context_ptr()?;
        if context.is_null() {
            return Err(anyhow!(
                "session did not expose a llama context for BigHead LoRA adapter"
            ));
        }
        // SAFETY: `session` is created from this model and exclusively borrowed
        // while the BigHead hidden-state provider captures its context.
        unsafe { adapter.apply(context, 1.0) }
            .map_err(|error| anyhow!("apply BigHead LoRA adapter: {error}"))
    }

    /// Takes the BigHead adapter back off the session's context. Sessions share
    /// the model's llama context, so an adapter left set there would also apply
    /// to chat decodes served afterwards by the same process.
    pub(crate) fn clear_bighead_lora(&self, session: &StageSession) -> Result<()> {
        let Some(adapter) = &self.inner.bighead_lora else {
            return Ok(());
        };
        let context = session.llama_context_ptr()?;
        if context.is_null() {
            return Err(anyhow!(
                "BigHead session lost its llama context before the adapter was cleared"
            ));
        }
        // SAFETY: `session` is created from this model and exclusively borrowed
        // by the BigHead hidden-state provider until it has dropped.
        unsafe { adapter.clear(context) }
            .map_err(|error| anyhow!("clear BigHead LoRA adapter: {error}"))
    }
    pub(crate) fn dflash_draft(&self) -> Option<&SharedDFlashDraft> {
        self.inner.dflash.as_ref()
    }

    pub(crate) fn install_dflash_draft(&mut self, draft: SharedDFlashDraft) -> Result<()> {
        let inner = Arc::get_mut(&mut self.inner).ok_or_else(|| {
            anyhow!("cannot attach a DFlash draft while model readers are active")
        })?;
        if inner.dflash.is_some() {
            return Err(anyhow!("a DFlash draft is already attached"));
        }
        inner.dflash = Some(draft);
        Ok(())
    }

    pub fn tokenize(&self, text: &str, add_special: bool) -> Result<Vec<i32>> {
        tokenize(self.inner.staged.as_ref(), text, add_special)
    }

    /// Scores caller-declared labels at fixed positions in a DiffusionGemma
    /// answer canvas using one zero-self-conditioning diffusion read.
    pub fn system_one_read(
        &self,
        prompt_tokens: &[i32],
        canvas_tokens: &[i32],
        slots: &[SystemOneReadSlot],
    ) -> Result<Vec<Vec<f32>>> {
        let staged = self
            .inner
            .staged
            .as_ref()
            .ok_or_else(|| anyhow!("model handle does not resolve"))?;
        if self.inner.has_stage_plan {
            return Err(anyhow!("system-one reads require a complete unsplit model"));
        }
        if self.inner.lane_count != 1 {
            return Err(anyhow!(
                "system-one reads currently require exactly one runtime execution lane"
            ));
        }

        let label_count = slots
            .iter()
            .try_fold(0usize, |count, slot| {
                count.checked_add(slot.label_token_ids.len())
            })
            .context("System One label-token count overflow")?;
        let mut labels = Vec::with_capacity(label_count);
        let mut raw_slots = Vec::with_capacity(slots.len());
        for slot in slots {
            let label_token_offset = labels.len();
            labels.extend_from_slice(&slot.label_token_ids);
            raw_slots.push(skippy::SystemOneSlot {
                canvas_position: slot.canvas_position,
                label_token_offset,
                label_token_count: slot.label_token_ids.len(),
            });
        }

        let session = self.create_session()?;
        let seq_id = session.native_sequence_id()?;
        let llama_model = staged.llama_model().cast_mut();
        let ctx = session.llama_context_ptr()?;
        let probabilities = unsafe {
            skippy::system_one_read(
                llama_model.cast(),
                ctx.cast(),
                seq_id,
                prompt_tokens,
                canvas_tokens,
                &labels,
                &raw_slots,
            )
        }
        .map_err(|err| anyhow!("{err}"))?;
        if probabilities.len() != labels.len() {
            return Err(anyhow!(
                "native System One read returned {} probabilities for {} labels",
                probabilities.len(),
                labels.len()
            ));
        }

        let mut offset = 0usize;
        Ok(slots
            .iter()
            .map(|slot| {
                let end = offset + slot.label_token_ids.len();
                let distribution = probabilities[offset..end].to_vec();
                offset = end;
                distribution
            })
            .collect())
    }

    /// Returns the fixed answer-canvas length encoded by a DiffusionGemma model.
    pub fn system_one_canvas_length(&self) -> Result<usize> {
        let staged = self
            .inner
            .staged
            .as_ref()
            .ok_or_else(|| anyhow!("model handle does not resolve"))?;
        let llama_model = staged.llama_model();
        let canvas_token_count = unsafe { skippy::system_one_canvas_length(llama_model.cast()) }
            .map_err(|err| anyhow!("{err}"))?;
        if canvas_token_count == 0 {
            return Err(anyhow!(
                "native System One canvas length must be greater than zero"
            ));
        }
        Ok(canvas_token_count)
    }

    /// Tokenize without allocating a token buffer larger than `max_tokens`.
    ///
    /// The common case uses one native call with an optimistic buffer. If the
    /// tokenizer needs more space, the ABI reports the exact required count;
    /// counts above the bound return `Ok(None)` before the retry allocation.
    pub fn tokenize_bounded(
        &self,
        text: &str,
        add_special: bool,
        max_tokens: usize,
    ) -> Result<Option<Vec<i32>>> {
        tokenize_bounded(self.inner.staged.as_ref(), text, add_special, max_tokens)
    }

    pub fn detokenize(&self, tokens: &[i32]) -> Result<String> {
        Ok(String::from_utf8_lossy(&self.detokenize_bytes(tokens)?).into_owned())
    }

    pub fn detokenize_bytes(&self, tokens: &[i32]) -> Result<Vec<u8>> {
        detokenize_bytes(self.inner.staged.as_ref(), tokens)
    }

    pub fn token_is_eog(&self, token: i32) -> Result<bool> {
        token_is_eog(self.inner.staged.as_ref(), token)
    }

    pub fn reader(&self) -> StageModelReader {
        StageModelReader {
            inner: Arc::clone(&self.inner),
        }
    }

    pub fn capability(&self) -> Option<&LoadedModelCapability> {
        self.inner.capability.as_ref()
    }

    /// Whether a multi-request iteration may read activation exports out of a
    /// single native batch.
    ///
    /// The batched path slices exports by request offset out of the last
    /// native microbatch, so it is only sound while the whole iteration is one
    /// microbatch. This branch rejects `kv_unified = false` in
    /// `RuntimeConfig::validate`, and native model loading always enables the
    /// shared KV pool. Non-unified KV is permitted only when a multi-lane
    /// activation-exporting stage is rejected at model open; a single lane
    /// cannot batch requests. Recurrent and hybrid memory, including the
    /// qwen4exp indexer, splits an all-output batch by sequence (`split_seq`),
    /// so those models run one request at a time instead.
    /// Snapshot export support is a separate contract and is not consulted.
    fn supports_batched_activation_exports(&self) -> bool {
        self.capability()
            .is_some_and(|capability| capability.state_kind == ModelStateKind::Dense)
    }

    pub fn apply_chat_template(
        &self,
        messages: &[ChatTemplateMessage],
        add_assistant: bool,
    ) -> Result<String> {
        self.apply_chat_template_with_options(
            messages,
            ChatTemplateOptions {
                add_assistant,
                enable_thinking: None,
                reasoning_format: None,
                ..ChatTemplateOptions::default()
            },
        )
    }

    pub fn apply_chat_template_with_options(
        &self,
        messages: &[ChatTemplateMessage],
        options: ChatTemplateOptions,
    ) -> Result<String> {
        let messages_json = serde_json::to_string(
            &messages
                .iter()
                .map(|message| {
                    serde_json::json!({
                        "role": message.role,
                        "content": message.content,
                    })
                })
                .collect::<Vec<_>>(),
        )?;
        let rendered = self.apply_chat_template_json(
            &messages_json,
            ChatTemplateJsonOptions {
                add_assistant: options.add_assistant,
                enable_thinking: options.enable_thinking,
                reasoning_format: options.reasoning_format,
                chat_template_kwargs: options.chat_template_kwargs,
                chat_template: options.chat_template,
                use_jinja: options.use_jinja,
                grammar: options.grammar,
                json_schema: options.json_schema,
                skip_chat_parsing: options.skip_chat_parsing,
                ..ChatTemplateJsonOptions::default()
            },
        )?;
        Ok(rendered.prompt)
    }

    pub fn apply_chat_template_json(
        &self,
        messages_json: &str,
        options: ChatTemplateJsonOptions,
    ) -> Result<ChatTemplateJsonResult> {
        apply_chat_template_json(self.inner.staged.as_ref(), messages_json, options)
    }

    pub fn parse_chat_response_json(
        &self,
        generated_text: &str,
        metadata_json: &str,
        is_partial: bool,
    ) -> Result<String> {
        parse_chat_response_json_native(generated_text, metadata_json, is_partial)
    }
}

fn parse_chat_response_json_native(
    generated_text: &str,
    metadata_json: &str,
    is_partial: bool,
) -> Result<String> {
    skippy::StagedModel::parse_chat_response_json(generated_text, metadata_json, is_partial)
        .map_err(stage_error)
}

#[cfg(test)]
const OPTIMISTIC_OUTPUT_HEADROOM: usize = 4 * 1024;

#[cfg(test)]
fn optimistic_chat_prompt_capacity(
    messages_bytes: usize,
    tools_bytes: usize,
    kwargs_bytes: usize,
) -> usize {
    messages_bytes
        .saturating_add(tools_bytes)
        .saturating_add(kwargs_bytes)
        .saturating_add(OPTIMISTIC_OUTPUT_HEADROOM)
}

#[cfg(test)]
fn optimistic_chat_metadata_capacity(tools_bytes: usize, kwargs_bytes: usize) -> usize {
    tools_bytes
        .saturating_mul(2)
        .saturating_add(kwargs_bytes)
        .saturating_add(OPTIMISTIC_OUTPUT_HEADROOM)
}

#[cfg(test)]
fn optimistic_chat_parse_capacity(generated_bytes: usize, metadata_bytes: usize) -> usize {
    generated_bytes
        .saturating_add(metadata_bytes)
        .saturating_add(OPTIMISTIC_OUTPUT_HEADROOM)
}

impl StageModelInner {
    fn supports_causal_readout(&self) -> bool {
        let Some(staged) = self.staged.as_ref() else {
            return false;
        };
        let model = staged.llama_model();
        unsafe { skippy::model_supports_causal_readout(model.cast()) }
    }

    pub(crate) fn stage_index(&self) -> i32 {
        self.stage_index
    }

    pub(crate) fn stage_range(&self) -> skippy::StageLayerRange {
        self.stage_range
    }

    pub(crate) fn kv_unified(&self) -> bool {
        self.kv_unified
    }

    pub(crate) fn lane_count(&self) -> u32 {
        self.lane_count
    }

    pub(crate) fn sample_threads(&self) -> skippy::SampleThreadCap {
        skippy::SampleThreadCap::from_raw(self.sample_threads)
    }

    pub(crate) fn input_boundary(&self) -> Option<&skippy::ActivationBoundarySpec> {
        self.input_boundary.as_ref()
    }

    pub(crate) fn output_boundary(&self) -> Option<&skippy::ActivationBoundarySpec> {
        self.output_boundary.as_ref()
    }

    pub(crate) fn stage_execution_role(&self) -> skippy::StageExecutionRole {
        skippy::StageExecutionRole {
            stage_range: self.stage_range,
            is_filtered_stage: !self.full_model_only,
            is_terminal_stage: self.terminal_stage,
            emits_activation_frame: self.output_boundary.is_some(),
        }
    }

    pub(crate) fn token_is_eog(&self, token: i32) -> Result<bool> {
        token_is_eog(self.staged.as_ref(), token)
    }
}

impl StageModelReader {
    /// Whether the immutable loaded model supports causal selected-token scores.
    pub fn supports_causal_readout(&self) -> bool {
        self.inner.supports_causal_readout()
    }

    /// Number of tokens in the model vocabulary; valid ids are `0..size`.
    ///
    /// Callers that accept caller-supplied token ids use this to refuse ids the
    /// native token lookup cannot index instead of passing them to a decode.
    pub fn vocabulary_size(&self) -> Result<usize> {
        let staged = self
            .inner
            .staged
            .as_ref()
            .ok_or_else(|| anyhow!("model is not loaded"))?;
        vocabulary_size(staged)
    }

    /// Whether this model may return shortened embeddings.
    ///
    /// A shorter vector is only meaningful for a model trained with Matryoshka
    /// Representation Learning. That fact is not part of llama.cpp's model
    /// schema, so a model declares it in GGUF metadata as
    /// `skippy.embedding.mrl = true`, or an operator enables it for the process
    /// with `SKIPPY_EMBEDDING_MRL=1`.
    pub fn embedding_supports_mrl(&self) -> bool {
        static ENV_OVERRIDE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *ENV_OVERRIDE.get_or_init(|| {
            matches!(
                std::env::var("SKIPPY_EMBEDDING_MRL").as_deref(),
                Ok("1" | "true" | "TRUE" | "yes" | "YES")
            )
        }) || gguf_flag(self.inner.staged.as_ref(), "skippy.embedding.mrl").unwrap_or(false)
    }

    pub fn tokenize(&self, text: &str, add_special: bool) -> Result<Vec<i32>> {
        tokenize(self.inner.staged.as_ref(), text, add_special)
    }

    /// Tokenize without allocating a token buffer larger than `max_tokens`;
    /// see [`StageModel::tokenize_bounded`].
    pub fn tokenize_bounded(
        &self,
        text: &str,
        add_special: bool,
        max_tokens: usize,
    ) -> Result<Option<Vec<i32>>> {
        tokenize_bounded(self.inner.staged.as_ref(), text, add_special, max_tokens)
    }

    pub fn apply_chat_template_json(
        &self,
        messages_json: &str,
        options: ChatTemplateJsonOptions,
    ) -> Result<ChatTemplateJsonResult> {
        apply_chat_template_json(self.inner.staged.as_ref(), messages_json, options)
    }

    pub fn parse_chat_response_json(
        &self,
        generated_text: &str,
        metadata_json: &str,
        is_partial: bool,
    ) -> Result<String> {
        parse_chat_response_json_native(generated_text, metadata_json, is_partial)
    }

    pub fn detokenize_bytes(&self, tokens: &[i32]) -> Result<Vec<u8>> {
        detokenize_bytes(self.inner.staged.as_ref(), tokens)
    }

    pub fn token_is_eog(&self, token: i32) -> Result<bool> {
        token_is_eog(self.inner.staged.as_ref(), token)
    }
}

/// Read a boolean-valued GGUF metadata key. `None` when the model or the key
/// is absent, or the value is not a recognized boolean.
fn gguf_flag(staged: Option<&skippy::StagedModel<'static>>, key: &str) -> Option<bool> {
    let model = staged?.llama_model();
    if model.is_null() {
        return None;
    }
    let model: *const skippy_ffi::Opaque = model.cast();
    // SAFETY: `model` is the live llama model owned by `staged`.
    unsafe { skippy_ffi::llama_model_meta_val_str(model, key) }.and_then(|value| {
        match value.trim().to_ascii_lowercase().as_str() {
            "1" | "true" | "yes" => Some(true),
            "0" | "false" | "no" => Some(false),
            _ => None,
        }
    })
}

fn detokenize_bytes(
    staged: Option<&skippy::StagedModel<'static>>,
    tokens: &[i32],
) -> Result<Vec<u8>> {
    let staged = staged.ok_or_else(|| anyhow!("model is not loaded"))?;
    ensure_in_vocabulary(tokens, vocabulary_size(staged)?)?;
    let model = staged.llama_model();
    if model.is_null() {
        anyhow::bail!("model has no native llama model");
    }
    unsafe { skippy::vocab_detokenize_bytes(model.cast(), tokens) }.map_err(anyhow::Error::from)
}

fn token_is_eog(staged: Option<&skippy::StagedModel<'static>>, token: i32) -> Result<bool> {
    let staged = staged.ok_or_else(|| anyhow!("model is not loaded"))?;
    let model = staged.llama_model();
    if model.is_null() {
        anyhow::bail!("model has no native llama model");
    }
    unsafe { skippy::vocab_token_is_eog(model.cast(), token) }.map_err(anyhow::Error::from)
}

fn tokenize(
    staged: Option<&skippy::StagedModel<'static>>,
    text: &str,
    add_special: bool,
) -> Result<Vec<i32>> {
    tokenize_bounded(staged, text, add_special, usize::MAX)?
        .ok_or_else(|| anyhow!("tokenizer output exceeds the requested limit"))
}

fn tokenize_bounded(
    staged: Option<&skippy::StagedModel<'static>>,
    text: &str,
    add_special: bool,
    max_tokens: usize,
) -> Result<Option<Vec<i32>>> {
    if text.as_bytes().contains(&0) {
        anyhow::bail!("text contains an interior NUL byte");
    }
    let staged = staged.ok_or_else(|| anyhow!("model is not loaded"))?;
    let model = staged.llama_model();
    if model.is_null() {
        anyhow::bail!("model has no native llama model");
    }
    timed("skippy::vocab_tokenize_bounded", || {
        unsafe { skippy::vocab_tokenize_bounded(model.cast(), text, add_special, max_tokens) }
            .map_err(anyhow::Error::from)
    })
}

fn apply_chat_template_json(
    staged: Option<&skippy::StagedModel<'static>>,
    messages_json: &str,
    options: ChatTemplateJsonOptions,
) -> Result<ChatTemplateJsonResult> {
    let staged = staged.ok_or_else(|| anyhow!("model is not loaded"))?;
    let reasoning_format_name = options
        .reasoning_format
        .map(ChatReasoningFormat::parser_name);
    let request = skippy::ChatTemplateJsonRequest {
        messages_json,
        tools_json: options.tools_json.as_deref(),
        tool_choice_json: options.tool_choice_json.as_deref(),
        add_assistant: options.add_assistant,
        enable_thinking: options.enable_thinking,
        parallel_tool_calls: options.parallel_tool_calls,
        reasoning_format_name,
        chat_template_kwargs_json: options.chat_template_kwargs.as_deref(),
        chat_template: options.chat_template.as_deref(),
        use_jinja: options.use_jinja,
        grammar: options.grammar.as_deref(),
        json_schema: options.json_schema.as_deref(),
        skip_chat_parsing: options.skip_chat_parsing,
    };
    let output = staged
        .apply_chat_template_json(&request)
        .map_err(stage_error)?;
    Ok(ChatTemplateJsonResult {
        prompt: output.prompt,
        metadata_json: output.metadata_json,
    })
}

impl StageModelInner {
    pub(crate) fn lock_resident_prefixes(
        &self,
    ) -> Result<std::sync::MutexGuard<'_, skippy::ResidentPrefixCache>> {
        let mutex = self
            .resident_prefixes
            .as_ref()
            .ok_or_else(|| anyhow!("active model resident prefix cache is unavailable"))?;
        Ok(mutex
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner))
    }
}

impl Drop for StageModelInner {
    fn drop(&mut self) {
        // The draft context borrows tensors from this model's context.
        self.dflash.take();
        self.dflash_capture.take();
        // llama.cpp adapters are associated with their base model and must be
        // freed while it is still live.
        drop(self.bighead_lora.take());
        // Release pinned host checkpoint buffers while llama_context is alive.
        self.resident_prefixes.take();
        // Uninstall any active receipt recorder (waiting on ReleaseGate if held)
        // and drop the replay scratch (whose context borrows the llama_model)
        // before freeing the native model.
        self.receipt_recorder.uninstall(self.staged.as_ref());
        self.receipt_scratch.take();
        self.staged.take();
    }
}

fn compute_receipt_stage_input(
    staged: &skippy::StagedModel<'static>,
    config: &RuntimeConfig,
) -> Option<skippy::receipts::ReceiptStageInput> {
    if config.activation_import_identities.len() != 1 {
        return None;
    }
    let boundary = staged.input_activation_boundary().ok().flatten()?;
    if boundary.parts.len() != 1 {
        return None;
    }
    let part = &boundary.parts[0];
    if part.block_spec.ggml_type_id >= skippy_ffi::GgmlType::Count as u32
        || part.rank != 2
        || part.token_axis != 1
        || part.dimensions[0] <= 0
    {
        return None;
    }
    let ggml_type = i32::try_from(part.block_spec.ggml_type_id).ok()?;
    Some(skippy::receipts::ReceiptStageInput {
        abi_version: skippy::receipts::RECEIPT_STRUCT_ABI_VERSION,
        struct_size: std::mem::size_of::<skippy::receipts::ReceiptStageInput>() as u32,
        ggml_type,
        width: part.dimensions[0],
    })
}

impl Drop for StageModel {
    fn drop(&mut self) {
        self.media.take();
    }
}

#[cfg(test)]
mod output_capacity_tests {
    use super::{
        ModelStateKind, ModelWorkload, OPTIMISTIC_OUTPUT_HEADROOM, PoolingType, WorkloadInfo,
        capability_from_state_probes, classify_model_state, optimistic_chat_metadata_capacity,
        optimistic_chat_parse_capacity, optimistic_chat_prompt_capacity,
    };

    #[test]
    /// Cover all supported facade workload and pooling discriminants.
    fn workload_descriptor_converts_all_native_classes_and_pooling_modes() {
        let cases = [
            (
                skippy::WorkloadKind::CausalGeneration,
                ModelWorkload::CausalGeneration,
            ),
            (skippy::WorkloadKind::Embedding, ModelWorkload::Embedding),
            (skippy::WorkloadKind::Rerank, ModelWorkload::Rerank),
            (
                skippy::WorkloadKind::EncoderDecoder,
                ModelWorkload::EncoderDecoder,
            ),
        ];
        for (raw_kind, expected_kind) in cases {
            let converted = WorkloadInfo::try_from(skippy::WorkloadInfo {
                kind: raw_kind,
                pooling: skippy::NativePooling::Mean,
                embedding_pooling: Some(skippy::Pooling::Mean),
                output_dimensions: 768,
                classifier_outputs: 2,
                has_encoder: true,
                has_decoder: false,
            })
            .expect("valid workload descriptor");

            assert_eq!(converted.kind, expected_kind);
            assert_eq!(converted.pooling, PoolingType::Mean);
            assert_eq!(converted.output_dimensions, 768);
            assert_eq!(converted.classifier_outputs, 2);
            assert!(converted.has_encoder);
            assert!(!converted.has_decoder);
            assert!(converted.full_model_only);
        }
    }

    #[test]
    /// Reject unknown pooling modes or output counts that overflow u32.
    fn workload_descriptor_rejects_unsupported_pooling_or_width_overflow() {
        let unsupported_pooling = skippy::WorkloadInfo {
            kind: skippy::WorkloadKind::Embedding,
            pooling: skippy::NativePooling::Other(42),
            embedding_pooling: None,
            output_dimensions: 768,
            classifier_outputs: 0,
            has_encoder: false,
            has_decoder: false,
        };
        assert!(WorkloadInfo::try_from(unsupported_pooling).is_err());

        if usize::BITS > 32 {
            let overflow_dimensions = skippy::WorkloadInfo {
                kind: skippy::WorkloadKind::Embedding,
                pooling: skippy::NativePooling::Mean,
                embedding_pooling: Some(skippy::Pooling::Mean),
                output_dimensions: usize::MAX,
                classifier_outputs: 0,
                has_encoder: false,
                has_decoder: false,
            };
            assert!(WorkloadInfo::try_from(overflow_dimensions).is_err());
        }
    }

    #[test]
    fn loaded_model_flags_classify_state_without_family_names() {
        assert_eq!(
            classify_model_state(false, false, false),
            ModelStateKind::Dense
        );
        assert_eq!(
            classify_model_state(true, false, false),
            ModelStateKind::Recurrent
        );
        assert_eq!(
            classify_model_state(true, true, false),
            ModelStateKind::Hybrid
        );
        assert_eq!(
            classify_model_state(true, true, true),
            ModelStateKind::Diffusion
        );
    }

    #[test]
    fn missing_native_state_probe_fails_capability_closed() {
        assert!(capability_from_state_probes(None, Some(false), Some(false), 0).is_none());
        assert!(capability_from_state_probes(Some(false), None, Some(false), 0).is_none());
        assert!(capability_from_state_probes(Some(false), Some(false), None, 0).is_none());
    }

    #[test]
    fn cache_capabilities_follow_loaded_memory_not_architecture() {
        for (bits, resident, kv_recurrent, full_state) in [
            (0, false, false, false),
            (1, true, false, false),
            (2, false, true, false),
            (3, true, true, false),
            (4, false, false, true),
            (6, false, true, true),
            (7, true, true, true),
            (128, false, false, false),
        ] {
            let capability =
                capability_from_state_probes(Some(false), Some(true), Some(false), bits)
                    .expect("native probes available");
            assert_eq!(capability.state_kind, ModelStateKind::Hybrid);
            assert_eq!(capability.cache_capabilities.resident, resident);
            assert_eq!(capability.cache_capabilities.kv_recurrent, kv_recurrent);
            assert_eq!(capability.cache_capabilities.full_state, full_state);
        }
    }

    #[test]
    fn chat_capacities_include_inputs_and_retry_headroom() {
        assert_eq!(
            optimistic_chat_prompt_capacity(100, 20, 5),
            125 + OPTIMISTIC_OUTPUT_HEADROOM
        );
        assert_eq!(
            optimistic_chat_metadata_capacity(20, 5),
            45 + OPTIMISTIC_OUTPUT_HEADROOM
        );
        assert_eq!(
            optimistic_chat_parse_capacity(100, 25),
            125 + OPTIMISTIC_OUTPUT_HEADROOM
        );
    }
}
