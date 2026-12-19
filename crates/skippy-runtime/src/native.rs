use crate::native_timing::native_call;
use std::ffi::CString;
use std::num::NonZeroU32;
use std::path::{Path, PathBuf};
use std::ptr;
use std::sync::Arc;

use anyhow::{Context, Result, anyhow};
use skippy_ffi::{LlamaLoraAdapter, Model as RawModel};

use crate::decision::bighead_gguf::load_bighead_backend_from_parts;
use crate::decision::bighead_hidden::LlamaHiddenStateProvider;
use crate::decision::bighead_serve::BigHeadModel;
use crate::decision::bighead_serve::{HiddenStateProvider, RenderedQuestion};
use crate::dflash::{DFlashSplitSession, SharedDFlashCapture, SharedDFlashDraft};
use crate::error::{ensure_ok, free_error};
use crate::logging::{clear_last_native_error, with_last_native_error, write_native_log_note};
use crate::media::MediaProjector;
use crate::path_cstring::path_to_cstring;
use crate::runtime_events;
use crate::session::StageSession;
use crate::vocabulary::{ensure_in_vocabulary, vocabulary_size};

/// Routed-expert geometry of a loaded MoE model.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MoeExpertLayout {
    pub expert_count: NonZeroU32,
    pub active_experts: NonZeroU32,
}

impl MoeExpertLayout {
    /// Characteristic row count `tau = ceil(expert_count / active_experts)` for
    /// concave expert-activation saturation `1 - exp(-rows / tau)`.
    pub const fn saturation_rows(self) -> u32 {
        self.expert_count.get().div_ceil(self.active_experts.get())
    }
}
mod receipt_attention;
mod receipt_glue;
mod receipts;
mod system_one;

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
    ModelStateKind, RuntimeConfig, Status,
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

impl TryFrom<skippy_ffi::WorkloadInfoV1> for WorkloadInfo {
    type Error = anyhow::Error;

    /// Validate the native descriptor layout and translate supported workload and pooling values.
    fn try_from(raw: skippy_ffi::WorkloadInfoV1) -> Result<Self> {
        if raw.abi_version != skippy_ffi::WORKLOAD_INFO_V1_ABI_VERSION
            || raw.struct_size != std::mem::size_of::<skippy_ffi::WorkloadInfoV1>() as u32
        {
            return Err(anyhow!(
                "native workload descriptor uses an incompatible ABI"
            ));
        }
        let kind = match raw.kind {
            skippy_ffi::WorkloadKind::CausalGeneration => ModelWorkload::CausalGeneration,
            skippy_ffi::WorkloadKind::Embedding => ModelWorkload::Embedding,
            skippy_ffi::WorkloadKind::Rerank => ModelWorkload::Rerank,
            skippy_ffi::WorkloadKind::EncoderDecoder => ModelWorkload::EncoderDecoder,
        };
        let pooling = match raw.pooling {
            skippy_ffi::WorkloadPooling::Unspecified => PoolingType::Unspecified,
            skippy_ffi::WorkloadPooling::None => PoolingType::None,
            skippy_ffi::WorkloadPooling::Mean => PoolingType::Mean,
            skippy_ffi::WorkloadPooling::Cls => PoolingType::Cls,
            skippy_ffi::WorkloadPooling::Last => PoolingType::Last,
            skippy_ffi::WorkloadPooling::Rank => PoolingType::Rank,
        };
        Ok(Self {
            kind,
            pooling,
            output_dimensions: raw.output_dimensions,
            classifier_outputs: raw.classifier_outputs,
            has_encoder: raw.has_encoder,
            has_decoder: raw.has_decoder,
            full_model_only: raw.full_model_only,
        })
    }
}

pub struct StageModel {
    pub(crate) inner: Arc<StageModelInner>,
    pub(crate) media: Option<MediaProjector>,
}

/// Observed occupancy and capacity of the same native shared attention pool.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct SharedKvUsage {
    pub used_cells: u64,
    pub total_cells: u64,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SystemOneReadSlot {
    pub canvas_position: u32,
    pub label_token_ids: Vec<i32>,
}

pub(crate) struct StageModelInner {
    raw: *mut RawModel,
    source_gguf: Option<PathBuf>,
    terminal_stage: bool,
    complete_terminal_stage: bool,
    capability: Option<LoadedModelCapability>,
    /// Optional pointer-head artifact embedded in this model's GGUF.
    bighead: Option<BigHeadModel>,
    /// Optional decision-only LoRA adapter beside this model's GGUF.
    bighead_lora: Option<LlamaLoraAdapter>,
    /// External DFlash draft that borrows this model's context. Freed before
    /// the native model.
    dflash: Option<crate::dflash::DFlashAttachment>,
    /// Target-layer capture for a split DFlash draft on a later stage.
    dflash_capture: Option<SharedDFlashCapture>,
    /// Native target output-head projector borrowing `raw`'s model weights.
    /// Initialised lazily under `output_head_projector_init`, read lock-free
    /// on the hot path, and cleared strictly before `skippy_model_free`.
    pub(crate) output_head_projector:
        std::sync::OnceLock<Option<crate::dflash::output_head::NativeOutputHeadProjector>>,
    pub(crate) output_head_projector_init: std::sync::Mutex<()>,
    receipt_recorder: receipts::InstalledRecorder,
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

// The experimental C ABI owns synchronization internally for model/session use.
// Rust stage-server access is additionally serialized behind a Mutex.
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
    let llama_model: *const skippy_ffi::Opaque =
        unsafe { skippy_ffi::skippy_model_llama_model(model.raw_model()) }.cast();
    if llama_model.is_null() {
        return Ok(vec![primary]);
    }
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
        // SAFETY: the raw model belongs to `model`, and the adapter is loaded
        // for that exact model before it is shared with serving sessions.
        let llama_model = unsafe { skippy_ffi::skippy_model_llama_model(model.raw_model()).cast() };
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

fn loaded_model_capability(raw: *mut RawModel) -> Option<LoadedModelCapability> {
    let model: *const skippy_ffi::Opaque =
        unsafe { skippy_ffi::skippy_model_llama_model(raw) }.cast();
    if model.is_null() {
        return None;
    }
    capability_from_state_probes(
        unsafe { skippy_ffi::llama_model_is_recurrent(model) },
        unsafe { skippy_ffi::llama_model_is_hybrid(model) },
        unsafe { skippy_ffi::llama_model_is_diffusion(model) },
        unsafe { skippy_ffi::skippy_model_memory_cache_capabilities(raw) },
    )
}

impl StageModel {
    pub fn new_dummy() -> Self {
        Self {
            inner: Arc::new(StageModelInner {
                raw: std::ptr::null_mut(),
                source_gguf: None,
                terminal_stage: true,
                complete_terminal_stage: false,
                capability: None,
                bighead: None,
                bighead_lora: None,
                dflash: None,
                dflash_capture: None,
                output_head_projector: std::sync::OnceLock::new(),
                output_head_projector_init: std::sync::Mutex::new(()),
                receipt_recorder: Default::default(),
            }),
            media: None,
        }
    }

    /// Whether this handle wraps a real native model. False for the bypass
    /// dummy used when model loading is disabled; callers that mirror
    /// native-side load decisions must skip the dummy, since there is no
    /// native contract to mirror.
    pub fn has_native_model(&self) -> bool {
        !self.inner.raw.is_null()
    }

    /// Cells in the native KV pool, the capacity admission shares among the
    /// lanes. The dummy model has no pool.
    pub fn kv_pool_cells(&self) -> Option<u32> {
        self.has_native_model()
            .then(|| unsafe { skippy_ffi::skippy_model_kv_pool_cells(self.inner.raw) })
    }

    /// Observe the loaded model's single shared attention pool.
    ///
    /// # Safety
    /// The caller must serialize this read with inference and all other
    /// operations that mutate the model's attention memory.
    pub unsafe fn shared_kv_usage(&self) -> Option<SharedKvUsage> {
        if !self.has_native_model() {
            return None;
        }
        let mut used_cells = 0;
        let mut total_cells = 0;
        // SAFETY: The caller serializes memory access; the model and outputs are live.
        let observed = unsafe {
            skippy_ffi::skippy_model_shared_kv_usage(
                self.inner.raw,
                &mut used_cells,
                &mut total_cells,
            )
        };
        (observed && total_cells > 0 && used_cells <= total_cells).then_some(SharedKvUsage {
            used_cells,
            total_cells,
        })
    }

    /// Keeps freed recurrent checkpoint buffers for later saves, up to
    /// `max_bytes`, and allocates all of them now. Returns the bytes
    /// then held for reuse: none for the dummy model or without recurrent memory.
    pub fn reserve_resident_checkpoints(&self, max_bytes: u64) -> Result<u64> {
        if !self.has_native_model() {
            return Ok(0);
        }
        let mut reserved = 0;
        let mut error = ptr::null_mut();
        // SAFETY: The model is live and both output pointers are valid for this call.
        let status = unsafe {
            native_call!(skippy_model_reserve_resident_checkpoints(
                self.inner.raw,
                max_bytes,
                &mut reserved,
                &mut error,
            ))
        };
        ensure_ok(status, error)?;
        Ok(reserved)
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
            ._model_owner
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
        self.has_native_model()
            .then(|| unsafe { skippy_ffi::skippy_model_checkpoint_parts(self.inner.raw) })
            .and_then(crate::CheckpointShape::from_native_parts)
    }

    pub fn output_activation_boundary(&self) -> Option<ActivationBoundaryDesc> {
        let mut raw = skippy_ffi::ActivationBoundaryDesc::default();
        let present = unsafe {
            skippy_ffi::skippy_model_output_activation_boundary(self.inner.raw, &mut raw)
        };
        present.then(|| raw.into())
    }

    pub fn input_activation_boundary(&self) -> Option<ActivationBoundaryDesc> {
        let mut raw = skippy_ffi::ActivationBoundaryDesc::default();
        let present =
            unsafe { skippy_ffi::skippy_model_input_activation_boundary(self.inner.raw, &mut raw) };
        present.then(|| raw.into())
    }

    /// Read the loaded model's ABI-validated workload, pooling, and output dimensions.
    pub fn workload_info(&self) -> Result<WorkloadInfo> {
        let mut raw = skippy_ffi::WorkloadInfoV1::default();
        let mut error = ptr::null_mut();
        let status = unsafe {
            skippy_ffi::skippy_model_workload_info_v1(self.inner.raw, &mut raw, &mut error)
        };
        ensure_ok(status, error)?;
        raw.try_into()
    }

    /// The model's `<arch>.block_count`, the layer count llama.cpp counts
    /// `n_gpu_layers` against, also on a stage that loads only some of the
    /// layers. `None` when the model does not name one.
    pub fn block_count(&self) -> Option<u32> {
        if self.inner.raw.is_null() {
            return None;
        }
        let model: *const skippy_ffi::Opaque =
            unsafe { skippy_ffi::skippy_model_llama_model(self.inner.raw) }.cast();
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

    /// Routed-expert geometry (`<arch>.expert_count`, `<arch>.expert_used_count`)
    /// for MoE models; `None` for dense models or unloaded handles.
    pub fn moe_expert_layout(&self) -> Option<MoeExpertLayout> {
        if self.inner.raw.is_null() {
            return None;
        }
        let model: *const skippy_ffi::Opaque =
            unsafe { skippy_ffi::skippy_model_llama_model(self.inner.raw) }.cast();
        if model.is_null() {
            return None;
        }
        let architecture =
            unsafe { skippy_ffi::llama_model_meta_val_str(model, "general.architecture") }?;
        let count_key = format!("{architecture}.expert_count");
        let expert_count = unsafe { skippy_ffi::llama_model_meta_val_str(model, &count_key) }?
            .parse::<u32>()
            .ok()
            .and_then(NonZeroU32::new)?;
        if expert_count.get() <= 1 {
            return None;
        }
        let used_key = format!("{architecture}.expert_used_count");
        let active_experts = unsafe { skippy_ffi::llama_model_meta_val_str(model, &used_key) }
            .and_then(|value| value.parse::<u32>().ok())
            .and_then(NonZeroU32::new)
            .unwrap_or(NonZeroU32::MIN);
        Some(MoeExpertLayout {
            expert_count,
            active_experts,
        })
    }

    /// Executed layer visits for a looped model (e.g. `inkling2_loop`), or
    /// `None` when the model does not loop its core layers.
    pub fn executed_layer_visits(&self) -> Option<u32> {
        if self.inner.raw.is_null() {
            return None;
        }
        let model: *const skippy_ffi::Opaque =
            unsafe { skippy_ffi::skippy_model_llama_model(self.inner.raw) }.cast();
        if model.is_null() {
            return None;
        }
        let arch = unsafe { skippy_ffi::llama_model_meta_val_str(model, "general.architecture") }?;
        let meta_u32 = |suffix: &str| -> Option<u32> {
            let key = format!("{arch}.{suffix}");
            unsafe { skippy_ffi::llama_model_meta_val_str(model, &key) }?
                .parse()
                .ok()
        };
        let blocks = meta_u32("block_count")?;
        let core_start = meta_u32("loop.start")?;
        let core_end = meta_u32("loop.end")?;
        let passes = meta_u32("loop.count")?;
        let varying =
            unsafe { skippy_ffi::llama_model_meta_val_str(model, &format!("{arch}.loop.varying")) }
                .is_some_and(|v| v == "true" || v == "1");
        let min_passes = if varying { 1 } else { 2 };
        if passes < min_passes || core_start == 0 || core_start >= core_end || core_end > blocks {
            return None;
        }
        blocks.checked_add((passes - 1).checked_mul(core_end - core_start)?)
    }

    /// A loaded causal graph can read next-token scores without sampling.
    /// This is independent of whether this worker owns the terminal head.
    pub fn supports_causal_readout(&self) -> bool {
        unsafe { skippy_ffi::skippy_model_supports_causal_readout(self.inner.raw) }
    }

    /// Independent speculative windows can share a complete causal target.
    /// Checked before the native probe: a dummy has no model to probe, and
    /// a dynamic runtime may not be loaded yet.
    pub fn supports_shared_verification(&self) -> bool {
        !self.inner.raw.is_null()
            && self.inner.complete_terminal_stage
            && self.supports_causal_readout()
    }

    fn from_opened_raw(
        raw: *mut RawModel,
        source_gguf: Option<PathBuf>,
        config: &RuntimeConfig,
        null_handle_message: &'static str,
    ) -> Result<Self> {
        if raw.is_null() {
            return Err(anyhow!(null_handle_message));
        }
        let capability = loaded_model_capability(raw);
        // Own the native model before projector loading can fail; otherwise a
        // rejected projector leaks the model's host and accelerator allocations.
        let mut model = Self {
            inner: Arc::new(StageModelInner {
                raw,
                source_gguf,
                terminal_stage: config.is_terminal_stage(),
                complete_terminal_stage: config.layer_start == 0 && config.is_terminal_stage(),
                capability,
                bighead: None,
                bighead_lora: None,
                dflash: None,
                dflash_capture: None,
                output_head_projector: std::sync::OnceLock::new(),
                output_head_projector_init: std::sync::Mutex::new(()),
                receipt_recorder: Default::default(),
            }),
            media: None,
        };
        model.media = config
            .projector_path
            .as_deref()
            .map(|projector_path| MediaProjector::open(projector_path, raw, config))
            .transpose()?;
        Ok(model)
    }

    pub(crate) fn source_gguf(&self) -> Option<&Path> {
        self.inner.source_gguf.as_deref()
    }

    pub fn open_for_receipt_audit(
        path: impl AsRef<Path>,
        config: &RuntimeConfig,
        resident_tensors: &[&str],
    ) -> Result<Self> {
        let path = path.as_ref();
        skippy_model_ref::validate_gguf_model_path(path).map_err(anyhow::Error::msg)?;
        let source_gguf = std::path::absolute(path)?;
        clear_last_native_error();
        let c_path = path_to_cstring(&source_gguf, "model path")?;
        let raw_config = config.as_raw()?;
        let c_names: Vec<CString> = resident_tensors
            .iter()
            .map(|name| CString::new(*name).map_err(|e| anyhow!("invalid tensor name: {e}")))
            .collect::<Result<_>>()?;
        let name_ptrs: Vec<*const std::ffi::c_char> = c_names.iter().map(|s| s.as_ptr()).collect();
        let mut raw = ptr::null_mut();
        let mut error = ptr::null_mut();
        let status = unsafe {
            native_call!(skippy_model_open_for_receipt_audit(
                c_path.as_ptr(),
                &raw_config.raw,
                if name_ptrs.is_empty() {
                    ptr::null()
                } else {
                    name_ptrs.as_ptr()
                },
                name_ptrs.len(),
                &mut raw,
                &mut error,
            ))
        };
        ensure_ok(status, error).map_err(with_last_native_error)?;
        Self::from_opened_raw(
            raw,
            Some(source_gguf),
            config,
            "skippy_model_open_for_receipt_audit returned a null handle",
        )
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
        let begin_label = if use_events {
            "skippy_model_open_with_events begin"
        } else {
            "skippy_model_open begin"
        };
        let end_label = if use_events {
            "skippy_model_open_with_events returned"
        } else {
            "skippy_model_open returned"
        };
        let null_handle_message = if use_events {
            "skippy_model_open_with_events returned a null handle"
        } else {
            "skippy_model_open returned a null handle"
        };
        write_native_log_note(format!(
            "{begin_label} path={} {}",
            path.display(),
            config.native_log_summary()
        ));
        clear_last_native_error();
        let path = path_to_cstring(&source_gguf, "model path")?;
        let raw_config = config.as_raw()?;
        #[cfg(not(test))]
        let (raw, status, error) = runtime_events::run_model_open(
            |out_model, out_error| unsafe {
                native_call!(skippy_model_open(
                    path.as_ptr(),
                    &raw_config.raw,
                    out_model,
                    out_error
                ))
            },
            |reporter, out_model, out_error| unsafe {
                let open_with_events_symbol = runtime_events::model_open_with_events_symbol()
                    .expect("runtime-event symbol availability checked before use");
                crate::native_timing::timed("skippy_model_open_with_events", || {
                    open_with_events_symbol(
                        path.as_ptr(),
                        &raw_config.raw,
                        reporter,
                        out_model,
                        out_error,
                    )
                })
            },
            event_queue,
            use_events,
        );
        #[cfg(test)]
        let (raw, status, error) = {
            debug_assert!(event_queue.is_none());
            runtime_events::run_model_open(
                |out_model, out_error| unsafe {
                    native_call!(skippy_model_open(
                        path.as_ptr(),
                        &raw_config.raw,
                        out_model,
                        out_error,
                    ))
                },
                |_reporter, _out_model, _out_error| {
                    unreachable!("test builds do not link _with_events model-open symbols")
                },
                None,
                false,
            )
        };
        let open_result = ensure_ok(status, error).map_err(with_last_native_error);
        match &open_result {
            Ok(()) => write_native_log_note(format!("{end_label} status={status:?}")),
            Err(cause) => {
                write_native_log_note(format!("{end_label} status={status:?} error={cause:#}"))
            }
        }
        open_result?;
        let mut model =
            Self::from_opened_raw(raw, Some(source_gguf.clone()), config, null_handle_message)?;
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
        let begin_label = if use_events {
            "skippy_model_open_from_parts_with_events begin"
        } else {
            "skippy_model_open_from_parts begin"
        };
        let end_label = if use_events {
            "skippy_model_open_from_parts_with_events returned"
        } else {
            "skippy_model_open_from_parts returned"
        };
        let null_handle_message = if use_events {
            "skippy_model_open_from_parts_with_events returned a null handle"
        } else {
            "skippy_model_open_from_parts returned a null handle"
        };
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
        let paths = absolute_paths
            .iter()
            .map(|path| path_to_cstring(path, "part path"))
            .collect::<Result<Vec<_>>>()?;
        let path_ptrs = paths.iter().map(|path| path.as_ptr()).collect::<Vec<_>>();
        let raw_config = config.as_raw()?;
        clear_last_native_error();
        #[cfg(not(test))]
        let (raw, status, error) = runtime_events::run_model_open(
            |out_model, out_error| unsafe {
                native_call!(skippy_model_open_from_parts(
                    path_ptrs.as_ptr(),
                    path_ptrs.len(),
                    &raw_config.raw,
                    out_model,
                    out_error,
                ))
            },
            |reporter, out_model, out_error| unsafe {
                let open_from_parts_with_events_symbol =
                    runtime_events::model_open_from_parts_with_events_symbol()
                        .expect("runtime-event symbol availability checked before use");
                crate::native_timing::timed("skippy_model_open_from_parts_with_events", || {
                    open_from_parts_with_events_symbol(
                        path_ptrs.as_ptr(),
                        path_ptrs.len(),
                        &raw_config.raw,
                        reporter,
                        out_model,
                        out_error,
                    )
                })
            },
            event_queue,
            use_events,
        );
        #[cfg(test)]
        let (raw, status, error) = {
            debug_assert!(event_queue.is_none());
            runtime_events::run_model_open(
                |out_model, out_error| unsafe {
                    native_call!(skippy_model_open_from_parts(
                        path_ptrs.as_ptr(),
                        path_ptrs.len(),
                        &raw_config.raw,
                        out_model,
                        out_error,
                    ))
                },
                |_reporter, _out_model, _out_error| {
                    unreachable!(
                        "test builds do not link _with_events model-open-from-parts symbols"
                    )
                },
                None,
                false,
            )
        };
        let open_result = ensure_ok(status, error).map_err(with_last_native_error);
        match &open_result {
            Ok(()) => write_native_log_note(format!("{end_label} status={status:?}")),
            Err(cause) => {
                write_native_log_note(format!("{end_label} status={status:?} error={cause:#}"))
            }
        }
        open_result?;
        let mut model = Self::from_opened_raw(raw, None, config, null_handle_message)?;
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
        #[cfg(test)]
        {
            let _ = event_queue;
            Self::open_path_with_optional_event_queue(path, config, None)
        }

        #[cfg(not(test))]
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
        #[cfg(test)]
        {
            let _ = event_queue;
            Self::open_parts_with_optional_event_queue(paths, config, None)
        }

        #[cfg(not(test))]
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
        if inner.raw.is_null() {
            return Err(anyhow!("cannot attach MTP draft model to a null model"));
        }
        let attach_symbol = skippy_ffi::skippy_model_attach_mtp_draft_model_fn()
            .ok_or_else(|| anyhow!("native runtime does not support external MTP draft models"))?;
        let path = path.as_ref();
        write_native_log_note(format!(
            "skippy_model_attach_mtp_draft_model begin path={} {}",
            path.display(),
            config.native_log_summary()
        ));
        let path = path_to_cstring(path, "MTP draft model path")?;
        let raw_config = config.as_raw()?;
        let mut error = ptr::null_mut();
        let status =
            unsafe { attach_symbol(inner.raw, path.as_ptr(), &raw_config.raw, &mut error) };
        write_native_log_note(format!(
            "skippy_model_attach_mtp_draft_model returned status={status:?}"
        ));
        ensure_ok(status, error)
    }

    pub fn create_session(&self) -> Result<StageSession> {
        write_native_log_note("skippy_session_create begin");
        let mut raw = ptr::null_mut();
        let mut error = ptr::null_mut();
        let status =
            unsafe { native_call!(skippy_session_create(self.inner.raw, &mut raw, &mut error)) };
        write_native_log_note(format!("skippy_session_create returned status={status:?}"));
        ensure_ok(status, error)?;
        if raw.is_null() {
            return Err(anyhow!("skippy_session_create returned a null handle"));
        }
        let mut session = StageSession {
            raw,
            token_count: 0,
            terminal_stage: self.inner.terminal_stage,
            batched_activation_exports: self.supports_batched_activation_exports(),
            dflash: None,
            dflash_split: None,
            _model_owner: Some(Arc::clone(&self.inner)),
        };
        self.link_session_dflash(&mut session)?;
        Ok(session)
    }

    pub fn create_session_from_resident_prefix(
        &self,
        cache_seq_id: i32,
        token_ids: &[i32],
    ) -> Result<StageSession> {
        let mut raw = ptr::null_mut();
        let mut error = ptr::null_mut();
        let status = unsafe {
            native_call!(skippy_session_create_from_resident_prefix(
                self.inner.raw,
                cache_seq_id,
                token_ids.as_ptr(),
                token_ids.len(),
                &mut raw,
                &mut error,
            ))
        };
        ensure_ok(status, error)?;
        if raw.is_null() {
            return Err(anyhow!(
                "skippy_session_create_from_resident_prefix returned a null handle"
            ));
        }
        let mut session = StageSession {
            raw,
            token_count: u64::try_from(token_ids.len()).context("token count exceeds u64")?,
            terminal_stage: self.inner.terminal_stage,
            batched_activation_exports: self.supports_batched_activation_exports(),
            dflash: None,
            dflash_split: None,
            _model_owner: Some(Arc::clone(&self.inner)),
        };
        self.link_session_dflash(&mut session)?;
        session.dflash_on_prefix_restore(token_ids.len());
        Ok(session)
    }

    fn link_session_dflash(&self, session: &mut StageSession) -> Result<()> {
        if let Some(capture) = &self.inner.dflash_capture {
            session.dflash_split = Some(Box::new(DFlashSplitSession::capturing(capture)));
        }
        match &self.inner.dflash {
            Some(attachment) => {
                if !self.inner.complete_terminal_stage && session.dflash_split.is_none() {
                    session.dflash_split = Some(Box::new(DFlashSplitSession::default()));
                }
                session.link_dflash(&attachment.draft)
            }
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

    pub(crate) fn raw_model(&self) -> *mut RawModel {
        self.inner.raw
    }

    pub(crate) fn bighead_backend(&self) -> Option<&BigHeadModel> {
        self.inner.bighead.as_ref()
    }

    pub(crate) fn apply_bighead_lora(&self, session: &StageSession) -> Result<()> {
        let Some(adapter) = &self.inner.bighead_lora else {
            return Ok(());
        };
        // SAFETY: `session` is created from this model and exclusively borrowed
        // while the BigHead hidden-state provider captures its context.
        let context = unsafe { skippy_ffi::skippy_session_llama_context(session.raw) };
        unsafe { adapter.apply(context.cast(), 1.0) }
            .map_err(|error| anyhow!("apply BigHead LoRA adapter: {error}"))
    }

    /// Takes the BigHead adapter back off the session's context. Sessions share
    /// the model's llama context, so an adapter left set there would also apply
    /// to chat decodes served afterwards by the same process.
    pub(crate) fn clear_bighead_lora(&self, session: &StageSession) -> Result<()> {
        let Some(adapter) = &self.inner.bighead_lora else {
            return Ok(());
        };
        // SAFETY: `session` is created from this model and exclusively borrowed
        // by the BigHead hidden-state provider until it has dropped.
        let context = unsafe { skippy_ffi::skippy_session_llama_context(session.raw) };
        if context.is_null() {
            return Err(anyhow!(
                "BigHead session lost its llama context before the adapter was cleared"
            ));
        }
        unsafe { adapter.clear(context.cast()) }
            .map_err(|error| anyhow!("clear BigHead LoRA adapter: {error}"))
    }

    pub(crate) fn dflash_attachment(&self) -> Option<&crate::dflash::DFlashAttachment> {
        self.inner.dflash.as_ref()
    }

    pub(crate) fn dflash_draft(&self) -> Option<&SharedDFlashDraft> {
        self.inner.dflash.as_ref().map(|d| &d.draft)
    }

    pub(crate) fn install_dflash_draft(
        &mut self,
        draft: crate::dflash::DFlashAttachment,
    ) -> Result<()> {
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
        tokenize(self.inner.raw, text, add_special)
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
        tokenize_bounded(self.inner.raw, text, add_special, max_tokens)
    }

    pub fn detokenize(&self, tokens: &[i32]) -> Result<String> {
        Ok(String::from_utf8_lossy(&self.detokenize_bytes(tokens)?).into_owned())
    }

    pub fn detokenize_bytes(&self, tokens: &[i32]) -> Result<Vec<u8>> {
        detokenize_bytes(self.inner.raw, tokens)
    }

    pub fn token_is_eog(&self, token: i32) -> Result<bool> {
        token_is_eog(self.inner.raw, token)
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
        apply_chat_template_json(self.inner.raw, messages_json, options)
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
    let initial_capacity =
        optimistic_chat_parse_capacity(generated_text.len(), metadata_json.len());
    let generated_text =
        CString::new(generated_text).context("generated text contains an interior NUL byte")?;
    let metadata_json = CString::new(metadata_json)
        .context("chat template metadata contains an interior NUL byte")?;

    let mut output = vec![0_u8; initial_capacity];
    let mut bytes = output.len();
    let mut error = ptr::null_mut();
    let status = unsafe {
        native_call!(skippy_parse_chat_response_json(
            generated_text.as_ptr(),
            metadata_json.as_ptr(),
            is_partial,
            output.as_mut_ptr().cast(),
            output.len(),
            &mut bytes,
            &mut error,
        ))
    };
    if status == Status::Ok {
        ensure_ok(status, error)?;
        output.truncate(bytes);
        return String::from_utf8(output).context("parsed chat response is not valid UTF-8");
    }
    if status != Status::BufferTooSmall {
        ensure_ok(status, error)?;
    }
    free_error(error);

    output.resize(bytes.max(1), 0);
    let mut error = ptr::null_mut();
    let status = unsafe {
        native_call!(skippy_parse_chat_response_json(
            generated_text.as_ptr(),
            metadata_json.as_ptr(),
            is_partial,
            output.as_mut_ptr().cast(),
            output.len(),
            &mut bytes,
            &mut error,
        ))
    };
    ensure_ok(status, error)?;
    output.truncate(bytes);
    String::from_utf8(output).context("parsed chat response is not valid UTF-8")
}

const OPTIMISTIC_OUTPUT_HEADROOM: usize = 4 * 1024;

fn optimistic_token_capacity(text_bytes: usize, max_tokens: usize) -> usize {
    text_bytes.div_ceil(2).saturating_add(8).min(max_tokens)
}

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

fn optimistic_chat_metadata_capacity(tools_bytes: usize, kwargs_bytes: usize) -> usize {
    tools_bytes
        .saturating_mul(2)
        .saturating_add(kwargs_bytes)
        .saturating_add(OPTIMISTIC_OUTPUT_HEADROOM)
}

fn optimistic_chat_parse_capacity(generated_bytes: usize, metadata_bytes: usize) -> usize {
    generated_bytes
        .saturating_add(metadata_bytes)
        .saturating_add(OPTIMISTIC_OUTPUT_HEADROOM)
}

fn chat_template_json_result(prompt: Vec<u8>, metadata: Vec<u8>) -> Result<ChatTemplateJsonResult> {
    Ok(ChatTemplateJsonResult {
        prompt: String::from_utf8(prompt).context("chat template output is not valid UTF-8")?,
        metadata_json: String::from_utf8(metadata)
            .context("chat template metadata is not valid UTF-8")?,
    })
}

impl StageModelReader {
    /// Whether the immutable loaded model supports causal selected-token scores.
    pub fn supports_causal_readout(&self) -> bool {
        unsafe { skippy_ffi::skippy_model_supports_causal_readout(self.inner.raw) }
    }

    /// Number of tokens in the model vocabulary; valid ids are `0..size`.
    ///
    /// Callers that accept caller-supplied token ids use this to refuse ids the
    /// native token lookup cannot index instead of passing them to a decode.
    pub fn vocabulary_size(&self) -> Result<usize> {
        vocabulary_size(self.inner.raw)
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
        }) || gguf_flag(self.inner.raw, "skippy.embedding.mrl").unwrap_or(false)
    }

    pub fn tokenize(&self, text: &str, add_special: bool) -> Result<Vec<i32>> {
        tokenize(self.inner.raw, text, add_special)
    }

    /// Tokenize without allocating a token buffer larger than `max_tokens`;
    /// see [`StageModel::tokenize_bounded`].
    pub fn tokenize_bounded(
        &self,
        text: &str,
        add_special: bool,
        max_tokens: usize,
    ) -> Result<Option<Vec<i32>>> {
        tokenize_bounded(self.inner.raw, text, add_special, max_tokens)
    }

    pub fn apply_chat_template_json(
        &self,
        messages_json: &str,
        options: ChatTemplateJsonOptions,
    ) -> Result<ChatTemplateJsonResult> {
        apply_chat_template_json(self.inner.raw, messages_json, options)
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
        detokenize_bytes(self.inner.raw, tokens)
    }

    pub fn token_is_eog(&self, token: i32) -> Result<bool> {
        token_is_eog(self.inner.raw, token)
    }
}

/// Read a boolean-valued GGUF metadata key. `None` when the model or the key
/// is absent, or the value is not a recognized boolean.
fn gguf_flag(raw: *mut RawModel, key: &str) -> Option<bool> {
    if raw.is_null() {
        return None;
    }
    // SAFETY: `raw` is a live Skippy model; the llama model it returns is owned
    // by it and only read here for its immutable metadata.
    let model: *const skippy_ffi::Opaque =
        unsafe { skippy_ffi::skippy_model_llama_model(raw) }.cast();
    if model.is_null() {
        return None;
    }
    // SAFETY: `model` is the live llama model checked above.
    unsafe { skippy_ffi::llama_model_meta_val_str(model, key) }.and_then(|value| {
        match value.trim().to_ascii_lowercase().as_str() {
            "1" | "true" | "yes" => Some(true),
            "0" | "false" | "no" => Some(false),
            _ => None,
        }
    })
}

fn detokenize_bytes(raw: *mut RawModel, tokens: &[i32]) -> Result<Vec<u8>> {
    ensure_in_vocabulary(tokens, vocabulary_size(raw)?)?;
    let mut bytes = 0usize;
    let mut error = ptr::null_mut();
    let status = unsafe {
        skippy_ffi::skippy_detokenize(
            raw,
            tokens.as_ptr(),
            tokens.len(),
            ptr::null_mut(),
            0,
            &mut bytes,
            &mut error,
        )
    };
    if status != Status::BufferTooSmall && status != Status::Ok {
        ensure_ok(status, error)?;
    } else {
        free_error(error);
    }

    let mut output = vec![0_u8; bytes.max(1)];
    let mut error = ptr::null_mut();
    let status = unsafe {
        skippy_ffi::skippy_detokenize(
            raw,
            tokens.as_ptr(),
            tokens.len(),
            output.as_mut_ptr().cast(),
            output.len(),
            &mut bytes,
            &mut error,
        )
    };
    ensure_ok(status, error)?;
    output.truncate(bytes);
    Ok(output)
}

fn token_is_eog(raw: *mut RawModel, token: i32) -> Result<bool> {
    let mut is_eog = false;
    let mut error = ptr::null_mut();
    let status = unsafe { skippy_ffi::skippy_token_is_eog(raw, token, &mut is_eog, &mut error) };
    ensure_ok(status, error)?;
    Ok(is_eog)
}

pub(crate) fn tokenize(raw: *mut RawModel, text: &str, add_special: bool) -> Result<Vec<i32>> {
    tokenize_bounded(raw, text, add_special, usize::MAX)?
        .ok_or_else(|| anyhow!("tokenizer output exceeds the requested limit"))
}

fn tokenize_bounded(
    raw: *mut RawModel,
    text: &str,
    add_special: bool,
    max_tokens: usize,
) -> Result<Option<Vec<i32>>> {
    let initial_capacity = optimistic_token_capacity(text.len(), max_tokens);
    let text = CString::new(text).context("text contains an interior NUL byte")?;
    let mut tokens = vec![0_i32; initial_capacity];
    let mut count = 0usize;
    let mut error = ptr::null_mut();
    let status = unsafe {
        native_call!(skippy_tokenize(
            raw,
            text.as_ptr(),
            add_special,
            tokens.as_mut_ptr(),
            tokens.len(),
            &mut count,
            &mut error,
        ))
    };
    if status == Status::Ok {
        ensure_ok(status, error)?;
        tokens.truncate(count);
        return Ok(Some(tokens));
    }
    if status != Status::BufferTooSmall {
        ensure_ok(status, error)?;
    }
    free_error(error);

    if count > max_tokens {
        return Ok(None);
    }

    tokens.resize(count, 0);
    let mut error = ptr::null_mut();
    let status = unsafe {
        native_call!(skippy_tokenize(
            raw,
            text.as_ptr(),
            add_special,
            tokens.as_mut_ptr(),
            tokens.len(),
            &mut count,
            &mut error,
        ))
    };
    if status == Status::BufferTooSmall {
        free_error(error);
        return Ok(None);
    }
    ensure_ok(status, error)?;
    tokens.truncate(count);
    Ok(Some(tokens))
}

fn apply_chat_template_json(
    raw: *mut RawModel,
    messages_json: &str,
    options: ChatTemplateJsonOptions,
) -> Result<ChatTemplateJsonResult> {
    let prompt_capacity = optimistic_chat_prompt_capacity(
        messages_json.len(),
        options.tools_json.as_deref().map_or(0, str::len),
        options.chat_template_kwargs.as_deref().map_or(0, str::len),
    );
    let metadata_capacity = optimistic_chat_metadata_capacity(
        options.tools_json.as_deref().map_or(0, str::len),
        options.chat_template_kwargs.as_deref().map_or(0, str::len),
    );
    let messages_json =
        CString::new(messages_json).context("messages JSON contains an interior NUL byte")?;
    let tools_json = options
        .tools_json
        .as_deref()
        .map(CString::new)
        .transpose()
        .context("tools JSON contains an interior NUL byte")?;
    let tool_choice_json = options
        .tool_choice_json
        .as_deref()
        .map(CString::new)
        .transpose()
        .context("tool choice JSON contains an interior NUL byte")?;
    let tools_ptr = tools_json
        .as_ref()
        .map(|value| value.as_ptr())
        .unwrap_or(ptr::null());
    let tool_choice_ptr = tool_choice_json
        .as_ref()
        .map(|value| value.as_ptr())
        .unwrap_or(ptr::null());
    let reasoning_format = options
        .reasoning_format
        .map(ChatReasoningFormat::parser_name)
        .map(CString::new)
        .transpose()
        .context("reasoning format contains an interior NUL byte")?;
    let reasoning_format_ptr = reasoning_format
        .as_ref()
        .map(|value| value.as_ptr())
        .unwrap_or(ptr::null());
    let chat_template_kwargs = options
        .chat_template_kwargs
        .as_deref()
        .map(CString::new)
        .transpose()
        .context("chat template kwargs contain an interior NUL byte")?;
    let chat_template_kwargs_ptr = chat_template_kwargs
        .as_ref()
        .map(|value| value.as_ptr())
        .unwrap_or(ptr::null());
    let chat_template = optional_c_string(options.chat_template.as_deref(), "chat template")?;
    let grammar = optional_c_string(options.grammar.as_deref(), "grammar")?;
    let json_schema = optional_c_string(options.json_schema.as_deref(), "JSON schema")?;
    let chat_template_ptr = optional_c_string_ptr(&chat_template);
    let grammar_ptr = optional_c_string_ptr(&grammar);
    let json_schema_ptr = optional_c_string_ptr(&json_schema);

    let mut prompt = vec![0_u8; prompt_capacity];
    let mut metadata = vec![0_u8; metadata_capacity];
    let mut prompt_bytes = prompt.len();
    let mut metadata_bytes = metadata.len();
    let mut error = ptr::null_mut();
    let status = unsafe {
        native_call!(skippy_apply_chat_template_json(
            raw,
            messages_json.as_ptr(),
            tools_ptr,
            tool_choice_ptr,
            options.add_assistant,
            options.enable_thinking.is_some(),
            options.enable_thinking.unwrap_or(true),
            options.parallel_tool_calls,
            reasoning_format_ptr,
            chat_template_kwargs_ptr,
            chat_template_ptr,
            options.use_jinja,
            grammar_ptr,
            json_schema_ptr,
            options.skip_chat_parsing,
            prompt.as_mut_ptr().cast(),
            prompt.len(),
            &mut prompt_bytes,
            metadata.as_mut_ptr().cast(),
            metadata.len(),
            &mut metadata_bytes,
            &mut error,
        ))
    };
    if status == Status::Ok {
        ensure_ok(status, error)?;
        prompt.truncate(prompt_bytes);
        metadata.truncate(metadata_bytes);
        return chat_template_json_result(prompt, metadata);
    }
    if status != Status::BufferTooSmall {
        ensure_ok(status, error)?;
    }
    free_error(error);

    prompt.resize(prompt_bytes.max(1), 0);
    metadata.resize(metadata_bytes.max(1), 0);
    let mut error = ptr::null_mut();
    let status = unsafe {
        native_call!(skippy_apply_chat_template_json(
            raw,
            messages_json.as_ptr(),
            tools_ptr,
            tool_choice_ptr,
            options.add_assistant,
            options.enable_thinking.is_some(),
            options.enable_thinking.unwrap_or(true),
            options.parallel_tool_calls,
            reasoning_format_ptr,
            chat_template_kwargs_ptr,
            chat_template_ptr,
            options.use_jinja,
            grammar_ptr,
            json_schema_ptr,
            options.skip_chat_parsing,
            prompt.as_mut_ptr().cast(),
            prompt.len(),
            &mut prompt_bytes,
            metadata.as_mut_ptr().cast(),
            metadata.len(),
            &mut metadata_bytes,
            &mut error,
        ))
    };
    ensure_ok(status, error)?;
    prompt.truncate(prompt_bytes);
    metadata.truncate(metadata_bytes);
    chat_template_json_result(prompt, metadata)
}

impl Drop for StageModelInner {
    fn drop(&mut self) {
        // The draft context and output-head projector borrow tensors from this
        // model's context/model. Free them strictly before `skippy_model_free`.
        self.dflash.take();
        self.dflash_capture.take();
        drop(self.output_head_projector.take());
        // llama.cpp adapters are associated with their base model and must be
        // freed while it is still live.
        drop(self.bighead_lora.take());
        if !self.raw.is_null() {
            unsafe {
                let _ = native_call!(skippy_model_free(self.raw, ptr::null_mut()));
            }
        }
    }
}

fn optional_c_string(value: Option<&str>, field: &str) -> Result<Option<CString>> {
    value
        .map(CString::new)
        .transpose()
        .with_context(|| format!("{field} contains an interior NUL byte"))
}

fn optional_c_string_ptr(value: &Option<CString>) -> *const std::ffi::c_char {
    value
        .as_ref()
        .map(|value| value.as_ptr())
        .unwrap_or(ptr::null())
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
        optimistic_chat_parse_capacity, optimistic_chat_prompt_capacity, optimistic_token_capacity,
    };

    #[test]
    /// Cover all supported native workload and pooling discriminants.
    fn workload_descriptor_converts_all_native_classes_and_pooling_modes() {
        let cases = [
            (
                skippy_ffi::WorkloadKind::CausalGeneration,
                ModelWorkload::CausalGeneration,
            ),
            (
                skippy_ffi::WorkloadKind::Embedding,
                ModelWorkload::Embedding,
            ),
            (skippy_ffi::WorkloadKind::Rerank, ModelWorkload::Rerank),
            (
                skippy_ffi::WorkloadKind::EncoderDecoder,
                ModelWorkload::EncoderDecoder,
            ),
        ];
        for (raw_kind, expected_kind) in cases {
            let converted = WorkloadInfo::try_from(skippy_ffi::WorkloadInfoV1 {
                kind: raw_kind,
                pooling: skippy_ffi::WorkloadPooling::Mean,
                output_dimensions: 768,
                classifier_outputs: 2,
                has_encoder: true,
                has_decoder: false,
                full_model_only: true,
                ..Default::default()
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
    /// Reject incompatible native descriptor versions and sizes.
    fn workload_descriptor_rejects_incompatible_layout_versions() {
        let invalid_version = skippy_ffi::WorkloadInfoV1 {
            abi_version: skippy_ffi::WORKLOAD_INFO_V1_ABI_VERSION + 1,
            ..Default::default()
        };
        assert!(WorkloadInfo::try_from(invalid_version).is_err());

        let invalid_size = skippy_ffi::WorkloadInfoV1 {
            struct_size: 0,
            ..Default::default()
        };
        assert!(WorkloadInfo::try_from(invalid_size).is_err());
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
    fn token_capacity_is_optimistic_but_never_exceeds_bound() {
        assert_eq!(optimistic_token_capacity(1_000, usize::MAX), 508);
        assert_eq!(optimistic_token_capacity(1_000, 100), 100);
        assert_eq!(optimistic_token_capacity(0, 0), 0);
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
