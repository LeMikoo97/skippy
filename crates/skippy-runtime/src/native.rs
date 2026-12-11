use crate::native_timing::{native_call, timed};
use std::ffi::CString;
use std::path::{Path, PathBuf};
use std::ptr;
use std::sync::Arc;

use anyhow::{Context, Result, anyhow};
use skippy_ffi::{Model as RawModel, Session as RawSession};

use crate::dflash::{DFlashSplitSession, SharedDFlashCapture, SharedDFlashDraft};
use crate::error::{ensure_ok, free_error};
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

struct TempSession(*mut RawSession);

impl Drop for TempSession {
    fn drop(&mut self) {
        if !self.0.is_null() {
            unsafe {
                let _ = native_call!(skippy_session_free(self.0, ptr::null_mut()));
            }
        }
    }
}

fn probe_workload_info(raw: *mut RawModel) -> Result<WorkloadInfo> {
    let mut temp_raw = ptr::null_mut();
    let mut error = ptr::null_mut();
    let status = unsafe { native_call!(skippy_session_create(raw, &mut temp_raw, &mut error)) };
    ensure_ok(status, error)?;
    if temp_raw.is_null() {
        return Err(anyhow!("skippy_session_create returned a null handle"));
    }
    let session = TempSession(temp_raw);
    let llama_model: *const skippy_ffi::Opaque =
        unsafe { skippy_ffi::skippy_model_llama_model(raw) }.cast();
    let llama_ctx: *const skippy_ffi::Opaque =
        unsafe { skippy_ffi::skippy_session_llama_context(session.0) }.cast();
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
    // Dropped before `raw` so native pinned checkpoint buffers and KV cells are
    // released while the model's llama_context is still valid.
    resident_prefixes: Option<std::sync::Mutex<skippy::ResidentPrefixCache>>,
    raw: *mut RawModel,
    source_gguf: Option<PathBuf>,
    stage_index: i32,
    stage_range: skippy::StageLayerRange,
    kv_unified: bool,
    sample_threads: u32,
    terminal_stage: bool,
    lane_count: u32,
    has_stage_plan: bool,
    full_model_only: bool,
    input_boundary: Option<skippy::ActivationBoundarySpec>,
    output_boundary: Option<skippy::ActivationBoundarySpec>,
    workload_info: Option<WorkloadInfo>,
    capability: Option<LoadedModelCapability>,
    /// External DFlash draft that borrows this model's context. Freed before
    /// the native model.
    dflash: Option<SharedDFlashDraft>,
    /// Target-layer capture for a split DFlash draft on a later stage.
    dflash_capture: Option<SharedDFlashCapture>,
    receipt_recorder: receipts::InstalledRecorder,
    receipt_scratch: Option<skippy::receipts::ReceiptScratch>,
    receipt_stage_input: Option<skippy::receipts::ReceiptStageInput>,
}

/// A read-only model handle for vocabulary operations that do not touch a
/// session or its mutable inference context.
#[derive(Clone)]
pub struct StageModelReader {
    inner: Arc<StageModelInner>,
}

// The native model and vocabulary are immutable after loading. Session/context
// mutation is owned by separate handles and remains externally serialized.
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
    let ctx = unsafe { skippy_ffi::skippy_model_llama_context(raw) };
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
                raw: std::ptr::null_mut(),
                source_gguf: None,
                stage_index: 0,
                stage_range: skippy::StageLayerRange { start: 0, end: 1 },
                kv_unified: true,
                sample_threads: 0,
                terminal_stage: true,
                lane_count: 1,
                has_stage_plan: false,
                full_model_only: true,
                input_boundary: None,
                output_boundary: None,
                workload_info: None,
                capability: None,
                dflash: None,
                dflash_capture: None,
                receipt_recorder: Default::default(),
                receipt_scratch: None,
                receipt_stage_input: None,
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
        self.has_native_model().then(|| {
            let ctx = unsafe { skippy_ffi::skippy_model_llama_context(self.inner.raw) };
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

    /// The parts an exact checkpoint of this stage carries, or `None` when
    /// only full state checkpoints it, and for the dummy model.
    pub fn checkpoint_shape(&self) -> Option<crate::CheckpointShape> {
        if !self.has_native_model() {
            return None;
        }
        let ctx = unsafe { skippy_ffi::skippy_model_llama_context(self.inner.raw) };
        if ctx.is_null() {
            return None;
        }
        unsafe { skippy::borrowed_context_checkpoint_parts(ctx.cast()) }
            .ok()
            .and_then(crate::CheckpointShape::from_part_mask)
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

    /// A loaded causal graph can read next-token scores without sampling.
    /// This is independent of whether this worker owns the terminal head.
    pub fn supports_causal_readout(&self) -> bool {
        self.inner.supports_causal_readout()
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
        let receipt_stage_input = compute_receipt_stage_input(raw, config);
        // Own the native model before projector loading can fail; otherwise a
        // rejected projector leaks the model's host and accelerator allocations.
        let mut model = Self {
            inner: Arc::new(StageModelInner {
                resident_prefixes: None,
                raw,
                source_gguf,
                stage_index,
                stage_range,
                kv_unified,
                sample_threads: config.sample_threads.map_or(0, std::num::NonZeroU32::get),
                terminal_stage: config.is_terminal_stage(),
                lane_count: config.lane_count.max(1),
                has_stage_plan: config.has_stage_plan(),
                full_model_only,
                input_boundary: None,
                output_boundary: None,
                workload_info: None,
                capability,
                dflash: None,
                dflash_capture: None,
                receipt_recorder: Default::default(),
                receipt_scratch: None,
                receipt_stage_input,
            }),
            media: None,
        };
        model.media = config
            .projector_path
            .as_deref()
            .map(|projector_path| MediaProjector::open(projector_path, raw, config))
            .transpose()?;
        let workload_info = probe_workload_info(raw)?;
        let receipt_scratch = skippy::receipts::ReceiptScratch::new().ok();
        let ctx = unsafe { skippy_ffi::skippy_model_llama_context(raw) };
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
        inner.workload_info = Some(workload_info);
        inner.receipt_scratch = receipt_scratch;
        inner.resident_prefixes = resident_prefixes;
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
        Self::from_opened_raw(raw, Some(source_gguf), config, null_handle_message)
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
        let paths = paths
            .iter()
            .map(|path| path_to_cstring(path.as_ref(), "part path"))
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
        Self::from_opened_raw(raw, None, config, null_handle_message)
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
        let model_raw: *const skippy_ffi::Opaque =
            unsafe { skippy_ffi::skippy_model_llama_model(self.inner.raw) }.cast();
        let state = skippy::SessionState::new().map_err(|error| anyhow!("{error}"))?;
        let scratch = skippy::NativeBatchScratch::new().map_err(crate::error::execution_error)?;
        let verify_host = skippy::VerifyWindowHost::new().map_err(crate::error::state_error)?;
        let mut session = StageSession {
            raw,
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
            scratch,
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

    pub(crate) fn raw_model(&self) -> *mut RawModel {
        self.inner.raw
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
        tokenize(self.inner.raw, text, add_special)
    }

    /// Scores caller-declared labels at fixed positions in a DiffusionGemma
    /// answer canvas using one zero-self-conditioning diffusion read.
    pub fn system_one_read(
        &self,
        prompt_tokens: &[i32],
        canvas_tokens: &[i32],
        slots: &[SystemOneReadSlot],
    ) -> Result<Vec<Vec<f32>>> {
        if self.inner.raw.is_null() {
            return Err(anyhow!("model handle does not resolve"));
        }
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
        let llama_model =
            unsafe { skippy_ffi::skippy_model_llama_model(self.inner.raw) }.cast_mut();
        let ctx: *mut skippy_ffi::Opaque =
            unsafe { skippy_ffi::skippy_session_llama_context(session.raw) }.cast();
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
        if self.inner.raw.is_null() {
            return Err(anyhow!("model handle does not resolve"));
        }
        let llama_model: *const skippy_ffi::Opaque =
            unsafe { skippy_ffi::skippy_model_llama_model(self.inner.raw) }.cast();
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
    /// shared KV pool. #2238 permits non-unified KV only when a multi-lane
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

impl StageModelInner {
    fn supports_causal_readout(&self) -> bool {
        if self.raw.is_null() {
            return false;
        }
        let model: *const skippy_ffi::Opaque =
            unsafe { skippy_ffi::skippy_model_llama_model(self.raw) }.cast();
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
}

impl StageModelReader {
    /// Whether the immutable loaded model supports causal selected-token scores.
    pub fn supports_causal_readout(&self) -> bool {
        self.inner.supports_causal_readout()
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

fn detokenize_bytes(raw: *mut RawModel, tokens: &[i32]) -> Result<Vec<u8>> {
    ensure_in_vocabulary(tokens, vocabulary_size(raw)?)?;
    let model = unsafe { skippy_ffi::skippy_model_llama_model(raw) };
    if model.is_null() {
        anyhow::bail!("model has no native llama model");
    }
    unsafe { skippy::vocab_detokenize_bytes(model.cast(), tokens) }.map_err(anyhow::Error::from)
}

fn token_is_eog(raw: *mut RawModel, token: i32) -> Result<bool> {
    if raw.is_null() {
        anyhow::bail!("model is not loaded");
    }
    let model = unsafe { skippy_ffi::skippy_model_llama_model(raw) };
    if model.is_null() {
        anyhow::bail!("model has no native llama model");
    }
    unsafe { skippy::vocab_token_is_eog(model.cast(), token) }.map_err(anyhow::Error::from)
}

fn tokenize(raw: *mut RawModel, text: &str, add_special: bool) -> Result<Vec<i32>> {
    tokenize_bounded(raw, text, add_special, usize::MAX)?
        .ok_or_else(|| anyhow!("tokenizer output exceeds the requested limit"))
}

fn tokenize_bounded(
    raw: *mut RawModel,
    text: &str,
    add_special: bool,
    max_tokens: usize,
) -> Result<Option<Vec<i32>>> {
    if text.as_bytes().contains(&0) {
        anyhow::bail!("text contains an interior NUL byte");
    }
    if raw.is_null() {
        anyhow::bail!("model is not loaded");
    }
    let model = unsafe { skippy_ffi::skippy_model_llama_model(raw) };
    if model.is_null() {
        anyhow::bail!("model has no native llama model");
    }
    timed("skippy::vocab_tokenize_bounded", || {
        unsafe { skippy::vocab_tokenize_bounded(model.cast(), text, add_special, max_tokens) }
            .map_err(anyhow::Error::from)
    })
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
        // Release pinned host checkpoint buffers while llama_context is alive.
        self.resident_prefixes.take();
        // Uninstall any active receipt recorder (waiting on ReleaseGate if held)
        // and drop the replay scratch (whose context borrows the llama_model)
        // before freeing the native model.
        self.receipt_recorder.uninstall(self.raw);
        self.receipt_scratch.take();
        if !self.raw.is_null() {
            unsafe {
                let _ = native_call!(skippy_model_free(self.raw, ptr::null_mut()));
            }
        }
    }
}

fn compute_receipt_stage_input(
    raw: *mut RawModel,
    config: &RuntimeConfig,
) -> Option<skippy::receipts::ReceiptStageInput> {
    if config.activation_import_identities.len() != 1 {
        return None;
    }
    let mut boundary = skippy_ffi::ActivationBoundaryDesc::default();
    let has_boundary =
        unsafe { skippy_ffi::skippy_model_input_activation_boundary(raw, &mut boundary) };
    if !has_boundary || boundary.part_count != 1 {
        return None;
    }
    let part = boundary.parts[0];
    if part.ggml_type >= skippy_ffi::GgmlType::Count as u32
        || part.rank != 2
        || part.token_axis != 1
        || part.dimensions[0] <= 0
    {
        return None;
    }
    let ggml_type = i32::try_from(part.ggml_type).ok()?;
    Some(skippy::receipts::ReceiptStageInput {
        ggml_type,
        width: part.dimensions[0],
    })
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
