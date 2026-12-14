pub use skippy::{
    RealizedStagePlan, ResidentDropOutcome, ResidentSaveOutcome, RuntimeEventV1, StageLayerRange,
    StagePlannerConfig, StagePlannerError, StagePlannerErrorKind, StagePlannerProfile,
    StagePlannerTensor, StageProfileFrontier, StageStateAccess, StageStateEffectRecord,
    StageStateKind, StageStateResidency, StageValueBinding, parse_stage_state_kind,
    plan_gguf_stages,
};
pub use skippy_ffi::Status;

mod abi_parity;
mod activation;
mod capability_probe;
mod chat_sampling_metadata;
mod checkpoint_shape;
pub mod clef;
mod config;
pub mod decision;
mod devices;
mod dflash;
mod error;
mod gguf_writer;
mod kv_pages;
mod laya;
pub mod logging;
mod media;
mod native;
mod native_mtp;
mod native_test_evidence;
pub mod native_timing;
pub mod native_tracing;
mod ngram;
pub mod package;
mod path_cstring;
mod resident_prefix;
mod runtime_event_reporter;
mod runtime_events;
mod session;
mod speech_recognition;
mod speech_stream;
mod stage_planning;
#[cfg(any(test, feature = "test-support"))]
pub mod test_support;
mod types;
mod vocabulary;

pub use activation::{
    DecodeFrameBatchRequest, IterationBatchPhase, IterationBatchRequest, PartialBatchExecution,
};
pub use capability_probe::{CapabilityReport, probe_capabilities};
pub use chat_sampling_metadata::chat_sampling_metadata_for_native;
pub use checkpoint_shape::CheckpointShape;
pub use clef::{ClefModel, ClefModelInfo};
pub use config::{
    FlashAttentionType, GGML_TYPE_F16, GGML_TYPE_F32, GGML_TYPE_I32, GGML_TYPE_Q4_0,
    GGML_TYPE_Q8_0, GlmDsaPolicy, HostExpertLayers, LLAMA_SERVER_DEFAULT_N_BATCH,
    LLAMA_SERVER_DEFAULT_N_UBATCH, MtpSource, RuntimeConfig, SKIPPY_UNIFIED_KV_DEFAULT_N_BATCH,
    SplitMode, parse_cache_type,
};
pub use decision::{
    DecisionError, DecisionModel, DecisionOutput, DecisionQuestion, DecisionQuestionKind,
    DecisionRequest, DecisionValue,
};
pub use devices::{BackendDevice, BackendDeviceType, backend_devices, backend_devices_untraced};
pub use dflash::{
    DFLASH_BORROWED_TARGET_TENSOR, DFlashDraftInfo, DFlashDraftOptions, DFlashDraftStats,
    DFlashFeatureEncoding, DFlashFeatureRows, DFlashHealth, DFlashProposal, DFlashVariant,
    dflash_feature_identity, dflash_feature_layer, dflash_feature_payload_bytes,
    frame_has_dflash_features,
};
pub use error::NativeError;
pub use gguf_writer::{
    ModelInfo, write_gguf_from_parts, write_gguf_from_parts_consuming,
    write_gguf_metadata_from_parts,
};
pub use kv_pages::{CheckpointParts, decode_cachegen_kv_page, encode_cachegen_kv_page};
pub use laya::{LayaMemory, LayaModel, LayaModelInfo};
pub use logging::{
    LLAMA_LOG_LEVEL_DEBUG, MeasuredNativeBuffers, NativeLogEvent, NativeLogParserMode,
    NativeLogParserPolicy, configure_native_log_parser, disable_verbose_native_logs,
    enable_verbose_native_logs, measured_native_buffers, redirect_native_logs_to_file,
    register_filtered_native_logs, restore_native_logs, set_filtered_native_logs_enabled,
    suppress_native_logs, unregister_filtered_native_logs, write_native_log_note,
};
pub use media::{MediaRejected, SpeechAudio, SpeechOutputFormat, SpeechSynthesisConfig};
pub use native::{
    ModelWorkload, PoolingType, ReceiptAnchorRef, ReceiptAttention, ReceiptAttentionOp,
    ReceiptAttentionWindow, ReceiptFlusher, ReceiptGlueInput, ReceiptGlueRequestRef,
    ReceiptGlueResult, ReceiptGlueTensor, ReceiptGlueValues, ReceiptMemoryEvent,
    ReceiptRecorderSink, ReceiptReplayScope, ReceiptReplayStepRef, ReceiptReplayer,
    ReceiptStoredRows, ReceiptTensorView, ReceiptUbatchView, RecordedUbatch, StageIdle, StageModel,
    StageModelReader, StoredRowError, SystemOneReadSlot, WorkloadInfo, receipt_runtime_source,
    receipt_stored_row_error,
};
pub use native_mtp::NativeMtpDraft;
pub use native_test_evidence::write_evidence_marker;
pub use ngram::{Cache as NgramCache, NGRAM_CACHE_MAX_NGRAM};
pub use runtime_event_reporter::{
    RECORD_RING_CAPACITY, buffered_runtime_events, clear_runtime_event_reporter,
    deliver_runtime_event_for_test, drain_runtime_events, dropped_runtime_events,
    install_runtime_event_reporter, rejected_runtime_events, runtime_event_reporter_installed,
};
pub use runtime_events::{
    INLINE_DETAIL_BYTES, MODEL_OPEN_RECORD_CAPACITY, ModelOpenEventQueue, NativeEventRecord,
    OperationId, RecordRejection, RuntimeEvent, RuntimeEventCategory, RuntimeEventEmitterKind,
    RuntimeEventFailureCode, RuntimeEventKind, RuntimeEventProgressUnit, next_operation_id,
};
pub use session::{DecodeBatchRequest, StageSession, VerifyRollbackCounts};
pub use skippy::TensorRole;
pub use skippy::{MAX_DRY_SEQUENCE_BREAKER_BYTES, MTP_MAX_DRAFT_TOKENS};
pub use skippy_ffi::LoadMode as RuntimeLoadMode;
pub use skippy_ffi::{
    ACTIVATION_FRAME_VERSION, ACTIVATION_IDENTITY_BYTES, ACTIVATION_MAX_DIMS, ACTIVATION_MAX_PARTS,
    ACTIVATION_PART_OPTIONAL,
};
pub use speech_recognition::{
    MAX_SPEECH_SAMPLES, SPEECH_SAMPLE_RATE, SpeechModelHeader, SpeechRecognitionModel,
    SpeechRecognitionModelInfo, TranscriptSegment, Transcription, TranscriptionOptions,
    decode_audio, is_speech_recognition_model_file, speech_recognition_supported,
};
pub use speech_stream::{
    PcmResampler, SpeechStream, SpeechStreamConfig, SpeechStreamEvent, Transcribe, TurnDetection,
};
pub use stage_planning::{
    GgufStageRuntimePlan, gguf_shard_paths, plan_gguf_stage_resident_tensor_names,
    plan_gguf_stage_resident_tensor_names_for_range, plan_gguf_stage_runtime_plan_for_range,
    plan_gguf_stage_runtime_plans,
};
// KV page descriptor flags. Re-exported so callers can read a page's layout
// without taking a direct dependency on the raw ABI crate.
pub use skippy_ffi::{
    KV_PAGE_FLAG_CANONICAL_POSITIONS, KV_PAGE_FLAG_HAS_K_IDX, KV_PAGE_FLAG_V_TRANSPOSED,
    KvPageComponentRole,
};
// Native renderer identity. Re-exported so callers can fingerprint a chat-template
// render (for example a rendered-prompt probe) without taking a direct dependency
// on the raw ABI crate.
pub use skippy_ffi::{ABI_VERSION_MAJOR, ABI_VERSION_MINOR, ABI_VERSION_PATCH};
/// Alternatives recorded per sampled token (`top_logprobs`).
pub const MAX_TOP_LOGPROBS: usize = skippy::MAX_TOP_LOGPROBS as usize;
pub use types::{
    ACTIVATION_BOUNDARY_DESC_VERSION, ActivationBoundaryDesc, ActivationDesc, ActivationFrame,
    ActivationPartDesc, ChatReasoningFormat, ChatTemplateJsonOptions, ChatTemplateJsonResult,
    ChatTemplateMessage, ChatTemplateOptions, DEFAULT_PENALTY_LAST_N, DecodeFrameBatchOutput,
    DrySamplingConfig, GenerationSignalWindow, IterationBatchOutput, IterationSample,
    LoadedModelCapability, LogitBias, MAX_LOGIT_BIAS, MediaInput, MediaPrefill,
    MediaPrefillChunkFrame, MediaPrefillFrame, MemoryCacheCapabilities, ModelStateKind,
    ReasoningBudget, RuntimeKvPage, RuntimeKvPageDesc, SamplingConfig, TensorInfo, TokenLogprobs,
    TokenSignal, XtcSamplingConfig, penalty_window,
};

#[cfg(feature = "dynamic-native-runtime")]
pub use skippy_ffi::{NativeRuntimeLoadError, native_runtime_loaded};

/// Loads a native runtime library, then binds the llama.cpp entry points
/// skippy_api's backend calls to it. The load has the contract of
/// `skippy_ffi::load_native_runtime_library`; a library that passes it but
/// lacks an entry point this build's `skippy_llama` needs fails here, so an
/// incompatible runtime is reported where it loads rather than aborting at
/// its first use.
///
/// # Safety
///
/// The caller must ensure the library is a Skippy native runtime built for
/// the running Skippy version and Skippy ABI. Loading an arbitrary library
/// can bind incompatible C symbols and cause undefined behavior in later FFI
/// calls.
#[cfg(feature = "dynamic-native-runtime")]
pub unsafe fn load_native_runtime_library(
    path: impl AsRef<std::path::Path>,
) -> Result<(), skippy_ffi::NativeRuntimeLoadError> {
    unsafe { skippy_ffi::load_native_runtime_library(path)? };
    bind_skippy_api()
}

/// Loads native runtime libraries, then binds the llama.cpp entry points
/// skippy_api's backend calls to them. The load has the contract of
/// `skippy_ffi::load_native_runtime_libraries`; a set that passes it but
/// lacks an entry point this build's `skippy_llama` needs fails here, so an
/// incompatible runtime is reported where it loads rather than aborting at
/// its first use.
///
/// # Safety
///
/// The caller must ensure every library belongs to the same Skippy native
/// runtime artifact for the running Skippy version and Skippy ABI. Loading
/// arbitrary libraries can bind incompatible C symbols and cause undefined
/// behavior in later FFI calls.
#[cfg(feature = "dynamic-native-runtime")]
pub unsafe fn load_native_runtime_libraries<I, P>(
    paths: I,
) -> Result<(), skippy_ffi::NativeRuntimeLoadError>
where
    I: IntoIterator<Item = P>,
    P: AsRef<std::path::Path>,
{
    unsafe { skippy_ffi::load_native_runtime_libraries(paths)? };
    bind_skippy_api()
}

/// `skippy_llama` is linked in with every llama.cpp entry point behind a
/// function pointer (`skippy-sys/dynamic-loader`); point them at the runtime
/// that just loaded. skippy-ffi already rejected the library unless it exports
/// the skippy ABI, so a failure here means a runtime that does not match the
/// skippy_api compiled into this binary. The stub table names what is missing
/// on stderr.
#[cfg(feature = "dynamic-native-runtime")]
fn bind_skippy_api() -> Result<(), skippy_ffi::NativeRuntimeLoadError> {
    if skippy::bind_dynamic_runtime(|name: &std::ffi::CStr| {
        skippy_ffi::lookup_loaded_symbol(name.to_bytes_with_nul())
    }) {
        Ok(())
    } else {
        Err(skippy_ffi::NativeRuntimeLoadError::Load(
            "native runtime does not export every llama.cpp entry point skippy_api needs"
                .to_string(),
        ))
    }
}

#[cfg(test)]
use error::format_skippy_error;

#[cfg(not(feature = "dynamic-native-runtime"))]
pub fn native_runtime_loaded() -> bool {
    true
}

#[cfg(not(feature = "dynamic-native-runtime"))]
/// No-op for statically linked Skippy runtime builds.
///
/// # Safety
///
/// Static builds resolve the native ABI at process link/load time, so this
/// function does not dereference the supplied path or mutate loader state.
pub unsafe fn load_native_runtime_library(
    _path: impl AsRef<std::path::Path>,
) -> Result<(), skippy_ffi::NativeRuntimeLoadError> {
    Ok(())
}

#[cfg(not(feature = "dynamic-native-runtime"))]
/// No-op for statically linked Skippy runtime builds.
///
/// # Safety
///
/// Static builds resolve the native ABI at process link/load time, so this
/// function does not dereference the supplied paths or mutate loader state.
pub unsafe fn load_native_runtime_libraries<I, P>(
    _paths: I,
) -> Result<(), skippy_ffi::NativeRuntimeLoadError>
where
    I: IntoIterator<Item = P>,
    P: AsRef<std::path::Path>,
{
    Ok(())
}

#[cfg(test)]
include!("tests.rs");
