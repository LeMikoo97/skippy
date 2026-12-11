//! Ergonomic Rust aliases over the generated Skippy native ABI bindings.
//!
//! Every struct, enum, and constant here is a thin re-export or value alias
//! of [`crate::bindings`]; the generated declarations are the single source
//! of truth for the native layout. Only initialization ergonomics (`Default`
//! impls that stamp `struct_size`/`abi_version`), the ABI compatibility
//! predicate, and callback aliases remain hand-written.

use std::ffi::{c_char, c_void};

use crate::bindings;

// Capability probe bits tracked by `skippy-runtime::capability_probe`.
pub const FEATURE_STAGE_PLAN: u64 = 1 << 17;
pub const FEATURE_BACKEND_DEVICES: u64 = 1 << 23;
pub const FEATURE_RUNTIME_EVENTS: u64 = 1 << 24;
pub const FEATURE_NATIVE_MTP_N1: u64 = 1 << 25;
pub const FEATURE_NGRAM_CACHE_DRAFT: u64 = 1 << 26;
pub const FEATURE_MTP_MULTIMODAL: u64 = 1 << 27;
pub const FEATURE_ITERATION_BATCH: u64 = 1 << 28;
pub const FEATURE_ACTIVATION_BOUNDARY: u64 = 1 << 29;
pub const FEATURE_RUNTIME_EVENT_REPORTER: u64 = 1 << 31;
pub const FEATURE_MODEL_LOAD_EVENTS_V2: u64 = 1 << 32;
pub const FEATURE_KV_EVENTS: u64 = 1 << 33;
pub const FEATURE_DEVICE_EVENTS: u64 = 1 << 34;
pub const FEATURE_DIAGNOSTIC_EVENTS: u64 = 1 << 35;
pub const FEATURE_UNLOAD_EVENTS: u64 = 1 << 36;
pub const FEATURE_CACHEGEN_KV_PAGE: u64 = 1 << 37;

pub type AbiVersion = bindings::skippy::llama_skippy_abi_version;

/// Whether a native runtime reporting `version` can back this binary's ABI
/// bindings. Required symbol signatures and by-value struct layouts may change
/// between patches, so the loader requires an exact ABI match.
pub const fn runtime_abi_supported(version: AbiVersion) -> bool {
    version.major == crate::ABI_VERSION_MAJOR
        && version.minor == crate::ABI_VERSION_MINOR
        && version.patch == crate::ABI_VERSION_PATCH
}

/// Log callback shared by llama.cpp, ggml, and mtmd logging entrypoints.
pub type LlamaLogCallback = bindings::llama::ggml_log_callback;
pub type MtmdProgressCallback = bindings::mtmd::mtmd_progress_callback;
pub type SkippyRuntimeEventCallback = bindings::llama::llama_runtime_event_cb;

// Runtime-event family discriminants from `include/llama.h`.
pub use bindings::llama::{
    LLAMA_RUNTIME_EVENT_CATEGORY_BACKEND as RUNTIME_EVENT_CATEGORY_BACKEND,
    LLAMA_RUNTIME_EVENT_CATEGORY_DEVICE as RUNTIME_EVENT_CATEGORY_DEVICE,
    LLAMA_RUNTIME_EVENT_CATEGORY_DIAGNOSTIC as RUNTIME_EVENT_CATEGORY_DIAGNOSTIC,
    LLAMA_RUNTIME_EVENT_CATEGORY_KV as RUNTIME_EVENT_CATEGORY_KV,
    LLAMA_RUNTIME_EVENT_CATEGORY_MODEL_OPEN as RUNTIME_EVENT_CATEGORY_MODEL_OPEN,
    LLAMA_RUNTIME_EVENT_CATEGORY_SESSION as RUNTIME_EVENT_CATEGORY_SESSION,
    LLAMA_RUNTIME_EVENT_CATEGORY_UNLOAD as RUNTIME_EVENT_CATEGORY_UNLOAD,
    LLAMA_RUNTIME_EVENT_CATEGORY_WARNING as RUNTIME_EVENT_CATEGORY_WARNING,
    LLAMA_RUNTIME_EVENT_EMITTER_OPEN_THREAD as RUNTIME_EVENT_EMITTER_OPEN_THREAD,
    LLAMA_RUNTIME_EVENT_EMITTER_UNKNOWN as RUNTIME_EVENT_EMITTER_UNKNOWN,
    LLAMA_RUNTIME_EVENT_EMITTER_WORKER_THREAD as RUNTIME_EVENT_EMITTER_WORKER_THREAD,
    LLAMA_RUNTIME_EVENT_FAILURE_BACKEND_ERROR as RUNTIME_EVENT_FAILURE_BACKEND_ERROR,
    LLAMA_RUNTIME_EVENT_FAILURE_CANCELLED as RUNTIME_EVENT_FAILURE_CANCELLED,
    LLAMA_RUNTIME_EVENT_FAILURE_INTERNAL_ERROR as RUNTIME_EVENT_FAILURE_INTERNAL_ERROR,
    LLAMA_RUNTIME_EVENT_FAILURE_INVALID_ARGUMENT as RUNTIME_EVENT_FAILURE_INVALID_ARGUMENT,
    LLAMA_RUNTIME_EVENT_FAILURE_IO_ERROR as RUNTIME_EVENT_FAILURE_IO_ERROR,
    LLAMA_RUNTIME_EVENT_FAILURE_MODEL_ERROR as RUNTIME_EVENT_FAILURE_MODEL_ERROR,
    LLAMA_RUNTIME_EVENT_FAILURE_NONE as RUNTIME_EVENT_FAILURE_NONE,
    LLAMA_RUNTIME_EVENT_FAILURE_RUNTIME_ERROR as RUNTIME_EVENT_FAILURE_RUNTIME_ERROR,
    LLAMA_RUNTIME_EVENT_KIND_BACKEND_DEVICE_SELECTED as RUNTIME_EVENT_KIND_BACKEND_DEVICE_SELECTED,
    LLAMA_RUNTIME_EVENT_KIND_DEVICE_BACKEND_INITIALIZED as RUNTIME_EVENT_KIND_DEVICE_BACKEND_INITIALIZED,
    LLAMA_RUNTIME_EVENT_KIND_DEVICE_DEGRADED as RUNTIME_EVENT_KIND_DEVICE_DEGRADED,
    LLAMA_RUNTIME_EVENT_KIND_DEVICE_FALLBACK_ACTIVATED as RUNTIME_EVENT_KIND_DEVICE_FALLBACK_ACTIVATED,
    LLAMA_RUNTIME_EVENT_KIND_DEVICE_LOST as RUNTIME_EVENT_KIND_DEVICE_LOST,
    LLAMA_RUNTIME_EVENT_KIND_DEVICE_OUT_OF_MEMORY as RUNTIME_EVENT_KIND_DEVICE_OUT_OF_MEMORY,
    LLAMA_RUNTIME_EVENT_KIND_DEVICE_READY as RUNTIME_EVENT_KIND_DEVICE_READY,
    LLAMA_RUNTIME_EVENT_KIND_DEVICE_RECOVERED as RUNTIME_EVENT_KIND_DEVICE_RECOVERED,
    LLAMA_RUNTIME_EVENT_KIND_DEVICE_RESOURCE_ALLOCATED as RUNTIME_EVENT_KIND_DEVICE_RESOURCE_ALLOCATED,
    LLAMA_RUNTIME_EVENT_KIND_DEVICE_UNAVAILABLE as RUNTIME_EVENT_KIND_DEVICE_UNAVAILABLE,
    LLAMA_RUNTIME_EVENT_KIND_DIAGNOSTIC_FATAL_FAILURE as RUNTIME_EVENT_KIND_DIAGNOSTIC_FATAL_FAILURE,
    LLAMA_RUNTIME_EVENT_KIND_DIAGNOSTIC_INVARIANT_VIOLATION as RUNTIME_EVENT_KIND_DIAGNOSTIC_INVARIANT_VIOLATION,
    LLAMA_RUNTIME_EVENT_KIND_DIAGNOSTIC_RECOVERABLE_FAILURE as RUNTIME_EVENT_KIND_DIAGNOSTIC_RECOVERABLE_FAILURE,
    LLAMA_RUNTIME_EVENT_KIND_DIAGNOSTIC_WARNING_CLEARED as RUNTIME_EVENT_KIND_DIAGNOSTIC_WARNING_CLEARED,
    LLAMA_RUNTIME_EVENT_KIND_DIAGNOSTIC_WARNING_RAISED as RUNTIME_EVENT_KIND_DIAGNOSTIC_WARNING_RAISED,
    LLAMA_RUNTIME_EVENT_KIND_KV_CONTEXT_APPROACHING_CAPACITY as RUNTIME_EVENT_KIND_KV_CONTEXT_APPROACHING_CAPACITY,
    LLAMA_RUNTIME_EVENT_KIND_KV_CONTEXT_CAPACITY_EXHAUSTED as RUNTIME_EVENT_KIND_KV_CONTEXT_CAPACITY_EXHAUSTED,
    LLAMA_RUNTIME_EVENT_KIND_KV_INITIALIZED as RUNTIME_EVENT_KIND_KV_INITIALIZED,
    LLAMA_RUNTIME_EVENT_KIND_KV_PRESSURE_CLEARED as RUNTIME_EVENT_KIND_KV_PRESSURE_CLEARED,
    LLAMA_RUNTIME_EVENT_KIND_KV_PRESSURE_CROSSED as RUNTIME_EVENT_KIND_KV_PRESSURE_CROSSED,
    LLAMA_RUNTIME_EVENT_KIND_MODEL_LOAD_AUX_COMPONENT_READY as RUNTIME_EVENT_KIND_MODEL_LOAD_AUX_COMPONENT_READY,
    LLAMA_RUNTIME_EVENT_KIND_MODEL_LOAD_MEMORY_ALLOCATED as RUNTIME_EVENT_KIND_MODEL_LOAD_MEMORY_ALLOCATED,
    LLAMA_RUNTIME_EVENT_KIND_MODEL_LOAD_PHASE_CHANGED as RUNTIME_EVENT_KIND_MODEL_LOAD_PHASE_CHANGED,
    LLAMA_RUNTIME_EVENT_KIND_MODEL_LOAD_TENSORS_OFFLOADED as RUNTIME_EVENT_KIND_MODEL_LOAD_TENSORS_OFFLOADED,
    LLAMA_RUNTIME_EVENT_KIND_MODEL_LOAD_TOKENIZER_READY as RUNTIME_EVENT_KIND_MODEL_LOAD_TOKENIZER_READY,
    LLAMA_RUNTIME_EVENT_KIND_MODEL_OPEN_FAILED_HANDLED as RUNTIME_EVENT_KIND_MODEL_OPEN_FAILED_HANDLED,
    LLAMA_RUNTIME_EVENT_KIND_MODEL_OPEN_FINISHED as RUNTIME_EVENT_KIND_MODEL_OPEN_FINISHED,
    LLAMA_RUNTIME_EVENT_KIND_MODEL_OPEN_PROGRESS as RUNTIME_EVENT_KIND_MODEL_OPEN_PROGRESS,
    LLAMA_RUNTIME_EVENT_KIND_MODEL_OPEN_STARTED as RUNTIME_EVENT_KIND_MODEL_OPEN_STARTED,
    LLAMA_RUNTIME_EVENT_KIND_UNLOAD_COMPLETED as RUNTIME_EVENT_KIND_UNLOAD_COMPLETED,
    LLAMA_RUNTIME_EVENT_KIND_UNLOAD_FAILED as RUNTIME_EVENT_KIND_UNLOAD_FAILED,
    LLAMA_RUNTIME_EVENT_KIND_UNLOAD_FORCED as RUNTIME_EVENT_KIND_UNLOAD_FORCED,
    LLAMA_RUNTIME_EVENT_KIND_UNLOAD_SESSION_DRAINING as RUNTIME_EVENT_KIND_UNLOAD_SESSION_DRAINING,
    LLAMA_RUNTIME_EVENT_KIND_UNLOAD_STARTED as RUNTIME_EVENT_KIND_UNLOAD_STARTED,
    LLAMA_RUNTIME_EVENT_PROGRESS_UNIT_BYTES as RUNTIME_EVENT_PROGRESS_UNIT_BYTES,
    LLAMA_RUNTIME_EVENT_PROGRESS_UNIT_ITEMS as RUNTIME_EVENT_PROGRESS_UNIT_ITEMS,
    LLAMA_RUNTIME_EVENT_PROGRESS_UNIT_NONE as RUNTIME_EVENT_PROGRESS_UNIT_NONE,
    LLAMA_RUNTIME_EVENT_PROGRESS_UNIT_STEPS as RUNTIME_EVENT_PROGRESS_UNIT_STEPS,
    LLAMA_RUNTIME_EVENT_PROGRESS_UNIT_TENSORS as RUNTIME_EVENT_PROGRESS_UNIT_TENSORS,
};

/// Numeric aliases for the runtime-event family discriminants above.
pub type SkippyRuntimeEventCategory = bindings::llama::llama_runtime_event_category;
pub type SkippyRuntimeEventKind = bindings::llama::llama_runtime_event_kind;
pub type SkippyRuntimeEventEmitterKind = bindings::llama::llama_runtime_event_emitter_kind;
pub type SkippyRuntimeEventProgressUnit = bindings::llama::llama_runtime_event_progress_unit;
pub type SkippyRuntimeEventFailureCode = bindings::llama::llama_runtime_event_failure_code;

/// Versioned event payload delivered to a runtime event callback (`llama_runtime_event_v1`).
pub type SkippyRuntimeEventV1 = bindings::llama::llama_runtime_event_v1;

/// Status classification used across `skippy-runtime` error reporting.
#[repr(i32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Status {
    Ok = 0,
    Error = 1,
    InvalidArgument = 2,
    Unsupported = 3,
    BufferTooSmall = 4,
    IoError = 5,
    ModelError = 6,
    RuntimeError = 7,
}

/// Decode a raw status code from the runtime-event wire (`int32_t`).
pub fn status_from_raw(raw: i32) -> Option<Status> {
    match raw {
        value if value == Status::Ok as i32 => Some(Status::Ok),
        value if value == Status::Error as i32 => Some(Status::Error),
        value if value == Status::InvalidArgument as i32 => Some(Status::InvalidArgument),
        value if value == Status::Unsupported as i32 => Some(Status::Unsupported),
        value if value == Status::BufferTooSmall as i32 => Some(Status::BufferTooSmall),
        value if value == Status::IoError as i32 => Some(Status::IoError),
        value if value == Status::ModelError as i32 => Some(Status::ModelError),
        value if value == Status::RuntimeError as i32 => Some(Status::RuntimeError),
        _ => None,
    }
}

#[repr(u32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum LoadMode {
    #[default]
    RuntimeSlice = 0,
    LayerPackage = 1,
    ArtifactSlice = 2,
}

#[repr(u32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum MtpSource {
    #[default]
    Disabled = 0,
    Integrated = 1,
    External = 2,
}

/// Sentinel for `RuntimeConfig` tri-state fields: keep the native derived default.
pub const TRISTATE_AUTO: i32 = bindings::skippy::LLAMA_TRISTATE_AUTO;
/// Sentinel for `RuntimeConfig` tri-state fields: force false.
pub const TRISTATE_FALSE: i32 = bindings::skippy::LLAMA_TRISTATE_FALSE as i32;
/// Sentinel for `RuntimeConfig` tri-state fields: force true.
pub const TRISTATE_TRUE: i32 = bindings::skippy::LLAMA_TRISTATE_TRUE as i32;

/// Untyped native pointers borrowed across the ABI boundary.
pub type Opaque = c_void;

/// `llama_perf_context`, resolved dynamically when the runtime exports it and
/// called directly when the runtime is linked statically.
pub type LlamaPerfContextFn = unsafe extern "C" fn(ctx: *mut Opaque) -> LlamaPerfContextData;

/// Graph-reuse and realloc counters returned by value from
/// `llama_perf_context`.
///
/// `n_reused` is the number of times a compute graph was reused instead of
/// rebuilt. It is the only direct read on whether graph reuse is firing under
/// real load, and nothing on the host could see it before: the counter stopped
/// at the C++ boundary, so the reuse hit rate had to be inferred from
/// throughput deltas.
///
/// This type is generated from the pinned upstream header because the layout
/// must track upstream exactly: `llama_perf_context` returns the struct by
/// value, so a mirror that is *smaller* than the upstream struct does not fail
/// to link or return obviously wrong numbers — native code writes past the
/// destination. That is exactly what happened with the v0.7.0 pin: upstream
/// added `n_reallocs_same`/`n_reallocs_diff` and the resulting eight-byte
/// stack overwrite surfaced as a SIGSEGV in an unrelated status reader, not as
/// a wrong counter value. Bindgen generation removes the handwritten-mirror
/// failure mode entirely.
pub type LlamaPerfContextData = bindings::llama::llama_perf_context_data;

impl Default for LlamaPerfContextData {
    fn default() -> Self {
        Self {
            t_start_ms: 0.0,
            t_load_ms: 0.0,
            t_p_eval_ms: 0.0,
            t_eval_ms: 0.0,
            n_p_eval: 0,
            n_eval: 0,
            n_reused: 0,
            n_reallocs_same: 0,
            n_reallocs_diff: 0,
        }
    }
}
