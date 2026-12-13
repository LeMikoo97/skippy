//! Safe wrappers and raw ABI bindings for `llama.h` runtime-event callbacks.

use std::ffi::{c_char, c_void};
use std::mem::size_of;
use std::ptr;

use skippy_sys as sys;

pub use sys::events::{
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
    LLAMA_RUNTIME_EVENT_V1_ABI_VERSION as RUNTIME_EVENT_V1_ABI_VERSION,
    SkippySysRuntimeEventCallback as RuntimeEventCallback, SkippySysRuntimeEventV1 as RuntimeEventV1,
};

/// Safe borrowed descriptor for emitting a runtime event across all five native event families.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct RuntimeEventInput<'a> {
    pub category: u32,
    pub kind: u32,
    pub emitter: u32,
    pub sequence: u64,
    pub timestamp_mono_ns: u64,
    pub model_id: u64,
    pub stage_id: u64,
    pub session_id: u64,
    pub progress_current: u64,
    pub progress_total: u64,
    pub progress_unit: u32,
    pub failure_code: u32,
    pub status: i32,
    pub detail: &'a str,
    pub numeric_summary_0: u64,
    pub numeric_summary_1: u64,
    pub numeric_summary_2: u64,
    pub numeric_summary_3: u64,
}

impl<'a> RuntimeEventInput<'a> {
    #[must_use]
    pub fn into_raw(&self) -> RuntimeEventV1 {
        RuntimeEventV1 {
            abi_version: RUNTIME_EVENT_V1_ABI_VERSION,
            struct_size: size_of::<RuntimeEventV1>() as u32,
            category: self.category,
            kind: self.kind,
            emitter: self.emitter,
            reserved0: 0,
            sequence: self.sequence,
            timestamp_mono_ns: self.timestamp_mono_ns,
            model_id: self.model_id,
            stage_id: self.stage_id,
            session_id: self.session_id,
            progress_current: self.progress_current,
            progress_total: self.progress_total,
            progress_unit: self.progress_unit,
            failure_code: self.failure_code,
            status: self.status,
            reserved1: 0,
            detail_ptr: if self.detail.is_empty() { ptr::null() } else { self.detail.as_ptr().cast::<c_char>() },
            detail_len: self.detail.len() as u64,
            numeric_summary_0: self.numeric_summary_0,
            numeric_summary_1: self.numeric_summary_1,
            numeric_summary_2: self.numeric_summary_2,
            numeric_summary_3: self.numeric_summary_3,
        }
    }
}

/// Whether the native `llama_*runtime_event*` hooks are available in this build/runtime.
#[must_use]
pub fn runtime_events_supported() -> bool {
    // SAFETY: pure atomic capability query into `events_bridge.cpp`.
    unsafe { sys::events::skippy_sys_runtime_events_supported() }
}

/// Installs the global runtime-event callback (`llama_runtime_event_cb`), passing `user_data` first
/// and the event pointer second.
///
/// # Safety
/// - `callback` must be non-blocking, async/thread-safe (called on native loader/worker threads),
///   and must not re-entrantly invoke `set_runtime_event_callback` or `clear_runtime_event_callback`.
/// - `user_data` must remain valid until cleared via [`clear_runtime_event_callback`] or replaced.
pub unsafe fn set_runtime_event_callback(callback: RuntimeEventCallback, user_data: *mut c_void) {
    // SAFETY: caller guarantees `callback` and `user_data` lifetime/thread-safety per docs.
    unsafe { sys::events::skippy_sys_set_runtime_event_callback(callback, user_data) };
}

/// Unregisters the active runtime-event callback and waits until in-flight invocations finish.
pub fn clear_runtime_event_callback() {
    // SAFETY: `skippy_sys_clear_runtime_event_callback` requires no caller invariants and quiesces in-flight callbacks.
    unsafe { sys::events::skippy_sys_clear_runtime_event_callback() };
}

/// Emits a structured runtime event synchronously to the currently registered callback.
pub fn emit_runtime_event(event: &RuntimeEventInput<'_>) {
    let raw = event.into_raw();
    // SAFETY: `raw.detail_ptr` borrows `event.detail` for the duration of the synchronous native call.
    unsafe { sys::events::skippy_sys_emit_runtime_event_v1(&raw) };
}

/// Emits an explicit raw `RuntimeEventV1` descriptor directly to `llama_emit_runtime_event_v1`.
///
/// # Safety
/// - If `event` is non-null and `event.detail_len > 0`, `event.detail_ptr` must be valid for reads of
///   at least `event.detail_len` bytes for the duration of the call.
pub unsafe fn emit_runtime_event_raw(event: *const RuntimeEventV1) {
    // SAFETY: caller guarantees validity of `event` and any borrowed `detail_ptr`.
    unsafe { sys::events::skippy_sys_emit_runtime_event_v1(event) };
}
