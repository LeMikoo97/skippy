//! Raw `extern "C"` FFI to `llama.h` runtime-event callbacks via `cpp/events_bridge.cpp`.

use std::ffi::{c_char, c_void};
use std::mem::size_of;
use std::ptr;

pub const LLAMA_RUNTIME_EVENT_V1_ABI_VERSION: u32 = 1;

pub const LLAMA_RUNTIME_EVENT_CATEGORY_MODEL_OPEN: u32 = 1;
pub const LLAMA_RUNTIME_EVENT_CATEGORY_BACKEND: u32 = 2;
pub const LLAMA_RUNTIME_EVENT_CATEGORY_SESSION: u32 = 3;
pub const LLAMA_RUNTIME_EVENT_CATEGORY_KV: u32 = 4;
pub const LLAMA_RUNTIME_EVENT_CATEGORY_WARNING: u32 = 5;
pub const LLAMA_RUNTIME_EVENT_CATEGORY_DEVICE: u32 = 6;
pub const LLAMA_RUNTIME_EVENT_CATEGORY_DIAGNOSTIC: u32 = 7;
pub const LLAMA_RUNTIME_EVENT_CATEGORY_UNLOAD: u32 = 8;

pub const LLAMA_RUNTIME_EVENT_KIND_MODEL_OPEN_STARTED: u32 = 1;
pub const LLAMA_RUNTIME_EVENT_KIND_MODEL_OPEN_PROGRESS: u32 = 2;
pub const LLAMA_RUNTIME_EVENT_KIND_BACKEND_DEVICE_SELECTED: u32 = 3;
pub const LLAMA_RUNTIME_EVENT_KIND_MODEL_OPEN_FINISHED: u32 = 4;
pub const LLAMA_RUNTIME_EVENT_KIND_MODEL_OPEN_FAILED_HANDLED: u32 = 5;
pub const LLAMA_RUNTIME_EVENT_KIND_MODEL_LOAD_PHASE_CHANGED: u32 = 100;
pub const LLAMA_RUNTIME_EVENT_KIND_MODEL_LOAD_MEMORY_ALLOCATED: u32 = 101;
pub const LLAMA_RUNTIME_EVENT_KIND_MODEL_LOAD_TENSORS_OFFLOADED: u32 = 102;
pub const LLAMA_RUNTIME_EVENT_KIND_MODEL_LOAD_TOKENIZER_READY: u32 = 103;
pub const LLAMA_RUNTIME_EVENT_KIND_MODEL_LOAD_AUX_COMPONENT_READY: u32 = 104;
pub const LLAMA_RUNTIME_EVENT_KIND_KV_INITIALIZED: u32 = 200;
pub const LLAMA_RUNTIME_EVENT_KIND_KV_PRESSURE_CROSSED: u32 = 201;
pub const LLAMA_RUNTIME_EVENT_KIND_KV_PRESSURE_CLEARED: u32 = 202;
pub const LLAMA_RUNTIME_EVENT_KIND_KV_CONTEXT_APPROACHING_CAPACITY: u32 = 203;
pub const LLAMA_RUNTIME_EVENT_KIND_KV_CONTEXT_CAPACITY_EXHAUSTED: u32 = 204;
pub const LLAMA_RUNTIME_EVENT_KIND_DEVICE_BACKEND_INITIALIZED: u32 = 300;
pub const LLAMA_RUNTIME_EVENT_KIND_DEVICE_READY: u32 = 301;
pub const LLAMA_RUNTIME_EVENT_KIND_DEVICE_DEGRADED: u32 = 302;
pub const LLAMA_RUNTIME_EVENT_KIND_DEVICE_UNAVAILABLE: u32 = 303;
pub const LLAMA_RUNTIME_EVENT_KIND_DEVICE_RECOVERED: u32 = 304;
pub const LLAMA_RUNTIME_EVENT_KIND_DEVICE_LOST: u32 = 305;
pub const LLAMA_RUNTIME_EVENT_KIND_DEVICE_RESOURCE_ALLOCATED: u32 = 306;
pub const LLAMA_RUNTIME_EVENT_KIND_DEVICE_OUT_OF_MEMORY: u32 = 307;
pub const LLAMA_RUNTIME_EVENT_KIND_DEVICE_FALLBACK_ACTIVATED: u32 = 308;
pub const LLAMA_RUNTIME_EVENT_KIND_DIAGNOSTIC_WARNING_RAISED: u32 = 400;
pub const LLAMA_RUNTIME_EVENT_KIND_DIAGNOSTIC_WARNING_CLEARED: u32 = 401;
pub const LLAMA_RUNTIME_EVENT_KIND_DIAGNOSTIC_RECOVERABLE_FAILURE: u32 = 402;
pub const LLAMA_RUNTIME_EVENT_KIND_DIAGNOSTIC_FATAL_FAILURE: u32 = 403;
pub const LLAMA_RUNTIME_EVENT_KIND_DIAGNOSTIC_INVARIANT_VIOLATION: u32 = 404;
pub const LLAMA_RUNTIME_EVENT_KIND_UNLOAD_STARTED: u32 = 500;
pub const LLAMA_RUNTIME_EVENT_KIND_UNLOAD_COMPLETED: u32 = 501;
pub const LLAMA_RUNTIME_EVENT_KIND_UNLOAD_FAILED: u32 = 502;
pub const LLAMA_RUNTIME_EVENT_KIND_UNLOAD_FORCED: u32 = 503;
pub const LLAMA_RUNTIME_EVENT_KIND_UNLOAD_SESSION_DRAINING: u32 = 504;

pub const LLAMA_RUNTIME_EVENT_EMITTER_UNKNOWN: u32 = 0;
pub const LLAMA_RUNTIME_EVENT_EMITTER_OPEN_THREAD: u32 = 1;
pub const LLAMA_RUNTIME_EVENT_EMITTER_WORKER_THREAD: u32 = 2;

pub const LLAMA_RUNTIME_EVENT_PROGRESS_UNIT_NONE: u32 = 0;
pub const LLAMA_RUNTIME_EVENT_PROGRESS_UNIT_BYTES: u32 = 1;
pub const LLAMA_RUNTIME_EVENT_PROGRESS_UNIT_ITEMS: u32 = 2;
pub const LLAMA_RUNTIME_EVENT_PROGRESS_UNIT_TENSORS: u32 = 3;
pub const LLAMA_RUNTIME_EVENT_PROGRESS_UNIT_STEPS: u32 = 4;

pub const LLAMA_RUNTIME_EVENT_FAILURE_NONE: u32 = 0;
pub const LLAMA_RUNTIME_EVENT_FAILURE_INVALID_ARGUMENT: u32 = 1;
pub const LLAMA_RUNTIME_EVENT_FAILURE_IO_ERROR: u32 = 2;
pub const LLAMA_RUNTIME_EVENT_FAILURE_MODEL_ERROR: u32 = 3;
pub const LLAMA_RUNTIME_EVENT_FAILURE_RUNTIME_ERROR: u32 = 4;
pub const LLAMA_RUNTIME_EVENT_FAILURE_BACKEND_ERROR: u32 = 5;
pub const LLAMA_RUNTIME_EVENT_FAILURE_CANCELLED: u32 = 6;
pub const LLAMA_RUNTIME_EVENT_FAILURE_INTERNAL_ERROR: u32 = 7;

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SkippySysRuntimeEventV1 {
    pub abi_version: u32,
    pub struct_size: u32,
    pub category: u32,
    pub kind: u32,
    pub emitter: u32,
    pub reserved0: u32,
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
    pub reserved1: u32,
    pub detail_ptr: *const c_char,
    pub detail_len: u64,
    pub numeric_summary_0: u64,
    pub numeric_summary_1: u64,
    pub numeric_summary_2: u64,
    pub numeric_summary_3: u64,
}

impl Default for SkippySysRuntimeEventV1 {
    fn default() -> Self {
        Self {
            abi_version: LLAMA_RUNTIME_EVENT_V1_ABI_VERSION,
            struct_size: size_of::<Self>() as u32,
            category: 0,
            kind: 0,
            emitter: LLAMA_RUNTIME_EVENT_EMITTER_UNKNOWN,
            reserved0: 0,
            sequence: 0,
            timestamp_mono_ns: 0,
            model_id: 0,
            stage_id: 0,
            session_id: 0,
            progress_current: 0,
            progress_total: 0,
            progress_unit: LLAMA_RUNTIME_EVENT_PROGRESS_UNIT_NONE,
            failure_code: LLAMA_RUNTIME_EVENT_FAILURE_NONE,
            status: 0,
            reserved1: 0,
            detail_ptr: ptr::null(),
            detail_len: 0,
            numeric_summary_0: 0,
            numeric_summary_1: 0,
            numeric_summary_2: 0,
            numeric_summary_3: 0,
        }
    }
}

pub type SkippySysRuntimeEventCallback =
    Option<unsafe extern "C" fn(user_data: *mut c_void, event: *const SkippySysRuntimeEventV1)>;

/// Per-call runtime-event reporter descriptor borrowed across `cxx` during `open_staged_model_with_events`.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct BorrowedRuntimeEventReporter {
    pub callback: SkippySysRuntimeEventCallback,
    pub user_data: *mut c_void,
}

unsafe impl cxx::ExternType for BorrowedRuntimeEventReporter {
    type Id = cxx::type_id!("skippy::ffi::BorrowedRuntimeEventReporter");
    type Kind = cxx::kind::Trivial;
}

unsafe extern "C" {
    pub fn skippy_sys_runtime_events_supported() -> bool;
    pub fn skippy_sys_set_runtime_event_callback(cb: SkippySysRuntimeEventCallback, user_data: *mut c_void);
    pub fn skippy_sys_clear_runtime_event_callback();
    pub fn skippy_sys_emit_runtime_event_v1(event: *const SkippySysRuntimeEventV1);
}
