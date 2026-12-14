#[cfg(test)]
use std::mem;
#[cfg(test)]
use std::ptr;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

#[cfg(test)]
use crate::Status;
pub(crate) use skippy_ffi::try_abi_features as abi_features_bitmask;
#[cfg(test)]
use skippy_ffi::{
    RUNTIME_EVENT_CATEGORY_MODEL_OPEN, RUNTIME_EVENT_EMITTER_OPEN_THREAD,
    RUNTIME_EVENT_FAILURE_NONE, RUNTIME_EVENT_FAILURE_RUNTIME_ERROR,
    RUNTIME_EVENT_KIND_MODEL_OPEN_FAILED_HANDLED, RUNTIME_EVENT_KIND_MODEL_OPEN_FINISHED,
    RUNTIME_EVENT_KIND_MODEL_OPEN_STARTED, RUNTIME_EVENT_PROGRESS_UNIT_NONE,
    SkippyRuntimeEventV1 as RawRuntimeEvent,
};

mod model_open_queue;
mod native_record;
mod wire_types;
#[cfg(test)]
use model_open_queue::LocalRuntimeEventReporterV1;
use model_open_queue::ModelOpenEventReporterRegistration;
pub use model_open_queue::{MODEL_OPEN_RECORD_CAPACITY, ModelOpenEventQueue};
pub use native_record::{INLINE_DETAIL_BYTES, NativeEventRecord, RecordRejection};
pub use wire_types::{
    RuntimeEvent, RuntimeEventCategory, RuntimeEventEmitterKind, RuntimeEventFailureCode,
    RuntimeEventKind, RuntimeEventProgressUnit,
};

pub(crate) const RUNTIME_EVENT_V1_ABI_VERSION: u32 = 1;

/// Correlates every runtime event emitted during one native model-open call.
/// Callers supply it when creating the [`ModelOpenEventQueue`] they pass to
/// `open_with_events`/`open_from_parts_with_events`, so a host-assigned
/// identity can be threaded in without another change here.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct OperationId(pub u64);

/// Default generator for callers with no host-assigned identity of their
/// own yet. Exposed so a caller's own id source can be swapped in later
/// without touching this crate again.
pub fn next_operation_id() -> OperationId {
    static NEXT: AtomicU64 = AtomicU64::new(1);
    OperationId(NEXT.fetch_add(1, Ordering::Relaxed))
}

pub(crate) fn collect_native_model_open_events<T, OpenFn>(
    queue: &Arc<ModelOpenEventQueue>,
    open_fn: OpenFn,
) -> T
where
    OpenFn: FnOnce(skippy::RuntimeEventCallback, *mut std::ffi::c_void) -> T,
{
    let registration = ModelOpenEventReporterRegistration::new(queue);
    let (callback, user_data) = registration.native_callback_and_user_data();
    open_fn(callback, user_data)
}

#[cfg(test)]
pub(crate) fn collect_model_open_events<T, OpenFn>(
    queue: &Arc<ModelOpenEventQueue>,
    open_fn: OpenFn,
) -> (T, Status)
where
    OpenFn: FnOnce(*const LocalRuntimeEventReporterV1) -> (T, Status),
{
    let registration = ModelOpenEventReporterRegistration::new(queue);
    open_fn(registration.reporter_ptr())
}

#[cfg(test)]
fn push_model_open_lifecycle_event(
    queue: &Arc<ModelOpenEventQueue>,
    kind: u32,
    sequence: u64,
    status: Status,
    failure_code: u32,
    detail: &[u8],
) {
    let raw = RawRuntimeEvent {
        abi_version: RUNTIME_EVENT_V1_ABI_VERSION,
        struct_size: mem::size_of::<RawRuntimeEvent>() as u32,
        category: RUNTIME_EVENT_CATEGORY_MODEL_OPEN,
        kind,
        emitter: RUNTIME_EVENT_EMITTER_OPEN_THREAD,
        reserved0: 0,
        sequence,
        timestamp_mono_ns: 0,
        model_id: 0,
        stage_id: 0,
        session_id: 0,
        progress_current: 0,
        progress_total: 0,
        progress_unit: RUNTIME_EVENT_PROGRESS_UNIT_NONE,
        failure_code,
        status: status as i32,
        reserved1: 0,
        detail_ptr: if detail.is_empty() {
            ptr::null()
        } else {
            detail.as_ptr().cast()
        },
        detail_len: detail.len() as u64,
        numeric_summary_0: 0,
        numeric_summary_1: 0,
        numeric_summary_2: 0,
        numeric_summary_3: 0,
    };
    unsafe { queue.deliver_for_test(&raw) };
}

#[cfg(test)]
pub(crate) fn run_staged_model_open<T, OpenFn>(
    open_fn: OpenFn,
    queue: Option<&Arc<ModelOpenEventQueue>>,
    use_event_reporter: bool,
) -> anyhow::Result<T>
where
    OpenFn: FnOnce() -> anyhow::Result<T>,
{
    let Some(queue) = queue.filter(|_| use_event_reporter) else {
        return open_fn();
    };
    push_model_open_lifecycle_event(
        queue,
        RUNTIME_EVENT_KIND_MODEL_OPEN_STARTED,
        1,
        Status::Ok,
        RUNTIME_EVENT_FAILURE_NONE,
        b"started",
    );
    match open_fn() {
        Ok(value) => {
            push_model_open_lifecycle_event(
                queue,
                RUNTIME_EVENT_KIND_MODEL_OPEN_FINISHED,
                2,
                Status::Ok,
                RUNTIME_EVENT_FAILURE_NONE,
                b"finished",
            );
            Ok(value)
        }
        Err(err) => {
            let detail = err.to_string();
            push_model_open_lifecycle_event(
                queue,
                RUNTIME_EVENT_KIND_MODEL_OPEN_FAILED_HANDLED,
                2,
                Status::RuntimeError,
                RUNTIME_EVENT_FAILURE_RUNTIME_ERROR,
                detail.as_bytes(),
            );
            Err(err)
        }
    }
}

pub(crate) fn model_open_events_supported() -> bool {
    skippy_ffi::native_runtime_loaded()
        && abi_features_bitmask()
            .is_some_and(|features| (features & skippy_ffi::FEATURE_RUNTIME_EVENTS) != 0)
        && skippy_ffi::native_symbol::LLAMA_MODEL_LOAD_FROM_FILE_STAGE.present()
        && skippy_ffi::native_symbol::LLAMA_MODEL_LOAD_FROM_PARTS_STAGE.present()
}

#[cfg(test)]
pub(crate) mod tests;
#[cfg(test)]
mod tests_hardening;
