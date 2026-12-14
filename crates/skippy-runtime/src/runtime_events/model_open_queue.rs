//! Per-call ingress for native model-open events.
//!
//! A `_with_events` model open hands the native runtime a reporter whose
//! callback fires on a native loader or worker thread. That callback does
//! the same three things the process-global reporter does and nothing else:
//! validate the fixed-size header, copy the event into a [`NativeEventRecord`]
//! on the stack, and push it into a bounded lock-free queue. No mutex, no
//! allocation, no formatting, no caller-supplied closure.
//!
//! The caller owns the queue through an `Arc`, drains it on its own thread,
//! and expands records into owned `RuntimeEvent`s there. A full queue drops
//! and counts; a malformed event is refused and counted. Neither ever makes
//! the native thread wait.

use std::ffi::c_void;
#[cfg(test)]
use std::mem;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use crossbeam_queue::ArrayQueue;
use skippy_ffi::SkippyRuntimeEventV1 as RawRuntimeEvent;

#[cfg(test)]
use super::RUNTIME_EVENT_V1_ABI_VERSION;
use super::{NativeEventRecord, OperationId};

/// Most progress records one model open can emit. The native loader reports
/// progress in per-mille steps and only when the step grows, so an open emits
/// at most 1,000 of them, and a large model gets close: Qwen3-32B emits 344.
const NATIVE_PROGRESS_STEPS: usize = 1_000;

/// Room for an open's lifecycle facts (started, load phases, tokenizer and
/// component readiness, finished or failed) on top of every progress step.
/// Opens observed so far emit four.
const LIFECYCLE_HEADROOM: usize = 64;

/// Records one model-open queue holds before it starts dropping.
///
/// Sized to the native bound so a full open fits without a consumer draining
/// mid-call: progress arrives in a burst of a few milliseconds, faster than
/// any drain cadence, and the terminal record comes last.
pub const MODEL_OPEN_RECORD_CAPACITY: usize = NATIVE_PROGRESS_STEPS + LIFECYCLE_HEADROOM;

/// Bounded, lock-free record queue for one model-open operation.
pub struct ModelOpenEventQueue {
    operation_id: OperationId,
    records: ArrayQueue<NativeEventRecord>,
    dropped: AtomicU64,
    rejected: AtomicU64,
}

impl ModelOpenEventQueue {
    /// A queue with [`MODEL_OPEN_RECORD_CAPACITY`] slots.
    #[must_use]
    pub fn new(operation_id: OperationId) -> Arc<Self> {
        Self::with_capacity(operation_id, MODEL_OPEN_RECORD_CAPACITY)
    }

    /// A queue with `capacity` slots, clamped to at least one.
    #[must_use]
    pub fn with_capacity(operation_id: OperationId, capacity: usize) -> Arc<Self> {
        Arc::new(Self {
            operation_id,
            records: ArrayQueue::new(capacity.max(1)),
            dropped: AtomicU64::new(0),
            rejected: AtomicU64::new(0),
        })
    }

    /// The operation every record in this queue belongs to.
    #[must_use]
    pub fn operation_id(&self) -> OperationId {
        self.operation_id
    }

    /// Move up to `max` records, oldest first, into `out`. Returns how many
    /// were moved. Consumer-side only.
    pub fn drain(&self, out: &mut Vec<NativeEventRecord>, max: usize) -> usize {
        let mut taken = 0;
        while taken < max {
            let Some(record) = self.records.pop() else {
                break;
            };
            out.push(record);
            taken += 1;
        }
        taken
    }

    /// Records dropped because the queue was full.
    #[must_use]
    pub fn dropped(&self) -> u64 {
        self.dropped.load(Ordering::Relaxed)
    }

    /// Events refused at the boundary (null, short, wrong ABI, oversized).
    #[must_use]
    pub fn rejected(&self) -> u64 {
        self.rejected.load(Ordering::Relaxed)
    }

    #[must_use]
    pub fn len(&self) -> usize {
        self.records.len()
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.records.is_empty()
    }

    /// Test seam: deliver `event` through the same code path the native
    /// trampoline runs, so allocation and blocking can be measured from an
    /// integration test.
    ///
    /// # Safety
    ///
    /// Same contract as the native reporter callback: `event` must be null
    /// or point to a valid `SkippyRuntimeEventV1` for the duration of the
    /// call.
    #[doc(hidden)]
    pub unsafe fn deliver_for_test(&self, event: *const RawRuntimeEvent) {
        unsafe { model_open_event_trampoline(event, self as *const Self as *mut c_void) };
    }

    fn ingest(&self, event: *const RawRuntimeEvent) {
        // SAFETY: forwarded unchanged from the native reporter callback,
        // whose ABI contract is `NativeEventRecord::from_raw_ptr`'s.
        match unsafe { NativeEventRecord::from_raw_ptr(event) } {
            Ok(record) => {
                if self.records.push(record).is_err() {
                    self.dropped.fetch_add(1, Ordering::Relaxed);
                }
            }
            Err(_) => {
                self.rejected.fetch_add(1, Ordering::Relaxed);
            }
        }
    }
}

/// Validate, copy, push. `catch_unwind` stays because unwinding across the
/// FFI boundary is undefined behavior.
pub(super) unsafe extern "C" fn model_open_event_trampoline(
    event: *const RawRuntimeEvent,
    user_data: *mut c_void,
) {
    let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        if user_data.is_null() {
            return;
        }
        // SAFETY: `user_data` is `Arc::as_ptr` of a queue kept alive by the
        // `ModelOpenEventReporterRegistration` for the whole native call;
        // only a shared reference is formed, and every field it touches is
        // lock-free and `Sync`.
        let queue = unsafe { &*(user_data as *const ModelOpenEventQueue) };
        queue.ingest(event);
    }));
}

const _: () = {
    use std::mem::{align_of, offset_of, size_of};
    assert!(size_of::<skippy::RuntimeEventV1>() == size_of::<RawRuntimeEvent>());
    assert!(align_of::<skippy::RuntimeEventV1>() == align_of::<RawRuntimeEvent>());
    assert!(
        offset_of!(skippy::RuntimeEventV1, abi_version) == offset_of!(RawRuntimeEvent, abi_version)
    );
    assert!(
        offset_of!(skippy::RuntimeEventV1, struct_size) == offset_of!(RawRuntimeEvent, struct_size)
    );
    assert!(offset_of!(skippy::RuntimeEventV1, category) == offset_of!(RawRuntimeEvent, category));
    assert!(offset_of!(skippy::RuntimeEventV1, kind) == offset_of!(RawRuntimeEvent, kind));
    assert!(offset_of!(skippy::RuntimeEventV1, emitter) == offset_of!(RawRuntimeEvent, emitter));
    assert!(offset_of!(skippy::RuntimeEventV1, sequence) == offset_of!(RawRuntimeEvent, sequence));
    assert!(
        offset_of!(skippy::RuntimeEventV1, progress_current)
            == offset_of!(RawRuntimeEvent, progress_current)
    );
    assert!(
        offset_of!(skippy::RuntimeEventV1, progress_total)
            == offset_of!(RawRuntimeEvent, progress_total)
    );
    assert!(offset_of!(skippy::RuntimeEventV1, status) == offset_of!(RawRuntimeEvent, status));
    assert!(
        offset_of!(skippy::RuntimeEventV1, detail_ptr) == offset_of!(RawRuntimeEvent, detail_ptr)
    );
    assert!(
        offset_of!(skippy::RuntimeEventV1, detail_len) == offset_of!(RawRuntimeEvent, detail_len)
    );
    assert!(
        offset_of!(skippy::RuntimeEventV1, numeric_summary_0)
            == offset_of!(RawRuntimeEvent, numeric_summary_0)
    );
    assert!(
        offset_of!(skippy::RuntimeEventV1, numeric_summary_3)
            == offset_of!(RawRuntimeEvent, numeric_summary_3)
    );
};

/// Trampoline matching `skippy::RuntimeEventCallback`'s `(user_data, event)` order.
pub(crate) unsafe extern "C" fn model_open_native_event_trampoline(
    user_data: *mut c_void,
    event: *const skippy::RuntimeEventV1,
) {
    // SAFETY: compile-time checks above guarantee identical `#[repr(C)]` layout
    // and `ModelOpenEventReporterRegistration` keeps the queue alive for the call.
    unsafe { model_open_event_trampoline(event.cast::<RawRuntimeEvent>(), user_data) };
}

#[cfg(test)]
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub(super) struct LocalRuntimeEventReporterV1 {
    pub abi_version: u32,
    pub struct_size: u32,
    pub callback: Option<unsafe extern "C" fn(*const RawRuntimeEvent, *mut c_void)>,
    pub user_data: *mut c_void,
}

/// Owns the queue handle and the reporter descriptor that points at it for the
/// duration of one model-open call.
pub(super) struct ModelOpenEventReporterRegistration {
    queue: Arc<ModelOpenEventQueue>,
    #[cfg(test)]
    reporter: LocalRuntimeEventReporterV1,
}

impl ModelOpenEventReporterRegistration {
    pub(super) fn new(queue: &Arc<ModelOpenEventQueue>) -> Self {
        let queue = Arc::clone(queue);
        #[cfg(test)]
        let reporter = LocalRuntimeEventReporterV1 {
            abi_version: RUNTIME_EVENT_V1_ABI_VERSION,
            struct_size: mem::size_of::<LocalRuntimeEventReporterV1>() as u32,
            callback: Some(model_open_event_trampoline),
            user_data: Arc::as_ptr(&queue) as *mut c_void,
        };
        Self {
            queue,
            #[cfg(test)]
            reporter,
        }
    }

    pub(super) fn native_callback_and_user_data(
        &self,
    ) -> (skippy::RuntimeEventCallback, *mut c_void) {
        (
            Some(model_open_native_event_trampoline),
            Arc::as_ptr(&self.queue) as *mut c_void,
        )
    }

    #[cfg(test)]
    pub(super) fn reporter_ptr(&self) -> *const LocalRuntimeEventReporterV1 {
        &self.reporter
    }
}

#[cfg(test)]
mod tests;
