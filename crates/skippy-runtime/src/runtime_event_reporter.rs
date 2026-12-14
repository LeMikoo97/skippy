//! The process-global runtime-scoped event reporter.
//!
//! The native reporter callback fires on whichever worker thread raised
//! the event -- a decode thread, a loader thread, a device monitor. That
//! thread is doing real work, and every instruction it spends here is
//! stolen from it.
//!
//! So the callback does one thing: copy the event into a
//! [`NativeEventRecord`] on the stack and push it into a bounded lock-free
//! ring. No mutex, no allocation, no notify, no conversion. A consumer
//! calls [`drain_runtime_events`] on its own schedule and pays for all of
//! that there.
//!
//! The callback must not do more than that: an inline sink call under a
//! mutex that goes on to take an identity-registry lock, allocate owned
//! strings, reserve a slot, and submit runs all of it on the native
//! worker's thread with the sink mutex held for the whole of it, and two
//! callbacks from different native threads serialize on that mutex
//! against each other and against every install or clear.
//!
//! ## Loss is bounded and counted
//!
//! The ring holds [`RECORD_RING_CAPACITY`] records. A push into a full
//! ring drops the record and increments [`dropped_runtime_events`], which
//! is the honest behavior for this boundary: the alternative is making a
//! decode thread wait for a consumer, which is the thing this file exists
//! to prevent. Native events are diagnostic observations, and the runtime
//! event contract already requires consumers to tolerate missing progress
//! and diagnostic events.

use std::ffi::c_void;
use std::mem;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Mutex, OnceLock, PoisonError};

use crossbeam_queue::ArrayQueue;
use skippy::RuntimeEventV1;
use skippy_ffi::{FEATURE_RUNTIME_EVENT_REPORTER, SkippyRuntimeEventV1 as RawRuntimeEvent};

const _: () = {
    assert!(mem::size_of::<RuntimeEventV1>() == mem::size_of::<RawRuntimeEvent>());
    assert!(mem::align_of::<RuntimeEventV1>() == mem::align_of::<RawRuntimeEvent>());
    assert!(
        mem::offset_of!(RuntimeEventV1, abi_version)
            == mem::offset_of!(RawRuntimeEvent, abi_version)
    );
    assert!(
        mem::offset_of!(RuntimeEventV1, struct_size)
            == mem::offset_of!(RawRuntimeEvent, struct_size)
    );
    assert!(
        mem::offset_of!(RuntimeEventV1, category) == mem::offset_of!(RawRuntimeEvent, category)
    );
    assert!(mem::offset_of!(RuntimeEventV1, kind) == mem::offset_of!(RawRuntimeEvent, kind));
    assert!(mem::offset_of!(RuntimeEventV1, emitter) == mem::offset_of!(RawRuntimeEvent, emitter));
    assert!(
        mem::offset_of!(RuntimeEventV1, sequence) == mem::offset_of!(RawRuntimeEvent, sequence)
    );
    assert!(
        mem::offset_of!(RuntimeEventV1, timestamp_mono_ns)
            == mem::offset_of!(RawRuntimeEvent, timestamp_mono_ns)
    );
    assert!(
        mem::offset_of!(RuntimeEventV1, detail_ptr) == mem::offset_of!(RawRuntimeEvent, detail_ptr)
    );
    assert!(
        mem::offset_of!(RuntimeEventV1, detail_len) == mem::offset_of!(RawRuntimeEvent, detail_len)
    );
    assert!(
        mem::offset_of!(RuntimeEventV1, numeric_summary_0)
            == mem::offset_of!(RawRuntimeEvent, numeric_summary_0)
    );
    assert!(
        mem::offset_of!(RuntimeEventV1, numeric_summary_3)
            == mem::offset_of!(RawRuntimeEvent, numeric_summary_3)
    );
};

use crate::capability_probe::{CapabilityReport, probe_capabilities};
use crate::runtime_events::NativeEventRecord;

/// Records the ring holds before it starts dropping.
///
/// Sized for a burst, not a backlog: the consumer drains on the engine
/// driver's own tick, so this only has to cover what every native thread
/// can produce between two ticks.
pub const RECORD_RING_CAPACITY: usize = 1024;

static RECORDS: OnceLock<ArrayQueue<NativeEventRecord>> = OnceLock::new();
static DROPPED: AtomicU64 = AtomicU64::new(0);
static REJECTED: AtomicU64 = AtomicU64::new(0);
static INSTALLED: AtomicBool = AtomicBool::new(false);
static REPORTER_LIFECYCLE: OnceLock<Mutex<()>> = OnceLock::new();

fn records() -> &'static ArrayQueue<NativeEventRecord> {
    RECORDS.get_or_init(|| ArrayQueue::new(RECORD_RING_CAPACITY))
}

fn lifecycle_slot() -> &'static Mutex<()> {
    REPORTER_LIFECYCLE.get_or_init(|| Mutex::new(()))
}

/// Copy-and-push only. Nothing here locks, allocates, blocks, or converts.
///
/// The `catch_unwind` stays: unwinding across the FFI boundary is undefined
/// behavior, and while nothing inside can panic today, "nothing can panic"
/// is not a property the compiler checks.
unsafe fn record_raw_event(event: *const RawRuntimeEvent) {
    let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        // SAFETY: the reporter ABI contract guarantees `event` is null or
        // points at a `RuntimeEventV1` valid for this call.
        match unsafe { NativeEventRecord::from_raw_ptr(event) } {
            Ok(record) => {
                if records().push(record).is_err() {
                    DROPPED.fetch_add(1, Ordering::Relaxed);
                }
            }
            Err(_) => {
                REJECTED.fetch_add(1, Ordering::Relaxed);
            }
        }
    }));
}

unsafe extern "C" fn runtime_reporter_trampoline(
    _user_data: *mut c_void,
    event: *const RuntimeEventV1,
) {
    // SAFETY: compile-time assertions above enforce identical layout between `RuntimeEventV1`
    // and `SkippyRuntimeEventV1` (`RawRuntimeEvent`).
    unsafe { record_raw_event(event.cast::<RawRuntimeEvent>()) };
}

/// Take up to `max` buffered records, oldest first, appending to `out`.
/// Returns how many were taken.
///
/// Called by the consumer, never by a native thread. Expanding a record
/// into an owned `RuntimeEvent` -- which allocates -- is
/// [`NativeEventRecord::to_event`]'s job and equally the consumer's.
pub fn drain_runtime_events(out: &mut Vec<NativeEventRecord>, max: usize) -> usize {
    let mut taken = 0;
    while taken < max {
        let Some(record) = records().pop() else {
            break;
        };
        out.push(record);
        taken += 1;
    }
    taken
}

/// Records dropped because the ring was full when a native thread pushed.
/// Monotonic for the life of the process.
#[must_use]
pub fn dropped_runtime_events() -> u64 {
    DROPPED.load(Ordering::Relaxed)
}

/// Events refused at the callback boundary (null, short struct, wrong ABI
/// version, oversized detail). Monotonic for the life of the process.
#[must_use]
pub fn rejected_runtime_events() -> u64 {
    REJECTED.load(Ordering::Relaxed)
}

/// Records currently buffered for the consumer.
#[must_use]
pub fn buffered_runtime_events() -> usize {
    records().len()
}

/// Test seam: deliver `event` through the real trampoline.
///
/// Exists so the two properties that actually matter about this boundary
/// can be asserted from an integration test with its own global allocator:
/// that a callback never waits on a consumer, and that it never allocates.
/// Neither can be observed through the public API, because the trampoline
/// is only ever called by native code.
///
/// # Safety
///
/// Same contract as the native reporter callback: `event` must be null or
/// point to a valid `RuntimeEventV1` for the duration of the call.
#[doc(hidden)]
pub unsafe fn deliver_runtime_event_for_test(event: *const RuntimeEventV1) {
    unsafe { runtime_reporter_trampoline(std::ptr::null_mut(), event) };
}

type SetCallbackFn = unsafe fn(skippy::RuntimeEventCallback, *mut c_void);
type ClearCallbackFn = fn();

/// Installs the runtime-scoped (process-global) event reporter, gated on the
/// probed `runtime_event_reporter` family. Returns `false` without touching
/// native state when the family is unavailable or a symbol failed to
/// resolve, so a caller can fall back cleanly on an older runtime.
pub fn install_runtime_event_reporter() -> bool {
    install_runtime_event_reporter_for(&probe_capabilities())
}

fn install_runtime_event_reporter_for(capabilities: &CapabilityReport) -> bool {
    if !capabilities.family_confirmed(FEATURE_RUNTIME_EVENT_REPORTER)
        || !skippy::runtime_events_supported()
    {
        return false;
    }

    install_runtime_event_reporter_with_setter(skippy::set_runtime_event_callback)
}

fn install_runtime_event_reporter_with_setter(set_fn: SetCallbackFn) -> bool {
    // Serialize install against clear. The native setter may wait for
    // in-flight callbacks to return, which is precisely why the trampoline
    // must not take this lock: a callback blocking here while the setter
    // waits for that callback would deadlock.
    let _lifecycle = lifecycle_slot()
        .lock()
        .unwrap_or_else(PoisonError::into_inner);
    // Make sure the ring exists before any callback can fire, so the
    // trampoline's `get_or_init` is never the first one.
    let _ = records();

    // SAFETY: `runtime_reporter_trampoline` is lock-free, never allocates, catches panics, and
    // takes `(user_data, event)` per `llama_runtime_event_cb`.
    unsafe { set_fn(Some(runtime_reporter_trampoline), std::ptr::null_mut()) };
    INSTALLED.store(true, Ordering::Release);
    true
}

/// Whether the process-global reporter is currently installed. A confirmed
/// capability bit alone does not mean structured events are flowing: the
/// native setter can still refuse the reporter.
#[must_use]
pub fn runtime_event_reporter_installed() -> bool {
    INSTALLED.load(Ordering::Acquire)
}

/// Clears the runtime-scoped event reporter. Blocks (via the native
/// Wait for callbacks via `llama_clear_runtime_event_callback` quiescence until every
/// in-flight callback has returned, so no callback is still running when
/// this returns. A no-op when nothing was installed.
///
/// Records already in the ring are deliberately left there: they describe
/// things that genuinely happened, and a consumer draining after teardown
/// should still see them.
pub fn clear_runtime_event_reporter() {
    // Dynamic symbol lookup requires a loaded runtime; the guard keeps this
    // public cleanup function a safe no-op before dynamic startup.
    let clear_fn: Option<ClearCallbackFn> =
        if skippy_ffi::native_runtime_loaded() && skippy::runtime_events_supported() {
            Some(skippy::clear_runtime_event_callback)
        } else {
            None
        };
    clear_runtime_event_reporter_with_clearer(clear_fn);
}

fn clear_runtime_event_reporter_with_clearer(clear_fn: Option<ClearCallbackFn>) {
    let _lifecycle = lifecycle_slot()
        .lock()
        .unwrap_or_else(PoisonError::into_inner);
    if let Some(clear_fn) = clear_fn {
        clear_fn();
    }
    INSTALLED.store(false, Ordering::Release);
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::runtime_events::INLINE_DETAIL_BYTES;

    use skippy_ffi::SkippyRuntimeEventV1 as RawRuntimeEvent;
    use skippy_ffi::{
        RUNTIME_EVENT_CATEGORY_MODEL_OPEN, RUNTIME_EVENT_EMITTER_WORKER_THREAD,
        RUNTIME_EVENT_FAILURE_NONE, RUNTIME_EVENT_KIND_MODEL_OPEN_STARTED,
        RUNTIME_EVENT_PROGRESS_UNIT_NONE,
    };

    static TEST_LOCK: Mutex<()> = Mutex::new(());

    fn test_guard() -> std::sync::MutexGuard<'static, ()> {
        TEST_LOCK.lock().unwrap_or_else(PoisonError::into_inner)
    }

    fn raw_event() -> RawRuntimeEvent {
        RawRuntimeEvent {
            abi_version: 1,
            struct_size: mem::size_of::<RawRuntimeEvent>() as u32,
            category: RUNTIME_EVENT_CATEGORY_MODEL_OPEN,
            kind: RUNTIME_EVENT_KIND_MODEL_OPEN_STARTED,
            emitter: RUNTIME_EVENT_EMITTER_WORKER_THREAD,
            reserved0: 0,
            sequence: 1,
            timestamp_mono_ns: 1,
            model_id: 1,
            stage_id: 0,
            session_id: 0,
            progress_current: 0,
            progress_total: 0,
            progress_unit: RUNTIME_EVENT_PROGRESS_UNIT_NONE,
            failure_code: RUNTIME_EVENT_FAILURE_NONE,
            status: skippy_ffi::Status::Ok as i32,
            reserved1: 0,
            detail_ptr: std::ptr::null(),
            detail_len: 0,
            numeric_summary_0: 0,
            numeric_summary_1: 0,
            numeric_summary_2: 0,
            numeric_summary_3: 0,
        }
    }

    unsafe fn successful_setter(_cb: skippy::RuntimeEventCallback, _user_data: *mut c_void) {}

    fn observing_clearer() {
        let event = raw_event();
        unsafe { record_raw_event(&event) };
    }

    /// Empty the process-global ring so a test measures only its own
    /// pushes. The ring outlives any single test, unlike the per-test
    /// sink it replaced.
    fn drain_all() -> Vec<NativeEventRecord> {
        let mut out = Vec::new();
        drain_runtime_events(&mut out, usize::MAX);
        out
    }

    #[test]
    fn install_returns_false_without_a_confirmed_family() {
        let _test_guard = test_guard();
        // Install must refuse cleanly on an unconfirmed family rather than
        // dereference an absent native symbol. The report is the probe's
        // no-runtime answer, built here because a lib test that loads a
        // runtime through `test_support` confirms the family process-wide.
        assert!(!install_runtime_event_reporter_for(
            &CapabilityReport::default()
        ));
    }

    #[test]
    fn clear_is_a_safe_no_op_when_nothing_was_installed() {
        let _test_guard = test_guard();
        clear_runtime_event_reporter();
    }

    /// The callback's whole job: the raw event arrives in the ring as a
    /// record, field for field, with no conversion done on the calling
    /// thread.
    #[test]
    fn the_trampoline_copies_a_raw_event_into_the_ring() {
        let _test_guard = test_guard();
        let _ = drain_all();

        let event = raw_event();
        unsafe { record_raw_event(&event) };

        let records = drain_all();
        assert_eq!(records.len(), 1);
        let record = records[0];
        assert_eq!(record.sequence, event.sequence);
        assert_eq!(record.model_id, event.model_id);
        assert_eq!(record.session_id, event.session_id);
        assert_eq!(record.kind, event.kind);
        assert_eq!(record.category, event.category);
        assert_eq!(record.status as i32, event.status);
        assert!(!record.detail_truncated);
    }

    /// A null pointer, and a `struct_size` that does not cover the base
    /// layout, are both refused without reading any other field.
    #[test]
    fn a_malformed_event_is_refused_rather_than_queued() {
        let _test_guard = test_guard();
        let _ = drain_all();

        unsafe { record_raw_event(std::ptr::null()) };

        let mut undersized = raw_event();
        undersized.struct_size = 8;
        unsafe { record_raw_event(&undersized) };

        assert!(drain_all().is_empty());
    }

    /// Every refused event is counted, including a wrong ABI version, and
    /// none of them is counted as a drop.
    #[test]
    fn the_global_reporter_counts_rejected_records() {
        let _test_guard = test_guard();
        let _ = drain_all();
        let rejected_before = rejected_runtime_events();
        let dropped_before = dropped_runtime_events();

        let mut wrong_abi = raw_event();
        wrong_abi.abi_version = 2;
        let mut undersized = raw_event();
        undersized.struct_size = 8;
        unsafe {
            record_raw_event(std::ptr::null());
            record_raw_event(&undersized);
            record_raw_event(&wrong_abi);
        }

        assert_eq!(rejected_runtime_events(), rejected_before + 3);
        assert_eq!(dropped_runtime_events(), dropped_before);
        assert!(drain_all().is_empty());
    }

    /// Detail longer than the inline budget is truncated and SAID to be
    /// truncated. The previous path copied the whole allocation on the
    /// callback thread and let the consumer bound it silently, so a
    /// consumer could not tell a short detail from a clipped one.
    #[test]
    fn oversized_detail_is_truncated_and_flagged() {
        let _test_guard = test_guard();
        let _ = drain_all();

        let detail = vec![b'x'; INLINE_DETAIL_BYTES * 3];
        let mut event = raw_event();
        event.detail_ptr = detail.as_ptr().cast();
        event.detail_len = detail.len() as u64;
        unsafe { record_raw_event(&event) };

        let records = drain_all();
        assert_eq!(records.len(), 1);
        assert!(records[0].detail_truncated);
        assert_eq!(records[0].detail().len(), INLINE_DETAIL_BYTES);
        assert!(records[0].detail().iter().all(|byte| *byte == b'x'));
    }

    /// Detail that fits is carried whole, with the flag clear.
    #[test]
    fn detail_that_fits_is_carried_whole() {
        let _test_guard = test_guard();
        let _ = drain_all();

        let detail = b"native detail".to_vec();
        let mut event = raw_event();
        event.detail_ptr = detail.as_ptr().cast();
        event.detail_len = detail.len() as u64;
        unsafe { record_raw_event(&event) };

        let records = drain_all();
        assert_eq!(records.len(), 1);
        assert!(!records[0].detail_truncated);
        assert_eq!(records[0].detail(), detail.as_slice());
    }

    /// A full ring drops and counts rather than making the calling thread
    /// wait, and draining restores capacity.
    ///
    /// Waiting is the one thing this boundary must never do: the caller is
    /// a native worker thread in the middle of real work.
    #[test]
    fn a_full_ring_drops_and_counts_instead_of_blocking() {
        let _test_guard = test_guard();
        let _ = drain_all();
        let before = dropped_runtime_events();

        let event = raw_event();
        for _ in 0..RECORD_RING_CAPACITY {
            unsafe { record_raw_event(&event) };
        }
        assert_eq!(buffered_runtime_events(), RECORD_RING_CAPACITY);
        assert_eq!(
            dropped_runtime_events(),
            before,
            "the ring was not yet full"
        );

        unsafe { record_raw_event(&event) };
        assert_eq!(
            dropped_runtime_events(),
            before + 1,
            "a push into a full ring must be counted, not silently lost"
        );

        assert_eq!(drain_all().len(), RECORD_RING_CAPACITY);
        unsafe { record_raw_event(&event) };
        assert_eq!(
            buffered_runtime_events(),
            1,
            "draining must restore capacity rather than leaving the ring wedged"
        );
        let _ = drain_all();
    }

    /// `drain_runtime_events` honors its bound and preserves push order.
    #[test]
    fn draining_is_bounded_and_ordered() {
        let _test_guard = test_guard();
        let _ = drain_all();

        for sequence in 0..5u64 {
            let mut event = raw_event();
            event.sequence = sequence;
            unsafe { record_raw_event(&event) };
        }

        let mut first = Vec::new();
        assert_eq!(drain_runtime_events(&mut first, 2), 2);
        assert_eq!(
            first
                .iter()
                .map(|record| record.sequence)
                .collect::<Vec<_>>(),
            vec![0, 1]
        );

        let rest = drain_all();
        assert_eq!(
            rest.iter()
                .map(|record| record.sequence)
                .collect::<Vec<_>>(),
            vec![2, 3, 4]
        );
    }

    /// Install updates installed state cleanly.
    #[test]
    fn install_reports_the_native_setters_verdict() {
        let _test_guard = test_guard();
        assert!(install_runtime_event_reporter_with_setter(
            successful_setter
        ));
        assert!(runtime_event_reporter_installed());
        clear_runtime_event_reporter_with_clearer(None);
        assert!(!runtime_event_reporter_installed());
    }

    /// A callback firing while the native clear call is still running is
    /// still served: the trampoline takes no lock the clear path holds, so
    /// it can neither deadlock nor lose the record.
    ///
    /// With a sink this is the delicate case -- the sink must be kept alive
    /// across a native call that is itself waiting for callbacks to
    /// return. The ring has no such lifetime to manage.
    #[test]
    fn a_callback_during_native_clear_is_still_recorded() {
        let _test_guard = test_guard();
        let _ = drain_all();
        assert!(install_runtime_event_reporter_with_setter(
            successful_setter
        ));

        clear_runtime_event_reporter_with_clearer(Some(observing_clearer));

        assert_eq!(
            drain_all().len(),
            1,
            "the callback the clearer raised must have reached the ring"
        );
        assert!(!runtime_event_reporter_installed());
    }

    /// Expanding a record into the owned wire type round-trips every field
    /// the callback copied.
    #[test]
    fn a_record_expands_back_into_the_owned_event() {
        let _test_guard = test_guard();
        let _ = drain_all();

        let detail = b"round trip".to_vec();
        let mut raw = raw_event();
        raw.detail_ptr = detail.as_ptr().cast();
        raw.detail_len = detail.len() as u64;
        unsafe { record_raw_event(&raw) };

        let records = drain_all();
        let event = records[0].to_event();
        assert_eq!(event.sequence, raw.sequence);
        assert_eq!(event.model_id, raw.model_id);
        assert_eq!(event.session_id, raw.session_id);
        assert_eq!(event.detail_bytes, detail);
        assert_eq!(event.abi_version, raw.abi_version);
    }
}
