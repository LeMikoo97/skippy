//! Stateful draft execution and lane state for a compiled DFlash profile.

use std::collections::{HashSet, VecDeque};
use std::fs::File;
#[cfg(not(feature = "ane-scheduler"))]
use std::ops::{Deref, DerefMut};
use std::path::Path;
#[cfg(not(feature = "ane-scheduler"))]
use std::ptr::{self, NonNull};
use std::sync::Arc;
#[cfg(not(feature = "ane-scheduler"))]
use std::sync::atomic::AtomicPtr;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
#[cfg(any(test, not(feature = "ane-scheduler")))]
use std::sync::{Condvar, Mutex};
use std::time::{Duration, Instant};

use anyhow::{Context, Result, anyhow, bail};
use half::f16;
use memmap2::Mmap;
use serde::Deserialize;
#[cfg(feature = "ane-scheduler")]
use skippy_ane_scheduler::ane_scheduler::{
    AneAssignment, AneCostUnits, AneGrant, AneModelKey, AnePool, AnePriority, AneRequest,
    AneScheduleError, AneScheduler, AneWorkload, RunnerAffinity,
};

use super::gguf_rows::{GgufOutputHeadProjector, GgufRowMatrix, OutputHeadProjector};
use super::profile::DFlashProfile;
use super::types::{BucketRows, ContextSize, LaneGeneration};
use crate::AnePoolConfig;
#[cfg(test)]
use crate::AneRunnerPoolCapacity;

#[path = "coreml.rs"]
mod coreml;

#[cfg(any(test, feature = "test-support"))]
use coreml::{BatchedMockOutputs, MockCoreMlModels};
use coreml::{
    BatchedProposeInputs, BucketIndex, CoreMlExecScratch, CoreMlLaneState, CoreMlModels,
    FeaturesLayout, IngestInputs, OutputKind, PredictOutput, ProposeBucketSpec, ProposeInputs,
};

const MAX_RECYCLED_FEATURE_ROWS: usize = 64;

/// Finite negative attention mask bias in FP16 (`-1e4`), avoiding `f16::MIN`
/// (`-65504`) which overflows to `-Inf` when added to negative QK logits.
const ATTENTION_MASK_NEG_INF_F16: f16 = f16::from_f32_const(-1e4);

#[cfg(feature = "ane-scheduler")]
fn ane_model_key_for_package(
    model: &Path,
    layers: usize,
    width: usize,
    context: usize,
    max_bucket_rows: usize,
) -> AneModelKey {
    let canonical = std::fs::canonicalize(model).unwrap_or_else(|_| model.to_path_buf());
    let path_bytes = canonical.as_os_str().as_encoded_bytes();
    let mut key_bytes = Vec::with_capacity(8 + path_bytes.len() + 32);
    key_bytes.extend_from_slice(&(path_bytes.len() as u64).to_le_bytes());
    key_bytes.extend_from_slice(path_bytes);
    for dim in [layers, width, context, max_bucket_rows] {
        key_bytes.extend_from_slice(&(dim as u64).to_le_bytes());
    }
    AneModelKey::from_bytes(&key_bytes)
}

struct FeatureRow {
    position: i32,
    values: Vec<f16>,
}

struct PendingFeatureQueue {
    rows: VecDeque<FeatureRow>,
    recycled: Vec<Vec<f16>>,
}

impl PendingFeatureQueue {
    fn new() -> Self {
        Self {
            rows: VecDeque::new(),
            recycled: Vec::new(),
        }
    }

    fn len(&self) -> usize {
        self.rows.len()
    }

    fn get(&self, index: usize) -> Option<&FeatureRow> {
        self.rows.get(index)
    }

    #[cfg(test)]
    fn is_empty(&self) -> bool {
        self.rows.is_empty()
    }

    #[cfg(test)]
    fn iter(&self) -> std::collections::vec_deque::Iter<'_, FeatureRow> {
        self.rows.iter()
    }

    #[cfg(test)]
    fn front(&self) -> Option<&FeatureRow> {
        self.rows.front()
    }

    #[cfg(test)]
    fn back(&self) -> Option<&FeatureRow> {
        self.rows.back()
    }

    fn iter_prefix(&self, count: usize) -> impl Iterator<Item = &FeatureRow> {
        self.rows.iter().take(count)
    }

    fn recycle(recycled: &mut Vec<Vec<f16>>, values: Vec<f16>) {
        if recycled.len() < MAX_RECYCLED_FEATURE_ROWS {
            recycled.push(values);
        }
    }

    fn push_f32_row(&mut self, position: i32, values: &[f32], context: usize) {
        if context == 0 {
            return;
        }
        let mut buf = if self.rows.len() >= context {
            self.rows
                .pop_front()
                .map(|row| row.values)
                .unwrap_or_else(|| Vec::with_capacity(values.len()))
        } else {
            self.recycled
                .pop()
                .unwrap_or_else(|| Vec::with_capacity(values.len()))
        };
        buf.clear();
        buf.extend(values.iter().map(|&value| f16::from_f32(value)));
        self.rows.push_back(FeatureRow {
            position,
            values: buf,
        });
        while self.rows.len() > context {
            if let Some(dropped) = self.rows.pop_front() {
                Self::recycle(&mut self.recycled, dropped.values);
            }
        }
    }

    fn consume_front(&mut self, count: usize) {
        let take = count.min(self.rows.len());
        for row in self.rows.drain(..take) {
            Self::recycle(&mut self.recycled, row.values);
        }
    }

    fn clear(&mut self) {
        for row in self.rows.drain(..) {
            Self::recycle(&mut self.recycled, row.values);
        }
    }

    fn retain(&mut self, mut keep: impl FnMut(&FeatureRow) -> bool) {
        let mut i = 0;
        while i < self.rows.len() {
            if keep(&self.rows[i]) {
                i += 1;
            } else if let Some(removed) = self.rows.remove(i) {
                Self::recycle(&mut self.recycled, removed.values);
            }
        }
    }
}

#[cfg(test)]
impl std::ops::Index<usize> for PendingFeatureQueue {
    type Output = FeatureRow;

    fn index(&self, index: usize) -> &Self::Output {
        &self.rows[index]
    }
}

struct WaiterGuard<'a>(&'a AtomicUsize);

impl<'a> WaiterGuard<'a> {
    fn enter(waiters: &'a AtomicUsize) -> Self {
        waiters.fetch_add(1, Ordering::SeqCst);
        Self(waiters)
    }
}

impl Drop for WaiterGuard<'_> {
    fn drop(&mut self) {
        self.0.fetch_sub(1, Ordering::SeqCst);
    }
}

#[cfg(not(feature = "ane-scheduler"))]
struct DirectExecSlot<T: Send> {
    ptr: AtomicPtr<T>,
    waiters: AtomicUsize,
    wait_lock: Mutex<()>,
    wait_cv: Condvar,
}

#[cfg(not(feature = "ane-scheduler"))]
// SAFETY: `ptr` uniquely owns a heap-allocated `T: Send` when non-null and grants
// `&mut T` to at most one `DirectExecCheckout` at a time.
unsafe impl<T: Send> Send for DirectExecSlot<T> {}

#[cfg(not(feature = "ane-scheduler"))]
// SAFETY: Concurrent callers claim `ptr` via `swap(null_mut(), SeqCst)` and coordinate
// wait/wake via `waiters`, `wait_lock`, and `wait_cv` with `SeqCst` ordering.
unsafe impl<T: Send> Sync for DirectExecSlot<T> {}

#[cfg(not(feature = "ane-scheduler"))]
struct DirectExecCheckout<'a, T: Send> {
    slot: &'a DirectExecSlot<T>,
    ptr: NonNull<T>,
}

#[cfg(not(feature = "ane-scheduler"))]
impl<T: Send> Deref for DirectExecCheckout<'_, T> {
    type Target = T;

    fn deref(&self) -> &Self::Target {
        // SAFETY: `ptr` was atomically taken from `slot.ptr`, giving exclusive access.
        unsafe { self.ptr.as_ref() }
    }
}

#[cfg(not(feature = "ane-scheduler"))]
impl<T: Send> DerefMut for DirectExecCheckout<'_, T> {
    fn deref_mut(&mut self) -> &mut Self::Target {
        // SAFETY: `ptr` was atomically taken from `slot.ptr` and `&mut self` is unique.
        unsafe { self.ptr.as_mut() }
    }
}

#[cfg(not(feature = "ane-scheduler"))]
impl<T: Send> Drop for DirectExecCheckout<'_, T> {
    fn drop(&mut self) {
        self.slot.ptr.store(self.ptr.as_ptr(), Ordering::SeqCst);
        if self.slot.waiters.load(Ordering::SeqCst) > 0 {
            let _guard = self
                .slot
                .wait_lock
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            self.slot.wait_cv.notify_one();
        }
    }
}

#[cfg(not(feature = "ane-scheduler"))]
impl<T: Send> DirectExecSlot<T> {
    fn new(value: T) -> Self {
        Self {
            ptr: AtomicPtr::new(Box::into_raw(Box::new(value))),
            waiters: AtomicUsize::new(0),
            wait_lock: Mutex::new(()),
            wait_cv: Condvar::new(),
        }
    }

    fn try_checkout(&self) -> Option<DirectExecCheckout<'_, T>> {
        NonNull::new(self.ptr.swap(ptr::null_mut(), Ordering::SeqCst))
            .map(|ptr| DirectExecCheckout { slot: self, ptr })
    }

    fn checkout(&self) -> DirectExecCheckout<'_, T> {
        if let Some(checkout) = self.try_checkout() {
            return checkout;
        }
        let _waiter = WaiterGuard::enter(&self.waiters);
        let mut guard = self
            .wait_lock
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let ptr = loop {
            if let Some(ptr) = NonNull::new(self.ptr.swap(ptr::null_mut(), Ordering::SeqCst)) {
                break ptr;
            }
            guard = self
                .wait_cv
                .wait(guard)
                .unwrap_or_else(|poisoned| poisoned.into_inner());
        };
        drop(guard);
        DirectExecCheckout { slot: self, ptr }
    }
}

#[cfg(not(feature = "ane-scheduler"))]
struct DirectExecPool<T: Send> {
    slots: Vec<DirectExecSlot<T>>,
    next: AtomicUsize,
}

#[cfg(not(feature = "ane-scheduler"))]
impl<T: Send> DirectExecPool<T> {
    fn new(values: Vec<T>) -> Self {
        Self {
            slots: values.into_iter().map(DirectExecSlot::new).collect(),
            next: AtomicUsize::new(0),
        }
    }

    fn checkout(&self) -> DirectExecCheckout<'_, T> {
        let start = self.next.fetch_add(1, Ordering::Relaxed) % self.slots.len();
        for offset in 0..self.slots.len() {
            let idx = (start + offset) % self.slots.len();
            if let Some(checkout) = self.slots[idx].try_checkout() {
                return checkout;
            }
        }
        self.slots[start].checkout()
    }
}

#[cfg(not(feature = "ane-scheduler"))]
impl<T: Send> Drop for DirectExecSlot<T> {
    fn drop(&mut self) {
        let ptr = std::mem::replace(self.ptr.get_mut(), ptr::null_mut());
        if !ptr.is_null() {
            // SAFETY: `ptr` was allocated with `Box::into_raw` in `DirectExecSlot::new`
            // and is non-null once no `DirectExecCheckout` borrows `self`.
            unsafe { drop(Box::from_raw(ptr)) };
        }
    }
}

struct AneLane {
    pending: PendingFeatureQueue,
    slots: Vec<Option<i32>>,
    coreml_state: CoreMlLaneState,
    state_dirty: bool,
}

mod lane_slots {
    use std::ops::{Deref, DerefMut};
    use std::ptr::{self, NonNull};
    use std::sync::atomic::{AtomicBool, AtomicI32, AtomicPtr, AtomicUsize, Ordering};
    use std::sync::{Condvar, Mutex};

    #[cfg(feature = "ane-scheduler")]
    use skippy_ane_scheduler::ane_scheduler::RunnerAffinity;

    use super::super::types::{AtomicLaneGeneration, LaneGeneration};
    use super::coreml::{CoreMlLaneState, CoreMlModels};
    use super::{AneLane, PendingFeatureQueue, WaiterGuard, clear_lane, truncate_lane};

    struct LaneSlot {
        ptr: AtomicPtr<AneLane>,
        generation: AtomicLaneGeneration,
        pending_clear: AtomicBool,
        pending_truncate: AtomicI32,
        waiters: AtomicUsize,
        wait_lock: Mutex<()>,
        wait_cv: Condvar,
    }

    // SAFETY: `ptr` uniquely owns one heap-allocated `AneLane` when non-null and grants
    // `&mut AneLane` to at most one caller at a time.
    unsafe impl Send for LaneSlot {}

    // SAFETY: Concurrent callers claim `ptr` atomically, coordinate wait/wake with
    // `waiters`/`wait_lock`/`wait_cv`, and coalesce non-blocking clears/truncates via
    // atomic pending flags drained on checkout/drop.
    unsafe impl Sync for LaneSlot {}

    pub(super) struct CheckedOutLane<'a> {
        slot: &'a LaneSlot,
        coreml: &'a CoreMlModels,
        ptr: NonNull<AneLane>,
    }

    impl Deref for CheckedOutLane<'_> {
        type Target = AneLane;

        fn deref(&self) -> &Self::Target {
            // SAFETY: `ptr` was atomically taken from `slot.ptr`, giving exclusive access.
            unsafe { self.ptr.as_ref() }
        }
    }

    impl DerefMut for CheckedOutLane<'_> {
        fn deref_mut(&mut self) -> &mut Self::Target {
            // SAFETY: `ptr` was atomically taken from `slot.ptr` and `&mut self` is unique.
            unsafe { self.ptr.as_mut() }
        }
    }

    impl Drop for CheckedOutLane<'_> {
        fn drop(&mut self) {
            struct NotifyWaiters<'a>(&'a LaneSlot);

            impl Drop for NotifyWaiters<'_> {
                fn drop(&mut self) {
                    if self.0.waiters.load(Ordering::SeqCst) > 0 {
                        let _guard = self
                            .0
                            .wait_lock
                            .lock()
                            .unwrap_or_else(|poisoned| poisoned.into_inner());
                        self.0.wait_cv.notify_all();
                    }
                }
            }

            let _notify = NotifyWaiters(self.slot);
            // Preserve Dekker ordering: store `ptr` with `SeqCst` before draining or
            // reading `waiters` in `NotifyWaiters`.
            self.slot.ptr.store(self.ptr.as_ptr(), Ordering::SeqCst);
            if std::thread::panicking() {
                let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    self.slot.drain_pending(self.coreml);
                }));
            } else {
                self.slot.drain_pending(self.coreml);
            }
        }
    }

    impl LaneSlot {
        fn new(lane: AneLane) -> Self {
            Self {
                ptr: AtomicPtr::new(Box::into_raw(Box::new(lane))),
                generation: AtomicLaneGeneration::new(LaneGeneration::ZERO),
                pending_clear: AtomicBool::new(false),
                pending_truncate: AtomicI32::new(i32::MAX),
                waiters: AtomicUsize::new(0),
                wait_lock: Mutex::new(()),
                wait_cv: Condvar::new(),
            }
        }

        fn generation(&self) -> LaneGeneration {
            self.generation.load(Ordering::Acquire)
        }

        fn bump_generation(&self) {
            self.generation.fetch_next(Ordering::AcqRel);
        }

        fn has_pending(&self) -> bool {
            self.pending_clear.load(Ordering::SeqCst)
                || self.pending_truncate.load(Ordering::SeqCst) < i32::MAX
        }

        fn apply_pending(&self, lane: &mut AneLane, coreml: &CoreMlModels) {
            if !self.has_pending() {
                return;
            }
            let (clear, truncate_pos) = {
                let _guard = self
                    .wait_lock
                    .lock()
                    .unwrap_or_else(|poisoned| poisoned.into_inner());
                let clear = self.pending_clear.swap(false, Ordering::AcqRel);
                let truncate_pos = self.pending_truncate.swap(i32::MAX, Ordering::AcqRel);
                (clear, truncate_pos)
            };
            if clear {
                clear_lane(lane, coreml);
            } else if truncate_pos < i32::MAX {
                truncate_lane(lane, truncate_pos);
            }
        }

        fn try_checkout<'a>(&'a self, coreml: &'a CoreMlModels) -> Option<CheckedOutLane<'a>> {
            let ptr = NonNull::new(self.ptr.swap(ptr::null_mut(), Ordering::AcqRel))?;
            let mut checked_out = CheckedOutLane {
                slot: self,
                coreml,
                ptr,
            };
            self.apply_pending(&mut checked_out, coreml);
            Some(checked_out)
        }

        fn checkout_blocking<'a>(&'a self, coreml: &'a CoreMlModels) -> CheckedOutLane<'a> {
            if let Some(checked_out) = self.try_checkout(coreml) {
                return checked_out;
            }
            let _waiter = WaiterGuard::enter(&self.waiters);
            let mut guard = self
                .wait_lock
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            let ptr = loop {
                if let Some(ptr) = NonNull::new(self.ptr.swap(ptr::null_mut(), Ordering::SeqCst)) {
                    break ptr;
                }
                guard = self
                    .wait_cv
                    .wait(guard)
                    .unwrap_or_else(|poisoned| poisoned.into_inner());
            };
            drop(guard);
            let mut checked_out = CheckedOutLane {
                slot: self,
                coreml,
                ptr,
            };
            self.apply_pending(&mut checked_out, coreml);
            checked_out
        }

        fn drain_pending(&self, coreml: &CoreMlModels) {
            struct PtrGuard<'a> {
                slot: &'a LaneSlot,
                ptr: NonNull<AneLane>,
            }

            impl Drop for PtrGuard<'_> {
                fn drop(&mut self) {
                    self.slot.ptr.store(self.ptr.as_ptr(), Ordering::SeqCst);
                }
            }

            while self.has_pending() {
                let Some(ptr) = NonNull::new(self.ptr.swap(ptr::null_mut(), Ordering::AcqRel))
                else {
                    return;
                };
                let mut guard = PtrGuard { slot: self, ptr };
                // SAFETY: `ptr` was atomically taken from `self.ptr`, giving exclusive access.
                unsafe { self.apply_pending(guard.ptr.as_mut(), coreml) };
                drop(guard);
            }
        }

        fn truncate(&self, position: i32, coreml: &CoreMlModels) {
            {
                let _guard = self
                    .wait_lock
                    .lock()
                    .unwrap_or_else(|poisoned| poisoned.into_inner());
                self.pending_truncate.fetch_min(position, Ordering::SeqCst);
                self.generation.fetch_next(Ordering::SeqCst);
            }
            drop(self.try_checkout(coreml));
        }

        fn clear(&self, coreml: &CoreMlModels) {
            {
                let _guard = self
                    .wait_lock
                    .lock()
                    .unwrap_or_else(|poisoned| poisoned.into_inner());
                self.pending_clear.store(true, Ordering::SeqCst);
                self.generation.fetch_next(Ordering::SeqCst);
            }
            drop(self.try_checkout(coreml));
        }

        fn clear_if_generation(&self, expected: LaneGeneration, coreml: &CoreMlModels) {
            if self.generation() != expected {
                return;
            }
            let mut lane = self.checkout_blocking(coreml);
            {
                let _guard = self
                    .wait_lock
                    .lock()
                    .unwrap_or_else(|poisoned| poisoned.into_inner());
                if self
                    .generation
                    .compare_exchange(
                        expected,
                        expected.next(),
                        Ordering::AcqRel,
                        Ordering::Acquire,
                    )
                    .is_err()
                {
                    return;
                }
            }
            clear_lane(&mut lane, coreml);
        }

        fn reclaim(&mut self) {
            let ptr = std::mem::replace(self.ptr.get_mut(), ptr::null_mut());
            if !ptr.is_null() {
                // SAFETY: `ptr` was allocated with `Box::into_raw` in `LaneSlot::new` and is
                // non-null once no `CheckedOutLane` borrows `self`.
                unsafe { drop(Box::from_raw(ptr)) };
            }
        }
    }

    /// Validated zero-based index into a [`LaneSlots`] table.
    #[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
    pub(super) struct LaneIndex(usize);

    impl LaneIndex {
        pub(super) const fn get(self) -> usize {
            self.0
        }
    }

    /// Strictly ascending, deduplicated batch of lane-bound items ready for
    /// deadlock-free multi-lane checkout and deterministic runner affinity.
    pub(super) struct OrderedLaneBatch<T> {
        items: Vec<(LaneIndex, T)>,
        #[cfg(feature = "ane-scheduler")]
        affinity: RunnerAffinity,
    }

    impl<T> OrderedLaneBatch<T> {
        /// Sorts `items` by ascending lane index and splits duplicate lanes into
        /// overflow before any [`LaneSlot`] is acquired.
        pub(super) fn partition(
            items: Vec<T>,
            lane_of: impl Fn(&T) -> LaneIndex,
        ) -> (Self, Vec<T>) {
            let mut keyed: Vec<(LaneIndex, T)> = items
                .into_iter()
                .map(|item| (lane_of(&item), item))
                .collect();
            keyed.sort_by_key(|(lane_idx, _)| *lane_idx);

            let mut unique: Vec<(LaneIndex, T)> = Vec::with_capacity(keyed.len());
            let mut overflow: Vec<T> = Vec::new();
            for (lane_idx, item) in keyed {
                if unique.last().is_some_and(|(prev, _)| *prev == lane_idx) {
                    overflow.push(item);
                } else {
                    unique.push((lane_idx, item));
                }
            }

            #[cfg(feature = "ane-scheduler")]
            let affinity = {
                let mut stack = [0usize; 16];
                if unique.len() <= stack.len() {
                    for (dst, (lane_idx, _)) in stack.iter_mut().zip(&unique) {
                        *dst = lane_idx.get();
                    }
                    RunnerAffinity::from_lanes(&stack[..unique.len()])
                } else {
                    let lanes: Vec<usize> =
                        unique.iter().map(|(lane_idx, _)| lane_idx.get()).collect();
                    RunnerAffinity::from_lanes(&lanes)
                }
            };

            (
                Self {
                    items: unique,
                    #[cfg(feature = "ane-scheduler")]
                    affinity,
                },
                overflow,
            )
        }

        pub(super) fn len(&self) -> usize {
            self.items.len()
        }

        #[cfg(feature = "ane-scheduler")]
        pub(super) fn affinity(&self) -> RunnerAffinity {
            self.affinity
        }

        #[cfg(feature = "ane-scheduler")]
        pub(super) fn items(&self) -> impl Iterator<Item = &T> {
            self.items.iter().map(|(_, item)| item)
        }

        #[cfg(feature = "ane-scheduler")]
        pub(super) fn into_items(self) -> Vec<T> {
            self.items.into_iter().map(|(_, item)| item).collect()
        }
    }

    /// Multi-lane checkout acquired in strictly ascending `lane_idx` order.
    pub(super) struct OrderedLaneCheckout<'a, T> {
        entries: Vec<(T, CheckedOutLane<'a>)>,
        #[cfg(feature = "ane-scheduler")]
        affinity: RunnerAffinity,
    }

    impl<'a, T> OrderedLaneCheckout<'a, T> {
        #[cfg(feature = "ane-scheduler")]
        pub(super) fn affinity(&self) -> RunnerAffinity {
            self.affinity
        }

        pub(super) fn into_entries(self) -> Vec<(T, CheckedOutLane<'a>)> {
            self.entries
        }
    }

    /// Owning lane table that enforces strictly ascending multi-lane checkout.
    pub(super) struct LaneSlots {
        slots: Box<[LaneSlot]>,
    }

    impl LaneSlots {
        pub(super) fn from_states(states: Vec<CoreMlLaneState>, context_len: usize) -> Self {
            let slots = states
                .into_iter()
                .map(|coreml_state| {
                    LaneSlot::new(AneLane {
                        pending: PendingFeatureQueue::new(),
                        slots: vec![None; context_len],
                        coreml_state,
                        state_dirty: false,
                    })
                })
                .collect::<Vec<_>>()
                .into_boxed_slice();
            Self { slots }
        }

        pub(super) fn resolve(&self, seq_id: i32) -> Option<LaneIndex> {
            usize::try_from(seq_id)
                .ok()
                .filter(|&index| index < self.slots.len())
                .map(LaneIndex)
        }

        pub(super) fn generation(&self, lane_idx: LaneIndex) -> LaneGeneration {
            self.slots[lane_idx.get()].generation()
        }

        pub(super) fn bump_generation(&self, lane_idx: LaneIndex) {
            self.slots[lane_idx.get()].bump_generation();
        }

        pub(super) fn checkout_single<'a>(
            &'a self,
            lane_idx: LaneIndex,
            coreml: &'a CoreMlModels,
        ) -> CheckedOutLane<'a> {
            self.slots[lane_idx.get()].checkout_blocking(coreml)
        }

        /// Acquires all lanes in a pre-partitioned [`OrderedLaneBatch`] in strictly
        /// ascending `lane_idx` order.
        pub(super) fn checkout_ordered_batch<'a, T>(
            &'a self,
            batch: OrderedLaneBatch<T>,
            coreml: &'a CoreMlModels,
        ) -> OrderedLaneCheckout<'a, T> {
            let mut entries = Vec::with_capacity(batch.items.len());
            for (lane_idx, item) in batch.items {
                let lane = self.slots[lane_idx.get()].checkout_blocking(coreml);
                entries.push((item, lane));
            }
            OrderedLaneCheckout {
                entries,
                #[cfg(feature = "ane-scheduler")]
                affinity: batch.affinity,
            }
        }

        /// Sorts `items` strictly by ascending lane index, splits duplicate lanes into
        /// overflow before acquiring any slot, and checks out the unique lanes in
        /// ascending order.
        #[cfg(test)]
        pub(super) fn checkout_batch_ordered<'a, T>(
            &'a self,
            items: Vec<T>,
            lane_of: impl Fn(&T) -> LaneIndex,
            coreml: &'a CoreMlModels,
        ) -> (OrderedLaneCheckout<'a, T>, Vec<T>) {
            let (batch, overflow) = OrderedLaneBatch::partition(items, lane_of);
            (self.checkout_ordered_batch(batch, coreml), overflow)
        }

        pub(super) fn truncate(&self, lane_idx: LaneIndex, position: i32, coreml: &CoreMlModels) {
            self.slots[lane_idx.get()].truncate(position, coreml);
        }

        pub(super) fn clear(&self, lane_idx: LaneIndex, coreml: &CoreMlModels) {
            self.slots[lane_idx.get()].clear(coreml);
        }

        pub(super) fn clear_if_generation(
            &self,
            lane_idx: LaneIndex,
            expected: LaneGeneration,
            coreml: &CoreMlModels,
        ) {
            self.slots[lane_idx.get()].clear_if_generation(expected, coreml);
        }

        pub(super) fn clear_all(&self, coreml: &CoreMlModels) {
            for slot in &self.slots {
                slot.clear(coreml);
            }
        }
    }

    impl Drop for LaneSlots {
        fn drop(&mut self) {
            for slot in &mut self.slots {
                slot.reclaim();
            }
        }
    }
}

use lane_slots::{CheckedOutLane, LaneIndex, LaneSlots, OrderedLaneBatch};

/// Draft tokens returned by ANE DFlash and any lazy pre-propose ingest duration.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct AneProposal {
    pub tokens: Vec<i32>,
    pub ingest_elapsed: Duration,
}

/// Completed ANE body output before output-head projection, allowing a
/// scheduler to batch multiple lanes' hidden states into one head projection.
pub enum PendingAneOutput {
    Tokens(AneProposal),
    HiddenStates {
        rows: usize,
        width: usize,
        data: Vec<f32>,
        vocabulary: usize,
        ingest_elapsed: Duration,
    },
}

/// Output and pure Core ML execution duration (excluding scheduler/pool/lane
/// wait) returned by [`AneDraft::ingest_and_propose_body`].
pub struct AneBodyOutcome {
    pub output: PendingAneOutput,
    pub compute_elapsed: Duration,
}

impl AneBodyOutcome {
    /// Pure ANE/Core ML execution duration in microseconds (excluding wait).
    pub fn compute_us(&self) -> u64 {
        u64::try_from(self.compute_elapsed.as_micros()).unwrap_or(u64::MAX)
    }
}

/// Marker error returned when a request is cancelled before mutating any ANE
/// lane state (`lane.slots`, `lane.pending`, or Core ML `MLState`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AneCancelledBeforeMutation;

impl std::fmt::Display for AneCancelledBeforeMutation {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("ANE DFlash body proposal cancelled")
    }
}

impl std::error::Error for AneCancelledBeforeMutation {}

/// Type alias matching batched body proposal API naming.
pub type AneBodyProposal = AneBodyOutcome;

/// Cooperative per-lane cancellation flag for batched ANE draft requests.
#[derive(Clone, Debug, Default)]
pub struct CancellationToken(Arc<AtomicBool>);

impl CancellationToken {
    /// Creates an uncancelled token.
    pub fn new() -> Self {
        Self(Arc::new(AtomicBool::new(false)))
    }

    /// Wraps an existing shared cancellation flag.
    pub fn from_atomic(flag: Arc<AtomicBool>) -> Self {
        Self(flag)
    }

    /// Triggers cancellation.
    pub fn cancel(&self) {
        self.0.store(true, Ordering::Release);
    }

    /// Returns `true` once cancellation has been triggered.
    pub fn is_cancelled(&self) -> bool {
        self.0.load(Ordering::Acquire)
    }

    /// Borrows the underlying atomic flag for scheduler / projector seams.
    pub fn as_atomic(&self) -> &AtomicBool {
        &self.0
    }
}

/// One lane's request inside [`AneDraft::ingest_and_propose_body_batch`].
#[derive(Clone, Debug)]
pub struct BatchedBodyRequest {
    pub seq_id: i32,
    pub expected_generation: LaneGeneration,
    pub clear_before_ingest: Option<u64>,
    pub pending_ingest: Option<(u64, Vec<i32>, Vec<f32>)>,
    pub clear_before_propose: Option<u64>,
    pub anchor: i32,
    pub anchor_position: u64,
    pub max_drafts: usize,
    pub cancel: Option<CancellationToken>,
}

/// Completed Core ML prediction ready for host-side head projection and token validation
/// outside ANE scheduler, pool, and lane locks.
pub struct PendingAneProposal {
    raw: PredictOutput,
    output_projector: Option<Arc<dyn OutputHeadProjector>>,
    max_tokens: usize,
    vocabulary: usize,
    ingest_elapsed: Duration,
}

fn validate_ane_tokens(tokens: &[i32], vocabulary: usize) -> Result<()> {
    if tokens
        .iter()
        .any(|&token| token < 0 || token as usize >= vocabulary)
    {
        bail!("ANE DFlash returned a token outside the target vocabulary");
    }
    Ok(())
}

fn project_and_validate_tokens(
    data: &[f32],
    rows: usize,
    width: usize,
    max_tokens: Option<usize>,
    vocabulary: usize,
    projector: Option<&dyn OutputHeadProjector>,
    cancel: Option<&AtomicBool>,
) -> Result<Vec<i32>> {
    let projector = projector.context("body_only ANE draft requires an OutputHeadProjector")?;
    let mut tokens = crate::trace_span("ane.dflash.head_project", || {
        projector.project_argmax_cancellable(data, rows, width, cancel)
    })?;
    if let Some(limit) = max_tokens {
        tokens.truncate(limit);
    }
    validate_ane_tokens(&tokens, vocabulary)?;
    Ok(tokens)
}

impl PendingAneProposal {
    /// Extracts raw hidden states (truncated to `max_tokens` rows) or validated
    /// tokens so callers can batch output-head projection across multiple lanes.
    pub fn into_output(self) -> Result<PendingAneOutput> {
        match self.raw {
            PredictOutput::Tokens(mut tokens) => {
                tokens.truncate(self.max_tokens);
                validate_ane_tokens(&tokens, self.vocabulary)?;
                Ok(PendingAneOutput::Tokens(AneProposal {
                    tokens,
                    ingest_elapsed: self.ingest_elapsed,
                }))
            }
            PredictOutput::HiddenStates {
                rows,
                width,
                mut data,
            } => {
                let keep_rows = rows.min(self.max_tokens);
                let keep_len = keep_rows
                    .checked_mul(width)
                    .context("ANE DFlash hidden buffer length overflow")?;
                if data.len() < keep_len {
                    bail!(
                        "ANE DFlash hidden buffer length {} < expected {keep_len}",
                        data.len()
                    );
                }
                data.truncate(keep_len);
                Ok(PendingAneOutput::HiddenStates {
                    rows: keep_rows,
                    width,
                    data,
                    vocabulary: self.vocabulary,
                    ingest_elapsed: self.ingest_elapsed,
                })
            }
        }
    }

    /// Projects hidden states (when `body_only`) and validates the resulting draft tokens.
    pub fn finish(self) -> Result<AneProposal> {
        self.finish_with_cancel(None)
    }

    /// Variant of [`PendingAneProposal::finish`] that honours cooperative cancellation
    /// before and during host output-head projection.
    pub fn finish_with_cancel(self, cancel: Option<&AtomicBool>) -> Result<AneProposal> {
        if cancel.is_some_and(|flag| flag.load(Ordering::Relaxed)) {
            bail!("ANE DFlash output head projection cancelled");
        }
        let tokens = match self.raw {
            PredictOutput::Tokens(mut tokens) => {
                tokens.truncate(self.max_tokens);
                validate_ane_tokens(&tokens, self.vocabulary)?;
                tokens
            }
            PredictOutput::HiddenStates { rows, width, data } => project_and_validate_tokens(
                &data,
                rows,
                width,
                Some(self.max_tokens),
                self.vocabulary,
                self.output_projector.as_deref(),
                cancel,
            )?,
        };
        Ok(AneProposal {
            tokens,
            ingest_elapsed: self.ingest_elapsed,
        })
    }
}

fn clear_lane(lane: &mut AneLane, coreml: &CoreMlModels) {
    lane.pending.clear();
    lane.slots.fill(None);
    if lane.state_dirty {
        lane.coreml_state = coreml.new_lane_state();
        lane.state_dirty = false;
    }
}

fn truncate_lane(lane: &mut AneLane, truncate_pos: i32) {
    lane.pending.retain(|row| row.position < truncate_pos);
    for slot in &mut lane.slots {
        if slot.is_some_and(|value| value >= truncate_pos) {
            *slot = None;
        }
    }
}

type BatchSlotOutcome = (usize, Result<Option<AneBodyProposal>>);

struct GroupBatchOutcome {
    outcomes: Vec<BatchSlotOutcome>,
}

impl GroupBatchOutcome {
    fn scatter_into(self, results: &mut [Option<Result<Option<AneBodyProposal>>>]) {
        for (caller_idx, outcome) in self.outcomes {
            results[caller_idx] = Some(outcome);
        }
    }
}

fn default_one_batch_lane() -> usize {
    1
}

#[derive(Deserialize)]
struct ProposeBucketMeta {
    function: String,
    #[serde(default = "default_one_batch_lane")]
    batch_lanes: usize,
    rows: usize,
}

#[derive(Deserialize)]
struct PackageMetadata {
    format_version: u32,
    draft_sha256: String,
    #[serde(default)]
    target_sha256: Option<String>,
    #[serde(default)]
    target_fingerprint: Option<String>,
    #[serde(default)]
    embeddings_sha256: Option<String>,
    #[serde(default)]
    body_only: bool,
    #[serde(default)]
    features_layout: Option<String>,
    context: usize,
    rows: usize,
    #[serde(default)]
    propose_buckets: Vec<ProposeBucketMeta>,
    #[serde(default)]
    batched_buckets: Vec<ProposeBucketMeta>,
    #[serde(default)]
    ingest_rows: Option<usize>,
    token_output: bool,
    taps: Vec<u32>,
    profile: DFlashProfile,
}

enum EmbeddingTable {
    MmapF16 {
        mmap: Mmap,
        vocabulary: usize,
        width: usize,
    },
    Gguf(GgufRowMatrix),
}

impl EmbeddingTable {
    fn open(path: &Path, vocabulary: usize, width: usize) -> Result<Self> {
        let expected_bytes = vocabulary
            .checked_mul(width)
            .and_then(|elements| elements.checked_mul(2))
            .context("ANE target embeddings size overflow")?;
        let expected_u64 = u64::try_from(expected_bytes).context("embeddings size exceeds u64")?;
        let file = File::open(path)
            .with_context(|| format!("open ANE target embeddings {}", path.display()))?;
        if file.metadata()?.len() != expected_u64 {
            bail!("ANE target embeddings have the wrong size");
        }
        // SAFETY: the embeddings table is read-only after conversion and its
        // exact byte length is verified against `vocabulary * width * 2`.
        let mmap = unsafe { Mmap::map(&file) }
            .with_context(|| format!("mmap ANE target embeddings {}", path.display()))?;
        if mmap.len() != expected_bytes {
            bail!("ANE target embeddings have the wrong size");
        }
        Ok(Self::MmapF16 {
            mmap,
            vocabulary,
            width,
        })
    }

    fn open_gguf(
        draft_path: &Path,
        target_path: &Path,
        vocabulary: usize,
        width: usize,
        scale: f32,
    ) -> Result<Self> {
        Ok(Self::Gguf(GgufRowMatrix::open_from_pair(
            draft_path,
            target_path,
            &["token_embd.weight"],
            vocabulary,
            width,
            scale,
        )?))
    }

    fn read_into(&self, token: i32, dst: &mut [f16]) -> Result<()> {
        match self {
            Self::MmapF16 {
                mmap,
                vocabulary,
                width,
            } => {
                if dst.len() != *width {
                    bail!("ANE DFlash anchor buffer length mismatch");
                }
                let token = usize::try_from(token)
                    .ok()
                    .filter(|&token| token < *vocabulary)
                    .ok_or_else(|| anyhow!("ANE DFlash anchor token {token} is invalid"))?;
                let row_bytes = *width * 2;
                let start = token
                    .checked_mul(row_bytes)
                    .context("ANE DFlash embedding offset overflow")?;
                let end = start
                    .checked_add(row_bytes)
                    .context("ANE DFlash embedding range overflow")?;
                let bytes = mmap
                    .get(start..end)
                    .context("ANE DFlash embedding slice out of bounds")?;
                for (slot, chunk) in dst.iter_mut().zip(bytes.as_chunks::<2>().0) {
                    *slot = f16::from_le_bytes(*chunk);
                }
                Ok(())
            }
            Self::Gguf(matrix) => {
                let row = usize::try_from(token)
                    .map_err(|_| anyhow!("ANE DFlash anchor token {token} is invalid"))?;
                matrix.read_row_fp16(row, dst)
            }
        }
    }
}

struct IngestScratchBuffers {
    rows: usize,
    features: Vec<f16>,
    write: Vec<f16>,
    ctx_positions: Vec<i32>,
    ctx_cos: Vec<f16>,
    ctx_sin: Vec<f16>,
    written_slots: Vec<usize>,
}

impl IngestScratchBuffers {
    fn new(context: ContextSize, ingest_rows: usize, profile: &DFlashProfile) -> Result<Self> {
        let context = context.get();
        let feature_width = profile
            .feature_width()
            .context("invalid DFlash feature width")?;
        Ok(Self {
            rows: ingest_rows,
            features: vec![f16::ZERO; feature_width * ingest_rows],
            write: vec![f16::ZERO; ingest_rows * context],
            ctx_positions: vec![0i32; ingest_rows],
            ctx_cos: vec![f16::ZERO; ingest_rows * profile.rotary_width],
            ctx_sin: vec![f16::ZERO; ingest_rows * profile.rotary_width],
            written_slots: Vec::with_capacity(ingest_rows),
        })
    }
}

struct ProposeScratchBuffers {
    rows: BucketRows,
    features: Vec<f16>,
    write: Vec<f16>,
    ctx_positions: Vec<i32>,
    query_positions: Vec<i32>,
    ctx_cos: Vec<f16>,
    ctx_sin: Vec<f16>,
    q_cos: Vec<f16>,
    q_sin: Vec<f16>,
    mask: Vec<f16>,
    written_slots: Vec<usize>,
}

impl ProposeScratchBuffers {
    fn new(context: ContextSize, rows: BucketRows, profile: &DFlashProfile) -> Result<Self> {
        let context = context.get();
        let row_count = rows.get();
        let feature_width = profile
            .feature_width()
            .context("invalid DFlash feature width")?;
        Ok(Self {
            rows,
            features: vec![f16::ZERO; feature_width * row_count],
            write: vec![f16::ZERO; row_count * context],
            ctx_positions: vec![0i32; row_count],
            query_positions: vec![0i32; row_count],
            ctx_cos: vec![f16::ZERO; row_count * profile.rotary_width],
            ctx_sin: vec![f16::ZERO; row_count * profile.rotary_width],
            q_cos: vec![f16::ZERO; row_count * profile.rotary_width],
            q_sin: vec![f16::ZERO; row_count * profile.rotary_width],
            mask: vec![ATTENTION_MASK_NEG_INF_F16; row_count * (context + row_count)],
            written_slots: Vec::with_capacity(row_count),
        })
    }
}

struct BatchedProposeScratchBuffers {
    rows: BucketRows,
    features: Vec<f16>,
    write: Vec<f16>,
    ctx_cos: Vec<f16>,
    ctx_sin: Vec<f16>,
    anchor: Vec<f16>,
    q_cos: Vec<f16>,
    q_sin: Vec<f16>,
    mask: Vec<f16>,
    lane_propose: ProposeScratchBuffers,
    staged_slots: Vec<Vec<Option<i32>>>,
    staged_written_slots: Vec<Vec<usize>>,
}

impl BatchedProposeScratchBuffers {
    fn new(
        context: ContextSize,
        batch_lanes: usize,
        rows: BucketRows,
        profile: &DFlashProfile,
    ) -> Result<Self> {
        let context_len = context.get();
        let row_count = rows.get();
        let feature_width = profile
            .feature_width()
            .context("invalid DFlash feature width")?;
        let lane_propose = ProposeScratchBuffers::new(context, rows, profile)?;
        Ok(Self {
            rows,
            features: vec![f16::ZERO; feature_width * batch_lanes * row_count],
            write: vec![f16::ZERO; batch_lanes * row_count * context_len],
            ctx_cos: vec![f16::ZERO; batch_lanes * row_count * profile.rotary_width],
            ctx_sin: vec![f16::ZERO; batch_lanes * row_count * profile.rotary_width],
            anchor: vec![f16::ZERO; profile.width * batch_lanes],
            q_cos: vec![f16::ZERO; batch_lanes * row_count * profile.rotary_width],
            q_sin: vec![f16::ZERO; batch_lanes * row_count * profile.rotary_width],
            mask: vec![
                ATTENTION_MASK_NEG_INF_F16;
                batch_lanes * row_count * (context_len + row_count)
            ],
            lane_propose,
            staged_slots: vec![vec![None; context_len]; batch_lanes],
            staged_written_slots: (0..batch_lanes)
                .map(|_| Vec::with_capacity(row_count))
                .collect(),
        })
    }
}

struct ScratchBuffers {
    anchor: Vec<f16>,
    slots: Vec<Option<i32>>,
    propose: Vec<ProposeScratchBuffers>,
    batched_propose: Vec<BatchedProposeScratchBuffers>,
    ingest: Option<IngestScratchBuffers>,
}

impl ScratchBuffers {
    fn new(
        context: ContextSize,
        bucket_rows: &[usize],
        batched_specs: &[(usize, usize)],
        ingest_rows: Option<usize>,
        profile: &DFlashProfile,
    ) -> Result<Self> {
        let propose = bucket_rows
            .iter()
            .map(|&rows| ProposeScratchBuffers::new(context, BucketRows::new(rows)?, profile))
            .collect::<Result<Vec<_>>>()?;
        let batched_propose = batched_specs
            .iter()
            .map(|&(batch_lanes, rows)| {
                BatchedProposeScratchBuffers::new(
                    context,
                    batch_lanes,
                    BucketRows::new(rows)?,
                    profile,
                )
            })
            .collect::<Result<Vec<_>>>()?;
        let ingest = ingest_rows
            .map(|n| IngestScratchBuffers::new(context, n, profile))
            .transpose()?;
        Ok(Self {
            anchor: vec![f16::ZERO; profile.width],
            slots: vec![None; context.get()],
            propose,
            batched_propose,
            ingest,
        })
    }
}

struct DraftExecScratch {
    host: ScratchBuffers,
    coreml: CoreMlExecScratch,
}

/// One compiled model and one independent Core ML state per Skippy lane.
pub struct AneDraft {
    coreml: CoreMlModels,
    embeddings: EmbeddingTable,
    output_projector: Option<Arc<dyn OutputHeadProjector>>,
    #[cfg(feature = "ane-scheduler")]
    scheduler: Arc<AneScheduler>,
    #[cfg(feature = "ane-scheduler")]
    model_key: AneModelKey,
    #[cfg(feature = "ane-scheduler")]
    cost_units: AneCostUnits,
    #[cfg(feature = "ane-scheduler")]
    resident_warm: AtomicBool,
    #[cfg(feature = "ane-scheduler")]
    exec_pool: AnePool<DraftExecScratch>,
    #[cfg(not(feature = "ane-scheduler"))]
    exec_slot: DirectExecPool<DraftExecScratch>,
    pool_config: AnePoolConfig,
    #[cfg(feature = "conversion")]
    _package_dir: Option<tempfile::TempDir>,
    context: ContextSize,
    features_layout: FeaturesLayout,
    profile: DFlashProfile,
    max_proposals: usize,
    lanes: LaneSlots,
}

// Compile-time guard verifying `AneDraft` stays `Send + Sync` without unsafe overrides.
const _: fn() = || {
    fn assert_send_sync<T: Send + Sync>() {}
    assert_send_sync::<AneDraft>();
};

/// Local GGUF pair and Core ML graph dimensions for load-time conversion.
#[cfg(feature = "conversion")]
pub struct PairedGguf<'a> {
    pub draft: &'a Path,
    pub target: &'a Path,
    pub context: usize,
    pub rows: usize,
}

impl AneDraft {
    /// Converts one paired GGUF into a private package and loads it on ANE.
    #[cfg(feature = "conversion")]
    pub fn from_pair(
        lanes: usize,
        n_vocab: usize,
        mask_token: Option<i32>,
        pair: PairedGguf<'_>,
    ) -> Result<Self> {
        Self::from_pair_inner(
            lanes,
            n_vocab,
            mask_token,
            pair,
            AnePoolConfig::auto_for_host(),
            #[cfg(feature = "ane-scheduler")]
            AneScheduler::shared_default(),
        )
    }

    /// Converts one paired GGUF into a private package and loads it on ANE with
    /// an explicit [`AnePoolConfig`].
    #[cfg(feature = "conversion")]
    pub fn from_pair_with_pool_config(
        lanes: usize,
        n_vocab: usize,
        mask_token: Option<i32>,
        pair: PairedGguf<'_>,
        pool_config: AnePoolConfig,
    ) -> Result<Self> {
        Self::from_pair_inner(
            lanes,
            n_vocab,
            mask_token,
            pair,
            pool_config,
            #[cfg(feature = "ane-scheduler")]
            AneScheduler::shared_default(),
        )
    }

    /// Converts one paired GGUF into a private package and schedules its ANE
    /// predictions through `scheduler`.
    #[cfg(all(feature = "conversion", feature = "ane-scheduler"))]
    pub fn from_pair_with_scheduler(
        lanes: usize,
        n_vocab: usize,
        mask_token: Option<i32>,
        pair: PairedGguf<'_>,
        scheduler: Arc<AneScheduler>,
    ) -> Result<Self> {
        Self::from_pair_inner(
            lanes,
            n_vocab,
            mask_token,
            pair,
            AnePoolConfig::auto_for_host(),
            scheduler,
        )
    }

    #[cfg(feature = "conversion")]
    fn from_pair_inner(
        lanes: usize,
        n_vocab: usize,
        mask_token: Option<i32>,
        pair: PairedGguf<'_>,
        pool_config: AnePoolConfig,
        #[cfg(feature = "ane-scheduler")] scheduler: Arc<AneScheduler>,
    ) -> Result<Self> {
        let package_dir = tempfile::tempdir().context("create ANE draft package directory")?;
        let model = package_dir.path().join("draft.mlmodelc");
        super::conversion::convert(&super::conversion::ConversionOptions {
            draft: pair.draft.to_path_buf(),
            target: pair.target.to_path_buf(),
            out: model.clone(),
            embeddings_out: None,
            context: pair.context,
            rows: pair.rows,
            extra_propose_rows: Vec::new(),
            batch_lanes: Vec::new(),
            head_mode: crate::DFlashHeadMode::Baked(crate::WeightQuant::Int8PerChannel),
            body_quant: crate::WeightQuant::Int8PerChannel,
            keep_package: false,
        })?;
        let mut draft = Self::open_with_options(
            &model,
            None,
            lanes,
            n_vocab,
            mask_token,
            Some(pair.draft),
            pair.target,
            pool_config,
            #[cfg(feature = "ane-scheduler")]
            scheduler,
        )?;
        draft._package_dir = Some(package_dir);
        Ok(draft)
    }

    pub fn from_env(
        lanes: usize,
        n_vocab: usize,
        mask_token: Option<i32>,
        draft_path: Option<&Path>,
        target_path: &Path,
    ) -> Result<Option<Self>> {
        Self::from_env_inner(
            lanes,
            n_vocab,
            mask_token,
            draft_path,
            target_path,
            AnePoolConfig::auto_for_host(),
            #[cfg(feature = "ane-scheduler")]
            AneScheduler::shared_default(),
        )
    }

    /// Loads `SKIPPY_DFLASH_ANE_MODEL` with an explicit [`AnePoolConfig`].
    pub fn from_env_with_pool_config(
        lanes: usize,
        n_vocab: usize,
        mask_token: Option<i32>,
        draft_path: Option<&Path>,
        target_path: &Path,
        pool_config: AnePoolConfig,
    ) -> Result<Option<Self>> {
        Self::from_env_inner(
            lanes,
            n_vocab,
            mask_token,
            draft_path,
            target_path,
            pool_config,
            #[cfg(feature = "ane-scheduler")]
            AneScheduler::shared_default(),
        )
    }

    #[cfg(feature = "ane-scheduler")]
    pub fn from_env_with_scheduler(
        lanes: usize,
        n_vocab: usize,
        mask_token: Option<i32>,
        draft_path: Option<&Path>,
        target_path: &Path,
        scheduler: Arc<AneScheduler>,
    ) -> Result<Option<Self>> {
        Self::from_env_inner(
            lanes,
            n_vocab,
            mask_token,
            draft_path,
            target_path,
            AnePoolConfig::auto_for_host(),
            scheduler,
        )
    }

    fn from_env_inner(
        lanes: usize,
        n_vocab: usize,
        mask_token: Option<i32>,
        draft_path: Option<&Path>,
        target_path: &Path,
        pool_config: AnePoolConfig,
        #[cfg(feature = "ane-scheduler")] scheduler: Arc<AneScheduler>,
    ) -> Result<Option<Self>> {
        let Some(model) = std::env::var_os("SKIPPY_DFLASH_ANE_MODEL") else {
            return Ok(None);
        };
        let embeddings = std::env::var_os("SKIPPY_DFLASH_ANE_EMBEDDINGS");
        Self::open_with_options(
            Path::new(&model),
            embeddings.as_deref().map(Path::new),
            lanes,
            n_vocab,
            mask_token,
            draft_path,
            target_path,
            pool_config,
            #[cfg(feature = "ane-scheduler")]
            scheduler,
        )
        .map(Some)
    }

    /// Opens a pre-compiled `.mlmodelc` package directly with optional
    /// external embeddings and optional draft GGUF verification.
    pub fn from_compiled(
        model: &Path,
        embeddings_path: Option<&Path>,
        lanes: usize,
        n_vocab: usize,
        mask_token: Option<i32>,
        draft_path: Option<&Path>,
        target_path: &Path,
    ) -> Result<Self> {
        Self::open_with_options(
            model,
            embeddings_path,
            lanes,
            n_vocab,
            mask_token,
            draft_path,
            target_path,
            AnePoolConfig::auto_for_host(),
            #[cfg(feature = "ane-scheduler")]
            AneScheduler::shared_default(),
        )
    }

    /// Opens a pre-compiled `.mlmodelc` package with an explicit [`AnePoolConfig`].
    #[expect(
        clippy::too_many_arguments,
        reason = "standalone Core ML loading takes model, optional embeddings, verification paths, and pool config"
    )]
    pub fn from_compiled_with_pool_config(
        model: &Path,
        embeddings_path: Option<&Path>,
        lanes: usize,
        n_vocab: usize,
        mask_token: Option<i32>,
        draft_path: Option<&Path>,
        target_path: &Path,
        pool_config: AnePoolConfig,
    ) -> Result<Self> {
        Self::open_with_options(
            model,
            embeddings_path,
            lanes,
            n_vocab,
            mask_token,
            draft_path,
            target_path,
            pool_config,
            #[cfg(feature = "ane-scheduler")]
            AneScheduler::shared_default(),
        )
    }

    /// Opens a pre-compiled `.mlmodelc` package directly and schedules its
    /// ANE predictions through `scheduler`.
    #[cfg(feature = "ane-scheduler")]
    #[expect(
        clippy::too_many_arguments,
        reason = "standalone Core ML loading takes model, optional embeddings, and verification paths"
    )]
    pub fn from_compiled_with_scheduler(
        model: &Path,
        embeddings_path: Option<&Path>,
        lanes: usize,
        n_vocab: usize,
        mask_token: Option<i32>,
        draft_path: Option<&Path>,
        target_path: &Path,
        scheduler: Arc<AneScheduler>,
    ) -> Result<Self> {
        Self::open_with_options(
            model,
            embeddings_path,
            lanes,
            n_vocab,
            mask_token,
            draft_path,
            target_path,
            AnePoolConfig::auto_for_host(),
            scheduler,
        )
    }

    /// Opens a pre-compiled `.mlmodelc` package with an explicit scheduler and [`AnePoolConfig`].
    #[cfg(feature = "ane-scheduler")]
    #[expect(
        clippy::too_many_arguments,
        reason = "standalone Core ML loading takes model, optional embeddings, verification paths, scheduler, and pool config"
    )]
    pub fn from_compiled_with_scheduler_and_pool(
        model: &Path,
        embeddings_path: Option<&Path>,
        lanes: usize,
        n_vocab: usize,
        mask_token: Option<i32>,
        draft_path: Option<&Path>,
        target_path: &Path,
        pool_config: AnePoolConfig,
        scheduler: Arc<AneScheduler>,
    ) -> Result<Self> {
        Self::open_with_options(
            model,
            embeddings_path,
            lanes,
            n_vocab,
            mask_token,
            draft_path,
            target_path,
            pool_config,
            scheduler,
        )
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "paired GGUF verification requires model, optional embeddings, source paths, and pool config"
    )]
    fn open_with_options(
        model: &Path,
        embeddings_path: Option<&Path>,
        lanes: usize,
        n_vocab: usize,
        mask_token: Option<i32>,
        draft_path: Option<&Path>,
        target_path: &Path,
        pool_config: AnePoolConfig,
        #[cfg(feature = "ane-scheduler")] scheduler: Arc<AneScheduler>,
    ) -> Result<Self> {
        let metadata_path = Path::new(&model).with_extension("json");
        let metadata: PackageMetadata = serde_json::from_slice(
            &std::fs::read(&metadata_path)
                .with_context(|| format!("read ANE draft metadata {}", metadata_path.display()))?,
        )
        .with_context(|| format!("parse ANE draft metadata {}", metadata_path.display()))?;
        if !matches!(metadata.format_version, 2..=5) {
            bail!("ANE DFlash package format is incompatible with this runtime");
        }
        let features_layout = match metadata.features_layout.as_deref() {
            Some("tap_packed_width") => FeaturesLayout::TapPackedWidth,
            Some("flat_channels") => FeaturesLayout::FlatChannels,
            Some(other) => bail!("ANE DFlash package has unsupported features_layout {other:?}"),
            None if metadata.format_version >= 5 => FeaturesLayout::TapPackedWidth,
            None => FeaturesLayout::FlatChannels,
        };
        let context = ContextSize::new(metadata.context)?;
        let rows = BucketRows::new(metadata.rows)?;
        let mut bucket_specs: Vec<ProposeBucketSpec> = if metadata.propose_buckets.is_empty() {
            vec![ProposeBucketSpec {
                function: None,
                batch_lanes: 1,
                rows,
            }]
        } else {
            metadata
                .propose_buckets
                .into_iter()
                .map(|b| {
                    Ok(ProposeBucketSpec {
                        function: Some(b.function),
                        batch_lanes: b.batch_lanes.max(1),
                        rows: BucketRows::new(b.rows)?,
                    })
                })
                .collect::<Result<Vec<_>>>()?
        };
        for b in metadata.batched_buckets {
            if b.batch_lanes < 2 {
                bail!(
                    "ANE DFlash batched bucket has invalid batch_lanes {}",
                    b.batch_lanes
                );
            }
            bucket_specs.push(ProposeBucketSpec {
                function: Some(b.function),
                batch_lanes: b.batch_lanes,
                rows: BucketRows::new(b.rows)?,
            });
        }
        bucket_specs.sort_by_key(|b| (b.batch_lanes, b.rows));
        #[cfg(feature = "ane-scheduler")]
        let max_bucket_rows = bucket_specs
            .iter()
            .filter(|b| b.batch_lanes == 1)
            .map(|b| b.rows.get())
            .max()
            .context("ANE DFlash package defines no B=1 propose buckets")?;
        if !bucket_specs.iter().any(|b| b.batch_lanes == 1) {
            bail!("ANE DFlash package defines no B=1 propose buckets");
        }
        let ingest_rows = metadata
            .ingest_rows
            .filter(|&n| n > rows.get() && n <= context.get());
        let profile = metadata.profile;
        if n_vocab != profile.vocabulary
            || mask_token.is_some_and(|m| usize::try_from(m).ok() != Some(profile.mask_token))
            || bucket_specs.iter().any(|b| context.get() < b.rows.get())
            || lanes == 0
        {
            bail!("ANE DFlash package dimensions do not match the loaded draft");
        }
        if metadata.body_only == metadata.token_output {
            bail!("ANE DFlash package metadata has conflicting body_only and token_output flags");
        }
        if metadata.taps != profile.target_layers {
            bail!("ANE DFlash package metadata does not match the paired draft graph");
        }
        let draft_for_lookup = if let Some(draft) =
            draft_path.filter(|p| p.extension().is_none_or(|e| e != "mlmodelc"))
        {
            if crate::sha256_file(draft)? != metadata.draft_sha256 {
                bail!("ANE DFlash package was generated from a different draft GGUF");
            }
            draft
        } else {
            target_path
        };
        if let Some(expected_fp) = metadata.target_fingerprint.as_deref() {
            if crate::gguf_structural_fingerprint(target_path)? != expected_fp {
                bail!("ANE DFlash package was generated from a different target GGUF");
            }
        } else if let Some(expected_sha) = metadata.target_sha256.as_deref() {
            if crate::sha256_file(target_path)? != expected_sha {
                bail!("ANE DFlash package was generated from a different target GGUF");
            }
        } else {
            bail!("ANE DFlash package metadata lacks target integrity checksum");
        }
        let embeddings = match metadata.embeddings_sha256.as_deref() {
            Some(expected_sha) => {
                let path = embeddings_path.context(
                    "SKIPPY_DFLASH_ANE_EMBEDDINGS must name the paired target embeddings",
                )?;
                if crate::sha256_file(path)? != expected_sha {
                    bail!("ANE DFlash target embeddings do not match the package metadata");
                }
                EmbeddingTable::open(path, profile.vocabulary, profile.width)?
            }
            None => EmbeddingTable::open_gguf(
                draft_for_lookup,
                target_path,
                profile.vocabulary,
                profile.width,
                profile.embedding_scale,
            )?,
        };
        let output_kind = if metadata.body_only {
            OutputKind::HiddenStates
        } else {
            OutputKind::Tokens
        };
        let output_projector: Option<Arc<dyn OutputHeadProjector>> = if metadata.body_only {
            Some(Arc::new(GgufOutputHeadProjector::from_pair_paths(
                draft_for_lookup,
                target_path,
                profile.vocabulary,
                profile.width,
            )?))
        } else {
            None
        };
        #[cfg(all(target_os = "macos", feature = "conversion"))]
        {
            for spec in &bucket_specs {
                let label = format!("DFlash B={} R={}", spec.batch_lanes, spec.rows.get());
                crate::mil_common::inspect_function_ane_placement(
                    model,
                    spec.function.as_deref(),
                    &label,
                )?;
            }
            if let Some(rows) = ingest_rows {
                let label = format!("DFlash ingest R={rows}");
                crate::mil_common::inspect_function_ane_placement(model, Some("ingest"), &label)?;
            }
        }
        let (coreml, coreml_scratches, coreml_states) = CoreMlModels::open(
            model,
            lanes,
            pool_config.runner_pool_capacity(),
            context,
            &bucket_specs,
            ingest_rows,
            output_kind,
            features_layout,
            &profile,
        )?;
        let bucket_rows = coreml.bucket_rows();
        let batched_specs = coreml.batched_bucket_specs();
        let exec_scratches = coreml_scratches
            .into_iter()
            .map(|coreml_scratch| {
                let host = ScratchBuffers::new(
                    context,
                    &bucket_rows,
                    &batched_specs,
                    ingest_rows,
                    &profile,
                )?;
                Ok(DraftExecScratch {
                    host,
                    coreml: coreml_scratch,
                })
            })
            .collect::<Result<Vec<_>>>()?;
        let max_proposals = coreml.max_proposals();
        #[cfg(feature = "ane-scheduler")]
        let model_key = ane_model_key_for_package(
            model,
            profile.layers(),
            profile.width,
            context.get(),
            max_bucket_rows,
        );
        #[cfg(feature = "ane-scheduler")]
        let exec_pool = scheduler
            .pool(model_key, exec_scratches)
            .context("register ANE DFlash execution pool")?;
        #[cfg(not(feature = "ane-scheduler"))]
        let exec_slot = DirectExecPool::new(exec_scratches);
        let lanes = LaneSlots::from_states(coreml_states, context.get());
        Ok(Self {
            coreml,
            embeddings,
            output_projector,
            #[cfg(feature = "ane-scheduler")]
            scheduler,
            #[cfg(feature = "ane-scheduler")]
            model_key,
            #[cfg(feature = "ane-scheduler")]
            cost_units: AneCostUnits::new((max_bucket_rows as f64 / 4.0).clamp(0.5, 16.0))
                .unwrap_or(AneCostUnits::ONE),
            #[cfg(feature = "ane-scheduler")]
            resident_warm: AtomicBool::new(false),
            #[cfg(feature = "ane-scheduler")]
            exec_pool,
            #[cfg(not(feature = "ane-scheduler"))]
            exec_slot,
            pool_config,
            #[cfg(feature = "conversion")]
            _package_dir: None,
            context,
            features_layout,
            profile,
            max_proposals,
            lanes,
        })
    }

    pub fn pool_config(&self) -> AnePoolConfig {
        self.pool_config
    }

    pub fn supported_batch_lanes(&self) -> Vec<usize> {
        self.coreml.supported_batch_lanes()
    }

    pub fn has_batched_bucket(&self, batch_lanes: usize, rows: usize) -> bool {
        self.coreml.has_batched_bucket(batch_lanes, rows)
    }

    pub fn max_proposals(&self) -> usize {
        self.max_proposals
    }

    pub fn profile(&self) -> &DFlashProfile {
        &self.profile
    }

    pub fn is_body_only(&self) -> bool {
        self.coreml.is_body_only()
    }

    /// Replaces the output head projector used by `body_only` packages (for instance,
    /// with a Metal `llama.cpp` target `output.weight` projector).
    pub fn set_output_projector(&mut self, projector: Arc<dyn OutputHeadProjector>) {
        self.output_projector = Some(projector);
    }

    #[cfg(feature = "ane-scheduler")]
    pub fn scheduler(&self) -> &Arc<AneScheduler> {
        &self.scheduler
    }

    /// Estimated remaining duration for the earliest in-flight ANE draft of
    /// this model, if one is active under the ANE scheduler.
    pub fn predicted_completion_eta(&self) -> Option<Duration> {
        #[cfg(feature = "ane-scheduler")]
        {
            self.scheduler.predicted_completion_eta(self.model_key)
        }
        #[cfg(not(feature = "ane-scheduler"))]
        {
            None
        }
    }

    /// Lock-free point-in-time queue occupancy and ETA snapshot from the ANE
    /// scheduler.
    #[cfg(feature = "ane-scheduler")]
    pub fn queue_eta_snapshot(&self) -> Option<skippy_ane_scheduler::OffloadQueueEta> {
        Some(self.scheduler.queue_eta_snapshot())
    }

    #[cfg(feature = "ane-scheduler")]
    pub fn ane_request(&self) -> AneRequest {
        use skippy_ane_scheduler::ane_scheduler::{FallbackPolicy, ProgramResidency};

        let program_residency = if self.resident_warm.load(Ordering::Relaxed) {
            ProgramResidency::Warm
        } else {
            ProgramResidency::Cold
        };
        AneRequest::new(self.model_key, AneWorkload::SpeculativeDraft)
            .with_priority(AnePriority::Interactive)
            .with_units(self.cost_units)
            .with_model_concurrency(self.pool_config.model_concurrency())
            .with_fallback_policy(FallbackPolicy::DeviceOnly)
            .with_program_residency(program_residency)
    }

    pub fn lane_generation(&self, seq_id: i32) -> Result<LaneGeneration> {
        let lane = self.lane_index(seq_id)?;
        Ok(self.lanes.generation(lane))
    }

    fn lane_index(&self, seq_id: i32) -> Result<LaneIndex> {
        self.lanes
            .resolve(seq_id)
            .ok_or_else(|| anyhow!("ANE DFlash lane {seq_id} is invalid"))
    }

    pub fn ingest(&self, seq_id: i32, features: &[f32], positions: &[i32]) -> Result<()> {
        if positions.is_empty() {
            return Ok(());
        }
        let width = self
            .profile
            .feature_width()
            .context("invalid DFlash feature width")?;
        validate_pending_rows(width, features, positions)?;
        let lane_idx = self.lane_index(seq_id)?;
        let mut lane = self.lanes.checkout_single(lane_idx, &self.coreml);
        buffer_pending_rows(
            &mut lane.pending,
            self.context.get(),
            width,
            features,
            positions,
        )?;
        self.lanes.bump_generation(lane_idx);
        Ok(())
    }

    /// Runs optional pre-ingest truncation and feature buffering under one
    /// `CheckedOutLane` checkout fenced on `expected_generation` without bumping
    /// the lane generation. Returns `Ok(None)` if the lane is absent or its
    /// generation no longer matches `expected_generation`, or `Ok(Some(elapsed))`
    /// measuring only post-checkout ingest work.
    pub fn ingest_fenced(
        &self,
        seq_id: i32,
        expected_generation: LaneGeneration,
        clear_before_ingest: Option<u64>,
        features: &[f32],
        positions: &[i32],
    ) -> Result<Option<Duration>> {
        let Ok(lane_idx) = self.lane_index(seq_id) else {
            return Ok(None);
        };
        if self.lanes.generation(lane_idx) != expected_generation {
            return Ok(None);
        }
        let width = self
            .profile
            .feature_width()
            .context("invalid DFlash feature width")?;
        validate_pending_rows(width, features, positions)?;
        let mut lane = self.lanes.checkout_single(lane_idx, &self.coreml);
        if self.lanes.generation(lane_idx) != expected_generation {
            return Ok(None);
        }
        let compute_started = Instant::now();
        if let Some(from) = clear_before_ingest {
            truncate_lane(&mut lane, i32::try_from(from).unwrap_or(i32::MAX));
        }
        if !positions.is_empty() {
            buffer_pending_rows(
                &mut lane.pending,
                self.context.get(),
                width,
                features,
                positions,
            )?;
        }
        Ok(Some(compute_started.elapsed()))
    }

    /// Projects raw body hidden states through this draft's `OutputHeadProjector`
    /// or validates already-projected tokens with cooperative cancellation.
    pub fn finish_pending_output(
        &self,
        output: PendingAneOutput,
        cancel: Option<&AtomicBool>,
    ) -> Result<AneProposal> {
        if cancel.is_some_and(|flag| flag.load(Ordering::Relaxed)) {
            bail!("ANE DFlash output head projection cancelled");
        }
        match output {
            PendingAneOutput::Tokens(proposal) => {
                validate_ane_tokens(&proposal.tokens, self.profile.vocabulary)?;
                Ok(proposal)
            }
            PendingAneOutput::HiddenStates {
                rows,
                width,
                data,
                vocabulary,
                ingest_elapsed,
            } => {
                let tokens = if rows == 0 {
                    Vec::new()
                } else {
                    project_and_validate_tokens(
                        &data,
                        rows,
                        width,
                        None,
                        vocabulary,
                        self.output_projector.as_deref(),
                        cancel,
                    )?
                };
                Ok(AneProposal {
                    tokens,
                    ingest_elapsed,
                })
            }
        }
    }

    pub fn propose(
        &self,
        seq_id: i32,
        anchor_position: i32,
        anchor: i32,
        max_tokens: usize,
    ) -> Result<Vec<i32>> {
        self.validate_propose_inputs(seq_id, anchor_position, max_tokens)?;
        #[cfg(feature = "ane-scheduler")]
        let pending = {
            let grant = schedule_ane_grant(&self.scheduler, self.ane_request(), None)?;
            self.propose_ane_with_grant(grant, None, seq_id, anchor_position, anchor, max_tokens)?
        };
        #[cfg(not(feature = "ane-scheduler"))]
        let pending = self.propose_ane_direct(None, seq_id, anchor_position, anchor, max_tokens)?;
        let proposal = pending
            .context("ANE DFlash lane state changed during proposal")?
            .finish()?;
        Ok(proposal.tokens)
    }

    /// Execute a proposal without a caller-supplied `AneGrant`.
    /// When `ane-scheduler` is disabled, this checks out the lock-free direct
    /// execution slot directly; when enabled via workspace feature unification,
    /// it acquires an internal grant from `self.scheduler()`.
    /// Returns `Ok(None)` without mutating Core ML state when `expected_generation`
    /// no longer matches the lane.
    pub fn propose_ane_direct(
        &self,
        expected_generation: Option<LaneGeneration>,
        seq_id: i32,
        anchor_position: i32,
        anchor: i32,
        max_tokens: usize,
    ) -> Result<Option<PendingAneProposal>> {
        self.validate_propose_inputs(seq_id, anchor_position, max_tokens)?;
        #[cfg(feature = "ane-scheduler")]
        {
            let grant = schedule_ane_grant(&self.scheduler, self.ane_request(), None)?;
            self.propose_ane_with_grant(
                grant,
                expected_generation,
                seq_id,
                anchor_position,
                anchor,
                max_tokens,
            )
        }
        #[cfg(not(feature = "ane-scheduler"))]
        {
            let mut scratch = self.exec_slot.checkout();
            self.propose_ane_inner(
                &mut scratch,
                expected_generation,
                seq_id,
                anchor_position,
                anchor,
                max_tokens,
            )
        }
    }

    /// Execute a proposal using a pre-acquired `AneGrant` so callers can
    /// acquire scheduler capacity without holding outer runtime or draft locks.
    /// Returns `Ok(None)` without mutating Core ML state when `expected_generation`
    /// no longer matches the lane.
    #[cfg(feature = "ane-scheduler")]
    pub fn propose_ane_with_grant(
        &self,
        grant: AneGrant,
        expected_generation: Option<LaneGeneration>,
        seq_id: i32,
        anchor_position: i32,
        anchor: i32,
        max_tokens: usize,
    ) -> Result<Option<PendingAneProposal>> {
        self.validate_propose_inputs(seq_id, anchor_position, max_tokens)?;
        let lane_idx = self.lane_index(seq_id)?;
        self.exec_pool
            .run_with_affinity(
                grant,
                Some(RunnerAffinity::from_lanes(&[lane_idx.get()])),
                |scratch, _grant| {
                    self.propose_ane_inner(
                        scratch,
                        expected_generation,
                        seq_id,
                        anchor_position,
                        anchor,
                        max_tokens,
                    )
                },
            )
            .context("check out ANE DFlash execution scratch")?
    }

    /// Executes optional pre-ingest truncation, pending feature ingest,
    /// optional pre-propose truncation, and Core ML body proposal under one
    /// `CheckedOutLane` checkout fenced by `expected_generation`.
    /// Returns `Ok(None)` without mutating the lane when the lane is absent or
    /// `generation != expected_generation`.
    #[expect(
        clippy::too_many_arguments,
        reason = "single-checkout fenced ANE body transaction across optional truncate, ingest, and propose"
    )]
    pub fn ingest_and_propose_body(
        &self,
        seq_id: i32,
        expected_generation: LaneGeneration,
        clear_before_ingest: Option<u64>,
        pending_ingest: Option<(u64, &[i32], &[f32])>,
        clear_before_propose: Option<u64>,
        anchor: i32,
        anchor_position: u64,
        max_drafts: usize,
        cancel: Option<&AtomicBool>,
    ) -> Result<Option<AneBodyOutcome>> {
        let Ok(lane_idx) = self.lane_index(seq_id) else {
            return Ok(None);
        };
        if self.lanes.generation(lane_idx) != expected_generation {
            return Ok(None);
        }
        if cancel.is_some_and(|flag| flag.load(Ordering::Relaxed)) {
            return Err(AneCancelledBeforeMutation.into());
        }
        let anchor_position = i32::try_from(anchor_position)
            .context("ANE DFlash anchor position exceeds i32::MAX")?;
        self.validate_propose_inputs(seq_id, anchor_position, max_drafts)?;
        let ingest_rows = match pending_ingest {
            Some((_, positions, features)) if !positions.is_empty() => {
                let width = self
                    .profile
                    .feature_width()
                    .context("invalid DFlash feature width")?;
                validate_pending_rows(width, features, positions)?;
                Some((width, positions, features))
            }
            _ => None,
        };
        #[cfg(feature = "ane-scheduler")]
        {
            let grant = schedule_ane_grant(&self.scheduler, self.ane_request(), cancel)?;
            self.exec_pool
                .run_with_affinity(
                    grant,
                    Some(RunnerAffinity::from_lanes(&[lane_idx.get()])),
                    |scratch, _grant| {
                        self.ingest_and_propose_body_inner(
                            scratch,
                            lane_idx,
                            expected_generation,
                            clear_before_ingest,
                            ingest_rows,
                            clear_before_propose,
                            anchor,
                            anchor_position,
                            max_drafts,
                            cancel,
                        )
                    },
                )
                .context("check out ANE DFlash execution scratch")?
        }
        #[cfg(not(feature = "ane-scheduler"))]
        {
            let mut scratch = self.exec_slot.checkout();
            self.ingest_and_propose_body_inner(
                &mut scratch,
                lane_idx,
                expected_generation,
                clear_before_ingest,
                ingest_rows,
                clear_before_propose,
                anchor,
                anchor_position,
                max_drafts,
                cancel,
            )
        }
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "runs fenced truncate, ingest, and Core ML body proposal under one lane checkout"
    )]
    fn ingest_and_propose_body_inner(
        &self,
        scratch: &mut DraftExecScratch,
        lane_idx: LaneIndex,
        expected_generation: LaneGeneration,
        clear_before_ingest: Option<u64>,
        pending_ingest: Option<(usize, &[i32], &[f32])>,
        clear_before_propose: Option<u64>,
        anchor: i32,
        anchor_position: i32,
        max_drafts: usize,
        cancel: Option<&AtomicBool>,
    ) -> Result<Option<AneBodyOutcome>> {
        let mut lane = self.lanes.checkout_single(lane_idx, &self.coreml);
        if self.lanes.generation(lane_idx) != expected_generation {
            return Ok(None);
        }
        if cancel.is_some_and(|flag| flag.load(Ordering::Relaxed)) {
            return Err(AneCancelledBeforeMutation.into());
        }
        let compute_started = Instant::now();
        if let Some(from) = clear_before_ingest {
            truncate_lane(&mut lane, i32::try_from(from).unwrap_or(i32::MAX));
        }
        if let Some((width, positions, features)) = pending_ingest {
            buffer_pending_rows(
                &mut lane.pending,
                self.context.get(),
                width,
                features,
                positions,
            )?;
        }
        if let Some(from) = clear_before_propose {
            truncate_lane(&mut lane, i32::try_from(from).unwrap_or(i32::MAX));
        }
        let pending =
            self.propose_checked_out_lane(scratch, &mut lane, anchor_position, anchor, max_drafts)?;
        let output = pending.into_output()?;
        Ok(Some(AneBodyOutcome {
            output,
            compute_elapsed: compute_started.elapsed(),
        }))
    }

    /// Executes a batch of lane body proposals across one or more `B`-lane Core ML
    /// invocations (`propose_b{B}_r{R}`), transparently falling back to `B=1` when
    /// `requests.len() == 1` or no matching `B` bucket exists.
    ///
    /// Guarantees per-lane generation fencing, per-lane cancellation and error
    /// isolation, deadlock-free ascending-lane checkout, and pure post-wait
    /// `compute_elapsed` / `compute_us()` attribution.
    pub fn ingest_and_propose_body_batch(
        &self,
        requests: Vec<BatchedBodyRequest>,
    ) -> Vec<Result<Option<AneBodyProposal>>> {
        if requests.is_empty() {
            return Vec::new();
        }
        let total = requests.len();
        let mut results: Vec<Option<Result<Option<AneBodyProposal>>>> =
            (0..total).map(|_| None).collect();
        let (mut primary, overflow) = self.preflight_batch_requests(requests, &mut results);
        // Sort by ascending lane index before draining `B`-lane cohorts so group
        // membership, `RunnerAffinity`, and `BatchedSlotResidency` are permutation-invariant.
        primary.sort_by_key(|item| item.lane_idx);

        let mut supported = self.coreml.supported_batch_lanes();
        supported.sort_unstable_by(|a, b| b.cmp(a));

        while !primary.is_empty() {
            let batch_b = if primary.len() == 1 {
                None
            } else {
                supported.iter().copied().find(|&b| b <= primary.len())
            };
            match batch_b {
                Some(b) => {
                    let group: Vec<ValidBatchRequest> = primary.drain(..b).collect();
                    self.execute_batched_group(group).scatter_into(&mut results);
                }
                None => {
                    let item = primary.remove(0);
                    let idx = item.idx;
                    results[idx] = Some(self.run_solo_request(item));
                }
            }
        }

        for item in overflow {
            let idx = item.idx;
            results[idx] = Some(self.run_solo_request(item));
        }

        results
            .into_iter()
            .map(|entry| entry.unwrap_or_else(|| Err(anyhow!("missing ANE batch lane result"))))
            .collect()
    }

    fn preflight_batch_requests(
        &self,
        requests: Vec<BatchedBodyRequest>,
        results: &mut [Option<Result<Option<AneBodyProposal>>>],
    ) -> (Vec<ValidBatchRequest>, Vec<ValidBatchRequest>) {
        let mut primary = Vec::with_capacity(requests.len());
        let mut overflow = Vec::new();
        let mut seen_lanes = HashSet::with_capacity(requests.len());

        for (idx, req) in requests.into_iter().enumerate() {
            let Ok(lane_idx) = self.lane_index(req.seq_id) else {
                results[idx] = Some(Ok(None));
                continue;
            };
            if self.lanes.generation(lane_idx) != req.expected_generation {
                results[idx] = Some(Ok(None));
                continue;
            }
            if req
                .cancel
                .as_ref()
                .is_some_and(CancellationToken::is_cancelled)
            {
                results[idx] = Some(Err(AneCancelledBeforeMutation.into()));
                continue;
            }
            let anchor_position = match i32::try_from(req.anchor_position)
                .context("ANE DFlash anchor position exceeds i32::MAX")
                .and_then(|pos| {
                    self.validate_propose_inputs(req.seq_id, pos, req.max_drafts)?;
                    Ok(pos)
                }) {
                Ok(pos) => pos,
                Err(err) => {
                    results[idx] = Some(Err(err));
                    continue;
                }
            };
            if usize::try_from(req.anchor)
                .ok()
                .is_none_or(|token| token >= self.profile.vocabulary)
            {
                results[idx] = Some(Err(anyhow!(
                    "ANE DFlash anchor token {} is invalid",
                    req.anchor
                )));
                continue;
            }
            let ingest_width = match req.pending_ingest.as_ref() {
                Some((_, positions, features)) if !positions.is_empty() => {
                    match self
                        .profile
                        .feature_width()
                        .context("invalid DFlash feature width")
                        .and_then(|width| {
                            validate_pending_rows(width, features, positions)?;
                            Ok(Some(width))
                        }) {
                        Ok(w) => w,
                        Err(err) => {
                            results[idx] = Some(Err(err));
                            continue;
                        }
                    }
                }
                _ => None,
            };
            let valid = ValidBatchRequest {
                idx,
                lane_idx,
                anchor_position,
                ingest_width,
                req,
            };
            if seen_lanes.insert(lane_idx) {
                primary.push(valid);
            } else {
                overflow.push(valid);
            }
        }

        (primary, overflow)
    }

    fn execute_batched_group(&self, group: Vec<ValidBatchRequest>) -> GroupBatchOutcome {
        if group.is_empty() {
            return GroupBatchOutcome {
                outcomes: Vec::new(),
            };
        }
        let (ordered_batch, dup_overflow) =
            OrderedLaneBatch::partition(group, |item| item.lane_idx);
        #[cfg(feature = "ane-scheduler")]
        let mut outcomes = {
            let affinity = ordered_batch.affinity();
            let group_indices: Vec<usize> = ordered_batch.items().map(|item| item.idx).collect();
            match schedule_ane_grant(&self.scheduler, self.ane_request(), None) {
                Ok(grant) => match self.exec_pool.run_with_affinity(
                    grant,
                    Some(affinity),
                    |scratch, _grant| self.execute_batched_checked_out(scratch, ordered_batch),
                ) {
                    Ok(group_outcomes) => group_outcomes,
                    Err(err) => group_indices
                        .into_iter()
                        .map(|caller_idx| {
                            (
                                caller_idx,
                                Err(anyhow!("check out ANE DFlash execution scratch: {err}")),
                            )
                        })
                        .collect(),
                },
                Err(err) => ordered_batch
                    .into_items()
                    .into_iter()
                    .map(|item| (item.idx, Err(anyhow!("{err}"))))
                    .collect(),
            }
        };
        #[cfg(not(feature = "ane-scheduler"))]
        let mut outcomes = {
            let mut scratch = self.exec_slot.checkout();
            self.execute_batched_checked_out(&mut scratch, ordered_batch)
        };
        for item in dup_overflow {
            let idx = item.idx;
            outcomes.push((idx, self.run_solo_request(item)));
        }
        GroupBatchOutcome { outcomes }
    }

    fn execute_batched_checked_out(
        &self,
        scratch: &mut DraftExecScratch,
        batch: OrderedLaneBatch<ValidBatchRequest>,
    ) -> Vec<BatchSlotOutcome> {
        let batch_b = batch.len();
        #[cfg(feature = "ane-scheduler")]
        let expected_affinity = batch.affinity();
        let checkout = self.lanes.checkout_ordered_batch(batch, &self.coreml);
        #[cfg(feature = "ane-scheduler")]
        debug_assert_eq!(checkout.affinity(), expected_affinity);
        let mut outcomes: Vec<BatchSlotOutcome> = Vec::with_capacity(batch_b);
        let mut active: Vec<(ValidBatchRequest, CheckedOutLane<'_>)> = Vec::with_capacity(batch_b);
        for (item, lane) in checkout.into_entries() {
            if self.lanes.generation(item.lane_idx) != item.req.expected_generation {
                outcomes.push((item.idx, Ok(None)));
                continue;
            }
            if item
                .req
                .cancel
                .as_ref()
                .is_some_and(CancellationToken::is_cancelled)
            {
                outcomes.push((item.idx, Err(AneCancelledBeforeMutation.into())));
                continue;
            }
            active.push((item, lane));
        }

        if active.len() < batch_b || active.len() < 2 {
            for (item, mut lane) in active {
                let idx = item.idx;
                outcomes.push((idx, self.run_checked_out_solo(scratch, item, &mut lane)));
            }
            return outcomes;
        }

        let max_needed = active
            .iter()
            .map(|(item, lane)| {
                let pending_len = projected_pending_len(lane, item, self.context.get());
                item.req
                    .max_drafts
                    .max(pending_len.saturating_sub(1))
                    .min(self.max_proposals)
            })
            .max()
            .unwrap_or(0);
        let Some(batched_idx) = self.coreml.batched_bucket_index_for(batch_b, max_needed) else {
            for (item, mut lane) in active {
                let idx = item.idx;
                outcomes.push((idx, self.run_checked_out_solo(scratch, item, &mut lane)));
            }
            return outcomes;
        };
        let bucket_rows = scratch.host.batched_propose[batched_idx.as_usize()].rows;
        if bucket_rows.max_proposals() < max_needed {
            for (item, mut lane) in active {
                let idx = item.idx;
                outcomes.push((idx, self.run_checked_out_solo(scratch, item, &mut lane)));
            }
            return outcomes;
        }
        let bucket_rows = bucket_rows.get();

        let compute_started = Instant::now();
        let mut slot_errors: Vec<Option<anyhow::Error>> = (0..batch_b).map(|_| None).collect();
        for (slot_idx, (item, lane)) in active.iter_mut().enumerate() {
            let expected_pending_len = projected_pending_len(lane, item, self.context.get());
            if let Some(from) = item.req.clear_before_ingest {
                truncate_lane(lane, i32::try_from(from).unwrap_or(i32::MAX));
            }
            if let (Some(width), Some((_, positions, features))) =
                (item.ingest_width, item.req.pending_ingest.as_ref())
                && let Err(err) = buffer_pending_rows(
                    &mut lane.pending,
                    self.context.get(),
                    width,
                    features,
                    positions,
                )
            {
                slot_errors[slot_idx] = Some(err);
                continue;
            }
            if let Some(from) = item.req.clear_before_propose {
                truncate_lane(lane, i32::try_from(from).unwrap_or(i32::MAX));
            }
            debug_assert_eq!(lane.pending.len(), expected_pending_len);
        }

        if slot_errors.iter().any(Option::is_some) {
            for ((item, mut lane), err) in active.into_iter().zip(slot_errors) {
                let idx = item.idx;
                let res = match err {
                    Some(err) => {
                        clear_lane(&mut lane, &self.coreml);
                        Err(err)
                    }
                    None => {
                        self.run_checked_out_solo_buffered(scratch, item, &mut lane, Duration::ZERO)
                    }
                };
                outcomes.push((idx, res));
            }
            return outcomes;
        }

        let mut ingest_elapsed_per_lane = vec![Duration::ZERO; batch_b];
        for (slot, (item, lane)) in active.iter_mut().enumerate() {
            if lane.pending.len() > bucket_rows {
                let ing_started = Instant::now();
                if let Err(err) = self.drain_excess_pending_for_batch(scratch, lane, bucket_rows) {
                    slot_errors[slot] = Some(err);
                    break;
                }
                ingest_elapsed_per_lane[slot] = ing_started.elapsed();
            }
            if item
                .req
                .cancel
                .as_ref()
                .is_some_and(CancellationToken::is_cancelled)
            {
                slot_errors[slot] = Some(anyhow!("ANE DFlash body proposal cancelled"));
                break;
            }
        }
        if slot_errors.iter().any(Option::is_some) {
            for (((item, mut lane), err), prior_ingest_elapsed) in active
                .into_iter()
                .zip(slot_errors)
                .zip(ingest_elapsed_per_lane)
            {
                let idx = item.idx;
                let res = match err {
                    Some(err) => {
                        clear_lane(&mut lane, &self.coreml);
                        Err(err)
                    }
                    None => self.run_checked_out_solo_buffered(
                        scratch,
                        item,
                        &mut lane,
                        prior_ingest_elapsed,
                    ),
                };
                outcomes.push((idx, res));
            }
            return outcomes;
        }

        let feature_width = match self
            .profile
            .feature_width()
            .context("invalid DFlash feature width")
        {
            Ok(w) => w,
            Err(err) => {
                let msg = format!("{err}");
                for (item, mut lane) in active {
                    clear_lane(&mut lane, &self.coreml);
                    outcomes.push((item.idx, Err(anyhow!("{msg}"))));
                }
                return outcomes;
            }
        };
        let width = self.profile.width;
        let rotary_width = self.profile.rotary_width;
        let batched_buf = &mut scratch.host.batched_propose[batched_idx.as_usize()];

        for (slot_idx, (item, lane)) in active.iter_mut().enumerate() {
            let slot_buf = &mut batched_buf.staged_slots[slot_idx];
            slot_buf.copy_from_slice(&lane.slots);
            if let Err(err) = self.prepare_lane_propose_inputs(
                slot_buf,
                &mut batched_buf.lane_propose,
                item.anchor_position,
                lane.pending.iter_prefix(lane.pending.len()),
            ) {
                slot_errors[slot_idx] = Some(err);
                break;
            }
            if let Err(err) = self
                .embeddings
                .read_into(item.req.anchor, &mut scratch.host.anchor)
            {
                slot_errors[slot_idx] = Some(err);
                break;
            }

            let solo_propose = &batched_buf.lane_propose;
            batched_buf.staged_written_slots[slot_idx].clear();
            batched_buf.staged_written_slots[slot_idx]
                .extend_from_slice(&solo_propose.written_slots);
            match self.features_layout {
                FeaturesLayout::FlatChannels => {
                    for c in 0..feature_width {
                        let src_off = c * bucket_rows;
                        let dst_off = c * (batch_b * bucket_rows) + slot_idx * bucket_rows;
                        batched_buf.features[dst_off..dst_off + bucket_rows].copy_from_slice(
                            &solo_propose.features[src_off..src_off + bucket_rows],
                        );
                    }
                }
                FeaturesLayout::TapPackedWidth => {
                    let taps = self.profile.target_layers.len();
                    for h in 0..width {
                        for t in 0..taps {
                            let src_off = h * (taps * bucket_rows) + t * bucket_rows;
                            let dst_off = h * (taps * batch_b * bucket_rows)
                                + t * (batch_b * bucket_rows)
                                + slot_idx * bucket_rows;
                            batched_buf.features[dst_off..dst_off + bucket_rows].copy_from_slice(
                                &solo_propose.features[src_off..src_off + bucket_rows],
                            );
                        }
                    }
                }
            }
            let context_len = self.context.get();
            let write_len = bucket_rows * context_len;
            batched_buf.write[slot_idx * write_len..(slot_idx + 1) * write_len]
                .copy_from_slice(&solo_propose.write);
            let rope_len = bucket_rows * rotary_width;
            batched_buf.ctx_cos[slot_idx * rope_len..(slot_idx + 1) * rope_len]
                .copy_from_slice(&solo_propose.ctx_cos);
            batched_buf.ctx_sin[slot_idx * rope_len..(slot_idx + 1) * rope_len]
                .copy_from_slice(&solo_propose.ctx_sin);
            batched_buf.q_cos[slot_idx * rope_len..(slot_idx + 1) * rope_len]
                .copy_from_slice(&solo_propose.q_cos);
            batched_buf.q_sin[slot_idx * rope_len..(slot_idx + 1) * rope_len]
                .copy_from_slice(&solo_propose.q_sin);
            let mask_len = bucket_rows * (context_len + bucket_rows);
            batched_buf.mask[slot_idx * mask_len..(slot_idx + 1) * mask_len]
                .copy_from_slice(&solo_propose.mask);
            for c in 0..width {
                batched_buf.anchor[c * batch_b + slot_idx] = scratch.host.anchor[c];
            }
        }
        if slot_errors.iter().any(Option::is_some) {
            for (((item, mut lane), err), prior_ingest_elapsed) in active
                .into_iter()
                .zip(slot_errors)
                .zip(ingest_elapsed_per_lane)
            {
                let idx = item.idx;
                let res = match err {
                    Some(err) => {
                        clear_lane(&mut lane, &self.coreml);
                        Err(err)
                    }
                    None => self.run_checked_out_solo_buffered(
                        scratch,
                        item,
                        &mut lane,
                        prior_ingest_elapsed,
                    ),
                };
                outcomes.push((idx, res));
            }
            return outcomes;
        }

        let batched_result = crate::trace_span("ane.dflash.coreml_predict_batched", || {
            let mut state_refs: Vec<&mut CoreMlLaneState> = active
                .iter_mut()
                .map(|(_, lane)| {
                    lane.state_dirty = true;
                    &mut lane.coreml_state
                })
                .collect();
            let batched_buf = &scratch.host.batched_propose[batched_idx.as_usize()];
            let written_refs: Vec<&[usize]> = batched_buf
                .staged_written_slots
                .iter()
                .map(Vec::as_slice)
                .collect();
            self.coreml.predict_batched(
                &mut scratch.coreml,
                &mut state_refs,
                &BatchedProposeInputs {
                    bucket_index: batched_idx,
                    features: &batched_buf.features,
                    write: &batched_buf.write,
                    ctx_cos: &batched_buf.ctx_cos,
                    ctx_sin: &batched_buf.ctx_sin,
                    anchor: &batched_buf.anchor,
                    q_cos: &batched_buf.q_cos,
                    q_sin: &batched_buf.q_sin,
                    mask: &batched_buf.mask,
                    written_slots: &written_refs,
                },
            )
        });

        match batched_result {
            Ok(raw_outputs) => {
                #[cfg(feature = "ane-scheduler")]
                self.resident_warm.store(true, Ordering::Relaxed);
                let compute_elapsed = compute_started.elapsed();
                let staged_slots =
                    &scratch.host.batched_propose[batched_idx.as_usize()].staged_slots;
                for (((item, mut lane), raw), (new_slots, ingest_elapsed)) in active
                    .into_iter()
                    .zip(raw_outputs)
                    .zip(staged_slots.iter().zip(ingest_elapsed_per_lane))
                {
                    lane.slots.copy_from_slice(new_slots);
                    lane.pending.clear();
                    let pending = PendingAneProposal {
                        raw,
                        output_projector: self.output_projector.clone(),
                        max_tokens: item.req.max_drafts,
                        vocabulary: self.profile.vocabulary,
                        ingest_elapsed,
                    };
                    outcomes.push((
                        item.idx,
                        pending.into_output().map(|output| {
                            Some(AneBodyOutcome {
                                output,
                                compute_elapsed,
                            })
                        }),
                    ));
                }
            }
            Err(err) => {
                let msg = format!("{err}");
                for (item, mut lane) in active {
                    clear_lane(&mut lane, &self.coreml);
                    outcomes.push((item.idx, Err(anyhow!("{msg}"))));
                }
            }
        }
        outcomes
    }

    fn drain_excess_pending_for_batch(
        &self,
        scratch: &mut DraftExecScratch,
        lane: &mut AneLane,
        bucket_rows: usize,
    ) -> Result<()> {
        crate::trace_span("ane.dflash.ingest", || -> Result<()> {
            if let Some(chunk_rows) = scratch.host.ingest.as_ref().map(|ing| ing.rows) {
                while lane.pending.len() > bucket_rows {
                    let take = lane.pending.len().min(chunk_rows);
                    self.run_ingest_chunk(scratch, lane, take)?;
                }
            } else {
                let fallback_idx = self.coreml.bucket_index_for(bucket_rows.saturating_sub(1));
                let fallback_rows = scratch.host.propose[fallback_idx.as_usize()].rows.get();
                let mask_token = i32::try_from(self.profile.mask_token)
                    .context("ANE DFlash mask token overflows i32")?;
                while lane.pending.len() > bucket_rows {
                    let take = (lane.pending.len() - bucket_rows).min(fallback_rows);
                    let after = lane
                        .pending
                        .get(take - 1)
                        .map(|row| row.position.saturating_add(1))
                        .unwrap_or(0);
                    self.run_predict(scratch, lane, fallback_idx, after, mask_token, take)?;
                }
            }
            Ok(())
        })
    }

    fn run_solo_request(&self, item: ValidBatchRequest) -> Result<Option<AneBodyProposal>> {
        let cancel_flag = item.req.cancel.as_ref().map(CancellationToken::as_atomic);
        let pending_arg = item
            .req
            .pending_ingest
            .as_ref()
            .map(|(end, pos, feat)| (*end, pos.as_slice(), feat.as_slice()));
        self.ingest_and_propose_body(
            item.req.seq_id,
            item.req.expected_generation,
            item.req.clear_before_ingest,
            pending_arg,
            item.req.clear_before_propose,
            item.req.anchor,
            item.req.anchor_position,
            item.req.max_drafts,
            cancel_flag,
        )
    }

    fn run_checked_out_solo(
        &self,
        scratch: &mut DraftExecScratch,
        item: ValidBatchRequest,
        lane: &mut AneLane,
    ) -> Result<Option<AneBodyProposal>> {
        if self.lanes.generation(item.lane_idx) != item.req.expected_generation {
            return Ok(None);
        }
        if item
            .req
            .cancel
            .as_ref()
            .is_some_and(CancellationToken::is_cancelled)
        {
            return Err(AneCancelledBeforeMutation.into());
        }
        let compute_started = Instant::now();
        if let Some(from) = item.req.clear_before_ingest {
            truncate_lane(lane, i32::try_from(from).unwrap_or(i32::MAX));
        }
        if let (Some(width), Some((_, positions, features))) =
            (item.ingest_width, item.req.pending_ingest.as_ref())
        {
            buffer_pending_rows(
                &mut lane.pending,
                self.context.get(),
                width,
                features,
                positions,
            )?;
        }
        if let Some(from) = item.req.clear_before_propose {
            truncate_lane(lane, i32::try_from(from).unwrap_or(i32::MAX));
        }
        let pending = self.propose_checked_out_lane(
            scratch,
            lane,
            item.anchor_position,
            item.req.anchor,
            item.req.max_drafts,
        )?;
        let output = pending.into_output()?;
        Ok(Some(AneBodyOutcome {
            output,
            compute_elapsed: compute_started.elapsed(),
        }))
    }

    fn run_checked_out_solo_buffered(
        &self,
        scratch: &mut DraftExecScratch,
        item: ValidBatchRequest,
        lane: &mut AneLane,
        prior_ingest_elapsed: Duration,
    ) -> Result<Option<AneBodyProposal>> {
        if self.lanes.generation(item.lane_idx) != item.req.expected_generation {
            return Ok(None);
        }
        if item
            .req
            .cancel
            .as_ref()
            .is_some_and(CancellationToken::is_cancelled)
        {
            clear_lane(lane, &self.coreml);
            bail!("ANE DFlash body proposal cancelled");
        }
        let compute_started = Instant::now();
        let mut pending = match self.propose_checked_out_lane(
            scratch,
            lane,
            item.anchor_position,
            item.req.anchor,
            item.req.max_drafts,
        ) {
            Ok(pending) => pending,
            Err(err) => {
                clear_lane(lane, &self.coreml);
                return Err(err);
            }
        };
        pending.ingest_elapsed = pending.ingest_elapsed.saturating_add(prior_ingest_elapsed);
        let output = match pending.into_output() {
            Ok(output) => output,
            Err(err) => {
                clear_lane(lane, &self.coreml);
                return Err(err);
            }
        };
        Ok(Some(AneBodyOutcome {
            output,
            compute_elapsed: compute_started
                .elapsed()
                .saturating_add(prior_ingest_elapsed),
        }))
    }

    fn propose_ane_inner(
        &self,
        scratch: &mut DraftExecScratch,
        expected_generation: Option<LaneGeneration>,
        seq_id: i32,
        anchor_position: i32,
        anchor: i32,
        max_tokens: usize,
    ) -> Result<Option<PendingAneProposal>> {
        let lane_idx = self.lane_index(seq_id)?;
        let mut lane = self.lanes.checkout_single(lane_idx, &self.coreml);
        if expected_generation.is_some_and(|expected| self.lanes.generation(lane_idx) != expected) {
            return Ok(None);
        }
        self.propose_checked_out_lane(scratch, &mut lane, anchor_position, anchor, max_tokens)
            .map(Some)
    }

    fn propose_checked_out_lane(
        &self,
        scratch: &mut DraftExecScratch,
        lane: &mut AneLane,
        anchor_position: i32,
        anchor: i32,
        max_tokens: usize,
    ) -> Result<PendingAneProposal> {
        let needed_tokens = max_tokens
            .max(lane.pending.len().saturating_sub(1))
            .min(self.max_proposals);
        let bucket_index = self.coreml.bucket_index_for(needed_tokens);
        let bucket_rows = scratch.host.propose[bucket_index.as_usize()].rows.get();
        let ingest_elapsed = if lane.pending.len() > bucket_rows {
            let started = Instant::now();
            crate::trace_span("ane.dflash.ingest", || -> Result<()> {
                if let Some(chunk_rows) = scratch.host.ingest.as_ref().map(|ing| ing.rows) {
                    while lane.pending.len() > bucket_rows {
                        let take = lane.pending.len().min(chunk_rows);
                        self.run_ingest_chunk(scratch, lane, take)?;
                    }
                } else {
                    while lane.pending.len() > bucket_rows {
                        let after = lane
                            .pending
                            .get(bucket_rows - 1)
                            .expect("nonempty chunk")
                            .position
                            + 1;
                        let _ = self.run_predict(
                            scratch,
                            lane,
                            bucket_index,
                            after,
                            self.profile.mask_token as i32,
                            bucket_rows,
                        )?;
                    }
                }
                Ok(())
            })?;
            started.elapsed()
        } else {
            Duration::ZERO
        };
        let remaining = lane.pending.len();
        let raw = self.run_predict(
            scratch,
            lane,
            bucket_index,
            anchor_position,
            anchor,
            remaining,
        )?;
        Ok(PendingAneProposal {
            raw,
            output_projector: self.output_projector.clone(),
            max_tokens,
            vocabulary: self.profile.vocabulary,
            ingest_elapsed,
        })
    }

    fn validate_propose_inputs(
        &self,
        seq_id: i32,
        anchor_position: i32,
        max_tokens: usize,
    ) -> Result<()> {
        if max_tokens > self.max_proposals {
            bail!("ANE DFlash proposal count exceeds the compiled block width");
        }
        if anchor_position < 0 {
            bail!("ANE DFlash anchor position is negative");
        }
        if self.coreml.is_body_only() && self.output_projector.is_none() {
            bail!("body_only ANE draft requires an OutputHeadProjector");
        }
        let _ = self.lane_index(seq_id)?;
        Ok(())
    }

    fn run_ingest_chunk(
        &self,
        scratch: &mut DraftExecScratch,
        lane: &mut AneLane,
        take: usize,
    ) -> Result<()> {
        let context = self.context.get();
        let rotary_width = self.profile.rotary_width;
        let rope_base = self.profile.rope_base;
        let prep_res = crate::trace_span("ane.dflash.host_prep", || -> Result<()> {
            let ingest = scratch
                .host
                .ingest
                .as_mut()
                .context("ANE DFlash ingest scratch missing")?;
            scratch.host.slots.copy_from_slice(&lane.slots);
            prepare_context_inputs(
                lane.pending.iter_prefix(take),
                context,
                ingest.rows,
                self.features_layout,
                self.profile.width,
                self.profile.target_layers.len(),
                rotary_width,
                rope_base,
                &mut scratch.host.slots,
                &mut ingest.features,
                &mut ingest.write,
                &mut ingest.ctx_positions,
                &mut ingest.ctx_cos,
                &mut ingest.ctx_sin,
                &mut ingest.written_slots,
            )
        });
        prep_res?;
        lane.pending.consume_front(take);
        let predict_res = crate::trace_span("ane.dflash.coreml_predict", || {
            let ingest = scratch
                .host
                .ingest
                .as_ref()
                .context("ANE DFlash ingest scratch missing")?;
            lane.state_dirty = true;
            self.coreml.predict_ingest(
                &mut scratch.coreml,
                &mut lane.coreml_state,
                &IngestInputs {
                    features: &ingest.features,
                    write: &ingest.write,
                    ctx_cos: &ingest.ctx_cos,
                    ctx_sin: &ingest.ctx_sin,
                    written_slots: &ingest.written_slots,
                },
            )
        });
        if let Err(err) = predict_res {
            clear_lane(lane, &self.coreml);
            return Err(err);
        }
        lane.slots.copy_from_slice(&scratch.host.slots);
        Ok(())
    }

    fn prepare_lane_propose_inputs<'a>(
        &self,
        slots: &mut [Option<i32>],
        propose: &mut ProposeScratchBuffers,
        anchor_position: i32,
        rows: impl Iterator<Item = &'a FeatureRow>,
    ) -> Result<()> {
        let context = self.context.get();
        let context_i32 = self.context.as_i32();
        let block_rows = propose.rows.get();
        prepare_context_inputs(
            rows,
            context,
            block_rows,
            self.features_layout,
            self.profile.width,
            self.profile.target_layers.len(),
            self.profile.rotary_width,
            self.profile.rope_base,
            slots,
            &mut propose.features,
            &mut propose.write,
            &mut propose.ctx_positions,
            &mut propose.ctx_cos,
            &mut propose.ctx_sin,
            &mut propose.written_slots,
        )?;
        for (index, slot) in propose.query_positions.iter_mut().enumerate() {
            *slot = anchor_position + index as i32;
        }
        rope_into(
            &propose.query_positions,
            self.profile.rotary_width,
            self.profile.rope_base,
            &mut propose.q_cos,
            &mut propose.q_sin,
        );
        propose.mask.fill(ATTENTION_MASK_NEG_INF_F16);
        for row in 0..block_rows {
            let offset = row * (context + block_rows);
            for (slot, position) in slots.iter().enumerate() {
                if position.is_some_and(|position| {
                    position < anchor_position && position >= anchor_position - context_i32
                }) {
                    propose.mask[offset + slot] = f16::ZERO;
                }
            }
            let visible = if self.profile.causal {
                row + 1
            } else {
                block_rows
            };
            propose.mask[offset + context..offset + context + visible].fill(f16::ZERO);
        }
        Ok(())
    }

    fn run_predict(
        &self,
        scratch: &mut DraftExecScratch,
        lane: &mut AneLane,
        bucket_index: BucketIndex,
        anchor_position: i32,
        anchor: i32,
        take: usize,
    ) -> Result<PredictOutput> {
        let prep_res = crate::trace_span("ane.dflash.host_prep", || -> Result<()> {
            let propose = &mut scratch.host.propose[bucket_index.as_usize()];
            scratch.host.slots.copy_from_slice(&lane.slots);
            self.prepare_lane_propose_inputs(
                &mut scratch.host.slots,
                propose,
                anchor_position,
                lane.pending.iter_prefix(take),
            )
        });
        prep_res?;
        crate::trace_span("ane.dflash.embed_read", || {
            self.embeddings.read_into(anchor, &mut scratch.host.anchor)
        })?;
        lane.pending.consume_front(take);
        let predict_res = crate::trace_span("ane.dflash.coreml_predict", || {
            let propose = &scratch.host.propose[bucket_index.as_usize()];
            lane.state_dirty = true;
            self.coreml.predict(
                &mut scratch.coreml,
                &mut lane.coreml_state,
                &ProposeInputs {
                    bucket_index,
                    features: &propose.features,
                    write: &propose.write,
                    ctx_cos: &propose.ctx_cos,
                    ctx_sin: &propose.ctx_sin,
                    anchor: &scratch.host.anchor,
                    q_cos: &propose.q_cos,
                    q_sin: &propose.q_sin,
                    mask: &propose.mask,
                    written_slots: &propose.written_slots,
                },
            )
        });
        let predicted = match predict_res {
            Ok(predicted) => predicted,
            Err(err) => {
                clear_lane(lane, &self.coreml);
                return Err(err);
            }
        };
        #[cfg(feature = "ane-scheduler")]
        self.resident_warm.store(true, Ordering::Relaxed);
        lane.slots.copy_from_slice(&scratch.host.slots);
        Ok(predicted)
    }

    pub fn truncate(&self, seq_id: i32, position: i32) {
        if let Ok(lane) = self.lane_index(seq_id) {
            self.lanes.truncate(lane, position, &self.coreml);
        }
    }

    pub fn clear(&self, seq_id: i32) {
        if let Ok(lane) = self.lane_index(seq_id) {
            self.lanes.clear(lane, &self.coreml);
        }
    }

    /// Clears the lane only if `seq_id` exists and its current generation
    /// matches `expected`, incrementing its generation on clear.
    pub fn clear_if_generation(&self, seq_id: i32, expected: LaneGeneration) {
        if let Ok(lane) = self.lane_index(seq_id) {
            self.lanes.clear_if_generation(lane, expected, &self.coreml);
        }
    }

    pub fn clear_all(&self) {
        self.lanes.clear_all(&self.coreml);
    }

    #[cfg(any(test, feature = "test-support"))]
    pub fn mock_for_test(
        lanes: usize,
        output_projector: Option<Arc<dyn OutputHeadProjector>>,
    ) -> Result<(tempfile::TempDir, Self)> {
        #[cfg(feature = "ane-scheduler")]
        let scheduler = test_scheduler_for_mock();
        build_mock_draft_with_lanes(
            lanes,
            None,
            output_projector,
            #[cfg(feature = "ane-scheduler")]
            scheduler,
        )
    }

    #[cfg(any(test, feature = "test-support"))]
    pub fn lock_lane_for_test(&self, seq_id: i32) -> Result<impl Drop + '_> {
        let lane_idx = self.lane_index(seq_id)?;
        Ok(self.lanes.checkout_single(lane_idx, &self.coreml))
    }
}

#[cfg(any(test, feature = "test-support"))]
fn test_profile_for_mock(width: usize, vocab: usize, block_size: usize) -> Result<DFlashProfile> {
    Ok(serde_json::from_value(serde_json::json!({
        "width": width,
        "vocabulary": vocab,
        "mask_token": 1,
        "target_layers": [0],
        "query_heads": [1],
        "kv_heads": [1],
        "head_width": width,
        "rotary_width": width,
        "ffn_width": [2],
        "block_size": block_size,
        "decoder": "standard",
        "causal": false,
        "rope_base": 10000.0,
        "rms_epsilon": 1e-5,
        "embedding_scale": 1.0,
        "value_scale": 1.0,
        "attention_scale": 1.0,
        "activation": "silu"
    }))?)
}

#[cfg(all(feature = "ane-scheduler", any(test, feature = "test-support")))]
fn test_scheduler_for_mock() -> Arc<AneScheduler> {
    use skippy_ane_scheduler::ane_plan::{
        AneLimits, AneSlots, ContentionCap, FallbackWait, LatencyBoundedAnePolicy,
        LatencyBoundedParams, MaxWait,
    };
    use skippy_ane_scheduler::ane_scheduler::AneSchedulerConfig;
    use std::num::{NonZeroU32, NonZeroUsize};

    AneScheduler::new(AneSchedulerConfig {
        limits: AneLimits {
            max_in_flight: AneSlots::new(NonZeroUsize::new(1).unwrap()),
            max_batch_pick: NonZeroUsize::new(1).unwrap(),
            max_per_model: NonZeroUsize::new(1).unwrap(),
        },
        policy: Box::new(LatencyBoundedAnePolicy::new(LatencyBoundedParams {
            contention_cap: ContentionCap::from_millis(NonZeroU32::new(50).unwrap()),
            max_wait: MaxWait::DEFAULT,
            fallback_wait: FallbackWait::IMMEDIATE,
            ..LatencyBoundedParams::default()
        })),
        ..AneSchedulerConfig::default()
    })
}

struct ValidBatchRequest {
    idx: usize,
    lane_idx: LaneIndex,
    anchor_position: i32,
    ingest_width: Option<usize>,
    req: BatchedBodyRequest,
}

fn projected_pending_len(lane: &AneLane, item: &ValidBatchRequest, context: usize) -> usize {
    if context == 0 {
        return 0;
    }
    let ingest_cutoff = item
        .req
        .clear_before_ingest
        .map(|from| i32::try_from(from).unwrap_or(i32::MAX));
    let propose_cutoff = item
        .req
        .clear_before_propose
        .map(|from| i32::try_from(from).unwrap_or(i32::MAX));
    let incoming: &[i32] = match (item.ingest_width, item.req.pending_ingest.as_ref()) {
        (Some(_), Some((_, positions, _))) => {
            let keep_from = positions.len().saturating_sub(context);
            &positions[keep_from..]
        }
        _ => &[],
    };
    let existing_after_ingest = lane
        .pending
        .rows
        .iter()
        .filter(|row| ingest_cutoff.is_none_or(|cutoff| row.position < cutoff));
    let existing_count = existing_after_ingest.clone().count();
    let keep_existing_tail = context.saturating_sub(incoming.len());
    let drop_existing = existing_count.saturating_sub(keep_existing_tail);
    let surviving_existing = existing_after_ingest
        .skip(drop_existing)
        .filter(|row| propose_cutoff.is_none_or(|cutoff| row.position < cutoff))
        .count();
    let surviving_incoming = incoming
        .iter()
        .filter(|&&pos| propose_cutoff.is_none_or(|cutoff| pos < cutoff))
        .count();
    surviving_existing + surviving_incoming
}

#[cfg(any(test, feature = "test-support"))]
#[expect(
    clippy::too_many_arguments,
    reason = "shared mock builder parameterises lanes, pool config, and batched hooks"
)]
fn build_mock_draft_full(
    lanes: usize,
    pool_config: AnePoolConfig,
    batched_buckets: Vec<(usize, usize)>,
    on_predict: Option<Arc<dyn Fn() + Send + Sync>>,
    on_predict_batched: Option<Arc<dyn Fn(usize, usize) + Send + Sync>>,
    batched_canned_outputs: Option<BatchedMockOutputs>,
    output_projector: Option<Arc<dyn OutputHeadProjector>>,
    #[cfg(feature = "ane-scheduler")] scheduler: Arc<AneScheduler>,
) -> Result<(tempfile::TempDir, AneDraft)> {
    let (context_len, rows, width, vocab) = (8, 3, 2, 4);
    let context = ContextSize::new(context_len)?;
    let dir = tempfile::tempdir()?;
    let embeddings_path = dir.path().join("embeddings.f16");
    std::fs::write(&embeddings_path, vec![0u8; vocab * width * 2])?;
    let embeddings = EmbeddingTable::open(&embeddings_path, vocab, width)?;
    let profile = test_profile_for_mock(width, vocab, rows)?;
    let (coreml, coreml_scratches, coreml_states) = CoreMlModels::from_mock(
        MockCoreMlModels {
            output_kind: OutputKind::HiddenStates,
            bucket_rows: vec![rows],
            batched_buckets: batched_buckets.clone(),
            ingest_rows: None,
            canned_output: PredictOutput::HiddenStates {
                rows: rows - 1,
                width,
                data: vec![0.25; (rows - 1) * width],
            },
            on_predict,
            on_predict_batched,
            batched_canned_outputs,
            on_ingest: None,
            on_new_state: None,
        },
        lanes,
        pool_config.runner_pool_capacity(),
    );
    let exec_scratches = coreml_scratches
        .into_iter()
        .map(|coreml_scratch| {
            let host = ScratchBuffers::new(context, &[rows], &batched_buckets, None, &profile)?;
            Ok(DraftExecScratch {
                host,
                coreml: coreml_scratch,
            })
        })
        .collect::<Result<Vec<_>>>()?;
    let max_proposals = coreml.max_proposals();
    #[cfg(feature = "ane-scheduler")]
    let model_key = AneModelKey::from_name("mock-dflash");
    #[cfg(feature = "ane-scheduler")]
    let exec_pool = scheduler
        .pool(model_key, exec_scratches)
        .context("register mock ANE DFlash execution pool")?;
    #[cfg(not(feature = "ane-scheduler"))]
    let exec_slot = DirectExecPool::new(exec_scratches);
    let lanes = LaneSlots::from_states(coreml_states, context.get());
    Ok((
        dir,
        AneDraft {
            coreml,
            embeddings,
            output_projector,
            #[cfg(feature = "ane-scheduler")]
            scheduler,
            #[cfg(feature = "ane-scheduler")]
            model_key,
            #[cfg(feature = "ane-scheduler")]
            cost_units: AneCostUnits::ONE,
            #[cfg(feature = "ane-scheduler")]
            resident_warm: AtomicBool::new(false),
            #[cfg(feature = "ane-scheduler")]
            exec_pool,
            #[cfg(not(feature = "ane-scheduler"))]
            exec_slot,
            pool_config,
            #[cfg(feature = "conversion")]
            _package_dir: None,
            context,
            features_layout: FeaturesLayout::TapPackedWidth,
            profile,
            max_proposals,
            lanes,
        },
    ))
}

#[cfg(any(test, feature = "test-support"))]
fn build_mock_draft_with_lanes(
    lanes: usize,
    on_predict: Option<Arc<dyn Fn() + Send + Sync>>,
    output_projector: Option<Arc<dyn OutputHeadProjector>>,
    #[cfg(feature = "ane-scheduler")] scheduler: Arc<AneScheduler>,
) -> Result<(tempfile::TempDir, AneDraft)> {
    build_mock_draft_full(
        lanes,
        AnePoolConfig::default(),
        Vec::new(),
        on_predict,
        None,
        None,
        output_projector,
        #[cfg(feature = "ane-scheduler")]
        scheduler,
    )
}

#[expect(
    clippy::too_many_arguments,
    reason = "packs shared DFlash context tensors cleanly across ingest and propose"
)]
fn prepare_context_inputs<'a>(
    rows: impl Iterator<Item = &'a FeatureRow>,
    context: usize,
    block_rows: usize,
    features_layout: FeaturesLayout,
    width: usize,
    taps: usize,
    rotary_width: usize,
    rope_base: f32,
    slots: &mut [Option<i32>],
    features: &mut [f16],
    write: &mut [f16],
    ctx_positions: &mut [i32],
    ctx_cos: &mut [f16],
    ctx_sin: &mut [f16],
    written_slots: &mut Vec<usize>,
) -> Result<()> {
    features.fill(f16::ZERO);
    write.fill(f16::ZERO);
    ctx_positions.fill(0);
    written_slots.clear();
    // Keep at most one active `write = 1` per ring slot across the chunk so
    // MIL's `keep = 1.0 - reduce_sum(write)` stays in `{0, 1}` even when two
    // rows collide on `position % context`.
    let mut last_row_for_slot = vec![None::<usize>; context];
    for (row, feature) in rows.enumerate() {
        let position =
            usize::try_from(feature.position).context("negative ANE feature position")?;
        let slot = position % context;
        if let Some(prev_row) = last_row_for_slot[slot].replace(row) {
            write[prev_row * context + slot] = f16::ZERO;
        } else {
            written_slots.push(slot);
        }
        ctx_positions[row] = feature.position;
        write[row * context + slot] = f16::ONE;
        slots[slot] = Some(feature.position);
        match features_layout {
            FeaturesLayout::FlatChannels => {
                for (channel, &value) in feature.values.iter().enumerate() {
                    features[channel * block_rows + row] = value;
                }
            }
            FeaturesLayout::TapPackedWidth => {
                for t in 0..taps {
                    let tap_slice = &feature.values[t * width..(t + 1) * width];
                    for (h, &value) in tap_slice.iter().enumerate() {
                        features[h * (taps * block_rows) + t * block_rows + row] = value;
                    }
                }
            }
        }
    }
    rope_into(ctx_positions, rotary_width, rope_base, ctx_cos, ctx_sin);
    Ok(())
}

fn validate_pending_rows(width: usize, features: &[f32], positions: &[i32]) -> Result<()> {
    if features.len() != positions.len() * width {
        bail!("ANE DFlash feature rows have the wrong width");
    }
    for &position in positions {
        if position < 0 {
            bail!("ANE DFlash feature position is negative");
        }
    }
    Ok(())
}

fn buffer_pending_rows(
    pending: &mut PendingFeatureQueue,
    context: usize,
    width: usize,
    features: &[f32],
    positions: &[i32],
) -> Result<()> {
    validate_pending_rows(width, features, positions)?;
    let keep_from = positions.len().saturating_sub(context);
    for (&position, values) in positions[keep_from..]
        .iter()
        .zip(features[keep_from * width..].chunks_exact(width))
    {
        pending.push_f32_row(position, values, context);
    }
    Ok(())
}

#[cfg(feature = "ane-scheduler")]
pub fn schedule_ane_grant(
    scheduler: &AneScheduler,
    request: AneRequest,
    cancel: Option<&AtomicBool>,
) -> Result<AneGrant> {
    crate::trace_span("ane.dflash.schedule_wait", || {
        match scheduler.schedule_blocking(request, cancel) {
            Ok(AneAssignment::Ane(grant)) => Ok(grant),
            Ok(AneAssignment::CpuFallback) => bail!("ANE DFlash dispatch routed to CPU fallback"),
            Err(AneScheduleError::Cancelled) => Err(AneCancelledBeforeMutation.into()),
            Err(err) => Err(err.into()),
        }
    })
}

fn rope_into(
    positions: &[i32],
    head_width: usize,
    base: f32,
    cosine: &mut [f16],
    sine: &mut [f16],
) {
    let half = head_width / 2;
    for (row, &position) in positions.iter().enumerate() {
        let base_idx = row * head_width;
        for axis in 0..head_width {
            let exponent = -(((axis % half) * 2) as f32) / head_width as f32;
            let frequency = base.powf(exponent);
            let angle = position as f32 * frequency;
            cosine[base_idx + axis] = f16::from_f32(angle.cos());
            sine[base_idx + axis] = f16::from_f32(angle.sin());
        }
    }
}

#[cfg(all(test, feature = "conversion"))]
mod tests {
    use super::*;

    #[test]
    fn compiled_package_rejects_a_different_target_before_opening_core_ml() -> Result<()> {
        let files = tempfile::tempdir()?;
        let model = files.path().join("draft.mlmodelc");
        let embeddings = files.path().join("embeddings.f16");
        let draft = files.path().join("draft.gguf");
        let target = files.path().join("target.gguf");
        std::fs::write(&draft, b"draft")?;
        std::fs::write(&target, b"first")?;
        let metadata = serde_json::json!({
            "format_version": 2,
            "draft_sha256": crate::sha256_file(&draft)?,
            "target_sha256": crate::sha256_file(&target)?,
            "embeddings_sha256": "",
            "context": 2,
            "rows": 2,
            "token_output": true,
            "taps": [0],
            "profile": {
                "width": 2, "vocabulary": 2, "mask_token": 1, "target_layers": [0],
                "query_heads": [1], "kv_heads": [1], "head_width": 2, "rotary_width": 2,
                "ffn_width": [2], "block_size": 2, "decoder": "standard", "causal": false,
                "rope_base": 10000.0, "rms_epsilon": 1e-5, "embedding_scale": 1.0,
                "value_scale": 1.0, "attention_scale": 1.0, "activation": "silu"
            }
        });
        std::fs::write(model.with_extension("json"), serde_json::to_vec(&metadata)?)?;
        std::fs::write(&target, b"other")?;

        let Err(error) = AneDraft::open_with_options(
            &model,
            Some(&embeddings),
            1,
            2,
            Some(1),
            Some(&draft),
            &target,
            AnePoolConfig::default(),
            #[cfg(feature = "ane-scheduler")]
            AneScheduler::shared_default(),
        ) else {
            bail!("a package bound to another target should be rejected");
        };
        assert_eq!(
            error.to_string(),
            "ANE DFlash package was generated from a different target GGUF"
        );
        Ok(())
    }
}

#[cfg(test)]
mod runtime_tests {
    use super::*;
    use std::io::{Read, Seek, SeekFrom};

    #[cfg(feature = "ane-scheduler")]
    use skippy_ane_scheduler::ane_plan::{
        AneLimits, AnePolicy, AneSlots, ContentionCap, FallbackWait, LatencyBoundedAnePolicy,
        LatencyBoundedParams, MaxWait,
    };
    #[cfg(feature = "ane-scheduler")]
    use skippy_ane_scheduler::ane_scheduler::AneSchedulerConfig;
    #[cfg(feature = "ane-scheduler")]
    use std::num::{NonZeroU32, NonZeroUsize};

    #[test]
    fn mmap_embeddings_match_file_seek_and_reject_invalid_tokens_or_sizes() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let path = dir.path().join("embeddings.f16");
        let vocab = 5usize;
        let width = 4usize;
        let mut raw = Vec::with_capacity(vocab * width * 2);
        for token in 0..vocab {
            for col in 0..width {
                let bits = f16::from_f32((token * 10 + col) as f32 * 0.25).to_bits();
                raw.extend_from_slice(&bits.to_le_bytes());
            }
        }
        std::fs::write(&path, &raw)?;

        let table = EmbeddingTable::open(&path, vocab, width)?;
        let mut file = File::open(&path)?;
        let mut actual = vec![f16::ZERO; width];
        for token in 0..vocab {
            table.read_into(token as i32, &mut actual)?;
            file.seek(SeekFrom::Start((token * width * 2) as u64))?;
            let mut bytes = vec![0u8; width * 2];
            file.read_exact(&mut bytes)?;
            let expected: Vec<f16> = bytes
                .as_chunks::<2>()
                .0
                .iter()
                .map(|c| f16::from_le_bytes(*c))
                .collect();
            assert_eq!(actual, expected);
        }

        assert!(table.read_into(-1, &mut actual).is_err());
        assert!(table.read_into(vocab as i32, &mut actual).is_err());
        let mut wrong_dst = vec![f16::ZERO; width + 1];
        assert!(table.read_into(0, &mut wrong_dst).is_err());

        let bad_path = dir.path().join("truncated.f16");
        std::fs::write(&bad_path, &raw[..raw.len() - 2])?;
        assert!(EmbeddingTable::open(&bad_path, vocab, width).is_err());
        Ok(())
    }

    #[cfg(feature = "ane-scheduler")]
    #[test]
    fn scheduler_grant_helper_accounts_slot_and_rejects_cpu_fallback_and_cancellation() -> Result<()>
    {
        let scheduler = AneScheduler::new(AneSchedulerConfig {
            limits: AneLimits {
                max_in_flight: AneSlots::new(NonZeroUsize::new(1).unwrap()),
                max_batch_pick: NonZeroUsize::new(1).unwrap(),
                max_per_model: NonZeroUsize::new(1).unwrap(),
            },
            policy: Box::new(LatencyBoundedAnePolicy::new(LatencyBoundedParams {
                contention_cap: ContentionCap::from_millis(NonZeroU32::new(50).unwrap()),
                max_wait: MaxWait::DEFAULT,
                fallback_wait: FallbackWait::IMMEDIATE,
                ..LatencyBoundedParams::default()
            })),
            ..AneSchedulerConfig::default()
        });
        use skippy_ane_scheduler::ane_scheduler::FallbackPolicy;

        let req = AneRequest::new(AneModelKey::from_name("dflash"), AneWorkload::CoreMlGraph)
            .with_priority(AnePriority::Interactive)
            .with_fallback_policy(FallbackPolicy::DeviceOnly);
        let grant = schedule_ane_grant(&scheduler, req, None)?;
        assert_eq!(scheduler.snapshot().active, 1);

        let cancel = AtomicBool::new(true);
        let cancelled = schedule_ane_grant(&scheduler, req, Some(&cancel));
        assert!(cancelled.is_err());
        assert_eq!(scheduler.snapshot().waiting, 0);

        let fallback_req = req.with_fallback_policy(FallbackPolicy::CpuFallback);
        let fallback_err = schedule_ane_grant(&scheduler, fallback_req, None)
            .err()
            .expect("cpu fallback should surface error");
        assert!(fallback_err.to_string().contains("CPU fallback"));

        drop(grant);
        assert_eq!(scheduler.snapshot().active, 0);
        let _ = LatencyBoundedAnePolicy::name;
        Ok(())
    }

    #[cfg(feature = "ane-scheduler")]
    #[test]
    fn ane_model_key_distinguishes_same_shape_packages_and_canonicalises_aliases() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let pkg_a = dir.path().join("a.mlmodelc");
        let pkg_b = dir.path().join("b.mlmodelc");
        std::fs::create_dir(&pkg_a)?;
        std::fs::create_dir(&pkg_b)?;
        let alias_a = dir.path().join(".").join("a.mlmodelc");

        let cases = [
            (
                &pkg_a,
                &pkg_b,
                false,
                "distinct packages with identical shapes",
            ),
            (&pkg_a, &alias_a, true, "canonical alias to same package"),
        ];
        for (lhs, rhs, expect_equal, label) in cases {
            let key_lhs = ane_model_key_for_package(lhs, 5, 2048, 256, 16);
            let key_rhs = ane_model_key_for_package(rhs, 5, 2048, 256, 16);
            assert_eq!(key_lhs == key_rhs, expect_equal, "{label}");
        }
        Ok(())
    }

    #[test]
    fn rope_into_matches_rope_fp16_tables() {
        let positions = [0, 5, 17, 63];
        let (expected_cos, expected_sin) = crate::rope_fp16_tables(&positions, 8, 10_000.0);
        let mut actual_cos = vec![f16::ZERO; positions.len() * 8];
        let mut actual_sin = vec![f16::ZERO; positions.len() * 8];
        rope_into(&positions, 8, 10_000.0, &mut actual_cos, &mut actual_sin);
        let actual_cos_bits: Vec<u16> = actual_cos.iter().map(|v| v.to_bits()).collect();
        let actual_sin_bits: Vec<u16> = actual_sin.iter().map(|v| v.to_bits()).collect();
        assert_eq!(actual_cos_bits, expected_cos);
        assert_eq!(actual_sin_bits, expected_sin);
    }

    #[test]
    fn buffer_pending_rows_bounds_to_context_preserves_fp16_and_validates() -> Result<()> {
        let mut pending = PendingFeatureQueue::new();
        let width = 2usize;
        let context = 512usize;

        // Single batch exceeding context retains only the final `context` rows.
        let total = 700usize;
        let positions: Vec<i32> = (0..total as i32).collect();
        let features: Vec<f32> = (0..total * width).map(|i| i as f32 * 0.25).collect();
        buffer_pending_rows(&mut pending, context, width, &features, &positions)?;
        assert_eq!(pending.len(), context);
        assert_eq!(pending.front().unwrap().position, (total - context) as i32);
        assert_eq!(pending.back().unwrap().position, (total - 1) as i32);
        let expected_first = [
            f16::from_f32(((total - context) * width) as f32 * 0.25),
            f16::from_f32(((total - context) * width + 1) as f32 * 0.25),
        ];
        assert_eq!(pending.front().unwrap().values, expected_first);

        // Multi-chunk 4 x 512 keeps positions 1536..2048.
        pending.clear();
        for chunk in 0..4i32 {
            let start = chunk * 512;
            let chunk_pos: Vec<i32> = (start..start + 512).collect();
            let chunk_feat = vec![1.5f32; 512 * width];
            buffer_pending_rows(&mut pending, context, width, &chunk_feat, &chunk_pos)?;
        }
        assert_eq!(pending.len(), context);
        assert_eq!(pending.front().unwrap().position, 1536);
        assert_eq!(pending.back().unwrap().position, 2047);

        // Truncate removes positions >= target position cleanly.
        pending.retain(|row| row.position < 1600);
        assert_eq!(pending.len(), 64);
        assert_eq!(pending.back().unwrap().position, 1599);

        // Negative position in skipped prefix still errors; wrong width errors.
        let mut bad_pos: Vec<i32> = (0..600).collect();
        bad_pos[5] = -1;
        assert!(
            buffer_pending_rows(
                &mut pending,
                context,
                width,
                &vec![0.0; 600 * width],
                &bad_pos
            )
            .is_err()
        );
        assert!(buffer_pending_rows(&mut pending, context, width, &[0.0; 3], &[0, 1]).is_err());
        Ok(())
    }

    #[test]
    fn v3_package_rejects_mismatched_target_fingerprint_without_full_sha() -> Result<()> {
        let files = tempfile::tempdir()?;
        let model = files.path().join("draft.mlmodelc");
        let embeddings = files.path().join("embeddings.f16");
        let draft = files.path().join("draft.gguf");
        let target = files.path().join("target.gguf");
        std::fs::write(&draft, b"draft")?;
        std::fs::write(&target, b"first-gguf-payload")?;
        let metadata = serde_json::json!({
            "format_version": 3,
            "draft_sha256": crate::sha256_file(&draft)?,
            "target_fingerprint": crate::gguf_structural_fingerprint(&target)?,
            "embeddings_sha256": "",
            "context": 8,
            "rows": 3,
            "ingest_rows": 6,
            "token_output": true,
            "taps": [0],
            "profile": {
                "width": 2, "vocabulary": 2, "mask_token": 1, "target_layers": [0],
                "query_heads": [1], "kv_heads": [1], "head_width": 2, "rotary_width": 2,
                "ffn_width": [2], "block_size": 2, "decoder": "standard", "causal": false,
                "rope_base": 10000.0, "rms_epsilon": 1e-5, "embedding_scale": 1.0,
                "value_scale": 1.0, "attention_scale": 1.0, "activation": "silu"
            }
        });
        std::fs::write(model.with_extension("json"), serde_json::to_vec(&metadata)?)?;
        std::fs::write(&target, b"changed-gguf-payload")?;

        let Err(error) = AneDraft::open_with_options(
            &model,
            Some(&embeddings),
            1,
            2,
            Some(1),
            Some(&draft),
            &target,
            AnePoolConfig::default(),
            #[cfg(feature = "ane-scheduler")]
            AneScheduler::shared_default(),
        ) else {
            bail!("a v3 package bound to another target fingerprint should be rejected");
        };
        assert_eq!(
            error.to_string(),
            "ANE DFlash package was generated from a different target GGUF"
        );
        Ok(())
    }

    #[test]
    fn conflicting_body_only_and_token_output_metadata_is_rejected() -> Result<()> {
        let files = tempfile::tempdir()?;
        let model = files.path().join("draft.mlmodelc");
        let draft = files.path().join("draft.gguf");
        let target = files.path().join("target.gguf");
        std::fs::write(&draft, b"draft")?;
        std::fs::write(&target, b"target")?;
        let metadata = serde_json::json!({
            "format_version": 4,
            "draft_sha256": crate::sha256_file(&draft)?,
            "target_fingerprint": crate::gguf_structural_fingerprint(&target)?,
            "context": 8,
            "rows": 3,
            "body_only": true,
            "token_output": true,
            "taps": [0],
            "profile": {
                "width": 2, "vocabulary": 2, "mask_token": 1, "target_layers": [0],
                "query_heads": [1], "kv_heads": [1], "head_width": 2, "rotary_width": 2,
                "ffn_width": [2], "block_size": 2, "decoder": "standard", "causal": false,
                "rope_base": 10000.0, "rms_epsilon": 1e-5, "embedding_scale": 1.0,
                "value_scale": 1.0, "attention_scale": 1.0, "activation": "silu"
            }
        });
        std::fs::write(model.with_extension("json"), serde_json::to_vec(&metadata)?)?;

        let Err(error) = AneDraft::open_with_options(
            &model,
            None,
            1,
            2,
            Some(1),
            Some(&draft),
            &target,
            AnePoolConfig::default(),
            #[cfg(feature = "ane-scheduler")]
            AneScheduler::shared_default(),
        ) else {
            bail!("conflicting body_only and token_output metadata should be rejected");
        };
        assert!(error.to_string().contains("conflicting body_only"));
        Ok(())
    }

    #[test]
    fn from_compiled_without_draft_path_skips_draft_sha_and_validates_target_fingerprint()
    -> Result<()> {
        let files = tempfile::tempdir()?;
        let model = files.path().join("draft.mlmodelc");
        let embeddings = files.path().join("embeddings.f16");
        let target = files.path().join("target.gguf");
        std::fs::write(&target, b"first-gguf-payload")?;
        let metadata = serde_json::json!({
            "format_version": 4,
            "draft_sha256": "deadbeef",
            "target_fingerprint": crate::gguf_structural_fingerprint(&target)?,
            "embeddings_sha256": "",
            "context": 8,
            "rows": 3,
            "token_output": true,
            "taps": [0],
            "profile": {
                "width": 2, "vocabulary": 2, "mask_token": 1, "target_layers": [0],
                "query_heads": [1], "kv_heads": [1], "head_width": 2, "rotary_width": 2,
                "ffn_width": [2], "block_size": 2, "decoder": "standard", "causal": false,
                "rope_base": 10000.0, "rms_epsilon": 1e-5, "embedding_scale": 1.0,
                "value_scale": 1.0, "attention_scale": 1.0, "activation": "silu"
            }
        });
        std::fs::write(model.with_extension("json"), serde_json::to_vec(&metadata)?)?;
        std::fs::write(&target, b"changed-gguf-payload")?;

        let Err(error) =
            AneDraft::from_compiled(&model, Some(&embeddings), 1, 2, None, None, &target)
        else {
            bail!(
                "standalone compiled package bound to another target fingerprint should be rejected"
            );
        };
        assert_eq!(
            error.to_string(),
            "ANE DFlash package was generated from a different target GGUF"
        );
        Ok(())
    }

    fn test_profile(width: usize, vocab: usize, block_size: usize) -> Result<DFlashProfile> {
        test_profile_for_mock(width, vocab, block_size)
    }

    fn build_mock_draft(
        on_predict: Option<Arc<dyn Fn() + Send + Sync>>,
        output_projector: Option<Arc<dyn OutputHeadProjector>>,
        #[cfg(feature = "ane-scheduler")] scheduler: Arc<AneScheduler>,
    ) -> Result<(tempfile::TempDir, AneDraft)> {
        build_mock_draft_with_lanes(
            1,
            on_predict,
            output_projector,
            #[cfg(feature = "ane-scheduler")]
            scheduler,
        )
    }

    #[cfg(feature = "ane-scheduler")]
    fn test_scheduler() -> Arc<AneScheduler> {
        test_scheduler_for_mock()
    }

    #[cfg(feature = "ane-scheduler")]
    struct MockProjector {
        scheduler: Arc<AneScheduler>,
        observed_active: Arc<AtomicUsize>,
        token: i32,
    }

    #[cfg(feature = "ane-scheduler")]
    impl OutputHeadProjector for MockProjector {
        fn project_argmax(&self, _hidden: &[f32], rows: usize, _width: usize) -> Result<Vec<i32>> {
            self.observed_active
                .store(self.scheduler.snapshot().active, Ordering::SeqCst);
            Ok(vec![self.token; rows])
        }
    }

    #[cfg(feature = "ane-scheduler")]
    #[test]
    fn head_projection_runs_after_scheduler_grant_and_pool_release() -> Result<()> {
        let scheduler = test_scheduler();
        let coreml_active = Arc::new(AtomicUsize::new(usize::MAX));
        let projector_active = Arc::new(AtomicUsize::new(usize::MAX));
        let scheduler_for_hook = Arc::clone(&scheduler);
        let coreml_active_hook = Arc::clone(&coreml_active);
        let projector = Arc::new(MockProjector {
            scheduler: Arc::clone(&scheduler),
            observed_active: Arc::clone(&projector_active),
            token: 3,
        });
        let (_dir, draft) = build_mock_draft(
            Some(Arc::new(move || {
                coreml_active_hook.store(scheduler_for_hook.snapshot().active, Ordering::SeqCst);
            })),
            Some(projector),
            Arc::clone(&scheduler),
        )?;

        let grant = schedule_ane_grant(&scheduler, draft.ane_request(), None)?;
        let pending = draft
            .propose_ane_with_grant(grant, Some(LaneGeneration::ZERO), 0, 0, 0, 2)?
            .expect("proposal should not be stale");
        assert_eq!(scheduler.snapshot().active, 0);
        let proposal = pending.finish()?;

        assert_eq!(coreml_active.load(Ordering::SeqCst), 1);
        assert_eq!(projector_active.load(Ordering::SeqCst), 0);
        assert_eq!(proposal.tokens, vec![3, 3]);
        assert!(draft.resident_warm.load(Ordering::Relaxed));

        // Body-only draft without an OutputHeadProjector must fail fast before mutating lane state.
        let (_dir_no_proj, draft_no_proj) = build_mock_draft(None, None, Arc::clone(&scheduler))?;
        let grant = schedule_ane_grant(&scheduler, draft_no_proj.ane_request(), None)?;
        let err = draft_no_proj
            .propose_ane_with_grant(grant, Some(LaneGeneration::ZERO), 0, 0, 0, 1)
            .err()
            .expect("missing output projector should fail fast");
        assert!(err.to_string().contains("OutputHeadProjector"));
        assert_eq!(scheduler.snapshot().active, 0);
        assert_eq!(draft_no_proj.lane_generation(0)?, LaneGeneration::ZERO);
        Ok(())
    }

    #[cfg(feature = "ane-scheduler")]
    #[test]
    fn concurrent_truncate_and_clear_drain_on_checkout_drop_without_deadlock() -> Result<()> {
        let scheduler = test_scheduler();
        let armed = Arc::new(AtomicBool::new(false));
        let gate = Arc::new((Mutex::new((0usize, 0usize)), Condvar::new()));
        let armed_hook = Arc::clone(&armed);
        let gate_hook = Arc::clone(&gate);
        let projector = Arc::new(MockProjector {
            scheduler: Arc::clone(&scheduler),
            observed_active: Arc::new(AtomicUsize::new(usize::MAX)),
            token: 1,
        });
        let (_dir, draft) = build_mock_draft(
            Some(Arc::new(move || {
                if !armed_hook.load(Ordering::SeqCst) {
                    return;
                }
                let (lock, cv) = &*gate_hook;
                let mut state = lock.lock().unwrap();
                state.0 += 1;
                let ticket = state.0;
                cv.notify_all();
                while state.1 < ticket {
                    state = cv.wait(state).unwrap();
                }
            })),
            Some(projector),
            Arc::clone(&scheduler),
        )?;
        let draft = Arc::new(draft);

        // Seed slots [0..5] via one completed proposal, then queue [5..8] for the racing proposal.
        draft.ingest(0, &[0.1; 10], &[0, 1, 2, 3, 4])?;
        assert_eq!(draft.propose(0, 5, 0, 1)?, vec![1]);

        armed.store(true, Ordering::SeqCst);
        draft.ingest(0, &[0.2; 6], &[5, 6, 7])?;
        let gen0 = draft.lane_generation(0)?;
        let draft_worker = Arc::clone(&draft);
        let handle = std::thread::spawn(move || -> Result<Option<PendingAneProposal>> {
            let grant =
                schedule_ane_grant(draft_worker.scheduler(), draft_worker.ane_request(), None)?;
            draft_worker.propose_ane_with_grant(grant, Some(gen0), 0, 8, 0, 1)
        });

        // Wait until worker is inside Core ML predict (holding CheckedOutLane).
        {
            let (lock, cv) = &*gate;
            let mut state = lock.lock().unwrap();
            while state.0 < 1 {
                state = cv.wait(state).unwrap();
            }
        }

        // Concurrent narrower + wider truncates must be non-blocking and preserve min(6, 3, 7) == 3.
        draft.truncate(0, 6);
        draft.truncate(0, 3);
        draft.truncate(0, 7);
        assert_eq!(
            draft.lane_generation(0)?,
            LaneGeneration::new(gen0.as_u64() + 3)
        );

        {
            let (lock, cv) = &*gate;
            lock.lock().unwrap().1 = 1;
            cv.notify_all();
        }
        let pending = handle
            .join()
            .expect("worker thread panicked")?
            .expect("proposal should finish");
        let _ = pending.finish()?;

        let lane0 = draft.lane_index(0)?;
        {
            let lane = draft.lanes.checkout_single(lane0, &draft.coreml);
            assert!(lane.pending.is_empty());
            assert_eq!(
                lane.slots,
                vec![Some(0), Some(1), Some(2), None, None, None, None, None]
            );
        }

        // Now race clear(0) + a blocked ingest waiter against an in-flight proposal.
        let gen1 = draft.lane_generation(0)?;
        let draft_worker = Arc::clone(&draft);
        let propose_handle = std::thread::spawn(move || -> Result<Option<PendingAneProposal>> {
            let grant =
                schedule_ane_grant(draft_worker.scheduler(), draft_worker.ane_request(), None)?;
            draft_worker.propose_ane_with_grant(grant, Some(gen1), 0, 3, 0, 1)
        });

        {
            let (lock, cv) = &*gate;
            let mut state = lock.lock().unwrap();
            while state.0 < 2 {
                state = cv.wait(state).unwrap();
            }
        }

        let draft_ingest = Arc::clone(&draft);
        let ingest_handle = std::thread::spawn(move || draft_ingest.ingest(0, &[0.3, 0.4], &[6]));
        // Yield briefly so ingest enters wait_cv on the busy lane, then issue non-blocking clear.
        std::thread::yield_now();
        draft.clear(0);

        {
            let (lock, cv) = &*gate;
            lock.lock().unwrap().1 = 2;
            cv.notify_all();
        }

        let _ = propose_handle
            .join()
            .expect("propose worker panicked")?
            .expect("proposal should finish")
            .finish()?;
        ingest_handle.join().expect("ingest waiter panicked")?;

        let lane = draft.lanes.checkout_single(lane0, &draft.coreml);
        assert_eq!(lane.slots, vec![None; 8]);
        assert_eq!(lane.pending.len(), 1);
        assert_eq!(lane.pending[0].position, 6);
        Ok(())
    }

    #[cfg(not(feature = "ane-scheduler"))]
    #[test]
    fn direct_exec_slot_proposes_and_releases_without_scheduler() -> Result<()> {
        struct SimpleProjector;
        impl OutputHeadProjector for SimpleProjector {
            fn project_argmax(
                &self,
                _hidden: &[f32],
                rows: usize,
                _width: usize,
            ) -> Result<Vec<i32>> {
                Ok(vec![2; rows])
            }
        }

        let (_dir, draft) = build_mock_draft(None, Some(Arc::new(SimpleProjector)))?;
        let pending = draft
            .propose_ane_direct(Some(LaneGeneration::ZERO), 0, 0, 0, 2)?
            .expect("direct proposal");
        assert_eq!(pending.finish()?.tokens, vec![2, 2]);
        Ok(())
    }

    #[test]
    fn finish_with_cancel_short_circuits_before_projector() -> Result<()> {
        struct BombProjector;
        impl OutputHeadProjector for BombProjector {
            fn project_argmax(
                &self,
                _hidden: &[f32],
                _rows: usize,
                _width: usize,
            ) -> Result<Vec<i32>> {
                panic!("projector should not be called once cancelled");
            }
        }

        let pending = PendingAneProposal {
            raw: PredictOutput::HiddenStates {
                rows: 2,
                width: 2,
                data: vec![0.0; 4],
            },
            output_projector: Some(Arc::new(BombProjector)),
            max_tokens: 2,
            vocabulary: 4,
            ingest_elapsed: Duration::ZERO,
        };
        let cancel = AtomicBool::new(true);
        let err = pending
            .finish_with_cancel(Some(&cancel))
            .expect_err("pre-cancelled finish should fail before calling projector");
        assert!(err.to_string().contains("cancelled"));
        Ok(())
    }

    #[test]
    fn clear_if_generation_ignores_stale_and_clears_matching_generation() -> Result<()> {
        struct DummyProjector;
        impl OutputHeadProjector for DummyProjector {
            fn project_argmax(
                &self,
                _hidden: &[f32],
                rows: usize,
                _width: usize,
            ) -> Result<Vec<i32>> {
                Ok(vec![0; rows])
            }
        }

        #[cfg(feature = "ane-scheduler")]
        let (_dir, draft) =
            build_mock_draft(None, Some(Arc::new(DummyProjector)), test_scheduler())?;
        #[cfg(not(feature = "ane-scheduler"))]
        let (_dir, draft) = build_mock_draft(None, Some(Arc::new(DummyProjector)))?;

        draft.ingest(0, &[0.1, 0.2, 0.3, 0.4], &[0, 1])?;
        assert_eq!(draft.lane_generation(0)?, LaneGeneration::new(1));

        // Stale generation and missing lane must be no-ops.
        draft.clear_if_generation(0, LaneGeneration::ZERO);
        draft.clear_if_generation(99, LaneGeneration::new(1));
        assert_eq!(draft.lane_generation(0)?, LaneGeneration::new(1));
        let lane0 = draft.lane_index(0)?;
        {
            let lane = draft.lanes.checkout_single(lane0, &draft.coreml);
            assert_eq!(lane.pending.len(), 2);
        }

        // Matching generation clears pending/slots and increments generation.
        draft.clear_if_generation(0, LaneGeneration::new(1));
        assert_eq!(draft.lane_generation(0)?, LaneGeneration::new(2));
        {
            let lane = draft.lanes.checkout_single(lane0, &draft.coreml);
            assert!(lane.pending.is_empty());
            assert!(lane.slots.iter().all(Option::is_none));
        }

        // Repeated clear with now-stale generation 1 must remain a no-op after ingest bumps generation.
        draft.ingest(0, &[0.5, 0.6], &[0])?;
        draft.clear_if_generation(0, LaneGeneration::new(1));
        assert_eq!(draft.lane_generation(0)?, LaneGeneration::new(3));
        {
            let lane = draft.lanes.checkout_single(lane0, &draft.coreml);
            assert_eq!(lane.pending.len(), 1);
        }
        Ok(())
    }

    #[test]
    fn ingest_and_propose_body_fences_generation_in_single_checkout() -> Result<()> {
        struct DummyProjector;
        impl OutputHeadProjector for DummyProjector {
            fn project_argmax(
                &self,
                _hidden: &[f32],
                rows: usize,
                _width: usize,
            ) -> Result<Vec<i32>> {
                Ok(vec![0; rows])
            }
        }

        #[cfg(feature = "ane-scheduler")]
        let (_dir, draft) =
            build_mock_draft(None, Some(Arc::new(DummyProjector)), test_scheduler())?;
        #[cfg(not(feature = "ane-scheduler"))]
        let (_dir, draft) = build_mock_draft(None, Some(Arc::new(DummyProjector)))?;

        draft.ingest(0, &[0.1, 0.2, 0.3, 0.4], &[0, 1])?;
        let gen0 = draft.lane_generation(0)?;

        // Absent lane and stale generation return Ok(None) without mutating the lane.
        assert!(
            draft
                .ingest_and_propose_body(99, gen0, None, None, None, 0, 2, 1, None)?
                .is_none()
        );
        assert!(
            draft
                .ingest_and_propose_body(
                    0,
                    gen0.next(),
                    Some(0),
                    Some((3, &[2], &[0.5, 0.6])),
                    None,
                    0,
                    3,
                    1,
                    None,
                )?
                .is_none()
        );
        {
            let lane = draft
                .lanes
                .checkout_single(draft.lane_index(0)?, &draft.coreml);
            assert_eq!(
                lane.pending
                    .iter()
                    .map(|row| row.position)
                    .collect::<Vec<_>>(),
                vec![0, 1]
            );
        }

        // Matching generation executes truncate + ingest + truncate + propose in one checkout.
        let outcome = draft
            .ingest_and_propose_body(
                0,
                gen0,
                Some(1),
                Some((4, &[1, 2, 3], &[0.5, 0.6, 0.7, 0.8, 0.9, 1.0])),
                Some(3),
                0,
                3,
                2,
                None,
            )?
            .expect("matching generation should produce body output");
        assert!(matches!(
            outcome.output,
            PendingAneOutput::HiddenStates {
                rows: 2,
                width: 2,
                ..
            }
        ));
        assert_eq!(draft.lane_generation(0)?, gen0);
        {
            let lane = draft
                .lanes
                .checkout_single(draft.lane_index(0)?, &draft.coreml);
            assert!(lane.pending.is_empty());
            assert_eq!(
                lane.slots,
                vec![Some(0), Some(1), Some(2), None, None, None, None, None]
            );
        }
        Ok(())
    }

    #[test]
    fn ingest_fenced_checks_generation_and_preserves_generation() -> Result<()> {
        #[cfg(feature = "ane-scheduler")]
        let (_dir, draft) = build_mock_draft(None, None, test_scheduler())?;
        #[cfg(not(feature = "ane-scheduler"))]
        let (_dir, draft) = build_mock_draft(None, None)?;

        draft.ingest(0, &[0.1, 0.2, 0.3, 0.4], &[0, 1])?;
        let gen0 = draft.lane_generation(0)?;

        assert!(
            draft
                .ingest_fenced(99, gen0, None, &[0.5, 0.6], &[2])?
                .is_none()
        );
        assert!(
            draft
                .ingest_fenced(0, gen0.next(), Some(0), &[0.5, 0.6], &[2])?
                .is_none()
        );
        assert!(
            draft
                .ingest_fenced(0, gen0, Some(1), &[0.5, 0.6], &[1])?
                .is_some()
        );
        assert_eq!(draft.lane_generation(0)?, gen0);
        {
            let lane = draft
                .lanes
                .checkout_single(draft.lane_index(0)?, &draft.coreml);
            assert_eq!(
                lane.pending
                    .iter()
                    .map(|row| row.position)
                    .collect::<Vec<_>>(),
                vec![0, 1]
            );
        }
        Ok(())
    }

    #[test]
    fn finish_pending_output_projects_hidden_and_respects_cancel() -> Result<()> {
        struct TokenProjector;
        impl OutputHeadProjector for TokenProjector {
            fn project_argmax(
                &self,
                _hidden: &[f32],
                rows: usize,
                _width: usize,
            ) -> Result<Vec<i32>> {
                Ok(vec![3; rows])
            }
        }

        #[cfg(feature = "ane-scheduler")]
        let (_dir, draft) =
            build_mock_draft(None, Some(Arc::new(TokenProjector)), test_scheduler())?;
        #[cfg(not(feature = "ane-scheduler"))]
        let (_dir, draft) = build_mock_draft(None, Some(Arc::new(TokenProjector)))?;

        let output = PendingAneOutput::HiddenStates {
            rows: 2,
            width: 2,
            data: vec![0.0; 4],
            vocabulary: 4,
            ingest_elapsed: Duration::from_millis(5),
        };
        let proposal = draft.finish_pending_output(output, None)?;
        assert_eq!(proposal.tokens, vec![3, 3]);
        assert_eq!(proposal.ingest_elapsed, Duration::from_millis(5));

        let cancel = AtomicBool::new(true);
        let err = draft
            .finish_pending_output(
                PendingAneOutput::HiddenStates {
                    rows: 1,
                    width: 2,
                    data: vec![0.0; 2],
                    vocabulary: 4,
                    ingest_elapsed: Duration::ZERO,
                },
                Some(&cancel),
            )
            .expect_err("cancelled finish_pending_output must fail");
        assert!(err.to_string().contains("cancelled"));
        Ok(())
    }

    #[test]
    fn drain_pending_panic_restores_lane_ptr_and_wakes_waiters() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let embeddings_path = dir.path().join("embeddings.f16");
        std::fs::write(&embeddings_path, vec![0u8; 4 * 2 * 2])?;
        let embeddings = EmbeddingTable::open(&embeddings_path, 4, 2)?;
        let profile = test_profile(2, 4, 3)?;
        let panic_on_new_state = Arc::new(AtomicBool::new(false));
        let panic_flag = Arc::clone(&panic_on_new_state);
        let (coreml, mut coreml_scratches, coreml_states) = CoreMlModels::from_mock(
            MockCoreMlModels {
                output_kind: OutputKind::HiddenStates,
                bucket_rows: vec![3],
                batched_buckets: Vec::new(),
                ingest_rows: None,
                canned_output: PredictOutput::HiddenStates {
                    rows: 2,
                    width: 2,
                    data: vec![0.25; 4],
                },
                on_predict: None,
                on_predict_batched: None,
                batched_canned_outputs: None,
                on_ingest: None,
                on_new_state: Some(Arc::new(move || {
                    if panic_flag.load(Ordering::SeqCst) {
                        panic!("simulated new_lane_state panic");
                    }
                })),
            },
            1,
            AneRunnerPoolCapacity::SINGLE,
        );
        let host_scratch = ScratchBuffers::new(ContextSize::new(8)?, &[3], &[], None, &profile)?;
        let exec_scratch = DraftExecScratch {
            host: host_scratch,
            coreml: coreml_scratches.remove(0),
        };
        #[cfg(feature = "ane-scheduler")]
        let scheduler = test_scheduler();
        #[cfg(feature = "ane-scheduler")]
        let model_key = AneModelKey::from_name("mock-panic-restore");
        #[cfg(feature = "ane-scheduler")]
        let exec_pool = scheduler.pool(model_key, vec![exec_scratch])?;
        let lanes = LaneSlots::from_states(coreml_states, 8);
        let draft = Arc::new(AneDraft {
            coreml,
            embeddings,
            output_projector: None,
            #[cfg(feature = "ane-scheduler")]
            scheduler,
            #[cfg(feature = "ane-scheduler")]
            model_key,
            #[cfg(feature = "ane-scheduler")]
            cost_units: AneCostUnits::ONE,
            #[cfg(feature = "ane-scheduler")]
            resident_warm: AtomicBool::new(false),
            #[cfg(feature = "ane-scheduler")]
            exec_pool,
            #[cfg(not(feature = "ane-scheduler"))]
            exec_slot: DirectExecPool::new(vec![exec_scratch]),
            pool_config: AnePoolConfig::default(),
            #[cfg(feature = "conversion")]
            _package_dir: None,
            context: ContextSize::new(8)?,
            features_layout: FeaturesLayout::TapPackedWidth,
            profile,
            max_proposals: 2,
            lanes,
        });

        draft.ingest(0, &[0.1, 0.2], &[0])?;
        panic_on_new_state.store(true, Ordering::SeqCst);

        // Hold lane checkout while issuing a waiter and a pending clear, then unwind the holder.
        let lane0 = draft.lane_index(0)?;
        let draft_holder = Arc::clone(&draft);
        let holder = std::thread::spawn(move || {
            let mut checked_out = draft_holder
                .lanes
                .checkout_single(lane0, &draft_holder.coreml);
            checked_out.state_dirty = true;
            draft_holder.clear(0);
            panic!("holder unwinding with pending clear");
        });
        assert!(holder.join().is_err());

        // Disable panic hook and verify lane ptr is restored, pending was cleared, and waiters do not deadlock.
        panic_on_new_state.store(false, Ordering::SeqCst);
        let lane = draft.lanes.checkout_single(lane0, &draft.coreml);
        assert!(lane.pending.is_empty());
        assert!(lane.slots.iter().all(Option::is_none));
        drop(lane);

        // Also verify normal (non-unwinding) drop where drain_pending panics still restores ptr and wakes waiters.
        draft.ingest(0, &[0.3, 0.4], &[1])?;
        panic_on_new_state.store(true, Ordering::SeqCst);
        let waiter_draft = Arc::clone(&draft);
        let panic_off = Arc::clone(&panic_on_new_state);
        let (tx, rx) = std::sync::mpsc::channel();
        let dropper = std::thread::spawn(move || {
            let mut checked_out = waiter_draft
                .lanes
                .checkout_single(lane0, &waiter_draft.coreml);
            checked_out.state_dirty = true;
            tx.send(()).unwrap();
            std::thread::sleep(Duration::from_millis(20));
            waiter_draft.clear(0);
            drop(checked_out);
        });
        rx.recv().unwrap();
        let waiter = std::thread::spawn({
            let waiter_draft = Arc::clone(&draft);
            move || {
                let lane = waiter_draft
                    .lanes
                    .checkout_single(lane0, &waiter_draft.coreml);
                assert!(lane.pending.is_empty());
            }
        });
        assert!(dropper.join().is_err());
        panic_off.store(false, Ordering::SeqCst);
        waiter.join().expect("waiter must not deadlock");

        // Once cleaned successfully, subsequent clears must skip new_lane_state().
        draft.clear(0);
        panic_on_new_state.store(true, Ordering::SeqCst);
        draft.clear(0);
        draft.clear(0);
        Ok(())
    }

    #[test]
    fn ingest_and_propose_body_excludes_lane_wait_from_compute_elapsed() -> Result<()> {
        struct DummyProjector;
        impl OutputHeadProjector for DummyProjector {
            fn project_argmax(
                &self,
                _hidden: &[f32],
                rows: usize,
                _width: usize,
            ) -> Result<Vec<i32>> {
                Ok(vec![0; rows])
            }
        }

        let (_dir, draft) = AneDraft::mock_for_test(1, Some(Arc::new(DummyProjector)))?;
        draft.ingest(0, &[0.1, 0.2, 0.3, 0.4], &[0, 1])?;
        let gen0 = draft.lane_generation(0)?;

        let draft = Arc::new(draft);
        let holder_draft = Arc::clone(&draft);
        let (tx, rx) = std::sync::mpsc::channel();
        let holder = std::thread::spawn(move || {
            let _guard = holder_draft.lock_lane_for_test(0).unwrap();
            tx.send(()).unwrap();
            std::thread::sleep(Duration::from_millis(30));
        });
        rx.recv().unwrap();

        let started = Instant::now();
        let outcome = draft
            .ingest_and_propose_body(0, gen0, None, None, None, 0, 2, 1, None)?
            .expect("propose should succeed after lane release");
        let wall = started.elapsed();
        holder.join().unwrap();

        assert!(wall >= Duration::from_millis(25), "wall={wall:?}");
        assert!(
            outcome.compute_elapsed < Duration::from_millis(15),
            "compute_elapsed={:?} should exclude wait (wall={wall:?})",
            outcome.compute_elapsed
        );
        Ok(())
    }

    #[test]
    fn multi_bucket_selects_larger_bucket_for_pending_rows_without_ingest() -> Result<()> {
        let (context, width, vocab) = (64, 2, 4);
        let bucket_rows = vec![3, 7];
        let ingest_rows = Some(64);
        let dir = tempfile::tempdir()?;
        let embeddings_path = dir.path().join("embeddings.f16");
        std::fs::write(&embeddings_path, vec![0u8; vocab * width * 2])?;
        let embeddings = EmbeddingTable::open(&embeddings_path, vocab, width)?;
        let profile = test_profile_for_mock(width, vocab, 7)?;
        let ingest_calls = Arc::new(AtomicUsize::new(0));
        let predict_calls = Arc::new(AtomicUsize::new(0));
        let ingest_counter = Arc::clone(&ingest_calls);
        let predict_counter = Arc::clone(&predict_calls);
        let (coreml, mut coreml_scratches, coreml_states) = CoreMlModels::from_mock(
            MockCoreMlModels {
                output_kind: OutputKind::Tokens,
                bucket_rows: bucket_rows.clone(),
                batched_buckets: Vec::new(),
                ingest_rows,
                canned_output: PredictOutput::Tokens(vec![1, 2, 1, 2, 1, 2]),
                on_predict: Some(Arc::new(move || {
                    predict_counter.fetch_add(1, Ordering::SeqCst);
                })),
                on_predict_batched: None,
                batched_canned_outputs: None,
                on_ingest: Some(Arc::new(move || {
                    ingest_counter.fetch_add(1, Ordering::SeqCst);
                })),
                on_new_state: None,
            },
            1,
            AneRunnerPoolCapacity::SINGLE,
        );
        let context = ContextSize::new(context)?;
        let host_scratch = ScratchBuffers::new(context, &bucket_rows, &[], ingest_rows, &profile)?;
        let exec_scratch = DraftExecScratch {
            host: host_scratch,
            coreml: coreml_scratches.remove(0),
        };
        #[cfg(feature = "ane-scheduler")]
        let scheduler = test_scheduler();
        #[cfg(feature = "ane-scheduler")]
        let model_key = AneModelKey::from_name("mock-multi-bucket");
        #[cfg(feature = "ane-scheduler")]
        let exec_pool = scheduler.pool(model_key, vec![exec_scratch])?;
        let lanes = LaneSlots::from_states(coreml_states, context.get());
        let draft = AneDraft {
            coreml,
            embeddings,
            output_projector: None,
            #[cfg(feature = "ane-scheduler")]
            scheduler,
            #[cfg(feature = "ane-scheduler")]
            model_key,
            #[cfg(feature = "ane-scheduler")]
            cost_units: AneCostUnits::ONE,
            #[cfg(feature = "ane-scheduler")]
            resident_warm: AtomicBool::new(false),
            #[cfg(feature = "ane-scheduler")]
            exec_pool,
            #[cfg(not(feature = "ane-scheduler"))]
            exec_slot: DirectExecPool::new(vec![exec_scratch]),
            pool_config: AnePoolConfig::default(),
            #[cfg(feature = "conversion")]
            _package_dir: None,
            context,
            features_layout: FeaturesLayout::TapPackedWidth,
            profile,
            max_proposals: 6,
            lanes,
        };

        // 5 pending rows exceed bucket 0 (rows=3), but fit in bucket 1 (rows=7) even when max_tokens=2.
        draft.ingest(0, &[0.1; 10], &[0, 1, 2, 3, 4])?;
        let tokens = draft.propose(0, 5, 1, 2)?;
        assert_eq!(tokens, vec![1, 2]);
        assert_eq!(ingest_calls.load(Ordering::SeqCst), 0);
        assert_eq!(predict_calls.load(Ordering::SeqCst), 1);

        // True overflow beyond the largest bucket (8 > 7) still drains via ingest.
        draft.ingest(0, &[0.1; 16], &[5, 6, 7, 8, 9, 10, 11, 12])?;
        let tokens = draft.propose(0, 13, 1, 2)?;
        assert_eq!(tokens, vec![1, 2]);
        assert_eq!(ingest_calls.load(Ordering::SeqCst), 1);
        assert_eq!(predict_calls.load(Ordering::SeqCst), 2);
        Ok(())
    }

    #[test]
    fn manifest_metadata_parses_with_and_without_batched_buckets() -> Result<()> {
        let legacy_json = serde_json::json!({
            "format_version": 4,
            "draft_sha256": "abc",
            "target_fingerprint": "fp",
            "context": 8,
            "rows": 3,
            "propose_buckets": [{ "function": "main", "rows": 3 }],
            "token_output": false,
            "body_only": true,
            "taps": [0],
            "profile": test_profile_for_mock(2, 4, 3)?,
        });
        let legacy: PackageMetadata = serde_json::from_value(legacy_json)?;
        assert!(legacy.batched_buckets.is_empty());
        assert_eq!(legacy.propose_buckets[0].batch_lanes, 1);

        let batched_json = serde_json::json!({
            "format_version": 4,
            "draft_sha256": "abc",
            "target_fingerprint": "fp",
            "context": 8,
            "rows": 3,
            "propose_buckets": [{ "function": "main", "rows": 3 }],
            "batched_buckets": [
                { "function": "propose_b2_r3", "batch_lanes": 2, "rows": 3 },
                { "function": "propose_b4_r3", "batch_lanes": 4, "rows": 3 }
            ],
            "token_output": false,
            "body_only": true,
            "taps": [0],
            "profile": test_profile_for_mock(2, 4, 3)?,
        });
        let batched: PackageMetadata = serde_json::from_value(batched_json)?;
        assert_eq!(batched.batched_buckets.len(), 2);
        assert_eq!(batched.batched_buckets[0].batch_lanes, 2);
        assert_eq!(batched.batched_buckets[1].batch_lanes, 4);
        Ok(())
    }

    #[cfg(feature = "ane-scheduler")]
    #[test]
    fn pool_config_wires_exclusive_model_and_speculative_draft_workload() -> Result<()> {
        use skippy_ane_scheduler::ane_scheduler::ModelConcurrency;

        let (_dir1, draft1) = build_mock_draft_full(
            2,
            AnePoolConfig::default(),
            Vec::new(),
            None,
            None,
            None,
            None,
            test_scheduler(),
        )?;
        let req1 = draft1.ane_request();
        assert_eq!(req1.workload, AneWorkload::SpeculativeDraft);
        assert_eq!(req1.model_concurrency, ModelConcurrency::Exclusive);
        assert_eq!(draft1.exec_pool.capacity(), 1);

        let dual = AnePoolConfig::for_capacity(AneRunnerPoolCapacity::ULTRA_DUAL);
        let (_dir2, draft2) = build_mock_draft_full(
            2,
            dual,
            Vec::new(),
            None,
            None,
            None,
            None,
            test_scheduler(),
        )?;
        let req2 = draft2.ane_request();
        assert_eq!(req2.workload, AneWorkload::SpeculativeDraft);
        assert_eq!(req2.model_concurrency, ModelConcurrency::Shared);
        assert_eq!(draft2.exec_pool.capacity(), 2);
        Ok(())
    }

    #[cfg(feature = "ane-scheduler")]
    #[test]
    fn execute_batched_group_pool_checkout_error_scopes_to_group_only() -> Result<()> {
        let (_dir, mut draft) = build_mock_draft_full(
            4,
            AnePoolConfig::default(),
            vec![(2, 3)],
            None,
            None,
            None,
            None,
            test_scheduler(),
        )?;
        // Trigger OffloadPoolError::WrongModel on pool checkout.
        draft.model_key = AneModelKey::from_name("mismatched-pool-key");

        let make_valid = |idx: usize, seq_id: i32| ValidBatchRequest {
            idx,
            lane_idx: draft.lanes.resolve(seq_id).unwrap(),
            anchor_position: 0,
            ingest_width: None,
            req: BatchedBodyRequest {
                seq_id,
                anchor: 1,
                anchor_position: 0,
                max_drafts: 2,
                expected_generation: LaneGeneration::default(),
                clear_before_ingest: None,
                clear_before_propose: None,
                pending_ingest: None,
                cancel: None,
            },
        };

        let group_outcome = draft.execute_batched_group(vec![make_valid(0, 0), make_valid(2, 1)]);
        let returned_indices: Vec<usize> =
            group_outcome.outcomes.iter().map(|(idx, _)| *idx).collect();
        assert_eq!(returned_indices, vec![0, 2]);
        let mut results: Vec<Option<Result<Option<AneBodyProposal>>>> =
            (0..4).map(|_| None).collect();
        group_outcome.scatter_into(&mut results);

        assert!(
            results[0].as_ref().is_some_and(Result::is_err),
            "group-0 member at idx 0 must receive pool checkout error"
        );
        assert!(
            results[2].as_ref().is_some_and(Result::is_err),
            "group-0 member at idx 2 must receive pool checkout error"
        );
        assert!(
            results[1].is_none(),
            "unrelated group-1 slot at idx 1 must remain untouched"
        );
        assert!(
            results[3].is_none(),
            "unrelated overflow slot at idx 3 must remain untouched"
        );
        Ok(())
    }

    #[test]
    fn ordered_lane_checkout_sorts_splits_duplicates_and_computes_ascending_affinity() -> Result<()>
    {
        let (_dir, draft) = build_mock_draft_full(
            4,
            AnePoolConfig::for_capacity(AneRunnerPoolCapacity::ULTRA_DUAL),
            vec![(2, 3)],
            None,
            None,
            None,
            None,
            #[cfg(feature = "ane-scheduler")]
            test_scheduler(),
        )?;

        let input = vec![(10usize, 2i32), (11, 0), (12, 2), (13, 1), (14, 0)];
        let (checkout, overflow) = draft.lanes.checkout_batch_ordered(
            input,
            |&(_, seq_id)| draft.lanes.resolve(seq_id).unwrap(),
            &draft.coreml,
        );
        #[cfg(feature = "ane-scheduler")]
        assert_eq!(checkout.affinity(), RunnerAffinity::from_lanes(&[0, 1, 2]));
        let checked_out_keys: Vec<(usize, i32)> = checkout
            .into_entries()
            .into_iter()
            .map(|(item, _guard)| item)
            .collect();
        assert_eq!(checked_out_keys, vec![(11, 0), (13, 1), (10, 2)]);
        assert_eq!(overflow, vec![(14, 0), (12, 2)]);
        Ok(())
    }

    #[test]
    fn ingest_and_propose_body_batch_groups_b2_b4_and_falls_back_to_b1() -> Result<()> {
        struct IdentityProjector;
        impl OutputHeadProjector for IdentityProjector {
            fn project_argmax(&self, _h: &[f32], rows: usize, _w: usize) -> Result<Vec<i32>> {
                Ok(vec![0; rows])
            }
        }

        let solo_calls = Arc::new(AtomicUsize::new(0));
        let batched_calls = Arc::new(Mutex::new(Vec::<(usize, usize)>::new()));
        let solo_hook = Arc::clone(&solo_calls);
        let batch_hook = Arc::clone(&batched_calls);

        let (_dir, draft) = build_mock_draft_full(
            5,
            AnePoolConfig::default(),
            vec![(2, 3), (4, 3)],
            Some(Arc::new(move || {
                solo_hook.fetch_add(1, Ordering::SeqCst);
            })),
            Some(Arc::new(move |b, r| {
                batch_hook.lock().unwrap().push((b, r));
            })),
            Some(Arc::new(|b, r| {
                (0..b)
                    .map(|lane| PredictOutput::HiddenStates {
                        rows: r - 1,
                        width: 2,
                        data: vec![(lane + 1) as f32; (r - 1) * 2],
                    })
                    .collect()
            })),
            Some(Arc::new(IdentityProjector)),
            #[cfg(feature = "ane-scheduler")]
            test_scheduler(),
        )?;

        assert_eq!(draft.supported_batch_lanes(), vec![2, 4]);
        assert!(draft.has_batched_bucket(2, 3));
        assert!(draft.has_batched_bucket(4, 3));
        assert!(!draft.has_batched_bucket(3, 3));

        let make_req = |seq_id: i32, expected_gen: u64, anchor_pos: u64| BatchedBodyRequest {
            seq_id,
            expected_generation: LaneGeneration::new(expected_gen),
            clear_before_ingest: None,
            pending_ingest: Some((anchor_pos, vec![anchor_pos as i32 - 1], vec![0.1, 0.2])),
            clear_before_propose: None,
            anchor: 0,
            anchor_position: anchor_pos,
            max_drafts: 2,
            cancel: None,
        };

        // 1 request -> transparent B=1 fallback.
        let out_1 = draft.ingest_and_propose_body_batch(vec![make_req(0, 0, 1)]);
        assert_eq!(out_1.len(), 1);
        assert!(out_1[0].as_ref().unwrap().is_some());
        assert_eq!(solo_calls.load(Ordering::SeqCst), 1);
        assert!(batched_calls.lock().unwrap().is_empty());

        // 2 requests -> B=2 batch.
        let out_2 = draft.ingest_and_propose_body_batch(vec![make_req(1, 0, 1), make_req(2, 0, 1)]);
        assert_eq!(out_2.len(), 2);
        assert!(out_2.iter().all(|r| r.as_ref().unwrap().is_some()));
        assert_eq!(*batched_calls.lock().unwrap(), vec![(2, 3)]);
        assert_eq!(solo_calls.load(Ordering::SeqCst), 1);

        // 4 requests -> B=4 batch.
        let out_4 = draft.ingest_and_propose_body_batch(vec![
            make_req(0, 0, 2),
            make_req(1, 0, 2),
            make_req(2, 0, 2),
            make_req(3, 0, 2),
        ]);
        assert_eq!(out_4.len(), 4);
        assert!(out_4.iter().all(|r| r.as_ref().unwrap().is_some()));
        assert_eq!(*batched_calls.lock().unwrap(), vec![(2, 3), (4, 3)]);

        // 3 requests -> B=2 + B=1 fallback.
        let out_3 = draft.ingest_and_propose_body_batch(vec![
            make_req(0, 0, 3),
            make_req(1, 0, 3),
            make_req(2, 0, 3),
        ]);
        assert_eq!(out_3.len(), 3);
        assert!(out_3.iter().all(|r| r.as_ref().unwrap().is_some()));
        assert_eq!(*batched_calls.lock().unwrap(), vec![(2, 3), (4, 3), (2, 3)]);
        assert_eq!(solo_calls.load(Ordering::SeqCst), 2);

        // Request on a model with NO batched buckets falls back cleanly to B=1.
        let solo_only_calls = Arc::new(AtomicUsize::new(0));
        let solo_only_hook = Arc::clone(&solo_only_calls);
        let (_dir_b1, draft_b1) = build_mock_draft_with_lanes(
            2,
            Some(Arc::new(move || {
                solo_only_hook.fetch_add(1, Ordering::SeqCst);
            })),
            Some(Arc::new(IdentityProjector)),
            #[cfg(feature = "ane-scheduler")]
            test_scheduler(),
        )?;
        let out_b1_fallback =
            draft_b1.ingest_and_propose_body_batch(vec![make_req(0, 0, 1), make_req(1, 0, 1)]);
        assert_eq!(out_b1_fallback.len(), 2);
        assert!(
            out_b1_fallback
                .iter()
                .all(|r| r.as_ref().unwrap().is_some())
        );
        assert_eq!(solo_only_calls.load(Ordering::SeqCst), 2);
        Ok(())
    }

    #[test]
    fn ingest_and_propose_body_batch_isolates_stale_gen_cancel_and_lane_wait() -> Result<()> {
        struct IdentityProjector;
        impl OutputHeadProjector for IdentityProjector {
            fn project_argmax(&self, _h: &[f32], rows: usize, _w: usize) -> Result<Vec<i32>> {
                Ok(vec![0; rows])
            }
        }

        let batched_calls = Arc::new(AtomicUsize::new(0));
        let batch_hook = Arc::clone(&batched_calls);
        let (_dir, draft) = build_mock_draft_full(
            4,
            AnePoolConfig::default(),
            vec![(2, 3)],
            None,
            Some(Arc::new(move |_, _| {
                batch_hook.fetch_add(1, Ordering::SeqCst);
            })),
            None,
            Some(Arc::new(IdentityProjector)),
            #[cfg(feature = "ane-scheduler")]
            test_scheduler(),
        )?;
        let draft = Arc::new(draft);

        // Pre-flight stale generation (lane 0 bumped) and pre-cancelled lane 1 must NOT block or fail lanes 2+3.
        draft.ingest(0, &[0.1, 0.2], &[0])?;
        let gen0_stale = 0; // actual generation is now 1
        let cancel_lane1 = CancellationToken::new();
        cancel_lane1.cancel();
        let cancel_lane2 = CancellationToken::new();

        let batch = vec![
            BatchedBodyRequest {
                seq_id: 0,
                expected_generation: LaneGeneration::new(gen0_stale),
                clear_before_ingest: None,
                pending_ingest: None,
                clear_before_propose: None,
                anchor: 0,
                anchor_position: 1,
                max_drafts: 1,
                cancel: None,
            },
            BatchedBodyRequest {
                seq_id: 1,
                expected_generation: LaneGeneration::ZERO,
                clear_before_ingest: None,
                pending_ingest: None,
                clear_before_propose: None,
                anchor: 0,
                anchor_position: 1,
                max_drafts: 1,
                cancel: Some(cancel_lane1),
            },
            BatchedBodyRequest {
                seq_id: 2,
                expected_generation: LaneGeneration::ZERO,
                clear_before_ingest: None,
                pending_ingest: Some((1, vec![0], vec![0.3, 0.4])),
                clear_before_propose: None,
                anchor: 0,
                anchor_position: 1,
                max_drafts: 1,
                cancel: Some(cancel_lane2.clone()),
            },
            BatchedBodyRequest {
                seq_id: 3,
                expected_generation: LaneGeneration::ZERO,
                clear_before_ingest: None,
                pending_ingest: Some((1, vec![0], vec![0.5, 0.6])),
                clear_before_propose: None,
                anchor: 0,
                anchor_position: 1,
                max_drafts: 1,
                cancel: None,
            },
        ];

        // Hold lane 2 for 30ms and cancel it mid-wait; lane 3 must still finish via B=1 fallback
        // and its compute_us must exclude the 30ms lane wait.
        let holder_draft = Arc::clone(&draft);
        let cancel_mid_wait = cancel_lane2.clone();
        let (tx, rx) = std::sync::mpsc::channel();
        let holder = std::thread::spawn(move || {
            let _guard = holder_draft.lock_lane_for_test(2).unwrap();
            tx.send(()).unwrap();
            std::thread::sleep(Duration::from_millis(30));
            cancel_mid_wait.cancel();
        });
        rx.recv().unwrap();

        let started = Instant::now();
        let outcomes = draft.ingest_and_propose_body_batch(batch);
        let wall = started.elapsed();
        holder.join().unwrap();

        assert!(wall >= Duration::from_millis(25), "wall={wall:?}");
        assert_eq!(outcomes.len(), 4);
        assert!(
            outcomes[0].as_ref().unwrap().is_none(),
            "stale generation lane 0 must yield Ok(None)"
        );
        assert!(
            outcomes[1].as_ref().is_err(),
            "pre-cancelled lane 1 must yield Err"
        );
        assert!(
            outcomes[2].as_ref().is_err(),
            "mid-wait cancelled lane 2 must yield Err"
        );
        let lane3 = outcomes[3]
            .as_ref()
            .unwrap()
            .as_ref()
            .expect("peer lane 3 must succeed despite lane 0/1/2 aborts");
        assert!(
            lane3.compute_elapsed < Duration::from_millis(15) && lane3.compute_us() < 15_000,
            "compute_elapsed={:?} compute_us={} should exclude lane wait",
            lane3.compute_elapsed,
            lane3.compute_us()
        );
        // Lane 2 was cancelled before predict, so batched B=2 downgraded cleanly to solo B=1 for lane 3.
        assert_eq!(batched_calls.load(Ordering::SeqCst), 0);

        // Verify lane 2 slots were not corrupted by the aborted batch attempt.
        let lane2_guard = draft
            .lanes
            .checkout_single(draft.lane_index(2)?, &draft.coreml);
        assert!(lane2_guard.pending.is_empty());
        assert!(lane2_guard.slots.iter().all(Option::is_none));
        Ok(())
    }

    #[test]
    fn intra_group_fallback_preserves_drain_ingest_clears_failed_lane_and_orders_groups()
    -> Result<()> {
        struct IdentityProjector;
        impl OutputHeadProjector for IdentityProjector {
            fn project_argmax(&self, _h: &[f32], rows: usize, _w: usize) -> Result<Vec<i32>> {
                Ok(vec![0; rows])
            }
        }

        // Part 1: Slot 0 drains excess pending rows (> bucket_rows=3) and Slot 1 cancels mid-group.
        // Slot 0 must fall back to solo preserving drain ingest_elapsed + compute_elapsed with intact
        // KV slots, while Slot 1 returns Err and has clear_lane invoked (no stale buffered rows).
        let cancel_lane1 = CancellationToken::new();
        let cancel_on_drain = cancel_lane1.clone();
        let solo_calls = Arc::new(AtomicUsize::new(0));
        let solo_hook_calls = Arc::clone(&solo_calls);
        let batched_calls = Arc::new(AtomicUsize::new(0));
        let batch_hook = Arc::clone(&batched_calls);
        let (_dir, draft) = build_mock_draft_full(
            3,
            AnePoolConfig::default(),
            vec![(2, 3)],
            Some(Arc::new(move || {
                if solo_hook_calls.fetch_add(1, Ordering::SeqCst) == 0 {
                    std::thread::sleep(Duration::from_millis(25));
                    cancel_on_drain.cancel();
                }
            })),
            Some(Arc::new(move |_, _| {
                batch_hook.fetch_add(1, Ordering::SeqCst);
            })),
            Some(Arc::new(|b, r| {
                (0..b)
                    .map(|slot| PredictOutput::HiddenStates {
                        rows: r - 1,
                        width: 2,
                        data: vec![(slot + 1) as f32; (r - 1) * 2],
                    })
                    .collect()
            })),
            Some(Arc::new(IdentityProjector)),
            #[cfg(feature = "ane-scheduler")]
            test_scheduler(),
        )?;

        let outcomes = draft.ingest_and_propose_body_batch(vec![
            BatchedBodyRequest {
                seq_id: 0,
                expected_generation: LaneGeneration::ZERO,
                clear_before_ingest: None,
                pending_ingest: Some((
                    4,
                    vec![0, 1, 2, 3],
                    vec![0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8],
                )),
                clear_before_propose: None,
                anchor: 0,
                anchor_position: 4,
                max_drafts: 2,
                cancel: None,
            },
            BatchedBodyRequest {
                seq_id: 1,
                expected_generation: LaneGeneration::ZERO,
                clear_before_ingest: None,
                pending_ingest: Some((2, vec![0, 1], vec![0.9, 1.0, 1.1, 1.2])),
                clear_before_propose: None,
                anchor: 0,
                anchor_position: 2,
                max_drafts: 2,
                cancel: Some(cancel_lane1),
            },
        ]);

        assert_eq!(outcomes.len(), 2);
        assert_eq!(batched_calls.load(Ordering::SeqCst), 0);
        let lane0_out = outcomes[0]
            .as_ref()
            .expect("slot 0 must succeed via solo fallback")
            .as_ref()
            .expect("slot 0 generation is current");
        let PendingAneOutput::HiddenStates { ingest_elapsed, .. } = &lane0_out.output else {
            panic!("expected HiddenStates output");
        };
        assert!(
            *ingest_elapsed >= Duration::from_millis(20),
            "prior drain ingest_elapsed={ingest_elapsed:?} must be preserved on solo fallback"
        );
        assert!(
            lane0_out.compute_elapsed >= Duration::from_millis(20),
            "compute_elapsed={:?} must include prior drain ingest time",
            lane0_out.compute_elapsed
        );
        assert!(
            outcomes[1].is_err(),
            "mid-group cancelled slot 1 must return Err"
        );
        {
            let lane0 = draft
                .lanes
                .checkout_single(draft.lane_index(0)?, &draft.coreml);
            assert!(lane0.pending.is_empty());
            assert_eq!(
                lane0.slots,
                vec![Some(0), Some(1), Some(2), Some(3), None, None, None, None]
            );
            let lane1 = draft
                .lanes
                .checkout_single(draft.lane_index(1)?, &draft.coreml);
            assert!(lane1.pending.is_empty());
            assert!(lane1.slots.iter().all(Option::is_none));
        }

        // Part 2: Invalid anchor fails in preflight without mutating lane or failing peer.
        let invalid_anchor_out = draft.ingest_and_propose_body_batch(vec![
            BatchedBodyRequest {
                seq_id: 1,
                expected_generation: draft.lane_generation(1)?,
                clear_before_ingest: None,
                pending_ingest: Some((1, vec![0], vec![0.2, 0.3])),
                clear_before_propose: None,
                anchor: 99,
                anchor_position: 1,
                max_drafts: 1,
                cancel: None,
            },
            BatchedBodyRequest {
                seq_id: 2,
                expected_generation: LaneGeneration::ZERO,
                clear_before_ingest: None,
                pending_ingest: Some((1, vec![0], vec![0.4, 0.5])),
                clear_before_propose: None,
                anchor: 0,
                anchor_position: 1,
                max_drafts: 1,
                cancel: None,
            },
        ]);
        assert!(invalid_anchor_out[0].is_err());
        assert!(invalid_anchor_out[1].as_ref().unwrap().is_some());
        {
            let lane1 = draft
                .lanes
                .checkout_single(draft.lane_index(1)?, &draft.coreml);
            assert!(lane1.pending.is_empty());
            assert!(lane1.slots.iter().all(Option::is_none));
        }

        // Part 3: Permutation-invariant B=2 group slicing when primary.len() == 3 > B=2.
        // Regardless of caller order ([2, 1, 0] vs [0, 1, 2]), lanes 0 & 1 form the B=2
        // group (receiving slot outputs 1.0 and 2.0) and lane 2 runs solo (0.25).
        let gen0 = draft.lane_generation(0)?;
        let gen1 = draft.lane_generation(1)?;
        let gen2 = draft.lane_generation(2)?;
        let make_perm_req =
            |seq_id: i32, expected_generation: LaneGeneration, pos: u64| BatchedBodyRequest {
                seq_id,
                expected_generation,
                clear_before_ingest: None,
                pending_ingest: Some((pos, vec![pos as i32 - 1], vec![0.1, 0.2])),
                clear_before_propose: None,
                anchor: 0,
                anchor_position: pos,
                max_drafts: 2,
                cancel: None,
            };
        let rev = draft.ingest_and_propose_body_batch(vec![
            make_perm_req(2, gen2, 2),
            make_perm_req(1, gen1, 1),
            make_perm_req(0, gen0, 5),
        ]);
        let fwd = draft.ingest_and_propose_body_batch(vec![
            make_perm_req(0, gen0, 6),
            make_perm_req(1, gen1, 2),
            make_perm_req(2, gen2, 3),
        ]);
        let first_val = |entry: &Result<Option<AneBodyProposal>>| -> f32 {
            let PendingAneOutput::HiddenStates { data, .. } =
                &entry.as_ref().unwrap().as_ref().unwrap().output
            else {
                panic!("expected HiddenStates");
            };
            data[0]
        };
        // In `rev`: index 0 is lane 2 (solo -> 0.25), index 1 is lane 1 (slot 1 -> 2.0), index 2 is lane 0 (slot 0 -> 1.0).
        assert_eq!(first_val(&rev[0]), 0.25);
        assert_eq!(first_val(&rev[1]), 2.0);
        assert_eq!(first_val(&rev[2]), 1.0);
        // In `fwd`: index 0 is lane 0 (slot 0 -> 1.0), index 1 is lane 1 (slot 1 -> 2.0), index 2 is lane 2 (solo -> 0.25).
        assert_eq!(first_val(&fwd[0]), 1.0);
        assert_eq!(first_val(&fwd[1]), 2.0);
        assert_eq!(first_val(&fwd[2]), 0.25);
        Ok(())
    }

    #[test]
    fn concurrent_p2_reversed_batches_never_deadlock_and_report_effective_slots() -> Result<()> {
        struct IdentityProjector;
        impl OutputHeadProjector for IdentityProjector {
            fn project_argmax(&self, _h: &[f32], rows: usize, _w: usize) -> Result<Vec<i32>> {
                Ok(vec![0; rows])
            }
        }

        let p2_cfg = AnePoolConfig::for_capacity(AneRunnerPoolCapacity::ULTRA_DUAL);

        #[cfg(feature = "ane-scheduler")]
        {
            use skippy_ane_scheduler::ane_scheduler::{AneScheduler, AneSchedulerConfig};
            let p1_cfg = AnePoolConfig::for_capacity(AneRunnerPoolCapacity::SINGLE);
            let sched_p1 = AneScheduler::new(AneSchedulerConfig::default());
            let (_dir1, draft_p1) = build_mock_draft_full(
                2,
                p1_cfg,
                vec![(2, 3)],
                None,
                None,
                None,
                Some(Arc::new(IdentityProjector)),
                sched_p1,
            )?;
            assert_eq!(
                draft_p1.queue_eta_snapshot().unwrap().effective_model_slots,
                std::num::NonZeroUsize::new(1)
            );
        }

        let (_dir2, draft) = build_mock_draft_full(
            4,
            p2_cfg,
            vec![(2, 3)],
            None,
            None,
            None,
            Some(Arc::new(IdentityProjector)),
            #[cfg(feature = "ane-scheduler")]
            skippy_ane_scheduler::ane_scheduler::AneScheduler::new(
                skippy_ane_scheduler::ane_scheduler::AneSchedulerConfig::default(),
            ),
        )?;
        #[cfg(feature = "ane-scheduler")]
        assert_eq!(
            draft.queue_eta_snapshot().unwrap().effective_model_slots,
            std::num::NonZeroUsize::new(2)
        );

        let draft = Arc::new(draft);
        let barrier = Arc::new(std::sync::Barrier::new(2));
        let mut handles = Vec::new();
        for order in [[0i32, 1i32], [1i32, 0i32]] {
            let draft = Arc::clone(&draft);
            let barrier = Arc::clone(&barrier);
            handles.push(std::thread::spawn(move || -> Result<()> {
                for step in 0..150u64 {
                    barrier.wait();
                    let batch = order
                        .iter()
                        .map(|&seq_id| BatchedBodyRequest {
                            seq_id,
                            expected_generation: LaneGeneration::ZERO,
                            clear_before_ingest: None,
                            pending_ingest: None,
                            clear_before_propose: None,
                            anchor: seq_id,
                            anchor_position: step + 1,
                            max_drafts: 1,
                            cancel: None,
                        })
                        .collect();
                    let outcomes = draft.ingest_and_propose_body_batch(batch);
                    assert_eq!(outcomes.len(), 2);
                    assert!(outcomes[0].as_ref().unwrap().is_some());
                    assert!(outcomes[1].as_ref().unwrap().is_some());
                }
                Ok(())
            }));
        }
        for handle in handles {
            handle.join().unwrap()?;
        }
        Ok(())
    }

    #[cfg(feature = "conversion")]
    struct SyntheticDFlashFixture {
        _dir: tempfile::TempDir,
        draft_gguf: std::path::PathBuf,
        target_gguf: std::path::PathBuf,
        model_out: std::path::PathBuf,
        width: usize,
        vocab: usize,
        rows: usize,
    }

    #[cfg(feature = "conversion")]
    fn build_synthetic_dflash_fixture() -> Result<SyntheticDFlashFixture> {
        use runtimed_gguf::MetaValue;

        fn push_str(bytes: &mut Vec<u8>, value: &str) {
            bytes.extend_from_slice(&(value.len() as u64).to_le_bytes());
            bytes.extend_from_slice(value.as_bytes());
        }

        fn write_gguf(
            path: &Path,
            entries: &[(&str, MetaValue)],
            tensors: &[(String, Vec<usize>)],
        ) {
            let mut bytes = Vec::new();
            bytes.extend_from_slice(b"GGUF");
            bytes.extend_from_slice(&3u32.to_le_bytes());
            bytes.extend_from_slice(&(tensors.len() as u64).to_le_bytes());
            bytes.extend_from_slice(&(entries.len() as u64).to_le_bytes());
            for (key, value) in entries {
                push_str(&mut bytes, key);
                match value {
                    MetaValue::U32(v) => {
                        bytes.extend_from_slice(&4u32.to_le_bytes());
                        bytes.extend_from_slice(&v.to_le_bytes());
                    }
                    MetaValue::Str(v) => {
                        bytes.extend_from_slice(&8u32.to_le_bytes());
                        push_str(&mut bytes, v);
                    }
                    MetaValue::Arr(vs) => {
                        bytes.extend_from_slice(&9u32.to_le_bytes());
                        bytes.extend_from_slice(&4u32.to_le_bytes());
                        bytes.extend_from_slice(&(vs.len() as u64).to_le_bytes());
                        for v in vs {
                            let MetaValue::U32(u) = v else {
                                panic!("expected u32 array item");
                            };
                            bytes.extend_from_slice(&u.to_le_bytes());
                        }
                    }
                    _ => panic!("unsupported fixture meta"),
                }
            }
            let mut data = Vec::new();
            for (elem_seed, (name, shape)) in tensors.iter().enumerate() {
                push_str(&mut bytes, name);
                bytes.extend_from_slice(&(shape.len() as u32).to_le_bytes());
                for &dim in shape.iter().rev() {
                    bytes.extend_from_slice(&(dim as u64).to_le_bytes());
                }
                bytes.extend_from_slice(&0u32.to_le_bytes());
                data.resize(data.len().next_multiple_of(32), 0);
                bytes.extend_from_slice(&(data.len() as u64).to_le_bytes());
                let count: usize = shape.iter().product();
                let is_norm = name.contains("norm");
                for i in 0..count {
                    let val = if is_norm {
                        1.0 + ((i % 13) as f32 - 6.0) * 0.02
                    } else {
                        (((i * 7 + elem_seed * 19) % 43) as f32 - 21.0) * 0.015
                    };
                    data.extend_from_slice(&val.to_le_bytes());
                }
            }
            bytes.resize(bytes.len().next_multiple_of(32), 0);
            bytes.extend(data);
            std::fs::write(path, bytes).unwrap();
        }

        let dir = tempfile::tempdir()?;
        let draft_gguf = dir.path().join("draft.gguf");
        let target_gguf = dir.path().join("target.gguf");
        let model_out = dir.path().join("draft.mlmodelc");
        let (width, head_width, q_heads, kv_heads, ffn_width, vocab, context, rows) = (
            1024usize, 128usize, 8usize, 2usize, 1024usize, 64usize, 128usize, 4usize,
        );
        let kv_width = kv_heads * head_width;

        let mut tensors = vec![
            ("fc.weight".into(), vec![width, width * 2]),
            ("enc.output_norm.weight".into(), vec![width]),
            ("output_norm.weight".into(), vec![width]),
        ];
        for (name, shape) in [
            ("attn_q.weight", vec![width, width]),
            ("attn_k.weight", vec![kv_width, width]),
            ("attn_v.weight", vec![kv_width, width]),
            ("attn_output.weight", vec![width, width]),
            ("ffn_gate.weight", vec![ffn_width, width]),
            ("ffn_up.weight", vec![ffn_width, width]),
            ("ffn_down.weight", vec![width, ffn_width]),
            ("attn_norm.weight", vec![width]),
            ("attn_q_norm.weight", vec![head_width]),
            ("attn_k_norm.weight", vec![head_width]),
            ("ffn_norm.weight", vec![width]),
        ] {
            tensors.push((format!("blk.0.{name}"), shape));
        }
        write_gguf(
            &draft_gguf,
            &[
                ("general.architecture", MetaValue::Str("dflash".into())),
                ("dflash.block_count", MetaValue::U32(1)),
                ("dflash.embedding_length", MetaValue::U32(width as u32)),
                (
                    "dflash.attention.head_count",
                    MetaValue::U32(q_heads as u32),
                ),
                (
                    "dflash.attention.head_count_kv",
                    MetaValue::U32(kv_heads as u32),
                ),
                (
                    "dflash.feed_forward_length",
                    MetaValue::U32(ffn_width as u32),
                ),
                (
                    "dflash.target_layers",
                    MetaValue::Arr(vec![MetaValue::U32(0), MetaValue::U32(2)]),
                ),
                ("tokenizer.ggml.mask_token_id", MetaValue::U32(3)),
            ],
            &tensors,
        );
        write_gguf(
            &target_gguf,
            &[("general.architecture", MetaValue::Str("other".into()))],
            &[("token_embd.weight".into(), vec![vocab, width])],
        );

        crate::dflash::conversion::convert(&crate::dflash::conversion::ConversionOptions {
            draft: draft_gguf.clone(),
            target: target_gguf.clone(),
            out: model_out.clone(),
            embeddings_out: None,
            context,
            rows,
            extra_propose_rows: Vec::new(),
            batch_lanes: vec![2],
            head_mode: crate::DFlashHeadMode::BodyOnly,
            body_quant: crate::WeightQuant::Int8PerChannel,
            keep_package: false,
        })?;

        Ok(SyntheticDFlashFixture {
            _dir: dir,
            draft_gguf,
            target_gguf,
            model_out,
            width,
            vocab,
            rows,
        })
    }

    #[cfg(feature = "conversion")]
    #[test]
    #[ignore = "requires macOS ANE/Core ML runtime outside sandbox"]
    fn coreml_batched_b2_matches_b1_with_zero_kv_drift_across_ingest_transitions() -> Result<()> {
        struct NoopProjector;
        impl OutputHeadProjector for NoopProjector {
            fn project_argmax(&self, _h: &[f32], rows: usize, _w: usize) -> Result<Vec<i32>> {
                Ok(vec![0; rows])
            }
        }

        let fixture = build_synthetic_dflash_fixture()?;
        let (width, vocab, rows) = (fixture.width, fixture.vocab, fixture.rows);

        let pool_cfg = AnePoolConfig::for_capacity(AneRunnerPoolCapacity::SINGLE);
        let mut draft = AneDraft::from_compiled_with_pool_config(
            &fixture.model_out,
            None,
            4,
            vocab,
            Some(3),
            Some(&fixture.draft_gguf),
            &fixture.target_gguf,
            pool_cfg,
        )?;
        draft.set_output_projector(Arc::new(NoopProjector));
        assert_eq!(draft.supported_batch_lanes(), vec![2]);
        assert!(draft.has_batched_bucket(2, rows));

        let feat_w = width * 2;
        let make_feats = |seed: usize, count: usize| -> Vec<f32> {
            (0..count * feat_w)
                .map(|i| (((i * 3 + seed * 17) % 31) as f32 - 15.0) * 0.03)
                .collect()
        };

        // Pre-ingest 5 rows (triggers B=1 `ingest` path on overflow > rows=4) identically on
        // solo lanes (0, 1) and batched lanes (2, 3), then propose step 1 (B=1 vs B=2) and step 2 (B=1 vs B=1).
        let pre_pos = [0i32, 1, 2, 3, 4];
        let pre_a = make_feats(1, 5);
        let pre_b = make_feats(9, 5);
        let step1_a = make_feats(2, 2);
        let step1_b = make_feats(11, 2);
        let step2_a = make_feats(5, 2);
        let step2_b = make_feats(14, 2);

        draft.ingest(0, &pre_a, &pre_pos)?;
        draft.ingest(1, &pre_b, &pre_pos)?;
        draft.ingest(2, &pre_a, &pre_pos)?;
        draft.ingest(3, &pre_b, &pre_pos)?;

        let solo_a_1 = draft
            .ingest_and_propose_body(
                0,
                draft.lane_generation(0)?,
                None,
                Some((7, &[5, 6], &step1_a)),
                None,
                4,
                7,
                3,
                None,
            )?
            .unwrap();
        let solo_b_1 = draft
            .ingest_and_propose_body(
                1,
                draft.lane_generation(1)?,
                None,
                Some((7, &[5, 6], &step1_b)),
                None,
                7,
                7,
                3,
                None,
            )?
            .unwrap();

        let batch_1 = draft.ingest_and_propose_body_batch(vec![
            BatchedBodyRequest {
                seq_id: 2,
                expected_generation: draft.lane_generation(2)?,
                clear_before_ingest: None,
                pending_ingest: Some((7, vec![5, 6], step1_a)),
                clear_before_propose: None,
                anchor: 4,
                anchor_position: 7,
                max_drafts: 3,
                cancel: None,
            },
            BatchedBodyRequest {
                seq_id: 3,
                expected_generation: draft.lane_generation(3)?,
                clear_before_ingest: None,
                pending_ingest: Some((7, vec![5, 6], step1_b)),
                clear_before_propose: None,
                anchor: 7,
                anchor_position: 7,
                max_drafts: 3,
                cancel: None,
            },
        ]);
        let bat_a_1 = batch_1[0].as_ref().unwrap().as_ref().unwrap();
        let bat_b_1 = batch_1[1].as_ref().unwrap().as_ref().unwrap();

        fn extract_hidden(out: &AneBodyOutcome) -> &[f32] {
            match &out.output {
                PendingAneOutput::HiddenStates { data, .. } => data,
                PendingAneOutput::Tokens(_) => panic!("expected hidden states"),
            }
        }
        let max_diff = |lhs: &[f32], rhs: &[f32]| -> f32 {
            lhs.iter()
                .zip(rhs)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max)
        };
        assert!(
            max_diff(extract_hidden(&solo_a_1), extract_hidden(bat_a_1)) < 5e-3,
            "step1 lane A hidden drift"
        );
        assert!(
            max_diff(extract_hidden(&solo_b_1), extract_hidden(bat_b_1)) < 5e-3,
            "step1 lane B hidden drift"
        );

        // Consecutive batched B=2 step without intervening solo ops must copy 0 bytes in
        // `sync_kv_states_in` and only the newly written slots in `sync_kv_states_out`.
        let step1b_a = make_feats(3, 2);
        let step1b_b = make_feats(12, 2);
        let solo_a_1b = draft
            .ingest_and_propose_body(
                0,
                draft.lane_generation(0)?,
                None,
                Some((9, &[7, 8], &step1b_a)),
                None,
                5,
                9,
                3,
                None,
            )?
            .unwrap();
        let solo_b_1b = draft
            .ingest_and_propose_body(
                1,
                draft.lane_generation(1)?,
                None,
                Some((9, &[7, 8], &step1b_b)),
                None,
                8,
                9,
                3,
                None,
            )?
            .unwrap();
        let batch_1b = draft.ingest_and_propose_body_batch(vec![
            BatchedBodyRequest {
                seq_id: 2,
                expected_generation: draft.lane_generation(2)?,
                clear_before_ingest: None,
                pending_ingest: Some((9, vec![7, 8], step1b_a)),
                clear_before_propose: None,
                anchor: 5,
                anchor_position: 9,
                max_drafts: 3,
                cancel: None,
            },
            BatchedBodyRequest {
                seq_id: 3,
                expected_generation: draft.lane_generation(3)?,
                clear_before_ingest: None,
                pending_ingest: Some((9, vec![7, 8], step1b_b)),
                clear_before_propose: None,
                anchor: 8,
                anchor_position: 9,
                max_drafts: 3,
                cancel: None,
            },
        ]);
        let (sync_in_bytes, sync_out_bytes) = draft.coreml.last_kv_sync_bytes();
        assert_eq!(
            sync_in_bytes, 0,
            "consecutive B=2 step must not re-sync KV in"
        );
        let kv_heads_total: usize = draft.profile.kv_heads.iter().sum();
        let expected_out_bytes = 2 * 2 * kv_heads_total * draft.profile.head_width * 2 * 2;
        assert_eq!(sync_out_bytes, expected_out_bytes);
        let bat_a_1b = batch_1b[0].as_ref().unwrap().as_ref().unwrap();
        let bat_b_1b = batch_1b[1].as_ref().unwrap().as_ref().unwrap();
        assert!(
            max_diff(extract_hidden(&solo_a_1b), extract_hidden(bat_a_1b)) < 5e-3,
            "consecutive B=2 lane A hidden drift"
        );
        assert!(
            max_diff(extract_hidden(&solo_b_1b), extract_hidden(bat_b_1b)) < 5e-3,
            "consecutive B=2 lane B hidden drift"
        );

        // Truncate + clear transitions across B=1 and B=2 must maintain zero KV drift.
        draft.truncate(0, 7);
        draft.truncate(2, 7);
        draft.clear(1);
        draft.clear(3);

        // Follow-up B=1 propose on lanes 2 and 3 after B=2 step must match solo lanes 0 and 1 (zero KV drift).
        let solo_a_2 = draft
            .ingest_and_propose_body(
                0,
                draft.lane_generation(0)?,
                None,
                Some((9, &[7, 8], &step2_a)),
                None,
                5,
                9,
                3,
                None,
            )?
            .unwrap();
        let bat_a_2 = draft
            .ingest_and_propose_body(
                2,
                draft.lane_generation(2)?,
                None,
                Some((9, &[7, 8], &step2_a)),
                None,
                5,
                9,
                3,
                None,
            )?
            .unwrap();
        let solo_b_2 = draft
            .ingest_and_propose_body(
                1,
                draft.lane_generation(1)?,
                None,
                Some((2, &[0, 1], &step2_b)),
                None,
                8,
                2,
                3,
                None,
            )?
            .unwrap();
        let bat_b_2 = draft
            .ingest_and_propose_body(
                3,
                draft.lane_generation(3)?,
                None,
                Some((2, &[0, 1], &step2_b)),
                None,
                8,
                2,
                3,
                None,
            )?
            .unwrap();
        assert!(
            max_diff(extract_hidden(&solo_a_2), extract_hidden(&bat_a_2)) < 5e-3,
            "post-B2 -> truncate -> B1 lane A KV drift"
        );
        assert!(
            max_diff(extract_hidden(&solo_b_2), extract_hidden(&bat_b_2)) < 5e-3,
            "post-B2 -> clear -> B1 lane B KV drift"
        );

        // Follow-up B=2 step after clear/truncate must resync dirty/cleared slots accurately.
        let step3_a = make_feats(19, 1);
        let step3_b = make_feats(23, 1);
        let solo_a_3 = draft
            .ingest_and_propose_body(
                0,
                draft.lane_generation(0)?,
                None,
                Some((10, &[9], &step3_a)),
                None,
                6,
                10,
                3,
                None,
            )?
            .unwrap();
        let solo_b_3 = draft
            .ingest_and_propose_body(
                1,
                draft.lane_generation(1)?,
                None,
                Some((3, &[2], &step3_b)),
                None,
                9,
                3,
                3,
                None,
            )?
            .unwrap();
        let batch_3 = draft.ingest_and_propose_body_batch(vec![
            BatchedBodyRequest {
                seq_id: 2,
                expected_generation: draft.lane_generation(2)?,
                clear_before_ingest: None,
                pending_ingest: Some((10, vec![9], step3_a)),
                clear_before_propose: None,
                anchor: 6,
                anchor_position: 10,
                max_drafts: 3,
                cancel: None,
            },
            BatchedBodyRequest {
                seq_id: 3,
                expected_generation: draft.lane_generation(3)?,
                clear_before_ingest: None,
                pending_ingest: Some((3, vec![2], step3_b)),
                clear_before_propose: None,
                anchor: 9,
                anchor_position: 3,
                max_drafts: 3,
                cancel: None,
            },
        ]);
        let bat_a_3 = batch_3[0].as_ref().unwrap().as_ref().unwrap();
        let bat_b_3 = batch_3[1].as_ref().unwrap().as_ref().unwrap();
        assert!(
            max_diff(extract_hidden(&solo_a_3), extract_hidden(bat_a_3)) < 5e-3,
            "post-truncate B=2 lane A KV drift"
        );
        assert!(
            max_diff(extract_hidden(&solo_b_3), extract_hidden(bat_b_3)) < 5e-3,
            "post-clear B=2 lane B KV drift"
        );
        Ok(())
    }

    #[cfg(feature = "conversion")]
    #[test]
    #[ignore = "requires macOS ANE/Core ML runtime outside sandbox"]
    fn coreml_dual_runner_p2_concurrent_matches_serial_with_zero_kv_drift() -> Result<()> {
        struct NoopProjector;
        impl OutputHeadProjector for NoopProjector {
            fn project_argmax(&self, _h: &[f32], rows: usize, _w: usize) -> Result<Vec<i32>> {
                Ok(vec![0; rows])
            }
        }

        let fixture = build_synthetic_dflash_fixture()?;
        let pool_cfg = AnePoolConfig::for_capacity(AneRunnerPoolCapacity::ULTRA_DUAL);
        #[cfg(feature = "ane-scheduler")]
        let mut draft = AneDraft::from_compiled_with_scheduler_and_pool(
            &fixture.model_out,
            None,
            4,
            fixture.vocab,
            Some(3),
            Some(&fixture.draft_gguf),
            &fixture.target_gguf,
            pool_cfg,
            skippy_ane_scheduler::ane_scheduler::AneScheduler::new(
                skippy_ane_scheduler::ane_scheduler::AneSchedulerConfig::default(),
            ),
        )?;
        #[cfg(not(feature = "ane-scheduler"))]
        let mut draft = AneDraft::from_compiled_with_pool_config(
            &fixture.model_out,
            None,
            4,
            fixture.vocab,
            Some(3),
            Some(&fixture.draft_gguf),
            &fixture.target_gguf,
            pool_cfg,
        )?;
        draft.set_output_projector(Arc::new(NoopProjector));
        #[cfg(feature = "ane-scheduler")]
        assert_eq!(
            draft.queue_eta_snapshot().unwrap().effective_model_slots,
            std::num::NonZeroUsize::new(2)
        );
        let draft = Arc::new(draft);

        let feat_w = fixture.width * 2;
        let make_feats = |seed: usize, count: usize| -> Vec<f32> {
            (0..count * feat_w)
                .map(|i| (((i * 5 + seed * 13) % 29) as f32 - 14.0) * 0.03)
                .collect()
        };
        let extract_hidden = |out: &AneBodyOutcome| -> Vec<f32> {
            match &out.output {
                PendingAneOutput::HiddenStates { data, .. } => data.clone(),
                PendingAneOutput::Tokens(_) => panic!("expected hidden states"),
            }
        };

        const STEPS: usize = 10;
        const WARMUP: usize = 2;
        let step_feats_a: Vec<Vec<f32>> = (0..STEPS).map(|s| make_feats(s * 2 + 1, 2)).collect();
        let step_feats_b: Vec<Vec<f32>> = (0..STEPS).map(|s| make_feats(s * 2 + 101, 2)).collect();

        // Serial execution on lanes 0 and 1 (sharing 1 MLModel + 2 MLStates).
        let mut serial_a = Vec::with_capacity(STEPS);
        let mut serial_b = Vec::with_capacity(STEPS);
        let mut serial_wall = Duration::ZERO;
        for step in 0..STEPS {
            let p0 = (step * 2) as i32;
            let pos = [p0, p0 + 1];
            let anchor_pos = (step * 2 + 2) as u64;
            let t0 = Instant::now();
            let out_a = draft
                .ingest_and_propose_body(
                    0,
                    draft.lane_generation(0)?,
                    None,
                    Some((anchor_pos, &pos, &step_feats_a[step])),
                    None,
                    (step as i32) + 4,
                    anchor_pos,
                    3,
                    None,
                )?
                .unwrap();
            let out_b = draft
                .ingest_and_propose_body(
                    1,
                    draft.lane_generation(1)?,
                    None,
                    Some((anchor_pos, &pos, &step_feats_b[step])),
                    None,
                    (step as i32) + 12,
                    anchor_pos,
                    3,
                    None,
                )?
                .unwrap();
            if step >= WARMUP {
                serial_wall += t0.elapsed();
            }
            serial_a.push(extract_hidden(&out_a));
            serial_b.push(extract_hidden(&out_b));
        }

        // Concurrent P=2 execution on lanes 2 and 3 (1 shared MLModel + 2 independent MLStates).
        let barrier = Arc::new(std::sync::Barrier::new(2));
        let concurrent_wall = Arc::new(Mutex::new(Duration::ZERO));
        let run_lane = |lane_id: i32,
                        anchor_base: i32,
                        feats: Vec<Vec<f32>>,
                        measure_lane: bool|
         -> std::thread::JoinHandle<Result<Vec<Vec<f32>>>> {
            let draft = Arc::clone(&draft);
            let barrier = Arc::clone(&barrier);
            let concurrent_wall = Arc::clone(&concurrent_wall);
            std::thread::spawn(move || {
                let mut outs = Vec::with_capacity(STEPS);
                for (step, feat) in feats.iter().enumerate() {
                    let p0 = (step * 2) as i32;
                    let pos = [p0, p0 + 1];
                    let anchor_pos = (step * 2 + 2) as u64;
                    barrier.wait();
                    let t0 = Instant::now();
                    let out = draft
                        .ingest_and_propose_body(
                            lane_id,
                            draft.lane_generation(lane_id)?,
                            None,
                            Some((anchor_pos, &pos, feat)),
                            None,
                            (step as i32) + anchor_base,
                            anchor_pos,
                            3,
                            None,
                        )?
                        .unwrap();
                    barrier.wait();
                    if measure_lane && step >= WARMUP {
                        *concurrent_wall.lock().unwrap() += t0.elapsed();
                    }
                    outs.push(extract_hidden(&out));
                }
                Ok(outs)
            })
        };

        let h_a = run_lane(2, 4, step_feats_a, true);
        let h_b = run_lane(3, 12, step_feats_b, false);
        let conc_a = h_a.join().unwrap()?;
        let conc_b = h_b.join().unwrap()?;
        let conc_wall = *concurrent_wall.lock().unwrap();

        let max_diff = |lhs: &[f32], rhs: &[f32]| -> f32 {
            lhs.iter()
                .zip(rhs)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max)
        };
        for step in 0..STEPS {
            let diff_a = max_diff(&serial_a[step], &conc_a[step]);
            let diff_b = max_diff(&serial_b[step], &conc_b[step]);
            assert!(diff_a < 1e-4, "step {step} lane A drift={diff_a}");
            assert!(diff_b < 1e-4, "step {step} lane B drift={diff_b}");
        }

        let measured = STEPS - WARMUP;
        eprintln!(
            "live ANE P=2 ({measured} measured steps x 2 lanes): serial={:.2}ms ({:.2}ms/pair) concurrent={:.2}ms ({:.2}ms/pair) ratio={:.2}x",
            serial_wall.as_secs_f64() * 1e3,
            serial_wall.as_secs_f64() * 1e3 / measured as f64,
            conc_wall.as_secs_f64() * 1e3,
            conc_wall.as_secs_f64() * 1e3 / measured as f64,
            serial_wall.as_secs_f64() / conc_wall.as_secs_f64().max(1e-9),
        );
        Ok(())
    }

    #[test]
    fn prepare_context_inputs_deduplicates_colliding_ring_slots() -> Result<()> {
        let context = 4usize;
        let block_rows = 3usize;
        let rows = [
            FeatureRow {
                position: 1,
                values: vec![f16::from_f32(1.0), f16::from_f32(2.0)],
            },
            FeatureRow {
                position: 2,
                values: vec![f16::from_f32(3.0), f16::from_f32(4.0)],
            },
            // Collides with row 0 on `5 % 4 == 1`.
            FeatureRow {
                position: 5,
                values: vec![f16::from_f32(5.0), f16::from_f32(6.0)],
            },
        ];
        let mut slots = vec![None; context];
        let mut features = vec![f16::ZERO; 2 * block_rows];
        let mut write = vec![f16::ZERO; block_rows * context];
        let mut ctx_positions = vec![0i32; block_rows];
        let mut ctx_cos = vec![f16::ZERO; block_rows * 2];
        let mut ctx_sin = vec![f16::ZERO; block_rows * 2];
        let mut written_slots = Vec::new();
        prepare_context_inputs(
            rows.iter(),
            context,
            block_rows,
            FeaturesLayout::FlatChannels,
            1,
            2,
            2,
            10_000.0,
            &mut slots,
            &mut features,
            &mut write,
            &mut ctx_positions,
            &mut ctx_cos,
            &mut ctx_sin,
            &mut written_slots,
        )?;
        // Row 0's write to slot 1 must be cleared so column sum across rows is <= 1.
        assert_eq!(write[1], f16::ZERO);
        assert_eq!(write[context + 2], f16::ONE);
        assert_eq!(write[2 * context + 1], f16::ONE);
        assert_eq!(written_slots, vec![1, 2]);
        assert_eq!(slots[1], Some(5));
        assert_eq!(slots[2], Some(2));
        for slot in 0..context {
            let sum: f32 = (0..block_rows)
                .map(|r| write[r * context + slot].to_f32())
                .sum();
            assert!(sum <= 1.0, "slot {slot} write sum {sum} exceeds 1.0");
        }

        // TapPackedWidth packs `[1, H, 1, T * R]` with `col = t * R + r`.
        let packed_rows = [
            FeatureRow {
                position: 0,
                values: [1.0f32, 2.0, 10.0, 20.0]
                    .into_iter()
                    .map(f16::from_f32)
                    .collect(),
            },
            FeatureRow {
                position: 1,
                values: [3.0f32, 4.0, 30.0, 40.0]
                    .into_iter()
                    .map(f16::from_f32)
                    .collect(),
            },
        ];
        let mut packed_slots = vec![None; context];
        let mut packed_features = vec![f16::ZERO; 2 * 2 * block_rows];
        let mut packed_write = vec![f16::ZERO; block_rows * context];
        let mut packed_written = Vec::new();
        prepare_context_inputs(
            packed_rows.iter(),
            context,
            block_rows,
            FeaturesLayout::TapPackedWidth,
            2,
            2,
            2,
            10_000.0,
            &mut packed_slots,
            &mut packed_features,
            &mut packed_write,
            &mut ctx_positions,
            &mut ctx_cos,
            &mut ctx_sin,
            &mut packed_written,
        )?;
        assert_eq!(packed_written, vec![0, 1]);
        // h=0: t=0 rows [1, 3, 0], t=1 rows [10, 30, 0]
        // h=1: t=0 rows [2, 4, 0], t=1 rows [20, 40, 0]
        let decoded: Vec<f32> = packed_features.iter().map(|v| v.to_f32()).collect();
        assert_eq!(
            decoded,
            vec![
                1.0, 3.0, 0.0, 10.0, 30.0, 0.0, 2.0, 4.0, 0.0, 20.0, 40.0, 0.0
            ]
        );
        Ok(())
    }

    #[test]
    fn pending_feature_queue_caps_recycled_slabs() {
        let mut queue = PendingFeatureQueue::new();
        let row = vec![1.0f32; 8];
        for pos in 0..256i32 {
            queue.push_f32_row(pos, &row, 512);
        }
        assert_eq!(queue.len(), 256);
        queue.consume_front(200);
        assert_eq!(queue.len(), 56);
        assert_eq!(queue.recycled.len(), MAX_RECYCLED_FEATURE_ROWS);
        queue.clear();
        assert!(queue.is_empty());
        assert_eq!(queue.recycled.len(), MAX_RECYCLED_FEATURE_ROWS);
    }
}
