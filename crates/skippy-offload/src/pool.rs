//! Lock-free device resource pool whose checkouts are bound to [`OffloadGrant`] moves
//! and registered on [`crate::OffloadScheduler`].

use std::num::{NonZeroU64, NonZeroUsize};
use std::ops::{Deref, DerefMut};
use std::ptr::NonNull;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicPtr, AtomicU8, AtomicU64, AtomicUsize, Ordering};

use crate::device::OffloadDevice;
use crate::plan::{OffloadModelKey, ResidencyTier};
use crate::scheduler::{
    OffloadAssignment, OffloadGrant, OffloadRequest, OffloadScheduleError, SchedulerInner,
};

fn encode_residency(tier: ResidencyTier) -> u8 {
    match tier {
        ResidencyTier::DeviceLocal => 0,
        ResidencyTier::UnifiedMemorySpill => 1,
        ResidencyTier::HostStaged => 2,
    }
}

fn decode_residency(raw: u8) -> ResidencyTier {
    match raw {
        1 => ResidencyTier::UnifiedMemorySpill,
        2 => ResidencyTier::HostStaged,
        _ => ResidencyTier::DeviceLocal,
    }
}

/// Error returned when creating or checking out from an [`OffloadPool`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
pub enum OffloadPoolError {
    #[error("offload pool requires at least one resource")]
    EmptyPool,
    #[error("all offload pool resources are currently checked out")]
    Exhausted,
    #[error("offload grant belongs to a different scheduler")]
    WrongScheduler,
    #[error("offload dispatch model does not match pool model")]
    WrongModel,
    #[error("offload scheduler state lock poisoned")]
    LockPoisoned,
}

/// Outcome of scheduling and optionally running work through [`OffloadPool::schedule_and_run`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OffloadPoolOutcome<T> {
    Executed(T),
    Fallback,
}

/// Error returned when [`OffloadPool::schedule_and_run`] fails to schedule or execute.
#[derive(Clone, Copy, Debug, PartialEq, Eq, thiserror::Error)]
pub enum OffloadPoolRunError {
    #[error(transparent)]
    Schedule(#[from] OffloadScheduleError),
    #[error(transparent)]
    Pool(#[from] OffloadPoolError),
}

/// Deterministic preferred-slot hint for [`OffloadPool::run_with_affinity`].
///
/// Maps callers working on the same lane or sorted lane cohort to the same
/// preferred pool slot when free, falling back to any free slot under
/// contention.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct RunnerAffinity(u64);

const fn splitmix64(mut x: u64) -> u64 {
    x ^= x >> 30;
    x = x.wrapping_mul(0xbf58_476d_1ce4_e5b9);
    x ^= x >> 27;
    x = x.wrapping_mul(0x94d0_49bb_1331_11eb);
    x ^ (x >> 31)
}

impl RunnerAffinity {
    pub const fn new(hash: u64) -> Self {
        Self(hash)
    }

    pub const fn get(self) -> u64 {
        self.0
    }

    /// Deterministically mixes one or more lane indices into an affinity key.
    /// Single-lane inputs preserve their index directly so consecutive lanes
    /// spread evenly across small pools; multi-lane inputs mix via SplitMix64.
    pub const fn from_lanes(lanes: &[usize]) -> Self {
        if lanes.len() == 1 {
            return Self(lanes[0] as u64);
        }
        let mut acc = 0x9e37_79b9_7f4a_7c15u64 ^ (lanes.len() as u64);
        let mut i = 0;
        while i < lanes.len() {
            acc = splitmix64(acc ^ (lanes[i] as u64));
            i += 1;
        }
        Self(acc)
    }
}

fn thread_probe_seed() -> usize {
    static NEXT_THREAD_SEED: AtomicUsize = AtomicUsize::new(0);
    thread_local! {
        static SEED: usize = NEXT_THREAD_SEED.fetch_add(1, Ordering::Relaxed);
    }
    SEED.with(|&seed| seed)
}

/// Fixed-capacity lock-free pool of `R` resources bound to a specific model key on
/// an [`crate::OffloadScheduler`] and scoped to [`OffloadGrant<D>`] moves.
pub struct OffloadPool<D: OffloadDevice, R: Send> {
    inner: Arc<SchedulerInner<D>>,
    pool_id: NonZeroU64,
    model_key: OffloadModelKey,
    residency: AtomicU8,
    /// Bit `i % 64 == 1` in `free_masks[i / 64]` indicates slot `i` is free.
    free_masks: Box<[AtomicU64]>,
    /// Monotonic counter bumped on every slot return so multi-word scans retry
    /// if a concurrent return landed in an already-scanned word.
    return_epoch: AtomicU64,
    slots: Box<[AtomicPtr<R>]>,
}

// SAFETY: Each non-null slot uniquely owns a heap-allocated `R: Send` and grants
// mutable access to at most one caller at a time; `inner` is `Arc<SchedulerInner<D>>`
// which is `Send + Sync` for all `D: OffloadDevice`.
unsafe impl<D: OffloadDevice, R: Send> Send for OffloadPool<D, R> {}

// SAFETY: Concurrent callers claim disjoint slots via `free_masks` CAS and
// restore them via `store(..., Release)` before setting the free bit with
// `Release`, transferring `&mut R` safely across threads.
unsafe impl<D: OffloadDevice, R: Send> Sync for OffloadPool<D, R> {}

struct PoolCheckout<'a, R> {
    slot: &'a AtomicPtr<R>,
    ptr: NonNull<R>,
    free_mask: &'a AtomicU64,
    return_epoch: &'a AtomicU64,
    bit: u64,
}

impl<R> Deref for PoolCheckout<'_, R> {
    type Target = R;

    fn deref(&self) -> &Self::Target {
        // SAFETY: `ptr` was exclusively claimed from `slot`,
        // giving this guard exclusive access until `Drop` restores it.
        unsafe { self.ptr.as_ref() }
    }
}

impl<R> DerefMut for PoolCheckout<'_, R> {
    fn deref_mut(&mut self) -> &mut Self::Target {
        // SAFETY: `ptr` was exclusively claimed from `slot`, and `&mut self`
        // guarantees unique mutable access until `Drop` restores it.
        unsafe { self.ptr.as_mut() }
    }
}

impl<R> Drop for PoolCheckout<'_, R> {
    fn drop(&mut self) {
        self.slot.store(self.ptr.as_ptr(), Ordering::Release);
        self.free_mask.fetch_or(self.bit, Ordering::Release);
        self.return_epoch.fetch_add(1, Ordering::Release);
    }
}

impl<D: OffloadDevice, R: Send> OffloadPool<D, R> {
    /// Registers a non-empty pool with `inner` under `model_key`, capping per-model
    /// concurrency to `resources.len()` and advertising `residency`.
    pub(crate) fn register(
        inner: Arc<SchedulerInner<D>>,
        model_key: OffloadModelKey,
        residency: ResidencyTier,
        resources: Vec<R>,
    ) -> Result<Self, OffloadPoolError> {
        let Some(capacity) = NonZeroUsize::new(resources.len()) else {
            return Err(OffloadPoolError::EmptyPool);
        };
        let pool_id = inner
            .register_pool(model_key, capacity, residency)
            .map_err(|err| match err {
                OffloadScheduleError::LockPoisoned => OffloadPoolError::LockPoisoned,
                OffloadScheduleError::Cancelled
                | OffloadScheduleError::PlanFailed(_)
                | OffloadScheduleError::InvalidView(_) => OffloadPoolError::LockPoisoned,
            })?;
        let slots = resources
            .into_iter()
            .map(|r| AtomicPtr::new(Box::into_raw(Box::new(r))))
            .collect::<Vec<_>>()
            .into_boxed_slice();
        let word_count = slots.len().div_ceil(64);
        let free_masks = (0..word_count)
            .map(|word_idx| {
                let remaining = slots.len().saturating_sub(word_idx * 64);
                let mask = if remaining >= 64 {
                    u64::MAX
                } else {
                    (1u64 << remaining) - 1
                };
                AtomicU64::new(mask)
            })
            .collect::<Vec<_>>()
            .into_boxed_slice();
        Ok(Self {
            inner,
            pool_id,
            model_key,
            residency: AtomicU8::new(encode_residency(residency)),
            free_masks,
            return_epoch: AtomicU64::new(0),
            slots,
        })
    }

    /// Number of pooled resource slots.
    pub fn capacity(&self) -> usize {
        self.slots.len()
    }

    /// Model key whose concurrency is bounded by this pool.
    pub const fn model_key(&self) -> OffloadModelKey {
        self.model_key
    }

    /// Current backing memory residency tier advertised to the scheduler.
    pub fn residency(&self) -> ResidencyTier {
        decode_residency(self.residency.load(Ordering::Acquire))
    }

    /// Updates this pool's backing residency tier on the scheduler and wakes waiters
    /// if a relaxation allows blocked work to proceed.
    pub fn set_residency(&self, residency: ResidencyTier) -> Result<(), OffloadPoolError> {
        self.inner
            .update_pool_residency(self.model_key, self.pool_id, residency)
            .map_err(|err| match err {
                OffloadScheduleError::LockPoisoned => OffloadPoolError::LockPoisoned,
                OffloadScheduleError::Cancelled
                | OffloadScheduleError::PlanFailed(_)
                | OffloadScheduleError::InvalidView(_) => OffloadPoolError::LockPoisoned,
            })?;
        self.residency
            .store(encode_residency(residency), Ordering::Release);
        Ok(())
    }

    /// Validates that `grant` belongs to this pool's scheduler and model, checks out a
    /// resource without locking, runs `f` with `grant`, then returns the resource before
    /// releasing the scheduler grant.
    ///
    /// ```compile_fail,E0382
    /// use skippy_offload::{
    ///     OffloadAssignment, OffloadCostTerms, OffloadDevice, OffloadModelKey,
    ///     OffloadRequest, OffloadScheduler, OffloadSchedulerConfig, OffloadSlots, OffloadWorkload,
    /// };
    ///
    /// #[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
    /// enum TestWorkload {
    ///     Graph,
    /// }
    /// impl OffloadWorkload for TestWorkload {
    ///     fn as_str(self) -> &'static str {
    ///         "graph"
    ///     }
    /// }
    /// struct TestDevice;
    /// impl OffloadDevice for TestDevice {
    ///     type Workload = TestWorkload;
    ///     const NAME: &'static str = "test";
    ///     const DEFAULT_COST_TERMS: OffloadCostTerms = OffloadCostTerms::GENERIC_DEFAULT;
    ///     const DEFAULT_SLOTS: OffloadSlots = OffloadSlots::DEFAULT;
    /// }
    ///
    /// let scheduler = OffloadScheduler::<TestDevice>::new(OffloadSchedulerConfig::default());
    /// let pool = scheduler.pool(OffloadModelKey::from_name("m"), vec![1usize]).unwrap();
    /// let req = OffloadRequest::new(OffloadModelKey::from_name("m"), TestWorkload::Graph);
    /// if let Ok(OffloadAssignment::Device(grant)) = scheduler.schedule_blocking(req, None) {
    ///     let _ = pool.run_with(grant, |slot, _| *slot += 1);
    ///     let _ = grant.elapsed();
    /// }
    /// ```
    pub fn run_with<T>(
        &self,
        grant: OffloadGrant<D>,
        f: impl FnOnce(&mut R, &OffloadGrant<D>) -> T,
    ) -> Result<T, OffloadPoolError> {
        self.run_with_affinity(grant, None, f)
    }

    /// Like [`Self::run_with`], but probes starting from `affinity % capacity`
    /// before falling back to a circular scan when that slot is busy.
    pub fn run_with_affinity<T>(
        &self,
        mut grant: OffloadGrant<D>,
        affinity: Option<RunnerAffinity>,
        f: impl FnOnce(&mut R, &OffloadGrant<D>) -> T,
    ) -> Result<T, OffloadPoolError> {
        if !Arc::ptr_eq(&self.inner, grant.scheduler_inner()) {
            grant.defer_observation();
            return Err(OffloadPoolError::WrongScheduler);
        }
        if grant.shape().model != Some(self.model_key) {
            grant.defer_observation();
            return Err(OffloadPoolError::WrongModel);
        }
        let Some(checkout) = self.checkout_slot(affinity) else {
            grant.defer_observation();
            return Err(OffloadPoolError::Exhausted);
        };
        // Move `checkout` into `grant.run` so the resource returns on return or
        // unwind before `grant` drops and wakes waiting scheduler callers.
        Ok(grant.run(|g| {
            let mut checkout = checkout;
            f(&mut *checkout, g)
        }))
    }

    fn checkout_slot(&self, affinity: Option<RunnerAffinity>) -> Option<PoolCheckout<'_, R>> {
        let word_count = self.free_masks.len();
        let (start_word, bit_offset) = match affinity {
            Some(affinity) => {
                let target = (affinity.get() % self.slots.len() as u64) as usize;
                (target / 64, (target % 64) as u32)
            }
            None => {
                let seed = thread_probe_seed();
                (seed % word_count, ((seed.wrapping_mul(17)) & 63) as u32)
            }
        };

        loop {
            let epoch_before = self.return_epoch.load(Ordering::Acquire);
            let mut contended = false;

            for step in 0..word_count {
                let word_idx = (start_word + step) % word_count;
                let word = &self.free_masks[word_idx];
                let step_bit_offset = if affinity.is_some() && step > 0 {
                    0
                } else {
                    bit_offset
                };
                let mut mask = word.load(Ordering::Relaxed);
                while mask != 0 {
                    let rotated = mask.rotate_right(step_bit_offset);
                    let rel_bit = rotated.trailing_zeros();
                    let bit_idx = ((rel_bit + step_bit_offset) & 63) as usize;
                    let bit = 1u64 << bit_idx;
                    match word.compare_exchange_weak(
                        mask,
                        mask & !bit,
                        Ordering::AcqRel,
                        Ordering::Relaxed,
                    ) {
                        Ok(_) => {
                            let slot_idx = word_idx * 64 + bit_idx;
                            let slot = &self.slots[slot_idx];
                            let ptr = slot.swap(std::ptr::null_mut(), Ordering::Acquire);
                            if let Some(ptr) = NonNull::new(ptr) {
                                return Some(PoolCheckout {
                                    slot,
                                    ptr,
                                    free_mask: word,
                                    return_epoch: &self.return_epoch,
                                    bit,
                                });
                            }
                            word.fetch_or(bit, Ordering::Release);
                            self.return_epoch.fetch_add(1, Ordering::Release);
                            contended = true;
                            std::hint::spin_loop();
                            mask = word.load(Ordering::Relaxed);
                        }
                        Err(observed) => {
                            contended = true;
                            std::hint::spin_loop();
                            mask = observed;
                        }
                    }
                }
            }

            std::sync::atomic::fence(Ordering::Acquire);
            let epoch_after = self.return_epoch.load(Ordering::Relaxed);
            if !contended && epoch_after == epoch_before {
                return None;
            }
            std::hint::spin_loop();
        }
    }

    /// Blocks until the scheduler admits `request` (or sheds to fallback) and runs `f`
    /// with an exclusively checked-out pool resource while holding the grant.
    pub fn schedule_and_run<T>(
        &self,
        request: OffloadRequest<D>,
        cancel: Option<&AtomicBool>,
        f: impl FnOnce(&mut R, &OffloadGrant<D>) -> T,
    ) -> Result<OffloadPoolOutcome<T>, OffloadPoolRunError> {
        if request.model != self.model_key {
            return Err(OffloadPoolRunError::Pool(OffloadPoolError::WrongModel));
        }
        match self.inner.schedule_blocking(request, cancel)? {
            OffloadAssignment::Device(grant) => self
                .run_with(grant, f)
                .map(OffloadPoolOutcome::Executed)
                .map_err(Into::into),
            OffloadAssignment::Fallback => Ok(OffloadPoolOutcome::Fallback),
        }
    }
}

impl<D: OffloadDevice, R: Send> Drop for OffloadPool<D, R> {
    fn drop(&mut self) {
        self.inner.unregister_pool(self.model_key, self.pool_id);
        for slot in &mut self.slots {
            let ptr = *slot.get_mut();
            if !ptr.is_null() {
                // SAFETY: Every non-null slot owns a pointer created with
                // `Box::into_raw(Box::new(r))` in `Self::register`, and `&mut self`
                // ensures no active `PoolCheckout` borrows `self.slots`.
                unsafe { drop(Box::from_raw(ptr)) };
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::num::NonZeroUsize;
    use std::panic::{AssertUnwindSafe, catch_unwind};
    use std::sync::atomic::AtomicUsize;
    use std::thread;

    use crate::device::OffloadWorkload;
    use crate::plan::{
        FallbackPolicy, FallbackWait, LatencyBoundedParams, LatencyBoundedPolicy, ModelConcurrency,
        OffloadCostTerms, OffloadLimits, OffloadModelKey, OffloadSlots,
    };
    use crate::scheduler::{
        OffloadAssignment, OffloadRequest, OffloadScheduler, OffloadSchedulerConfig,
    };

    #[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
    enum TestWorkload {
        Graph,
    }

    impl OffloadWorkload for TestWorkload {
        fn as_str(self) -> &'static str {
            "graph"
        }
    }

    struct TestDevice;

    impl OffloadDevice for TestDevice {
        type Workload = TestWorkload;
        const NAME: &'static str = "test";
        const DEFAULT_COST_TERMS: OffloadCostTerms = OffloadCostTerms::GENERIC_DEFAULT;
        const DEFAULT_SLOTS: OffloadSlots = OffloadSlots::DEFAULT;
    }

    fn test_scheduler(slots: usize) -> Arc<OffloadScheduler<TestDevice>> {
        OffloadScheduler::new(OffloadSchedulerConfig {
            limits: OffloadLimits {
                max_in_flight: OffloadSlots::new(NonZeroUsize::new(slots).unwrap()),
                max_batch_pick: NonZeroUsize::new(slots).unwrap(),
                max_per_model: NonZeroUsize::new(slots).unwrap(),
            },
            ..OffloadSchedulerConfig::default()
        })
    }

    fn next_grant(
        scheduler: &OffloadScheduler<TestDevice>,
        model: &str,
        model_concurrency: ModelConcurrency,
    ) -> OffloadGrant<TestDevice> {
        let req = OffloadRequest::new(OffloadModelKey::from_name(model), TestWorkload::Graph)
            .with_model_concurrency(model_concurrency);
        match scheduler.try_schedule_sync(req).unwrap() {
            Some(OffloadAssignment::Device(grant)) => grant,
            other => panic!(
                "expected device grant, got {}",
                if other.is_some() { "fallback" } else { "none" }
            ),
        }
    }

    #[test]
    fn empty_pool_returns_empty_pool_error() {
        let scheduler = test_scheduler(1);
        let err = scheduler
            .pool::<usize>(OffloadModelKey::from_name("m1"), Vec::new())
            .err();
        assert_eq!(err, Some(OffloadPoolError::EmptyPool));
    }

    #[test]
    fn run_with_lends_resource_and_restores_on_return_and_panic() {
        let scheduler = test_scheduler(1);
        let model = OffloadModelKey::from_name("m1");
        let pool = scheduler.pool(model, vec![10usize]).unwrap();
        assert_eq!(pool.capacity(), 1);
        assert_eq!(pool.model_key(), model);

        let grant = next_grant(&scheduler, "m1", ModelConcurrency::Exclusive);
        let out = pool
            .run_with(grant, |slot, g| {
                assert_eq!(scheduler.snapshot().active, 1);
                assert_eq!(g.shape().model, Some(model));
                *slot += 5;
                *slot
            })
            .unwrap();
        assert_eq!(out, 15);
        assert_eq!(scheduler.snapshot().active, 0);

        let grant_panic = next_grant(&scheduler, "m1", ModelConcurrency::Exclusive);
        let panicked = catch_unwind(AssertUnwindSafe(|| {
            let _ = pool.run_with(grant_panic, |slot, _| {
                assert_eq!(scheduler.snapshot().active, 1);
                *slot += 3;
                panic!("boom");
            });
        }));
        assert!(panicked.is_err());
        assert_eq!(scheduler.snapshot().active, 0);

        let grant_after = next_grant(&scheduler, "m1", ModelConcurrency::Exclusive);
        let restored = pool.run_with(grant_after, |slot, _| *slot).unwrap();
        assert_eq!(restored, 18);
        assert_eq!(scheduler.snapshot().active, 0);
    }

    #[test]
    fn run_with_rejects_wrong_scheduler_and_wrong_model_and_drops_grant() {
        let sched_a = test_scheduler(2);
        let sched_b = test_scheduler(2);
        let model_m1 = OffloadModelKey::from_name("m1");
        let pool = sched_a.pool(model_m1, vec![42usize]).unwrap();

        let wrong_sched_grant = next_grant(&sched_b, "m1", ModelConcurrency::Shared);
        assert_eq!(sched_b.snapshot().active, 1);
        assert_eq!(
            pool.run_with(wrong_sched_grant, |_, _| ()).err(),
            Some(OffloadPoolError::WrongScheduler)
        );
        assert_eq!(sched_b.snapshot().active, 0);

        let wrong_model_grant = next_grant(&sched_a, "m2", ModelConcurrency::Shared);
        assert_eq!(sched_a.snapshot().active, 1);
        assert_eq!(
            pool.run_with(wrong_model_grant, |_, _| ()).err(),
            Some(OffloadPoolError::WrongModel)
        );
        assert_eq!(sched_a.snapshot().active, 0);
    }

    #[test]
    fn pool_capacity_caps_scheduler_admission_and_unregisters_on_drop() {
        let scheduler = test_scheduler(4);
        let model = OffloadModelKey::from_name("m");
        let pool = scheduler.pool(model, vec![1usize, 2]).unwrap();

        let grant1 = next_grant(&scheduler, "m", ModelConcurrency::Shared);
        let grant2 = next_grant(&scheduler, "m", ModelConcurrency::Shared);
        let req3 = OffloadRequest::new(model, TestWorkload::Graph)
            .with_model_concurrency(ModelConcurrency::Shared);
        assert!(scheduler.try_schedule_sync(req3).unwrap().is_none());
        assert_eq!(scheduler.snapshot().active, 2);

        drop((grant1, grant2, pool));
        assert_eq!(scheduler.snapshot().active, 0);

        // After pool drops, the scheduler limit of 4 applies again.
        let mut grants = Vec::new();
        for _ in 0..4 {
            grants.push(next_grant(&scheduler, "m", ModelConcurrency::Shared));
        }
        assert_eq!(scheduler.snapshot().active, 4);
    }

    #[test]
    fn schedule_and_run_enforces_pool_capacity_across_threads() {
        let scheduler = test_scheduler(4);
        let model = OffloadModelKey::from_name("m");
        let pool = Arc::new(scheduler.pool(model, vec![0usize, 0]).unwrap());
        let active_checkouts = Arc::new(AtomicUsize::new(0));
        let peak_checkouts = Arc::new(AtomicUsize::new(0));

        let mut handles = Vec::new();
        for _ in 0..4 {
            let pool = Arc::clone(&pool);
            let active_checkouts = Arc::clone(&active_checkouts);
            let peak_checkouts = Arc::clone(&peak_checkouts);
            handles.push(thread::spawn(move || {
                let req = OffloadRequest::new(model, TestWorkload::Graph)
                    .with_model_concurrency(ModelConcurrency::Shared);
                pool.schedule_and_run(req, None, |slot, _| {
                    let cur = active_checkouts.fetch_add(1, Ordering::AcqRel) + 1;
                    peak_checkouts.fetch_max(cur, Ordering::AcqRel);
                    thread::sleep(std::time::Duration::from_millis(15));
                    *slot += 1;
                    active_checkouts.fetch_sub(1, Ordering::AcqRel);
                    *slot
                })
            }));
        }

        let mut executed = 0usize;
        for handle in handles {
            let outcome = handle.join().unwrap().unwrap();
            assert!(matches!(outcome, OffloadPoolOutcome::Executed(_)));
            executed += 1;
        }
        assert_eq!(executed, 4);
        assert!(peak_checkouts.load(Ordering::Acquire) <= 2);
        assert_eq!(scheduler.snapshot().active, 0);
    }

    #[test]
    fn schedule_and_run_rejects_wrong_model_and_handles_fallback() {
        let scheduler = OffloadScheduler::new(OffloadSchedulerConfig {
            limits: OffloadLimits {
                max_in_flight: OffloadSlots::new(NonZeroUsize::new(1).unwrap()),
                max_batch_pick: NonZeroUsize::new(1).unwrap(),
                max_per_model: NonZeroUsize::new(1).unwrap(),
            },
            policy: Box::new(LatencyBoundedPolicy::<TestDevice>::new(
                LatencyBoundedParams::default().with_fallback_wait(FallbackWait::IMMEDIATE),
            )),
            ..OffloadSchedulerConfig::default()
        });
        let model = OffloadModelKey::from_name("m1");
        let other = OffloadModelKey::from_name("m2");
        let pool = scheduler.pool(model, vec![10usize]).unwrap();

        let wrong = OffloadRequest::new(other, TestWorkload::Graph);
        assert_eq!(
            pool.schedule_and_run(wrong, None, |_, _| ()).err(),
            Some(OffloadPoolRunError::Pool(OffloadPoolError::WrongModel))
        );

        let active_grant = next_grant(&scheduler, "m2", ModelConcurrency::Exclusive);
        let fallback_req = OffloadRequest::new(model, TestWorkload::Graph)
            .with_fallback_policy(FallbackPolicy::CpuFallback);
        let outcome = pool
            .schedule_and_run(fallback_req, None, |_, _| 99usize)
            .unwrap();
        assert_eq!(outcome, OffloadPoolOutcome::Fallback);
        drop(active_grant);
        assert_eq!(scheduler.snapshot().active, 0);
    }

    #[test]
    fn residency_tier_mismatch_sheds_to_fallback_and_promotes_on_update() {
        let scheduler = OffloadScheduler::new(OffloadSchedulerConfig {
            limits: OffloadLimits {
                max_in_flight: OffloadSlots::new(NonZeroUsize::new(2).unwrap()),
                max_batch_pick: NonZeroUsize::new(2).unwrap(),
                max_per_model: NonZeroUsize::new(2).unwrap(),
            },
            policy: Box::new(LatencyBoundedPolicy::<TestDevice>::new(
                LatencyBoundedParams::default()
                    .with_max_residency(ResidencyTier::DeviceLocal)
                    .with_fallback_wait(FallbackWait::IMMEDIATE),
            )),
            ..OffloadSchedulerConfig::default()
        });
        let model = OffloadModelKey::from_name("spilled-dflash");
        let pool = Arc::new(
            scheduler
                .pool_with_residency(model, ResidencyTier::UnifiedMemorySpill, vec![7usize])
                .unwrap(),
        );
        assert_eq!(pool.residency(), ResidencyTier::UnifiedMemorySpill);

        let fallback_req = OffloadRequest::new(model, TestWorkload::Graph)
            .with_fallback_policy(FallbackPolicy::CpuFallback);
        let outcome = pool
            .schedule_and_run(fallback_req, None, |_, _| 1usize)
            .unwrap();
        assert_eq!(outcome, OffloadPoolOutcome::Fallback);

        // Non-fallback request blocks on TierMismatch until another thread promotes residency.
        let sched_wait = Arc::clone(&scheduler);
        let pool_wait = Arc::clone(&pool);
        let waiter = thread::spawn(move || {
            let req = OffloadRequest::new(model, TestWorkload::Graph);
            pool_wait.schedule_and_run(req, None, |slot, _| *slot + 1)
        });
        while sched_wait.snapshot().waiting == 0 {
            thread::sleep(std::time::Duration::from_millis(2));
        }

        pool.set_residency(ResidencyTier::DeviceLocal).unwrap();
        assert_eq!(pool.residency(), ResidencyTier::DeviceLocal);
        assert_eq!(
            waiter.join().unwrap().unwrap(),
            OffloadPoolOutcome::Executed(8)
        );
        assert_eq!(scheduler.snapshot().active, 0);
        assert_eq!(scheduler.snapshot().waiting, 0);
    }

    #[test]
    fn pool_bitmask_and_ttas_fallback_handle_concurrent_checkouts_and_exhaustion() {
        for slot_count in [8usize, 70usize] {
            let scheduler = test_scheduler(slot_count);
            let model = OffloadModelKey::from_name("pool-fast-path");
            let initial: Vec<usize> = (0..slot_count).collect();
            let pool = Arc::new(scheduler.pool(model, initial).unwrap());

            let mut handles = Vec::new();
            for _ in 0..8 {
                let pool = Arc::clone(&pool);
                handles.push(thread::spawn(move || {
                    for _ in 0..40 {
                        let req = OffloadRequest::new(model, TestWorkload::Graph)
                            .with_model_concurrency(ModelConcurrency::Shared);
                        let outcome = pool
                            .schedule_and_run(req, None, |slot, _| {
                                let prev = *slot;
                                *slot = prev + 1;
                                prev
                            })
                            .unwrap();
                        assert!(matches!(outcome, OffloadPoolOutcome::Executed(_)));
                    }
                }));
            }
            for handle in handles {
                handle.join().unwrap();
            }

            // Hold all slots via direct checkout, then verify `run_with` returns `Exhausted`.
            let mut held = Vec::with_capacity(slot_count);
            for _ in 0..slot_count {
                held.push(pool.checkout_slot(None).unwrap());
            }
            assert!(pool.checkout_slot(None).is_none());
            let grant = next_grant(&scheduler, "pool-fast-path", ModelConcurrency::Shared);
            assert_eq!(
                pool.run_with(grant, |_, _| ()).err(),
                Some(OffloadPoolError::Exhausted)
            );
            drop(held);
            let grant = next_grant(&scheduler, "pool-fast-path", ModelConcurrency::Shared);
            assert!(pool.run_with(grant, |slot, _| *slot).is_ok());
        }
    }

    #[test]
    fn pool_over_64_slots_heavy_contention_never_returns_spurious_exhausted() {
        const SLOTS: usize = 128;
        const THREADS: usize = 16;
        const ITERS_PER_THREAD: usize = 250;

        let scheduler = test_scheduler(SLOTS);
        let model = OffloadModelKey::from_name("pool-128");
        let pool = Arc::new(scheduler.pool(model, vec![0usize; SLOTS]).unwrap());
        let completed = Arc::new(AtomicUsize::new(0));

        let mut handles = Vec::with_capacity(THREADS);
        for _ in 0..THREADS {
            let pool = Arc::clone(&pool);
            let completed = Arc::clone(&completed);
            handles.push(thread::spawn(move || {
                for _ in 0..ITERS_PER_THREAD {
                    let req = OffloadRequest::new(model, TestWorkload::Graph)
                        .with_model_concurrency(ModelConcurrency::Shared);
                    let outcome = pool
                        .schedule_and_run(req, None, |slot, _| {
                            *slot += 1;
                        })
                        .expect("granted slot must never fail with spurious Exhausted");
                    assert!(matches!(outcome, OffloadPoolOutcome::Executed(())));
                    completed.fetch_add(1, Ordering::Relaxed);
                }
            }));
        }
        for handle in handles {
            handle.join().unwrap();
        }
        assert_eq!(
            completed.load(Ordering::Acquire),
            THREADS * ITERS_PER_THREAD
        );
        assert_eq!(scheduler.snapshot().active, 0);
    }

    #[test]
    fn run_with_early_errors_defer_grant_observation() {
        let scheduler = test_scheduler(2);
        let other_scheduler = test_scheduler(2);
        let pool = scheduler
            .pool(OffloadModelKey::from_name("m1"), vec![1usize])
            .unwrap();
        let terms_before = scheduler.snapshot().terms.unwrap();
        let other_terms_before = other_scheduler.snapshot().terms.unwrap();

        let wrong_sched_grant = next_grant(&other_scheduler, "m1", ModelConcurrency::Shared);
        assert_eq!(
            pool.run_with(wrong_sched_grant, |_, _| ()).err(),
            Some(OffloadPoolError::WrongScheduler)
        );
        assert_eq!(other_scheduler.snapshot().terms, Some(other_terms_before));
        assert!(
            other_scheduler
                .queue_eta_snapshot()
                .ewma_service_time
                .is_none()
        );

        let wrong_model_grant = next_grant(&scheduler, "m2", ModelConcurrency::Shared);
        assert_eq!(
            pool.run_with(wrong_model_grant, |_, _| ()).err(),
            Some(OffloadPoolError::WrongModel)
        );

        let held = pool.checkout_slot(None).unwrap();
        let exhausted_grant = next_grant(&scheduler, "m1", ModelConcurrency::Shared);
        assert_eq!(
            pool.run_with(exhausted_grant, |_, _| ()).err(),
            Some(OffloadPoolError::Exhausted)
        );
        drop(held);

        assert_eq!(scheduler.snapshot().terms, Some(terms_before));
        assert!(scheduler.queue_eta_snapshot().ewma_service_time.is_none());
    }

    #[test]
    fn run_with_affinity_sticks_when_free_falls_back_when_busy_and_runs_concurrently() {
        let scheduler = test_scheduler(2);
        let model = OffloadModelKey::from_name("dual-runner");
        let pool = Arc::new(scheduler.pool(model, vec![0usize, 1usize]).unwrap());
        let aff0 = RunnerAffinity::new(0);
        let aff1 = RunnerAffinity::new(1);

        // Sticky checkout: repeated calls always hit their preferred slot when free.
        for _ in 0..4 {
            let g0 = next_grant(&scheduler, "dual-runner", ModelConcurrency::Shared);
            assert_eq!(
                pool.run_with_affinity(g0, Some(aff0), |slot, _| *slot)
                    .unwrap(),
                0
            );
            let g1 = next_grant(&scheduler, "dual-runner", ModelConcurrency::Shared);
            assert_eq!(
                pool.run_with_affinity(g1, Some(aff1), |slot, _| *slot)
                    .unwrap(),
                1
            );
        }

        // Single-lane affinities map consecutive lanes to distinct slots; multi-lane is deterministic.
        assert_eq!(RunnerAffinity::from_lanes(&[0]).get() % 2, 0);
        assert_eq!(RunnerAffinity::from_lanes(&[1]).get() % 2, 1);
        assert_eq!(
            RunnerAffinity::from_lanes(&[0, 1]),
            RunnerAffinity::from_lanes(&[0, 1])
        );

        // Fallback when preferred slot is busy.
        let held_slot0 = pool.checkout_slot(Some(aff0)).unwrap();
        assert_eq!(*held_slot0, 0);
        let g_fallback = next_grant(&scheduler, "dual-runner", ModelConcurrency::Shared);
        assert_eq!(
            pool.run_with_affinity(g_fallback, Some(aff0), |slot, _| *slot)
                .unwrap(),
            1
        );
        drop(held_slot0);

        // Concurrent P=2 execution: both runners execute simultaneously with distinct affinities.
        let barrier = Arc::new(std::sync::Barrier::new(2));
        let mut handles = Vec::new();
        for aff in [aff0, aff1] {
            let pool = Arc::clone(&pool);
            let scheduler = Arc::clone(&scheduler);
            let barrier = Arc::clone(&barrier);
            handles.push(thread::spawn(move || {
                let grant = next_grant(&scheduler, "dual-runner", ModelConcurrency::Shared);
                pool.run_with_affinity(grant, Some(aff), |slot, _| {
                    barrier.wait();
                    *slot
                })
                .unwrap()
            }));
        }
        let observed: Vec<usize> = handles.into_iter().map(|h| h.join().unwrap()).collect();
        assert_eq!(observed, vec![0, 1]);
        assert_eq!(scheduler.snapshot().active, 0);
    }
}
