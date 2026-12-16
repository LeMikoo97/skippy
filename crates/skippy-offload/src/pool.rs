//! Lock-free device resource pool whose checkouts are bound to [`OffloadGrant`] moves.

use std::fmt;
use std::marker::PhantomData;
use std::ops::{Deref, DerefMut};
use std::ptr::NonNull;
use std::sync::atomic::{AtomicPtr, Ordering};

use crate::device::OffloadDevice;
use crate::scheduler::OffloadGrant;

/// Error returned when creating or checking out from an [`OffloadPool`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OffloadPoolError {
    EmptyPool,
    Exhausted,
}

impl fmt::Display for OffloadPoolError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::EmptyPool => f.write_str("offload pool requires at least one resource"),
            Self::Exhausted => f.write_str("all offload pool resources are currently checked out"),
        }
    }
}

impl std::error::Error for OffloadPoolError {}

/// Fixed-capacity lock-free pool of `R` resources scoped to [`OffloadGrant<D>`] moves.
pub struct OffloadPool<D: OffloadDevice, R: Send> {
    slots: Box<[AtomicPtr<R>]>,
    _device: PhantomData<fn() -> D>,
}

// SAFETY: Each non-null slot uniquely owns a heap-allocated `R: Send` and grants
// mutable access to at most one caller at a time; `D` is held via `PhantomData<fn() -> D>`.
unsafe impl<D: OffloadDevice, R: Send> Send for OffloadPool<D, R> {}

// SAFETY: Concurrent callers claim disjoint slots via `swap(null_mut(), AcqRel)`
// and restore them via `store(..., Release)`, transferring `&mut R` safely across threads.
unsafe impl<D: OffloadDevice, R: Send> Sync for OffloadPool<D, R> {}

struct PoolCheckout<'a, R> {
    slot: &'a AtomicPtr<R>,
    ptr: NonNull<R>,
}

impl<R> Deref for PoolCheckout<'_, R> {
    type Target = R;

    fn deref(&self) -> &Self::Target {
        // SAFETY: `ptr` was atomically taken from `slot` via `swap(null_mut())`,
        // giving this guard exclusive access until `Drop` restores it.
        unsafe { self.ptr.as_ref() }
    }
}

impl<R> DerefMut for PoolCheckout<'_, R> {
    fn deref_mut(&mut self) -> &mut Self::Target {
        // SAFETY: `ptr` was atomically taken from `slot`, and `&mut self`
        // guarantees unique mutable access until `Drop` restores it.
        unsafe { self.ptr.as_mut() }
    }
}

impl<R> Drop for PoolCheckout<'_, R> {
    fn drop(&mut self) {
        self.slot.store(self.ptr.as_ptr(), Ordering::Release);
    }
}

impl<D: OffloadDevice, R: Send> OffloadPool<D, R> {
    /// Creates a pool from a non-empty list of device resources.
    pub fn new(resources: Vec<R>) -> Result<Self, OffloadPoolError> {
        if resources.is_empty() {
            return Err(OffloadPoolError::EmptyPool);
        }
        let slots = resources
            .into_iter()
            .map(|r| AtomicPtr::new(Box::into_raw(Box::new(r))))
            .collect::<Vec<_>>()
            .into_boxed_slice();
        Ok(Self {
            slots,
            _device: PhantomData,
        })
    }

    /// Number of pooled resource slots.
    pub fn capacity(&self) -> usize {
        self.slots.len()
    }

    /// Checks out a resource without locking, runs `f` with `grant`, then returns
    /// the resource before releasing the scheduler grant.
    ///
    /// ```compile_fail,E0382
    /// use skippy_offload::{
    ///     OffloadAssignment, OffloadCostTerms, OffloadDevice, OffloadModelKey, OffloadPool,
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
    /// let pool = OffloadPool::<TestDevice, usize>::new(vec![1]).unwrap();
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
        let Some(checkout) = self.slots.iter().find_map(|slot| {
            NonNull::new(slot.swap(std::ptr::null_mut(), Ordering::AcqRel))
                .map(|ptr| PoolCheckout { slot, ptr })
        }) else {
            return Err(OffloadPoolError::Exhausted);
        };
        // Move `checkout` into `grant.run` so the resource returns on return or
        // unwind before `grant` drops and wakes waiting scheduler callers.
        Ok(grant.run(|g| {
            let mut checkout = checkout;
            f(&mut *checkout, g)
        }))
    }
}

impl<D: OffloadDevice, R: Send> Drop for OffloadPool<D, R> {
    fn drop(&mut self) {
        for slot in &mut self.slots {
            let ptr = *slot.get_mut();
            if !ptr.is_null() {
                // SAFETY: Every non-null slot owns a pointer created with
                // `Box::into_raw(Box::new(r))` in `Self::new`, and `&mut self`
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
    use std::sync::Arc;

    use crate::device::OffloadWorkload;
    use crate::plan::{OffloadCostTerms, OffloadLimits, OffloadModelKey, OffloadSlots};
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
    ) -> OffloadGrant<TestDevice> {
        let req = OffloadRequest::new(OffloadModelKey::from_name(model), TestWorkload::Graph);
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
        let err = OffloadPool::<TestDevice, usize>::new(Vec::new()).err();
        assert_eq!(err, Some(OffloadPoolError::EmptyPool));
    }

    #[test]
    fn run_with_lends_resource_and_restores_on_return_and_panic() {
        let scheduler = test_scheduler(1);
        let pool = OffloadPool::<TestDevice, usize>::new(vec![10]).unwrap();
        assert_eq!(pool.capacity(), 1);

        let grant = next_grant(&scheduler, "m1");
        let out = pool
            .run_with(grant, |slot, g| {
                assert_eq!(scheduler.snapshot().active, 1);
                assert_eq!(g.shape().model, Some(OffloadModelKey::from_name("m1")));
                *slot += 5;
                *slot
            })
            .unwrap();
        assert_eq!(out, 15);
        assert_eq!(scheduler.snapshot().active, 0);

        let grant_panic = next_grant(&scheduler, "m2");
        let panicked = catch_unwind(AssertUnwindSafe(|| {
            let _ = pool.run_with(grant_panic, |slot, _| {
                assert_eq!(scheduler.snapshot().active, 1);
                *slot += 3;
                panic!("boom");
            });
        }));
        assert!(panicked.is_err());
        assert_eq!(scheduler.snapshot().active, 0);

        let grant_after = next_grant(&scheduler, "m3");
        let restored = pool.run_with(grant_after, |slot, _| *slot).unwrap();
        assert_eq!(restored, 18);
        assert_eq!(scheduler.snapshot().active, 0);
    }

    #[test]
    fn exhausted_pool_returns_err_and_drops_grant() {
        let scheduler = test_scheduler(2);
        let pool = OffloadPool::<TestDevice, usize>::new(vec![42]).unwrap();
        let grant1 = next_grant(&scheduler, "m1");
        let grant2 = next_grant(&scheduler, "m2");
        assert_eq!(scheduler.snapshot().active, 2);

        let inner_err = pool
            .run_with(grant1, |slot, _| {
                assert_eq!(*slot, 42);
                let err = pool.run_with(grant2, |_, _| unreachable!());
                assert_eq!(scheduler.snapshot().active, 1);
                err
            })
            .unwrap();
        assert_eq!(inner_err, Err(OffloadPoolError::Exhausted));
        assert_eq!(scheduler.snapshot().active, 0);
    }
}
