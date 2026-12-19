//! Runtime ANE work-unit scheduler backed by [`skippy_offload::OffloadScheduler`].
//!
//! Specialises [`OffloadScheduler<AppleNeuralEngine>`] with ANE terminology
//! (`AneAssignment::{Ane, CpuFallback}`, `AneRequest`, `AneGrant`) without
//! duplicating planning, locking, wakeup, or cost-learning machinery.

use std::{
    sync::{Arc, Mutex, OnceLock, atomic::AtomicBool},
    time::Duration,
};

use skippy_offload::{
    OffloadAssignment, OffloadCostModel, OffloadDecision, OffloadGrant, OffloadHintGuard,
    OffloadPolicy, OffloadPool, OffloadPoolError, OffloadPoolOutcome, OffloadPoolRunError,
    OffloadRequest, OffloadScheduleError, OffloadScheduler, OffloadSchedulerConfig, OffloadView,
};
pub use skippy_offload::{OffloadQueueEta, RunnerAffinity};

pub use crate::ane_plan::{
    ActiveDispatch, AneCostModel, AneCostSource, AneCostTerms, AneCostUnits, AneHint, AneHintEta,
    AneHintId, AneHintTtl, AneHostMetrics, AneHostSample, AneLimits, AneModelKey, AneModelPoolInfo,
    AnePlanError, AnePolicy, AnePriority, AneResidencyTier, AneShape, AneShare, AneSlots,
    AneTarget, AneTransferBytes, AneUpcomingDispatch, AneViewError, AneWorkload, AppleNeuralEngine,
    BackgroundGap, BackgroundPacing, ContentionCap, FallbackPolicy, FallbackWait, FixedAneCost,
    LatencyBoundedAnePolicy, LatencyBoundedParams, MaxWait, ModelConcurrency, NoAneHostMetrics,
    OnlineAneCost, PlannedDispatch, PrimaryDeviceActivity, ProgramResidency, PublishedAneTerms,
    ReservationSlack, SharedAneCostTerms, WorkBalancedAnePolicy, assign_workers,
};
use crate::ane_plan::{AneView, OffloadSharedCost};

/// Error returned when waiting for an ANE dispatch grant cannot complete.
pub type AneScheduleError = OffloadScheduleError;

/// Configuration for an [`AneScheduler`] instance.
pub struct AneSchedulerConfig {
    pub limits: AneLimits,
    pub policy: Box<dyn AnePolicy>,
    pub cost: Box<dyn AneCostModel>,
    pub shared_terms: Option<SharedAneCostTerms>,
    pub host_metrics: Box<dyn AneHostMetrics>,
}

impl Default for AneSchedulerConfig {
    fn default() -> Self {
        Self {
            limits: AneLimits::default(),
            policy: Box::new(LatencyBoundedAnePolicy::default()),
            cost: Box::new(OnlineAneCost::default()),
            shared_terms: None,
            host_metrics: Box::new(NoAneHostMetrics),
        }
    }
}

/// Description of one ANE dispatch entering the scheduler.
#[derive(Clone, Copy, Debug)]
pub struct AneRequest {
    pub model: AneModelKey,
    pub workload: AneWorkload,
    pub priority: AnePriority,
    pub units: AneCostUnits,
    pub model_concurrency: ModelConcurrency,
    pub fallback_policy: FallbackPolicy,
    pub program_residency: ProgramResidency,
    pub residency: AneResidencyTier,
    pub transfer_bytes: AneTransferBytes,
}

impl AneRequest {
    /// Construct a request with normal priority, one cost unit, exclusive model
    /// access, warm residency, zero transfer bytes, device-local tier, and no CPU fallback.
    pub const fn new(model: AneModelKey, workload: AneWorkload) -> Self {
        Self {
            model,
            workload,
            priority: AnePriority::Normal,
            units: AneCostUnits::ONE,
            model_concurrency: ModelConcurrency::Exclusive,
            fallback_policy: FallbackPolicy::DeviceOnly,
            program_residency: ProgramResidency::Warm,
            residency: AneResidencyTier::DeviceLocal,
            transfer_bytes: AneTransferBytes::ZERO,
        }
    }

    pub const fn with_priority(mut self, priority: AnePriority) -> Self {
        self.priority = priority;
        self
    }

    pub const fn with_units(mut self, units: AneCostUnits) -> Self {
        self.units = units;
        self
    }

    pub const fn with_model_concurrency(mut self, model_concurrency: ModelConcurrency) -> Self {
        self.model_concurrency = model_concurrency;
        self
    }

    pub const fn with_fallback_policy(mut self, fallback_policy: FallbackPolicy) -> Self {
        self.fallback_policy = fallback_policy;
        self
    }

    pub const fn with_program_residency(mut self, program_residency: ProgramResidency) -> Self {
        self.program_residency = program_residency;
        self
    }

    pub const fn with_residency(mut self, residency: AneResidencyTier) -> Self {
        self.residency = residency;
        self
    }

    pub const fn with_transfer_bytes(mut self, transfer_bytes: AneTransferBytes) -> Self {
        self.transfer_bytes = transfer_bytes;
        self
    }

    pub const fn into_offload(self) -> OffloadRequest<AppleNeuralEngine> {
        OffloadRequest::new(self.model, self.workload)
            .with_priority(self.priority)
            .with_units(self.units)
            .with_model_concurrency(self.model_concurrency)
            .with_fallback_policy(self.fallback_policy)
            .with_program_residency(self.program_residency)
            .with_residency(self.residency)
            .with_transfer_bytes(self.transfer_bytes)
    }
}

/// Decision returned to a caller after one or more scheduling ticks.
pub enum AneAssignment {
    Ane(AneGrant),
    CpuFallback,
}

impl From<OffloadAssignment<AppleNeuralEngine>> for AneAssignment {
    fn from(assignment: OffloadAssignment<AppleNeuralEngine>) -> Self {
        match assignment {
            OffloadAssignment::Device(grant) => Self::Ane(AneGrant(grant)),
            OffloadAssignment::Fallback => Self::CpuFallback,
        }
    }
}

/// RAII lease for one active ANE dispatch slot. Dropping releases the slot,
/// records any started observation, and wakes waiting callers.
#[repr(transparent)]
#[must_use = "dropping an AneGrant releases the ANE slot; scope ANE work with `grant.run(...)`"]
pub struct AneGrant(OffloadGrant<AppleNeuralEngine>);

impl AneGrant {
    pub fn shape(&self) -> AneShape {
        self.0.shape()
    }

    pub fn elapsed(&self) -> Duration {
        self.0.elapsed()
    }

    /// Exclude setup time and abandoned reservations from runtime observations.
    pub fn defer_observation(&mut self) {
        self.0.defer_observation();
    }

    /// Start timing execution once the worker and its profile are ready.
    pub fn start_observation(&mut self) {
        self.0.start_observation();
    }

    /// Reborrows an underlying [`OffloadGrant<AppleNeuralEngine>`] as an [`AneGrant`].
    pub fn from_offload_ref(grant: &OffloadGrant<AppleNeuralEngine>) -> &Self {
        // SAFETY: `AneGrant` is `#[repr(transparent)]` over `OffloadGrant<AppleNeuralEngine>`,
        // so both types share identical layout, alignment, and lifetime invariants.
        unsafe { &*(std::ptr::from_ref(grant).cast::<Self>()) }
    }

    /// Executes `f` while holding this grant, releasing the ANE slot when `f` returns or unwinds.
    pub fn run<R>(self, f: impl FnOnce(&Self) -> R) -> R {
        f(&self)
    }
}

/// Error returned when creating or checking out from an [`AnePool`].
pub type AnePoolError = OffloadPoolError;

/// Outcome of scheduling and optionally running work through [`AnePool::schedule_and_run`].
pub type AnePoolOutcome<T> = OffloadPoolOutcome<T>;

/// Error returned when [`AnePool::schedule_and_run`] fails to schedule or execute.
pub type AnePoolRunError = OffloadPoolRunError;

/// Lock-free ANE resource pool bound to a model key on [`AneScheduler`] and
/// scoped to [`AneGrant`] moves.
pub struct AnePool<R: Send>(OffloadPool<AppleNeuralEngine, R>);

impl<R: Send> AnePool<R> {
    /// Number of pooled ANE resource slots.
    pub fn capacity(&self) -> usize {
        self.0.capacity()
    }

    /// Model key whose concurrency is bounded by this pool.
    pub const fn model_key(&self) -> AneModelKey {
        self.0.model_key()
    }

    /// Current backing memory residency tier advertised to the scheduler.
    pub fn residency(&self) -> AneResidencyTier {
        self.0.residency()
    }

    /// Updates this pool's backing residency tier on the scheduler and wakes waiters
    /// if a relaxation allows blocked work to proceed.
    pub fn set_residency(&self, residency: AneResidencyTier) -> Result<(), AnePoolError> {
        self.0.set_residency(residency)
    }

    /// Validates `grant`, checks out a resource without locking, runs `f` with `grant`,
    /// then returns the resource before releasing the ANE grant.
    pub fn run_with<T>(
        &self,
        grant: AneGrant,
        f: impl FnOnce(&mut R, &AneGrant) -> T,
    ) -> Result<T, AnePoolError> {
        self.run_with_affinity(grant, None, f)
    }

    /// Like [`Self::run_with`], preferring the slot selected by `affinity` when free.
    pub fn run_with_affinity<T>(
        &self,
        grant: AneGrant,
        affinity: Option<RunnerAffinity>,
        f: impl FnOnce(&mut R, &AneGrant) -> T,
    ) -> Result<T, AnePoolError> {
        self.0.run_with_affinity(grant.0, affinity, |r, g| {
            f(r, AneGrant::from_offload_ref(g))
        })
    }

    /// Blocks until [`AneScheduler`] admits `request` (or sheds to CPU fallback)
    /// and runs `f` with an exclusively checked-out pool resource while holding the grant.
    pub fn schedule_and_run<T>(
        &self,
        request: AneRequest,
        cancel: Option<&AtomicBool>,
        f: impl FnOnce(&mut R, &AneGrant) -> T,
    ) -> Result<AnePoolOutcome<T>, AnePoolRunError> {
        self.0
            .schedule_and_run(request.into_offload(), cancel, |r, g| {
                f(r, AneGrant::from_offload_ref(g))
            })
    }
}

/// RAII lease for one anticipatory ANE hint. Dropping or calling
/// [`Self::consume`] removes the hint and immediately wakes waiting callers.
pub struct AneHintGuard(OffloadHintGuard<AppleNeuralEngine>);

impl AneHintGuard {
    pub const fn id(&self) -> AneHintId {
        self.0.id()
    }

    pub fn consume(self) {
        self.0.consume();
    }
}

/// Point-in-time diagnostic view of an [`AneScheduler`].
#[derive(Clone, Debug)]
pub struct AneSchedulerSnapshot {
    pub policy: &'static str,
    pub active: usize,
    pub waiting: usize,
    pub active_hints: usize,
    pub max_in_flight: usize,
    pub terms: Option<AneCostTerms>,
    pub telemetry: Vec<(&'static str, f64)>,
}

struct AnePolicyBridge {
    policy: Box<dyn AnePolicy>,
    cost: Arc<Mutex<Box<dyn AneCostModel>>>,
}

impl OffloadPolicy<AppleNeuralEngine> for AnePolicyBridge {
    fn name(&self) -> &'static str {
        self.policy.name()
    }

    fn plan(
        &mut self,
        view: &OffloadView<'_, AppleNeuralEngine>,
        _cost: &dyn OffloadCostModel<AppleNeuralEngine>,
    ) -> Result<OffloadDecision, AnePlanError> {
        let ane_view = AneView::new(view.active(), view.waiting(), view.limits())
            .map_err(|_| AnePlanError::UnaccountedWaiting)?
            .with_upcoming(view.upcoming())
            .with_model_pools(view.model_pools())
            .with_host(view.host())
            .with_since_last_background_complete(view.since_last_background_complete());
        let cost_guard = self
            .cost
            .lock()
            .map_err(|_| AnePlanError::UnaccountedWaiting)?;
        self.policy
            .plan(&ane_view, &**cost_guard)
            .map(|decision| decision.into_offload())
    }

    fn observe(&mut self, shape: &AneShape, took: Duration) {
        self.policy.observe(shape, took);
    }

    fn telemetry(&self) -> Vec<(&'static str, f64)> {
        self.policy.telemetry()
    }

    fn wake_deadlines(&self) -> skippy_offload::plan::PolicyWakeDeadlines {
        self.policy.wake_deadlines()
    }
}

/// Shared ANE work-unit scheduler coordinating independent models and worker pools.
pub struct AneScheduler {
    inner: Arc<OffloadScheduler<AppleNeuralEngine>>,
}

impl AneScheduler {
    pub fn new(config: AneSchedulerConfig) -> Arc<Self> {
        let shared_cost = Arc::new(Mutex::new(config.cost));
        let offload_config = OffloadSchedulerConfig {
            limits: config.limits,
            policy: Box::new(AnePolicyBridge {
                policy: config.policy,
                cost: Arc::clone(&shared_cost),
            }),
            cost: Box::new(OffloadSharedCost(shared_cost)),
            shared_terms: config
                .shared_terms
                .as_ref()
                .map(SharedAneCostTerms::clone_offload),
            host_metrics: config.host_metrics,
        };
        Arc::new(Self {
            inner: OffloadScheduler::new(offload_config),
        })
    }

    /// Process-wide default ANE scheduler shared by callers that do not provide an
    /// isolated scheduler instance.
    pub fn shared_default() -> Arc<Self> {
        static SHARED: OnceLock<Arc<AneScheduler>> = OnceLock::new();
        Arc::clone(SHARED.get_or_init(|| Self::new(AneSchedulerConfig::default())))
    }

    pub fn as_offload(&self) -> &OffloadScheduler<AppleNeuralEngine> {
        &self.inner
    }

    /// Creates a fixed-capacity lock-free ANE resource pool bound to `model_key`
    /// on this scheduler with `AneResidencyTier::DeviceLocal` backing residency.
    pub fn pool<R: Send>(
        &self,
        model_key: AneModelKey,
        resources: Vec<R>,
    ) -> Result<AnePool<R>, AnePoolError> {
        self.pool_with_residency(model_key, AneResidencyTier::DeviceLocal, resources)
    }

    /// Creates a fixed-capacity lock-free ANE resource pool bound to `model_key`
    /// with an explicit backing [`AneResidencyTier`], exposing capacity and
    /// tier-fit to policies before dispatch.
    pub fn pool_with_residency<R: Send>(
        &self,
        model_key: AneModelKey,
        residency: AneResidencyTier,
        resources: Vec<R>,
    ) -> Result<AnePool<R>, AnePoolError> {
        self.inner
            .pool_with_residency(model_key, residency, resources)
            .map(AnePool)
    }

    /// Post an anticipatory dispatch hint to reserve ANE capacity ahead of an
    /// imminent high-priority submission.
    pub fn post_hint(&self, hint: AneHint) -> Result<AneHintGuard, AneScheduleError> {
        self.inner.post_hint(hint).map(AneHintGuard)
    }

    /// Predicted remaining duration for an active dispatch of `model`, or
    /// `None` if `model` has no active dispatches.
    pub fn predicted_completion_eta(&self, model: AneModelKey) -> Option<Duration> {
        self.inner.predicted_completion_eta(model)
    }

    /// Predicted remaining duration until all currently active ANE dispatches
    /// finish, or `None` if the ANE is idle.
    pub fn predicted_device_drain_eta(&self) -> Option<Duration> {
        self.inner.predicted_device_drain_eta()
    }

    /// Lock-free point-in-time queue occupancy and ETA snapshot.
    pub fn queue_eta_snapshot(&self) -> OffloadQueueEta {
        self.inner.queue_eta_snapshot()
    }

    /// Replace the live [`AneHostMetrics`] source at runtime and immediately
    /// re-evaluate waiting ANE dispatches.
    pub fn set_host_metrics(
        &self,
        host_metrics: Box<dyn AneHostMetrics>,
    ) -> Result<(), AneScheduleError> {
        self.inner.set_host_metrics(host_metrics)
    }

    /// Re-sample host telemetry and wake queued ANE waiters when primary-device
    /// activity transitions. Lock-free no-op when no waiters are queued.
    pub fn notify_host_activity_changed(&self) {
        self.inner.notify_host_activity_changed();
    }

    /// Run a single non-blocking scheduling tick for `request`.
    ///
    /// Returns `Ok(None)` when the request is held by current occupancy or policy
    /// bounds and is not routed to CPU fallback.
    pub fn try_schedule_sync(
        &self,
        request: AneRequest,
    ) -> Result<Option<AneAssignment>, AneScheduleError> {
        self.inner
            .try_schedule_sync(request.into_offload())
            .map(|opt| opt.map(AneAssignment::from))
    }

    /// Wait synchronously until the configured [`AnePolicy`] admits `request`
    /// onto an ANE slot (or routes it to CPU fallback).
    pub fn schedule_blocking(
        &self,
        request: AneRequest,
        cancel: Option<&AtomicBool>,
    ) -> Result<AneAssignment, AneScheduleError> {
        self.inner
            .schedule_blocking(request.into_offload(), cancel)
            .map(AneAssignment::from)
    }

    /// Wait asynchronously until the configured [`AnePolicy`] admits `request`
    /// onto an ANE slot (or routes it to CPU fallback). Dropping the future removes
    /// the queued entry without leaking slots.
    #[cfg(feature = "ane-async")]
    pub async fn schedule_async(
        &self,
        request: AneRequest,
        cancel: Option<&AtomicBool>,
    ) -> Result<AneAssignment, AneScheduleError> {
        self.inner
            .schedule_async(request.into_offload(), cancel)
            .await
            .map(AneAssignment::from)
    }

    /// Reserve up to `max_workers - 1` extra non-exclusive ANE worker slots for
    /// parallel batch work and partition `costs` across `1 + extra_grants.len()`
    /// workers using [`AneCostModel`] durations and [`assign_workers`].
    ///
    /// Worker 0 executes under the caller's existing ANE slot, so this never
    /// deadlocks even when `max_in_flight == 1`. The extra grants reserve slots
    /// immediately; start their observations after worker setup.
    pub fn plan_batches(
        &self,
        model: AneModelKey,
        workload: AneWorkload,
        costs: &[f32],
        max_workers: usize,
        program_residency: ProgramResidency,
    ) -> (Vec<AneGrant>, Vec<Vec<usize>>) {
        let (grants, batches) =
            self.inner
                .plan_batches(model, workload, costs, max_workers, program_residency);
        (grants.into_iter().map(AneGrant).collect(), batches)
    }

    pub fn snapshot(&self) -> AneSchedulerSnapshot {
        let snap = self.inner.snapshot();
        AneSchedulerSnapshot {
            policy: snap.policy,
            active: snap.active,
            waiting: snap.waiting,
            active_hints: snap.active_hints,
            max_in_flight: snap.max_in_flight,
            terms: snap.terms.map(AneCostTerms::from_offload),
            telemetry: snap.telemetry,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::num::{NonZeroU32, NonZeroUsize};
    use std::thread;

    fn test_scheduler(slots: usize) -> Arc<AneScheduler> {
        AneScheduler::new(AneSchedulerConfig {
            limits: AneLimits {
                max_in_flight: AneSlots::new(NonZeroUsize::new(slots).unwrap()),
                max_batch_pick: NonZeroUsize::new(slots).unwrap(),
                max_per_model: NonZeroUsize::new(slots).unwrap(),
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

    #[test]
    fn blocking_enforces_cross_model_slot_limit_and_observes_completion() {
        let scheduler = test_scheduler(1);
        let first = match scheduler
            .schedule_blocking(
                AneRequest::new(AneModelKey::from_name("clip"), AneWorkload::CoreMlGraph)
                    .with_units(AneCostUnits::new(6.0).unwrap()),
                None,
            )
            .unwrap()
        {
            AneAssignment::Ane(grant) => grant,
            AneAssignment::CpuFallback => panic!("expected ANE grant"),
        };
        assert_eq!(scheduler.snapshot().active, 1);

        let scheduler_wait = Arc::clone(&scheduler);
        let waiter = thread::spawn(move || {
            scheduler_wait.schedule_blocking(
                AneRequest::new(AneModelKey::from_name("minilm"), AneWorkload::CoreMlGraph)
                    .with_priority(AnePriority::Interactive),
                None,
            )
        });
        while scheduler.snapshot().waiting == 0 {
            thread::sleep(Duration::from_millis(2));
        }
        drop(first);

        let second = waiter.join().unwrap().unwrap();
        assert!(matches!(second, AneAssignment::Ane(_)));
        drop(second);

        let snap = scheduler.snapshot();
        assert_eq!(snap.active, 0);
        assert_eq!(snap.waiting, 0);
        assert!(snap.terms.is_some());
    }

    #[test]
    fn blocking_cancelled_waiter_releases_queue_without_leaking_slots() {
        let scheduler = test_scheduler(1);
        let held = scheduler
            .schedule_blocking(
                AneRequest::new(AneModelKey::from_name("depth"), AneWorkload::CoreMlGraph),
                None,
            )
            .unwrap();
        let cancel = AtomicBool::new(true);
        let cancelled = scheduler.schedule_blocking(
            AneRequest::new(AneModelKey::from_name("clip"), AneWorkload::CoreMlGraph),
            Some(&cancel),
        );
        assert_eq!(cancelled.err(), Some(AneScheduleError::Cancelled));
        assert_eq!(scheduler.snapshot().waiting, 0);
        drop(held);
        assert_eq!(scheduler.snapshot().active, 0);
    }

    #[test]
    fn try_schedule_sync_distinguishes_held_from_cpu_fallback() {
        let scheduler = test_scheduler(1);
        let strict_req = AneRequest::new(AneModelKey::from_name("clip"), AneWorkload::CoreMlGraph);
        let fallback_req = AneRequest::new(
            AneModelKey::from_name("whisper"),
            AneWorkload::PackedSequence,
        )
        .with_units(AneCostUnits::new(5.0).unwrap())
        .with_fallback_policy(FallbackPolicy::CpuFallback);

        let first = scheduler.try_schedule_sync(strict_req).unwrap();
        assert!(matches!(first, Some(AneAssignment::Ane(_))));

        assert!(scheduler.try_schedule_sync(strict_req).unwrap().is_none());
        assert_eq!(scheduler.snapshot().waiting, 0);

        let shed = scheduler.try_schedule_sync(fallback_req).unwrap();
        assert!(matches!(shed, Some(AneAssignment::CpuFallback)));

        drop(first);
        let third = scheduler.try_schedule_sync(strict_req).unwrap();
        assert!(matches!(third, Some(AneAssignment::Ane(_))));
    }

    #[test]
    fn plan_batches_respects_remaining_slots_and_balances_work() {
        let scheduler = test_scheduler(3);
        let primary = scheduler
            .try_schedule_sync(AneRequest::new(
                AneModelKey::from_name("indra"),
                AneWorkload::CoreMlGraph,
            ))
            .unwrap();
        assert!(matches!(primary, Some(AneAssignment::Ane(_))));

        let rec_key = AneModelKey::from_name("indra:ocr-lines");
        let costs = [1.0, 9.0, 4.0, 6.0, 2.0, 5.0];
        let (extra_grants, batches) = scheduler.plan_batches(
            rec_key,
            AneWorkload::OcrLineBatch,
            &costs,
            4,
            ProgramResidency::Warm,
        );
        assert_eq!(extra_grants.len(), 2);
        assert_eq!(batches.len(), 3);
        assert_eq!(scheduler.snapshot().active, 3);
        let total_items: usize = batches.iter().map(Vec::len).sum();
        assert_eq!(total_items, costs.len());
        let terms = scheduler.snapshot().terms;
        for (grant, batch) in extra_grants.iter().zip(batches.iter().skip(1)) {
            let expected: f64 = batch.iter().map(|&index| f64::from(costs[index])).sum();
            assert_eq!(grant.shape().units.get(), expected);
        }

        drop(extra_grants);
        assert_eq!(scheduler.snapshot().terms, terms);

        drop(primary);
        assert_eq!(scheduler.snapshot().active, 0);
    }

    #[test]
    fn external_shared_cost_terms_apply_lock_free() {
        let shared = SharedAneCostTerms::new();
        let scheduler = AneScheduler::new(AneSchedulerConfig {
            shared_terms: Some(shared.clone()),
            ..AneSchedulerConfig::default()
        });
        let updated = AneCostTerms {
            fixed_ms: 3.25,
            ..AneCostTerms::APPLE_SILICON_DEFAULT
        };
        shared.publish(&updated);
        let grant = scheduler
            .try_schedule_sync(AneRequest::new(
                AneModelKey::from_name("minilm"),
                AneWorkload::CoreMlGraph,
            ))
            .unwrap();
        assert!(matches!(grant, Some(AneAssignment::Ane(_))));
        let terms_before = scheduler.snapshot().terms.unwrap();
        assert_eq!(terms_before, updated);
        shared.publish(&AneCostTerms {
            fixed_ms: 1e30,
            ..updated
        });
        let other = scheduler
            .try_schedule_sync(AneRequest::new(
                AneModelKey::from_name("depth"),
                AneWorkload::CoreMlGraph,
            ))
            .unwrap();
        assert!(matches!(other, Some(AneAssignment::Ane(_))));
        assert_eq!(scheduler.snapshot().terms, Some(updated));
        drop(other);
        drop(grant);
        let terms_after = scheduler.snapshot().terms.unwrap();
        assert!(terms_after.fixed_ms.is_finite());
        assert_ne!(terms_after.fixed_ms, updated.fixed_ms);
    }

    #[cfg(feature = "ane-async")]
    #[tokio::test]
    async fn async_enforces_cross_model_slot_limit_and_cancellation() {
        let scheduler = test_scheduler(1);
        let first = match scheduler
            .schedule_async(
                AneRequest::new(AneModelKey::from_name("clip"), AneWorkload::CoreMlGraph),
                None,
            )
            .await
            .unwrap()
        {
            AneAssignment::Ane(grant) => grant,
            AneAssignment::CpuFallback => panic!("expected ANE grant"),
        };

        let cancel = AtomicBool::new(true);
        let cancelled = scheduler
            .schedule_async(
                AneRequest::new(AneModelKey::from_name("depth"), AneWorkload::CoreMlGraph),
                Some(&cancel),
            )
            .await;
        assert_eq!(cancelled.err(), Some(AneScheduleError::Cancelled));
        assert_eq!(scheduler.snapshot().waiting, 0);

        let scheduler_wait = Arc::clone(&scheduler);
        let waiter = tokio::spawn(async move {
            scheduler_wait
                .schedule_async(
                    AneRequest::new(AneModelKey::from_name("minilm"), AneWorkload::CoreMlGraph),
                    None,
                )
                .await
        });
        tokio::time::sleep(Duration::from_millis(20)).await;
        assert_eq!(scheduler.snapshot().waiting, 1);
        drop(first);

        let second = waiter.await.unwrap().unwrap();
        assert!(matches!(second, AneAssignment::Ane(_)));
        drop(second);
        assert_eq!(scheduler.snapshot().active, 0);
    }

    fn telemetry_value(scheduler: &AneScheduler, key: &str) -> f64 {
        scheduler
            .snapshot()
            .telemetry
            .into_iter()
            .find_map(|(name, value)| (name == key).then_some(value))
            .unwrap_or(0.0)
    }

    struct FailOnTickPolicy {
        error: AnePlanError,
        fail_after: usize,
        ticks: usize,
    }

    impl AnePolicy for FailOnTickPolicy {
        fn name(&self) -> &'static str {
            "fail_on_tick"
        }

        fn plan(
            &mut self,
            view: &AneView<'_>,
            _cost: &dyn AneCostModel,
        ) -> Result<crate::ane_plan::AneDecision, AnePlanError> {
            self.ticks += 1;
            if self.ticks > self.fail_after {
                return Err(self.error);
            }
            let held = (0..view.waiting().len())
                .map(|waiting| crate::ane_plan::AneHeld {
                    waiting,
                    reason: crate::ane_plan::AneHoldReason::NotChosen,
                })
                .collect();
            let plan = crate::ane_plan::AnePlan::new(view, Vec::new(), held)?;
            Ok(crate::ane_plan::AneDecision {
                plan,
                predicted: Duration::ZERO,
                predicted_contention: Duration::ZERO,
            })
        }

        fn observe(&mut self, _shape: &AneShape, _took: Duration) {}

        fn telemetry(&self) -> Vec<(&'static str, f64)> {
            Vec::new()
        }
    }

    #[test]
    fn plan_batches_enforces_configured_policy_cap_on_waiting_requests() {
        let scheduler = AneScheduler::new(AneSchedulerConfig {
            cost: Box::new(FixedAneCost::default()),
            ..AneSchedulerConfig::default()
        });
        let active = scheduler
            .try_schedule_sync(AneRequest::new(
                AneModelKey::from_name("model-a"),
                AneWorkload::CoreMlGraph,
            ))
            .unwrap();
        assert!(matches!(active, Some(AneAssignment::Ane(_))));

        let scheduler_wait = Arc::clone(&scheduler);
        let waiter = thread::spawn(move || {
            scheduler_wait.schedule_blocking(
                AneRequest::new(AneModelKey::from_name("model-b"), AneWorkload::CoreMlGraph)
                    .with_units(AneCostUnits::new(100.0).unwrap()),
                None,
            )
        });
        while scheduler.snapshot().waiting == 0
            || telemetry_value(&scheduler, "held_latency_cap") < 1.0
        {
            thread::sleep(Duration::from_millis(2));
        }

        let (extra_grants, batches) = scheduler.plan_batches(
            AneModelKey::from_name("model-c"),
            AneWorkload::CoreMlGraph,
            &[1.0, 1.0],
            2,
            ProgramResidency::Warm,
        );
        assert_eq!(extra_grants.len(), 1);
        assert_eq!(batches.len(), 2);
        assert_eq!(scheduler.snapshot().active, 2);
        assert_eq!(scheduler.snapshot().waiting, 1);

        drop(extra_grants);
        drop(active);

        let admitted = waiter.join().unwrap().unwrap();
        assert!(matches!(admitted, AneAssignment::Ane(_)));
        drop(admitted);
        assert_eq!(scheduler.snapshot().active, 0);
        assert_eq!(scheduler.snapshot().waiting, 0);
    }

    #[test]
    fn plan_batches_notifies_waiter_admitted_on_same_tick() {
        let shared = SharedAneCostTerms::new();
        shared.publish(&AneCostTerms {
            per_concurrent_ms: 20.0,
            ..AneCostTerms::APPLE_SILICON_DEFAULT
        });
        let scheduler = AneScheduler::new(AneSchedulerConfig {
            shared_terms: Some(shared.clone()),
            ..AneSchedulerConfig::default()
        });
        let active = scheduler
            .try_schedule_sync(AneRequest::new(
                AneModelKey::from_name("model-a"),
                AneWorkload::CoreMlGraph,
            ))
            .unwrap();
        assert!(matches!(active, Some(AneAssignment::Ane(_))));

        let scheduler_wait = Arc::clone(&scheduler);
        let waiter = thread::spawn(move || {
            scheduler_wait.schedule_blocking(
                AneRequest::new(AneModelKey::from_name("model-b"), AneWorkload::CoreMlGraph),
                None,
            )
        });
        while scheduler.snapshot().waiting == 0
            || telemetry_value(&scheduler, "held_latency_cap") < 1.0
        {
            thread::sleep(Duration::from_millis(2));
        }

        shared.publish(&AneCostTerms::APPLE_SILICON_DEFAULT);
        let (extra_grants, _) = scheduler.plan_batches(
            AneModelKey::from_name("model-c"),
            AneWorkload::CoreMlGraph,
            &[1.0, 1.0],
            2,
            ProgramResidency::Warm,
        );
        assert_eq!(extra_grants.len(), 1);

        let admitted = waiter.join().unwrap().unwrap();
        assert!(matches!(admitted, AneAssignment::Ane(_)));
        drop(admitted);
        drop(extra_grants);
        drop(active);
        assert_eq!(scheduler.snapshot().active, 0);
        assert_eq!(scheduler.snapshot().waiting, 0);
    }

    #[cfg(feature = "ane-async")]
    #[tokio::test]
    async fn plan_batches_notifies_async_waiter_immediately() {
        let shared = SharedAneCostTerms::new();
        shared.publish(&AneCostTerms {
            per_concurrent_ms: 20.0,
            ..AneCostTerms::APPLE_SILICON_DEFAULT
        });
        let scheduler = AneScheduler::new(AneSchedulerConfig {
            shared_terms: Some(shared.clone()),
            ..AneSchedulerConfig::default()
        });
        let active = scheduler
            .try_schedule_sync(AneRequest::new(
                AneModelKey::from_name("model-a"),
                AneWorkload::CoreMlGraph,
            ))
            .unwrap();
        assert!(matches!(active, Some(AneAssignment::Ane(_))));

        let scheduler_wait = Arc::clone(&scheduler);
        let waiter = tokio::spawn(async move {
            scheduler_wait
                .schedule_async(
                    AneRequest::new(AneModelKey::from_name("model-b"), AneWorkload::CoreMlGraph),
                    None,
                )
                .await
        });
        while scheduler.snapshot().waiting == 0
            || telemetry_value(&scheduler, "held_latency_cap") < 1.0
        {
            tokio::task::yield_now().await;
        }

        shared.publish(&AneCostTerms::APPLE_SILICON_DEFAULT);
        let (extra_grants, _) = scheduler.plan_batches(
            AneModelKey::from_name("model-c"),
            AneWorkload::CoreMlGraph,
            &[1.0, 1.0],
            2,
            ProgramResidency::Warm,
        );
        assert_eq!(extra_grants.len(), 1);

        let admitted = tokio::time::timeout(Duration::from_millis(25), waiter)
            .await
            .expect("admitted async waiter must wake immediately on notify_waiters")
            .unwrap()
            .unwrap();
        assert!(matches!(admitted, AneAssignment::Ane(_)));
        drop(admitted);
        drop(extra_grants);
        drop(active);
        assert_eq!(scheduler.snapshot().active, 0);
        assert_eq!(scheduler.snapshot().waiting, 0);
    }

    #[test]
    fn plan_error_fails_sync_and_blocking_without_spinning() {
        let scheduler = AneScheduler::new(AneSchedulerConfig {
            policy: Box::new(FailOnTickPolicy {
                error: AnePlanError::UnaccountedWaiting,
                fail_after: 0,
                ticks: 0,
            }),
            ..AneSchedulerConfig::default()
        });
        let req = AneRequest::new(AneModelKey::from_name("clip"), AneWorkload::CoreMlGraph);

        assert_eq!(
            scheduler.try_schedule_sync(req).err(),
            Some(AneScheduleError::PlanFailed(
                AnePlanError::UnaccountedWaiting
            ))
        );
        assert_eq!(scheduler.snapshot().waiting, 0);

        assert_eq!(
            scheduler.schedule_blocking(req, None).err(),
            Some(AneScheduleError::PlanFailed(
                AnePlanError::UnaccountedWaiting
            ))
        );
        assert_eq!(scheduler.snapshot().waiting, 0);
    }

    #[cfg(feature = "ane-async")]
    #[tokio::test]
    async fn plan_error_fails_async_and_queued_waiters_immediately() {
        let req = AneRequest::new(AneModelKey::from_name("clip"), AneWorkload::CoreMlGraph);
        let immediate = AneScheduler::new(AneSchedulerConfig {
            policy: Box::new(FailOnTickPolicy {
                error: AnePlanError::UnaccountedWaiting,
                fail_after: 0,
                ticks: 0,
            }),
            ..AneSchedulerConfig::default()
        });
        assert_eq!(
            tokio::time::timeout(
                Duration::from_millis(25),
                immediate.schedule_async(req, None)
            )
            .await
            .expect("schedule_async must fail without waiting")
            .err(),
            Some(AneScheduleError::PlanFailed(
                AnePlanError::UnaccountedWaiting
            ))
        );
        assert_eq!(immediate.snapshot().waiting, 0);

        let deferred = AneScheduler::new(AneSchedulerConfig {
            policy: Box::new(FailOnTickPolicy {
                error: AnePlanError::OverSlots,
                fail_after: 1,
                ticks: 0,
            }),
            ..AneSchedulerConfig::default()
        });
        let deferred_wait = Arc::clone(&deferred);
        let waiter = tokio::spawn(async move { deferred_wait.schedule_async(req, None).await });
        while deferred.snapshot().waiting == 0 {
            tokio::task::yield_now().await;
        }
        assert_eq!(
            deferred.try_schedule_sync(req).err(),
            Some(AneScheduleError::PlanFailed(AnePlanError::OverSlots))
        );
        assert_eq!(
            tokio::time::timeout(Duration::from_millis(25), waiter)
                .await
                .expect("queued waiter must fail immediately on plan error")
                .unwrap()
                .err(),
            Some(AneScheduleError::PlanFailed(AnePlanError::OverSlots))
        );
        assert_eq!(deferred.snapshot().waiting, 0);
    }

    #[test]
    fn plan_batches_handles_huge_and_non_finite_costs_without_poisoning() {
        let scheduler = AneScheduler::new(AneSchedulerConfig::default());
        let model = AneModelKey::from_name("ocr-rec");

        let (extra_max, batches_max) = scheduler.plan_batches(
            model,
            AneWorkload::OcrLineBatch,
            &[f32::MAX, 1.0],
            2,
            ProgramResidency::Warm,
        );
        assert_eq!(batches_max.iter().map(Vec::len).sum::<usize>(), 2);
        drop(extra_max);

        let (extra_bad, batches_bad) = scheduler.plan_batches(
            model,
            AneWorkload::OcrLineBatch,
            &[f32::INFINITY, f32::NEG_INFINITY, f32::NAN, -1.0, 2.0],
            2,
            ProgramResidency::Warm,
        );
        assert_eq!(batches_bad.iter().map(Vec::len).sum::<usize>(), 5);
        drop(extra_bad);

        let req = AneRequest::new(AneModelKey::from_name("clip"), AneWorkload::CoreMlGraph);
        let sync_grant = scheduler.try_schedule_sync(req).unwrap();
        assert!(matches!(sync_grant, Some(AneAssignment::Ane(_))));
        drop(sync_grant);

        let blocking_grant = scheduler.schedule_blocking(req, None).unwrap();
        assert!(matches!(blocking_grant, AneAssignment::Ane(_)));
        drop(blocking_grant);
        assert_eq!(scheduler.snapshot().active, 0);
        assert_eq!(scheduler.snapshot().waiting, 0);
    }

    #[test]
    fn as_offload_exposes_underlying_apple_neural_engine_scheduler() {
        let scheduler = AneScheduler::shared_default();
        assert_eq!(scheduler.as_offload().snapshot().device, "ane");
    }

    #[test]
    fn ane_bridge_forwards_hints_and_exposes_eta_and_active_hints() {
        let scheduler = test_scheduler(1);
        let dflash = AneModelKey::from_name("dflash");
        let depth = AneModelKey::from_name("depth");

        let guard = scheduler
            .post_hint(
                AneHint::new(
                    dflash,
                    AneWorkload::SpeculativeDraft,
                    AneHintEta::from_millis(5),
                )
                .with_ttl(AneHintTtl::from_millis(NonZeroU32::new(500).unwrap())),
            )
            .unwrap();
        assert_eq!(scheduler.snapshot().active_hints, 1);

        let bg = AneRequest::new(depth, AneWorkload::CoreMlGraph)
            .with_priority(AnePriority::Background)
            .with_units(AneCostUnits::new(20.0).unwrap());
        assert!(scheduler.try_schedule_sync(bg).unwrap().is_none());

        guard.consume();
        assert_eq!(scheduler.snapshot().active_hints, 0);

        let assigned = match scheduler.try_schedule_sync(bg).unwrap() {
            Some(AneAssignment::Ane(grant)) => grant,
            _ => panic!("expected ANE grant after hint consume"),
        };
        assert!(scheduler.predicted_completion_eta(depth).is_some());
        assert!(scheduler.predicted_device_drain_eta().is_some());
        drop(assigned);
        assert!(scheduler.predicted_device_drain_eta().is_none());
    }

    #[test]
    fn ane_scheduler_set_host_metrics_forwards_background_pacing_across_bridge() {
        let scheduler = AneScheduler::new(AneSchedulerConfig {
            policy: Box::new(LatencyBoundedAnePolicy::new(
                LatencyBoundedParams::default().with_background_pacing(
                    BackgroundPacing::InterDispatchGap(BackgroundGap::from_millis(
                        NonZeroU32::new(60).unwrap(),
                    )),
                ),
            )),
            ..AneSchedulerConfig::default()
        });
        struct InteractiveHost;
        impl AneHostMetrics for InteractiveHost {
            fn sample(&self) -> AneHostSample {
                AneHostSample {
                    primary_activity: PrimaryDeviceActivity::InteractiveServing {
                        active_lanes: std::num::NonZeroU16::new(1).unwrap(),
                    },
                    ..AneHostSample::default()
                }
            }
        }
        scheduler
            .set_host_metrics(Box::new(InteractiveHost))
            .unwrap();

        let depth = AneRequest::new(AneModelKey::from_name("depth"), AneWorkload::CoreMlGraph)
            .with_priority(AnePriority::Background);
        let first = scheduler.try_schedule_sync(depth).unwrap();
        assert!(matches!(first, Some(AneAssignment::Ane(_))));
        drop(first);

        assert!(scheduler.try_schedule_sync(depth).unwrap().is_none());
    }

    #[test]
    fn ane_grant_run_holds_and_releases_active_slot() {
        let scheduler = test_scheduler(1);
        let AneAssignment::Ane(grant) = scheduler
            .schedule_blocking(
                AneRequest::new(AneModelKey::from_name("depth"), AneWorkload::CoreMlGraph),
                None,
            )
            .unwrap()
        else {
            panic!("expected ANE grant");
        };
        let result = grant.run(|_| {
            assert_eq!(scheduler.snapshot().active, 1);
            7
        });
        assert_eq!(result, 7);
        assert_eq!(scheduler.snapshot().active, 0);
    }

    #[test]
    fn ane_pool_run_with_lends_resource_and_releases_grant() {
        let scheduler = test_scheduler(1);
        let model = AneModelKey::from_name("depth");
        let pool = scheduler.pool(model, vec![10usize]).unwrap();
        assert_eq!(pool.capacity(), 1);
        assert_eq!(pool.model_key(), model);

        let AneAssignment::Ane(grant) = scheduler
            .schedule_blocking(AneRequest::new(model, AneWorkload::CoreMlGraph), None)
            .unwrap()
        else {
            panic!("expected ANE grant");
        };
        let out = pool
            .run_with(grant, |slot, g| {
                assert_eq!(scheduler.snapshot().active, 1);
                assert_eq!(g.shape().model, Some(model));
                *slot += 4;
                *slot
            })
            .unwrap();
        assert_eq!(out, 14);
        assert_eq!(scheduler.snapshot().active, 0);
    }

    #[test]
    fn ane_pool_caps_non_exclusive_concurrency_through_policy_bridge() {
        let scheduler = test_scheduler(4);
        let model = AneModelKey::from_name("depth");
        let pool = scheduler.pool(model, vec![1usize, 2]).unwrap();

        let req = AneRequest::new(model, AneWorkload::CoreMlGraph)
            .with_model_concurrency(ModelConcurrency::Shared);
        let AneAssignment::Ane(g1) = scheduler.try_schedule_sync(req).unwrap().unwrap() else {
            panic!("expected 1st ANE grant");
        };
        let AneAssignment::Ane(g2) = scheduler.try_schedule_sync(req).unwrap().unwrap() else {
            panic!("expected 2nd ANE grant");
        };
        assert!(scheduler.try_schedule_sync(req).unwrap().is_none());
        assert_eq!(scheduler.snapshot().active, 2);

        drop((g1, g2, pool));
        assert_eq!(scheduler.snapshot().active, 0);
    }

    #[test]
    fn ane_queue_eta_snapshot_reports_effective_model_slots_under_exclusive_pool() {
        let scheduler = test_scheduler(4);
        let model = AneModelKey::from_name("dflash");
        assert_eq!(
            scheduler.queue_eta_snapshot().effective_model_slots,
            NonZeroUsize::new(4)
        );

        let pool = scheduler.pool(model, vec![1usize]).unwrap();
        assert_eq!(
            scheduler.queue_eta_snapshot().effective_model_slots,
            NonZeroUsize::new(1)
        );

        let req = AneRequest::new(model, AneWorkload::SpeculativeDraft)
            .with_model_concurrency(ModelConcurrency::Exclusive);
        let AneAssignment::Ane(grant) = scheduler.try_schedule_sync(req).unwrap().unwrap() else {
            panic!("expected ANE grant");
        };
        let snap = scheduler.queue_eta_snapshot();
        assert_eq!(snap.device_slots, NonZeroUsize::new(4));
        assert_eq!(snap.effective_model_slots, NonZeroUsize::new(1));
        assert_eq!(snap.active_dispatches, 1);

        drop((grant, pool));
        assert_eq!(
            scheduler.queue_eta_snapshot().effective_model_slots,
            NonZeroUsize::new(4)
        );
    }

    #[test]
    fn ane_grant_defer_and_start_observation_forward_to_offload() {
        let scheduler = test_scheduler(2);
        let terms_before = scheduler.snapshot().terms.unwrap();

        let Some(AneAssignment::Ane(mut deferred)) = scheduler
            .try_schedule_sync(
                AneRequest::new(AneModelKey::from_name("clip"), AneWorkload::CoreMlGraph)
                    .with_program_residency(ProgramResidency::Cold),
            )
            .unwrap()
        else {
            panic!("expected ANE grant");
        };
        deferred.defer_observation();
        drop(deferred);
        assert_eq!(scheduler.snapshot().terms, Some(terms_before));

        let Some(AneAssignment::Ane(mut started)) = scheduler
            .try_schedule_sync(
                AneRequest::new(AneModelKey::from_name("depth"), AneWorkload::CoreMlGraph)
                    .with_program_residency(ProgramResidency::Cold),
            )
            .unwrap()
        else {
            panic!("expected ANE grant");
        };
        started.defer_observation();
        started.start_observation();
        assert_eq!(started.shape().program_residency, ProgramResidency::Warm);
        drop(started);
        assert_ne!(scheduler.snapshot().terms, Some(terms_before));
    }

    #[test]
    fn stale_policy_plan_cannot_exceed_slot_limit() {
        use crate::ane_plan::AneDecision;

        struct ReuseDecision(Option<AneDecision>);
        impl AnePolicy for ReuseDecision {
            fn name(&self) -> &'static str {
                "reuse_decision"
            }

            fn plan(
                &mut self,
                view: &AneView<'_>,
                cost: &dyn AneCostModel,
            ) -> Result<AneDecision, AnePlanError> {
                if let Some(decision) = &self.0 {
                    return Ok(decision.clone());
                }
                let decision = WorkBalancedAnePolicy::default().plan(view, cost)?;
                self.0 = Some(decision.clone());
                Ok(decision)
            }

            fn observe(&mut self, _shape: &AneShape, _took: Duration) {}

            fn telemetry(&self) -> Vec<(&'static str, f64)> {
                Vec::new()
            }
        }

        let scheduler = AneScheduler::new(AneSchedulerConfig {
            limits: AneLimits {
                max_in_flight: AneSlots::new(NonZeroUsize::MIN),
                ..AneLimits::default()
            },
            policy: Box::new(ReuseDecision(None)),
            ..AneSchedulerConfig::default()
        });
        let first = AneRequest::new(AneModelKey::from_name("first"), AneWorkload::CoreMlGraph);
        let second = AneRequest::new(AneModelKey::from_name("second"), AneWorkload::CoreMlGraph);
        let held = scheduler.try_schedule_sync(first).unwrap();
        assert!(matches!(held, Some(AneAssignment::Ane(_))));
        assert_eq!(
            scheduler.try_schedule_sync(second).err(),
            Some(AneScheduleError::PlanFailed(AnePlanError::OverSlots))
        );
        assert_eq!(scheduler.snapshot().active, 1);
        drop(held);
        assert!(matches!(
            scheduler.try_schedule_sync(second).unwrap(),
            Some(AneAssignment::Ane(_))
        ));
    }

    #[cfg(feature = "ane-async")]
    #[tokio::test]
    async fn cancellation_during_planning_abandons_reserved_slot_without_observing() {
        use crate::ane_plan::AneDecision;
        use std::sync::atomic::Ordering;

        struct CancellingPolicy(Arc<AtomicBool>);
        impl AnePolicy for CancellingPolicy {
            fn name(&self) -> &'static str {
                "cancel_on_plan"
            }

            fn plan(
                &mut self,
                view: &AneView<'_>,
                cost: &dyn AneCostModel,
            ) -> Result<AneDecision, AnePlanError> {
                let decision = WorkBalancedAnePolicy::default().plan(view, cost)?;
                self.0.store(true, Ordering::Relaxed);
                Ok(decision)
            }

            fn observe(&mut self, _shape: &AneShape, _took: Duration) {
                panic!("an abandoned reservation must not report a sample");
            }

            fn telemetry(&self) -> Vec<(&'static str, f64)> {
                Vec::new()
            }
        }

        let cancel = Arc::new(AtomicBool::new(false));
        let scheduler = AneScheduler::new(AneSchedulerConfig {
            policy: Box::new(CancellingPolicy(Arc::clone(&cancel))),
            ..AneSchedulerConfig::default()
        });
        let request = AneRequest::new(AneModelKey::from_name("cancel"), AneWorkload::CoreMlGraph);
        assert_eq!(
            scheduler.schedule_async(request, Some(&cancel)).await.err(),
            Some(AneScheduleError::Cancelled)
        );
        let snapshot = scheduler.snapshot();
        assert_eq!(snapshot.active, 0);
        assert_eq!(snapshot.waiting, 0);
    }
}
