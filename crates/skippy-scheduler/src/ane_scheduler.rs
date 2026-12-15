//! Runtime ANE work-unit scheduler backed by [`crate::ane_plan`].
//!
//! Coordinates Apple Neural Engine dispatches across independent callers and
//! worker pools without holding the scheduler lock across foreign execution.

use std::{
    collections::{BTreeMap, HashMap},
    num::NonZeroUsize,
    sync::{
        Arc, Condvar, Mutex, MutexGuard, OnceLock,
        atomic::{AtomicBool, Ordering},
    },
    time::{Duration, Instant},
};

use crate::ane_plan::{ActiveDispatch, AneView, WaitingDispatch, assign_workers};
pub use crate::ane_plan::{
    AneCostModel, AneCostSource, AneCostTerms, AneCostUnits, AneHostMetrics, AneHostSample,
    AneLimits, AneModelKey, AnePolicy, AnePriority, AneShape, AneShare, AneSlots, AneTarget,
    AneWorkload, ContentionCap, FallbackWait, FixedAneCost, LatencyBoundedAnePolicy,
    LatencyBoundedParams, MaxWait, NoAneHostMetrics, OnlineAneCost, SharedAneCostTerms,
    WorkBalancedAnePolicy,
};

const WAIT_POLL_INTERVAL: Duration = Duration::from_millis(50);

/// Error returned when waiting for an ANE dispatch grant cannot complete.
#[derive(Clone, Copy, Debug, PartialEq, Eq, thiserror::Error)]
pub enum AneScheduleError {
    #[error("ANE scheduling cancelled")]
    Cancelled,
    #[error("ANE scheduler state lock poisoned")]
    LockPoisoned,
}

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
    pub exclusive_model: bool,
    pub can_fallback_cpu: bool,
    pub resident_warm: bool,
}

impl AneRequest {
    /// Construct a request with normal priority, one cost unit, exclusive model
    /// access, warm residency, and no CPU fallback.
    pub const fn new(model: AneModelKey, workload: AneWorkload) -> Self {
        Self {
            model,
            workload,
            priority: AnePriority::Normal,
            units: AneCostUnits::ONE,
            exclusive_model: true,
            can_fallback_cpu: false,
            resident_warm: true,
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

    pub const fn with_exclusive_model(mut self, exclusive: bool) -> Self {
        self.exclusive_model = exclusive;
        self
    }

    pub const fn with_cpu_fallback(mut self, can_fallback: bool) -> Self {
        self.can_fallback_cpu = can_fallback;
        self
    }

    pub const fn with_resident_warm(mut self, resident_warm: bool) -> Self {
        self.resident_warm = resident_warm;
        self
    }
}

/// Decision returned to a caller after one or more scheduling ticks.
pub enum AneAssignment {
    Ane(AneGrant),
    CpuFallback,
}

/// RAII lease for one active ANE dispatch slot. Dropping records observed wall
/// time into the policy and cost model and wakes waiting callers.
pub struct AneGrant {
    inner: Arc<SchedulerInner>,
    active_id: u64,
    shape: AneShape,
    started: Instant,
}

impl AneGrant {
    pub fn shape(&self) -> AneShape {
        self.shape
    }

    pub fn elapsed(&self) -> Duration {
        self.started.elapsed()
    }
}

impl Drop for AneGrant {
    fn drop(&mut self) {
        self.inner
            .complete(self.active_id, self.shape, self.started.elapsed());
    }
}

/// Point-in-time diagnostic view of an [`AneScheduler`].
#[derive(Clone, Debug)]
pub struct AneSchedulerSnapshot {
    pub policy: &'static str,
    pub active: usize,
    pub waiting: usize,
    pub max_in_flight: usize,
    pub terms: Option<AneCostTerms>,
    pub telemetry: Vec<(&'static str, f64)>,
}

struct ActiveEntry {
    model: AneModelKey,
    workload: AneWorkload,
    units: AneCostUnits,
    started: Instant,
    exclusive_model: bool,
}

struct WaitingEntry {
    request: AneRequest,
    arrived: Instant,
}

enum ResolvedGrant {
    Ane { active_id: u64, shape: AneShape },
    CpuFallback,
}

impl ResolvedGrant {
    fn into_assignment(self, inner: &Arc<SchedulerInner>) -> AneAssignment {
        match self {
            Self::Ane { active_id, shape } => AneAssignment::Ane(AneGrant {
                inner: Arc::clone(inner),
                active_id,
                shape,
                started: Instant::now(),
            }),
            Self::CpuFallback => AneAssignment::CpuFallback,
        }
    }
}

struct SchedulerState {
    limits: AneLimits,
    policy: Box<dyn AnePolicy>,
    cost: Box<dyn AneCostModel>,
    shared_terms: Option<SharedAneCostTerms>,
    terms_version: u64,
    host_metrics: Box<dyn AneHostMetrics>,
    next_id: u64,
    active: BTreeMap<u64, ActiveEntry>,
    waiting: BTreeMap<u64, WaitingEntry>,
    resolved: HashMap<u64, ResolvedGrant>,
}

struct SchedulerInner {
    state: Mutex<SchedulerState>,
    condvar: Condvar,
    #[cfg(feature = "ane-async")]
    notify: tokio::sync::Notify,
}

impl SchedulerInner {
    fn lock_state(&self) -> Result<MutexGuard<'_, SchedulerState>, AneScheduleError> {
        self.state
            .lock()
            .map_err(|_| AneScheduleError::LockPoisoned)
    }

    fn notify_waiters(&self) {
        self.condvar.notify_all();
        #[cfg(feature = "ane-async")]
        self.notify.notify_waiters();
    }

    fn complete(&self, active_id: u64, shape: AneShape, elapsed: Duration) {
        let woke = {
            let Ok(mut state) = self.state.lock() else {
                return;
            };
            if state.active.remove(&active_id).is_some() {
                state.cost.observe(&shape, elapsed);
                state.policy.observe(&shape, elapsed);
            }
            state.plan_tick()
        };
        if woke {
            self.notify_waiters();
        }
    }
}

/// Shared ANE work-unit scheduler coordinating independent models and worker pools.
pub struct AneScheduler {
    inner: Arc<SchedulerInner>,
}

impl AneScheduler {
    pub fn new(config: AneSchedulerConfig) -> Arc<Self> {
        Arc::new(Self {
            inner: Arc::new(SchedulerInner {
                state: Mutex::new(SchedulerState {
                    limits: config.limits,
                    policy: config.policy,
                    cost: config.cost,
                    shared_terms: config.shared_terms,
                    terms_version: 0,
                    host_metrics: config.host_metrics,
                    next_id: 1,
                    active: BTreeMap::new(),
                    waiting: BTreeMap::new(),
                    resolved: HashMap::new(),
                }),
                condvar: Condvar::new(),
                #[cfg(feature = "ane-async")]
                notify: tokio::sync::Notify::new(),
            }),
        })
    }

    /// Process-wide default ANE scheduler shared by callers that do not provide an
    /// isolated scheduler instance.
    pub fn shared_default() -> Arc<Self> {
        static SHARED: OnceLock<Arc<AneScheduler>> = OnceLock::new();
        Arc::clone(SHARED.get_or_init(|| Self::new(AneSchedulerConfig::default())))
    }

    /// Run a single non-blocking scheduling tick for `request`.
    ///
    /// Returns `Ok(None)` when the request is held by current occupancy or policy
    /// bounds and is not routed to CPU fallback.
    pub fn try_schedule_sync(
        &self,
        request: AneRequest,
    ) -> Result<Option<AneAssignment>, AneScheduleError> {
        let (outcome, woke_others) = {
            let mut state = self.inner.lock_state()?;
            let order = state.enqueue(request, Instant::now());
            let woke = state.plan_tick();
            let resolved = state.resolved.remove(&order);
            if resolved.is_none() {
                state.waiting.remove(&order);
            }
            (resolved, woke)
        };
        if woke_others {
            self.inner.notify_waiters();
        }
        Ok(outcome.map(|grant| grant.into_assignment(&self.inner)))
    }

    /// Wait synchronously until the configured [`AnePolicy`] admits `request`
    /// onto an ANE slot (or routes it to CPU fallback).
    pub fn schedule_blocking(
        &self,
        request: AneRequest,
        cancel: Option<&AtomicBool>,
    ) -> Result<AneAssignment, AneScheduleError> {
        let mut guard = WaiterGuard::enqueue(Arc::clone(&self.inner), request)?;
        let mut state = self.inner.lock_state()?;
        loop {
            if is_cancelled(cancel) {
                drop(state);
                return Err(AneScheduleError::Cancelled);
            }
            if let Some(grant) = state.resolved.remove(&guard.order) {
                guard.completed = true;
                drop(state);
                return Ok(grant.into_assignment(&self.inner));
            }
            let woke = state.plan_tick();
            if let Some(grant) = state.resolved.remove(&guard.order) {
                guard.completed = true;
                drop(state);
                if woke {
                    self.inner.notify_waiters();
                }
                return Ok(grant.into_assignment(&self.inner));
            }
            if woke {
                self.inner.notify_waiters();
            }
            // Hold the mutex directly into wait_timeout so no wakeup from complete()
            // or a dropping sibling WaiterGuard can land between check and sleep.
            let (next_state, _) = self
                .inner
                .condvar
                .wait_timeout(state, WAIT_POLL_INTERVAL)
                .map_err(|_| AneScheduleError::LockPoisoned)?;
            state = next_state;
        }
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
        let mut guard = WaiterGuard::enqueue(Arc::clone(&self.inner), request)?;
        loop {
            if is_cancelled(cancel) {
                return Err(AneScheduleError::Cancelled);
            }
            let notified = self.inner.notify.notified();
            tokio::pin!(notified);
            notified.as_mut().enable();

            if let Some(assignment) = guard.try_take_or_tick()? {
                return Ok(assignment);
            }

            let _ = tokio::time::timeout(WAIT_POLL_INTERVAL, notified).await;
        }
    }

    /// Reserve up to `max_workers - 1` extra non-exclusive ANE worker slots for
    /// parallel batch work and partition `costs` across `1 + extra_grants.len()`
    /// workers using [`AneCostModel`] durations and [`assign_workers`].
    ///
    /// Worker 0 executes under the caller's existing ANE slot, so this never
    /// deadlocks even when `max_in_flight == 1`.
    pub fn plan_batches(
        &self,
        model: AneModelKey,
        workload: AneWorkload,
        costs: &[f32],
        max_workers: usize,
        resident_warm: bool,
    ) -> (Vec<AneGrant>, Vec<Vec<usize>>) {
        let max_workers = max_workers.min(costs.len()).max(1);
        let Ok(mut state) = self.inner.state.lock() else {
            return (Vec::new(), vec![(0..costs.len()).collect()]);
        };
        state.refresh_external_sources();
        let predicted = state.predict_batch_costs(workload, costs, resident_warm);
        let extra_grants = state.reserve_extra_workers(
            &self.inner,
            model,
            workload,
            costs,
            max_workers.saturating_sub(1),
            resident_warm,
        );
        drop(state);

        let workers = NonZeroUsize::new(1 + extra_grants.len()).unwrap_or(NonZeroUsize::MIN);
        let batches = assign_workers(&predicted, workers);
        (extra_grants, batches)
    }

    pub fn snapshot(&self) -> AneSchedulerSnapshot {
        let Ok(state) = self.inner.state.lock() else {
            return AneSchedulerSnapshot {
                policy: "unavailable",
                active: 0,
                waiting: 0,
                max_in_flight: 0,
                terms: None,
                telemetry: Vec::new(),
            };
        };
        AneSchedulerSnapshot {
            policy: state.policy.name(),
            active: state.active.len(),
            waiting: state.waiting.len(),
            max_in_flight: state.limits.max_in_flight.get(),
            terms: state.cost.terms(),
            telemetry: state.policy.telemetry(),
        }
    }
}

fn is_cancelled(cancel: Option<&AtomicBool>) -> bool {
    cancel.is_some_and(|flag| flag.load(Ordering::Relaxed))
}

struct WaiterGuard {
    inner: Arc<SchedulerInner>,
    order: u64,
    completed: bool,
}

impl WaiterGuard {
    fn enqueue(inner: Arc<SchedulerInner>, request: AneRequest) -> Result<Self, AneScheduleError> {
        let order = {
            let mut state = inner.lock_state()?;
            state.enqueue(request, Instant::now())
        };
        Ok(Self {
            inner,
            order,
            completed: false,
        })
    }

    #[cfg(feature = "ane-async")]
    fn try_take_or_tick(&mut self) -> Result<Option<AneAssignment>, AneScheduleError> {
        let (outcome, woke_others) = {
            let mut state = self.inner.lock_state()?;
            if let Some(grant) = state.resolved.remove(&self.order) {
                (Some(grant), false)
            } else {
                let woke = state.plan_tick();
                (state.resolved.remove(&self.order), woke)
            }
        };
        if woke_others {
            self.inner.notify_waiters();
        }
        let Some(grant) = outcome else {
            return Ok(None);
        };
        self.completed = true;
        Ok(Some(grant.into_assignment(&self.inner)))
    }
}

impl Drop for WaiterGuard {
    fn drop(&mut self) {
        if self.completed {
            return;
        }
        let woke = {
            let Ok(mut state) = self.inner.state.lock() else {
                return;
            };
            state.waiting.remove(&self.order);
            if let Some(ResolvedGrant::Ane { active_id, .. }) = state.resolved.remove(&self.order) {
                state.active.remove(&active_id);
            }
            state.plan_tick()
        };
        if woke {
            self.inner.notify_waiters();
        }
    }
}

impl SchedulerState {
    fn allocate_id(&mut self) -> u64 {
        let id = self.next_id;
        self.next_id = self.next_id.wrapping_add(1).max(1);
        id
    }

    fn enqueue(&mut self, request: AneRequest, arrived: Instant) -> u64 {
        let order = self.allocate_id();
        self.waiting
            .insert(order, WaitingEntry { request, arrived });
        order
    }

    fn refresh_external_sources(&mut self) {
        if let Some(published) = self
            .shared_terms
            .as_ref()
            .and_then(SharedAneCostTerms::read)
            && published.version != self.terms_version
        {
            self.cost.set_terms(published.terms);
            self.terms_version = published.version;
        }
        let sample = self.host_metrics.sample();
        self.cost.note_host(&sample);
    }

    fn predict_batch_costs(
        &self,
        workload: AneWorkload,
        costs: &[f32],
        resident_warm: bool,
    ) -> Vec<Duration> {
        costs
            .iter()
            .map(|&raw| {
                let units = AneCostUnits::new(f64::from(raw).max(0.1)).unwrap_or(AneCostUnits::ONE);
                self.cost
                    .predict(&AneShape::solo(workload, units, !resident_warm))
            })
            .collect()
    }

    fn reserve_extra_workers(
        &mut self,
        inner: &Arc<SchedulerInner>,
        model: AneModelKey,
        workload: AneWorkload,
        costs: &[f32],
        wanted_extra: usize,
        resident_warm: bool,
    ) -> Vec<AneGrant> {
        let available = self
            .limits
            .max_in_flight
            .get()
            .saturating_sub(self.active.len())
            .min(self.limits.max_per_model.get())
            .min(wanted_extra);
        if available == 0 {
            return Vec::new();
        }
        let mean_units = if costs.is_empty() {
            AneCostUnits::ONE
        } else {
            let sum: f64 = costs.iter().map(|&c| f64::from(c).max(0.1)).sum();
            AneCostUnits::new((sum / costs.len() as f64).max(0.1)).unwrap_or(AneCostUnits::ONE)
        };
        let now = Instant::now();
        let request = AneRequest::new(model, workload)
            .with_units(mean_units)
            .with_exclusive_model(false)
            .with_resident_warm(resident_warm);
        let orders: Vec<u64> = (0..available).map(|_| self.enqueue(request, now)).collect();
        let mut batch_policy = WorkBalancedAnePolicy::default();
        let _ = self.plan_tick_with(&mut batch_policy);

        let mut extra_grants = Vec::new();
        for order in orders {
            if let Some(ResolvedGrant::Ane { active_id, shape }) = self.resolved.remove(&order) {
                extra_grants.push(AneGrant {
                    inner: Arc::clone(inner),
                    active_id,
                    shape,
                    started: now,
                });
            } else {
                self.waiting.remove(&order);
            }
        }
        extra_grants
    }

    fn plan_tick(&mut self) -> bool {
        if self.waiting.is_empty() {
            return false;
        }
        self.refresh_external_sources();
        let now = Instant::now();
        let (active_view, waiting_orders, waiting_view) = self.build_view_inputs(now);
        let Ok(view) = AneView::new(&active_view, &waiting_view, self.limits) else {
            return false;
        };
        let Ok(decision) = self.policy.plan(&view, self.cost.as_ref()) else {
            return false;
        };
        self.apply_decision(&waiting_orders, decision, now)
    }

    fn plan_tick_with(&mut self, policy: &mut dyn AnePolicy) -> bool {
        if self.waiting.is_empty() {
            return false;
        }
        let now = Instant::now();
        let (active_view, waiting_orders, waiting_view) = self.build_view_inputs(now);
        let Ok(view) = AneView::new(&active_view, &waiting_view, self.limits) else {
            return false;
        };
        let Ok(decision) = policy.plan(&view, self.cost.as_ref()) else {
            return false;
        };
        self.apply_decision(&waiting_orders, decision, now)
    }

    fn build_view_inputs(
        &self,
        now: Instant,
    ) -> (Vec<ActiveDispatch>, Vec<u64>, Vec<WaitingDispatch>) {
        let active_view = self
            .active
            .values()
            .map(|entry| ActiveDispatch {
                model: entry.model,
                workload: entry.workload,
                units: entry.units,
                elapsed: now.saturating_duration_since(entry.started),
                exclusive_model: entry.exclusive_model,
            })
            .collect();
        let mut waiting_orders = Vec::with_capacity(self.waiting.len());
        let mut waiting_view = Vec::with_capacity(self.waiting.len());
        for (&order, entry) in &self.waiting {
            waiting_orders.push(order);
            waiting_view.push(WaitingDispatch {
                order,
                model: entry.request.model,
                workload: entry.request.workload,
                priority: entry.request.priority,
                units: entry.request.units,
                waited: now.saturating_duration_since(entry.arrived),
                exclusive_model: entry.request.exclusive_model,
                can_fallback_cpu: entry.request.can_fallback_cpu,
                resident_warm: entry.request.resident_warm,
            });
        }
        (active_view, waiting_orders, waiting_view)
    }

    fn apply_decision(
        &mut self,
        waiting_orders: &[u64],
        decision: crate::ane_plan::AneDecision,
        now: Instant,
    ) -> bool {
        if decision.plan.dispatches().is_empty() {
            return false;
        }
        let total_conc = NonZeroUsize::new(self.active.len() + decision.plan.ane_count())
            .unwrap_or(NonZeroUsize::MIN);
        for planned in decision.plan.dispatches() {
            let order = waiting_orders[planned.waiting];
            let Some(entry) = self.waiting.remove(&order) else {
                continue;
            };
            match planned.target {
                AneTarget::CpuFallback => {
                    self.resolved.insert(order, ResolvedGrant::CpuFallback);
                }
                AneTarget::Ane => {
                    let active_id = self.allocate_id();
                    let shape = AneShape::at_concurrency(
                        entry.request.workload,
                        entry.request.units,
                        total_conc,
                        !entry.request.resident_warm,
                    );
                    self.active.insert(
                        active_id,
                        ActiveEntry {
                            model: entry.request.model,
                            workload: entry.request.workload,
                            units: entry.request.units,
                            started: now,
                            exclusive_model: entry.request.exclusive_model,
                        },
                    );
                    self.resolved
                        .insert(order, ResolvedGrant::Ane { active_id, shape });
                }
            }
        }
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::num::NonZeroU32;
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
        .with_cpu_fallback(true);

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
        let (extra_grants, batches) =
            scheduler.plan_batches(rec_key, AneWorkload::OcrLineBatch, &costs, 4, true);
        assert_eq!(extra_grants.len(), 2);
        assert_eq!(batches.len(), 3);
        assert_eq!(scheduler.snapshot().active, 3);
        let total_items: usize = batches.iter().map(Vec::len).sum();
        assert_eq!(total_items, costs.len());

        drop(extra_grants);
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
}
