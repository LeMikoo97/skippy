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
    AneLimits, AneModelKey, AnePlanError, AnePolicy, AnePriority, AneShape, AneShare, AneSlots,
    AneTarget, AneViewError, AneWorkload, ContentionCap, FallbackWait, FixedAneCost,
    LatencyBoundedAnePolicy, LatencyBoundedParams, MaxWait, NoAneHostMetrics, OnlineAneCost,
    SharedAneCostTerms, WorkBalancedAnePolicy,
};

const WAIT_POLL_INTERVAL: Duration = Duration::from_millis(50);

/// Error returned when waiting for an ANE dispatch grant cannot complete.
#[derive(Clone, Copy, Debug, PartialEq, Eq, thiserror::Error)]
pub enum AneScheduleError {
    #[error("ANE scheduling cancelled")]
    Cancelled,
    #[error("ANE scheduler state lock poisoned")]
    LockPoisoned,
    #[error("ANE scheduling plan failed: {0}")]
    PlanFailed(#[from] AnePlanError),
    #[error("ANE scheduler view invalid: {0}")]
    InvalidView(#[from] AneViewError),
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

/// RAII lease for one active ANE dispatch slot. Dropping releases the slot,
/// records any started observation, and wakes waiting callers.
pub struct AneGrant {
    inner: Arc<SchedulerInner>,
    active_id: u64,
    shape: AneShape,
    started: Instant,
    observing_since: Option<Instant>,
}

impl AneGrant {
    pub fn shape(&self) -> AneShape {
        self.shape
    }

    pub fn elapsed(&self) -> Duration {
        self.started.elapsed()
    }

    /// Exclude setup time and abandoned reservations from runtime observations.
    pub fn defer_observation(&mut self) {
        self.observing_since = None;
    }

    /// Start timing execution once the worker and its profile are ready.
    pub fn start_observation(&mut self) {
        self.shape.cold_compile = false;
        self.observing_since.get_or_insert_with(Instant::now);
    }
}

impl Drop for AneGrant {
    fn drop(&mut self) {
        self.inner.complete(
            self.active_id,
            self.shape,
            self.observing_since.map(|start| start.elapsed()),
        );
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
    Failed(AneScheduleError),
}

impl ResolvedGrant {
    fn into_assignment(
        self,
        inner: &Arc<SchedulerInner>,
    ) -> Result<AneAssignment, AneScheduleError> {
        match self {
            Self::Ane { active_id, shape } => {
                let started = Instant::now();
                Ok(AneAssignment::Ane(AneGrant {
                    inner: Arc::clone(inner),
                    active_id,
                    shape,
                    started,
                    observing_since: Some(started),
                }))
            }
            Self::CpuFallback => Ok(AneAssignment::CpuFallback),
            Self::Failed(error) => Err(error),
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

    fn complete(&self, active_id: u64, shape: AneShape, elapsed: Option<Duration>) {
        let woke = {
            let Ok(mut state) = self.state.lock() else {
                return;
            };
            if state.active.remove(&active_id).is_some()
                && let Some(elapsed) = elapsed
            {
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
        let (outcome, wake_others) = {
            let mut state = self.inner.lock_state()?;
            let order = state.enqueue(request, Instant::now());
            let woke = state.plan_tick();
            let resolved = state.resolved.remove(&order);
            if resolved.is_none() {
                state.waiting.remove(&order);
            }
            let wake_others = woke && !state.resolved.is_empty();
            (resolved, wake_others)
        };
        if wake_others {
            self.inner.notify_waiters();
        }
        outcome
            .map(|grant| grant.into_assignment(&self.inner))
            .transpose()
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
                return grant.into_assignment(&self.inner);
            }
            let woke = state.plan_tick();
            if is_cancelled(cancel) {
                drop(state);
                if woke {
                    self.inner.notify_waiters();
                }
                return Err(AneScheduleError::Cancelled);
            }
            if let Some(grant) = state.resolved.remove(&guard.order) {
                guard.completed = true;
                let wake_others = woke && !state.resolved.is_empty();
                drop(state);
                if wake_others {
                    self.inner.notify_waiters();
                }
                return grant.into_assignment(&self.inner);
            }
            if woke && !state.resolved.is_empty() {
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

            if let Some(assignment) = guard.try_take_or_tick(cancel)? {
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
    /// deadlocks even when `max_in_flight == 1`. The extra grants reserve slots
    /// immediately; start their observations after worker setup.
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
        let (mut extra_grants, wake_others) = state.reserve_extra_workers(
            &self.inner,
            model,
            workload,
            costs,
            max_workers.saturating_sub(1),
            resident_warm,
        );
        let workers = NonZeroUsize::new(1 + extra_grants.len()).unwrap_or(NonZeroUsize::MIN);
        let batches = assign_workers(&predicted, workers);
        for (grant, batch) in extra_grants.iter_mut().zip(batches.iter().skip(1)) {
            let units = batch
                .iter()
                .map(|&index| batch_cost_units(costs[index]).get())
                .sum();
            let units = AneCostUnits::new(units).unwrap_or(AneCostUnits::ONE);
            grant.shape.units = units;
            if let Some(active) = state.active.get_mut(&grant.active_id) {
                active.units = units;
            }
        }
        drop(state);
        if wake_others {
            self.inner.notify_waiters();
        }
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
    fn try_take_or_tick(
        &mut self,
        cancel: Option<&AtomicBool>,
    ) -> Result<Option<AneAssignment>, AneScheduleError> {
        let (outcome, wake_others) = {
            let mut state = self.inner.lock_state()?;
            let woke = !state.resolved.contains_key(&self.order) && state.plan_tick();
            let outcome = if is_cancelled(cancel) {
                Err(AneScheduleError::Cancelled)
            } else {
                Ok(state.resolved.remove(&self.order))
            };
            (outcome, woke && !state.resolved.is_empty())
        };
        if wake_others {
            self.inner.notify_waiters();
        }
        let Some(grant) = outcome? else {
            return Ok(None);
        };
        self.completed = true;
        grant.into_assignment(&self.inner).map(Some)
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

fn batch_cost_units(raw: f32) -> AneCostUnits {
    let value = f64::from(raw);
    let clamped = if value.is_finite() {
        value.max(0.1)
    } else {
        1.0
    };
    AneCostUnits::new(clamped).unwrap_or(AneCostUnits::ONE)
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
            if published.terms.durations_representable() {
                self.cost.set_terms(published.terms);
            }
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
                self.cost.predict(&AneShape::solo(
                    workload,
                    batch_cost_units(raw),
                    !resident_warm,
                ))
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
    ) -> (Vec<AneGrant>, bool) {
        let available = self
            .limits
            .max_in_flight
            .get()
            .saturating_sub(self.active.len())
            .min(self.limits.max_per_model.get())
            .min(wanted_extra);
        if available == 0 {
            return (Vec::new(), false);
        }
        let mean_units = if costs.is_empty() {
            AneCostUnits::ONE
        } else {
            let sum: f64 = costs.iter().map(|&raw| batch_cost_units(raw).get()).sum();
            AneCostUnits::new((sum / costs.len() as f64).max(0.1)).unwrap_or(AneCostUnits::ONE)
        };
        let now = Instant::now();
        let request = AneRequest::new(model, workload)
            .with_units(mean_units)
            .with_exclusive_model(false)
            .with_resident_warm(resident_warm);
        let orders: Vec<u64> = (0..available).map(|_| self.enqueue(request, now)).collect();
        let woke = self.plan_tick();

        let mut extra_grants = Vec::new();
        for order in orders {
            match self.resolved.remove(&order) {
                Some(ResolvedGrant::Ane { active_id, shape }) => {
                    extra_grants.push(AneGrant {
                        inner: Arc::clone(inner),
                        active_id,
                        shape,
                        started: now,
                        observing_since: None,
                    });
                }
                Some(ResolvedGrant::CpuFallback | ResolvedGrant::Failed(_)) => {}
                None => {
                    self.waiting.remove(&order);
                }
            }
        }
        let wake_others = woke && !self.resolved.is_empty();
        (extra_grants, wake_others)
    }

    fn plan_tick(&mut self) -> bool {
        if self.waiting.is_empty() {
            return false;
        }
        self.refresh_external_sources();
        let now = Instant::now();
        let (active_view, waiting_orders, waiting_view) = self.build_view_inputs(now);
        let view = match AneView::new(&active_view, &waiting_view, self.limits) {
            Ok(view) => view,
            Err(error) => return self.fail_waiting(AneScheduleError::InvalidView(error)),
        };
        let decision = match self.policy.plan(&view, self.cost.as_ref()) {
            Ok(decision) => decision,
            Err(error) => return self.fail_waiting(AneScheduleError::PlanFailed(error)),
        };
        if let Err(error) = decision.plan.validate_for(&view) {
            return self.fail_waiting(AneScheduleError::PlanFailed(error));
        }
        self.apply_decision(&waiting_orders, decision, now)
    }

    fn fail_waiting(&mut self, error: AneScheduleError) -> bool {
        if self.waiting.is_empty() {
            return false;
        }
        for order in std::mem::take(&mut self.waiting).into_keys() {
            self.resolved.insert(order, ResolvedGrant::Failed(error));
        }
        true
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
        let terms = scheduler.snapshot().terms;
        for (grant, batch) in extra_grants.iter().zip(batches.iter().skip(1)) {
            let expected: f64 = batch.iter().map(|&index| f64::from(costs[index])).sum();
            assert_eq!(grant.shape().units.get(), expected);
            let state = grant.inner.lock_state().unwrap();
            assert_eq!(state.active[&grant.active_id].units.get(), expected);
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
            true,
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
            true,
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
            true,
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

        let (extra_max, batches_max) =
            scheduler.plan_batches(model, AneWorkload::OcrLineBatch, &[f32::MAX, 1.0], 2, true);
        assert_eq!(batches_max.iter().map(Vec::len).sum::<usize>(), 2);
        drop(extra_max);

        let (extra_bad, batches_bad) = scheduler.plan_batches(
            model,
            AneWorkload::OcrLineBatch,
            &[f32::INFINITY, f32::NEG_INFINITY, f32::NAN, -1.0, 2.0],
            2,
            true,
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
}
