//! Runtime ANE work-unit scheduler backed by `skippy_scheduler::ane_plan`.
//!
//! Coordinates Apple Neural Engine dispatches across ONNX models, parallel OCR
//! line-recognition workers, and direct E5RT packed-sequence decoders without
//! holding the scheduler lock across foreign execution.

use std::{
    collections::{BTreeMap, HashMap},
    num::NonZeroUsize,
    sync::{
        Arc, Mutex, OnceLock,
        atomic::{AtomicBool, Ordering},
    },
    time::{Duration, Instant},
};

use anyhow::{Result, bail};
use skippy_scheduler::ane_plan::{ActiveDispatch, AneView, WaitingDispatch, assign_workers};
pub use skippy_scheduler::ane_plan::{
    AneCostModel, AneCostSource, AneCostTerms, AneCostUnits, AneHostMetrics, AneHostSample,
    AneLimits, AneModelKey, AnePolicy, AnePriority, AneShape, AneShare, AneSlots, AneTarget,
    AneWorkload, ContentionCap, FallbackWait, FixedAneCost, LatencyBoundedAnePolicy,
    LatencyBoundedParams, MaxWait, NoAneHostMetrics, OnlineAneCost, SharedAneCostTerms,
    WorkBalancedAnePolicy,
};
use tokio::sync::Notify;

use crate::model::OnnxTask;

const WAIT_POLL_INTERVAL: Duration = Duration::from_millis(50);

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
    /// Map a served ONNX task to its ANE workload class, default priority, and
    /// relative work estimate.
    pub fn for_task(model_id: &str, task: OnnxTask, resident_warm: bool) -> Self {
        let (workload, priority, units) = match task {
            OnnxTask::TextEmbedding | OnnxTask::ImageClassification => {
                (AneWorkload::CoreMlGraph, AnePriority::Interactive, 1.0)
            }
            OnnxTask::ImageTextSimilarity => (AneWorkload::CoreMlGraph, AnePriority::Normal, 6.0),
            OnnxTask::DocumentOcr => (AneWorkload::CoreMlGraph, AnePriority::Normal, 8.0),
            OnnxTask::DepthEstimation => (AneWorkload::CoreMlGraph, AnePriority::Background, 16.0),
            OnnxTask::Transcription => (AneWorkload::PackedSequence, AnePriority::Normal, 5.0),
        };
        Self {
            model: AneModelKey::from_name(model_id),
            workload,
            priority,
            units: AneCostUnits::new(units).unwrap_or(AneCostUnits::ONE),
            exclusive_model: true,
            can_fallback_cpu: false,
            resident_warm,
        }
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
    notify: Notify,
}

/// Shared ANE work-unit scheduler coordinating ONNX models and worker pools.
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
                notify: Notify::new(),
            }),
        })
    }

    /// Process-wide default ANE scheduler used when models are loaded outside a
    /// [`crate::registry::Registry`].
    pub fn shared_default() -> Arc<Self> {
        static SHARED: OnceLock<Arc<AneScheduler>> = OnceLock::new();
        Arc::clone(SHARED.get_or_init(|| Self::new(AneSchedulerConfig::default())))
    }

    /// Wait until the configured [`AnePolicy`] admits `request` onto an ANE
    /// slot (or routes it to CPU fallback). Cancelling or dropping the future
    /// removes the queued entry without leaking slots.
    pub async fn schedule_async(
        &self,
        request: AneRequest,
        cancel: Option<&AtomicBool>,
    ) -> Result<AneAssignment> {
        let mut guard = WaiterGuard::enqueue(Arc::clone(&self.inner), request)?;
        loop {
            if cancel.is_some_and(|flag| flag.load(Ordering::Relaxed)) {
                bail!("ANE scheduling cancelled");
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

    /// Run a single non-blocking scheduling tick for `request`. Used by
    /// fallback-capable synchronous ANE workers such as packed sequence
    /// decoding so saturated slots shed immediately instead of blocking.
    pub fn try_schedule_sync(&self, request: AneRequest) -> AneAssignment {
        let Ok(mut state) = self.inner.state.lock() else {
            return AneAssignment::CpuFallback;
        };
        let order = state.allocate_id();
        state.waiting.insert(
            order,
            WaitingEntry {
                request,
                arrived: Instant::now(),
            },
        );
        let woke_others = state.plan_tick();
        let outcome = match state.resolved.remove(&order) {
            Some(ResolvedGrant::Ane { active_id, shape }) => AneAssignment::Ane(AneGrant {
                inner: Arc::clone(&self.inner),
                active_id,
                shape,
                started: Instant::now(),
            }),
            Some(ResolvedGrant::CpuFallback) => AneAssignment::CpuFallback,
            None => {
                state.waiting.remove(&order);
                AneAssignment::CpuFallback
            }
        };
        drop(state);
        if woke_others {
            self.inner.notify.notify_waiters();
        }
        outcome
    }

    /// Reserve up to `max_workers - 1` extra non-exclusive ANE worker slots
    /// for parallel OCR line recognition and partition `costs` across
    /// `1 + extra_grants.len()` workers using [`AneCostModel`] durations and
    /// `assign_workers`.
    ///
    /// Worker 0 executes under the caller's existing ANE slot, so this never
    /// deadlocks even when `max_in_flight == 1`.
    pub fn plan_ocr_batches(
        &self,
        model: AneModelKey,
        costs: &[f32],
        max_workers: usize,
        resident_warm: bool,
    ) -> (Vec<AneGrant>, Vec<Vec<usize>>) {
        let max_workers = max_workers.min(costs.len()).max(1);
        let mut extra_grants = Vec::new();
        let predicted_costs: Vec<Duration> = {
            let Ok(mut state) = self.inner.state.lock() else {
                let fallback = vec![(0..costs.len()).collect()];
                return (extra_grants, fallback);
            };
            state.refresh_external_sources();
            let predicted: Vec<Duration> = costs
                .iter()
                .map(|&raw| {
                    let units =
                        AneCostUnits::new(f64::from(raw).max(0.1)).unwrap_or(AneCostUnits::ONE);
                    state.cost.predict(&AneShape::solo(
                        AneWorkload::OcrLineBatch,
                        units,
                        !resident_warm,
                    ))
                })
                .collect();

            let wanted_extra = max_workers.saturating_sub(1);
            if wanted_extra > 0 {
                let mean_units = if costs.is_empty() {
                    AneCostUnits::ONE
                } else {
                    let sum: f64 = costs.iter().map(|&c| f64::from(c).max(0.1)).sum();
                    AneCostUnits::new((sum / costs.len() as f64).max(0.1))
                        .unwrap_or(AneCostUnits::ONE)
                };
                let available = state
                    .limits
                    .max_in_flight
                    .get()
                    .saturating_sub(state.active.len())
                    .min(state.limits.max_per_model.get())
                    .min(wanted_extra);
                if available > 0 {
                    let mut orders = Vec::with_capacity(available);
                    let now = Instant::now();
                    for _ in 0..available {
                        let order = state.allocate_id();
                        orders.push(order);
                        state.waiting.insert(
                            order,
                            WaitingEntry {
                                request: AneRequest {
                                    model,
                                    workload: AneWorkload::OcrLineBatch,
                                    priority: AnePriority::Normal,
                                    units: mean_units,
                                    exclusive_model: false,
                                    can_fallback_cpu: false,
                                    resident_warm,
                                },
                                arrived: now,
                            },
                        );
                    }
                    let mut batch_policy = WorkBalancedAnePolicy::default();
                    let _ = state.plan_tick_with(&mut batch_policy);
                    for order in orders {
                        if let Some(ResolvedGrant::Ane { active_id, shape }) =
                            state.resolved.remove(&order)
                        {
                            extra_grants.push(AneGrant {
                                inner: Arc::clone(&self.inner),
                                active_id,
                                shape,
                                started: now,
                            });
                        } else {
                            state.waiting.remove(&order);
                        }
                    }
                }
            }
            predicted
        };

        let workers = NonZeroUsize::new(1 + extra_grants.len()).unwrap_or(NonZeroUsize::MIN);
        let batches = assign_workers(&predicted_costs, workers);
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

struct WaiterGuard {
    inner: Arc<SchedulerInner>,
    order: u64,
    completed: bool,
}

impl WaiterGuard {
    fn enqueue(inner: Arc<SchedulerInner>, request: AneRequest) -> Result<Self> {
        let order = {
            let mut state = inner
                .state
                .lock()
                .map_err(|_| anyhow::anyhow!("ANE scheduler state lock poisoned"))?;
            let order = state.allocate_id();
            state.waiting.insert(
                order,
                WaitingEntry {
                    request,
                    arrived: Instant::now(),
                },
            );
            order
        };
        Ok(Self {
            inner,
            order,
            completed: false,
        })
    }

    fn try_take_or_tick(&mut self) -> Result<Option<AneAssignment>> {
        let (outcome, woke_others) = {
            let mut state = self
                .inner
                .state
                .lock()
                .map_err(|_| anyhow::anyhow!("ANE scheduler state lock poisoned"))?;
            if let Some(grant) = state.resolved.remove(&self.order) {
                (Some(grant), false)
            } else {
                let woke = state.plan_tick();
                (state.resolved.remove(&self.order), woke)
            }
        };
        if woke_others {
            self.inner.notify.notify_waiters();
        }
        let Some(grant) = outcome else {
            return Ok(None);
        };
        self.completed = true;
        Ok(Some(match grant {
            ResolvedGrant::Ane { active_id, shape } => AneAssignment::Ane(AneGrant {
                inner: Arc::clone(&self.inner),
                active_id,
                shape,
                started: Instant::now(),
            }),
            ResolvedGrant::CpuFallback => AneAssignment::CpuFallback,
        }))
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
            self.inner.notify.notify_waiters();
        }
    }
}

impl SchedulerInner {
    fn complete(&self, active_id: u64, shape: AneShape, elapsed: Duration) {
        let woke = {
            let Ok(mut state) = self.state.lock() else {
                return;
            };
            let removed = state.active.remove(&active_id).is_some();
            if removed {
                state.cost.observe(&shape, elapsed);
                state.policy.observe(&shape, elapsed);
                tracing::trace!(
                    target: "skippy_onnx::ane_scheduler",
                    workload = shape.workload.as_str(),
                    concurrency = shape.concurrency.get(),
                    actual_ms = elapsed.as_secs_f64() * 1_000.0,
                    active = state.active.len(),
                    waiting = state.waiting.len(),
                    "ANE dispatch completed"
                );
            }
            state.plan_tick()
        };
        if woke {
            self.notify.notify_waiters();
        }
    }
}

impl SchedulerState {
    fn allocate_id(&mut self) -> u64 {
        let id = self.next_id;
        self.next_id = self.next_id.wrapping_add(1).max(1);
        id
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
        let decision = match self.policy.plan(&view, self.cost.as_ref()) {
            Ok(decision) => decision,
            Err(error) => {
                tracing::warn!(%error, policy = self.policy.name(), "ANE policy refused plan");
                return false;
            }
        };
        let policy_name = self.policy.name();
        self.apply_decision(policy_name, &waiting_orders, decision, now)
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
        self.apply_decision(policy.name(), &waiting_orders, decision, now)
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
        policy_name: &'static str,
        waiting_orders: &[u64],
        decision: skippy_scheduler::ane_plan::AneDecision,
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
        tracing::trace!(
            target: "skippy_onnx::ane_scheduler",
            policy = policy_name,
            admitted_ane = decision.plan.ane_count(),
            routed_cpu = decision.plan.cpu_fallback_count(),
            held = decision.plan.held().len(),
            predicted_ms = decision.predicted.as_secs_f64() * 1_000.0,
            contention_ms = decision.predicted_contention.as_secs_f64() * 1_000.0,
            active = self.active.len(),
            waiting = self.waiting.len(),
            "ANE plan applied"
        );
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::num::NonZeroU32;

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

    #[tokio::test]
    async fn enforces_cross_model_slot_limit_and_observes_completion() {
        let scheduler = test_scheduler(1);
        let first = match scheduler
            .schedule_async(
                AneRequest::for_task("clip", OnnxTask::ImageTextSimilarity, true),
                None,
            )
            .await
            .unwrap()
        {
            AneAssignment::Ane(grant) => grant,
            AneAssignment::CpuFallback => panic!("expected ANE grant"),
        };
        assert_eq!(scheduler.snapshot().active, 1);

        let scheduler_wait = Arc::clone(&scheduler);
        let waiter = tokio::spawn(async move {
            scheduler_wait
                .schedule_async(
                    AneRequest::for_task("minilm", OnnxTask::TextEmbedding, true),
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

        let snap = scheduler.snapshot();
        assert_eq!(snap.active, 0);
        assert_eq!(snap.waiting, 0);
        assert!(snap.terms.is_some());
    }

    #[tokio::test]
    async fn cancelled_waiter_releases_queue_without_leaking_slots() {
        let scheduler = test_scheduler(1);
        let held = scheduler
            .schedule_async(
                AneRequest::for_task("depth", OnnxTask::DepthEstimation, true),
                None,
            )
            .await
            .unwrap();
        let cancel = AtomicBool::new(true);
        let cancelled = scheduler
            .schedule_async(
                AneRequest::for_task("clip", OnnxTask::ImageTextSimilarity, true),
                Some(&cancel),
            )
            .await;
        assert!(cancelled.is_err());
        assert_eq!(scheduler.snapshot().waiting, 0);
        drop(held);
        assert_eq!(scheduler.snapshot().active, 0);
    }

    #[test]
    fn sync_fallback_sheds_when_slots_are_occupied_and_admits_when_free() {
        let scheduler = test_scheduler(1);
        let whisper_req = AneRequest {
            model: AneModelKey::from_name("whisper"),
            workload: AneWorkload::PackedSequence,
            priority: AnePriority::Normal,
            units: AneCostUnits::new(5.0).unwrap(),
            exclusive_model: true,
            can_fallback_cpu: true,
            resident_warm: true,
        };
        let first = scheduler.try_schedule_sync(whisper_req);
        assert!(matches!(first, AneAssignment::Ane(_)));
        let second = scheduler.try_schedule_sync(whisper_req);
        assert!(matches!(second, AneAssignment::CpuFallback));
        drop(first);
        let third = scheduler.try_schedule_sync(whisper_req);
        assert!(matches!(third, AneAssignment::Ane(_)));
    }

    #[test]
    fn plan_ocr_batches_respects_remaining_slots_and_balances_crops() {
        let scheduler = test_scheduler(3);
        let primary =
            scheduler.try_schedule_sync(AneRequest::for_task("indra", OnnxTask::DocumentOcr, true));
        assert!(matches!(primary, AneAssignment::Ane(_)));

        let rec_key = AneModelKey::from_name("indra:ocr-lines");
        let costs = [1.0, 9.0, 4.0, 6.0, 2.0, 5.0];
        let (extra_grants, batches) = scheduler.plan_ocr_batches(rec_key, &costs, 4, true);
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
        let grant = scheduler.try_schedule_sync(AneRequest::for_task(
            "minilm",
            OnnxTask::TextEmbedding,
            true,
        ));
        assert!(matches!(grant, AneAssignment::Ane(_)));
        // Before completion refits online terms, the published terms apply verbatim.
        let terms_before = scheduler.snapshot().terms.unwrap();
        assert_eq!(terms_before, updated);
        drop(grant);
        // Dropping the grant observes elapsed wall time and adapts online from the published base.
        let terms_after = scheduler.snapshot().terms.unwrap();
        assert!(terms_after.fixed_ms.is_finite());
        assert_ne!(terms_after.fixed_ms, updated.fixed_ms);
    }
}
