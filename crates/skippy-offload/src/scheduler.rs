//! Runtime generic device offload scheduler backed by [`crate::plan`].
//!
//! Coordinates dispatches across independent callers and worker pools without
//! holding the scheduler lock across foreign execution.
//!
//! Device isolation is enforced at compile time via `D: OffloadDevice`:
//!
//! ```compile_fail,E0308
//! use skippy_offload::{
//!     OffloadCostTerms, OffloadDevice, OffloadModelKey, OffloadRequest, OffloadScheduler,
//!     OffloadSchedulerConfig, OffloadSlots, OffloadWorkload,
//! };
//!
//! #[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
//! enum WorkloadA { Op }
//! impl OffloadWorkload for WorkloadA {
//!     fn as_str(self) -> &'static str { "op" }
//! }
//! struct DeviceA;
//! impl OffloadDevice for DeviceA {
//!     type Workload = WorkloadA;
//!     const NAME: &'static str = "a";
//!     const DEFAULT_COST_TERMS: OffloadCostTerms = OffloadCostTerms::GENERIC_DEFAULT;
//!     const DEFAULT_SLOTS: OffloadSlots = OffloadSlots::DEFAULT;
//! }
//!
//! #[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
//! enum WorkloadB { Op }
//! impl OffloadWorkload for WorkloadB {
//!     fn as_str(self) -> &'static str { "op" }
//! }
//! struct DeviceB;
//! impl OffloadDevice for DeviceB {
//!     type Workload = WorkloadB;
//!     const NAME: &'static str = "b";
//!     const DEFAULT_COST_TERMS: OffloadCostTerms = OffloadCostTerms::GENERIC_DEFAULT;
//!     const DEFAULT_SLOTS: OffloadSlots = OffloadSlots::DEFAULT;
//! }
//!
//! let scheduler = OffloadScheduler::<DeviceA>::new(OffloadSchedulerConfig::default());
//! let wrong_req = OffloadRequest::<DeviceB>::new(OffloadModelKey::from_name("m"), WorkloadB::Op);
//! let _ = scheduler.try_schedule_sync(wrong_req);
//! ```
//!
//! Anticipation hints are also bound to their device type:
//!
//! ```compile_fail,E0308
//! # use skippy_offload::{
//! #     HintEta, OffloadCostTerms, OffloadDevice, OffloadHint, OffloadModelKey, OffloadScheduler,
//! #     OffloadSchedulerConfig, OffloadSlots, OffloadWorkload,
//! # };
//! # #[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
//! # enum WorkloadA { Op }
//! # impl OffloadWorkload for WorkloadA { fn as_str(self) -> &'static str { "op" } }
//! # struct DeviceA;
//! # impl OffloadDevice for DeviceA {
//! #     type Workload = WorkloadA;
//! #     const NAME: &'static str = "a";
//! #     const DEFAULT_COST_TERMS: OffloadCostTerms = OffloadCostTerms::GENERIC_DEFAULT;
//! #     const DEFAULT_SLOTS: OffloadSlots = OffloadSlots::DEFAULT;
//! # }
//! # #[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
//! # enum WorkloadB { Op }
//! # impl OffloadWorkload for WorkloadB { fn as_str(self) -> &'static str { "op" } }
//! # struct DeviceB;
//! # impl OffloadDevice for DeviceB {
//! #     type Workload = WorkloadB;
//! #     const NAME: &'static str = "b";
//! #     const DEFAULT_COST_TERMS: OffloadCostTerms = OffloadCostTerms::GENERIC_DEFAULT;
//! #     const DEFAULT_SLOTS: OffloadSlots = OffloadSlots::DEFAULT;
//! # }
//! let scheduler = OffloadScheduler::<DeviceA>::new(OffloadSchedulerConfig::default());
//! let wrong_hint = OffloadHint::<DeviceB>::new(
//!     OffloadModelKey::from_name("m"),
//!     WorkloadB::Op,
//!     HintEta::from_millis(5),
//! );
//! let _ = scheduler.post_hint(wrong_hint);
//! ```

use std::{
    collections::{BTreeMap, HashMap},
    fmt,
    num::{NonZeroU64, NonZeroUsize},
    sync::{
        Arc, Condvar, Mutex, MutexGuard,
        atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering},
    },
    time::{Duration, Instant},
};

use crate::device::OffloadDevice;
use crate::plan::{
    ActiveDispatch, ModelPoolInfo, OffloadDecision, OffloadView, ResidencyTier, TransferBytes,
    UpcomingDispatch, WaitingDispatch, assign_workers,
};
pub use crate::plan::{
    BackgroundGap, BackgroundPacing, ContentionCap, FallbackPolicy, FallbackWait, FixedOffloadCost,
    HintEta, HintId, HintTtl, HostMetrics, HostSample, LatencyBoundedParams, LatencyBoundedPolicy,
    MaxWait, ModelConcurrency, NoHostMetrics, OffloadCostModel, OffloadCostSource,
    OffloadCostTerms, OffloadCostUnits, OffloadHint, OffloadLimits, OffloadModelKey,
    OffloadPlanError, OffloadPolicy, OffloadPriority, OffloadShape, OffloadShare, OffloadSlots,
    OffloadTarget, OffloadViewError, OnlineOffloadCost, PrimaryDeviceActivity,
    PrimaryDeviceDeferral, ProgramResidency, ReservationSlack, SharedCostTerms, WorkBalancedPolicy,
};
use crate::pool::{OffloadPool, OffloadPoolError};

const WAIT_POLL_INTERVAL: Duration = Duration::from_millis(50);

/// Error returned when waiting for an offload dispatch grant cannot complete.
#[derive(Clone, Copy, Debug, PartialEq, Eq, thiserror::Error)]
pub enum OffloadScheduleError {
    #[error("offload scheduling cancelled")]
    Cancelled,
    #[error("offload scheduler state lock poisoned")]
    LockPoisoned,
    #[error("offload scheduling plan failed: {0}")]
    PlanFailed(#[from] OffloadPlanError),
    #[error("offload scheduler view invalid: {0}")]
    InvalidView(#[from] OffloadViewError),
}

/// Configuration for an [`OffloadScheduler`] instance.
pub struct OffloadSchedulerConfig<D: OffloadDevice> {
    pub limits: OffloadLimits,
    pub policy: Box<dyn OffloadPolicy<D>>,
    pub cost: Box<dyn OffloadCostModel<D>>,
    pub shared_terms: Option<SharedCostTerms>,
    pub host_metrics: Box<dyn HostMetrics>,
}

impl<D: OffloadDevice> Default for OffloadSchedulerConfig<D> {
    fn default() -> Self {
        Self {
            limits: OffloadLimits::for_device::<D>(),
            policy: Box::new(LatencyBoundedPolicy::<D>::default()),
            cost: Box::new(OnlineOffloadCost::<D>::default()),
            shared_terms: None,
            host_metrics: Box::new(NoHostMetrics),
        }
    }
}

/// Description of one dispatch entering the [`OffloadScheduler`].
pub struct OffloadRequest<D: OffloadDevice> {
    pub model: OffloadModelKey,
    pub workload: D::Workload,
    pub priority: OffloadPriority,
    pub units: OffloadCostUnits,
    pub model_concurrency: ModelConcurrency,
    pub fallback_policy: FallbackPolicy,
    pub program_residency: ProgramResidency,
    pub residency: ResidencyTier,
    pub transfer_bytes: TransferBytes,
}

impl<D: OffloadDevice> Clone for OffloadRequest<D> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<D: OffloadDevice> Copy for OffloadRequest<D> {}

impl<D: OffloadDevice> fmt::Debug for OffloadRequest<D> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("OffloadRequest")
            .field("device", &D::NAME)
            .field("model", &self.model)
            .field("workload", &self.workload)
            .field("priority", &self.priority)
            .field("units", &self.units)
            .field("model_concurrency", &self.model_concurrency)
            .field("fallback_policy", &self.fallback_policy)
            .field("program_residency", &self.program_residency)
            .field("residency", &self.residency)
            .field("transfer_bytes", &self.transfer_bytes)
            .finish()
    }
}

impl<D: OffloadDevice> OffloadRequest<D> {
    /// Construct a request with normal priority, one cost unit, exclusive model
    /// access, warm residency, zero transfer bytes, device-local tier, and no fallback.
    pub const fn new(model: OffloadModelKey, workload: D::Workload) -> Self {
        Self {
            model,
            workload,
            priority: OffloadPriority::Normal,
            units: OffloadCostUnits::ONE,
            model_concurrency: ModelConcurrency::Exclusive,
            fallback_policy: FallbackPolicy::DeviceOnly,
            program_residency: ProgramResidency::Warm,
            residency: ResidencyTier::DeviceLocal,
            transfer_bytes: TransferBytes::ZERO,
        }
    }

    pub const fn with_priority(mut self, priority: OffloadPriority) -> Self {
        self.priority = priority;
        self
    }

    pub const fn with_units(mut self, units: OffloadCostUnits) -> Self {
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

    pub const fn with_residency(mut self, residency: ResidencyTier) -> Self {
        self.residency = residency;
        self
    }

    pub const fn with_transfer_bytes(mut self, transfer_bytes: TransferBytes) -> Self {
        self.transfer_bytes = transfer_bytes;
        self
    }
}

/// Decision returned to a caller after one or more scheduling ticks.
pub enum OffloadAssignment<D: OffloadDevice> {
    Device(OffloadGrant<D>),
    Fallback,
}

/// RAII lease for one active device dispatch slot. Dropping releases the slot,
/// records any started observation, and wakes waiting callers.
#[must_use = "dropping an OffloadGrant releases the device slot; scope device work with `grant.run(...)`"]
pub struct OffloadGrant<D: OffloadDevice> {
    inner: Arc<SchedulerInner<D>>,
    active_id: u64,
    shape: OffloadShape<D>,
    started: Instant,
    observing_since: Option<Instant>,
}

impl<D: OffloadDevice> OffloadGrant<D> {
    pub(crate) fn scheduler_inner(&self) -> &Arc<SchedulerInner<D>> {
        &self.inner
    }

    pub fn shape(&self) -> OffloadShape<D> {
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
        self.shape.program_residency = ProgramResidency::Warm;
        self.observing_since = Some(Instant::now());
    }

    /// Executes `f` while holding this grant, releasing the slot when `f` returns or unwinds.
    ///
    /// ```compile_fail
    /// use skippy_offload::{
    ///     OffloadAssignment, OffloadCostTerms, OffloadDevice, OffloadModelKey, OffloadRequest,
    ///     OffloadScheduler, OffloadSchedulerConfig, OffloadSlots, OffloadWorkload,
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
    /// let req = OffloadRequest::new(OffloadModelKey::from_name("m"), TestWorkload::Graph);
    /// if let Ok(OffloadAssignment::Device(grant)) = scheduler.schedule_blocking(req, None) {
    ///     grant.run(|_| ());
    ///     let _ = grant.elapsed();
    /// }
    /// ```
    pub fn run<R>(self, f: impl FnOnce(&Self) -> R) -> R {
        f(&self)
    }
}

impl<D: OffloadDevice> Drop for OffloadGrant<D> {
    fn drop(&mut self) {
        self.inner.complete(
            self.active_id,
            self.shape,
            self.observing_since.map(|start| start.elapsed()),
        );
    }
}

/// RAII lease for one anticipatory dispatch hint. Dropping or calling
/// [`Self::consume`] removes the hint and immediately wakes waiting callers.
pub struct OffloadHintGuard<D: OffloadDevice> {
    inner: Arc<SchedulerInner<D>>,
    id: HintId,
    active: bool,
}

impl<D: OffloadDevice> OffloadHintGuard<D> {
    pub const fn id(&self) -> HintId {
        self.id
    }

    pub fn consume(mut self) {
        if self.active {
            self.active = false;
            self.inner.cancel_hint(self.id);
        }
    }
}

impl<D: OffloadDevice> Drop for OffloadHintGuard<D> {
    fn drop(&mut self) {
        if self.active {
            self.active = false;
            self.inner.cancel_hint(self.id);
        }
    }
}

/// Point-in-time diagnostic view of an [`OffloadScheduler`].
#[derive(Clone, Debug)]
pub struct OffloadSchedulerSnapshot {
    pub device: &'static str,
    pub policy: &'static str,
    pub active: usize,
    pub waiting: usize,
    pub active_hints: usize,
    pub max_in_flight: usize,
    pub terms: Option<OffloadCostTerms>,
    pub telemetry: Vec<(&'static str, f64)>,
}

/// Lock-free point-in-time queue occupancy and ETA snapshot for an offload device.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct OffloadQueueEta {
    pub device_slots: Option<NonZeroUsize>,
    pub effective_model_slots: Option<NonZeroUsize>,
    pub active_dispatches: usize,
    pub queued_dispatches: usize,
    pub earliest_remaining: Option<Duration>,
    pub ewma_service_time: Option<Duration>,
}

struct ActiveEntry<D: OffloadDevice> {
    model: OffloadModelKey,
    workload: D::Workload,
    priority: OffloadPriority,
    units: OffloadCostUnits,
    started: Instant,
    model_concurrency: ModelConcurrency,
    program_residency: ProgramResidency,
    residency: ResidencyTier,
    transfer_bytes: TransferBytes,
}

struct PoolRegistration {
    id: NonZeroU64,
    capacity: NonZeroUsize,
    residency: ResidencyTier,
}

struct HintEntry<D: OffloadDevice> {
    hint: OffloadHint<D>,
    posted: Instant,
    expires_at: Instant,
}

struct WaiterSlot<D: OffloadDevice> {
    outcome: Mutex<Option<ResolvedGrant<D>>>,
    condvar: Condvar,
    #[cfg(feature = "async")]
    notify: tokio::sync::Notify,
}

impl<D: OffloadDevice> WaiterSlot<D> {
    fn new() -> Self {
        Self {
            outcome: Mutex::new(None),
            condvar: Condvar::new(),
            #[cfg(feature = "async")]
            notify: tokio::sync::Notify::new(),
        }
    }

    fn resolve(&self, grant: ResolvedGrant<D>) {
        if let Ok(mut slot) = self.outcome.lock() {
            *slot = Some(grant);
        }
    }

    fn take(&self) -> Option<ResolvedGrant<D>> {
        self.outcome.lock().ok().and_then(|mut slot| slot.take())
    }

    fn wake(&self) {
        self.condvar.notify_one();
        #[cfg(feature = "async")]
        self.notify.notify_waiters();
    }

    fn wait_timeout(&self, timeout: Duration) -> Result<(), OffloadScheduleError> {
        let guard = self
            .outcome
            .lock()
            .map_err(|_| OffloadScheduleError::LockPoisoned)?;
        if guard.is_some() {
            return Ok(());
        }
        let _ = self
            .condvar
            .wait_timeout(guard, timeout)
            .map_err(|_| OffloadScheduleError::LockPoisoned)?;
        Ok(())
    }
}

fn wake_waiters<D: OffloadDevice>(waiters: &[Arc<WaiterSlot<D>>]) {
    for slot in waiters {
        slot.wake();
    }
}

struct WaitingEntry<D: OffloadDevice> {
    request: OffloadRequest<D>,
    arrived: Instant,
    slot: Option<Arc<WaiterSlot<D>>>,
}

enum ResolvedGrant<D: OffloadDevice> {
    Device {
        active_id: u64,
        shape: OffloadShape<D>,
    },
    Fallback,
    Failed(OffloadScheduleError),
}

impl<D: OffloadDevice> ResolvedGrant<D> {
    fn into_assignment(
        self,
        inner: &Arc<SchedulerInner<D>>,
    ) -> Result<OffloadAssignment<D>, OffloadScheduleError> {
        match self {
            Self::Device { active_id, shape } => {
                let started = Instant::now();
                Ok(OffloadAssignment::Device(OffloadGrant {
                    inner: Arc::clone(inner),
                    active_id,
                    shape,
                    started,
                    observing_since: Some(started),
                }))
            }
            Self::Fallback => Ok(OffloadAssignment::Fallback),
            Self::Failed(error) => Err(error),
        }
    }
}

struct SchedulerState<D: OffloadDevice> {
    limits: OffloadLimits,
    policy: Box<dyn OffloadPolicy<D>>,
    cost: Box<dyn OffloadCostModel<D>>,
    shared_terms: Option<SharedCostTerms>,
    terms_version: u64,
    host_metrics: Box<dyn HostMetrics>,
    last_host_sample: HostSample,
    last_background_complete: Option<Instant>,
    ewma_service_ns: Option<f64>,
    next_id: u64,
    active: BTreeMap<u64, ActiveEntry<D>>,
    waiting: BTreeMap<u64, WaitingEntry<D>>,
    hints: BTreeMap<HintId, HintEntry<D>>,
    model_pools: HashMap<OffloadModelKey, Vec<PoolRegistration>>,
    immediate_resolved: HashMap<u64, ResolvedGrant<D>>,
}

#[derive(Clone, Copy)]
struct QueueEtaRaw {
    device_slots: usize,
    effective_model_slots: usize,
    active_dispatches: usize,
    queued_dispatches: usize,
    earliest_finish_offset_ns: u64,
    ewma_service_ns: u64,
}

#[repr(align(64))]
struct QueueEtaSeqLock {
    version: AtomicU64,
    device_slots: AtomicUsize,
    effective_model_slots: AtomicUsize,
    active_dispatches: AtomicUsize,
    queued_dispatches: AtomicUsize,
    earliest_finish_offset_ns: AtomicU64,
    ewma_service_ns: AtomicU64,
}

impl QueueEtaSeqLock {
    fn new(max_in_flight: usize, max_per_model: usize) -> Self {
        Self {
            version: AtomicU64::new(0),
            device_slots: AtomicUsize::new(max_in_flight),
            effective_model_slots: AtomicUsize::new(max_in_flight.min(max_per_model).max(1)),
            active_dispatches: AtomicUsize::new(0),
            queued_dispatches: AtomicUsize::new(0),
            earliest_finish_offset_ns: AtomicU64::new(0),
            ewma_service_ns: AtomicU64::new(0),
        }
    }

    fn write(&self, raw: QueueEtaRaw) {
        let v = self.version.load(Ordering::Relaxed);
        debug_assert_eq!(
            v & 1,
            0,
            "seqlock writer must be serialised by the scheduler mutex"
        );
        self.version.store(v.wrapping_add(1), Ordering::Relaxed);
        // Release fence pairs with reader's Acquire fence so no payload write
        // can appear before the odd version is visible.
        std::sync::atomic::fence(Ordering::Release);
        self.device_slots.store(raw.device_slots, Ordering::Relaxed);
        self.effective_model_slots
            .store(raw.effective_model_slots, Ordering::Relaxed);
        self.active_dispatches
            .store(raw.active_dispatches, Ordering::Relaxed);
        self.queued_dispatches
            .store(raw.queued_dispatches, Ordering::Relaxed);
        self.earliest_finish_offset_ns
            .store(raw.earliest_finish_offset_ns, Ordering::Relaxed);
        self.ewma_service_ns
            .store(raw.ewma_service_ns, Ordering::Relaxed);
        self.version.store(v.wrapping_add(2), Ordering::Release);
    }

    fn read(&self) -> QueueEtaRaw {
        loop {
            let v1 = self.version.load(Ordering::Acquire);
            if v1 & 1 != 0 {
                std::hint::spin_loop();
                continue;
            }
            let raw = QueueEtaRaw {
                device_slots: self.device_slots.load(Ordering::Relaxed),
                effective_model_slots: self.effective_model_slots.load(Ordering::Relaxed),
                active_dispatches: self.active_dispatches.load(Ordering::Relaxed),
                queued_dispatches: self.queued_dispatches.load(Ordering::Relaxed),
                earliest_finish_offset_ns: self.earliest_finish_offset_ns.load(Ordering::Relaxed),
                ewma_service_ns: self.ewma_service_ns.load(Ordering::Relaxed),
            };
            std::sync::atomic::fence(Ordering::Acquire);
            let v2 = self.version.load(Ordering::Relaxed);
            if v1 == v2 {
                return raw;
            }
            std::hint::spin_loop();
        }
    }
}

pub(crate) struct SchedulerInner<D: OffloadDevice> {
    state: Mutex<SchedulerState<D>>,
    epoch: Instant,
    queue_eta: QueueEtaSeqLock,
    has_waiters: AtomicBool,
}

impl<D: OffloadDevice> SchedulerInner<D> {
    fn lock_state(&self) -> Result<MutexGuard<'_, SchedulerState<D>>, OffloadScheduleError> {
        self.state
            .lock()
            .map_err(|_| OffloadScheduleError::LockPoisoned)
    }

    fn refresh_queue_eta(&self, state: &SchedulerState<D>) {
        let earliest_ns = state.earliest_finish_offset_ns(self.epoch);
        let ewma_ns = state
            .ewma_service_ns
            .filter(|ns| ns.is_finite() && *ns > 0.0)
            .map_or(0, |ns| ns.round().clamp(1.0, u64::MAX as f64) as u64);
        self.has_waiters
            .store(!state.waiting.is_empty(), Ordering::SeqCst);
        self.queue_eta.write(QueueEtaRaw {
            device_slots: state.limits.max_in_flight.get(),
            effective_model_slots: state.effective_model_slots(),
            active_dispatches: state.active.len(),
            queued_dispatches: state.waiting.len(),
            earliest_finish_offset_ns: earliest_ns,
            ewma_service_ns: ewma_ns,
        });
    }

    pub(crate) fn queue_eta_snapshot(&self) -> OffloadQueueEta {
        let raw = self.queue_eta.read();
        let earliest_remaining = (raw.earliest_finish_offset_ns != 0).then(|| {
            let now_ns = u64::try_from(
                Instant::now()
                    .saturating_duration_since(self.epoch)
                    .as_nanos(),
            )
            .unwrap_or(u64::MAX);
            Duration::from_nanos(raw.earliest_finish_offset_ns.saturating_sub(now_ns))
        });
        let ewma_service_time =
            (raw.ewma_service_ns != 0).then(|| Duration::from_nanos(raw.ewma_service_ns));
        OffloadQueueEta {
            device_slots: NonZeroUsize::new(raw.device_slots),
            effective_model_slots: NonZeroUsize::new(raw.effective_model_slots),
            active_dispatches: raw.active_dispatches,
            queued_dispatches: raw.queued_dispatches,
            earliest_remaining,
            ewma_service_time,
        }
    }

    pub(crate) fn register_pool(
        &self,
        model: OffloadModelKey,
        capacity: NonZeroUsize,
        residency: ResidencyTier,
    ) -> Result<NonZeroU64, OffloadScheduleError> {
        let mut state = self.lock_state()?;
        let pool_id = NonZeroU64::new(state.allocate_id()).expect("allocate_id yields non-zero");
        state
            .model_pools
            .entry(model)
            .or_default()
            .push(PoolRegistration {
                id: pool_id,
                capacity,
                residency,
            });
        self.refresh_queue_eta(&state);
        Ok(pool_id)
    }

    pub(crate) fn update_pool_residency(
        &self,
        model: OffloadModelKey,
        pool_id: NonZeroU64,
        residency: ResidencyTier,
    ) -> Result<(), OffloadScheduleError> {
        let woken = {
            let mut state = self.lock_state()?;
            if let Some(entries) = state.model_pools.get_mut(&model)
                && let Some(entry) = entries.iter_mut().find(|entry| entry.id == pool_id)
            {
                entry.residency = residency;
            }
            let woken = state.plan_tick();
            self.refresh_queue_eta(&state);
            woken
        };
        wake_waiters(&woken);
        Ok(())
    }

    pub(crate) fn unregister_pool(&self, model: OffloadModelKey, pool_id: NonZeroU64) {
        let woken = {
            let Ok(mut state) = self.state.lock() else {
                return;
            };
            if let Some(entries) = state.model_pools.get_mut(&model) {
                entries.retain(|entry| entry.id != pool_id);
                if entries.is_empty() {
                    state.model_pools.remove(&model);
                }
            }
            let woken = state.plan_tick();
            self.refresh_queue_eta(&state);
            woken
        };
        wake_waiters(&woken);
    }

    pub(crate) fn schedule_blocking(
        self: &Arc<Self>,
        request: OffloadRequest<D>,
        cancel: Option<&AtomicBool>,
    ) -> Result<OffloadAssignment<D>, OffloadScheduleError> {
        let mut guard = WaiterGuard::enqueue(Arc::clone(self), request)?;
        loop {
            if is_cancelled(cancel) {
                return Err(OffloadScheduleError::Cancelled);
            }
            if let Some(grant) = guard.take_resolved() {
                return grant.into_assignment(self);
            }
            let (outcome, woken, wait_timeout) = {
                let mut state = self.lock_state()?;
                if is_cancelled(cancel) {
                    (
                        Err(OffloadScheduleError::Cancelled),
                        Vec::new(),
                        WAIT_POLL_INTERVAL,
                    )
                } else if let Some(grant) = guard.take_resolved() {
                    (Ok(Some(grant)), Vec::new(), WAIT_POLL_INTERVAL)
                } else {
                    let woken = state.plan_tick();
                    self.refresh_queue_eta(&state);
                    if is_cancelled(cancel) {
                        (
                            Err(OffloadScheduleError::Cancelled),
                            woken,
                            WAIT_POLL_INTERVAL,
                        )
                    } else {
                        let own_grant = guard.take_resolved();
                        let wait_timeout = state.next_wake_timeout(Instant::now());
                        (Ok(own_grant), woken, wait_timeout)
                    }
                }
            };
            for slot in &woken {
                if !Arc::ptr_eq(slot, &guard.slot) {
                    slot.wake();
                }
            }
            if let Some(grant) = outcome? {
                return grant.into_assignment(self);
            }
            guard.slot.wait_timeout(wait_timeout)?;
        }
    }

    fn complete(&self, active_id: u64, shape: OffloadShape<D>, elapsed: Option<Duration>) {
        let woken = {
            let Ok(mut state) = self.state.lock() else {
                return;
            };
            if let Some(entry) = state.active.remove(&active_id) {
                if entry.priority == OffloadPriority::Background {
                    state.last_background_complete = Some(Instant::now());
                }
                if let Some(elapsed) = elapsed {
                    state.cost.observe(&shape, elapsed);
                    state.policy.observe(&shape, elapsed);
                    state.record_service_ewma(elapsed);
                }
            }
            let woken = state.plan_tick();
            self.refresh_queue_eta(&state);
            woken
        };
        wake_waiters(&woken);
    }

    fn cancel_hint(&self, id: HintId) {
        let woken = {
            let Ok(mut state) = self.state.lock() else {
                return;
            };
            if state.hints.remove(&id).is_some() {
                let woken = state.plan_tick();
                self.refresh_queue_eta(&state);
                woken
            } else {
                Vec::new()
            }
        };
        wake_waiters(&woken);
    }
}

/// Shared device work-unit scheduler coordinating independent models and worker pools.
pub struct OffloadScheduler<D: OffloadDevice> {
    inner: Arc<SchedulerInner<D>>,
}

impl<D: OffloadDevice> OffloadScheduler<D> {
    pub fn new(config: OffloadSchedulerConfig<D>) -> Arc<Self> {
        let epoch = Instant::now();
        let max_in_flight = config.limits.max_in_flight.get();
        let max_per_model = config.limits.max_per_model.get();
        Arc::new(Self {
            inner: Arc::new(SchedulerInner {
                state: Mutex::new(SchedulerState {
                    limits: config.limits,
                    policy: config.policy,
                    cost: config.cost,
                    shared_terms: config.shared_terms,
                    terms_version: 0,
                    host_metrics: config.host_metrics,
                    last_host_sample: HostSample::default(),
                    last_background_complete: None,
                    ewma_service_ns: None,
                    next_id: 1,
                    active: BTreeMap::new(),
                    waiting: BTreeMap::new(),
                    hints: BTreeMap::new(),
                    model_pools: HashMap::new(),
                    immediate_resolved: HashMap::new(),
                }),
                epoch,
                queue_eta: QueueEtaSeqLock::new(max_in_flight, max_per_model),
                has_waiters: AtomicBool::new(false),
            }),
        })
    }

    /// Creates a fixed-capacity lock-free resource pool bound to `model_key`
    /// on this scheduler with `ResidencyTier::DeviceLocal` backing residency.
    pub fn pool<R: Send>(
        &self,
        model_key: OffloadModelKey,
        resources: Vec<R>,
    ) -> Result<OffloadPool<D, R>, OffloadPoolError> {
        self.pool_with_residency(model_key, ResidencyTier::DeviceLocal, resources)
    }

    /// Creates a fixed-capacity lock-free resource pool bound to `model_key`
    /// with an explicit backing [`ResidencyTier`], exposing capacity and
    /// tier-fit to policies before dispatch.
    pub fn pool_with_residency<R: Send>(
        &self,
        model_key: OffloadModelKey,
        residency: ResidencyTier,
        resources: Vec<R>,
    ) -> Result<OffloadPool<D, R>, OffloadPoolError> {
        OffloadPool::register(Arc::clone(&self.inner), model_key, residency, resources)
    }

    /// Post an anticipatory dispatch hint. Dropping the returned guard (or
    /// letting its [`HintTtl`] elapse) removes the reservation automatically.
    pub fn post_hint(
        &self,
        hint: OffloadHint<D>,
    ) -> Result<OffloadHintGuard<D>, OffloadScheduleError> {
        let id = {
            let mut state = self.inner.lock_state()?;
            let now = Instant::now();
            state.prune_expired_hints(now);
            let id = HintId::new(
                NonZeroU64::new(state.allocate_id()).expect("allocate_id yields non-zero"),
            );
            let expires_at = now
                .checked_add(hint.ttl.get())
                .unwrap_or_else(|| now + Duration::from_secs(86_400));
            state.hints.insert(
                id,
                HintEntry {
                    hint,
                    posted: now,
                    expires_at,
                },
            );
            id
        };
        Ok(OffloadHintGuard {
            inner: Arc::clone(&self.inner),
            id,
            active: true,
        })
    }

    /// Predicted remaining duration for an active dispatch of `model`, or
    /// `None` if `model` has no active dispatches.
    pub fn predicted_completion_eta(&self, model: OffloadModelKey) -> Option<Duration> {
        let state = self.inner.state.lock().ok()?;
        state.predicted_eta_for(Some(model), Instant::now())
    }

    /// Predicted remaining duration until all currently active dispatches
    /// finish, or `None` if the device is idle.
    pub fn predicted_device_drain_eta(&self) -> Option<Duration> {
        let state = self.inner.state.lock().ok()?;
        state.predicted_eta_for(None, Instant::now())
    }

    /// Lock-free point-in-time queue occupancy and ETA snapshot.
    pub fn queue_eta_snapshot(&self) -> OffloadQueueEta {
        self.inner.queue_eta_snapshot()
    }

    /// Replace the live [`HostMetrics`] source at runtime and immediately
    /// re-evaluate waiting dispatches.
    pub fn set_host_metrics(
        &self,
        host_metrics: Box<dyn HostMetrics>,
    ) -> Result<(), OffloadScheduleError> {
        let woken = {
            let mut state = self.inner.lock_state()?;
            state.host_metrics = host_metrics;
            state.refresh_external_sources();
            let woken = state.plan_tick();
            self.inner.refresh_queue_eta(&state);
            woken
        };
        wake_waiters(&woken);
        Ok(())
    }

    /// Most recent host telemetry sample observed by [`set_host_metrics`] or a
    /// scheduling tick.
    pub fn last_host_sample(&self) -> Option<HostSample> {
        self.inner
            .state
            .lock()
            .ok()
            .map(|state| state.last_host_sample)
    }

    /// Re-sample host telemetry and wake queued waiters when host activity
    /// (such as [`PrimaryDeviceActivity`]) transitions. Lock-free no-op when
    /// no waiters are queued.
    pub fn notify_host_activity_changed(&self) {
        if !self.inner.has_waiters.load(Ordering::SeqCst) {
            return;
        }
        let woken = {
            let Ok(mut state) = self.inner.state.lock() else {
                return;
            };
            if state.waiting.is_empty() {
                self.inner.has_waiters.store(false, Ordering::SeqCst);
                return;
            }
            let woken = state.plan_tick();
            self.inner.refresh_queue_eta(&state);
            woken
        };
        wake_waiters(&woken);
    }

    /// Run a single non-blocking scheduling tick for `request`.
    ///
    /// Returns `Ok(None)` when the request is held by current occupancy or policy
    /// bounds and is not routed to fallback.
    pub fn try_schedule_sync(
        &self,
        request: OffloadRequest<D>,
    ) -> Result<Option<OffloadAssignment<D>>, OffloadScheduleError> {
        let (outcome, woken) = {
            let mut state = self.inner.lock_state()?;
            let order = state.enqueue(request, Instant::now(), None);
            let woken = state.plan_tick();
            let resolved = state.immediate_resolved.remove(&order);
            if resolved.is_none() {
                state.waiting.remove(&order);
            }
            self.inner.refresh_queue_eta(&state);
            (resolved, woken)
        };
        wake_waiters(&woken);
        outcome
            .map(|grant| grant.into_assignment(&self.inner))
            .transpose()
    }

    /// Wait synchronously until the configured [`OffloadPolicy`] admits `request`
    /// onto a device slot (or routes it to fallback).
    pub fn schedule_blocking(
        &self,
        request: OffloadRequest<D>,
        cancel: Option<&AtomicBool>,
    ) -> Result<OffloadAssignment<D>, OffloadScheduleError> {
        self.inner.schedule_blocking(request, cancel)
    }

    /// Wait asynchronously until the configured [`OffloadPolicy`] admits `request`
    /// onto a device slot (or routes it to fallback). Dropping the future removes
    /// the queued entry without leaking slots.
    #[cfg(feature = "async")]
    pub async fn schedule_async(
        &self,
        request: OffloadRequest<D>,
        cancel: Option<&AtomicBool>,
    ) -> Result<OffloadAssignment<D>, OffloadScheduleError> {
        let mut guard = WaiterGuard::enqueue(Arc::clone(&self.inner), request)?;
        let slot = Arc::clone(&guard.slot);
        loop {
            if is_cancelled(cancel) {
                return Err(OffloadScheduleError::Cancelled);
            }
            if let Some(grant) = guard.take_resolved() {
                return grant.into_assignment(&self.inner);
            }
            let notified = slot.notify.notified();
            tokio::pin!(notified);
            notified.as_mut().enable();

            let (maybe_assignment, wait_timeout) = guard.try_take_or_tick(cancel)?;
            if let Some(assignment) = maybe_assignment {
                return Ok(assignment);
            }

            let _ = tokio::time::timeout(wait_timeout, notified).await;
        }
    }

    /// Reserve up to `max_workers - 1` extra non-exclusive device worker slots
    /// for parallel batch work and partition `costs` across
    /// `1 + extra_grants.len()` workers using [`OffloadCostModel`] durations
    /// and [`assign_workers`].
    ///
    /// Worker 0 executes under the caller's existing device slot, so this never
    /// deadlocks even when `max_in_flight == 1`. The extra grants reserve slots
    /// immediately; start their observations after worker setup.
    pub fn plan_batches(
        &self,
        model: OffloadModelKey,
        workload: D::Workload,
        costs: &[f32],
        max_workers: usize,
        program_residency: ProgramResidency,
    ) -> (Vec<OffloadGrant<D>>, Vec<Vec<usize>>) {
        let max_workers = max_workers.min(costs.len()).max(1);
        let Ok(mut state) = self.inner.state.lock() else {
            return (Vec::new(), vec![(0..costs.len()).collect()]);
        };
        state.refresh_external_sources();
        let predicted = state.predict_batch_costs(model, workload, costs, program_residency);
        let (mut extra_grants, woken) = state.reserve_extra_workers(
            &self.inner,
            model,
            workload,
            costs,
            max_workers.saturating_sub(1),
            program_residency,
        );
        let workers = NonZeroUsize::new(1 + extra_grants.len()).unwrap_or(NonZeroUsize::MIN);
        let batches = assign_workers(&predicted, workers);
        for (grant, batch) in extra_grants.iter_mut().zip(batches.iter().skip(1)) {
            let units = batch
                .iter()
                .map(|&index| batch_cost_units(costs[index]).get())
                .sum();
            let units = OffloadCostUnits::new(units).unwrap_or(OffloadCostUnits::ONE);
            grant.shape.units = units;
            if let Some(active) = state.active.get_mut(&grant.active_id) {
                active.units = units;
            }
        }
        self.inner.refresh_queue_eta(&state);
        drop(state);
        wake_waiters(&woken);
        (extra_grants, batches)
    }

    pub fn snapshot(&self) -> OffloadSchedulerSnapshot {
        let Ok(state) = self.inner.state.lock() else {
            return OffloadSchedulerSnapshot {
                device: D::NAME,
                policy: "unavailable",
                active: 0,
                waiting: 0,
                active_hints: 0,
                max_in_flight: 0,
                terms: None,
                telemetry: Vec::new(),
            };
        };
        let now = Instant::now();
        let active_hints = state
            .hints
            .values()
            .filter(|entry| entry.expires_at > now)
            .count();
        OffloadSchedulerSnapshot {
            device: D::NAME,
            policy: state.policy.name(),
            active: state.active.len(),
            waiting: state.waiting.len(),
            active_hints,
            max_in_flight: state.limits.max_in_flight.get(),
            terms: state.cost.terms(),
            telemetry: state.policy.telemetry(),
        }
    }
}

fn is_cancelled(cancel: Option<&AtomicBool>) -> bool {
    cancel.is_some_and(|flag| flag.load(Ordering::Relaxed))
}

struct WaiterGuard<D: OffloadDevice> {
    inner: Arc<SchedulerInner<D>>,
    order: u64,
    slot: Arc<WaiterSlot<D>>,
    completed: bool,
}

impl<D: OffloadDevice> WaiterGuard<D> {
    fn enqueue(
        inner: Arc<SchedulerInner<D>>,
        request: OffloadRequest<D>,
    ) -> Result<Self, OffloadScheduleError> {
        let slot = Arc::new(WaiterSlot::new());
        let order = {
            let mut state = inner.lock_state()?;
            let order = state.enqueue(request, Instant::now(), Some(Arc::clone(&slot)));
            inner.refresh_queue_eta(&state);
            order
        };
        Ok(Self {
            inner,
            order,
            slot,
            completed: false,
        })
    }

    fn take_resolved(&mut self) -> Option<ResolvedGrant<D>> {
        let grant = self.slot.take()?;
        self.completed = true;
        Some(grant)
    }

    #[cfg(feature = "async")]
    fn try_take_or_tick(
        &mut self,
        cancel: Option<&AtomicBool>,
    ) -> Result<(Option<OffloadAssignment<D>>, Duration), OffloadScheduleError> {
        let (outcome, woken, wait_timeout) = {
            let mut state = self.inner.lock_state()?;
            if is_cancelled(cancel) {
                (
                    Err(OffloadScheduleError::Cancelled),
                    Vec::new(),
                    WAIT_POLL_INTERVAL,
                )
            } else if let Some(grant) = self.slot.take() {
                (Ok(Some(grant)), Vec::new(), WAIT_POLL_INTERVAL)
            } else {
                let woken = state.plan_tick();
                self.inner.refresh_queue_eta(&state);
                if is_cancelled(cancel) {
                    (
                        Err(OffloadScheduleError::Cancelled),
                        woken,
                        WAIT_POLL_INTERVAL,
                    )
                } else {
                    let resolved = self.slot.take();
                    let wait_timeout = state.next_wake_timeout(Instant::now());
                    (Ok(resolved), woken, wait_timeout)
                }
            }
        };
        for slot in &woken {
            if !Arc::ptr_eq(slot, &self.slot) {
                slot.wake();
            }
        }
        let Some(grant) = outcome? else {
            return Ok((None, wait_timeout));
        };
        self.completed = true;
        grant
            .into_assignment(&self.inner)
            .map(|assignment| (Some(assignment), wait_timeout))
    }
}

impl<D: OffloadDevice> Drop for WaiterGuard<D> {
    fn drop(&mut self) {
        if self.completed {
            return;
        }
        let woken = {
            let Ok(mut state) = self.inner.state.lock() else {
                return;
            };
            state.waiting.remove(&self.order);
            if let Some(ResolvedGrant::Device { active_id, .. }) = self.slot.take() {
                state.active.remove(&active_id);
            }
            let woken = state.plan_tick();
            self.inner.refresh_queue_eta(&state);
            woken
        };
        wake_waiters(&woken);
    }
}

fn batch_cost_units(raw: f32) -> OffloadCostUnits {
    let value = f64::from(raw);
    let clamped = if value.is_finite() {
        value.max(0.1)
    } else {
        1.0
    };
    OffloadCostUnits::new(clamped).unwrap_or(OffloadCostUnits::ONE)
}

impl<D: OffloadDevice> SchedulerState<D> {
    fn allocate_id(&mut self) -> u64 {
        let id = self.next_id;
        self.next_id = self.next_id.wrapping_add(1).max(1);
        id
    }

    fn enqueue(
        &mut self,
        request: OffloadRequest<D>,
        arrived: Instant,
        slot: Option<Arc<WaiterSlot<D>>>,
    ) -> u64 {
        let order = self.allocate_id();
        self.waiting.insert(
            order,
            WaitingEntry {
                request,
                arrived,
                slot,
            },
        );
        order
    }

    fn refresh_external_sources(&mut self) {
        if let Some(published) = self.shared_terms.as_ref().and_then(SharedCostTerms::read)
            && published.version != self.terms_version
        {
            if published.terms.durations_representable() {
                self.cost.set_terms(published.terms);
            }
            self.terms_version = published.version;
        }
        let sample = self.host_metrics.sample();
        self.last_host_sample = sample;
        self.cost.note_host(&sample);
    }

    fn prune_expired_hints(&mut self, now: Instant) -> bool {
        let before = self.hints.len();
        self.hints.retain(|_, entry| entry.expires_at > now);
        self.hints.len() != before
    }

    fn next_wake_timeout(&self, now: Instant) -> Duration {
        if self.waiting.is_empty() {
            return WAIT_POLL_INTERVAL;
        }
        let mut timeout = WAIT_POLL_INTERVAL;
        if let Some(soonest) = self
            .hints
            .values()
            .filter(|entry| entry.expires_at > now)
            .map(|entry| {
                entry
                    .expires_at
                    .saturating_duration_since(now)
                    .max(Duration::from_millis(1))
            })
            .min()
        {
            timeout = timeout.min(soonest);
        }
        if self.last_host_sample.primary_activity.is_busy() {
            timeout = timeout.min(Duration::from_millis(10));
        }
        let deadlines = self.policy.wake_deadlines();
        for entry in self.waiting.values() {
            let waited = now.saturating_duration_since(entry.arrived);
            if entry.request.fallback_policy.allows_fallback()
                && let Some(fallback_wait) = deadlines.fallback_wait
                && waited < fallback_wait
            {
                timeout = timeout.min(
                    fallback_wait
                        .saturating_sub(waited)
                        .max(Duration::from_millis(1)),
                );
            }
            if let Some(max_wait) = deadlines.max_wait
                && waited < max_wait
            {
                timeout = timeout.min(
                    max_wait
                        .saturating_sub(waited)
                        .max(Duration::from_millis(1)),
                );
            }
        }
        if let Some(gap) = deadlines.background_gap
            && let Some(last_bg) = self.last_background_complete
            && self
                .waiting
                .values()
                .any(|entry| entry.request.priority == OffloadPriority::Background)
        {
            let since = now.saturating_duration_since(last_bg);
            if since < gap {
                timeout = timeout.min(gap.saturating_sub(since).max(Duration::from_millis(1)));
            }
        }
        timeout
    }

    fn record_service_ewma(&mut self, elapsed: Duration) {
        const EWMA_ALPHA: f64 = 0.25;
        let elapsed_ns = elapsed.as_secs_f64() * 1_000_000_000.0;
        if !elapsed_ns.is_finite() || elapsed_ns <= 0.0 {
            return;
        }
        self.ewma_service_ns = Some(match self.ewma_service_ns {
            Some(prev) => prev * (1.0 - EWMA_ALPHA) + elapsed_ns * EWMA_ALPHA,
            None => elapsed_ns,
        });
    }

    fn predict_active_duration(
        &self,
        entry: &ActiveEntry<D>,
        total_conc: NonZeroUsize,
    ) -> Duration {
        let shape = OffloadShape::at_concurrency(
            entry.workload,
            entry.units,
            total_conc,
            entry.program_residency,
        )
        .with_model(entry.model)
        .with_transfer_bytes(entry.transfer_bytes)
        .with_residency(entry.residency);
        self.cost.predict(&shape)
    }

    fn earliest_finish_offset_ns(&self, epoch: Instant) -> u64 {
        if self.active.is_empty() {
            return 0;
        }
        let total_conc = NonZeroUsize::new(self.active.len().max(1)).unwrap();
        self.active
            .values()
            .map(|entry| {
                let predicted = self.predict_active_duration(entry, total_conc);
                let finish_at = entry
                    .started
                    .checked_add(predicted)
                    .unwrap_or(entry.started);
                finish_at.saturating_duration_since(epoch)
            })
            .min()
            .map_or(0, |offset| {
                u64::try_from(offset.as_nanos()).unwrap_or(u64::MAX).max(1)
            })
    }

    fn predicted_eta_for(&self, model: Option<OffloadModelKey>, now: Instant) -> Option<Duration> {
        let total_conc = NonZeroUsize::new(self.active.len().max(1)).unwrap();
        let etas = self
            .active
            .values()
            .filter(|entry| model.is_none_or(|target| entry.model == target))
            .map(|entry| {
                let predicted = self.predict_active_duration(entry, total_conc);
                predicted.saturating_sub(now.saturating_duration_since(entry.started))
            });
        if model.is_some() {
            etas.min()
        } else {
            etas.max()
        }
    }

    fn predict_batch_costs(
        &self,
        model: OffloadModelKey,
        workload: D::Workload,
        costs: &[f32],
        program_residency: ProgramResidency,
    ) -> Vec<Duration> {
        costs
            .iter()
            .map(|&raw| {
                self.cost.predict(
                    &OffloadShape::solo(workload, batch_cost_units(raw), program_residency)
                        .with_model(model),
                )
            })
            .collect()
    }

    fn effective_max_per_model(&self, model: OffloadModelKey) -> usize {
        let pool_cap = self
            .model_pools
            .get(&model)
            .and_then(|entries| entries.iter().map(|entry| entry.capacity).min());
        pool_cap.map_or(self.limits.max_per_model.get(), |cap| {
            cap.get().min(self.limits.max_per_model.get())
        })
    }

    fn effective_model_slots(&self) -> usize {
        let max_in_flight = self.limits.max_in_flight.get();
        let active_or_waiting_cap = self
            .active
            .values()
            .map(|entry| (entry.model, entry.model_concurrency))
            .chain(
                self.waiting
                    .values()
                    .map(|entry| (entry.request.model, entry.request.model_concurrency)),
            )
            .map(|(model, concurrency)| match concurrency {
                ModelConcurrency::Exclusive => 1,
                ModelConcurrency::Shared => self.effective_max_per_model(model).min(max_in_flight),
            })
            .min();
        if let Some(cap) = active_or_waiting_cap {
            return cap.max(1);
        }
        let pool_cap = self
            .model_pools
            .keys()
            .map(|&model| self.effective_max_per_model(model))
            .min();
        pool_cap
            .unwrap_or(self.limits.max_per_model.get())
            .min(max_in_flight)
            .max(1)
    }

    fn pool_residency(&self, model: OffloadModelKey) -> Option<ResidencyTier> {
        self.model_pools
            .get(&model)
            .and_then(|entries| entries.iter().map(|entry| entry.residency).max())
    }

    fn model_pools(&self) -> Vec<ModelPoolInfo> {
        self.model_pools
            .iter()
            .filter_map(|(&model, entries)| {
                let capacity = entries.iter().map(|entry| entry.capacity).min()?;
                let residency = entries
                    .iter()
                    .map(|entry| entry.residency)
                    .max()
                    .unwrap_or_default();
                Some(ModelPoolInfo {
                    model,
                    capacity,
                    residency,
                })
            })
            .collect()
    }

    fn reserve_extra_workers(
        &mut self,
        inner: &Arc<SchedulerInner<D>>,
        model: OffloadModelKey,
        workload: D::Workload,
        costs: &[f32],
        wanted_extra: usize,
        program_residency: ProgramResidency,
    ) -> (Vec<OffloadGrant<D>>, Vec<Arc<WaiterSlot<D>>>) {
        let active_for_model = self
            .active
            .values()
            .filter(|entry| entry.model == model)
            .count();
        let remaining_for_model = self
            .effective_max_per_model(model)
            .saturating_sub(active_for_model);
        let available = self
            .limits
            .max_in_flight
            .get()
            .saturating_sub(self.active.len())
            .min(remaining_for_model)
            .min(wanted_extra);
        if available == 0 {
            return (Vec::new(), Vec::new());
        }
        let mean_units = if costs.is_empty() {
            OffloadCostUnits::ONE
        } else {
            let sum: f64 = costs.iter().map(|&raw| batch_cost_units(raw).get()).sum();
            OffloadCostUnits::new((sum / costs.len() as f64).max(0.1))
                .unwrap_or(OffloadCostUnits::ONE)
        };
        let now = Instant::now();
        let request = OffloadRequest::new(model, workload)
            .with_units(mean_units)
            .with_model_concurrency(ModelConcurrency::Shared)
            .with_program_residency(program_residency);
        let orders: Vec<u64> = (0..available)
            .map(|_| self.enqueue(request, now, None))
            .collect();
        let woken = self.plan_tick();

        let mut extra_grants = Vec::new();
        for order in orders {
            match self.immediate_resolved.remove(&order) {
                Some(ResolvedGrant::Device { active_id, shape }) => {
                    extra_grants.push(OffloadGrant {
                        inner: Arc::clone(inner),
                        active_id,
                        shape,
                        started: now,
                        observing_since: None,
                    });
                }
                Some(ResolvedGrant::Fallback | ResolvedGrant::Failed(_)) => {}
                None => {
                    self.waiting.remove(&order);
                }
            }
        }
        (extra_grants, woken)
    }

    fn plan_tick(&mut self) -> Vec<Arc<WaiterSlot<D>>> {
        let now = Instant::now();
        self.prune_expired_hints(now);
        if self.waiting.is_empty() {
            return Vec::new();
        }
        self.refresh_external_sources();
        let (active_view, waiting_orders, waiting_view, upcoming_view) =
            self.build_view_inputs(now);
        let model_pools = self.model_pools();
        let since_bg = self
            .last_background_complete
            .map(|at| now.saturating_duration_since(at));
        let view = match OffloadView::new(&active_view, &waiting_view, self.limits) {
            Ok(view) => view
                .with_upcoming(&upcoming_view)
                .with_model_pools(&model_pools)
                .with_host(self.last_host_sample)
                .with_since_last_background_complete(since_bg),
            Err(error) => return self.fail_waiting(OffloadScheduleError::InvalidView(error)),
        };
        let decision = match self.policy.plan(&view, self.cost.as_ref()) {
            Ok(decision) => decision,
            Err(error) => return self.fail_waiting(OffloadScheduleError::PlanFailed(error)),
        };
        if let Err(error) = decision.plan.validate_for(&view) {
            return self.fail_waiting(OffloadScheduleError::PlanFailed(error));
        }
        self.apply_decision(&waiting_orders, decision, now)
    }

    fn fail_waiting(&mut self, error: OffloadScheduleError) -> Vec<Arc<WaiterSlot<D>>> {
        if self.waiting.is_empty() {
            return Vec::new();
        }
        let mut woken = Vec::new();
        for (order, entry) in std::mem::take(&mut self.waiting) {
            let grant = ResolvedGrant::Failed(error);
            if let Some(slot) = entry.slot {
                slot.resolve(grant);
                woken.push(slot);
            } else {
                self.immediate_resolved.insert(order, grant);
            }
        }
        woken
    }

    #[allow(clippy::type_complexity)]
    fn build_view_inputs(
        &self,
        now: Instant,
    ) -> (
        Vec<ActiveDispatch<D>>,
        Vec<u64>,
        Vec<WaitingDispatch<D>>,
        Vec<UpcomingDispatch<D>>,
    ) {
        let active_view = self
            .active
            .values()
            .map(|entry| ActiveDispatch {
                model: entry.model,
                workload: entry.workload,
                units: entry.units,
                elapsed: now.saturating_duration_since(entry.started),
                model_concurrency: entry.model_concurrency,
                residency: entry.residency,
                transfer_bytes: entry.transfer_bytes,
            })
            .collect();
        let mut waiting_orders = Vec::with_capacity(self.waiting.len());
        let mut waiting_view = Vec::with_capacity(self.waiting.len());
        for (&order, entry) in &self.waiting {
            let residency = self
                .pool_residency(entry.request.model)
                .map_or(entry.request.residency, |tier| {
                    tier.max(entry.request.residency)
                });
            waiting_orders.push(order);
            waiting_view.push(WaitingDispatch {
                order,
                model: entry.request.model,
                workload: entry.request.workload,
                priority: entry.request.priority,
                units: entry.request.units,
                waited: now.saturating_duration_since(entry.arrived),
                model_concurrency: entry.request.model_concurrency,
                fallback_policy: entry.request.fallback_policy,
                program_residency: entry.request.program_residency,
                residency,
                transfer_bytes: entry.request.transfer_bytes,
            });
        }
        let upcoming_view = self
            .hints
            .iter()
            .filter(|(_, entry)| entry.expires_at > now)
            .map(|(&id, entry)| {
                let target_arrival = entry
                    .posted
                    .checked_add(entry.hint.eta.get())
                    .unwrap_or(entry.expires_at);
                let residency = self
                    .pool_residency(entry.hint.model)
                    .map_or(entry.hint.residency, |tier| tier.max(entry.hint.residency));
                UpcomingDispatch {
                    id,
                    model: entry.hint.model,
                    workload: entry.hint.workload,
                    priority: entry.hint.priority,
                    units: entry.hint.units,
                    remaining_eta: target_arrival.saturating_duration_since(now),
                    model_concurrency: entry.hint.model_concurrency,
                    program_residency: entry.hint.program_residency,
                    residency,
                    transfer_bytes: entry.hint.transfer_bytes,
                }
            })
            .collect();
        (active_view, waiting_orders, waiting_view, upcoming_view)
    }

    fn apply_decision(
        &mut self,
        waiting_orders: &[u64],
        decision: OffloadDecision,
        now: Instant,
    ) -> Vec<Arc<WaiterSlot<D>>> {
        if decision.plan.dispatches().is_empty() {
            return Vec::new();
        }
        let total_conc = NonZeroUsize::new(self.active.len() + decision.plan.device_count())
            .unwrap_or(NonZeroUsize::MIN);
        let mut woken = Vec::with_capacity(decision.plan.dispatches().len());
        for planned in decision.plan.dispatches() {
            let order = waiting_orders[planned.waiting];
            let Some(entry) = self.waiting.remove(&order) else {
                continue;
            };
            let grant = match planned.target {
                OffloadTarget::Fallback => ResolvedGrant::Fallback,
                OffloadTarget::Device => {
                    let active_id = self.allocate_id();
                    let residency = self
                        .pool_residency(entry.request.model)
                        .map_or(entry.request.residency, |tier| {
                            tier.max(entry.request.residency)
                        });
                    let shape = OffloadShape::at_concurrency(
                        entry.request.workload,
                        entry.request.units,
                        total_conc,
                        entry.request.program_residency,
                    )
                    .with_model(entry.request.model)
                    .with_transfer_bytes(entry.request.transfer_bytes)
                    .with_residency(residency);
                    self.active.insert(
                        active_id,
                        ActiveEntry {
                            model: entry.request.model,
                            workload: entry.request.workload,
                            priority: entry.request.priority,
                            units: entry.request.units,
                            started: now,
                            model_concurrency: entry.request.model_concurrency,
                            program_residency: entry.request.program_residency,
                            residency,
                            transfer_bytes: entry.request.transfer_bytes,
                        },
                    );
                    ResolvedGrant::Device { active_id, shape }
                }
            };
            if let Some(slot) = entry.slot {
                slot.resolve(grant);
                woken.push(slot);
            } else {
                self.immediate_resolved.insert(order, grant);
            }
        }
        woken
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::device::OffloadWorkload;
    use crate::plan::{OffloadDecision, OffloadHeld, OffloadHoldReason, OffloadPlan};
    use std::num::NonZeroU32;
    use std::thread;

    #[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
    enum MockWorkload {
        Graph,
        Batch,
        Sequence,
    }

    impl OffloadWorkload for MockWorkload {
        fn as_str(self) -> &'static str {
            match self {
                Self::Graph => "graph",
                Self::Batch => "batch",
                Self::Sequence => "sequence",
            }
        }

        fn is_sequence(self) -> bool {
            matches!(self, Self::Sequence)
        }
    }

    struct MockDevice;

    impl OffloadDevice for MockDevice {
        type Workload = MockWorkload;
        const NAME: &'static str = "mock";
        const DEFAULT_COST_TERMS: OffloadCostTerms = OffloadCostTerms::GENERIC_DEFAULT;
        const DEFAULT_SLOTS: OffloadSlots = OffloadSlots::DEFAULT;
    }

    fn test_scheduler(slots: usize) -> Arc<OffloadScheduler<MockDevice>> {
        OffloadScheduler::new(OffloadSchedulerConfig {
            limits: OffloadLimits {
                max_in_flight: OffloadSlots::new(NonZeroUsize::new(slots).unwrap()),
                max_batch_pick: NonZeroUsize::new(slots).unwrap(),
                max_per_model: NonZeroUsize::new(slots).unwrap(),
            },
            policy: Box::new(LatencyBoundedPolicy::new(LatencyBoundedParams {
                contention_cap: ContentionCap::from_millis(NonZeroU32::new(50).unwrap()),
                max_wait: MaxWait::DEFAULT,
                fallback_wait: FallbackWait::IMMEDIATE,
                ..LatencyBoundedParams::default()
            })),
            ..OffloadSchedulerConfig::default()
        })
    }

    #[test]
    fn blocking_enforces_cross_model_slot_limit_and_observes_completion() {
        let scheduler = test_scheduler(1);
        let first = match scheduler
            .schedule_blocking(
                OffloadRequest::new(OffloadModelKey::from_name("m1"), MockWorkload::Graph)
                    .with_units(OffloadCostUnits::new(6.0).unwrap()),
                None,
            )
            .unwrap()
        {
            OffloadAssignment::Device(grant) => grant,
            OffloadAssignment::Fallback => panic!("expected device grant"),
        };
        assert_eq!(scheduler.snapshot().active, 1);

        let scheduler_wait = Arc::clone(&scheduler);
        let waiter = thread::spawn(move || {
            scheduler_wait.schedule_blocking(
                OffloadRequest::new(OffloadModelKey::from_name("m2"), MockWorkload::Graph)
                    .with_priority(OffloadPriority::Interactive),
                None,
            )
        });
        while scheduler.snapshot().waiting == 0 {
            thread::sleep(Duration::from_millis(2));
        }
        drop(first);

        let second = waiter.join().unwrap().unwrap();
        assert!(matches!(second, OffloadAssignment::Device(_)));
        drop(second);

        let snap = scheduler.snapshot();
        assert_eq!(snap.device, "mock");
        assert_eq!(snap.active, 0);
        assert_eq!(snap.waiting, 0);
        assert!(snap.terms.is_some());
    }

    #[test]
    fn blocking_cancelled_waiter_releases_queue_without_leaking_slots() {
        let scheduler = test_scheduler(1);
        let held = scheduler
            .schedule_blocking(
                OffloadRequest::new(OffloadModelKey::from_name("m1"), MockWorkload::Graph),
                None,
            )
            .unwrap();
        let cancel = AtomicBool::new(true);
        let cancelled = scheduler.schedule_blocking(
            OffloadRequest::new(OffloadModelKey::from_name("m2"), MockWorkload::Graph),
            Some(&cancel),
        );
        assert_eq!(cancelled.err(), Some(OffloadScheduleError::Cancelled));
        assert_eq!(scheduler.snapshot().waiting, 0);
        drop(held);
        assert_eq!(scheduler.snapshot().active, 0);
    }

    #[test]
    fn try_schedule_sync_distinguishes_held_from_fallback() {
        let scheduler = test_scheduler(1);
        let strict_req = OffloadRequest::new(OffloadModelKey::from_name("m1"), MockWorkload::Graph);
        let fallback_req =
            OffloadRequest::new(OffloadModelKey::from_name("m2"), MockWorkload::Sequence)
                .with_units(OffloadCostUnits::new(5.0).unwrap())
                .with_fallback_policy(FallbackPolicy::CpuFallback);

        let first = scheduler.try_schedule_sync(strict_req).unwrap();
        assert!(matches!(first, Some(OffloadAssignment::Device(_))));

        assert!(scheduler.try_schedule_sync(strict_req).unwrap().is_none());
        assert_eq!(scheduler.snapshot().waiting, 0);

        let shed = scheduler.try_schedule_sync(fallback_req).unwrap();
        assert!(matches!(shed, Some(OffloadAssignment::Fallback)));

        drop(first);
        let third = scheduler.try_schedule_sync(strict_req).unwrap();
        assert!(matches!(third, Some(OffloadAssignment::Device(_))));
    }

    #[test]
    fn plan_batches_respects_remaining_slots_and_balances_work() {
        let scheduler = test_scheduler(3);
        let primary = scheduler
            .try_schedule_sync(OffloadRequest::new(
                OffloadModelKey::from_name("primary"),
                MockWorkload::Graph,
            ))
            .unwrap();
        assert!(matches!(primary, Some(OffloadAssignment::Device(_))));

        let rec_key = OffloadModelKey::from_name("batch-worker");
        let costs = [1.0, 9.0, 4.0, 6.0, 2.0, 5.0];
        let (extra_grants, batches) = scheduler.plan_batches(
            rec_key,
            MockWorkload::Batch,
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
        let shared = SharedCostTerms::new();
        let scheduler = OffloadScheduler::<MockDevice>::new(OffloadSchedulerConfig {
            shared_terms: Some(shared.clone()),
            ..OffloadSchedulerConfig::default()
        });
        let updated = OffloadCostTerms {
            fixed_ms: 3.25,
            ..MockDevice::DEFAULT_COST_TERMS
        };
        shared.publish(&updated);
        let grant = scheduler
            .try_schedule_sync(OffloadRequest::new(
                OffloadModelKey::from_name("m1"),
                MockWorkload::Graph,
            ))
            .unwrap();
        assert!(matches!(grant, Some(OffloadAssignment::Device(_))));
        let terms_before = scheduler.snapshot().terms.unwrap();
        assert_eq!(terms_before, updated);
        shared.publish(&OffloadCostTerms {
            fixed_ms: 1e30,
            ..updated
        });
        let other = scheduler
            .try_schedule_sync(OffloadRequest::new(
                OffloadModelKey::from_name("m2"),
                MockWorkload::Graph,
            ))
            .unwrap();
        assert!(matches!(other, Some(OffloadAssignment::Device(_))));
        assert_eq!(scheduler.snapshot().terms, Some(updated));
        drop(other);
        drop(grant);
        let terms_after = scheduler.snapshot().terms.unwrap();
        assert!(terms_after.fixed_ms.is_finite());
        assert_ne!(terms_after.fixed_ms, updated.fixed_ms);
    }

    #[cfg(feature = "async")]
    #[tokio::test]
    async fn async_enforces_cross_model_slot_limit_and_cancellation() {
        let scheduler = test_scheduler(1);
        let first = match scheduler
            .schedule_async(
                OffloadRequest::new(OffloadModelKey::from_name("m1"), MockWorkload::Graph),
                None,
            )
            .await
            .unwrap()
        {
            OffloadAssignment::Device(grant) => grant,
            OffloadAssignment::Fallback => panic!("expected device grant"),
        };

        let cancel = AtomicBool::new(true);
        let cancelled = scheduler
            .schedule_async(
                OffloadRequest::new(OffloadModelKey::from_name("m2"), MockWorkload::Graph),
                Some(&cancel),
            )
            .await;
        assert_eq!(cancelled.err(), Some(OffloadScheduleError::Cancelled));
        assert_eq!(scheduler.snapshot().waiting, 0);

        let scheduler_wait = Arc::clone(&scheduler);
        let waiter = tokio::spawn(async move {
            scheduler_wait
                .schedule_async(
                    OffloadRequest::new(OffloadModelKey::from_name("m3"), MockWorkload::Graph),
                    None,
                )
                .await
        });
        tokio::time::sleep(Duration::from_millis(20)).await;
        assert_eq!(scheduler.snapshot().waiting, 1);
        drop(first);

        let second = waiter.await.unwrap().unwrap();
        assert!(matches!(second, OffloadAssignment::Device(_)));
        drop(second);
        assert_eq!(scheduler.snapshot().active, 0);
    }

    fn telemetry_value<D: OffloadDevice>(scheduler: &OffloadScheduler<D>, key: &str) -> f64 {
        scheduler
            .snapshot()
            .telemetry
            .into_iter()
            .find_map(|(name, value)| (name == key).then_some(value))
            .unwrap_or(0.0)
    }

    struct FailOnTickPolicy {
        error: OffloadPlanError,
        fail_after: usize,
        ticks: usize,
    }

    impl OffloadPolicy<MockDevice> for FailOnTickPolicy {
        fn name(&self) -> &'static str {
            "fail_on_tick"
        }

        fn plan(
            &mut self,
            view: &OffloadView<'_, MockDevice>,
            _cost: &dyn OffloadCostModel<MockDevice>,
        ) -> Result<OffloadDecision, OffloadPlanError> {
            self.ticks += 1;
            if self.ticks > self.fail_after {
                return Err(self.error);
            }
            let held = (0..view.waiting().len())
                .map(|waiting| OffloadHeld {
                    waiting,
                    reason: OffloadHoldReason::NotChosen,
                })
                .collect();
            let plan = OffloadPlan::new(view, Vec::new(), held)?;
            Ok(OffloadDecision {
                plan,
                predicted: Duration::ZERO,
                predicted_contention: Duration::ZERO,
            })
        }

        fn observe(&mut self, _shape: &OffloadShape<MockDevice>, _took: Duration) {}

        fn telemetry(&self) -> Vec<(&'static str, f64)> {
            Vec::new()
        }
    }

    #[test]
    fn plan_batches_enforces_configured_policy_cap_on_waiting_requests() {
        let scheduler = OffloadScheduler::<MockDevice>::new(OffloadSchedulerConfig {
            cost: Box::new(FixedOffloadCost::default()),
            ..OffloadSchedulerConfig::default()
        });
        let active = scheduler
            .try_schedule_sync(OffloadRequest::new(
                OffloadModelKey::from_name("model-a"),
                MockWorkload::Graph,
            ))
            .unwrap();
        assert!(matches!(active, Some(OffloadAssignment::Device(_))));

        let scheduler_wait = Arc::clone(&scheduler);
        let waiter = thread::spawn(move || {
            scheduler_wait.schedule_blocking(
                OffloadRequest::new(OffloadModelKey::from_name("model-b"), MockWorkload::Graph)
                    .with_units(OffloadCostUnits::new(100.0).unwrap()),
                None,
            )
        });
        while scheduler.snapshot().waiting == 0
            || telemetry_value(&scheduler, "held_latency_cap") < 1.0
        {
            thread::sleep(Duration::from_millis(2));
        }

        let (extra_grants, batches) = scheduler.plan_batches(
            OffloadModelKey::from_name("model-c"),
            MockWorkload::Graph,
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
        assert!(matches!(admitted, OffloadAssignment::Device(_)));
        drop(admitted);
        assert_eq!(scheduler.snapshot().active, 0);
        assert_eq!(scheduler.snapshot().waiting, 0);
    }

    #[test]
    fn plan_batches_notifies_waiter_admitted_on_same_tick() {
        let shared = SharedCostTerms::new();
        shared.publish(&OffloadCostTerms {
            per_concurrent_ms: 20.0,
            ..MockDevice::DEFAULT_COST_TERMS
        });
        let scheduler = OffloadScheduler::<MockDevice>::new(OffloadSchedulerConfig {
            shared_terms: Some(shared.clone()),
            ..OffloadSchedulerConfig::default()
        });
        let active = scheduler
            .try_schedule_sync(OffloadRequest::new(
                OffloadModelKey::from_name("model-a"),
                MockWorkload::Graph,
            ))
            .unwrap();
        assert!(matches!(active, Some(OffloadAssignment::Device(_))));

        let scheduler_wait = Arc::clone(&scheduler);
        let waiter = thread::spawn(move || {
            scheduler_wait.schedule_blocking(
                OffloadRequest::new(OffloadModelKey::from_name("model-b"), MockWorkload::Graph),
                None,
            )
        });
        while scheduler.snapshot().waiting == 0
            || telemetry_value(&scheduler, "held_latency_cap") < 1.0
        {
            thread::sleep(Duration::from_millis(2));
        }

        shared.publish(&MockDevice::DEFAULT_COST_TERMS);
        let (extra_grants, _) = scheduler.plan_batches(
            OffloadModelKey::from_name("model-c"),
            MockWorkload::Graph,
            &[1.0, 1.0],
            2,
            ProgramResidency::Warm,
        );
        assert_eq!(extra_grants.len(), 1);

        let admitted = waiter.join().unwrap().unwrap();
        assert!(matches!(admitted, OffloadAssignment::Device(_)));
        drop(admitted);
        drop(extra_grants);
        drop(active);
        assert_eq!(scheduler.snapshot().active, 0);
        assert_eq!(scheduler.snapshot().waiting, 0);
    }

    #[cfg(feature = "async")]
    #[tokio::test]
    async fn plan_batches_notifies_async_waiter_immediately() {
        let shared = SharedCostTerms::new();
        shared.publish(&OffloadCostTerms {
            per_concurrent_ms: 20.0,
            ..MockDevice::DEFAULT_COST_TERMS
        });
        let scheduler = OffloadScheduler::<MockDevice>::new(OffloadSchedulerConfig {
            shared_terms: Some(shared.clone()),
            ..OffloadSchedulerConfig::default()
        });
        let active = scheduler
            .try_schedule_sync(OffloadRequest::new(
                OffloadModelKey::from_name("model-a"),
                MockWorkload::Graph,
            ))
            .unwrap();
        assert!(matches!(active, Some(OffloadAssignment::Device(_))));

        let scheduler_wait = Arc::clone(&scheduler);
        let waiter = tokio::spawn(async move {
            scheduler_wait
                .schedule_async(
                    OffloadRequest::new(OffloadModelKey::from_name("model-b"), MockWorkload::Graph),
                    None,
                )
                .await
        });
        while scheduler.snapshot().waiting == 0
            || telemetry_value(&scheduler, "held_latency_cap") < 1.0
        {
            tokio::task::yield_now().await;
        }

        shared.publish(&MockDevice::DEFAULT_COST_TERMS);
        let (extra_grants, _) = scheduler.plan_batches(
            OffloadModelKey::from_name("model-c"),
            MockWorkload::Graph,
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
        assert!(matches!(admitted, OffloadAssignment::Device(_)));
        drop(admitted);
        drop(extra_grants);
        drop(active);
        assert_eq!(scheduler.snapshot().active, 0);
        assert_eq!(scheduler.snapshot().waiting, 0);
    }

    #[test]
    fn plan_error_fails_sync_and_blocking_without_spinning() {
        let scheduler = OffloadScheduler::<MockDevice>::new(OffloadSchedulerConfig {
            policy: Box::new(FailOnTickPolicy {
                error: OffloadPlanError::UnaccountedWaiting,
                fail_after: 0,
                ticks: 0,
            }),
            ..OffloadSchedulerConfig::default()
        });
        let req = OffloadRequest::new(OffloadModelKey::from_name("m1"), MockWorkload::Graph);

        assert_eq!(
            scheduler.try_schedule_sync(req).err(),
            Some(OffloadScheduleError::PlanFailed(
                OffloadPlanError::UnaccountedWaiting
            ))
        );
        assert_eq!(scheduler.snapshot().waiting, 0);

        assert_eq!(
            scheduler.schedule_blocking(req, None).err(),
            Some(OffloadScheduleError::PlanFailed(
                OffloadPlanError::UnaccountedWaiting
            ))
        );
        assert_eq!(scheduler.snapshot().waiting, 0);
    }

    #[cfg(feature = "async")]
    #[tokio::test]
    async fn plan_error_fails_async_and_queued_waiters_immediately() {
        let req = OffloadRequest::new(OffloadModelKey::from_name("m1"), MockWorkload::Graph);
        let immediate = OffloadScheduler::<MockDevice>::new(OffloadSchedulerConfig {
            policy: Box::new(FailOnTickPolicy {
                error: OffloadPlanError::UnaccountedWaiting,
                fail_after: 0,
                ticks: 0,
            }),
            ..OffloadSchedulerConfig::default()
        });
        assert_eq!(
            tokio::time::timeout(
                Duration::from_millis(25),
                immediate.schedule_async(req, None)
            )
            .await
            .expect("schedule_async must fail without waiting")
            .err(),
            Some(OffloadScheduleError::PlanFailed(
                OffloadPlanError::UnaccountedWaiting
            ))
        );
        assert_eq!(immediate.snapshot().waiting, 0);

        let deferred = OffloadScheduler::<MockDevice>::new(OffloadSchedulerConfig {
            policy: Box::new(FailOnTickPolicy {
                error: OffloadPlanError::OverSlots,
                fail_after: 1,
                ticks: 0,
            }),
            ..OffloadSchedulerConfig::default()
        });
        let deferred_wait = Arc::clone(&deferred);
        let waiter = tokio::spawn(async move { deferred_wait.schedule_async(req, None).await });
        while deferred.snapshot().waiting == 0 {
            tokio::task::yield_now().await;
        }
        assert_eq!(
            deferred.try_schedule_sync(req).err(),
            Some(OffloadScheduleError::PlanFailed(
                OffloadPlanError::OverSlots
            ))
        );
        assert_eq!(
            tokio::time::timeout(Duration::from_millis(25), waiter)
                .await
                .expect("queued waiter must fail immediately on plan error")
                .unwrap()
                .err(),
            Some(OffloadScheduleError::PlanFailed(
                OffloadPlanError::OverSlots
            ))
        );
        assert_eq!(deferred.snapshot().waiting, 0);
    }

    #[test]
    fn plan_batches_handles_huge_and_non_finite_costs_without_poisoning() {
        let scheduler = OffloadScheduler::<MockDevice>::new(OffloadSchedulerConfig::default());
        let model = OffloadModelKey::from_name("batch-worker");

        let (extra_max, batches_max) = scheduler.plan_batches(
            model,
            MockWorkload::Batch,
            &[f32::MAX, 1.0],
            2,
            ProgramResidency::Warm,
        );
        assert_eq!(batches_max.iter().map(Vec::len).sum::<usize>(), 2);
        drop(extra_max);

        let (extra_bad, batches_bad) = scheduler.plan_batches(
            model,
            MockWorkload::Batch,
            &[f32::INFINITY, f32::NEG_INFINITY, f32::NAN, -1.0, 2.0],
            2,
            ProgramResidency::Warm,
        );
        assert_eq!(batches_bad.iter().map(Vec::len).sum::<usize>(), 5);
        drop(extra_bad);

        let req = OffloadRequest::new(OffloadModelKey::from_name("m1"), MockWorkload::Graph);
        let sync_grant = scheduler.try_schedule_sync(req).unwrap();
        assert!(matches!(sync_grant, Some(OffloadAssignment::Device(_))));
        drop(sync_grant);

        let blocking_grant = scheduler.schedule_blocking(req, None).unwrap();
        assert!(matches!(blocking_grant, OffloadAssignment::Device(_)));
        drop(blocking_grant);
        assert_eq!(scheduler.snapshot().active, 0);
        assert_eq!(scheduler.snapshot().waiting, 0);
    }

    #[test]
    fn hint_guard_holds_low_priority_waiter_and_drop_wakes_immediately() {
        let scheduler = test_scheduler(1);
        let dflash = OffloadModelKey::from_name("dflash");
        let depth = OffloadModelKey::from_name("depth");
        let guard = scheduler
            .post_hint(
                OffloadHint::new(dflash, MockWorkload::Graph, HintEta::from_millis(5))
                    .with_ttl(HintTtl::from_millis(NonZeroU32::new(500).unwrap())),
            )
            .unwrap();
        assert_eq!(scheduler.snapshot().active_hints, 1);

        let bg_req = OffloadRequest::new(depth, MockWorkload::Graph)
            .with_priority(OffloadPriority::Background)
            .with_units(OffloadCostUnits::new(20.0).unwrap());
        assert!(scheduler.try_schedule_sync(bg_req).unwrap().is_none());

        let scheduler_wait = Arc::clone(&scheduler);
        let waiter = thread::spawn(move || scheduler_wait.schedule_blocking(bg_req, None));
        while scheduler.snapshot().waiting == 0 {
            thread::sleep(Duration::from_millis(2));
        }

        let wake_start = Instant::now();
        drop(guard);
        let assigned = waiter.join().unwrap().unwrap();
        assert!(matches!(assigned, OffloadAssignment::Device(_)));
        assert!(
            wake_start.elapsed() < Duration::from_millis(40),
            "expected prompt wake on hint drop, took {:?}",
            wake_start.elapsed()
        );
        assert_eq!(scheduler.snapshot().active_hints, 0);
    }

    #[test]
    fn hint_ttl_expiry_wakes_held_waiter_without_waiting_full_poll_interval() {
        let scheduler = test_scheduler(1);
        let dflash = OffloadModelKey::from_name("dflash");
        let depth = OffloadModelKey::from_name("depth");
        let _guard = scheduler
            .post_hint(
                OffloadHint::new(dflash, MockWorkload::Graph, HintEta::from_millis(2))
                    .with_ttl(HintTtl::from_millis(NonZeroU32::new(15).unwrap())),
            )
            .unwrap();

        let bg_req = OffloadRequest::new(depth, MockWorkload::Graph)
            .with_priority(OffloadPriority::Background)
            .with_units(OffloadCostUnits::new(20.0).unwrap());
        let start = Instant::now();
        let assigned = scheduler.schedule_blocking(bg_req, None).unwrap();
        let elapsed = start.elapsed();
        assert!(matches!(assigned, OffloadAssignment::Device(_)));
        assert!(
            elapsed < Duration::from_millis(45),
            "expected wake near 15ms TTL expiry instead of 50ms poll, took {elapsed:?}"
        );
        assert_eq!(scheduler.snapshot().active_hints, 0);
    }

    #[test]
    fn predicted_completion_eta_tracks_active_model_and_device_drain() {
        let scheduler = test_scheduler(2);
        let m1 = OffloadModelKey::from_name("m1");
        let m2 = OffloadModelKey::from_name("m2");
        assert!(scheduler.predicted_device_drain_eta().is_none());

        let g1 = match scheduler
            .try_schedule_sync(
                OffloadRequest::new(m1, MockWorkload::Graph)
                    .with_units(OffloadCostUnits::new(20.0).unwrap()),
            )
            .unwrap()
        {
            Some(OffloadAssignment::Device(grant)) => grant,
            _ => panic!("expected device grant"),
        };
        let g2 = match scheduler
            .try_schedule_sync(
                OffloadRequest::new(m2, MockWorkload::Graph)
                    .with_units(OffloadCostUnits::new(4.0).unwrap()),
            )
            .unwrap()
        {
            Some(OffloadAssignment::Device(grant)) => grant,
            _ => panic!("expected device grant"),
        };

        let eta1 = scheduler.predicted_completion_eta(m1).unwrap();
        let eta2 = scheduler.predicted_completion_eta(m2).unwrap();
        let drain = scheduler.predicted_device_drain_eta().unwrap();
        assert!(
            eta1 > eta2,
            "expected larger work unit ETA {eta1:?} > {eta2:?}"
        );
        assert!(
            drain >= eta2 && drain <= eta1 && eta1.saturating_sub(drain) < Duration::from_millis(2),
            "expected device drain {drain:?} to track max model ETA ({eta1:?}, {eta2:?})"
        );
        assert!(
            scheduler
                .predicted_completion_eta(OffloadModelKey::from_name("missing"))
                .is_none()
        );

        drop(g2);
        drop(g1);
        assert!(scheduler.predicted_device_drain_eta().is_none());
    }

    #[test]
    fn predicted_model_eta_uses_earliest_while_drain_uses_latest_and_queue_snapshot_is_lock_free() {
        let fixed_terms = OffloadCostTerms {
            fixed_ms: 0.0,
            per_unit_ms: 1.0,
            per_concurrent_ms: 0.0,
            concurrent_per_unit_ms: 0.0,
            cold_ms: 0.0,
            sequence_overhead_ms: 0.0,
            per_mib_ms: 0.0,
        };
        let scheduler = OffloadScheduler::<MockDevice>::new(OffloadSchedulerConfig {
            limits: OffloadLimits {
                max_in_flight: OffloadSlots::new(NonZeroUsize::new(2).unwrap()),
                max_batch_pick: NonZeroUsize::new(2).unwrap(),
                max_per_model: NonZeroUsize::new(2).unwrap(),
            },
            cost: Box::new(FixedOffloadCost::new(fixed_terms)),
            ..OffloadSchedulerConfig::default()
        });
        let m1 = OffloadModelKey::from_name("shared-model");
        assert_eq!(
            scheduler.queue_eta_snapshot(),
            OffloadQueueEta {
                device_slots: NonZeroUsize::new(2),
                effective_model_slots: NonZeroUsize::new(2),
                active_dispatches: 0,
                queued_dispatches: 0,
                earliest_remaining: None,
                ewma_service_time: None,
            }
        );

        let slow = match scheduler
            .try_schedule_sync(
                OffloadRequest::new(m1, MockWorkload::Graph)
                    .with_units(OffloadCostUnits::new(20.0).unwrap())
                    .with_model_concurrency(ModelConcurrency::Shared),
            )
            .unwrap()
        {
            Some(OffloadAssignment::Device(grant)) => grant,
            _ => panic!("expected slow grant"),
        };
        let fast = match scheduler
            .try_schedule_sync(
                OffloadRequest::new(m1, MockWorkload::Graph)
                    .with_units(OffloadCostUnits::new(4.0).unwrap())
                    .with_model_concurrency(ModelConcurrency::Shared),
            )
            .unwrap()
        {
            Some(OffloadAssignment::Device(grant)) => grant,
            _ => panic!("expected fast grant"),
        };

        let model_eta = scheduler.predicted_completion_eta(m1).unwrap();
        let drain_eta = scheduler.predicted_device_drain_eta().unwrap();
        assert!(
            model_eta <= Duration::from_millis(4) && drain_eta >= Duration::from_millis(15),
            "expected model_eta ({model_eta:?}) to track earliest and drain_eta ({drain_eta:?}) to track latest"
        );

        let wait_sched = Arc::clone(&scheduler);
        let waiter = thread::spawn(move || {
            wait_sched
                .schedule_blocking(
                    OffloadRequest::new(m1, MockWorkload::Graph)
                        .with_units(OffloadCostUnits::new(6.0).unwrap())
                        .with_model_concurrency(ModelConcurrency::Shared),
                    None,
                )
                .unwrap()
        });
        while scheduler.queue_eta_snapshot().queued_dispatches == 0 {
            thread::yield_now();
        }

        // Hold the state mutex while reading queue_eta_snapshot to prove it is lock-free.
        let _guard = scheduler.inner.state.lock().unwrap();
        let locked_snap = scheduler.queue_eta_snapshot();
        assert_eq!(locked_snap.device_slots, NonZeroUsize::new(2));
        assert_eq!(locked_snap.effective_model_slots, NonZeroUsize::new(2));
        assert_eq!(locked_snap.active_dispatches, 2);
        assert_eq!(locked_snap.queued_dispatches, 1);
        assert!(locked_snap.earliest_remaining.is_some());
        assert!(locked_snap.earliest_remaining.unwrap() <= Duration::from_millis(4));
        assert!(locked_snap.ewma_service_time.is_none());
        drop(_guard);

        drop(fast);
        let third = waiter.join().unwrap();
        let after_one = scheduler.queue_eta_snapshot();
        assert!(after_one.ewma_service_time.is_some());

        drop(slow);
        drop(third);
        let drained = scheduler.queue_eta_snapshot();
        assert_eq!(drained.active_dispatches, 0);
        assert_eq!(drained.queued_dispatches, 0);
        assert!(drained.earliest_remaining.is_none());
        assert!(drained.ewma_service_time.is_some());
    }

    #[test]
    fn set_host_metrics_and_background_pacing_pace_consecutive_background_dispatches() {
        let scheduler = OffloadScheduler::<MockDevice>::new(OffloadSchedulerConfig {
            policy: Box::new(LatencyBoundedPolicy::new(
                LatencyBoundedParams::default().with_background_pacing(
                    BackgroundPacing::InterDispatchGap(BackgroundGap::from_millis(
                        NonZeroU32::new(60).unwrap(),
                    )),
                ),
            )),
            ..OffloadSchedulerConfig::default()
        });
        struct StaticInteractiveHost(bool);
        impl HostMetrics for StaticInteractiveHost {
            fn sample(&self) -> HostSample {
                HostSample {
                    primary_activity: if self.0 {
                        PrimaryDeviceActivity::InteractiveServing {
                            active_lanes: std::num::NonZeroU16::new(2).unwrap(),
                        }
                    } else {
                        PrimaryDeviceActivity::Idle
                    },
                    ..HostSample::default()
                }
            }
        }
        scheduler
            .set_host_metrics(Box::new(StaticInteractiveHost(true)))
            .unwrap();

        let bg = OffloadRequest::new(OffloadModelKey::from_name("depth"), MockWorkload::Graph)
            .with_priority(OffloadPriority::Background);
        let first = scheduler.try_schedule_sync(bg).unwrap();
        assert!(matches!(first, Some(OffloadAssignment::Device(_))));
        drop(first);

        // Immediately after completion, interactive primary traffic holds back-to-back background.
        assert!(scheduler.try_schedule_sync(bg).unwrap().is_none());

        // Switching primary activity back to Idle unblocks background immediately.
        scheduler
            .set_host_metrics(Box::new(StaticInteractiveHost(false)))
            .unwrap();
        let unblocked = scheduler.try_schedule_sync(bg).unwrap();
        assert!(matches!(unblocked, Some(OffloadAssignment::Device(_))));
    }

    #[test]
    fn primary_device_deferral_holds_until_notify_idle_and_ages_past_max_wait() {
        use std::sync::atomic::AtomicBool;
        use std::time::Instant;

        let busy = Arc::new(AtomicBool::new(true));
        struct AtomicPrimaryHost(Arc<AtomicBool>);
        impl HostMetrics for AtomicPrimaryHost {
            fn sample(&self) -> HostSample {
                HostSample {
                    primary_activity: if self.0.load(Ordering::SeqCst) {
                        PrimaryDeviceActivity::InteractiveServing {
                            active_lanes: std::num::NonZeroU16::new(1).unwrap(),
                        }
                    } else {
                        PrimaryDeviceActivity::Idle
                    },
                    ..HostSample::default()
                }
            }
        }

        let scheduler = OffloadScheduler::<MockDevice>::new(OffloadSchedulerConfig {
            policy: Box::new(LatencyBoundedPolicy::new(
                LatencyBoundedParams::default()
                    .with_primary_device_deferral(PrimaryDeviceDeferral::DeferWhileBusy)
                    .with_max_wait(MaxWait::from_millis(NonZeroU32::new(120).unwrap())),
            )),
            host_metrics: Box::new(AtomicPrimaryHost(Arc::clone(&busy))),
            ..OffloadSchedulerConfig::default()
        });

        let req = OffloadRequest::new(OffloadModelKey::from_name("head"), MockWorkload::Graph)
            .with_priority(OffloadPriority::Interactive);
        assert!(scheduler.try_schedule_sync(req).unwrap().is_none());

        let sched_wait = Arc::clone(&scheduler);
        let waiter = thread::spawn(move || {
            let started = Instant::now();
            let assignment = sched_wait.schedule_blocking(req, None).unwrap();
            (assignment, started.elapsed())
        });

        // Wait until waiter is queued, then transition to Idle and wake immediately.
        while scheduler.snapshot().waiting == 0 {
            thread::yield_now();
        }
        busy.store(false, Ordering::SeqCst);
        let wake_t0 = Instant::now();
        scheduler.notify_host_activity_changed();

        let (assignment, _total) = waiter.join().unwrap();
        let wake_latency = wake_t0.elapsed();
        assert!(matches!(assignment, OffloadAssignment::Device(_)));
        assert!(
            wake_latency < Duration::from_millis(40),
            "expected immediate wakeup on idle transition, got {wake_latency:?}"
        );
        drop(assignment);

        // Continuous primary activity still admits once max_wait ages out.
        let fast_age = OffloadScheduler::<MockDevice>::new(OffloadSchedulerConfig {
            policy: Box::new(LatencyBoundedPolicy::new(
                LatencyBoundedParams::default()
                    .with_primary_device_deferral(PrimaryDeviceDeferral::DeferWhileBusy)
                    .with_max_wait(MaxWait::from_millis(NonZeroU32::new(20).unwrap())),
            )),
            host_metrics: Box::new(AtomicPrimaryHost(Arc::new(AtomicBool::new(true)))),
            ..OffloadSchedulerConfig::default()
        });
        let aged = fast_age.schedule_blocking(req, None).unwrap();
        assert!(matches!(aged, OffloadAssignment::Device(_)));
    }

    #[test]
    fn grant_run_holds_slot_and_releases_on_return_and_panic() {
        use std::panic::{AssertUnwindSafe, catch_unwind};

        let scheduler = test_scheduler(1);
        let req = OffloadRequest::new(OffloadModelKey::from_name("m1"), MockWorkload::Graph);

        let OffloadAssignment::Device(grant) = scheduler.schedule_blocking(req, None).unwrap()
        else {
            panic!("expected device grant");
        };
        let out = grant.run(|g| {
            assert_eq!(scheduler.snapshot().active, 1);
            let _ = g.elapsed();
            42
        });
        assert_eq!(out, 42);
        assert_eq!(scheduler.snapshot().active, 0);

        let OffloadAssignment::Device(grant) = scheduler.schedule_blocking(req, None).unwrap()
        else {
            panic!("expected device grant");
        };
        let panicked = catch_unwind(AssertUnwindSafe(|| {
            grant.run(|_| {
                assert_eq!(scheduler.snapshot().active, 1);
                panic!("boom");
            });
        }));
        assert!(panicked.is_err());
        assert_eq!(scheduler.snapshot().active, 0);
    }

    #[test]
    fn seqlock_snapshot_reads_remain_linearisable_under_concurrent_updates() {
        let scheduler = test_scheduler(4);
        let model = OffloadModelKey::from_name("seq");
        let stop = Arc::new(AtomicBool::new(false));
        let mut readers = Vec::new();
        for _ in 0..4 {
            let sched = Arc::clone(&scheduler);
            let stop = Arc::clone(&stop);
            readers.push(thread::spawn(move || {
                let mut saw_ewma = false;
                while !stop.load(Ordering::Relaxed) {
                    let snap = sched.queue_eta_snapshot();
                    assert_eq!(snap.device_slots, NonZeroUsize::new(4));
                    let effective = snap.effective_model_slots.unwrap().get();
                    assert!((1..=4).contains(&effective));
                    if snap.active_dispatches > 0 {
                        assert!(
                            snap.earliest_remaining.is_some(),
                            "torn read: active={} without earliest_remaining",
                            snap.active_dispatches
                        );
                    } else {
                        assert!(
                            snap.earliest_remaining.is_none(),
                            "torn read: active=0 with earliest_remaining={:?}",
                            snap.earliest_remaining
                        );
                    }
                    if snap.ewma_service_time.is_some() {
                        saw_ewma = true;
                    } else {
                        assert!(!saw_ewma, "torn read: ewma regressed to None");
                    }
                }
            }));
        }

        for i in 0..120 {
            let req = OffloadRequest::new(model, MockWorkload::Graph)
                .with_model_concurrency(if i % 2 == 0 {
                    ModelConcurrency::Exclusive
                } else {
                    ModelConcurrency::Shared
                })
                .with_units(OffloadCostUnits::new(10.0).unwrap());
            let g1 = scheduler.try_schedule_sync(req).unwrap();
            let g2 = scheduler.try_schedule_sync(req).unwrap();
            thread::yield_now();
            drop((g1, g2));
        }

        stop.store(true, Ordering::Release);
        for reader in readers {
            reader.join().unwrap();
        }
    }

    #[test]
    fn effective_model_slots_tracks_exclusive_model_and_pool_capacity() {
        let scheduler = OffloadScheduler::<MockDevice>::new(OffloadSchedulerConfig {
            limits: OffloadLimits {
                max_in_flight: OffloadSlots::new(NonZeroUsize::new(4).unwrap()),
                max_batch_pick: NonZeroUsize::new(4).unwrap(),
                max_per_model: NonZeroUsize::new(4).unwrap(),
            },
            ..OffloadSchedulerConfig::default()
        });
        assert_eq!(
            scheduler.queue_eta_snapshot().effective_model_slots,
            NonZeroUsize::new(4)
        );

        let m_excl = OffloadModelKey::from_name("exclusive");
        let m_shared = OffloadModelKey::from_name("shared");
        let excl_grant = scheduler
            .try_schedule_sync(
                OffloadRequest::new(m_excl, MockWorkload::Graph)
                    .with_model_concurrency(ModelConcurrency::Exclusive),
            )
            .unwrap()
            .unwrap();
        assert_eq!(
            scheduler.queue_eta_snapshot().effective_model_slots,
            NonZeroUsize::new(1)
        );
        drop(excl_grant);
        assert_eq!(
            scheduler.queue_eta_snapshot().effective_model_slots,
            NonZeroUsize::new(4)
        );

        let pool = scheduler.pool(m_shared, vec![1usize, 2]).unwrap();
        assert_eq!(
            scheduler.queue_eta_snapshot().effective_model_slots,
            NonZeroUsize::new(2)
        );
        let shared_grant = scheduler
            .try_schedule_sync(
                OffloadRequest::new(m_shared, MockWorkload::Graph)
                    .with_model_concurrency(ModelConcurrency::Shared),
            )
            .unwrap()
            .unwrap();
        assert_eq!(
            scheduler.queue_eta_snapshot().effective_model_slots,
            NonZeroUsize::new(2)
        );
        drop((shared_grant, pool));
        assert_eq!(
            scheduler.queue_eta_snapshot().effective_model_slots,
            NonZeroUsize::new(4)
        );
    }

    #[test]
    fn service_ewma_tracks_real_elapsed_instead_of_cost_prediction() {
        let fixed_terms = OffloadCostTerms {
            fixed_ms: 250.0,
            per_unit_ms: 0.0,
            per_concurrent_ms: 0.0,
            concurrent_per_unit_ms: 0.0,
            cold_ms: 0.0,
            sequence_overhead_ms: 0.0,
            per_mib_ms: 0.0,
        };
        let scheduler = OffloadScheduler::<MockDevice>::new(OffloadSchedulerConfig {
            cost: Box::new(FixedOffloadCost::new(fixed_terms)),
            ..OffloadSchedulerConfig::default()
        });
        let req = OffloadRequest::new(OffloadModelKey::from_name("ewma"), MockWorkload::Graph);

        let g1 = scheduler.try_schedule_sync(req).unwrap().unwrap();
        thread::sleep(Duration::from_millis(8));
        drop(g1);
        let first_ewma = scheduler.queue_eta_snapshot().ewma_service_time.unwrap();
        assert!(
            first_ewma >= Duration::from_millis(7) && first_ewma < Duration::from_millis(60),
            "expected EWMA near real 8ms hold instead of predicted 250ms, got {first_ewma:?}"
        );

        let g2 = scheduler.try_schedule_sync(req).unwrap().unwrap();
        thread::sleep(Duration::from_millis(24));
        drop(g2);
        let second_ewma = scheduler.queue_eta_snapshot().ewma_service_time.unwrap();
        assert!(
            second_ewma > first_ewma && second_ewma < Duration::from_millis(60),
            "expected EWMA to advance toward 24ms sample: first={first_ewma:?}, second={second_ewma:?}"
        );
    }

    #[test]
    fn targeted_waiter_unpark_wakes_multiple_waiters_without_lost_wakes() {
        let scheduler = test_scheduler(1);
        let model = OffloadModelKey::from_name("serial");
        let holder = scheduler
            .try_schedule_sync(OffloadRequest::new(model, MockWorkload::Graph))
            .unwrap()
            .unwrap();

        let completed = Arc::new(AtomicUsize::new(0));
        let mut handles = Vec::new();
        for _ in 0..6 {
            let sched = Arc::clone(&scheduler);
            let completed = Arc::clone(&completed);
            handles.push(thread::spawn(move || {
                let grant = sched
                    .schedule_blocking(OffloadRequest::new(model, MockWorkload::Graph), None)
                    .unwrap();
                assert!(matches!(grant, OffloadAssignment::Device(_)));
                completed.fetch_add(1, Ordering::AcqRel);
                thread::sleep(Duration::from_millis(2));
                drop(grant);
            }));
        }

        while scheduler.queue_eta_snapshot().queued_dispatches < 6 {
            thread::yield_now();
        }
        assert!(scheduler.inner.has_waiters.load(Ordering::SeqCst));
        drop(holder);

        for handle in handles {
            handle.join().unwrap();
        }
        assert_eq!(completed.load(Ordering::Acquire), 6);
        assert_eq!(scheduler.snapshot().active, 0);
        assert_eq!(scheduler.snapshot().waiting, 0);
        assert!(!scheduler.inner.has_waiters.load(Ordering::SeqCst));
    }

    #[cfg(feature = "async")]
    #[tokio::test]
    async fn targeted_async_waiter_unpark_completes_all_waiters() {
        let scheduler = test_scheduler(1);
        let model = OffloadModelKey::from_name("async-serial");
        let holder = scheduler
            .try_schedule_sync(OffloadRequest::new(model, MockWorkload::Graph))
            .unwrap()
            .unwrap();

        let mut handles = Vec::new();
        for _ in 0..5 {
            let sched = Arc::clone(&scheduler);
            handles.push(tokio::spawn(async move {
                let grant = sched
                    .schedule_async(OffloadRequest::new(model, MockWorkload::Graph), None)
                    .await
                    .unwrap();
                assert!(matches!(grant, OffloadAssignment::Device(_)));
                drop(grant);
            }));
        }

        while scheduler.queue_eta_snapshot().queued_dispatches < 5 {
            tokio::task::yield_now().await;
        }
        drop(holder);

        for handle in handles {
            tokio::time::timeout(Duration::from_millis(250), handle)
                .await
                .expect("async waiter must not suffer lost wakeup")
                .unwrap();
        }
        assert_eq!(scheduler.snapshot().active, 0);
        assert_eq!(scheduler.snapshot().waiting, 0);
    }

    #[test]
    fn next_wake_timeout_honours_policy_deadlines() {
        let fallback_scheduler = OffloadScheduler::<MockDevice>::new(OffloadSchedulerConfig {
            limits: OffloadLimits {
                max_in_flight: OffloadSlots::new(NonZeroUsize::new(1).unwrap()),
                max_batch_pick: NonZeroUsize::new(1).unwrap(),
                max_per_model: NonZeroUsize::new(1).unwrap(),
            },
            policy: Box::new(LatencyBoundedPolicy::<MockDevice>::new(
                LatencyBoundedParams::default()
                    .with_fallback_wait(FallbackWait::from_millis(8))
                    .with_background_pacing(BackgroundPacing::InterDispatchGap(
                        BackgroundGap::from_millis(NonZeroU32::new(15).unwrap()),
                    ))
                    .with_max_wait(MaxWait::from_millis(NonZeroU32::new(25).unwrap())),
            )),
            ..OffloadSchedulerConfig::default()
        });
        let model = OffloadModelKey::from_name("wake-deadlines");
        let now = Instant::now();
        {
            let mut state = fallback_scheduler.inner.lock_state().unwrap();
            let req = OffloadRequest::new(model, MockWorkload::Graph)
                .with_fallback_policy(FallbackPolicy::CpuFallback);
            state.enqueue(req, now, None);
            assert_eq!(state.next_wake_timeout(now), Duration::from_millis(8));
            state.waiting.clear();

            state.last_background_complete = Some(now);
            let bg_req = OffloadRequest::new(model, MockWorkload::Graph)
                .with_priority(OffloadPriority::Background);
            state.enqueue(bg_req, now, None);
            assert_eq!(state.next_wake_timeout(now), Duration::from_millis(15));
            state.waiting.clear();
            state.last_background_complete = None;

            let non_fallback_req = OffloadRequest::new(model, MockWorkload::Graph);
            state.enqueue(non_fallback_req, now, None);
            assert_eq!(state.next_wake_timeout(now), Duration::from_millis(25));
        }
    }

    #[test]
    fn plan_batches_synthetic_grants_do_not_pollute_online_cost_rls() {
        let scheduler = test_scheduler(4);
        let model = OffloadModelKey::from_name("batch-rls");
        let before_terms = scheduler.snapshot().terms.expect("online cost terms");
        let (extra_grants, batches) = scheduler.plan_batches(
            model,
            MockWorkload::Batch,
            &[1.0, 2.0, 3.0, 4.0],
            4,
            ProgramResidency::Warm,
        );
        assert_eq!(extra_grants.len(), 3);
        assert_eq!(batches.len(), 4);
        thread::sleep(Duration::from_millis(5));
        drop(extra_grants);

        let after_terms = scheduler.snapshot().terms.expect("online cost terms");
        assert_eq!(
            after_terms, before_terms,
            "synthetic plan_batches grants must not update OnlineOffloadCost RLS"
        );
        assert!(
            scheduler.queue_eta_snapshot().ewma_service_time.is_none(),
            "synthetic plan_batches grants must not pollute service EWMA"
        );
    }

    #[test]
    fn deferred_grant_observation_skips_unstarted_and_starts_warm() {
        let scheduler = test_scheduler(2);
        let terms_before = scheduler.snapshot().terms.unwrap();

        let Some(OffloadAssignment::Device(mut deferred)) = scheduler
            .try_schedule_sync(
                OffloadRequest::new(OffloadModelKey::from_name("m1"), MockWorkload::Graph)
                    .with_program_residency(ProgramResidency::Cold),
            )
            .unwrap()
        else {
            panic!("expected device grant");
        };
        deferred.defer_observation();
        drop(deferred);
        assert_eq!(scheduler.snapshot().terms, Some(terms_before));
        assert!(scheduler.queue_eta_snapshot().ewma_service_time.is_none());

        let Some(OffloadAssignment::Device(mut started)) = scheduler
            .try_schedule_sync(
                OffloadRequest::new(OffloadModelKey::from_name("m2"), MockWorkload::Graph)
                    .with_program_residency(ProgramResidency::Cold),
            )
            .unwrap()
        else {
            panic!("expected device grant");
        };
        assert_eq!(started.shape().program_residency, ProgramResidency::Cold);
        started.defer_observation();
        started.start_observation();
        assert_eq!(started.shape().program_residency, ProgramResidency::Warm);
        drop(started);
        assert_ne!(scheduler.snapshot().terms, Some(terms_before));
        assert!(scheduler.queue_eta_snapshot().ewma_service_time.is_some());

        let Some(OffloadAssignment::Device(mut direct_started)) = scheduler
            .try_schedule_sync(
                OffloadRequest::new(OffloadModelKey::from_name("m3"), MockWorkload::Graph)
                    .with_program_residency(ProgramResidency::Cold),
            )
            .unwrap()
        else {
            panic!("expected device grant");
        };
        let initial_since = direct_started.observing_since.unwrap();
        std::thread::sleep(Duration::from_millis(2));
        direct_started.start_observation();
        assert_eq!(
            direct_started.shape().program_residency,
            ProgramResidency::Warm
        );
        assert!(
            direct_started.observing_since.unwrap() > initial_since,
            "start_observation must reset observing_since even without prior defer_observation"
        );
        drop(direct_started);
    }

    #[test]
    fn stale_policy_plan_cannot_exceed_slot_limit() {
        struct ReuseDecision(Option<OffloadDecision>);
        impl OffloadPolicy<MockDevice> for ReuseDecision {
            fn name(&self) -> &'static str {
                "reuse_decision"
            }

            fn plan(
                &mut self,
                view: &OffloadView<'_, MockDevice>,
                cost: &dyn OffloadCostModel<MockDevice>,
            ) -> Result<OffloadDecision, OffloadPlanError> {
                if let Some(decision) = &self.0 {
                    return Ok(decision.clone());
                }
                let decision = WorkBalancedPolicy::default().plan(view, cost)?;
                self.0 = Some(decision.clone());
                Ok(decision)
            }

            fn observe(&mut self, _shape: &OffloadShape<MockDevice>, _took: Duration) {}

            fn telemetry(&self) -> Vec<(&'static str, f64)> {
                Vec::new()
            }
        }

        let scheduler = OffloadScheduler::<MockDevice>::new(OffloadSchedulerConfig {
            limits: OffloadLimits {
                max_in_flight: OffloadSlots::new(NonZeroUsize::MIN),
                ..OffloadLimits::default()
            },
            policy: Box::new(ReuseDecision(None)),
            ..OffloadSchedulerConfig::default()
        });
        let first = OffloadRequest::new(OffloadModelKey::from_name("first"), MockWorkload::Graph);
        let second = OffloadRequest::new(OffloadModelKey::from_name("second"), MockWorkload::Graph);
        let held = scheduler.try_schedule_sync(first).unwrap();
        assert!(matches!(held, Some(OffloadAssignment::Device(_))));
        assert_eq!(
            scheduler.try_schedule_sync(second).err(),
            Some(OffloadScheduleError::PlanFailed(
                OffloadPlanError::OverSlots
            ))
        );
        assert_eq!(scheduler.snapshot().active, 1);
        drop(held);
        assert!(matches!(
            scheduler.try_schedule_sync(second).unwrap(),
            Some(OffloadAssignment::Device(_))
        ));
    }

    #[test]
    fn blocking_cancellation_during_planning_abandons_reserved_slot_without_observing() {
        struct CancellingPolicy(Arc<AtomicBool>);
        impl OffloadPolicy<MockDevice> for CancellingPolicy {
            fn name(&self) -> &'static str {
                "cancel_on_plan"
            }

            fn plan(
                &mut self,
                view: &OffloadView<'_, MockDevice>,
                cost: &dyn OffloadCostModel<MockDevice>,
            ) -> Result<OffloadDecision, OffloadPlanError> {
                let decision = WorkBalancedPolicy::default().plan(view, cost)?;
                self.0.store(true, Ordering::Relaxed);
                Ok(decision)
            }

            fn observe(&mut self, _shape: &OffloadShape<MockDevice>, _took: Duration) {
                panic!("an abandoned reservation must not report a sample");
            }

            fn telemetry(&self) -> Vec<(&'static str, f64)> {
                Vec::new()
            }
        }

        let cancel = Arc::new(AtomicBool::new(false));
        let scheduler = OffloadScheduler::<MockDevice>::new(OffloadSchedulerConfig {
            policy: Box::new(CancellingPolicy(Arc::clone(&cancel))),
            ..OffloadSchedulerConfig::default()
        });
        let request =
            OffloadRequest::new(OffloadModelKey::from_name("cancel"), MockWorkload::Graph);
        assert_eq!(
            scheduler.schedule_blocking(request, Some(&cancel)).err(),
            Some(OffloadScheduleError::Cancelled)
        );
        let snapshot = scheduler.snapshot();
        assert_eq!(snapshot.active, 0);
        assert_eq!(snapshot.waiting, 0);
    }

    #[cfg(feature = "async")]
    #[tokio::test]
    async fn cancellation_during_planning_abandons_reserved_slot_without_observing() {
        struct CancellingPolicy(Arc<AtomicBool>);
        impl OffloadPolicy<MockDevice> for CancellingPolicy {
            fn name(&self) -> &'static str {
                "cancel_on_plan"
            }

            fn plan(
                &mut self,
                view: &OffloadView<'_, MockDevice>,
                cost: &dyn OffloadCostModel<MockDevice>,
            ) -> Result<OffloadDecision, OffloadPlanError> {
                let decision = WorkBalancedPolicy::default().plan(view, cost)?;
                self.0.store(true, Ordering::Relaxed);
                Ok(decision)
            }

            fn observe(&mut self, _shape: &OffloadShape<MockDevice>, _took: Duration) {
                panic!("an abandoned reservation must not report a sample");
            }

            fn telemetry(&self) -> Vec<(&'static str, f64)> {
                Vec::new()
            }
        }

        let cancel = Arc::new(AtomicBool::new(false));
        let scheduler = OffloadScheduler::<MockDevice>::new(OffloadSchedulerConfig {
            policy: Box::new(CancellingPolicy(Arc::clone(&cancel))),
            ..OffloadSchedulerConfig::default()
        });
        let request =
            OffloadRequest::new(OffloadModelKey::from_name("cancel"), MockWorkload::Graph);
        assert_eq!(
            scheduler.schedule_async(request, Some(&cancel)).await.err(),
            Some(OffloadScheduleError::Cancelled)
        );
        let snapshot = scheduler.snapshot();
        assert_eq!(snapshot.active, 0);
        assert_eq!(snapshot.waiting, 0);
    }
}
