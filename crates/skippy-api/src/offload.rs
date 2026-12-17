//! Generic device offload dispatch scheduling API for Skippy and embedding hosts.
//!
//! Implement [`OffloadDevice`] and [`OffloadWorkload`] to schedule dispatches on
//! any accelerator under [`OffloadScheduler<D>`] without holding scheduler locks
//! across foreign execution. Drop the returned [`OffloadGrant`] when the
//! dispatch completes so elapsed wall time feeds back into [`OffloadCostModel`]
//! and wakes queued callers.
//!
//! ```rust
//! use skippy_api::offload::{
//!     OffloadAssignment, OffloadCostTerms, OffloadCostUnits, OffloadDevice, OffloadModelKey,
//!     OffloadPriority, OffloadRequest, OffloadScheduler, OffloadSchedulerConfig, OffloadSlots,
//!     OffloadWorkload,
//! };
//! use std::num::NonZeroUsize;
//!
//! #[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
//! enum NpuWorkload {
//!     Graph,
//! }
//!
//! impl OffloadWorkload for NpuWorkload {
//!     fn as_str(self) -> &'static str {
//!         "graph"
//!     }
//! }
//!
//! struct CustomNpu;
//!
//! impl OffloadDevice for CustomNpu {
//!     type Workload = NpuWorkload;
//!     const NAME: &'static str = "custom_npu";
//!     const DEFAULT_COST_TERMS: OffloadCostTerms = OffloadCostTerms::GENERIC_DEFAULT;
//!     const DEFAULT_SLOTS: OffloadSlots = OffloadSlots::new(NonZeroUsize::new(2).unwrap());
//! }
//!
//! let scheduler = OffloadScheduler::<CustomNpu>::new(OffloadSchedulerConfig::default());
//! let request = OffloadRequest::new(OffloadModelKey::from_name("encoder"), NpuWorkload::Graph)
//!     .with_priority(OffloadPriority::Interactive)
//!     .with_units(OffloadCostUnits::new(2.0).unwrap());
//!
//! match scheduler.schedule_blocking(request, None).unwrap() {
//!     OffloadAssignment::Device(grant) => drop(grant),
//!     OffloadAssignment::Fallback => {}
//! }
//!
//! assert_eq!(scheduler.snapshot().device, "custom_npu");
//! assert_eq!(scheduler.snapshot().max_in_flight, 2);
//! ```

pub use skippy_scheduler::offload::{
    ActiveDispatch, BackgroundGap, BackgroundPacing, ContentionCap, FallbackWait, FixedOffloadCost,
    HintEta, HintId, HintTtl, HostMetrics, HostSample, LatencyBoundedParams, LatencyBoundedPolicy,
    MaxWait, NoHostMetrics, OffloadAssignment, OffloadCostModel, OffloadCostSource,
    OffloadCostTerms, OffloadCostUnits, OffloadDecision, OffloadDevice, OffloadGrant, OffloadHeld,
    OffloadHint, OffloadHintGuard, OffloadHoldReason, OffloadLimits, OffloadModelKey, OffloadPlan,
    OffloadPlanError, OffloadPolicy, OffloadPriority, OffloadRequest, OffloadScheduleError,
    OffloadScheduler, OffloadSchedulerConfig, OffloadSchedulerSnapshot, OffloadShape, OffloadShare,
    OffloadSlots, OffloadTarget, OffloadView, OffloadViewError, OffloadWorkload, OnlineOffloadCost,
    PlannedDispatch, PrimaryDeviceActivity, PrimaryDeviceDeferral, PublishedCostTerms,
    ReservationSlack, SharedCostTerms, UpcomingDispatch, WaitingDispatch, WorkBalancedPolicy,
    assign_workers, device, plan, scheduler,
};
