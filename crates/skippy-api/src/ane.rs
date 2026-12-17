//! Apple Neural Engine dispatch scheduling API for Skippy and embedding hosts.
//!
//! Coordinates concurrent ANE dispatches across models and worker pools
//! without holding scheduler locks across foreign Core ML or E5RT execution.
//! Drop the returned [`AneGrant`] when the dispatch completes so elapsed wall
//! time feeds back into [`AneCostModel`] and wakes queued callers.
//!
//! ```rust
//! use skippy_api::ane::{
//!     AneAssignment, AneCostUnits, AneLimits, AneModelKey, AnePriority, AneRequest, AneScheduler,
//!     AneSchedulerConfig, AneSlots, AneWorkload,
//! };
//! use std::num::NonZeroUsize;
//!
//! # fn run_on_ane() {}
//! # fn run_on_cpu() {}
//! let scheduler = AneScheduler::new(AneSchedulerConfig {
//!     limits: AneLimits {
//!         max_in_flight: AneSlots::new(NonZeroUsize::new(2).unwrap()),
//!         ..AneLimits::default()
//!     },
//!     ..AneSchedulerConfig::default()
//! });
//!
//! let request = AneRequest::new(AneModelKey::from_name("clip-vit-base"), AneWorkload::CoreMlGraph)
//!     .with_priority(AnePriority::Interactive)
//!     .with_units(AneCostUnits::new(6.0).unwrap());
//!
//! match scheduler.schedule_blocking(request, None).unwrap() {
//!     AneAssignment::Ane(grant) => {
//!         run_on_ane();
//!         drop(grant);
//!     }
//!     AneAssignment::CpuFallback => run_on_cpu(),
//! }
//!
//! let shared = AneScheduler::shared_default();
//! assert!(shared.snapshot().max_in_flight >= 1);
//! ```

pub use skippy_scheduler::ane_plan::{
    ActiveDispatch, AneCostModel, AneCostSource, AneCostTerms, AneCostUnits, AneDecision, AneHeld,
    AneHint, AneHintEta, AneHintId, AneHintTtl, AneHoldReason, AneHostMetrics, AneHostSample,
    AneLimits, AneModelKey, AnePlan, AnePlanError, AnePolicy, AnePriority, AneShape, AneShare,
    AneSlots, AneTarget, AneUpcomingDispatch, AneView, AneViewError, AneWorkload, BackgroundGap,
    BackgroundPacing, ContentionCap, FallbackWait, FixedAneCost, LatencyBoundedAnePolicy,
    LatencyBoundedParams, MaxWait, NoAneHostMetrics, OnlineAneCost, PlannedDispatch,
    PrimaryDeviceActivity, PrimaryDeviceDeferral, PublishedAneTerms, ReservationSlack,
    SharedAneCostTerms, WaitingDispatch, WorkBalancedAnePolicy, assign_workers,
};
pub use skippy_scheduler::ane_scheduler::{
    AneAssignment, AneGrant, AneHintGuard, AneRequest, AneScheduleError, AneScheduler,
    AneSchedulerConfig, AneSchedulerSnapshot,
};
