//! Std-only generic device offload work-unit planner and runtime dispatch
//! coordinator parameterised over [`OffloadDevice`].

pub mod device;
pub mod plan;
pub mod scheduler;

pub use device::{OffloadDevice, OffloadWorkload};
pub use plan::{
    ActiveDispatch, ContentionCap, FallbackWait, FixedOffloadCost, HostMetrics, HostSample,
    LatencyBoundedParams, LatencyBoundedPolicy, MaxWait, NoHostMetrics, OffloadCostModel,
    OffloadCostSource, OffloadCostTerms, OffloadCostUnits, OffloadDecision, OffloadHeld,
    OffloadHoldReason, OffloadLimits, OffloadModelKey, OffloadPlan, OffloadPlanError,
    OffloadPolicy, OffloadPriority, OffloadShape, OffloadShare, OffloadSlots, OffloadTarget,
    OffloadView, OffloadViewError, OnlineOffloadCost, PlannedDispatch, PublishedCostTerms,
    SharedCostTerms, WaitingDispatch, WorkBalancedPolicy, assign_workers,
};
pub use scheduler::{
    OffloadAssignment, OffloadGrant, OffloadRequest, OffloadScheduleError, OffloadScheduler,
    OffloadSchedulerConfig, OffloadSchedulerSnapshot,
};
