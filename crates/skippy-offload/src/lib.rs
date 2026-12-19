//! Std-only generic device offload work-unit planner and runtime dispatch
//! coordinator parameterised over [`OffloadDevice`].

pub mod device;
pub mod plan;
pub mod pool;
pub mod scheduler;

pub use device::{AdaptivePauseToken, DraftExecutionMode, OffloadDevice, OffloadWorkload};
pub use plan::{
    ActiveDispatch, BackgroundGap, BackgroundPacing, ContentionCap, FallbackPolicy, FallbackWait,
    FixedOffloadCost, HintEta, HintId, HintTtl, HostMetrics, HostSample, LatencyBoundedParams,
    LatencyBoundedPolicy, MaxWait, ModelConcurrency, ModelPoolInfo, NoHostMetrics,
    OffloadCostModel, OffloadCostSource, OffloadCostTerms, OffloadCostUnits, OffloadDecision,
    OffloadHeld, OffloadHint, OffloadHoldReason, OffloadLimits, OffloadModelKey, OffloadPlan,
    OffloadPlanError, OffloadPolicy, OffloadPriority, OffloadShape, OffloadShare, OffloadSlots,
    OffloadTarget, OffloadView, OffloadViewError, OnlineOffloadCost, PlannedDispatch,
    PolicyWakeDeadlines, PrimaryDeviceActivity, PrimaryDeviceDeferral, ProgramResidency,
    PublishedCostTerms, ReservationSlack, ResidencyTier, SharedCostTerms, TransferBytes,
    UpcomingDispatch, WaitingDispatch, WorkBalancedPolicy, assign_workers,
};
pub use pool::{
    OffloadPool, OffloadPoolError, OffloadPoolOutcome, OffloadPoolRunError, RunnerAffinity,
};
pub use scheduler::{
    OffloadAssignment, OffloadGrant, OffloadHintGuard, OffloadQueueEta, OffloadRequest,
    OffloadScheduleError, OffloadScheduler, OffloadSchedulerConfig, OffloadSchedulerSnapshot,
};
