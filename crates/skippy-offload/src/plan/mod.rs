//! Generic device offload work-unit planning seam: what dispatches run on an
//! [`OffloadDevice`] at one scheduling tick, chosen by an [`OffloadPolicy`]
//! from an [`OffloadView`] and priced by an [`OffloadCostModel`].

mod cost;
mod decision;
mod policy;
mod sources;
mod view;

#[cfg(test)]
mod tests;

use std::time::Duration;

pub use crate::device::{OffloadDevice, OffloadWorkload};
pub use cost::{
    FixedOffloadCost, OffloadCostModel, OffloadCostSource, OffloadCostTerms, OffloadShape,
    OnlineOffloadCost,
};
pub use decision::{
    OffloadDecision, OffloadHeld, OffloadHoldReason, OffloadPlan, OffloadPlanError, OffloadTarget,
    PlannedDispatch,
};
pub use policy::{
    BackgroundGap, BackgroundPacing, ContentionCap, FallbackWait, LatencyBoundedParams,
    LatencyBoundedPolicy, MaxWait, PrimaryDeviceDeferral, ReservationSlack, WorkBalancedPolicy,
    assign_workers,
};
pub use sources::{
    HostMetrics, HostSample, NoHostMetrics, PrimaryDeviceActivity, PublishedCostTerms,
    SharedCostTerms,
};
pub use view::{
    ActiveDispatch, FallbackPolicy, HintEta, HintId, HintTtl, ModelConcurrency, ModelPoolInfo,
    OffloadCostUnits, OffloadHint, OffloadLimits, OffloadModelKey, OffloadPriority, OffloadShare,
    OffloadSlots, OffloadView, OffloadViewError, ProgramResidency, ResidencyTier, TransferBytes,
    UpcomingDispatch, WaitingDispatch,
};

/// Policy time thresholds that can change scheduling eligibility as waiting
/// dispatches age, used to bound waiter sleep intervals.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PolicyWakeDeadlines {
    pub fallback_wait: Option<Duration>,
    pub background_gap: Option<Duration>,
    pub max_wait: Option<Duration>,
}

/// Chooses which waiting dispatches enter the offload device or fall back on one
/// tick. A policy may keep state derived only from its own plans and observed
/// runtimes, so replaying the same views and observations replays the same plans.
pub trait OffloadPolicy<D: OffloadDevice>: Send {
    fn name(&self) -> &'static str;

    fn plan(
        &mut self,
        view: &OffloadView<'_, D>,
        cost: &dyn OffloadCostModel<D>,
    ) -> Result<OffloadDecision, OffloadPlanError>;

    fn observe(&mut self, shape: &OffloadShape<D>, took: Duration);

    fn telemetry(&self) -> Vec<(&'static str, f64)>;

    fn wake_deadlines(&self) -> PolicyWakeDeadlines {
        PolicyWakeDeadlines::default()
    }
}
