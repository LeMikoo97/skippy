//! ANE work-unit scheduling seam: what dispatches run on the Apple Neural Engine
//! at one scheduling tick, chosen by an [`AnePolicy`] from an [`AneView`] and
//! priced by an [`AneCostModel`].

mod cost;
mod plan;
mod policy;
mod sources;
mod view;

#[cfg(test)]
mod tests;

pub(crate) use cost::OffloadSharedCost;
pub use cost::{AneCostModel, AneCostSource, AneCostTerms, AneShape, FixedAneCost, OnlineAneCost};
pub use plan::{
    AneDecision, AneHeld, AneHoldReason, AnePlan, AnePlanError, AneTarget, PlannedDispatch,
};
pub use policy::{
    BackgroundGap, BackgroundPacing, ContentionCap, FallbackWait, LatencyBoundedAnePolicy,
    LatencyBoundedParams, MaxWait, PrimaryDeviceDeferral, ReservationSlack, WorkBalancedAnePolicy,
    assign_workers,
};
pub use sources::{
    AneHostMetrics, AneHostSample, NoAneHostMetrics, PrimaryDeviceActivity, PublishedAneTerms,
    SharedAneCostTerms,
};
pub use view::{
    ActiveDispatch, AneCostUnits, AneHint, AneHintEta, AneHintId, AneHintTtl, AneLimits,
    AneModelKey, AneModelPoolInfo, AnePriority, AneResidencyTier, AneShare, AneSlots,
    AneTransferBytes, AneUpcomingDispatch, AneView, AneViewError, AneWorkload, AppleNeuralEngine,
    FallbackPolicy, ModelConcurrency, ProgramResidency, WaitingDispatch,
};

use std::time::Duration;

/// Chooses which waiting dispatches enter the ANE or fall back to CPU on one tick.
/// A policy may keep state derived only from its own plans and observed runtimes,
/// so replaying the same views and observations replays the same plans.
pub trait AnePolicy: Send {
    fn name(&self) -> &'static str;

    fn plan(
        &mut self,
        view: &AneView<'_>,
        cost: &dyn AneCostModel,
    ) -> Result<AneDecision, AnePlanError>;

    fn observe(&mut self, shape: &AneShape, took: Duration);

    fn telemetry(&self) -> Vec<(&'static str, f64)>;

    fn wake_deadlines(&self) -> skippy_offload::plan::PolicyWakeDeadlines {
        skippy_offload::plan::PolicyWakeDeadlines::default()
    }
}
