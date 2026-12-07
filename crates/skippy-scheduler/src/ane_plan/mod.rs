//! ANE work-unit scheduling seam: what dispatches run on the Apple Neural Engine
//! at one scheduling tick, chosen by an [`AnePolicy`] from an [`AneView`] and
//! priced by an [`AneCostModel`].
//!
//! Mirrors the pure policy seam design: the policy is a function of the view and
//! cost model, assumes nothing about Core ML or E5RT handles, and emits an
//! [`AnePlan`] that cannot violate slot, exclusivity, or fallback invariants.

mod cost;
mod plan;
mod policy;
mod sources;
mod view;

#[cfg(test)]
mod tests;

pub use cost::{AneCostModel, AneCostSource, AneCostTerms, AneShape, FixedAneCost, OnlineAneCost};
pub use plan::{
    AneDecision, AneHeld, AneHoldReason, AnePlan, AnePlanError, AneTarget, PlannedDispatch,
};
pub use policy::{
    ContentionCap, FallbackWait, LatencyBoundedAnePolicy, LatencyBoundedParams, MaxWait,
    WorkBalancedAnePolicy, assign_workers,
};
pub use sources::{
    AneHostMetrics, AneHostSample, NoAneHostMetrics, PublishedAneTerms, SharedAneCostTerms,
};
pub use view::{
    ActiveDispatch, AneCostUnits, AneLimits, AneModelKey, AnePriority, AneShare, AneSlots, AneView,
    AneViewError, AneWorkload, WaitingDispatch,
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
}
