//! Step planning: what one GPU step runs, chosen by a [`StepPolicy`] from a
//! [`StepView`] and priced by a [`StepCostModel`].
//!
//! The policy is a pure function of the view and the cost model, so the
//! direct scheduler, the planned path and the simulator call it the same
//! way, and it assumes nothing about where the rows run. Its output is a
//! [`StepPlan`], which cannot be built outside the view's limits.

mod cost;
mod partition;
mod plan;
mod sources;
mod view;

#[cfg(test)]
mod tests;

pub use cost::{
    CacheCaptureShape, CacheIoCostTerms, CacheRestoreShape, FixedStepCost, MixGainTable,
    MixOrSplit, OnlineStepCost, StepCostModel, StepCostSource, StepCostTerms, StepShape, Ubatch,
};
pub use partition::{
    CacheCapturePolicy, DynamicStallConfig, Exchange, FinishOrder, MaxHold, OutputBoundHint,
    PLANNED_PROMPTS, PartitionParams, SetupAwarePartition, StallCap,
};
pub use plan::{
    CaptureHeld, DecodeRows, Held, HoldReason, PlanError, PlannedCapture, PlannedChunk, StepClass,
    StepDecision, StepPlan,
};
pub use sources::{HostMetrics, HostSample, NoHostMetrics, PublishedTerms, SharedCostTerms};
pub use view::{
    CacheCaptureKind, CacheCaptureOffer, CacheCaptureUrgency, CaptureMode, ChunkGrid, ChunkOffer,
    CohortAlignGroup, EngineFacts, GeneratingRequest, GenerationMode, MinChunk, OfferBelowFloor,
    PrefixKey, PrefixReuse, Share, StepLimits, StepMixing, StepTokens, StepView,
    VerifyBatchCapability, VerifyWidthCapacity, VerifyWindow, ViewError, WaitingPrompt,
};

/// Chooses each step's rows. A policy may keep state, but only state that
/// follows from its own past plans and the steps that ran, so replaying the
/// same views and step times replays the same plans.
pub trait StepPolicy: Send {
    /// The name traces carry.
    fn name(&self) -> &'static str;
    /// The step to run now, or why no valid one exists for this view.
    fn plan(
        &mut self,
        view: &StepView<'_>,
        cost: &dyn StepCostModel,
    ) -> Result<StepDecision, PlanError>;
    /// The step it last planned ran, with this shape, in `took`.
    fn observe(&mut self, shape: &StepShape, took: std::time::Duration);
    /// Its parameters and learned values, for the trace.
    fn telemetry(&self) -> Vec<(&'static str, f64)>;
}
