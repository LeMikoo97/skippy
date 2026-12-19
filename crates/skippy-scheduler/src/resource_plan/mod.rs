//! Resource planning: sizing context depth and parallel lanes from a
//! [`ResourceView`] and [`MemoryCostModel`] under a [`ResourcePolicy`].

mod cost;
mod plan;
mod policy;
mod view;

#[cfg(test)]
mod tests;

pub use cost::{
    CostAuthority, MeasuredMemoryTerms, MemoryCostModel, MemoryFootprint, ObservedBuffers,
    OnlineMemoryCost, ResourceShape, StaticMemoryCost, StaticMemorySpec,
};
pub use plan::{FitVerdict, ResourceDecision, ResourcePlanError};
pub use policy::{DecodeLatencyCap, FitAutoPolicy, OverrideVerification, ResourcePolicy};
pub use view::{
    BoundedContext, ContextConstraint, DraftMemorySpec, LaneConstraint, LayerRange, LayerSpan,
    ResourceView, ResourceViewError, UtilizationTarget,
};
