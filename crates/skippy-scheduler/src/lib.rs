//! Iteration-level scheduling policy for Skippy staged serving.
//!
//! The crate owns policy, not a concrete server runtime. Every stage consumes
//! the same [`IterationPlan`], while `skippy-serving` translates work items into
//! native ABI requests.

#[cfg(feature = "ane-scheduler")]
pub use skippy_ane_scheduler::{ane_plan, ane_scheduler};
pub use skippy_offload as offload;
mod cache_policy;
mod capacity;
mod config;
#[cfg(feature = "runtime")]
mod engine;
#[cfg(feature = "runtime")]
mod sequence;
pub mod step_plan;
mod telemetry;

pub use cache_policy::{
    CacheAffinity, CacheAwareCandidate, PRIORITY_AGING_TURNS, PriorityPassovers,
    StageCacheAffinity, order_cache_aware_candidates, order_cache_aware_candidates_with_anchor,
    select_cache_aware_candidate,
};
pub use capacity::{
    CapacityDemand, CapacityPlan, ComponentCapacitySnapshot, EvictableCacheEntry,
    plan_component_capacity, rank_eviction_candidates,
};
pub use config::{MemoryComponent, SchedulerConfig};
#[cfg(feature = "runtime")]
pub use engine::{AdmissionError, Scheduler, SchedulerSnapshot};
#[cfg(feature = "runtime")]
pub use sequence::{
    IterationPhase, IterationPlan, IterationPrediction, IterationWork, PrefixRestore,
    PrefixRestoreKind, Sequence, SequenceStatus,
};
pub use telemetry::{IterationTelemetry, SchedulerMetrics};

/// llama.cpp's hard upper bound for sequence identifiers in one context.
pub const LLAMA_MAX_SEQ: usize = 256;
