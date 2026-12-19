//! Iteration-level scheduling policy for Skippy staged serving.
//!
//! The crate owns policy, not a concrete server runtime. Every stage consumes
//! the same [`IterationPlan`], while `skippy-serving` translates work items into
//! native ABI requests.

pub use skippy_ane_scheduler::{ane_plan, ane_scheduler};
mod cache_policy;
mod capacity;
mod config;
#[cfg(feature = "runtime")]
mod engine;
pub mod resource_plan;
#[cfg(feature = "runtime")]
mod sequence;
pub mod speculative;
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
pub use speculative::{
    ADAPTIVE_PROBE_DRAFTS, ADAPTIVE_PROBE_INTERVAL, Acceptance, AdaptiveBlockSession,
    AdaptivePauseToken, BatchDraftCostMicros, BlockChoice, BlockCost, CohortWavePartition,
    DEFAULT_OFF_PRIMARY_GATHER_CAP, DraftCandidate, DraftExecutionMode, DraftOutcome, DraftPlan,
    InvalidDraftOutcome, MIN_SERIAL_SAMPLES, OFF_PRIMARY_ETA_JITTER_MARGIN, OffPrimaryCycleContext,
    OffPrimaryDraftSnapshot, OffPrimaryQueueEta, OffPrimaryWaveTiming, PerLaneCostMicros,
    PrimaryDeviceActivity, PrimaryVerifyCostProfile, SPECULATIVE_COALESCE_WINDOW_CAP,
    SingletonPolicy, SpeculativeBlockPolicy, SpeculativeBucketKey, SpeculativeCostDomain,
    SpeculativeCycleCosts, SpeculativeLoad, SpeculativeModelKey, SpeculativeWaveConfig,
    SpeculativeWavePlan, VerifyBatchSelection, VerifyCandidate, VerifyCohortSnapshot,
    VerifyObservation, VerifyObservationError, VerifyRowCostModel, VerifyWidthCapacity,
    WavePartitionMode, WindowAlignment, choose_block, choose_block_for_domain_with_context,
    choose_block_with_context, choose_block_with_mode, plan_verify_gather,
    should_yield_draft_coalesce, speculative_gather_window,
};
pub use telemetry::{IterationTelemetry, SchedulerMetrics};

/// llama.cpp's hard upper bound for sequence identifiers in one context.
pub const LLAMA_MAX_SEQ: usize = 256;
