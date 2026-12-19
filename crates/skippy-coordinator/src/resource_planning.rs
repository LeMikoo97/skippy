use std::num::NonZeroU32;

use skippy_model_artifact::gguf::{GgufCompactMeta, GgufKvCacheQuant};
use skippy_scheduler::MemoryComponent;

use crate::resource_plan::{CostAuthority, FitAutoPolicy, ResourceDecision, ResourcePlanError};

mod view;

use view::StageView;

const DEFAULT_PARALLEL_SLOTS: usize = 4;
/// Auto-planner ceiling on concurrent lanes.
///
/// Matches upstream llama-server: when `--parallel` is left to auto,
/// llama-server picks `n_parallel = 4` and turns on `kv_unified = true`
/// (see `tools/server/server.cpp`,
/// `"n_parallel is set to auto, using n_parallel = 4 and kv_unified = true"`).
///
/// With the default `kv_unified = auto`, Skippy enables a shared KV pool when
/// more than one lane is selected. It allocates `context_length × lane_count`
/// cells so every lane can reach its requested context concurrently. The
/// ceiling of four limits default concurrency independently of pool cost.
///
/// Concrete failure mode that prompted this change: Qwen3-8B on a
/// 32k `n_ctx` got `slots = 16`. Three concurrent agent-shape
/// requests (~14k tokens each — OpenCode system prompt plus tools
/// plus a tool-result follow-up) need ~45k cells in the shared 32k
/// pool; llama's `find_slot` fails on the third request and skippy
/// surfaces it as an HTTP 502 with body `RuntimeError: llama_decode failed`.
///
/// 4 is the same conservative ceiling llama-server uses for the
/// same `kv_unified = true` reason. Operators who know their
/// workload (e.g. all short chat turns, or a single-user MoA host)
/// can still go higher via `parallel_override` /
/// `[models.throughput] parallel = N` in the TOML config.
const MAX_AUTO_PARALLEL_SLOTS: usize = 4;
/// Floor of a planned context length.
const MIN_AUTO_CONTEXT_LENGTH: u32 = 512;
/// Default ceiling on auto-planned context length (128k).
///
/// Some published GGUFs advertise a native window far larger than is useful on
/// a mesh — e.g. the Nemotron family ships 1,048,576-token artifacts. Left
/// unclamped, the auto-planner would try to drive a 1M context, spend the whole
/// KV budget on depth, and starve the parallel lanes that agentic serving needs
/// (or shrink context per-lane below what an agent can use). 128k is the
/// agent-serving sweet spot: deep enough for real tool loops and replay
/// corpora, shallow enough to keep multiple lanes and usable decode throughput.
///
/// This clamp is a `min`, so native windows at or below 128k keep their full
/// native size. It is a *default* only: an explicit `--ctx-size` /
/// `[models] ctx_size` override bypasses planning entirely and can still request
/// the full native window.
///
/// Deepening the default past 128k (toward 256k) is deliberately **not** done
/// here: it is memory-bandwidth-bound, not capacity-bound, and picking the
/// depth safely needs a populated-KV tok/s calibration we do not have yet. That
/// work is tracked as a follow-up (bandwidth-aware context/lane planning).
const MAX_AUTO_CONTEXT_LENGTH: u32 = 131_072;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum RuntimeResourcePlanningProfile {
    /// A dedicated-local launch (no shared mesh-serving surface requested).
    DedicatedLocal,
    /// A shared mesh-serving launch (`--auto` / `--publish` / `--discover` /
    /// `--join`).
    ///
    /// Both profiles currently reserve the same per-lane context in one shared
    /// pool. The distinction is retained for the bandwidth-aware planner.
    SharedMesh,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct RuntimeResourcePlan {
    pub context_length: u32,
    pub slots: usize,
    /// Structured breakdown of the inputs and intermediate results the planner
    /// used, emitted once per model start so every later memory-planning change
    /// is measurable in production logs. `None` only for plans built outside
    /// [`plan_runtime_resources`].
    pub breakdown: Option<RuntimeResourcePlanBreakdown>,
}

impl RuntimeResourcePlan {
    /// Whether the weights, projector and any speculative draft fit the device
    /// and the resource policy did not reject the planned shape. A context the
    /// planner chose fits the budget the cost model gives it. An explicit
    /// override is kept as asked unless a measurement of the same model on
    /// this node proves it cannot fit: the static estimate is not enforced on
    /// an override because it over-counts sliding-window layers whose cache
    /// is window-sized. A plan at the minimum context that the cost model
    /// still proves overruns its budget does not fit, nor does a model whose
    /// declared layer layout the runtime refuses to load.
    pub fn fits(&self) -> bool {
        self.breakdown
            .is_none_or(|breakdown| !breakdown.fit.is_rejected())
    }

    /// The admission pool's memory components as the resource decision exports
    /// them: the planned KV cache and any recurrent state. Empty for a plan
    /// the policy rejected or built without a breakdown.
    pub fn memory_components(&self) -> Vec<MemoryComponent> {
        self.breakdown
            .and_then(|breakdown| breakdown.fit.decision())
            .map_or_else(Vec::new, |decision| decision.to_memory_components())
    }
}

/// What the resource policy concluded about the plan's shape.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum RuntimeResourcePlanFit {
    /// The shape fits the usable post-weight budget: the static estimate
    /// accepted a context the planner chose, or a measurement verified this
    /// shape.
    VerifiedFit(ResourceDecision),
    /// An explicit context and lane count that only the static estimate
    /// priced, so the override is not verified. The resident weights fit the
    /// device.
    UnverifiedOverride(ResourceDecision),
    /// The resident weights exceed the device budget, the cost model proved
    /// the shape overruns the budget left beside them, or the header declares
    /// a layer layout the runtime refuses to load. The last carries no priced
    /// KV: the plan reports the smallest context at a zero rate.
    Rejected(ResourcePlanError),
}

impl RuntimeResourcePlanFit {
    /// The decision behind an accepted plan.
    pub const fn decision(self) -> Option<ResourceDecision> {
        match self {
            Self::VerifiedFit(decision) | Self::UnverifiedOverride(decision) => Some(decision),
            Self::Rejected(_) => None,
        }
    }

    pub const fn is_rejected(self) -> bool {
        matches!(self, Self::Rejected(_))
    }
}

/// The accounting selected at plan time: what the plan holds beside the
/// weights at its shape, priced by the static estimate or by the prior
/// compatible load's measured buffers, and what the policy concluded about it.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct RuntimeResourcePlanBreakdown {
    pub vram_bytes: u64,
    pub model_bytes: u64,
    /// Projector bytes charged to the same pool as the weights (`0` when the
    /// model has no projector). Reported separately from `model_bytes` so a
    /// fit can be read back from production logs.
    pub projector_bytes: u64,
    /// Bytes a planned speculative draft holds beside the weights: its own
    /// weights plus the extra recurrent rollback snapshots its verify windows
    /// need (`0` without a draft).
    pub speculative_bytes: u64,
    /// Post-weight bytes the cost model's utilization target lets the plan
    /// fill: 85% of what the weights leave under the static estimate, 88%
    /// under a measurement.
    pub usable_post_weight_budget_bytes: u64,
    /// What the plan may hold for KV: the usable budget less its compute and
    /// recurrent charges.
    pub kv_budget_bytes: u64,
    /// Planned unified KV allocation at the plan's context length and lanes,
    /// in bytes.
    pub planned_kv_bytes: u64,
    /// Per-token KV cost the plan was priced at, per lane.
    pub kv_bytes_per_token: u64,
    /// Recurrent state the plan holds beside the KV (`0` unless the cost
    /// terms carry any).
    pub recurrent_bytes: u64,
    /// Compute charge held outside `kv_budget_bytes`: the worst-case logits
    /// graph under the static estimate, the lane-scaled measured compute
    /// buffers under a measurement.
    pub compute_charge_bytes: u64,
    /// Whether the static estimate or a measurement priced the plan.
    pub cost_authority: CostAuthority,
    pub fit: RuntimeResourcePlanFit,
    pub slots: usize,
    pub context_length: u32,
    /// True when slots came from the flat auto default rather than an
    /// explicit override.
    pub slots_auto: bool,
    /// True when the context length came from planning rather than an
    /// explicit override.
    pub context_auto: bool,
}

#[derive(Clone, Copy, Debug)]
pub struct RuntimeResourcePlanInput<'a> {
    /// An explicit `--ctx-size`, kept as asked whatever the static estimate
    /// says about it; a measurement of the same model on this node still gets
    /// to reject it. `None` or `Some(0)` lets the planner size the context.
    pub ctx_size_override: Option<u32>,
    pub parallel_override: Option<usize>,
    /// Model weight bytes **local to this node**.  For a split/layer-package
    /// load, pass only this node's share of the model weights.
    pub model_bytes: u64,
    /// Bytes the multimodal projector will hold in the same device pool as the
    /// model weights. `0` when the model has no projector.
    ///
    /// The projector is loaded *after* the text model on the direct `--gguf`
    /// path, and nothing charged it to the fit before this field existed: a
    /// plan that spent the last of the pool on weights and KV left the
    /// projector's allocation to fail, and upstream `mtmd` dereferences the
    /// NULL buffer instead of returning an error (mesh-llm#1166). Charging it
    /// here reserves the room, which is what upstream `llama-server` does with
    /// `mtmd_get_memory_usage` charged into its fit target.
    pub projector_bytes: u64,
    pub vram_bytes: u64,
    pub metadata: Option<&'a GgufCompactMeta>,
    /// The KV cache quant that will be used. The default is F16.
    /// Only differs when the user explicitly selects another cache type.
    pub kv_cache_quant: GgufKvCacheQuant,
    /// Fraction of the model's layers that reside on this node (0.0–1.0).
    /// `None` means the whole model is local (fraction = 1.0).
    pub local_layer_fraction: Option<f64>,
    pub planning_profile: RuntimeResourcePlanningProfile,
    /// Measured native buffer footprint from a prior context init of the same
    /// model on this node (compute + KV buffer sizes and the context length
    /// they were measured at). A usable footprint prices the plan in place of
    /// the static estimate: a planned context is sized to the measured budget,
    /// an override is verified against it. An unusable one (zero context, KV
    /// or lanes) falls back to the static estimate.
    pub measured_buffers: Option<MeasuredBufferFootprint>,
}

/// A speculative draft that will attach to the planned model, charged to the
/// same pool before context is sized.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct PlannedSpeculativeDraft {
    /// Draft weight bytes.
    pub weight_bytes: u64,
    /// Recurrent rollback depth (`n_rs_seq`) the target needs to verify the
    /// draft's longest window in place.
    pub recurrent_rollback_tokens: u32,
    /// KV bytes the draft context holds per target-context token per lane.
    /// The draft context is sized to the target's, so its KV grows with the
    /// planned context and is charged beside the target's KV.
    pub kv_bytes_per_token: u64,
    /// Compute buffers the draft context holds beside its weights.
    pub compute_bytes: u64,
}

/// Measured native buffer sizes from one context init, the ground truth the
/// measured cost model charges in place of the static estimate.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct MeasuredBufferFootprint {
    /// Compute-graph buffer(s) at context init, bytes.
    pub compute_bytes: u64,
    /// Total KV buffer for `lane_count` lanes at `context_length` per lane, bytes.
    pub kv_bytes: u64,
    /// Per-lane context length the KV buffer was measured at.
    pub context_length: u32,
    /// Realized lane count the buffers were measured at, rather than a requested
    /// count that the native workload may have clamped. Omit the footprint when
    /// that allocation cannot be established. Compute buffers scale
    /// ~linearly with lanes (measured 399/783/1551 MiB at 2/4/8 lanes on the
    /// 5080 for granite), so a plan resolving a different lane count scales
    /// the compute charge by the lane ratio.
    pub lane_count: u32,
}

/// Plan context length and parallel slots.
///
/// Strategy: maximise context up to `min(native, MAX_AUTO_CONTEXT_LENGTH)` (the
/// 128k agent-serving default ceiling) using the provided KV quant (default
/// F16) and resolved lane count. No negotiation —
/// the quant is decided upstream, and an explicit `--ctx-size` override
/// bypasses context planning entirely.
pub fn plan_runtime_resources(input: RuntimeResourcePlanInput<'_>) -> RuntimeResourcePlan {
    plan_runtime_resources_with_draft(input, None)
}

/// [`plan_runtime_resources`] with room held for a speculative draft, so a
/// tight machine plans a shallower context instead of running out of memory.
///
/// The stage is priced as one [`crate::resource_plan::ResourceView`] under
/// [`FitAutoPolicy`]: by the static estimate before any load, and by the
/// measured buffers of a prior load when the input carries them. The policy
/// sizes the context within the view's constraints and verifies an override
/// only against a measurement; whatever it concludes is the plan's
/// [`RuntimeResourcePlanFit`].
pub fn plan_runtime_resources_with_draft(
    input: RuntimeResourcePlanInput<'_>,
    draft: Option<PlannedSpeculativeDraft>,
) -> RuntimeResourcePlan {
    let slots_auto = input.parallel_override.is_none();
    let slots = input
        .parallel_override
        .unwrap_or_else(planned_parallel_slots)
        .max(1);
    let policy = FitAutoPolicy::new()
        .with_auto_context_bounds(
            NonZeroU32::new(MIN_AUTO_CONTEXT_LENGTH).expect("512 is non-zero"),
            NonZeroU32::new(MAX_AUTO_CONTEXT_LENGTH).expect("131_072 is non-zero"),
        )
        .expect("512 <= 131_072");
    let stage = StageView::new(&input, draft, slots);
    let priced = stage.decide(&policy);
    RuntimeResourcePlan {
        context_length: priced.shape.context_length.get(),
        slots,
        breakdown: Some(stage.breakdown(priced, slots_auto)),
    }
}

/// Plan the number of concurrent lanes to run at the chosen context depth.
///
/// Auto uses four lanes; context depth is subsequently sized against the
/// resulting unified pool. Operators can override the lane count.
///
/// Recurrent/SSM layers do keep per-lane state; that per-lane cost is accounted
/// for by the split topology planner and is bounded here by the 4-lane cap. A
/// finer single-node recurrent-aware bound is left to the bandwidth-aware
/// planner follow-up.
fn planned_parallel_slots() -> usize {
    // llama-server's conservative unified-KV auto default, never above our
    // safety cap. Context planning accounts for the resulting pool size.
    DEFAULT_PARALLEL_SLOTS.min(MAX_AUTO_PARALLEL_SLOTS)
}

#[cfg(test)]
mod tests;
