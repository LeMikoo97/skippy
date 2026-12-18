//! The stage as the resource policy sees it: the bytes it holds resident, the
//! constraints on its context and lanes, and the cost model that prices it.

use std::num::{NonZeroU32, NonZeroU64, NonZeroUsize};

use skippy_model_artifact::gguf::{DEFAULT_RECURRENT_STATE_PLANES, GgufCompactMeta};

use super::{
    MAX_AUTO_CONTEXT_LENGTH, MIN_AUTO_CONTEXT_LENGTH, PlannedSpeculativeDraft,
    RuntimeResourcePlanBreakdown, RuntimeResourcePlanFit, RuntimeResourcePlanInput,
};
use crate::resource_plan::{
    ContextConstraint, DraftMemorySpec, FitAutoPolicy, FitVerdict, LaneConstraint, LayerSpan,
    MemoryCostModel, MemoryFootprint, ObservedBuffers, OnlineMemoryCost, ResourcePlanError,
    ResourcePolicy, ResourceShape, ResourceView, StaticMemoryCost, StaticMemorySpec,
};

/// Native recurrent sequences a lane keeps for its draft: the current one and
/// the rollback slot a verify window restores to.
const NATIVE_SEQUENCES_PER_LANE: u64 = 2;

const DEFAULT_CONTEXT_LENGTH: u32 = 4096;
const FALLBACK_CONTEXT_8K_FREE_BYTES: u64 = 3_000_000_000;
const FALLBACK_CONTEXT_16K_FREE_BYTES: u64 = 6_000_000_000;
const FALLBACK_CONTEXT_32K_FREE_BYTES: u64 = 12_000_000_000;
const FALLBACK_CONTEXT_64K_FREE_BYTES: u64 = 30_000_000_000;

/// Tokens in the micro-batch llama.cpp reserves its worst-case graph for, its
/// default `n_ubatch`. A larger `n_ubatch` the operator sets is picked up by
/// the measured footprint once the model has loaded.
const DEFAULT_UBATCH_TOKENS: u64 = 512;

/// Copies of the logits the worst-case graph holds: the output projection's,
/// and the backend samplers' once every lane has one. On a Radeon 780M
/// (Vulkan) the compute buffer for a 151,936-token vocabulary is 319 MiB
/// before the samplers are set and 616 MiB after, at one, two or four lanes.
const WORST_CASE_LOGITS_COPIES: u64 = 2;

/// The stage's view beside what the plan reports about it.
pub(super) struct StageView {
    view: ResourceView,
    cost: StageCost,
    vram_bytes: u64,
    lanes: NonZeroUsize,
    /// The smallest context the constraints allow: what a rejected plan
    /// reports.
    smallest_context: NonZeroU32,
    /// A layer layout the runtime refuses to load, when the header declares
    /// one: the plan is rejected with it before any shape is priced.
    refused: Option<ResourcePlanError>,
}

/// What prices the stage: the static estimate, or the prior load's measured
/// buffers when they are usable.
pub(super) enum StageCost {
    Static(StaticMemoryCost),
    Measured(OnlineMemoryCost),
}

/// What the policy said about the stage, with the numbers it said it about.
pub(super) struct Priced {
    pub(super) shape: ResourceShape,
    pub(super) footprint: MemoryFootprint,
    pub(super) usable_post_weight_budget_bytes: u64,
    pub(super) fit: RuntimeResourcePlanFit,
}

impl StageView {
    pub(super) fn new(
        input: &RuntimeResourcePlanInput<'_>,
        draft: Option<PlannedSpeculativeDraft>,
        lanes: usize,
    ) -> Self {
        let lanes = NonZeroUsize::new(lanes).expect("lanes are at least one");
        let native_context = input
            .metadata
            .and_then(|metadata| NonZeroU32::new(metadata.context_length));
        let mut view = ResourceView {
            // A budget of zero bytes (no device to budget on) still has to be
            // a budget: one byte, which no weights fit beside.
            device_budget_bytes: NonZeroU64::new(input.vram_bytes).unwrap_or(NonZeroU64::MIN),
            model_bytes: input.model_bytes,
            projector_bytes: input.projector_bytes,
            draft: draft.map(|draft| draft_memory_spec(input.metadata, draft)),
            native_context,
            context: ContextConstraint::Auto,
            lanes: LaneConstraint::Exact(lanes),
            stage_layers: stage_layers(input),
        };
        let free_bytes = input
            .vram_bytes
            .saturating_sub(view.resident_bytes_for_lanes(lanes));
        let cost = measured_cost(input).map_or_else(
            || StageCost::Static(static_cost(input)),
            StageCost::Measured,
        );
        let measured = matches!(cost, StageCost::Measured(_));
        let (context, smallest_context) =
            context_constraint(input, native_context, free_bytes, measured);
        view.context = context;
        Self {
            view,
            cost,
            vram_bytes: input.vram_bytes,
            lanes,
            smallest_context,
            refused: refused_layout(input),
        }
    }

    /// Run the policy over the view and keep its numbers whichever way it
    /// concludes.
    pub(super) fn decide(&self, policy: &FitAutoPolicy) -> Priced {
        // A layout the runtime refuses has no estimate to plan with: a zero
        // KV rate would otherwise fit any context the constraints allow.
        let planned = match self.refused {
            Some(error) => Err(error),
            None => policy.plan(&self.view, self.cost.as_model()),
        };
        match planned {
            Ok(decision) => Priced {
                shape: decision.shape(),
                footprint: decision.footprint(),
                usable_post_weight_budget_bytes: decision.usable_post_weight_budget_bytes(),
                fit: match decision.verdict() {
                    FitVerdict::VerifiedFit => RuntimeResourcePlanFit::VerifiedFit(decision),
                    FitVerdict::UnverifiedOverride => {
                        RuntimeResourcePlanFit::UnverifiedOverride(decision)
                    }
                },
            },
            Err(
                error @ ResourcePlanError::OverBudget {
                    shape,
                    footprint,
                    usable_post_weight_budget,
                    ..
                },
            ) => Priced {
                shape,
                footprint,
                usable_post_weight_budget_bytes: usable_post_weight_budget,
                fit: RuntimeResourcePlanFit::Rejected(error),
            },
            // Every candidate context down to the smallest was priced and none
            // fit; the policy reports the last one it tried.
            Err(
                error @ ResourcePlanError::NoFeasibleShape {
                    attempted_lanes,
                    last_footprint,
                    usable_post_weight_budget,
                },
            ) => Priced {
                shape: ResourceShape {
                    context_length: self.smallest_context,
                    lanes: attempted_lanes,
                },
                footprint: last_footprint,
                usable_post_weight_budget_bytes: usable_post_weight_budget,
                fit: RuntimeResourcePlanFit::Rejected(error),
            },
            // The resident weights exceed the device, or the constraints admit
            // no context at all: price the shape the plan reports so it still
            // says what it would hold.
            Err(error) => {
                let shape = ResourceShape {
                    context_length: self.unpriced_context(),
                    lanes: self.lanes,
                };
                Priced {
                    shape,
                    footprint: self.cost.as_model().price(&self.view, shape),
                    usable_post_weight_budget_bytes: self.usable_post_weight_budget(),
                    fit: RuntimeResourcePlanFit::Rejected(error),
                }
            }
        }
    }

    /// The plan's accounting: the priced numbers beside the resident parts.
    pub(super) fn breakdown(
        &self,
        priced: Priced,
        slots_auto: bool,
    ) -> RuntimeResourcePlanBreakdown {
        let footprint = priced.footprint;
        let speculative_bytes = self
            .view
            .resident_bytes_for_lanes(self.lanes)
            .saturating_sub(self.view.model_bytes)
            .saturating_sub(self.view.projector_bytes);
        RuntimeResourcePlanBreakdown {
            vram_bytes: self.vram_bytes,
            model_bytes: self.view.model_bytes,
            projector_bytes: self.view.projector_bytes,
            speculative_bytes,
            usable_post_weight_budget_bytes: priced.usable_post_weight_budget_bytes,
            kv_budget_bytes: priced
                .usable_post_weight_budget_bytes
                .saturating_sub(footprint.compute_bytes)
                .saturating_sub(footprint.recurrent_bytes),
            planned_kv_bytes: footprint.kv_bytes,
            kv_bytes_per_token: footprint.kv_bytes_per_token,
            recurrent_bytes: footprint.recurrent_bytes,
            compute_charge_bytes: footprint.compute_bytes,
            cost_authority: footprint.authority,
            fit: priced.fit,
            slots: self.lanes.get(),
            context_length: priced.shape.context_length.get(),
            slots_auto,
            context_auto: !matches!(self.view.context, ContextConstraint::Exact(_)),
        }
    }

    /// The context of a plan the policy rejected before pricing any: the top
    /// of the ladder when nothing prices KV to size a context by, the smallest
    /// context otherwise.
    fn unpriced_context(&self) -> NonZeroU32 {
        match self.view.context {
            ContextConstraint::Bounded(bounds) => bounds.max(),
            _ => self.smallest_context,
        }
    }

    /// The budget the policy gives the plan's lanes: the cost model's
    /// utilization target over what the weights leave.
    fn usable_post_weight_budget(&self) -> u64 {
        let free_bytes = self
            .view
            .device_budget_bytes
            .get()
            .saturating_sub(self.view.resident_bytes_for_lanes(self.lanes));
        self.cost.as_model().utilization_target().apply(free_bytes)
    }
}

impl StageCost {
    pub(super) fn as_model(&self) -> &dyn MemoryCostModel {
        match self {
            Self::Static(cost) => cost,
            Self::Measured(cost) => cost,
        }
    }
}

/// The operator's context when given; otherwise the planner's bounds, with
/// the smallest context the bounds allow.
///
/// With a per-token KV price the context is sized up to the native window
/// (`Auto`). Without one — no metadata, no native window, or heads the quant
/// cannot price — nothing can size a context against the budget, so the
/// free-bytes ladder bounds it instead. A usable measurement always prices KV
/// per token, whatever the header declares.
fn context_constraint(
    input: &RuntimeResourcePlanInput<'_>,
    native_context: Option<NonZeroU32>,
    free_bytes: u64,
    measured: bool,
) -> (ContextConstraint, NonZeroU32) {
    if let Some(context_length) = input.ctx_size_override.and_then(NonZeroU32::new) {
        return (ContextConstraint::Exact(context_length), context_length);
    }
    match unplanned_context_bound(input, free_bytes, measured) {
        None => {
            let largest = native_context
                .map_or(MAX_AUTO_CONTEXT_LENGTH, |native| {
                    native.get().min(MAX_AUTO_CONTEXT_LENGTH)
                })
                .max(1);
            let smallest = NonZeroU32::new(MIN_AUTO_CONTEXT_LENGTH.min(largest))
                .expect("the native window is at least one token");
            (ContextConstraint::Auto, smallest)
        }
        Some(largest) => {
            let smallest = NonZeroU32::new(MIN_AUTO_CONTEXT_LENGTH).expect("512 is non-zero");
            let largest = NonZeroU32::new(largest).expect("the ladder starts at 4096");
            let smallest = smallest.min(largest);
            let bounds = ContextConstraint::bounded(smallest, largest)
                .expect("the smallest bound is at most the largest");
            (bounds, smallest)
        }
    }
}

/// The context ceiling for a plan without a per-token KV price: `None` when
/// the cost can size the context against the budget. A usable measurement
/// does so on its own; the static estimate needs the header and a quant that
/// can price its KV.
fn unplanned_context_bound(
    input: &RuntimeResourcePlanInput<'_>,
    free_bytes: u64,
    measured: bool,
) -> Option<u32> {
    if measured {
        return None;
    }
    let fallback = fallback_context_length(free_bytes);
    let Some(metadata) = input.metadata else {
        return Some(fallback);
    };
    let native_context = metadata.context_length;
    if native_context == 0 {
        return Some(fallback);
    }
    // The quant cannot price this header's KV, so nothing sizes a context
    // against the budget: the ladder's pick is capped at the native window.
    if input
        .kv_cache_quant
        .kv_cache_bytes_per_token(metadata)
        .is_some()
    {
        return None;
    }
    Some(fallback.min(native_context))
}

/// A header whose layer layout the runtime refuses to load: a loop it
/// rejects or one past its slot cap, or the loop architecture with no loop to
/// run. Such a model never opens, so no estimate may stand in for its KV. A
/// header that merely lacks the fields to price KV is not refused: it keeps
/// the zero-rate estimate and the ladder.
fn refused_layout(input: &RuntimeResourcePlanInput<'_>) -> Option<ResourcePlanError> {
    input
        .metadata
        .is_some_and(|metadata| metadata.executed_layer_visit_count().is_none())
        .then_some(ResourcePlanError::LayoutRefused)
}

/// The layers this stage holds. A whole-model stage holds the output head; a
/// pipeline stage holding a fraction of the layers may not, and holds KV for
/// its own layers only.
fn stage_layers(input: &RuntimeResourcePlanInput<'_>) -> LayerSpan {
    let Some(fraction) = input
        .local_layer_fraction
        .filter(|fraction| *fraction > 0.0 && *fraction < 1.0)
    else {
        return LayerSpan::Full;
    };
    let Some(total_stored) = input
        .metadata
        .and_then(|metadata| NonZeroU32::new(metadata.layer_count))
        .filter(|total_stored| total_stored.get() > 1)
    else {
        return LayerSpan::Full;
    };
    let held = (f64::from(total_stored.get()) * fraction)
        .round()
        .clamp(1.0, f64::from(total_stored.get() - 1));
    LayerSpan::range(0, held as u32, total_stored, false).expect("1 <= held < total_stored")
}

/// The static estimate from the artifact's header: every executed layer visit's
/// KV at the requested quant, and the logits floor for the output head. The
/// KV is the whole model's; the stage's layer span scales it. Per-lane
/// recurrent state is accounted for by the split topology planner.
fn static_cost(input: &RuntimeResourcePlanInput<'_>) -> StaticMemoryCost {
    StaticMemoryCost::new(StaticMemorySpec {
        kv_bytes_per_token: input
            .metadata
            .and_then(|metadata| input.kv_cache_quant.kv_cache_bytes_per_token(metadata))
            .unwrap_or(0),
        sliding_window_tokens: None,
        sliding_kv_bytes_per_token: 0,
        recurrent_bytes_per_lane: 0,
        logits_compute_floor_bytes: input.metadata.map_or(0, logits_compute_floor),
    })
}

/// The prior load's buffers as a cost model. `None` when the footprint is
/// structurally unusable (zero context, KV or lanes), leaving the static
/// estimate to answer. Compute buffers are charged linearly through the
/// origin across lanes (measured 399/783/1551 MiB at 2/4/8 lanes on the 5080
/// for granite), so no fixed share is carved out of the observation.
fn measured_cost(input: &RuntimeResourcePlanInput<'_>) -> Option<OnlineMemoryCost> {
    let measured = input.measured_buffers?;
    let measured_lanes = usize::try_from(measured.lane_count).ok()?;
    let shape = ResourceShape {
        context_length: NonZeroU32::new(measured.context_length)?,
        lanes: NonZeroUsize::new(measured_lanes)?,
    };
    if measured.kv_bytes == 0 {
        return None;
    }
    Some(OnlineMemoryCost::from_observation(
        shape,
        ObservedBuffers {
            kv_bytes: measured.kv_bytes,
            compute_bytes: measured.compute_bytes,
            recurrent_bytes: 0,
        },
        0,
    ))
}

/// The draft as the view charges it: its weights and compute buffers are
/// resident beside the target's, its KV grows with the planned context per
/// token, and a verify window deeper than the default rollback needs extra
/// recurrent-state planes per native sequence — `rollback + 1` planes instead
/// of three, two native sequences to a lane.
fn draft_memory_spec(
    metadata: Option<&GgufCompactMeta>,
    draft: PlannedSpeculativeDraft,
) -> DraftMemorySpec {
    let planes = u64::from(draft.recurrent_rollback_tokens).saturating_add(1);
    let extra_planes = planes.saturating_sub(DEFAULT_RECURRENT_STATE_PLANES);
    DraftMemorySpec {
        weight_bytes: draft.weight_bytes,
        compute_bytes: draft.compute_bytes,
        kv_bytes_per_token: draft.kv_bytes_per_token,
        extra_recurrent_plane_bytes_per_lane: metadata
            .map_or(
                0,
                GgufCompactMeta::recurrent_plane_bytes_per_native_sequence,
            )
            .saturating_mul(extra_planes)
            .saturating_mul(NATIVE_SEQUENCES_PER_LANE),
    }
}

/// Compute bytes the worst-case graph needs for logits whatever the budget:
/// `n_ubatch` outputs of `vocab_size` f32 values, per copy. Only the node that
/// holds the output head computes logits.
fn logits_compute_floor(metadata: &GgufCompactMeta) -> u64 {
    u64::from(metadata.vocab_size)
        .saturating_mul(DEFAULT_UBATCH_TOKENS)
        .saturating_mul(std::mem::size_of::<f32>() as u64)
        .saturating_mul(WORST_CASE_LOGITS_COPIES)
}

/// Context for a plan that cannot price KV per token, by the bytes the weights
/// leave on the device.
fn fallback_context_length(free_bytes: u64) -> u32 {
    if free_bytes >= FALLBACK_CONTEXT_64K_FREE_BYTES {
        65_536
    } else if free_bytes >= FALLBACK_CONTEXT_32K_FREE_BYTES {
        32_768
    } else if free_bytes >= FALLBACK_CONTEXT_16K_FREE_BYTES {
        16_384
    } else if free_bytes >= FALLBACK_CONTEXT_8K_FREE_BYTES {
        8192
    } else {
        DEFAULT_CONTEXT_LENGTH
    }
}
