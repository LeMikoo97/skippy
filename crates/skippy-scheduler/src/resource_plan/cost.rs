use std::num::{NonZeroU32, NonZeroUsize};

use super::view::{ResourceView, UtilizationTarget};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ResourceShape {
    pub context_length: NonZeroU32,
    pub lanes: NonZeroUsize,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CostAuthority {
    StaticEstimate,
    Measured,
}

impl CostAuthority {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::StaticEstimate => "static_estimate",
            Self::Measured => "measured",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MemoryFootprint {
    pub resident_bytes: u64,
    pub kv_bytes: u64,
    pub recurrent_bytes: u64,
    pub compute_bytes: u64,
    pub kv_bytes_per_token: u64,
    pub authority: CostAuthority,
}

impl MemoryFootprint {
    pub const fn post_weight_bytes(&self) -> u64 {
        self.kv_bytes
            .saturating_add(self.recurrent_bytes)
            .saturating_add(self.compute_bytes)
    }

    pub const fn total_bytes(&self) -> u64 {
        self.resident_bytes.saturating_add(self.post_weight_bytes())
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ObservedBuffers {
    pub kv_bytes: u64,
    pub compute_bytes: u64,
    pub recurrent_bytes: u64,
}

pub trait MemoryCostModel: Send + Sync {
    fn authority(&self) -> CostAuthority;
    fn utilization_target(&self) -> UtilizationTarget;
    fn price(&self, view: &ResourceView, shape: ResourceShape) -> MemoryFootprint;
    fn observe(&mut self, shape: ResourceShape, observed: ObservedBuffers);
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct StaticMemorySpec {
    pub kv_bytes_per_token: u64,
    pub sliding_window_tokens: Option<NonZeroU32>,
    pub sliding_kv_bytes_per_token: u64,
    pub recurrent_bytes_per_lane: u64,
    pub logits_compute_floor_bytes: u64,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct StaticMemoryCost {
    pub spec: StaticMemorySpec,
    pub utilization: UtilizationTarget,
}

impl StaticMemoryCost {
    pub const fn new(spec: StaticMemorySpec) -> Self {
        Self {
            spec,
            utilization: UtilizationTarget::STATIC_DEFAULT,
        }
    }

    pub const fn with_utilization(mut self, utilization: UtilizationTarget) -> Self {
        self.utilization = utilization;
        self
    }
}

fn scale_by_fraction(bytes: u64, fraction: f64) -> u64 {
    if fraction < 1.0 && fraction > 0.0 {
        ((bytes as f64) * fraction).ceil() as u64
    } else if fraction <= 0.0 {
        0
    } else {
        bytes
    }
}

impl MemoryCostModel for StaticMemoryCost {
    fn authority(&self) -> CostAuthority {
        CostAuthority::StaticEstimate
    }

    fn utilization_target(&self) -> UtilizationTarget {
        self.utilization
    }

    fn price(&self, view: &ResourceView, shape: ResourceShape) -> MemoryFootprint {
        let resident_bytes = view.resident_bytes_for_lanes(shape.lanes);
        let lanes = u64::try_from(shape.lanes.get()).unwrap_or(u64::MAX);
        let ctx = u64::from(shape.context_length.get());
        let fraction = view.stage_layers.fraction();

        let draft_kv = view.draft.map_or(0, |draft| draft.kv_bytes_per_token);
        let global_kv_per_token =
            scale_by_fraction(self.spec.kv_bytes_per_token, fraction).saturating_add(draft_kv);
        let global_kv_bytes = global_kv_per_token
            .saturating_mul(ctx)
            .saturating_mul(lanes);

        let (sliding_kv_per_token, sliding_kv_bytes) = match self.spec.sliding_window_tokens {
            Some(window) => {
                let per_tok = scale_by_fraction(self.spec.sliding_kv_bytes_per_token, fraction);
                let effective_window = u64::from(shape.context_length.get().min(window.get()));
                (
                    per_tok,
                    per_tok
                        .saturating_mul(effective_window)
                        .saturating_mul(lanes),
                )
            }
            None => (0, 0),
        };

        let kv_bytes = global_kv_bytes.saturating_add(sliding_kv_bytes);
        let kv_bytes_per_token = global_kv_per_token.saturating_add(sliding_kv_per_token);
        let recurrent_bytes = self.spec.recurrent_bytes_per_lane.saturating_mul(lanes);

        let compute_bytes = if view.stage_layers.holds_output_head() {
            self.spec.logits_compute_floor_bytes
        } else {
            0
        };

        MemoryFootprint {
            resident_bytes,
            kv_bytes,
            recurrent_bytes,
            compute_bytes,
            kv_bytes_per_token,
            authority: CostAuthority::StaticEstimate,
        }
    }

    fn observe(&mut self, _shape: ResourceShape, _observed: ObservedBuffers) {}
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct MeasuredMemoryTerms {
    pub fixed_compute_bytes: u64,
    pub per_lane_compute_bytes: u64,
    pub per_cell_kv_bytes: u64,
    pub per_lane_recurrent_bytes: u64,
}

/// Memory prices from one aggregate KV rate per cell. Without a window,
/// KV scales linearly with context. Sliding-window callers must provide
/// the window with [`Self::with_sliding_window`].
///
/// A measurement within the window cannot distinguish global from sliding
/// KV. Capping their combined rate beyond the window can underestimate
/// global or draft KV. Use an observation above the window for such models.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct OnlineMemoryCost {
    terms: MeasuredMemoryTerms,
    utilization: UtilizationTarget,
    fixed_compute_floor_bytes: u64,
    sliding_window_tokens: Option<NonZeroU32>,
    observed_context_length: NonZeroU32,
}

impl OnlineMemoryCost {
    /// Explicit per-cell terms describe one token in the linear regime.
    pub const fn new(terms: MeasuredMemoryTerms) -> Self {
        Self {
            terms,
            utilization: UtilizationTarget::MEASURED_DEFAULT,
            fixed_compute_floor_bytes: terms.fixed_compute_bytes,
            sliding_window_tokens: None,
            observed_context_length: NonZeroU32::MIN,
        }
    }

    pub fn from_observation(
        shape: ResourceShape,
        observed: ObservedBuffers,
        fixed_compute_floor_bytes: u64,
    ) -> Self {
        let terms = decompose_observation(shape, observed, fixed_compute_floor_bytes);
        Self {
            terms,
            utilization: UtilizationTarget::MEASURED_DEFAULT,
            fixed_compute_floor_bytes,
            sliding_window_tokens: None,
            observed_context_length: shape.context_length,
        }
    }

    pub const fn with_sliding_window(mut self, window: NonZeroU32) -> Self {
        self.sliding_window_tokens = Some(window);
        self
    }

    pub const fn with_utilization(mut self, utilization: UtilizationTarget) -> Self {
        self.utilization = utilization;
        self
    }

    pub const fn with_fixed_compute_floor(mut self, floor_bytes: u64) -> Self {
        self.fixed_compute_floor_bytes = floor_bytes;
        self
    }

    pub const fn terms(&self) -> MeasuredMemoryTerms {
        self.terms
    }
}

fn decompose_observation(
    shape: ResourceShape,
    observed: ObservedBuffers,
    fixed_compute_floor_bytes: u64,
) -> MeasuredMemoryTerms {
    let lanes = u64::try_from(shape.lanes.get()).unwrap_or(u64::MAX);
    let cells = u128::from(shape.context_length.get()).saturating_mul(u128::from(lanes));
    let per_cell_kv_bytes = u128::from(observed.kv_bytes)
        .div_ceil(cells)
        .min(u128::from(u64::MAX)) as u64;
    let fixed_compute_bytes = observed.compute_bytes.min(fixed_compute_floor_bytes);
    let per_lane_compute_bytes = observed
        .compute_bytes
        .saturating_sub(fixed_compute_bytes)
        .div_ceil(lanes);
    let per_lane_recurrent_bytes = observed.recurrent_bytes.div_ceil(lanes);
    MeasuredMemoryTerms {
        fixed_compute_bytes,
        per_lane_compute_bytes,
        per_cell_kv_bytes,
        per_lane_recurrent_bytes,
    }
}

impl MemoryCostModel for OnlineMemoryCost {
    fn authority(&self) -> CostAuthority {
        CostAuthority::Measured
    }

    fn utilization_target(&self) -> UtilizationTarget {
        self.utilization
    }

    /// For observations within the window, cap the combined KV charge at
    /// the window. Above it, the rate averages in already capped KV, so
    /// keep the observed per-lane charge as a floor and scale up linearly.
    fn price(&self, view: &ResourceView, shape: ResourceShape) -> MemoryFootprint {
        let resident_bytes = view.resident_bytes_for_lanes(shape.lanes);
        let lanes = u64::try_from(shape.lanes.get()).unwrap_or(u64::MAX);
        let ctx = u64::from(shape.context_length.get());
        let effective_context = match self.sliding_window_tokens {
            None => ctx,
            Some(window) if self.observed_context_length <= window => {
                ctx.min(u64::from(window.get()))
            }
            Some(_) => ctx.max(u64::from(self.observed_context_length.get())),
        };

        let draft_kv = view.draft.map_or(0, |draft| draft.kv_bytes_per_token);
        let per_cell = self.terms.per_cell_kv_bytes.saturating_add(draft_kv);
        let kv_bytes = per_cell
            .saturating_mul(effective_context)
            .saturating_mul(lanes);
        let kv_bytes_per_token = per_cell.max(kv_bytes.div_ceil(ctx.saturating_mul(lanes)));
        let recurrent_bytes = self.terms.per_lane_recurrent_bytes.saturating_mul(lanes);
        let compute_bytes = self
            .terms
            .fixed_compute_bytes
            .saturating_add(self.terms.per_lane_compute_bytes.saturating_mul(lanes));

        MemoryFootprint {
            resident_bytes,
            kv_bytes,
            recurrent_bytes,
            compute_bytes,
            kv_bytes_per_token,
            authority: CostAuthority::Measured,
        }
    }

    fn observe(&mut self, shape: ResourceShape, observed: ObservedBuffers) {
        self.terms = decompose_observation(shape, observed, self.fixed_compute_floor_bytes);
        self.observed_context_length = shape.context_length;
    }
}
