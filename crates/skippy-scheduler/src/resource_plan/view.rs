use std::num::{NonZeroU32, NonZeroU64, NonZeroUsize};

/// Fraction of free post-weight memory a cost model targets, in `(0.0, 1.0]`.
#[derive(Clone, Copy, Debug, PartialEq, PartialOrd)]
pub struct UtilizationTarget(f64);

impl UtilizationTarget {
    pub const STATIC_DEFAULT: Self = Self(0.85);
    pub const MEASURED_DEFAULT: Self = Self(0.88);
    const FIXED_SCALE: u128 = 1_000_000_000_000;

    pub fn new(target: f64) -> Option<Self> {
        (target > 0.0 && target <= 1.0).then_some(Self(target))
    }

    pub const fn get(self) -> f64 {
        self.0
    }

    pub fn apply(self, bytes: u64) -> u64 {
        let scaled = (self.0 * Self::FIXED_SCALE as f64).round();
        let numerator = if scaled >= 1.0 {
            scaled as u128
        } else {
            return ((bytes as f64) * self.0).floor().min(u64::MAX as f64) as u64;
        };
        let budget = u128::from(bytes) * numerator / Self::FIXED_SCALE;
        budget.min(u128::from(u64::MAX)) as u64
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, thiserror::Error)]
pub enum ResourceViewError {
    #[error("invalid context bounds: min ({min}) exceeds max ({max})")]
    InvalidContextBounds { min: NonZeroU32, max: NonZeroU32 },
    #[error("invalid layer span: [{start}, {end}) out of {total_stored}")]
    InvalidLayerSpan {
        start: u32,
        end: u32,
        total_stored: NonZeroU32,
    },
}

/// Validated inclusive `[min, max]` context length range (`min <= max`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BoundedContext {
    min: NonZeroU32,
    max: NonZeroU32,
}

impl BoundedContext {
    pub fn new(min: NonZeroU32, max: NonZeroU32) -> Result<Self, ResourceViewError> {
        if min > max {
            return Err(ResourceViewError::InvalidContextBounds { min, max });
        }
        Ok(Self { min, max })
    }

    pub const fn min(self) -> NonZeroU32 {
        self.min
    }

    pub const fn max(self) -> NonZeroU32 {
        self.max
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ContextConstraint {
    Exact(NonZeroU32),
    Bounded(BoundedContext),
    Auto,
}

impl ContextConstraint {
    pub fn bounded(min: NonZeroU32, max: NonZeroU32) -> Result<Self, ResourceViewError> {
        BoundedContext::new(min, max).map(Self::Bounded)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LaneConstraint {
    Exact(NonZeroUsize),
    Auto { max: NonZeroUsize },
}

/// Validated half-open layer range `[start, end)` within `total_stored`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LayerRange {
    start: u32,
    end: u32,
    total_stored: NonZeroU32,
    holds_output_head: bool,
}

impl LayerRange {
    pub fn new(
        start: u32,
        end: u32,
        total_stored: NonZeroU32,
        holds_output_head: bool,
    ) -> Result<Self, ResourceViewError> {
        if start >= end || end > total_stored.get() {
            return Err(ResourceViewError::InvalidLayerSpan {
                start,
                end,
                total_stored,
            });
        }
        Ok(Self {
            start,
            end,
            total_stored,
            holds_output_head,
        })
    }

    pub const fn start(self) -> u32 {
        self.start
    }

    pub const fn end(self) -> u32 {
        self.end
    }

    pub const fn total_stored(self) -> NonZeroU32 {
        self.total_stored
    }

    pub const fn holds_output_head(self) -> bool {
        self.holds_output_head
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LayerSpan {
    Full,
    Range(LayerRange),
}

impl LayerSpan {
    pub fn range(
        start: u32,
        end: u32,
        total_stored: NonZeroU32,
        holds_output_head: bool,
    ) -> Result<Self, ResourceViewError> {
        LayerRange::new(start, end, total_stored, holds_output_head).map(Self::Range)
    }

    pub fn fraction(self) -> f64 {
        match self {
            Self::Full => 1.0,
            Self::Range(range) => (f64::from(range.end.saturating_sub(range.start))
                / f64::from(range.total_stored.get()))
            .clamp(0.0, 1.0),
        }
    }

    pub const fn holds_output_head(self) -> bool {
        match self {
            Self::Full => true,
            Self::Range(range) => range.holds_output_head,
        }
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct DraftMemorySpec {
    pub weight_bytes: u64,
    pub compute_bytes: u64,
    pub kv_bytes_per_token: u64,
    pub extra_recurrent_plane_bytes_per_lane: u64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ResourceView {
    pub device_budget_bytes: NonZeroU64,
    pub model_bytes: u64,
    pub projector_bytes: u64,
    pub draft: Option<DraftMemorySpec>,
    pub native_context: Option<NonZeroU32>,
    pub context: ContextConstraint,
    pub lanes: LaneConstraint,
    pub stage_layers: LayerSpan,
}

impl ResourceView {
    pub fn resident_bytes_for_lanes(&self, lanes: NonZeroUsize) -> u64 {
        let draft_bytes = self.draft.map_or(0, |draft| {
            let lane_count = u64::try_from(lanes.get()).unwrap_or(u64::MAX);
            draft
                .weight_bytes
                .saturating_add(draft.compute_bytes)
                .saturating_add(
                    draft
                        .extra_recurrent_plane_bytes_per_lane
                        .saturating_mul(lane_count),
                )
        });
        self.model_bytes
            .saturating_add(self.projector_bytes)
            .saturating_add(draft_bytes)
    }
}
