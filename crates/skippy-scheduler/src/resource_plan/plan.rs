use std::num::{NonZeroU32, NonZeroUsize};

use crate::MemoryComponent;

use super::cost::{MemoryFootprint, ResourceShape};
use super::view::{ResourceView, ResourceViewError};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FitVerdict {
    VerifiedFit,
    UnverifiedOverride,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, thiserror::Error)]
pub enum ResourcePlanError {
    #[error("invalid resource view: {0}")]
    InvalidView(#[from] ResourceViewError),
    #[error("resident footprint {resident_bytes} B exceeds device budget {device_budget_bytes} B")]
    ResidentExceedsDevice {
        resident_bytes: u64,
        device_budget_bytes: u64,
    },
    #[error(
        "usable post-weight budget {usable_post_weight_budget_bytes} B exceeds available device memory {available_bytes} B"
    )]
    PostWeightBudgetExceedsAvailable {
        usable_post_weight_budget_bytes: u64,
        available_bytes: u64,
    },
    #[error(
        "shape ({}x{}) post-weight footprint exceeds usable budget {usable_post_weight_budget} B by {deficit_bytes} B",
        shape.context_length,
        shape.lanes
    )]
    OverBudget {
        shape: ResourceShape,
        footprint: MemoryFootprint,
        usable_post_weight_budget: u64,
        deficit_bytes: u64,
    },
    #[error(
        "no feasible context at {attempted_lanes} lane(s) within usable budget {usable_post_weight_budget} B"
    )]
    NoFeasibleShape {
        attempted_lanes: NonZeroUsize,
        last_footprint: MemoryFootprint,
        usable_post_weight_budget: u64,
    },
    #[error(
        "context bounds unsatisfiable at {attempted_lanes} lane(s): min {min_context} exceeds max allowed {max_allowed_context}"
    )]
    ContextBoundsUnsatisfiable {
        attempted_lanes: NonZeroUsize,
        min_context: NonZeroU32,
        max_allowed_context: u32,
    },
    #[error(
        "the declared layer layout is one the runtime refuses to load, so there is no KV to price"
    )]
    LayoutRefused,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ResourceDecision {
    shape: ResourceShape,
    footprint: MemoryFootprint,
    usable_post_weight_budget_bytes: u64,
    verdict: FitVerdict,
}

impl ResourceDecision {
    pub fn new(
        view: &ResourceView,
        shape: ResourceShape,
        footprint: MemoryFootprint,
        usable_post_weight_budget: u64,
        verdict: FitVerdict,
    ) -> Result<Self, ResourcePlanError> {
        let device_budget = view.device_budget_bytes.get();
        if footprint.resident_bytes > device_budget {
            return Err(ResourcePlanError::ResidentExceedsDevice {
                resident_bytes: footprint.resident_bytes,
                device_budget_bytes: device_budget,
            });
        }
        if verdict == FitVerdict::VerifiedFit {
            let available_bytes = device_budget.saturating_sub(footprint.resident_bytes);
            if usable_post_weight_budget > available_bytes {
                return Err(ResourcePlanError::PostWeightBudgetExceedsAvailable {
                    usable_post_weight_budget_bytes: usable_post_weight_budget,
                    available_bytes,
                });
            }
            let post_weight = u128::from(footprint.kv_bytes)
                + u128::from(footprint.recurrent_bytes)
                + u128::from(footprint.compute_bytes);
            let budget = u128::from(usable_post_weight_budget);
            if post_weight > budget {
                let deficit_bytes = (post_weight - budget).min(u128::from(u64::MAX)) as u64;
                return Err(ResourcePlanError::OverBudget {
                    shape,
                    footprint,
                    usable_post_weight_budget,
                    deficit_bytes,
                });
            }
        }
        Ok(Self {
            shape,
            footprint,
            usable_post_weight_budget_bytes: usable_post_weight_budget,
            verdict,
        })
    }

    pub const fn shape(&self) -> ResourceShape {
        self.shape
    }

    pub const fn footprint(&self) -> MemoryFootprint {
        self.footprint
    }

    pub const fn verdict(&self) -> FitVerdict {
        self.verdict
    }

    pub const fn usable_post_weight_budget_bytes(&self) -> u64 {
        self.usable_post_weight_budget_bytes
    }

    /// Export memory components for the admission pool. Static prices use
    /// the sum of global and sliding rates. Measured prices charge at least
    /// the average bytes per token of the priced shape, rounded up.
    pub fn to_memory_components(&self) -> Vec<MemoryComponent> {
        let mut components = Vec::with_capacity(2);
        components.push(MemoryComponent {
            name: "kv-cache".to_string(),
            capacity_bytes: self.footprint.kv_bytes,
            resident_bytes: 0,
            bytes_per_token: self.footprint.kv_bytes_per_token,
            bytes_per_sequence: 0,
        });
        if self.footprint.recurrent_bytes > 0 {
            let lanes = u64::try_from(self.shape.lanes.get()).unwrap_or(u64::MAX);
            components.push(MemoryComponent {
                name: "recurrent-state".to_string(),
                capacity_bytes: self.footprint.recurrent_bytes,
                resident_bytes: 0,
                bytes_per_token: 0,
                bytes_per_sequence: self.footprint.recurrent_bytes.div_ceil(lanes),
            });
        }
        components
    }
}
