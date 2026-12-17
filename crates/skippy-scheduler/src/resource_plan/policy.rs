use std::num::{NonZeroU32, NonZeroUsize};

use crate::step_plan::StepCostTerms;

use super::cost::{CostAuthority, MemoryCostModel, ResourceShape};
use super::plan::{FitVerdict, ResourceDecision, ResourcePlanError};
use super::view::{
    BoundedContext, ContextConstraint, LaneConstraint, ResourceView, ResourceViewError,
};

const CONTEXT_STEPS: [u32; 9] = [512, 1024, 2048, 4096, 8192, 16_384, 32_768, 65_536, 131_072];
const DEPTH_UNIT_TOKENS: f64 = 4_096.0;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OverrideVerification {
    RequireMeasured,
    EnforceAny,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DecodeLatencyCap {
    pub max_decode_ms: f64,
    pub terms: StepCostTerms,
}

impl DecodeLatencyCap {
    pub fn max_context_for_lanes(&self, lanes: NonZeroUsize) -> Option<u32> {
        let rows = lanes.get() as f64;
        let base_ms = self.terms.fixed + self.terms.per_decode_row * rows;
        let depth_slope = self.terms.depth_per_decode_row * rows;
        if !self.max_decode_ms.is_finite()
            || self.max_decode_ms <= 0.0
            || !base_ms.is_finite()
            || !depth_slope.is_finite()
            || base_ms > self.max_decode_ms
        {
            return None;
        }
        if depth_slope <= 0.0 {
            return Some(u32::MAX);
        }
        let max_depth = (self.max_decode_ms - base_ms) / depth_slope;
        let max_tokens = (max_depth * DEPTH_UNIT_TOKENS).floor();
        if !max_tokens.is_finite() || max_tokens < 1.0 {
            return None;
        }
        Some(max_tokens.min(f64::from(u32::MAX)) as u32)
    }
}

pub trait ResourcePolicy: Send + Sync {
    fn plan(
        &self,
        view: &ResourceView,
        cost: &dyn MemoryCostModel,
    ) -> Result<ResourceDecision, ResourcePlanError>;
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FitAutoPolicy {
    override_verification: OverrideVerification,
    auto_context_bounds: BoundedContext,
    decode_latency_cap: Option<DecodeLatencyCap>,
}

impl Default for FitAutoPolicy {
    fn default() -> Self {
        Self::new()
    }
}

impl FitAutoPolicy {
    pub fn new() -> Self {
        let min = NonZeroU32::new(512).expect("512 is non-zero");
        let max = NonZeroU32::new(131_072).expect("131_072 is non-zero");
        Self {
            override_verification: OverrideVerification::RequireMeasured,
            auto_context_bounds: BoundedContext::new(min, max).expect("512 <= 131_072"),
            decode_latency_cap: None,
        }
    }

    pub const fn override_verification(&self) -> OverrideVerification {
        self.override_verification
    }

    pub const fn min_auto_context(&self) -> NonZeroU32 {
        self.auto_context_bounds.min()
    }

    pub const fn max_auto_context(&self) -> NonZeroU32 {
        self.auto_context_bounds.max()
    }

    pub const fn decode_latency_cap(&self) -> Option<DecodeLatencyCap> {
        self.decode_latency_cap
    }

    pub const fn with_override_verification(
        mut self,
        override_verification: OverrideVerification,
    ) -> Self {
        self.override_verification = override_verification;
        self
    }

    pub fn with_auto_context_bounds(
        mut self,
        min: NonZeroU32,
        max: NonZeroU32,
    ) -> Result<Self, ResourceViewError> {
        self.auto_context_bounds = BoundedContext::new(min, max)?;
        Ok(self)
    }

    pub const fn with_decode_latency_cap(
        mut self,
        decode_latency_cap: Option<DecodeLatencyCap>,
    ) -> Self {
        self.decode_latency_cap = decode_latency_cap;
        self
    }

    fn context_candidates(
        &self,
        view: &ResourceView,
        lanes: NonZeroUsize,
    ) -> Result<Vec<NonZeroU32>, ResourcePlanError> {
        let cap_max = self
            .decode_latency_cap
            .map(|cap| cap.max_context_for_lanes(lanes));
        let (mut min_ctx, mut max_ctx, is_auto) = match view.context {
            ContextConstraint::Exact(ctx) => return Ok(vec![ctx]),
            ContextConstraint::Bounded(bounds) => (bounds.min().get(), bounds.max().get(), false),
            ContextConstraint::Auto => (
                self.auto_context_bounds.min().get(),
                self.auto_context_bounds.max().get(),
                true,
            ),
        };
        if let Some(native) = view.native_context {
            max_ctx = max_ctx.min(native.get());
        }
        if let Some(cap) = cap_max {
            let Some(cap_tokens) = cap else {
                return Err(ResourcePlanError::ContextBoundsUnsatisfiable {
                    attempted_lanes: lanes,
                    min_context: NonZeroU32::new(min_ctx).expect("min_ctx >= 1"),
                    max_allowed_context: 0,
                });
            };
            max_ctx = max_ctx.min(cap_tokens);
        }
        if is_auto {
            min_ctx = min_ctx.min(max_ctx);
        }
        if min_ctx > max_ctx {
            return Err(ResourcePlanError::ContextBoundsUnsatisfiable {
                attempted_lanes: lanes,
                min_context: NonZeroU32::new(min_ctx).expect("min_ctx >= 1"),
                max_allowed_context: max_ctx,
            });
        }
        let mut candidates = Vec::with_capacity(CONTEXT_STEPS.len() + 2);
        if is_auto {
            candidates.extend(
                CONTEXT_STEPS
                    .iter()
                    .rev()
                    .copied()
                    .filter(|&step| step >= min_ctx && step <= max_ctx)
                    .filter_map(NonZeroU32::new),
            );
            if candidates.is_empty() {
                if let Some(top) = NonZeroU32::new(max_ctx) {
                    candidates.push(top);
                }
                if min_ctx < max_ctx
                    && let Some(floor) = NonZeroU32::new(min_ctx)
                {
                    candidates.push(floor);
                }
            }
        } else {
            if let Some(top) = NonZeroU32::new(max_ctx) {
                candidates.push(top);
            }
            candidates.extend(
                CONTEXT_STEPS
                    .iter()
                    .rev()
                    .copied()
                    .filter(|&step| step > min_ctx && step < max_ctx)
                    .filter_map(NonZeroU32::new),
            );
            if min_ctx < max_ctx
                && let Some(floor) = NonZeroU32::new(min_ctx)
            {
                candidates.push(floor);
            }
        }
        Ok(candidates)
    }

    fn plan_exact_lanes(
        &self,
        view: &ResourceView,
        cost: &dyn MemoryCostModel,
        lanes: NonZeroUsize,
    ) -> Result<ResourceDecision, ResourcePlanError> {
        let resident = view.resident_bytes_for_lanes(lanes);
        let device_budget = view.device_budget_bytes.get();
        if resident > device_budget {
            return Err(ResourcePlanError::ResidentExceedsDevice {
                resident_bytes: resident,
                device_budget_bytes: device_budget,
            });
        }
        let usable_budget = cost.utilization_target().apply(device_budget - resident);

        if let ContextConstraint::Exact(ctx) = view.context {
            let shape = ResourceShape {
                context_length: ctx,
                lanes,
            };
            let footprint = cost.price(view, shape);
            let verdict = if self.override_verification == OverrideVerification::RequireMeasured
                && cost.authority() == CostAuthority::StaticEstimate
            {
                FitVerdict::UnverifiedOverride
            } else {
                FitVerdict::VerifiedFit
            };
            return ResourceDecision::new(view, shape, footprint, usable_budget, verdict);
        }

        let candidates = self.context_candidates(view, lanes)?;

        let mut last_footprint = None;
        for ctx in candidates {
            let shape = ResourceShape {
                context_length: ctx,
                lanes,
            };
            let footprint = cost.price(view, shape);
            if let Ok(decision) = ResourceDecision::new(
                view,
                shape,
                footprint,
                usable_budget,
                FitVerdict::VerifiedFit,
            ) {
                return Ok(decision);
            }
            last_footprint = Some(footprint);
        }

        Err(ResourcePlanError::NoFeasibleShape {
            attempted_lanes: lanes,
            last_footprint: last_footprint.expect("candidates is non-empty"),
            usable_post_weight_budget: usable_budget,
        })
    }

    fn plan_auto_lanes(
        &self,
        view: &ResourceView,
        cost: &dyn MemoryCostModel,
        max_lanes: NonZeroUsize,
    ) -> Result<ResourceDecision, ResourcePlanError> {
        let mut last_err = None;
        for raw_lanes in (1..=max_lanes.get()).rev() {
            let lanes = NonZeroUsize::new(raw_lanes).expect("loop starts at 1");
            match self.plan_exact_lanes(view, cost, lanes) {
                Ok(decision) => return Ok(decision),
                Err(err) => last_err = Some(err),
            }
        }
        Err(last_err.expect("max_lanes >= 1"))
    }
}

impl ResourcePolicy for FitAutoPolicy {
    fn plan(
        &self,
        view: &ResourceView,
        cost: &dyn MemoryCostModel,
    ) -> Result<ResourceDecision, ResourcePlanError> {
        match view.lanes {
            LaneConstraint::Exact(lanes) => self.plan_exact_lanes(view, cost, lanes),
            LaneConstraint::Auto { max } => self.plan_auto_lanes(view, cost, max),
        }
    }
}
