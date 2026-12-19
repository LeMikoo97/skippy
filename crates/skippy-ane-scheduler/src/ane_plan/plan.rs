//! Validated ANE dispatch plan delegating invariant checks to [`OffloadPlan`].

use std::time::Duration;

use skippy_offload::plan::{
    OffloadDecision, OffloadPlan, OffloadTarget, PlannedDispatch as OffloadPlannedDispatch,
};

use super::view::AneView;

pub use skippy_offload::plan::{
    OffloadHeld as AneHeld, OffloadHoldReason as AneHoldReason, OffloadPlanError as AnePlanError,
};

/// Where a planned waiting dispatch runs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AneTarget {
    Ane,
    CpuFallback,
}

impl From<OffloadTarget> for AneTarget {
    fn from(target: OffloadTarget) -> Self {
        match target {
            OffloadTarget::Device => Self::Ane,
            OffloadTarget::Fallback => Self::CpuFallback,
        }
    }
}

impl From<AneTarget> for OffloadTarget {
    fn from(target: AneTarget) -> Self {
        match target {
            AneTarget::Ane => Self::Device,
            AneTarget::CpuFallback => Self::Fallback,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PlannedDispatch {
    /// Position in [`AneView::waiting`].
    pub waiting: usize,
    pub target: AneTarget,
}

/// One validated scheduling decision over an [`AneView`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AnePlan {
    inner: OffloadPlan,
    dispatches: Vec<PlannedDispatch>,
}

impl AnePlan {
    pub fn new(
        view: &AneView<'_>,
        dispatches: Vec<PlannedDispatch>,
        held: Vec<AneHeld>,
    ) -> Result<Self, AnePlanError> {
        let offload_dispatches: Vec<_> = dispatches
            .iter()
            .map(|planned| OffloadPlannedDispatch {
                waiting: planned.waiting,
                target: planned.target.into(),
            })
            .collect();
        let inner = view.with_offload(|offload_view| {
            OffloadPlan::new(offload_view, offload_dispatches, held)
        })?;
        Ok(Self { inner, dispatches })
    }

    pub fn validate_for(&self, view: &AneView<'_>) -> Result<(), AnePlanError> {
        view.with_offload(|offload_view| self.inner.validate_for(offload_view))
    }

    pub(crate) fn from_offload(inner: OffloadPlan) -> Self {
        let dispatches = inner
            .dispatches()
            .iter()
            .map(|planned| PlannedDispatch {
                waiting: planned.waiting,
                target: planned.target.into(),
            })
            .collect();
        Self { inner, dispatches }
    }

    pub(crate) fn into_offload(self) -> OffloadPlan {
        self.inner
    }

    pub fn dispatches(&self) -> &[PlannedDispatch] {
        &self.dispatches
    }

    pub fn held(&self) -> &[AneHeld] {
        self.inner.held()
    }

    pub fn ane_count(&self) -> usize {
        self.inner.device_count()
    }

    pub fn cpu_fallback_count(&self) -> usize {
        self.inner.fallback_count()
    }
}

/// Output of one [`super::AnePolicy::plan`] call, pairing the validated plan
/// with the cost model's latency estimate for tracing.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AneDecision {
    pub plan: AnePlan,
    pub predicted: Duration,
    pub predicted_contention: Duration,
}

impl AneDecision {
    pub(crate) fn from_offload(decision: OffloadDecision) -> Self {
        Self {
            plan: AnePlan::from_offload(decision.plan),
            predicted: decision.predicted,
            predicted_contention: decision.predicted_contention,
        }
    }

    pub(crate) fn into_offload(self) -> OffloadDecision {
        OffloadDecision {
            plan: self.plan.into_offload(),
            predicted: self.predicted,
            predicted_contention: self.predicted_contention,
        }
    }
}
