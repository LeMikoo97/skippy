//! Built-in ANE scheduling policies delegating to [`skippy_offload::plan`].

use std::time::Duration;

use skippy_offload::plan::{
    LatencyBoundedPolicy, OffloadPolicy, PolicyWakeDeadlines, WorkBalancedPolicy,
};

use super::AnePolicy;
use super::cost::{AneCostModel, AneShape};
use super::plan::{AneDecision, AnePlanError};
use super::view::{AneView, AppleNeuralEngine};

pub use skippy_offload::plan::{
    BackgroundGap, BackgroundPacing, ContentionCap, FallbackWait, LatencyBoundedParams, MaxWait,
    PrimaryDeviceDeferral, ReservationSlack, assign_workers,
};

fn ane_telemetry_name(name: &'static str) -> &'static str {
    match name {
        "admitted_device" => "admitted_ane",
        "routed_fallback" => "routed_cpu_fallback",
        other => other,
    }
}

/// Priority, warm-residency, and shortest-first policy with starvation aging,
/// contention bounding, and optional CPU fallback shedding.
#[derive(Clone, Debug, Default)]
pub struct LatencyBoundedAnePolicy(LatencyBoundedPolicy<AppleNeuralEngine>);

impl LatencyBoundedAnePolicy {
    pub fn new(params: LatencyBoundedParams) -> Self {
        Self(LatencyBoundedPolicy::new(params))
    }
}

impl AnePolicy for LatencyBoundedAnePolicy {
    fn name(&self) -> &'static str {
        self.0.name()
    }

    fn plan(
        &mut self,
        view: &AneView<'_>,
        cost: &dyn AneCostModel,
    ) -> Result<AneDecision, AnePlanError> {
        view.with_offload(|offload_view| {
            self.0.plan_with(offload_view, |shape| cost.predict(shape))
        })
        .map(AneDecision::from_offload)
    }

    fn observe(&mut self, shape: &AneShape, took: Duration) {
        self.0.observe(shape, took);
    }

    fn telemetry(&self) -> Vec<(&'static str, f64)> {
        self.0
            .telemetry()
            .into_iter()
            .map(|(name, value)| (ane_telemetry_name(name), value))
            .collect()
    }

    fn wake_deadlines(&self) -> PolicyWakeDeadlines {
        self.0.wake_deadlines()
    }
}

/// Longest-processing-time-first ANE policy for independent parallel batch work
/// (such as OCR line recognition), minimising makespan across ANE slots.
#[derive(Clone, Debug, Default)]
pub struct WorkBalancedAnePolicy(WorkBalancedPolicy<AppleNeuralEngine>);

impl WorkBalancedAnePolicy {
    pub fn new(max_wait: MaxWait) -> Self {
        Self(WorkBalancedPolicy::new(max_wait))
    }
}

impl AnePolicy for WorkBalancedAnePolicy {
    fn name(&self) -> &'static str {
        self.0.name()
    }

    fn plan(
        &mut self,
        view: &AneView<'_>,
        cost: &dyn AneCostModel,
    ) -> Result<AneDecision, AnePlanError> {
        view.with_offload(|offload_view| {
            self.0.plan_with(offload_view, |shape| cost.predict(shape))
        })
        .map(AneDecision::from_offload)
    }

    fn observe(&mut self, shape: &AneShape, took: Duration) {
        self.0.observe(shape, took);
    }

    fn telemetry(&self) -> Vec<(&'static str, f64)> {
        self.0
            .telemetry()
            .into_iter()
            .map(|(name, value)| (ane_telemetry_name(name), value))
            .collect()
    }

    fn wake_deadlines(&self) -> PolicyWakeDeadlines {
        self.0.wake_deadlines()
    }
}
