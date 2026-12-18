//! Built-in ANE scheduling policies:
//! - [`LatencyBoundedAnePolicy`]: priority + warm-affinity + shortest-first with
//!   starvation aging, contention capping, and CPU fallback shedding.
//! - [`WorkBalancedAnePolicy`]: longest-processing-time-first placement for
//!   independent batch work such as parallel OCR line recognition.

use super::AnePolicy;
use super::cost::{AneCostModel, AneShape};
use super::plan::{
    AneDecision, AneHeld, AneHoldReason, AnePlan, AnePlanError, AneTarget, PlannedDispatch,
};
use super::view::{AneModelKey, AneView, WaitingDispatch};
use std::collections::{HashMap, HashSet};
use std::num::{NonZeroU32, NonZeroUsize};
use std::time::Duration;

/// Maximum predicted contention latency an extra concurrent ANE dispatch may add
/// while at least one dispatch is already in flight.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct ContentionCap(Duration);

impl ContentionCap {
    pub const DEFAULT: Self = Self(Duration::from_millis(15));

    pub const fn from_millis(millis: NonZeroU32) -> Self {
        Self(Duration::from_millis(millis.get() as u64))
    }

    pub const fn get(self) -> Duration {
        self.0
    }
}

/// Queue age past which a waiting dispatch moves ahead of younger work.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct MaxWait(Duration);

impl MaxWait {
    pub const DEFAULT: Self = Self(Duration::from_millis(2_000));

    pub const fn from_millis(millis: NonZeroU32) -> Self {
        Self(Duration::from_millis(millis.get() as u64))
    }

    pub const fn get(self) -> Duration {
        self.0
    }
}

/// Wait threshold after which a fallback-capable dispatch sheds to CPU when its
/// ANE slot or model is busy. Zero means shed immediately when ANE cannot admit.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct FallbackWait(Duration);

impl FallbackWait {
    pub const IMMEDIATE: Self = Self(Duration::ZERO);
    pub const DEFAULT: Self = Self(Duration::from_millis(10));

    pub const fn from_millis(millis: u64) -> Self {
        Self(Duration::from_millis(millis))
    }

    pub const fn get(self) -> Duration {
        self.0
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LatencyBoundedParams {
    pub contention_cap: ContentionCap,
    pub max_wait: MaxWait,
    pub fallback_wait: FallbackWait,
}

impl Default for LatencyBoundedParams {
    fn default() -> Self {
        Self {
            contention_cap: ContentionCap::DEFAULT,
            max_wait: MaxWait::DEFAULT,
            fallback_wait: FallbackWait::DEFAULT,
        }
    }
}

/// Priority, warm-residency, and shortest-first policy with starvation aging,
/// contention bounding, and optional CPU fallback shedding.
#[derive(Clone, Debug)]
pub struct LatencyBoundedAnePolicy {
    params: LatencyBoundedParams,
    decisions: u64,
    admitted_ane: u64,
    routed_cpu_fallback: u64,
    held_slots_full: u64,
    held_model_busy: u64,
    held_latency_cap: u64,
}

impl LatencyBoundedAnePolicy {
    pub fn new(params: LatencyBoundedParams) -> Self {
        Self {
            params,
            decisions: 0,
            admitted_ane: 0,
            routed_cpu_fallback: 0,
            held_slots_full: 0,
            held_model_busy: 0,
            held_latency_cap: 0,
        }
    }

    fn candidate_order(
        &self,
        waiting: &[WaitingDispatch],
        cost: &dyn AneCostModel,
    ) -> Vec<(usize, Duration)> {
        let mut ranked: Vec<(usize, Duration)> = waiting
            .iter()
            .enumerate()
            .map(|(index, item)| {
                let solo = cost.predict(&AneShape::solo(
                    item.workload,
                    item.units,
                    !item.resident_warm,
                ));
                (index, solo)
            })
            .collect();
        let max_wait = self.params.max_wait.get();
        ranked.sort_by(|&(left_idx, left_solo), &(right_idx, right_solo)| {
            let left = &waiting[left_idx];
            let right = &waiting[right_idx];
            let left_aged = left.waited >= max_wait;
            let right_aged = right.waited >= max_wait;
            right_aged
                .cmp(&left_aged)
                .then_with(|| {
                    if left_aged {
                        right.waited.cmp(&left.waited)
                    } else {
                        std::cmp::Ordering::Equal
                    }
                })
                .then_with(|| right.priority.cmp(&left.priority))
                .then_with(|| right.resident_warm.cmp(&left.resident_warm))
                .then_with(|| left_solo.cmp(&right_solo))
                .then_with(|| left.order.cmp(&right.order))
        });
        ranked
    }
}

impl Default for LatencyBoundedAnePolicy {
    fn default() -> Self {
        Self::new(LatencyBoundedParams::default())
    }
}

struct ActiveOccupancy {
    model_counts: HashMap<AneModelKey, usize>,
    exclusive_models: HashSet<AneModelKey>,
    in_flight: usize,
}

impl ActiveOccupancy {
    fn from_view(view: &AneView<'_>) -> Self {
        let mut model_counts = HashMap::new();
        let mut exclusive_models = HashSet::new();
        for active in view.active() {
            *model_counts.entry(active.model).or_default() += 1;
            if active.exclusive_model {
                exclusive_models.insert(active.model);
            }
        }
        Self {
            model_counts,
            exclusive_models,
            in_flight: view.active().len(),
        }
    }

    fn model_blocked(&self, item: &WaitingDispatch, max_per_model: usize) -> bool {
        let count = self.model_counts.get(&item.model).copied().unwrap_or(0);
        if self.exclusive_models.contains(&item.model) || (item.exclusive_model && count > 0) {
            return true;
        }
        !item.exclusive_model && count >= max_per_model
    }

    fn admit(&mut self, item: &WaitingDispatch) {
        *self.model_counts.entry(item.model).or_default() += 1;
        if item.exclusive_model {
            self.exclusive_models.insert(item.model);
        }
        self.in_flight += 1;
    }
}

impl AnePolicy for LatencyBoundedAnePolicy {
    fn name(&self) -> &'static str {
        "latency_bounded"
    }

    fn plan(
        &mut self,
        view: &AneView<'_>,
        cost: &dyn AneCostModel,
    ) -> Result<AneDecision, AnePlanError> {
        let limits = view.limits();
        let waiting = view.waiting();
        let ranked = self.candidate_order(waiting, cost);
        let mut occupancy = ActiveOccupancy::from_view(view);
        let mut dispatches = Vec::new();
        let mut held = Vec::new();
        let mut ane_picks = 0usize;
        let mut predicted = Duration::ZERO;
        let mut predicted_contention = Duration::ZERO;

        for (index, solo) in ranked {
            let item = &waiting[index];
            let block_reason = if occupancy.in_flight >= limits.max_in_flight.get() {
                Some(AneHoldReason::SlotsFull)
            } else if ane_picks >= limits.max_batch_pick.get() {
                Some(AneHoldReason::BatchFull)
            } else if occupancy.model_blocked(item, limits.max_per_model.get()) {
                Some(AneHoldReason::ModelBusy)
            } else if occupancy.in_flight > 0 {
                let next_conc = NonZeroUsize::new(occupancy.in_flight + 1).unwrap();
                let shape = AneShape::at_concurrency(
                    item.workload,
                    item.units,
                    next_conc,
                    !item.resident_warm,
                );
                let at_conc = cost.predict(&shape);
                let delta = at_conc.saturating_sub(solo);
                let aged = item.waited >= self.params.max_wait.get();
                if !aged && delta > self.params.contention_cap.get() {
                    Some(AneHoldReason::LatencyCap)
                } else {
                    None
                }
            } else {
                None
            };

            if let Some(reason) = block_reason {
                if item.can_fallback_cpu && item.waited >= self.params.fallback_wait.get() {
                    dispatches.push(PlannedDispatch {
                        waiting: index,
                        target: AneTarget::CpuFallback,
                    });
                    self.routed_cpu_fallback += 1;
                } else {
                    match reason {
                        AneHoldReason::SlotsFull => self.held_slots_full += 1,
                        AneHoldReason::ModelBusy => self.held_model_busy += 1,
                        AneHoldReason::LatencyCap => self.held_latency_cap += 1,
                        _ => {}
                    }
                    held.push(AneHeld {
                        waiting: index,
                        reason,
                    });
                }
                continue;
            }

            let next_conc = NonZeroUsize::new(occupancy.in_flight + 1).unwrap();
            let shape =
                AneShape::at_concurrency(item.workload, item.units, next_conc, !item.resident_warm);
            let at_conc = cost.predict(&shape);
            predicted = predicted.max(at_conc);
            predicted_contention = predicted_contention.max(at_conc.saturating_sub(solo));
            occupancy.admit(item);
            ane_picks += 1;
            self.admitted_ane += 1;
            dispatches.push(PlannedDispatch {
                waiting: index,
                target: AneTarget::Ane,
            });
        }

        self.decisions += 1;
        let plan = AnePlan::new(view, dispatches, held)?;
        Ok(AneDecision {
            plan,
            predicted,
            predicted_contention,
        })
    }

    fn observe(&mut self, _shape: &AneShape, _took: Duration) {}

    fn telemetry(&self) -> Vec<(&'static str, f64)> {
        vec![
            (
                "contention_cap_ms",
                self.params.contention_cap.get().as_secs_f64() * 1_000.0,
            ),
            (
                "max_wait_ms",
                self.params.max_wait.get().as_secs_f64() * 1_000.0,
            ),
            ("decisions", self.decisions as f64),
            ("admitted_ane", self.admitted_ane as f64),
            ("routed_cpu_fallback", self.routed_cpu_fallback as f64),
            ("held_slots_full", self.held_slots_full as f64),
            ("held_model_busy", self.held_model_busy as f64),
            ("held_latency_cap", self.held_latency_cap as f64),
        ]
    }
}

/// Longest-processing-time-first ANE policy for independent parallel batch work
/// (such as OCR line recognition), minimising makespan across ANE slots.
#[derive(Clone, Debug)]
pub struct WorkBalancedAnePolicy {
    max_wait: MaxWait,
    decisions: u64,
    admitted_ane: u64,
}

impl WorkBalancedAnePolicy {
    pub fn new(max_wait: MaxWait) -> Self {
        Self {
            max_wait,
            decisions: 0,
            admitted_ane: 0,
        }
    }
}

impl Default for WorkBalancedAnePolicy {
    fn default() -> Self {
        Self::new(MaxWait::DEFAULT)
    }
}

impl AnePolicy for WorkBalancedAnePolicy {
    fn name(&self) -> &'static str {
        "work_balanced"
    }

    fn plan(
        &mut self,
        view: &AneView<'_>,
        cost: &dyn AneCostModel,
    ) -> Result<AneDecision, AnePlanError> {
        let limits = view.limits();
        let waiting = view.waiting();
        let mut ranked: Vec<(usize, Duration)> = waiting
            .iter()
            .enumerate()
            .map(|(index, item)| {
                let solo = cost.predict(&AneShape::solo(
                    item.workload,
                    item.units,
                    !item.resident_warm,
                ));
                (index, solo)
            })
            .collect();
        let max_wait = self.max_wait.get();
        ranked.sort_by(|&(left_idx, left_solo), &(right_idx, right_solo)| {
            let left = &waiting[left_idx];
            let right = &waiting[right_idx];
            let left_aged = left.waited >= max_wait;
            let right_aged = right.waited >= max_wait;
            right_aged
                .cmp(&left_aged)
                .then_with(|| right.priority.cmp(&left.priority))
                .then_with(|| right_solo.cmp(&left_solo))
                .then_with(|| left.order.cmp(&right.order))
        });

        let mut occupancy = ActiveOccupancy::from_view(view);
        let mut dispatches = Vec::new();
        let mut held = Vec::new();
        let mut ane_picks = 0usize;
        let mut predicted = Duration::ZERO;
        let mut predicted_contention = Duration::ZERO;

        for (index, solo) in ranked {
            let item = &waiting[index];
            let reason = if occupancy.in_flight >= limits.max_in_flight.get() {
                Some(AneHoldReason::SlotsFull)
            } else if ane_picks >= limits.max_batch_pick.get() {
                Some(AneHoldReason::BatchFull)
            } else if occupancy.model_blocked(item, limits.max_per_model.get()) {
                Some(AneHoldReason::ModelBusy)
            } else {
                None
            };
            if let Some(reason) = reason {
                held.push(AneHeld {
                    waiting: index,
                    reason,
                });
                continue;
            }
            let next_conc = NonZeroUsize::new(occupancy.in_flight + 1).unwrap();
            let shape =
                AneShape::at_concurrency(item.workload, item.units, next_conc, !item.resident_warm);
            let at_conc = cost.predict(&shape);
            predicted = predicted.max(at_conc);
            predicted_contention = predicted_contention.max(at_conc.saturating_sub(solo));
            occupancy.admit(item);
            ane_picks += 1;
            self.admitted_ane += 1;
            dispatches.push(PlannedDispatch {
                waiting: index,
                target: AneTarget::Ane,
            });
        }

        self.decisions += 1;
        let plan = AnePlan::new(view, dispatches, held)?;
        Ok(AneDecision {
            plan,
            predicted,
            predicted_contention,
        })
    }

    fn observe(&mut self, _shape: &AneShape, _took: Duration) {}

    fn telemetry(&self) -> Vec<(&'static str, f64)> {
        vec![
            ("decisions", self.decisions as f64),
            ("admitted_ane", self.admitted_ane as f64),
        ]
    }
}

/// Partition independent work items across `workers` using longest-processing-
/// time-first placement over cost-model durations, keeping each worker's
/// assignment stable so compiled input shapes stay resident.
pub fn assign_workers(costs: &[Duration], workers: NonZeroUsize) -> Vec<Vec<usize>> {
    let worker_count = workers.get();
    let mut order: Vec<usize> = (0..costs.len()).collect();
    order.sort_by(|&a, &b| costs[b].cmp(&costs[a]).then_with(|| a.cmp(&b)));
    let mut batches = vec![Vec::new(); worker_count];
    let mut loads = vec![Duration::ZERO; worker_count];
    for index in order {
        let worker = loads
            .iter()
            .enumerate()
            .min_by(|(li, ll), (ri, rl)| ll.cmp(rl).then_with(|| li.cmp(ri)))
            .map_or(0, |(worker, _)| worker);
        loads[worker] = loads[worker].saturating_add(costs[index]);
        batches[worker].push(index);
    }
    batches
}
