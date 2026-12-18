//! Validated ANE dispatch plan. Built only through [`AnePlan::new`], which
//! enforces slot bounds, per-model exclusivity, fallback eligibility, and
//! complete accounting for every waiting dispatch.

use super::view::{AneModelKey, AneView};
use std::collections::{HashMap, HashSet};
use std::time::Duration;

/// Where a planned waiting dispatch runs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AneTarget {
    Ane,
    CpuFallback,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PlannedDispatch {
    /// Position in [`AneView::waiting`].
    pub waiting: usize,
    pub target: AneTarget,
}

/// Why a waiting dispatch was not admitted on this tick.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum AneHoldReason {
    SlotsFull,
    ModelBusy,
    LatencyCap,
    HigherPriority,
    BatchFull,
    NotChosen,
}

impl AneHoldReason {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::SlotsFull => "slots_full",
            Self::ModelBusy => "model_busy",
            Self::LatencyCap => "latency_cap",
            Self::HigherPriority => "higher_priority",
            Self::BatchFull => "batch_full",
            Self::NotChosen => "not_chosen",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AneHeld {
    pub waiting: usize,
    pub reason: AneHoldReason,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, thiserror::Error)]
pub enum AnePlanError {
    #[error("dispatch index out of range for view")]
    NoSuchWaiting,
    #[error("waiting dispatch referenced more than once")]
    WaitingTwice,
    #[error("waiting dispatch both planned and held")]
    HeldAndPlanned,
    #[error("CPU fallback planned for a dispatch that forbids fallback")]
    FallbackNotAllowed,
    #[error("planned ANE dispatches exceed available slot capacity")]
    OverSlots,
    #[error("planned ANE dispatches exceed per-tick batch pick limit")]
    OverBatchPick,
    #[error("planned ANE dispatches exceed per-model concurrency limit")]
    OverPerModel,
    #[error("planned ANE dispatch conflicts with an exclusive model dispatch")]
    ExclusiveModelConflict,
    #[error("every waiting dispatch must be either planned or held")]
    UnaccountedWaiting,
}

/// One validated scheduling decision over an [`AneView`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AnePlan {
    dispatches: Vec<PlannedDispatch>,
    held: Vec<AneHeld>,
}

impl AnePlan {
    pub fn new(
        view: &AneView<'_>,
        dispatches: Vec<PlannedDispatch>,
        held: Vec<AneHeld>,
    ) -> Result<Self, AnePlanError> {
        let plan = Self { dispatches, held };
        plan.validate_for(view)?;
        Ok(plan)
    }

    pub(crate) fn validate_for(&self, view: &AneView<'_>) -> Result<(), AnePlanError> {
        let waiting = view.waiting();
        let limits = view.limits();
        let mut seen = vec![false; waiting.len()];
        let mut model_counts: HashMap<AneModelKey, usize> = HashMap::new();
        let mut exclusive_models: HashSet<AneModelKey> = HashSet::new();
        for active in view.active() {
            *model_counts.entry(active.model).or_default() += 1;
            if active.exclusive_model {
                exclusive_models.insert(active.model);
            }
        }
        let mut ane_picks = 0usize;
        for planned in &self.dispatches {
            let item = waiting
                .get(planned.waiting)
                .ok_or(AnePlanError::NoSuchWaiting)?;
            if std::mem::replace(&mut seen[planned.waiting], true) {
                return Err(AnePlanError::WaitingTwice);
            }
            match planned.target {
                AneTarget::CpuFallback => {
                    if !item.can_fallback_cpu {
                        return Err(AnePlanError::FallbackNotAllowed);
                    }
                }
                AneTarget::Ane => {
                    ane_picks += 1;
                    if ane_picks > view.available_slots() {
                        return Err(AnePlanError::OverSlots);
                    }
                    if ane_picks > limits.max_batch_pick.get() {
                        return Err(AnePlanError::OverBatchPick);
                    }
                    let count = model_counts.entry(item.model).or_default();
                    if exclusive_models.contains(&item.model)
                        || (item.exclusive_model && *count > 0)
                    {
                        return Err(AnePlanError::ExclusiveModelConflict);
                    }
                    *count += 1;
                    if item.exclusive_model {
                        exclusive_models.insert(item.model);
                    } else if *count > limits.max_per_model.get() {
                        return Err(AnePlanError::OverPerModel);
                    }
                }
            }
        }
        let mut held_seen = vec![false; waiting.len()];
        for entry in &self.held {
            if entry.waiting >= waiting.len() {
                return Err(AnePlanError::NoSuchWaiting);
            }
            if seen[entry.waiting] {
                return Err(AnePlanError::HeldAndPlanned);
            }
            if std::mem::replace(&mut held_seen[entry.waiting], true) {
                return Err(AnePlanError::WaitingTwice);
            }
        }
        if seen
            .iter()
            .zip(&held_seen)
            .any(|(&planned, &is_held)| !planned && !is_held)
        {
            return Err(AnePlanError::UnaccountedWaiting);
        }
        Ok(())
    }

    pub fn dispatches(&self) -> &[PlannedDispatch] {
        &self.dispatches
    }

    pub fn held(&self) -> &[AneHeld] {
        &self.held
    }

    pub fn ane_count(&self) -> usize {
        self.dispatches
            .iter()
            .filter(|item| item.target == AneTarget::Ane)
            .count()
    }

    pub fn cpu_fallback_count(&self) -> usize {
        self.dispatches
            .iter()
            .filter(|item| item.target == AneTarget::CpuFallback)
            .count()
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
