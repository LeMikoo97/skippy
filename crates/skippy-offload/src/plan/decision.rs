//! Validated device offload plan. Built only through [`OffloadPlan::new`], which
//! enforces slot bounds, per-model exclusivity, fallback eligibility, and
//! complete accounting for every waiting dispatch.

use std::collections::{HashMap, HashSet};
use std::time::Duration;

use crate::device::OffloadDevice;

use super::view::{OffloadModelKey, OffloadView};

/// Where a planned waiting dispatch runs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OffloadTarget {
    Device,
    Fallback,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PlannedDispatch {
    /// Position in [`OffloadView::waiting`].
    pub waiting: usize,
    pub target: OffloadTarget,
}

/// Why a waiting dispatch was not admitted on this tick.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum OffloadHoldReason {
    SlotsFull,
    ModelBusy,
    LatencyCap,
    HigherPriority,
    ReservedForHigherPriority,
    BackgroundPacing,
    PrimaryDeviceBusy,
    BatchFull,
    TierMismatch,
    NotChosen,
}

impl OffloadHoldReason {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::SlotsFull => "slots_full",
            Self::ModelBusy => "model_busy",
            Self::LatencyCap => "latency_cap",
            Self::HigherPriority => "higher_priority",
            Self::ReservedForHigherPriority => "reserved_for_higher_priority",
            Self::BackgroundPacing => "background_pacing",
            Self::PrimaryDeviceBusy => "primary_device_busy",
            Self::BatchFull => "batch_full",
            Self::TierMismatch => "tier_mismatch",
            Self::NotChosen => "not_chosen",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct OffloadHeld {
    pub waiting: usize,
    pub reason: OffloadHoldReason,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, thiserror::Error)]
pub enum OffloadPlanError {
    #[error("dispatch index out of range for view")]
    NoSuchWaiting,
    #[error("waiting dispatch referenced more than once")]
    WaitingTwice,
    #[error("waiting dispatch both planned and held")]
    HeldAndPlanned,
    #[error("fallback planned for a dispatch that forbids fallback")]
    FallbackNotAllowed,
    #[error("planned device dispatches exceed available slot capacity")]
    OverSlots,
    #[error("planned device dispatches exceed per-tick batch pick limit")]
    OverBatchPick,
    #[error("planned device dispatches exceed per-model concurrency limit")]
    OverPerModel,
    #[error("planned device dispatch conflicts with an exclusive model dispatch")]
    ExclusiveModelConflict,
    #[error("every waiting dispatch must be either planned or held")]
    UnaccountedWaiting,
}

/// One validated scheduling decision over an [`OffloadView`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct OffloadPlan {
    dispatches: Vec<PlannedDispatch>,
    held: Vec<OffloadHeld>,
}

impl OffloadPlan {
    pub fn new<D: OffloadDevice>(
        view: &OffloadView<'_, D>,
        dispatches: Vec<PlannedDispatch>,
        held: Vec<OffloadHeld>,
    ) -> Result<Self, OffloadPlanError> {
        let plan = Self { dispatches, held };
        plan.validate_for(view)?;
        Ok(plan)
    }

    pub fn validate_for<D: OffloadDevice>(
        &self,
        view: &OffloadView<'_, D>,
    ) -> Result<(), OffloadPlanError> {
        let waiting = view.waiting();
        let limits = view.limits();
        let mut seen = vec![false; waiting.len()];
        let mut model_counts: HashMap<OffloadModelKey, usize> = HashMap::new();
        let mut exclusive_models: HashSet<OffloadModelKey> = HashSet::new();
        for active in view.active() {
            *model_counts.entry(active.model).or_default() += 1;
            if active.model_concurrency.is_exclusive() {
                exclusive_models.insert(active.model);
            }
        }
        let mut device_picks = 0usize;
        for planned in &self.dispatches {
            let item = waiting
                .get(planned.waiting)
                .ok_or(OffloadPlanError::NoSuchWaiting)?;
            if std::mem::replace(&mut seen[planned.waiting], true) {
                return Err(OffloadPlanError::WaitingTwice);
            }
            match planned.target {
                OffloadTarget::Fallback => {
                    if !item.fallback_policy.allows_fallback() {
                        return Err(OffloadPlanError::FallbackNotAllowed);
                    }
                }
                OffloadTarget::Device => {
                    device_picks += 1;
                    if device_picks > view.available_slots() {
                        return Err(OffloadPlanError::OverSlots);
                    }
                    if device_picks > limits.max_batch_pick.get() {
                        return Err(OffloadPlanError::OverBatchPick);
                    }
                    let count = model_counts.entry(item.model).or_default();
                    if exclusive_models.contains(&item.model)
                        || (item.model_concurrency.is_exclusive() && *count > 0)
                    {
                        return Err(OffloadPlanError::ExclusiveModelConflict);
                    }
                    *count += 1;
                    if item.model_concurrency.is_exclusive() {
                        exclusive_models.insert(item.model);
                    } else if *count > view.max_per_model_for(item.model).get() {
                        return Err(OffloadPlanError::OverPerModel);
                    }
                }
            }
        }
        let mut held_seen = vec![false; waiting.len()];
        for entry in &self.held {
            if entry.waiting >= waiting.len() {
                return Err(OffloadPlanError::NoSuchWaiting);
            }
            if seen[entry.waiting] {
                return Err(OffloadPlanError::HeldAndPlanned);
            }
            if std::mem::replace(&mut held_seen[entry.waiting], true) {
                return Err(OffloadPlanError::WaitingTwice);
            }
        }
        if seen
            .iter()
            .zip(&held_seen)
            .any(|(&planned, &is_held)| !planned && !is_held)
        {
            return Err(OffloadPlanError::UnaccountedWaiting);
        }
        Ok(())
    }

    pub fn dispatches(&self) -> &[PlannedDispatch] {
        &self.dispatches
    }

    pub fn held(&self) -> &[OffloadHeld] {
        &self.held
    }

    pub fn device_count(&self) -> usize {
        self.dispatches
            .iter()
            .filter(|item| item.target == OffloadTarget::Device)
            .count()
    }

    pub fn fallback_count(&self) -> usize {
        self.dispatches
            .iter()
            .filter(|item| item.target == OffloadTarget::Fallback)
            .count()
    }
}

/// Output of one [`super::OffloadPolicy::plan`] call, pairing the validated plan
/// with the cost model's latency estimate for tracing.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct OffloadDecision {
    pub plan: OffloadPlan,
    pub predicted: Duration,
    pub predicted_contention: Duration,
}
