//! Built-in offload scheduling policies:
//! - [`LatencyBoundedPolicy`]: priority + warm-affinity + shortest-first with
//!   starvation aging, contention capping, and fallback shedding.
//! - [`WorkBalancedPolicy`]: longest-processing-time-first placement for
//!   independent batch work.

use std::collections::{HashMap, HashSet};
use std::fmt;
use std::marker::PhantomData;
use std::num::{NonZeroU32, NonZeroUsize};
use std::time::Duration;

use crate::device::OffloadDevice;

use super::cost::{OffloadCostModel, OffloadShape};
use super::decision::{
    OffloadDecision, OffloadHeld, OffloadHoldReason, OffloadPlan, OffloadPlanError, OffloadTarget,
    PlannedDispatch,
};
use super::sources::PrimaryDeviceActivity;
use super::view::{
    OffloadModelKey, OffloadPriority, OffloadView, ResidencyTier, UpcomingDispatch, WaitingDispatch,
};
use super::{OffloadPolicy, PolicyWakeDeadlines};

/// Maximum predicted contention latency an extra concurrent dispatch may add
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

/// Wait threshold after which a fallback-capable dispatch sheds to fallback when
/// its device slot or model is busy. Zero means shed immediately when the device
/// cannot admit.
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

/// Margin added to an incoming hint's remaining ETA when deciding whether a
/// lower-priority dispatch would overlap the reserved high-priority arrival.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct ReservationSlack(Duration);

impl ReservationSlack {
    pub const ZERO: Self = Self(Duration::ZERO);
    pub const DEFAULT: Self = Self(Duration::from_millis(2));

    pub const fn from_millis(millis: u64) -> Self {
        Self(Duration::from_millis(millis))
    }

    pub const fn get(self) -> Duration {
        self.0
    }
}

/// Minimum quiet interval enforced between consecutive `Background`
/// dispatches when [`BackgroundPacing::InterDispatchGap`] is active.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct BackgroundGap(Duration);

impl BackgroundGap {
    pub const DEFAULT: Self = Self(Duration::from_millis(60));

    pub const fn from_millis(millis: NonZeroU32) -> Self {
        Self(Duration::from_millis(millis.get() as u64))
    }

    pub const fn get(self) -> Duration {
        self.0
    }
}

/// Throttling applied to `Background` offload dispatches while the host's
/// primary device is serving interactive traffic over unified memory.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum BackgroundPacing {
    #[default]
    Disabled,
    InterDispatchGap(BackgroundGap),
}

/// Deferral applied when the host's primary compute device is mid-batch,
/// avoiding collisions on shared primary-device queues or unified memory
/// bandwidth (bounded by [`LatencyBoundedParams::max_wait`]).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum PrimaryDeviceDeferral {
    #[default]
    Disabled,
    /// Defer while [`PrimaryDeviceActivity::is_interactive`] is true.
    DeferWhileInteractive,
    /// Defer while [`PrimaryDeviceActivity::is_busy`] is true.
    DeferWhileBusy,
}

impl PrimaryDeviceDeferral {
    pub const fn defers(self, activity: PrimaryDeviceActivity) -> bool {
        match self {
            Self::Disabled => false,
            Self::DeferWhileInteractive => activity.is_interactive(),
            Self::DeferWhileBusy => activity.is_busy(),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LatencyBoundedParams {
    pub contention_cap: ContentionCap,
    pub max_wait: MaxWait,
    pub fallback_wait: FallbackWait,
    pub reservation_slack: ReservationSlack,
    pub background_pacing: BackgroundPacing,
    pub primary_device_deferral: PrimaryDeviceDeferral,
    /// Worst residency tier permitted on the target device (`None` permits all tiers).
    pub max_residency: Option<ResidencyTier>,
}

impl LatencyBoundedParams {
    pub const fn with_contention_cap(mut self, contention_cap: ContentionCap) -> Self {
        self.contention_cap = contention_cap;
        self
    }

    pub const fn with_max_wait(mut self, max_wait: MaxWait) -> Self {
        self.max_wait = max_wait;
        self
    }

    pub const fn with_fallback_wait(mut self, fallback_wait: FallbackWait) -> Self {
        self.fallback_wait = fallback_wait;
        self
    }

    pub const fn with_reservation_slack(mut self, reservation_slack: ReservationSlack) -> Self {
        self.reservation_slack = reservation_slack;
        self
    }

    pub const fn with_background_pacing(mut self, background_pacing: BackgroundPacing) -> Self {
        self.background_pacing = background_pacing;
        self
    }

    pub const fn with_primary_device_deferral(
        mut self,
        primary_device_deferral: PrimaryDeviceDeferral,
    ) -> Self {
        self.primary_device_deferral = primary_device_deferral;
        self
    }

    pub const fn with_max_residency(mut self, max_residency: ResidencyTier) -> Self {
        self.max_residency = Some(max_residency);
        self
    }
}

impl Default for LatencyBoundedParams {
    fn default() -> Self {
        Self {
            contention_cap: ContentionCap::DEFAULT,
            max_wait: MaxWait::DEFAULT,
            fallback_wait: FallbackWait::DEFAULT,
            reservation_slack: ReservationSlack::DEFAULT,
            background_pacing: BackgroundPacing::Disabled,
            primary_device_deferral: PrimaryDeviceDeferral::Disabled,
            max_residency: None,
        }
    }
}

/// Priority, warm-residency, and shortest-first policy with starvation aging,
/// contention bounding, and optional fallback shedding.
pub struct LatencyBoundedPolicy<D: OffloadDevice> {
    params: LatencyBoundedParams,
    decisions: u64,
    admitted_device: u64,
    routed_fallback: u64,
    held_slots_full: u64,
    held_model_busy: u64,
    held_latency_cap: u64,
    held_reserved: u64,
    held_background_pacing: u64,
    held_primary_device_busy: u64,
    held_tier_mismatch: u64,
    _device: PhantomData<fn() -> D>,
}

impl<D: OffloadDevice> Clone for LatencyBoundedPolicy<D> {
    fn clone(&self) -> Self {
        Self {
            params: self.params,
            decisions: self.decisions,
            admitted_device: self.admitted_device,
            routed_fallback: self.routed_fallback,
            held_slots_full: self.held_slots_full,
            held_model_busy: self.held_model_busy,
            held_latency_cap: self.held_latency_cap,
            held_reserved: self.held_reserved,
            held_background_pacing: self.held_background_pacing,
            held_primary_device_busy: self.held_primary_device_busy,
            held_tier_mismatch: self.held_tier_mismatch,
            _device: PhantomData,
        }
    }
}

impl<D: OffloadDevice> fmt::Debug for LatencyBoundedPolicy<D> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("LatencyBoundedPolicy")
            .field("device", &D::NAME)
            .field("params", &self.params)
            .field("decisions", &self.decisions)
            .field("admitted_device", &self.admitted_device)
            .field("routed_fallback", &self.routed_fallback)
            .finish()
    }
}

impl<D: OffloadDevice> LatencyBoundedPolicy<D> {
    pub fn new(params: LatencyBoundedParams) -> Self {
        Self {
            params,
            decisions: 0,
            admitted_device: 0,
            routed_fallback: 0,
            held_slots_full: 0,
            held_model_busy: 0,
            held_latency_cap: 0,
            held_reserved: 0,
            held_background_pacing: 0,
            held_primary_device_busy: 0,
            held_tier_mismatch: 0,
            _device: PhantomData,
        }
    }

    fn candidate_order<F>(
        &self,
        waiting: &[WaitingDispatch<D>],
        predict: &F,
    ) -> Vec<(usize, Duration)>
    where
        F: Fn(&OffloadShape<D>) -> Duration,
    {
        let mut ranked: Vec<(usize, Duration)> = waiting
            .iter()
            .enumerate()
            .map(|(index, item)| {
                let solo = predict(
                    &OffloadShape::solo(item.workload, item.units, item.program_residency)
                        .with_model(item.model)
                        .with_transfer_bytes(item.transfer_bytes)
                        .with_residency(item.residency),
                );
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
                .then_with(|| right.program_residency.cmp(&left.program_residency))
                .then_with(|| left_solo.cmp(&right_solo))
                .then_with(|| left.order.cmp(&right.order))
        });
        ranked
    }

    fn check_reservation_conflict<F>(
        &self,
        occupancy: &ActiveOccupancy,
        view: &OffloadView<'_, D>,
        item: &WaitingDispatch<D>,
        solo: Duration,
        predict: &F,
    ) -> Option<OffloadHoldReason>
    where
        F: Fn(&OffloadShape<D>) -> Duration,
    {
        let upcoming = view.upcoming();
        if upcoming.is_empty() {
            return None;
        }
        let limits = view.limits();
        let slack = self.params.reservation_slack.get();
        let overlapping: Vec<&UpcomingDispatch<D>> = upcoming
            .iter()
            .filter(|hint| {
                hint.priority > item.priority && solo > hint.remaining_eta.saturating_add(slack)
            })
            .collect();
        if overlapping.is_empty() {
            return None;
        }

        let remaining_after_item = limits
            .max_in_flight
            .get()
            .saturating_sub(occupancy.in_flight + 1);
        if remaining_after_item < overlapping.len() {
            return Some(OffloadHoldReason::ReservedForHigherPriority);
        }

        let conc_after_both =
            NonZeroUsize::new((occupancy.in_flight + 2).min(limits.max_in_flight.get()))
                .unwrap_or(NonZeroUsize::MIN);
        for hint in overlapping {
            if hint.model == item.model
                && (hint.model_concurrency.is_exclusive()
                    || item.model_concurrency.is_exclusive()
                    || occupancy
                        .model_counts
                        .get(&item.model)
                        .copied()
                        .unwrap_or(0)
                        + 1
                        >= view.max_per_model_for(item.model).get())
            {
                return Some(OffloadHoldReason::ReservedForHigherPriority);
            }
            let hint_solo = predict(
                &OffloadShape::solo(hint.workload, hint.units, hint.program_residency)
                    .with_model(hint.model)
                    .with_transfer_bytes(hint.transfer_bytes)
                    .with_residency(hint.residency),
            );
            let hint_at_conc = predict(
                &OffloadShape::at_concurrency(
                    hint.workload,
                    hint.units,
                    conc_after_both,
                    hint.program_residency,
                )
                .with_model(hint.model)
                .with_transfer_bytes(hint.transfer_bytes)
                .with_residency(hint.residency),
            );
            if hint_at_conc.saturating_sub(hint_solo) > self.params.contention_cap.get() {
                return Some(OffloadHoldReason::ReservedForHigherPriority);
            }
        }
        None
    }

    fn check_block_reason<F>(
        &self,
        occupancy: &ActiveOccupancy,
        view: &OffloadView<'_, D>,
        picks: usize,
        item: &WaitingDispatch<D>,
        solo: Duration,
        predict: &F,
    ) -> Option<OffloadHoldReason>
    where
        F: Fn(&OffloadShape<D>) -> Duration,
    {
        if self
            .params
            .max_residency
            .is_some_and(|max_tier| item.residency > max_tier)
        {
            return Some(OffloadHoldReason::TierMismatch);
        }
        if let Some(reason) = occupancy.base_block_reason(view, picks, item) {
            return Some(reason);
        }
        let aged = item.waited >= self.params.max_wait.get();
        if !aged
            && self
                .params
                .primary_device_deferral
                .defers(view.host().primary_activity)
        {
            return Some(OffloadHoldReason::PrimaryDeviceBusy);
        }
        if !aged
            && item.priority == OffloadPriority::Background
            && view.host().primary_activity.is_interactive()
            && let BackgroundPacing::InterDispatchGap(gap) = self.params.background_pacing
            && view
                .since_last_background_complete()
                .is_some_and(|elapsed| elapsed < gap.get())
        {
            return Some(OffloadHoldReason::BackgroundPacing);
        }
        if !aged
            && let Some(reason) =
                self.check_reservation_conflict(occupancy, view, item, solo, predict)
        {
            return Some(reason);
        }
        if occupancy.in_flight > 0 {
            let next_conc = NonZeroUsize::new(occupancy.in_flight + 1).unwrap();
            let shape = OffloadShape::at_concurrency(
                item.workload,
                item.units,
                next_conc,
                item.program_residency,
            )
            .with_model(item.model)
            .with_transfer_bytes(item.transfer_bytes)
            .with_residency(item.residency);
            let at_conc = predict(&shape);
            let delta = at_conc.saturating_sub(solo);
            if !aged && delta > self.params.contention_cap.get() {
                return Some(OffloadHoldReason::LatencyCap);
            }
        }
        None
    }

    fn record_hold(&mut self, reason: OffloadHoldReason) {
        match reason {
            OffloadHoldReason::SlotsFull => self.held_slots_full += 1,
            OffloadHoldReason::ModelBusy => self.held_model_busy += 1,
            OffloadHoldReason::LatencyCap => self.held_latency_cap += 1,
            OffloadHoldReason::ReservedForHigherPriority => self.held_reserved += 1,
            OffloadHoldReason::BackgroundPacing => self.held_background_pacing += 1,
            OffloadHoldReason::PrimaryDeviceBusy => self.held_primary_device_busy += 1,
            OffloadHoldReason::TierMismatch => self.held_tier_mismatch += 1,
            _ => {}
        }
    }

    /// Plan one tick using a caller-supplied prediction closure.
    pub fn plan_with<F>(
        &mut self,
        view: &OffloadView<'_, D>,
        predict: F,
    ) -> Result<OffloadDecision, OffloadPlanError>
    where
        F: Fn(&OffloadShape<D>) -> Duration,
    {
        let waiting = view.waiting();
        let ranked = self.candidate_order(waiting, &predict);
        let mut occupancy = ActiveOccupancy::from_view(view);
        let mut dispatches = Vec::new();
        let mut held = Vec::new();
        let mut device_picks = 0usize;
        let mut predicted = Duration::ZERO;
        let mut predicted_contention = Duration::ZERO;

        for (index, solo) in ranked {
            let item = &waiting[index];
            if let Some(reason) =
                self.check_block_reason(&occupancy, view, device_picks, item, solo, &predict)
            {
                if item.fallback_policy.allows_fallback()
                    && item.waited >= self.params.fallback_wait.get()
                {
                    dispatches.push(PlannedDispatch {
                        waiting: index,
                        target: OffloadTarget::Fallback,
                    });
                    self.routed_fallback += 1;
                } else {
                    self.record_hold(reason);
                    held.push(OffloadHeld {
                        waiting: index,
                        reason,
                    });
                }
                continue;
            }

            let next_conc = NonZeroUsize::new(occupancy.in_flight + 1).unwrap();
            let shape = OffloadShape::at_concurrency(
                item.workload,
                item.units,
                next_conc,
                item.program_residency,
            )
            .with_model(item.model)
            .with_transfer_bytes(item.transfer_bytes)
            .with_residency(item.residency);
            let at_conc = predict(&shape);
            predicted = predicted.max(at_conc);
            predicted_contention = predicted_contention.max(at_conc.saturating_sub(solo));
            occupancy.admit(item);
            device_picks += 1;
            self.admitted_device += 1;
            dispatches.push(PlannedDispatch {
                waiting: index,
                target: OffloadTarget::Device,
            });
        }

        self.decisions += 1;
        let plan = OffloadPlan::new(view, dispatches, held)?;
        Ok(OffloadDecision {
            plan,
            predicted,
            predicted_contention,
        })
    }
}

impl<D: OffloadDevice> Default for LatencyBoundedPolicy<D> {
    fn default() -> Self {
        Self::new(LatencyBoundedParams::default())
    }
}

struct ActiveOccupancy {
    model_counts: HashMap<OffloadModelKey, usize>,
    exclusive_models: HashSet<OffloadModelKey>,
    in_flight: usize,
}

impl ActiveOccupancy {
    fn from_view<D: OffloadDevice>(view: &OffloadView<'_, D>) -> Self {
        let mut model_counts = HashMap::new();
        let mut exclusive_models = HashSet::new();
        for active in view.active() {
            *model_counts.entry(active.model).or_default() += 1;
            if active.model_concurrency.is_exclusive() {
                exclusive_models.insert(active.model);
            }
        }
        Self {
            model_counts,
            exclusive_models,
            in_flight: view.active().len(),
        }
    }

    fn model_blocked<D: OffloadDevice>(
        &self,
        item: &WaitingDispatch<D>,
        max_per_model: usize,
    ) -> bool {
        let count = self.model_counts.get(&item.model).copied().unwrap_or(0);
        if self.exclusive_models.contains(&item.model)
            || (item.model_concurrency.is_exclusive() && count > 0)
        {
            return true;
        }
        item.model_concurrency.is_shared() && count >= max_per_model
    }

    fn base_block_reason<D: OffloadDevice>(
        &self,
        view: &OffloadView<'_, D>,
        picks: usize,
        item: &WaitingDispatch<D>,
    ) -> Option<OffloadHoldReason> {
        let limits = view.limits();
        if self.in_flight >= limits.max_in_flight.get() {
            Some(OffloadHoldReason::SlotsFull)
        } else if picks >= limits.max_batch_pick.get() {
            Some(OffloadHoldReason::BatchFull)
        } else if self.model_blocked(item, view.max_per_model_for(item.model).get()) {
            Some(OffloadHoldReason::ModelBusy)
        } else {
            None
        }
    }

    fn admit<D: OffloadDevice>(&mut self, item: &WaitingDispatch<D>) {
        *self.model_counts.entry(item.model).or_default() += 1;
        if item.model_concurrency.is_exclusive() {
            self.exclusive_models.insert(item.model);
        }
        self.in_flight += 1;
    }
}

impl<D: OffloadDevice> OffloadPolicy<D> for LatencyBoundedPolicy<D> {
    fn name(&self) -> &'static str {
        "latency_bounded"
    }

    fn plan(
        &mut self,
        view: &OffloadView<'_, D>,
        cost: &dyn OffloadCostModel<D>,
    ) -> Result<OffloadDecision, OffloadPlanError> {
        self.plan_with(view, |shape| cost.predict(shape))
    }

    fn observe(&mut self, _shape: &OffloadShape<D>, _took: Duration) {}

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
            ("admitted_device", self.admitted_device as f64),
            ("routed_fallback", self.routed_fallback as f64),
            ("held_slots_full", self.held_slots_full as f64),
            ("held_model_busy", self.held_model_busy as f64),
            ("held_latency_cap", self.held_latency_cap as f64),
            ("held_reserved", self.held_reserved as f64),
            ("held_background_pacing", self.held_background_pacing as f64),
            (
                "held_primary_device_busy",
                self.held_primary_device_busy as f64,
            ),
            ("held_tier_mismatch", self.held_tier_mismatch as f64),
        ]
    }

    fn wake_deadlines(&self) -> PolicyWakeDeadlines {
        PolicyWakeDeadlines {
            fallback_wait: Some(self.params.fallback_wait.get()),
            background_gap: match self.params.background_pacing {
                BackgroundPacing::Disabled => None,
                BackgroundPacing::InterDispatchGap(gap) => Some(gap.get()),
            },
            max_wait: Some(self.params.max_wait.get()),
        }
    }
}

/// Longest-processing-time-first offload policy for independent parallel batch
/// work, minimising makespan across device slots.
pub struct WorkBalancedPolicy<D: OffloadDevice> {
    max_wait: MaxWait,
    decisions: u64,
    admitted_device: u64,
    _device: PhantomData<fn() -> D>,
}

impl<D: OffloadDevice> Clone for WorkBalancedPolicy<D> {
    fn clone(&self) -> Self {
        Self {
            max_wait: self.max_wait,
            decisions: self.decisions,
            admitted_device: self.admitted_device,
            _device: PhantomData,
        }
    }
}

impl<D: OffloadDevice> fmt::Debug for WorkBalancedPolicy<D> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("WorkBalancedPolicy")
            .field("device", &D::NAME)
            .field("max_wait", &self.max_wait)
            .field("decisions", &self.decisions)
            .field("admitted_device", &self.admitted_device)
            .finish()
    }
}

impl<D: OffloadDevice> WorkBalancedPolicy<D> {
    pub fn new(max_wait: MaxWait) -> Self {
        Self {
            max_wait,
            decisions: 0,
            admitted_device: 0,
            _device: PhantomData,
        }
    }

    /// Plan one tick using a caller-supplied prediction closure.
    pub fn plan_with<F>(
        &mut self,
        view: &OffloadView<'_, D>,
        predict: F,
    ) -> Result<OffloadDecision, OffloadPlanError>
    where
        F: Fn(&OffloadShape<D>) -> Duration,
    {
        let waiting = view.waiting();
        let mut ranked: Vec<(usize, Duration)> = waiting
            .iter()
            .enumerate()
            .map(|(index, item)| {
                let solo = predict(
                    &OffloadShape::solo(item.workload, item.units, item.program_residency)
                        .with_model(item.model)
                        .with_transfer_bytes(item.transfer_bytes)
                        .with_residency(item.residency),
                );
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
        let mut device_picks = 0usize;
        let mut predicted = Duration::ZERO;
        let mut predicted_contention = Duration::ZERO;

        for (index, solo) in ranked {
            let item = &waiting[index];
            if let Some(reason) = occupancy.base_block_reason(view, device_picks, item) {
                held.push(OffloadHeld {
                    waiting: index,
                    reason,
                });
                continue;
            }
            let next_conc = NonZeroUsize::new(occupancy.in_flight + 1).unwrap();
            let shape = OffloadShape::at_concurrency(
                item.workload,
                item.units,
                next_conc,
                item.program_residency,
            )
            .with_model(item.model)
            .with_transfer_bytes(item.transfer_bytes)
            .with_residency(item.residency);
            let at_conc = predict(&shape);
            predicted = predicted.max(at_conc);
            predicted_contention = predicted_contention.max(at_conc.saturating_sub(solo));
            occupancy.admit(item);
            device_picks += 1;
            self.admitted_device += 1;
            dispatches.push(PlannedDispatch {
                waiting: index,
                target: OffloadTarget::Device,
            });
        }

        self.decisions += 1;
        let plan = OffloadPlan::new(view, dispatches, held)?;
        Ok(OffloadDecision {
            plan,
            predicted,
            predicted_contention,
        })
    }
}

impl<D: OffloadDevice> Default for WorkBalancedPolicy<D> {
    fn default() -> Self {
        Self::new(MaxWait::DEFAULT)
    }
}

impl<D: OffloadDevice> OffloadPolicy<D> for WorkBalancedPolicy<D> {
    fn name(&self) -> &'static str {
        "work_balanced"
    }

    fn plan(
        &mut self,
        view: &OffloadView<'_, D>,
        cost: &dyn OffloadCostModel<D>,
    ) -> Result<OffloadDecision, OffloadPlanError> {
        self.plan_with(view, |shape| cost.predict(shape))
    }

    fn observe(&mut self, _shape: &OffloadShape<D>, _took: Duration) {}

    fn telemetry(&self) -> Vec<(&'static str, f64)> {
        vec![
            ("decisions", self.decisions as f64),
            ("admitted_device", self.admitted_device as f64),
        ]
    }

    fn wake_deadlines(&self) -> PolicyWakeDeadlines {
        PolicyWakeDeadlines {
            fallback_wait: None,
            background_gap: None,
            max_wait: Some(self.max_wait.get()),
        }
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
