//! Setup-aware partition (sched-design "Policies for the simulator", SSP-S
//! and SSP-CF): each step, split the waiting prompts into groups that run
//! one after another, pricing each group's own steps with the generating
//! set growing as its prompts finish, and run the first group's first step
//! under a cap on what it adds to any generating request's gap.

use super::StepPolicy;
use super::cost::{CacheCaptureShape, MixOrSplit, StepCostModel, StepShape};
use super::plan::{
    CaptureHeld, DecodeRows, Held, HoldReason, PlanError, PlannedCapture, PlannedChunk, StepClass,
    StepDecision, StepPlan,
};
use super::view::{CacheCaptureUrgency, GenerationMode, StepMixing, StepView, WaitingPrompt};
use std::num::{NonZeroU32, NonZeroUsize};
use std::time::Duration;

/// Configuration for [`StallCap::Auto`]: single-step ceiling scaled to decode
/// latency.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DynamicStallConfig {
    step_decode_multiple: f64,
    min_step_cap: Duration,
    max_step_cap: Duration,
}

impl DynamicStallConfig {
    pub const DEFAULT: Self = Self {
        step_decode_multiple: 6.0,
        min_step_cap: Duration::from_millis(250),
        max_step_cap: Duration::from_millis(750),
    };

    /// Validates finite positive `step_decode_multiple` and non-zero
    /// `min_step_cap <= max_step_cap`.
    pub fn new(
        step_decode_multiple: f64,
        min_step_cap: Duration,
        max_step_cap: Duration,
    ) -> Option<Self> {
        (step_decode_multiple.is_finite()
            && step_decode_multiple > 0.0
            && !min_step_cap.is_zero()
            && min_step_cap <= max_step_cap)
            .then_some(Self {
                step_decode_multiple,
                min_step_cap,
                max_step_cap,
            })
    }

    pub const fn step_decode_multiple(self) -> f64 {
        self.step_decode_multiple
    }

    pub const fn min_step_cap(self) -> Duration {
        self.min_step_cap
    }

    pub const fn max_step_cap(self) -> Duration {
        self.max_step_cap
    }
}

/// The most one step may add to a generating request's gap.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum StallCap {
    Fixed(NonZeroU32),
    Auto(DynamicStallConfig),
}

impl StallCap {
    pub const FIXED_DEFAULT: Self = Self::Fixed(NonZeroU32::new(250).unwrap());
    pub const DEFAULT: Self = Self::Auto(DynamicStallConfig::DEFAULT);

    pub const fn from_millis(millis: NonZeroU32) -> Self {
        Self::Fixed(millis)
    }

    pub const fn get(self) -> Duration {
        match self {
            Self::Fixed(cap) => Duration::from_millis(cap.get() as u64),
            Self::Auto(cfg) => cfg.min_step_cap,
        }
    }

    pub const fn is_auto(self) -> bool {
        matches!(self, Self::Auto(_))
    }
}

/// Which prompt of a group takes the group's first tokens.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FinishOrder {
    /// Shortest remaining first: short prompts start generating early (SSP-S).
    ShortestFirst,
    /// Longest remaining first, so a group's prompts finish in its last step
    /// together, behind a barrier that keeps a held prompt from being
    /// overtaken (SSP-CF).
    CoFinish,
}

/// Whether the policy may read the requests' output bounds.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum OutputBoundHint {
    #[default]
    None,
    MaxTokens,
}

impl OutputBoundHint {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::None => "none",
            Self::MaxTokens => "max_tokens",
        }
    }
}

/// The weight of a generating request's added gap against a waiting
/// prompt's added wait: the design's lambda. Positive and finite.
#[derive(Clone, Copy, Debug, PartialEq, PartialOrd)]
pub struct Exchange(f64);

impl Exchange {
    pub const SHORTEST_FIRST: Self = Self(1.0);
    pub const CO_FINISH: Self = Self(10.0);

    pub fn new(lambda: f64) -> Option<Self> {
        (lambda.is_finite() && lambda > 0.0).then_some(Self(lambda))
    }

    pub const fn get(self) -> f64 {
        self.0
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PartitionParams {
    pub finish: FinishOrder,
    pub exchange: Exchange,
    pub stall_cap: StallCap,
    /// Prompts waiting longer than this go in the first group.
    pub age: Duration,
    pub output_bound: OutputBoundHint,
    /// Under co-finish, the longest a prompt that could finish may be held
    /// for others to finish with it; then it goes first and the barrier lets
    /// it through. None: no cap.
    pub max_hold: Option<MaxHold>,
}

/// The longest co-finish holds a prompt it could finish.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct MaxHold(Duration);

impl MaxHold {
    /// About one miss's prefill on the GB10 (0.9 s), so a hit can still
    /// finish with the miss it arrived with, and no longer.
    pub const DEFAULT: Self = Self(Duration::from_millis(1_000));

    pub const fn from_millis(millis: NonZeroU32) -> Self {
        Self(Duration::from_millis(millis.get() as u64))
    }

    pub const fn get(self) -> Duration {
        self.0
    }
}

impl PartitionParams {
    pub const AGE: Duration = Duration::from_millis(4_000);

    pub const fn shortest_first() -> Self {
        Self {
            finish: FinishOrder::ShortestFirst,
            exchange: Exchange::SHORTEST_FIRST,
            stall_cap: StallCap::DEFAULT,
            age: Self::AGE,
            output_bound: OutputBoundHint::None,
            max_hold: None,
        }
    }

    pub const fn co_finish() -> Self {
        Self {
            finish: FinishOrder::CoFinish,
            exchange: Exchange::CO_FINISH,
            max_hold: Some(MaxHold::DEFAULT),
            ..Self::shortest_first()
        }
    }
}

/// Weight of one millisecond of a waiting prompt's first-token time.
const TTFT_WEIGHT: f64 = 1.0 / 500.0;
/// Weight of one millisecond of a generating request's mean gap, per unit
/// of exchange.
const GAP_WEIGHT: f64 = 1.0 / 21.0;
/// The output length assumed when none is known.
const OUTPUT_REFERENCE: f64 = 128.0;
/// A group's steps are priced this far ahead at most.
const PRICED_STEPS: usize = 64;
/// Mixed steps a learning model runs before its own mixing price is believed.
const MIXED_WARMUP_PROBES: u64 = 4;
/// A learning model re-probes mixing this often, counted in fired prompt steps.
const REPROBE_EVERY_CADENCE_STEPS: u64 = 64;
/// How far behind two steps a re-probed mixed step may be priced.
const REPROBE_TOLERANCE: Duration = Duration::from_millis(25);
/// How far the price per token of a whole microbatch must undercut the
/// minimum chunk's for a separate progress step to take it instead.
const WHOLE_MICROBATCH_SAVING: f64 = 0.90;
/// The most waiting prompts the partition considers in one step, from the
/// front of the key order; the rest wait for a later group. The search grows
/// with the cube of this, and runs before every step.
pub const PLANNED_PROMPTS: usize = 16;

pub struct SetupAwarePartition {
    params: PartitionParams,
    holds: Holds,
    stall_cap_decodes: u32,
    cadence_steps: u64,
    last_effective_stall_cap: Duration,
    last_step_stalled_decode: bool,
}

/// Prompts held while they could have finished, by their order, with how
/// long they had waited when the hold began.
#[derive(Clone, Debug, Default)]
struct Holds {
    since: std::collections::BTreeMap<u64, Duration>,
    started: u64,
    capped: u64,
    longest: Duration,
}

impl Holds {
    fn age(&self, prompt: &WaitingPrompt) -> Option<Duration> {
        self.since
            .get(&prompt.order)
            .map(|&began| prompt.waited.saturating_sub(began))
    }

    /// After a plan: a prompt whose offer would finish it and that the plan
    /// did not finish is held; one it finished is released.
    fn update(&mut self, view: &StepView<'_>, plan: &StepPlan, max_hold: MaxHold) {
        let waiting = view.waiting();
        let finished = |index: usize| {
            plan.chunks().iter().any(|chunk| {
                chunk.prompt == index && waiting[index].finishes_with(chunk.tokens.get())
            })
        };
        self.since
            .retain(|order, _| waiting.iter().any(|prompt| prompt.order == *order));
        self.longest = Duration::ZERO;
        waiting.iter().enumerate().for_each(|(index, prompt)| {
            let could_finish = prompt
                .offer
                .is_some_and(|offer| prompt.finishes_with(offer.tokens()));
            if finished(index) {
                if self.age(prompt).is_some_and(|age| age >= max_hold.get()) {
                    self.capped += 1;
                }
                self.since.remove(&prompt.order);
            } else if could_finish {
                if !self.since.contains_key(&prompt.order) {
                    self.started += 1;
                    self.since.insert(prompt.order, prompt.waited);
                }
                self.longest = self.longest.max(self.age(prompt).unwrap_or_default());
            }
        });
    }
}

impl SetupAwarePartition {
    pub fn new(params: PartitionParams) -> Self {
        Self {
            params,
            holds: Holds::default(),
            stall_cap_decodes: 0,
            cadence_steps: 0,
            last_effective_stall_cap: params.stall_cap.get(),
            last_step_stalled_decode: false,
        }
    }

    pub const fn params(&self) -> PartitionParams {
        self.params
    }

    fn maybe_plan_capture(
        &self,
        view: &StepView<'_>,
        cost: &dyn StepCostModel,
    ) -> Result<Option<StepDecision>, PlanError> {
        let captures = view.captures();
        if captures.is_empty() {
            return Ok(None);
        }
        let mut ranked: Vec<usize> = (0..captures.len()).collect();
        ranked.sort_by(|&a, &b| {
            captures[b]
                .urgency
                .cmp(&captures[a].urgency)
                .then_with(|| captures[a].order.cmp(&captures[b].order))
        });
        let no_prompt_offers = view.waiting().iter().all(|prompt| prompt.offer.is_none());
        let generating_active = !view.generating().is_empty();
        let selected = ranked.iter().enumerate().find_map(|(pos, &idx)| {
            let offer = captures[idx];
            let is_shutdown = offer.urgency == CacheCaptureUrgency::Shutdown;
            if !is_shutdown
                && (!no_prompt_offers || (generating_active && self.last_step_stalled_decode))
            {
                return None;
            }
            let predicted = cost.predict_capture(&CacheCaptureShape {
                bytes: offer.bytes.get(),
            });
            let admit =
                is_shutdown || !generating_active || predicted <= self.last_effective_stall_cap;
            admit.then_some((pos, idx, predicted))
        });
        let Some((selected_pos, selected_idx, predicted)) = selected else {
            return Ok(None);
        };
        let held = ranked
            .iter()
            .enumerate()
            .filter(|&(pos, _)| pos != selected_pos)
            .map(|(_, &capture)| CaptureHeld {
                capture,
                reason: HoldReason::StepFull,
            })
            .collect();
        let plan = StepPlan::capture(
            view,
            vec![PlannedCapture {
                capture: selected_idx,
            }],
            held,
        )?;
        Ok(Some(StepDecision {
            class: StepClass::CacheCapture,
            plan,
            predicted,
            predicted_stall: if generating_active {
                predicted
            } else {
                Duration::ZERO
            },
            shrunk: false,
        }))
    }
}

impl StepPolicy for SetupAwarePartition {
    fn name(&self) -> &'static str {
        match self.params.finish {
            FinishOrder::ShortestFirst => "shortest_first",
            FinishOrder::CoFinish => "co_finish",
        }
    }

    fn plan(
        &mut self,
        view: &StepView<'_>,
        cost: &dyn StepCostModel,
    ) -> Result<StepDecision, PlanError> {
        let overdue: Vec<usize> = match self.params.max_hold {
            Some(max_hold)
                if self.params.finish == FinishOrder::CoFinish && !self.holds.since.is_empty() =>
            {
                view.waiting()
                    .iter()
                    .enumerate()
                    .filter(|(_, prompt)| {
                        prompt.offer.is_some()
                            && self
                                .holds
                                .age(prompt)
                                .is_some_and(|age| age >= max_hold.get())
                    })
                    .map(|(index, _)| index)
                    .collect()
            }
            _ => Vec::new(),
        };
        let planner = Planner::new(
            self.params,
            view,
            cost,
            overdue,
            self.stall_cap_decodes,
            self.cadence_steps,
        );
        self.last_effective_stall_cap = planner.step_cap_for(planner.generation_shape());
        if let Some(decision) = self.maybe_plan_capture(view, cost)? {
            self.last_step_stalled_decode = !view.generating().is_empty();
            if let Some(max_hold) = self.params.max_hold {
                self.holds.update(view, &decision.plan, max_hold);
            }
            return Ok(decision);
        }
        let (decision, cadence) = planner.decide()?;
        self.last_step_stalled_decode =
            !view.generating().is_empty() && decision.plan.decode() == DecodeRows::None;
        match cadence {
            CadenceUpdate::Reset => self.stall_cap_decodes = 0,
            CadenceUpdate::HeldInfeasible => {
                self.stall_cap_decodes = self.stall_cap_decodes.saturating_add(1);
            }
            CadenceUpdate::Fired => {
                self.stall_cap_decodes = 0;
                self.cadence_steps = self.cadence_steps.saturating_add(1);
            }
        }
        if let Some(max_hold) = self.params.max_hold {
            self.holds.update(view, &decision.plan, max_hold);
        }
        Ok(decision)
    }

    fn observe(&mut self, _shape: &StepShape, _took: Duration) {}

    fn telemetry(&self) -> Vec<(&'static str, f64)> {
        let params = self.params;
        let millis = |duration: Duration| duration.as_secs_f64() * 1_000.0;
        vec![
            ("exchange", params.exchange.get()),
            ("stall_cap_ms", millis(params.stall_cap.get())),
            (
                "effective_stall_cap_ms",
                millis(self.last_effective_stall_cap),
            ),
            (
                "stall_cap_auto",
                f64::from(u8::from(params.stall_cap.is_auto())),
            ),
            ("age_ms", millis(params.age)),
            (
                "output_bound_max_tokens",
                f64::from(u8::from(params.output_bound == OutputBoundHint::MaxTokens)),
            ),
            (
                "max_hold_ms",
                params
                    .max_hold
                    .map_or(0.0, |max_hold| millis(max_hold.get())),
            ),
            ("holds_started", self.holds.started as f64),
            ("holds_capped", self.holds.capped as f64),
            ("hold_ms", millis(self.holds.longest)),
            ("cadence_steps", self.cadence_steps as f64),
        ]
    }
}

/// One step's planning, over one view.
struct Planner<'v, 'c> {
    params: PartitionParams,
    view: &'v StepView<'v>,
    cost: &'c dyn StepCostModel,
    deepest: usize,
    output_reference: f64,
    /// Prompts held past the max-hold cap: they go first and pass the barrier.
    overdue: Vec<usize>,
    /// Consecutive decode-only steps planned while `StallCap` could not fit
    /// even `MinChunk`.
    stall_cap_decodes: u32,
    /// Prompt steps the policy has fired behind a stall cap, for its periodic
    /// re-probe of mixing.
    cadence_steps: u64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum CadenceUpdate {
    Reset,
    HeldInfeasible,
    Fired,
}

/// How a step with generating requests prices what it adds to their gap.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum StallPricing {
    /// Separate: no decode rows in the step; stall is the prompt step itself.
    Separate,
    /// Mixed: decode rows join the step; stall is mixed minus decode_step.
    Mixed,
}

/// Simulated or live generation mix for one step.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct GenerationShape {
    serial_lanes: usize,
    verify_requests: usize,
    verify_rows: usize,
}

impl GenerationShape {
    const ZERO: Self = Self {
        serial_lanes: 0,
        verify_requests: 0,
        verify_rows: 0,
    };

    fn from_view(view: &StepView<'_>) -> Self {
        Self {
            serial_lanes: view.serial_decode_rows(),
            verify_requests: view.verify_requests(),
            verify_rows: view.verify_rows(),
        }
    }

    #[cfg(test)]
    const fn serial_only(lanes: usize) -> Self {
        Self {
            serial_lanes: lanes,
            verify_requests: 0,
            verify_rows: 0,
        }
    }

    const fn with_extra_serial(self, extra_lanes: usize) -> Self {
        Self {
            serial_lanes: self.serial_lanes.saturating_add(extra_lanes),
            ..self
        }
    }

    const fn request_lanes(self) -> usize {
        self.serial_lanes.saturating_add(self.verify_requests)
    }

    const fn target_rows(self) -> usize {
        self.serial_lanes.saturating_add(self.verify_rows)
    }

    const fn is_empty(self) -> bool {
        self.serial_lanes == 0 && self.verify_requests == 0 && self.verify_rows == 0
    }

    const fn into_step_shape(self, deepest_context: usize) -> StepShape {
        StepShape::decode_only(self.serial_lanes, deepest_context)
            .with_verify(self.verify_requests, self.verify_rows)
    }
}

/// Remaining output budgets for requests already generating when a group forecast starts.
struct LeavingRequests {
    serial: Vec<u32>,
    verify: Vec<(u32, usize)>,
}

impl LeavingRequests {
    fn from_view(view: &StepView<'_>, bound: OutputBoundHint) -> Self {
        if bound == OutputBoundHint::None {
            return Self {
                serial: Vec::new(),
                verify: Vec::new(),
            };
        }
        let mut serial = Vec::new();
        let mut verify = Vec::new();
        for request in view.generating() {
            if let Some(remaining) = request.remaining() {
                match request.mode {
                    GenerationMode::Serial => serial.push(remaining),
                    GenerationMode::VerifyWindow(window) => {
                        verify.push((remaining, window.window_tokens.get()));
                    }
                }
            }
        }
        serial.sort_unstable();
        verify.sort_unstable_by_key(|&(remaining, _)| remaining);
        Self { serial, verify }
    }

    fn advance(&mut self, step: u32, shape: &mut GenerationShape, finished: usize) {
        let serial_gone = self
            .serial
            .iter()
            .take_while(|&&remaining| remaining <= step)
            .count();
        self.serial.drain(..serial_gone);
        let verify_gone = self
            .verify
            .iter()
            .take_while(|&&(remaining, _)| remaining <= step)
            .count();
        let verify_gone_rows: usize = self.verify[..verify_gone]
            .iter()
            .map(|&(_, rows)| rows)
            .sum();
        self.verify.drain(..verify_gone);
        shape.serial_lanes = shape
            .serial_lanes
            .saturating_add(finished)
            .saturating_sub(serial_gone);
        shape.verify_requests = shape.verify_requests.saturating_sub(verify_gone);
        shape.verify_rows = shape.verify_rows.saturating_sub(verify_gone_rows);
    }
}

impl<'v, 'c> Planner<'v, 'c> {
    fn new(
        params: PartitionParams,
        view: &'v StepView<'v>,
        cost: &'c dyn StepCostModel,
        overdue: Vec<usize>,
        stall_cap_decodes: u32,
        cadence_steps: u64,
    ) -> Self {
        let output_reference = match params.output_bound {
            OutputBoundHint::None => OUTPUT_REFERENCE,
            OutputBoundHint::MaxTokens => {
                let (sum, count) = view
                    .waiting()
                    .iter()
                    .filter_map(|prompt| prompt.output_bound)
                    .fold((0.0_f64, 0usize), |(sum, count), bound| {
                        (sum + f64::from(bound.get()), count + 1)
                    });
                if count == 0 {
                    OUTPUT_REFERENCE
                } else {
                    (sum / count as f64).max(2.0)
                }
            }
        };
        Self {
            params,
            view,
            cost,
            deepest: view.deepest_context(),
            output_reference,
            overdue,
            stall_cap_decodes,
            cadence_steps,
        }
    }

    fn millis(duration: Duration) -> f64 {
        duration.as_secs_f64() * 1_000.0
    }

    fn generation_shape(&self) -> GenerationShape {
        GenerationShape::from_view(self.view)
    }

    fn prompt(&self, index: usize) -> &WaitingPrompt {
        &self.view.waiting()[index]
    }

    /// Waiting prompts with a chunk offered, shortest remaining first, the
    /// ones past the age bound ahead of the rest.
    #[cfg(test)]
    fn candidates(&self) -> (Vec<usize>, usize) {
        let (order, aged, _) = self.candidates_and_prefix_holds();
        (order, aged)
    }

    fn candidates_and_prefix_holds(&self) -> (Vec<usize>, usize, Vec<Held>) {
        let offered: Vec<usize> = self
            .view
            .waiting()
            .iter()
            .enumerate()
            .filter(|(_, prompt)| prompt.offer.is_some())
            .map(|(index, _)| index)
            .collect();
        let should_hold_for_prefix = |index: usize| {
            let prompt = self.prompt(index);
            if prompt.waited > self.params.age || self.overdue.contains(&index) {
                return false;
            }
            let Some(prefix) = prompt.prefix else {
                return false;
            };
            if prefix.awaitable.is_some() {
                return true;
            }
            prompt.next_checkpoint.is_some()
                && offered.iter().any(|&other_index| {
                    if other_index == index {
                        return false;
                    }
                    let other = self.prompt(other_index);
                    other.prefix.is_some_and(|op| op.key == prefix.key)
                        && other.next_checkpoint.is_some()
                        && (other.done, std::cmp::Reverse(other.order))
                            > (prompt.done, std::cmp::Reverse(prompt.order))
                })
        };
        let (mut deferred, mut order): (Vec<usize>, Vec<usize>) = offered
            .iter()
            .copied()
            .partition(|&index| should_hold_for_prefix(index));
        if order.is_empty()
            && self.view.generating().is_empty()
            && !deferred.is_empty()
            && let Some(pos) = deferred
                .iter()
                .enumerate()
                .max_by_key(|&(_, &index)| {
                    let prompt = self.prompt(index);
                    (prompt.done, std::cmp::Reverse(prompt.order))
                })
                .map(|(pos, _)| pos)
        {
            order.push(deferred.remove(pos));
        }
        let prefix_held: Vec<Held> = deferred
            .into_iter()
            .map(|prompt| Held {
                prompt,
                reason: HoldReason::LaterGroup,
            })
            .collect();
        order.sort_by_key(|&index| {
            let prompt = self.prompt(index);
            (
                prompt.remaining.get(),
                std::cmp::Reverse(prompt.prefix.map_or(0, |p| p.restorable_now)),
                prompt.order,
            )
        });
        order.sort_by_key(|&index| self.prompt(index).waited <= self.params.age);
        let aged = order
            .iter()
            .take_while(|&&index| self.prompt(index).waited > self.params.age)
            .count();
        (order, aged, prefix_held)
    }

    fn fill_order(&self, group: &[usize]) -> Vec<usize> {
        let mut order = group.to_vec();
        if self.params.finish == FinishOrder::CoFinish {
            order.sort_by_key(|&index| {
                let prompt = self.prompt(index);
                (std::cmp::Reverse(prompt.remaining.get()), prompt.order)
            });
        }
        order
    }

    fn price(&self, shape: GenerationShape, tokens: usize, prompts: usize) -> MixOrSplit {
        MixOrSplit::price_with_verify(
            self.cost,
            shape.serial_lanes,
            shape.verify_requests,
            shape.verify_rows,
            tokens,
            prompts,
            self.deepest,
        )
    }

    fn mixing_pays(&self, price: &MixOrSplit) -> bool {
        if self.view.mixing() != StepMixing::Mixed {
            return false;
        }
        if price.mixing_pays() {
            return true;
        }
        // A model that learns from mixed steps has to run some before it can
        // price them, and one early sample must not lock mixing out for good.
        let Some(mixed_observed) = self.cost.mixed_observed() else {
            return false;
        };
        !self.view.generating().is_empty()
            && (mixed_observed < MIXED_WARMUP_PROBES
                || (self.cadence_steps > 0
                    && self
                        .cadence_steps
                        .is_multiple_of(REPROBE_EVERY_CADENCE_STEPS)
                    && price.mixed <= price.split_cost().saturating_add(REPROBE_TOLERANCE)))
    }

    fn effective_stall(&self, price: &MixOrSplit) -> Duration {
        if self.mixing_pays(price) {
            price.mixed.saturating_sub(price.decode_step)
        } else {
            price.prompt_step
        }
    }

    fn stall(&self, pricing: StallPricing, price: &MixOrSplit) -> Duration {
        match pricing {
            StallPricing::Separate => price.prompt_step,
            StallPricing::Mixed => price.mixed.saturating_sub(price.decode_step),
        }
    }

    fn decode_step(&self, shape: GenerationShape) -> f64 {
        if shape.is_empty() {
            return 0.0;
        }
        Self::millis(self.cost.predict(&shape.into_step_shape(self.deepest)))
    }

    fn step_cap_for(&self, shape: GenerationShape) -> Duration {
        match self.params.stall_cap {
            StallCap::Fixed(cap) => Duration::from_millis(cap.get() as u64),
            StallCap::Auto(cfg) => {
                // Before observing a real decode-only step, `PromptOnly` residuals can inflate
                // `fixed`, so do not extrapolate `6 * d(g)` from an unanchored intercept.
                if self.cost.decode_observed() == Some(0) {
                    return cfg.min_step_cap;
                }
                let min_ms = Self::millis(cfg.min_step_cap);
                let max_ms = Self::millis(cfg.max_step_cap);
                let raw_ms = cfg.step_decode_multiple * self.decode_step(shape);
                if raw_ms.is_nan() || raw_ms <= min_ms {
                    cfg.min_step_cap
                } else if raw_ms >= max_ms {
                    cfg.max_step_cap
                } else {
                    Duration::from_secs_f64(raw_ms / 1_000.0)
                }
            }
        }
    }

    fn prompt_ms_per_token(&self, tokens: usize) -> f64 {
        Self::millis(self.price(GenerationShape::ZERO, tokens, 1).prompt_step) / tokens as f64
    }

    fn qualifies_for_setup_snap(
        &self,
        cfg: DynamicStallConfig,
        tokens: usize,
        min_tokens: usize,
        step_stall: Duration,
    ) -> bool {
        if tokens <= min_tokens {
            return false;
        }
        let limits = self.view.limits();
        let snap_cap = limits
            .min_chunk
            .get()
            .saturating_mul(2)
            .saturating_add(limits.grid.get());
        if tokens > snap_cap {
            return false;
        }
        let Some(ubatch) = self.cost.ubatch() else {
            return false;
        };
        if tokens > ubatch.get() || step_stall > cfg.max_step_cap {
            return false;
        }
        self.prompt_ms_per_token(tokens)
            <= WHOLE_MICROBATCH_SAVING * self.prompt_ms_per_token(min_tokens)
    }

    fn setup_snap_offer(&self, index: usize, pricing: StallPricing) -> Option<usize> {
        let StallCap::Auto(cfg) = self.params.stall_cap else {
            return None;
        };
        let offer_tokens = self.prompt(index).offer?.tokens();
        let min_tokens = self.min_prompt_chunk(index)?;
        let step_stall = self.stall(
            pricing,
            &self.price(self.generation_shape(), offer_tokens, 1),
        );
        self.qualifies_for_setup_snap(cfg, offer_tokens, min_tokens, step_stall)
            .then_some(offer_tokens)
    }

    /// Absorbs a sub-grid remainder (`0 < offer - tokens < grid`) into a single
    /// chunk when it fits in `room_tokens`, stays in the same microbatch,
    /// respects the `CoFinish` barrier, and (if over `step_cap`) adds less
    /// stall than running the orphan tail as a separate step.
    fn capture_tail(
        &self,
        index: usize,
        tokens: usize,
        room_tokens: usize,
        pricing: StallPricing,
        barrier_oldest: Option<usize>,
    ) -> usize {
        let prompt = self.prompt(index);
        let Some(offer) = prompt.offer else {
            return tokens;
        };
        let offer_tokens = offer.tokens();
        let Some(rem) = offer_tokens.checked_sub(tokens) else {
            return tokens;
        };
        if rem == 0 || rem >= self.view.limits().grid.get() || offer_tokens > room_tokens {
            return tokens;
        }
        if barrier_oldest.is_some_and(|oldest| {
            index != oldest && !self.overdue.contains(&index) && prompt.finishes_with(offer_tokens)
        }) {
            return tokens;
        }
        let shape = self.generation_shape();
        let decode_rows = match pricing {
            StallPricing::Mixed => shape.target_rows(),
            StallPricing::Separate => 0,
        };
        if let Some(ubatch) = self.cost.ubatch() {
            let u = ubatch.get();
            if tokens.saturating_add(decode_rows).div_ceil(u)
                != offer_tokens.saturating_add(decode_rows).div_ceil(u)
            {
                return tokens;
            }
        }
        if !shape.is_empty() {
            let offer_stall = self.stall(pricing, &self.price(shape, offer_tokens, 1));
            if offer_stall > self.step_cap_for(shape) {
                let tokens_stall = self.stall(pricing, &self.price(shape, tokens, 1));
                let rem_stall = self.stall(pricing, &self.price(shape, rem, 1));
                if offer_stall >= tokens_stall.saturating_add(rem_stall) {
                    return tokens;
                }
            }
        }
        offer_tokens
    }

    /// Prompt tokens the step's rows and tokens leave for chunks.
    fn room(&self, shape: GenerationShape) -> (usize, usize) {
        let limits = self.view.limits();
        let decode_tokens = shape.target_rows();
        let tokens = limits.step_tokens.get().saturating_sub(decode_tokens);
        let tokens = limits.pool_room_tokens.map_or(tokens, |room| {
            tokens.min(room.saturating_sub(decode_tokens))
        });
        let rows = limits.lanes.get().saturating_sub(shape.request_lanes());
        let rows = limits
            .max_prompts
            .map_or(rows, |limit| rows.min(limit.get()));
        (tokens, rows)
    }

    /// The chunks a step takes from `order`, in that order, within `cap`
    /// tokens and `rows` rows, each ending its offer or on the grid, none
    /// below the minimum chunk unless it ends its offer.
    fn take(&self, order: &[usize], cap: usize, rows: usize) -> Vec<PlannedChunk> {
        let limits = self.view.limits();
        let grid = limits.grid.get();
        let min_chunk = limits.min_chunk.get();
        let mut chunks = Vec::new();
        let mut used = 0usize;
        for &index in order {
            if chunks.len() >= rows {
                break;
            }
            let prompt = self.prompt(index);
            let Some(offer) = prompt.offer else { continue };
            let left = cap.saturating_sub(used);
            let prompt_min = min_chunk.max(offer.floor());
            let tokens = if offer.tokens() <= left {
                offer.tokens()
            } else {
                let end = (prompt.done + left) / grid * grid;
                let mut tokens = end.saturating_sub(prompt.done);
                if tokens < prompt_min {
                    continue;
                }
                let rem = offer.tokens() - tokens;
                if rem < min_chunk {
                    if !chunks.is_empty() {
                        continue;
                    }
                    if offer.tokens() >= min_chunk * 2 {
                        let max_end = (prompt.done + offer.tokens() - min_chunk) / grid * grid;
                        let reduced = max_end.saturating_sub(prompt.done);
                        if reduced >= prompt_min {
                            tokens = reduced;
                        }
                    }
                }
                tokens
            };
            let Some(tokens) = NonZeroUsize::new(tokens) else {
                continue;
            };
            used += tokens.get();
            chunks.push(PlannedChunk {
                prompt: index,
                tokens,
            });
        }
        chunks
    }

    /// Smallest legal grid-aligned (or whole-offer) chunk for `index`.
    fn min_prompt_chunk(&self, index: usize) -> Option<usize> {
        let limits = self.view.limits();
        let grid = limits.grid.get();
        let prompt = self.prompt(index);
        let offer = prompt.offer?;
        let min_tokens = limits.min_chunk.get().max(offer.floor());
        let tokens = if offer.tokens() <= min_tokens {
            offer.tokens()
        } else {
            let end = (prompt.done + min_tokens).div_ceil(grid) * grid;
            end.saturating_sub(prompt.done).min(offer.tokens())
        };
        (tokens > 0).then_some(tokens)
    }

    /// The chunk a separate progress step takes from `index`: its smallest
    /// legal one, or a whole microbatch of its offer when that is cheaper per
    /// token, since the step pays its fixed part either way.
    fn separate_progress_chunk(&self, index: usize, room_tokens: usize) -> Option<usize> {
        let min_tokens = self
            .min_prompt_chunk(index)
            .filter(|&tokens| tokens <= room_tokens)?;
        let whole_microbatch = self
            .cost
            .ubatch()
            .and_then(|ubatch| self.take(&[index], ubatch.get().min(room_tokens), 1).pop())
            .map(|chunk| chunk.tokens.get())
            .filter(|&tokens| tokens > min_tokens);
        let Some(ubatch_tokens) = whole_microbatch else {
            return Some(min_tokens);
        };
        if self.prompt_ms_per_token(ubatch_tokens)
            <= WHOLE_MICROBATCH_SAVING * self.prompt_ms_per_token(min_tokens)
        {
            Some(ubatch_tokens)
        } else {
            Some(min_tokens)
        }
    }

    /// Defers non-finishing sub-microbatch `Separate` chunks when `fallback_progress`
    /// can pace and fire a whole microbatch at `>= 10%` lower cost per token.
    fn prefers_paced_microbatch(
        &self,
        chunks: &[PlannedChunk],
        room_tokens: usize,
        pricing: StallPricing,
    ) -> bool {
        let shape = self.generation_shape();
        if shape.is_empty() || pricing != StallPricing::Separate || chunks.is_empty() {
            return false;
        }
        if chunks.iter().any(|chunk| {
            let prompt = self.prompt(chunk.prompt);
            let tokens = chunk.tokens.get();
            prompt.finishes_with(tokens)
                || prompt.offer.is_some_and(|offer| tokens >= offer.tokens())
        }) {
            return false;
        }
        let chosen_tokens: usize = chunks.iter().map(|chunk| chunk.tokens.get()).sum();
        let Some(ubatch_tokens) = self
            .separate_progress_chunk(chunks[0].prompt, room_tokens)
            .filter(|&tokens| tokens > chosen_tokens)
        else {
            return false;
        };
        self.prompt_ms_per_token(ubatch_tokens)
            <= WHOLE_MICROBATCH_SAVING * self.prompt_ms_per_token(chosen_tokens)
            && self.stall(StallPricing::Separate, &self.price(shape, ubatch_tokens, 1))
                > self.step_cap_for(shape)
    }

    /// The largest step of `order`'s offers within `room` whose stall keeps
    /// under the cap, scanning down the grid from the room the step has.
    fn capped_take_in(
        &self,
        order: &[usize],
        room: (usize, usize),
        pricing: StallPricing,
        barrier_oldest: Option<usize>,
    ) -> Vec<PlannedChunk> {
        let has_generating = !self.view.generating().is_empty();
        let (tokens, rows) = room;
        if tokens == 0 || rows == 0 {
            return Vec::new();
        }
        let Some(floor) = order
            .iter()
            .filter_map(|&index| self.min_prompt_chunk(index))
            .filter(|&chunk| chunk <= tokens)
            .min()
        else {
            return Vec::new();
        };
        let grid = self.view.limits().grid.get();
        let full = self.take(order, tokens, rows);
        let fits = |chunks: &[PlannedChunk]| self.fits(pricing, chunks);
        let under_cap = if !has_generating || fits(&full) {
            full
        } else {
            let top = full.iter().map(|chunk| chunk.tokens.get()).sum::<usize>();
            let mut cap = top / grid * grid;
            let mut found = Vec::new();
            while cap >= floor {
                let chunks = self.take(order, cap, rows);
                if !chunks.is_empty() && fits(&chunks) {
                    found = chunks;
                    break;
                }
                if cap < grid {
                    break;
                }
                cap -= grid;
            }
            if found.is_empty() {
                // Whole offers smaller than the grid or not aligned with the grid scan.
                found = self.take(order, floor, rows);
                if !fits(&found) {
                    found.clear();
                }
            }
            found
        };
        if has_generating
            && let Some(&first) = order.first()
            && let Some(snap) = self.setup_snap_offer(first, pricing)
            && snap <= tokens
            && (under_cap.is_empty()
                || under_cap
                    .iter()
                    .all(|chunk| chunk.prompt == first && chunk.tokens.get() < snap))
            && let Some(snap_tokens) = NonZeroUsize::new(snap)
        {
            return vec![PlannedChunk {
                prompt: first,
                tokens: snap_tokens,
            }];
        }
        if !has_generating || under_cap.is_empty() {
            return under_cap;
        }
        let mut chosen = self.unspilled(under_cap, order, rows, pricing, fits);
        if chosen.len() == 1 {
            let captured = self.capture_tail(
                chosen[0].prompt,
                chosen[0].tokens.get(),
                tokens,
                pricing,
                barrier_oldest,
            );
            if let Some(captured) = NonZeroUsize::new(captured) {
                chosen[0].tokens = captured;
            }
        }
        if self.prefers_paced_microbatch(&chosen, tokens, pricing) {
            return Vec::new();
        }
        chosen
    }

    /// Whether a step of these chunks keeps what it adds to the generating
    /// requests' gap under the cap.
    fn fits(&self, pricing: StallPricing, chunks: &[PlannedChunk]) -> bool {
        if chunks.len() == 1
            && let Some(snap) = self.setup_snap_offer(chunks[0].prompt, pricing)
            && chunks[0].tokens.get() == snap
        {
            return true;
        }
        let shape = self.generation_shape();
        let tokens = chunks.iter().map(|chunk| chunk.tokens.get()).sum();
        let price = self.price(shape, tokens, chunks.len());
        self.stall(pricing, &price) <= self.step_cap_for(shape)
    }

    /// A mixed step packs its rows in with its prompt tokens, microbatch by
    /// microbatch, so a chunk a grid step past one microbatch pays for a
    /// second, nearly empty one. When the step spills that little and the
    /// same offers cut back to one microbatch are cheaper per token, take those.
    fn unspilled(
        &self,
        chunks: Vec<PlannedChunk>,
        order: &[usize],
        rows: usize,
        pricing: StallPricing,
        fits: impl Fn(&[PlannedChunk]) -> bool,
    ) -> Vec<PlannedChunk> {
        if pricing != StallPricing::Mixed {
            return chunks;
        }
        let shape = self.generation_shape();
        let decode_rows = shape.target_rows();
        let top: usize = chunks.iter().map(|chunk| chunk.tokens.get()).sum();
        let Some(ubatch) = self.cost.ubatch() else {
            return chunks;
        };
        let Some(spill) = top
            .checked_add(decode_rows)
            .and_then(|packed| packed.checked_sub(ubatch.get()))
        else {
            return chunks;
        };
        let grid = self.view.limits().grid.get();
        let single = self.take(
            order,
            ubatch.get().saturating_sub(decode_rows) / grid * grid,
            rows,
        );
        let single_top: usize = single.iter().map(|chunk| chunk.tokens.get()).sum();
        let ms_per_token = |tokens: usize, prompts: usize| {
            Self::millis(self.price(shape, tokens, prompts).mixed) / tokens as f64
        };
        let cheaper = single_top > 0
            && ms_per_token(single_top, single.len()) < ms_per_token(top, chunks.len());
        if spill <= grid && cheaper && fits(&single) {
            single
        } else {
            chunks
        }
    }

    /// Smallest legal single-prompt progress chunk from `order`, preferring
    /// `Mixed` only when `mixing_pays` holds and `room(shape)` fits; otherwise
    /// `Separate` in `room(GenerationShape::ZERO)` so unprofitable mixing is never forced.
    fn progress_step(
        &self,
        order: &[usize],
        oldest_first: bool,
        barrier_oldest: Option<usize>,
    ) -> Option<(Vec<PlannedChunk>, StallPricing)> {
        let shape = self.generation_shape();
        let candidates: std::borrow::Cow<'_, [usize]> = if oldest_first {
            let mut sorted = order.to_vec();
            sorted.sort_by_key(|&index| self.prompt(index).order);
            std::borrow::Cow::Owned(sorted)
        } else {
            std::borrow::Cow::Borrowed(order)
        };
        let pick_in = |room: (usize, usize), whole_microbatch: bool| -> Option<PlannedChunk> {
            let (room_tokens, room_rows) = room;
            if room_tokens == 0 || room_rows == 0 {
                return None;
            }
            for &index in candidates.iter() {
                let Some(min_tokens) = self.min_prompt_chunk(index) else {
                    continue;
                };
                if min_tokens > room_tokens {
                    continue;
                }
                let tokens = if whole_microbatch {
                    let base = self.separate_progress_chunk(index, room_tokens)?;
                    self.capture_tail(
                        index,
                        base,
                        room_tokens,
                        StallPricing::Separate,
                        barrier_oldest,
                    )
                } else {
                    self.capture_tail(
                        index,
                        min_tokens,
                        room_tokens,
                        StallPricing::Mixed,
                        barrier_oldest,
                    )
                };
                if barrier_oldest.is_some_and(|oldest| {
                    index != oldest
                        && !self.overdue.contains(&index)
                        && self.prompt(index).finishes_with(tokens)
                }) {
                    continue;
                }
                if let Some(tokens) = NonZeroUsize::new(tokens) {
                    return Some(PlannedChunk {
                        prompt: index,
                        tokens,
                    });
                }
            }
            None
        };
        if !shape.is_empty()
            && let Some(chunk) = pick_in(self.room(shape), false)
            && self.mixing_pays(&self.price(shape, chunk.tokens.get(), 1))
        {
            let sep_chunk = (!self.prompt(chunk.prompt).finishes_with(chunk.tokens.get()))
                .then(|| pick_in(self.room(GenerationShape::ZERO), true))
                .flatten()
                .filter(|sep| {
                    let mixed_tokens = chunk.tokens.get();
                    let sep_tokens = sep.tokens.get();
                    if sep_tokens <= mixed_tokens {
                        return false;
                    }
                    let mixed_stall_per_tok = Self::millis(
                        self.stall(StallPricing::Mixed, &self.price(shape, mixed_tokens, 1)),
                    ) / mixed_tokens as f64;
                    self.prompt_ms_per_token(sep_tokens)
                        <= WHOLE_MICROBATCH_SAVING * mixed_stall_per_tok
                });
            if let Some(sep) = sep_chunk {
                return Some((vec![sep], StallPricing::Separate));
            }
            return Some((vec![chunk], StallPricing::Mixed));
        }
        pick_in(self.room(GenerationShape::ZERO), true)
            .map(|chunk| (vec![chunk], StallPricing::Separate))
    }

    /// Prompt tokens a priced step takes with `shape` generating, under the
    /// cap: the largest grid multiple, by bisection, for prompts with
    /// `left` tokens each in fill order.
    fn priced_cap(&self, shape: GenerationShape, left: &[usize]) -> usize {
        if shape.is_empty() {
            return self.room(GenerationShape::ZERO).0;
        }
        let (mixed_room, mixed_rows) = self.room(shape);
        let (room, rows) = if self.view.mixing() == StepMixing::Mixed && mixed_rows > 0 {
            (mixed_room, mixed_rows)
        } else {
            self.room(GenerationShape::ZERO)
        };
        let limits = self.view.limits();
        let grid = limits.grid.get();
        let min_chunk = limits.min_chunk.get();
        let grid_min = min_chunk.div_ceil(grid) * grid;
        let floor = left
            .iter()
            .copied()
            .filter(|&tokens| tokens > 0)
            .map(|tokens| {
                if tokens <= min_chunk {
                    tokens
                } else {
                    grid_min.min(tokens)
                }
            })
            .min()
            .unwrap_or(grid);
        let stall = |cap: usize| {
            let mut used = 0;
            let mut prompts = 0;
            left.iter()
                .filter(|&&tokens| tokens > 0)
                .take(rows)
                .for_each(|&tokens| {
                    if used < cap {
                        used += tokens.min(cap - used);
                        prompts += 1;
                    }
                });
            self.effective_stall(&self.price(shape, used, prompts))
        };
        let step_cap = self.step_cap_for(shape);
        let (mut low, mut high) = (0usize, room / grid);
        while low < high {
            let mid = (low + high).div_ceil(2);
            if stall(mid * grid) <= step_cap {
                low = mid;
            } else {
                high = mid - 1;
            }
        }
        let base_cap = (low * grid).max(floor).min(room);
        if let StallCap::Auto(cfg) = self.params.stall_cap
            && let Some(first_left) = left.iter().copied().find(|&tokens| tokens > 0)
            && base_cap < first_left
            && first_left <= room
        {
            let first_min = if first_left <= min_chunk {
                first_left
            } else {
                grid_min.min(first_left)
            };
            let first_stall = self.effective_stall(&self.price(shape, first_left, 1));
            if self.qualifies_for_setup_snap(cfg, first_left, first_min, first_stall) {
                return first_left;
            }
        }
        base_cap
    }

    /// The cost of running `group` to the end of its prefill with `shape`
    /// generating and `waiting` prompts not yet generating, in first-token
    /// and gap terms.
    fn group_cost(&self, group: &[usize], mut shape: GenerationShape, mut waiting: usize) -> f64 {
        let order = self.fill_order(group);
        let mut left: Vec<usize> = order
            .iter()
            .map(|&index| self.prompt(index).remaining.get())
            .collect();
        let mut leaving = LeavingRequests::from_view(self.view, self.params.output_bound);
        let (_, rows) = self.room(GenerationShape::ZERO);
        let gap_weight = GAP_WEIGHT * self.params.exchange.get() / (self.output_reference - 1.0);
        let mut cost = 0.0;
        let mut step = 0u32;
        while left.iter().any(|&tokens| tokens > 0) && (step as usize) < PRICED_STEPS {
            step += 1;
            let cap = self.priced_cap(shape, &left);
            let mut used = 0;
            let mut prompts = 0;
            let mut finished = 0;
            left.iter_mut()
                .filter(|tokens| **tokens > 0)
                .take(rows)
                .for_each(|tokens| {
                    if used < cap {
                        let taken = (*tokens).min(cap - used);
                        *tokens -= taken;
                        used += taken;
                        prompts += 1;
                        finished += usize::from(*tokens == 0);
                    }
                });
            let price = self.price(shape, used, prompts);
            let mixed = !shape.is_empty() && self.mixing_pays(&price);
            let wall = Self::millis(if mixed {
                price.mixed
            } else {
                price.prompt_step
            });
            cost += TTFT_WEIGHT * waiting as f64 * wall;
            if !shape.is_empty() {
                let decode = self.decode_step(shape);
                let stall = if mixed { wall - decode } else { wall };
                cost += gap_weight * shape.request_lanes() as f64 * stall;
                if !mixed {
                    cost += TTFT_WEIGHT * waiting as f64 * decode;
                }
            }
            waiting = waiting.saturating_sub(finished);
            leaving.advance(step, &mut shape, finished);
        }
        cost
    }

    /// The first group of the cheapest split of `order` into consecutive
    /// groups; the aged prompts are all in it.
    fn first_group(&self, order: &[usize], aged: usize) -> (usize, f64) {
        let count = order.len();
        let base_shape = self.generation_shape();
        let mut best = vec![0.0f64; count + 1];
        let mut cut = vec![0usize; count];
        (0..count).rev().for_each(|start| {
            let first_end = if start == 0 && aged > 0 {
                aged - 1
            } else {
                start
            };
            let (end, cost) = (first_end.max(start)..count)
                .map(|end| {
                    let cost = self.group_cost(
                        &order[start..=end],
                        base_shape.with_extra_serial(start),
                        count - start,
                    ) + best[end + 1];
                    (end, cost)
                })
                .fold((start, f64::INFINITY), |chosen, candidate| {
                    if candidate.1 < chosen.1 {
                        candidate
                    } else {
                        chosen
                    }
                });
            best[start] = cost;
            cut[start] = end;
        });
        (cut[0] + 1, best[0])
    }

    fn select_initial_chunks(
        &self,
        order: &[usize],
        group: &[usize],
        shape: GenerationShape,
        waited_a_step: bool,
        barrier_oldest: Option<usize>,
        held: &mut Vec<Held>,
    ) -> (StallPricing, Vec<PlannedChunk>, Vec<PlannedChunk>) {
        let (room, pricing, mut chunks) = if shape.is_empty() {
            let room = self.room(GenerationShape::ZERO);
            let chunks = self.capped_take_in(group, room, StallPricing::Separate, barrier_oldest);
            (room, StallPricing::Separate, chunks)
        } else if waited_a_step {
            let room = self.room(shape);
            let chunks = if self.view.mixing() == StepMixing::Mixed {
                self.capped_take_in(group, room, StallPricing::Mixed, barrier_oldest)
            } else {
                Vec::new()
            };
            (room, StallPricing::Mixed, chunks)
        } else {
            let mixed_room = self.room(shape);
            let mixed_chunks = if self.view.mixing() == StepMixing::Mixed
                && mixed_room.0 > 0
                && mixed_room.1 > 0
            {
                self.capped_take_in(group, mixed_room, StallPricing::Mixed, barrier_oldest)
            } else {
                Vec::new()
            };
            let mixed_pays = !mixed_chunks.is_empty() && {
                let tokens: usize = mixed_chunks.iter().map(|chunk| chunk.tokens.get()).sum();
                self.mixing_pays(&self.price(shape, tokens, mixed_chunks.len()))
            };
            if mixed_pays {
                (mixed_room, StallPricing::Mixed, mixed_chunks)
            } else {
                let separate_room = self.room(GenerationShape::ZERO);
                let separate_chunks = self.capped_take_in(
                    group,
                    separate_room,
                    StallPricing::Separate,
                    barrier_oldest,
                );
                (separate_room, StallPricing::Separate, separate_chunks)
            }
        };
        let uncapped = if !shape.is_empty() {
            self.take(group, room.0, room.1)
        } else {
            Vec::new()
        };
        if self.params.finish == FinishOrder::CoFinish {
            chunks = self.barrier(order, chunks, room, pricing, held);
        }
        if !chunks.is_empty() && !shape.is_empty() && waited_a_step {
            let tokens: usize = chunks.iter().map(|chunk| chunk.tokens.get()).sum();
            if !self.mixing_pays(&self.price(shape, tokens, chunks.len())) {
                chunks.clear();
            }
        }
        (pricing, chunks, uncapped)
    }

    fn fallback_progress(
        &self,
        order: &[usize],
        aged: usize,
        group: &[usize],
        shape: GenerationShape,
        waited_a_step: bool,
        barrier_oldest: Option<usize>,
    ) -> (Option<(Vec<PlannedChunk>, StallPricing)>, CadenceUpdate) {
        // An aged prompt's step goes now, unless a generating request has
        // already waited out a step and the step would leave it out again:
        // then the decodes run alone and the prompt goes on the next step.
        let aged_step = if aged > 0 {
            self.progress_step(&order[..aged], true, None)
        } else {
            None
        };
        match aged_step {
            Some((aged_chunks, aged_pricing))
                if !waited_a_step || aged_pricing == StallPricing::Mixed =>
            {
                return (Some((aged_chunks, aged_pricing)), CadenceUpdate::Reset);
            }
            Some((_, StallPricing::Separate)) => return (None, CadenceUpdate::HeldInfeasible),
            _ => {}
        }
        let candidate = self
            .progress_step(group, false, barrier_oldest)
            .or_else(|| {
                barrier_oldest.and_then(|oldest| self.progress_step(&[oldest], false, None))
            });
        let Some((cadence_chunks, cadence_pricing)) = candidate else {
            return (None, CadenceUpdate::Reset);
        };
        let tokens = cadence_chunks[0].tokens.get();
        let price = self.price(shape, tokens, 1);
        let step_stall = self.stall(cadence_pricing, &price);
        let step_cap = self.step_cap_for(shape);
        if step_stall <= step_cap {
            return (None, CadenceUpdate::Reset);
        }
        let cap_ms = Self::millis(step_cap);
        let required_decodes = if cap_ms > 0.0 {
            (Self::millis(step_stall) / cap_ms).ceil() as u32
        } else {
            1
        }
        .max(1);
        let can_fire_separate = !waited_a_step || cadence_pricing == StallPricing::Mixed;
        if self.stall_cap_decodes >= required_decodes && can_fire_separate {
            (
                Some((cadence_chunks, cadence_pricing)),
                CadenceUpdate::Fired,
            )
        } else {
            (None, CadenceUpdate::HeldInfeasible)
        }
    }

    fn decide(&self) -> Result<(StepDecision, CadenceUpdate), PlanError> {
        let shape = self.generation_shape();
        let (order, aged, mut held) = self.candidates_and_prefix_holds();
        if order.is_empty() {
            return Ok((self.decode_only(held, false)?, CadenceUpdate::Reset));
        }
        let considered = order.len().min(PLANNED_PROMPTS.max(aged));
        let (group_len, _) = self.first_group(&order[..considered], aged);
        let group: Vec<usize> = self
            .overdue
            .iter()
            .copied()
            .chain(
                self.fill_order(&order[..group_len])
                    .into_iter()
                    .filter(|index| !self.overdue.contains(index)),
            )
            .collect();
        let waited_a_step = self.waited_a_step();
        let barrier_oldest = (self.params.finish == FinishOrder::CoFinish)
            .then(|| {
                order
                    .iter()
                    .copied()
                    .min_by_key(|&index| self.prompt(index).order)
            })
            .flatten();
        let (mut pricing, mut chunks, uncapped) = self.select_initial_chunks(
            &order,
            &group,
            shape,
            waited_a_step,
            barrier_oldest,
            &mut held,
        );
        let mut cadence = CadenceUpdate::Reset;
        if chunks.is_empty() && !shape.is_empty() {
            let (chosen, next_cadence) =
                self.fallback_progress(&order, aged, &group, shape, waited_a_step, barrier_oldest);
            cadence = next_cadence;
            if let Some((next_chunks, next_pricing)) = chosen {
                chunks = next_chunks;
                pricing = next_pricing;
            }
        }
        if !chunks.is_empty() {
            held.retain(|hold| !chunks.iter().any(|chunk| chunk.prompt == hold.prompt));
        }
        let shrunk = !shape.is_empty() && chunks != uncapped;
        let taken = |index: usize, chunks: &[PlannedChunk]| {
            chunks.iter().any(|chunk| chunk.prompt == index)
        };
        let left_out: Vec<Held> = order
            .iter()
            .filter(|&&index| {
                !taken(index, &chunks) && !held.iter().any(|hold| hold.prompt == index)
            })
            .map(|&index| {
                let reason = if !group.contains(&index) {
                    HoldReason::LaterGroup
                } else if !shape.is_empty() {
                    HoldReason::StallCap
                } else {
                    HoldReason::StepFull
                };
                Held {
                    prompt: index,
                    reason,
                }
            })
            .collect();
        held.extend(left_out);
        if chunks.is_empty() {
            return Ok((self.decode_only(held, shrunk)?, cadence));
        }
        let tokens: usize = chunks.iter().map(|chunk| chunk.tokens.get()).sum();
        let price = self.price(shape, tokens, chunks.len());
        let decode =
            if shape.is_empty() || (pricing == StallPricing::Mixed && self.mixing_pays(&price)) {
                DecodeRows::All
            } else {
                DecodeRows::None
            };
        let (predicted, predicted_stall) = match (shape.is_empty(), decode) {
            (true, _) => (price.prompt_step, Duration::ZERO),
            (false, DecodeRows::All) => {
                (price.mixed, price.mixed.saturating_sub(price.decode_step))
            }
            (false, DecodeRows::None) => (price.prompt_step, price.prompt_step),
        };
        let plan = StepPlan::new(self.view, decode, chunks, held)?;
        Ok((
            StepDecision {
                class: StepClass::of(self.view, &plan),
                plan,
                predicted,
                predicted_stall,
                shrunk,
            },
            cadence,
        ))
    }

    /// Whether a generating request has already waited out a step, so it
    /// must not be left out of this one.
    fn waited_a_step(&self) -> bool {
        let shape = self.generation_shape();
        if shape.is_empty() {
            return false;
        }
        let decode = self.cost.predict(&shape.into_step_shape(self.deepest));
        self.view
            .generating()
            .iter()
            .any(|request| request.since_last_token > decode)
    }

    /// While the oldest offered prompt is held, no younger prompt finishes
    /// ahead of it: their finishing chunks wait, and if none is left the
    /// oldest takes what the cap allows.
    fn barrier(
        &self,
        order: &[usize],
        chunks: Vec<PlannedChunk>,
        room: (usize, usize),
        pricing: StallPricing,
        held: &mut Vec<Held>,
    ) -> Vec<PlannedChunk> {
        let Some(&oldest) = order.iter().min_by_key(|&&index| self.prompt(index).order) else {
            return chunks;
        };
        if chunks.iter().any(|chunk| chunk.prompt == oldest) {
            return chunks;
        }
        let (kept, finishing): (Vec<PlannedChunk>, Vec<PlannedChunk>) =
            chunks.into_iter().partition(|chunk| {
                self.overdue.contains(&chunk.prompt)
                    || !self.prompt(chunk.prompt).finishes_with(chunk.tokens.get())
            });
        held.extend(finishing.iter().map(|chunk| Held {
            prompt: chunk.prompt,
            reason: HoldReason::Barrier,
        }));
        if !kept.is_empty() || finishing.is_empty() {
            return kept;
        }
        self.capped_take_in(&[oldest], room, pricing, Some(oldest))
    }

    fn decode_only(&self, held: Vec<Held>, shrunk: bool) -> Result<StepDecision, PlanError> {
        let shape = self.generation_shape();
        let plan = StepPlan::new(self.view, DecodeRows::All, Vec::new(), held)?;
        Ok(StepDecision {
            class: StepClass::DecodeOnly,
            plan,
            predicted: self.cost.predict(&shape.into_step_shape(self.deepest)),
            predicted_stall: Duration::ZERO,
            shrunk,
        })
    }
}

#[cfg(test)]
mod probe {
    use super::*;

    /// The planner's internals, for the brute-force comparison.
    pub(in crate::step_plan) struct Probe<'v> {
        planner: Planner<'v, 'v>,
    }

    impl<'v> Probe<'v> {
        pub(in crate::step_plan) fn new(
            params: PartitionParams,
            view: &'v StepView<'v>,
            cost: &'v dyn StepCostModel,
            cadence_steps: u64,
        ) -> Self {
            Self {
                planner: Planner::new(params, view, cost, Vec::new(), 0, cadence_steps),
            }
        }

        pub(in crate::step_plan) fn mixing_pays(
            &self,
            rows: usize,
            tokens: usize,
            prompts: usize,
        ) -> bool {
            self.planner.mixing_pays(&self.planner.price(
                GenerationShape::serial_only(rows),
                tokens,
                prompts,
            ))
        }

        pub(in crate::step_plan) fn candidates(&self) -> (Vec<usize>, usize) {
            self.planner.candidates()
        }

        pub(in crate::step_plan) fn first_group(
            &self,
            order: &[usize],
            aged: usize,
        ) -> (usize, f64) {
            self.planner.first_group(order, aged)
        }

        /// A group that starts after `start` prompts have finished.
        pub(in crate::step_plan) fn group_cost(
            &self,
            group: &[usize],
            start: usize,
            waiting: usize,
        ) -> f64 {
            self.planner.group_cost(
                group,
                self.planner.generation_shape().with_extra_serial(start),
                waiting,
            )
        }
    }
}

#[cfg(test)]
mod tests;
