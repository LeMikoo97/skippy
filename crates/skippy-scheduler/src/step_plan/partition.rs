//! Setup-aware partition (sched-design "Policies for the simulator", SSP-S
//! and SSP-CF): each step, split the waiting prompts into groups that run
//! one after another, pricing each group's own steps with the generating
//! set growing as its prompts finish, and run the first group's first step
//! under a cap on what it adds to any generating request's gap.

use super::StepPolicy;
use super::cost::{MixOrSplit, StepCostModel, StepShape};
use super::plan::{
    DecodeRows, Held, HoldReason, PlanError, PlannedChunk, StepClass, StepDecision, StepPlan,
};
use super::view::{StepView, WaitingPrompt};
use std::num::{NonZeroU32, NonZeroUsize};
use std::time::Duration;

/// The most one step may add to a generating request's gap.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct StallCap(Duration);

impl StallCap {
    pub const DEFAULT: Self = Self(Duration::from_millis(250));

    pub const fn from_millis(millis: NonZeroU32) -> Self {
        Self(Duration::from_millis(millis.get() as u64))
    }

    pub const fn get(self) -> Duration {
        self.0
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
/// The most waiting prompts the partition considers in one step, from the
/// front of the key order; the rest wait for a later group. The search grows
/// with the cube of this, and runs before every step.
pub const PLANNED_PROMPTS: usize = 16;

pub struct SetupAwarePartition {
    params: PartitionParams,
    holds: Holds,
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
        }
    }

    pub const fn params(&self) -> PartitionParams {
        self.params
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
            Some(max_hold) if self.params.finish == FinishOrder::CoFinish => view
                .waiting()
                .iter()
                .enumerate()
                .filter(|(_, prompt)| {
                    self.holds
                        .age(prompt)
                        .is_some_and(|age| age >= max_hold.get())
                })
                .map(|(index, _)| index)
                .collect(),
            _ => Vec::new(),
        };
        let decision = Planner::new(self.params, view, cost, overdue).decide()?;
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
}

/// How a step with generating requests prices what it adds to their gap.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum StallPricing {
    /// Mixed or separate, whichever is cheaper.
    Cheaper,
    /// Mixed: the generating requests already waited a step.
    Mixed,
}

impl<'v, 'c> Planner<'v, 'c> {
    fn new(
        params: PartitionParams,
        view: &'v StepView<'v>,
        cost: &'c dyn StepCostModel,
        overdue: Vec<usize>,
    ) -> Self {
        let output_reference = match params.output_bound {
            OutputBoundHint::None => OUTPUT_REFERENCE,
            OutputBoundHint::MaxTokens => {
                let bounds: Vec<f64> = view
                    .waiting()
                    .iter()
                    .filter_map(|prompt| prompt.output_bound)
                    .map(|bound| f64::from(bound.get()))
                    .collect();
                if bounds.is_empty() {
                    OUTPUT_REFERENCE
                } else {
                    (bounds.iter().sum::<f64>() / bounds.len() as f64).max(2.0)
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
        }
    }

    fn millis(duration: Duration) -> f64 {
        duration.as_secs_f64() * 1_000.0
    }

    fn generating(&self) -> usize {
        self.view.generating().len()
    }

    fn prompt(&self, index: usize) -> &WaitingPrompt {
        &self.view.waiting()[index]
    }

    /// Waiting prompts with a chunk offered, shortest remaining first, the
    /// ones past the age bound ahead of the rest.
    fn candidates(&self) -> (Vec<usize>, usize) {
        let mut order: Vec<usize> = self
            .view
            .waiting()
            .iter()
            .enumerate()
            .filter(|(_, prompt)| prompt.offer.is_some())
            .map(|(index, _)| index)
            .collect();
        order.sort_by_key(|&index| {
            let prompt = self.prompt(index);
            (prompt.remaining.get(), prompt.order)
        });
        order.sort_by_key(|&index| self.prompt(index).waited <= self.params.age);
        let aged = order
            .iter()
            .take_while(|&&index| self.prompt(index).waited > self.params.age)
            .count();
        (order, aged)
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

    fn price(&self, rows: usize, tokens: usize, prompts: usize) -> MixOrSplit {
        MixOrSplit::price(self.cost, rows, tokens, prompts, self.deepest)
    }

    fn stall(&self, pricing: StallPricing, price: &MixOrSplit) -> Duration {
        match pricing {
            StallPricing::Cheaper => price.stall(),
            StallPricing::Mixed => price.mixed.saturating_sub(price.decode_step),
        }
    }

    fn decode_step(&self, rows: usize) -> f64 {
        if rows == 0 {
            return 0.0;
        }
        Self::millis(
            self.cost
                .predict(&StepShape::decode_only(rows, self.deepest)),
        )
    }

    /// Prompt tokens the step's rows and tokens leave for chunks.
    fn room(&self, decode_rows: usize) -> (usize, usize) {
        let limits = self.view.limits();
        let tokens = limits.step_tokens.get().saturating_sub(decode_rows);
        let tokens = limits
            .pool_room_tokens
            .map_or(tokens, |room| tokens.min(room.saturating_sub(decode_rows)));
        (tokens, limits.lanes.get().saturating_sub(decode_rows))
    }

    /// The chunks a step takes from `order`, in that order, within `cap`
    /// tokens and `rows` rows, each ending its offer or on the grid, none
    /// below the minimum chunk unless it ends its offer.
    fn take(&self, order: &[usize], cap: usize, rows: usize) -> Vec<PlannedChunk> {
        let limits = self.view.limits();
        let grid = limits.grid.get();
        let mut chunks = Vec::new();
        let mut used = 0usize;
        for &index in order {
            if chunks.len() >= rows {
                break;
            }
            let prompt = self.prompt(index);
            let Some(offer) = prompt.offer else { continue };
            let left = cap.saturating_sub(used);
            let tokens = if offer.tokens() <= left {
                offer.tokens()
            } else {
                let end = (prompt.done + left) / grid * grid;
                let tokens = end.saturating_sub(prompt.done);
                if tokens < limits.min_chunk.get().max(offer.floor()) {
                    continue;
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

    /// The largest step of `order`'s offers whose stall keeps under the cap,
    /// scanning down the grid from the room the step has.
    fn capped_take(&self, order: &[usize], pricing: StallPricing) -> Vec<PlannedChunk> {
        let g = self.generating();
        let (tokens, rows) = self.room(g);
        let grid = self.view.limits().grid.get();
        let full = self.take(order, tokens, rows);
        let fits = |chunks: &[PlannedChunk]| {
            let tokens = chunks.iter().map(|chunk| chunk.tokens.get()).sum();
            let price = self.price(g, tokens, chunks.len());
            self.stall(pricing, &price) <= self.params.stall_cap.get()
        };
        if g == 0 || fits(&full) {
            return full;
        }
        let top = full.iter().map(|chunk| chunk.tokens.get()).sum::<usize>();
        let mut cap = top / grid * grid;
        while cap > 0 {
            let chunks = self.take(order, cap, rows);
            if !chunks.is_empty() && fits(&chunks) {
                return chunks;
            }
            cap -= grid;
        }
        // Whole offers smaller than the grid: the tail of a prompt.
        let tails: Vec<PlannedChunk> = self
            .take(order, grid.saturating_sub(1), rows)
            .into_iter()
            .collect();
        if !tails.is_empty() && fits(&tails) {
            tails
        } else {
            Vec::new()
        }
    }

    /// Smallest legal chunk of the oldest prompt in `order` that fits within
    /// `room` tokens and `rows` rows. Used only when `capped_take` returned
    /// empty while prompts have aged past `PartitionParams::AGE`, so a slow
    /// host or large model cannot starve prefill indefinitely under `StallCap`.
    fn minimum_progress(&self, order: &[usize], room: usize, rows: usize) -> Vec<PlannedChunk> {
        if rows == 0 || room == 0 {
            return Vec::new();
        }
        let limits = self.view.limits();
        let grid = limits.grid.get();
        let mut oldest_first = order.to_vec();
        oldest_first.sort_by_key(|&index| self.prompt(index).order);
        for index in oldest_first {
            let prompt = self.prompt(index);
            let Some(offer) = prompt.offer else { continue };
            let min_tokens = limits.min_chunk.get().max(offer.floor());
            let tokens = if offer.tokens() <= min_tokens {
                offer.tokens()
            } else {
                let end = (prompt.done + min_tokens).div_ceil(grid) * grid;
                end.saturating_sub(prompt.done).min(offer.tokens())
            };
            if tokens <= room
                && let Some(tokens) = NonZeroUsize::new(tokens)
            {
                return vec![PlannedChunk {
                    prompt: index,
                    tokens,
                }];
            }
        }
        Vec::new()
    }

    /// Prompt tokens a priced step takes with `g` generating, under the
    /// cap: the largest grid multiple, by bisection, for prompts with
    /// `left` tokens each in fill order.
    fn priced_cap(&self, g: usize, left: &[usize]) -> usize {
        let (room, rows) = self.room(g);
        if g == 0 {
            return room;
        }
        let grid = self.view.limits().grid.get();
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
            self.price(g, used, prompts).stall()
        };
        let (mut low, mut high) = (0usize, room / grid);
        while low < high {
            let mid = (low + high).div_ceil(2);
            if stall(mid * grid) <= self.params.stall_cap.get() {
                low = mid;
            } else {
                high = mid - 1;
            }
        }
        (low * grid).max(grid).min(room)
    }

    /// The cost of running `group` to the end of its prefill with `g`
    /// requests generating and `waiting` prompts not yet generating, in
    /// first-token and gap terms.
    fn group_cost(&self, group: &[usize], g: usize, waiting: usize) -> f64 {
        let order = self.fill_order(group);
        let mut left: Vec<usize> = order
            .iter()
            .map(|&index| self.prompt(index).remaining.get())
            .collect();
        let mut leaving: Vec<u32> = match self.params.output_bound {
            OutputBoundHint::MaxTokens => self
                .view
                .generating()
                .iter()
                .filter_map(|request| request.remaining())
                .collect(),
            OutputBoundHint::None => Vec::new(),
        };
        leaving.sort_unstable();
        let (_, rows) = self.room(0);
        let gap_weight = GAP_WEIGHT * self.params.exchange.get() / (self.output_reference - 1.0);
        let mut generating = g;
        let mut waiting = waiting;
        let mut cost = 0.0;
        let mut step = 0u32;
        while left.iter().any(|&tokens| tokens > 0) && (step as usize) < PRICED_STEPS {
            step += 1;
            let cap = self.priced_cap(generating, &left);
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
            let price = self.price(generating, used, prompts);
            let mixed = generating > 0 && price.mixing_pays();
            let wall = Self::millis(if mixed {
                price.mixed
            } else {
                price.prompt_step
            });
            let decode = self.decode_step(generating);
            cost += TTFT_WEIGHT * waiting as f64 * wall;
            if generating > 0 {
                let stall = if mixed { wall - decode } else { wall };
                cost += gap_weight * generating as f64 * stall;
                if !mixed {
                    cost += TTFT_WEIGHT * waiting as f64 * decode;
                }
            }
            waiting = waiting.saturating_sub(finished);
            let gone = leaving
                .iter()
                .take_while(|&&remaining| remaining <= step)
                .count();
            leaving.drain(..gone);
            generating = (generating + finished).saturating_sub(gone);
        }
        cost
    }

    /// The first group of the cheapest split of `order` into consecutive
    /// groups; the aged prompts are all in it.
    fn first_group(&self, order: &[usize], aged: usize) -> (usize, f64) {
        let count = order.len();
        let g = self.generating();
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
                    let cost = self.group_cost(&order[start..=end], g + start, count - start)
                        + best[end + 1];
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

    fn decide(&self) -> Result<StepDecision, PlanError> {
        let g = self.generating();
        let (order, aged) = self.candidates();
        if order.is_empty() {
            return self.decode_only(Vec::new(), false);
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
        let pricing = if waited_a_step {
            StallPricing::Mixed
        } else {
            StallPricing::Cheaper
        };
        let (room, rows) = self.room(g);
        let uncapped = self.take(&group, room, rows);
        let mut chunks = self.capped_take(&group, pricing);
        let mut held: Vec<Held> = Vec::new();
        if self.params.finish == FinishOrder::CoFinish {
            chunks = self.barrier(&order, chunks, pricing, &mut held);
        }
        if chunks.is_empty() && aged > 0 {
            chunks = self.minimum_progress(&order[..aged], room, rows);
            if !chunks.is_empty() {
                held.retain(|hold| !chunks.iter().any(|chunk| chunk.prompt == hold.prompt));
            }
        }
        let shrunk = g > 0 && chunks != uncapped;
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
                } else if g > 0 {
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
            return self.decode_only(held, shrunk);
        }
        let tokens: usize = chunks.iter().map(|chunk| chunk.tokens.get()).sum();
        let price = self.price(g, tokens, chunks.len());
        let decode = if g == 0 || waited_a_step || price.mixing_pays() {
            DecodeRows::All
        } else {
            DecodeRows::None
        };
        let (predicted, predicted_stall) = match (g, decode) {
            (0, _) => (price.prompt_step, Duration::ZERO),
            (_, DecodeRows::All) => (price.mixed, price.mixed.saturating_sub(price.decode_step)),
            (_, DecodeRows::None) => (price.prompt_step, price.prompt_step),
        };
        let plan = StepPlan::new(self.view, decode, chunks, held)?;
        Ok(StepDecision {
            class: StepClass::of(self.view, &plan),
            plan,
            predicted,
            predicted_stall,
            shrunk,
        })
    }

    /// Whether a generating request has already waited out a step, so it
    /// must not be left out of this one.
    fn waited_a_step(&self) -> bool {
        let g = self.generating();
        if g == 0 {
            return false;
        }
        let decode = self.cost.predict(&StepShape::decode_only(g, self.deepest));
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
        self.capped_take(&[oldest], pricing)
    }

    fn decode_only(&self, held: Vec<Held>, shrunk: bool) -> Result<StepDecision, PlanError> {
        let g = self.generating();
        let plan = StepPlan::new(self.view, DecodeRows::All, Vec::new(), held)?;
        Ok(StepDecision {
            class: StepClass::DecodeOnly,
            plan,
            predicted: self.cost.predict(&StepShape::decode_only(g, self.deepest)),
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
        ) -> Self {
            Self {
                planner: Planner::new(params, view, cost, Vec::new()),
            }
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
            self.planner
                .group_cost(group, self.planner.generating() + start, waiting)
        }
    }
}

#[cfg(test)]
mod tests;
