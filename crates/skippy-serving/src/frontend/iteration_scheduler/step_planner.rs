//! Bridges the direct iteration queue to `skippy_scheduler::step_plan`
//! (`SetupAwarePartition` + `OnlineStepCost`).

use super::DirectIteration;
use super::batch_policy::BatchLimits;
use super::iteration_work::IterationWork;
use crate::runtime_state::RuntimeState;
use skippy_protocol::{BatchMixing, BatchPolicyKind, PrefillPrompts};
use skippy_scheduler::step_plan::{
    CacheCaptureOffer, CacheCapturePolicy, CacheCaptureShape, CaptureMode, ChunkGrid, ChunkOffer,
    DecodeRows, EngineFacts, GeneratingRequest, GenerationMode, HoldReason, MinChunk,
    OnlineStepCost, OutputBoundHint, PartitionParams, PrefixKey, PrefixReuse, SetupAwarePartition,
    StallCap, StepClass, StepCostModel, StepCostTerms, StepLimits, StepMixing, StepPolicy,
    StepShape, StepTokens, StepView, Ubatch, WaitingPrompt,
};
use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::num::{NonZeroU32, NonZeroUsize};
use std::sync::{Arc, RwLock};
use std::time::{Duration, Instant};

const LAST_TOKEN_PRUNE_THRESHOLD: usize = 256;
const LAST_TOKEN_STALE_AGE: Duration = Duration::from_secs(60);

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) struct StepHeldCounts {
    pub(super) stall_cap: usize,
    pub(super) later_group: usize,
    pub(super) barrier: usize,
    pub(super) step_full: usize,
    pub(super) not_chosen: usize,
}

impl StepHeldCounts {
    pub(super) const fn total(self) -> usize {
        self.stall_cap + self.later_group + self.barrier + self.step_full + self.not_chosen
    }
}

pub(super) struct StepPlannerDebugTelemetry {
    pub(super) policy: Vec<(&'static str, f64)>,
    pub(super) cost_terms: [(&'static str, f64); StepCostTerms::COUNT],
    pub(super) observed_steps: u64,
}

#[derive(Clone, Copy, Debug)]
pub(super) struct StepPlanSummary {
    pub(super) policy: &'static str,
    pub(super) class: StepClass,
    pub(super) predicted_ms: f64,
    pub(super) predicted_stall_ms: f64,
    pub(super) shrunk: bool,
    pub(super) held: StepHeldCounts,
}

/// The queue as the step policy sees it: its rows, where each sits in the
/// queue, and what one step may hold.
struct QueuedView {
    generating: Vec<GeneratingRequest>,
    waiting: Vec<WaitingPrompt>,
    decode_indices: Vec<usize>,
    prompt_indices: Vec<usize>,
    limits: StepLimits,
    mixing: StepMixing,
}

impl QueuedView {
    fn view<'a>(&'a self, captures: &'a [CacheCaptureOffer]) -> Option<StepView<'a>> {
        StepView::new_with_captures(&self.generating, &self.waiting, captures, self.limits)
            .ok()
            .map(|view| view.with_mixing(self.mixing))
    }
}

enum StepPolicyKind {
    Full(SetupAwarePartition),
    CaptureOnly(CacheCapturePolicy),
}

impl StepPolicyKind {
    fn last_step_stalled_decode(&self) -> bool {
        match self {
            Self::Full(policy) => policy.last_step_stalled_decode(),
            Self::CaptureOnly(gate) => gate.last_step_stalled_decode(),
        }
    }

    fn note_unshaped_capture_step(&mut self) {
        match self {
            Self::Full(policy) => policy.note_unshaped_capture_step(),
            Self::CaptureOnly(gate) => gate.note_unshaped_capture_step(),
        }
    }
}

pub(super) struct StepPlannerState {
    policy: StepPolicyKind,
    cost: OnlineStepCost,
    /// A copy of `cost` for a reader off this thread, rewritten after every
    /// observation. The stage's KV integration reads it to price a restore
    /// against the prefill it saves.
    published: Option<Arc<RwLock<OnlineStepCost>>>,
    capture_offers: Vec<CacheCaptureOffer>,
    last_token_at: BTreeMap<String, Instant>,
    /// Active shared-prefix checkpoint leaders across steps: `key -> (session_id, boundary, updated_at)`.
    in_flight_prefixes: BTreeMap<PrefixKey, (String, usize, Instant)>,
}

impl StepPlannerState {
    pub(super) fn for_scheduler(
        kind: BatchPolicyKind,
        n_ubatch: Option<u32>,
        stall_cap_ms: Option<NonZeroU32>,
    ) -> Self {
        let stall_cap = stall_cap_ms.map_or(StallCap::DEFAULT, StallCap::from_millis);
        let policy = match kind {
            BatchPolicyKind::ShortestFirst => {
                let mut params = PartitionParams::shortest_first();
                params.stall_cap = stall_cap;
                params.output_bound = OutputBoundHint::MaxTokens;
                StepPolicyKind::Full(SetupAwarePartition::new(params))
            }
            BatchPolicyKind::CoFinish => {
                let mut params = PartitionParams::co_finish();
                params.stall_cap = stall_cap;
                params.output_bound = OutputBoundHint::MaxTokens;
                StepPolicyKind::Full(SetupAwarePartition::new(params))
            }
            BatchPolicyKind::ArrivalOrder | BatchPolicyKind::PromptOrder => {
                StepPolicyKind::CaptureOnly(CacheCapturePolicy::new(stall_cap))
            }
        };
        let ubatch = n_ubatch
            .and_then(|value| usize::try_from(value).ok())
            .and_then(NonZeroUsize::new)
            .map(Ubatch::new)
            .unwrap_or(Ubatch::DEFAULT);
        Self {
            policy,
            cost: OnlineStepCost::seeded(StepCostTerms::GB10_QWEN35_4B, ubatch),
            published: None,
            capture_offers: Vec::new(),
            last_token_at: BTreeMap::new(),
            in_flight_prefixes: BTreeMap::new(),
        }
    }

    #[cfg(test)]
    pub(super) fn for_policy(
        kind: BatchPolicyKind,
        n_ubatch: Option<u32>,
        stall_cap_ms: Option<NonZeroU32>,
    ) -> Option<Self> {
        let planner = Self::for_scheduler(kind, n_ubatch, stall_cap_ms);
        planner.plans_batches().then_some(planner)
    }

    pub(super) fn plans_batches(&self) -> bool {
        matches!(self.policy, StepPolicyKind::Full(_))
    }

    /// Start publishing the cost model to a cell its readers may share,
    /// now and after every observation from now on. They see the terms the
    /// policy plans with.
    pub(super) fn publish_cost(&mut self) -> Arc<RwLock<OnlineStepCost>> {
        let cell = Arc::new(RwLock::new(self.cost.clone()));
        self.published = Some(Arc::clone(&cell));
        cell
    }

    fn publish(&self) {
        if let Some(cell) = &self.published
            && Arc::strong_count(cell) > 1
        {
            *cell
                .write()
                .unwrap_or_else(std::sync::PoisonError::into_inner) = self.cost.clone();
        }
    }

    /// The queued iterations as the step policy sees them, with where each of
    /// its rows sits in `queue`.
    fn queued_view(
        &mut self,
        queue: &VecDeque<DirectIteration>,
        limits: BatchLimits,
    ) -> Option<QueuedView> {
        let now = Instant::now();
        if self.plans_batches() {
            self.in_flight_prefixes.retain(|_, (_, _, updated)| {
                now.saturating_duration_since(*updated) <= PartitionParams::AGE
            });
        }
        let max_lanes = limits.lanes.max(1);
        let max_tokens = limits.token_budget.max(1);

        // At most one queued iteration per session is eligible (in FIFO order),
        // preventing a session's later request from overtaking an earlier one.
        let mut claimed = BTreeSet::new();
        let mut decode_indices = Vec::new();
        let mut generating = Vec::new();
        let mut prompt_indices = Vec::new();
        let mut prompt_prefixes: Vec<(Option<PrefixKey>, usize)> = Vec::new();
        let mut waiting = Vec::new();
        let mut seen_orders = BTreeSet::new();

        for (index, request) in queue.iter().enumerate() {
            if !claimed.insert(request.session_id.as_str()) {
                continue;
            }
            match request.work {
                IterationWork::Generation => {
                    if generating.len() >= max_lanes {
                        continue;
                    }
                    let since_last_token = self.last_token_at.get(&request.session_id).map_or_else(
                        || now.saturating_duration_since(request.enqueued_at),
                        |&last| now.saturating_duration_since(last),
                    );
                    let context_tokens = if request.step_meta.context_tokens > 0 {
                        request.step_meta.context_tokens
                    } else {
                        request.token_ids.len()
                    };
                    decode_indices.push(index);
                    generating.push(GeneratingRequest {
                        produced: request.step_meta.produced_tokens,
                        since_last_token,
                        output_bound: request.step_meta.output_bound,
                        context_tokens,
                        mode: GenerationMode::Serial,
                    });
                }
                IterationWork::Prompt(start) => {
                    let Some(offer_tokens) = NonZeroUsize::new(request.token_ids.len()) else {
                        continue;
                    };
                    let order = start.order();
                    if !seen_orders.insert(order) {
                        return None;
                    }
                    let remaining = request
                        .step_meta
                        .remaining_prompt_tokens
                        .unwrap_or(offer_tokens.get())
                        .max(offer_tokens.get());
                    let remaining = NonZeroUsize::new(remaining)?;
                    let splittable = request.step_meta.splittable
                        && request.positions.is_empty()
                        && request.input.is_none()
                        && request.selected_tokens.is_none();
                    let offer = if splittable {
                        ChunkOffer::whole_or_part(offer_tokens)
                    } else {
                        ChunkOffer::whole(offer_tokens)
                    };
                    let waited = request.step_meta.prompt_started_at.map_or_else(
                        || now.saturating_duration_since(request.enqueued_at),
                        |started| now.saturating_duration_since(started),
                    );
                    prompt_indices.push(index);
                    prompt_prefixes.push((
                        request.step_meta.prefix_key,
                        request.step_meta.restored_prefix_tokens,
                    ));
                    waiting.push(WaitingPrompt {
                        order,
                        remaining,
                        done: request.step_meta.done_tokens,
                        waited,
                        offer: Some(offer),
                        capture: CaptureMode::Split,
                        output_bound: request.step_meta.output_bound,
                        prefix: None,
                        next_checkpoint: request.step_meta.next_checkpoint,
                    });
                }
            }
        }

        self.annotate_prefix_reuse(queue, &mut waiting, &prompt_indices, &prompt_prefixes);

        let max_prompts = match limits.prefill_prompts {
            PrefillPrompts::All => None,
            PrefillPrompts::AtMost(limit) => {
                NonZeroUsize::new(usize::try_from(limit.get()).unwrap_or(usize::MAX))
            }
        };
        Some(QueuedView {
            generating,
            waiting,
            decode_indices,
            prompt_indices,
            limits: StepLimits {
                lanes: NonZeroUsize::new(max_lanes)?,
                step_tokens: StepTokens::new(NonZeroUsize::new(max_tokens)?),
                grid: ChunkGrid::DEFAULT,
                min_chunk: MinChunk::DEFAULT,
                pool_room_tokens: None,
                max_prompts,
                verify_batch: None,
            },
            mixing: match limits.mixing {
                BatchMixing::Mixed => StepMixing::Mixed,
                BatchMixing::Separate => StepMixing::Separate,
            },
        })
    }

    /// Drain the runtime's bounded restore samples into the cost model and
    /// publish the refreshed restore rate. Called on every idle pass, not
    /// only when a capture may run: under sustained prompt work no capture
    /// step would publish, and the restore gate would keep admitting
    /// restores at a rate the finished observations reject.
    pub(super) fn observe_restores(&mut self, runtime: &mut RuntimeState) {
        let mut observed = false;
        for sample in runtime.take_restore_samples() {
            self.cost.observe_restore(&sample.shape, sample.took);
            observed = true;
        }
        if observed {
            self.publish();
        }
    }

    /// Run the pending capture's next step when the policy admits it, and let
    /// the cost model learn from the restores finished since the last step
    /// and from the step itself. Returns the step outcome; `None` when nothing
    /// ran: queued prompt work comes before a non-shutdown capture, and the
    /// policy may hold the step to keep a generating request's gap under the
    /// stall cap. A `Deferred` step ran without copying or laying out its next
    /// step (an ancestor probe pending on its thread) and tells the idle loop
    /// to wait instead of spinning.
    fn timed_capture_step(
        &mut self,
        run: impl FnOnce() -> Option<crate::runtime_state::CaptureStepOutcome>,
    ) -> Option<crate::runtime_state::CaptureStepOutcome> {
        let started = Instant::now();
        let outcome = run();
        let took = started.elapsed();
        if let Some(copied) = outcome.map(crate::runtime_state::CaptureStepOutcome::copied)
            && copied > 0
        {
            self.cost
                .observe_capture(&CacheCaptureShape { bytes: copied }, took);
            self.publish();
        }
        outcome
    }

    #[cfg(test)]
    pub(super) fn run_capture_step(
        &mut self,
        runtime: &mut RuntimeState,
        queue: &VecDeque<DirectIteration>,
        limits: BatchLimits,
    ) -> Option<crate::runtime_state::CaptureStepOutcome> {
        self.run_capture_step_with_engine(runtime, queue, limits, EngineFacts::default())
    }

    /// Run the pending capture's next step when the policy admits it, carrying
    /// live engine facts (including active off-primary speculative cycling).
    pub(super) fn run_capture_step_with_engine(
        &mut self,
        runtime: &mut RuntimeState,
        queue: &VecDeque<DirectIteration>,
        limits: BatchLimits,
        engine: EngineFacts,
    ) -> Option<crate::runtime_state::CaptureStepOutcome> {
        self.observe_restores(runtime);
        if runtime.has_unshaped_shutdown_capture() {
            return self.timed_capture_step(|| runtime.run_unshaped_prefix_capture_step());
        }
        runtime.prefix_capture_offers_into(&mut self.capture_offers);
        if !self.capture_offers.is_empty()
            && let Some(queued) = self.queued_view(queue, limits)
            && let Some(view) = queued
                .view(&self.capture_offers)
                .map(|view| view.with_engine(engine))
        {
            let decision = match &mut self.policy {
                StepPolicyKind::Full(policy) => policy.plan_capture(&view, &self.cost),
                StepPolicyKind::CaptureOnly(gate) => gate.plan(&view, &self.cost),
            };
            if let Ok(Some(decision)) = decision
                && decision.class == StepClass::CacheCapture
                && let Some(selected_idx) = decision.plan.captures().first().map(|c| c.capture)
                && let Some(order) = self.capture_offers.get(selected_idx).map(|o| o.order)
            {
                return self
                    .timed_capture_step(|| runtime.run_prefix_capture_step_for_order(order));
            }
        }
        let has_waiting_prompt = queue
            .iter()
            .any(|request| matches!(request.work, IterationWork::Prompt(_)));
        let has_generating = engine.off_primary_cycling
            || queue
                .iter()
                .any(|request| matches!(request.work, IterationWork::Generation));
        if has_waiting_prompt || (has_generating && self.policy.last_step_stalled_decode()) {
            return None;
        }
        let outcome = self.timed_capture_step(|| runtime.run_unshaped_prefix_capture_step())?;
        if has_generating {
            self.policy.note_unshaped_capture_step();
        }
        Some(outcome)
    }

    /// Choose and remove the next direct batch from `queue` using the active
    /// `StepPolicy`. Returns `None` if no valid `StepView` or plan can be
    /// formed, allowing the caller to fall back to `take_batch`.
    pub(super) fn plan_batch(
        &mut self,
        queue: &mut VecDeque<DirectIteration>,
        limits: BatchLimits,
    ) -> Option<(Vec<DirectIteration>, StepPlanSummary)> {
        if !self.plans_batches() || queue.is_empty() {
            return None;
        }
        let queued = self.queued_view(queue, limits)?;
        let view = queued.view(&[])?;
        let StepPolicyKind::Full(ref mut policy) = self.policy else {
            return None;
        };
        let decision = policy.plan(&view, &self.cost).ok()?;
        let policy_name = policy.name();

        // Map chosen queue indices -> optional truncated token count for prompts.
        let mut chosen: BTreeMap<usize, Option<usize>> = BTreeMap::new();
        if decision.plan.decode() == DecodeRows::All {
            for &index in &queued.decode_indices {
                chosen.insert(index, None);
            }
        }
        for chunk in decision.plan.chunks() {
            let queue_index = *queued.prompt_indices.get(chunk.prompt)?;
            chosen.insert(queue_index, Some(chunk.tokens.get()));
        }
        if chosen.is_empty() {
            return None;
        }

        let batch = self.remove_chosen_batch(queue, &chosen, Instant::now());

        let mut held = StepHeldCounts::default();
        for item in decision.plan.held() {
            match item.reason {
                HoldReason::StallCap => held.stall_cap += 1,
                HoldReason::LaterGroup => held.later_group += 1,
                HoldReason::Barrier => held.barrier += 1,
                HoldReason::StepFull => held.step_full += 1,
                HoldReason::NotChosen => held.not_chosen += 1,
            }
        }

        let summary = StepPlanSummary {
            policy: policy_name,
            class: decision.class,
            predicted_ms: decision.predicted.as_secs_f64() * 1_000.0,
            predicted_stall_ms: decision.predicted_stall.as_secs_f64() * 1_000.0,
            shrunk: decision.shrunk,
            held,
        };
        Some((batch, summary))
    }

    fn annotate_prefix_reuse(
        &self,
        queue: &VecDeque<DirectIteration>,
        waiting: &mut [WaitingPrompt],
        prompt_indices: &[usize],
        prompt_prefixes: &[(Option<PrefixKey>, usize)],
    ) {
        for index in 0..waiting.len() {
            let (prefix_key, restorable_now) = prompt_prefixes[index];
            if prefix_key.is_none() && restorable_now == 0 {
                continue;
            }
            let key = prefix_key.unwrap_or(PrefixKey(0));
            let current_done = waiting[index].done;
            let current_order = waiting[index].order;
            let current_session = queue[prompt_indices[index]].session_id.as_str();
            let awaitable = prefix_key.and_then(|key| {
                waiting[index].next_checkpoint.and_then(|_| {
                    let queued_leader = waiting
                        .iter()
                        .enumerate()
                        .filter(|&(other_idx, other)| {
                            other_idx != index
                                && prompt_prefixes[other_idx].0 == Some(key)
                                && other.next_checkpoint.is_some()
                                && (other.done, std::cmp::Reverse(other.order))
                                    > (current_done, std::cmp::Reverse(current_order))
                        })
                        .filter_map(|(_, other)| {
                            let target = other.done + other.next_checkpoint?.get();
                            NonZeroUsize::new(target.saturating_sub(current_done))
                        })
                        .max();
                    let in_flight_leader = if self.plans_batches() {
                        self.in_flight_prefixes.get(&key).and_then(
                            |(leader_session, boundary, _)| {
                                (leader_session != current_session)
                                    .then(|| {
                                        NonZeroUsize::new(boundary.saturating_sub(current_done))
                                    })
                                    .flatten()
                            },
                        )
                    } else {
                        None
                    };
                    queued_leader.max(in_flight_leader)
                })
            });
            waiting[index].prefix = Some(PrefixReuse {
                key,
                restorable_now,
                awaitable,
            });
        }
    }

    fn remove_chosen_batch(
        &mut self,
        queue: &mut VecDeque<DirectIteration>,
        chosen: &BTreeMap<usize, Option<usize>>,
        now: Instant,
    ) -> Vec<DirectIteration> {
        let mut batch = Vec::with_capacity(chosen.len());
        let mut remaining_queue = VecDeque::with_capacity(queue.len());
        for (index, mut request) in std::mem::take(queue).into_iter().enumerate() {
            if let Some(planned_tokens) = chosen.get(&index) {
                if let Some(tokens) = planned_tokens
                    && *tokens < request.token_ids.len()
                {
                    request.token_ids.truncate(*tokens);
                    // Only the final token of the full offer may sample.
                    request.sample_last = false;
                }
                self.update_prefix_leader(&request, now);
                batch.push(request);
            } else {
                remaining_queue.push_back(request);
            }
        }
        *queue = remaining_queue;
        batch.sort_unstable_by(|left, right| left.session_id.cmp(&right.session_id));
        batch
    }

    fn update_prefix_leader(&mut self, request: &DirectIteration, now: Instant) {
        if let Some(key) = request.step_meta.prefix_key
            && let Some(next_cp) = request.step_meta.next_checkpoint
        {
            if request.token_ids.len() >= next_cp.get() {
                if self
                    .in_flight_prefixes
                    .get(&key)
                    .is_some_and(|(session, _, _)| session == &request.session_id)
                {
                    self.in_flight_prefixes.remove(&key);
                }
            } else {
                let boundary = request.step_meta.done_tokens.saturating_add(next_cp.get());
                self.in_flight_prefixes
                    .insert(key, (request.session_id.clone(), boundary, now));
            }
        }
    }

    pub(super) fn debug_telemetry(&self) -> StepPlannerDebugTelemetry {
        let policy = match &self.policy {
            StepPolicyKind::Full(policy) => policy.telemetry(),
            StepPolicyKind::CaptureOnly(gate) => vec![
                (
                    "stall_cap_ms",
                    gate.stall_cap().get().as_secs_f64() * 1_000.0,
                ),
                (
                    "effective_stall_cap_ms",
                    gate.effective_stall_cap().as_secs_f64() * 1_000.0,
                ),
                (
                    "stall_cap_auto",
                    f64::from(u8::from(gate.stall_cap().is_auto())),
                ),
            ],
        };
        StepPlannerDebugTelemetry {
            policy,
            cost_terms: self.cost.terms().named(),
            observed_steps: self.cost.observed(),
        }
    }

    pub(super) fn observe_step<'a>(
        &mut self,
        requests: impl IntoIterator<Item = &'a DirectIteration>,
        max_context_tokens: u64,
        took: Duration,
        had_queued_decode: bool,
    ) {
        let mut decode_rows = 0usize;
        let mut prompt_tokens = 0usize;
        let mut prompts = 0usize;
        let now = Instant::now();
        for request in requests {
            match request.work {
                IterationWork::Generation => {
                    decode_rows += 1;
                }
                IterationWork::Prompt(_) => {
                    prompts += 1;
                    prompt_tokens += request.token_ids.len();
                }
            }
            if request.sample_last {
                if let Some(slot) = self.last_token_at.get_mut(&request.session_id) {
                    *slot = now;
                } else {
                    self.last_token_at.insert(request.session_id.clone(), now);
                }
            }
        }
        if self.last_token_at.len() > LAST_TOKEN_PRUNE_THRESHOLD {
            self.last_token_at
                .retain(|_, &mut last| now.saturating_duration_since(last) <= LAST_TOKEN_STALE_AGE);
        }
        let shape = StepShape {
            decode_rows,
            verify_requests: 0,
            verify_rows: 0,
            prompt_tokens,
            prompts,
            deepest_context: usize::try_from(max_context_tokens).unwrap_or(usize::MAX),
        };
        self.cost.observe(&shape, took);
        self.publish();
        match &mut self.policy {
            StepPolicyKind::Full(policy) => policy.observe(&shape, took),
            StepPolicyKind::CaptureOnly(gate) => {
                gate.note_compute_step(decode_rows == 0 && had_queued_decode);
            }
        }
    }

    #[cfg(test)]
    pub(super) fn observed_steps(&self) -> u64 {
        self.cost.observed()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::frontend::iteration_scheduler::iteration_work::{PromptStart, StepRequestMeta};
    use crate::runtime_state::{CaptureStep, PrefixCaptureShape};
    use skippy_protocol::{BatchMixing, PrefillPrompts};
    use skippy_scheduler::step_plan::{CacheCaptureUrgency, CacheIoCostTerms, CacheRestoreShape};
    use std::num::NonZeroU64;
    use std::sync::mpsc as std_mpsc;

    fn prompt_iter(
        session: &str,
        order: u64,
        offer_tokens: usize,
        remaining: usize,
        done: usize,
        splittable: bool,
        sample_last: bool,
    ) -> DirectIteration {
        let (tx, _rx) = std_mpsc::sync_channel(1);
        DirectIteration {
            session_id: session.to_string(),
            target_token_count: None,
            token_ids: vec![1; offer_tokens],
            positions: Vec::new(),
            sampling: None,
            input: None,
            sample_last,
            selected_tokens: None,
            work: IterationWork::Prompt(PromptStart::nth(order)),
            step_meta: StepRequestMeta {
                done_tokens: done,
                remaining_prompt_tokens: Some(remaining),
                prompt_started_at: Some(Instant::now()),
                splittable,
                next_checkpoint: None,
                prefix_key: None,
                restored_prefix_tokens: 0,
                produced_tokens: 0,
                context_tokens: done + offer_tokens,
                output_bound: None,
            },
            deadline: None,
            cancellation: None,
            before_execute: None,
            reservation: None,
            enqueued_at: Instant::now(),
            reply: tx.into(),
        }
    }

    fn decode_iter(session: &str, context_tokens: usize) -> DirectIteration {
        let (tx, _rx) = std_mpsc::sync_channel(1);
        DirectIteration {
            session_id: session.to_string(),
            target_token_count: None,
            token_ids: vec![7],
            positions: Vec::new(),
            sampling: None,
            input: None,
            sample_last: true,
            selected_tokens: None,
            work: IterationWork::Generation,
            step_meta: StepRequestMeta {
                produced_tokens: 4,
                context_tokens,
                ..StepRequestMeta::default()
            },
            deadline: None,
            cancellation: None,
            before_execute: None,
            reservation: None,
            enqueued_at: Instant::now(),
            reply: tx.into(),
        }
    }

    fn limits(lanes: usize, token_budget: usize) -> BatchLimits {
        BatchLimits {
            lanes,
            token_budget,
            prefill_prompts: PrefillPrompts::All,
            mixing: BatchMixing::Mixed,
        }
    }

    #[test]
    fn shortest_first_runs_short_prompt_ahead_of_long_miss() {
        let mut planner =
            StepPlannerState::for_policy(BatchPolicyKind::ShortestFirst, Some(512), None)
                .expect("shortest_first creates a step planner");
        let mut queue = VecDeque::from([
            prompt_iter("long-miss", 1, 2048, 4620, 0, true, false),
            prompt_iter("short-hit", 2, 524, 524, 4096, true, true),
        ]);

        let (batch, summary) = planner
            .plan_batch(&mut queue, limits(4, 2048))
            .expect("planner produces a batch");
        assert_eq!(summary.policy, "shortest_first");
        assert_eq!(batch.len(), 1);
        assert_eq!(batch[0].session_id, "short-hit");
        assert_eq!(batch[0].token_ids.len(), 524);
        assert!(batch[0].sample_last);
        assert_eq!(queue.len(), 1);
        assert_eq!(queue[0].session_id, "long-miss");
    }

    #[test]
    fn partial_prompt_chunk_truncates_tokens_and_clears_sample_last() {
        let mut planner =
            StepPlannerState::for_policy(BatchPolicyKind::ShortestFirst, Some(512), None)
                .expect("shortest_first creates a step planner");
        let mut queue = VecDeque::from([
            decode_iter("dec-1", 4096),
            decode_iter("dec-2", 4096),
            decode_iter("dec-3", 4096),
            prompt_iter("prefill-1", 10, 2048, 2048, 0, true, true),
        ]);

        let (batch, summary) = planner
            .plan_batch(&mut queue, limits(4, 2048))
            .expect("planner produces a step");
        assert_eq!(summary.class, StepClass::Mixed);
        let prefill = batch
            .iter()
            .find(|r| r.session_id == "prefill-1")
            .expect("mixed batch includes prefill chunk");
        assert!(prefill.token_ids.len() < 2048);
        assert_eq!(prefill.token_ids.len() % 64, 0);
        assert!(
            !prefill.sample_last,
            "truncated chunk must not sample before the final token"
        );
        planner.observe_step(&batch, 4096, Duration::from_millis(200), true);
        assert_eq!(planner.observed_steps(), 1);
    }

    #[test]
    fn non_splittable_offer_is_never_truncated() {
        let mut planner =
            StepPlannerState::for_policy(BatchPolicyKind::ShortestFirst, Some(512), None)
                .expect("shortest_first creates a step planner");
        let mut queue = VecDeque::from([
            decode_iter("dec-1", 512),
            prompt_iter("whole-only", 20, 512, 512, 0, false, true),
        ]);

        let (batch, _) = planner
            .plan_batch(&mut queue, limits(4, 2048))
            .expect("planner produces a step");
        if let Some(prompt) = batch.iter().find(|r| r.session_id == "whole-only") {
            assert_eq!(prompt.token_ids.len(), 512);
            assert!(prompt.sample_last);
        }
    }

    #[test]
    fn slow_host_observations_advance_aged_prompt_at_min_chunk() {
        let mut planner =
            StepPlannerState::for_policy(BatchPolicyKind::ShortestFirst, Some(512), None)
                .expect("shortest_first creates a step planner");
        // Seed online cost model with slow M1-Ultra-like (~1.9 ms/tok) prompt steps.
        let sample_prompt = prompt_iter("warmup", 1, 2048, 4620, 0, true, false);
        let sample_decode = decode_iter("dec-warmup", 4620);
        for _ in 0..20 {
            planner.observe_step([&sample_prompt], 4620, Duration::from_millis(3_900), false);
            planner.observe_step([&sample_decode], 4620, Duration::from_millis(70), true);
        }
        let mut aged_prompt = prompt_iter("prefill-1", 2, 2048, 4620, 0, true, false);
        aged_prompt.step_meta.prompt_started_at =
            Some(Instant::now() - PartitionParams::AGE - Duration::from_millis(50));
        let mut queue = VecDeque::from([decode_iter("dec-1", 4620), aged_prompt]);

        let (batch, summary) = planner
            .plan_batch(&mut queue, limits(16, 2048))
            .expect("planner produces a step");
        assert_ne!(
            summary.class,
            StepClass::DecodeOnly,
            "aged prompt on slow host must advance at MinChunk instead of starving"
        );
        let prefill = batch
            .iter()
            .find(|r| r.session_id == "prefill-1")
            .expect("batch includes a minimum-progress prefill chunk");
        assert_eq!(prefill.token_ids.len(), MinChunk::DEFAULT.get());
        assert!(!prefill.sample_last);
    }

    #[test]
    fn separate_mixing_uses_step_planner_without_mixing_decode_and_prefill() {
        let mut planner =
            StepPlannerState::for_policy(BatchPolicyKind::ShortestFirst, Some(512), None)
                .expect("shortest_first creates a step planner");
        let mut queue = VecDeque::from([
            decode_iter("dec-1", 4096),
            decode_iter("dec-2", 4096),
            prompt_iter("prefill-1", 10, 524, 524, 0, true, true),
        ]);
        let separate_limits = BatchLimits {
            mixing: BatchMixing::Separate,
            ..limits(4, 2048)
        };

        let (batch, summary) = planner
            .plan_batch(&mut queue, separate_limits)
            .expect("Separate mixing runs through step planner instead of returning None");
        assert_eq!(summary.class, StepClass::Separate);
        assert_eq!(batch.len(), 1);
        assert_eq!(batch[0].session_id, "prefill-1");
        assert_eq!(queue.len(), 2);
    }

    #[test]
    fn shared_prefix_burst_populates_awaitable_and_holds_duplicate_in_later_group() {
        let mut planner =
            StepPlannerState::for_policy(BatchPolicyKind::ShortestFirst, Some(512), None)
                .expect("shortest_first creates a step planner");
        let key = PrefixKey(0xfeed_face);
        let mut leader = prompt_iter("leader", 1, 2048, 4620, 0, true, false);
        leader.step_meta.prefix_key = Some(key);
        leader.step_meta.next_checkpoint = NonZeroUsize::new(4096);
        let mut follower = prompt_iter("follower", 2, 2048, 4620, 0, true, false);
        follower.step_meta.prefix_key = Some(key);
        follower.step_meta.next_checkpoint = NonZeroUsize::new(4096);

        let mut queue = VecDeque::from([leader, follower]);
        let (batch, summary) = planner
            .plan_batch(&mut queue, limits(16, 4096))
            .expect("planner produces a batch");
        assert_eq!(batch.len(), 1);
        assert_eq!(batch[0].session_id, "leader");
        assert_eq!(summary.held.later_group, 1);
        assert_eq!(summary.held.total(), 1);
        assert_eq!(queue.len(), 1);
        assert_eq!(queue[0].session_id, "follower");

        // Between leader chunks (leader temporarily absent from queue), follower stays held.
        queue.push_front(decode_iter("dec-1", 4096));
        let (step2_batch, step2_summary) = planner
            .plan_batch(&mut queue, limits(16, 4096))
            .expect("planner runs decode while holding follower for in-flight leader");
        assert_eq!(step2_summary.class, StepClass::DecodeOnly);
        assert_eq!(step2_batch.len(), 1);
        assert_eq!(step2_batch[0].session_id, "dec-1");
        assert_eq!(step2_summary.held.later_group, 1);
    }

    #[test]
    fn held_counts_and_debug_telemetry_report_stall_cap_and_policy_metrics() {
        let mut planner =
            StepPlannerState::for_policy(BatchPolicyKind::ShortestFirst, Some(512), None)
                .expect("shortest_first creates a step planner");
        let sample_prompt = prompt_iter("warmup", 1, 2048, 4620, 0, true, false);
        let sample_decode = decode_iter("dec-warmup", 4620);
        for _ in 0..20 {
            planner.observe_step([&sample_prompt], 4620, Duration::from_millis(3_900), false);
            planner.observe_step([&sample_decode], 4620, Duration::from_millis(70), true);
        }
        let mut queue = VecDeque::from([
            decode_iter("dec-1", 4620),
            prompt_iter("prefill-1", 2, 2048, 4620, 0, true, false),
        ]);
        let (_, summary) = planner
            .plan_batch(&mut queue, limits(16, 2048))
            .expect("planner produces DecodeOnly while stall-capped");
        assert_eq!(summary.class, StepClass::DecodeOnly);
        assert_eq!(summary.held.stall_cap, 1);
        assert_eq!(summary.held.total(), 1);

        let debug = planner.debug_telemetry();
        assert_eq!(debug.observed_steps, 40);
        assert!(debug.policy.iter().any(|&(k, _)| k == "cadence_steps"));
        assert!(
            debug
                .cost_terms
                .iter()
                .any(|&(k, _)| k == "per_prompt_token")
        );
    }

    #[test]
    fn stall_cap_and_prefill_prompt_cap_reach_the_step_planner() {
        for (stall_cap_ms, expected_ms, expected_auto) in [
            (None, 250.0, 1.0),
            (NonZeroU32::new(250), 250.0, 0.0),
            (NonZeroU32::new(120), 120.0, 0.0),
        ] {
            let planner = StepPlannerState::for_policy(
                BatchPolicyKind::ShortestFirst,
                Some(512),
                stall_cap_ms,
            )
            .expect("shortest_first creates a step planner");
            let policy = planner.debug_telemetry().policy;
            assert!(
                policy.contains(&("stall_cap_ms", expected_ms)),
                "{stall_cap_ms:?}: {policy:?}"
            );
            assert!(
                policy.contains(&("stall_cap_auto", expected_auto)),
                "{stall_cap_ms:?}: {policy:?}"
            );
            assert!(
                policy.contains(&("effective_stall_cap_ms", expected_ms)),
                "{stall_cap_ms:?}: {policy:?}"
            );
            assert!(
                policy.contains(&("output_bound_max_tokens", 1.0)),
                "{policy:?}"
            );
        }

        let mut planner = StepPlannerState::for_policy(
            BatchPolicyKind::ShortestFirst,
            Some(512),
            NonZeroU32::new(120),
        )
        .expect("shortest_first creates a step planner");
        let mut queue = VecDeque::from([
            prompt_iter("prefill-1", 1, 256, 256, 0, true, true),
            prompt_iter("prefill-2", 2, 256, 256, 0, true, true),
        ]);
        let one_at_a_time = BatchLimits {
            prefill_prompts: PrefillPrompts::ONE,
            ..limits(4, 2_048)
        };
        let (batch, _) = planner
            .plan_batch(&mut queue, one_at_a_time)
            .expect("planner produces a batch");
        assert_eq!(batch.len(), 1);
        assert_eq!(queue.len(), 1);
    }

    fn runtime_with_capture(copied: u64) -> RuntimeState {
        let mut runtime = RuntimeState::new_modelless_for_test(1);
        runtime.insert_detached_lane_for_test("active");
        runtime.offer_prefix_capture(
            "seed",
            skippy_scheduler::step_plan::CacheCaptureUrgency::TurnEnd,
            move |_, _| CaptureStep::Continue {
                copied,
                next: Some(PrefixCaptureShape {
                    tokens: NonZeroUsize::new(512).unwrap(),
                    bytes: NonZeroU64::new(1 << 20).unwrap(),
                    parent_tokens: Some(NonZeroUsize::new(256).unwrap()),
                }),
            },
        );
        runtime
    }

    #[test]
    fn a_capture_step_runs_when_the_policy_admits_it_and_teaches_the_cost_model() {
        let mut planner =
            StepPlannerState::for_policy(BatchPolicyKind::ShortestFirst, Some(512), None)
                .expect("shortest_first creates a step planner");
        let mut runtime = runtime_with_capture(1 << 20);
        runtime.note_restore(
            CacheRestoreShape {
                bytes: 4 << 20,
                chain_depth: 1,
            },
            Duration::from_millis(9),
        );
        let empty = VecDeque::new();

        // An idle queue admits the capture. Its first step lays it out; the
        // second is priced, and the restore and the copy are learned.
        assert!(
            planner
                .run_capture_step(&mut runtime, &empty, limits(4, 2048))
                .is_some()
        );
        assert!(
            planner
                .run_capture_step(&mut runtime, &empty, limits(4, 2048))
                .is_some()
        );
        let io = planner.cost.cache_io();
        assert_eq!(
            io.restore_per_mib_ms(),
            1.875,
            "9 ms less 1 fixed and 1 hop over 4 MiB"
        );
        // The fixture's closure reports the copy on its layout step as well as on the priced
        // step, so both are observed. Its wall time is overhead that a loaded host can stretch
        // past the default rate, so the observation count is what the wiring must guarantee.
        assert_eq!(
            planner.cost.capture_observed(),
            2,
            "each copying step's wall time is observed as a capture rate sample"
        );

        // Queued decode rows stay held after a capture until a real decode step runs.
        let mut queued = VecDeque::from([decode_iter("dec-1", 4096)]);
        assert!(
            planner
                .run_capture_step(&mut runtime, &queued, limits(4, 2048))
                .is_some()
        );
        assert!(
            planner
                .run_capture_step(&mut runtime, &queued, limits(4, 2048))
                .is_none()
        );
        assert!(
            planner
                .run_capture_step(&mut runtime, &queued, limits(4, 2048))
                .is_none(),
            "repeated held probes must not clear the decode-stall gate"
        );
        let (decode_batch, _) = planner
            .plan_batch(&mut queued, limits(4, 2048))
            .expect("decode step clears the hold");
        planner.observe_step(&decode_batch, 4096, Duration::from_millis(10), true);
        let queued = VecDeque::from([decode_iter("dec-2", 4096)]);
        assert!(
            planner
                .run_capture_step(&mut runtime, &queued, limits(4, 2048))
                .is_some()
        );
    }

    #[test]
    fn a_capture_whose_steps_are_not_laid_out_runs_unpriced() {
        let mut planner =
            StepPlannerState::for_policy(BatchPolicyKind::ShortestFirst, Some(512), None)
                .expect("shortest_first creates a step planner");
        let mut runtime = RuntimeState::new_modelless_for_test(1);
        runtime.insert_detached_lane_for_test("active");
        let mut steps = 0;
        runtime.offer_prefix_capture(
            "seed",
            skippy_scheduler::step_plan::CacheCaptureUrgency::TurnEnd,
            move |_, _| {
                steps += 1;
                if steps < 3 {
                    CaptureStep::Continue {
                        copied: 0,
                        next: None,
                    }
                } else {
                    CaptureStep::Break { copied: 0 }
                }
            },
        );
        let empty = VecDeque::new();
        for _ in 0..3 {
            assert!(
                planner
                    .run_capture_step(&mut runtime, &empty, limits(4, 2048))
                    .is_some()
            );
        }
        assert_eq!(planner.cost.cache_io(), CacheIoCostTerms::DEFAULT);
        assert!(
            planner
                .run_capture_step(&mut runtime, &empty, limits(4, 2048))
                .is_none()
        );
    }

    #[test]
    fn a_shutdown_capture_step_runs_ahead_of_a_waiting_prompt() {
        let mut planner =
            StepPlannerState::for_policy(BatchPolicyKind::ShortestFirst, Some(512), None)
                .expect("shortest_first creates a step planner");
        let mut runtime = RuntimeState::new_modelless_for_test(1);
        runtime.insert_detached_lane_for_test("active");
        runtime.offer_shutdown_prefix_capture(move |_, _| CaptureStep::Continue {
            copied: 1 << 20,
            next: Some(PrefixCaptureShape {
                tokens: NonZeroUsize::new(512).unwrap(),
                bytes: NonZeroU64::new(1 << 20).unwrap(),
                parent_tokens: Some(NonZeroUsize::new(256).unwrap()),
            }),
        });
        // A prompt is waiting and a session is active: either holds every
        // other capture. The first step lays the capture out and the next
        // one is priced; both run, and the prompt stays queued.
        let queued = VecDeque::from([prompt_iter("waiting", 1, 1024, 0, 0, false, true)]);
        assert!(
            planner
                .run_capture_step(&mut runtime, &queued, limits(4, 2048))
                .is_some()
        );
        assert!(
            planner
                .run_capture_step(&mut runtime, &queued, limits(4, 2048))
                .is_some()
        );
        assert_eq!(
            queued.len(),
            1,
            "the capture step takes nothing from the queue"
        );
    }

    #[test]
    fn a_turn_end_capture_step_waits_for_a_waiting_prompt() {
        let mut planner =
            StepPlannerState::for_policy(BatchPolicyKind::ShortestFirst, Some(512), None)
                .expect("shortest_first creates a step planner");
        let mut runtime = runtime_with_capture(1 << 20);
        let empty = VecDeque::new();

        // The first step lays the capture out while nothing waits.
        assert!(
            planner
                .run_capture_step(&mut runtime, &empty, limits(4, 2048))
                .is_some()
        );
        // A prompt with a chunk to prefill comes first: the turn-end capture
        // is held, however long the finished turn's prefix has been queued.
        let queued = VecDeque::from([prompt_iter("waiting", 1, 1024, 0, 0, false, true)]);
        assert!(
            planner
                .run_capture_step(&mut runtime, &queued, limits(4, 2048))
                .is_none()
        );
        assert_eq!(queued.len(), 1);
        // Once the prompt is scheduled the priced step runs.
        assert!(
            planner
                .run_capture_step(&mut runtime, &empty, limits(4, 2048))
                .is_some()
        );
    }

    #[test]
    fn a_zero_byte_break_on_a_priced_step_does_not_teach_the_cost_model_or_defer() {
        let mut planner =
            StepPlannerState::for_policy(BatchPolicyKind::ShortestFirst, Some(512), None)
                .expect("shortest_first creates a step planner");
        let mut runtime = RuntimeState::new_modelless_for_test(1);
        runtime.insert_detached_lane_for_test("active");
        let mut step = 0;
        runtime.offer_prefix_capture(
            "seed",
            skippy_scheduler::step_plan::CacheCaptureUrgency::TurnEnd,
            move |_, _| {
                step += 1;
                if step == 1 {
                    CaptureStep::Continue {
                        copied: 0,
                        next: Some(PrefixCaptureShape {
                            tokens: NonZeroUsize::new(512).unwrap(),
                            bytes: NonZeroU64::new(1 << 20).unwrap(),
                            parent_tokens: None,
                        }),
                    }
                } else {
                    CaptureStep::Break { copied: 0 }
                }
            },
        );
        let empty = VecDeque::new();
        assert_eq!(
            planner.run_capture_step(&mut runtime, &empty, limits(4, 2048)),
            Some(crate::runtime_state::CaptureStepOutcome::Progressed { copied: 0 })
        );
        assert_eq!(
            planner.run_capture_step(&mut runtime, &empty, limits(4, 2048)),
            Some(crate::runtime_state::CaptureStepOutcome::Finished { copied: 0 })
        );
        assert_eq!(
            planner.cost.cache_io(),
            CacheIoCostTerms::DEFAULT,
            "a zero-byte Break must not pollute capture cost observations"
        );
        assert_eq!(
            planner.run_capture_step(&mut runtime, &empty, limits(4, 2048)),
            None
        );
    }

    #[test]
    fn arrival_order_uses_capture_only_policy_and_enforces_stall_cap_and_prompt_hold() {
        let mut planner = StepPlannerState::for_scheduler(
            BatchPolicyKind::ArrivalOrder,
            Some(512),
            NonZeroU32::new(2),
        );
        assert!(!planner.plans_batches());
        assert!(
            planner
                .debug_telemetry()
                .policy
                .contains(&("stall_cap_ms", 2.0))
        );
        let published = planner.publish_cost();

        // The fixture advertises a 1 MiB offer without training the wall-clock rate.
        let mut runtime = runtime_with_capture(0);
        let empty = VecDeque::new();
        assert!(
            planner
                .run_capture_step(&mut runtime, &empty, limits(4, 2048))
                .is_some()
        );
        assert!(
            planner
                .run_capture_step(&mut runtime, &empty, limits(4, 2048))
                .is_some()
        );

        let mut queued = VecDeque::from([
            decode_iter("dec-1", 4096),
            prompt_iter("prefill-1", 1, 256, 256, 0, true, true),
        ]);
        assert!(planner.plan_batch(&mut queued, limits(4, 2048)).is_none());
        assert_eq!(queued.len(), 2);

        // A queued prompt holds shaped captures.
        assert!(
            planner
                .run_capture_step(&mut runtime, &queued, limits(4, 2048))
                .is_none()
        );

        // Decode-only alternates with a 1 MiB capture and keeps the gate closed on held retries.
        let decode_only = VecDeque::from([decode_iter("dec-1", 4096)]);
        assert!(
            planner
                .run_capture_step(&mut runtime, &decode_only, limits(4, 2048))
                .is_some()
        );
        assert!(
            planner
                .run_capture_step(&mut runtime, &decode_only, limits(4, 2048))
                .is_none()
        );
        assert!(
            planner
                .run_capture_step(&mut runtime, &decode_only, limits(4, 2048))
                .is_none(),
            "CaptureOnly must stay held until observe_step records a decode step"
        );
        planner.observe_step([&decode_only[0]], 4096, Duration::from_millis(12), true);
        assert_eq!(published.read().unwrap().observed(), 1);
        assert!(
            planner
                .run_capture_step(&mut runtime, &decode_only, limits(4, 2048))
                .is_some()
        );

        // A capture exceeding the 2 ms stall cap is held whenever decode is queued.
        let mut tight_planner = StepPlannerState::for_scheduler(
            BatchPolicyKind::ArrivalOrder,
            Some(512),
            NonZeroU32::new(2),
        );
        let mut tight_runtime = RuntimeState::new_modelless_for_test(1);
        tight_runtime.insert_detached_lane_for_test("active");
        tight_runtime.offer_prefix_capture("big", CacheCaptureUrgency::TurnEnd, |_, _| {
            CaptureStep::Continue {
                copied: 0,
                next: Some(PrefixCaptureShape {
                    tokens: NonZeroUsize::new(512).unwrap(),
                    bytes: NonZeroU64::new(64 << 20).unwrap(),
                    parent_tokens: None,
                }),
            }
        });
        assert!(
            tight_planner
                .run_capture_step(&mut tight_runtime, &empty, limits(4, 2048))
                .is_some()
        );
        assert!(
            tight_planner
                .run_capture_step(&mut tight_runtime, &decode_only, limits(4, 2048))
                .is_none(),
            "64 MiB capture must be held under 2 ms stall cap while decode is queued"
        );
    }

    #[test]
    fn multi_offer_capture_executes_by_urgency_then_oldest_order() {
        let mut planner =
            StepPlannerState::for_scheduler(BatchPolicyKind::ArrivalOrder, Some(512), None);
        let mut runtime = RuntimeState::new_modelless_for_test(1);
        runtime.insert_detached_lane_for_test("active");
        let executed = std::sync::Arc::new(std::sync::Mutex::new(Vec::new()));

        for (idx, urgency) in [
            (0, CacheCaptureUrgency::Background),
            (1, CacheCaptureUrgency::TurnEnd),
            (2, CacheCaptureUrgency::TurnEnd),
            (3, CacheCaptureUrgency::TurnEnd),
        ] {
            let log = std::sync::Arc::clone(&executed);
            let mut stepped = false;
            assert!(
                runtime.offer_prefix_capture(&format!("req-{idx}"), urgency, move |_, _| {
                    if !std::mem::replace(&mut stepped, true) {
                        CaptureStep::Continue {
                            copied: 0,
                            next: Some(PrefixCaptureShape {
                                tokens: NonZeroUsize::new(512).unwrap(),
                                bytes: NonZeroU64::new(1 << 20).unwrap(),
                                parent_tokens: None,
                            }),
                        }
                    } else {
                        log.lock().unwrap().push(idx);
                        CaptureStep::Break { copied: 1 << 20 }
                    }
                },)
            );
        }

        // Lay out all TurnEnd offers while the lane is active, then finish them FIFO.
        for _ in 0..3 {
            assert!(runtime.run_unshaped_prefix_capture_step().is_some());
        }
        assert!(runtime.run_unshaped_prefix_capture_step().is_none());

        let empty = VecDeque::new();
        for _ in 0..3 {
            assert!(
                planner
                    .run_capture_step(&mut runtime, &empty, limits(4, 2048))
                    .is_some()
            );
        }
        assert_eq!(*executed.lock().unwrap(), vec![1, 2, 3]);
    }

    #[test]
    fn unshaped_capture_setup_is_held_when_prompt_is_queued_unless_shutdown() {
        for kind in [
            BatchPolicyKind::ShortestFirst,
            BatchPolicyKind::ArrivalOrder,
        ] {
            let mut planner = StepPlannerState::for_scheduler(kind, Some(512), None);
            let mut runtime = RuntimeState::new_modelless_for_test(1);
            runtime.insert_detached_lane_for_test("active");
            let ran = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
            let ran_flag = std::sync::Arc::clone(&ran);
            runtime.offer_prefix_capture("seed", CacheCaptureUrgency::TurnEnd, move |_, _| {
                ran_flag.store(true, std::sync::atomic::Ordering::SeqCst);
                CaptureStep::Break { copied: 0 }
            });

            let queued = VecDeque::from([prompt_iter("prefill-1", 1, 256, 256, 0, true, true)]);
            assert!(
                planner
                    .run_capture_step(&mut runtime, &queued, limits(4, 2048))
                    .is_none()
            );
            assert!(!ran.load(std::sync::atomic::Ordering::SeqCst));

            let empty = VecDeque::new();
            assert!(
                planner
                    .run_capture_step(&mut runtime, &empty, limits(4, 2048))
                    .is_some()
            );
            assert!(ran.load(std::sync::atomic::Ordering::SeqCst));

            // Unshaped shutdown capture runs ahead of a waiting prompt under both policies.
            let mut shutdown_step = 0usize;
            runtime.offer_shutdown_prefix_capture(move |_, _| {
                shutdown_step += 1;
                if shutdown_step == 1 {
                    CaptureStep::Continue {
                        copied: 0,
                        next: Some(PrefixCaptureShape {
                            tokens: NonZeroUsize::new(512).unwrap(),
                            bytes: NonZeroU64::new(1 << 20).unwrap(),
                            parent_tokens: None,
                        }),
                    }
                } else {
                    CaptureStep::Break { copied: 1 << 20 }
                }
            });
            assert_eq!(
                planner.run_capture_step(&mut runtime, &queued, limits(4, 2048)),
                Some(crate::runtime_state::CaptureStepOutcome::Progressed { copied: 0 })
            );
            assert_eq!(
                planner.run_capture_step(&mut runtime, &queued, limits(4, 2048)),
                Some(crate::runtime_state::CaptureStepOutcome::Finished { copied: 1 << 20 })
            );
        }
    }

    #[test]
    fn unshaped_shutdown_advances_even_with_held_shaped_offer_and_waiting_prompt() {
        let mut planner =
            StepPlannerState::for_scheduler(BatchPolicyKind::ShortestFirst, Some(512), None);
        let mut runtime = RuntimeState::new_modelless_for_test(1);
        runtime.insert_detached_lane_for_test("active");

        // Pre-seed a shaped TurnEnd offer (which would be held by the waiting prompt).
        let mut shaped_step = 0;
        assert!(runtime.offer_prefix_capture(
            "held-turn",
            CacheCaptureUrgency::TurnEnd,
            move |_, _| {
                shaped_step += 1;
                if shaped_step == 1 {
                    CaptureStep::Continue {
                        copied: 0,
                        next: Some(PrefixCaptureShape {
                            tokens: NonZeroUsize::new(512).unwrap(),
                            bytes: NonZeroU64::new(1 << 20).unwrap(),
                            parent_tokens: None,
                        }),
                    }
                } else {
                    CaptureStep::Break { copied: 0 }
                }
            },
        ));
        assert_eq!(
            runtime.run_unshaped_prefix_capture_step(),
            Some(crate::runtime_state::CaptureStepOutcome::Progressed { copied: 0 })
        );

        // Add an unshaped shutdown capture alongside a waiting prompt.
        let mut shutdown_step = 0;
        runtime.offer_shutdown_prefix_capture(move |_, _| {
            shutdown_step += 1;
            if shutdown_step == 1 {
                CaptureStep::Continue {
                    copied: 0,
                    next: Some(PrefixCaptureShape {
                        tokens: NonZeroUsize::new(512).unwrap(),
                        bytes: NonZeroU64::new(1 << 20).unwrap(),
                        parent_tokens: None,
                    }),
                }
            } else {
                CaptureStep::Break { copied: 1 << 20 }
            }
        });
        let queued = VecDeque::from([prompt_iter("waiting", 1, 256, 256, 0, true, true)]);
        assert_eq!(
            planner.run_capture_step(&mut runtime, &queued, limits(4, 2048)),
            Some(crate::runtime_state::CaptureStepOutcome::Progressed { copied: 0 })
        );
        assert_eq!(
            planner.run_capture_step(&mut runtime, &queued, limits(4, 2048)),
            Some(crate::runtime_state::CaptureStepOutcome::Finished { copied: 1 << 20 })
        );
    }

    #[test]
    fn unshaped_capture_setups_alternate_with_real_decode_steps() {
        for kind in [
            BatchPolicyKind::ShortestFirst,
            BatchPolicyKind::ArrivalOrder,
        ] {
            let mut planner = StepPlannerState::for_scheduler(kind, Some(512), None);
            let mut runtime = RuntimeState::new_modelless_for_test(1);
            runtime.insert_detached_lane_for_test("active");
            for idx in 0..2 {
                assert!(runtime.offer_prefix_capture(
                    &format!("setup-{idx}"),
                    CacheCaptureUrgency::TurnEnd,
                    |_, _| CaptureStep::Break { copied: 0 },
                ));
            }
            let decode_only = VecDeque::from([decode_iter("dec-1", 4096)]);
            // First unshaped setup runs, then holds until a real decode step is observed.
            assert_eq!(
                planner.run_capture_step(&mut runtime, &decode_only, limits(4, 2048)),
                Some(crate::runtime_state::CaptureStepOutcome::Finished { copied: 0 })
            );
            assert_eq!(
                planner.run_capture_step(&mut runtime, &decode_only, limits(4, 2048)),
                None
            );
            let mut decode_queue = VecDeque::from([decode_iter("dec-1", 4096)]);
            let executed = if planner.plans_batches() {
                planner
                    .plan_batch(&mut decode_queue, limits(4, 2048))
                    .expect("decode step is planned")
                    .0
            } else {
                vec![decode_queue.pop_front().unwrap()]
            };
            assert_eq!(
                planner.run_capture_step(&mut runtime, &decode_only, limits(4, 2048)),
                None,
                "planning a decode cannot stand in for executing it"
            );
            planner.observe_step(&executed, 4096, Duration::from_millis(12), true);
            assert_eq!(
                planner.run_capture_step(&mut runtime, &decode_only, limits(4, 2048)),
                Some(crate::runtime_state::CaptureStepOutcome::Finished { copied: 0 })
            );
        }
    }
}
