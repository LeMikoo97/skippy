//! DFlash block speculation for single-node decode.
//!
//! The DFlash draft attached to the target model drafts a whole block from the
//! target hidden states captured on every target decode. The block then runs
//! through the linear-proposal verifier: one batched target forward, commit
//! through the first mismatch, then trim or retire the speculative suffix.

use std::num::NonZeroUsize;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::Instant;

use skippy_inference_api::{InferenceError, InferenceResult};
use skippy_runtime::{
    DFlashCaptureMode, DFlashCaptureState, NextOffPrimaryPrepare, PiggybackedOffPrimaryDraft,
};
use skippy_scheduler::{
    AdaptiveBlockSession, BlockChoice, DraftExecutionMode, DraftOutcome, OffPrimaryCycleContext,
    SpeculativeBlockPolicy, SpeculativeCostDomain, SpeculativeCycleCosts, SpeculativeLoad,
    SpeculativeModelKey, VerifyObservation, WindowAlignment,
};

use crate::frontend::generation::{LocalGeneration, StageOpenAiBackend, TokenControl};
use crate::frontend::iteration_scheduler::shared_verification::{
    PendingDraftProjection, SpeculativeSessionChannel,
};
use crate::frontend::iteration_scheduler::{DirectSession, OffPrimaryWaveLease};
use crate::frontend::linear_proposal::{
    LinearProposalExecution, LinearProposalExecutionParams, LinearProposalVerifyValue,
};
use crate::frontend::speculative::InferenceSpeculativeStats;
use crate::frontend::util::openai_backend_error;

use super::dflash_block_size::AdaptiveBlockMode;
use super::token_generation::DecodeState;
use skippy_protocol::{SharedDraftPolicy, SharedVerifyPolicy};

/// Outcome of one DFlash block attempt.
pub(super) enum DFlashSpanProgress {
    /// No block was drafted or verified; the caller decodes serially.
    NotUsed,
    /// Tokens were committed and decoding should continue.
    Continue,
    /// Tokens were committed and generation should stop.
    Stop,
}

/// Consecutive windows that accept no draft before a request backs off.
const MISS_LIMIT: u32 = 2;
/// Serial tokens decoded after the first back-off; each further miss doubles
/// it up to [`MAX_BACKOFF_TOKENS`].
const FIRST_BACKOFF_TOKENS: usize = 4;
const MAX_BACKOFF_TOKENS: usize = 64;

/// Capture-mode transition delivered to the scheduler worker right before a
/// serial decode step.
#[derive(Debug)]
pub(super) enum CaptureModeUpdate {
    Active,
    /// Snapshot of the paused adaptive session so the worker borrows a
    /// non-`'static` [`AdaptivePauseToken`] locally at the runtime setter call.
    Suspend(Box<AdaptiveBlockSession>),
}

/// Request-local DFlash bounds and counters.
pub(super) struct DFlashDecodeState {
    max_draft_tokens: usize,
    draft_mode: DraftExecutionMode,
    backoff: DFlashBackoff,
    adaptive: Option<AdaptiveBlocks>,
    speculating_guard: Option<DirectSession>,
    off_primary_guard: Option<DirectSession>,
    verify_channel: SpeculativeSessionChannel<LinearProposalVerifyValue>,
    pending_off_primary: Option<(PiggybackedOffPrimaryDraft, OffPrimaryWaveLease)>,
    last_overlap_waves: Option<NonZeroUsize>,
    capture_mode_sent: DFlashCaptureState,
    pub(super) stats: InferenceSpeculativeStats,
}

/// Per-request state for block lengths chosen from measured cost, backed by
/// an instance-owned [`SpeculativeBlockPolicy`].
pub(in crate::frontend) struct AdaptiveBlocks {
    policy: Arc<Mutex<SpeculativeBlockPolicy>>,
    session: AdaptiveBlockSession,
    /// Set when this token was left to a serial step, so the next call can
    /// time it.
    serial_started: Option<Instant>,
    /// Shared submissions optimize aggregate execution cost. Queue residence
    /// belongs to peer work and must not distort the fit against row count.
    service_cost: bool,
}

impl AdaptiveBlocks {
    fn new(
        draft_model_path: PathBuf,
        domain: SpeculativeCostDomain,
        policy: Arc<Mutex<SpeculativeBlockPolicy>>,
        load: SpeculativeLoad,
        service_cost: bool,
        alignment: WindowAlignment,
        execution_mode: DraftExecutionMode,
    ) -> Self {
        let session = policy
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .start_session_for_domain(
                SpeculativeModelKey::new(draft_model_path),
                domain,
                load,
                alignment,
            )
            .with_execution_mode(execution_mode);
        Self {
            policy,
            session,
            serial_started: None,
            service_cost,
        }
    }

    fn for_local(
        draft_model_path: PathBuf,
        policy: Arc<Mutex<SpeculativeBlockPolicy>>,
        load: SpeculativeLoad,
        execution_mode: DraftExecutionMode,
        shared_verify: SharedVerifyPolicy,
        shared_draft: SharedDraftPolicy,
    ) -> Self {
        let alignment = if shared_verify.is_enabled() {
            WindowAlignment::CohortAligned
        } else {
            WindowAlignment::Independent
        };
        match execution_mode {
            DraftExecutionMode::OffPrimary => Self::new(
                draft_model_path,
                SpeculativeCostDomain::OffPrimaryWave,
                policy,
                load,
                true,
                alignment,
                DraftExecutionMode::OffPrimary,
            ),
            DraftExecutionMode::InBand => {
                if !shared_draft.is_enabled() {
                    return Self::new(
                        draft_model_path,
                        SpeculativeCostDomain::LocalSerial,
                        policy,
                        load,
                        false,
                        WindowAlignment::Independent,
                        DraftExecutionMode::InBand,
                    );
                }
                Self::new(
                    draft_model_path,
                    SpeculativeCostDomain::SharedInBand,
                    policy,
                    load,
                    true,
                    alignment,
                    DraftExecutionMode::InBand,
                )
            }
        }
    }

    /// Block lengths for stage 0 of a split DFlash target, or `None` when
    /// adaptive sizing is off. Costs there include the hops between stages,
    /// so they are learned apart from the same draft serving one node.
    pub(in crate::frontend) fn for_split(
        draft_model_path: &Path,
        policy: Arc<Mutex<SpeculativeBlockPolicy>>,
        adaptive_mode: AdaptiveBlockMode,
    ) -> Option<Self> {
        adaptive_mode.is_adaptive().then(|| {
            Self::new(
                draft_model_path.to_path_buf(),
                SpeculativeCostDomain::SplitStageZero,
                policy,
                SpeculativeLoad::new(NonZeroUsize::MIN, 0),
                false,
                WindowAlignment::Independent,
                DraftExecutionMode::InBand,
            )
        })
    }

    /// Discard timings that straddle a load transition. Keep this request's
    /// acceptance history, but learn execution costs separately per lane count.
    fn update_load(&mut self, load: SpeculativeLoad) {
        if self.session.load() == load {
            return;
        }
        self.serial_started = None;
        self.session.update_load(load);
    }

    /// Times the serial step that ran since the previous call, if one did.
    pub(in crate::frontend) fn finish_serial_step(&mut self) {
        if self.service_cost {
            return;
        }
        let Some(started) = self.serial_started.take() else {
            return;
        };
        let micros = started.elapsed().as_secs_f64() * 1_000_000.0;
        let load = self.session.load();
        let mut policy = self
            .policy
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        self.session
            .record_serial_compute(&mut policy, load, micros);
    }

    pub(super) fn finish_serial_compute(
        &mut self,
        load: SpeculativeLoad,
        batch_size: usize,
        micros: f64,
    ) {
        if !self.service_cost {
            return;
        }
        if self.session.load() != load {
            self.update_load(load);
            return;
        }
        // Staggered 1-lane probes under multi-lane load carry unamortized
        // fixed step overhead and must not poison the cohort serial baseline.
        if batch_size != load.lanes.get() {
            self.serial_started = None;
            return;
        }
        if self.serial_started.take().is_some() {
            let mut policy = self
                .policy
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            self.session
                .record_serial_compute(&mut policy, load, micros);
        }
    }

    pub(in crate::frontend) fn set_cycle_context(
        &mut self,
        context: Option<OffPrimaryCycleContext>,
    ) {
        self.session.set_cycle_context(context);
    }

    /// Drafts for the next window, or [`BlockChoice::SerialDecode`] to decode this token serially.
    pub(in crate::frontend) fn next_drafts(&mut self, limit: usize) -> BlockChoice {
        let choice = {
            let mut policy = self
                .policy
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            self.session.next_drafts(&mut policy, limit)
        };
        if choice.is_serial() && limit > 0 {
            self.serial_started = Some(Instant::now());
        }
        choice
    }

    /// Whether the next step will decode serially too unless costs change,
    /// so no draft needs to be ready for it.
    pub(in crate::frontend) fn drafting_paused(&self) -> bool {
        self.session.is_paused()
    }

    /// Zero-sized capability token authorizing DFlash capture suspension iff
    /// adaptive drafting is currently paused.
    #[cfg(test)]
    pub(in crate::frontend) fn pause_token(
        &self,
    ) -> Option<skippy_scheduler::AdaptivePauseToken<'_>> {
        self.session.pause_token()
    }

    fn paused_session_snapshot(&self) -> Option<AdaptiveBlockSession> {
        self.session.is_paused().then(|| self.session.clone())
    }

    pub(in crate::frontend) fn record(
        &mut self,
        outcome: DraftOutcome,
        verify_micros: f64,
        draft_micros: f64,
    ) {
        self.record_at_load(
            self.session.load(),
            outcome,
            verify_micros,
            draft_micros,
            SpeculativeCycleCosts::ZERO,
        );
    }

    fn record_at_load(
        &mut self,
        load: SpeculativeLoad,
        outcome: DraftOutcome,
        verify_micros: f64,
        draft_micros: f64,
        cycle_costs: SpeculativeCycleCosts,
    ) {
        let Ok(observation) =
            VerifyObservation::new(load, outcome, verify_micros, draft_micros, cycle_costs)
        else {
            return;
        };
        let mut policy = self
            .policy
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        self.session.record_verify(&mut policy, observation);
    }
}

/// Per-request back-off from windows that accept nothing.
///
/// A window that accepts no draft pays a full block verify for the one token
/// a serial step would have produced. Without this, a request whose output the
/// draft cannot predict pays that on every token for the whole request; the
/// model-wide speculation gate only reacts after many requests.
#[derive(Debug)]
struct DFlashBackoff {
    misses: u32,
    next_backoff_tokens: usize,
    serial_tokens_remaining: usize,
}

impl Default for DFlashBackoff {
    fn default() -> Self {
        Self {
            misses: 0,
            next_backoff_tokens: FIRST_BACKOFF_TOKENS,
            serial_tokens_remaining: 0,
        }
    }
}

impl DFlashBackoff {
    /// Whether the next token should decode serially instead of drafting.
    fn take_serial_token(&mut self) -> bool {
        let serial = self.serial_tokens_remaining > 0;
        self.serial_tokens_remaining = self.serial_tokens_remaining.saturating_sub(1);
        serial
    }

    fn record_window(&mut self, accepted: usize) {
        if accepted > 0 {
            *self = Self::default();
            return;
        }
        self.misses += 1;
        if self.misses < MISS_LIMIT {
            return;
        }
        self.serial_tokens_remaining = self.next_backoff_tokens;
        self.next_backoff_tokens = (self.next_backoff_tokens * 2).min(MAX_BACKOFF_TOKENS);
        // A window that misses right after a back-off backs off again, longer.
        self.misses = MISS_LIMIT - 1;
    }
}

impl DFlashDecodeState {
    pub(super) fn finish_serial_compute(
        &mut self,
        load: SpeculativeLoad,
        batch_size: usize,
        micros: f64,
    ) {
        if let Some(adaptive) = &mut self.adaptive {
            adaptive.finish_serial_compute(load, batch_size, micros);
        }
    }

    pub(super) fn take_capture_mode_update(&mut self) -> Option<CaptureModeUpdate> {
        let paused = self
            .adaptive
            .as_ref()
            .is_some_and(AdaptiveBlocks::drafting_paused);
        let desired = if paused {
            DFlashCaptureState::SuspendedClearDraftKv
        } else {
            DFlashCaptureState::Active
        };
        if desired == self.capture_mode_sent {
            return None;
        }
        self.capture_mode_sent = desired;
        if paused {
            self.adaptive
                .as_ref()
                .and_then(AdaptiveBlocks::paused_session_snapshot)
                .map(Box::new)
                .map(CaptureModeUpdate::Suspend)
        } else {
            Some(CaptureModeUpdate::Active)
        }
    }

    pub(super) fn choose_span_draft_limit(
        &mut self,
        load: SpeculativeLoad,
        remaining: usize,
        cycle_context: Option<OffPrimaryCycleContext>,
    ) -> usize {
        if let Some(adaptive) = self.adaptive.as_mut() {
            adaptive.update_load(load);
            adaptive.finish_serial_step();
        }
        // The adaptive chooser already weighs misses against serial steps.
        if self.adaptive.is_none() && self.backoff.take_serial_token() {
            return 0;
        }
        let mut limit = dflash_block_limit(self.max_draft_tokens, remaining);
        if let Some(adaptive) = self.adaptive.as_mut() {
            adaptive.set_cycle_context(cycle_context);
            limit = adaptive.next_drafts(limit).draft_count();
        }
        if limit > 0 && self.capture_mode_sent.is_suspended() {
            return 0;
        }
        limit
    }

    /// DFlash commits by token equality against rows the native verifier
    /// samples in causal order, stopping at the first mismatch, which keeps
    /// greedy and stochastic sampling exact. `speculation_admitted` excludes
    /// logprobs requests, whose rows past a rejection would not line up, and
    /// generation hooks need serial steps.
    #[allow(clippy::too_many_arguments)]
    fn for_request(
        request: &LocalGeneration<'_>,
        speculation_admitted: bool,
        generation_hooks_active: bool,
        policy: Arc<Mutex<SpeculativeBlockPolicy>>,
        load: SpeculativeLoad,
        draft_mode: DraftExecutionMode,
        shared_verify: SharedVerifyPolicy,
        shared_draft: SharedDraftPolicy,
        adaptive_mode: AdaptiveBlockMode,
    ) -> Option<Self> {
        let dflash = request.speculative.dflash.as_ref()?;
        (speculation_admitted && !generation_hooks_active).then(|| Self {
            max_draft_tokens: dflash.max_draft_tokens.unwrap_or(usize::MAX),
            draft_mode,
            backoff: DFlashBackoff::default(),
            adaptive: adaptive_mode.is_adaptive().then(|| {
                AdaptiveBlocks::for_local(
                    dflash.draft_model_path.clone(),
                    policy,
                    load,
                    draft_mode,
                    shared_verify,
                    shared_draft,
                )
            }),
            speculating_guard: None,
            off_primary_guard: None,
            verify_channel: SpeculativeSessionChannel::new(),
            pending_off_primary: None,
            last_overlap_waves: None,
            capture_mode_sent: DFlashCaptureState::Active,
            stats: InferenceSpeculativeStats::default(),
        })
    }

    fn clear_speculating_guards(&mut self) {
        self.speculating_guard = None;
        self.off_primary_guard = None;
    }

    fn ensure_speculating_guards(
        &mut self,
        scheduler: &crate::frontend::iteration_scheduler::IterationScheduler,
    ) {
        self.speculating_guard
            .get_or_insert_with(|| scheduler.speculating());
        if self.draft_mode == DraftExecutionMode::OffPrimary {
            self.off_primary_guard
                .get_or_insert_with(|| scheduler.off_primary_speculating());
        }
    }

    /// The target verifies the anchor plus every draft in one batch, so a
    /// block holds at most `batch_size - 1` drafts. Returns `None` when no
    /// draft fits, leaving the request to decode serially.
    fn capped_to_batch(mut self, batch_size: usize) -> Option<Self> {
        self.max_draft_tokens = self.max_draft_tokens.min(batch_size.saturating_sub(1));
        (self.max_draft_tokens > 0).then_some(self)
    }
}

/// Draft tokens worth requesting: a verified block commits one token beyond
/// its drafts, so the final remaining token is always a serial step.
pub(super) fn dflash_block_limit(max_draft_tokens: usize, remaining_tokens: usize) -> usize {
    max_draft_tokens.min(remaining_tokens.saturating_sub(1))
}

fn record_window(
    stats: &mut InferenceSpeculativeStats,
    draft_tokens: usize,
    verify_rows: usize,
    execution: &LinearProposalExecution,
) -> usize {
    let accepted = execution
        .decision
        .accepted_proposal_tokens
        .min(draft_tokens);
    stats.windows += 1;
    stats.draft_tokens += draft_tokens;
    stats.accepted_tokens += accepted;
    stats.rejected_tokens += draft_tokens - accepted;
    stats.primary_verify_requests += 1;
    stats.primary_verify_tokens += verify_rows;
    stats.primary_verify_elapsed_ms += execution.verification_elapsed_us as f64 / 1_000.0;
    stats.primary_verify_runtime_lock_wait_ms += execution.runtime_lock_wait_us as f64 / 1_000.0;
    stats.primary_verify_runtime_lock_hold_ms += execution.runtime_lock_hold_us as f64 / 1_000.0;
    if execution.decision.rejected {
        stats.rejected_windows += 1;
        stats.first_reject_position_sum += accepted;
    } else if accepted == draft_tokens {
        stats.full_accept_windows += 1;
    } else if execution.reached_stop {
        stats.accepted_stop_windows += 1;
    }
    accepted
}

impl StageOpenAiBackend {
    /// Admits DFlash for a request, bounded by the session's batch size.
    pub(super) fn admit_dflash(
        &self,
        request: &LocalGeneration<'_>,
        session_id: &str,
        speculation_admitted: bool,
        generation_hooks_active: bool,
    ) -> InferenceResult<Option<DFlashDecodeState>> {
        if !(speculation_admitted
            && !generation_hooks_active
            && request.speculative.dflash.is_some())
        {
            let scheduler_session_id = session_id.to_string();
            self.iteration_scheduler
                .execute_runtime("dflash-capture-reset", move |runtime| {
                    runtime
                        .dflash_set_capture_mode(&scheduler_session_id, DFlashCaptureMode::Active);
                    Ok(())
                })?;
            return Ok(None);
        }
        let scheduler_session_id = session_id.to_string();
        let needs_telemetry = !self.iteration_scheduler.has_off_primary_telemetry();
        let (batch_size, draft_mode, telemetry) =
            self.iteration_scheduler
                .execute_runtime("dflash-admission", move |runtime| {
                    let batch_size = runtime
                        .admit_session_batch_size(&scheduler_session_id)
                        .map_err(openai_backend_error)?;
                    runtime
                        .dflash_set_capture_mode(&scheduler_session_id, DFlashCaptureMode::Active);
                    let draft_mode = runtime.dflash_execution_mode(&scheduler_session_id);
                    let telemetry = (needs_telemetry
                        && draft_mode == DraftExecutionMode::OffPrimary)
                        .then(|| runtime.dflash_off_primary_telemetry())
                        .flatten();
                    Ok((batch_size, draft_mode, telemetry))
                })?;
        if draft_mode == DraftExecutionMode::OffPrimary
            && !self.iteration_scheduler.has_off_primary_telemetry()
            && let Some(provider) = telemetry
        {
            self.iteration_scheduler
                .set_off_primary_telemetry(Some(provider));
        }
        let Some(dflash) = DFlashDecodeState::for_request(
            request,
            speculation_admitted,
            generation_hooks_active,
            Arc::clone(&self.speculative_block_policy),
            self.generation_limit.generation_load(),
            draft_mode,
            self.iteration_scheduler.shared_verify_policy(),
            self.iteration_scheduler.shared_draft_policy(),
            self.iteration_scheduler.adaptive_block_mode(),
        ) else {
            return Ok(None);
        };
        Ok(dflash.capped_to_batch(batch_size).map(|mut state| {
            state.ensure_speculating_guards(&self.iteration_scheduler);
            state
        }))
    }

    /// Drafts one DFlash block and commits its verified prefix.
    ///
    /// Returns [`DFlashSpanProgress::NotUsed`] without advancing the session
    /// when no block is drafted, in which case the caller decodes serially.
    pub(super) fn try_execute_dflash_span(
        &self,
        request: &LocalGeneration<'_>,
        session_id: &str,
        state: &mut DecodeState,
        emit_token: &mut impl FnMut(i32) -> InferenceResult<TokenControl>,
    ) -> InferenceResult<DFlashSpanProgress> {
        if state.dflash.is_none() {
            return Ok(DFlashSpanProgress::NotUsed);
        }
        if let Some(before_headroom) = self.take_pending_decode_headroom(session_id, state) {
            let _ = self
                .iteration_scheduler
                .execute_global_mutation_timed("dflash-decode-headroom", move |runtime| {
                    before_headroom(runtime)
                })?;
        }
        let Some(dflash) = state.dflash.as_mut() else {
            return Ok(DFlashSpanProgress::NotUsed);
        };
        let load = self.generation_limit.generation_load();
        let max_draft_tokens = dflash.max_draft_tokens;
        let draft_mode = dflash.draft_mode;
        let remaining = (request.max_tokens as usize).saturating_sub(state.decoded_tokens);
        let cycle_context = dflash.adaptive.is_some().then(|| {
            self.build_off_primary_cycle_context(draft_mode, load.lanes, dflash.last_overlap_waves)
        });
        let limit = dflash.choose_span_draft_limit(load, remaining, cycle_context);
        if limit == 0 {
            dflash.pending_off_primary = None;
            if remaining <= 1
                || dflash
                    .adaptive
                    .as_ref()
                    .is_none_or(AdaptiveBlocks::drafting_paused)
            {
                dflash.clear_speculating_guards();
            }
            return Ok(DFlashSpanProgress::NotUsed);
        }
        dflash.ensure_speculating_guards(&self.iteration_scheduler);
        let prepared_off_primary = dflash.pending_off_primary.take();

        // Prefill leaves the final prompt token undecoded.
        let base_position = request
            .prompt_token_ids
            .len()
            .saturating_sub(1)
            .checked_add(state.decoded_tokens)
            .and_then(|position| u64::try_from(position).ok())
            .ok_or_else(|| InferenceError::backend("DFlash base position overflow"))?;
        let propose_started = Instant::now();
        let exec_params = LinearProposalExecutionParams {
            request_id: request.ids.request_id,
            request_session_id: request.ids.session_id,
            session_id,
            current: state.current,
            base_position,
            generated_len: state.decoded_tokens,
            max_new_tokens: request.max_tokens as usize,
            sampling: request.sampling,
            chat_sampling_metadata: request.chat_sampling_metadata,
            prompt_token_count: request.prompt_token_ids.len(),
            stop_contract: request.stop_contract,
        };
        let span_ctx = DFlashSpanContext {
            exec_params,
            cancellation: request.cancellation,
            limit,
            max_draft_tokens,
            propose_started,
        };
        let Some(mut span) = (match draft_mode {
            DraftExecutionMode::OffPrimary => self.execute_off_primary_dflash_span(
                span_ctx,
                prepared_off_primary,
                state,
                emit_token,
            )?,
            DraftExecutionMode::InBand => {
                self.execute_in_band_dflash_span(span_ctx, state, emit_token)?
            }
        }) else {
            return Ok(DFlashSpanProgress::NotUsed);
        };
        if let Some(dflash) = state.dflash.as_mut() {
            let current_load = self.generation_limit.generation_load();
            record_dflash_span_telemetry(dflash, draft_mode, current_load, &mut span);
        }
        apply_committed_tokens(state, &span.execution)?;
        if span.execution.reached_stop || state.decoded_tokens >= request.max_tokens as usize {
            if let Some(dflash) = state.dflash.as_mut() {
                dflash.pending_off_primary = None;
            }
            Ok(DFlashSpanProgress::Stop)
        } else {
            Ok(DFlashSpanProgress::Continue)
        }
    }

    fn build_off_primary_cycle_context(
        &self,
        draft_mode: DraftExecutionMode,
        lanes: NonZeroUsize,
        last_overlap_waves: Option<NonZeroUsize>,
    ) -> OffPrimaryCycleContext {
        let mut context = OffPrimaryCycleContext::default_for(draft_mode, lanes);
        if draft_mode == DraftExecutionMode::OffPrimary {
            if let Some(waves) = last_overlap_waves {
                context.overlap_waves = waves;
            }
            if let Some(eta) = self.iteration_scheduler.off_primary_queue_eta()
                && let Some(slots) = eta.effective_model_slots
            {
                context.effective_model_slots = slots;
            }
            context.batch_lanes = self
                .iteration_scheduler
                .off_primary_cohort_geometry()
                .effective_batch_lanes();
        }
        context
    }

    fn execute_off_primary_dflash_span(
        &self,
        ctx: DFlashSpanContext<'_>,
        prepared_off_primary: Option<(PiggybackedOffPrimaryDraft, OffPrimaryWaveLease)>,
        state: &mut DecodeState,
        emit_token: &mut impl FnMut(i32) -> InferenceResult<TokenControl>,
    ) -> InferenceResult<Option<DFlashSpanExecution>> {
        let owned_session_id = ctx.exec_params.session_id.to_string();
        let anchor = ctx.exec_params.current;
        let base_position = ctx.exec_params.base_position;
        let limit = ctx.limit;
        let (mut job, lease) = match prepared_off_primary.filter(|(p, _)| {
            p.anchor == anchor && p.anchor_position == base_position && p.job.draft_row_count() > 0
        }) {
            Some((prepared, lease)) => (prepared.job, lease),
            None => {
                let lease = self.iteration_scheduler.mint_off_primary_wave_lease();
                let prepare_session_id = owned_session_id.clone();
                let job = self.iteration_scheduler.execute_independent_draft(
                    "dflash-off-primary-prepare",
                    move |runtime| {
                        runtime
                            .dflash_prepare_off_primary_propose(&prepare_session_id, anchor, limit)
                            .map_err(openai_backend_error)
                    },
                )?;
                let Some(job) = job else {
                    return Ok(None);
                };
                (job, lease)
            }
        };
        job.set_max_drafts(limit);
        let execute_started = Instant::now();
        let draft = match self
            .iteration_scheduler
            .execute_off_primary_draft(job, ctx.cancellation)
        {
            Ok(draft) => draft,
            Err(err) => {
                let reset_session_id = owned_session_id;
                let _ = self.iteration_scheduler.execute_independent_draft(
                    "dflash-off-primary-abort-on-error",
                    move |runtime| {
                        runtime.dflash_reset_off_primary_state(&reset_session_id, base_position);
                        Ok(())
                    },
                );
                return Err(err);
            }
        };
        let execute_elapsed_micros = execute_started.elapsed().as_secs_f64() * 1_000_000.0;
        let draft_micros = ctx.propose_started.elapsed().as_secs_f64() * 1_000_000.0;
        if let Some(dflash) = state.dflash.as_mut() {
            dflash.stats.draft_propose_ms += draft_micros / 1_000.0;
        }
        let draft_tokens = draft.draft_row_count();
        let compute_us = draft.compute_us();
        if draft_tokens == 0 {
            let finish_session_id = owned_session_id;
            let _ = self.iteration_scheduler.execute_independent_draft(
                "dflash-off-primary-empty",
                move |runtime| {
                    runtime
                        .dflash_commit_off_primary_draft(&finish_session_id, draft)
                        .map_err(openai_backend_error)
                },
            )?;
            return Ok(None);
        }
        let verify_rows = draft_tokens.saturating_add(1);
        let off_primary_queue_micros = (execute_elapsed_micros - compute_us as f64).max(0.0);
        let next_prepare = NonZeroUsize::new(ctx.max_draft_tokens)
            .map_or(NextOffPrimaryPrepare::Skip, |max_drafts| {
                NextOffPrimaryPrepare::Prepare { max_drafts }
            });
        let verify_channel = state.dflash.as_ref().map(|d| &d.verify_channel);
        let Some(execution) = self.execute_local_linear_proposal_pending(
            ctx.exec_params,
            PendingDraftProjection {
                anchor,
                draft,
                wave_lease: Some(lease.into_verify_submission()),
            },
            next_prepare,
            verify_channel,
            ctx.cancellation,
            emit_token,
        )?
        else {
            return Ok(None);
        };
        Ok(Some(DFlashSpanExecution {
            draft_tokens,
            verify_rows,
            draft_compute_us: compute_us,
            draft_micros,
            off_primary_queue_micros,
            execution,
        }))
    }

    fn execute_in_band_dflash_span(
        &self,
        ctx: DFlashSpanContext<'_>,
        state: &mut DecodeState,
        emit_token: &mut impl FnMut(i32) -> InferenceResult<TokenControl>,
    ) -> InferenceResult<Option<DFlashSpanExecution>> {
        let owned_session_id = ctx.exec_params.session_id.to_string();
        let anchor = ctx.exec_params.current;
        let base_position = ctx.exec_params.base_position;
        let limit = ctx.limit;
        let proposal = if self.iteration_scheduler.shared_draft_policy().is_enabled() {
            self.iteration_scheduler
                .execute_draft_timed(
                    crate::runtime_state::draft_batch::RuntimeDraftRequest::dflash(
                        owned_session_id,
                        anchor,
                        limit,
                        base_position,
                    ),
                    ctx.cancellation,
                )?
                .value
        } else {
            self.iteration_scheduler
                .execute_independent_draft("dflash-propose", move |runtime| {
                    runtime
                        .dflash_propose(&owned_session_id, anchor, limit)
                        .map_err(openai_backend_error)
                })?
                .map(skippy_runtime::DraftProposal::from)
        };
        let draft_micros = ctx.propose_started.elapsed().as_secs_f64() * 1_000_000.0;
        if let Some(dflash) = state.dflash.as_mut() {
            dflash.stats.draft_propose_ms += draft_micros / 1_000.0;
        }
        let Some(proposal) = proposal.filter(|proposal| !proposal.tokens.is_empty()) else {
            return Ok(None);
        };
        let mut verify_inputs = Vec::with_capacity(proposal.tokens.len() + 1);
        verify_inputs.push(state.current);
        verify_inputs.extend_from_slice(&proposal.tokens);
        let verify_channel = state.dflash.as_ref().map(|d| &d.verify_channel);
        let Some(execution) = self.execute_local_linear_proposal_inner(
            ctx.exec_params,
            &proposal.tokens,
            &verify_inputs,
            verify_channel,
            ctx.cancellation,
            emit_token,
        )?
        else {
            return Ok(None);
        };
        Ok(Some(DFlashSpanExecution {
            draft_tokens: proposal.tokens.len(),
            verify_rows: verify_inputs.len(),
            draft_compute_us: proposal.compute_us,
            draft_micros,
            off_primary_queue_micros: 0.0,
            execution,
        }))
    }
}

struct DFlashSpanContext<'a> {
    exec_params: LinearProposalExecutionParams<'a>,
    cancellation: Option<&'a skippy_inference_api::CancellationToken>,
    limit: usize,
    max_draft_tokens: usize,
    propose_started: Instant,
}

struct DFlashSpanExecution {
    draft_tokens: usize,
    verify_rows: usize,
    draft_compute_us: u64,
    draft_micros: f64,
    off_primary_queue_micros: f64,
    execution: LinearProposalExecution,
}

fn record_dflash_span_telemetry(
    dflash: &mut DFlashDecodeState,
    draft_mode: DraftExecutionMode,
    current_load: SpeculativeLoad,
    span: &mut DFlashSpanExecution,
) {
    dflash.last_overlap_waves = span.execution.overlap_waves;
    dflash.pending_off_primary = span.execution.piggybacked_off_primary.take();
    dflash.capture_mode_sent = DFlashCaptureState::Active;
    let accepted = record_window(
        &mut dflash.stats,
        span.draft_tokens,
        span.verify_rows,
        &span.execution,
    );
    dflash.backoff.record_window(accepted);
    let Some(adaptive) = dflash.adaptive.as_mut() else {
        return;
    };
    let (verify_cost, draft_cost, repair_cost, queue_cost, coalesce_cost) = if adaptive.service_cost
    {
        // In shared service-cost domains, `serial_micros` is amortised
        // per-lane primary compute (`lock_hold / batch_size`). Omit raw
        // unamortised intra-wave queueing and peer-wave verify waits,
        // which are already modeled by wave overlap and batched draft
        // service timing.
        (
            span.execution.verify_share_us as f64,
            span.draft_compute_us as f64,
            span.execution.finish_repair_us as f64,
            0.0,
            0.0,
        )
    } else {
        // Off-primary `BatchDraftCostMicros` takes pure batch service
        // compute (`draft_compute_us`) so `effective_cycle_micros` never
        // double-counts `off_primary_queue_micros`.
        let local_draft_cost = if draft_mode == DraftExecutionMode::OffPrimary {
            span.draft_compute_us as f64
        } else {
            span.draft_micros
        };
        (
            span.execution.verification_elapsed_us as f64,
            local_draft_cost,
            span.execution.repair_elapsed_us as f64,
            span.off_primary_queue_micros,
            span.execution.coalesce_wait_us as f64,
        )
    };
    if let Some(drafts_nz) = NonZeroUsize::new(span.draft_tokens)
        && let Ok(outcome) = DraftOutcome::new(drafts_nz, accepted)
        && let Ok(cycle_costs) = SpeculativeCycleCosts::new(
            queue_cost,
            span.execution.head_project_us as f64,
            coalesce_cost,
            repair_cost,
        )
    {
        adaptive.record_at_load(current_load, outcome, verify_cost, draft_cost, cycle_costs);
    }
}

fn apply_committed_tokens(
    state: &mut DecodeState,
    execution: &LinearProposalExecution,
) -> InferenceResult<()> {
    let committed = &execution.committed_tokens;
    state.decoded_tokens = state
        .decoded_tokens
        .checked_add(committed.len())
        .ok_or_else(|| InferenceError::backend("DFlash decode count overflow"))?;
    state.current = *committed
        .last()
        .ok_or_else(|| InferenceError::backend("DFlash block committed no tokens"))?;
    state.generated_token_ids.extend_from_slice(committed);
    if let Some(context) = state.linear_context_tokens.as_mut() {
        context.extend_from_slice(committed);
    }
    let lock_wait_ms = execution.runtime_lock_wait_us as f64 / 1_000.0;
    let lock_hold_ms = execution.runtime_lock_hold_us as f64 / 1_000.0;
    state.runtime_lock_wait_ms += lock_wait_ms;
    state.runtime_lock_wait_max_ms = state.runtime_lock_wait_max_ms.max(lock_wait_ms);
    state.runtime_lock_hold_ms += lock_hold_ms;
    state.runtime_lock_hold_max_ms = state.runtime_lock_hold_max_ms.max(lock_hold_ms);
    state.runtime_lock_acquires = state
        .runtime_lock_acquires
        .saturating_add(execution.runtime_lock_acquires);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::frontend::NativeMtpVerifyWindowDecision;
    use skippy_scheduler::{ADAPTIVE_PROBE_DRAFTS, ADAPTIVE_PROBE_INTERVAL};

    fn nz(value: usize) -> NonZeroUsize {
        NonZeroUsize::new(value).unwrap()
    }

    fn test_policy() -> Arc<Mutex<SpeculativeBlockPolicy>> {
        Arc::new(Mutex::new(SpeculativeBlockPolicy::new()))
    }

    fn load(lanes: usize, generation: u64) -> SpeculativeLoad {
        SpeculativeLoad::new(nz(lanes), generation)
    }

    #[test]
    fn shared_service_costs_use_measured_compute_and_discard_load_transitions() {
        let policy = test_policy();
        let path = PathBuf::from("/test/shared-service-costs.gguf");
        let key = SpeculativeModelKey::new(path.clone());
        let mut blocks = AdaptiveBlocks::new(
            path,
            SpeculativeCostDomain::LocalSerial,
            Arc::clone(&policy),
            load(1, 0),
            true,
            WindowAlignment::Independent,
            DraftExecutionMode::InBand,
        );
        blocks.serial_started = Some(Instant::now());
        blocks.finish_serial_step();
        assert!(
            blocks.serial_started.is_some(),
            "wall time must not consume a service sample"
        );
        blocks.finish_serial_compute(load(1, 0), 1, 100.0);
        assert!(blocks.serial_started.is_none());
        assert!(
            !policy
                .lock()
                .unwrap()
                .cost(&key, nz(1))
                .is_some_and(skippy_scheduler::BlockCost::serial_measured)
        );
        blocks.serial_started = Some(Instant::now());
        blocks.finish_serial_compute(load(1, 0), 1, 100.0);
        assert!(
            policy
                .lock()
                .unwrap()
                .cost(&key, nz(1))
                .is_some_and(skippy_scheduler::BlockCost::serial_measured)
        );
        blocks.serial_started = Some(Instant::now());
        blocks.finish_serial_compute(load(2, 1), 2, 5000.0);
        assert!(blocks.serial_started.is_none());
        assert!(
            !policy
                .lock()
                .unwrap()
                .cost(&key, nz(2))
                .is_some_and(skippy_scheduler::BlockCost::serial_measured),
            "a sample spanning a load change must not enter the new bucket"
        );
    }

    #[test]
    fn changing_load_discards_pending_serial_timing_and_reloads_costs() {
        let policy = test_policy();
        let path = PathBuf::from("/test/dflash-load-transition.gguf");
        let key = SpeculativeModelKey::new(path.clone());
        let mut blocks = AdaptiveBlocks::new(
            path,
            SpeculativeCostDomain::LocalSerial,
            Arc::clone(&policy),
            load(1, 1),
            false,
            WindowAlignment::Independent,
            DraftExecutionMode::InBand,
        );
        blocks.record(DraftOutcome::new(nz(2), 2).unwrap(), 30_000.0, 1_000.0);
        blocks.serial_started = Some(Instant::now());
        blocks.update_load(load(2, 2));
        assert!(blocks.serial_started.is_none());
        assert!(!blocks.drafting_paused());
        blocks.finish_serial_step();
        assert!(
            !policy
                .lock()
                .unwrap()
                .cost(&key, nz(2))
                .is_some_and(skippy_scheduler::BlockCost::serial_measured)
        );
        // The count returning to one is still a new measurement interval.
        blocks.serial_started = Some(Instant::now());
        blocks.update_load(load(1, 3));
        assert!(blocks.serial_started.is_none());
    }

    #[test]
    fn concurrent_alignment_does_not_replace_single_lane_or_unshared_choices() {
        let policy = test_policy();
        let path = PathBuf::from("/test/concurrent-width-policy.gguf");
        let make = |accepted: usize, alignment: WindowAlignment| {
            let mut blocks = AdaptiveBlocks::new(
                path.clone(),
                SpeculativeCostDomain::LocalSerial,
                Arc::clone(&policy),
                load(1, 0),
                false,
                alignment,
                DraftExecutionMode::InBand,
            );
            for rows in [3, 5, 7] {
                blocks.record(
                    DraftOutcome::new(nz(rows - 1), accepted.min(rows - 1)).unwrap(),
                    20_000.0 + rows as f64 * 4_000.0,
                    2_000.0,
                );
            }
            blocks.update_load(load(2, 1));
            for rows in [3, 5, 7] {
                blocks.record(
                    DraftOutcome::new(nz(rows - 1), accepted.min(rows - 1)).unwrap(),
                    20_000.0 + rows as f64 * 4_000.0,
                    2_000.0,
                );
            }
            blocks.update_load(load(1, 0));
            for _ in 0..2 {
                let mut guard = policy.lock().unwrap();
                blocks
                    .session
                    .record_serial_compute(&mut guard, load(1, 0), 30_000.0);
                blocks
                    .session
                    .record_serial_compute(&mut guard, load(2, 1), 30_000.0);
            }
            blocks.update_load(load(1, 0));
            for _ in 0..7 {
                for rows in [3, 5, 7] {
                    blocks.record(
                        DraftOutcome::new(nz(rows - 1), accepted.min(rows - 1)).unwrap(),
                        20_000.0 + rows as f64 * 4_000.0,
                        2_000.0,
                    );
                }
            }
            blocks
        };
        let mut good = make(6, WindowAlignment::CohortAligned);
        let mut poor = make(0, WindowAlignment::CohortAligned);
        assert_ne!(good.next_drafts(6), poor.next_drafts(6));
        good.update_load(load(2, 1));
        poor.update_load(load(2, 1));
        assert_eq!(good.next_drafts(6), poor.next_drafts(6));
        assert_eq!(poor.next_drafts(2), BlockChoice::Draft(nz(2)));
        let mut good_unshared = make(6, WindowAlignment::Independent);
        let mut poor_unshared = make(0, WindowAlignment::Independent);
        good_unshared.update_load(load(2, 1));
        poor_unshared.update_load(load(2, 1));
        assert_ne!(good_unshared.next_drafts(6), poor_unshared.next_drafts(6));
    }

    #[test]
    fn serial_choices_pause_drafting_until_a_probe_is_due() {
        let policy = test_policy();
        let mut blocks = AdaptiveBlocks::new(
            PathBuf::from("/test/serial-pause-draft.gguf"),
            SpeculativeCostDomain::LocalSerial,
            Arc::clone(&policy),
            load(1, 0),
            false,
            WindowAlignment::Independent,
            DraftExecutionMode::InBand,
        );
        for rows in [3, 5, 3, 5] {
            blocks.record(DraftOutcome::new(nz(rows - 1), 0).unwrap(), 90_000.0, 0.0);
        }
        {
            let mut guard = policy.lock().unwrap();
            blocks
                .session
                .record_serial_compute(&mut guard, load(1, 0), 10_000.0);
            blocks
                .session
                .record_serial_compute(&mut guard, load(1, 0), 10_000.0);
        }

        let interval = ADAPTIVE_PROBE_INTERVAL as usize;
        let mut chosen = Vec::new();
        for _ in 0..interval {
            chosen.push((blocks.next_drafts(4), blocks.drafting_paused()));
        }

        let serial = interval - 1;
        assert!(
            chosen[..serial - 1]
                .iter()
                .all(|&step| step == (BlockChoice::SerialDecode, true))
        );
        assert_eq!(chosen[serial - 1], (BlockChoice::SerialDecode, false));
        assert_eq!(
            chosen[serial],
            (BlockChoice::Draft(nz(ADAPTIVE_PROBE_DRAFTS)), false)
        );
    }

    #[test]
    fn serial_probes_alternate_short_and_full_blocks() {
        let policy = test_policy();
        let mut blocks = AdaptiveBlocks::new(
            PathBuf::from("/test/serial-probe-lengths.gguf"),
            SpeculativeCostDomain::LocalSerial,
            Arc::clone(&policy),
            load(1, 0),
            false,
            WindowAlignment::Independent,
            DraftExecutionMode::InBand,
        );
        for rows in [3, 5, 3, 5] {
            blocks.record(DraftOutcome::new(nz(rows - 1), 0).unwrap(), 90_000.0, 0.0);
        }
        {
            let mut guard = policy.lock().unwrap();
            blocks
                .session
                .record_serial_compute(&mut guard, load(1, 0), 10_000.0);
            blocks
                .session
                .record_serial_compute(&mut guard, load(1, 0), 10_000.0);
        }

        let interval = ADAPTIVE_PROBE_INTERVAL as usize;
        let probes: Vec<usize> = (0..4 * interval)
            .filter_map(|_| blocks.next_drafts(7).draft_tokens().map(NonZeroUsize::get))
            .collect();
        assert_eq!(probes, [ADAPTIVE_PROBE_DRAFTS, 7, ADAPTIVE_PROBE_DRAFTS, 7]);
    }

    #[test]
    fn block_limit_leaves_the_last_token_to_a_serial_step() {
        assert_eq!(dflash_block_limit(15, 100), 15);
        assert_eq!(dflash_block_limit(15, 4), 3);
        assert_eq!(dflash_block_limit(15, 1), 0);
        assert_eq!(dflash_block_limit(15, 0), 0);
    }

    #[test]
    fn blocks_fit_the_target_batch_with_the_anchor() {
        let state = |max_draft_tokens| DFlashDecodeState {
            max_draft_tokens,
            draft_mode: DraftExecutionMode::InBand,
            backoff: DFlashBackoff::default(),
            adaptive: None,
            speculating_guard: None,
            off_primary_guard: None,
            verify_channel: SpeculativeSessionChannel::new(),
            pending_off_primary: None,
            last_overlap_waves: None,
            capture_mode_sent: DFlashCaptureState::Active,
            stats: InferenceSpeculativeStats::default(),
        };

        let capped = state(15).capped_to_batch(8).expect("seven drafts fit");
        assert_eq!(capped.max_draft_tokens, 7);
        let uncapped = state(15).capped_to_batch(2048).expect("block fits");
        assert_eq!(uncapped.max_draft_tokens, 15);
        assert!(state(15).capped_to_batch(1).is_none());
    }

    #[test]
    fn cohort_pure_serial_baseline_ignores_staggered_single_lane_probes() {
        let policy = test_policy();
        let path = PathBuf::from("/test/cohort-pure-serial.gguf");
        let bucket = skippy_scheduler::SpeculativeBucketKey::new(
            SpeculativeModelKey::new(path.clone()),
            SpeculativeCostDomain::OffPrimaryWave,
            nz(4),
        );
        let mut blocks = AdaptiveBlocks::new(
            path,
            SpeculativeCostDomain::OffPrimaryWave,
            Arc::clone(&policy),
            load(4, 0),
            true,
            WindowAlignment::CohortAligned,
            DraftExecutionMode::OffPrimary,
        );

        blocks.serial_started = Some(Instant::now());
        blocks.finish_serial_compute(load(4, 0), 1, 5_000.0);
        assert!(blocks.serial_started.is_none());
        assert!(
            !policy
                .lock()
                .unwrap()
                .cost_for_bucket(&bucket)
                .is_some_and(skippy_scheduler::BlockCost::serial_measured),
            "1-lane probe must not enter lanes=4 serial baseline"
        );

        for _ in 0..4 {
            blocks.serial_started = Some(Instant::now());
            blocks.finish_serial_compute(load(4, 0), 4, 250.0);
        }
        assert!(
            policy
                .lock()
                .unwrap()
                .cost_for_bucket(&bucket)
                .is_some_and(skippy_scheduler::BlockCost::serial_measured),
            "cohort-pure batch_size=4 samples should measure lanes=4 serial baseline"
        );
    }

    #[test]
    fn paused_capture_gating_and_full_cycle_cost_wiring() {
        let policy = test_policy();
        let path = PathBuf::from("/test/paused-capture-cycle-costs.gguf");
        let bucket = skippy_scheduler::SpeculativeBucketKey::new(
            SpeculativeModelKey::new(path.clone()),
            SpeculativeCostDomain::OffPrimaryWave,
            nz(2),
        );
        let mut blocks = AdaptiveBlocks::new(
            path,
            SpeculativeCostDomain::OffPrimaryWave,
            Arc::clone(&policy),
            load(2, 0),
            true,
            WindowAlignment::CohortAligned,
            DraftExecutionMode::OffPrimary,
        );
        blocks.set_cycle_context(Some(OffPrimaryCycleContext {
            effective_model_slots: nz(2),
            overlap_waves: nz(2),
            batch_lanes: nz(1),
        }));
        for rows in [3, 5, 3, 5] {
            blocks.record_at_load(
                load(2, 0),
                DraftOutcome::new(nz(rows - 1), 0).unwrap(),
                90_000.0,
                1_500.0,
                SpeculativeCycleCosts::new(400.0, 200.0, 300.0, 100.0).unwrap(),
            );
        }
        for _ in 0..4 {
            blocks.serial_started = Some(Instant::now());
            blocks.finish_serial_compute(load(2, 0), 2, 10_000.0);
        }

        let guard = policy.lock().unwrap();
        let cost = guard.cost_for_bucket(&bucket).expect("bucket recorded");
        assert!((cost.off_primary_queue_micros() - 400.0).abs() < 1e-6);
        assert!((cost.head_project_micros() - 200.0).abs() < 1e-6);
        assert!((cost.coalesce_wait_micros() - 300.0).abs() < 1e-6);
        assert!((cost.repair_micros() - 100.0).abs() < 1e-6);
        drop(guard);

        let mut state = DFlashDecodeState {
            max_draft_tokens: 4,
            draft_mode: DraftExecutionMode::OffPrimary,
            backoff: DFlashBackoff::default(),
            adaptive: Some(blocks),
            speculating_guard: None,
            off_primary_guard: None,
            verify_channel: SpeculativeSessionChannel::new(),
            pending_off_primary: None,
            last_overlap_waves: None,
            capture_mode_sent: DFlashCaptureState::Active,
            stats: InferenceSpeculativeStats::default(),
        };

        assert_eq!(
            state.adaptive.as_mut().unwrap().next_drafts(4),
            BlockChoice::SerialDecode
        );
        assert!(state.adaptive.as_ref().unwrap().drafting_paused());
        assert!(state.adaptive.as_ref().unwrap().pause_token().is_some());
        assert!(matches!(
            state.take_capture_mode_update(),
            Some(CaptureModeUpdate::Suspend(_))
        ));
        assert!(state.take_capture_mode_update().is_none());

        let pre_probe_step = ADAPTIVE_PROBE_INTERVAL as usize - 1;
        for _ in 1..pre_probe_step {
            assert_eq!(
                state.adaptive.as_mut().unwrap().next_drafts(4),
                BlockChoice::SerialDecode
            );
        }
        assert!(!state.adaptive.as_ref().unwrap().drafting_paused());
        assert!(state.adaptive.as_ref().unwrap().pause_token().is_none());
        assert!(matches!(
            state.take_capture_mode_update(),
            Some(CaptureModeUpdate::Active)
        ));
    }

    #[test]
    fn spontaneous_load_change_unpause_forces_one_active_recapture_step() {
        let policy = test_policy();
        let path = PathBuf::from("/test/spontaneous-unpause.gguf");
        let high_load = SpeculativeLoad::new(nz(4), 0);
        let low_load = SpeculativeLoad::new(nz(1), 0);
        let mut blocks = AdaptiveBlocks::new(
            path,
            SpeculativeCostDomain::OffPrimaryWave,
            Arc::clone(&policy),
            high_load,
            true,
            WindowAlignment::CohortAligned,
            DraftExecutionMode::OffPrimary,
        );
        for rows in [3, 5, 3, 5] {
            blocks.record_at_load(
                high_load,
                DraftOutcome::new(nz(rows - 1), 0).unwrap(),
                90_000.0,
                2_000.0,
                SpeculativeCycleCosts::ZERO,
            );
        }
        for _ in 0..4 {
            blocks.serial_started = Some(Instant::now());
            blocks.finish_serial_compute(high_load, 4, 1_000.0);
        }

        let mut state = DFlashDecodeState {
            max_draft_tokens: 4,
            draft_mode: DraftExecutionMode::OffPrimary,
            backoff: DFlashBackoff::default(),
            adaptive: Some(blocks),
            speculating_guard: None,
            off_primary_guard: None,
            verify_channel: SpeculativeSessionChannel::new(),
            pending_off_primary: None,
            last_overlap_waves: None,
            capture_mode_sent: DFlashCaptureState::Active,
            stats: InferenceSpeculativeStats::default(),
        };

        assert_eq!(state.choose_span_draft_limit(high_load, 10, None), 0);
        assert!(state.adaptive.as_ref().unwrap().drafting_paused());
        assert!(matches!(
            state.take_capture_mode_update(),
            Some(CaptureModeUpdate::Suspend(_))
        ));
        assert_eq!(
            state.capture_mode_sent,
            DFlashCaptureState::SuspendedClearDraftKv
        );

        // Load drop spontaneously clears `paused`, but the first token must
        // decode serially under Active capture to recapture draft KV features.
        assert_eq!(
            state.choose_span_draft_limit(low_load, 9, None),
            0,
            "spontaneous unpause must force one Active serial recapture step"
        );
        assert!(!state.adaptive.as_ref().unwrap().drafting_paused());
        assert!(matches!(
            state.take_capture_mode_update(),
            Some(CaptureModeUpdate::Active)
        ));
        assert_eq!(state.capture_mode_sent, DFlashCaptureState::Active);

        // Following the single Active recapture decode, drafting resumes.
        assert!(state.choose_span_draft_limit(low_load, 8, None) > 0);
    }

    fn serial_run(backoff: &mut DFlashBackoff) -> usize {
        std::iter::from_fn(|| backoff.take_serial_token().then_some(())).count()
    }

    #[test]
    fn missed_windows_back_off_longer_until_a_draft_lands() {
        let mut backoff = DFlashBackoff::default();
        backoff.record_window(0);
        assert_eq!(serial_run(&mut backoff), 0, "one miss is tolerated");

        backoff.record_window(0);
        assert_eq!(serial_run(&mut backoff), 4);
        backoff.record_window(0);
        assert_eq!(serial_run(&mut backoff), 8);
        for _ in 0..10 {
            backoff.record_window(0);
        }
        assert_eq!(serial_run(&mut backoff), MAX_BACKOFF_TOKENS);

        backoff.record_window(3);
        backoff.record_window(0);
        assert_eq!(
            serial_run(&mut backoff),
            0,
            "acceptance resets the back-off"
        );
        backoff.record_window(0);
        assert_eq!(serial_run(&mut backoff), 4);
    }

    fn execution(accepted: usize, rejected: bool, reached_stop: bool) -> LinearProposalExecution {
        LinearProposalExecution {
            decision: NativeMtpVerifyWindowDecision {
                accepted_proposal_tokens: accepted,
                commit_count: accepted + 1,
                rejected,
            },
            predictions: Vec::new(),
            committed_tokens: Vec::new(),
            reached_stop,
            position_after_verification: 0,
            canonical_position: 0,
            verification_elapsed_us: 2_000,
            repair_elapsed_us: 0,
            runtime_lock_wait_us: 0,
            runtime_lock_hold_us: 0,
            verify_share_us: 0,
            head_project_us: 0,
            coalesce_wait_us: 0,
            finish_repair_us: 0,
            overlap_waves: None,
            piggybacked_off_primary: None,
            runtime_lock_acquires: 1,
        }
    }

    #[test]
    fn windows_record_acceptance_and_rejection_shape() {
        let mut stats = InferenceSpeculativeStats::default();

        record_window(&mut stats, 8, 9, &execution(8, false, false));
        record_window(&mut stats, 8, 9, &execution(3, true, false));

        assert_eq!(stats.windows, 2);
        assert_eq!(stats.draft_tokens, 16);
        assert_eq!(stats.accepted_tokens, 11);
        assert_eq!(stats.rejected_tokens, 5);
        assert_eq!(stats.full_accept_windows, 1);
        assert_eq!(stats.rejected_windows, 1);
        assert_eq!(stats.first_reject_position_sum, 3);
        assert_eq!(stats.primary_verify_tokens, 18);
        assert!((stats.primary_verify_elapsed_ms - 4.0).abs() < f64::EPSILON);
    }

    #[test]
    fn modelless_runtime_reports_in_band_draft_for_missing_session() {
        let runtime = crate::runtime_state::RuntimeState::new_modelless_for_test(2);
        assert_eq!(
            runtime.dflash_execution_mode("missing"),
            DraftExecutionMode::InBand
        );
    }

    #[test]
    fn adaptive_blocks_partition_domains_without_path_suffixes() {
        let policy = test_policy();
        let path = PathBuf::from("/test/domain-isolation.gguf");
        let off_primary = AdaptiveBlocks::for_local(
            path.clone(),
            Arc::clone(&policy),
            load(1, 0),
            DraftExecutionMode::OffPrimary,
            SharedVerifyPolicy::Enabled,
            SharedDraftPolicy::Enabled,
        );
        let in_band_shared = AdaptiveBlocks::for_local(
            path.clone(),
            Arc::clone(&policy),
            load(1, 0),
            DraftExecutionMode::InBand,
            SharedVerifyPolicy::Enabled,
            SharedDraftPolicy::Enabled,
        );
        let in_band_serial = AdaptiveBlocks::for_local(
            path.clone(),
            Arc::clone(&policy),
            load(1, 0),
            DraftExecutionMode::InBand,
            SharedVerifyPolicy::Enabled,
            SharedDraftPolicy::Disabled,
        );
        assert_eq!(
            off_primary.session.domain(),
            SpeculativeCostDomain::OffPrimaryWave
        );
        assert_eq!(
            in_band_shared.session.domain(),
            SpeculativeCostDomain::SharedInBand
        );
        assert_eq!(
            in_band_serial.session.domain(),
            SpeculativeCostDomain::LocalSerial
        );
        assert_eq!(
            off_primary.session.bucket_key().model.as_path(),
            path.as_path()
        );
        let split =
            AdaptiveBlocks::for_split(&path, Arc::clone(&policy), AdaptiveBlockMode::Adaptive)
                .expect("adaptive enabled");
        assert_eq!(
            split.session.domain(),
            SpeculativeCostDomain::SplitStageZero
        );
        assert_eq!(split.session.bucket_key().model.as_path(), path.as_path());
        assert!(AdaptiveBlocks::for_split(&path, policy, AdaptiveBlockMode::FixedMax).is_none());
    }

    #[test]
    fn fixed_mode_backoff_keeps_capture_unpaused_to_preserve_draft_kv() {
        let mut state = DFlashDecodeState {
            max_draft_tokens: 4,
            draft_mode: DraftExecutionMode::OffPrimary,
            backoff: DFlashBackoff::default(),
            adaptive: None,
            speculating_guard: None,
            off_primary_guard: None,
            verify_channel: SpeculativeSessionChannel::new(),
            pending_off_primary: None,
            last_overlap_waves: None,
            capture_mode_sent: DFlashCaptureState::Active,
            stats: InferenceSpeculativeStats::default(),
        };

        assert!(state.take_capture_mode_update().is_none());
        for _ in 0..MISS_LIMIT {
            state.backoff.record_window(0);
        }
        assert_eq!(state.backoff.serial_tokens_remaining, FIRST_BACKOFF_TOKENS);

        for _ in 0..FIRST_BACKOFF_TOKENS {
            assert!(state.backoff.take_serial_token());
            assert!(
                state.take_capture_mode_update().is_none(),
                "fixed-mode backoff must keep capture active so DFlash KV prefix is preserved"
            );
        }
        assert_eq!(state.backoff.serial_tokens_remaining, 0);
        assert!(state.take_capture_mode_update().is_none());
        assert!(!state.backoff.take_serial_token());
    }
}
