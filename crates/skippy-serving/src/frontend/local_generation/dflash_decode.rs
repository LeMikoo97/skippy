//! DFlash block speculation for single-node decode.
//!
//! The DFlash draft attached to the target model drafts a whole block from the
//! target hidden states captured on every target decode. The block then runs
//! through the linear-proposal verifier: one batched target forward, commit
//! through the first mismatch, then trim or retire the speculative suffix.

use std::path::{Path, PathBuf};
use std::time::Instant;

use skippy_inference_api::{InferenceError, InferenceResult};

use crate::frontend::generation::{LocalGeneration, StageOpenAiBackend, TokenControl};
use crate::frontend::iteration_scheduler::{IterationScheduler, PendingRuntime};
use crate::frontend::linear_proposal::{LinearProposalExecution, LinearProposalExecutionParams};
use crate::frontend::speculative::InferenceSpeculativeStats;
use crate::frontend::util::openai_backend_error;
use crate::runtime_state::RuntimeState;

use super::dflash_block_size::{
    Acceptance, BlockCost, WindowSizing, adaptive_enabled, choose_block, record_shared,
    record_shared_serial, shared_model, window_sizing,
};
use super::dflash_verify_rows::AdaptiveRows;
use super::token_generation::DecodeState;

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

/// Serial tokens decoded before an adaptive request that chose serial decoding
/// probes with a block again, so a change in the text can be noticed.
/// Probes alternate between a short block and the longest allowed one: short
/// probes are cheap where rows are expensive, and long ones measure the
/// acceptance of later positions, which short probes never reach. Without
/// them a request that starts serial from pessimistic shared estimates can
/// stay serial for hundreds of tokens even where long blocks pay.
const ADAPTIVE_PROBE_INTERVAL: usize = 16;
const ADAPTIVE_PROBE_DRAFTS: usize = 2;

/// Whether the next block is drafted while the tokens just decoded are handed
/// to the caller, instead of after. On by default only for a draft that
/// reports its confidence in each token (a DFlash2 selector), whose windows
/// are sized after drafting. `SKIPPY_DFLASH_DRAFT_OVERLAP=0` drafts each
/// block at the start of its own step, and `=1` overlaps for every draft
/// whose windows are sized after drafting.
fn draft_overlap(reports_confidences: bool) -> bool {
    static SETTING: std::sync::OnceLock<Option<String>> = std::sync::OnceLock::new();
    draft_overlap_by(
        SETTING
            .get_or_init(|| std::env::var("SKIPPY_DFLASH_DRAFT_OVERLAP").ok())
            .as_deref(),
        reports_confidences,
    )
}

fn draft_overlap_by(setting: Option<&str>, reports_confidences: bool) -> bool {
    match setting {
        Some("0") => false,
        Some("1") => true,
        _ => reports_confidences,
    }
}

/// A block queued to draft while the step before it emits its tokens.
/// Dropping it unread, because its decision went stale or its request ended,
/// skips the draft when it has not started yet. One that already ran is
/// harmless: it only cut the draft back to its anchor, which a later rewind
/// of the target or the next proposal cuts back further, and the scheduler
/// runs it before anything queued after it, the session's release included.
struct QueuedBlock {
    pending: Option<PendingRuntime<Option<skippy_runtime::DFlashProposal>>>,
    abandoned: std::sync::Arc<std::sync::atomic::AtomicBool>,
}

impl QueuedBlock {
    fn start(
        scheduler: &IterationScheduler,
        propose: impl FnOnce(
            &mut RuntimeState,
        ) -> InferenceResult<Option<skippy_runtime::DFlashProposal>>
        + Send
        + 'static,
    ) -> InferenceResult<Self> {
        let abandoned = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
        let skip = std::sync::Arc::clone(&abandoned);
        let pending = scheduler.start_runtime("dflash-propose", move |runtime| {
            if skip.load(std::sync::atomic::Ordering::Acquire) {
                return Ok(None);
            }
            propose(runtime)
        })?;
        Ok(Self {
            pending: Some(pending),
            abandoned,
        })
    }

    fn wait(mut self) -> InferenceResult<Option<skippy_runtime::DFlashProposal>> {
        self.pending.take().map_or(Ok(None), PendingRuntime::wait)
    }
}

impl Drop for QueuedBlock {
    fn drop(&mut self) {
        self.abandoned
            .store(true, std::sync::atomic::Ordering::Release);
    }
}

/// The block that follows a verify window, drafted beside its emit: its
/// anchor is the window's last committed token, and the request will have
/// decoded `decoded_before` plus the committed tokens. `None` when the window
/// commits nothing. Every row the window verified past that token was
/// rejected, and sits at or after the anchor's position, which is where the
/// draft drops its rows before it drafts.
fn block_after_window(
    predictions: &[i32],
    decision: &crate::frontend::NativeMtpVerifyWindowDecision,
    decoded_before: usize,
) -> Option<(i32, usize)> {
    let last = decision.commit_count.checked_sub(1)?;
    let anchor = *predictions.get(last)?;
    Some((anchor, decoded_before + decision.commit_count))
}

/// The draft decision for the step that starts at `anchor`, taken while the
/// step before it emitted its tokens, and the block if one was started.
struct NextDraft {
    anchor: i32,
    position: u64,
    limit: usize,
    started: Instant,
    /// Time the tokens of the step before took to emit, when it measured it.
    emit_micros: Option<f64>,
    /// `None` when the step decodes plainly.
    block: Option<QueuedBlock>,
}

impl NextDraft {
    /// Whether this decision was taken for the step about to run.
    fn is_for(&self, anchor: i32, position: u64, limit: usize) -> bool {
        self.anchor == anchor && self.position == position && self.limit == limit
    }
}

/// Request-local DFlash bounds and counters.
pub(super) struct DFlashDecodeState {
    max_draft_tokens: usize,
    next_draft: Option<NextDraft>,
    backoff: DFlashBackoff,
    adaptive: Option<AdaptiveBlocks>,
    /// Sizes each window after its block is drafted. Never set together with
    /// `adaptive`, which sizes the block before drafting it.
    rows: Option<AdaptiveRows>,
    /// Drafts the next block while a step emits; see [`draft_overlap`].
    overlap: bool,
    pub(super) stats: InferenceSpeculativeStats,
}

/// Per-request state for block lengths chosen from measured cost.
pub(in crate::frontend) struct AdaptiveBlocks {
    draft_model_path: PathBuf,
    cost: BlockCost,
    acceptance: Acceptance,
    windows: u64,
    serial_since_probe: usize,
    probes: u64,
    /// Set when this token was left to a serial step, so the next call can
    /// time it.
    serial_started: Option<Instant>,
    /// Measured costs chose serial decoding and the next probe is not due.
    paused: bool,
}

impl AdaptiveBlocks {
    fn new(draft_model_path: PathBuf) -> Self {
        let shared = shared_model(&draft_model_path);
        Self {
            draft_model_path,
            cost: shared.cost,
            acceptance: shared.acceptance.capped(),
            windows: 0,
            serial_since_probe: 0,
            probes: 0,
            serial_started: None,
            paused: false,
        }
    }

    /// Block lengths for stage 0 of a split DFlash target, or `None` when
    /// adaptive sizing is off. Costs there include the hops between stages,
    /// so they are learned apart from the same draft serving one node.
    pub(in crate::frontend) fn for_split(draft_model_path: &Path) -> Option<Self> {
        let mut key = draft_model_path.as_os_str().to_owned();
        key.push("#split");
        adaptive_enabled().then(|| Self::new(PathBuf::from(key)))
    }

    /// Times the serial step that ran since the previous call, if one did.
    pub(in crate::frontend) fn finish_serial_step(&mut self) {
        let Some(started) = self.serial_started.take() else {
            return;
        };
        let micros = started.elapsed().as_secs_f64() * 1_000_000.0;
        self.cost.observe_serial(micros);
        record_shared_serial(&self.draft_model_path, micros);
    }

    /// Drafts for the next window, or 0 to decode this token serially.
    pub(in crate::frontend) fn next_drafts(&mut self, limit: usize) -> usize {
        let drafts = self.choose_drafts(limit);
        if drafts == 0 {
            self.serial_started = Some(Instant::now());
        }
        drafts
    }

    /// Whether the next step will decode serially too unless costs change,
    /// so no draft needs to be ready for it.
    pub(in crate::frontend) fn drafting_paused(&self) -> bool {
        self.paused
    }

    fn choose_drafts(&mut self, limit: usize) -> usize {
        self.paused = false;
        // Measure plain steps once a window has run, so serial decoding is
        // weighed against a measured cost.
        if self.windows > 0 && !self.cost.serial_measured() {
            return 0;
        }
        let chosen = choose_block(&self.cost, &self.acceptance, limit, self.windows);
        if chosen > 0 {
            self.serial_since_probe = 0;
            return chosen;
        }
        self.serial_since_probe += 1;
        if self.serial_since_probe < ADAPTIVE_PROBE_INTERVAL {
            self.paused = self.serial_since_probe + 1 < ADAPTIVE_PROBE_INTERVAL;
            return 0;
        }
        self.serial_since_probe = 0;
        self.probes += 1;
        if self.probes.is_multiple_of(2) {
            limit
        } else {
            ADAPTIVE_PROBE_DRAFTS.min(limit)
        }
    }

    pub(in crate::frontend) fn record(
        &mut self,
        verify_rows: usize,
        verify_micros: f64,
        draft_micros: f64,
        drafts: usize,
        accepted: usize,
    ) {
        self.windows += 1;
        self.cost.observe_verify(verify_rows, verify_micros);
        self.cost.observe_draft(draft_micros);
        self.acceptance.observe(drafts, accepted);
        record_shared(
            &self.draft_model_path,
            verify_rows,
            verify_micros,
            draft_micros,
            drafts,
            accepted,
        );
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
    /// DFlash commits by token equality against rows the native verifier
    /// samples in causal order, stopping at the first mismatch, which keeps
    /// greedy and stochastic sampling exact. `speculation_admitted` excludes
    /// logprobs requests, whose rows past a rejection would not line up, and
    /// generation hooks need serial steps.
    fn for_request(
        request: &LocalGeneration<'_>,
        speculation_admitted: bool,
        generation_hooks_active: bool,
    ) -> Option<Self> {
        let dflash = request.speculative.dflash.as_ref()?;
        (speculation_admitted && !generation_hooks_active).then(|| Self {
            max_draft_tokens: dflash.max_draft_tokens.unwrap_or(usize::MAX),
            next_draft: None,
            backoff: DFlashBackoff::default(),
            adaptive: None,
            rows: None,
            overlap: false,
            stats: InferenceSpeculativeStats::default(),
        })
    }

    /// Chooses how windows are sized, and whether blocks are drafted beside
    /// the emit, for the attached draft. The defaults that size windows
    /// after drafting and overlap the draft apply only to a draft that
    /// reports its confidence in each token; every other draft keeps block
    /// lengths chosen before drafting, with no overlap, unless the settings
    /// ask otherwise.
    fn for_draft(
        mut self,
        sizing: WindowSizing,
        overlap: bool,
        draft_model_path: &std::path::Path,
    ) -> Self {
        self.adaptive = (sizing == WindowSizing::BlockLength)
            .then(|| AdaptiveBlocks::new(draft_model_path.to_path_buf()));
        self.rows = (sizing == WindowSizing::VerifyRows)
            .then(|| AdaptiveRows::new(draft_model_path.to_path_buf()));
        self.overlap = overlap && self.rows.is_some();
        self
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
        let Some(dflash) =
            DFlashDecodeState::for_request(request, speculation_admitted, generation_hooks_active)
        else {
            return Ok(None);
        };
        let scheduler_session_id = session_id.to_string();
        let (batch_size, reports_confidences) =
            self.iteration_scheduler
                .execute_runtime("dflash-admission", move |runtime| {
                    let batch_size = runtime
                        .admit_session_batch_size(&scheduler_session_id)
                        .map_err(openai_backend_error)?;
                    Ok((batch_size, runtime.dflash_reports_confidences()))
                })?;
        let draft_model_path = request
            .speculative
            .dflash
            .as_ref()
            .map(|dflash| dflash.draft_model_path.as_path())
            .unwrap_or(std::path::Path::new(""));
        Ok(dflash
            .for_draft(
                window_sizing(reports_confidences),
                draft_overlap(reports_confidences),
                draft_model_path,
            )
            .capped_to_batch(batch_size))
    }

    /// Decides, as soon as a step has its tokens, whether the step after it
    /// drafts, and starts that block so it runs while the tokens are emitted.
    /// `anchor` is the last token the step commits and `decoded_tokens` the
    /// request's count with it. Does nothing unless the request weighs
    /// drafting block by block: other requests decide at the start of a step.
    fn decide_next_dflash_draft(
        &self,
        request: &LocalGeneration<'_>,
        session_id: &str,
        dflash: Option<&mut DFlashDecodeState>,
        anchor: i32,
        decoded_tokens: usize,
    ) {
        let Some(dflash) = dflash else {
            return;
        };
        dflash.next_draft = None;
        if !dflash.overlap {
            return;
        }
        let Some(rows) = dflash.rows.as_mut().filter(|rows| rows.weighs_blocks()) else {
            return;
        };
        let remaining = (request.max_tokens as usize).saturating_sub(decoded_tokens);
        let limit = dflash_block_limit(dflash.max_draft_tokens, remaining);
        let Some(position) = request
            .prompt_token_ids
            .len()
            .saturating_sub(1)
            .checked_add(decoded_tokens)
            .and_then(|position| u64::try_from(position).ok())
            .filter(|_| limit > 0)
        else {
            return;
        };
        let started = Instant::now();
        let block = if rows.wants_draft() {
            let owned_session_id = session_id.to_string();
            // The target may still hold rows past the anchor that the step
            // is about to trim; the draft drops its copies of them first.
            // A session already released is not active, so a block that
            // outlives its request fails here and touches no lane.
            match QueuedBlock::start(&self.iteration_scheduler, move |runtime| {
                runtime
                    .dflash_propose_at(&owned_session_id, anchor, position, limit)
                    .map_err(openai_backend_error)
            }) {
                Ok(block) => Some(block),
                // The step that follows decides again and reports the error.
                Err(_) => return,
            }
        } else {
            None
        };
        dflash.next_draft = Some(NextDraft {
            anchor,
            position,
            limit,
            started,
            emit_micros: None,
            block,
        });
    }

    /// The plain-step form of [`Self::decide_next_dflash_draft`]: called with
    /// the token a plain step decoded, before it is emitted.
    pub(super) fn decide_dflash_draft_after_plain_step(
        &self,
        request: &LocalGeneration<'_>,
        session_id: &str,
        state: &mut DecodeState,
    ) {
        let (anchor, decoded_tokens) = (state.current, state.decoded_tokens);
        self.decide_next_dflash_draft(
            request,
            session_id,
            state.dflash.as_mut(),
            anchor,
            decoded_tokens,
        );
    }

    /// The block for a step anchored at `anchor`, and the time it held the
    /// request up: the one `decided` started, or else one drafted now.
    fn dflash_block(
        &self,
        session_id: &str,
        anchor: i32,
        limit: usize,
        decided: Option<NextDraft>,
    ) -> InferenceResult<(Option<skippy_runtime::DFlashProposal>, f64)> {
        let started = Instant::now();
        if let Some(next) = decided
            && let Some(block) = next.block
        {
            // The block ran beside the emit: only the rest of it held this
            // request up.
            let emit_micros = next
                .emit_micros
                .unwrap_or_else(|| next.started.elapsed().as_secs_f64() * 1_000_000.0);
            let proposal = block.wait()?;
            let compute_micros = proposal
                .as_ref()
                .map_or(0.0, |proposal| proposal.proposal_compute_us as f64);
            return Ok((proposal, (compute_micros - emit_micros).max(0.0)));
        }
        let owned_session_id = session_id.to_string();
        let proposal =
            self.iteration_scheduler
                .execute_runtime("dflash-propose", move |runtime| {
                    runtime
                        .dflash_propose(&owned_session_id, anchor, limit)
                        .map_err(openai_backend_error)
                })?;
        Ok((proposal, started.elapsed().as_secs_f64() * 1_000_000.0))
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
        let Some(dflash) = state.dflash.as_mut() else {
            return Ok(DFlashSpanProgress::NotUsed);
        };
        if let Some(adaptive) = dflash.adaptive.as_mut() {
            adaptive.finish_serial_step();
        }
        if let Some(rows) = dflash.rows.as_mut() {
            rows.begin_cycle(state.decoded_tokens);
        }
        // The adaptive choosers already weigh misses against serial steps.
        if dflash.adaptive.is_none() && dflash.rows.is_none() && dflash.backoff.take_serial_token()
        {
            return Ok(DFlashSpanProgress::NotUsed);
        }
        let max_draft_tokens = dflash.max_draft_tokens;
        let remaining = (request.max_tokens as usize).saturating_sub(state.decoded_tokens);
        let mut limit = dflash_block_limit(max_draft_tokens, remaining);
        if let Some(adaptive) = dflash.adaptive.as_mut() {
            limit = adaptive.next_drafts(limit);
        }
        // Prefill leaves the final prompt token undecoded; see the linear
        // proposal path for the shared position contract.
        let base_position = request
            .prompt_token_ids
            .len()
            .saturating_sub(1)
            .checked_add(state.decoded_tokens)
            .and_then(|position| u64::try_from(position).ok())
            .ok_or_else(|| InferenceError::backend("DFlash base position overflow"))?;
        // The step before may have decided this one already, and started its
        // block. A decision for another anchor is stale: its block is left
        // to finish unread.
        let decided = dflash
            .next_draft
            .take()
            .filter(|next| next.is_for(state.current, base_position, limit));
        let wants_draft = match &decided {
            Some(next) => next.block.is_some(),
            None => limit > 0 && dflash.rows.as_mut().is_none_or(|rows| rows.wants_draft()),
        };
        // A block is drafted whole or not at all; its window is sized below.
        if limit == 0 || !wants_draft {
            return Ok(DFlashSpanProgress::NotUsed);
        }
        let (proposal, draft_micros) =
            self.dflash_block(session_id, state.current, limit, decided)?;
        let mut verify_drafts = None;
        if let Some(dflash) = state.dflash.as_mut() {
            dflash.stats.draft_propose_ms += draft_micros / 1_000.0;
            dflash.stats.draft_blocks += usize::from(
                proposal
                    .as_ref()
                    .is_some_and(|proposal| !proposal.tokens.is_empty()),
            );
            if let (Some(rows), Some(proposal)) = (dflash.rows.as_mut(), proposal.as_ref()) {
                rows.drafted(draft_micros);
                let chosen = rows.rows_for(&proposal.confidences, proposal.tokens.len());
                verify_drafts = Some(chosen.saturating_sub(1));
            }
        }
        let Some(mut proposal) = proposal.filter(|proposal| !proposal.tokens.is_empty()) else {
            return Ok(DFlashSpanProgress::NotUsed);
        };
        if let Some(drafts) = verify_drafts {
            // No draft is worth a row: this token is a plain step.
            if drafts == 0 {
                return Ok(DFlashSpanProgress::NotUsed);
            }
            proposal.tokens.truncate(drafts);
            if proposal.confidences.len() > drafts {
                proposal.confidences.truncate(drafts);
            }
        }

        let mut verify_inputs = Vec::with_capacity(proposal.tokens.len() + 1);
        verify_inputs.push(state.current);
        verify_inputs.extend_from_slice(&proposal.tokens);
        let decoded_before = state.decoded_tokens;
        let Some(execution) = self.execute_local_linear_proposal_inner(
            LinearProposalExecutionParams {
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
            },
            &proposal.tokens,
            &verify_inputs,
            request.cancellation,
            &mut |predictions, decision| {
                let Some((anchor, decoded_tokens)) =
                    block_after_window(predictions, decision, decoded_before)
                else {
                    return;
                };
                self.decide_next_dflash_draft(
                    request,
                    session_id,
                    state.dflash.as_mut(),
                    anchor,
                    decoded_tokens,
                );
            },
            emit_token,
        )?
        else {
            return Ok(DFlashSpanProgress::NotUsed);
        };
        // The repair of a window whose step started the next block waits for
        // that block: its time is the draft's, already counted there.
        let mut window_micros =
            (execution.verification_elapsed_us + execution.repair_elapsed_us) as f64;
        if let Some(next) = state
            .dflash
            .as_mut()
            .and_then(|dflash| dflash.next_draft.as_mut())
        {
            next.emit_micros = Some(execution.emit_elapsed_us as f64);
            if next.block.is_some() {
                window_micros = execution.verification_elapsed_us as f64;
            }
        }
        if let Some(dflash) = state.dflash.as_mut() {
            let accepted = record_window(
                &mut dflash.stats,
                proposal.tokens.len(),
                verify_inputs.len(),
                &execution,
            );
            dflash.backoff.record_window(accepted);
            if let Some(adaptive) = dflash.adaptive.as_mut() {
                adaptive.record(
                    verify_inputs.len(),
                    (execution.verification_elapsed_us + execution.repair_elapsed_us) as f64,
                    draft_micros,
                    proposal.tokens.len(),
                    accepted,
                );
            }
            if let Some(rows) = dflash.rows.as_mut() {
                rows.verified(
                    verify_inputs.len(),
                    window_micros,
                    &proposal.confidences,
                    proposal.tokens.len(),
                    accepted,
                );
            }
        }
        apply_committed_tokens(state, &execution)?;
        if execution.reached_stop || state.decoded_tokens >= request.max_tokens as usize {
            Ok(DFlashSpanProgress::Stop)
        } else {
            Ok(DFlashSpanProgress::Continue)
        }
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
    use std::path::Path;

    #[test]
    fn serial_choices_pause_drafting_until_a_probe_is_due() {
        let mut blocks = AdaptiveBlocks::new(PathBuf::from("/test/serial-pause-draft.gguf"));
        // Verify windows that cost far more than a serial step and accept
        // nothing.
        for rows in [3, 5, 3, 5] {
            blocks.record(rows, 90_000.0, 0.0, rows - 1, 0);
        }
        blocks.cost.observe_serial(10_000.0);
        blocks.cost.observe_serial(10_000.0);

        let mut chosen = Vec::new();
        for _ in 0..ADAPTIVE_PROBE_INTERVAL {
            chosen.push((blocks.next_drafts(4), blocks.drafting_paused()));
        }

        // Serial steps keep the draft paused, except the one before the probe,
        // which asks for the draft the probe verifies.
        let serial = ADAPTIVE_PROBE_INTERVAL - 1;
        assert!(chosen[..serial - 1].iter().all(|&step| step == (0, true)));
        assert_eq!(chosen[serial - 1], (0, false));
        assert_eq!(chosen[serial], (ADAPTIVE_PROBE_DRAFTS, false));
    }

    #[test]
    fn serial_probes_alternate_short_and_full_blocks() {
        let mut blocks = AdaptiveBlocks::new(PathBuf::from("/test/serial-probe-lengths.gguf"));
        for rows in [3, 5, 3, 5] {
            blocks.record(rows, 90_000.0, 0.0, rows - 1, 0);
        }
        blocks.cost.observe_serial(10_000.0);
        blocks.cost.observe_serial(10_000.0);

        let probes: Vec<usize> = (0..4 * ADAPTIVE_PROBE_INTERVAL)
            .map(|_| blocks.next_drafts(7))
            .filter(|&drafts| drafts > 0)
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
            next_draft: None,
            backoff: DFlashBackoff::default(),
            adaptive: None,
            rows: None,
            overlap: false,
            stats: InferenceSpeculativeStats::default(),
        };

        let capped = state(15).capped_to_batch(8).expect("seven drafts fit");
        assert_eq!(capped.max_draft_tokens, 7);
        let uncapped = state(15).capped_to_batch(2048).expect("block fits");
        assert_eq!(uncapped.max_draft_tokens, 15);
        assert!(state(15).capped_to_batch(1).is_none());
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
            emit_elapsed_us: 0,
            repair_elapsed_us: 0,
            runtime_lock_wait_us: 0,
            runtime_lock_hold_us: 0,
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
    fn only_a_draft_that_scores_its_tokens_overlaps_by_default() {
        assert!(draft_overlap_by(None, true));
        assert!(!draft_overlap_by(None, false));
        assert!(!draft_overlap_by(Some("0"), true));
        assert!(draft_overlap_by(Some("1"), false));
    }

    fn admitted_state() -> DFlashDecodeState {
        DFlashDecodeState {
            max_draft_tokens: 15,
            next_draft: None,
            backoff: DFlashBackoff::default(),
            adaptive: None,
            rows: None,
            overlap: false,
            stats: InferenceSpeculativeStats::default(),
        }
    }

    #[test]
    fn a_draft_without_confidences_keeps_block_lengths_and_drafts_in_its_own_step() {
        let path = Path::new("/test/no-confidences.gguf");
        // Unset settings for a draft that reports no confidences: block
        // lengths chosen before drafting, and no block drafted beside the
        // emit, as before the row chooser.
        let state = admitted_state().for_draft(
            WindowSizing::BlockLength,
            draft_overlap_by(None, false),
            path,
        );
        assert!(state.adaptive.is_some());
        assert!(state.rows.is_none());
        assert!(!state.overlap);
        // Overlap needs windows sized after drafting; asked for on block
        // lengths, it stays off.
        let state = admitted_state().for_draft(WindowSizing::BlockLength, true, path);
        assert!(!state.overlap);
        let state = admitted_state().for_draft(WindowSizing::VerifyRows, true, path);
        assert!(state.rows.is_some() && state.adaptive.is_none() && state.overlap);
        let state = admitted_state().for_draft(WindowSizing::Fixed, false, path);
        assert!(state.rows.is_none() && state.adaptive.is_none() && !state.overlap);
    }

    #[test]
    fn the_block_after_a_rejected_suffix_starts_where_the_serial_step_would() {
        // A window at base 20 verifies [anchor, 11, 12, 13, 14]: the target
        // accepts 11 and 12, predicts 99 where the draft said 13, and the
        // rows of 13 and 14 are the rejected suffix.
        let proposal = [11, 12, 13, 14];
        let predictions = [11, 12, 99, 5, 6];
        let decision = crate::frontend::classify_native_mtp_verify_window(
            &proposal,
            &predictions,
            0,
            64,
            |_| Ok(false),
        )
        .unwrap();
        assert_eq!(decision.commit_count, 3);
        let decoded_before = 7;
        let (anchor, decoded) =
            block_after_window(&predictions, &decision, decoded_before).unwrap();
        // Overlap off, the step after the window drafts from the session
        // the window left: its last committed token, at the position after
        // the committed tokens. The block drafted beside the emit has the
        // same anchor, position and length, so it drafts the same block.
        let committed = &predictions[..decision.commit_count];
        assert_eq!(anchor, *committed.last().unwrap());
        assert_eq!(decoded, decoded_before + committed.len());
        let prompt_tokens = 14;
        let position = (prompt_tokens - 1 + decoded) as u64;
        let base = (prompt_tokens - 1 + decoded_before) as u64;
        let decided = NextDraft {
            anchor,
            position,
            limit: 8,
            started: Instant::now(),
            emit_micros: None,
            block: None,
        };
        assert!(decided.is_for(anchor, position, 8));
        // The window verified rows base..base+5; the ones the target keeps
        // end right before the anchor's position, where the draft drops its
        // rows before it drafts, so no rejected row survives into the block.
        let kept_end = base + decision.commit_count as u64;
        assert_eq!(position, kept_end);
        assert!(base + proposal.len() as u64 >= position);

        // A stop on the first committed token leaves the session at 11: the
        // decision is for a later step and is never used.
        assert!(!decided.is_for(11, base + 1, 8));
    }

    fn scheduler() -> IterationScheduler {
        let config = skippy_protocol::StageConfig::default();
        let runtime = std::sync::Arc::new(std::sync::Mutex::new(
            RuntimeState::new_modelless_for_test(1),
        ));
        let telemetry = crate::telemetry::Telemetry::new(
            None,
            1,
            config.clone(),
            crate::telemetry::TelemetryLevel::Off,
        );
        IterationScheduler::new(runtime, &config, 8, true, None, telemetry).unwrap()
    }

    /// Holds the scheduler's worker until the returned sender is used.
    fn hold_worker(scheduler: &IterationScheduler) -> std::sync::mpsc::SyncSender<()> {
        let (release, held) = std::sync::mpsc::sync_channel::<()>(1);
        let (started, running) = std::sync::mpsc::sync_channel::<()>(1);
        drop(scheduler.start_runtime("hold", move |_| {
            started.send(()).unwrap();
            held.recv().unwrap();
            Ok(())
        }));
        running.recv().unwrap();
        release
    }

    #[test]
    fn an_abandoned_block_that_has_not_started_never_drafts() {
        let scheduler = scheduler();
        let release = hold_worker(&scheduler);
        let drafted = std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let counter = std::sync::Arc::clone(&drafted);
        let block = QueuedBlock::start(&scheduler, move |_| {
            counter.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
            Ok(None)
        })
        .unwrap();
        // The request ended, or the next step was not the one decided for.
        drop(block);
        release.send(()).unwrap();
        scheduler.execute_runtime("barrier", |_| Ok(())).unwrap();
        assert_eq!(drafted.load(std::sync::atomic::Ordering::SeqCst), 0);
    }

    #[test]
    fn a_queued_block_runs_before_the_release_queued_after_it() {
        let scheduler = scheduler();
        let release = hold_worker(&scheduler);
        let order = std::sync::Arc::new(std::sync::Mutex::new(Vec::new()));
        let drafted = std::sync::Arc::clone(&order);
        let block = QueuedBlock::start(&scheduler, move |_| {
            drafted.lock().unwrap().push("propose");
            Ok(Some(skippy_runtime::DFlashProposal::default()))
        })
        .unwrap();
        let released = std::sync::Arc::clone(&order);
        let waiter = std::thread::spawn({
            let scheduler = scheduler.clone();
            move || {
                scheduler
                    .execute_runtime("local-session-drop", move |_| {
                        released.lock().unwrap().push("release");
                        Ok(())
                    })
                    .unwrap();
            }
        });
        // Let the release reach the queue behind the block.
        std::thread::sleep(std::time::Duration::from_millis(20));
        release.send(()).unwrap();
        assert_eq!(block.wait().unwrap(), Some(Default::default()));
        waiter.join().unwrap();
        assert_eq!(*order.lock().unwrap(), ["propose", "release"]);
    }

    #[test]
    fn a_block_for_a_released_session_touches_no_lane() {
        let scheduler = scheduler();
        let block = QueuedBlock::start(&scheduler, |runtime| {
            let proposal = runtime
                .dflash_propose_at("released-session", 5, 9, 4)
                .map_err(openai_backend_error);
            assert_eq!(runtime.active_session_count(), 0);
            proposal
        })
        .unwrap();
        let error = block.wait().unwrap_err();
        assert!(error.to_string().contains("not active"), "{error}");
    }
}
