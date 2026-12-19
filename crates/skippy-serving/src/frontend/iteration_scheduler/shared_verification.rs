//! Coalesces compatible speculative windows without sharing sampling state.
use std::num::NonZeroUsize;
use std::sync::atomic::{AtomicU64, Ordering};

use super::*;
use crate::runtime_state::RuntimeVerificationRequest;
use skippy_scheduler::step_plan::VerifyBatchCapability;
use skippy_scheduler::{
    DEFAULT_OFF_PRIMARY_GATHER_CAP, DraftExecutionMode, OffPrimaryDraftSnapshot,
    PrimaryDeviceActivity, PrimaryVerifyCostProfile, SingletonPolicy, SpeculativeWaveConfig,
    SpeculativeWavePlan, VerifyBatchSelection, VerifyCandidate, VerifyCohortSnapshot,
    plan_verify_gather,
};

#[cfg(test)]
pub(super) mod tests;

struct VerifiedWindow {
    proposal_tokens: Vec<i32>,
    predictions: Vec<i32>,
}
type Verified = InferenceResult<Option<VerifiedWindow>>;

/// Off-primary draft outcome awaiting commit and (when `Hidden`) batched
/// output-head projection inside [`SchedulerWorker::run_verification_batch`].
pub(crate) struct PendingDraftProjection {
    pub(crate) anchor: i32,
    pub(crate) draft: skippy_runtime::UncommittedOffPrimaryDraft,
    pub(crate) wave_lease: Option<direct_sessions::ConsumedWaveLease>,
}

/// Reusable reply channel for one speculative decode stream across verify windows.
pub(crate) struct SpeculativeSessionChannel<T> {
    next_generation: AtomicU64,
    reply: std_mpsc::SyncSender<(u64, InferenceResult<SchedulerRuntimeOutcome<Option<T>>>)>,
    result: std_mpsc::Receiver<(u64, InferenceResult<SchedulerRuntimeOutcome<Option<T>>>)>,
}

impl<T> SpeculativeSessionChannel<T> {
    pub(crate) fn new() -> Self {
        let (reply, result) = std_mpsc::sync_channel(1);
        Self {
            next_generation: AtomicU64::new(0),
            reply,
            result,
        }
    }
}

const MAX_DEFERRED_COMMANDS_IN_COALESCE: usize = 32;

/// Per-lane primary-GPU verification and output-head projection shares.
#[derive(Clone, Copy, Debug)]
pub(crate) struct VerifyBatchShare {
    pub(crate) verify_share_ms: f64,
    pub(crate) head_project_share_ms: f64,
    pub(crate) overlap_waves: Option<NonZeroUsize>,
}

/// Resolved single-lane off-primary draft body for the unshared verification fallback.
pub(crate) struct ResolvedPendingProjection {
    pub(crate) proposal_tokens: Vec<i32>,
    pub(crate) verify_inputs: Vec<i32>,
    pub(crate) head_project_ms: f64,
}

#[derive(Clone, Copy)]
pub(super) struct VerificationTiming {
    lock_started: Instant,
    hold_started: Instant,
    verify_share_ms: f64,
    head_project_share_ms: f64,
    overlap_waves: Option<NonZeroUsize>,
}

impl VerificationTiming {
    fn zero(now: Instant) -> Self {
        Self {
            lock_started: now,
            hold_started: now,
            verify_share_ms: 0.0,
            head_project_share_ms: 0.0,
            overlap_waves: None,
        }
    }
}

type DeferredReply = Box<dyn FnOnce() + Send>;
type Completion = Box<
    dyn FnOnce(
            Option<&mut RuntimeState>,
            Verified,
            VerificationTiming,
            Option<direct_sessions::ConsumedWaveLease>,
        ) -> DeferredReply
        + Send,
>;

const COST_EWMA_ALPHA: f64 = 0.25;

fn ewma(prev: Option<f64>, sample: f64) -> Option<f64> {
    Some(match prev {
        Some(old) => old * (1.0 - COST_EWMA_ALPHA) + sample * COST_EWMA_ALPHA,
        None => sample,
    })
}

/// Online EWMA estimator of primary-GPU verification and output-head projection costs.
#[derive(Clone, Copy, Debug, Default)]
pub(super) struct VerifyCostEstimator {
    verify_single: Option<(f64, f64)>,
    verify_multi: Option<(f64, f64, f64)>,
    proj_single: Option<f64>,
    proj_multi: Option<(f64, f64)>,
}

impl VerifyCostEstimator {
    fn record_verify(&mut self, lanes: usize, total_rows: usize, elapsed: Duration) {
        if lanes == 0 || total_rows == 0 {
            return;
        }
        let us = elapsed.as_secs_f64() * 1_000_000.0;
        if !us.is_finite() {
            return;
        }
        if lanes == 1 {
            let (prev_rows, prev_us) = match self.verify_single {
                Some((r, t)) => (Some(r), Some(t)),
                None => (None, None),
            };
            self.verify_single = Some((
                ewma(prev_rows, total_rows as f64).unwrap_or(total_rows as f64),
                ewma(prev_us, us).unwrap_or(us),
            ));
        } else {
            let (prev_lanes, prev_rows, prev_us) = match self.verify_multi {
                Some((k, r, t)) => (Some(k), Some(r), Some(t)),
                None => (None, None, None),
            };
            self.verify_multi = Some((
                ewma(prev_lanes, lanes as f64).unwrap_or(lanes as f64),
                ewma(prev_rows, total_rows as f64).unwrap_or(total_rows as f64),
                ewma(prev_us, us).unwrap_or(us),
            ));
        }
    }

    fn record_head_project(&mut self, lanes: usize, elapsed: Duration) {
        if lanes == 0 {
            return;
        }
        let us = elapsed.as_secs_f64() * 1_000_000.0;
        if !us.is_finite() {
            return;
        }
        if lanes == 1 {
            self.proj_single = ewma(self.proj_single, us);
        } else {
            let (prev_lanes, prev_us) = match self.proj_multi {
                Some((k, t)) => (Some(k), Some(t)),
                None => (None, None),
            };
            self.proj_multi = Some((
                ewma(prev_lanes, lanes as f64).unwrap_or(lanes as f64),
                ewma(prev_us, us).unwrap_or(us),
            ));
        }
    }

    pub(super) fn profile(&self) -> PrimaryVerifyCostProfile {
        let (verify_base_us, verify_per_lane_us, verify_per_row_us) =
            match (self.verify_single, self.verify_multi) {
                (Some((r1, t1)), Some((k2, r2, t2))) if k2 > 1.0 => {
                    let delta_t = (t2 - t1).max(0.0);
                    let delta_lanes = (k2 - 1.0).max(1.0);
                    let delta_rows = r2 - r1;
                    if delta_rows > 0.5 {
                        let per_row = (delta_t * 0.75) / delta_rows;
                        let per_lane = (delta_t * 0.25) / delta_lanes;
                        let base = (t1 - per_lane - r1 * per_row).max(0.0);
                        (base, per_lane, per_row)
                    } else {
                        let per_lane = delta_t / delta_lanes;
                        let base = (t1 - per_lane).max(0.0);
                        (base, per_lane, 0.0)
                    }
                }
                (Some((r1, t1)), _) => {
                    let per_row = (t1 * 0.1) / r1.max(1.0);
                    let base = (t1 - r1 * per_row).max(0.0);
                    (base, 0.0, per_row)
                }
                (None, Some((k2, r2, t2))) => {
                    let per_row = (t2 * 0.1) / r2.max(1.0);
                    let per_lane = (t2 * 0.05) / k2.max(1.0);
                    let base = (t2 - k2 * per_lane - r2 * per_row).max(0.0);
                    (base, per_lane, per_row)
                }
                (None, None) => (0.0, 0.0, 0.0),
            };
        let (head_project_base_us, head_project_per_lane_us) =
            match (self.proj_single, self.proj_multi) {
                (Some(p1), Some((kp, p2))) if kp > 1.0 => {
                    let per_lane = (p2 - p1).max(0.0) / (kp - 1.0);
                    let base = (p1 - per_lane).max(0.0);
                    (base, per_lane)
                }
                (Some(p1), _) => (p1, 0.0),
                (None, Some((kp, p2))) => {
                    let per_lane = (p2 * 0.15) / kp.max(1.0);
                    let base = (p2 - kp * per_lane).max(0.0);
                    (base, per_lane)
                }
                (None, None) => (0.0, 0.0),
            };
        let us_to_dur = |us: f64| Duration::from_secs_f64((us.max(0.0)) / 1_000_000.0);
        PrimaryVerifyCostProfile {
            verify_base: us_to_dur(verify_base_us),
            verify_per_row: us_to_dur(verify_per_row_us),
            verify_per_lane: us_to_dur(verify_per_lane_us),
            head_project_base: us_to_dur(head_project_base_us),
            head_project_per_lane: us_to_dur(head_project_per_lane_us),
            ..Default::default()
        }
    }
}

struct GatherParkedGuard {
    sessions: Arc<DirectSessions>,
}

impl GatherParkedGuard {
    fn enter(sessions: &Arc<DirectSessions>) -> Self {
        sessions.set_gather_parked(true);
        let _ = sessions.take_peer_exit_wakeup();
        Self {
            sessions: Arc::clone(sessions),
        }
    }
}

impl Drop for GatherParkedGuard {
    fn drop(&mut self) {
        self.sessions.set_gather_parked(false);
    }
}

pub(super) struct VerificationOperation {
    request: RuntimeVerificationRequest,
    pending_projection: Option<PendingDraftProjection>,
    wave_lease: Option<direct_sessions::ConsumedWaveLease>,
    cancellation: Option<skippy_inference_api::CancellationToken>,
    complete: Completion,
}

impl VerificationOperation {
    fn verify_width(&self) -> usize {
        self.pending_projection
            .as_ref()
            .map_or(self.request.token_ids.len(), |p| {
                p.draft.draft_row_count().saturating_add(1)
            })
    }
}

#[cfg(test)]
fn enabled_by(setting: Option<&str>) -> bool {
    skippy_protocol::SharedVerifyPolicy::from_env_value(setting).is_enabled()
}

impl IterationScheduler {
    pub(crate) fn execute_verification_with_projection_timed<T: Send + 'static>(
        &self,
        request: RuntimeVerificationRequest,
        pending_projection: Option<PendingDraftProjection>,
        cancellation: Option<&skippy_inference_api::CancellationToken>,
        finish: impl FnOnce(
            &mut RuntimeState,
            Vec<i32>,
            Vec<i32>,
            VerifyBatchShare,
            Option<direct_sessions::ConsumedWaveLease>,
        ) -> InferenceResult<T>
        + Send
        + 'static,
    ) -> InferenceResult<SchedulerRuntimeOutcome<Option<T>>> {
        let channel = SpeculativeSessionChannel::new();
        self.execute_verification_with_projection_on_channel_timed(
            &channel,
            request,
            pending_projection,
            cancellation,
            finish,
        )
    }

    pub(crate) fn execute_verification_with_projection_on_channel_timed<T: Send + 'static>(
        &self,
        channel: &SpeculativeSessionChannel<T>,
        request: RuntimeVerificationRequest,
        mut pending_projection: Option<PendingDraftProjection>,
        cancellation: Option<&skippy_inference_api::CancellationToken>,
        finish: impl FnOnce(
            &mut RuntimeState,
            Vec<i32>,
            Vec<i32>,
            VerifyBatchShare,
            Option<direct_sessions::ConsumedWaveLease>,
        ) -> InferenceResult<T>
        + Send
        + 'static,
    ) -> InferenceResult<SchedulerRuntimeOutcome<Option<T>>> {
        while channel.result.try_recv().is_ok() {}
        let window_generation = channel
            .next_generation
            .fetch_add(1, Ordering::Relaxed)
            .wrapping_add(1);
        let reply = channel.reply.clone();
        let enqueued_at = Instant::now();
        let wave_lease = pending_projection
            .as_mut()
            .and_then(|pending| pending.wave_lease.take());
        let operation = VerificationOperation {
            request,
            pending_projection,
            wave_lease,
            cancellation: cancellation.cloned(),
            complete: Box::new(move |runtime, predictions, timing, wave_lease| {
                let finish_started = Instant::now();
                let value = predictions.and_then(|predictions| {
                    predictions
                        .map(|window| {
                            let runtime =
                                runtime.expect("verified window completion requires runtime");
                            finish(
                                runtime,
                                window.proposal_tokens,
                                window.predictions,
                                VerifyBatchShare {
                                    verify_share_ms: timing.verify_share_ms,
                                    head_project_share_ms: timing.head_project_share_ms,
                                    overlap_waves: timing.overlap_waves,
                                },
                                wave_lease,
                            )
                        })
                        .transpose()
                });
                let own_finish_ms = finish_started.elapsed().as_secs_f64() * 1000.0;
                let outcome = value.map(|value| SchedulerRuntimeOutcome {
                    value,
                    queue_wait_ms: timing
                        .lock_started
                        .duration_since(enqueued_at)
                        .as_secs_f64()
                        * 1000.0,
                    runtime_lock_wait_ms: timing
                        .hold_started
                        .duration_since(timing.lock_started)
                        .as_secs_f64()
                        * 1000.0,
                    runtime_lock_hold_ms: timing.verify_share_ms
                        + timing.head_project_share_ms
                        + own_finish_ms,
                });
                Box::new(move || {
                    let _ = reply.send((window_generation, outcome));
                })
            }),
        };
        self.enqueue_command(
            SchedulerCommand::Verify(operation),
            WhenQueueFull::Wait {
                deadline: None,
                cancellation,
            },
        )?;
        loop {
            let (reply_generation, outcome) = channel.result.recv().map_err(|error| {
                InferenceError::backend(format!("iteration scheduler stopped: {error}"))
            })?;
            if reply_generation == window_generation {
                return outcome;
            }
        }
    }
}

/// Resolves a single pending off-primary draft body under `&mut RuntimeState`
/// (used by the unshared verification fallback).
pub(crate) fn resolve_single_pending_projection(
    runtime: &mut RuntimeState,
    session_id: &str,
    pending: PendingDraftProjection,
) -> InferenceResult<Option<ResolvedPendingProjection>> {
    let (body, _) = runtime
        .dflash_commit_off_primary_draft(session_id, pending.draft)
        .map_err(openai_backend_error)?;
    let mut head_project_ms = 0.0;
    let proposal_tokens = match body {
        Some(skippy_runtime::OffPrimaryDraftOutput::Tokens(tokens)) => tokens,
        Some(skippy_runtime::OffPrimaryDraftOutput::Hidden(batch)) => {
            let vocabulary = batch.vocabulary();
            let started = Instant::now();
            let tokens = runtime
                .dflash_project_output_head_batch(batch.as_view())
                .map_err(openai_backend_error)?;
            head_project_ms = started.elapsed().as_secs_f64() * 1000.0;
            if tokens
                .iter()
                .any(|token| !token.is_valid_for_vocab(vocabulary))
            {
                return Err(InferenceError::backend(
                    "off-primary DFlash returned a token outside the target vocabulary",
                ));
            }
            tokens
                .into_iter()
                .map(skippy_runtime::TokenId::as_raw)
                .collect()
        }
        None => return Ok(None),
    };
    if proposal_tokens.is_empty() {
        return Ok(None);
    }
    let mut verify_inputs = Vec::with_capacity(proposal_tokens.len() + 1);
    verify_inputs.push(pending.anchor);
    verify_inputs.extend_from_slice(&proposal_tokens);
    Ok(Some(ResolvedPendingProjection {
        proposal_tokens,
        verify_inputs,
        head_project_ms,
    }))
}

fn take_batch(
    queue: &mut VecDeque<VerificationOperation>,
    lanes: usize,
    budget: usize,
    allow_singleton_skip: bool,
) -> (Vec<VerificationOperation>, bool) {
    let Some(first) = queue.front() else {
        return (Vec::new(), false);
    };
    if first.verify_width() == 0 {
        return (vec![queue.pop_front().expect("checked non-empty")], false);
    }
    let capability = VerifyBatchCapability {
        max_lanes: NonZeroUsize::new(lanes.max(1)).expect("at least one verify lane"),
        max_tokens: NonZeroUsize::new(budget.max(1)).expect("at least one verify token"),
    };
    let (selected_mask, selected_count, skipped) = {
        let mut candidates = Vec::with_capacity(queue.len());
        for operation in queue.iter() {
            let Some(width) = NonZeroUsize::new(operation.verify_width()) else {
                break;
            };
            candidates.push(VerifyCandidate {
                session: operation.request.session_id.as_str(),
                width,
            });
        }
        let (selection, skipped) = VerifyBatchSelection::select_with_singleton_skip(
            &candidates,
            capability,
            if allow_singleton_skip {
                SingletonPolicy::AllowSkipOnce
            } else {
                SingletonPolicy::PreserveHeadOrder
            },
        );
        let mut selected_mask = vec![false; queue.len()];
        let mut cursor = 0usize;
        for picked in selection.selected() {
            while cursor < candidates.len() && queue[cursor].request.session_id != picked.session {
                cursor += 1;
            }
            debug_assert!(cursor < candidates.len());
            if cursor < candidates.len() {
                selected_mask[cursor] = true;
                cursor += 1;
            }
        }
        (selected_mask, selection.selected().len(), skipped)
    };
    let mut batch = Vec::with_capacity(selected_count);
    let mut deferred = VecDeque::with_capacity(queue.len().saturating_sub(selected_count));
    for (operation, selected) in std::mem::take(queue).into_iter().zip(selected_mask) {
        if selected {
            batch.push(operation);
        } else {
            deferred.push_back(operation);
        }
    }
    *queue = deferred;
    (batch, skipped)
}

impl SchedulerWorker {
    fn prune_cancelled_verifications(&mut self) {
        if !self.verifications.iter().any(|op| {
            op.cancellation
                .as_ref()
                .is_some_and(skippy_inference_api::CancellationToken::is_cancelled)
        }) {
            return;
        }
        let now = Instant::now();
        let mut live = VecDeque::with_capacity(self.verifications.len());
        let mut runtime = None;
        let mut deferred_replies = Vec::new();
        for mut operation in std::mem::take(&mut self.verifications) {
            if let Err(error) =
                ensure_direct_iteration_active(None, operation.cancellation.as_ref())
            {
                if let Some(pending) = operation.pending_projection.take() {
                    let guard = runtime.get_or_insert_with(|| lock_runtime(&self.runtime));
                    guard.dflash_abort_off_primary_draft(
                        &operation.request.session_id,
                        pending.draft,
                    );
                }
                let lease = operation.wave_lease.take();
                deferred_replies.push((operation.complete)(
                    None,
                    Err(error),
                    VerificationTiming::zero(now),
                    lease,
                ));
            } else {
                live.push_back(operation);
            }
        }
        drop(runtime);
        self.verifications = live;
        for send_reply in deferred_replies {
            send_reply();
        }
    }

    #[cfg(test)]
    fn verify_gather_plan(&self) -> SpeculativeWavePlan {
        self.verify_gather_plan_with_ready().0
    }

    fn verify_gather_plan_with_ready(&self) -> (SpeculativeWavePlan, usize) {
        let queued = self.verifications.len();
        let speculating_lanes = self
            .direct_sessions
            .speculating()
            .max(self.direct_sessions.off_primary_speculating())
            .max(queued);
        let queued_cycling = self
            .verifications
            .iter()
            .filter(|op| op.wave_lease.is_some())
            .count();
        let in_flight_off_primary = self
            .direct_sessions
            .in_flight_off_primary()
            .saturating_sub(queued_cycling);
        let mode =
            if self.direct_sessions.off_primary_speculating() > 0 || in_flight_off_primary > 0 {
                DraftExecutionMode::OffPrimary
            } else {
                DraftExecutionMode::InBand
            };
        let queue_eta = (mode == DraftExecutionMode::OffPrimary)
            .then(|| self.direct_sessions.off_primary_queue_eta())
            .flatten();
        let next_completion_eta =
            queue_eta.and_then(|eta| eta.earliest_remaining.or(eta.ewma_service_time));
        let max_verify_lanes =
            NonZeroUsize::new(self.max_direct_batch_size.max(1)).expect("at least one verify lane");
        let capability = VerifyBatchCapability {
            max_lanes: max_verify_lanes,
            max_tokens: NonZeroUsize::new(self.max_verify_iteration_tokens.max(1))
                .expect("at least one verify token"),
        };
        let mut ready_compatible = queued;
        let cohort = self.verifications.front().and_then(|op| {
            let head_width = NonZeroUsize::new(op.verify_width())?;
            let mut candidates = Vec::with_capacity(self.verifications.len());
            for pending in &self.verifications {
                let Some(width) = NonZeroUsize::new(pending.verify_width()) else {
                    break;
                };
                candidates.push(VerifyCandidate {
                    session: pending.request.session_id.as_str(),
                    width,
                });
            }
            let (selection, _) = VerifyBatchSelection::select_with_singleton_skip(
                &candidates,
                capability,
                if self.skipped_singleton_verify {
                    SingletonPolicy::PreserveHeadOrder
                } else {
                    SingletonPolicy::AllowSkipOnce
                },
            );
            let effective_head_width = selection.width().unwrap_or(head_width);
            let compatible_queued = selection.selected().len();
            ready_compatible = compatible_queued;
            let max_compatible_queued =
                NonZeroUsize::new(capability.max_lanes_for_width(effective_head_width));
            let incompatible_queued = queued.saturating_sub(compatible_queued);
            let compatible_speculating_count = speculating_lanes
                .saturating_sub(incompatible_queued)
                .max(compatible_queued);
            let compatible_in_flight = in_flight_off_primary
                .min(compatible_speculating_count.saturating_sub(compatible_queued));
            let primary_activity = if self.direct_iterations.is_empty()
                && self.requests.is_empty()
                && self.drafts.is_empty()
                && self.cache_runtime_queue.is_empty()
                && self.deferred_commands.is_empty()
            {
                PrimaryDeviceActivity::OtherwiseIdle
            } else {
                PrimaryDeviceActivity::Busy
            };
            Some(VerifyCohortSnapshot {
                head_width: Some(effective_head_width),
                compatible_queued,
                max_compatible_queued,
                compatible_in_flight,
                compatible_speculating: Some(compatible_speculating_count),
                primary_activity,
            })
        });
        let plan = plan_verify_gather(
            mode,
            OffPrimaryDraftSnapshot {
                speculating_lanes,
                queued_verifications: queued,
                in_flight_off_primary,
                next_completion_eta,
                queue_eta,
                max_verify_lanes,
                base_decode_window: self.batch_policy.tuning().decode_window,
                wave_config: SpeculativeWaveConfig::default(),
                cohort,
                verify_cost: self.verify_cost_estimator.profile(),
            },
        );
        if mode == DraftExecutionMode::OffPrimary {
            self.direct_sessions
                .record_verify_overlap_waves(plan.overlap_waves);
        }
        (plan, ready_compatible)
    }

    pub(super) fn coalesce_verifications(&mut self) -> bool {
        self.prune_cancelled_verifications();
        if self.verifications.is_empty() {
            return true;
        }
        let _parked = GatherParkedGuard::enter(&self.direct_sessions);
        let _span = self
            .telemetry
            .as_ref()
            .filter(|telemetry| telemetry.is_debug_enabled())
            .map(|telemetry| {
                ActiveSpan::start(
                    Some(telemetry),
                    "stage.scheduler_verifications_coalesce",
                    SpanLevel::Debug,
                )
            });
        let gather_started = Instant::now();
        let max_gather_deadline = gather_started
            + DEFAULT_OFF_PRIMARY_GATHER_CAP.max(self.batch_policy.tuning().decode_window);
        let (mut plan, mut compatible_queued) = self.verify_gather_plan_with_ready();
        let mut current_window = plan.gather_window;
        let mut gather_deadline = (gather_started + current_window).min(max_gather_deadline);
        loop {
            if self.direct_sessions.take_peer_exit_wakeup() {
                (plan, compatible_queued) = self.verify_gather_plan_with_ready();
                current_window = plan.gather_window;
                gather_deadline = (gather_started + plan.gather_window).min(max_gather_deadline);
            }
            if self.verifications.is_empty()
                || compatible_queued >= plan.verify_target.get()
                || plan.gather_window.is_zero()
            {
                break;
            }
            let remaining = gather_deadline.saturating_duration_since(Instant::now());
            if remaining.is_zero() {
                break;
            }
            match self.commands.recv_timeout(remaining) {
                Ok(SchedulerCommand::Shutdown) => {
                    self.fail_all(InferenceError::backend("iteration scheduler stopped"));
                    return false;
                }
                Ok(SchedulerCommand::Verify(operation)) => {
                    if !self.deferred_commands.is_empty() {
                        self.deferred_commands
                            .push_back(SchedulerCommand::Verify(operation));
                        break;
                    }
                    self.verifications.push_back(operation);
                    self.prune_cancelled_verifications();
                    (plan, compatible_queued) = self.verify_gather_plan_with_ready();
                    current_window = plan.gather_window;
                    gather_deadline =
                        (gather_started + plan.gather_window).min(max_gather_deadline);
                }
                Ok(SchedulerCommand::OffPrimaryPeerExited) => {
                    let _ = self.direct_sessions.take_peer_exit_wakeup();
                    (plan, compatible_queued) = self.verify_gather_plan_with_ready();
                    current_window = plan.gather_window;
                    gather_deadline =
                        (gather_started + plan.gather_window).min(max_gather_deadline);
                }
                Ok(SchedulerCommand::ExecuteRuntime(operation))
                    if operation.kind == RuntimeOperationKind::Mutation =>
                {
                    self.deferred_commands
                        .push_back(SchedulerCommand::ExecuteRuntime(operation));
                    (plan, compatible_queued) = self.verify_gather_plan_with_ready();
                    if self.deferred_commands.len() >= MAX_DEFERRED_COMMANDS_IN_COALESCE {
                        break;
                    }
                }
                Ok(command @ SchedulerCommand::ExecuteLaneRuntime(..)) => {
                    self.deferred_commands.push_back(command);
                    (plan, compatible_queued) = self.verify_gather_plan_with_ready();
                    if self.deferred_commands.len() >= MAX_DEFERRED_COMMANDS_IN_COALESCE {
                        break;
                    }
                }
                Ok(command) => {
                    if !self.deferred_commands.is_empty() {
                        // Preserve FIFO ordering relative to deferred mutations: stop
                        // coalescing, flush the verify wave, then drain in arrival order.
                        self.deferred_commands.push_back(command);
                        break;
                    }
                    self.handle_command(command);
                    self.prune_cancelled_verifications();
                    // A peer waiting on its draft cannot enqueue verification
                    // until the draft completes. Let it join this verify wave.
                    self.run_draft_batch();
                    (plan, compatible_queued) = self.verify_gather_plan_with_ready();
                    if plan.gather_window != current_window {
                        current_window = plan.gather_window;
                        gather_deadline =
                            (gather_started + plan.gather_window).min(max_gather_deadline);
                    }
                }
                Err(std_mpsc::RecvTimeoutError::Timeout) => break,
                Err(std_mpsc::RecvTimeoutError::Disconnected) => return false,
            }
        }
        true
    }

    pub(super) fn run_verification_batch(&mut self) {
        if self.verifications.is_empty() {
            return;
        }
        let lock_started = Instant::now();
        let mut runtime = lock_runtime(&self.runtime);
        let hold_started = Instant::now();
        let mut deferred_replies = Vec::with_capacity(self.verifications.len());
        let mut live = VecDeque::with_capacity(self.verifications.len());
        for mut operation in std::mem::take(&mut self.verifications) {
            if let Err(error) =
                ensure_direct_iteration_active(None, operation.cancellation.as_ref())
            {
                if let Some(pending) = operation.pending_projection.take() {
                    runtime.dflash_abort_off_primary_draft(
                        &operation.request.session_id,
                        pending.draft,
                    );
                }
                let lease = operation.wave_lease.take();
                deferred_replies.push((operation.complete)(
                    None,
                    Err(error),
                    VerificationTiming {
                        lock_started,
                        hold_started,
                        verify_share_ms: 0.0,
                        head_project_share_ms: 0.0,
                        overlap_waves: None,
                    },
                    lease,
                ));
            } else if runtime.session_token_count(&operation.request.session_id)
                != Some(operation.request.base_position)
            {
                if let Some(pending) = operation.pending_projection.take() {
                    runtime.dflash_abort_off_primary_draft(
                        &operation.request.session_id,
                        pending.draft,
                    );
                }
                let lease = operation.wave_lease.take();
                deferred_replies.push((operation.complete)(
                    None,
                    Ok(None),
                    VerificationTiming {
                        lock_started,
                        hold_started,
                        verify_share_ms: 0.0,
                        head_project_share_ms: 0.0,
                        overlap_waves: None,
                    },
                    lease,
                ));
            } else {
                live.push_back(operation);
            }
        }
        self.verifications = live;
        let (mut valid, skipped) = take_batch(
            &mut self.verifications,
            self.max_direct_batch_size,
            self.max_verify_iteration_tokens,
            !self.skipped_singleton_verify,
        );
        self.skipped_singleton_verify = skipped;
        let mut batched_projection_lanes = 0usize;
        let mut batched_projection_rows = 0usize;
        let mut lane_head_project_ms = Vec::new();
        if valid.iter().any(|op| op.pending_projection.is_some()) {
            struct HiddenSlice {
                op_index: usize,
                anchor: i32,
                batch: skippy_runtime::DraftHiddenBatch,
            }
            let mut hidden_slices: Vec<HiddenSlice> = Vec::new();
            let mut hidden_width: Option<NonZeroUsize> = None;
            let mut ready_mask = vec![true; valid.len()];
            let mut lane_errors: Vec<Option<InferenceError>> =
                (0..valid.len()).map(|_| None).collect();
            lane_head_project_ms.resize(valid.len(), 0.0);

            for (index, operation) in valid.iter_mut().enumerate() {
                let Some(pending) = operation.pending_projection.take() else {
                    continue;
                };
                match runtime
                    .dflash_commit_off_primary_draft(&operation.request.session_id, pending.draft)
                {
                    Ok((Some(skippy_runtime::OffPrimaryDraftOutput::Tokens(tokens)), _)) => {
                        if tokens.is_empty() {
                            ready_mask[index] = false;
                        } else {
                            let mut inputs = Vec::with_capacity(tokens.len() + 1);
                            inputs.push(pending.anchor);
                            inputs.extend_from_slice(&tokens);
                            operation.request.token_ids = inputs;
                        }
                    }
                    Ok((Some(skippy_runtime::OffPrimaryDraftOutput::Hidden(batch)), _)) => {
                        let width = batch.width();
                        if hidden_width.is_some_and(|w| w != width) {
                            lane_errors[index] = Some(InferenceError::backend(
                                "mismatched off-primary DFlash hidden widths in batch",
                            ));
                            ready_mask[index] = false;
                        } else {
                            hidden_width = Some(width);
                            hidden_slices.push(HiddenSlice {
                                op_index: index,
                                anchor: pending.anchor,
                                batch,
                            });
                        }
                    }
                    Ok((None, _)) => {
                        ready_mask[index] = false;
                    }
                    Err(error) => {
                        lane_errors[index] = Some(openai_backend_error(error));
                        ready_mask[index] = false;
                    }
                }
            }

            if let Some(width) = hidden_width
                && let Some(total_rows_nz) =
                    NonZeroUsize::new(hidden_slices.iter().map(|s| s.batch.rows().get()).sum())
            {
                let total_rows = total_rows_nz.get();
                batched_projection_lanes = hidden_slices.len();
                batched_projection_rows = total_rows;
                let hidden_input: &[f32] = if hidden_slices.len() == 1 {
                    hidden_slices[0].batch.as_slice()
                } else {
                    let total_floats: usize =
                        hidden_slices.iter().map(|s| s.batch.as_slice().len()).sum();
                    self.projection_scratch.clear();
                    self.projection_scratch.reserve(total_floats);
                    for slice in &hidden_slices {
                        self.projection_scratch
                            .extend_from_slice(slice.batch.as_slice());
                    }
                    &self.projection_scratch
                };
                self.projection_tokens_scratch
                    .resize(total_rows, skippy_runtime::TokenId::new(0));
                let project_started = Instant::now();
                let span = ActiveSpan::start(
                    self.telemetry.as_ref(),
                    "stage.batched_output_head_project",
                    SpanLevel::Debug,
                );
                let projected =
                    skippy_runtime::HiddenMatrixView::new(hidden_input, total_rows_nz, width)
                        .and_then(|view| {
                            runtime.dflash_project_output_head_into(
                                view,
                                &mut self.projection_tokens_scratch[..total_rows],
                            )
                        });
                span.end();
                let head_project_elapsed = project_started.elapsed();
                let head_project_ms = head_project_elapsed.as_secs_f64() * 1000.0;
                match projected {
                    Ok(()) => {
                        self.verify_cost_estimator
                            .record_head_project(hidden_slices.len(), head_project_elapsed);
                        let mut offset = 0usize;
                        for slice in &hidden_slices {
                            let rows = slice.batch.rows().get();
                            let vocabulary = slice.batch.vocabulary();
                            let end = offset + rows;
                            let lane_tokens = &self.projection_tokens_scratch[offset..end];
                            offset = end;
                            if lane_tokens
                                .iter()
                                .any(|token| !token.is_valid_for_vocab(vocabulary))
                            {
                                lane_errors[slice.op_index] = Some(InferenceError::backend(
                                    "off-primary DFlash returned a token outside the target vocabulary",
                                ));
                                ready_mask[slice.op_index] = false;
                                continue;
                            }
                            let mut inputs = Vec::with_capacity(rows + 1);
                            inputs.push(slice.anchor);
                            inputs.extend(
                                lane_tokens
                                    .iter()
                                    .copied()
                                    .map(skippy_runtime::TokenId::as_raw),
                            );
                            valid[slice.op_index].request.token_ids = inputs;
                            lane_head_project_ms[slice.op_index] =
                                head_project_ms * (rows as f64 / total_rows as f64);
                        }
                    }
                    Err(error) => {
                        let error = openai_backend_error(error);
                        for slice in &hidden_slices {
                            lane_errors[slice.op_index] = Some(error.clone());
                            ready_mask[slice.op_index] = false;
                        }
                    }
                }
            }

            let mut ready = Vec::with_capacity(valid.len());
            let mut ready_project_ms = Vec::with_capacity(valid.len());
            let fallback_timing = VerificationTiming {
                lock_started,
                hold_started,
                verify_share_ms: 0.0,
                head_project_share_ms: 0.0,
                overlap_waves: None,
            };
            for (index, mut operation) in valid.into_iter().enumerate() {
                if ready_mask[index] {
                    ready.push(operation);
                    ready_project_ms.push(lane_head_project_ms[index]);
                } else if let Some(error) = lane_errors[index].take() {
                    let lease = operation.wave_lease.take();
                    deferred_replies.push((operation.complete)(
                        None,
                        Err(error),
                        fallback_timing,
                        lease,
                    ));
                } else {
                    let lease = operation.wave_lease.take();
                    deferred_replies.push((operation.complete)(
                        None,
                        Ok(None),
                        fallback_timing,
                        lease,
                    ));
                }
            }
            valid = ready;
            lane_head_project_ms = ready_project_ms;
        }
        let mut shared_batch_size = 0usize;
        if !valid.is_empty() {
            let shared = valid.len() > 1
                && runtime.shared_verification_fits(
                    &valid
                        .iter()
                        .map(|operation| &operation.request)
                        .collect::<Vec<_>>(),
                );
            let batch_size = valid.len();
            let speculating_for_waves = self
                .direct_sessions
                .speculating()
                .max(self.direct_sessions.off_primary_speculating())
                .max(batch_size);
            let overlap_waves =
                NonZeroUsize::new(speculating_for_waves.div_ceil(batch_size).max(1));
            if shared {
                let requests: Vec<_> = valid.iter().map(|operation| &operation.request).collect();
                let total_rows: usize = requests.iter().map(|r| r.token_ids.len()).sum();
                let verify_started = Instant::now();
                let result = runtime.verify_batch_sampled(&requests);
                let verify_elapsed = verify_started.elapsed();
                let verify_share_ms =
                    verify_elapsed.as_secs_f64() * 1000.0 / batch_size.max(1) as f64;
                match result {
                    Ok(outputs) => {
                        self.verify_cost_estimator.record_verify(
                            batch_size,
                            total_rows,
                            verify_elapsed,
                        );
                        shared_batch_size = batch_size;
                        for (index, (mut operation, output)) in
                            valid.into_iter().zip(outputs).enumerate()
                        {
                            let head_project_share =
                                lane_head_project_ms.get(index).copied().unwrap_or(0.0);
                            let timing = VerificationTiming {
                                lock_started,
                                hold_started,
                                verify_share_ms,
                                head_project_share_ms: head_project_share,
                                overlap_waves,
                            };
                            let proposal_tokens =
                                operation.request.token_ids.get(1..).unwrap_or(&[]).to_vec();
                            let lease = operation.wave_lease.take();
                            deferred_replies.push((operation.complete)(
                                Some(&mut runtime),
                                Ok(Some(VerifiedWindow {
                                    proposal_tokens,
                                    predictions: output,
                                })),
                                timing,
                                lease,
                            ));
                        }
                    }
                    Err(error) => {
                        let error = openai_backend_error(error);
                        let timing = VerificationTiming {
                            lock_started,
                            hold_started,
                            verify_share_ms: 0.0,
                            head_project_share_ms: 0.0,
                            overlap_waves: None,
                        };
                        for mut operation in valid {
                            let lease = operation.wave_lease.take();
                            deferred_replies.push((operation.complete)(
                                None,
                                Err(error.clone()),
                                timing,
                                lease,
                            ));
                        }
                    }
                }
            } else {
                for (index, mut operation) in valid.into_iter().enumerate() {
                    let request = &operation.request;
                    let total_rows = request.token_ids.len();
                    let lane_started = Instant::now();
                    let proposal_tokens = request.token_ids.get(1..).unwrap_or(&[]).to_vec();
                    let output = runtime
                        .verify_tokens_sampled(
                            &request.session_id,
                            &request.token_ids,
                            request.sampling.as_ref(),
                        )
                        .map(|predictions| {
                            Some(VerifiedWindow {
                                proposal_tokens,
                                predictions,
                            })
                        })
                        .map_err(openai_backend_error);
                    let verify_elapsed = lane_started.elapsed();
                    if output.is_ok() {
                        self.verify_cost_estimator
                            .record_verify(1, total_rows, verify_elapsed);
                    }
                    let head_project_share =
                        lane_head_project_ms.get(index).copied().unwrap_or(0.0);
                    let verify_share_ms = verify_elapsed.as_secs_f64() * 1000.0;
                    let lease = operation.wave_lease.take();
                    deferred_replies.push((operation.complete)(
                        Some(&mut runtime),
                        output,
                        VerificationTiming {
                            lock_started,
                            hold_started,
                            verify_share_ms,
                            head_project_share_ms: head_project_share,
                            overlap_waves,
                        },
                        lease,
                    ));
                }
            }
        }
        let active = runtime.active_session_count();
        drop(runtime);
        self.active_runtime_sessions = active;
        self.record_compute(hold_started.elapsed());
        for send_reply in deferred_replies {
            send_reply();
        }
        if batched_projection_lanes > 0
            && let Some(telemetry) = &self.telemetry
        {
            telemetry.emit(
                "stage.batched_output_head_project",
                BTreeMap::from([
                    (
                        "skippy.head_project.lanes".to_string(),
                        json!(batched_projection_lanes),
                    ),
                    (
                        "skippy.head_project.rows".to_string(),
                        json!(batched_projection_rows),
                    ),
                ]),
            );
        }
        if shared_batch_size > 1
            && let Some(telemetry) = &self.telemetry
        {
            telemetry.emit(
                "stage.shared_verification",
                BTreeMap::from([
                    ("skippy.verify.shared".to_string(), json!(true)),
                    (
                        "skippy.verify.batch_size".to_string(),
                        json!(shared_batch_size),
                    ),
                ]),
            );
        }
    }

    pub(super) fn has_verification_for(&self, session_id: &str) -> bool {
        self.verifications
            .iter()
            .any(|operation| operation.request.session_id == session_id)
    }

    pub(super) fn fail_verifications(&mut self, error: &InferenceError) {
        let now = Instant::now();
        for mut operation in self.verifications.drain(..) {
            let lease = operation.wave_lease.take();
            (operation.complete)(
                None,
                Err(error.clone()),
                VerificationTiming::zero(now),
                lease,
            )();
        }
    }
}
