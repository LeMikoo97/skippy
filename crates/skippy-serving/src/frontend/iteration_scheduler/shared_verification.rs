//! Coalesces compatible speculative windows without sharing sampling state.
use std::num::NonZeroUsize;

use super::*;
use crate::runtime_state::RuntimeVerificationRequest;
use skippy_scheduler::step_plan::VerifyBatchCapability;
use skippy_scheduler::{
    DEFAULT_OFF_PRIMARY_GATHER_CAP, DraftExecutionMode, OffPrimaryDraftSnapshot,
    PrimaryVerifyCostProfile, SpeculativeWaveConfig, SpeculativeWavePlan, VerifyBatchSelection,
    VerifyCandidate, VerifyCohortSnapshot, plan_verify_gather,
};

#[cfg(test)]
pub(super) mod tests;

struct VerifiedWindow {
    proposal_tokens: Vec<i32>,
    predictions: Vec<i32>,
    batch_size: usize,
}
type Verified = InferenceResult<Option<VerifiedWindow>>;

/// Off-primary draft outcome awaiting commit and (when `Hidden`) batched
/// output-head projection inside [`SchedulerWorker::run_verification_batch`].
pub(crate) struct PendingDraftProjection {
    pub(crate) anchor: i32,
    pub(crate) draft: skippy_runtime::UncommittedOffPrimaryDraft,
}

#[derive(Clone, Copy)]
pub(super) struct VerificationTiming {
    lock_started: Instant,
    hold_started: Instant,
    verify_share_ms: f64,
}

impl VerificationTiming {
    fn zero(now: Instant) -> Self {
        Self {
            lock_started: now,
            hold_started: now,
            verify_share_ms: 0.0,
        }
    }
}

type Completion = Box<dyn FnOnce(Option<&mut RuntimeState>, Verified, VerificationTiming) + Send>;

pub(super) struct VerificationOperation {
    request: RuntimeVerificationRequest,
    pending_projection: Option<PendingDraftProjection>,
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

pub(crate) fn enabled() -> bool {
    enabled_by(env::var("SKIPPY_SHARED_VERIFY").ok().as_deref())
}

/// Complete causal targets share compatible windows unless explicitly disabled.
fn enabled_by(setting: Option<&str>) -> bool {
    setting != Some("0")
}

impl IterationScheduler {
    pub(crate) fn execute_verification_with_projection_timed<T: Send + 'static>(
        &self,
        request: RuntimeVerificationRequest,
        pending_projection: Option<PendingDraftProjection>,
        cancellation: Option<&skippy_inference_api::CancellationToken>,
        finish: impl FnOnce(&mut RuntimeState, Vec<i32>, Vec<i32>, usize) -> InferenceResult<T>
        + Send
        + 'static,
    ) -> InferenceResult<SchedulerRuntimeOutcome<Option<T>>> {
        let (reply, result) = std_mpsc::sync_channel(1);
        let enqueued_at = Instant::now();
        let operation = VerificationOperation {
            request,
            pending_projection,
            cancellation: cancellation.cloned(),
            complete: Box::new(move |runtime, predictions, timing| {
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
                                window.batch_size,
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
                    runtime_lock_hold_ms: timing.verify_share_ms + own_finish_ms,
                });
                let _ = reply.send(outcome);
            }),
        };
        self.enqueue_command(
            SchedulerCommand::Verify(operation),
            WhenQueueFull::Wait {
                deadline: None,
                cancellation,
            },
        )?;
        result.recv().map_err(|error| {
            InferenceError::backend(format!("iteration scheduler stopped: {error}"))
        })?
    }
}

/// Resolves a single pending off-primary draft body under `&mut RuntimeState`
/// (used by the unshared verification fallback).
pub(crate) fn resolve_single_pending_projection(
    runtime: &mut RuntimeState,
    session_id: &str,
    pending: PendingDraftProjection,
) -> InferenceResult<Option<(Vec<i32>, Vec<i32>)>> {
    let (body, _) = runtime
        .dflash_commit_off_primary_draft(session_id, pending.draft)
        .map_err(openai_backend_error)?;
    let proposal_tokens = match body {
        Some(skippy_runtime::OffPrimaryDraftOutput::Tokens(tokens)) => tokens,
        Some(skippy_runtime::OffPrimaryDraftOutput::Hidden(batch)) => {
            let rows = batch.rows().get();
            let width = batch.width().get();
            let vocabulary = batch.vocabulary().get();
            let tokens = runtime
                .dflash_project_output_head_batch(batch.as_slice(), rows, width)
                .map_err(openai_backend_error)?;
            if tokens
                .iter()
                .any(|&token| token < 0 || token as usize >= vocabulary)
            {
                return Err(InferenceError::backend(
                    "off-primary DFlash returned a token outside the target vocabulary",
                ));
            }
            tokens
        }
        None => return Ok(None),
    };
    if proposal_tokens.is_empty() {
        return Ok(None);
    }
    let mut verify_inputs = Vec::with_capacity(proposal_tokens.len() + 1);
    verify_inputs.push(pending.anchor);
    verify_inputs.extend_from_slice(&proposal_tokens);
    Ok(Some((proposal_tokens, verify_inputs)))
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
            allow_singleton_skip,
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
                (operation.complete)(None, Err(error), VerificationTiming::zero(now));
            } else {
                live.push_back(operation);
            }
        }
        self.verifications = live;
    }

    fn verify_gather_plan(&self) -> SpeculativeWavePlan {
        let queued = self.verifications.len();
        let speculating_lanes = self.direct_sessions.speculating().max(queued);
        let in_flight_off_primary = self.direct_sessions.off_primary_drafting();
        let mode =
            if self.direct_sessions.off_primary_speculating() > 0 || in_flight_off_primary > 0 {
                DraftExecutionMode::OffPrimary
            } else {
                DraftExecutionMode::InBand
            };
        let queue_eta = (mode == DraftExecutionMode::OffPrimary)
            .then(|| self.direct_sessions.off_primary_queue_eta())
            .flatten();
        let next_completion_eta = (mode == DraftExecutionMode::OffPrimary)
            .then(|| self.direct_sessions.predicted_off_primary_draft_eta())
            .flatten();
        let max_verify_lanes =
            NonZeroUsize::new(self.max_direct_batch_size.max(1)).expect("at least one verify lane");
        let capability = VerifyBatchCapability {
            max_lanes: max_verify_lanes,
            max_tokens: NonZeroUsize::new(self.max_verify_iteration_tokens.max(1))
                .expect("at least one verify token"),
        };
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
                !self.skipped_singleton_verify,
            );
            let effective_head_width = selection.width().unwrap_or(head_width);
            let max_compatible_queued =
                NonZeroUsize::new(capability.max_lanes_for_width(effective_head_width));
            let primary_otherwise_idle = self.direct_iterations.is_empty()
                && self.requests.is_empty()
                && self.drafts.is_empty()
                && self.cache_runtime_queue.is_empty();
            Some(VerifyCohortSnapshot {
                head_width: Some(effective_head_width),
                compatible_queued: selection.selected().len(),
                max_compatible_queued,
                compatible_in_flight: in_flight_off_primary,
                compatible_speculating: None,
                primary_otherwise_idle,
            })
        });
        plan_verify_gather(
            mode,
            OffPrimaryDraftSnapshot {
                speculating_lanes,
                queued_verifications: queued,
                in_flight_off_primary,
                next_completion_eta,
                queue_eta,
                max_verify_lanes,
                base_decode_window: self.batch_policy.tuning().decode_window,
                max_off_primary_wait: DEFAULT_OFF_PRIMARY_GATHER_CAP,
                wave_config: SpeculativeWaveConfig::default(),
                cohort,
                verify_cost: PrimaryVerifyCostProfile::default(),
            },
        )
    }

    pub(super) fn coalesce_verifications(&mut self) -> bool {
        self.prune_cancelled_verifications();
        if self.verifications.is_empty() {
            return true;
        }
        let mut idle_waited = Duration::ZERO;
        for _ in 0..self.max_commands_per_turn {
            let plan = self.verify_gather_plan();
            let remaining = plan.gather_window.saturating_sub(idle_waited);
            if self.verifications.is_empty()
                || self.verifications.len() >= plan.verify_target.get()
                || remaining.is_zero()
            {
                break;
            }
            let started = Instant::now();
            let span = ActiveSpan::start(
                self.telemetry.as_ref(),
                "stage.scheduler_verifications_coalesce",
                SpanLevel::Debug,
            );
            let received = self.commands.recv_timeout(remaining);
            span.end();
            idle_waited = idle_waited.saturating_add(started.elapsed());
            // Useful draft/repair work may execute here. Charge only idle
            // waiting to this budget, not model work on another lane.
            match received {
                Ok(SchedulerCommand::Shutdown) => {
                    self.fail_all(InferenceError::backend("iteration scheduler stopped"));
                    return false;
                }
                Ok(command) => {
                    self.handle_command(command);
                    self.prune_cancelled_verifications();
                    // A peer waiting on its draft cannot enqueue verification
                    // until the draft completes. Let it join this verify wave.
                    self.run_draft_batch();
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
                (operation.complete)(
                    None,
                    Err(error),
                    VerificationTiming {
                        lock_started,
                        hold_started,
                        verify_share_ms: 0.0,
                    },
                );
            } else if runtime.session_token_count(&operation.request.session_id)
                != Some(operation.request.base_position)
            {
                if let Some(pending) = operation.pending_projection.take() {
                    runtime.dflash_abort_off_primary_draft(
                        &operation.request.session_id,
                        pending.draft,
                    );
                }
                (operation.complete)(
                    None,
                    Ok(None),
                    VerificationTiming {
                        lock_started,
                        hold_started,
                        verify_share_ms: 0.0,
                    },
                );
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
                self.projection_tokens_scratch.resize(total_rows, 0);
                let project_started = Instant::now();
                let span = ActiveSpan::start(
                    self.telemetry.as_ref(),
                    "stage.batched_output_head_project",
                    SpanLevel::Debug,
                );
                let projected = runtime.dflash_project_output_head_into(
                    hidden_input,
                    total_rows_nz,
                    width,
                    &mut self.projection_tokens_scratch[..total_rows],
                );
                span.end();
                let head_project_ms = project_started.elapsed().as_secs_f64() * 1000.0;
                match projected {
                    Ok(()) => {
                        let mut offset = 0usize;
                        for slice in &hidden_slices {
                            let rows = slice.batch.rows().get();
                            let vocabulary = slice.batch.vocabulary().get();
                            let end = offset + rows;
                            let lane_tokens = &self.projection_tokens_scratch[offset..end];
                            offset = end;
                            if lane_tokens
                                .iter()
                                .any(|&token| token < 0 || token as usize >= vocabulary)
                            {
                                lane_errors[slice.op_index] = Some(InferenceError::backend(
                                    "off-primary DFlash returned a token outside the target vocabulary",
                                ));
                                ready_mask[slice.op_index] = false;
                                continue;
                            }
                            let mut inputs = Vec::with_capacity(rows + 1);
                            inputs.push(slice.anchor);
                            inputs.extend_from_slice(lane_tokens);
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
            };
            for (index, operation) in valid.into_iter().enumerate() {
                if ready_mask[index] {
                    ready.push(operation);
                    ready_project_ms.push(lane_head_project_ms[index]);
                } else if let Some(error) = lane_errors[index].take() {
                    (operation.complete)(None, Err(error), fallback_timing);
                } else {
                    (operation.complete)(None, Ok(None), fallback_timing);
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
            if shared {
                let requests: Vec<_> = valid.iter().map(|operation| &operation.request).collect();
                let verify_started = Instant::now();
                let result = runtime.verify_batch_sampled(&requests);
                let verify_share_ms =
                    verify_started.elapsed().as_secs_f64() * 1000.0 / batch_size.max(1) as f64;
                match result {
                    Ok(outputs) => {
                        shared_batch_size = batch_size;
                        for (index, (operation, output)) in
                            valid.into_iter().zip(outputs).enumerate()
                        {
                            let head_project_share =
                                lane_head_project_ms.get(index).copied().unwrap_or(0.0);
                            let timing = VerificationTiming {
                                lock_started,
                                hold_started,
                                verify_share_ms: verify_share_ms + head_project_share,
                            };
                            let proposal_tokens =
                                operation.request.token_ids.get(1..).unwrap_or(&[]).to_vec();
                            (operation.complete)(
                                Some(&mut runtime),
                                Ok(Some(VerifiedWindow {
                                    proposal_tokens,
                                    predictions: output,
                                    batch_size,
                                })),
                                timing,
                            );
                        }
                    }
                    Err(error) => {
                        let error = openai_backend_error(error);
                        let timing = VerificationTiming {
                            lock_started,
                            hold_started,
                            verify_share_ms: 0.0,
                        };
                        for operation in valid {
                            (operation.complete)(None, Err(error.clone()), timing);
                        }
                    }
                }
            } else {
                for (index, operation) in valid.into_iter().enumerate() {
                    let request = &operation.request;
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
                                batch_size: 1,
                            })
                        })
                        .map_err(openai_backend_error);
                    let head_project_share =
                        lane_head_project_ms.get(index).copied().unwrap_or(0.0);
                    let verify_share_ms =
                        lane_started.elapsed().as_secs_f64() * 1000.0 + head_project_share;
                    (operation.complete)(
                        Some(&mut runtime),
                        output,
                        VerificationTiming {
                            lock_started,
                            hold_started,
                            verify_share_ms,
                        },
                    );
                }
            }
        }
        let active = runtime.active_session_count();
        drop(runtime);
        self.active_runtime_sessions = active;
        self.record_compute(hold_started.elapsed());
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
        for operation in self.verifications.drain(..) {
            (operation.complete)(None, Err(error.clone()), VerificationTiming::zero(now));
        }
    }
}
