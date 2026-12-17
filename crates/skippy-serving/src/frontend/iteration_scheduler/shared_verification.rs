//! Coalesces compatible speculative windows without sharing sampling state.
use std::collections::HashSet;
use std::num::NonZeroUsize;

use super::*;
use crate::runtime_state::RuntimeVerificationRequest;
use skippy_scheduler::step_plan::VerifyBatchCapability;
use skippy_scheduler::{
    DEFAULT_OFF_PRIMARY_GATHER_CAP, DraftExecutionMode, OffPrimaryDraftSnapshot,
    SpeculativeWavePlan, VerifyBatchSelection, VerifyCandidate, plan_verify_gather,
};

#[cfg(test)]
pub(super) mod tests;

struct VerifiedWindow {
    predictions: Vec<i32>,
    batch_size: usize,
}
type Verified = InferenceResult<Option<VerifiedWindow>>;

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
    cancellation: Option<skippy_inference_api::CancellationToken>,
    complete: Completion,
}

pub(crate) fn enabled() -> bool {
    enabled_by(env::var("SKIPPY_SHARED_VERIFY").ok().as_deref())
}

/// Complete causal targets share compatible windows unless explicitly disabled.
fn enabled_by(setting: Option<&str>) -> bool {
    setting != Some("0")
}

impl IterationScheduler {
    pub(crate) fn execute_verification_timed<T: Send + 'static>(
        &self,
        request: RuntimeVerificationRequest,
        cancellation: Option<&skippy_inference_api::CancellationToken>,
        finish: impl FnOnce(&mut RuntimeState, Vec<i32>, usize) -> InferenceResult<T> + Send + 'static,
    ) -> InferenceResult<SchedulerRuntimeOutcome<Option<T>>> {
        let (reply, result) = std_mpsc::sync_channel(1);
        let enqueued_at = Instant::now();
        let operation = VerificationOperation {
            request,
            cancellation: cancellation.cloned(),
            complete: Box::new(move |runtime, predictions, timing| {
                let finish_started = Instant::now();
                let value = predictions.and_then(|predictions| {
                    predictions
                        .map(|window| {
                            let runtime =
                                runtime.expect("verified window completion requires runtime");
                            finish(runtime, window.predictions, window.batch_size)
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

fn take_batch(
    queue: &mut VecDeque<VerificationOperation>,
    lanes: usize,
    budget: usize,
    allow_singleton_skip: bool,
) -> (Vec<VerificationOperation>, bool) {
    let Some(first) = queue.front() else {
        return (Vec::new(), false);
    };
    if first.request.token_ids.is_empty() {
        return (vec![queue.pop_front().expect("checked non-empty")], false);
    }
    let capability = VerifyBatchCapability {
        max_lanes: NonZeroUsize::new(lanes.max(1)).expect("at least one verify lane"),
        max_tokens: NonZeroUsize::new(budget.max(1)).expect("at least one verify token"),
    };
    let (selected_sessions, skipped) = {
        let mut candidates = Vec::with_capacity(queue.len());
        for operation in queue.iter() {
            let Some(width) = NonZeroUsize::new(operation.request.token_ids.len()) else {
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
        let sessions: HashSet<String> = selection
            .selected()
            .iter()
            .map(|candidate| candidate.session.to_string())
            .collect();
        (sessions, skipped)
    };
    let mut remaining_sessions = selected_sessions;
    let mut batch = Vec::with_capacity(remaining_sessions.len());
    let mut deferred = VecDeque::with_capacity(queue.len());
    for operation in std::mem::take(queue) {
        if remaining_sessions.remove(operation.request.session_id.as_str()) {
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
        for operation in std::mem::take(&mut self.verifications) {
            if let Err(error) =
                ensure_direct_iteration_active(None, operation.cancellation.as_ref())
            {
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
        let next_completion_eta = (mode == DraftExecutionMode::OffPrimary)
            .then(|| self.direct_sessions.predicted_off_primary_draft_eta())
            .flatten();
        plan_verify_gather(
            mode,
            OffPrimaryDraftSnapshot {
                speculating_lanes,
                queued_verifications: queued,
                in_flight_off_primary,
                next_completion_eta,
                max_verify_lanes: NonZeroUsize::new(self.max_direct_batch_size.max(1))
                    .expect("at least one verify lane"),
                base_decode_window: self.batch_policy.tuning().decode_window,
                max_off_primary_wait: DEFAULT_OFF_PRIMARY_GATHER_CAP,
            },
        )
    }

    pub(super) fn coalesce_verifications(&mut self) -> bool {
        self.prune_cancelled_verifications();
        if self.verifications.is_empty() {
            return true;
        }
        let initial = self.verify_gather_plan();
        let mut idle_budget = initial.gather_window;
        for _ in 0..self.max_commands_per_turn {
            let plan = self.verify_gather_plan();
            idle_budget = idle_budget.min(plan.gather_window);
            if self.verifications.is_empty()
                || self.verifications.len() >= plan.verify_target.get()
                || idle_budget.is_zero()
            {
                break;
            }
            let started = Instant::now();
            let span = ActiveSpan::start(
                self.telemetry.as_ref(),
                "stage.scheduler_verifications_coalesce",
                SpanLevel::Debug,
            );
            let received = self.commands.recv_timeout(idle_budget);
            span.end();
            idle_budget = idle_budget.saturating_sub(started.elapsed());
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
        for operation in std::mem::take(&mut self.verifications) {
            if let Err(error) =
                ensure_direct_iteration_active(None, operation.cancellation.as_ref())
            {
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
        let (valid, skipped) = take_batch(
            &mut self.verifications,
            self.max_direct_batch_size,
            self.max_verify_iteration_tokens,
            !self.skipped_singleton_verify,
        );
        self.skipped_singleton_verify = skipped;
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
                        let timing = VerificationTiming {
                            lock_started,
                            hold_started,
                            verify_share_ms,
                        };
                        for (operation, output) in valid.into_iter().zip(outputs) {
                            (operation.complete)(
                                Some(&mut runtime),
                                Ok(Some(VerifiedWindow {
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
                for operation in valid {
                    let request = &operation.request;
                    let lane_started = Instant::now();
                    let output = runtime
                        .verify_tokens_sampled(
                            &request.session_id,
                            &request.token_ids,
                            request.sampling.as_ref(),
                        )
                        .map(|predictions| {
                            Some(VerifiedWindow {
                                predictions,
                                batch_size: 1,
                            })
                        })
                        .map_err(openai_backend_error);
                    let verify_share_ms = lane_started.elapsed().as_secs_f64() * 1000.0;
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
