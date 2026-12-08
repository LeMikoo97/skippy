//! The reply side of one direct iteration request.
//!
//! A caller waits on its result channel while also holding a sender for it,
//! so the channel never reports disconnection. If the worker dropped a
//! request without answering, for example while unwinding from a panic in
//! the batch that held it, the caller would wait forever. A [`DirectReply`]
//! that is dropped unanswered sends an error instead.

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc as std_mpsc;
use std::time::Instant;

use skippy_inference_api::{InferenceError, InferenceResult};
use skippy_runtime::SamplingConfig;

use super::iteration_work::{IterationWork, StepRequestMeta};
use super::{DirectIteration, SchedulerIterationOutcome, ensure_direct_iteration_active};

type ReplySender = std_mpsc::SyncSender<InferenceResult<SchedulerIterationOutcome>>;

pub(super) enum DirectDecodeEvent {
    Step(Box<SchedulerIterationOutcome>),
    Complete,
    Error(InferenceError),
}

pub(super) struct DirectDecodeContinuation {
    pub(super) remaining_steps: usize,
    pub(super) ignore_eos: bool,
    pub(super) stop: Arc<AtomicBool>,
}

enum ReplyKind {
    One(ReplySender),
    Stream {
        sender: std_mpsc::Sender<DirectDecodeEvent>,
        continuation: DirectDecodeContinuation,
    },
}

pub(super) struct DirectReply(Option<ReplyKind>);

impl DirectReply {
    pub(super) fn stream(
        sender: std_mpsc::Sender<DirectDecodeEvent>,
        continuation: DirectDecodeContinuation,
    ) -> Self {
        Self(Some(ReplyKind::Stream {
            sender,
            continuation,
        }))
    }

    pub(super) fn stops_on_eog(&self) -> bool {
        matches!(
            self.0,
            Some(ReplyKind::Stream {
                ref continuation,
                ..
            }) if !continuation.ignore_eos
        )
    }

    /// Complete a queued streaming decode step when the caller has already
    /// stopped consuming, avoiding an unnecessary native forward pass.
    pub(super) fn complete_if_stopped(&mut self) -> bool {
        let stopped = matches!(
            self.0,
            Some(ReplyKind::Stream {
                ref continuation,
                ..
            }) if continuation.stop.load(Ordering::Acquire)
        );
        if !stopped {
            return false;
        }
        if let Some(ReplyKind::Stream { sender, .. }) = self.0.take() {
            let _ = sender.send(DirectDecodeEvent::Complete);
        }
        true
    }

    /// Answers the request.
    pub(super) fn send(mut self, result: InferenceResult<SchedulerIterationOutcome>) {
        match self.0.take() {
            Some(ReplyKind::One(sender)) => {
                let _ = sender.send(result);
            }
            Some(ReplyKind::Stream { sender, .. }) => match result {
                Ok(outcome) => {
                    if sender
                        .send(DirectDecodeEvent::Step(Box::new(outcome)))
                        .is_ok()
                    {
                        let _ = sender.send(DirectDecodeEvent::Complete);
                    }
                }
                Err(error) => {
                    let _ = sender.send(DirectDecodeEvent::Error(error));
                }
            },
            None => {}
        }
    }

    /// Delivers `outcome` and, for an active decode stream that has not hit
    /// its token limit, EOG, caller stop, or cancellation, returns the next
    /// 1-token [`DirectIteration`] to enqueue on the worker.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn send_and_advance(
        mut self,
        session_id: String,
        sampling: Option<SamplingConfig>,
        step_meta: StepRequestMeta,
        deadline: Option<Instant>,
        cancellation: Option<skippy_inference_api::CancellationToken>,
        outcome: SchedulerIterationOutcome,
        is_eog: bool,
    ) -> Option<DirectIteration> {
        match self.0.take() {
            Some(ReplyKind::One(sender)) => {
                let _ = sender.send(Ok(outcome));
                None
            }
            Some(ReplyKind::Stream {
                sender,
                continuation,
            }) => {
                let next_token = outcome.predicted;
                let active =
                    ensure_direct_iteration_active(deadline, cancellation.as_ref()).is_ok();
                let should_stop_eog = !continuation.ignore_eos && is_eog;
                let can_advance = next_token >= 0
                    && !should_stop_eog
                    && continuation.remaining_steps > 0
                    && !continuation.stop.load(Ordering::Acquire)
                    && active;
                if sender
                    .send(DirectDecodeEvent::Step(Box::new(outcome)))
                    .is_err()
                {
                    return None;
                }
                if can_advance {
                    Some(DirectIteration {
                        session_id,
                        target_token_count: None,
                        token_ids: vec![next_token],
                        positions: Vec::new(),
                        sampling,
                        input: None,
                        sample_last: true,
                        selected_tokens: None,
                        work: IterationWork::Generation,
                        step_meta: StepRequestMeta {
                            produced_tokens: step_meta.produced_tokens.saturating_add(1),
                            context_tokens: step_meta.context_tokens.saturating_add(1),
                            ..step_meta
                        },
                        deadline,
                        cancellation,
                        before_execute: None,
                        enqueued_at: Instant::now(),
                        reservation: None,
                        reply: Self::stream(
                            sender,
                            DirectDecodeContinuation {
                                remaining_steps: continuation.remaining_steps - 1,
                                ignore_eos: continuation.ignore_eos,
                                stop: continuation.stop,
                            },
                        ),
                    })
                } else {
                    let _ = sender.send(DirectDecodeEvent::Complete);
                    None
                }
            }
            None => None,
        }
    }
}

impl From<ReplySender> for DirectReply {
    fn from(sender: ReplySender) -> Self {
        Self(Some(ReplyKind::One(sender)))
    }
}

impl Drop for DirectReply {
    fn drop(&mut self) {
        match self.0.take() {
            Some(ReplyKind::One(sender)) => {
                // Each request gets one answer, so the slot is free; never block,
                // since this can run while unwinding.
                let _ = sender.try_send(Err(InferenceError::backend(
                    "iteration scheduler dropped the request without answering",
                )));
            }
            Some(ReplyKind::Stream { sender, .. }) => {
                let _ = sender.send(DirectDecodeEvent::Error(InferenceError::backend(
                    "iteration scheduler dropped the request without answering",
                )));
            }
            None => {}
        }
    }
}
