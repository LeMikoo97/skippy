//! Collects ready draft lanes before submitting a shared draft forward.
use std::collections::HashSet;
use std::num::NonZeroUsize;

use super::*;
use crate::runtime_state::draft_batch::RuntimeDraftRequest;
use skippy_runtime::{DraftKind, DraftProposal};
use skippy_scheduler::{DraftCandidate, DraftPlan, should_yield_draft_coalesce};

#[cfg(test)]
pub(super) mod tests;

type DraftResult = InferenceResult<SchedulerRuntimeOutcome<Option<DraftProposal>>>;

pub(super) struct DraftOperation {
    request: RuntimeDraftRequest,
    cancellation: Option<skippy_inference_api::CancellationToken>,
    enqueued_at: Instant,
    reply: std_mpsc::SyncSender<DraftResult>,
}

impl DraftOperation {
    fn complete(
        self,
        result: InferenceResult<Option<DraftProposal>>,
        lock_started: Instant,
        hold_started: Instant,
        hold_ms: f64,
    ) {
        let outcome = result.map(|value| SchedulerRuntimeOutcome {
            value,
            queue_wait_ms: lock_started.duration_since(self.enqueued_at).as_secs_f64() * 1000.0,
            runtime_lock_wait_ms: hold_started.duration_since(lock_started).as_secs_f64() * 1000.0,
            runtime_lock_hold_ms: hold_ms,
        });
        let _ = self.reply.send(outcome);
    }
}

pub(crate) fn enabled() -> bool {
    enabled_by(env::var("SKIPPY_SHARED_DRAFT").ok().as_deref())
}

/// Sharing is capability checked at submission; zero retains independent work.
fn enabled_by(setting: Option<&str>) -> bool {
    setting != Some("0")
}

impl IterationScheduler {
    /// Draft work never mutates target positions; express the barrier rule in
    /// the operation kind, independently of its diagnostic label.
    pub(crate) fn execute_independent_draft<T: Send + 'static>(
        &self,
        label: &'static str,
        operation: impl FnOnce(&mut RuntimeState) -> InferenceResult<T> + Send + 'static,
    ) -> InferenceResult<T> {
        let (mut operation, result) = runtime_operation(label, operation);
        operation.kind = RuntimeOperationKind::Draft;
        self.enqueue_command(
            SchedulerCommand::ExecuteRuntime(operation),
            WhenQueueFull::Wait {
                deadline: None,
                cancellation: None,
            },
        )?;
        result
            .recv()
            .map_err(|error| {
                InferenceError::backend(format!("iteration scheduler stopped: {error}"))
            })?
            .map(|outcome| outcome.value)
    }

    pub(crate) fn execute_draft_timed(
        &self,
        request: RuntimeDraftRequest,
        cancellation: Option<&skippy_inference_api::CancellationToken>,
    ) -> DraftResult {
        let (reply, result) = std_mpsc::sync_channel(1);
        self.enqueue_command(
            SchedulerCommand::Draft(DraftOperation {
                request,
                cancellation: cancellation.cloned(),
                enqueued_at: Instant::now(),
                reply,
            }),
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

fn take_drafts(
    queue: &mut VecDeque<DraftOperation>,
    lanes: usize,
) -> (Option<DraftKind>, Vec<DraftOperation>) {
    let Some(head_kind) = queue.front().map(|op| op.request.kind) else {
        return (None, Vec::new());
    };
    let cap = NonZeroUsize::new(lanes.max(1)).expect("at least one draft lane");
    let selected_sessions: HashSet<String> = {
        let mut blocked_sessions = HashSet::new();
        let mut eligible = Vec::with_capacity(queue.len());
        for op in queue.iter() {
            let session = op.request.session_id.as_str();
            if op.request.kind != head_kind {
                blocked_sessions.insert(session);
                continue;
            }
            if !blocked_sessions.contains(session) {
                eligible.push(DraftCandidate {
                    session,
                    max_tokens: op.request.max_tokens,
                });
            }
        }
        DraftPlan::new(eligible, cap)
            .selected()
            .iter()
            .map(|candidate| candidate.session.to_string())
            .collect()
    };
    let mut remaining_sessions = selected_sessions;
    let mut batch = Vec::with_capacity(remaining_sessions.len());
    let mut deferred = VecDeque::with_capacity(queue.len());
    for operation in std::mem::take(queue) {
        if operation.request.kind == head_kind
            && remaining_sessions.remove(operation.request.session_id.as_str())
        {
            batch.push(operation);
        } else {
            deferred.push_back(operation);
        }
    }
    *queue = deferred;
    (Some(head_kind), batch)
}

impl SchedulerWorker {
    fn prune_cancelled_drafts(&mut self) {
        if !self.drafts.iter().any(|op| {
            op.cancellation
                .as_ref()
                .is_some_and(skippy_inference_api::CancellationToken::is_cancelled)
        }) {
            return;
        }
        let now = Instant::now();
        let mut live = VecDeque::with_capacity(self.drafts.len());
        for operation in std::mem::take(&mut self.drafts) {
            if let Err(error) =
                ensure_direct_iteration_active(None, operation.cancellation.as_ref())
            {
                operation.complete(Err(error), now, now, 0.0);
            } else {
                live.push_back(operation);
            }
        }
        self.drafts = live;
    }

    pub(super) fn coalesce_drafts(&mut self) -> bool {
        self.prune_cancelled_drafts();
        if self.drafts.is_empty() || should_yield_draft_coalesce(self.verifications.len()) {
            return true;
        }
        let Gather { target, window } = self.batch_policy.gather_speculative(
            self.direct_sessions.speculating().max(self.drafts.len()),
            self.drafts.len(),
            self.max_direct_batch_size,
        );
        let mut idle_budget = window;
        for _ in 0..self.max_commands_per_turn {
            if self.drafts.is_empty()
                || should_yield_draft_coalesce(self.verifications.len())
                || self.drafts.len() >= target
                || idle_budget.is_zero()
            {
                break;
            }
            let started = Instant::now();
            let span = ActiveSpan::start(
                self.telemetry.as_ref(),
                "stage.scheduler_drafts_coalesce",
                SpanLevel::Debug,
            );
            let received = self.commands.recv_timeout(idle_budget);
            span.end();
            idle_budget = idle_budget.saturating_sub(started.elapsed());
            match received {
                Ok(SchedulerCommand::Shutdown) | Err(std_mpsc::RecvTimeoutError::Disconnected) => {
                    self.begin_shutdown();
                    self.fail_all(InferenceError::backend("iteration scheduler stopped"));
                    return false;
                }
                Ok(command) => {
                    self.handle_command(command);
                    self.prune_cancelled_drafts();
                }
                Err(std_mpsc::RecvTimeoutError::Timeout) => break,
            }
        }
        true
    }

    pub(super) fn run_draft_batch(&mut self) {
        if self.drafts.is_empty() {
            return;
        }
        let lock_started = Instant::now();
        let mut runtime = lock_runtime(&self.runtime);
        let hold_started = Instant::now();
        let mut live = VecDeque::with_capacity(self.drafts.len());
        for operation in std::mem::take(&mut self.drafts) {
            if let Err(error) =
                ensure_direct_iteration_active(None, operation.cancellation.as_ref())
            {
                operation.complete(Err(error), lock_started, hold_started, 0.0);
            } else if runtime.session_token_count(&operation.request.session_id)
                != Some(operation.request.base_position)
            {
                operation.complete(Ok(None), lock_started, hold_started, 0.0);
            } else {
                live.push_back(operation);
            }
        }
        self.drafts = live;
        let (batch_kind, valid) = take_drafts(&mut self.drafts, self.max_direct_batch_size);
        let mut shared_lanes = 0;
        if !valid.is_empty() {
            let participating = valid.len();
            let requests: Vec<_> = valid.iter().map(|operation| &operation.request).collect();
            let propose_started = Instant::now();
            let result = runtime.propose_draft_batch(&requests);
            let share_ms =
                propose_started.elapsed().as_secs_f64() * 1000.0 / participating.max(1) as f64;
            match result {
                Ok(output) => {
                    shared_lanes = output.shared_lanes;
                    for (operation, proposal) in valid.into_iter().zip(output.proposals) {
                        operation.complete(Ok(proposal), lock_started, hold_started, share_ms);
                    }
                }
                Err(error) => {
                    let error = openai_backend_error(error);
                    for operation in valid {
                        operation.complete(
                            Err(error.clone()),
                            lock_started,
                            hold_started,
                            share_ms,
                        );
                    }
                }
            }
        }
        self.active_runtime_sessions = runtime.active_session_count();
        drop(runtime);
        self.record_compute(hold_started.elapsed());
        if shared_lanes > 1
            && let Some(telemetry) = &self.telemetry
        {
            let mut attrs =
                BTreeMap::from([("skippy.draft.batch_size".to_string(), json!(shared_lanes))]);
            if let Some(kind) = batch_kind {
                attrs.insert("skippy.draft.kind".to_string(), json!(kind.as_str()));
            }
            telemetry.emit("stage.shared_draft", attrs);
        }
    }

    pub(super) fn has_draft_for(&self, session_id: &str) -> bool {
        self.drafts
            .iter()
            .any(|operation| operation.request.session_id == session_id)
    }

    pub(super) fn fail_drafts(&mut self, error: &InferenceError) {
        let now = Instant::now();
        for operation in self.drafts.drain(..) {
            operation.complete(Err(error.clone()), now, now, 0.0);
        }
    }
}
