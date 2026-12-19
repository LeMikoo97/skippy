//! Execute admitted direct iterations under one native runtime lease.

use super::step_telemetry::{insert_kv_used_cells, sample_kv_used_cells};
use super::*;
use skippy_runtime::{IterationBatchOutput, PartialBatchExecution};

#[cfg(test)]
mod ordered_reply_tests;

type Runnable = (DirectIteration, Option<RuntimeSessionAlignStats>);

struct BatchTiming {
    wait: Vec<f64>,
    lock_wait_ms: f64,
    lock_hold_ms: f64,
    kv_used_cells: Option<u64>,
    max_context_tokens: u64,
}

impl SchedulerWorker {
    /// What one direct batch may hold.
    pub(super) fn batch_limits(&self) -> BatchLimits {
        let tuning = self.batch_policy.tuning();
        BatchLimits {
            lanes: self.direct_group_batch_size,
            token_budget: self.max_direct_iteration_tokens,
            prefill_prompts: tuning.prefill_prompts,
            mixing: tuning.mixing,
        }
    }

    /// Align and execute a direct batch, then deliver each request's own result.
    pub(super) fn run_direct_iteration_batch(&mut self) {
        // The whole queue, not only the batch: a cancelled prompt waiting
        // behind older ones would otherwise hold its place until its turn.
        drop_inactive(&mut self.direct_iterations);
        if self.direct_iterations.is_empty() {
            return;
        }
        let limits = self.batch_limits();
        let had_queued_decode = self
            .direct_iterations
            .iter()
            .any(|request| matches!(request.work, IterationWork::Generation));
        let planned = self
            .step_planner
            .as_mut()
            .filter(|planner| planner.plans_batches())
            .and_then(|planner| planner.plan_batch(&mut self.direct_iterations, limits));
        let (batch, step_plan_summary) = if let Some((batch, summary)) = planned {
            (batch, Some(summary))
        } else {
            let (batch, rejection) = take_batch(
                &mut self.direct_iterations,
                self.batch_policy.as_ref(),
                self.active_runtime_sessions,
                limits,
            );
            if let (Some(rejection), Some(telemetry)) = (rejection, self.telemetry.as_ref()) {
                telemetry.emit(
                    "stage.scheduler_batch_selection_rejected",
                    BTreeMap::from([
                        (
                            "skippy.scheduler.batch_policy".to_string(),
                            json!(self.batch_policy.kind().as_str()),
                        ),
                        (
                            "skippy.scheduler.batch_rejection".to_string(),
                            json!(rejection.as_str()),
                        ),
                    ]),
                );
            }
            (batch, None)
        };
        debug_assert!(!batch.is_empty(), "validated direct queue must yield work");
        if batch.iter().any(|request| request.before_execute.is_some()) {
            while !self.drafts.is_empty() {
                self.run_draft_batch();
            }
            while !self.verifications.is_empty() {
                self.run_verification_batch();
            }
        }
        // The lease span covers lock request through release; native calls
        // made under it nest beneath it.
        let span = ActiveSpan::start(
            self.telemetry.as_ref(),
            "stage.scheduler_feature_iteration",
            SpanLevel::Debug,
        )
        .with_metrics();
        let entered = span.enter();
        let lock_started = Instant::now();
        let mut runtime = self.lock_runtime_traced();
        let lock_wait_ms = lock_started.elapsed().as_secs_f64() * 1_000.0;
        let hold_started = Instant::now();
        let align_span = ActiveSpan::start(
            self.telemetry.as_ref(),
            "stage.scheduler_align",
            SpanLevel::Debug,
        );
        let mut runnable = align_requests(&mut runtime, batch);
        align_span.end();
        if runnable.is_empty() {
            drop(entered);
            // Its lock wait and alignment were exported beneath it.
            span.end();
            return;
        }
        let requests = runnable
            .iter()
            .map(|(request, _)| RuntimeIterationBatchRequest {
                session_id: &request.session_id,
                token_ids: &request.token_ids,
                positions: &request.positions,
                sampling: request.sampling.as_ref(),
                input: request.input.as_ref(),
                sample_last: request.sample_last,
                phase: request.work.phase(),
            })
            .collect::<Vec<_>>();
        #[cfg(test)]
        if requests
            .iter()
            .any(|request| request.session_id == tests::PANICKING_DIRECT_SESSION)
        {
            panic!("direct iteration batch panicked");
        }
        let selections = runnable
            .iter()
            .map(|(request, _)| request.selected_tokens.as_deref().unwrap_or_default())
            .collect::<Vec<_>>();
        let wait = runnable
            .iter()
            .map(|(request, _)| request.enqueued_at.elapsed().as_secs_f64() * 1_000.0)
            .collect();
        let step_started = Instant::now();
        let result = runtime.iteration_batch_scored(&requests, &selections);
        let step_elapsed = step_started.elapsed();
        let hold = hold_started.elapsed();
        let eog_flags = match &result {
            Ok((output, _)) => sample_eog_flags(&runtime, &runnable, output),
            Err(_) => Vec::new(),
        };
        let kv_used_cells = runnable.first().and_then(|(request, _)| {
            sample_kv_used_cells(self.telemetry.as_ref(), &mut runtime, &request.session_id)
        });
        runtime.refresh_shared_kv_usage();
        let max_context_tokens = deepest_context(&runtime, &runnable);
        drop(runtime);
        let executed = match &result {
            Ok(_) => runnable.len(),
            Err(error) => error
                .downcast_ref::<PartialBatchExecution>()
                .map_or(0, PartialBatchExecution::executed),
        };
        complete_prefix(&mut runnable, executed);
        drop(entered);
        self.record_compute(hold);
        if result.is_ok()
            && let Some(planner) = self.step_planner.as_mut()
        {
            planner.observe_step(
                runnable.iter().map(|(request, _)| request),
                max_context_tokens,
                step_elapsed,
                had_queued_decode,
            );
        }
        let timing = BatchTiming {
            wait,
            lock_wait_ms,
            lock_hold_ms: hold.as_secs_f64() * 1_000.0,
            kv_used_cells,
            max_context_tokens,
        };
        self.record_direct_batch(&runnable, &timing, step_plan_summary, span);
        let reply_span = ActiveSpan::start(
            self.telemetry.as_ref(),
            "stage.scheduler_reply",
            SpanLevel::Debug,
        );
        match result {
            Ok((output, scores)) => {
                let next_steps = send_outputs(runnable, output, scores, &eog_flags, timing);
                self.direct_iterations.extend(next_steps);
            }
            Err(error) => fail_requests(runnable, openai_backend_error(error)),
        }
        reply_span.end();
    }

    /// Record execution and timing evidence for one native direct batch, and
    /// end its lease span linked to every request it served.
    fn record_direct_batch(
        &self,
        requests: &[Runnable],
        timing: &BatchTiming,
        step_plan: Option<StepPlanSummary>,
        mut span: ActiveSpan,
    ) {
        let decode_steps = requests
            .iter()
            .filter(|(request, _)| request.work == IterationWork::Generation)
            .count();
        self.compute_meter.record_decode_tokens(decode_steps as u64);
        resource_metrics::record_decode_tokens(decode_steps as u64);
        resource_metrics::record_scheduler(
            self.active_runtime_sessions,
            self.direct_iterations.len(),
            requests.len(),
        );
        if self
            .telemetry
            .as_ref()
            .is_some_and(Telemetry::is_debug_enabled)
        {
            let mut attrs = BTreeMap::from([
                (
                    "skippy.scheduler.batch_size".to_string(),
                    json!(requests.len()),
                ),
                (
                    "skippy.scheduler.token_count".to_string(),
                    json!(
                        requests
                            .iter()
                            .map(|(r, _)| r.token_ids.len())
                            .sum::<usize>()
                    ),
                ),
                // A prefill chunk and a decode step cost very different amounts, and attention
                // grows with the deepest context, so an iteration's time needs its mix.
                (
                    "skippy.scheduler.prefill_requests".to_string(),
                    json!(requests.len() - decode_steps),
                ),
                (
                    "skippy.scheduler.prefill_tokens".to_string(),
                    json!(
                        requests
                            .iter()
                            .filter(|(r, _)| r.work.phase() == IterationBatchPhase::Prefill)
                            .map(|(r, _)| r.token_ids.len())
                            .sum::<usize>()
                    ),
                ),
                (
                    "skippy.scheduler.decode_requests".to_string(),
                    json!(decode_steps),
                ),
                (
                    "skippy.scheduler.max_context_tokens".to_string(),
                    json!(timing.max_context_tokens),
                ),
                (
                    "skippy.scheduler.batch_wait_max_ms".to_string(),
                    json!(timing.wait.iter().copied().fold(0.0_f64, f64::max)),
                ),
                (
                    "skippy.scheduler.runtime_lock_wait_ms".to_string(),
                    json!(timing.lock_wait_ms),
                ),
                (
                    "skippy.scheduler.runtime_lock_hold_ms".to_string(),
                    json!(timing.lock_hold_ms),
                ),
            ]);
            insert_kv_used_cells(&mut attrs, timing.kv_used_cells);
            if let Some(summary) = step_plan {
                attrs.insert(
                    "skippy.scheduler.step_policy".to_string(),
                    json!(summary.policy),
                );
                attrs.insert(
                    "skippy.scheduler.step_class".to_string(),
                    json!(format!("{:?}", summary.class)),
                );
                attrs.insert(
                    "skippy.scheduler.step_predicted_ms".to_string(),
                    json!(summary.predicted_ms),
                );
                attrs.insert(
                    "skippy.scheduler.step_predicted_stall_ms".to_string(),
                    json!(summary.predicted_stall_ms),
                );
                attrs.insert(
                    "skippy.scheduler.step_shrunk".to_string(),
                    json!(summary.shrunk),
                );
                attrs.insert(
                    "skippy.scheduler.step_held".to_string(),
                    json!(summary.held.total()),
                );
                attrs.insert(
                    "skippy.scheduler.step_held_stall_cap".to_string(),
                    json!(summary.held.stall_cap),
                );
                attrs.insert(
                    "skippy.scheduler.step_held_later_group".to_string(),
                    json!(summary.held.later_group),
                );
                attrs.insert(
                    "skippy.scheduler.step_held_barrier".to_string(),
                    json!(summary.held.barrier),
                );
                attrs.insert(
                    "skippy.scheduler.step_held_step_full".to_string(),
                    json!(summary.held.step_full),
                );
                if summary.held.not_chosen > 0 {
                    attrs.insert(
                        "skippy.scheduler.step_held_not_chosen".to_string(),
                        json!(summary.held.not_chosen),
                    );
                }
            }
            // Every policy prices captures and observes steps, so its cost model and
            // stall cap are reported whether or not the policy planned this batch.
            if let Some(planner) = self.step_planner.as_ref() {
                let debug = planner.debug_telemetry();
                attrs.insert(
                    "skippy.scheduler.step_cost.observed".to_string(),
                    json!(debug.observed_steps),
                );
                for (key, value) in debug.policy {
                    attrs.insert(format!("skippy.scheduler.step_policy.{key}"), json!(value));
                }
                for (name, value) in debug.cost_terms {
                    attrs.insert(format!("skippy.scheduler.step_cost.{name}"), json!(value));
                }
            }
            requests
                .iter()
                .filter_map(|(request, _)| trace_context::sequence_context(&request.session_id))
                .for_each(|context| span.link(context));
            span.extend_attributes(attrs);
        }
        span.end();
    }
}

/// Remove stopped or cancelled requests before a direct batch enters native
/// execution. Complete caller-stopped decode streams cleanly and fail every
/// queued request that is cancelled or past its deadline.
pub(super) fn drop_inactive(queue: &mut VecDeque<DirectIteration>) {
    *queue = std::mem::take(queue)
        .into_iter()
        .filter_map(|mut request| {
            if request.reply.complete_if_stopped() {
                return None;
            }
            match request.ensure_active() {
                Ok(()) => Some(request),
                Err(error) => {
                    request.fail(error);
                    None
                }
            }
        })
        .collect();
}

/// The longest session once the batch has run, which is what its deepest
/// attention addressed. Positions cannot say: a prefill chunk leaves them
/// empty and continues its session.
fn deepest_context(runtime: &RuntimeState, requests: &[Runnable]) -> u64 {
    requests
        .iter()
        .filter_map(|(request, _)| runtime.session_token_count(&request.session_id))
        .max()
        .unwrap_or(0)
}

/// Align every retained request with its session's current token position,
/// running any attached pre-execution hook first under the same runtime lock.
fn align_requests(runtime: &mut RuntimeState, batch: Vec<DirectIteration>) -> Vec<Runnable> {
    batch
        .into_iter()
        .filter_map(|mut request| {
            if request.reply.complete_if_stopped() {
                return None;
            }
            let alignment = request.ensure_active().and_then(|()| {
                if let Some(before_execute) = request.before_execute.take() {
                    let mut global = GlobalRuntimeMutation::from_global_worker_lock(runtime);
                    before_execute(&mut global)?;
                }
                match request.target_token_count {
                    Some(target) => align_request(runtime, &request, target),
                    None => Ok(None),
                }
            });
            match alignment {
                Ok(alignment) => Some((request, alignment)),
                Err(error) => {
                    request.fail(error);
                    None
                }
            }
        })
        .collect()
}

/// Align one request or report its error without corrupting the remaining batch.
fn align_request(
    runtime: &mut RuntimeState,
    request: &DirectIteration,
    target: u64,
) -> InferenceResult<Option<RuntimeSessionAlignStats>> {
    if request.selected_tokens.is_some() && !runtime.model.supports_causal_readout() {
        return Err(InferenceError::unsupported(
            "loaded stage does not support causal readouts",
        ));
    }
    let alignment = runtime
        .align_session_to_token_count_if_ahead(&request.session_id, target)
        .map_err(openai_backend_error)?;
    if request.selected_tokens.is_some()
        && runtime
            .session_token_count(&request.session_id)
            .unwrap_or(0)
            != target
    {
        return Err(InferenceError::invalid_request(
            "decision readout position does not match session prefix",
        ));
    }
    Ok(alignment)
}

/// The runtime counts completed requests in native order, after selection
/// and alignment. A failed batch has no usable replies, even for that prefix.
fn complete_prefix(runnable: &mut [Runnable], executed: usize) {
    for (request, _) in runnable.iter_mut().take(executed) {
        if let Some(reservation) = request.reservation.take() {
            reservation.complete();
        }
    }
}

/// Deliver the same terminal failure to every affected request.
fn fail_requests(requests: Vec<Runnable>, error: InferenceError) {
    for (request, _) in requests {
        request.fail(error.clone());
    }
}

/// Map sparse native predictions back to their original request slots.
fn prediction_slots(
    output: &IterationBatchOutput,
    count: usize,
    score_count: usize,
) -> InferenceResult<Vec<Option<i32>>> {
    if output.request_outputs.len() != count || score_count != count {
        return Err(InferenceError::backend(format!(
            "scheduler returned {} outputs and {score_count} readouts for {count} requests",
            output.request_outputs.len()
        )));
    }
    let mut predicted = vec![None; count];
    for sample in &output.samples {
        let Some(slot) = predicted.get_mut(sample.request_index) else {
            return Err(InferenceError::backend(format!(
                "scheduler sample references request {}, but only {count} requests ran",
                sample.request_index
            )));
        };
        if slot.replace(sample.predicted_token).is_some() {
            return Err(InferenceError::backend(format!(
                "scheduler returned duplicate sample for request {}",
                sample.request_index
            )));
        }
    }
    Ok(predicted)
}

fn sample_eog_flags(
    runtime: &RuntimeState,
    runnable: &[Runnable],
    output: &IterationBatchOutput,
) -> Vec<bool> {
    let mut flags = vec![false; runnable.len()];
    for sample in &output.samples {
        if let Some(((request, _), flag)) = runnable
            .get(sample.request_index)
            .zip(flags.get_mut(sample.request_index))
            && request.reply.stops_on_eog()
            && sample.predicted_token >= 0
        {
            *flag = runtime
                .token_is_eog(sample.predicted_token)
                .unwrap_or(false);
        }
    }
    flags
}

/// Deliver frames, predictions, scores and timing to their matching request
/// owners, returning any auto-advanced next steps for active decode streams.
fn send_outputs(
    requests: Vec<Runnable>,
    output: IterationBatchOutput,
    scores: Vec<Vec<f32>>,
    eog_flags: &[bool],
    timing: BatchTiming,
) -> Vec<DirectIteration> {
    let predicted = match prediction_slots(&output, requests.len(), scores.len()) {
        Ok(predicted) => predicted,
        Err(error) => {
            fail_requests(requests, error);
            return Vec::new();
        }
    };
    let batch_size = requests.len();
    let mut next_steps = Vec::new();
    for (
        index,
        (((((request, session_alignment), output), predicted), batch_wait_ms), log_probabilities),
    ) in requests
        .into_iter()
        .zip(output.request_outputs)
        .zip(predicted)
        .zip(timing.wait)
        .zip(scores)
        .enumerate()
    {
        let consumed_tokens = request.token_ids.len();
        let is_eog = eog_flags.get(index).copied().unwrap_or(false);
        let outcome = SchedulerIterationOutcome {
            predicted: predicted.unwrap_or(-1),
            consumed_tokens,
            log_probabilities,
            output,
            batch_size,
            batch_wait_ms,
            elapsed_ms: request.enqueued_at.elapsed().as_secs_f64() * 1_000.0,
            runtime_lock_wait_ms: timing.lock_wait_ms,
            runtime_lock_hold_ms: timing.lock_hold_ms,
            session_alignment,
        };
        if let Some(next_step) = request.reply.send_and_advance(
            request.session_id,
            request.sampling,
            request.step_meta,
            request.deadline,
            request.cancellation,
            outcome,
            is_eog,
        ) {
            next_steps.push(next_step);
        }
    }
    next_steps
}
