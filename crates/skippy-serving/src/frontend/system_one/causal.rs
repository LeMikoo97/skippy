//! Causal questions use independent, admitted scheduler sequences.

use futures_util::{StreamExt, stream};
use skippy_inference_api::system_one::SystemOneQuestion;
use skippy_inference_api::system_one::{DecisionReadout, DecisionReadoutUsage};
use skippy_inference_api::{
    CancellationToken, InferenceError, InferenceRequestContext, InferenceResult, SystemOneRequest,
    SystemOneResponse,
};
use skippy_runtime::DecisionOutput;
use skippy_runtime::decision::calibration::DecisionCalibration;
use skippy_runtime::decision::causal::{DecisionPlan, ReadoutMethod, normalize_candidate_scores};
use std::sync::Arc;

/// Probability semantics served when no calibration is applied.
pub(super) const UNCALIBRATED_SEMANTICS: &str =
    "relative_candidate_probability_not_calibrated_truth";
/// Probability semantics served when temperature-scaled calibration is applied.
pub(super) const CALIBRATED_SEMANTICS: &str = "calibrated_temperature_scaled_v1";

/// Question kind for a plan question, used to pick its calibration temperature.
fn question_kind<'a>(
    request: &'a SystemOneRequest,
    plan: &DecisionPlan,
    question: usize,
) -> Option<&'a str> {
    let key = plan.questions.get(question)?.key.as_str();
    match request.questions.get(key)? {
        SystemOneQuestion::Noul { .. } => Some("noul"),
        SystemOneQuestion::Choice { .. } => Some("choice"),
        SystemOneQuestion::Score { .. } => Some("score"),
    }
}
use crate::frontend::StageOpenAiBackend;
use crate::frontend::generation::{
    GenerationAdmissionScheduling, GenerationAdmissionWork, InferenceCacheHints,
    InferenceGenerationIds, generation_ids,
};
use crate::frontend::util::openai_backend_error;

mod cache;
mod preparation;
mod sequence;

#[derive(Clone, Debug)]
struct ReadoutJob {
    question: usize,
    candidate: Option<usize>,
    prompt: Arc<Vec<i32>>,
    candidates: Vec<Vec<i32>>,
    /// None denotes cache preparation; scoring never infers its rule from cardinality.
    method: Option<ReadoutMethod>,
}

#[derive(Debug)]
struct ReadoutResult {
    scores: Vec<f64>,
    evaluated_tokens: usize,
    cached_tokens: usize,
}

#[derive(Debug)]
struct ReadoutFailure {
    error: Box<InferenceError>,
    /// Completed local steps remain work even when a later exchange fails.
    evaluated_tokens: usize,
    cached_tokens: usize,
}

impl From<InferenceError> for ReadoutFailure {
    /// Failures before execution have no completed work to report.
    fn from(error: InferenceError) -> Self {
        Self {
            error: Box::new(error),
            evaluated_tokens: 0,
            cached_tokens: 0,
        }
    }
}

struct CancelOnDrop<'a>(Option<&'a InferenceRequestContext>);
impl CancelOnDrop<'_> {
    fn disarm(mut self) {
        self.0 = None;
    }
}

impl Drop for CancelOnDrop<'_> {
    /// Cancel outstanding readout work when its frontend owner is dropped.
    fn drop(&mut self) {
        if let Some(context) = self.0 {
            context.cancel();
        }
    }
}

/// Admission and a local iteration may both finish after the caller disconnects.
fn ensure_readout_active(cancellation: &CancellationToken) -> InferenceResult<()> {
    if cancellation.is_cancelled() {
        return Err(InferenceError::cancelled("decision request cancelled"));
    }
    Ok(())
}

impl StageOpenAiBackend {
    /// Plan and serve independent decisions without tokenizing on the scheduler worker.
    pub(in crate::frontend) async fn serve_system_one(
        &self,
        request: SystemOneRequest,
        context: &InferenceRequestContext,
    ) -> InferenceResult<SystemOneResponse> {
        let cancellation = context.cancellation_token();
        let guard = CancelOnDrop(Some(context));
        ensure_readout_active(&cancellation)?;
        super::validate_request_fields(&request, &self.model_id)?;
        let decision = super::decision_request(&request)?;
        let scheduler = self.iteration_scheduler.clone();
        let has_complete_model = self.has_complete_system_one_model();
        let planning_context = context.clone();
        let plan =
            tokio::task::spawn_blocking(crate::telemetry::trace_context::propagate(move || {
                let planning_cancellation = planning_context.cancellation_token();
                let admission_cancellation = planning_cancellation.clone();
                let reader = scheduler.execute_runtime("decision-plan", move |runtime| {
                    ensure_readout_active(&admission_cancellation)?;
                    // A model with an embedded BigHead has an explicit decision
                    // backend even when its backbone is also causal. Serving
                    // one split across stages is not supported, and falling back
                    // to its logit readout would answer with other semantics.
                    if runtime.model.has_bighead() {
                        if !has_complete_model {
                            return Err(InferenceError::unsupported(
                                "System One reads through an embedded BigHead currently require a complete model on one Skippy worker",
                            ));
                        }
                        return Ok(None);
                    }
                    Ok(runtime
                        .model
                        .supports_causal_readout()
                        .then(|| runtime.model.reader()))
                })?;
                let Some(reader) = reader else {
                    return Ok(None);
                };
                // Vocabulary reads must not occupy the scheduler worker or runtime
                // lock: a request may tokenize up to 64 prompts and 1,664 labels.
                ensure_readout_active(&planning_cancellation)?;
                let result = DecisionPlan::for_reader(&reader, &decision)
                    .map(Some)
                    .map_err(|error| InferenceError::invalid_request(error.to_string()));
                drop(planning_context);
                result
            }))
            .await
            .map_err(|error| openai_backend_error(error.into()))??;
        ensure_readout_active(&cancellation)?;
        let Some(plan) = plan else {
            let backend = self.clone();
            let worker_context = context.clone();
            let result = tokio::task::spawn_blocking(crate::telemetry::trace_context::propagate(
                move || {
                    let result =
                        backend.run_system_one(request, worker_context.cancellation_token());
                    drop(worker_context);
                    result
                },
            ))
            .await
            .map_err(|error| openai_backend_error(error.into()))?;
            guard.disarm();
            return result;
        };
        validate_context(&plan, self.ctx_size)?;
        let preparation = self.warm_decision_prefixes(&plan, context).await?;
        let jobs = decision_jobs(&plan);
        let mut executor = self.clone();
        if !preparation.reuse_cache {
            // Retry in fresh sequences without touching a cache that just failed.
            // This affects only this request, not the shared backend or other users.
            executor.kv = None;
        }
        let results = executor.run_readout_jobs(jobs, context).await?;
        // No blocking jobs remain. Returning the response must not cancel
        // the caller's request context.
        guard.disarm();
        ensure_readout_active(&cancellation)?;
        decision_response(
            request,
            &plan,
            results,
            preparation.usage,
            self.decision_calibration.as_deref(),
        )
    }

    /// Run a bounded set of readout jobs and drain admitted work after cancellation.
    async fn run_readout_jobs(
        &self,
        jobs: Vec<ReadoutJob>,
        context: &InferenceRequestContext,
    ) -> InferenceResult<Vec<(ReadoutJob, ReadoutResult)>> {
        let width = self.generation_limit.current_limit().clamp(1, 64);
        let mut running = stream::iter(jobs.into_iter().map(|job| async move {
            let result = self.run_readout_job(job.clone(), context).await;
            (job, result)
        }))
        .buffer_unordered(width);
        let mut completed = Vec::new();
        let mut failure = None;
        while let Some((job, result)) = running.next().await {
            match result {
                Ok(result) => completed.push((job, result)),
                Err(error) => {
                    failure.get_or_insert(*error.error);
                    context.cancel();
                }
            }
        }
        failure.map_or(Ok(completed), Err)
    }

    /// Acquire normal generation admission before executing one independent readout job.
    async fn run_readout_job(
        &self,
        job: ReadoutJob,
        context: &InferenceRequestContext,
    ) -> Result<ReadoutResult, ReadoutFailure> {
        job.validate()?;
        let ids = readout_ids(context)?;
        let continuation = job.candidates.iter().map(Vec::len).max().unwrap_or(0);
        let work =
            GenerationAdmissionWork::new(job.prompt.len() + continuation.saturating_sub(1), 0);
        let permit = self
            .acquire_generation_admission(
                &ids,
                &context.cancellation_token(),
                work,
                GenerationAdmissionScheduling::default(),
            )
            .await?;
        let backend = self.clone();
        // The blocking worker retains any execution lease even if its
        // asynchronous owner disappears while a stage is running.
        let context = context.clone();
        tokio::task::spawn_blocking(crate::telemetry::trace_context::propagate(move || {
            let _permit = permit;
            sequence::execute(&backend, &job, &ids, &context.cancellation_token())
        }))
        .await
        .map_err(|error| ReadoutFailure::from(openai_backend_error(error.into())))?
    }
}

/// Keep the frontend identity and scope, but give each warmup and candidate
/// a distinct pair of wire IDs for its own stage attempt.
fn readout_ids(context: &InferenceRequestContext) -> InferenceResult<InferenceGenerationIds> {
    ensure_readout_active(&context.cancellation_token())?;
    Ok(generation_ids(
        InferenceCacheHints::default(),
        None,
        context,
    ))
}

/// Construct a prefill-only job that records a reusable prefix without scoring.
fn warmup_job(tokens: Vec<i32>) -> ReadoutJob {
    ReadoutJob {
        question: 0,
        candidate: None,
        prompt: Arc::new(tokens),
        candidates: Vec::new(),
        method: None,
    }
}

/// Reject questions whose prompt and teacher-forced continuation exceed context.
fn validate_context(plan: &DecisionPlan, context: usize) -> InferenceResult<()> {
    for question in &plan.questions {
        let continuation = question.candidates.iter().map(Vec::len).max().unwrap_or(0);
        if question.prompt.len() + continuation.saturating_sub(1) > context {
            return Err(InferenceError::invalid_request(format!(
                "question {:?} and its longest candidate exceed the loaded context ({context} tokens)",
                question.key,
            )));
        }
    }
    Ok(())
}

/// Expand question plans into independent selected-token or candidate-likelihood jobs.
fn decision_jobs(plan: &DecisionPlan) -> Vec<ReadoutJob> {
    plan.questions
        .iter()
        .enumerate()
        .flat_map(|(question, plan)| {
            let prompt = Arc::new(plan.prompt.clone());
            if plan.method == ReadoutMethod::SelectedTokenLogits {
                vec![ReadoutJob {
                    question,
                    candidate: None,
                    prompt,
                    candidates: plan.candidates.clone(),
                    method: Some(plan.method),
                }]
            } else {
                plan.candidates
                    .iter()
                    .enumerate()
                    .map(|(index, candidate)| ReadoutJob {
                        question,
                        candidate: Some(index),
                        prompt: prompt.clone(),
                        candidates: vec![candidate.clone()],
                        method: Some(plan.method),
                    })
                    .collect()
            }
        })
        .collect()
}

/// Reassemble unordered job completions into ordered answers and execution evidence.
fn decision_response(
    request: SystemOneRequest,
    plan: &DecisionPlan,
    results: Vec<(ReadoutJob, ReadoutResult)>,
    mut usage: DecisionReadoutUsage,
    calibration: Option<&DecisionCalibration>,
) -> InferenceResult<SystemOneResponse> {
    let mut evidence = plan
        .questions
        .iter()
        .map(|question| DecisionReadout {
            method: question.method.as_str(),
            normalization: "sum_log_probabilities",
            probability_semantics: UNCALIBRATED_SEMANTICS,
            candidate_log_probabilities: vec![f64::NAN; question.candidates.len()],
            candidate_token_counts: question.candidates.iter().map(Vec::len).collect(),
            evaluated_tokens: 0,
            cached_tokens: 0,
        })
        .collect::<Vec<_>>();
    for (job, result) in results {
        usage.evaluated_tokens += result.evaluated_tokens;
        usage.cached_tokens += result.cached_tokens;
        record_result(&mut evidence, &job, result)?;
    }
    let probabilities = evidence
        .iter()
        .enumerate()
        .map(|(question, entry)| {
            // Temperature scaling is exact on log-probability scores:
            // softmax(scores / T). Without calibration this is the identity path.
            let temperature = calibration
                .zip(question_kind(&request, plan, question))
                .map_or(1.0, |(calibration, kind)| calibration.temperature(kind));
            let scores = &entry.candidate_log_probabilities;
            if temperature == 1.0 {
                // Without calibration the answer is still the raw winner, so
                // turning calibration on or off never changes it.
                let mut probabilities =
                    normalize_candidate_scores(scores).map_err(openai_backend_error)?;
                keep_raw_winner(scores, &mut probabilities);
                return Ok(probabilities);
            }
            calibrated_probabilities(scores, temperature)
        })
        .collect::<InferenceResult<Vec<_>>>()?;
    if let Some(calibration) = calibration {
        for (question, entry) in evidence.iter_mut().enumerate() {
            let temperature = question_kind(&request, plan, question)
                .map_or(1.0, |kind| calibration.temperature(kind));
            if temperature != 1.0 {
                entry.probability_semantics = CALIBRATED_SEMANTICS;
            }
        }
    }
    // Usage describes executed inputs, including independent candidate branches
    // and preparation, so cached inputs are a subset of input_tokens.
    let input_tokens = usage.evaluated_tokens.saturating_add(usage.cached_tokens);
    let mut response = super::response(
        request,
        DecisionOutput {
            probabilities,
            input_tokens,
        },
    )?;
    response.usage.cached_tokens = u32::try_from(usage.cached_tokens).unwrap_or(u32::MAX);
    response.readouts = plan
        .questions
        .iter()
        .zip(evidence)
        .map(|(q, evidence)| (q.key.clone(), evidence))
        .collect();
    response.readout_usage = Some(usage);
    Ok(response)
}

/// softmax(scores / T) as f32 probabilities, with the selected answer fixed by
/// the raw scores.
///
/// The maximum is subtracted before the division, so a very small temperature
/// underflows the losing candidates to zero instead of overflowing to negative
/// infinity.
fn calibrated_probabilities(scores: &[f64], temperature: f64) -> InferenceResult<Vec<f32>> {
    if scores.len() < 2 || !scores.iter().all(|score| score.is_finite()) {
        return Err(InferenceError::backend(
            "candidate scores must be finite and include at least two choices",
        ));
    }
    let maximum = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let weights = scores
        .iter()
        .map(|score| ((score - maximum) / temperature).exp())
        .collect::<Vec<_>>();
    let sum: f64 = weights.iter().sum();
    let mut probabilities: Vec<f32> = weights
        .into_iter()
        .map(|weight| (weight / sum) as f32)
        .collect();
    keep_raw_winner(scores, &mut probabilities);
    Ok(probabilities)
}

/// Keeps the selected answer on the candidate with the highest raw score, an
/// exact tie going to the last. Rounding to f32 can merge probabilities whose
/// raw scores differ, and the frontend gives a tie to the last candidate, so a
/// loser that ties with or passes the raw winner is moved one step below it:
/// calibration changes confidence and never the selection.
fn keep_raw_winner(scores: &[f64], probabilities: &mut [f32]) {
    let maximum = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let winner = scores
        .iter()
        .rposition(|score| *score == maximum)
        .expect("finite scores have a maximum");
    let top = probabilities[winner];
    for (index, probability) in probabilities.iter_mut().enumerate() {
        if index != winner && *probability >= top {
            *probability = f32::from_bits(top.to_bits() - 1);
        }
    }
}

/// Validate and record one job result without accepting duplicate candidate evidence.
fn record_result(
    evidence: &mut [DecisionReadout],
    job: &ReadoutJob,
    result: ReadoutResult,
) -> InferenceResult<()> {
    let entry = evidence
        .get_mut(job.question)
        .ok_or_else(|| InferenceError::backend("unknown decision question result"))?;
    let slots = match job.candidate {
        Some(candidate) => entry
            .candidate_log_probabilities
            .get_mut(candidate..candidate.saturating_add(1)),
        None => Some(entry.candidate_log_probabilities.as_mut_slice()),
    }
    .ok_or_else(|| InferenceError::backend("unknown decision candidate result"))?;
    if slots.len() != result.scores.len()
        || slots.iter().any(|score| !score.is_nan())
        || result
            .scores
            .iter()
            .any(|score| !score.is_finite() || *score > 0.0)
    {
        return Err(InferenceError::backend(
            "invalid or duplicate decision score vector",
        ));
    }
    slots.copy_from_slice(&result.scores);
    entry.evaluated_tokens += result.evaluated_tokens;
    entry.cached_tokens += result.cached_tokens;
    Ok(())
}

#[cfg(test)]
mod tests;
