//! Scheduler batch execution and bounded selected-token readouts.

use super::*;
use crate::dflash::DecodedRows;

/// Collect valid sampled tokens while retaining their original batch request indexes.
pub(super) fn collect_iteration_samples(
    request_count: usize,
    sampled_output_count: usize,
    sampled_request_indexes: &[usize],
    predicted_tokens: &[i32],
    sampled_is_eog: &[bool],
) -> Result<Vec<IterationSample>> {
    if sampled_output_count > request_count
        || sampled_output_count > sampled_request_indexes.len()
        || sampled_output_count > predicted_tokens.len()
        || sampled_output_count > sampled_is_eog.len()
    {
        return Err(anyhow!(
            "native iteration returned {sampled_output_count} samples for {request_count} requests"
        ));
    }
    let mut seen_samples = vec![false; request_count];
    sampled_request_indexes
        .iter()
        .copied()
        .zip(predicted_tokens.iter().copied())
        .zip(sampled_is_eog.iter().copied())
        .take(sampled_output_count)
        .map(|((request_index, predicted_token), is_eog)| {
            let sampled = seen_samples.get_mut(request_index).ok_or_else(|| {
                anyhow!(
                    "native iteration sample references request {request_index}, but only {request_count} requests were submitted"
                )
            })?;
            if *sampled {
                return Err(anyhow!(
                    "native iteration returned duplicate sample for request {request_index}"
                ));
            }
            *sampled = true;
            Ok(IterationSample {
                request_index,
                predicted_token,
                is_eog,
            })
        })
        .collect()
}

/// Appends each split-DFlash stage's captured target-layer rows to the frame
/// its request produced, so a decode run through the scheduler carries them
/// to the final stage like one run as a stage message. Without them the
/// final stage's draft drops its whole context.
fn forward_dflash_features(
    requests: &mut [IterationBatchRequest<'_>],
    outputs: &mut [ActivationFrame],
) {
    for (request, frame) in requests.iter_mut().zip(outputs) {
        if let Err(error) = request.session.dflash_forward_captured(frame) {
            crate::write_native_log_note(format!("dflash feature forwarding failed: {error:#}"));
        }
    }
}

/// Hands a split final stage's draft the DFlash feature rows each request's
/// input frame carries, as a stage message would, and lets a stage that
/// starts on a draft target layer keep its input to forward. A frame without
/// rows leaves the draft nothing to ingest, which it counts as missing rows.
fn receive_dflash_features(requests: &mut [IterationBatchRequest<'_>]) {
    for request in requests.iter_mut() {
        if !request.session.dflash_reads_input() {
            continue;
        }
        if let Err(error) = request.session.dflash_receive_input(request.input) {
            crate::write_native_log_note(format!(
                "dflash feature rows are malformed, dropped: {error:#}"
            ));
        }
    }
}

impl StageSession {
    /// Execute one scheduler iteration for every request as a single native
    /// batch. Frames that carry optional parts, and exporting stages whose
    /// memory splits an all-output batch by sequence, are executed one at a
    /// time here, by decision, so the native layer never has to signal a
    /// fallback.
    pub fn iteration_batch_sampled(
        requests: &mut [IterationBatchRequest<'_>],
    ) -> Result<IterationBatchOutput> {
        receive_dflash_features(requests);
        let mut outputs = if requests
            .iter()
            .any(iteration_request_requires_one_at_a_time)
        {
            Self::iteration_batch_sampled_one_at_a_time(requests)?
        } else {
            Self::iteration_batch_sampled_raw(requests, &vec![0; requests.len()], &[])?.0
        };
        forward_dflash_features(requests, &mut outputs.request_outputs);
        Ok(outputs)
    }

    /// Evaluate independent sequences in one batch and read only the selected
    /// next-token log probabilities. The vocabulary never crosses the native
    /// boundary. A non-terminal stage returns empty score vectors.
    pub fn iteration_batch_scored(
        requests: &mut [IterationBatchRequest<'_>],
        selections: &[&[i32]],
    ) -> Result<(IterationBatchOutput, Vec<Vec<f32>>)> {
        anyhow::ensure!(
            requests.len() == selections.len(),
            "readout request count mismatch"
        );
        if selections.iter().all(|selected| selected.is_empty()) {
            return Self::iteration_batch_sampled(requests)
                .map(|output| (output, vec![Vec::new(); requests.len()]));
        }
        for (request, selected) in requests.iter().zip(selections) {
            anyhow::ensure!(selected.len() <= 256, "readout exceeds 256 selected tokens");
            anyhow::ensure!(
                selected.is_empty() || !request.sample_last,
                "a readout cannot sample"
            );
            anyhow::ensure!(
                selected.is_empty() || !frame_has_optional_parts(request.input),
                "causal readouts require a text-only activation frontier"
            );
        }
        receive_dflash_features(requests);
        if requests
            .iter()
            .any(iteration_request_requires_one_at_a_time)
        {
            let mut outputs = IterationBatchOutput {
                request_outputs: Vec::new(),
                samples: Vec::new(),
            };
            let mut scores = Vec::new();
            for (index, (request, selected)) in requests.iter_mut().zip(selections).enumerate() {
                if selected.is_empty() {
                    let (predicted_token, output) = Self::execute_one_iteration_request(request)
                        .map_err(|error| {
                            anyhow::Error::new(PartialBatchExecution::new(index, error))
                        })?;
                    if iteration_request_should_emit_sample(request) {
                        let is_eog =
                            request
                                .session
                                .token_is_eog(predicted_token)
                                .map_err(|error| {
                                    anyhow::Error::new(PartialBatchExecution::new(index + 1, error))
                                })?;
                        outputs.samples.push(IterationSample {
                            request_index: index,
                            predicted_token,
                            is_eog,
                        });
                    }
                    outputs.request_outputs.push(output);
                    scores.push(Vec::new());
                    continue;
                }
                let (mut result, mut readouts) = Self::iteration_batch_sampled_raw(
                    std::slice::from_mut(request),
                    &[0],
                    &[*selected],
                )
                .map_err(|error| PartialBatchExecution::after_prefix(index, error))?;
                outputs.request_outputs.append(&mut result.request_outputs);
                outputs
                    .samples
                    .extend(result.samples.into_iter().map(|sample| IterationSample {
                        request_index: index,
                        predicted_token: sample.predicted_token,
                        is_eog: sample.is_eog,
                    }));
                scores.append(&mut readouts);
            }
            forward_dflash_features(requests, &mut outputs.request_outputs);
            return Ok((outputs, scores));
        }
        let (mut outputs, scores) =
            Self::iteration_batch_sampled_raw(requests, &vec![0; requests.len()], selections)?;
        forward_dflash_features(requests, &mut outputs.request_outputs);
        Ok((outputs, scores))
    }

    /// Execute a native batch and validate its sampled or selected-token outputs.
    fn iteration_batch_sampled_raw(
        requests: &mut [IterationBatchRequest<'_>],
        _output_capacities: &[usize],
        selections: &[&[i32]],
    ) -> Result<(IterationBatchOutput, Vec<Vec<f32>>)> {
        if requests.is_empty() {
            return Ok((
                IterationBatchOutput {
                    request_outputs: Vec::new(),
                    samples: Vec::new(),
                },
                Vec::new(),
            ));
        }
        for request in requests.iter_mut() {
            if !request.session.is_active() {
                return Err(runtime_native_error(
                    Status::InvalidArgument,
                    "an active session is required",
                ));
            }
            request.session.settle_verify_before_decode()?;
            if request.sample_last && request.session.terminal_stage {
                request.session.ensure_sampler_for_step(request.sampling)?;
            }
        }
        let first_model = requests[0].session.model.clone().ok_or_else(|| {
            runtime_native_error(Status::InvalidArgument, "session has no native stage model")
        })?;
        let first_ctx = requests[0].session.llama_context_ptr()?;
        let first_model_ptr = requests[0].session.model_raw;
        let role = first_model.stage_execution_role();
        let target = skippy::BatchExecutionTarget {
            model: first_model_ptr.cast(),
            ctx: first_ctx.cast(),
            role,
            context_id: first_ctx as usize as u64,
            stage_model_id: first_model_ptr as usize as u64,
            kv_unified: first_model.kv_unified(),
            sample_threads: first_model.sample_threads(),
            input_boundary: first_model.input_boundary(),
            output_boundary: first_model.output_boundary(),
        };
        let mut seq_ids = Vec::with_capacity(requests.len());
        let mut session_ids = Vec::with_capacity(requests.len());
        let mut context_ids = Vec::with_capacity(requests.len());
        let mut model_ids = Vec::with_capacity(requests.len());
        let mut parsed_inputs = Vec::with_capacity(requests.len());
        let mut score_outputs = selections
            .iter()
            .map(|tokens| vec![f32::NAN; tokens.len()])
            .collect::<Vec<_>>();
        for request in requests.iter() {
            seq_ids.push(request.session.native_sequence_id()?);
            session_ids.push(request.session.session_handle_id());
            let lane_ctx = request.session.llama_context_ptr()?;
            context_ids.push(lane_ctx as usize as u64);
            model_ids.push(request.session.model_raw as usize as u64);
            parsed_inputs.push(
                request
                    .input
                    .map(|frame| {
                        frame.validate_payload_len()?;
                        frame.desc.to_skippy()
                    })
                    .transpose()?,
            );
        }
        let mut scratch = match requests[0].session.scratch.take() {
            Some(scratch) => scratch,
            None => skippy::NativeBatchScratch::new().map_err(execution_error)?,
        };
        let mut items = Vec::with_capacity(requests.len());
        if !score_outputs.is_empty() {
            for (idx, (request, scores)) in requests
                .iter_mut()
                .zip(score_outputs.iter_mut())
                .enumerate()
            {
                let input_desc = parsed_inputs[idx].as_ref();
                let input_payload = request.input.map_or(&[][..], |f| f.payload.as_slice());
                let selected = selections.get(idx).copied().unwrap_or(&[]);
                let readout = if selected.is_empty() {
                    None
                } else {
                    Some(skippy::BatchCausalReadout {
                        token_ids: skippy::Token::from_i32_slice(selected),
                        output_capacity: selected.len(),
                        scores: scores.as_mut_slice(),
                    })
                };
                let sampler =
                    if request.sample_last && role.is_terminal_stage {
                        Some(request.session.sampler.as_mut().ok_or_else(|| {
                            anyhow!("session sampler missing for batch iteration")
                        })?)
                    } else {
                        None
                    };
                items.push(skippy::NativeIterationItem {
                    session_handle_id: session_ids[idx],
                    context_id: context_ids[idx],
                    stage_model_id: model_ids[idx],
                    sequence_id: seq_ids[idx],
                    tokens: skippy::Token::from_i32_slice(request.token_ids),
                    positions: request.positions,
                    sample_last: request.sample_last,
                    readout,
                    top_logprobs: request.sampling.and_then(|s| s.top_logprobs),
                    record_signal: false,
                    input_desc,
                    input_payload,
                    output_plan: Some(output_plan_request(
                        &first_model,
                        request.token_ids.len(),
                        input_desc,
                    )),
                    session_state: &mut request.session.state,
                    sampler,
                });
            }
        } else {
            for (idx, request) in requests.iter_mut().enumerate() {
                let input_desc = parsed_inputs[idx].as_ref();
                let input_payload = request.input.map_or(&[][..], |f| f.payload.as_slice());
                let sampler =
                    if request.sample_last && role.is_terminal_stage {
                        Some(request.session.sampler.as_mut().ok_or_else(|| {
                            anyhow!("session sampler missing for batch iteration")
                        })?)
                    } else {
                        None
                    };
                items.push(skippy::NativeIterationItem {
                    session_handle_id: session_ids[idx],
                    context_id: context_ids[idx],
                    stage_model_id: model_ids[idx],
                    sequence_id: seq_ids[idx],
                    tokens: skippy::Token::from_i32_slice(request.token_ids),
                    positions: request.positions,
                    sample_last: request.sample_last,
                    readout: None,
                    top_logprobs: request.sampling.and_then(|s| s.top_logprobs),
                    record_signal: false,
                    input_desc,
                    input_payload,
                    output_plan: Some(output_plan_request(
                        &first_model,
                        request.token_ids.len(),
                        input_desc,
                    )),
                    session_state: &mut request.session.state,
                    sampler,
                });
            }
        }
        let exec_res =
            unsafe { skippy::execute_batch_iteration(&target, &mut items, &mut scratch) };
        drop(items);
        requests[0].session.scratch = Some(scratch);
        let mut result = exec_res.map_err(execution_error)?;
        let sampled_outcomes = result.sampled_outcomes();
        let (sampled_request_indexes, predicted_tokens, sampled_is_eog) =
            if !sampled_outcomes.is_empty() {
                let mut indexes = Vec::with_capacity(sampled_outcomes.len());
                let mut tokens = Vec::with_capacity(sampled_outcomes.len());
                let mut eogs = Vec::with_capacity(sampled_outcomes.len());
                for outcome in sampled_outcomes {
                    indexes.push(outcome.request_index);
                    tokens.push(outcome.predicted_token.0);
                    eogs.push(outcome.is_eog);
                }
                (indexes, tokens, eogs)
            } else {
                let indexes = result.sampled_request_indices().to_vec();
                let tokens: Vec<i32> = result.predicted_tokens().iter().map(|t| t.0).collect();
                let eogs = vec![false; indexes.len()];
                (indexes, tokens, eogs)
            };
        let sampled_output_count = sampled_request_indexes.len();
        let output_payloads = result.take_output_payloads();
        let planned_outputs = result.plan().planned_outputs().to_vec();
        RawIterationOutput {
            producer_stage_index: first_model.stage_index(),
            stage_range: first_model.stage_range(),
            planned_outputs,
            output_payloads,
            sampled_output_count,
            sampled_request_indexes,
            predicted_tokens,
            sampled_is_eog,
            score_outputs,
        }
        .finish(requests)
    }

    /// Execute requests serially when the native stage cannot export a shared batch.
    fn iteration_batch_sampled_one_at_a_time(
        requests: &mut [IterationBatchRequest<'_>],
    ) -> Result<IterationBatchOutput> {
        let mut request_outputs = Vec::with_capacity(requests.len());
        let mut samples = Vec::new();
        for (request_index, request) in requests.iter_mut().enumerate() {
            let (predicted_token, output) =
                Self::execute_one_iteration_request(request).map_err(|error| {
                    anyhow::Error::new(PartialBatchExecution::new(request_index, error))
                })?;
            if iteration_request_should_emit_sample(request) {
                let is_eog = request
                    .session
                    .token_is_eog(predicted_token)
                    .map_err(|error| {
                        anyhow::Error::new(PartialBatchExecution::new(request_index + 1, error))
                    })?;
                samples.push(IterationSample {
                    request_index,
                    predicted_token,
                    is_eog,
                });
            }
            request_outputs.push(output);
        }
        Ok(IterationBatchOutput {
            request_outputs,
            samples,
        })
    }

    /// Execute one scheduler iteration request on its own. The caller owns the
    /// partial-failure contract, so this returns plainly and every failure is
    /// reported where the batch knows how many requests already ran.
    fn execute_one_iteration_request(
        request: &mut IterationBatchRequest<'_>,
    ) -> Result<(i32, ActivationFrame)> {
        if request.phase == IterationBatchPhase::Decode {
            validate_serial_decode_request(request)?;
            return request.session.decode_step_frame_sampled(
                request.token_ids[0],
                request.sampling,
                request.input,
                0,
            );
        }
        if request.sample_last {
            return if request.positions.is_empty() {
                request.session.prefill_chunk_frame_sampled(
                    request.token_ids,
                    request.sampling,
                    request.input,
                    0,
                )
            } else {
                request.session.prefill_chunk_frame_sampled_with_positions(
                    request.token_ids,
                    request.positions,
                    request.sampling,
                    request.input,
                    0,
                )
            };
        }
        let output = if request.positions.is_empty() {
            request
                .session
                .prefill_chunk_frame(request.token_ids, request.input, 0)?
        } else {
            request.session.prefill_chunk_frame_with_positions(
                request.token_ids,
                request.positions,
                request.input,
                0,
            )?
        };
        Ok((-1, output))
    }
}

/// Outputs from a successful native iteration, before Rust validation.
struct RawIterationOutput {
    producer_stage_index: i32,
    stage_range: skippy::StageLayerRange,
    planned_outputs: Vec<skippy::ActivationFrameDescriptor>,
    output_payloads: Vec<Vec<u8>>,
    sampled_output_count: usize,
    sampled_request_indexes: Vec<usize>,
    predicted_tokens: Vec<i32>,
    sampled_is_eog: Vec<bool>,
    score_outputs: Vec<Vec<f32>>,
}

impl RawIterationOutput {
    /// Native success advances every session, even if an output is unusable.
    /// Record the whole batch before validating any individual result.
    fn finish(
        self,
        requests: &mut [IterationBatchRequest<'_>],
    ) -> Result<(IterationBatchOutput, Vec<Vec<f32>>)> {
        let executed = requests.len();
        advance_iteration_counts(requests)
            .and_then(|()| self.validate(requests))
            .map_err(|error| PartialBatchExecution::new(executed, error).into())
    }

    fn validate(
        mut self,
        requests: &[IterationBatchRequest<'_>],
    ) -> Result<(IterationBatchOutput, Vec<Vec<f32>>)> {
        let samples = collect_iteration_samples(
            requests.len(),
            self.sampled_output_count,
            &self.sampled_request_indexes,
            &self.predicted_tokens,
            &self.sampled_is_eog,
        )?;
        if !self.score_outputs.is_empty() {
            validate_score_outputs(requests, &mut self.score_outputs)?;
        }
        let mut request_outputs = Vec::with_capacity(requests.len());
        for (idx, request) in requests.iter().enumerate() {
            let payload = self.output_payloads.get(idx).cloned().unwrap_or_default();
            let frame = output_activation_frame_from_stage(
                self.producer_stage_index,
                self.stage_range,
                request.token_ids.len(),
                1,
                self.planned_outputs
                    .get(idx)
                    .cloned()
                    .map(|desc| (desc, payload)),
            )?;
            request_outputs.push(frame);
        }
        Ok((
            IterationBatchOutput {
                request_outputs,
                samples,
            },
            self.score_outputs,
        ))
    }
}

/// Advance session token counts only for requests that actually completed.
fn advance_iteration_counts(requests: &mut [IterationBatchRequest<'_>]) -> Result<()> {
    // Native already advanced all sessions. Do not update only a subset of the
    // Rust counts if overflow is detected; the caller invalidates the batch.
    let counts = requests
        .iter()
        .map(|request| {
            let prev_count = request.session.token_count;
            let count = prev_count
                .checked_add(
                    u64::try_from(request.token_ids.len()).context("token count exceeds u64")?,
                )
                .context("session token count overflow")?;
            let _ = i32::try_from(count).context("session position exceeds i32")?;
            Ok((prev_count, count))
        })
        .collect::<Result<Vec<_>>>()?;
    // Native batches concatenate each request's rows in request order.
    let mut first_row = 0usize;
    for (request, (prev_count, count)) in requests.iter_mut().zip(counts) {
        request.session.token_count = count;
        request
            .session
            .token_history
            .extend_from_slice(request.token_ids);
        request.session.sync_native_session_position(count)?;
        let rows = request.token_ids.len();
        let token_start = request
            .positions
            .first()
            .copied()
            .and_then(|pos| u64::try_from(pos).ok())
            .unwrap_or(prev_count);
        request.session.sync_mtp_after_batch_frame(
            request.token_ids,
            request.input,
            token_start,
            count,
            first_row,
        )?;
        let decoded = DecodedRows::for_prefill(rows, request.positions).offset(first_row);
        match request.phase {
            IterationBatchPhase::Prefill => request.session.dflash_after_prefill(decoded),
            IterationBatchPhase::Decode => request.session.dflash_after_decode(decoded),
        }
        first_row += rows;
    }
    Ok(())
}

/// Reject score outputs with incorrect cardinality or invalid log probabilities.
fn validate_score_outputs(
    requests: &[IterationBatchRequest<'_>],
    outputs: &mut [Vec<f32>],
) -> Result<()> {
    for (request, scores) in requests.iter().zip(outputs) {
        if request.session.terminal_stage {
            anyhow::ensure!(
                scores
                    .iter()
                    .all(|score| score.is_finite() && *score <= 0.0),
                "native readout returned invalid log probabilities"
            );
        } else {
            scores.clear();
        }
    }
    Ok(())
}

/// Decide whether an output-bearing request should emit a sampled token.
pub(super) fn iteration_request_should_emit_sample(request: &IterationBatchRequest<'_>) -> bool {
    request.sample_last && request.session.terminal_stage
}

/// Reject unsupported serial-decode shapes before invoking native execution.
pub(super) fn validate_serial_decode_request(request: &IterationBatchRequest<'_>) -> Result<()> {
    let framed_origin = request.session.token_count() == 0
        && request.input.is_some()
        && (request.positions.is_empty() || request.positions == [0]);
    anyhow::ensure!(
        request.session.token_count() > 0 || framed_origin,
        "serial decode fallback requires an established session or a framed origin decode"
    );
    anyhow::ensure!(
        request.token_ids.len() == 1,
        "serial decode fallback requires exactly one token"
    );
    anyhow::ensure!(
        request.sample_last,
        "serial decode fallback requires sampling"
    );
    if let Some(position) = request.positions.first() {
        anyhow::ensure!(
            request.positions.len() == 1,
            "serial decode fallback accepts at most one explicit position"
        );
        let position = u64::try_from(*position).context("decode position is negative")?;
        anyhow::ensure!(
            position == request.session.token_count(),
            "serial decode position {position} does not match session position {}",
            request.session.token_count()
        );
    }
    Ok(())
}

/// Whether a frame carries parts beyond the planned frontier (optional ports),
/// which the native batched path does not concatenate.
pub(super) fn frame_has_optional_parts(frame: Option<&ActivationFrame>) -> bool {
    frame.is_some_and(|frame| {
        frame
            .desc
            .parts()
            .map(|parts| parts.iter().any(|part| part.is_optional()))
            .unwrap_or(true)
    })
}

/// Whether one iteration request has to run on its own, outside the native
/// batch.
///
/// The native batched path reads activation exports out of the graph result of
/// the *last* native microbatch and slices them by request offset. That is
/// sound only while the whole iteration is a single microbatch, so a frame
/// carrying optional ports (which the batched frontier does not concatenate)
/// or an exporting stage whose memory splits an all-output batch by sequence
/// cannot batch.
pub(super) fn iteration_request_requires_one_at_a_time(
    request: &IterationBatchRequest<'_>,
) -> bool {
    frame_has_optional_parts(request.input) || exporting_stage_requires_one_request(request.session)
}

/// Identify exporting stages whose capabilities require serial request execution.
pub(super) fn exporting_stage_requires_one_request(session: &StageSession) -> bool {
    !session.terminal_stage && !session.batched_activation_exports
}

#[cfg(test)]
mod tests;
