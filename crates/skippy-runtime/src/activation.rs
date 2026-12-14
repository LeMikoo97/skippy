mod iteration_execution;

use anyhow::{Context, Result, anyhow};
use iteration_execution::{exporting_stage_requires_one_request, frame_has_optional_parts};

use crate::dflash::DecodedRows;
use crate::error::{chat_sampler_error, execution_error, runtime_native_error, state_error};
use crate::native::StageModelInner;
use crate::session::StageSession;
use crate::{
    ActivationDesc, ActivationFrame, DecodeFrameBatchOutput, IterationBatchOutput, IterationSample,
    NativeMtpDraft, SamplingConfig, Status,
};

fn skippy_input_frame(
    input: Option<&ActivationFrame>,
) -> Result<Option<(skippy::ActivationFrameDescriptor, &[u8])>> {
    let Some(frame) = input else {
        return Ok(None);
    };
    frame.validate_payload_len()?;
    Ok(Some((frame.desc.to_skippy()?, frame.payload.as_slice())))
}

pub(super) fn output_activation_frame_from_stage(
    producer_stage_index: i32,
    stage_range: skippy::StageLayerRange,
    token_count: usize,
    sequence_count: u32,
    frame: Option<(skippy::ActivationFrameDescriptor, Vec<u8>)>,
) -> Result<ActivationFrame> {
    if let Some((desc, payload)) = frame {
        let frame = ActivationFrame {
            desc: ActivationDesc::from_skippy(&desc)?,
            payload,
        };
        frame.validate_payload_len()?;
        return Ok(frame);
    }
    Ok(ActivationFrame {
        desc: ActivationDesc {
            version: crate::ACTIVATION_FRAME_VERSION,
            producer_stage_index,
            layer_start: stage_range.start,
            layer_end: stage_range.end,
            token_count: u32::try_from(token_count).context("token count exceeds u32")?,
            sequence_count,
            part_count: 0,
            payload_bytes: 0,
            frontier_identity: [0; crate::ACTIVATION_IDENTITY_BYTES],
            parts: [crate::ActivationPartDesc::default(); crate::ACTIVATION_MAX_PARTS],
        },
        payload: Vec::new(),
    })
}

pub(super) fn output_activation_frame_from(
    model: &StageModelInner,
    token_count: usize,
    sequence_count: u32,
    frame: Option<(skippy::ActivationFrameDescriptor, Vec<u8>)>,
) -> Result<ActivationFrame> {
    output_activation_frame_from_stage(
        model.stage_index(),
        model.stage_range(),
        token_count,
        sequence_count,
        frame,
    )
}

pub(super) fn output_plan_request<'a>(
    model: &'a StageModelInner,
    token_count: usize,
    input_desc: Option<&'a skippy::ActivationFrameDescriptor>,
) -> skippy::OutputFramePlanRequest<'a> {
    let output_boundary = model.output_boundary();
    skippy::OutputFramePlanRequest {
        output_boundary,
        emits_activation_frame: output_boundary.is_some(),
        producer_stage_index: model.stage_index(),
        layer_start: model.stage_range().start,
        layer_end: model.stage_range().end,
        token_count,
        sequence_count: Some(1),
        input_desc,
        resolved_parts: &[],
        pending_optional_parts: &[],
        output_capacity: None,
    }
}

pub(super) fn activation_input_validation_request<'a>(
    model: &'a StageModelInner,
    role: skippy::StageExecutionRole,
    token_count: usize,
    input_desc: Option<&'a skippy::ActivationFrameDescriptor>,
    input_payload: &'a [u8],
) -> Option<skippy::ActivationInputValidationRequest<'a>> {
    let needs_activation = role.is_filtered_stage && role.stage_range.start > 0;
    if input_desc.is_none() && !needs_activation {
        return None;
    }
    Some(skippy::ActivationInputValidationRequest {
        boundary: model.input_boundary(),
        is_source_stage: !needs_activation,
        stage_layer_start: role.stage_range.start,
        expected_token_count: token_count,
        expected_sequence_count: 1,
        input_desc,
        input_payload,
    })
}

pub struct DecodeFrameBatchRequest<'a> {
    pub session: &'a mut StageSession,
    pub token_id: i32,
    pub sampling: Option<&'a SamplingConfig>,
    pub input: Option<&'a ActivationFrame>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum IterationBatchPhase {
    Prefill,
    Decode,
}

pub struct IterationBatchRequest<'a> {
    pub session: &'a mut StageSession,
    pub token_ids: &'a [i32],
    pub positions: &'a [i32],
    pub sampling: Option<&'a SamplingConfig>,
    pub input: Option<&'a ActivationFrame>,
    pub sample_last: bool,
    pub phase: IterationBatchPhase,
}

impl StageSession {
    pub fn prefill_chunk_frame(
        &mut self,
        token_ids: &[i32],
        input: Option<&ActivationFrame>,
        _output_capacity: usize,
    ) -> Result<ActivationFrame> {
        self.prefill_chunk_frame_impl(token_ids, &[], input)
    }

    pub fn prefill_chunk_frame_with_positions(
        &mut self,
        token_ids: &[i32],
        positions: &[i32],
        input: Option<&ActivationFrame>,
        _output_capacity: usize,
    ) -> Result<ActivationFrame> {
        self.prefill_chunk_frame_impl(token_ids, positions, input)
    }

    fn prefill_chunk_frame_impl(
        &mut self,
        token_ids: &[i32],
        positions: &[i32],
        input: Option<&ActivationFrame>,
    ) -> Result<ActivationFrame> {
        if !self.is_active() {
            return Err(anyhow!("an active session is required"));
        }
        self.settle_verify_before_decode()?;
        let model_inner = self
            .model
            .clone()
            .ok_or_else(|| anyhow!("session has no native stage model"))?;
        let ctx = self.llama_context_ptr()?;
        let seq_id = self.native_sequence_id()?;
        let role = model_inner.stage_execution_role();
        let parsed_input = skippy_input_frame(input)?;
        let (input_desc_ref, input_payload) = match parsed_input.as_ref() {
            Some((desc, payload)) => (Some(desc), *payload),
            None => (None, &[][..]),
        };
        let skippy_tokens = skippy::Token::from_i32_slice(token_ids);
        let prev_token_count = self.token_count;
        let mtp_ctx = self.companion_mtp_context_for_step(ctx.cast());
        let exec_ctx = skippy::SingleStepExecutionContext {
            model: self.model_raw.cast(),
            ctx: ctx.cast(),
            sequence_id: seq_id,
            role,
            contract: None,
            profile: skippy::ExecutionProfileSelection::default(),
            resident_tensor_names: &[],
            realized_parameters: &[],
        };
        let mut req = skippy::SingleStepExecutionRequest {
            kind: skippy::SingleStepKind::Prefill,
            tokens: skippy_tokens,
            positions,
            request_logits: false,
            want_predicted_token: false,
            requested_mtp_draft_tokens: 0,
            top_logprobs: None,
            record_signal: false,
            activation_input: activation_input_validation_request(
                &model_inner,
                role,
                token_ids.len(),
                input_desc_ref,
                input_payload,
            ),
            activation_output: Some(output_plan_request(
                &model_inner,
                token_ids.len(),
                input_desc_ref,
            )),
            sampler: None,
        };
        let result = {
            if self.scratch.is_none() {
                self.scratch = Some(skippy::NativeBatchScratch::new().map_err(execution_error)?);
            }
            let scratch = self.scratch.as_mut().expect("scratch populated above");
            unsafe { skippy::execute_single_step(&exec_ctx, &mut req, &mut self.state, scratch) }
        };
        let result = result.map_err(execution_error)?;
        let new_token_count = prev_token_count
            .checked_add(u64::try_from(token_ids.len()).context("token count exceeds u64")?)
            .context("session token count overflow")?;
        self.token_count = new_token_count;
        self.token_history.extend_from_slice(token_ids);
        self.sync_native_session_position(new_token_count)?;
        self.sync_step_mtp_with_frame(
            ctx.cast(),
            mtp_ctx,
            seq_id,
            token_ids,
            input_desc_ref,
            input_payload,
            prev_token_count,
            new_token_count,
            0,
            None,
            0,
        )?;
        self.dflash_after_prefill(DecodedRows::for_prefill(token_ids.len(), positions));
        let (out_desc, out_payload) = result.into_output();
        output_activation_frame_from(
            &model_inner,
            token_ids.len(),
            1,
            out_desc.map(|desc| (desc, out_payload)),
        )
    }

    pub fn prefill_chunk_frame_sampled(
        &mut self,
        token_ids: &[i32],
        sampling: Option<&SamplingConfig>,
        input: Option<&ActivationFrame>,
        _output_capacity: usize,
    ) -> Result<(i32, ActivationFrame)> {
        self.prefill_chunk_frame_sampled_impl(token_ids, &[], sampling, input)
    }

    pub fn prefill_chunk_frame_sampled_with_positions(
        &mut self,
        token_ids: &[i32],
        positions: &[i32],
        sampling: Option<&SamplingConfig>,
        input: Option<&ActivationFrame>,
        _output_capacity: usize,
    ) -> Result<(i32, ActivationFrame)> {
        self.prefill_chunk_frame_sampled_impl(token_ids, positions, sampling, input)
    }

    fn prefill_chunk_frame_sampled_impl(
        &mut self,
        token_ids: &[i32],
        positions: &[i32],
        sampling: Option<&SamplingConfig>,
        input: Option<&ActivationFrame>,
    ) -> Result<(i32, ActivationFrame)> {
        if !self.is_active() {
            return Err(anyhow!("an active session is required"));
        }
        self.settle_verify_before_decode()?;
        let model_inner = self
            .model
            .clone()
            .ok_or_else(|| anyhow!("session has no native stage model"))?;
        let ctx = self.llama_context_ptr()?;
        let seq_id = self.native_sequence_id()?;
        let role = model_inner.stage_execution_role();
        if self.terminal_stage {
            self.ensure_sampler_for_step(sampling)?;
        }
        let parsed_input = skippy_input_frame(input)?;
        let (input_desc_ref, input_payload) = match parsed_input.as_ref() {
            Some((desc, payload)) => (Some(desc), *payload),
            None => (None, &[][..]),
        };
        let skippy_tokens = skippy::Token::from_i32_slice(token_ids);
        let prev_token_count = self.token_count;
        let mtp_ctx = self.companion_mtp_context_for_step(ctx.cast());
        let exec_ctx = skippy::SingleStepExecutionContext {
            model: self.model_raw.cast(),
            ctx: ctx.cast(),
            sequence_id: seq_id,
            role,
            contract: None,
            profile: skippy::ExecutionProfileSelection::default(),
            resident_tensor_names: &[],
            realized_parameters: &[],
        };
        let mut req = skippy::SingleStepExecutionRequest {
            kind: skippy::SingleStepKind::Prefill,
            tokens: skippy_tokens,
            positions,
            request_logits: self.terminal_stage,
            want_predicted_token: self.terminal_stage,
            requested_mtp_draft_tokens: 0,
            top_logprobs: sampling.and_then(|s| s.top_logprobs),
            record_signal: false,
            activation_input: activation_input_validation_request(
                &model_inner,
                role,
                token_ids.len(),
                input_desc_ref,
                input_payload,
            ),
            activation_output: Some(output_plan_request(
                &model_inner,
                token_ids.len(),
                input_desc_ref,
            )),
            sampler: if self.terminal_stage {
                self.sampler.as_mut()
            } else {
                None
            },
        };
        let result = {
            if self.scratch.is_none() {
                self.scratch = Some(skippy::NativeBatchScratch::new().map_err(execution_error)?);
            }
            let scratch = self.scratch.as_mut().expect("scratch populated above");
            unsafe { skippy::execute_single_step(&exec_ctx, &mut req, &mut self.state, scratch) }
        };
        let result = result.map_err(execution_error)?;
        let predicted_token = result.predicted_token().map_or(0, |token| token.0);
        let new_token_count = prev_token_count
            .checked_add(u64::try_from(token_ids.len()).context("token count exceeds u64")?)
            .context("session token count overflow")?;
        self.token_count = new_token_count;
        self.token_history.extend_from_slice(token_ids);
        self.sync_native_session_position(new_token_count)?;
        self.sync_step_mtp_with_frame(
            ctx.cast(),
            mtp_ctx,
            seq_id,
            token_ids,
            input_desc_ref,
            input_payload,
            prev_token_count,
            new_token_count,
            0,
            None,
            0,
        )?;
        self.dflash_after_prefill(DecodedRows::for_prefill(token_ids.len(), positions));
        let (out_desc, out_payload) = result.into_output();
        let frame = output_activation_frame_from(
            &model_inner,
            token_ids.len(),
            1,
            out_desc.map(|desc| (desc, out_payload)),
        )?;
        Ok((predicted_token, frame))
    }

    pub fn decode_step_frame(
        &mut self,
        token_id: i32,
        input: Option<&ActivationFrame>,
        output_capacity: usize,
    ) -> Result<(i32, ActivationFrame)> {
        self.decode_step_frame_sampled(token_id, None, input, output_capacity)
    }

    pub fn decode_step_frame_sampled(
        &mut self,
        token_id: i32,
        sampling: Option<&SamplingConfig>,
        input: Option<&ActivationFrame>,
        output_capacity: usize,
    ) -> Result<(i32, ActivationFrame)> {
        let (predicted_token, _, frame) =
            self.decode_step_frame_sampled_mtp(token_id, sampling, input, output_capacity, 0)?;
        Ok((predicted_token, frame))
    }

    pub fn decode_step_frame_sampled_mtp(
        &mut self,
        token_id: i32,
        sampling: Option<&SamplingConfig>,
        input: Option<&ActivationFrame>,
        _output_capacity: usize,
        max_draft_tokens: usize,
    ) -> Result<(i32, Option<NativeMtpDraft>, ActivationFrame)> {
        if !self.is_active() {
            return Err(anyhow!("an active session is required"));
        }
        self.settle_verify_before_decode()?;
        let model_inner = self
            .model
            .clone()
            .ok_or_else(|| anyhow!("session has no native stage model"))?;
        let ctx = self.llama_context_ptr()?;
        let seq_id = self.native_sequence_id()?;
        let role = model_inner.stage_execution_role();
        if self.terminal_stage {
            self.ensure_sampler_for_step(sampling)?;
        }
        let parsed_input = skippy_input_frame(input)?;
        let (input_desc_ref, input_payload) = match parsed_input.as_ref() {
            Some((desc, payload)) => (Some(desc), *payload),
            None => (None, &[][..]),
        };
        let skippy_tokens = [skippy::Token(token_id)];
        let prev_token_count = self.token_count;
        let bounded_draft = max_draft_tokens.min(NativeMtpDraft::MAX_TOKENS);
        let mtp_ctx = self.companion_mtp_context_for_step(ctx.cast());
        let exec_ctx = skippy::SingleStepExecutionContext {
            model: self.model_raw.cast(),
            ctx: ctx.cast(),
            sequence_id: seq_id,
            role,
            contract: None,
            profile: skippy::ExecutionProfileSelection::default(),
            resident_tensor_names: &[],
            realized_parameters: &[],
        };
        let mut req = skippy::SingleStepExecutionRequest {
            kind: skippy::SingleStepKind::Decode,
            tokens: &skippy_tokens,
            positions: &[],
            request_logits: self.terminal_stage,
            want_predicted_token: self.terminal_stage,
            requested_mtp_draft_tokens: bounded_draft,
            top_logprobs: sampling.and_then(|s| s.top_logprobs),
            record_signal: false,
            activation_input: activation_input_validation_request(
                &model_inner,
                role,
                1,
                input_desc_ref,
                input_payload,
            ),
            activation_output: Some(output_plan_request(&model_inner, 1, input_desc_ref)),
            sampler: if self.terminal_stage {
                self.sampler.as_mut()
            } else {
                None
            },
        };
        let result = {
            if self.scratch.is_none() {
                self.scratch = Some(skippy::NativeBatchScratch::new().map_err(execution_error)?);
            }
            let scratch = self.scratch.as_mut().expect("scratch populated above");
            unsafe { skippy::execute_single_step(&exec_ctx, &mut req, &mut self.state, scratch) }
        };
        let result = result.map_err(execution_error)?;
        let predicted_token = result.predicted_token().unwrap_or(skippy::Token(0));
        let new_token_count = prev_token_count
            .checked_add(1)
            .context("session token count overflow")?;
        self.token_count = new_token_count;
        self.token_history.push(token_id);
        self.sync_native_session_position(new_token_count)?;
        let mtp_draft = self.sync_step_mtp_with_frame(
            ctx.cast(),
            mtp_ctx,
            seq_id,
            &[token_id],
            input_desc_ref,
            input_payload,
            prev_token_count,
            new_token_count,
            0,
            Some(predicted_token),
            bounded_draft,
        )?;
        self.dflash_after_decode(DecodedRows::trailing(0, 1));
        let (out_desc, out_payload) = result.into_output();
        let frame = output_activation_frame_from(
            &model_inner,
            1,
            1,
            out_desc.map(|desc| (desc, out_payload)),
        )?;
        Ok((predicted_token.0, mtp_draft, frame))
    }

    /// Decode one token for every request as a single native batch. Frames that
    /// carry optional parts, and exporting stages whose memory splits an
    /// all-output batch by sequence, are executed one at a time by decision
    /// (see `iteration_batch_sampled`).
    pub fn decode_step_frame_batch_sampled(
        requests: &mut [DecodeFrameBatchRequest<'_>],
    ) -> Result<Vec<DecodeFrameBatchOutput>> {
        if requests.iter().any(decode_request_requires_one_at_a_time) {
            return Self::decode_step_frame_batch_sampled_one_at_a_time(requests);
        }
        if requests.is_empty() {
            return Ok(Vec::new());
        }
        for request in requests.iter_mut() {
            if !request.session.is_active() {
                return Err(runtime_native_error(
                    Status::InvalidArgument,
                    "an active session is required",
                ));
            }
            request.session.settle_verify_before_decode()?;
            if request.session.terminal_stage {
                request.session.ensure_sampler_for_step(request.sampling)?;
            }
        }
        let first_model = requests[0]
            .session
            .model
            .clone()
            .ok_or_else(|| anyhow!("session has no native stage model"))?;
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
        let mut token_vecs = Vec::with_capacity(requests.len());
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
            token_vecs.push([skippy::Token(request.token_id)]);
        }
        let mut scratch = match requests[0].session.scratch.take() {
            Some(scratch) => scratch,
            None => skippy::NativeBatchScratch::new().map_err(execution_error)?,
        };
        let mut items = Vec::with_capacity(requests.len());
        for (idx, request) in requests.iter_mut().enumerate() {
            let input_desc = parsed_inputs[idx].as_ref();
            let input_payload = request.input.map_or(&[][..], |f| f.payload.as_slice());
            let sampler =
                if role.is_terminal_stage {
                    Some(
                        request.session.sampler.as_mut().ok_or_else(|| {
                            anyhow!("session sampler missing for decode frame batch")
                        })?,
                    )
                } else {
                    None
                };
            items.push(skippy::NativeIterationItem {
                session_handle_id: session_ids[idx],
                context_id: context_ids[idx],
                stage_model_id: model_ids[idx],
                sequence_id: seq_ids[idx],
                tokens: &token_vecs[idx],
                positions: &[],
                sample_last: true,
                readout: None,
                top_logprobs: request.sampling.and_then(|s| s.top_logprobs),
                record_signal: false,
                input_desc,
                input_payload,
                output_plan: Some(output_plan_request(&first_model, 1, input_desc)),
                session_state: &mut request.session.state,
                sampler,
            });
        }
        let exec_res =
            unsafe { skippy::execute_batch_iteration(&target, &mut items, &mut scratch) };
        drop(items);
        requests[0].session.scratch = Some(scratch);
        let mut result = exec_res.map_err(execution_error)?;
        let mut predicted = vec![0_i32; requests.len()];
        for (&req_idx, &tok) in result
            .sampled_request_indices()
            .iter()
            .zip(result.predicted_tokens().iter())
        {
            if let Some(slot) = predicted.get_mut(req_idx) {
                *slot = tok.0;
            }
        }
        let executed = requests.len();
        let updated_counts = requests
            .iter()
            .map(|request| {
                let prev_count = request.session.token_count;
                let count = prev_count
                    .checked_add(1)
                    .context("session token count overflow")?;
                let _ = i32::try_from(count).context("session position exceeds i32")?;
                Ok((prev_count, count))
            })
            .collect::<Result<Vec<_>>>()
            .map_err(|error| PartialBatchExecution::new(executed, error))?;
        for (row, (request, (prev_count, updated))) in
            requests.iter_mut().zip(updated_counts).enumerate()
        {
            request.session.token_count = updated;
            request.session.token_history.push(request.token_id);
            request
                .session
                .sync_native_session_position(updated)
                .map_err(|error| PartialBatchExecution::new(executed, error))?;
            request
                .session
                .sync_mtp_after_batch_frame(
                    &[request.token_id],
                    request.input,
                    prev_count,
                    updated,
                    row,
                )
                .map_err(|error| PartialBatchExecution::new(executed, error))?;
            request
                .session
                .dflash_after_decode(DecodedRows::trailing(row, 1));
        }
        let output_payloads = result.take_output_payloads();
        let planned_outputs = result.plan().planned_outputs();
        let mut out = Vec::with_capacity(executed);
        for idx in 0..executed {
            let payload = output_payloads.get(idx).cloned().unwrap_or_default();
            let frame = output_activation_frame_from(
                &first_model,
                1,
                1,
                planned_outputs
                    .get(idx)
                    .cloned()
                    .map(|desc| (desc, payload)),
            )
            .map_err(|error| PartialBatchExecution::new(executed, error))?;
            out.push(DecodeFrameBatchOutput {
                predicted_token: predicted[idx],
                output: frame,
            });
        }
        Ok(out)
    }

    fn decode_step_frame_batch_sampled_one_at_a_time(
        requests: &mut [DecodeFrameBatchRequest<'_>],
    ) -> Result<Vec<DecodeFrameBatchOutput>> {
        let mut outputs = Vec::with_capacity(requests.len());
        for (request_index, request) in requests.iter_mut().enumerate() {
            let (predicted_token, output) = request
                .session
                .decode_step_frame_sampled(request.token_id, request.sampling, request.input, 0)
                .map_err(|error| {
                    anyhow::Error::new(PartialBatchExecution::new(request_index, error))
                })?;
            outputs.push(DecodeFrameBatchOutput {
                predicted_token,
                output,
            });
        }
        Ok(outputs)
    }

    pub fn verify_tokens_frame(
        &mut self,
        token_ids: &[i32],
        input: Option<&ActivationFrame>,
        output_capacity: usize,
    ) -> Result<(Vec<i32>, Option<NativeMtpDraft>, ActivationFrame)> {
        self.verify_tokens_frame_sampled(token_ids, None, input, output_capacity, 0)
    }

    /// Verifies a frame-backed speculative window.
    ///
    /// Retire the exact checkpoint after full acceptance, or trim after rejection.
    /// A returned MTP draft follows the same anchoring rule as
    /// [`Self::verify_tokens_sampled_mtp`].
    pub fn verify_tokens_frame_sampled(
        &mut self,
        token_ids: &[i32],
        sampling: Option<&SamplingConfig>,
        input: Option<&ActivationFrame>,
        _output_capacity: usize,
        max_draft_tokens: usize,
    ) -> Result<(Vec<i32>, Option<NativeMtpDraft>, ActivationFrame)> {
        if token_ids.is_empty() {
            return Err(anyhow!("verify_tokens_frame requires at least one token"));
        }
        self.verify_tokens_frame_impl(token_ids, sampling, input, true, max_draft_tokens)
    }

    /// Verifies a speculative span in one batched forward and returns both the
    /// target predictions and an MTP draft.
    ///
    /// The draft continues after the last row whose input held: the final row
    /// when every proposal was accepted, otherwise the first row whose
    /// prediction rejected the next proposal. It is valid for a caller that
    /// commits exactly the accepted prefix plus that row's prediction.
    ///
    /// Call [`crate::StageSession::retire_verify_checkpoint`] after full
    /// acceptance, or [`crate::StageSession::trim_session`] after a rejection.
    pub fn verify_tokens_sampled_mtp(
        &mut self,
        token_ids: &[i32],
        sampling: Option<&SamplingConfig>,
        max_draft_tokens: usize,
    ) -> Result<(Vec<i32>, Option<NativeMtpDraft>)> {
        if token_ids.is_empty() {
            return Ok((Vec::new(), None));
        }
        let (predicted, draft, _) =
            self.verify_tokens_frame_impl(token_ids, sampling, None, false, max_draft_tokens)?;
        Ok((predicted, draft))
    }

    pub(crate) fn verify_tokens_sampled_without_mtp(
        &mut self,
        token_ids: &[i32],
        sampling: Option<&SamplingConfig>,
    ) -> Result<Vec<i32>> {
        if token_ids.is_empty() {
            return Ok(Vec::new());
        }
        let (predicted, _, _) =
            self.verify_tokens_frame_impl(token_ids, sampling, None, false, 0)?;
        Ok(predicted)
    }

    fn verify_tokens_frame_impl(
        &mut self,
        token_ids: &[i32],
        sampling: Option<&SamplingConfig>,
        input: Option<&ActivationFrame>,
        wants_frame: bool,
        max_draft_tokens: usize,
    ) -> Result<(Vec<i32>, Option<NativeMtpDraft>, ActivationFrame)> {
        if !self.is_active() {
            return Err(anyhow!("an active session is required"));
        }
        let model_inner = self
            .model
            .clone()
            .ok_or_else(|| anyhow!("session has no native stage model"))?;
        let use_sampler = self.prepare_sampler_for_step(sampling)?;
        let parsed_input = skippy_input_frame(input)?;
        let (input_desc_ref, input_payload) = match parsed_input.as_ref() {
            Some((desc, payload)) => (Some(desc), *payload),
            None => (None, &[][..]),
        };
        let skippy_tokens = skippy::Token::from_i32_slice(token_ids);
        let output_boundary = model_inner.output_boundary();
        let emit_activation_frame = wants_frame && output_boundary.is_some();
        let output_frontier_identity = output_boundary
            .map_or([0; crate::ACTIVATION_IDENTITY_BYTES], |b| {
                b.frontier_identity
            });
        let req = skippy::VerifyFrameRequest {
            tokens: skippy_tokens,
            input_desc: input_desc_ref,
            input_payload,
            emit_activation_frame,
            is_terminal_stage: self.terminal_stage,
            max_draft_tokens: max_draft_tokens.min(NativeMtpDraft::MAX_TOKENS),
            stage_layer_start: model_inner.stage_range().start,
            stage_layer_end: model_inner.stage_range().end,
            producer_stage_index: model_inner.stage_index(),
            output_frontier_identity,
            top_logprobs: sampling.and_then(|s| s.top_logprobs),
            record_signal: false,
        };
        let sampler_opt = if use_sampler {
            self.sampler.as_mut()
        } else {
            None
        };
        let staged = self
            .staged
            .as_mut()
            .ok_or_else(|| anyhow!("an active session is required"))?;
        let out = staged
            .verify_tokens_frame_sampled(&mut self.verify_host, &mut self.state, sampler_opt, &req)
            .map_err(state_error)?;
        self.token_count = self
            .token_count
            .checked_add(u64::try_from(token_ids.len()).context("token count exceeds u64")?)
            .context("session token count overflow")?;
        self.token_history.extend_from_slice(token_ids);
        self.dflash_after_decode(DecodedRows::trailing(0, token_ids.len()));
        let predicted = out
            .predicted_tokens
            .into_iter()
            .map(|token| token.0)
            .collect();
        let draft = NativeMtpDraft::from_proposal(&out.mtp_draft);
        let frame = output_activation_frame_from(
            &model_inner,
            token_ids.len(),
            1,
            out.output_desc.map(|desc| (desc, out.output_payload)),
        )?;
        Ok((predicted, draft, frame))
    }

    pub fn copy_output_activation_frame(
        &mut self,
        token_count: usize,
        _output_capacity: usize,
    ) -> Result<ActivationFrame> {
        if token_count == 0 {
            return Err(anyhow!(
                "copy_output_activation_frame requires at least one token"
            ));
        }
        if !self.is_active() {
            return Err(anyhow!("an active session is required"));
        }
        let model_inner = self
            .model
            .clone()
            .ok_or_else(|| anyhow!("session has no native stage model"))?;
        let ctx = self.llama_context_ptr()?;
        let frontier_identity = model_inner
            .output_boundary()
            .map_or([0; crate::ACTIVATION_IDENTITY_BYTES], |b| {
                b.frontier_identity
            });
        let spec = skippy::ActivationFrameReadoutSpec {
            producer_stage_index: model_inner.stage_index(),
            layer_start: model_inner.stage_range().start,
            layer_end: model_inner.stage_range().end,
            token_count: u32::try_from(token_count).context("token count exceeds u32")?,
            sequence_count: 1,
            frontier_identity,
        };
        let exported = unsafe { skippy::read_context_activation_frame(ctx.cast(), &spec) }
            .map_err(execution_error)?;
        output_activation_frame_from(&model_inner, token_count, 1, exported)
    }

    pub fn sample_current(&mut self, sampling: Option<&SamplingConfig>) -> Result<i32> {
        if !self.is_active() {
            return Err(anyhow!("an active session is required"));
        }
        self.ensure_sampler_for_step(sampling)?;
        let ctx = self.llama_context_ptr()?;
        let skippy_tokens = skippy::Token::from_i32_slice(&self.token_history);
        let draw_index = usize::try_from(self.token_count).unwrap_or(0);
        let sampler = self
            .sampler
            .as_mut()
            .ok_or_else(|| anyhow!("session sampler missing for sample_current"))?;
        sampler
            .accept_pending(skippy_tokens)
            .map_err(chat_sampler_error)?;
        let predicted =
            unsafe { sampler.sample_ith(self.model_raw.cast(), ctx.cast(), -1, draw_index) }
                .map_err(chat_sampler_error)?;
        self.record_sampled_logprobs(predicted.0, -1, sampling);
        Ok(predicted.0)
    }
}

fn decode_request_requires_one_at_a_time(request: &DecodeFrameBatchRequest<'_>) -> bool {
    frame_has_optional_parts(request.input) || exporting_stage_requires_one_request(request.session)
}

/// A failed batch with known native progress. A serial batch can stop after
/// a prefix. A shared batch can execute in full and fail output validation.
///
/// Every request before `executed` has already advanced its session natively,
/// so a caller that tracks its own positions has to account for them before it
/// surfaces the failure. Returning the count here is what lets it stay in
/// sync: the native state cannot be rolled back.
#[derive(Debug)]
pub struct PartialBatchExecution {
    executed: usize,
    error: anyhow::Error,
}

impl PartialBatchExecution {
    fn new(executed: usize, error: anyhow::Error) -> Self {
        Self { executed, error }
    }

    /// A serial readout runs as a one-request batch. Include it if native
    /// execution succeeded before its output was rejected.
    fn after_prefix(prefix: usize, error: anyhow::Error) -> Self {
        match error.downcast::<Self>() {
            Ok(inner) => Self::new(prefix + inner.executed, inner.error),
            Err(error) => Self::new(prefix, error),
        }
    }

    /// Number of requests that executed and advanced their sessions.
    pub fn executed(&self) -> usize {
        self.executed
    }

    /// The failure that stopped the batch.
    pub fn error(&self) -> &anyhow::Error {
        &self.error
    }
}

impl std::fmt::Display for PartialBatchExecution {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            formatter,
            "batch executed {} request(s) before failing: {}",
            self.executed, self.error
        )
    }
}

impl std::error::Error for PartialBatchExecution {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        Some(self.error.as_ref())
    }
}

#[cfg(test)]
mod tests {
    use super::skippy_input_frame;
    use crate::{
        ACTIVATION_FRAME_VERSION, ACTIVATION_MAX_PARTS, ActivationDesc, ActivationFrame,
        ActivationPartDesc, GGML_TYPE_F32,
    };

    /// Construct an activation descriptor for frame-validation fixtures.
    pub(super) fn activation_desc(payload_bytes: u64) -> ActivationDesc {
        let mut parts = [ActivationPartDesc::default(); ACTIVATION_MAX_PARTS];
        parts[0] = ActivationPartDesc {
            ggml_type: GGML_TYPE_F32,
            rank: 2,
            token_axis: 1,
            dimensions: [1, 1, 0, 0],
            byte_strides: [4, 4, 0, 0],
            payload_bytes,
            ..ActivationPartDesc::default()
        };
        ActivationDesc {
            version: ACTIVATION_FRAME_VERSION,
            producer_stage_index: 0,
            layer_start: 0,
            layer_end: 1,
            token_count: 1,
            sequence_count: 1,
            part_count: 1,
            payload_bytes,
            frontier_identity: [0; crate::ACTIVATION_IDENTITY_BYTES],
            parts,
        }
    }

    #[test]
    fn raw_input_frame_rejects_payload_len_mismatch() {
        let frame = ActivationFrame {
            desc: activation_desc(2),
            payload: vec![1],
        };

        let error = skippy_input_frame(Some(&frame)).unwrap_err().to_string();

        assert!(
            error.contains("activation payload length 1 does not match descriptor payload_bytes 2"),
            "unexpected error: {error}"
        );
    }

    /// Raw activation frames accept a payload matching their declared geometry.
    #[test]
    fn raw_input_frame_accepts_matching_payload_len() -> anyhow::Result<()> {
        let frame = ActivationFrame {
            desc: activation_desc(1),
            payload: vec![1],
        };

        let (desc, payload) = skippy_input_frame(Some(&frame))?.expect("frame");

        assert_eq!(desc.payload_bytes, 1);
        assert_eq!(payload, frame.payload.as_slice());
        Ok(())
    }
}
