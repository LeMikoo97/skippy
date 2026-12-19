//! Multimodal stage-zero prefill, downstream decode, and lane settlement.

use super::*;
use crate::frontend::generation::PersistentStageLane;
use skippy_protocol::binary::{StageReply, StageSamplingConfig, StageWireMessage};
use skippy_runtime::MediaPrefillFrame;
use std::net::TcpStream;

struct SplitMediaDecode<'a> {
    request: &'a SplitMultimodalGeneration<'a>,
    session_key: &'a str,
    wire_sampling: &'a Option<StageSamplingConfig>,
    prompt_token_count: usize,
    max_tokens: u32,
}

#[derive(Default)]
struct SplitDecodeMetrics {
    decode_stage0_compute_ms: f64,
    decode_runtime_lock_wait_ms: f64,
    decode_runtime_lock_hold_ms: f64,
    decode_runtime_lock_acquires: usize,
    decode_batch_size_max: usize,
    decode_batch_wait_ms: f64,
    decode_forward_write_ms: f64,
    decode_downstream_wait_ms: f64,
    decode_output_activation_bytes: usize,
    decode_forward_activation_bytes: usize,
}

impl StageOpenAiBackend {
    pub(in crate::frontend) fn generate_split_multimodal_text(
        &self,
        request: SplitMultimodalGeneration<'_>,
        on_text_chunk: impl FnMut(&str) -> InferenceResult<()>,
    ) -> InferenceResult<GeneratedText> {
        let stop_value_storage =
            generation_stop_values(request.stop, request.prompt.chat_parse_metadata.as_deref());
        let stop_values = stop_value_storage
            .iter()
            .map(String::as_str)
            .collect::<Vec<_>>();
        let mut collector =
            TextGenerationCollector::new(self.model_reader(), stop_values, on_text_chunk)?
                .with_reported_stops(reported_stop_count(request.stop))
                .with_emulation_stop(request.emulation_active)
                .with_ignore_eos(request.sampling.ignore_eos);
        let session_id = request.ids.session_id;
        let request_id = request.ids.request_id;
        let session_key = session_id.to_string();
        let receipt_prompt_token_ids = self
            .generation_receipt
            .as_ref()
            .map(|_| self.tokenize(&request.prompt.text))
            .transpose()?
            .map(Arc::<[i32]>::from);
        let lifecycle_prompt_token_ids = self
            .generation_lifecycle
            .as_ref()
            .map(|_| self.tokenize(&request.prompt.text))
            .transpose()?
            .unwrap_or_default();
        let mut lane = request.lane_pool.checkout(&request.ids)?;
        let mut lifecycle = GenerationLifecycleState::new(
            self.generation_lifecycle.as_ref(),
            request.ids.request_id,
            request.ids.session_id,
            request.ids.agent_session_id.clone(),
            request.ids.frontend_request_id,
            &lifecycle_prompt_token_ids,
        );
        let mut prompt_tokens = 0usize;
        let mut receipt = MultimodalReceipt::default();
        let mut receipt_started = false;
        let result = (|| {
            let prefill = self.prefill_split_media(&request, &session_key)?;
            prompt_tokens = prefill.token_count;
            let max_tokens = request
                .max_tokens
                .resolve(prefill.position as usize, self.ctx_size)?;
            let wire_sampling = wire_sampling_config(&request.sampling);
            receipt.observation = self.generation_receipt.as_ref().map(|config| {
                config.observation(
                    usize::try_from(max_tokens)
                        .expect("supported targets represent u32 token budgets as usize"),
                )
            });
            if let (Some(config), Some(prompt_token_ids)) = (
                self.generation_receipt.as_ref(),
                receipt_prompt_token_ids.as_ref(),
            ) {
                config.begin(GenerationStart {
                    request_id,
                    session_id,
                    agent_session_id: request.ids.agent_session_id.clone(),
                    prompt_token_ids: Arc::clone(prompt_token_ids),
                    frontend_request_id: request.ids.frontend_request_id,
                });
                receipt_started = true;
            }

            let reply = self.forward_split_media_prefill(
                &request,
                &prefill,
                &wire_sampling,
                &mut lane.stream,
            )?;
            self.decode_split_media(
                SplitMediaDecode {
                    request: &request,
                    session_key: &session_key,
                    wire_sampling: &wire_sampling,
                    prompt_token_count: prefill.token_count,
                    max_tokens,
                },
                &mut lane.stream,
                reply.predicted,
                &mut collector,
                &mut lifecycle,
                &mut receipt,
            )
        })();

        let pre_stop_cancelled = receipt.cancelled || is_cancelled_error(&result);
        let receipt_result = if receipt_started {
            self.finalize_generation_receipt(
                LocalGenerationReceiptFinalization {
                    session_label: &session_key,
                    request_id,
                    session_id,
                    agent_session_id: request.ids.agent_session_id.as_deref(),
                    prompt_token_ids: receipt_prompt_token_ids.unwrap_or_default(),
                    observation: receipt.observation,
                    cancelled: pre_stop_cancelled,
                    model_generation_elapsed: receipt
                        .model_generation_elapsed
                        .or_else(|| pre_stop_cancelled.then_some(std::time::Duration::ZERO)),
                    frontend_request_id: request.ids.frontend_request_id,
                },
                result.is_ok() || pre_stop_cancelled,
            )
        } else {
            Ok(())
        };

        let stop_result = self.finish_split_media_session(
            &request,
            lane,
            &result,
            pre_stop_cancelled,
            &session_key,
        );
        let final_result = result.and(stop_result);
        let cancelled = pre_stop_cancelled || is_cancelled_error(&final_result);
        if cancelled {
            lifecycle.mark_cancelled();
        }
        lifecycle.finish(final_result.is_ok() || cancelled);
        if final_result.is_ok() {
            receipt_result?;
        }
        final_result?;
        collector.finish(prompt_tokens, GenerationCacheStats::default())
    }
    fn prefill_split_media(
        &self,
        request: &SplitMultimodalGeneration<'_>,
        session_key: &str,
    ) -> InferenceResult<MediaPrefillFrame> {
        if request
            .cancellation
            .is_some_and(skippy_inference_api::CancellationToken::is_cancelled)
        {
            return Err(InferenceError::cancelled("request cancelled"));
        }
        let prefill_timer = PhaseTimer::start();
        let scheduler_session_key = session_key.to_owned();
        let scheduler_prompt = request.prompt.clone();
        let outcome = self.iteration_scheduler.execute_runtime_timed(
            "embedded-media-prefill",
            move |runtime| {
                if !runtime.has_media_projector() {
                    return Err(InferenceError::invalid_request(
                        "multimodal request requires a configured projector",
                    ));
                }
                let runtime_sessions_before = runtime.session_stats();
                let prefill = runtime
                    .prefill_media_frame(
                        &scheduler_session_key,
                        &scheduler_prompt.text,
                        &scheduler_prompt.media,
                    )
                    .map_err(openai_media_error)?;
                let runtime_sessions_after = runtime.session_stats();
                Ok((prefill, runtime_sessions_before, runtime_sessions_after))
            },
        )?;
        let lock_wait_ms = outcome.runtime_lock_wait_ms;
        let runtime_lock_hold_ms = outcome.runtime_lock_hold_ms;
        let (prefill, runtime_sessions_before, runtime_sessions_after) = outcome.value;
        let mut attrs = self.openai_attrs(&request.ids);
        attrs.insert(
            "llama_stage.prefill_token_count".to_string(),
            json!(prefill.token_count),
        );
        attrs.insert(
            "llama_stage.prefill_position".to_string(),
            json!(prefill.position),
        );
        attrs.insert(
            "llama_stage.media_item_count".to_string(),
            json!(request.prompt.media.len()),
        );
        attrs.insert(
            "llama_stage.runtime_lock_wait_ms".to_string(),
            json!(lock_wait_ms),
        );
        attrs.insert(
            "llama_stage.runtime_lock_hold_ms".to_string(),
            json!(runtime_lock_hold_ms),
        );
        attrs.insert("llama_stage.runtime_lock_acquires".to_string(), json!(1));
        attrs.insert(
            "llama_stage.output_activation_bytes".to_string(),
            json!(prefill.output.payload.len()),
        );
        Self::insert_runtime_session_stats(
            &mut attrs,
            "llama_stage.runtime_sessions_before",
            &runtime_sessions_before,
        );
        Self::insert_runtime_session_stats(
            &mut attrs,
            "llama_stage.runtime_sessions_after",
            &runtime_sessions_after,
        );
        self.emit_openai_phase("stage.openai_media_prefill", prefill_timer, attrs);
        Ok(prefill)
    }

    pub(in crate::frontend) fn forward_split_media_prefill(
        &self,
        request: &SplitMultimodalGeneration<'_>,
        prefill: &MediaPrefillFrame,
        wire_sampling: &Option<StageSamplingConfig>,
        stream: &mut TcpStream,
    ) -> InferenceResult<StageReply> {
        if request
            .cancellation
            .is_some_and(skippy_inference_api::CancellationToken::is_cancelled)
        {
            return Err(InferenceError::cancelled("request cancelled"));
        }
        let request_id = request.ids.request_id;
        let session_id = request.ids.session_id;
        let message = generation_config_message(
            request_id,
            session_id,
            prefill.token_count,
            wire_sampling.clone(),
            request.prompt.chat_parse_metadata.as_deref(),
        )?;
        write_stage_message_conditioned(&mut *stream, &message, request.downstream_wire_condition)
            .map_err(openai_io_error)?;
        crate::frontend::embedded_execution::receive_embedded_stage_reply(
            &mut *stream,
            None,
            WireReplyKind::Ack,
            request.cancellation,
        )?;

        let media_chunks = if prefill.chunks.is_empty() {
            return Err(InferenceError::backend(
                "multimodal prefill produced no activation chunks",
            ));
        } else {
            &prefill.chunks
        };
        let prefill_forward_timer = PhaseTimer::start();
        let mut final_reply = None;
        let mut prefill_pos_start = 0usize;
        let mut forward_activation_bytes = 0usize;
        let mut activation_encode_ms = 0.0;
        let mut forward_write_ms = 0.0;
        let mut downstream_wait_ms = 0.0;
        for (chunk_index, chunk) in media_chunks.iter().enumerate() {
            if request
                .cancellation
                .is_some_and(skippy_inference_api::CancellationToken::is_cancelled)
            {
                return Err(InferenceError::cancelled("request cancelled"));
            }
            let is_final_chunk = chunk_index + 1 == media_chunks.len();
            let message = multimodal_prefill_message(MultimodalPrefillArgs {
                request_id,
                session_id,
                prompt_token_count: prefill.token_count,
                pos_start: prefill_pos_start,
                token_count: chunk.token_count,
                tokens: chunk.tokens.clone(),
                positions: chunk.positions.clone(),
                sampling: is_final_chunk.then_some(wire_sampling.clone()).flatten(),
                final_chunk: is_final_chunk,
                request_class: request.ids.request_class(),
            })?;
            let forwarded = forwarded_stage_message_timed(
                &request.config,
                &message,
                &chunk.output,
                request.activation_width,
            )
            .map_err(openai_backend_error)?;
            let write_timer = PhaseTimer::start();
            write_stage_message_conditioned(
                &mut *stream,
                &forwarded.message,
                request.downstream_wire_condition,
            )
            .map_err(openai_io_error)?;
            forward_write_ms += write_timer.elapsed_ms();
            let wait_timer = PhaseTimer::start();
            let expected = if is_final_chunk {
                WireReplyKind::PredictedToken
            } else {
                WireReplyKind::Ack
            };
            let reply = crate::frontend::embedded_execution::receive_embedded_stage_reply(
                &mut *stream,
                None,
                expected,
                request.cancellation,
            )?;
            downstream_wait_ms += wait_timer.elapsed_ms();
            forward_activation_bytes += forwarded.message.activation.len();
            activation_encode_ms += forwarded.activation_encode_ms;
            if is_final_chunk {
                final_reply = Some(reply);
            }
            prefill_pos_start = prefill_pos_start
                .checked_add(chunk.token_count)
                .ok_or_else(|| {
                    InferenceError::backend("multimodal prefill token offset overflow")
                })?;
        }
        let reply = final_reply.ok_or_else(|| {
            InferenceError::backend("multimodal prefill produced no predicted token")
        })?;
        let mut attrs = self.openai_attrs(&request.ids);
        attrs.insert(
            "llama_stage.forward_activation_bytes".to_string(),
            json!(forward_activation_bytes),
        );
        attrs.insert(
            "llama_stage.activation_encode_ms".to_string(),
            json!(activation_encode_ms),
        );
        attrs.insert(
            "llama_stage.forward_write_ms".to_string(),
            json!(forward_write_ms),
        );
        attrs.insert(
            "llama_stage.downstream_wait_ms".to_string(),
            json!(downstream_wait_ms),
        );
        self.emit_openai_phase(
            "stage.openai_media_prefill_forward",
            prefill_forward_timer,
            attrs,
        );

        Ok(reply)
    }

    fn decode_split_media<F: FnMut(&str) -> InferenceResult<()>>(
        &self,
        execution: SplitMediaDecode<'_>,
        stream: &mut TcpStream,
        mut current: i32,
        collector: &mut TextGenerationCollector<'_, F>,
        lifecycle: &mut GenerationLifecycleState,
        receipt: &mut MultimodalReceipt,
    ) -> InferenceResult<()> {
        let request = execution.request;
        let request_id = request.ids.request_id;
        let session_id = request.ids.session_id;
        let decode_timer = PhaseTimer::start();
        // See the batcher in the streaming loop above: progress-cadence
        // commits instead of one observation per decoded token.
        let mut commit_batcher =
            GenerationCommitBatcher::new(self.generation_receipt.as_ref(), request_id, session_id);
        let mut decoded_tokens = 0usize;
        let mut metrics = SplitDecodeMetrics {
            decode_batch_size_max: 1,
            ..Default::default()
        };
        let mut decode_message = ReusableDecodeMessage::new(ReusableDecodeMessageArgs {
            request_id,
            session_id,
            prompt_token_count: execution.prompt_token_count,
            base_pos_start: execution.prompt_token_count,
            sampling: execution.wire_sampling.clone(),
            sideband_capacity: 1,
            native_mtp_draft_tokens: 0,
            request_class: request.ids.request_class(),
        })?;

        let decode_result = (|| -> InferenceResult<()> {
            while decoded_tokens < execution.max_tokens as usize {
                if request
                    .cancellation
                    .is_some_and(skippy_inference_api::CancellationToken::is_cancelled)
                {
                    receipt.cancelled = true;
                    break;
                }
                if let Some(observation) = receipt.observation.as_mut() {
                    observation.record_token(current, request.ids.request_started_at.elapsed());
                }
                commit_batcher.commit(current, request.ids.request_started_at.elapsed());
                lifecycle.commit(current, request.ids.request_started_at.elapsed());
                self.generation_limit.record_output_token();
                if collector.push_token(current)? == TokenControl::Stop {
                    if let Some(observation) = receipt.observation.as_mut() {
                        observation.mark_callback_stop();
                    }
                    lifecycle.mark_callback_stop();
                    decoded_tokens += 1;
                    break;
                }
                decoded_tokens += 1;
                if decoded_tokens >= execution.max_tokens as usize {
                    break;
                }

                let decode_input_index = decoded_tokens - 1;
                let message = decode_message.update(decode_input_index, current)?;
                current = self.decode_split_media_step(
                    &execution,
                    stream,
                    message,
                    current,
                    decode_input_index,
                    &mut metrics,
                )?;
            }
            Ok(())
        })();

        // Before any terminal -- see the streaming loop's flush above.
        commit_batcher.flush();
        receipt.model_generation_elapsed = Some(decode_timer.start_instant.elapsed());
        decode_result?;
        let mut decode_attrs = self.openai_attrs(&request.ids);
        decode_attrs.insert(
            "llama_stage.decode_token_count".to_string(),
            json!(decoded_tokens),
        );
        decode_attrs.insert(
            "llama_stage.stage0_compute_ms".to_string(),
            json!(metrics.decode_stage0_compute_ms),
        );
        decode_attrs.insert(
            "llama_stage.runtime_lock_wait_ms".to_string(),
            json!(metrics.decode_runtime_lock_wait_ms),
        );
        decode_attrs.insert(
            "llama_stage.runtime_lock_hold_ms".to_string(),
            json!(metrics.decode_runtime_lock_hold_ms),
        );
        decode_attrs.insert(
            "llama_stage.runtime_lock_acquires".to_string(),
            json!(metrics.decode_runtime_lock_acquires),
        );
        decode_attrs.insert(
            "llama_stage.decode_batch_size_max".to_string(),
            json!(metrics.decode_batch_size_max),
        );
        decode_attrs.insert(
            "llama_stage.decode_batch_wait_ms".to_string(),
            json!(metrics.decode_batch_wait_ms),
        );
        decode_attrs.insert(
            "llama_stage.forward_write_ms".to_string(),
            json!(metrics.decode_forward_write_ms),
        );
        decode_attrs.insert(
            "llama_stage.downstream_wait_ms".to_string(),
            json!(metrics.decode_downstream_wait_ms),
        );
        decode_attrs.insert(
            "llama_stage.output_activation_bytes".to_string(),
            json!(metrics.decode_output_activation_bytes),
        );
        decode_attrs.insert(
            "llama_stage.forward_activation_bytes".to_string(),
            json!(metrics.decode_forward_activation_bytes),
        );
        self.emit_openai_summary("stage.openai_decode", decode_timer, decode_attrs);
        Ok(())
    }

    fn decode_split_media_step(
        &self,
        execution: &SplitMediaDecode<'_>,
        stream: &mut TcpStream,
        message: &StageWireMessage,
        current: i32,
        decode_input_index: usize,
        metrics: &mut SplitDecodeMetrics,
    ) -> InferenceResult<i32> {
        let request = execution.request;
        let token_timer = PhaseTimer::start();
        let stage0_timer = PhaseTimer::start();
        let batch_outcome = self.iteration_scheduler.execute_frame_iteration(
            execution.session_key,
            u64::try_from(message.pos_start)
                .map_err(|_| InferenceError::backend("negative authoritative decode position"))?,
            &[current],
            &[],
            request.sampling.enabled.then_some(&request.sampling),
            None,
            true,
            None,
        )?;
        if let Some(alignment) = batch_outcome.session_alignment {
            let mut attrs = self.openai_attrs(&request.ids);
            attrs.insert(
                "llama_stage.session_auto_align_before_tokens".to_string(),
                json!(alignment.before_token_count),
            );
            attrs.insert(
                "llama_stage.session_auto_align_after_tokens".to_string(),
                json!(alignment.after_token_count),
            );
            self.telemetry
                .emit_debug("stage.openai_session_auto_align", attrs);
        }
        metrics.decode_runtime_lock_wait_ms += batch_outcome.runtime_lock_wait_ms;
        metrics.decode_runtime_lock_hold_ms += batch_outcome.runtime_lock_hold_ms;
        metrics.decode_runtime_lock_acquires += 1;
        metrics.decode_batch_size_max = metrics.decode_batch_size_max.max(batch_outcome.batch_size);
        metrics.decode_batch_wait_ms += batch_outcome.batch_wait_ms;
        let output = batch_outcome.output;
        let stage0_compute_ms = stage0_timer.elapsed_ms();
        metrics.decode_stage0_compute_ms += stage0_compute_ms;
        let forwarded = forwarded_stage_message_timed(
            &request.config,
            message,
            &output,
            request.activation_width,
        )
        .map_err(openai_backend_error)?;
        metrics.decode_output_activation_bytes = metrics
            .decode_output_activation_bytes
            .saturating_add(output.payload.len());
        metrics.decode_forward_activation_bytes = metrics
            .decode_forward_activation_bytes
            .saturating_add(forwarded.message.activation.len());
        let write_timer = PhaseTimer::start();
        write_stage_message_conditioned(
            &mut *stream,
            &forwarded.message,
            request.downstream_wire_condition,
        )
        .map_err(openai_io_error)?;
        let forward_write_ms = write_timer.elapsed_ms();
        metrics.decode_forward_write_ms += forward_write_ms;
        let wait_timer = PhaseTimer::start();
        let reply = crate::frontend::embedded_execution::receive_embedded_stage_reply(
            &mut *stream,
            request.prediction_return.as_ref(),
            WireReplyKind::PredictedToken,
            request.cancellation,
        )?;
        let downstream_wait_ms = wait_timer.elapsed_ms();
        metrics.decode_downstream_wait_ms += downstream_wait_ms;
        let predicted = reply.predicted;
        // Graph reuse drives split decode throughput, and the benchmark
        // harness already greps the serve log for `n_reused=`. Emit it on
        // a stride so the rate is observable without a debug build or a
        // telemetry sink: phase spans only reach a job artifact, and
        // SKIPPY_GRAPH_TRACE emits nothing here.
        if decode_input_index.is_multiple_of(GRAPH_REUSE_LOG_STRIDE) {
            let stats = lock_runtime(&self.runtime).session_stats();
            if stats.tokens_evaluated > 0 {
                tracing::info!(
                    target: "skippy::graph_reuse",
                    "GRAPH-REUSE n_reused={} n_eval={} reuse_rate={:.4}",
                    stats.graphs_reused,
                    stats.tokens_evaluated,
                    stats.graphs_reused as f64 / stats.tokens_evaluated as f64,
                );
            }
        }
        if self.telemetry.is_debug_enabled() {
            let mut token_attrs = self.openai_attrs(&request.ids);
            token_attrs.insert(
                "llama_stage.decode_step".to_string(),
                json!(decode_input_index),
            );
            token_attrs.insert(
                "llama_stage.stage0_compute_ms".to_string(),
                json!(stage0_compute_ms),
            );
            token_attrs.insert(
                "llama_stage.forward_write_ms".to_string(),
                json!(forward_write_ms),
            );
            token_attrs.insert(
                "llama_stage.downstream_wait_ms".to_string(),
                json!(downstream_wait_ms),
            );
            token_attrs.insert(
                "llama_stage.decode_batch_size".to_string(),
                json!(batch_outcome.batch_size),
            );
            token_attrs.insert(
                "llama_stage.decode_batch_wait_ms".to_string(),
                json!(batch_outcome.batch_wait_ms),
            );
            token_attrs.insert("llama_stage.predicted_token".to_string(), json!(predicted));
            token_attrs.insert("llama_stage.message_kind".to_string(), json!("DecodeEmbd"));
            self.emit_openai_phase("stage.openai_decode_token", token_timer, token_attrs);
        }
        Ok(predicted)
    }

    pub(in crate::frontend) fn finish_split_media_session(
        &self,
        request: &SplitMultimodalGeneration<'_>,
        mut lane: PersistentStageLane,
        result: &InferenceResult<()>,
        cancelled: bool,
        session_key: &str,
    ) -> InferenceResult<()> {
        if result.is_err() || cancelled {
            self.end_split_media_runtime_session(request, session_key);
            let lane_id = lane.id;
            drop(lane);
            request.lane_pool.replace_lane_in_background(lane_id);
            return Ok(());
        }

        let stop_result = stop_split_media_wire_session(request, &mut lane.stream);
        self.end_split_media_runtime_session(request, session_key);

        let lane_id = lane.id;
        match &stop_result {
            Ok(_) => request.lane_pool.return_lane(lane),
            Err(_) => {
                drop(lane);
                request.lane_pool.replace_lane_in_background(lane_id);
            }
        }
        stop_result
    }

    fn end_split_media_runtime_session(
        &self,
        request: &SplitMultimodalGeneration<'_>,
        session_key: &str,
    ) {
        let scheduler_session_key = session_key.to_owned();
        if let Ok(outcome) = self.iteration_scheduler.execute_runtime_timed(
            "openai-embedded-session-stop",
            move |runtime| {
                runtime
                    .end_session_timed(&scheduler_session_key)
                    .map_err(|error| {
                        skippy_inference_api::InferenceError::backend(error.to_string())
                    })
            },
        ) {
            // Prefix-cache exports the session owes run after the response.
            let _ = self.iteration_scheduler.execute_runtime_detached(
                "openai-embedded-session-end-exports",
                crate::runtime_state::RuntimeState::complete_parked_session_ends,
            );
            let runtime_lock_wait_ms = outcome.runtime_lock_wait_ms;
            let drop_stats = outcome.value;
            let mut attrs = self.openai_attrs(&request.ids);
            attrs.insert(
                "llama_stage.runtime_lock_wait_ms".to_string(),
                json!(runtime_lock_wait_ms),
            );
            attrs.insert(
                "llama_stage.session_reset_ms".to_string(),
                json!(drop_stats.reset_ms),
            );
            attrs.insert(
                "llama_stage.session_reset".to_string(),
                json!(drop_stats.reset_session),
            );
            attrs.insert(
                "llama_stage.lane_discarded".to_string(),
                json!(drop_stats.lane_discarded),
            );
            if let Some(reason) = drop_stats.lane_discard_reason.as_deref() {
                attrs.insert("llama_stage.lane_discard_reason".to_string(), json!(reason));
            }
            Self::insert_runtime_session_stats(
                &mut attrs,
                "llama_stage.runtime_sessions_after",
                &drop_stats.stats_after,
            );
            self.telemetry
                .emit_debug("stage.openai_session_stop", attrs);
        }
    }
}

fn stop_split_media_wire_session(
    request: &SplitMultimodalGeneration<'_>,
    stream: &mut TcpStream,
) -> InferenceResult<()> {
    write_stage_message(
        &mut *stream,
        &stop_message(
            request.ids.request_id,
            request.ids.session_id,
            request.ids.request_class(),
        ),
    )
    .map_err(openai_io_error)?;
    crate::frontend::embedded_execution::receive_embedded_stage_reply(
        &mut *stream,
        None,
        WireReplyKind::Ack,
        request.cancellation,
    )
    .map(|_| ())
}
