mod reporting;

use std::net::TcpStream;

use super::{exact_checkpoint_writes_through_l3, prefix_restore, *};
use crate::binary_transport::forwarded_prefill_frames;
use crate::frontend::generation::{EmbeddedFusedFirstDecode, PersistentStageLanePool};
use crate::frontend::prefill::{
    PrefillChunkObservation, PrefillChunkPlanner, PrefillReplyCredits,
    drain_embedded_prefill_replies, prefill_chunk_end, representative_prefill_compute_sample,
    send_prefill_frames,
};
use crate::frontend::wire_messages::{
    OpenAiPrefillChunk, embedded_prefill_message, generation_config_message,
};
use prefix_restore::EmbeddedPrefixRestore;
use skippy_protocol::binary::StageWireMessage;
use skippy_runtime::ActivationFrame;

#[derive(Default)]
struct EmbeddedPrefillMetrics {
    chunks: usize,
    frames: usize,
    min_chunk_size: usize,
    max_chunk_size: usize,
    stage0_compute_ms: f64,
    stage0_compute_max_ms: f64,
    stage0_compute_max_tokens: usize,
    runtime_lock_wait_ms: f64,
    runtime_lock_wait_max_ms: f64,
    runtime_lock_hold_ms: f64,
    runtime_lock_hold_max_ms: f64,
    runtime_lock_acquires: usize,
    runtime_sessions_before: Option<crate::runtime_state::RuntimeSessionStats>,
    runtime_sessions_after: Option<crate::runtime_state::RuntimeSessionStats>,
    forward_write_ms: f64,
    forward_write_max_ms: f64,
    output_activation_bytes: usize,
    forward_activation_bytes: usize,
    downstream_wait_ms: f64,
    downstream_wait_max_ms: f64,
    reply_credits: PrefillReplyCredits,
    stage0_cache_hits: usize,
    stage0_cache_misses: usize,
    stage0_cache_errors: usize,
    chain_cache_restored: bool,
    chain_restored_tokens: usize,
    chain_cache_stats: StageReplyStats,
    stage0_full_recorded: bool,
}

pub(super) struct CompletedPrefill {
    pub(super) token_count: usize,
    pub(super) chain_cache_restored: bool,
    pub(super) fused_first_decode: Option<EmbeddedFusedFirstDecode>,
}

pub(super) struct EmbeddedPrefill<'phase, 'request> {
    pub(super) backend: &'phase StageOpenAiBackend,
    pub(super) request: &'phase EmbeddedStageZeroGeneration<'request>,
    pub(super) session_key: &'phase str,
    pub(super) lane_pool: &'phase PersistentStageLanePool,
    pub(super) wire_sampling: &'phase Option<WireSamplingConfig>,
}

#[derive(Clone, Copy)]
struct PlannedPrefillChunk<'a> {
    prefill_tokens: &'a [i32],
    pos_start: usize,
    end: usize,
    chunk_index: usize,
    unattended: bool,
    prefix_restore_allowed: bool,
    exact_checkpoint_boundary: Option<usize>,
    exact_checkpoint_writes_through_l3: bool,
}

struct ComputedPrefillChunk {
    message: StageWireMessage,
    output: ActivationFrame,
    stage0_timer: PhaseTimer,
    chunk_stage0_compute_ms: f64,
}

impl EmbeddedPrefill<'_, '_> {
    pub(super) fn run(
        &self,
        downstream: &mut TcpStream,
        cache_stats: &mut GenerationCacheStats,
        lifecycle_cancelled: &mut bool,
    ) -> InferenceResult<Option<CompletedPrefill>> {
        let request = self.request;
        let lane_pool = self.lane_pool;
        let prefill_token_count = request.prompt_token_ids.len().saturating_sub(1);
        let prefill_timer = PhaseTimer::start();
        let mut metrics = EmbeddedPrefillMetrics {
            min_chunk_size: usize::MAX,
            ..EmbeddedPrefillMetrics::default()
        };
        let mut prefill_planner = request.prefill_chunk_policy.planner();
        if let Some(estimate) = lane_pool.prefill_transport_estimate() {
            prefill_planner.calibrate_slowest_stage_rate(estimate.slowest_compute_ms_per_token);
        }
        if let Some(seed) = lane_pool.prefill_transport_seed() {
            prefill_planner.observe(seed);
        }
        let fused_first_decode = if prefill_token_count > 0 {
            self.prefill_prompt(
                downstream,
                &request.prompt_token_ids[..prefill_token_count],
                &mut prefill_planner,
                &mut metrics,
                cache_stats,
                lifecycle_cancelled,
            )?
        } else {
            None
        };
        if *lifecycle_cancelled {
            return Ok(None);
        }
        self.report_prefill(prefill_token_count, prefill_timer, &metrics, cache_stats);
        self.send_generation_config(downstream, &mut metrics)?;
        Ok(Some(CompletedPrefill {
            token_count: prefill_token_count,
            chain_cache_restored: metrics.chain_cache_restored,
            fused_first_decode,
        }))
    }

    fn prefill_prompt(
        &self,
        downstream: &mut TcpStream,
        prefill_tokens: &[i32],
        prefill_planner: &mut PrefillChunkPlanner,
        metrics: &mut EmbeddedPrefillMetrics,
        cache_stats: &mut GenerationCacheStats,
        lifecycle_cancelled: &mut bool,
    ) -> InferenceResult<Option<EmbeddedFusedFirstDecode>> {
        let request = self.request;
        let session_key = self.session_key;
        let prefill_token_count = prefill_tokens.len();
        if self.backend.kv.is_some() {
            cache_stats.status = if !prefix_restore::prefix_restore_allowed(request) {
                "bypass_native_mtp"
            } else {
                "miss"
            };
        }
        let EmbeddedPrefixRestore {
            allowed: prefix_restore_allowed,
            chain_cache_restored,
            chain_restored_tokens,
            chain_cache_stats,
            fused_first_decode: restored_first_decode,
        } = self.backend.restore_embedded_prefix(
            request,
            session_key,
            downstream,
            prefill_tokens,
            self.wire_sampling.clone(),
            cache_stats,
        )?;
        metrics.chain_cache_restored = chain_cache_restored;
        metrics.chain_restored_tokens = chain_restored_tokens;
        metrics.chain_cache_stats = chain_cache_stats;
        let mut pos_start = metrics.chain_restored_tokens.min(prefill_tokens.len());
        let exact_checkpoint_boundary =
            self.backend
                .embedded_exact_checkpoint_boundary(request, prefill_tokens, pos_start);
        let durable_exact_checkpoint_boundary = self
            .backend
            .kv
            .as_ref()
            .filter(|kv| kv.payload_is_exact_state())
            .and_then(|kv| kv.exact_shared_checkpoint_token_count(prefill_tokens.len() as u64))
            .and_then(|token_count| usize::try_from(token_count).ok());
        let exact_checkpoint_writes_through_l3 = exact_checkpoint_writes_through_l3(
            exact_checkpoint_boundary,
            durable_exact_checkpoint_boundary,
        );
        // Prompt rows the final stage's DFlash draft never attends.
        let unattended_until = crate::frontend::prefill::split_dflash_unattended_until(
            prefill_tokens.len(),
            request.split_dflash_context_window,
        );
        let mut chunk_index = 0usize;
        while pos_start < prefill_tokens.len() {
            if request
                .cancellation
                .is_some_and(skippy_inference_api::CancellationToken::is_cancelled)
            {
                *lifecycle_cancelled = true;
                drain_embedded_prefill_replies(
                    downstream,
                    &mut metrics.reply_credits.pending,
                    &mut metrics.chain_cache_stats,
                )?;
                return Ok(None);
            }
            let chunk_size = prefill_planner.chunk_size_for(chunk_index, prefill_token_count);
            let mut end = prefill_chunk_end(
                pos_start,
                chunk_size,
                prefill_tokens.len(),
                exact_checkpoint_boundary,
            );
            // A chunk ends where the draft's window starts, so every
            // chunk is wholly inside it or wholly before it.
            let unattended = unattended_until.is_some_and(|until| pos_start < until);
            if let Some(until) = unattended_until.filter(|_| unattended) {
                end = end.min(until);
            }
            let chunk = PlannedPrefillChunk {
                prefill_tokens,
                pos_start,
                end,
                chunk_index,
                unattended,
                prefix_restore_allowed,
                exact_checkpoint_boundary,
                exact_checkpoint_writes_through_l3,
            };
            let computed = self.compute_chunk(&chunk, metrics)?;
            self.forward_chunk(downstream, &chunk, &computed, metrics, prefill_planner)?;
            metrics.chunks += 1;
            pos_start = end;
            chunk_index += 1;
        }
        let drained = drain_embedded_prefill_replies(
            downstream,
            &mut metrics.reply_credits.pending,
            &mut metrics.chain_cache_stats,
        )?;
        metrics.reply_credits.deferred_drained = metrics
            .reply_credits
            .deferred_drained
            .saturating_add(drained.drained_replies);
        metrics.downstream_wait_ms += drained.downstream_wait_ms;
        metrics.downstream_wait_max_ms = metrics
            .downstream_wait_max_ms
            .max(drained.downstream_wait_max_ms);
        if !metrics.chain_cache_restored && !metrics.stage0_full_recorded {
            metrics.stage0_full_recorded = self.backend.record_embedded_stage0_full_prefill(
                session_key,
                request.ids,
                prefill_tokens,
                // Recorded at the end of prefill, before the first
                // token; deferring it shortens TTFT.
                crate::kv_integration::ExactStateKvExport::AtSessionEnd,
            )?;
        }
        Ok(restored_first_decode)
    }

    fn compute_chunk(
        &self,
        chunk: &PlannedPrefillChunk<'_>,
        metrics: &mut EmbeddedPrefillMetrics,
    ) -> InferenceResult<ComputedPrefillChunk> {
        let request = self.request;
        let session_key = self.session_key;
        let request_id = request.ids.request_id;
        let session_id = request.ids.session_id;
        let PlannedPrefillChunk {
            prefill_tokens,
            pos_start,
            end,
            chunk_index,
            unattended,
            prefix_restore_allowed,
            exact_checkpoint_boundary,
            exact_checkpoint_writes_through_l3,
        } = *chunk;
        let prefill_token_count = prefill_tokens.len();
        let chunk = &prefill_tokens[pos_start..end];
        metrics.min_chunk_size = metrics.min_chunk_size.min(chunk.len());
        metrics.max_chunk_size = metrics.max_chunk_size.max(chunk.len());
        let mut message = embedded_prefill_message(OpenAiPrefillChunk {
            seq_id: chunk_index,
            pos_start,
            prefill_token_count,
            tokens: chunk,
            request_id,
            session_id,
            request_class: request.ids.request_class(),
        })?;
        message.state.set_split_dflash_unattended_rows(unattended);
        let stage0_timer = PhaseTimer::start();
        // A stage-0 activation hit skips stage 0's compute, which
        // also produces the split DFlash feature rows it forwards.
        let mut output = if prefix_restore_allowed && !request.split_dflash() {
            self.backend.restore_embedded_stage0_prefill(
                session_key,
                request.ids,
                pos_start as u64,
                chunk,
                request.activation_width,
            )?
        } else {
            None
        };
        if output.is_some() {
            metrics.stage0_cache_hits += 1;
        } else {
            metrics.stage0_cache_misses += usize::from(pos_start == 0);
        }
        let step = request
            .execution
            .reserve(StageWork::Prefill(chunk.len() as u64))?;
        let output = match output.take() {
            Some(output) => {
                step.forward_cached();
                output
            }
            None => {
                self.backend.evict_embedded_stage0_resident_prefix(
                    session_key,
                    request.ids,
                    Some(
                        u64::try_from(prefill_tokens.len().saturating_sub(pos_start))
                            .unwrap_or(u64::MAX),
                    ),
                )?;
                let scheduler_session_key = session_key.to_owned();
                let scheduler_message = message.clone();
                let scheduler_chunk = chunk.to_vec();
                let native_mtp_enabled = request.native_mtp_enabled;
                let native_mtp_max_tokens = request.speculative.native_mtp.max_draft_tokens;
                let outcome = self.backend.iteration_scheduler.execute_runtime_timed(
                    "embedded-prefill",
                    move |runtime| {
                        let sessions_before = runtime.session_stats();
                        let output = run_binary_stage_message(
                            runtime,
                            &scheduler_session_key,
                            &scheduler_message,
                            &scheduler_chunk,
                            None,
                            BinaryStageExecutionOptions::new(false, 0, native_mtp_enabled)
                                .with_native_mtp_max_tokens(native_mtp_max_tokens),
                        )
                        .map_err(openai_backend_error)?
                        .2;
                        let sessions_after = runtime.session_stats();
                        Ok((sessions_before, sessions_after, output))
                    },
                )?;
                step.complete();
                let (sessions_before, sessions_after, output) = outcome.value;
                metrics.runtime_lock_wait_ms += outcome.runtime_lock_wait_ms;
                metrics.runtime_lock_wait_max_ms = metrics
                    .runtime_lock_wait_max_ms
                    .max(outcome.runtime_lock_wait_ms);
                metrics.runtime_lock_acquires += 1;
                metrics
                    .runtime_sessions_before
                    .get_or_insert(sessions_before);
                metrics.runtime_sessions_after = Some(sessions_after);
                metrics.runtime_lock_hold_ms += outcome.runtime_lock_hold_ms;
                metrics.runtime_lock_hold_max_ms = metrics
                    .runtime_lock_hold_max_ms
                    .max(outcome.runtime_lock_hold_ms);
                output
            }
        };
        if let Err(error) = self.backend.record_embedded_stage0_prefill(
            session_key,
            request.ids,
            pos_start as u64,
            chunk,
            request.activation_width,
            &output,
        ) {
            metrics.stage0_cache_errors += 1;
            let mut attrs = self.backend.openai_attrs(request.ids);
            attrs.insert(
                "skippy.kv.decision".to_string(),
                json!("stage0_record_error"),
            );
            attrs.insert(
                "skippy.kv.error_class".to_string(),
                json!(crate::kv_integration::telemetry_error_class_from_message(
                    &error.to_string()
                )),
            );
            self.backend
                .telemetry
                .emit("stage.openai_kv_record_decision", attrs);
        }
        if exact_checkpoint_boundary == Some(end) {
            metrics.stage0_full_recorded |= self.backend.record_embedded_stage0_exact_checkpoint(
                session_key,
                request.ids,
                &prefill_tokens[..end],
                exact_checkpoint_writes_through_l3,
            )?;
        }
        let chunk_stage0_compute_ms = stage0_timer.elapsed_ms();
        metrics.stage0_compute_ms += chunk_stage0_compute_ms;
        (
            metrics.stage0_compute_max_ms,
            metrics.stage0_compute_max_tokens,
        ) = representative_prefill_compute_sample(
            metrics.stage0_compute_max_ms,
            metrics.stage0_compute_max_tokens,
            chunk_stage0_compute_ms,
            chunk.len(),
        );
        Ok(ComputedPrefillChunk {
            message,
            output,
            stage0_timer,
            chunk_stage0_compute_ms,
        })
    }

    fn forward_chunk(
        &self,
        downstream: &mut TcpStream,
        chunk: &PlannedPrefillChunk<'_>,
        computed: &ComputedPrefillChunk,
        metrics: &mut EmbeddedPrefillMetrics,
        prefill_planner: &mut PrefillChunkPlanner,
    ) -> InferenceResult<()> {
        let request = self.request;
        let pos_start = chunk.pos_start;
        let chunk_index = chunk.chunk_index;
        let chunk = &chunk.prefill_tokens[pos_start..chunk.end];
        let ComputedPrefillChunk {
            message,
            output,
            stage0_timer,
            chunk_stage0_compute_ms,
        } = computed;
        let chunk_stage0_compute_ms = *chunk_stage0_compute_ms;
        // The chunk ran as one batch; its output may still need
        // several frames to fit the stage frame budget.
        let forwarded_frames = forwarded_prefill_frames(
            request.config,
            message,
            output,
            request.activation_width,
            crate::binary_transport::PREFILL_FRAME_BUDGET,
            request.split_dflash_downstream_bytes_per_token,
        )
        .map_err(openai_backend_error)?;
        metrics.output_activation_bytes = metrics
            .output_activation_bytes
            .saturating_add(output.payload.len());
        metrics.frames = metrics.frames.saturating_add(forwarded_frames.len());
        request
            .record_forwarded_features(true, skippy_runtime::dflash_feature_payload_bytes(output));
        let pending_prefill_replies_before = metrics.reply_credits.pending;
        let forwarded_messages: Vec<_> = forwarded_frames
            .into_iter()
            .map(|forwarded| forwarded.message)
            .collect();
        let sent = send_prefill_frames(
            downstream,
            &forwarded_messages,
            request.prefill_reply_credit_limit,
            &mut metrics.reply_credits,
            &mut metrics.chain_cache_stats,
            |downstream, frame| {
                let write_started = PhaseTimer::start().start_unix_nanos;
                crate::frontend::backend::write_downstream_or_emit_forward_error(
                    &self.backend.telemetry,
                    request.config,
                    request.ids,
                    write_started,
                    || {
                        write_stage_message_conditioned(
                            &mut *downstream,
                            frame,
                            request.downstream_wire_condition,
                        )
                    },
                )
                .map_err(openai_io_error)
            },
        )?;
        metrics.forward_activation_bytes = metrics
            .forward_activation_bytes
            .saturating_add(sent.activation_bytes);
        let chunk_forward_write_ms = sent.write_ms;
        let chunk_downstream_wait_ms = sent.downstream_wait_ms;
        metrics.forward_write_ms += chunk_forward_write_ms;
        metrics.forward_write_max_ms = metrics.forward_write_max_ms.max(chunk_forward_write_ms);
        metrics.downstream_wait_ms += chunk_downstream_wait_ms;
        metrics.downstream_wait_max_ms =
            metrics.downstream_wait_max_ms.max(chunk_downstream_wait_ms);
        prefill_planner.observe(PrefillChunkObservation {
            compute_ms: chunk_stage0_compute_ms,
            forward_write_ms: chunk_forward_write_ms,
            downstream_wait_ms: chunk_downstream_wait_ms,
        });
        let mut chunk_attrs = self.backend.openai_attrs(request.ids);
        chunk_attrs.insert("llama_stage.message_kind".to_string(), json!("PrefillEmbd"));
        chunk_attrs.insert("llama_stage.seq_id".to_string(), json!(chunk_index));
        chunk_attrs.insert("llama_stage.pos_start".to_string(), json!(pos_start));
        chunk_attrs.insert("llama_stage.token_count".to_string(), json!(chunk.len()));
        chunk_attrs.insert(
            "llama_stage.stage0_compute_ms".to_string(),
            json!(chunk_stage0_compute_ms),
        );
        chunk_attrs.insert(
            "llama_stage.forward_write_ms".to_string(),
            json!(chunk_forward_write_ms),
        );
        chunk_attrs.insert(
            "llama_stage.downstream_wait_ms".to_string(),
            json!(chunk_downstream_wait_ms),
        );
        chunk_attrs.insert(
            "llama_stage.output_activation_bytes".to_string(),
            json!(output.payload.len()),
        );
        chunk_attrs.insert(
            "llama_stage.forward_activation_bytes".to_string(),
            json!(sent.activation_bytes),
        );
        chunk_attrs.insert(
            "llama_stage.forward_frame_count".to_string(),
            json!(forwarded_messages.len()),
        );
        chunk_attrs.insert(
            "skippy.prefill_credit_limit".to_string(),
            json!(request.prefill_reply_credit_limit),
        );
        chunk_attrs.insert(
            "skippy.prefill_pending_replies_before".to_string(),
            json!(pending_prefill_replies_before),
        );
        chunk_attrs.insert(
            "skippy.prefill_pending_replies_after".to_string(),
            json!(metrics.reply_credits.pending),
        );
        chunk_attrs.insert(
            "skippy.prefill_credit_wait_count".to_string(),
            json!(sent.credit_waits),
        );
        chunk_attrs.insert(
            "skippy.prefill_deferred_replies_drained".to_string(),
            json!(sent.deferred_drained),
        );
        self.backend.telemetry.emit_debug_span(
            "stage.openai_prefill_chunk",
            chunk_attrs,
            stage0_timer.start_unix_nanos,
            now_unix_nanos() as u64,
        );
        Ok(())
    }

    fn send_generation_config(
        &self,
        downstream: &mut TcpStream,
        metrics: &mut EmbeddedPrefillMetrics,
    ) -> InferenceResult<()> {
        let request = self.request;
        let lane_pool = self.lane_pool;
        let session_key = self.session_key;
        let request_id = request.ids.request_id;
        let session_id = request.ids.session_id;
        let message = generation_config_message(
            request_id,
            session_id,
            request.prompt_token_ids.len(),
            self.wire_sampling.clone(),
            request.chat_sampling_metadata,
        )?;
        let config_write_timer = PhaseTimer::start();
        crate::frontend::backend::write_downstream_or_emit_forward_error(
            &self.backend.telemetry,
            request.config,
            request.ids,
            config_write_timer.start_unix_nanos,
            || {
                write_stage_message_conditioned(
                    &mut *downstream,
                    &message,
                    request.downstream_wire_condition,
                )
            },
        )
        .map_err(openai_io_error)?;
        let reply = recv_reply(&mut *downstream).map_err(openai_io_error)?;
        if reply.kind != WireReplyKind::Ack {
            return Err(InferenceError::backend(format!(
                "expected generation config ACK from downstream, got {:?}",
                reply.kind
            )));
        }
        metrics.chain_cache_stats.merge(reply.stats);
        lane_pool.observe_prefill_transport(
            &metrics.chain_cache_stats,
            metrics.stage0_compute_max_ms,
            metrics.stage0_compute_max_tokens,
            metrics.forward_write_max_ms,
            metrics.downstream_wait_max_ms,
        );
        if let Some(estimate) = lane_pool.prefill_transport_estimate() {
            let mut calibration_attrs = self.backend.openai_attrs(request.ids);
            calibration_attrs.insert(
                "llama_stage.prefill_bottleneck_compute_ms".to_string(),
                json!(estimate.slowest_compute_ms),
            );
            calibration_attrs.insert(
                "llama_stage.prefill_bottleneck_compute_ms_per_token".to_string(),
                json!(estimate.slowest_compute_ms_per_token),
            );
            calibration_attrs.insert(
                "llama_stage.prefill_bottleneck_stage_index".to_string(),
                json!(estimate.bottleneck_stage_index),
            );
            calibration_attrs.insert(
                "llama_stage.prefill_bottleneck_token_count".to_string(),
                json!(estimate.bottleneck_token_count),
            );
            calibration_attrs.insert(
                "llama_stage.prefill_transport_write_to_compute".to_string(),
                json!(estimate.write_to_compute),
            );
            calibration_attrs.insert(
                "llama_stage.prefill_transport_wait_to_compute".to_string(),
                json!(estimate.wait_to_compute),
            );
            calibration_attrs.insert(
                "llama_stage.prefill_calibration_observations".to_string(),
                json!(estimate.observations),
            );
            self.backend
                .telemetry
                .emit("stage.openai_prefill_calibration", calibration_attrs);
        }
        if metrics.chain_cache_restored {
            self.backend
                .evict_embedded_stage0_resident_prefix(session_key, request.ids, None)?;
        }
        Ok(())
    }
}
