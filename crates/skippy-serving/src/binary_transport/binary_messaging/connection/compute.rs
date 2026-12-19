use super::super::session_lifecycle::{
    SessionAutoAlignObservation, align_session_to_target, record_session_auto_align,
};
use super::super::telemetry::{insert_runtime_session_stats, record_prefill_stage_compute};
use super::{BinaryMessageContext, FrameContext};
use crate::binary_transport::BinaryStageExecutionOptions;
use crate::binary_transport::binary_kv::BinaryKvLookupResult;
use crate::binary_transport::binary_kv::accumulate_shared_prefill_tokens;
use crate::binary_transport::binary_kv::add_binary_record_stats;
use crate::binary_transport::binary_kv::emit_binary_proactive_eviction;
use crate::binary_transport::binary_kv::maybe_lookup_binary_prefill;
use crate::binary_transport::binary_kv::maybe_record_binary_full_prefill;
use crate::binary_transport::binary_kv::prepare_binary_prefill;
use crate::binary_transport::kv_eviction::evict_binary_resident_prefix_for_decode;
use crate::binary_transport::kv_eviction::{
    BinaryProactiveEviction, binary_proactive_eviction_plan,
};
use crate::binary_transport::peer_sampling::runtime_sampling_config;
use crate::binary_transport::prefill_execution::{
    executable_prefill_start, suffix_activation_frame,
};
use crate::binary_transport::run_binary_stage_message;
use crate::binary_transport::stage_execution::binary_message_attrs;
use crate::binary_transport::stage_execution::decode_record_tokens_sideband;
use crate::binary_transport::stage_execution::elapsed_ms;
use crate::binary_transport::stage_execution::empty_activation_frame;
use crate::binary_transport::stage_execution::input_activation_frame;
use crate::binary_transport::stage_execution::stage_mask;
use crate::binary_transport::stage_execution::token_sideband_or_fill;
use crate::binary_transport::stage_execution::{
    is_decode_frame_batch_candidate, is_decode_step_frame,
};
use crate::binary_transport::stage_output_activation_capacity;
use crate::runtime_state::RuntimeSessionStats;
use crate::stage_session::StageReservation;
use crate::telemetry::now_unix_nanos;
use anyhow::{Context, Result};
use serde_json::json;
use skippy_protocol::binary::StageNativeMtpDraft;
use skippy_protocol::binary::StageReplyStats;
use skippy_protocol::binary::StageWireMessage;
use skippy_protocol::binary::WireMessageKind;
use skippy_runtime::ActivationFrame;
use std::time::Instant;

pub(super) struct ExecutedBinaryFrame {
    pub(super) message: StageWireMessage,
    pub(super) predicted_token: i32,
    pub(super) predicted_tokens: Vec<i32>,
    pub(super) output: ActivationFrame,
    pub(super) native_mtp_draft: Option<StageNativeMtpDraft>,
    pub(super) reply_stats: StageReplyStats,
    pub(super) compute: BinaryFrameComputeStats,
}

pub(super) fn execute_binary_data_frame(
    context: &BinaryMessageContext<'_>,
    has_downstream: bool,
    message: StageWireMessage,
    frame: &FrameContext<'_>,
) -> Result<ExecutedBinaryFrame> {
    let (message, mut prepared) = prepare_binary_frame(context, message, frame.session_key)?;
    let mut compute = BinaryFrameComputeStats {
        alignment: std::mem::take(&mut prepared.alignment),
        input_activation_bytes: message.activation.len(),
        decode_batch_size: 1,
        ..Default::default()
    };
    let (message, (predicted_token, predicted_tokens, output, native_mtp_draft)) =
        execute_binary_frame(
            context,
            has_downstream,
            &mut prepared,
            message,
            frame,
            &mut compute,
        )?;
    record_binary_frame_compute(
        context,
        frame,
        &message,
        output.payload.len(),
        prepared.restored_prefill,
        &mut prepared.reply_stats,
        &compute,
    );
    let output = record_binary_frame_cache(
        context,
        CacheRecordFrame {
            session_key: frame.session_key,
            token_ids: &prepared.token_ids,
            restored_tokens: prepared.lookup_result.restored_tokens as u64,
            restored_prefill: prepared.restored_prefill,
        },
        &message,
        output,
        &mut prepared.reply_stats,
    )?;
    Ok(ExecutedBinaryFrame {
        message,
        predicted_token,
        predicted_tokens,
        output,
        native_mtp_draft,
        reply_stats: prepared.reply_stats,
        compute,
    })
}

struct BinaryPreparedFrame {
    token_ids: Vec<i32>,
    lookup_result: BinaryKvLookupResult,
    reply_stats: StageReplyStats,
    align_target: Option<u64>,
    align_in_compute: bool,
    alignment: SessionAutoAlignObservation,
    restored_prefill: bool,
    executable_prefill_start: usize,
}

fn prepare_binary_frame(
    context: &BinaryMessageContext<'_>,
    mut message: StageWireMessage,
    session_key: &str,
) -> Result<(StageWireMessage, BinaryPreparedFrame)> {
    let BinaryMessageContext {
        config,
        iteration_scheduler,
        kv,
        telemetry,
        output_activation_width,
        ..
    } = *context;
    let token_ids = token_sideband_or_fill(&message)?;
    // Session alignment must run on the scheduler before any lookup or
    // compute touches the runtime, but it does not deserve its own
    // scheduler round-trip: it rides inside the first runtime closure
    // that executes for this message (lookup when the prefix cache will
    // run one, otherwise the compute dispatch, and the batched decode
    // path aligns internally from its target token count).
    let align_target = message.authoritative_session_position();
    let mut alignment = SessionAutoAlignObservation::default();
    if message.kind.is_prefill()
        && let Some(cache) = kv
    {
        accumulate_shared_prefill_tokens(
            &cache.split_prefill_tokens,
            session_key,
            message.pos_start.max(0) as usize,
            &token_ids,
        );
    }
    let mut reply_stats = StageReplyStats::default();
    let lookup_needed = kv.is_some_and(|cache| cache.should_lookup())
        && message.kind.is_prefill()
        && !message.kind.requires_predicted_reply()
        && !token_ids.is_empty();
    let lookup_result = if lookup_needed {
        let lookup_config = config.clone();
        let prepared = prepare_binary_prefill(
            config,
            kv,
            session_key,
            &message,
            &token_ids,
            output_activation_width,
        );
        let lookup_telemetry = telemetry.clone();
        let lookup_session_key = session_key.to_owned();
        let lookup_token_ids = token_ids.clone();
        let (returned_message, auto_align, lookup_result) = iteration_scheduler
            .execute_global_mutation("binary-prefix-lookup", move |runtime| {
                let auto_align = align_session_to_target(
                    runtime,
                    &lookup_telemetry,
                    &lookup_session_key,
                    align_target,
                )
                .map_err(|error| {
                    skippy_inference_api::InferenceError::backend(format!("{error:#}"))
                })?;
                let lookup_result = maybe_lookup_binary_prefill(
                    &lookup_config,
                    runtime,
                    prepared,
                    &lookup_telemetry,
                    &lookup_session_key,
                    &message,
                    &lookup_token_ids,
                );
                Ok((message, auto_align, lookup_result))
            })
            .map_err(|error| anyhow::anyhow!(format!("{error:#}")))?;
        message = returned_message;
        alignment = auto_align;
        lookup_result
    } else {
        BinaryKvLookupResult::default()
    };
    reply_stats.merge(lookup_result.stats);
    let restored_prefill =
        lookup_result.restored_tokens >= token_ids.len() && !token_ids.is_empty();
    let executable_prefill_start = executable_prefill_start(
        message.kind,
        lookup_result.restored_tokens,
        token_ids.len(),
        config.layer_start,
        config.downstream.is_some(),
    );
    if executable_prefill_start > 0 && message.positions.len() == token_ids.len() {
        message.positions.drain(..executable_prefill_start);
    }
    Ok((
        message,
        BinaryPreparedFrame {
            token_ids,
            lookup_result,
            reply_stats,
            align_target,
            align_in_compute: !lookup_needed,
            alignment,
            restored_prefill,
            executable_prefill_start,
        },
    ))
}

type BinaryComputedFrame = (i32, Vec<i32>, ActivationFrame, Option<StageNativeMtpDraft>);

#[derive(Default)]
pub(super) struct BinaryFrameComputeStats {
    pub(super) alignment: SessionAutoAlignObservation,
    pub(super) compute_ms: f64,
    pub(super) compute_start_unix_nanos: u64,
    pub(super) compute_end_unix_nanos: u64,
    pub(super) input_activation_decode_ms: f64,
    pub(super) input_activation_bytes: usize,
    pub(super) runtime_lock_wait_ms: f64,
    pub(super) runtime_lock_hold_ms: f64,
    pub(super) runtime_lock_acquires: usize,
    pub(super) runtime_sessions_before: Option<RuntimeSessionStats>,
    pub(super) runtime_sessions_after: Option<RuntimeSessionStats>,
    decode_batch_size: usize,
    decode_batch_wait_ms: f64,
    proactive_eviction: Option<BinaryProactiveEviction>,
    pub(super) dflash_draft_follows: bool,
}

struct BinaryExecutableFrame<'a> {
    session_key: &'a str,
    executable_token_ids: &'a [i32],
    align_target: Option<u64>,
    align_in_compute: bool,
    restored_prefill: bool,
    has_downstream: bool,
}

fn execute_binary_frame(
    context: &BinaryMessageContext<'_>,
    has_downstream: bool,
    prepared: &mut BinaryPreparedFrame,
    mut message: StageWireMessage,
    frame: &FrameContext<'_>,
    stats: &mut BinaryFrameComputeStats,
) -> Result<(StageWireMessage, BinaryComputedFrame)> {
    let config = context.config;
    if prepared.restored_prefill {
        let now = now_unix_nanos() as u64;
        stats.compute_start_unix_nanos = now;
        stats.compute_end_unix_nanos = now;
        let current_token = message.state.current_token;
        let output = prepared
            .lookup_result
            .activation
            .clone()
            .unwrap_or_else(|| empty_activation_frame(config, &message));
        return Ok((message, (current_token, Vec::new(), output, None)));
    }

    let executable_prefill_start = prepared.executable_prefill_start;
    let executable_token_ids = &prepared.token_ids[executable_prefill_start..];
    let reservation = frame.admission.reserve(executable_token_ids.len())?;
    let input_decode_started = Instant::now();
    let input = suffix_activation_frame(
        input_activation_frame(config, context.topology, &mut message)?,
        executable_prefill_start,
    )?;
    if stats.input_activation_bytes != 0 {
        stats.input_activation_decode_ms = elapsed_ms(input_decode_started);
    }
    stats.compute_start_unix_nanos = now_unix_nanos() as u64;
    let compute_started = Instant::now();
    // DFlash feature rows and a final stage's draft-context counters follow
    // the unbatched path even when a frame lost its rows.
    let use_decode_frame_batch = is_decode_frame_batch_candidate(
        config,
        &message,
        executable_token_ids,
        context.native_mtp_enabled,
        context.last_stage_batching,
    ) && !message.state.split_dflash()
        && !input
            .as_ref()
            .is_some_and(skippy_runtime::frame_has_dflash_features);
    let outcome = if use_decode_frame_batch {
        let result = execute_batched_binary_frame(
            context,
            &message,
            frame.session_key,
            executable_token_ids,
            input,
            reservation,
            stats,
        )?;
        (message, result)
    } else {
        let execution = BinaryExecutableFrame {
            session_key: frame.session_key,
            executable_token_ids,
            align_target: prepared.align_target,
            align_in_compute: prepared.align_in_compute,
            restored_prefill: prepared.restored_prefill,
            has_downstream,
        };
        execute_scheduler_binary_frame(
            context,
            execution,
            message,
            input,
            reservation,
            &mut prepared.reply_stats,
            stats,
        )?
    };
    stats.compute_ms = elapsed_ms(compute_started);
    stats.compute_end_unix_nanos = now_unix_nanos() as u64;
    Ok(outcome)
}

fn execute_batched_binary_frame(
    context: &BinaryMessageContext<'_>,
    message: &StageWireMessage,
    session_key: &str,
    executable_token_ids: &[i32],
    input: Option<ActivationFrame>,
    reservation: Option<StageReservation>,
    stats: &mut BinaryFrameComputeStats,
) -> Result<BinaryComputedFrame> {
    let BinaryMessageContext {
        config,
        telemetry,
        iteration_scheduler,
        ..
    } = *context;
    let token_id = executable_token_ids
        .first()
        .copied()
        .unwrap_or(message.state.current_token);
    let sampling = runtime_sampling_config(message.sampling.as_ref(), config.ctx_size);
    let target_token_count = message
        .authoritative_session_position()
        .ok_or_else(|| anyhow::anyhow!("batched decode frame has no authoritative position"))?;
    let outcome = iteration_scheduler
        .execute_frame_iteration(
            session_key,
            target_token_count,
            &[token_id],
            &[],
            sampling.as_ref(),
            input,
            true,
            reservation,
        )
        .map_err(|error| anyhow::anyhow!(format!("{error:#}")))
        .context("execute batched binary decode frame")?;
    stats.runtime_lock_wait_ms = outcome.runtime_lock_wait_ms;
    stats.runtime_lock_hold_ms = outcome.runtime_lock_hold_ms;
    stats.runtime_lock_acquires = 1;
    stats.decode_batch_size = outcome.batch_size;
    stats.decode_batch_wait_ms = outcome.batch_wait_ms;
    // The batched frame aligns the session internally from its
    // target token count, so surface that trim on the same
    // counter and event as the explicit alignment paths. It is
    // fused into the decode, so it reports no standalone elapsed.
    if let Some(align) = outcome.session_alignment.as_ref() {
        let observation = record_session_auto_align(telemetry, session_key, align, 0.0);
        stats.alignment.count = observation.count;
        stats.alignment.elapsed_ms = observation.elapsed_ms;
        stats.alignment.trimmed_tokens = observation.trimmed_tokens;
    }
    // The final stage reports its sampled token as the predicted
    // token list, matching the unbatched final-stage path.
    let predicted_tokens = if config.downstream.is_none() {
        vec![outcome.predicted]
    } else {
        Vec::new()
    };
    Ok((outcome.predicted, predicted_tokens, outcome.output, None))
}

fn execute_scheduler_binary_frame(
    context: &BinaryMessageContext<'_>,
    frame: BinaryExecutableFrame<'_>,
    message: StageWireMessage,
    input: Option<ActivationFrame>,
    reservation: Option<StageReservation>,
    reply_stats: &mut StageReplyStats,
    stats: &mut BinaryFrameComputeStats,
) -> Result<(StageWireMessage, BinaryComputedFrame)> {
    let BinaryMessageContext {
        config,
        telemetry,
        iteration_scheduler,
        kv,
        native_mtp_enabled,
        ..
    } = *context;
    let BinaryExecutableFrame {
        session_key,
        executable_token_ids,
        restored_prefill,
        ..
    } = frame;
    let eviction_plan = binary_proactive_eviction_plan(
        message.kind,
        message.pos_start,
        restored_prefill,
        executable_token_ids.len(),
        (message.state.prompt_token_count.max(0) as usize)
            .saturating_sub(message.pos_start.max(0) as usize),
    );
    let has_downstream = config.downstream.is_some();
    let sample_prefill_final =
        message.kind == WireMessageKind::PrefillFinalEmbd && !frame.has_downstream;
    // One decode step for this stage's compute meter. A batched decode
    // frame is counted by the scheduler that runs it.
    let decode_step = is_decode_step_frame(message.kind);
    let verify_tokens = (message.kind == WireMessageKind::VerifyWindow)
        .then_some(executable_token_ids.len() as u64);
    let scheduler_session_key = session_key.to_owned();
    let scheduler_token_ids = executable_token_ids.to_vec();
    let scheduler_kv = kv.cloned();
    let scheduler_telemetry = telemetry.clone();
    let align_in_compute = frame.align_in_compute;
    let align_target = frame.align_target;
    let collect_session_stats = telemetry.is_debug_enabled();
    let execute_context = format!(
        "execute scheduler-owned binary stage message \
         kind={:?} pos_start={} token_count={} tokens={} \
         executable_tokens={} activation_bytes={}",
        message.kind,
        message.pos_start,
        message.token_count,
        message.tokens.len(),
        executable_token_ids.len(),
        stats.input_activation_bytes,
    );
    let scheduler_message = message;
    let outcome = iteration_scheduler
        .execute_global_mutation_timed("binary-stage-execute", move |runtime| {
            let output_capacity = stage_output_activation_capacity(
                has_downstream,
                scheduler_message.token_count,
                runtime.output_activation_boundary(),
            )
            .map_err(|error| skippy_inference_api::InferenceError::backend(format!("{error:#}")))?;
            let auto_align = if align_in_compute {
                align_session_to_target(
                    runtime,
                    &scheduler_telemetry,
                    &scheduler_session_key,
                    align_target,
                )
                .map_err(|error| {
                    skippy_inference_api::InferenceError::backend(format!("{error:#}"))
                })?
            } else {
                Default::default()
            };
            let sessions_before = collect_session_stats.then(|| runtime.session_stats());
            let eviction = if eviction_plan.required {
                Some(
                    evict_binary_resident_prefix_for_decode(
                        runtime,
                        scheduler_kv.as_ref(),
                        &scheduler_session_key,
                        eviction_plan,
                    )
                    .map_err(|error| {
                        skippy_inference_api::InferenceError::backend(format!("{error:#}"))
                    })?,
                )
            } else {
                None
            };
            let result = run_binary_stage_message(
                runtime,
                &scheduler_session_key,
                &scheduler_message,
                &scheduler_token_ids,
                input.as_ref(),
                BinaryStageExecutionOptions::new(
                    sample_prefill_final,
                    output_capacity,
                    native_mtp_enabled,
                ),
            )
            .map_err(|error| skippy_inference_api::InferenceError::backend(format!("{error:#}")))?;
            let dflash_stats =
                runtime.dflash_reply_stats(&scheduler_session_key, scheduler_message.state);
            if decode_step {
                runtime.compute_meter().record_decode_tokens(1);
            }
            if let Some(tokens) = verify_tokens {
                runtime.compute_meter().record_verify_tokens(tokens);
            }
            let draft_follows = runtime.dflash_draft_deferred(&scheduler_session_key);
            let sessions_after = collect_session_stats.then(|| runtime.session_stats());
            Ok((
                scheduler_message,
                auto_align,
                sessions_before,
                sessions_after,
                eviction,
                (result, dflash_stats, draft_follows),
            ))
        })
        .map_err(|error| anyhow::anyhow!(format!("{error:#}")))
        .with_context(|| execute_context)?;
    if let Some(reservation) = reservation {
        reservation.complete();
    }
    stats.runtime_lock_wait_ms = outcome.runtime_lock_wait_ms;
    stats.runtime_lock_hold_ms = outcome.runtime_lock_hold_ms;
    stats.runtime_lock_acquires = 1;
    let (
        returned_message,
        auto_align,
        sessions_before,
        sessions_after,
        eviction,
        (result, dflash_stats, draft_follows),
    ) = outcome.value;
    reply_stats.merge(dflash_stats);
    stats.dflash_draft_follows = draft_follows;
    if align_in_compute {
        stats.alignment.count = auto_align.count;
        stats.alignment.elapsed_ms = auto_align.elapsed_ms;
        stats.alignment.trimmed_tokens = auto_align.trimmed_tokens;
    }
    stats.runtime_sessions_before = sessions_before;
    stats.runtime_sessions_after = sessions_after;
    stats.proactive_eviction = eviction;
    Ok((returned_message, result))
}

fn record_binary_frame_compute(
    context: &BinaryMessageContext<'_>,
    frame: &FrameContext<'_>,
    message: &StageWireMessage,
    output_bytes: usize,
    restored_prefill: bool,
    reply_stats: &mut StageReplyStats,
    stats: &BinaryFrameComputeStats,
) {
    let BinaryMessageContext {
        config, telemetry, ..
    } = *context;
    let session_id = frame.session_id;
    record_prefill_stage_compute(reply_stats, config, message, stats.compute_ms);
    if telemetry.is_debug_enabled() {
        let mut decode_attrs = binary_message_attrs(config, session_id, message);
        decode_attrs.insert(
            "skippy.output_activation_bytes".to_string(),
            json!(output_bytes),
        );
        decode_attrs.insert("skippy.compute_ms".to_string(), json!(stats.compute_ms));
        decode_attrs.insert(
            "llama_stage.input_activation_decode_ms".to_string(),
            json!(stats.input_activation_decode_ms),
        );
        decode_attrs.insert(
            "llama_stage.runtime_lock_wait_ms".to_string(),
            json!(stats.runtime_lock_wait_ms),
        );
        decode_attrs.insert(
            "llama_stage.runtime_lock_hold_ms".to_string(),
            json!(stats.runtime_lock_hold_ms),
        );
        decode_attrs.insert(
            "llama_stage.runtime_lock_acquires".to_string(),
            json!(stats.runtime_lock_acquires),
        );
        decode_attrs.insert(
            "llama_stage.decode_batch_size".to_string(),
            json!(stats.decode_batch_size),
        );
        decode_attrs.insert(
            "llama_stage.decode_batch_wait_ms".to_string(),
            json!(stats.decode_batch_wait_ms),
        );
        if let Some(stats) = stats.runtime_sessions_before.as_ref() {
            insert_runtime_session_stats(
                &mut decode_attrs,
                "llama_stage.runtime_sessions_before",
                stats,
            );
        }
        if let Some(stats) = stats.runtime_sessions_after.as_ref() {
            insert_runtime_session_stats(
                &mut decode_attrs,
                "llama_stage.runtime_sessions_after",
                stats,
            );
        }
        if let Some(eviction) = stats.proactive_eviction.as_ref() {
            eviction.insert_attrs(&mut decode_attrs);
        }
        decode_attrs.insert(
            "skippy.kv.restored_prefill".to_string(),
            json!(restored_prefill),
        );
        decode_attrs.insert(
            "llama_stage.compute_start_unix_nanos".to_string(),
            json!(stats.compute_start_unix_nanos),
        );
        decode_attrs.insert(
            "llama_stage.compute_end_unix_nanos".to_string(),
            json!(stats.compute_end_unix_nanos),
        );
        telemetry.emit_debug_span(
            "stage.binary_llama_decode",
            decode_attrs,
            stats.compute_start_unix_nanos,
            stats.compute_end_unix_nanos,
        );
    }
    if let Some(eviction) = stats.proactive_eviction.as_ref() {
        emit_binary_proactive_eviction(telemetry, eviction);
    }
}

struct CacheRecordFrame<'a> {
    session_key: &'a str,
    token_ids: &'a [i32],
    restored_tokens: u64,
    restored_prefill: bool,
}

fn record_binary_frame_cache(
    context: &BinaryMessageContext<'_>,
    frame: CacheRecordFrame<'_>,
    message: &StageWireMessage,
    mut output: ActivationFrame,
    reply_stats: &mut StageReplyStats,
) -> Result<ActivationFrame> {
    let BinaryMessageContext {
        config,
        telemetry,
        kv,
        iteration_scheduler,
        output_activation_width,
        ..
    } = *context;
    let CacheRecordFrame {
        session_key,
        token_ids,
        restored_tokens,
        restored_prefill,
    } = frame;
    let accumulated_prefill_tokens = kv.and_then(|cache| {
        cache
            .split_prefill_tokens
            .lock()
            .expect("split prefill token lock poisoned")
            .get(session_key)
            .cloned()
    });
    if message.kind.is_prefill() && !restored_prefill {
        let record_config = config.clone();
        let record_kv = kv.cloned();
        let record_telemetry = telemetry.clone();
        let record_session_key = session_key.to_owned();
        let record_message = message.clone();
        let record_accumulated_prefill_tokens = accumulated_prefill_tokens.clone();
        let record_token_ids = token_ids.to_vec();
        let (record, returned_output) = iteration_scheduler
            .execute_runtime("binary-prefill-record", move |runtime| {
                let record = super::super::prefill_recording::record_completed_prefill(
                    &record_config,
                    runtime,
                    record_kv.as_ref(),
                    &record_telemetry,
                    &record_session_key,
                    &record_message,
                    record_accumulated_prefill_tokens.as_deref(),
                    &record_token_ids,
                    restored_tokens,
                    output_activation_width,
                    &output,
                );
                Ok((record, output))
            })
            .map_err(|error| anyhow::anyhow!(format!("{error:#}")))?;
        output = returned_output;
        if record.recorded_pages > 0 {
            reply_stats.kv_recorded_pages += record.recorded_pages as i64;
            reply_stats.kv_record_stage_mask |= stage_mask(config.stage_index);
        }
        if record.recorded_activations > 0 {
            reply_stats.kv_recorded_bytes = reply_stats
                .kv_recorded_bytes
                .saturating_add(record.recorded_activation_bytes as i64);
        }
    }

    let completed_prompt_tokens = decode_record_tokens_sideband(message).or_else(|| {
        message
            .kind
            .requires_predicted_reply()
            .then_some(accumulated_prefill_tokens.as_deref())
            .flatten()
    });
    // The record helper's own no-record gates are runtime-free; checking
    // them here keeps the recorder's scheduler round-trip (and the
    // message/token clones feeding it) off the per-token path whenever
    // the prefix cache would not record anyway.
    let full_prefill_record_needed = kv.is_some_and(|cache| cache.should_record())
        && completed_prompt_tokens.is_some_and(|tokens| !tokens.is_empty());
    if full_prefill_record_needed && let Some(full_prompt_tokens) = completed_prompt_tokens {
        let record_config = config.clone();
        let record_kv = kv.cloned();
        let record_telemetry = telemetry.clone();
        let record_session_key = session_key.to_owned();
        let record_message = message.clone();
        let record_tokens = full_prompt_tokens.to_vec();
        let record = iteration_scheduler
            .execute_runtime("binary-full-prefill-record", move |runtime| {
                Ok(maybe_record_binary_full_prefill(
                    &record_config,
                    runtime,
                    record_kv.as_ref(),
                    &record_telemetry,
                    &record_session_key,
                    &record_message,
                    &record_tokens,
                    // The prompt's state is recorded on the first decode
                    // step; copying its KV rows now would stall decode.
                    crate::kv_integration::ExactStateKvExport::AtSessionEnd,
                ))
            })
            .map_err(|error| anyhow::anyhow!(format!("{error:#}")))?;
        add_binary_record_stats(reply_stats, config, &record);
    }
    Ok(output)
}
