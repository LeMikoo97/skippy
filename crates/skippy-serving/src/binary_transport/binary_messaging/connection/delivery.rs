use super::super::reply::reply_window_for_message;
use super::super::reply::send_stage_reply;
use super::super::session_lifecycle::SessionAutoAlignObservation;
use super::super::summary::BinaryMessageObservation;
use super::super::telemetry::UpstreamReplyWriteSpan;
use super::super::telemetry::{
    BinaryMessageTiming, emit_binary_message_timing, emit_upstream_reply_write_span,
    record_prefill_edge_transport, record_verify_window_timing,
};
use super::compute::{BinaryFrameComputeStats, ExecutedBinaryFrame, execute_binary_data_frame};
use super::{BinaryMessageContext, BinaryMessageIo, FrameContext, FrameMeasure};
use crate::binary_transport::direct_return;
use crate::binary_transport::forwarded_stage_message_view_timed;
use crate::binary_transport::native_mtp_reply::split_native_mtp_reply;
use crate::binary_transport::stage_execution::binary_message_attrs;
use crate::binary_transport::stage_execution::elapsed_ms;
use crate::binary_transport::stage_execution::nanos_delta_ms;
use crate::frontend::iteration_scheduler::IterationScheduler;
use crate::telemetry::now_unix_nanos;
use anyhow::{Context, Result, bail};
use serde_json::json;
use skippy_protocol::binary::StageReplyStats;
use skippy_protocol::binary::StageWireMessage;
use skippy_protocol::binary::WireMessageKind;
use skippy_protocol::binary::WireReplyKind;
use skippy_protocol::binary::recv_reply;
use skippy_protocol::binary::send_reply_ack;
use skippy_protocol::binary::send_reply_ack_with_stats;
use skippy_protocol::binary::{StageNativeMtpDraft, StageReply};
use skippy_runtime::ActivationFrame;
use std::net::TcpStream;
use std::time::Instant;

#[derive(Default)]
struct BinaryFrameReplyMetrics {
    forward_write_ms: f64,
    forward_activation_encode_ms: f64,
    forward_activation_bytes: usize,
    downstream_wait_ms: f64,
    upstream_reply_ms: f64,
    forward_write_start_unix_nanos: Option<u64>,
    forward_write_end_unix_nanos: Option<u64>,
    downstream_wait_start_unix_nanos: Option<u64>,
    downstream_wait_end_unix_nanos: Option<u64>,
    upstream_reply_start_unix_nanos: Option<u64>,
    upstream_reply_end_unix_nanos: Option<u64>,
    forward_mode: &'static str,
    pending_prefill_replies_before: usize,
    credit_wait_count: usize,
    deferred_prefill_replies_drained: usize,
}

struct BinaryFramePrediction {
    predicted_token: i32,
    predicted_tokens: Vec<i32>,
    native_mtp_draft: Option<StageNativeMtpDraft>,
    dflash_draft_follows: bool,
    compute_ms: f64,
}

pub(super) fn handle_binary_data_frame(
    context: &BinaryMessageContext<'_>,
    io: &mut BinaryMessageIo<'_>,
    message: StageWireMessage,
    frame: FrameContext<'_>,
) -> Result<()> {
    let mut timing = BinaryFrameReplyMetrics {
        forward_mode: "none",
        ..Default::default()
    };
    // An admitted frame can still exceed its limit after prefix lookup.
    // In this case use the ordinary post-execution acknowledgment.
    if frame.early_ack_allowed
        && message.kind.is_prefill()
        && !message.kind.requires_predicted_reply()
    {
        timing.upstream_reply_start_unix_nanos = Some(now_unix_nanos() as u64);
        let reply_started = Instant::now();
        send_reply_ack(&mut *io.upstream).context("early prefill ack")?;
        timing.upstream_reply_end_unix_nanos = Some(now_unix_nanos() as u64);
        timing.upstream_reply_ms = elapsed_ms(reply_started);
    }

    let ExecutedBinaryFrame {
        mut message,
        predicted_token,
        predicted_tokens,
        output,
        native_mtp_draft,
        mut reply_stats,
        compute,
    } = execute_binary_data_frame(context, io.downstream.is_some(), message, &frame)?;
    timing.pending_prefill_replies_before = *io.pending_prefill_replies;
    if io.downstream.is_some() {
        forward_binary_data(context, io, &frame, &mut message, &output, &mut timing)?;
        settle_binary_downstream_replies(
            context,
            io,
            &frame,
            &message,
            &mut reply_stats,
            &mut timing,
        )?;
    } else {
        let prediction = BinaryFramePrediction {
            predicted_token,
            predicted_tokens,
            native_mtp_draft,
            dflash_draft_follows: compute.dflash_draft_follows,
            compute_ms: compute.compute_ms,
        };
        send_binary_terminal_reply(
            context,
            io,
            &frame,
            &message,
            prediction,
            &mut reply_stats,
            &mut timing,
        )?;
    }
    observe_binary_frame(
        context,
        io,
        &frame,
        &message,
        BinaryFrameObservation {
            output_bytes: output.payload.len(),
            reply_stats,
            compute: &compute,
            timing: &timing,
        },
    );
    Ok(())
}

fn forward_binary_data(
    context: &BinaryMessageContext<'_>,
    io: &mut BinaryMessageIo<'_>,
    frame: &FrameContext<'_>,
    message: &mut StageWireMessage,
    output: &ActivationFrame,
    timing: &mut BinaryFrameReplyMetrics,
) -> Result<()> {
    let BinaryMessageContext {
        config,
        telemetry,
        max_inflight,
        max_deferred_prefill_replies,
        async_prefill_forward,
        downstream_wire_condition,
        output_activation_width,
        ..
    } = *context;
    let session_id = frame.session_id;
    let prefill_ack = message.kind.is_prefill() && !message.kind.requires_predicted_reply();
    let downstream = io.downstream.as_mut().expect("forward requires downstream");
    if output.payload.is_empty() {
        bail!("stage has downstream but produced an empty activation payload");
    }
    // Encoding is fail-closed. An error returns from this connection;
    // `handle_binary_connection` then unconditionally drains the
    // tracker and drops this already-advanced native session.
    let forwarded =
        forwarded_stage_message_view_timed(config, message, output, output_activation_width)?;
    timing.forward_activation_encode_ms += forwarded.activation_encode_ms;
    timing.forward_activation_bytes = forwarded.activation.len();
    // Identity attrs are built unconditionally: the async writer's
    // failure event (`stage.binary_downstream_forward_error`) fires at
    // normal telemetry level and must carry request/session identity
    // even when the debug spans are suppressed. The heavier byte/timing
    // annotations stay debug-only.
    let mut downstream_write_attrs = binary_message_attrs(config, session_id, message);
    if telemetry.is_debug_enabled() {
        downstream_write_attrs.insert(
            "llama_stage.forward_activation_bytes".to_string(),
            json!(timing.forward_activation_bytes),
        );
        downstream_write_attrs.insert(
            "llama_stage.activation_encode_ms".to_string(),
            json!(forwarded.activation_encode_ms),
        );
        downstream_write_attrs.insert(
            "llama_stage.output_activation_bytes".to_string(),
            json!(output.payload.len()),
        );
    }
    let forward_start_unix_nanos = now_unix_nanos() as u64;
    timing.forward_write_start_unix_nanos = Some(forward_start_unix_nanos);
    let forward_started = Instant::now();
    let async_verify_forward = message.kind == WireMessageKind::VerifyWindow && max_inflight > 1;
    if (async_prefill_forward && prefill_ack && max_deferred_prefill_replies > 0)
        || async_verify_forward
    {
        timing.forward_mode = "async_enqueue";
        if telemetry.is_debug_enabled() {
            downstream_write_attrs.insert(
                "llama_stage.forward_mode".to_string(),
                json!("async_writer"),
            );
        }
        let forwarder = io
            .async_forwarder
            .as_mut()
            .context("missing async activation forwarder")?;
        let owned = forwarded.into_encoded().into_owned_taking(message);
        forwarder
            .send(owned, downstream_wire_condition, downstream_write_attrs)
            .context("queue async activation frame downstream")?;
    } else {
        timing.forward_mode = "sync_write";
        if telemetry.is_debug_enabled() {
            downstream_write_attrs
                .insert("llama_stage.forward_mode".to_string(), json!("sync_write"));
        }
        if let Some(forwarder) = io.async_forwarder.as_mut() {
            forwarder.flush().context("flush async activation frames")?;
        }
        let downstream_write_start_unix_nanos = now_unix_nanos() as u64;
        let downstream_write_started = Instant::now();
        // Failure event + error propagation live in the shared
        // boundary (write_forwarded_stage_view_or_emit_forward_error); the
        // success-path write span below is unchanged.
        super::super::write_forwarded_stage_view_or_emit_forward_error(
            downstream,
            &forwarded.as_write_view(),
            downstream_wire_condition,
            binary_message_attrs(config, session_id, message),
            config.downstream.as_ref(),
            telemetry,
            downstream_write_start_unix_nanos,
        )?;
        let downstream_write_end_unix_nanos = now_unix_nanos() as u64;
        if telemetry.is_debug_enabled() {
            downstream_write_attrs.insert(
                "llama_stage.forward_write_ms".to_string(),
                json!(elapsed_ms(downstream_write_started)),
            );
            telemetry.emit_debug_span(
                "stage.binary_downstream_write",
                downstream_write_attrs,
                downstream_write_start_unix_nanos,
                downstream_write_end_unix_nanos,
            );
        }
    }
    timing.forward_write_end_unix_nanos = Some(now_unix_nanos() as u64);
    timing.forward_write_ms += elapsed_ms(forward_started);
    Ok(())
}

fn settle_binary_downstream_replies(
    context: &BinaryMessageContext<'_>,
    io: &mut BinaryMessageIo<'_>,
    frame: &FrameContext<'_>,
    message: &StageWireMessage,
    reply_stats: &mut StageReplyStats,
    timing: &mut BinaryFrameReplyMetrics,
) -> Result<()> {
    let downstream = io.downstream.as_mut().expect("relay requires downstream");
    let early_prefill_ack = frame.early_ack_allowed
        && message.kind.is_prefill()
        && !message.kind.requires_predicted_reply();
    let max_deferred_prefill_replies = context.max_deferred_prefill_replies;
    let ack_context = if message.kind.requires_predicted_reply() {
        while *io.pending_prefill_replies > 0 {
            let reply = read_downstream_ack(
                downstream,
                timing,
                false,
                "drain deferred downstream prefill reply",
                "expected deferred downstream ACK",
            )?;
            io.pending_reply_stats.merge(reply.stats);
            *io.pending_prefill_replies -= 1;
            timing.deferred_prefill_replies_drained += 1;
        }
        return Ok(());
    } else if max_deferred_prefill_replies == 0 {
        let reply = read_downstream_ack(
            downstream,
            timing,
            true,
            "downstream ACK",
            "expected downstream ACK",
        )?;
        reply_stats.merge(reply.stats);
        "relay ACK"
    } else {
        while *io.pending_prefill_replies >= max_deferred_prefill_replies {
            timing.credit_wait_count += 1;
            let reply = read_downstream_ack(
                downstream,
                timing,
                true,
                "bounded-credit downstream ACK",
                "expected downstream ACK while enforcing credit",
            )?;
            io.pending_reply_stats.merge(reply.stats);
            *io.pending_prefill_replies -= 1;
            timing.deferred_prefill_replies_drained += 1;
        }
        *io.pending_prefill_replies += 1;
        "deferred relay ACK"
    };
    if early_prefill_ack {
        io.pending_reply_stats.merge(*reply_stats);
    } else {
        write_binary_ack(
            context,
            io,
            frame,
            message,
            *reply_stats,
            timing,
            ack_context,
        )?;
    }
    Ok(())
}

fn read_downstream_ack(
    downstream: &mut TcpStream,
    timing: &mut BinaryFrameReplyMetrics,
    track_end: bool,
    read_context: &'static str,
    unexpected_kind: &'static str,
) -> Result<StageReply> {
    let wait_start_unix_nanos = now_unix_nanos() as u64;
    timing
        .downstream_wait_start_unix_nanos
        .get_or_insert(wait_start_unix_nanos);
    let wait_started = Instant::now();
    let reply = recv_reply(downstream).context(read_context)?;
    if track_end {
        timing.downstream_wait_end_unix_nanos = Some(now_unix_nanos() as u64);
    }
    timing.downstream_wait_ms += elapsed_ms(wait_started);
    if reply.kind != WireReplyKind::Ack {
        bail!(unexpected_kind);
    }
    Ok(reply)
}

fn write_binary_ack(
    context: &BinaryMessageContext<'_>,
    io: &mut BinaryMessageIo<'_>,
    frame: &FrameContext<'_>,
    message: &StageWireMessage,
    reply_stats: StageReplyStats,
    timing: &mut BinaryFrameReplyMetrics,
    write_context: &'static str,
) -> Result<()> {
    let reply_start_unix_nanos = now_unix_nanos() as u64;
    timing
        .upstream_reply_start_unix_nanos
        .get_or_insert(reply_start_unix_nanos);
    let reply_started = Instant::now();
    send_reply_ack_with_stats(&mut *io.upstream, reply_stats).context(write_context)?;
    let reply_end_unix_nanos = now_unix_nanos() as u64;
    timing.upstream_reply_end_unix_nanos = Some(reply_end_unix_nanos);
    let reply_write_ms = elapsed_ms(reply_started);
    timing.upstream_reply_ms += reply_write_ms;
    emit_upstream_reply_write_span(
        context.telemetry,
        context.config,
        frame.session_id,
        message,
        UpstreamReplyWriteSpan {
            reply_kind: WireReplyKind::Ack,
            predicted_token_count: 0,
            start_unix_nanos: reply_start_unix_nanos,
            end_unix_nanos: reply_end_unix_nanos,
            write_ms: reply_write_ms,
        },
    );
    Ok(())
}

fn send_binary_terminal_reply(
    context: &BinaryMessageContext<'_>,
    io: &mut BinaryMessageIo<'_>,
    frame: &FrameContext<'_>,
    message: &StageWireMessage,
    prediction: BinaryFramePrediction,
    reply_stats: &mut StageReplyStats,
    timing: &mut BinaryFrameReplyMetrics,
) -> Result<()> {
    if message.kind.requires_predicted_reply() {
        return send_binary_prediction(
            context,
            io,
            frame,
            message,
            prediction,
            reply_stats,
            timing,
        );
    }
    record_prefill_edge_transport(
        reply_stats,
        context.config,
        message,
        timing.forward_write_ms,
        timing.downstream_wait_ms,
        timing.forward_activation_bytes,
    );
    if frame.early_ack_allowed && message.kind.is_prefill() {
        io.pending_reply_stats.merge(*reply_stats);
    } else {
        write_binary_ack(
            context,
            io,
            frame,
            message,
            *reply_stats,
            timing,
            "send ACK",
        )?;
    }
    Ok(())
}

fn send_binary_prediction(
    context: &BinaryMessageContext<'_>,
    io: &mut BinaryMessageIo<'_>,
    frame: &FrameContext<'_>,
    message: &StageWireMessage,
    prediction: BinaryFramePrediction,
    reply_stats: &mut StageReplyStats,
    timing: &mut BinaryFrameReplyMetrics,
) -> Result<()> {
    let BinaryMessageContext {
        config,
        iteration_scheduler,
        telemetry,
        ..
    } = *context;
    let FrameContext {
        session_key,
        session_id,
        ..
    } = *frame;
    let BinaryFramePrediction {
        predicted_token,
        mut predicted_tokens,
        native_mtp_draft,
        dflash_draft_follows,
        compute_ms,
    } = prediction;
    record_prefill_edge_transport(
        reply_stats,
        config,
        message,
        timing.forward_write_ms,
        timing.downstream_wait_ms,
        timing.forward_activation_bytes,
    );
    reply_stats.merge(*io.pending_reply_stats);
    *io.pending_reply_stats = StageReplyStats::default();
    record_verify_window_timing(
        reply_stats,
        message,
        compute_ms,
        timing.forward_write_ms,
        timing.downstream_wait_ms,
    );
    let reply_kind = if message.kind == WireMessageKind::VerifyWindow {
        WireReplyKind::PredictedTokens
    } else {
        WireReplyKind::PredictedToken
    };
    let native_mtp_draft = match native_mtp_draft {
        Some(draft) => Some(draft),
        None => split_native_mtp_reply(message, &mut predicted_tokens)?,
    };
    let predicted_token_count = if message.kind == WireMessageKind::VerifyWindow {
        predicted_tokens.len()
    } else {
        predicted_tokens.len().max(1)
    };
    let reply_start_unix_nanos = now_unix_nanos() as u64;
    timing
        .upstream_reply_start_unix_nanos
        .get_or_insert(reply_start_unix_nanos);
    let reply_started = Instant::now();
    let mut reply_window = reply_window_for_message(message);
    reply_window.draft_follows = dflash_draft_follows;
    let reply = StageReply {
        kind: reply_kind,
        predicted: predicted_token,
        predicted_tokens,
        native_mtp_draft,
        log_probabilities: Vec::new(),
        window: reply_window,
        stats: *reply_stats,
    };
    if let Some(return_stream) = io
        .prediction_return_streams
        .get_mut(&(message.request_id, message.session_id))
    {
        direct_return::send_direct_prediction_return(return_stream, reply)
            .context("send direct predicted reply")?;
    } else {
        send_stage_reply(io.upstream, reply).context("send fallback upstream predicted reply")?;
    }
    timing.upstream_reply_end_unix_nanos = Some(now_unix_nanos() as u64);
    let reply_write_ms = elapsed_ms(reply_started);
    timing.upstream_reply_ms += reply_write_ms;
    emit_upstream_reply_write_span(
        telemetry,
        config,
        session_id,
        message,
        UpstreamReplyWriteSpan {
            reply_kind,
            predicted_token_count,
            start_unix_nanos: reply_start_unix_nanos,
            end_unix_nanos: timing
                .upstream_reply_end_unix_nanos
                .unwrap_or(reply_start_unix_nanos),
            write_ms: reply_write_ms,
        },
    );
    if dflash_draft_follows {
        // Stage 0 commits the verdict while this stage drafts. The
        // reply timing above covers the verdict only; the draft's
        // compute is reported in its own counters
        // (dflash_draft_us, dflash_ingest_us).
        let draft_reply = deferred_dflash_draft_reply(
            iteration_scheduler,
            session_key,
            message,
            predicted_token,
            reply_window,
        );
        if let Some(return_stream) = io
            .prediction_return_streams
            .get_mut(&(message.request_id, message.session_id))
        {
            direct_return::send_direct_prediction_return(return_stream, draft_reply)
                .context("send direct DFlash draft reply")?;
        } else {
            send_stage_reply(io.upstream, draft_reply)
                .context("send fallback upstream DFlash draft reply")?;
        }
    }
    Ok(())
}

struct BinaryFrameObservation<'a> {
    output_bytes: usize,
    reply_stats: StageReplyStats,
    compute: &'a BinaryFrameComputeStats,
    timing: &'a BinaryFrameReplyMetrics,
}

fn observe_binary_frame(
    context: &BinaryMessageContext<'_>,
    io: &mut BinaryMessageIo<'_>,
    frame: &FrameContext<'_>,
    message: &StageWireMessage,
    observation: BinaryFrameObservation<'_>,
) {
    let BinaryFrameObservation {
        output_bytes,
        reply_stats,
        compute,
        timing,
    } = observation;
    let BinaryMessageContext {
        config,
        telemetry,
        max_deferred_prefill_replies,
        ..
    } = *context;
    let FrameContext {
        session_id,
        measure:
            FrameMeasure {
                recv_read_ms,
                message_start_unix_nanos,
                message_started,
            },
        ..
    } = *frame;
    let BinaryFrameComputeStats {
        compute_ms,
        compute_start_unix_nanos,
        compute_end_unix_nanos,
        input_activation_decode_ms,
        input_activation_bytes,
        runtime_lock_wait_ms,
        runtime_lock_hold_ms,
        runtime_lock_acquires,
        ref runtime_sessions_before,
        ref runtime_sessions_after,
        alignment:
            SessionAutoAlignObservation {
                count: session_auto_align_count,
                elapsed_ms: session_auto_align_ms,
                trimmed_tokens: session_auto_align_trimmed_tokens,
            },
        ..
    } = *compute;
    let message_end_unix_nanos = now_unix_nanos() as u64;
    let message_elapsed_ms = elapsed_ms(message_started);
    let verify_window_pre_compute_ms = if message.kind == WireMessageKind::VerifyWindow {
        nanos_delta_ms(message_start_unix_nanos, compute_start_unix_nanos)
    } else {
        0.0
    };
    let verify_window_post_compute_ms = if message.kind == WireMessageKind::VerifyWindow {
        nanos_delta_ms(compute_end_unix_nanos, message_end_unix_nanos)
    } else {
        0.0
    };
    let verify_window_pre_reply_ms = if message.kind == WireMessageKind::VerifyWindow {
        timing
            .upstream_reply_start_unix_nanos
            .map(|reply_start| nanos_delta_ms(compute_end_unix_nanos, reply_start))
            .unwrap_or(0.0)
    } else {
        0.0
    };
    let verify_window_after_reply_ms = if message.kind == WireMessageKind::VerifyWindow {
        timing
            .upstream_reply_end_unix_nanos
            .map(|reply_end| nanos_delta_ms(reply_end, message_end_unix_nanos))
            .unwrap_or(0.0)
    } else {
        0.0
    };
    io.request_summary.observe(BinaryMessageObservation {
        config,
        message,
        reply_stats,
        compute_ms,
        forward_write_ms: timing.forward_write_ms,
        downstream_wait_ms: timing.downstream_wait_ms,
        upstream_reply_ms: timing.upstream_reply_ms,
        message_elapsed_ms,
        input_activation_bytes,
        output_activation_bytes: output_bytes,
        input_activation_decode_ms,
        forward_activation_encode_ms: timing.forward_activation_encode_ms,
        runtime_lock_hold_ms,
        prefill_credit_limit: max_deferred_prefill_replies,
        pending_prefill_replies_before: timing.pending_prefill_replies_before,
        pending_prefill_replies_after: *io.pending_prefill_replies,
        credit_wait_count: timing.credit_wait_count,
        deferred_prefill_replies_drained: timing.deferred_prefill_replies_drained,
        session_auto_align_count,
        session_auto_align_ms,
        session_auto_align_trimmed_tokens,
        verify_window_pre_compute_ms,
        verify_window_post_compute_ms,
        verify_window_pre_reply_ms,
        verify_window_after_reply_ms,
        upstream_message_wait_ms: recv_read_ms,
    });

    emit_binary_message_timing(
        telemetry,
        config,
        session_id,
        message,
        BinaryMessageTiming {
            message_start_unix_nanos,
            message_end_unix_nanos,
            compute_start_unix_nanos,
            compute_end_unix_nanos,
            forward_write_start_unix_nanos: timing.forward_write_start_unix_nanos,
            forward_write_end_unix_nanos: timing.forward_write_end_unix_nanos,
            downstream_wait_start_unix_nanos: timing.downstream_wait_start_unix_nanos,
            downstream_wait_end_unix_nanos: timing.downstream_wait_end_unix_nanos,
            upstream_reply_start_unix_nanos: timing.upstream_reply_start_unix_nanos,
            upstream_reply_end_unix_nanos: timing.upstream_reply_end_unix_nanos,
            compute_ms,
            recv_read_ms,
            input_activation_decode_ms,
            runtime_lock_wait_ms,
            runtime_lock_hold_ms,
            runtime_lock_acquires,
            runtime_sessions_before: runtime_sessions_before.as_ref(),
            runtime_sessions_after: runtime_sessions_after.as_ref(),
            forward_write_ms: timing.forward_write_ms,
            forward_activation_encode_ms: timing.forward_activation_encode_ms,
            downstream_wait_ms: timing.downstream_wait_ms,
            upstream_reply_ms: timing.upstream_reply_ms,
            forward_mode: timing.forward_mode,
            message_elapsed_ms,
            input_activation_bytes,
            output_activation_bytes: output_bytes,
            max_deferred_prefill_replies,
            pending_prefill_replies_before: timing.pending_prefill_replies_before,
            pending_prefill_replies_after: *io.pending_prefill_replies,
            credit_wait_count: timing.credit_wait_count,
            deferred_prefill_replies_drained: timing.deferred_prefill_replies_drained,
        },
    );
}

/// The second reply to a verify window answered with an early verdict: the
/// next block's DFlash draft, and the draft-time counters that include it.
/// A failed draft still replies, without a draft, since stage 0 waits for it.
fn deferred_dflash_draft_reply(
    iteration_scheduler: &IterationScheduler,
    session_key: &str,
    message: &StageWireMessage,
    predicted: i32,
    window: skippy_protocol::binary::StageReplyWindow,
) -> StageReply {
    let draft_key = session_key.to_string();
    let state = message.state;
    let drafted = iteration_scheduler.execute_runtime("dflash-deferred-draft", move |runtime| {
        let draft = crate::binary_transport::stage_execution::run_deferred_dflash_draft(
            runtime, &draft_key,
        );
        let stats = runtime.dflash_reply_stats(&draft_key, state);
        Ok((draft, stats))
    });
    let (draft, stats) = match drafted {
        Ok((Ok(draft), stats)) => (draft, stats),
        Ok((Err(error), stats)) => {
            tracing::warn!(
                session_key,
                error = format!("{error:#}"),
                "split DFlash draft after an early verdict failed; replying without one"
            );
            (None, stats)
        }
        Err(error) => {
            tracing::warn!(
                session_key,
                error = format!("{error:#}"),
                "split DFlash draft after an early verdict did not run; replying without one"
            );
            (None, StageReplyStats::default())
        }
    };
    StageReply {
        kind: WireReplyKind::PredictedTokens,
        predicted,
        predicted_tokens: Vec::new(),
        native_mtp_draft: draft,
        log_probabilities: Vec::new(),
        window: skippy_protocol::binary::StageReplyWindow {
            window_id: window.window_id,
            draft_follows: false,
        },
        stats,
    }
}
