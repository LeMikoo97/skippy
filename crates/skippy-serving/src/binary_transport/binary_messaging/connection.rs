mod compute;
mod delivery;

use self::delivery::handle_binary_data_frame;
use super::ConnectionWorkerControl;
use super::async_forwarder::AsyncForwarder;
use super::control_messages::{
    handle_generation_control, handle_prefix_cache_control, handle_session_control, handle_stop,
    handle_verify_retirement,
};
use super::message_receive::{next_connection_session_id, spawn_message_reader};
use super::reply::reply_window_for_message;
use super::reply::send_stage_reply;
use super::session_tracker::{
    ConnectionSessionOwnership, ConnectionSessionTracker, combine_connection_and_cleanup_results,
    release_tracked_connection_sessions,
};
use super::stale_discard::StaleDiscardRegistry;
use super::summary::BinaryRequestSummary;
use super::telemetry::emit_binary_message_received;
use crate::binary_transport::WireCondition;
use crate::binary_transport::direct_return;
use crate::binary_transport::direct_return::PredictionReturnSinks;
use crate::binary_transport::stage_execution::binary_message_session_id;
use crate::binary_transport::stage_execution::elapsed_ms;
use crate::binary_transport::stage_execution::last_stage_decode_batch_enabled;
use crate::binary_transport::work_admission::FrameAdmission;
use crate::binary_transport::write_stage_message_conditioned;
use crate::frontend::iteration_scheduler::IterationScheduler;
use crate::kv_integration::KvStageIntegration;
use crate::stage_session::StageSessions;
use crate::telemetry::Telemetry;
use crate::telemetry::now_unix_nanos;
use anyhow::{Context, Result, bail};
use skippy_protocol::binary::StageReply;
use skippy_protocol::binary::StageReplyStats;
use skippy_protocol::binary::StageWireMessage;
use skippy_protocol::binary::WireMessageKind;
use skippy_protocol::binary::WireReplyKind;
use skippy_protocol::{StageConfig, StageTopology};
use std::collections::BTreeMap;
use std::net::TcpStream;
use std::sync::Arc;
use std::time::Instant;

#[allow(clippy::too_many_arguments)]
pub(super) fn handle_binary_connection(
    config: &StageConfig,
    sessions: Option<&dyn StageSessions>,
    topology: Option<&StageTopology>,
    iteration_scheduler: &IterationScheduler,
    kv: Option<&Arc<KvStageIntegration>>,
    telemetry: &Telemetry,
    upstream: &mut TcpStream,
    downstream: Option<TcpStream>,
    input_activation_width: i32,
    output_activation_width: i32,
    max_inflight: usize,
    reply_credit_limit: Option<usize>,
    async_prefill_forward: bool,
    downstream_wire_condition: WireCondition,
    downstream_connect_timeout_secs: u64,
    native_mtp_enabled: bool,
    last_stage_decode_batch: Option<bool>,
    prediction_return_sinks: &PredictionReturnSinks,
    session_ownership: Arc<ConnectionSessionOwnership>,
    worker_control: Arc<ConnectionWorkerControl>,
    first_message: StageWireMessage,
) -> Result<()> {
    let mut session_tracker =
        ConnectionSessionTracker::new(next_connection_session_id(), session_ownership);
    let result = handle_binary_connection_messages(
        config,
        sessions,
        topology,
        iteration_scheduler,
        kv,
        telemetry,
        upstream,
        downstream,
        input_activation_width,
        output_activation_width,
        max_inflight,
        reply_credit_limit,
        async_prefill_forward,
        downstream_wire_condition,
        downstream_connect_timeout_secs,
        native_mtp_enabled,
        last_stage_decode_batch,
        prediction_return_sinks,
        worker_control,
        first_message,
        &mut session_tracker,
    );
    let cleanup_result = release_tracked_connection_sessions(
        config,
        iteration_scheduler,
        kv,
        telemetry,
        &mut session_tracker,
    );
    combine_connection_and_cleanup_results(result, cleanup_result)
}

/// Process one stage connection's control and execution messages with session cleanup.
#[allow(clippy::too_many_arguments)]
fn handle_binary_connection_messages(
    config: &StageConfig,
    sessions: Option<&dyn StageSessions>,
    topology: Option<&StageTopology>,
    iteration_scheduler: &IterationScheduler,
    kv: Option<&Arc<KvStageIntegration>>,
    telemetry: &Telemetry,
    upstream: &mut TcpStream,
    mut downstream: Option<TcpStream>,
    input_activation_width: i32,
    output_activation_width: i32,
    max_inflight: usize,
    reply_credit_limit: Option<usize>,
    async_prefill_forward: bool,
    downstream_wire_condition: WireCondition,
    downstream_connect_timeout_secs: u64,
    native_mtp_enabled: bool,
    last_stage_decode_batch: Option<bool>,
    prediction_return_sinks: &PredictionReturnSinks,
    worker_control: Arc<ConnectionWorkerControl>,
    first_message: StageWireMessage,
    session_tracker: &mut ConnectionSessionTracker,
) -> Result<()> {
    let last_stage_batching = last_stage_decode_batch_enabled(last_stage_decode_batch);
    let connection_session_id = session_tracker.connection_id;
    let max_deferred_prefill_replies =
        reply_credit_limit.unwrap_or_else(|| max_inflight.saturating_sub(1));
    let mut pending_prefill_replies = 0usize;
    let mut pending_reply_stats = StageReplyStats::default();
    let mut request_summary = BinaryRequestSummary::default();
    let mut prediction_return_streams: BTreeMap<(u64, u64), TcpStream> = BTreeMap::new();
    let mut next_message = Some(first_message);
    let discard_registry = Arc::new(StaleDiscardRegistry::default());
    let inbound_reader = spawn_message_reader(
        upstream,
        input_activation_width,
        config.activation_codec,
        config.activation_codec_policy,
        max_inflight.max(1),
        discard_registry.clone(),
        worker_control.clone(),
    )?;
    let mut async_forwarder = if async_prefill_forward || max_inflight > 1 {
        downstream
            .as_ref()
            .map(|downstream| {
                AsyncForwarder::new(
                    downstream,
                    config.downstream.clone(),
                    telemetry.clone(),
                    max_inflight.max(1),
                )
            })
            .transpose()
            .context("create async activation forwarder")?
    } else {
        None
    };

    let context = BinaryMessageContext {
        config,
        topology,
        iteration_scheduler,
        kv,
        telemetry,
        output_activation_width,
        max_inflight,
        max_deferred_prefill_replies,
        async_prefill_forward,
        downstream_wire_condition,
        downstream_connect_timeout_secs,
        native_mtp_enabled,
        last_stage_batching,
        prediction_return_sinks,
    };
    let mut io = BinaryMessageIo {
        upstream,
        downstream: &mut downstream,
        async_forwarder: &mut async_forwarder,
        pending_prefill_replies: &mut pending_prefill_replies,
        pending_reply_stats: &mut pending_reply_stats,
        request_summary: &mut request_summary,
        prediction_return_streams: &mut prediction_return_streams,
        session_tracker,
    };
    loop {
        let recv_start_unix_nanos = now_unix_nanos() as u64;
        let recv_started = Instant::now();
        let Some(message) = inbound_reader.next(
            next_message.take(),
            *io.pending_prefill_replies,
            io.request_summary.message_count,
        )?
        else {
            return Ok(());
        };
        let recv_end_unix_nanos = now_unix_nanos() as u64;
        let recv_read_ms = elapsed_ms(recv_started);
        let message_start_unix_nanos = now_unix_nanos() as u64;
        let message_started = Instant::now();
        let _remote_trace = RemoteWireTraceGuard::enter(telemetry, message.trace_context);
        let admission = FrameAdmission::resolve(sessions, &message)?;
        let session_id = binary_message_session_id(connection_session_id, &message);
        let session_key = session_id.to_string();
        io.session_tracker.touch_interruptible(&session_key, || {
            worker_control.is_shutting_down() || inbound_reader.is_finished()
        })?;
        emit_binary_message_received(
            telemetry,
            config,
            session_id,
            &message,
            recv_start_unix_nanos,
            recv_end_unix_nanos,
            recv_read_ms,
        );

        let Some(message) = dispatch_binary_control(
            &context,
            &mut io,
            &discard_registry,
            message,
            &admission,
            &session_key,
            session_id,
        )?
        else {
            continue;
        };
        handle_binary_data_frame(
            &context,
            &mut io,
            message,
            FrameContext {
                admission: &admission,
                session_id,
                session_key: &session_key,
                measure: FrameMeasure {
                    recv_read_ms,
                    message_start_unix_nanos,
                    message_started,
                },
                early_ack_allowed: sessions.is_none(),
            },
        )?;
    }
}

struct BinaryMessageContext<'a> {
    config: &'a StageConfig,
    topology: Option<&'a StageTopology>,
    iteration_scheduler: &'a IterationScheduler,
    kv: Option<&'a Arc<KvStageIntegration>>,
    telemetry: &'a Telemetry,
    output_activation_width: i32,
    max_inflight: usize,
    max_deferred_prefill_replies: usize,
    async_prefill_forward: bool,
    downstream_wire_condition: WireCondition,
    downstream_connect_timeout_secs: u64,
    native_mtp_enabled: bool,
    last_stage_batching: bool,
    prediction_return_sinks: &'a PredictionReturnSinks,
}

struct BinaryMessageIo<'a> {
    upstream: &'a mut TcpStream,
    downstream: &'a mut Option<TcpStream>,
    async_forwarder: &'a mut Option<AsyncForwarder>,
    pending_prefill_replies: &'a mut usize,
    pending_reply_stats: &'a mut StageReplyStats,
    request_summary: &'a mut BinaryRequestSummary,
    prediction_return_streams: &'a mut BTreeMap<(u64, u64), TcpStream>,
    session_tracker: &'a mut ConnectionSessionTracker,
}

struct FrameMeasure {
    recv_read_ms: f64,
    message_start_unix_nanos: u64,
    message_started: Instant,
}

struct FrameContext<'a> {
    admission: &'a FrameAdmission,
    session_id: u64,
    session_key: &'a str,
    measure: FrameMeasure,
    early_ack_allowed: bool,
}

impl BinaryMessageIo<'_> {
    fn discard_buffered_verify(
        &mut self,
        discard_registry: &StaleDiscardRegistry,
        message: &StageWireMessage,
    ) -> Result<bool> {
        if message.kind == WireMessageKind::VerifyWindow
            && self.downstream.is_none()
            && discard_registry.is_discarded(
                message.request_id,
                message.session_id,
                message.state.seq_id,
            )
        {
            // A discard raced ahead of this buffered stale window: answer with
            // an empty prediction set instead of executing it. The driver's
            // stale drain only uses the window id for FIFO bookkeeping.
            let reply = StageReply {
                kind: WireReplyKind::PredictedTokens,
                predicted: message.state.current_token,
                predicted_tokens: Vec::new(),
                log_probabilities: Vec::new(),
                native_mtp_draft: None,
                window: reply_window_for_message(message),
                stats: StageReplyStats::default(),
            };
            if let Some(return_stream) = self
                .prediction_return_streams
                .get_mut(&(message.request_id, message.session_id))
            {
                direct_return::send_direct_prediction_return(return_stream, reply)
                    .context("send discarded verify window reply")?;
            } else {
                send_stage_reply(self.upstream, reply)
                    .context("send discarded verify window reply")?;
            }
            self.request_summary.message_count += 1;
            return Ok(true);
        }
        Ok(false)
    }
}

fn dispatch_binary_control(
    context: &BinaryMessageContext<'_>,
    io: &mut BinaryMessageIo<'_>,
    discard_registry: &StaleDiscardRegistry,
    mut message: StageWireMessage,
    admission: &FrameAdmission,
    session_key: &str,
    session_id: u64,
) -> Result<Option<StageWireMessage>> {
    if message.kind == WireMessageKind::Stop {
        handle_stop(
            context.config,
            context.iteration_scheduler,
            context.kv,
            context.telemetry,
            io.upstream,
            io.downstream.as_mut(),
            context.downstream_wire_condition,
            &message,
            session_key,
            session_id,
            *io.pending_prefill_replies,
            io.pending_reply_stats,
            io.request_summary,
            io.async_forwarder.as_mut(),
            io.session_tracker,
            io.prediction_return_streams,
            context.prediction_return_sinks,
        )?;
        return Ok(None);
    }

    if message.kind.is_stale_window_discard() {
        // The reader thread already recorded the range; middle stages
        // forward it so downstream stages can skip their buffered stale
        // windows too. No reply is expected.
        if let Some(downstream) = io.downstream.as_mut() {
            if let Some(forwarder) = io.async_forwarder.as_mut() {
                forwarder
                    .send(message, context.downstream_wire_condition, BTreeMap::new())
                    .context("forward stale window discard downstream")?;
            } else {
                write_stage_message_conditioned(
                    downstream,
                    &message,
                    context.downstream_wire_condition,
                )
                .context("forward stale window discard downstream")?;
            }
        }
        return Ok(None);
    }

    if message.kind.is_verify_retirement() {
        handle_verify_retirement(
            context.iteration_scheduler,
            io.downstream.as_mut(),
            context.downstream_wire_condition,
            &message,
            session_key,
            io.async_forwarder.as_mut(),
        )?;
        return Ok(None);
    }

    if message.kind.is_session_control() {
        handle_session_control(
            context.iteration_scheduler,
            io.upstream,
            io.downstream.as_mut(),
            context.downstream_wire_condition,
            &message,
            session_key,
            io.pending_prefill_replies,
            io.pending_reply_stats,
            io.async_forwarder.as_mut(),
        )?;
        return Ok(None);
    }

    if message.kind.is_generation_control() {
        handle_generation_control(
            context.config,
            context.topology,
            context.iteration_scheduler,
            io.upstream,
            io.downstream.as_mut(),
            context.downstream_wire_condition,
            context.downstream_connect_timeout_secs,
            &message,
            session_key,
            io.pending_prefill_replies,
            io.pending_reply_stats,
            io.async_forwarder.as_mut(),
            context.prediction_return_sinks,
            io.prediction_return_streams,
        )?;
        return Ok(None);
    }

    if message.kind.is_prefix_cache_control() {
        handle_prefix_cache_control(
            context.config,
            admission,
            context.topology,
            context.iteration_scheduler,
            context.kv,
            context.telemetry,
            io.upstream,
            io.downstream.as_mut(),
            context.downstream_wire_condition,
            context.downstream_connect_timeout_secs,
            context.output_activation_width,
            context.native_mtp_enabled,
            message,
            session_key,
            session_id,
            io.pending_prefill_replies,
            io.pending_reply_stats,
            io.async_forwarder.as_mut(),
            context.prediction_return_sinks,
            io.prediction_return_streams,
        )?;
        return Ok(None);
    }

    if message.kind == WireMessageKind::PrefillReadout {
        if let Some(forwarder) = io.async_forwarder.as_mut() {
            forwarder.flush()?;
        }
        super::reply::drain_deferred_prefill_replies(
            io.downstream.as_mut(),
            io.pending_prefill_replies,
            io.pending_reply_stats,
        )?;
        let reply = super::readout::ReadoutStage {
            config: context.config,
            admission,
            topology: context.topology,
            scheduler: context.iteration_scheduler,
            downstream: io.downstream.as_mut(),
            wire_condition: context.downstream_wire_condition,
            activation_width: context.output_activation_width,
            kv: context.kv,
            telemetry: context.telemetry,
        }
        .execute(
            &mut message,
            session_key,
            std::mem::take(io.pending_reply_stats),
        )?;
        send_stage_reply(io.upstream, reply)?;
        return Ok(None);
    }

    if message.kind == WireMessageKind::StateImport {
        bail!("binary state import is no longer supported by the skippy runtime ABI");
    }

    if message.kind == WireMessageKind::StateExport {
        bail!("binary state export is no longer supported by the skippy runtime ABI");
    }

    if !message.state.matches_kind(message.kind) {
        bail!("binary stage state does not match message kind");
    }

    if io.discard_buffered_verify(discard_registry, &message)? {
        return Ok(None);
    }
    Ok(Some(message))
}

struct RemoteWireTraceGuard {
    #[cfg(feature = "trace")]
    _entered: crate::telemetry::trace_context::Entered,
    #[cfg(feature = "trace")]
    _span: crate::telemetry::active_span::ActiveSpan,
}

impl RemoteWireTraceGuard {
    #[cfg(feature = "trace")]
    fn enter(
        telemetry: &Telemetry,
        wire: Option<skippy_protocol::binary::StageTraceContext>,
    ) -> Option<Self> {
        if !telemetry.is_enabled() {
            return None;
        }
        let wire_ctx = wire?;
        let span = crate::telemetry::active_span::ActiveSpan::start_request(
            Some(telemetry),
            Some(wire_ctx.into()),
            "stage.binary_stage_message",
            crate::telemetry::active_span::SpanLevel::Summary,
        );
        let entered = span.enter();
        Some(Self {
            _entered: entered,
            _span: span,
        })
    }

    #[cfg(not(feature = "trace"))]
    fn enter(
        _telemetry: &Telemetry,
        _wire: Option<skippy_protocol::binary::StageTraceContext>,
    ) -> Option<Self> {
        None
    }
}

#[cfg(all(test, feature = "trace"))]
mod tests {
    use super::*;
    use crate::telemetry::{
        TelemetryLevel,
        active_span::{ActiveSpan, SpanLevel},
        capture_stage_config,
        sink::SpanKind,
        trace_context::SpanContext,
    };

    fn sample_wire_context() -> skippy_protocol::binary::StageTraceContext {
        let remote = SpanContext::from_traceparent(
            "00-4bf92f3577b34da6a3ce929d0e0e4736-00f067aa0ba902b7-01",
            None,
        )
        .expect("valid traceparent");
        skippy_protocol::binary::StageTraceContext::from(&remote)
    }

    #[test]
    fn remote_wire_trace_guard_parents_server_and_child_spans_when_enabled() {
        let (telemetry, rx) = Telemetry::captured(capture_stage_config(), TelemetryLevel::Summary);
        let wire = sample_wire_context();

        {
            let _guard = RemoteWireTraceGuard::enter(&telemetry, Some(wire)).expect("active guard");
            ActiveSpan::start(Some(&telemetry), "stage.binary_child", SpanLevel::Summary).end();
        }

        let first = rx.try_recv().expect("child");
        let second = rx.try_recv().expect("server span");
        let (child, server) = if first.event == "stage.binary_child" {
            (first, second)
        } else {
            (second, first)
        };
        assert_eq!(server.event, "stage.binary_stage_message");
        assert_eq!(server.kind, SpanKind::Server);
        let (server_ctx, server_parent) = server.span.expect("server span");
        assert_eq!(server_ctx.trace_id, wire.trace_id());
        assert_eq!(server_parent, Some(wire.parent_span_id()));
        let (child_ctx, child_parent) = child.span.expect("child span");
        assert_eq!(child_ctx.trace_id, wire.trace_id());
        assert_eq!(child_parent, Some(server_ctx.span_id));
    }

    #[test]
    fn remote_wire_trace_guard_stays_silent_when_telemetry_is_off() {
        let (telemetry, rx) = Telemetry::captured(capture_stage_config(), TelemetryLevel::Off);
        let wire = sample_wire_context();
        assert!(RemoteWireTraceGuard::enter(&telemetry, Some(wire)).is_none());
        assert!(rx.try_recv().is_err());
    }
}
