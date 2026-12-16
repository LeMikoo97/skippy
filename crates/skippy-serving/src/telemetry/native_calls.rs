//! Native ABI call timings as debug spans, separating time spent inside the
//! patched llama.cpp runtime from Skippy's own scheduling and bookkeeping.
//! Each call's span id doubles as its native trace tag, so the native spans
//! and GPU command buffers the call causes land under it.

use std::cell::RefCell;
use std::collections::BTreeMap;
use std::sync::atomic::{AtomicU64, Ordering};

use serde_json::json;
use skippy_runtime::native_timing::{
    NativeCall, NativeCallObserver, set_ane_span_observer, set_native_call_observer,
};
use skippy_runtime::native_tracing::request_native_tracing;

use super::{
    Telemetry,
    active_span::{ActiveSpan, SpanLevel},
    gpu_commands, native_spans,
    trace_context::{Entered, Frame},
};

thread_local! {
    /// Calls begun on this thread and not yet observed, innermost last.
    static OPEN_CALLS: RefCell<Vec<Frame>> = const { RefCell::new(Vec::new()) };
    /// ANE spans entered on this thread and not yet exited, innermost last.
    static OPEN_ANE_SPANS: RefCell<Vec<(u64, ActiveSpan, Entered)>> = const { RefCell::new(Vec::new()) };
}

static NEXT_ANE_SPAN_TOKEN: AtomicU64 = AtomicU64::new(1);

fn enter_ane_span(telemetry: &Telemetry, name: &'static str) -> u64 {
    let token = NEXT_ANE_SPAN_TOKEN.fetch_add(1, Ordering::Relaxed);
    let span = ActiveSpan::start(Some(telemetry), name, SpanLevel::Debug);
    let entered = span.enter();
    OPEN_ANE_SPANS.with(|open| open.borrow_mut().push((token, span, entered)));
    token
}

fn exit_ane_span(token: u64) {
    let entry = OPEN_ANE_SPANS.with(|open| {
        let mut open = open.borrow_mut();
        let index = open
            .iter()
            .rposition(|(open_token, _, _)| *open_token == token)?;
        Some(open.remove(index))
    });
    if let Some((_, span, entered)) = entry {
        drop(entered);
        span.end();
    }
}

struct NativeCallSpans(Telemetry);

impl NativeCallObserver for NativeCallSpans {
    fn begin(&self, _symbol: &'static str) -> u64 {
        let frame = Frame::child();
        let tag = frame.tag();
        OPEN_CALLS.with(|open| open.borrow_mut().push(frame));
        tag
    }

    fn observe(&self, call: NativeCall) {
        let frame = OPEN_CALLS
            .with(|open| {
                let mut open = open.borrow_mut();
                let index = open.iter().rposition(|frame| frame.tag() == call.id)?;
                Some(open.remove(index))
            })
            .unwrap_or_else(Frame::child);
        self.0.emit_debug_frame_span(
            &frame,
            &span_name(call.symbol),
            BTreeMap::from([
                ("skippy.native.symbol".to_string(), json!(call.symbol)),
                (
                    "thread.name".to_string(),
                    json!(std::thread::current().name().unwrap_or("unnamed")),
                ),
            ]),
            call.start_unix_nanos,
            call.end_unix_nanos,
        );
        // The call's native spans have all ended; its GPU work arrives later.
        native_spans::emit_pending(&self.0);
        gpu_commands::emit_pending(&self.0);
    }
}

fn span_name(symbol: &str) -> String {
    format!("native.{symbol}")
}

/// Report native call timings, and the native spans and GPU work each call
/// causes, through `telemetry`. The first debug handle with a sink serves the
/// whole process.
pub(super) fn install(telemetry: &Telemetry) {
    if set_native_call_observer(Box::new(NativeCallSpans(telemetry.clone()))) {
        request_native_tracing();
    }
    let ane_telemetry = telemetry.clone();
    let _ = set_ane_span_observer(
        move |name| enter_ane_span(&ane_telemetry, name),
        exit_ane_span,
    );
}

#[cfg(test)]
mod tests {
    use super::{NativeCallSpans, enter_ane_span, exit_ane_span, span_name};
    use crate::telemetry::{Telemetry, TelemetryLevel, capture_stage_config};
    use skippy_runtime::native_timing::{NativeCall, NativeCallObserver};

    #[test]
    fn spans_are_named_after_the_native_symbol() {
        assert_eq!(
            span_name("skippy_iteration_batch_sampled"),
            "native.skippy_iteration_batch_sampled"
        );
    }

    #[test]
    fn a_call_span_takes_the_id_its_gpu_work_is_tagged_with() {
        let (telemetry, rx) = Telemetry::captured(capture_stage_config(), TelemetryLevel::Debug);
        let observer = NativeCallSpans(telemetry);
        let tag = observer.begin("skippy_iteration_batch_sampled");
        observer.observe(NativeCall {
            symbol: "skippy_iteration_batch_sampled",
            id: tag,
            start_unix_nanos: 10,
            end_unix_nanos: 20,
        });

        let span = rx.try_recv().expect("native span captured");
        assert_eq!(span.event, "native.skippy_iteration_batch_sampled");
        let (context, _) = span.span.expect("an exported span");
        assert_eq!(u64::from_be_bytes(context.span_id), tag);
    }

    #[test]
    fn nested_ane_spans_link_child_under_parent() {
        let (telemetry, rx) = Telemetry::captured(capture_stage_config(), TelemetryLevel::Debug);
        let outer = enter_ane_span(&telemetry, "ane.dflash.ingest");
        let inner = enter_ane_span(&telemetry, "ane.dflash.host_prep");
        exit_ane_span(inner);
        exit_ane_span(outer);

        let events: Vec<_> = rx.try_iter().collect();
        let child = events
            .iter()
            .find(|event| event.event == "ane.dflash.host_prep")
            .expect("inner ane span captured");
        let parent = events
            .iter()
            .find(|event| event.event == "ane.dflash.ingest")
            .expect("outer ane span captured");
        let (child_ctx, child_parent) = child.span.expect("exported child span");
        let (parent_ctx, _) = parent.span.expect("exported parent span");
        assert_ne!(child_ctx.span_id, parent_ctx.span_id);
        assert_eq!(child_parent, Some(parent_ctx.span_id));
    }
}
