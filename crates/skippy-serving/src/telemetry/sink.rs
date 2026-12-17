//! Telemetry sink contracts and test capture utilities backed by [`skippy_trace`].

pub(crate) use skippy_trace::sink::{
    LanePolicy, OpenSpan, SpanKind, SpanLevel, SpanRecord, SpanStart, SpanStatus, TraceSink,
};

#[cfg(test)]
use std::collections::BTreeMap;
#[cfg(test)]
use std::time::Duration;

#[cfg(test)]
use serde_json::Value;

use super::mooncake_hash::PrefixBlockDigest;
#[cfg(test)]
use super::trace_context::{Frame, SpanContext, SpanEvent, SpanId};

/// What every sink keeps for one live span, in sink order.
pub(crate) struct OpenSpans(pub(crate) Vec<OpenSpan>);

/// One completed text generation handed to sinks that export Mooncake traces.
#[derive(Clone, Debug)]
pub(crate) struct MooncakeRequestRecord {
    pub(crate) arrival_unix_nanos: u64,
    pub(crate) input_length: u32,
    pub(crate) output_length: u32,
    pub(crate) hash_digests: Vec<PrefixBlockDigest>,
    pub(crate) session_id: Option<String>,
    pub(crate) model_id: String,
}

/// Test-only emission shape handed to sibling-module tests.
#[cfg(test)]
pub(crate) struct CapturedEvent {
    pub event: String,
    pub attributes: BTreeMap<String, Value>,
    pub start_time_unix_nanos: u64,
    pub end_time_unix_nanos: u64,
    /// The exported span's identity, parent, kind, and status; `None` for a point event.
    pub span: Option<(SpanContext, Option<SpanId>)>,
    pub kind: SpanKind,
    pub status: SpanStatus,
    pub links: Vec<SpanContext>,
}

/// Test-only: hands every emission to an in-process receiver, so tests
/// assert exact emissions and level gating without a collector or stderr.
#[cfg(test)]
pub(crate) struct CaptureSink {
    tx: std::sync::mpsc::SyncSender<CapturedEvent>,
}

#[cfg(test)]
impl CaptureSink {
    pub(crate) fn channel() -> (Self, std::sync::mpsc::Receiver<CapturedEvent>) {
        let (tx, rx) = std::sync::mpsc::sync_channel(256);
        (Self { tx }, rx)
    }
}

#[cfg(test)]
impl TraceSink for CaptureSink {
    fn create_span_with(&self, _: &SpanStart) -> OpenSpan {
        OpenSpan::NONE
    }

    fn end_span(&self, _: OpenSpan, span: &SpanRecord) {
        self.record_span(span);
    }

    fn discard_span(&self, _: OpenSpan) {}

    fn record_span(&self, span: &SpanRecord) {
        let mut attrs: BTreeMap<String, Value> =
            skippy_trace::genai::semconv_attributes(&span.payload)
                .into_iter()
                .map(|(k, v)| (k, v.to_json()))
                .collect();
        attrs.extend(
            span.attributes
                .iter()
                .map(|(k, v)| (k.clone(), v.to_json())),
        );
        let _ = self.tx.try_send(CapturedEvent {
            event: span.name.clone(),
            attributes: attrs,
            start_time_unix_nanos: span.start_time_unix_nanos,
            end_time_unix_nanos: span.end_time_unix_nanos,
            span: Some((span.context.clone(), span.parent)),
            kind: span.kind,
            status: span.status,
            links: span.links.clone(),
        });
    }

    fn record_event(&self, event: &SpanEvent, _: &Frame) {
        let _ = self.tx.try_send(CapturedEvent {
            event: event.name.clone(),
            attributes: event
                .attributes
                .iter()
                .map(|(k, v)| (k.clone(), v.to_json()))
                .collect(),
            start_time_unix_nanos: event.time_unix_nanos,
            end_time_unix_nanos: event.time_unix_nanos + 1,
            span: None,
            kind: SpanKind::Internal,
            status: SpanStatus::Unset,
            links: Vec::new(),
        });
    }

    fn folds_events_into_spans(&self) -> bool {
        false
    }

    fn flush(&self, _: Duration) {}
}
