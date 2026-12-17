//! Sink abstraction and span lifecycle records.

use std::{any::Any, collections::BTreeMap, time::Duration};

use serde::{Deserialize, Serialize};

use crate::{
    context::{Frame, SpanEvent},
    genai::{AttrValue, SpanPayload},
    w3c::{SpanContext, SpanId},
};

#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SpanLevel {
    Summary,
    Debug,
}

#[derive(Clone, Copy, Debug, Default, Eq, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TelemetryLevel {
    #[default]
    Off,
    Summary,
    Debug,
}

impl SpanLevel {
    pub const fn recorded_at(self, level: TelemetryLevel) -> bool {
        match self {
            Self::Summary => !matches!(level, TelemetryLevel::Off),
            Self::Debug => matches!(level, TelemetryLevel::Debug),
        }
    }
}

#[derive(Clone, Copy, Debug, Default, Eq, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SpanKind {
    #[default]
    Internal,
    Server,
    Client,
    Producer,
    Consumer,
}

#[derive(Clone, Copy, Debug, Default, Eq, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SpanStatus {
    #[default]
    Unset,
    Ok,
    Error,
}

/// Controls fiber-lane assignment in live profilers such as Tracy.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum LanePolicy {
    /// Inherit the parent's lane, or use the calling thread's lane if unparented.
    #[default]
    Inherit,
    /// Claim a dedicated request lane when no parent span already holds one.
    RequestRoot,
}

/// Finished span passed to sinks upon completion or after-the-fact measurement.
#[derive(Clone, Debug)]
pub struct SpanRecord {
    pub context: SpanContext,
    pub parent: Option<SpanId>,
    pub name: String,
    pub kind: SpanKind,
    pub level: SpanLevel,
    pub lane_policy: LanePolicy,
    pub service_name: Option<String>,
    pub scope_name: &'static str,
    pub scope_version: &'static str,
    pub payload: SpanPayload,
    pub attributes: BTreeMap<String, AttrValue>,
    pub start_time_unix_nanos: u64,
    pub end_time_unix_nanos: u64,
    pub links: Vec<SpanContext>,
    pub events: Vec<SpanEvent>,
    pub status: SpanStatus,
}

impl SpanRecord {
    pub fn of_frame(
        frame: &Frame,
        name: impl Into<String>,
        attributes: BTreeMap<String, AttrValue>,
        start_time_unix_nanos: u64,
        end_time_unix_nanos: u64,
    ) -> Self {
        Self {
            context: frame.context().clone(),
            parent: frame.parent_span_id(),
            name: name.into(),
            kind: SpanKind::Internal,
            level: SpanLevel::Summary,
            lane_policy: LanePolicy::Inherit,
            service_name: None,
            scope_name: "skippy-trace",
            scope_version: env!("CARGO_PKG_VERSION"),
            payload: SpanPayload::Custom,
            attributes,
            start_time_unix_nanos,
            end_time_unix_nanos: end_time_unix_nanos.max(start_time_unix_nanos.saturating_add(1)),
            links: Vec::new(),
            events: Vec::new(),
            status: SpanStatus::Unset,
        }
    }
}

/// Live span start notification for sinks that act when a span begins.
#[derive(Clone, Debug)]
pub struct SpanStart {
    pub name: String,
    pub level: SpanLevel,
    pub kind: SpanKind,
    pub lane_policy: LanePolicy,
    pub is_genai_client: bool,
    pub context: SpanContext,
    pub parent: Option<SpanId>,
    pub start_time_unix_nanos: u64,
}

/// Opaque per-sink state carried from `create_span_with` to `end_span`/`discard_span`.
pub struct OpenSpan(Option<Box<dyn Any + Send>>);

impl OpenSpan {
    pub const NONE: Self = Self(None);

    pub fn keep(state: impl Any + Send) -> Self {
        Self(Some(Box::new(state)))
    }

    pub fn take<T: Any>(self) -> Option<T> {
        self.0
            .and_then(|state| state.downcast::<T>().ok())
            .map(|state| *state)
    }
}

pub trait TraceSink: Send + Sync {
    fn create_span_with(&self, span: &SpanStart) -> OpenSpan;

    fn end_span(&self, open: OpenSpan, span: &SpanRecord);

    fn discard_span(&self, open: OpenSpan);

    fn record_span(&self, span: &SpanRecord);

    fn record_event(&self, event: &SpanEvent, frame: &Frame);

    fn folds_events_into_spans(&self) -> bool;

    fn flush(&self, timeout: Duration);

    #[cfg(feature = "otlp-proto")]
    fn record_metrics(&self, _metrics: &[opentelemetry_proto::tonic::metrics::v1::Metric]) {}
}

/// Sink adapter that restricts an inner sink to spans at or below `max_level`.
pub struct LevelFilterSink<S> {
    inner: S,
    max_level: SpanLevel,
}

impl<S: TraceSink> LevelFilterSink<S> {
    pub fn new(inner: S, max_level: SpanLevel) -> Self {
        Self { inner, max_level }
    }

    fn allows(&self, level: SpanLevel) -> bool {
        match (self.max_level, level) {
            (SpanLevel::Debug, _) => true,
            (SpanLevel::Summary, SpanLevel::Summary) => true,
            (SpanLevel::Summary, SpanLevel::Debug) => false,
        }
    }
}

impl<S: TraceSink> TraceSink for LevelFilterSink<S> {
    fn create_span_with(&self, span: &SpanStart) -> OpenSpan {
        if self.allows(span.level) {
            self.inner.create_span_with(span)
        } else {
            OpenSpan::NONE
        }
    }

    fn end_span(&self, open: OpenSpan, span: &SpanRecord) {
        if self.allows(span.level) {
            self.inner.end_span(open, span);
        } else {
            self.inner.discard_span(open);
        }
    }

    fn discard_span(&self, open: OpenSpan) {
        self.inner.discard_span(open);
    }

    fn record_span(&self, span: &SpanRecord) {
        if self.allows(span.level) {
            self.inner.record_span(span);
        }
    }

    fn record_event(&self, event: &SpanEvent, frame: &Frame) {
        self.inner.record_event(event, frame);
    }

    fn folds_events_into_spans(&self) -> bool {
        self.inner.folds_events_into_spans()
    }

    fn flush(&self, timeout: Duration) {
        self.inner.flush(timeout);
    }

    #[cfg(feature = "otlp-proto")]
    fn record_metrics(&self, metrics: &[opentelemetry_proto::tonic::metrics::v1::Metric]) {
        if matches!(self.max_level, SpanLevel::Debug) {
            self.inner.record_metrics(metrics);
        }
    }
}
