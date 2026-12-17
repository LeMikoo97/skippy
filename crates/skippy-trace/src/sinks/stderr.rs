//! Structured JSON-lines stderr sink for local debugging.

use std::{
    collections::BTreeMap,
    env,
    io::{BufWriter, Write},
    sync::{Arc, OnceLock, atomic::Ordering, mpsc as std_mpsc},
    thread::{self, JoinHandle},
    time::Duration,
};

use serde::Serialize;
use serde_json::Value;

use crate::{
    context::{Frame, SpanEvent},
    genai::{AttrValue, semconv_attributes},
    sink::{OpenSpan, SpanRecord, SpanStart, TraceSink},
    tracer::TelemetryCounters,
};

const ENV: &str = "SKIPPY_TELEMETRY_STDERR";
static STDERR_SINK: OnceLock<bool> = OnceLock::new();

pub fn stderr_sink_enabled() -> bool {
    *STDERR_SINK.get_or_init(|| stderr_sink_enabled_from_value(env::var(ENV).ok().as_deref()))
}

pub fn stderr_sink_enabled_from_value(value: Option<&str>) -> bool {
    value.is_some_and(|value| {
        !matches!(
            value.trim().to_ascii_lowercase().as_str(),
            "" | "0" | "false" | "no" | "off"
        )
    })
}

#[derive(Serialize)]
struct StderrTelemetryEvent {
    event: String,
    trace_id: String,
    span_id: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    parent_span_id: Option<String>,
    attributes: BTreeMap<String, Value>,
    start_time_unix_nanos: u64,
    end_time_unix_nanos: u64,
}

pub struct StderrSink {
    tx: Option<std_mpsc::SyncSender<StderrTelemetryEvent>>,
    worker: Option<JoinHandle<()>>,
}

impl StderrSink {
    pub fn new(capacity: usize) -> Option<Self> {
        let bounded = if capacity == 0 { 1024 } else { capacity };
        let (tx, rx) = std_mpsc::sync_channel(bounded);
        let worker = thread::Builder::new()
            .name("skippy-telemetry-stderr".to_string())
            .spawn(move || stderr_telemetry_loop(rx))
            .ok()?;
        Some(Self {
            tx: Some(tx),
            worker: Some(worker),
        })
    }

    fn try_send(&self, event: StderrTelemetryEvent) -> bool {
        self.tx
            .as_ref()
            .is_some_and(|tx| tx.try_send(event).is_ok())
    }
}

impl Drop for StderrSink {
    fn drop(&mut self) {
        self.tx.take();
        if let Some(worker) = self.worker.take() {
            let _ = worker.join();
        }
    }
}

pub struct StderrTraceSink {
    sink: StderrSink,
    stats: Arc<TelemetryCounters>,
}

impl StderrTraceSink {
    pub fn enabled(capacity: usize, stats: Arc<TelemetryCounters>) -> Option<Self> {
        stderr_sink_enabled()
            .then(|| StderrSink::new(capacity))
            .flatten()
            .map(|sink| Self { sink, stats })
    }

    pub fn new(capacity: usize, stats: Arc<TelemetryCounters>) -> Option<Self> {
        StderrSink::new(capacity).map(|sink| Self { sink, stats })
    }

    fn write_line(&self, line: StderrTelemetryEvent) {
        if !self.sink.try_send(line) {
            self.stats.dropped.fetch_add(1, Ordering::Relaxed);
        }
    }
}

fn json_attrs(attributes: BTreeMap<String, AttrValue>) -> BTreeMap<String, Value> {
    attributes
        .into_iter()
        .map(|(k, v)| (k, v.to_json()))
        .collect()
}

impl TraceSink for StderrTraceSink {
    fn create_span_with(&self, _: &SpanStart) -> OpenSpan {
        OpenSpan::NONE
    }

    fn end_span(&self, _: OpenSpan, span: &SpanRecord) {
        self.record_span(span);
    }

    fn discard_span(&self, _: OpenSpan) {}

    fn record_span(&self, span: &SpanRecord) {
        let mut attrs = semconv_attributes(&span.payload);
        attrs.extend(span.attributes.clone());
        self.write_line(StderrTelemetryEvent {
            event: span.name.clone(),
            trace_id: span.context.trace_id.to_hex(),
            span_id: span.context.span_id.to_hex(),
            parent_span_id: span.parent.map(|id| id.to_hex()),
            attributes: json_attrs(attrs),
            start_time_unix_nanos: span.start_time_unix_nanos,
            end_time_unix_nanos: span.end_time_unix_nanos,
        });
    }

    fn record_event(&self, event: &SpanEvent, frame: &Frame) {
        self.write_line(StderrTelemetryEvent {
            event: event.name.clone(),
            trace_id: frame.context().trace_id.to_hex(),
            span_id: frame.context().span_id.to_hex(),
            parent_span_id: frame.parent_span_id().map(|id| id.to_hex()),
            attributes: json_attrs(event.attributes.clone()),
            start_time_unix_nanos: event.time_unix_nanos,
            end_time_unix_nanos: event.time_unix_nanos.saturating_add(1),
        });
    }

    fn folds_events_into_spans(&self) -> bool {
        false
    }

    fn flush(&self, _: Duration) {}
}

fn stderr_telemetry_loop(rx: std_mpsc::Receiver<StderrTelemetryEvent>) {
    while let Ok(event) = rx.recv() {
        let stderr = std::io::stderr();
        let mut writer = BufWriter::new(stderr.lock());
        if serde_json::to_writer(&mut writer, &event).is_err() || writer.write_all(b"\n").is_err() {
            return;
        }
        while let Ok(event) = rx.try_recv() {
            if serde_json::to_writer(&mut writer, &event).is_err()
                || writer.write_all(b"\n").is_err()
            {
                return;
            }
        }
        if writer.flush().is_err() {
            return;
        }
    }
}
