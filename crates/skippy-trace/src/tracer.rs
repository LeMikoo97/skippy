//! Tracer handle, sink fan-out, counters, and resource attribute helpers.

use std::{
    collections::BTreeMap,
    env,
    sync::{
        Arc, OnceLock,
        atomic::{AtomicU64, Ordering},
    },
    time::Duration,
};

use serde::Serialize;

use crate::{
    context::{self, Frame, SpanEvent},
    genai::AttrValue,
    sink::{OpenSpan, SpanRecord, SpanStart, TelemetryLevel, TraceSink},
};

const RESOURCE_ATTRIBUTES_ENV: &str = "OTEL_RESOURCE_ATTRIBUTES";
const DEFAULT_FLUSH_TIMEOUT: Duration = Duration::from_secs(5);
const LATE_SPAN_FLUSH_TIMEOUT: Duration = Duration::from_millis(500);

#[derive(Default)]
pub struct TelemetryCounters {
    pub queued: AtomicU64,
    pub sent: AtomicU64,
    pub dropped: AtomicU64,
    pub export_errors: AtomicU64,
}

#[derive(Clone, Debug, Default, Eq, PartialEq, Serialize)]
pub struct TelemetryStats {
    pub queued: u64,
    pub sent: u64,
    pub dropped: u64,
    pub export_errors: u64,
}

/// Service identity attached to OTLP resources produced by a `Tracer`.
#[derive(Clone, Debug)]
pub struct ResourceConfig {
    pub service_name: String,
    pub service_namespace: Option<String>,
    pub service_version: Option<String>,
    pub scope_name: &'static str,
    pub scope_version: &'static str,
    pub attributes: BTreeMap<String, AttrValue>,
}

impl Default for ResourceConfig {
    fn default() -> Self {
        Self {
            service_name: "skippy".to_string(),
            service_namespace: Some("skippy".to_string()),
            service_version: Some(env!("CARGO_PKG_VERSION").to_string()),
            scope_name: "skippy-trace",
            scope_version: env!("CARGO_PKG_VERSION"),
            attributes: BTreeMap::new(),
        }
    }
}

/// Multi-sink trace dispatcher with bounded queues and drop accounting.
#[derive(Clone)]
pub struct Tracer {
    sinks: Arc<[Arc<dyn TraceSink>]>,
    stats: Arc<TelemetryCounters>,
    resource: Arc<ResourceConfig>,
    level: TelemetryLevel,
}

impl Tracer {
    pub fn new(
        sinks: Vec<Arc<dyn TraceSink>>,
        stats: Arc<TelemetryCounters>,
        resource: ResourceConfig,
        level: TelemetryLevel,
    ) -> Self {
        Self {
            sinks: sinks.into(),
            stats,
            resource: Arc::new(resource),
            level,
        }
    }

    pub fn disabled() -> Self {
        Self::new(
            Vec::new(),
            Arc::new(TelemetryCounters::default()),
            ResourceConfig::default(),
            TelemetryLevel::Off,
        )
    }

    pub fn with_extra_sinks(&self, extra: impl IntoIterator<Item = Arc<dyn TraceSink>>) -> Self {
        let mut combined: Vec<Arc<dyn TraceSink>> = self.sinks.iter().cloned().collect();
        combined.extend(extra);
        Self {
            sinks: combined.into(),
            stats: self.stats.clone(),
            resource: self.resource.clone(),
            level: self.level,
        }
    }

    pub fn level(&self) -> TelemetryLevel {
        self.level
    }

    pub fn is_enabled(&self) -> bool {
        self.level != TelemetryLevel::Off && !self.sinks.is_empty()
    }

    pub fn is_debug_enabled(&self) -> bool {
        self.level == TelemetryLevel::Debug && !self.sinks.is_empty()
    }

    pub fn has_sink(&self) -> bool {
        !self.sinks.is_empty()
    }

    pub fn has_trace_sink(&self) -> bool {
        self.sinks.iter().any(|sink| sink.folds_events_into_spans())
    }

    pub fn sinks(&self) -> &[Arc<dyn TraceSink>] {
        &self.sinks
    }

    pub fn stats_handle(&self) -> &Arc<TelemetryCounters> {
        &self.stats
    }

    pub fn resource(&self) -> &ResourceConfig {
        &self.resource
    }

    pub fn scope_name(&self) -> &'static str {
        self.resource.scope_name
    }

    pub fn scope_version(&self) -> &'static str {
        self.resource.scope_version
    }

    pub fn begin_span(&self, span: &SpanStart) -> Vec<OpenSpan> {
        self.sinks
            .iter()
            .map(|sink| sink.create_span_with(span))
            .collect()
    }

    pub fn end_span(&self, open: Vec<OpenSpan>, record: SpanRecord) {
        self.sinks
            .iter()
            .zip(open)
            .for_each(|(sink, open)| sink.end_span(open, &record));
        self.after_delivery();
    }

    pub fn discard_span(&self, open: Vec<OpenSpan>) {
        self.sinks
            .iter()
            .zip(open)
            .for_each(|(sink, open)| sink.discard_span(open));
    }

    pub fn record_span(&self, record: SpanRecord) {
        if !record.level.recorded_at(self.level) {
            return;
        }
        self.sinks.iter().for_each(|sink| sink.record_span(&record));
        self.after_delivery();
    }

    pub fn emit(&self, name: impl Into<String>, attributes: BTreeMap<String, AttrValue>) {
        if self.level == TelemetryLevel::Off {
            return;
        }
        let frame = context::current_frame_or_root();
        self.record_event_on(
            &frame,
            SpanEvent {
                name: name.into(),
                time_unix_nanos: u64::try_from(now_unix_nanos()).unwrap_or_default(),
                attributes,
            },
        );
    }

    pub fn record_event_on(&self, frame: &Frame, event: SpanEvent) {
        self.sinks
            .iter()
            .for_each(|sink| sink.record_event(&event, frame));
        if !self.has_trace_sink() {
            return;
        }
        if let Err(event) = frame.record_event(event) {
            let record = SpanRecord::of_frame(
                &Frame::child(),
                event.name,
                event.attributes,
                event.time_unix_nanos,
                event.time_unix_nanos.saturating_add(1),
            );
            self.sinks
                .iter()
                .filter(|sink| sink.folds_events_into_spans())
                .for_each(|sink| sink.record_span(&record));
        }
    }

    pub fn emit_frame_span(&self, frame: &Frame, mut record: SpanRecord) {
        let events = frame.take_events();
        if !record.level.recorded_at(self.level) {
            return;
        }
        record.scope_name = self.resource.scope_name;
        record.scope_version = self.resource.scope_version;
        record.events = events;
        self.record_span(record);
    }

    #[cfg(feature = "otlp-proto")]
    pub fn record_metrics(&self, metrics: &[opentelemetry_proto::tonic::metrics::v1::Metric]) {
        self.sinks
            .iter()
            .for_each(|sink| sink.record_metrics(metrics));
    }

    pub fn flush(&self, timeout: Duration) {
        self.sinks.iter().for_each(|sink| sink.flush(timeout));
    }

    pub fn flush_default(&self) {
        self.flush(DEFAULT_FLUSH_TIMEOUT);
    }

    pub fn stats(&self) -> TelemetryStats {
        TelemetryStats {
            queued: self.stats.queued.load(Ordering::Relaxed),
            sent: self.stats.sent.load(Ordering::Relaxed),
            dropped: self.stats.dropped.load(Ordering::Relaxed),
            export_errors: self.stats.export_errors.load(Ordering::Relaxed),
        }
    }

    fn after_delivery(&self) {
        if context::process().is_finished() {
            self.flush(LATE_SPAN_FLUSH_TIMEOUT);
        }
    }
}

pub use context::now_unix_nanos;

/// Operator attributes parsed from `OTEL_RESOURCE_ATTRIBUTES`.
pub fn operator_resource_attributes() -> &'static [(String, String)] {
    static PARSED: OnceLock<Vec<(String, String)>> = OnceLock::new();
    PARSED.get_or_init(|| {
        env::var(RESOURCE_ATTRIBUTES_ENV)
            .map(|value| parse_resource_attributes(&value))
            .unwrap_or_default()
    })
}

/// Parse `key=value` pairs separated by commas with percent-decoding per the
/// OpenTelemetry resource specification; malformed entries are skipped.
pub fn parse_resource_attributes(value: &str) -> Vec<(String, String)> {
    value
        .split(',')
        .filter_map(|entry| {
            let (key, value) = entry.split_once('=')?;
            let key = key.trim();
            (!key.is_empty()).then(|| (key.to_string(), percent_decode(value.trim())))
        })
        .collect()
}

fn percent_decode(value: &str) -> String {
    let bytes = value.as_bytes();
    let mut decoded = Vec::with_capacity(bytes.len());
    let mut rest = bytes;
    while let Some((&first, tail)) = rest.split_first() {
        let escaped = (first == b'%')
            .then(|| tail.get(..2))
            .flatten()
            .and_then(|hex| u8::from_str_radix(std::str::from_utf8(hex).ok()?, 16).ok());
        match escaped {
            Some(byte) => {
                decoded.push(byte);
                rest = &tail[2..];
            }
            None => {
                decoded.push(first);
                rest = tail;
            }
        }
    }
    String::from_utf8_lossy(&decoded).into_owned()
}
