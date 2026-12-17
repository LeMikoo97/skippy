#[cfg(all(test, feature = "trace"))]
use std::sync::mpsc as std_mpsc;
#[cfg(feature = "trace")]
use std::sync::{Arc, OnceLock, atomic::Ordering};
#[cfg(feature = "trace")]
use std::time::Duration;
use std::{
    collections::BTreeMap,
    time::{SystemTime, UNIX_EPOCH},
};

#[cfg(feature = "trace")]
use opentelemetry_proto::tonic::metrics::v1::Metric;
use serde::Serialize;
use serde_json::{Value, json};
use skippy_metrics::attr;
#[cfg(feature = "trace")]
use skippy_metrics::metric;
use skippy_protocol::StageConfig;
#[cfg(feature = "trace")]
use skippy_trace::AttrValue;
#[cfg(feature = "trace")]
pub(crate) use skippy_trace::TelemetryCounters;
#[cfg(feature = "trace")]
pub use skippy_trace::TelemetryLevel;

#[cfg(not(feature = "trace"))]
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub enum TelemetryLevel {
    #[default]
    Off,
    Summary,
    Debug,
}

#[cfg(not(feature = "trace"))]
mod disabled;
#[cfg(not(feature = "trace"))]
pub use disabled::*;

#[cfg(feature = "trace")]
pub(crate) mod active_span;
#[cfg(feature = "trace")]
mod gpu_commands;
#[cfg(feature = "trace")]
pub(crate) mod log_events;
#[cfg(feature = "trace")]
mod mooncake_file;
#[cfg(feature = "trace")]
pub(crate) mod mooncake_hash;
#[cfg(feature = "trace")]
mod native_calls;
#[cfg(feature = "trace")]
mod native_spans;
#[cfg(feature = "trace")]
mod otlp_collector;
#[cfg(feature = "trace")]
mod otlp_encoding;
#[cfg(feature = "trace")]
mod otlp_file;
#[cfg(feature = "trace")]
mod resource_attrs;
#[cfg(feature = "trace")]
pub(crate) mod resource_metrics;
#[cfg(feature = "trace")]
mod resource_usage;
#[cfg(feature = "trace")]
pub(crate) mod sink;
#[cfg(feature = "trace")]
mod span_components;
#[cfg(feature = "trace")]
mod stderr_sink;
#[cfg(feature = "trace")]
pub(crate) mod trace_context;
#[cfg(all(feature = "trace", feature = "tracy"))]
mod tracy_sink;

#[cfg(feature = "trace")]
use mooncake_hash::PrefixBlockHasher;
#[cfg(all(test, feature = "trace"))]
pub(crate) use sink::CapturedEvent;
#[cfg(feature = "trace")]
use sink::{MooncakeRequestRecord, OpenSpans, SpanRecord, SpanStart, TraceSink};
#[cfg(feature = "trace")]
use trace_context::{Frame, SpanContext, SpanEvent};

/// How long shutdown waits for queued spans to reach their sinks.
#[cfg(feature = "trace")]
const FLUSH_TIMEOUT: Duration = Duration::from_secs(5);
/// Bound on delivering a span that ends after the process span.
#[cfg(feature = "trace")]
const LATE_SPAN_FLUSH_TIMEOUT: Duration = Duration::from_millis(500);
/// Spans per exported request, for the collector and the file alike.
#[cfg(feature = "trace")]
const EXPORT_BATCH_MAX: usize = 128;

/// Options controlling trace/metrics destinations for a [`Telemetry`] handle.
#[cfg(feature = "trace")]
#[derive(Clone, Default)]
pub struct TelemetryOptions {
    pub metrics_otlp_grpc: Option<String>,
    pub metrics_otlp_http: Option<skippy_trace::OtlpHttpConfig>,
    pub extra_trace_sinks: Vec<Arc<dyn TraceSink>>,
}

#[derive(Clone, Default)]
pub struct TraceOptions {
    #[cfg(feature = "trace")]
    pub otlp_http: Option<skippy_trace::OtlpHttpConfig>,
    #[cfg(feature = "trace")]
    pub extra_sinks: Vec<Arc<dyn skippy_trace::TraceSink>>,
}

impl TraceOptions {
    #[cfg(feature = "trace")]
    pub fn with_otlp_http(mut self, config: skippy_trace::OtlpHttpConfig) -> Self {
        self.otlp_http = Some(config);
        self
    }

    #[cfg(feature = "trace")]
    pub fn with_sink(mut self, sink: Arc<dyn skippy_trace::TraceSink>) -> Self {
        self.extra_sinks.push(sink);
        self
    }

    pub fn with_otlp_http_endpoint(self, endpoint: impl Into<String>) -> Self {
        #[cfg(feature = "trace")]
        {
            self.with_otlp_http(skippy_trace::OtlpHttpConfig::new(endpoint))
        }
        #[cfg(not(feature = "trace"))]
        {
            let _ = endpoint;
            self
        }
    }

    pub fn otlp_http_endpoint(&self) -> Option<&str> {
        #[cfg(feature = "trace")]
        {
            self.otlp_http
                .as_ref()
                .map(|config| config.endpoint.as_str())
        }
        #[cfg(not(feature = "trace"))]
        {
            None
        }
    }
}

/// The Tracy sink, when this build carries it and the environment asks.
#[cfg(all(feature = "trace", feature = "tracy"))]
fn tracy_sink() -> Option<Arc<dyn TraceSink>> {
    tracy_sink::TracySink::enabled().map(|sink| Arc::new(sink) as Arc<dyn TraceSink>)
}

#[cfg(all(feature = "trace", not(feature = "tracy")))]
fn tracy_sink() -> Option<Arc<dyn TraceSink>> {
    None
}

/// A local debug sink (stderr, OTLP file or Tracy) acts as a `Debug` floor on
/// the configured level; a local summary sink (Mooncake file) only acts as a
/// `Summary` floor so enabling it never turns on per-token spans or resource
/// polling.
///
/// Neither lowers an explicitly configured level, so a collector-backed
/// `Summary` deployment is unaffected by the variable being set.
#[cfg(feature = "trace")]
fn effective_level(
    configured: TelemetryLevel,
    debug_local_sink: bool,
    summary_local_sink: bool,
) -> TelemetryLevel {
    if configured != TelemetryLevel::Off {
        configured
    } else if debug_local_sink {
        TelemetryLevel::Debug
    } else if summary_local_sink {
        TelemetryLevel::Summary
    } else {
        TelemetryLevel::Off
    }
}

/// What happened in this stage, told to every sink as it happens. Spans
/// begin and end here; what each sink makes of them is its own business
/// (see [`sink::TraceSink`]).
#[cfg(feature = "trace")]
#[derive(Clone)]
pub struct Telemetry {
    sinks: Arc<[Arc<dyn TraceSink>]>,
    mooncake: Option<Arc<mooncake_file::MooncakeFileTraceSink>>,
    stats: Arc<TelemetryCounters>,
    config: Arc<StageConfig>,
    level: TelemetryLevel,
}

#[derive(Clone, Debug, Serialize)]
pub struct TelemetryStats {
    pub queued: u64,
    pub sent: u64,
    pub dropped: u64,
    pub export_errors: u64,
}

/// The first handle with a sink, which ends the process span when the host
/// exits. Like the resource sampler's, it outlives the stage it came from.
#[cfg(feature = "trace")]
static PROCESS_TELEMETRY: OnceLock<Telemetry> = OnceLock::new();

/// End the process span and stop the resource sampler. The host calls this
/// once, as it exits; unloading a model leaves both running for the others.
#[cfg(feature = "trace")]
pub fn finish_process_telemetry() {
    if let Some(telemetry) = PROCESS_TELEMETRY.get() {
        telemetry.finish_process();
    }
}

#[cfg(feature = "trace")]
fn skippy_resolver(
    config: Arc<StageConfig>,
) -> Arc<skippy_trace::sinks::otlp_encoding::ResourceResolver> {
    Arc::new(move |record: &SpanRecord| {
        let service = span_components::component(&record.name);
        let attrs = resource_attrs::resource_attrs(&config, service)
            .into_iter()
            .map(|(k, v)| (k, AttrValue::from_json(v)))
            .collect();
        (service.to_string(), attrs)
    })
}

#[cfg(feature = "trace")]
fn typed_attributes(attributes: BTreeMap<String, Value>) -> BTreeMap<String, AttrValue> {
    attributes
        .into_iter()
        .map(|(key, value)| (key, AttrValue::from_json(value)))
        .collect()
}

#[cfg(feature = "trace")]
impl Telemetry {
    pub fn new(
        endpoint: Option<String>,
        capacity: usize,
        config: StageConfig,
        level: TelemetryLevel,
    ) -> Self {
        Self::new_with_options(
            TelemetryOptions {
                metrics_otlp_grpc: endpoint,
                metrics_otlp_http: None,
                extra_trace_sinks: Vec::new(),
            },
            capacity,
            config,
            level,
        )
    }

    pub fn new_with_options(
        options: TelemetryOptions,
        capacity: usize,
        config: StageConfig,
        level: TelemetryLevel,
    ) -> Self {
        let stats = Arc::new(TelemetryCounters::default());
        let config = Arc::new(config);
        let file = otlp_file::OtlpFileTraceSink::configured(config.clone(), stats.clone());
        let mooncake =
            mooncake_file::MooncakeFileTraceSink::configured(stats.clone()).map(Arc::new);
        let tracy = tracy_sink();
        let level = effective_level(
            level,
            stderr_sink::stderr_sink_enabled() || file.is_some() || tracy.is_some(),
            mooncake.is_some(),
        );
        let metrics_endpoint = options.metrics_otlp_grpc.clone();
        let collector = (level != TelemetryLevel::Off)
            .then_some(options.metrics_otlp_grpc)
            .flatten()
            .map(|endpoint| {
                otlp_collector::OtlpCollectorSink::start(
                    endpoint,
                    capacity,
                    stats.clone(),
                    config.clone(),
                )
            });
        let http = if level != TelemetryLevel::Off {
            options.metrics_otlp_http.and_then(|http_config| {
                if tokio::runtime::Handle::try_current().is_err() {
                    tracing::warn!(
                        "OTLP HTTP sink ignored: Telemetry::new_with_options called outside a Tokio runtime"
                    );
                    return None;
                }
                skippy_trace::OtlpHttpSink::start_with_resolver(
                    http_config,
                    stats.clone(),
                    skippy_resolver(config.clone()),
                )
                .inspect_err(|error| {
                    tracing::warn!("telemetry OTLP HTTP sink unavailable: {error}");
                })
                .ok()
            })
        } else {
            None
        };
        let stderr = stderr_sink::StderrTraceSink::enabled(capacity, stats.clone());
        let metrics = (level == TelemetryLevel::Debug)
            .then(|| {
                resource_metrics::OtlpMetricsSink::configured(
                    config.clone(),
                    std::env::var_os(resource_metrics::METRICS_FILE_ENV)
                        .filter(|path| !path.is_empty()),
                    metrics_endpoint.as_deref(),
                )
            })
            .flatten();
        let mut sinks: Vec<Arc<dyn TraceSink>> = [
            collector.map(|sink| Arc::new(sink) as Arc<dyn TraceSink>),
            http.map(|sink| Arc::new(sink) as Arc<dyn TraceSink>),
            stderr.map(|sink| Arc::new(sink) as Arc<dyn TraceSink>),
            file.map(|sink| Arc::new(sink) as Arc<dyn TraceSink>),
            mooncake
                .as_ref()
                .map(|sink| Arc::clone(sink) as Arc<dyn TraceSink>),
            metrics.map(|sink| Arc::new(sink) as Arc<dyn TraceSink>),
            tracy,
        ]
        .into_iter()
        .flatten()
        .collect();
        if level != TelemetryLevel::Off {
            sinks.extend(options.extra_trace_sinks);
        }
        let telemetry = Self::with_sinks_and_mooncake(sinks, mooncake, stats, config, level);
        if level != TelemetryLevel::Off && telemetry.has_sink() {
            let _ = PROCESS_TELEMETRY.set(telemetry.clone());
        }
        log_events::start(&telemetry, metrics_endpoint.as_deref());
        if telemetry.is_debug_enabled() && telemetry.has_sink() {
            native_calls::install(&telemetry);
            resource_metrics::start(&telemetry);
        }
        telemetry
    }

    pub fn with_sinks(
        sinks: Vec<Arc<dyn TraceSink>>,
        stats: Arc<TelemetryCounters>,
        config: Arc<StageConfig>,
        level: TelemetryLevel,
    ) -> Self {
        Self::with_sinks_and_mooncake(sinks, None, stats, config, level)
    }

    fn with_sinks_and_mooncake(
        sinks: Vec<Arc<dyn TraceSink>>,
        mooncake: Option<Arc<mooncake_file::MooncakeFileTraceSink>>,
        stats: Arc<TelemetryCounters>,
        config: Arc<StageConfig>,
        level: TelemetryLevel,
    ) -> Self {
        Self {
            sinks: sinks.into(),
            mooncake,
            stats,
            config,
            level,
        }
    }

    fn has_sink(&self) -> bool {
        !self.sinks.is_empty()
    }

    /// Whether some sink wants events inside their span's record.
    fn has_trace_sink(&self) -> bool {
        self.sinks.iter().any(|sink| sink.folds_events_into_spans())
    }

    /// Whether process samples are worth taking: debug telemetry with a sink.
    pub(crate) fn records_metrics(&self) -> bool {
        self.level == TelemetryLevel::Debug && self.has_sink()
    }

    /// One process sample, to every sink.
    pub(crate) fn record_metrics(&self, metrics: &[Metric]) {
        self.sinks
            .iter()
            .for_each(|sink| sink.record_metrics(metrics));
    }

    /// Prefix block hasher when any sink exports Mooncake traces (`None` when
    /// disabled, so generation paths skip hashing).
    pub(crate) fn mooncake_hasher(&self) -> Option<&PrefixBlockHasher> {
        self.mooncake
            .as_ref()
            .and_then(|sink| sink.mooncake_hasher())
    }

    /// Observe a request's arrival timestamp before admission for Mooncake
    /// trace rebasing.
    pub(crate) fn observe_mooncake_arrival(&self, arrival_unix_nanos: u64) {
        if let Some(sink) = self.mooncake.as_ref() {
            sink.observe_mooncake_arrival(arrival_unix_nanos);
        }
    }

    /// Emit one completed text generation to any Mooncake trace sink.
    pub(crate) fn record_mooncake_request(&self, record: &MooncakeRequestRecord) {
        if let Some(sink) = self.mooncake.as_ref() {
            sink.record_mooncake_request(record);
        }
    }

    /// A live span begins now on this thread; `end_span` takes what comes back.
    pub(crate) fn begin_span(&self, span: &SpanStart) -> OpenSpans {
        OpenSpans(
            self.sinks
                .iter()
                .map(|sink| sink.create_span_with(span))
                .collect(),
        )
    }

    /// The live span `begin_span` saw ends: export it with its frame's events.
    pub(crate) fn end_span(&self, open: OpenSpans, frame: &Frame, mut record: SpanRecord) {
        let events = frame.take_events();
        self.add_common_attr_values(&mut record.attributes);
        record.events = events;
        self.sinks
            .iter()
            .zip(open.0)
            .for_each(|(sink, open)| sink.end_span(open, &record));
        self.after_delivery();
    }

    /// The live span `begin_span` saw is not kept.
    pub(crate) fn discard_span(&self, open: OpenSpans) {
        self.sinks
            .iter()
            .zip(open.0)
            .for_each(|(sink, open)| sink.discard_span(open));
    }

    /// A point event. Trace sinks record it as an event on the active span;
    /// stderr keeps its standalone line.
    pub fn emit(&self, name: &str, mut attributes: BTreeMap<String, Value>) {
        if self.level == TelemetryLevel::Off {
            return;
        }
        self.add_common_attributes(&mut attributes);
        let frame = trace_context::current_frame_or_root();
        log_events::record_point_event(&frame, name, &attributes);
        self.record_event_on(
            &frame,
            SpanEvent {
                name: name.to_string(),
                time_unix_nanos: now_unix_nanos() as u64,
                attributes: typed_attributes(attributes),
            },
        );
    }

    /// Tell every sink about `event` as it happens, then fold it into
    /// `frame`'s span for the sinks that read events there. When that span
    /// already ended or is full, they get it as an instant span beneath it.
    pub(crate) fn record_event_on(&self, frame: &Frame, event: SpanEvent) {
        self.sinks
            .iter()
            .for_each(|sink| sink.record_event(&event, frame));
        if !self.has_trace_sink() {
            return;
        }
        if let Err(event) = frame.record_event(event) {
            let mut record = SpanRecord::of_frame(
                &Frame::child(),
                &event.name,
                event.attributes,
                event.time_unix_nanos,
                event.time_unix_nanos + 1,
            );
            record.service_name = Some(span_components::component(&record.name).to_string());
            record.scope_name = "skippy-serving";
            record.scope_version = env!("CARGO_PKG_VERSION");
            self.sinks
                .iter()
                .filter(|sink| sink.folds_events_into_spans())
                .for_each(|sink| sink.record_span(&record));
        }
    }

    /// A span measured by the caller, placed under the active span.
    pub fn emit_span(
        &self,
        name: &str,
        mut attributes: BTreeMap<String, Value>,
        start_time_unix_nanos: u64,
        end_time_unix_nanos: u64,
    ) {
        if self.level == TelemetryLevel::Off {
            return;
        }
        self.add_common_attributes(&mut attributes);
        let mut record = SpanRecord::of_frame(
            &Frame::child(),
            name,
            typed_attributes(attributes),
            start_time_unix_nanos,
            end_time_unix_nanos,
        );
        record.service_name = Some(span_components::component(name).to_string());
        record.scope_name = "skippy-serving";
        record.scope_version = env!("CARGO_PKG_VERSION");
        self.deliver(record);
    }

    /// Export the span `frame` identifies, with the events recorded on it.
    pub(crate) fn emit_frame_span(
        &self,
        frame: &Frame,
        name: &str,
        mut attributes: BTreeMap<String, Value>,
        start_time_unix_nanos: u64,
        end_time_unix_nanos: u64,
        links: Vec<SpanContext>,
    ) {
        let events = frame.take_events();
        if self.level == TelemetryLevel::Off {
            return;
        }
        self.add_common_attributes(&mut attributes);
        let mut record = SpanRecord::of_frame(
            frame,
            name,
            typed_attributes(attributes),
            start_time_unix_nanos,
            end_time_unix_nanos,
        );
        record.service_name = Some(span_components::component(name).to_string());
        record.scope_name = "skippy-serving";
        record.scope_version = env!("CARGO_PKG_VERSION");
        record.links = links;
        record.events = events;
        self.deliver(record);
    }

    pub(crate) fn emit_debug_frame_span(
        &self,
        frame: &Frame,
        name: &str,
        attributes: BTreeMap<String, Value>,
        start_time_unix_nanos: u64,
        end_time_unix_nanos: u64,
    ) {
        if self.level == TelemetryLevel::Debug {
            self.emit_frame_span(
                frame,
                name,
                attributes,
                start_time_unix_nanos,
                end_time_unix_nanos,
                Vec::new(),
            );
        } else {
            frame.take_events();
        }
    }

    /// Flush this handle's queued spans. Unloading a model calls this; the
    /// process span and the resource sampler keep running for the host.
    pub(crate) fn flush_queued(&self) {
        self.flush(FLUSH_TIMEOUT);
    }

    /// End the process span and flush queued spans. Only the first call in
    /// the process does anything; hosts call [`finish_process_telemetry`].
    pub fn finish_process(&self) {
        let process = trace_context::process();
        if self.level == TelemetryLevel::Off || !process.begin_finish() {
            return;
        }
        // Spans and GPU records still queued belong to calls that already ended.
        native_spans::emit_pending(self);
        gpu_commands::emit_pending(self);
        self.record_resources("shutdown");
        resource_metrics::finish();
        log_events::finish();
        let mut attributes = lifecycle_attrs(&self.config);
        attributes.insert("process.pid".to_string(), json!(std::process::id()));
        self.emit_frame_span(
            process.root(),
            "skippy.process",
            attributes,
            process.start_unix_nanos(),
            now_unix_nanos() as u64,
            Vec::new(),
        );
        self.flush(FLUSH_TIMEOUT);
    }

    /// Wait, bounded by `timeout` per sink, for queued spans to leave.
    fn flush(&self, timeout: Duration) {
        self.sinks.iter().for_each(|sink| sink.flush(timeout));
    }

    fn add_common_attributes(&self, attributes: &mut BTreeMap<String, Value>) {
        attributes
            .entry(attr::RUN_ID.to_string())
            .or_insert_with(|| json!(self.config.run_id));
        attributes
            .entry(attr::STAGE_ID.to_string())
            .or_insert_with(|| json!(self.config.stage_id));
        attributes.insert(
            metric::OTEL_DROPPED_EVENTS.to_string(),
            json!(self.stats.dropped.load(Ordering::Relaxed)),
        );
        attributes.insert(
            metric::OTEL_EXPORT_ERRORS.to_string(),
            json!(self.stats.export_errors.load(Ordering::Relaxed)),
        );
    }

    fn add_common_attr_values(&self, attributes: &mut BTreeMap<String, AttrValue>) {
        attributes
            .entry(attr::RUN_ID.to_string())
            .or_insert_with(|| AttrValue::Str(self.config.run_id.clone()));
        attributes
            .entry(attr::STAGE_ID.to_string())
            .or_insert_with(|| AttrValue::Str(self.config.stage_id.clone()));
        attributes.insert(
            metric::OTEL_DROPPED_EVENTS.to_string(),
            AttrValue::Int(
                i64::try_from(self.stats.dropped.load(Ordering::Relaxed)).unwrap_or(i64::MAX),
            ),
        );
        attributes.insert(
            metric::OTEL_EXPORT_ERRORS.to_string(),
            AttrValue::Int(
                i64::try_from(self.stats.export_errors.load(Ordering::Relaxed)).unwrap_or(i64::MAX),
            ),
        );
    }

    fn deliver(&self, record: SpanRecord) {
        self.sinks.iter().for_each(|sink| sink.record_span(&record));
        self.after_delivery();
    }

    /// Components that stop after the process span (the scheduler worker,
    /// say) end their spans during exit; deliver each one immediately
    /// because the process will not wait for the exporters.
    fn after_delivery(&self) {
        if trace_context::process().is_finished() {
            self.flush(LATE_SPAN_FLUSH_TIMEOUT);
        }
    }

    pub fn emit_debug(&self, name: &str, attributes: BTreeMap<String, Value>) {
        if self.level == TelemetryLevel::Debug {
            self.emit(name, attributes);
        }
    }

    pub fn emit_debug_span(
        &self,
        name: &str,
        attributes: BTreeMap<String, Value>,
        start_time_unix_nanos: u64,
        end_time_unix_nanos: u64,
    ) {
        if self.level == TelemetryLevel::Debug {
            self.emit_span(name, attributes, start_time_unix_nanos, end_time_unix_nanos);
        }
    }

    /// A debug span under `parent`, which may live on another thread.
    pub(crate) fn emit_debug_span_under(
        &self,
        parent: SpanContext,
        name: &str,
        mut attributes: BTreeMap<String, Value>,
        start_time_unix_nanos: u64,
        end_time_unix_nanos: u64,
    ) {
        if self.level != TelemetryLevel::Debug {
            return;
        }
        self.add_common_attributes(&mut attributes);
        let mut record = SpanRecord::of_frame(
            &Frame::under(parent),
            name,
            typed_attributes(attributes),
            start_time_unix_nanos,
            end_time_unix_nanos,
        );
        record.level = active_span::SpanLevel::Debug;
        record.service_name = Some(span_components::component(name).to_string());
        record.scope_name = "skippy-serving";
        record.scope_version = env!("CARGO_PKG_VERSION");
        self.deliver(record);
    }

    pub fn is_enabled(&self) -> bool {
        self.level != TelemetryLevel::Off
    }

    pub fn is_debug_enabled(&self) -> bool {
        self.level == TelemetryLevel::Debug
    }

    pub fn stats(&self) -> TelemetryStats {
        TelemetryStats {
            queued: self.stats.queued.load(Ordering::Relaxed),
            sent: self.stats.sent.load(Ordering::Relaxed),
            dropped: self.stats.dropped.load(Ordering::Relaxed),
            export_errors: self.stats.export_errors.load(Ordering::Relaxed),
        }
    }
}

#[cfg(all(test, feature = "trace"))]
impl Telemetry {
    /// Test-only: wire a `Telemetry` to an in-process capture receiver.
    ///
    /// Bypasses both the collector channel and the env-gated stderr sink so
    /// tests can assert exact emissions and level gating deterministically,
    /// without subprocess or stderr capture. The returned receiver yields
    /// [`CapturedEvent`]s in emission order; drain it with `try_recv`.
    pub(crate) fn captured(
        config: StageConfig,
        level: TelemetryLevel,
    ) -> (Self, std_mpsc::Receiver<CapturedEvent>) {
        let (sink, rx) = sink::CaptureSink::channel();
        (
            Self::with_sinks(
                vec![Arc::new(sink)],
                Arc::new(TelemetryCounters::default()),
                Arc::new(config),
                level,
            ),
            rx,
        )
    }
}

/// Test-only: the smallest stage config a captured `Telemetry` accepts.
#[cfg(all(test, feature = "trace"))]
pub(crate) fn capture_stage_config() -> StageConfig {
    serde_json::from_value(json!({
        "run_id": "run",
        "topology_id": "topology",
        "model_id": "org/model:Q4_K_M",
        "stage_id": "stage-0",
        "stage_index": 0,
        "layer_start": 0,
        "layer_end": 4,
        "load_mode": "runtime-slice",
        "execution_contract": "",
        "bind_addr": "127.0.0.1:0",
    }))
    .expect("minimal stage config for telemetry capture")
}

#[cfg(all(test, feature = "trace"))]
mod capture_tests {
    use super::{BTreeMap, Telemetry, TelemetryLevel, capture_stage_config as capture_config};
    use serde_json::json;

    #[test]
    fn captured_sink_reports_normal_events_with_common_attributes_at_summary_level() {
        let (telemetry, rx) = Telemetry::captured(capture_config(), TelemetryLevel::Summary);
        telemetry.emit("stage.test_normal", BTreeMap::new());
        telemetry.emit_debug("stage.test_debug", BTreeMap::new());

        let event = rx.try_recv().expect("normal-level event captured");
        assert_eq!(event.event, "stage.test_normal");
        assert_eq!(event.attributes["skippy.run_id"], json!("run"));
        assert_eq!(event.attributes["skippy.stage_id"], json!("stage-0"));
        assert!(rx.try_recv().is_err(), "debug-level event must not fire");
    }

    #[test]
    fn captured_sink_reports_debug_spans_only_at_debug_level() {
        let (telemetry, rx) = Telemetry::captured(capture_config(), TelemetryLevel::Debug);
        telemetry.emit_debug_span("stage.test_span", BTreeMap::new(), 1, 2);

        let event = rx.try_recv().expect("debug span captured at debug level");
        assert_eq!(event.event, "stage.test_span");
        assert_eq!(event.start_time_unix_nanos, 1);
        assert_eq!(event.end_time_unix_nanos, 2);
        assert!(rx.try_recv().is_err());
    }

    #[test]
    fn captured_sink_emits_nothing_at_off_level() {
        let (telemetry, rx) = Telemetry::captured(capture_config(), TelemetryLevel::Off);
        telemetry.emit("stage.test_normal", BTreeMap::new());
        telemetry.emit_debug("stage.test_debug", BTreeMap::new());

        assert!(rx.try_recv().is_err(), "off level must suppress everything");
    }
}

pub fn lifecycle_attrs(config: &StageConfig) -> BTreeMap<String, Value> {
    BTreeMap::from([
        (attr::RUN_ID.to_string(), json!(config.run_id)),
        (attr::MODEL_ID.to_string(), json!(config.model_id)),
        (attr::TOPOLOGY_ID.to_string(), json!(config.topology_id)),
        (attr::STAGE_ID.to_string(), json!(config.stage_id)),
        (attr::STAGE_INDEX.to_string(), json!(config.stage_index)),
        (attr::LAYER_START.to_string(), json!(config.layer_start)),
        (attr::LAYER_END.to_string(), json!(config.layer_end)),
        (
            attr::LOAD_MODE.to_string(),
            serde_json::to_value(&config.load_mode).unwrap_or(Value::Null),
        ),
    ])
}

pub fn now_unix_nanos() -> i64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .expect("system clock before Unix epoch")
        .as_nanos() as i64
}

#[cfg(all(test, feature = "trace"))]
mod tests {
    use super::{TelemetryLevel, effective_level};
    #[test]
    fn stderr_sink_raises_an_off_level_so_events_are_emitted() {
        assert_eq!(
            effective_level(TelemetryLevel::Off, true, false),
            TelemetryLevel::Debug
        );
    }

    #[test]
    fn mooncake_sink_raises_off_only_to_summary() {
        assert_eq!(
            effective_level(TelemetryLevel::Off, false, true),
            TelemetryLevel::Summary
        );
        assert_eq!(
            effective_level(TelemetryLevel::Off, true, true),
            TelemetryLevel::Debug
        );
    }

    #[test]
    fn stderr_sink_never_lowers_a_configured_level() {
        assert_eq!(
            effective_level(TelemetryLevel::Summary, true, false),
            TelemetryLevel::Summary
        );
        assert_eq!(
            effective_level(TelemetryLevel::Debug, true, true),
            TelemetryLevel::Debug
        );
    }

    #[test]
    fn level_is_untouched_without_local_sinks() {
        assert_eq!(
            effective_level(TelemetryLevel::Off, false, false),
            TelemetryLevel::Off
        );
        assert_eq!(
            effective_level(TelemetryLevel::Summary, false, false),
            TelemetryLevel::Summary
        );
    }

    #[test]
    fn extra_trace_sinks_receive_spans_when_enabled_and_stay_silent_when_off() {
        let (sink, rx) = super::sink::CaptureSink::channel();
        let enabled = super::Telemetry::new_with_options(
            super::TelemetryOptions {
                metrics_otlp_grpc: None,
                metrics_otlp_http: None,
                extra_trace_sinks: vec![std::sync::Arc::new(sink)],
            },
            16,
            super::capture_stage_config(),
            TelemetryLevel::Summary,
        );
        enabled.emit("stage.extra_sink_probe", Default::default());
        let event = rx.try_recv().expect("injected sink receives summary span");
        assert_eq!(event.event, "stage.extra_sink_probe");

        let (off_sink, off_rx) = super::sink::CaptureSink::channel();
        let disabled = super::Telemetry::new_with_options(
            super::TelemetryOptions {
                metrics_otlp_grpc: None,
                metrics_otlp_http: None,
                extra_trace_sinks: vec![std::sync::Arc::new(off_sink)],
            },
            16,
            super::capture_stage_config(),
            TelemetryLevel::Off,
        );
        disabled.emit("stage.extra_sink_probe", Default::default());
        assert!(off_rx.try_recv().is_err());
    }
}
