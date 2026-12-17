//! Generalised Tracy profiler sink with fiber lanes, typed zone colors,
//! GenAI/resource zone text, GPU zones, and gauge plots.

use std::{
    collections::{BTreeMap, HashMap},
    env,
    ffi::{CStr, CString},
    sync::Mutex,
    thread::{self, ThreadId},
    time::Duration,
};

use tracy_client::{Client, GpuContext, GpuContextType, PlotName, sys};

use crate::{
    context::{Frame, SpanEvent, now_unix_nanos},
    genai::{AttrValue, SpanPayload},
    sink::{LanePolicy, OpenSpan, SpanRecord, SpanStart, TraceSink},
    w3c::SpanId,
};

const ENV: &str = "SKIPPY_TELEMETRY_TRACY";
const RESOURCES_EVENT: &str = "skippy.resources";
const RESOURCES_PREFIX: &str = "skippy.resources.";
const KV_CELLS: &str = "skippy.kv.used_cells";
const SPAN_WINDOW_PREFIX: &str = "skippy.span.";
const GPU_EXECUTE_SUFFIX: &str = ".execute";

pub fn tracy_enabled() -> bool {
    tracy_enabled_from_value(env::var(ENV).ok().as_deref())
}

pub fn tracy_enabled_from_value(value: Option<&str>) -> bool {
    value.is_some_and(|value| {
        !matches!(
            value.trim().to_ascii_lowercase().as_str(),
            "" | "0" | "false" | "no" | "off"
        )
    })
}

#[derive(Clone, Copy)]
struct Lane(&'static CStr);

impl Lane {
    fn named(name: String) -> Self {
        Self(Box::leak(
            CString::new(name).unwrap_or_default().into_boxed_c_str(),
        ))
    }

    fn resume(self, act: impl FnOnce()) {
        // SAFETY: the name outlives the process; enter and leave pair on this thread.
        unsafe { sys::___tracy_fiber_enter(self.0.as_ptr()) };
        act();
        unsafe { sys::___tracy_fiber_leave() };
    }
}

#[derive(Default)]
struct Lanes {
    by_span: HashMap<SpanId, Lane>,
    by_thread: HashMap<ThreadId, Lane>,
    free_requests: Vec<Lane>,
    requests_made: usize,
}

impl Lanes {
    fn assign(&mut self, span: &SpanStart) -> (Lane, bool) {
        let parent_lane = span
            .parent
            .and_then(|parent| self.by_span.get(&parent).copied());
        let (lane, owns_request_lane) = match parent_lane {
            Some(lane) => (lane, false),
            None if span.lane_policy == LanePolicy::RequestRoot => (self.request_lane(), true),
            None => (self.thread_lane(), false),
        };
        self.by_span.insert(span.context.span_id, lane);
        (lane, owns_request_lane)
    }

    fn request_lane(&mut self) -> Lane {
        self.free_requests.pop().unwrap_or_else(|| {
            let lane = Lane::named(format!("request-{}", self.requests_made));
            self.requests_made += 1;
            lane
        })
    }

    fn thread_lane(&mut self) -> Lane {
        let thread = thread::current();
        *self.by_thread.entry(thread.id()).or_insert_with(|| {
            Lane::named(format!(
                "{} {:?}",
                thread.name().unwrap_or("thread"),
                thread.id()
            ))
        })
    }

    fn release(&mut self, span_id: SpanId, owns_request_lane: bool) {
        if let Some(lane) = self.by_span.remove(&span_id)
            && owns_request_lane
        {
            self.free_requests.push(lane);
        }
    }
}

struct Open {
    zone: sys::___tracy_c_zone_context,
    lane: Lane,
    span_id: SpanId,
    owns_request_lane: bool,
}

pub struct TracySink {
    client: Client,
    lanes: Mutex<Lanes>,
    plots: Mutex<HashMap<String, PlotName>>,
    gpu: Option<GpuContext>,
}

impl TracySink {
    pub fn enabled() -> Option<Self> {
        tracy_enabled().then(Self::start)
    }

    pub fn start() -> Self {
        let client = Client::start();
        let gpu = client
            .clone()
            .new_gpu_context(
                Some("metal"),
                GpuContextType::Invalid,
                now_unix_nanos(),
                1.0,
            )
            .ok();
        Self {
            client,
            lanes: Mutex::new(Lanes::default()),
            plots: Mutex::new(HashMap::new()),
            gpu,
        }
    }

    fn lanes(&self) -> std::sync::MutexGuard<'_, Lanes> {
        self.lanes
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
    }

    fn zone_begin(name: &str) -> sys::___tracy_c_zone_context {
        // SAFETY: Tracy copies the location strings; the zone is active (1).
        unsafe {
            let location = sys::___tracy_alloc_srcloc_name(
                0,
                c"".as_ptr(),
                0,
                name.as_ptr().cast(),
                name.len(),
                name.as_ptr().cast(),
                name.len(),
                0,
            );
            sys::___tracy_emit_zone_begin_alloc(location, 1)
        }
    }

    fn zone_end(zone: sys::___tracy_c_zone_context) {
        // SAFETY: `zone` came from `zone_begin` and ends once, on its lane.
        unsafe { sys::___tracy_emit_zone_end(zone) };
    }

    fn zone_text(zone: sys::___tracy_c_zone_context, text: &str) {
        // SAFETY: Tracy copies the text; the zone is still open on its lane.
        unsafe { sys::___tracy_emit_zone_text(zone, text.as_ptr().cast(), text.len()) };
    }

    fn zone_color(zone: sys::___tracy_c_zone_context, color: u32) {
        // SAFETY: `zone` is open on its lane.
        unsafe { sys::___tracy_emit_zone_color(zone, color) };
    }

    fn close(&self, open: OpenSpan, span: &SpanRecord) {
        let Some(open) = open.take::<Open>() else {
            return;
        };
        let text = span_zone_text(span);
        let color = payload_color(&span.payload);
        open.lane.resume(|| {
            if let Some(color) = color {
                Self::zone_color(open.zone, color);
            }
            if let Some(text) = text.as_deref() {
                Self::zone_text(open.zone, text);
            }
            Self::zone_end(open.zone);
        });
        self.lanes().release(open.span_id, open.owns_request_lane);
    }

    fn plot(&self, name: &str, value: f64) {
        let plot = *self
            .plots
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .entry(name.to_string())
            .or_insert_with(|| PlotName::new_leak(name.to_string()));
        self.client.plot(plot, value);
    }

    fn plot_numbers(&self, prefix: &str, attributes: &BTreeMap<String, AttrValue>) {
        attributes
            .iter()
            .filter_map(|(key, value)| {
                let name = key.strip_prefix(prefix)?;
                let num = match value {
                    AttrValue::Float(v) => Some(*v),
                    AttrValue::Int(v) => Some(*v as f64),
                    _ => None,
                }?;
                Some((name, num))
            })
            .for_each(|(name, value)| self.plot(name, value));
    }

    fn gpu_zone(&self, span: &SpanRecord) {
        let Some(gpu) = self.gpu.as_ref() else {
            return;
        };
        let Ok(mut zone) = gpu.span_alloc(&span.name, "", "", 0) else {
            return;
        };
        zone.end_zone();
        zone.upload_timestamp_start(span.start_time_unix_nanos as i64);
        zone.upload_timestamp_end(span.end_time_unix_nanos as i64);
    }
}

impl TraceSink for TracySink {
    fn create_span_with(&self, span: &SpanStart) -> OpenSpan {
        let (lane, owns_request_lane) = self.lanes().assign(span);
        let mut zone = None;
        lane.resume(|| zone = Some(Self::zone_begin(&span.name)));
        zone.map_or(OpenSpan::NONE, |zone| {
            OpenSpan::keep(Open {
                zone,
                lane,
                span_id: span.context.span_id,
                owns_request_lane,
            })
        })
    }

    fn end_span(&self, open: OpenSpan, span: &SpanRecord) {
        self.close(open, span);
        if let Some(cells) = span.attributes.get(KV_CELLS).and_then(attr_f64) {
            self.plot("kv.used_cells", cells);
        }
    }

    fn discard_span(&self, open: OpenSpan) {
        if let Some(open) = open.take::<Open>() {
            open.lane.resume(|| Self::zone_end(open.zone));
            self.lanes().release(open.span_id, open.owns_request_lane);
        }
    }

    fn record_span(&self, span: &SpanRecord) {
        if matches!(span.payload, SpanPayload::GpuCommand(_))
            || span.name.ends_with(GPU_EXECUTE_SUFFIX)
        {
            self.gpu_zone(span);
        }
    }

    fn record_event(&self, event: &SpanEvent, _: &Frame) {
        if event.name == RESOURCES_EVENT {
            self.plot_numbers(RESOURCES_PREFIX, &event.attributes);
        } else {
            self.client.message(&event.name, 0);
        }
    }

    #[cfg(feature = "otlp-proto")]
    fn record_metrics(&self, metrics: &[opentelemetry_proto::tonic::metrics::v1::Metric]) {
        metrics
            .iter()
            .flat_map(|metric| {
                gauge_points(metric)
                    .map(move |(series, value)| (plot_name(&metric.name, &series), value))
            })
            .for_each(|(name, value)| self.plot(&name, value));
    }

    fn folds_events_into_spans(&self) -> bool {
        false
    }

    fn flush(&self, _: Duration) {}
}

fn attr_f64(value: &AttrValue) -> Option<f64> {
    match value {
        AttrValue::Float(v) => Some(*v),
        AttrValue::Int(v) => Some(*v as f64),
        _ => None,
    }
}

fn payload_color(payload: &SpanPayload) -> Option<u32> {
    match payload {
        SpanPayload::GenAiInvokeAgent(_) => Some(0x002E_7D32),
        SpanPayload::GenAiChat(_) | SpanPayload::GenAiTextCompletion(_) => Some(0x0015_65C0),
        SpanPayload::GenAiExecuteTool(_) => Some(0x00EF_6C00),
        SpanPayload::ClientOperation(_) => Some(0x0000_838F),
        SpanPayload::MeshHop(_) => Some(0x006A_1B9A),
        SpanPayload::InferenceStage(_) => Some(0x0045_5A64),
        SpanPayload::NativeCall(_) => Some(0x00AD_1457),
        SpanPayload::GpuCommand(_) => Some(0x00C6_2828),
        SpanPayload::GenAiEmbeddings(_)
        | SpanPayload::GenAiRerank(_)
        | SpanPayload::ProcessRoot
        | SpanPayload::Custom => None,
    }
}

fn span_zone_text(span: &SpanRecord) -> Option<String> {
    let mut parts = Vec::new();
    match &span.payload {
        SpanPayload::GenAiChat(spec) => {
            if let Some(usage) = spec.outcome.as_ref().and_then(|outcome| outcome.usage) {
                parts.push(format!(
                    "in={} out={}",
                    usage.input_tokens, usage.output_tokens
                ));
            }
        }
        SpanPayload::GenAiTextCompletion(spec) => {
            if let Some(usage) = spec.outcome.as_ref().and_then(|outcome| outcome.usage) {
                parts.push(format!(
                    "in={} out={}",
                    usage.input_tokens, usage.output_tokens
                ));
            }
        }
        _ => {}
    }
    for (key, value) in &span.attributes {
        if let Some(name) = key.strip_prefix(SPAN_WINDOW_PREFIX)
            && let Some(number) = attr_f64(value)
        {
            parts.push(format!("{name} {number:.2}"));
        }
    }
    if span.lane_policy == LanePolicy::RequestRoot {
        parts.push(format!("trace={}", span.context.trace_id.to_hex()));
    }
    (!parts.is_empty()).then(|| parts.join("  "))
}

#[cfg(feature = "otlp-proto")]
fn gauge_points(
    metric: &opentelemetry_proto::tonic::metrics::v1::Metric,
) -> impl Iterator<Item = (Vec<String>, f64)> + '_ {
    use opentelemetry_proto::tonic::metrics::v1::{metric, number_data_point};

    let points = match metric.data.as_ref() {
        Some(metric::Data::Gauge(gauge)) => gauge.data_points.as_slice(),
        _ => &[],
    };
    points.iter().filter_map(|point| {
        let value = match point.value.as_ref()? {
            number_data_point::Value::AsDouble(value) => *value,
            number_data_point::Value::AsInt(value) => *value as f64,
        };
        let series = point
            .attributes
            .iter()
            .map(|attribute| {
                let value = attribute
                    .value
                    .as_ref()
                    .and_then(|value| value.value.as_ref())
                    .map_or_else(String::new, |value| match value {
                        opentelemetry_proto::tonic::common::v1::any_value::Value::StringValue(
                            text,
                        ) => text.clone(),
                        other => format!("{other:?}"),
                    });
                format!("{}={value}", attribute.key)
            })
            .collect();
        Some((series, value))
    })
}

#[cfg(feature = "otlp-proto")]
fn plot_name(metric: &str, series: &[String]) -> String {
    if series.is_empty() {
        metric.to_string()
    } else {
        format!("{metric}{{{}}}", series.join(","))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::w3c::{SpanContext, TraceFlags, TraceId};
    use std::num::NonZeroU64;

    fn start(name: &str, id: u64, parent: Option<u64>, policy: LanePolicy) -> SpanStart {
        let trace_id = TraceId::new_random();
        let span_id = SpanId::from_nonzero_u64(NonZeroU64::new(id).unwrap());
        let parent_id = parent.map(|p| SpanId::from_nonzero_u64(NonZeroU64::new(p).unwrap()));
        SpanStart {
            name: name.to_string(),
            level: crate::sink::SpanLevel::Summary,
            kind: crate::sink::SpanKind::Internal,
            lane_policy: policy,
            is_genai_client: false,
            context: SpanContext::new(trace_id, span_id, TraceFlags::SAMPLED),
            parent: parent_id,
            start_time_unix_nanos: 1,
        }
    }

    #[test]
    fn request_root_policy_assigns_and_reuses_lanes_for_any_root_span() {
        let mut lanes = Lanes::default();
        let (root, root_owns) = lanes.assign(&start(
            "invoke_agent assistant",
            1,
            None,
            LanePolicy::RequestRoot,
        ));
        let (child, child_owns) = lanes.assign(&start(
            "stage.openai_http_request",
            2,
            Some(1),
            LanePolicy::RequestRoot,
        ));
        let (worker, worker_owns) =
            lanes.assign(&start("stage.scheduler", 3, None, LanePolicy::Inherit));
        assert!(root_owns);
        assert!(!child_owns);
        assert!(!worker_owns);
        assert!(std::ptr::eq(root.0, child.0));
        assert!(!std::ptr::eq(root.0, worker.0));
        assert_eq!(lanes.requests_made, 1);

        lanes.release(
            SpanId::from_nonzero_u64(NonZeroU64::new(2).unwrap()),
            child_owns,
        );
        assert!(lanes.free_requests.is_empty());

        lanes.release(
            SpanId::from_nonzero_u64(NonZeroU64::new(1).unwrap()),
            root_owns,
        );
        assert_eq!(lanes.free_requests.len(), 1);
        let (next, next_owns) = lanes.assign(&start(
            "stage.openai_http_request",
            4,
            None,
            LanePolicy::RequestRoot,
        ));
        assert!(next_owns);
        assert!(std::ptr::eq(root.0, next.0));
    }
}
