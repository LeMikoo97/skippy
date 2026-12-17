//! Encoding of Skippy telemetry records as OTLP trace messages.

use std::collections::BTreeMap;

use opentelemetry_proto::tonic::{
    common::v1::{InstrumentationScope, KeyValue},
    resource::v1::Resource,
    trace::v1::{ResourceSpans, ScopeSpans, Span},
};
use serde_json::Value;
use skippy_protocol::StageConfig;
use skippy_trace::{
    AttrValue,
    sinks::otlp_encoding::{encode_span, key_values as typed_key_values},
};

use super::{
    TelemetryCounters, resource_attrs::resource_attrs, sink::SpanRecord, span_components::component,
};

/// One stage's spans, one resource per system component (see
/// [`super::span_components`]), so viewers that colour by service tell the
/// parts apart; the spans keep one trace.
pub(super) fn resource_spans_by_component(
    config: &StageConfig,
    spans: Vec<Span>,
) -> Vec<ResourceSpans> {
    let mut groups: BTreeMap<&'static str, Vec<Span>> = BTreeMap::new();
    for span in spans {
        groups.entry(component(&span.name)).or_default().push(span);
    }
    groups
        .into_iter()
        .map(|(service, spans)| resource_spans(config, service, spans))
        .collect()
}

/// Spans of one stage and component under their resource and the serving
/// instrumentation scope.
fn resource_spans(config: &StageConfig, service: &str, spans: Vec<Span>) -> ResourceSpans {
    let attributes = resource_attrs(config, service);
    ResourceSpans {
        resource: Some(Resource {
            attributes: key_values(attributes),
            dropped_attributes_count: 0,
            entity_refs: vec![],
        }),
        scope_spans: vec![ScopeSpans {
            scope: Some(InstrumentationScope {
                name: "skippy-serving".to_string(),
                version: env!("CARGO_PKG_VERSION").to_string(),
                attributes: vec![],
                dropped_attributes_count: 0,
            }),
            spans,
            schema_url: String::new(),
        }],
        schema_url: String::new(),
    }
}

pub(super) fn event_to_span(event: &SpanRecord, stats: &TelemetryCounters) -> Span {
    encode_span(event, stats)
}

pub(super) fn key_values(attributes: BTreeMap<String, Value>) -> Vec<KeyValue> {
    let typed = attributes
        .into_iter()
        .map(|(key, value)| (key, AttrValue::from_json(value)))
        .collect();
    typed_key_values(typed)
}

#[cfg(test)]
mod tests {
    use opentelemetry_proto::tonic::trace::v1::status::StatusCode;

    use super::*;
    use crate::telemetry::{sink::SpanStatus, trace_context::Frame};

    #[test]
    fn a_failed_span_exports_error_status() {
        let mut record =
            SpanRecord::of_frame(&Frame::child(), "stage.request", BTreeMap::new(), 1, 2);
        let counters = TelemetryCounters::default();
        assert_eq!(event_to_span(&record, &counters).status, None);

        record.status = SpanStatus::Error;
        let status = event_to_span(&record, &counters).status;
        assert_eq!(
            status.map(|status| status.code),
            Some(StatusCode::Error as i32)
        );
    }
}
