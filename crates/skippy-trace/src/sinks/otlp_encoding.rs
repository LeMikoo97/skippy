//! OTLP protobuf encoding for typed [`SpanRecord`]s.

use std::{collections::BTreeMap, sync::atomic::Ordering};

use opentelemetry_proto::tonic::{
    collector::trace::v1::ExportTraceServiceRequest,
    common::v1::{AnyValue, ArrayValue, InstrumentationScope, KeyValue, KeyValueList, any_value},
    resource::v1::Resource,
    trace::v1::{ResourceSpans, ScopeSpans, Span, Status, span, status::StatusCode},
};

use crate::{
    genai::{AttrValue, semconv_attributes},
    sink::{SpanKind, SpanRecord, SpanStatus},
    tracer::{ResourceConfig, TelemetryCounters},
};

/// Callback allowing hosts (such as Skippy) to map span names to component
/// resource attributes while sharing one OTLP encoder.
pub type ResourceResolver =
    dyn Fn(&SpanRecord) -> (String, BTreeMap<String, AttrValue>) + Send + Sync;

pub fn default_resource_resolver(
    base: &ResourceConfig,
    record: &SpanRecord,
) -> (String, BTreeMap<String, AttrValue>) {
    let service = record
        .service_name
        .clone()
        .unwrap_or_else(|| base.service_name.clone());
    let mut attrs = base.attributes.clone();
    attrs.insert("service.name".to_string(), AttrValue::Str(service.clone()));
    if let Some(ns) = base.service_namespace.as_ref() {
        attrs.insert("service.namespace".to_string(), AttrValue::Str(ns.clone()));
    }
    if let Some(ver) = base.service_version.as_ref() {
        attrs.insert("service.version".to_string(), AttrValue::Str(ver.clone()));
    }
    (service, attrs)
}

type ResourceGroupKey = (String, &'static str, &'static str);
type ResourceGroupValue = (BTreeMap<String, AttrValue>, Vec<Span>);

pub fn encode_export_request(
    records: &[SpanRecord],
    stats: &TelemetryCounters,
    resolver: &ResourceResolver,
) -> ExportTraceServiceRequest {
    let mut grouped: BTreeMap<ResourceGroupKey, ResourceGroupValue> = BTreeMap::new();
    for record in records {
        let (service, res_attrs) = resolver(record);
        let span = encode_span(record, stats);
        let key = (service, record.scope_name, record.scope_version);
        grouped
            .entry(key)
            .or_insert_with(|| (res_attrs, Vec::new()))
            .1
            .push(span);
    }

    let resource_spans = grouped
        .into_iter()
        .map(
            |((_, scope_name, scope_version), (res_attrs, spans))| ResourceSpans {
                resource: Some(Resource {
                    attributes: key_values(res_attrs),
                    dropped_attributes_count: 0,
                    entity_refs: vec![],
                }),
                scope_spans: vec![ScopeSpans {
                    scope: Some(InstrumentationScope {
                        name: scope_name.to_string(),
                        version: scope_version.to_string(),
                        attributes: vec![],
                        dropped_attributes_count: 0,
                    }),
                    spans,
                    schema_url: String::new(),
                }],
                schema_url: String::new(),
            },
        )
        .collect();

    ExportTraceServiceRequest { resource_spans }
}

pub fn encode_span(record: &SpanRecord, stats: &TelemetryCounters) -> Span {
    let mut attributes = semconv_attributes(&record.payload);
    attributes.extend(record.attributes.clone());
    attributes.insert(
        "skippy.otel_dropped_events".to_string(),
        AttrValue::Int(i64::try_from(stats.dropped.load(Ordering::Relaxed)).unwrap_or(i64::MAX)),
    );
    attributes.insert(
        "skippy.otel_export_errors".to_string(),
        AttrValue::Int(
            i64::try_from(stats.export_errors.load(Ordering::Relaxed)).unwrap_or(i64::MAX),
        ),
    );
    encode_span_with_attrs(record, attributes)
}

pub(crate) fn encode_span_with_attrs(
    record: &SpanRecord,
    attributes: BTreeMap<String, AttrValue>,
) -> Span {
    Span {
        trace_id: record.context.trace_id.as_bytes().to_vec(),
        span_id: record.context.span_id.as_bytes().to_vec(),
        trace_state: record
            .context
            .trace_state
            .as_ref()
            .map(|state| state.as_str().to_string())
            .unwrap_or_default(),
        parent_span_id: record
            .parent
            .map(|parent| parent.as_bytes().to_vec())
            .unwrap_or_default(),
        flags: u32::from(record.context.trace_flags.as_u8()),
        name: record.name.clone(),
        kind: otlp_span_kind(record.kind) as i32,
        start_time_unix_nano: record.start_time_unix_nanos,
        end_time_unix_nano: record.end_time_unix_nanos,
        attributes: key_values(attributes),
        dropped_attributes_count: 0,
        events: record
            .events
            .iter()
            .map(|recorded| span::Event {
                time_unix_nano: recorded.time_unix_nanos,
                name: recorded.name.clone(),
                attributes: key_values(recorded.attributes.clone()),
                dropped_attributes_count: 0,
            })
            .collect(),
        dropped_events_count: 0,
        links: record
            .links
            .iter()
            .map(|linked| span::Link {
                trace_id: linked.trace_id.as_bytes().to_vec(),
                span_id: linked.span_id.as_bytes().to_vec(),
                trace_state: linked
                    .trace_state
                    .as_ref()
                    .map(|state| state.as_str().to_string())
                    .unwrap_or_default(),
                attributes: vec![],
                dropped_attributes_count: 0,
                flags: u32::from(linked.trace_flags.as_u8()),
            })
            .collect(),
        dropped_links_count: 0,
        status: otlp_status(record.status),
    }
}

fn otlp_span_kind(kind: SpanKind) -> span::SpanKind {
    match kind {
        SpanKind::Internal => span::SpanKind::Internal,
        SpanKind::Server => span::SpanKind::Server,
        SpanKind::Client => span::SpanKind::Client,
        SpanKind::Producer => span::SpanKind::Producer,
        SpanKind::Consumer => span::SpanKind::Consumer,
    }
}

fn otlp_status(status: SpanStatus) -> Option<Status> {
    match status {
        SpanStatus::Unset => None,
        SpanStatus::Ok => Some(Status {
            message: String::new(),
            code: StatusCode::Ok as i32,
        }),
        SpanStatus::Error => Some(Status {
            message: String::new(),
            code: StatusCode::Error as i32,
        }),
    }
}

pub fn key_values(attributes: BTreeMap<String, AttrValue>) -> Vec<KeyValue> {
    attributes
        .into_iter()
        .map(|(key, value)| KeyValue {
            key,
            value: Some(attr_to_any_value(value)),
            ..Default::default()
        })
        .collect()
}

pub fn attr_to_any_value(value: AttrValue) -> AnyValue {
    let inner = match value {
        AttrValue::Str(v) => any_value::Value::StringValue(v),
        AttrValue::Int(v) => any_value::Value::IntValue(v),
        AttrValue::Float(v) => any_value::Value::DoubleValue(v),
        AttrValue::Bool(v) => any_value::Value::BoolValue(v),
        AttrValue::StrList(items) => any_value::Value::ArrayValue(ArrayValue {
            values: items
                .into_iter()
                .map(|item| AnyValue {
                    value: Some(any_value::Value::StringValue(item)),
                })
                .collect(),
        }),
        AttrValue::List(items) => any_value::Value::ArrayValue(ArrayValue {
            values: items.into_iter().map(attr_to_any_value).collect(),
        }),
        AttrValue::Map(map) => any_value::Value::KvlistValue(KeyValueList {
            values: key_values(map),
        }),
    };
    AnyValue { value: Some(inner) }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn list_map_and_null_round_trip_through_otlp_any_value() {
        let map_attr = AttrValue::from_json(json!({
            "alpha": 1,
            "beta": ["x", 2, null]
        }));
        let encoded = attr_to_any_value(map_attr);
        let Some(any_value::Value::KvlistValue(kv)) = encoded.value else {
            panic!("expected kvlistValue");
        };
        assert_eq!(kv.values.len(), 2);
        assert_eq!(kv.values[0].key, "alpha");
        assert_eq!(
            kv.values[0].value,
            Some(AnyValue {
                value: Some(any_value::Value::IntValue(1))
            })
        );
        assert_eq!(kv.values[1].key, "beta");
        let Some(any_value::Value::ArrayValue(arr)) =
            kv.values[1].value.as_ref().and_then(|v| v.value.as_ref())
        else {
            panic!("expected arrayValue");
        };
        assert_eq!(
            arr.values,
            vec![
                AnyValue {
                    value: Some(any_value::Value::StringValue("x".to_string()))
                },
                AnyValue {
                    value: Some(any_value::Value::IntValue(2))
                },
                AnyValue {
                    value: Some(any_value::Value::StringValue(String::new()))
                },
            ]
        );
    }
}
