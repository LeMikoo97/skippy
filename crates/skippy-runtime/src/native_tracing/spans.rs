//! Native spans: the phases of host work inside a native call.
//!
//! `skippy::TraceCollector` copies each finished span into a bounded lock-free
//! ring on the thread that did the work; consumers drain them here.

use super::{collector, intern_static_str, unix_nanos};

/// Spans the underlying collector holds before it starts dropping.
pub const NATIVE_SPAN_RING_CAPACITY: usize = 8192;

const DRAIN_BATCH: usize = 512;

/// One finished phase of native work. Times are Unix nanoseconds.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct NativeSpan {
    /// Process-unique; has [`skippy::NATIVE_SPAN_ID_BIT`] set.
    pub id: u64,
    /// The enclosing native span ([`is_native_span_id`]), else the trace tag
    /// of the thread that did the work, else 0.
    pub parent: u64,
    /// Dotted name such as `"llama.graph_compute"`.
    pub name: &'static str,
    /// What the span worked on, such as a Metal pipeline name.
    pub detail: Option<Box<str>>,
    pub start_unix_nanos: u64,
    pub end_unix_nanos: u64,
    /// One measured quantity, such as `("tokens", 4)`.
    pub value: Option<(&'static str, i64)>,
}

/// Whether `id` names a native span rather than a caller's trace tag.
pub fn is_native_span_id(id: u64) -> bool {
    id & skippy::NATIVE_SPAN_ID_BIT != 0
}

fn span_from_record(record: skippy::NativeSpanRecord) -> NativeSpan {
    let detail = (!record.detail.is_empty()).then(|| record.detail.into_boxed_str());
    let value = (!record.value_name.is_empty())
        .then(|| (intern_static_str(&record.value_name, "value"), record.value));
    NativeSpan {
        id: record.id,
        parent: record.parent,
        name: intern_static_str(&record.name, "native"),
        detail,
        start_unix_nanos: unix_nanos(record.start_unix_ns),
        end_unix_nanos: unix_nanos(record.end_unix_ns),
        value,
    }
}

/// Spans lost to a full ring since tracing started.
pub fn dropped_native_spans() -> u64 {
    collector().map_or(0, skippy::TraceCollector::dropped_spans)
}

/// Hand every pending span to `consume`, in the order they ended.
pub fn drain_native_spans(mut consume: impl FnMut(NativeSpan)) {
    let Some(collector) = collector() else {
        return;
    };
    while let Ok(drained) = collector.drain_spans(DRAIN_BATCH) {
        if drained.spans.is_empty() {
            break;
        }
        let count = drained.spans.len();
        for record in drained.spans {
            consume(span_from_record(record));
        }
        if count < DRAIN_BATCH {
            break;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use skippy::{NATIVE_SPAN_ABI_VERSION, NATIVE_SPAN_ID_BIT, NativeSpanRecord, TraceCollector};

    fn raw_record(id: u64, detail: &str) -> NativeSpanRecord {
        NativeSpanRecord {
            abi_version: NATIVE_SPAN_ABI_VERSION,
            id: id | NATIVE_SPAN_ID_BIT,
            parent: 41,
            name: "llama.graph_build".to_owned(),
            detail: detail.to_owned(),
            start_unix_ns: 1_000,
            end_unix_ns: 4_000,
            value_name: "nodes".to_owned(),
            value: 1_234,
            name_truncated: false,
            detail_truncated: false,
            value_name_truncated: false,
        }
    }

    #[test]
    fn delivered_spans_keep_their_identity_detail_and_value() {
        let collector = TraceCollector::new().unwrap();
        let record = raw_record(0x5a, "kernel_mul_mv_q4_K_f32");
        assert!(collector.record_span(&record).unwrap());

        let drained = collector
            .drain_spans(64)
            .unwrap()
            .spans
            .into_iter()
            .map(span_from_record)
            .collect::<Vec<_>>();
        assert_eq!(drained.len(), 1);
        let span = &drained[0];
        assert_eq!(span.id, 0x5a | NATIVE_SPAN_ID_BIT);
        assert_eq!(span.name, "llama.graph_build");
        assert_eq!(span.parent, 41);
        assert_eq!(span.detail.as_deref(), Some("kernel_mul_mv_q4_K_f32"));
        assert_eq!(span.value, Some(("nodes", 1_234)));
        assert_eq!((span.start_unix_nanos, span.end_unix_nanos), (1_000, 4_000));
    }

    #[test]
    fn empty_detail_and_value_name_map_to_none_and_negative_times_clamp() {
        let mut record = raw_record(0x6b, "");
        record.value_name.clear();
        record.start_unix_ns = -5;
        let span = span_from_record(record);
        assert_eq!(span.detail, None);
        assert_eq!(span.value, None);
        assert_eq!(span.start_unix_nanos, 0);
    }

    #[test]
    fn span_ids_are_told_apart_from_caller_tags() {
        assert!(is_native_span_id(NATIVE_SPAN_ID_BIT | 7));
        assert!(!is_native_span_id(7));
    }
}
