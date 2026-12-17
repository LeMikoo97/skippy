//! Native spans as debug spans: the phases of host work inside each native
//! call (llama graph build, encode, synchronize, sampling, Metal library and
//! pipeline compilation), so a native call's span has no unexplained time.
//!
//! Each runtime id maps to a stable process-specific span id, so children
//! that end and arrive first can already name their parent. A span with no
//! native parent sits under the call whose tag it carries, or under the
//! process root when it ran before anything was tagged.

use std::{
    collections::{BTreeMap, HashMap},
    num::NonZeroU64,
    sync::LazyLock,
};

use serde_json::{Value, json};
use skippy_runtime::native_tracing::spans::{NativeSpan, drain_native_spans, is_native_span_id};

use super::{
    Telemetry,
    log_events::{self, BufferAllocated, GraphReserved, PipelineCompiled},
    trace_context::{self, Frame, SpanContext, SpanId},
};

const MAX_ANCESTOR_HOPS: usize = 64;

/// The native ABI reserves the high bit for llama.cpp's process-local counters.
fn random_caller_tag() -> NonZeroU64 {
    loop {
        let tag = SpanId::new_random().to_nonzero_u64();
        if !is_native_span_id(tag.get()) {
            return tag;
        }
    }
}

pub(super) fn call_frame() -> Frame {
    let parent = trace_context::current_frame_or_root();
    loop {
        let tag = random_caller_tag();
        if tag.get() != parent.tag() {
            return Frame::tagged_under(parent.context().clone(), tag);
        }
    }
}

/// XOR only the low 63 bits of native IDs. This permutes that namespace
/// without touching zero or Rust call tags, even across separate drains.
fn remap_tag(raw: u64, mask: NonZeroU64) -> u64 {
    if is_native_span_id(raw) {
        raw ^ mask.get()
    } else {
        raw
    }
}

pub(super) fn exported_tag(raw: u64) -> u64 {
    static MASK: LazyLock<NonZeroU64> = LazyLock::new(random_caller_tag);
    remap_tag(raw, *MASK)
}

/// Emit every native span queued so far.
///
/// Children complete and drain before enclosing native spans, so we drain the
/// whole batch first and resolve each span's root tag upward through `parent`
/// links to preserve non-process `TraceId`s.
pub(super) fn emit_pending(telemetry: &Telemetry) {
    if !telemetry.is_debug_enabled() {
        return;
    }
    let mut batch = Vec::new();
    drain_native_spans(|span| batch.push(span));
    let parent_by_id: HashMap<u64, u64> = batch.iter().map(|span| (span.id, span.parent)).collect();
    for span in &batch {
        let frame = frame_in_batch(span, &parent_by_id);
        frame.register_tag();
        record_stall(&frame, span);
        telemetry.emit_debug_frame_span(
            &frame,
            span.name,
            attributes(span),
            span.start_unix_nanos,
            span.end_unix_nanos,
        );
    }
}

/// Native work that, once the model is serving, stalls the graph behind it
/// also becomes an event on its span.
fn record_stall(frame: &Frame, span: &NativeSpan) {
    if !log_events::serving() || !log_events::enabled() {
        return;
    }
    let detail = span.detail.as_deref().map(str::to_string);
    let duration_ms = span.end_unix_nanos.saturating_sub(span.start_unix_nanos) as f64 / 1e6;
    match span.name {
        "llama.sched_reserve" => {
            log_events::record_under(
                frame,
                &GraphReserved {
                    detail,
                    duration_ms,
                },
            );
        }
        "mtl.pipeline_compile" => {
            log_events::record_under(
                frame,
                &PipelineCompiled {
                    detail,
                    duration_ms,
                },
            );
        }
        "mtl.buffer_alloc" | "cuda.buffer_alloc" | "rocm.buffer_alloc" | "musa.buffer_alloc" => {
            log_events::record_under(
                frame,
                &BufferAllocated {
                    detail,
                    duration_ms,
                },
            );
        }
        _ => {}
    }
}

fn ancestor_tag(start_parent: u64, parent_by_id: &HashMap<u64, u64>) -> u64 {
    let mut cursor = start_parent;
    for _ in 0..MAX_ANCESTOR_HOPS {
        let Some(&next) = parent_by_id.get(&cursor) else {
            break;
        };
        if next == 0 || next == cursor {
            cursor = next;
            break;
        }
        cursor = next;
    }
    cursor
}

/// The span's own id, under its immediate native parent or tagged call, with the
/// ancestor's `TraceId`.
fn frame_in_batch(span: &NativeSpan, parent_by_id: &HashMap<u64, u64>) -> Frame {
    // Walk the batch in raw ABI IDs. The tag table and frames use exported IDs.
    let ancestor =
        trace_context::context_for_tag(exported_tag(ancestor_tag(span.parent, parent_by_id)));
    let parent_ctx = match NonZeroU64::new(exported_tag(span.parent)) {
        None => trace_context::process().root().context().clone(),
        Some(nz) => SpanContext::new(
            ancestor.trace_id,
            SpanId::from_nonzero_u64(nz),
            ancestor.trace_flags,
        ),
    };
    match NonZeroU64::new(exported_tag(span.id)) {
        Some(id) => Frame::tagged_under(parent_ctx, id),
        None => Frame::under(parent_ctx),
    }
}

#[cfg(test)]
fn frame(span: &NativeSpan) -> Frame {
    frame_in_batch(span, &HashMap::new())
}

fn attributes(span: &NativeSpan) -> BTreeMap<String, Value> {
    let mut attrs = BTreeMap::new();
    if let Some(detail) = span.detail.as_deref() {
        attrs.insert("skippy.native.detail".to_string(), json!(detail));
    }
    if let Some((name, value)) = span.value {
        attrs.insert(format!("skippy.native.{name}"), json!(value));
    }
    attrs
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::telemetry::trace_context::{TraceFlags, TraceId};

    fn sample(detail: Option<&str>, value: Option<(&'static str, i64)>) -> NativeSpan {
        NativeSpan {
            id: (1 << 63) | 3,
            parent: 17,
            name: "mtl.pipeline_compile",
            detail: detail.map(Into::into),
            start_unix_nanos: 10,
            end_unix_nanos: 20,
            value,
        }
    }

    #[test]
    fn independent_process_masks_separate_native_ids_and_preserve_call_tags() {
        let first = NonZeroU64::new(3).unwrap();
        let second = NonZeroU64::new(7).unwrap();
        let raw = (1 << 63) | 3;
        assert_ne!(remap_tag(raw, first), remap_tag(raw, second));
        assert!(is_native_span_id(remap_tag(raw, first)));
        assert_eq!(remap_tag(remap_tag(raw, first), first), raw);
        assert_eq!(remap_tag(0, first), 0);
        assert_eq!(remap_tag(17, first), 17);
    }

    #[test]
    fn a_native_span_has_a_stable_id_under_the_call_it_names() {
        let call = call_frame();
        let span = NativeSpan {
            parent: call.tag(),
            ..sample(None, None)
        };
        let native = frame(&span);
        assert!(!is_native_span_id(call.tag()));
        assert_ne!(native.tag(), span.id);
        assert_eq!(native.tag(), exported_tag(span.id));
        assert_eq!(native.parent_span_id(), Some(call.context().span_id));

        let child = NativeSpan {
            id: (1 << 63) | 4,
            parent: span.id,
            ..span.clone()
        };
        assert_eq!(
            frame(&child).parent_span_id(),
            Some(native.context().span_id)
        );

        let untagged = NativeSpan { parent: 0, ..span };
        assert_eq!(
            frame(&untagged).parent_span_id(),
            Some(trace_context::process().root().context().span_id)
        );
    }

    #[test]
    fn child_before_parent_batch_preserves_remote_ancestor_trace_id() {
        let remote_trace = TraceId::new_random();
        let remote_parent = SpanId::new_random();
        let remote = Frame::from_remote_parent(SpanContext::new(
            remote_trace,
            remote_parent,
            TraceFlags::SAMPLED,
        ));
        let _entered = remote.enter();
        let call = call_frame();
        call.register_tag();

        let parent_native = NativeSpan {
            id: (1 << 63) | 10,
            parent: call.tag(),
            name: "llama.graph_compute",
            detail: None,
            start_unix_nanos: 10,
            end_unix_nanos: 30,
            value: None,
        };
        let child_native = NativeSpan {
            id: (1 << 63) | 11,
            parent: parent_native.id,
            name: "mtl.pipeline_compile",
            detail: None,
            start_unix_nanos: 12,
            end_unix_nanos: 20,
            value: None,
        };
        // Child drained before parent:
        let batch = [&child_native, &parent_native];
        let parent_by_id: HashMap<u64, u64> = batch.iter().map(|s| (s.id, s.parent)).collect();
        let child_frame = frame_in_batch(&child_native, &parent_by_id);
        let parent_frame = frame_in_batch(&parent_native, &parent_by_id);
        assert_eq!(child_frame.context().trace_id, remote_trace);
        assert_eq!(
            child_frame.parent_span_id(),
            Some(parent_frame.context().span_id)
        );
        assert_eq!(parent_frame.context().trace_id, remote_trace);
        assert_eq!(parent_frame.parent_span_id(), Some(call.context().span_id));

        parent_frame.register_tag();
        let later_child = frame(&child_native);
        assert_eq!(later_child.context(), child_frame.context());
        assert_eq!(later_child.parent_span_id(), child_frame.parent_span_id());
    }

    #[test]
    fn attributes_carry_the_detail_and_the_measured_value() {
        let attrs = attributes(&sample(Some("kernel_add_fuse_1"), Some(("nodes", 42))));
        assert_eq!(attrs["skippy.native.detail"], json!("kernel_add_fuse_1"));
        assert_eq!(attrs["skippy.native.nodes"], json!(42));
        assert!(attributes(&sample(None, None)).is_empty());
    }
}
