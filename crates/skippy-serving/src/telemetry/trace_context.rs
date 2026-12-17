//! Trace context for Skippy telemetry, backed by [`skippy_trace::context`].

pub(crate) use skippy_trace::context::{
    Entered, Frame, SpanEvent, TaskEntered, bind_sequence, context_for_tag, current_frame,
    current_frame_or_root, in_task, process, propagate, sequence_context,
};
pub(crate) use skippy_trace::w3c::{SpanContext, SpanId};
#[cfg(test)]
pub(crate) use skippy_trace::w3c::{TraceFlags, TraceId};

#[cfg(test)]
mod tests {
    use std::{collections::BTreeMap, num::NonZeroU64};

    use super::{
        Frame, SpanContext, SpanEvent, SpanId, TraceFlags, TraceId, bind_sequence, current_frame,
        current_frame_or_root, in_task, process, propagate, sequence_context,
    };

    fn current_context() -> SpanContext {
        current_frame_or_root().context().clone()
    }

    fn event(name: &str) -> SpanEvent {
        SpanEvent {
            name: name.to_string(),
            time_unix_nanos: 1,
            attributes: BTreeMap::new(),
        }
    }

    #[test]
    fn spans_nest_under_the_entered_span_and_share_the_process_trace() {
        let outer = Frame::child();
        let _outer = outer.enter();
        let inner = Frame::child();
        let _inner = inner.enter();

        let root = process().root().context().clone();
        assert_eq!(inner.context().trace_id, root.trace_id);
        assert_eq!(outer.parent_span_id(), Some(root.span_id));
        assert_eq!(inner.parent_span_id(), Some(outer.context().span_id));
        assert_eq!(current_context(), *inner.context());

        drop(_inner);
        assert_eq!(current_context(), *outer.context());
    }

    #[test]
    fn events_attach_to_their_open_span_and_drain_once_it_closes() {
        let frame = Frame::child();
        assert!(frame.record_event(event("stage.first")).is_ok());
        assert_eq!(frame.take_events().len(), 1);
        assert!(frame.record_event(event("stage.after")).is_err());
    }

    #[test]
    fn propagate_carries_the_entered_span_to_another_thread() {
        let frame = Frame::child();
        let worker = {
            let _entered = frame.enter();
            propagate(current_context)
        };
        assert_eq!(worker(), *frame.context());
    }

    #[tokio::test]
    async fn in_task_carries_the_span_across_awaits() {
        let frame = Frame::child();
        let seen = in_task(frame.clone(), async {
            tokio::task::yield_now().await;
            current_context()
        })
        .await;
        assert_eq!(seen, *frame.context());
        assert!(current_frame().is_none());
    }

    #[test]
    fn tags_resolve_non_process_trace_ids_when_registered() {
        let remote_trace = TraceId::new_random();
        let remote_span = SpanId::new_random();
        let parent = Frame::from_remote_parent(SpanContext::new(
            remote_trace,
            remote_span,
            TraceFlags::SAMPLED,
        ));
        parent.register_tag();
        let child = Frame::tagged_under(
            super::context_for_tag(parent.tag()),
            NonZeroU64::new((1 << 63) | 9).expect("nonzero tag"),
        );
        assert_eq!(child.context().trace_id, remote_trace);
        assert_eq!(child.parent_span_id(), Some(parent.context().span_id));
    }

    #[test]
    fn sequences_bind_and_unbind_their_request_span() {
        let frame = Frame::child();
        let _entered = frame.enter();
        let binding = bind_sequence("seq-1");
        assert_eq!(sequence_context("seq-1").as_ref(), Some(frame.context()));
        drop(binding);
        assert!(sequence_context("seq-1").is_none());
    }
}
