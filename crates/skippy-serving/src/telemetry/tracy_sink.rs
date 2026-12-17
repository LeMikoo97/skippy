//! Skippy Tracy sink wrapper backed by [`skippy_trace::sinks::tracy::TracySink`].

pub(super) use skippy_trace::sinks::tracy::TracySink;

#[cfg(test)]
mod tests {
    use std::{collections::BTreeMap, sync::Arc, thread};

    use serde_json::json;
    use skippy_trace::sinks::tracy::tracy_enabled_from_value;

    use super::*;
    use crate::telemetry::{
        Telemetry, TelemetryCounters, TelemetryLevel,
        active_span::{ActiveSpan, SpanLevel},
        capture_stage_config,
    };

    #[test]
    fn spans_begin_and_end_on_any_thread_through_the_real_client() {
        let telemetry = Telemetry::with_sinks(
            vec![Arc::new(TracySink::start())],
            Arc::new(TelemetryCounters::default()),
            Arc::new(capture_stage_config()),
            TelemetryLevel::Debug,
        );
        let request = ActiveSpan::start_request(
            Some(&telemetry),
            None,
            "stage.openai_http_request",
            SpanLevel::Summary,
        );
        let child = {
            let _request = request.enter();
            ActiveSpan::start(Some(&telemetry), "stage.openai_prefill", SpanLevel::Debug)
        };
        let worker = ActiveSpan::start_under_process(
            Some(&telemetry),
            "stage.scheduler_feature_iteration",
            SpanLevel::Debug,
        );
        telemetry.emit(
            "skippy.resources",
            BTreeMap::from([(
                "skippy.resources.process.footprint_bytes".to_string(),
                json!(1_u64 << 30),
            )]),
        );
        telemetry.emit("skippy.kv.lookup", BTreeMap::new());
        telemetry.emit_debug_span("mtl.execute", BTreeMap::new(), 10, 20);
        let mut worker = worker;
        worker.extend_attributes([("skippy.kv.used_cells".to_string(), json!(512))]);
        worker.end();
        thread::spawn(move || {
            child.end();
            request.end();
        })
        .join()
        .expect("spans end on another thread");
        ActiveSpan::start(Some(&telemetry), "stage.nothing", SpanLevel::Summary).discard();
        assert_eq!(telemetry.sinks.len(), 1);
    }

    #[test]
    fn the_variable_must_be_set_and_truthy() {
        assert!(tracy_enabled_from_value(Some("1")));
        assert!(tracy_enabled_from_value(Some("yes")));
        assert!(!tracy_enabled_from_value(Some("0")));
        assert!(!tracy_enabled_from_value(Some(" off ")));
        assert!(!tracy_enabled_from_value(Some("")));
        assert!(!tracy_enabled_from_value(None));
    }
}
