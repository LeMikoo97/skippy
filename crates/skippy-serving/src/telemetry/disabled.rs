//! Zero-cost no-op telemetry facade compiled when the `trace` Cargo feature is disabled.

#![allow(dead_code)]

use std::{
    collections::BTreeMap,
    future::Future,
    time::{Duration, Instant},
};

use serde_json::Value;
use skippy_protocol::StageConfig;

use super::{TelemetryLevel, TelemetryStats};

pub(crate) mod mooncake_hash {
    #[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
    pub(crate) struct PrefixBlockDigest;

    #[derive(Clone)]
    pub(crate) struct PrefixBlockHasher;

    impl PrefixBlockHasher {
        pub(crate) fn hash_tokens(&self, _tokens: &[i32]) -> Vec<PrefixBlockDigest> {
            Vec::new()
        }
    }
}

use mooncake_hash::PrefixBlockHasher;

/// Options controlling trace/metrics destinations when the `trace` feature is disabled.
#[derive(Clone, Default)]
pub struct TelemetryOptions {
    pub metrics_otlp_grpc: Option<String>,
}

/// Zero-cost no-op telemetry handle used when tracing is compiled out.
#[derive(Clone, Default)]
pub struct Telemetry;

pub fn finish_process_telemetry() {}

impl Telemetry {
    pub fn new(
        _endpoint: Option<String>,
        _capacity: usize,
        _config: StageConfig,
        _level: TelemetryLevel,
    ) -> Self {
        Self
    }

    pub fn new_with_options(
        _options: TelemetryOptions,
        _capacity: usize,
        _config: StageConfig,
        _level: TelemetryLevel,
    ) -> Self {
        Self
    }

    pub(crate) fn mooncake_hasher(&self) -> Option<&PrefixBlockHasher> {
        None
    }

    pub(crate) fn observe_mooncake_arrival(&self, _arrival_unix_nanos: u64) {}

    pub(crate) fn record_mooncake_request(&self, _record: &sink::MooncakeRequestRecord) {}

    pub fn emit(&self, _name: &str, _attributes: BTreeMap<String, Value>) {}

    pub fn emit_span(
        &self,
        _name: &str,
        _attributes: BTreeMap<String, Value>,
        _start_time_unix_nanos: u64,
        _end_time_unix_nanos: u64,
    ) {
    }

    pub(crate) fn emit_frame_span(
        &self,
        _frame: &trace_context::Frame,
        _name: &str,
        _attributes: BTreeMap<String, Value>,
        _start_time_unix_nanos: u64,
        _end_time_unix_nanos: u64,
        _links: Vec<trace_context::SpanContext>,
    ) {
    }

    pub(crate) fn emit_debug_frame_span(
        &self,
        _frame: &trace_context::Frame,
        _name: &str,
        _attributes: BTreeMap<String, Value>,
        _start_time_unix_nanos: u64,
        _end_time_unix_nanos: u64,
    ) {
    }

    pub(crate) fn flush_queued(&self) {}

    pub fn finish_process(&self) {}

    pub fn emit_debug(&self, _name: &str, _attributes: BTreeMap<String, Value>) {}

    pub fn emit_debug_span(
        &self,
        _name: &str,
        _attributes: BTreeMap<String, Value>,
        _start_time_unix_nanos: u64,
        _end_time_unix_nanos: u64,
    ) {
    }

    pub(crate) fn record_resources(&self, _point: &str) {}

    pub(crate) fn record_resources_on(&self, _frame: &trace_context::Frame, _point: &str) {}

    pub fn is_enabled(&self) -> bool {
        false
    }

    pub fn is_debug_enabled(&self) -> bool {
        false
    }

    pub fn stats(&self) -> TelemetryStats {
        TelemetryStats {
            queued: 0,
            sent: 0,
            dropped: 0,
            export_errors: 0,
        }
    }
}

pub(crate) mod active_span {
    use super::*;

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub(crate) enum SpanLevel {
        Summary,
        Debug,
    }

    pub(crate) struct ActiveSpan {
        frame: trace_context::Frame,
        started: Instant,
    }

    impl ActiveSpan {
        pub(crate) fn start(
            _telemetry: Option<&Telemetry>,
            _name: &'static str,
            _level: SpanLevel,
        ) -> Self {
            Self {
                frame: trace_context::Frame,
                started: Instant::now(),
            }
        }

        pub(crate) fn start_under_process(
            telemetry: Option<&Telemetry>,
            name: &'static str,
            level: SpanLevel,
        ) -> Self {
            Self::start(telemetry, name, level)
        }

        pub(crate) fn with_metrics(self) -> Self {
            self
        }

        pub(crate) fn enter(&self) -> trace_context::Entered {
            trace_context::Entered
        }

        pub(crate) fn frame(&self) -> &trace_context::Frame {
            &self.frame
        }

        pub(crate) fn elapsed(&self) -> Duration {
            self.started.elapsed()
        }

        pub(crate) fn extend_attributes(
            &mut self,
            _attributes: impl IntoIterator<Item = (String, Value)>,
        ) {
        }

        pub(crate) fn fail(&mut self, _error_type: &str) {}

        pub(crate) fn link(&mut self, _context: trace_context::SpanContext) {}

        pub(crate) fn end(self) {}

        pub(crate) fn discard(self) {}
    }
}

pub(crate) mod trace_context {
    use super::*;

    #[derive(Clone, Debug, PartialEq, Eq)]
    pub(crate) struct SpanContext;

    #[derive(Clone, Default)]
    pub(crate) struct Frame;

    pub(crate) struct Entered;
    pub(crate) struct TaskEntered;
    pub(crate) struct SequenceGuard;

    impl Drop for Entered {
        fn drop(&mut self) {}
    }

    impl Drop for TaskEntered {
        fn drop(&mut self) {}
    }

    impl Drop for SequenceGuard {
        fn drop(&mut self) {}
    }

    impl Frame {
        pub(crate) fn child() -> Self {
            Self
        }

        pub(crate) fn enter(&self) -> Entered {
            Entered
        }

        pub(crate) fn enter_task(&self) -> TaskEntered {
            TaskEntered
        }

        pub(crate) fn context(&self) -> &SpanContext {
            static CONTEXT: SpanContext = SpanContext;
            &CONTEXT
        }
    }

    pub(crate) fn current_frame() -> Option<Frame> {
        None
    }

    pub(crate) fn in_task<F: Future>(_frame: Frame, fut: F) -> F {
        fut
    }

    pub(crate) fn propagate<F>(f: F) -> F {
        f
    }

    pub(crate) fn bind_sequence(_session_id: &str) -> SequenceGuard {
        SequenceGuard
    }

    pub(crate) fn sequence_context(_session_id: &str) -> Option<SpanContext> {
        None
    }
}

pub(crate) mod sink {
    use super::super::mooncake_hash::PrefixBlockDigest;

    #[derive(Clone, Debug)]
    pub(crate) struct MooncakeRequestRecord {
        pub(crate) arrival_unix_nanos: u64,
        pub(crate) input_length: u32,
        pub(crate) output_length: u32,
        pub(crate) hash_digests: Vec<PrefixBlockDigest>,
        pub(crate) session_id: Option<String>,
        pub(crate) model_id: String,
    }
}

pub(crate) mod log_events {
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub(crate) enum KvTier {
        L1,
        L2,
        L3,
    }

    pub(crate) trait Event {}

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub(crate) struct KvLookup {
        pub(crate) tier: KvTier,
        pub(crate) matched_tokens: Option<u64>,
    }
    impl Event for KvLookup {}

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub(crate) struct KvEviction {
        pub(crate) tier: KvTier,
        pub(crate) entries: u64,
        pub(crate) tokens: u64,
    }
    impl Event for KvEviction {}

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub(crate) struct KvAdmissionShortfall {
        pub(crate) deficit_tokens: u64,
    }
    impl Event for KvAdmissionShortfall {}

    #[derive(Clone, Copy, Debug, PartialEq)]
    pub(crate) struct KvRecordSettled {
        pub(crate) tokens: u64,
        pub(crate) pending_ms: f64,
        pub(crate) published: bool,
    }
    impl Event for KvRecordSettled {}

    #[derive(Clone, Copy, Debug, PartialEq)]
    pub(crate) struct KvPendingRecordWait {
        pub(crate) published_tokens: u64,
        pub(crate) pending_tokens: u64,
        pub(crate) waited_ms: f64,
        pub(crate) result: &'static str,
    }
    impl Event for KvPendingRecordWait {}

    pub(crate) fn record<E: Event>(_event: &E) {}

    pub(crate) fn mark_serving() {}

    pub(crate) fn enabled() -> bool {
        false
    }
}

pub(crate) mod resource_metrics {
    use std::time::Duration;

    pub(crate) fn record_runtime_busy(_elapsed: Duration) {}

    pub(crate) fn record_decode_tokens(_tokens: u64) {}

    pub(crate) fn record_scheduler(_running: usize, _waiting: usize, _batch: usize) {}

    pub(crate) fn record_kv_used_cells(_cells: u64) {}

    pub(crate) fn record_kv_pool_cells(_cells: u64) {}

    pub(crate) mod kv_tiers {
        #[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
        pub(crate) struct L1Reading {
            pub(crate) entries: u64,
            pub(crate) tokens: u64,
            pub(crate) pinned_tokens: u64,
            pub(crate) recurrent_bytes: u64,
            pub(crate) recurrent_limit_bytes: u64,
            pub(crate) attention_evictions: u64,
            pub(crate) recurrent_evictions: u64,
        }

        #[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
        pub(crate) struct L2Reading {
            pub(crate) entries: u64,
            pub(crate) bytes: u64,
            pub(crate) budget_bytes: u64,
            pub(crate) hits: u64,
            pub(crate) misses: u64,
            pub(crate) inserts: u64,
            pub(crate) evictions: u64,
            pub(crate) refusals: u64,
        }

        #[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
        pub(crate) struct L3Reading {
            pub(crate) store: usize,
            pub(crate) used_bytes: Option<u64>,
            pub(crate) budget_bytes: u64,
            pub(crate) reserved_bytes: u64,
            pub(crate) filesystem_available_bytes: Option<u64>,
            pub(crate) hits: u64,
            pub(crate) misses: u64,
            pub(crate) fills: u64,
            pub(crate) writes: u64,
            pub(crate) bytes_read: u64,
            pub(crate) bytes_written: u64,
            pub(crate) evictions: u64,
            pub(crate) corrupt: u64,
        }

        #[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
        pub(crate) struct RecordQueueReading {
            pub(crate) records: u64,
            pub(crate) bytes: u64,
            pub(crate) dropped: u64,
        }

        #[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
        pub(crate) struct KvTierReading {
            pub(crate) l1: L1Reading,
            pub(crate) l2: Option<L2Reading>,
            pub(crate) l3: Option<L3Reading>,
            pub(crate) record_queue: RecordQueueReading,
        }

        pub(crate) trait KvTierSource: Send + Sync {
            fn read(&self) -> Option<KvTierReading>;
        }

        pub(crate) fn register(_source: Box<dyn KvTierSource>) {}

        pub(crate) fn record_kv_pool_cells(_cells: u64) {}

        pub(crate) fn record_l1_hit(_matched_tokens: u64) {}

        pub(crate) fn record_l1_miss() {}

        pub(crate) fn record_l1_restore(_tokens: u64) {}

        pub(crate) fn record_l1_eviction(_tokens: u64) {}

        pub(crate) fn record_l1_admission_shortfall() {}
    }
}
