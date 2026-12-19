//! RAII span handle for strongly-typed GenAI and runtime spans.

use std::{
    collections::BTreeMap,
    time::{Duration, Instant},
};

use crate::{
    context::{self, Entered, Frame, SpanEvent, now_unix_nanos},
    genai::{
        AttrValue, CallRole, ErrorType, GenAiChatOutcome, GenAiChatSpec, GenAiExecuteToolSpec,
        GenAiInvokeAgentSpec, SpanPayload, semconv,
    },
    sink::{LanePolicy, OpenSpan, SpanKind, SpanLevel, SpanRecord, SpanStart, SpanStatus},
    tracer::Tracer,
    w3c::SpanContext,
};

#[cfg(feature = "tokio")]
use crate::context::TaskEntered;

#[must_use = "a span is exported when it ends; dropping it immediately records nothing useful"]
pub struct ActiveSpan {
    tracer: Option<Tracer>,
    open: Option<Vec<OpenSpan>>,
    frame: Frame,
    name: String,
    kind: SpanKind,
    level: SpanLevel,
    lane_policy: LanePolicy,
    service_name: Option<String>,
    payload: SpanPayload,
    start_unix_nanos: u64,
    started: Instant,
    attributes: BTreeMap<String, AttrValue>,
    links: Vec<SpanContext>,
    status: SpanStatus,
}

impl ActiveSpan {
    /// Start a span under the currently active thread/task frame.
    pub fn start(tracer: Option<&Tracer>, name: impl Into<String>, level: SpanLevel) -> Self {
        Self::start_under(
            &context::current_frame_or_root(),
            tracer,
            name.into(),
            SpanKind::Internal,
            level,
            LanePolicy::Inherit,
            SpanPayload::Custom,
            false,
        )
    }

    /// Start a span directly under the process root.
    pub fn start_under_process(
        tracer: Option<&Tracer>,
        name: impl Into<String>,
        level: SpanLevel,
    ) -> Self {
        Self::start_under(
            context::process().root(),
            tracer,
            name.into(),
            SpanKind::Internal,
            level,
            LanePolicy::Inherit,
            SpanPayload::Custom,
            false,
        )
    }

    /// Start a span directly parented to a W3C `SpanContext` (for example from
    /// an inbound HTTP `traceparent` or RPC header).
    pub fn start_with_parent(
        tracer: Option<&Tracer>,
        parent: SpanContext,
        name: impl Into<String>,
        kind: SpanKind,
        level: SpanLevel,
        lane_policy: LanePolicy,
    ) -> Self {
        let parent_frame = Frame::under(parent);
        // `start_under` creates a child frame, whereas `start_with_parent`
        // uses `parent` directly as the parent span id.
        let tracer_filtered = tracer
            .filter(|tracer| level.recorded_at(tracer.level()))
            .cloned();
        let start_unix_nanos = u64::try_from(now_unix_nanos()).unwrap_or_default();
        let name = name.into();
        let open = tracer_filtered.as_ref().map(|tracer| {
            tracer.begin_span(&SpanStart {
                name: name.clone(),
                level,
                kind,
                lane_policy,
                is_genai_client: false,
                context: parent_frame.context().clone(),
                parent: parent_frame.parent_span_id(),
                start_time_unix_nanos: start_unix_nanos,
            })
        });
        Self {
            tracer: tracer_filtered,
            open,
            frame: parent_frame,
            name,
            kind,
            level,
            lane_policy,
            service_name: None,
            payload: SpanPayload::Custom,
            start_unix_nanos,
            started: Instant::now(),
            attributes: BTreeMap::new(),
            links: Vec::new(),
            status: SpanStatus::Unset,
        }
    }

    /// Start a fresh independent trace root.
    pub fn start_root(
        tracer: Option<&Tracer>,
        name: impl Into<String>,
        kind: SpanKind,
        level: SpanLevel,
        lane_policy: LanePolicy,
    ) -> Self {
        let sampled = tracer.is_some_and(Tracer::is_enabled);
        let root_frame = Frame::new_root(sampled);
        let tracer_filtered = tracer
            .filter(|tracer| level.recorded_at(tracer.level()))
            .cloned();
        let start_unix_nanos = u64::try_from(now_unix_nanos()).unwrap_or_default();
        let name = name.into();
        let open = tracer_filtered.as_ref().map(|tracer| {
            tracer.begin_span(&SpanStart {
                name: name.clone(),
                level,
                kind,
                lane_policy,
                is_genai_client: false,
                context: root_frame.context().clone(),
                parent: None,
                start_time_unix_nanos: start_unix_nanos,
            })
        });
        Self {
            tracer: tracer_filtered,
            open,
            frame: root_frame,
            name,
            kind,
            level,
            lane_policy,
            service_name: None,
            payload: SpanPayload::Custom,
            start_unix_nanos,
            started: Instant::now(),
            attributes: BTreeMap::new(),
            links: Vec::new(),
            status: SpanStatus::Unset,
        }
    }

    pub fn start_genai_agent(
        tracer: Option<&Tracer>,
        parent: Option<SpanContext>,
        spec: GenAiInvokeAgentSpec,
    ) -> Self {
        let name = format!("invoke_agent {}", spec.agent_name.as_str());
        let mut span = match parent {
            Some(parent) => Self::start_with_parent(
                tracer,
                parent,
                name,
                SpanKind::Server,
                SpanLevel::Summary,
                LanePolicy::RequestRoot,
            ),
            None => Self::start_root(
                tracer,
                name,
                SpanKind::Server,
                SpanLevel::Summary,
                LanePolicy::RequestRoot,
            ),
        };
        span.payload = SpanPayload::GenAiInvokeAgent(spec);
        span
    }

    pub fn start_genai_chat(tracer: Option<&Tracer>, spec: GenAiChatSpec) -> Self {
        let is_client = spec.role == CallRole::Client;
        let kind = match spec.role {
            CallRole::Client => SpanKind::Client,
            CallRole::Server => SpanKind::Server,
        };
        let name = format!("chat {}", spec.request_model.as_str());
        let mut span = Self::start_under(
            &context::current_frame_or_root(),
            tracer,
            name,
            kind,
            SpanLevel::Summary,
            LanePolicy::Inherit,
            SpanPayload::GenAiChat(spec),
            is_client,
        );
        span.kind = kind;
        span
    }

    pub fn start_genai_tool(tracer: Option<&Tracer>, spec: GenAiExecuteToolSpec) -> Self {
        let name = format!("execute_tool {}", spec.tool_name.as_str());
        Self::start_under(
            &context::current_frame_or_root(),
            tracer,
            name,
            SpanKind::Internal,
            SpanLevel::Summary,
            LanePolicy::Inherit,
            SpanPayload::GenAiExecuteTool(spec),
            false,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn start_under(
        parent: &Frame,
        tracer: Option<&Tracer>,
        name: String,
        kind: SpanKind,
        level: SpanLevel,
        lane_policy: LanePolicy,
        payload: SpanPayload,
        is_genai_client: bool,
    ) -> Self {
        let tracer = tracer
            .filter(|tracer| level.recorded_at(tracer.level()))
            .cloned();
        let frame = if tracer.is_some() {
            parent.new_child()
        } else {
            parent.clone()
        };
        let start_unix_nanos = u64::try_from(now_unix_nanos()).unwrap_or_default();
        let open = tracer.as_ref().map(|tracer| {
            tracer.begin_span(&SpanStart {
                name: name.clone(),
                level,
                kind,
                lane_policy,
                is_genai_client,
                context: frame.context().clone(),
                parent: frame.parent_span_id(),
                start_time_unix_nanos: start_unix_nanos,
            })
        });
        Self {
            tracer,
            open,
            frame,
            name,
            kind,
            level,
            lane_policy,
            service_name: None,
            payload,
            start_unix_nanos,
            started: Instant::now(),
            attributes: BTreeMap::new(),
            links: Vec::new(),
            status: SpanStatus::Unset,
        }
    }

    pub fn with_kind(mut self, kind: SpanKind) -> Self {
        self.kind = kind;
        self
    }

    pub fn with_service_name(mut self, service_name: impl Into<String>) -> Self {
        self.service_name = Some(service_name.into());
        self
    }

    pub fn with_lane_policy(mut self, policy: LanePolicy) -> Self {
        self.lane_policy = policy;
        self
    }

    pub fn set_payload(&mut self, payload: SpanPayload) {
        self.payload = payload;
    }

    pub fn record_chat_outcome(&mut self, outcome: GenAiChatOutcome) {
        match &mut self.payload {
            SpanPayload::GenAiChat(spec) => spec.outcome = Some(outcome),
            SpanPayload::GenAiTextCompletion(spec) => spec.outcome = Some(outcome),
            _ => {}
        }
    }

    pub fn enter(&self) -> Entered {
        self.frame.enter()
    }

    #[cfg(feature = "tokio")]
    pub fn enter_task(&self) -> TaskEntered {
        self.frame.enter_task()
    }

    pub fn frame(&self) -> &Frame {
        &self.frame
    }

    pub fn span_context(&self) -> &SpanContext {
        self.frame.context()
    }

    pub fn traceparent(&self) -> String {
        self.frame.context().to_traceparent()
    }

    pub fn elapsed(&self) -> Duration {
        self.started.elapsed()
    }

    pub fn set_attr(&mut self, key: impl Into<String>, value: AttrValue) {
        self.attributes.insert(key.into(), value);
    }

    pub fn extend_attributes(&mut self, attributes: impl IntoIterator<Item = (String, AttrValue)>) {
        self.attributes.extend(attributes);
    }

    pub fn add_event(&self, name: impl Into<String>, attributes: BTreeMap<String, AttrValue>) {
        let _ = self.frame.record_event(SpanEvent {
            name: name.into(),
            time_unix_nanos: u64::try_from(now_unix_nanos()).unwrap_or_default(),
            attributes,
        });
    }

    pub fn fail(&mut self, error_type: ErrorType) {
        self.attributes.insert(
            semconv::ERROR_TYPE.to_string(),
            AttrValue::Str(error_type.into()),
        );
        self.status = SpanStatus::Error;
    }

    pub fn set_status(&mut self, status: SpanStatus) {
        self.status = status;
    }

    pub fn link(&mut self, context: SpanContext) {
        if &context != self.frame.context() && !self.links.contains(&context) {
            self.links.push(context);
        }
    }

    pub fn end(mut self) {
        self.finish();
    }

    pub fn discard(mut self) {
        if let Some((tracer, open)) = self.tracer.take().zip(self.open.take()) {
            tracer.discard_span(open);
        }
    }

    fn finish(&mut self) {
        let Some((tracer, open)) = self.tracer.take().zip(self.open.take()) else {
            return;
        };
        let elapsed = u64::try_from(self.started.elapsed().as_nanos()).unwrap_or(u64::MAX);
        let events = self.frame.take_events();
        let record = SpanRecord {
            context: self.frame.context().clone(),
            parent: self.frame.parent_span_id(),
            name: std::mem::take(&mut self.name),
            kind: self.kind,
            level: self.level,
            lane_policy: self.lane_policy,
            service_name: self.service_name.take(),
            scope_name: tracer.scope_name(),
            scope_version: tracer.scope_version(),
            payload: std::mem::replace(&mut self.payload, SpanPayload::Custom),
            attributes: std::mem::take(&mut self.attributes),
            start_time_unix_nanos: self.start_unix_nanos,
            end_time_unix_nanos: self
                .start_unix_nanos
                .saturating_add(elapsed)
                .max(self.start_unix_nanos.saturating_add(1)),
            links: std::mem::take(&mut self.links),
            events,
            status: self.status,
        };
        tracer.end_span(open, record);
    }
}

impl Drop for ActiveSpan {
    fn drop(&mut self) {
        self.finish();
    }
}

#[cfg(test)]
mod tests {
    use std::sync::{Arc, Mutex};

    use super::*;
    use crate::{
        genai::{GenAiUsage, ModelName, ProviderName},
        sink::{LevelFilterSink, TelemetryLevel},
        tracer::{ResourceConfig, TelemetryCounters},
        w3c::{SpanId, TraceFlags, TraceId},
    };

    #[derive(Default)]
    struct VecSink(Arc<Mutex<Vec<SpanRecord>>>);

    impl crate::sink::TraceSink for VecSink {
        fn create_span_with(&self, _: &SpanStart) -> OpenSpan {
            OpenSpan::NONE
        }
        fn end_span(&self, _: OpenSpan, span: &SpanRecord) {
            self.record_span(span);
        }
        fn discard_span(&self, _: OpenSpan) {}
        fn record_span(&self, span: &SpanRecord) {
            self.0.lock().unwrap().push(span.clone());
        }
        fn record_event(&self, _: &SpanEvent, _: &Frame) {}
        fn folds_events_into_spans(&self) -> bool {
            true
        }
        fn flush(&self, _: Duration) {}
    }

    #[test]
    fn typed_genai_chat_and_level_filter_record_expected_hierarchy() {
        let recorded = Arc::new(Mutex::new(Vec::new()));
        let summary_recorded = Arc::new(Mutex::new(Vec::new()));
        let tracer = Tracer::new(
            vec![
                Arc::new(VecSink(recorded.clone())),
                Arc::new(LevelFilterSink::new(
                    VecSink(summary_recorded.clone()),
                    SpanLevel::Summary,
                )),
            ],
            Arc::new(TelemetryCounters::default()),
            ResourceConfig::default(),
            TelemetryLevel::Debug,
        );
        let remote = SpanContext::new(
            TraceId::new_random(),
            SpanId::new_random(),
            TraceFlags::SAMPLED,
        );

        let root = ActiveSpan::start_with_parent(
            Some(&tracer),
            remote.clone(),
            "stage.openai_http_request",
            SpanKind::Server,
            SpanLevel::Summary,
            LanePolicy::RequestRoot,
        );
        {
            let _entered = root.enter();
            let mut chat = ActiveSpan::start_genai_chat(
                Some(&tracer),
                GenAiChatSpec {
                    role: CallRole::Server,
                    provider: ProviderName::Skippy,
                    request_model: ModelName::parse("org/model").unwrap(),
                    max_tokens: Some(64),
                    temperature: None,
                    top_p: None,
                    stop_sequences: vec![],
                    conversation_id: None,
                    request_id: None,
                    session_id: None,
                    outcome: None,
                },
            );
            chat.record_chat_outcome(GenAiChatOutcome {
                usage: Some(GenAiUsage {
                    input_tokens: 10,
                    output_tokens: 5,
                    cache_read_input_tokens: None,
                    cache_creation_input_tokens: None,
                }),
                ..Default::default()
            });
            chat.end();
            ActiveSpan::start(Some(&tracer), "stage.debug_only", SpanLevel::Debug).end();
        }
        root.end();

        let all = recorded.lock().unwrap();
        assert_eq!(all.len(), 3);
        assert!(all.iter().all(|s| s.context.trace_id == remote.trace_id));
        assert_eq!(all[2].parent, Some(remote.span_id));
        let summary = summary_recorded.lock().unwrap();
        assert_eq!(summary.len(), 2);
        assert!(summary.iter().all(|s| s.level == SpanLevel::Summary));
    }
}
