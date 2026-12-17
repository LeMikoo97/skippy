//! LangSmith OTLP/HTTP exporter profile layered cleanly at the sink edge.

use std::{
    collections::VecDeque,
    fmt,
    sync::{Arc, Mutex, PoisonError},
    time::Duration,
};

use reqwest::Url;
use sha2::{Digest, Sha256};

use crate::{
    context::{Frame, SpanEvent},
    genai::{AttrValue, CallRole, GenAiPayload, SpanPayload},
    sink::{LevelFilterSink, OpenSpan, SpanLevel, SpanRecord, SpanStart, TraceSink},
    sinks::{
        otlp_encoding::{ResourceResolver, default_resource_resolver},
        otlp_http::{OtlpHttpConfig, OtlpHttpError, OtlpHttpSink, validate_http_url},
    },
    tracer::{ResourceConfig, TelemetryCounters},
    w3c::{SpanId, TraceId, encode_lower_hex},
};

const RECENT_CLIENT_SPANS: usize = 512;

#[derive(Clone, Debug, Eq, PartialEq)]
pub enum LangSmithError {
    InsecureEndpoint,
    MissingField(&'static str),
    Http(OtlpHttpError),
}

impl fmt::Display for LangSmithError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InsecureEndpoint => {
                f.write_str("LangSmith endpoint must be an HTTPS API base URL")
            }
            Self::MissingField(field) => write!(f, "LangSmith {field} must not be empty"),
            Self::Http(err) => err.fmt(f),
        }
    }
}

impl std::error::Error for LangSmithError {}

impl From<OtlpHttpError> for LangSmithError {
    fn from(err: OtlpHttpError) -> Self {
        Self::Http(err)
    }
}

#[derive(Clone, Debug)]
pub struct LangSmithConfig {
    pub endpoint: String,
    pub api_key: String,
    pub agent_id: String,
    pub agent_environment: String,
    pub workspace_id: Option<String>,
    pub queue_capacity: usize,
    pub max_level: SpanLevel,
}

impl LangSmithConfig {
    pub fn validated_trace_url(&self) -> Result<Url, LangSmithError> {
        let mut url = validate_http_url(&self.endpoint)?;
        if url.scheme() != "https" {
            return Err(LangSmithError::InsecureEndpoint);
        }
        url.set_path(&format!(
            "{}/otel/v1/traces",
            url.path().trim_end_matches('/')
        ));
        Ok(url)
    }
}

/// Sink that projects typed OTel GenAI spans into LangSmith's OTLP/HTTP profile,
/// capping verbosity at `config.max_level` (default `Summary`) and avoiding
/// double-counted token usage when a server chat span sits under a client chat span.
pub struct LangSmithSink {
    inner: LevelFilterSink<OtlpHttpSink>,
    client_chats: Arc<Mutex<VecDeque<(TraceId, SpanId)>>>,
}

impl LangSmithSink {
    pub fn start(
        config: LangSmithConfig,
        stats: Arc<TelemetryCounters>,
        resource: ResourceConfig,
    ) -> Result<Self, LangSmithError> {
        let resolver =
            Arc::new(move |record: &SpanRecord| default_resource_resolver(&resource, record));
        Self::start_with_resolver(config, stats, resolver)
    }

    pub fn start_with_resolver(
        config: LangSmithConfig,
        stats: Arc<TelemetryCounters>,
        resolver: Arc<ResourceResolver>,
    ) -> Result<Self, LangSmithError> {
        if config.api_key.trim().is_empty() {
            return Err(LangSmithError::MissingField("api_key"));
        }
        if config.agent_id.trim().is_empty() {
            return Err(LangSmithError::MissingField("agent_id"));
        }
        if config.agent_environment.trim().is_empty() {
            return Err(LangSmithError::MissingField("agent_environment"));
        }

        let url = config.validated_trace_url()?;
        let mut headers = vec![
            ("x-api-key".to_string(), config.api_key, true),
            ("langsmith-agent-id".to_string(), config.agent_id, false),
            (
                "langsmith-agent-environment".to_string(),
                config.agent_environment,
                false,
            ),
        ];
        if let Some(workspace) = config.workspace_id.filter(|value| !value.trim().is_empty()) {
            headers.push(("x-tenant-id".to_string(), workspace, false));
        }

        let http_config = OtlpHttpConfig {
            endpoint: url.to_string(),
            queue_capacity: config.queue_capacity,
            headers,
            timeout: Duration::from_secs(5),
        };
        let client_chats = Arc::new(Mutex::new(VecDeque::with_capacity(RECENT_CLIENT_SPANS)));
        let tracked = client_chats.clone();
        let http =
            OtlpHttpSink::start_raw_transform(http_config, stats, resolver, move |record| {
                project_for_langsmith(record, &tracked)
            })?;
        Ok(Self {
            inner: LevelFilterSink::new(http, config.max_level),
            client_chats,
        })
    }

    fn note_client_span_id(&self, trace_id: TraceId, span_id: SpanId) {
        let mut ring = self
            .client_chats
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        if ring.len() >= RECENT_CLIENT_SPANS {
            ring.pop_front();
        }
        ring.push_back((trace_id, span_id));
    }

    fn note_client_chat(&self, record: &SpanRecord) {
        if let SpanPayload::GenAiChat(spec) = &record.payload
            && spec.role == CallRole::Client
        {
            self.note_client_span_id(record.context.trace_id, record.context.span_id);
        }
    }
}

impl TraceSink for LangSmithSink {
    fn create_span_with(&self, span: &SpanStart) -> OpenSpan {
        if span.is_genai_client {
            self.note_client_span_id(span.context.trace_id, span.context.span_id);
        }
        self.inner.create_span_with(span)
    }

    fn end_span(&self, open: OpenSpan, span: &SpanRecord) {
        self.note_client_chat(span);
        self.inner.end_span(open, span);
    }

    fn discard_span(&self, open: OpenSpan) {
        self.inner.discard_span(open);
    }

    fn record_span(&self, span: &SpanRecord) {
        self.note_client_chat(span);
        self.inner.record_span(span);
    }

    fn record_event(&self, event: &SpanEvent, frame: &Frame) {
        self.inner.record_event(event, frame);
    }

    fn folds_events_into_spans(&self) -> bool {
        self.inner.folds_events_into_spans()
    }

    fn flush(&self, timeout: Duration) {
        self.inner.flush(timeout);
    }
}

fn project_for_langsmith(
    record: &SpanRecord,
    client_chats: &Mutex<VecDeque<(TraceId, SpanId)>>,
) -> SpanRecord {
    let mut projected = record.clone();
    match &mut projected.payload {
        SpanPayload::GenAiInvokeAgent(spec) => {
            projected.attributes.insert(
                "langsmith.span.kind".to_string(),
                AttrValue::Str("chain".into()),
            );
            if let Some(conv) = spec.conversation_id.as_ref() {
                projected.attributes.insert(
                    "langsmith.metadata.thread_id".to_string(),
                    AttrValue::Str(encode_lower_hex(&Sha256::digest(conv.as_str().as_bytes()))),
                );
            }
            attach_langsmith_payload(&mut projected.attributes, spec.payload.as_ref());
        }
        SpanPayload::GenAiChat(spec) => {
            let nested_under_client = spec.role == CallRole::Server
                && record.parent.is_some_and(|parent| {
                    client_chats
                        .lock()
                        .unwrap_or_else(PoisonError::into_inner)
                        .contains(&(record.context.trace_id, parent))
                });
            if nested_under_client {
                // Keep server timing attributes without double-counting tokens
                // beneath an enclosing client LLM span.
                projected.attributes.insert(
                    "langsmith.span.kind".to_string(),
                    AttrValue::Str("chain".into()),
                );
                if let Some(outcome) = spec.outcome.as_mut() {
                    outcome.usage = None;
                }
            } else {
                projected.attributes.insert(
                    "langsmith.span.kind".to_string(),
                    AttrValue::Str("llm".into()),
                );
            }
            if let Some(outcome) = spec.outcome.as_ref() {
                attach_langsmith_payload(&mut projected.attributes, outcome.payload.as_ref());
            }
        }
        SpanPayload::GenAiTextCompletion(spec) => {
            projected.attributes.insert(
                "langsmith.span.kind".to_string(),
                AttrValue::Str("llm".into()),
            );
            if let Some(outcome) = spec.outcome.as_ref() {
                attach_langsmith_payload(&mut projected.attributes, outcome.payload.as_ref());
            }
        }
        SpanPayload::GenAiExecuteTool(spec) => {
            projected.attributes.insert(
                "langsmith.span.kind".to_string(),
                AttrValue::Str("tool".into()),
            );
            attach_langsmith_payload(&mut projected.attributes, spec.payload.as_ref());
        }
        _ => {}
    }
    projected
}

fn attach_langsmith_payload(
    attributes: &mut std::collections::BTreeMap<String, AttrValue>,
    payload: Option<&GenAiPayload>,
) {
    let Some(payload) = payload else {
        return;
    };
    if let Some(input) = payload
        .input_messages
        .as_ref()
        .or(payload.tool_arguments.as_ref())
    {
        attributes.insert(
            "input.value".to_string(),
            AttrValue::from_json(input.clone()),
        );
    }
    if let Some(output) = payload
        .output_messages
        .as_ref()
        .or(payload.tool_result.as_ref())
    {
        attributes.insert(
            "output.value".to_string(),
            AttrValue::from_json(output.clone()),
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        context::Frame,
        genai::{GenAiChatOutcome, GenAiChatSpec, GenAiUsage, ModelName, ProviderName},
        sink::SpanLevel,
    };

    #[test]
    fn langsmith_requires_https_and_appends_otel_traces_path() {
        let http = LangSmithConfig {
            endpoint: "http://api.smith.langchain.com".into(),
            api_key: "key".into(),
            agent_id: "agent".into(),
            agent_environment: "dev".into(),
            workspace_id: None,
            queue_capacity: 16,
            max_level: SpanLevel::Summary,
        };
        assert_eq!(
            http.validated_trace_url(),
            Err(LangSmithError::InsecureEndpoint)
        );

        let https = LangSmithConfig {
            endpoint: "https://api.smith.langchain.com/base/".into(),
            ..http
        };
        assert_eq!(
            https.validated_trace_url().unwrap().as_str(),
            "https://api.smith.langchain.com/base/otel/v1/traces"
        );
    }

    #[test]
    fn live_drop_order_registers_client_at_start_and_strips_nested_server_usage() {
        let client_frame = Frame::new_root(true);
        let server_frame = client_frame.new_child();
        let tracked = Mutex::new(VecDeque::new());

        // Simulate create_span_with registering the live client chat before the
        // nested server chat ends.
        tracked.lock().unwrap().push_back((
            client_frame.context().trace_id,
            client_frame.context().span_id,
        ));

        let mut server_rec =
            SpanRecord::of_frame(&server_frame, "chat", Default::default(), 10, 20);
        server_rec.payload = SpanPayload::GenAiChat(GenAiChatSpec {
            role: CallRole::Server,
            provider: ProviderName::Skippy,
            request_model: ModelName::parse("m").unwrap(),
            max_tokens: None,
            temperature: None,
            top_p: None,
            stop_sequences: vec![],
            conversation_id: None,
            request_id: None,
            session_id: None,
            outcome: Some(GenAiChatOutcome {
                usage: Some(GenAiUsage {
                    input_tokens: 50,
                    output_tokens: 10,
                    cache_read_input_tokens: None,
                    cache_creation_input_tokens: None,
                }),
                ..Default::default()
            }),
        });

        let projected = project_for_langsmith(&server_rec, &tracked);
        assert_eq!(
            projected.attributes["langsmith.span.kind"],
            AttrValue::Str("chain".into())
        );
        match projected.payload {
            SpanPayload::GenAiChat(spec) => assert!(spec.outcome.unwrap().usage.is_none()),
            _ => unreachable!(),
        }
    }
}
