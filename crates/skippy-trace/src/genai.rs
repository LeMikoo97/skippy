//! Strongly-typed OpenTelemetry GenAI semantic conventions and span payloads.

use std::{collections::BTreeMap, fmt, time::Duration};

use serde::{Deserialize, Serialize};
use uuid::Uuid;

/// Canonical OpenTelemetry semantic convention attribute keys.
pub mod semconv {
    pub const ERROR_TYPE: &str = "error.type";
    pub const GEN_AI_OPERATION_NAME: &str = "gen_ai.operation.name";
    pub const GEN_AI_PROVIDER_NAME: &str = "gen_ai.provider.name";
    pub const GEN_AI_REQUEST_MODEL: &str = "gen_ai.request.model";
    pub const GEN_AI_RESPONSE_MODEL: &str = "gen_ai.response.model";
    pub const GEN_AI_RESPONSE_ID: &str = "gen_ai.response.id";
    pub const GEN_AI_RESPONSE_FINISH_REASONS: &str = "gen_ai.response.finish_reasons";
    pub const GEN_AI_REQUEST_MAX_TOKENS: &str = "gen_ai.request.max_tokens";
    pub const GEN_AI_REQUEST_TEMPERATURE: &str = "gen_ai.request.temperature";
    pub const GEN_AI_REQUEST_TOP_P: &str = "gen_ai.request.top_p";
    pub const GEN_AI_REQUEST_STOP_SEQUENCES: &str = "gen_ai.request.stop_sequences";
    pub const GEN_AI_USAGE_INPUT_TOKENS: &str = "gen_ai.usage.input_tokens";
    pub const GEN_AI_USAGE_OUTPUT_TOKENS: &str = "gen_ai.usage.output_tokens";
    pub const GEN_AI_USAGE_CACHE_READ_INPUT_TOKENS: &str = "gen_ai.usage.cache_read.input_tokens";
    pub const GEN_AI_USAGE_CACHE_CREATION_INPUT_TOKENS: &str =
        "gen_ai.usage.cache_creation.input_tokens";
    pub const GEN_AI_CONVERSATION_ID: &str = "gen_ai.conversation.id";
    pub const GEN_AI_AGENT_NAME: &str = "gen_ai.agent.name";
    pub const GEN_AI_AGENT_ID: &str = "gen_ai.agent.id";
    pub const GEN_AI_TOOL_NAME: &str = "gen_ai.tool.name";
    pub const GEN_AI_TOOL_TYPE: &str = "gen_ai.tool.type";
    pub const GEN_AI_TOOL_CALL_ID: &str = "gen_ai.tool.call.id";
    pub const GEN_AI_SERVER_TIME_TO_FIRST_TOKEN: &str = "gen_ai.server.time_to_first_token";
    pub const GEN_AI_SERVER_TIME_PER_OUTPUT_TOKEN: &str = "gen_ai.server.time_per_output_token";
    pub const GEN_AI_SYSTEM_INSTRUCTIONS: &str = "gen_ai.system_instructions";
    pub const GEN_AI_INPUT_MESSAGES: &str = "gen_ai.input.messages";
    pub const GEN_AI_OUTPUT_MESSAGES: &str = "gen_ai.output.messages";
    pub const GEN_AI_TOOL_CALL_ARGUMENTS: &str = "gen_ai.tool.call.arguments";
    pub const GEN_AI_TOOL_CALL_RESULT: &str = "gen_ai.tool.call.result";
    pub const SESSION_ID: &str = "session.id";
    pub const HTTP_REQUEST_METHOD: &str = "http.request.method";
    pub const HTTP_RESPONSE_STATUS_CODE: &str = "http.response.status_code";
    pub const URL_PATH: &str = "url.path";
}

/// Validation error for strongly-typed trace strings.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum TypedStringError {
    Empty,
    TooLong { max: usize, actual: usize },
    ControlCharacter,
}

impl fmt::Display for TypedStringError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Empty => f.write_str("value must not be empty"),
            Self::TooLong { max, actual } => {
                write!(f, "value length {actual} exceeds maximum {max}")
            }
            Self::ControlCharacter => {
                f.write_str("value must not contain ASCII control characters")
            }
        }
    }
}

impl std::error::Error for TypedStringError {}

/// Non-empty trimmed string with no ASCII control characters.
#[derive(Clone, Debug, Eq, Hash, Ord, PartialEq, PartialOrd, Serialize, Deserialize)]
#[serde(try_from = "String", into = "String")]
pub struct NonEmptyString(String);

impl NonEmptyString {
    pub fn parse(raw: impl Into<String>) -> Result<Self, TypedStringError> {
        let trimmed = raw.into();
        let trimmed = trimmed.trim();
        if trimmed.is_empty() {
            return Err(TypedStringError::Empty);
        }
        if trimmed.bytes().any(|byte| byte < 0x20 || byte == 0x7f) {
            return Err(TypedStringError::ControlCharacter);
        }
        Ok(Self(trimmed.to_string()))
    }

    pub fn as_str(&self) -> &str {
        &self.0
    }
}

impl TryFrom<String> for NonEmptyString {
    type Error = TypedStringError;

    fn try_from(value: String) -> Result<Self, Self::Error> {
        Self::parse(value)
    }
}

impl From<NonEmptyString> for String {
    fn from(value: NonEmptyString) -> Self {
        value.0
    }
}

macro_rules! string_newtype {
    ($name:ident) => {
        #[derive(Clone, Debug, Eq, Hash, Ord, PartialEq, PartialOrd, Serialize, Deserialize)]
        #[serde(try_from = "String", into = "String")]
        pub struct $name(NonEmptyString);

        impl $name {
            pub fn parse(raw: impl Into<String>) -> Result<Self, TypedStringError> {
                Ok(Self(NonEmptyString::parse(raw)?))
            }

            pub fn as_str(&self) -> &str {
                self.0.as_str()
            }
        }

        impl TryFrom<String> for $name {
            type Error = TypedStringError;

            fn try_from(value: String) -> Result<Self, Self::Error> {
                Self::parse(value)
            }
        }

        impl From<$name> for String {
            fn from(value: $name) -> Self {
                value.0.into()
            }
        }
    };
}

string_newtype!(ModelName);
string_newtype!(AgentName);
string_newtype!(AgentId);
string_newtype!(ToolName);
string_newtype!(ToolCallId);
string_newtype!(ConversationId);

/// Low-cardinality error classification (`error.type`, <= 128 bytes).
#[derive(Clone, Debug, Eq, Hash, Ord, PartialEq, PartialOrd, Serialize, Deserialize)]
#[serde(try_from = "String", into = "String")]
pub struct ErrorType(String);

impl ErrorType {
    pub const MAX_BYTES: usize = 128;

    pub fn parse(raw: impl Into<String>) -> Result<Self, TypedStringError> {
        let valid = NonEmptyString::parse(raw)?;
        let len = valid.as_str().len();
        if len > Self::MAX_BYTES {
            return Err(TypedStringError::TooLong {
                max: Self::MAX_BYTES,
                actual: len,
            });
        }
        Ok(Self(valid.into()))
    }

    pub fn as_str(&self) -> &str {
        &self.0
    }
}

impl TryFrom<String> for ErrorType {
    type Error = TypedStringError;

    fn try_from(value: String) -> Result<Self, Self::Error> {
        Self::parse(value)
    }
}

impl From<ErrorType> for String {
    fn from(value: ErrorType) -> Self {
        value.0
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum GenAiOperation {
    Chat,
    TextCompletion,
    Embeddings,
    Rerank,
    ExecuteTool,
    InvokeAgent,
}

impl GenAiOperation {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Chat => "chat",
            Self::TextCompletion => "text_completion",
            Self::Embeddings => "embeddings",
            Self::Rerank => "rerank",
            Self::ExecuteTool => "execute_tool",
            Self::InvokeAgent => "invoke_agent",
        }
    }
}

#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ProviderName {
    Skippy,
    MeshLlm,
    OpenAi,
    Anthropic,
    Custom(NonEmptyString),
}

impl ProviderName {
    pub fn as_str(&self) -> &str {
        match self {
            Self::Skippy => "skippy",
            Self::MeshLlm => "mesh_llm",
            Self::OpenAi => "openai",
            Self::Anthropic => "anthropic",
            Self::Custom(name) => name.as_str(),
        }
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CallRole {
    Client,
    Server,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ToolType {
    Function,
    Extension,
    Datastore,
}

impl ToolType {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Function => "function",
            Self::Extension => "extension",
            Self::Datastore => "datastore",
        }
    }
}

#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FinishReason {
    Stop,
    Length,
    ToolCalls,
    ContentFilter,
    Error,
    Other(NonEmptyString),
}

impl FinishReason {
    pub fn as_str(&self) -> &str {
        match self {
            Self::Stop => "stop",
            Self::Length => "length",
            Self::ToolCalls => "tool_calls",
            Self::ContentFilter => "content_filter",
            Self::Error => "error",
            Self::Other(reason) => reason.as_str(),
        }
    }
}

#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum GpuBackend {
    Metal,
    Cuda,
    Rocm,
    Musa,
    Other(NonEmptyString),
}

impl GpuBackend {
    pub fn prefix(&self) -> String {
        match self {
            Self::Metal => "mtl".to_string(),
            Self::Cuda => "cuda".to_string(),
            Self::Rocm => "rocm".to_string(),
            Self::Musa => "musa".to_string(),
            Self::Other(name) => name
                .as_str()
                .chars()
                .map(|c| {
                    if c.is_ascii_alphanumeric() {
                        c.to_ascii_lowercase()
                    } else {
                        '_'
                    }
                })
                .collect(),
        }
    }
}

/// Token counts reported for a GenAI operation.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq, Serialize, Deserialize)]
pub struct GenAiUsage {
    pub input_tokens: u64,
    pub output_tokens: u64,
    pub cache_read_input_tokens: Option<u64>,
    pub cache_creation_input_tokens: Option<u64>,
}

/// Opt-in content payload; excluded from telemetry by default.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct GenAiPayload {
    pub system_instructions: Option<serde_json::Value>,
    pub input_messages: Option<serde_json::Value>,
    pub output_messages: Option<serde_json::Value>,
    pub tool_arguments: Option<serde_json::Value>,
    pub tool_result: Option<serde_json::Value>,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct GenAiChatSpec {
    pub role: CallRole,
    pub provider: ProviderName,
    pub request_model: ModelName,
    pub max_tokens: Option<u64>,
    pub temperature: Option<f64>,
    pub top_p: Option<f64>,
    pub stop_sequences: Vec<String>,
    pub conversation_id: Option<ConversationId>,
    pub request_id: Option<Uuid>,
    pub session_id: Option<NonEmptyString>,
    pub outcome: Option<GenAiChatOutcome>,
}

#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct GenAiChatOutcome {
    pub response_model: Option<ModelName>,
    pub response_id: Option<NonEmptyString>,
    pub finish_reasons: Vec<FinishReason>,
    pub usage: Option<GenAiUsage>,
    pub server_ttft: Option<Duration>,
    pub server_tpot: Option<Duration>,
    pub payload: Option<GenAiPayload>,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct GenAiTextCompletionSpec {
    pub role: CallRole,
    pub provider: ProviderName,
    pub request_model: ModelName,
    pub max_tokens: Option<u64>,
    pub conversation_id: Option<ConversationId>,
    pub request_id: Option<Uuid>,
    pub session_id: Option<NonEmptyString>,
    pub outcome: Option<GenAiChatOutcome>,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct GenAiInvokeAgentSpec {
    pub agent_name: AgentName,
    pub agent_id: Option<AgentId>,
    pub conversation_id: Option<ConversationId>,
    pub request_id: Option<Uuid>,
    pub payload: Option<GenAiPayload>,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct GenAiExecuteToolSpec {
    pub tool_name: ToolName,
    pub tool_type: ToolType,
    pub tool_call_id: Option<ToolCallId>,
    pub payload: Option<GenAiPayload>,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct GenAiEmbeddingsSpec {
    pub role: CallRole,
    pub provider: ProviderName,
    pub request_model: ModelName,
    pub input_tokens: Option<u64>,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct GenAiRerankSpec {
    pub role: CallRole,
    pub provider: ProviderName,
    pub request_model: ModelName,
    pub document_count: Option<u64>,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ClientOperationSpec {
    pub operation: NonEmptyString,
    pub conversation_id: Option<ConversationId>,
    pub request_id: Option<Uuid>,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct MeshHopSpec {
    pub role: CallRole,
    pub transport: NonEmptyString,
    pub target_node_id: Option<NonEmptyString>,
    pub model: Option<ModelName>,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct InferenceStageSpec {
    pub stage_name: NonEmptyString,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct NativeCallSpec {
    pub symbol: NonEmptyString,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct GpuCommandSpec {
    pub backend: GpuBackend,
    pub operation: NonEmptyString,
}

/// Strongly-typed domain payload carried by every finished span.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum SpanPayload {
    GenAiInvokeAgent(GenAiInvokeAgentSpec),
    GenAiChat(GenAiChatSpec),
    GenAiTextCompletion(GenAiTextCompletionSpec),
    GenAiEmbeddings(GenAiEmbeddingsSpec),
    GenAiRerank(GenAiRerankSpec),
    GenAiExecuteTool(GenAiExecuteToolSpec),
    ClientOperation(ClientOperationSpec),
    MeshHop(MeshHopSpec),
    InferenceStage(InferenceStageSpec),
    NativeCall(NativeCallSpec),
    GpuCommand(GpuCommandSpec),
    ProcessRoot,
    Custom,
}

/// Typed extension attribute value for supplemental structured metadata.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(untagged)]
pub enum AttrValue {
    Str(String),
    Int(i64),
    Float(f64),
    Bool(bool),
    StrList(Vec<String>),
    List(Vec<AttrValue>),
    Map(BTreeMap<String, AttrValue>),
}

impl AttrValue {
    pub fn to_json(&self) -> serde_json::Value {
        match self {
            Self::Str(v) => serde_json::Value::String(v.clone()),
            Self::Int(v) => serde_json::json!(v),
            Self::Float(v) => serde_json::json!(v),
            Self::Bool(v) => serde_json::Value::Bool(*v),
            Self::StrList(v) => serde_json::json!(v),
            Self::List(items) => {
                serde_json::Value::Array(items.iter().map(Self::to_json).collect())
            }
            Self::Map(map) => serde_json::Value::Object(
                map.iter()
                    .map(|(key, value)| (key.clone(), value.to_json()))
                    .collect(),
            ),
        }
    }

    pub fn from_json(value: serde_json::Value) -> Self {
        match value {
            serde_json::Value::String(v) => Self::Str(v),
            serde_json::Value::Bool(v) => Self::Bool(v),
            serde_json::Value::Number(v) => {
                if let Some(i) = v.as_i64() {
                    Self::Int(i)
                } else {
                    Self::Float(v.as_f64().unwrap_or_default())
                }
            }
            serde_json::Value::Array(items) => {
                Self::List(items.into_iter().map(Self::from_json).collect())
            }
            serde_json::Value::Null => Self::Str(String::new()),
            serde_json::Value::Object(map) => Self::Map(
                map.into_iter()
                    .map(|(key, value)| (key, Self::from_json(value)))
                    .collect(),
            ),
        }
    }
}

/// Emit canonical OpenTelemetry GenAI semantic-convention attributes for a
/// typed span payload.
pub fn semconv_attributes(payload: &SpanPayload) -> BTreeMap<String, AttrValue> {
    let mut attrs = BTreeMap::new();
    match payload {
        SpanPayload::GenAiInvokeAgent(spec) => {
            attrs.insert(
                semconv::GEN_AI_OPERATION_NAME.to_string(),
                AttrValue::Str(GenAiOperation::InvokeAgent.as_str().to_string()),
            );
            attrs.insert(
                semconv::GEN_AI_AGENT_NAME.to_string(),
                AttrValue::Str(spec.agent_name.as_str().to_string()),
            );
            if let Some(id) = spec.agent_id.as_ref() {
                attrs.insert(
                    semconv::GEN_AI_AGENT_ID.to_string(),
                    AttrValue::Str(id.as_str().to_string()),
                );
            }
            if let Some(conv) = spec.conversation_id.as_ref() {
                attrs.insert(
                    semconv::GEN_AI_CONVERSATION_ID.to_string(),
                    AttrValue::Str(conv.as_str().to_string()),
                );
            }
            insert_payload_attrs(&mut attrs, spec.payload.as_ref());
        }
        SpanPayload::GenAiChat(spec) => {
            attrs.insert(
                semconv::GEN_AI_OPERATION_NAME.to_string(),
                AttrValue::Str(GenAiOperation::Chat.as_str().to_string()),
            );
            insert_model_request_attrs(
                &mut attrs,
                &spec.provider,
                &spec.request_model,
                spec.max_tokens,
                spec.temperature,
                spec.top_p,
                &spec.stop_sequences,
                spec.conversation_id.as_ref(),
                spec.session_id.as_ref(),
            );
            if let Some(outcome) = spec.outcome.as_ref() {
                insert_model_outcome_attrs(&mut attrs, outcome);
            }
        }
        SpanPayload::GenAiTextCompletion(spec) => {
            attrs.insert(
                semconv::GEN_AI_OPERATION_NAME.to_string(),
                AttrValue::Str(GenAiOperation::TextCompletion.as_str().to_string()),
            );
            insert_model_request_attrs(
                &mut attrs,
                &spec.provider,
                &spec.request_model,
                spec.max_tokens,
                None,
                None,
                &[],
                spec.conversation_id.as_ref(),
                spec.session_id.as_ref(),
            );
            if let Some(outcome) = spec.outcome.as_ref() {
                insert_model_outcome_attrs(&mut attrs, outcome);
            }
        }
        SpanPayload::GenAiEmbeddings(spec) => {
            attrs.insert(
                semconv::GEN_AI_OPERATION_NAME.to_string(),
                AttrValue::Str(GenAiOperation::Embeddings.as_str().to_string()),
            );
            attrs.insert(
                semconv::GEN_AI_PROVIDER_NAME.to_string(),
                AttrValue::Str(spec.provider.as_str().to_string()),
            );
            attrs.insert(
                semconv::GEN_AI_REQUEST_MODEL.to_string(),
                AttrValue::Str(spec.request_model.as_str().to_string()),
            );
            if let Some(tokens) = spec.input_tokens {
                attrs.insert(
                    semconv::GEN_AI_USAGE_INPUT_TOKENS.to_string(),
                    AttrValue::Int(i64::try_from(tokens).unwrap_or(i64::MAX)),
                );
            }
        }
        SpanPayload::GenAiRerank(spec) => {
            attrs.insert(
                semconv::GEN_AI_OPERATION_NAME.to_string(),
                AttrValue::Str(GenAiOperation::Rerank.as_str().to_string()),
            );
            attrs.insert(
                semconv::GEN_AI_PROVIDER_NAME.to_string(),
                AttrValue::Str(spec.provider.as_str().to_string()),
            );
            attrs.insert(
                semconv::GEN_AI_REQUEST_MODEL.to_string(),
                AttrValue::Str(spec.request_model.as_str().to_string()),
            );
        }
        SpanPayload::GenAiExecuteTool(spec) => {
            attrs.insert(
                semconv::GEN_AI_OPERATION_NAME.to_string(),
                AttrValue::Str(GenAiOperation::ExecuteTool.as_str().to_string()),
            );
            attrs.insert(
                semconv::GEN_AI_TOOL_NAME.to_string(),
                AttrValue::Str(spec.tool_name.as_str().to_string()),
            );
            attrs.insert(
                semconv::GEN_AI_TOOL_TYPE.to_string(),
                AttrValue::Str(spec.tool_type.as_str().to_string()),
            );
            if let Some(id) = spec.tool_call_id.as_ref() {
                attrs.insert(
                    semconv::GEN_AI_TOOL_CALL_ID.to_string(),
                    AttrValue::Str(id.as_str().to_string()),
                );
            }
            insert_payload_attrs(&mut attrs, spec.payload.as_ref());
        }
        SpanPayload::ClientOperation(spec) => {
            if let Some(conv) = spec.conversation_id.as_ref() {
                attrs.insert(
                    semconv::GEN_AI_CONVERSATION_ID.to_string(),
                    AttrValue::Str(conv.as_str().to_string()),
                );
            }
        }
        SpanPayload::MeshHop(spec) => {
            if let Some(model) = spec.model.as_ref() {
                attrs.insert(
                    semconv::GEN_AI_REQUEST_MODEL.to_string(),
                    AttrValue::Str(model.as_str().to_string()),
                );
            }
        }
        SpanPayload::InferenceStage(_)
        | SpanPayload::NativeCall(_)
        | SpanPayload::GpuCommand(_)
        | SpanPayload::ProcessRoot
        | SpanPayload::Custom => {}
    }
    attrs
}

#[allow(clippy::too_many_arguments)]
fn insert_model_request_attrs(
    attrs: &mut BTreeMap<String, AttrValue>,
    provider: &ProviderName,
    request_model: &ModelName,
    max_tokens: Option<u64>,
    temperature: Option<f64>,
    top_p: Option<f64>,
    stop_sequences: &[String],
    conversation_id: Option<&ConversationId>,
    session_id: Option<&NonEmptyString>,
) {
    attrs.insert(
        semconv::GEN_AI_PROVIDER_NAME.to_string(),
        AttrValue::Str(provider.as_str().to_string()),
    );
    attrs.insert(
        semconv::GEN_AI_REQUEST_MODEL.to_string(),
        AttrValue::Str(request_model.as_str().to_string()),
    );
    if let Some(max_tokens) = max_tokens {
        attrs.insert(
            semconv::GEN_AI_REQUEST_MAX_TOKENS.to_string(),
            AttrValue::Int(i64::try_from(max_tokens).unwrap_or(i64::MAX)),
        );
    }
    if let Some(temperature) = temperature {
        attrs.insert(
            semconv::GEN_AI_REQUEST_TEMPERATURE.to_string(),
            AttrValue::Float(temperature),
        );
    }
    if let Some(top_p) = top_p {
        attrs.insert(
            semconv::GEN_AI_REQUEST_TOP_P.to_string(),
            AttrValue::Float(top_p),
        );
    }
    if !stop_sequences.is_empty() {
        attrs.insert(
            semconv::GEN_AI_REQUEST_STOP_SEQUENCES.to_string(),
            AttrValue::StrList(stop_sequences.to_vec()),
        );
    }
    if let Some(conv) = conversation_id {
        attrs.insert(
            semconv::GEN_AI_CONVERSATION_ID.to_string(),
            AttrValue::Str(conv.as_str().to_string()),
        );
    }
    if let Some(session_id) = session_id {
        attrs.insert(
            semconv::SESSION_ID.to_string(),
            AttrValue::Str(session_id.as_str().to_string()),
        );
    }
}

fn insert_model_outcome_attrs(attrs: &mut BTreeMap<String, AttrValue>, outcome: &GenAiChatOutcome) {
    if let Some(model) = outcome.response_model.as_ref() {
        attrs.insert(
            semconv::GEN_AI_RESPONSE_MODEL.to_string(),
            AttrValue::Str(model.as_str().to_string()),
        );
    }
    if let Some(id) = outcome.response_id.as_ref() {
        attrs.insert(
            semconv::GEN_AI_RESPONSE_ID.to_string(),
            AttrValue::Str(id.as_str().to_string()),
        );
    }
    if !outcome.finish_reasons.is_empty() {
        attrs.insert(
            semconv::GEN_AI_RESPONSE_FINISH_REASONS.to_string(),
            AttrValue::StrList(
                outcome
                    .finish_reasons
                    .iter()
                    .map(|reason| reason.as_str().to_string())
                    .collect(),
            ),
        );
    }
    if let Some(usage) = outcome.usage {
        attrs.insert(
            semconv::GEN_AI_USAGE_INPUT_TOKENS.to_string(),
            AttrValue::Int(i64::try_from(usage.input_tokens).unwrap_or(i64::MAX)),
        );
        attrs.insert(
            semconv::GEN_AI_USAGE_OUTPUT_TOKENS.to_string(),
            AttrValue::Int(i64::try_from(usage.output_tokens).unwrap_or(i64::MAX)),
        );
        if let Some(cached) = usage.cache_read_input_tokens {
            attrs.insert(
                semconv::GEN_AI_USAGE_CACHE_READ_INPUT_TOKENS.to_string(),
                AttrValue::Int(i64::try_from(cached).unwrap_or(i64::MAX)),
            );
        }
        if let Some(created) = usage.cache_creation_input_tokens {
            attrs.insert(
                semconv::GEN_AI_USAGE_CACHE_CREATION_INPUT_TOKENS.to_string(),
                AttrValue::Int(i64::try_from(created).unwrap_or(i64::MAX)),
            );
        }
    }
    if let Some(ttft) = outcome.server_ttft {
        attrs.insert(
            semconv::GEN_AI_SERVER_TIME_TO_FIRST_TOKEN.to_string(),
            AttrValue::Float(ttft.as_secs_f64()),
        );
    }
    if let Some(tpot) = outcome.server_tpot {
        attrs.insert(
            semconv::GEN_AI_SERVER_TIME_PER_OUTPUT_TOKEN.to_string(),
            AttrValue::Float(tpot.as_secs_f64()),
        );
    }
    insert_payload_attrs(attrs, outcome.payload.as_ref());
}

fn insert_payload_attrs(attrs: &mut BTreeMap<String, AttrValue>, payload: Option<&GenAiPayload>) {
    let Some(payload) = payload else {
        return;
    };
    if let Some(system) = payload.system_instructions.as_ref() {
        attrs.insert(
            semconv::GEN_AI_SYSTEM_INSTRUCTIONS.to_string(),
            AttrValue::from_json(system.clone()),
        );
    }
    if let Some(input) = payload.input_messages.as_ref() {
        attrs.insert(
            semconv::GEN_AI_INPUT_MESSAGES.to_string(),
            AttrValue::from_json(input.clone()),
        );
    }
    if let Some(output) = payload.output_messages.as_ref() {
        attrs.insert(
            semconv::GEN_AI_OUTPUT_MESSAGES.to_string(),
            AttrValue::from_json(output.clone()),
        );
    }
    if let Some(args) = payload.tool_arguments.as_ref() {
        attrs.insert(
            semconv::GEN_AI_TOOL_CALL_ARGUMENTS.to_string(),
            AttrValue::from_json(args.clone()),
        );
    }
    if let Some(result) = payload.tool_result.as_ref() {
        attrs.insert(
            semconv::GEN_AI_TOOL_CALL_RESULT.to_string(),
            AttrValue::from_json(result.clone()),
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn typed_strings_reject_empty_and_control_characters() {
        assert_eq!(ModelName::parse("   "), Err(TypedStringError::Empty));
        assert_eq!(
            ModelName::parse("bad\nmodel"),
            Err(TypedStringError::ControlCharacter)
        );
        assert!(ErrorType::parse("x".repeat(ErrorType::MAX_BYTES + 1)).is_err());
        assert_eq!(ModelName::parse(" qwen3 ").unwrap().as_str(), "qwen3");
    }

    #[test]
    fn genai_chat_payload_maps_to_otel_semconv_attributes() {
        let payload = SpanPayload::GenAiChat(GenAiChatSpec {
            role: CallRole::Server,
            provider: ProviderName::Skippy,
            request_model: ModelName::parse("org/model:Q4").unwrap(),
            max_tokens: Some(256),
            temperature: Some(0.2),
            top_p: None,
            stop_sequences: vec!["END".to_string()],
            conversation_id: Some(ConversationId::parse("conv-1").unwrap()),
            request_id: None,
            session_id: Some(NonEmptyString::parse("sess-hash").unwrap()),
            outcome: Some(GenAiChatOutcome {
                response_model: Some(ModelName::parse("org/model:Q4").unwrap()),
                response_id: None,
                finish_reasons: vec![FinishReason::Stop],
                usage: Some(GenAiUsage {
                    input_tokens: 120,
                    output_tokens: 30,
                    cache_read_input_tokens: Some(96),
                    cache_creation_input_tokens: None,
                }),
                server_ttft: Some(Duration::from_millis(45)),
                server_tpot: None,
                payload: None,
            }),
        });
        let attrs = semconv_attributes(&payload);
        assert_eq!(
            attrs[semconv::GEN_AI_OPERATION_NAME],
            AttrValue::Str("chat".to_string())
        );
        assert_eq!(
            attrs[semconv::GEN_AI_PROVIDER_NAME],
            AttrValue::Str("skippy".to_string())
        );
        assert_eq!(
            attrs[semconv::GEN_AI_USAGE_INPUT_TOKENS],
            AttrValue::Int(120)
        );
        assert_eq!(
            attrs[semconv::GEN_AI_USAGE_OUTPUT_TOKENS],
            AttrValue::Int(30)
        );
        assert_eq!(
            attrs[semconv::GEN_AI_USAGE_CACHE_READ_INPUT_TOKENS],
            AttrValue::Int(96)
        );
        assert_eq!(
            attrs[semconv::GEN_AI_RESPONSE_FINISH_REASONS],
            AttrValue::StrList(vec!["stop".to_string()])
        );
    }
}
