use std::{
    collections::BTreeMap,
    time::{SystemTime, UNIX_EPOCH},
};

use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};

use crate::errors::InferenceError;

const MAX_AGENT_SESSION_ID_BYTES: usize = 512;
const INTERNAL_AGENT_SESSION_ID: &str = "mesh_internal_agent_session_id";
const INTERNAL_AGENT_SESSION_SOURCE: &str = "mesh_internal_agent_session_source";
const INTERNAL_AGENT_SESSION_TRUSTED: &str = "mesh_internal_agent_session_trusted";

/// Where the OpenAI frontend obtained a stable, caller-authenticated session
/// identity. The identity is routing/lifecycle metadata, not a request ID. A
/// protocol-native conversation ID may also be used to derive a prompt-cache
/// key, but the two uses remain separate policy decisions.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum AgentSessionSource {
    /// A header explicitly configured as trusted by the endpoint operator.
    TrustedHeader(String),
    /// The protocol-native `conversation.id` from an OpenAI Responses request.
    ResponsesConversation,
}

/// Stable opaque identity supplied by the agent or its trusted upstream proxy.
/// Authentication remains the endpoint operator's responsibility.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AgentSessionIdentity {
    id: String,
    source: AgentSessionSource,
}

impl AgentSessionIdentity {
    pub fn new(id: impl Into<String>, source: AgentSessionSource) -> Result<Self, InferenceError> {
        let id = id.into();
        let trimmed = id.trim();
        if trimmed.is_empty()
            || trimmed.len() > MAX_AGENT_SESSION_ID_BYTES
            || trimmed.chars().any(char::is_control)
        {
            return Err(InferenceError::invalid_request(
                "agent session identity must be non-empty, printable, and at most 512 bytes",
            ));
        }
        Ok(Self {
            id: trimmed.to_owned(),
            source,
        })
    }

    #[must_use]
    pub fn id(&self) -> &str {
        &self.id
    }

    #[must_use]
    pub fn source(&self) -> &AgentSessionSource {
        &self.source
    }
}

impl AgentSessionSource {
    #[must_use]
    pub(crate) fn label(&self) -> &str {
        match self {
            Self::TrustedHeader(header) => header,
            Self::ResponsesConversation => "responses.conversation",
        }
    }
}

pub(crate) fn set_agent_session_metadata(
    extra: &mut BTreeMap<String, Value>,
    identity: Option<AgentSessionIdentity>,
) {
    extra.remove(INTERNAL_AGENT_SESSION_ID);
    extra.remove(INTERNAL_AGENT_SESSION_SOURCE);
    extra.remove(INTERNAL_AGENT_SESSION_TRUSTED);
    if let Some(identity) = identity {
        extra.insert(
            INTERNAL_AGENT_SESSION_SOURCE.to_owned(),
            Value::String(identity.source().label().to_owned()),
        );
        extra.insert(
            INTERNAL_AGENT_SESSION_ID.to_owned(),
            Value::String(identity.id().to_owned()),
        );
    }
}

pub(crate) fn agent_session_metadata(extra: &BTreeMap<String, Value>) -> Option<&str> {
    extra.get(INTERNAL_AGENT_SESSION_ID).and_then(Value::as_str)
}

pub(crate) fn agent_session_source_metadata(extra: &BTreeMap<String, Value>) -> Option<&str> {
    extra
        .get(INTERNAL_AGENT_SESSION_SOURCE)
        .and_then(Value::as_str)
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(untagged)]
pub enum StopSequence {
    One(String),
    Many(Vec<String>),
}

impl StopSequence {
    /// Build the wire representation used by both chat and completion
    /// requests from a stage/config default list.
    pub fn from_values(values: Vec<String>) -> Self {
        if values.len() == 1 {
            Self::One(values.into_iter().next().unwrap_or_default())
        } else {
            Self::Many(values)
        }
    }

    pub fn values(&self) -> Vec<&str> {
        match self {
            StopSequence::One(value) => vec![value.as_str()],
            StopSequence::Many(values) => values.iter().map(String::as_str).collect(),
        }
    }
}

/// Normalize the OpenAI/provider reasoning aliases that arrive in a raw JSON
/// request before typed request deserialization or backend dispatch.
///
/// Use the serving policy for forwarded Chat requests as well.
pub(crate) fn normalize_reasoning_compat_fields(
    object: &mut Map<String, Value>,
) -> Result<bool, InferenceError> {
    let reasoning: Option<ReasoningConfig> = parse_reasoning_field(object, "reasoning")?;
    let effort: Option<ReasoningEffort> = parse_reasoning_field(object, "reasoning_effort")?;
    let extra = THINKING_BOOLEAN_ALIASES
        .iter()
        .copied()
        .chain(["thinking_budget", "chat_template_kwargs"])
        .filter_map(|field| {
            object
                .get(field)
                .map(|value| (field.to_string(), value.clone()))
        })
        .collect();
    let options = normalize_reasoning_template_options(reasoning.as_ref(), effort, &extra)?;
    let Some(enabled) = options.enable_thinking else {
        return Ok(false);
    };
    let mut kwargs = options.chat_template_kwargs;
    kwargs.insert("enable_thinking".into(), Value::Bool(enabled));
    let kwargs = Value::Object(kwargs.into_iter().collect());
    if object.get("chat_template_kwargs") == Some(&kwargs) {
        return Ok(false);
    }
    object.insert("chat_template_kwargs".into(), kwargs);
    Ok(true)
}

fn parse_reasoning_field<T: serde::de::DeserializeOwned>(
    object: &Map<String, Value>,
    field: &'static str,
) -> Result<Option<T>, InferenceError> {
    object
        .get(field)
        .map(|value| serde_json::from_value(value.clone()))
        .transpose()
        .map_err(|error| {
            InferenceError::invalid_request(format!("invalid {field}: {error}")).with_param(field)
        })
        .map(Option::flatten)
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Default)]
pub struct StreamOptions {
    pub include_usage: Option<bool>,
    #[serde(flatten)]
    pub extra: std::collections::BTreeMap<String, Value>,
}

impl StreamOptions {
    /// The `stream_options` members this frontend accepts. `include_usage` is
    /// the typed field; OpenAI's `include_obfuscation` rides in `extra` and is
    /// read by [`Self::include_obfuscation`].
    pub(crate) const KNOWN_MEMBERS: [&str; 1] = ["include_obfuscation"];

    pub fn include_usage(&self) -> bool {
        self.include_usage.unwrap_or(false)
    }

    /// OpenAI's `stream_options.include_obfuscation` transport control
    /// (default on, matching OpenAI). Kept in `extra` so the backend request
    /// keeps the caller's spelling and defaults stay absent on the wire.
    pub fn include_obfuscation(&self) -> bool {
        self.extra
            .get("include_obfuscation")
            .and_then(Value::as_bool)
            .unwrap_or(true)
    }

    /// Reject members this frontend does not implement, mirroring OpenAI's
    /// `unknown_parameter` code for unrecognized `stream_options` members.
    pub(crate) fn validate_members(&self) -> Result<(), InferenceError> {
        for member in self.extra.keys() {
            if !Self::KNOWN_MEMBERS.contains(&member.as_str()) {
                let dotted = format!("stream_options.{member}");
                return Err(InferenceError::invalid_request(format!(
                    "Unrecognized request argument supplied: {dotted}"
                ))
                .with_code("unknown_parameter")
                .with_param(dotted));
            }
        }
        Ok(())
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq, Default)]
pub struct ReasoningConfig {
    pub enabled: Option<bool>,
    pub effort: Option<ReasoningEffort>,
    pub max_tokens: Option<u32>,
    pub exclude: Option<bool>,
    #[serde(flatten)]
    pub extra: std::collections::BTreeMap<String, Value>,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum ReasoningEffort {
    None,
    Minimal,
    Low,
    Medium,
    High,
    Xhigh,
    Max,
}

#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct ReasoningTemplateOptions {
    pub enable_thinking: Option<bool>,
    pub chat_template_kwargs: BTreeMap<String, Value>,
}

pub const THINKING_BOOLEAN_ALIASES: &[&str] = &[
    "enable_thinking",
    "enableThinking",
    "enable_reasoning",
    "use_reasoning",
    "reasoning_enabled",
    "use_thinking",
    "thinking_enabled",
    "enable_think",
    "think_enabled",
];

pub(crate) const LEGACY_REASONING_BUDGET_FIELDS: [&str; 4] = [
    "reasoning_budget_tokens",
    "thinking_budget_tokens",
    "reasoning_budget",
    "thinking_budget",
];

pub fn normalize_reasoning_template_options(
    reasoning: Option<&ReasoningConfig>,
    reasoning_effort: Option<ReasoningEffort>,
    extra: &BTreeMap<String, Value>,
) -> Result<ReasoningTemplateOptions, InferenceError> {
    let mut options = ReasoningTemplateOptions::default();

    if let Some(reasoning) = reasoning {
        options.enable_thinking = reasoning.enabled.or(reasoning.max_tokens.map(|n| n != 0));
    }

    for field in THINKING_BOOLEAN_ALIASES {
        if let Some(enable_thinking) = optional_bool_extra(extra, field)? {
            options.enable_thinking = Some(enable_thinking);
        }
    }
    if optional_u32_extra(extra, "thinking_budget")? == Some(0) {
        options.enable_thinking = Some(false);
    }

    if let Some(value) = extra
        .get("chat_template_kwargs")
        .filter(|value| !value.is_null())
    {
        let object = value.as_object().ok_or_else(|| {
            InferenceError::invalid_request("chat_template_kwargs must be an object")
        })?;
        for (field, value) in object {
            options
                .chat_template_kwargs
                .insert(field.clone(), value.clone());
        }
        for field in THINKING_BOOLEAN_ALIASES {
            if let Some(value) = object.get(*field) {
                let enabled = value.as_bool().ok_or_else(|| {
                    InferenceError::invalid_request(format!(
                        "chat_template_kwargs.{field} must be a boolean"
                    ))
                })?;
                options.enable_thinking = Some(enabled);
            }
        }
    }

    let disabled =
        reasoning.is_some_and(|value| value.enabled == Some(false) || value.max_tokens == Some(0));
    if disabled {
        options.enable_thinking = Some(false);
    }
    let effort = reasoning_effort.or_else(|| reasoning.and_then(|value| value.effort));
    if let Some(effort) = effort {
        let effort = if disabled {
            ReasoningEffort::None
        } else {
            effort
        };
        options.enable_thinking = Some(effort != ReasoningEffort::None);
        options
            .chat_template_kwargs
            .insert("reasoning_effort".to_string(), Value::from(effort.as_str()));
    }
    if let Some(enabled) = options.enable_thinking {
        for field in THINKING_BOOLEAN_ALIASES {
            if let Some(value) = options.chat_template_kwargs.get_mut(*field) {
                *value = Value::Bool(enabled);
            }
        }
    }

    Ok(options)
}

impl ReasoningEffort {
    pub const OPEN_RESPONSES: [Self; 5] =
        [Self::None, Self::Low, Self::Medium, Self::High, Self::Xhigh];

    pub const fn as_str(self) -> &'static str {
        match self {
            Self::None => "none",
            Self::Minimal => "minimal",
            Self::Low => "low",
            Self::Medium => "medium",
            Self::High => "high",
            Self::Xhigh => "xhigh",
            Self::Max => "max",
        }
    }
}

fn optional_u32_extra(
    extra: &BTreeMap<String, Value>,
    field: &str,
) -> Result<Option<u32>, InferenceError> {
    extra
        .get(field)
        .filter(|value| !value.is_null())
        .map(|value| {
            serde_json::from_value::<u32>(value.clone())
                .map_err(|_| InferenceError::invalid_request(format!("{field} must be an integer")))
        })
        .transpose()
}

fn optional_bool_extra(
    extra: &BTreeMap<String, Value>,
    field: &str,
) -> Result<Option<bool>, InferenceError> {
    extra
        .get(field)
        .filter(|value| !value.is_null())
        .map(|value| {
            value.as_bool().ok_or_else(|| {
                InferenceError::invalid_request(format!("{field} must be a boolean"))
            })
        })
        .transpose()
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq, Default)]
pub struct Usage {
    pub prompt_tokens: u32,
    pub completion_tokens: u32,
    pub total_tokens: u32,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub prompt_tokens_details: Option<PromptTokensDetails>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub completion_tokens_details: Option<CompletionTokensDetails>,
}

impl Usage {
    pub fn new(prompt_tokens: u32, completion_tokens: u32) -> Self {
        Self {
            prompt_tokens,
            completion_tokens,
            total_tokens: prompt_tokens.saturating_add(completion_tokens),
            prompt_tokens_details: None,
            completion_tokens_details: None,
        }
    }

    pub fn with_cached_tokens(mut self, cached_tokens: u32) -> Self {
        self.prompt_tokens_details = Some(PromptTokensDetails {
            cached_tokens,
            audio_tokens: 0,
        });
        self
    }

    /// Fill the OpenAI Chat Completions usage-detail objects. `prompt_tokens`
    /// stays the first fan-out choice's count (OpenAI counts each prompt
    /// once), so callers merging multi-choice usage update completion tokens
    /// before calling this.
    ///
    /// Only the chat/completions HTTP paths set these details; the embeddings
    /// endpoint shares [`Usage`] and its OpenAI usage object carries none of
    /// them, so embeddings callers keep the details `None` (omitted).
    pub fn with_chat_details(mut self) -> Self {
        let cached_tokens = self
            .prompt_tokens_details
            .as_ref()
            .map(|details| details.cached_tokens)
            .unwrap_or(0);
        self.prompt_tokens_details = Some(PromptTokensDetails {
            cached_tokens,
            audio_tokens: 0,
        });
        self.completion_tokens_details = Some(CompletionTokensDetails {
            reasoning_tokens: 0,
            audio_tokens: 0,
            accepted_prediction_tokens: 0,
            rejected_prediction_tokens: 0,
        });
        self
    }

    /// Merge one fan-out choice's usage into an aggregate: the prompt is
    /// counted once (kept from the first choice), completion tokens sum.
    pub(crate) fn merge_choice_usage(&mut self, choice: &Usage) {
        self.completion_tokens = self
            .completion_tokens
            .saturating_add(choice.completion_tokens);
        self.total_tokens = self.prompt_tokens.saturating_add(self.completion_tokens);
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq, Default)]
pub struct PromptTokensDetails {
    pub cached_tokens: u32,
    pub audio_tokens: u32,
}

/// OpenAI's `usage.completion_tokens_details` object on Chat Completions.
/// This backend folds reasoning tokens into `completion_tokens`, so every
/// field is reported as zero rather than omitted (OpenAI always emits the
/// object on chat responses).
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq, Default)]
pub struct CompletionTokensDetails {
    pub reasoning_tokens: u32,
    pub audio_tokens: u32,
    pub accepted_prediction_tokens: u32,
    pub rejected_prediction_tokens: u32,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum PromptCacheRetention {
    InMemory,
    #[serde(rename = "24h")]
    TwentyFourHours,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum FinishReason {
    Stop,
    Length,
    ToolCalls,
    ContentFilter,
}

impl FinishReason {
    pub fn as_str(self) -> &'static str {
        match self {
            FinishReason::Stop => "stop",
            FinishReason::Length => "length",
            FinishReason::ToolCalls => "tool_calls",
            FinishReason::ContentFilter => "content_filter",
        }
    }
}

pub fn completion_id(prefix: &str) -> String {
    format!("{prefix}-{}", now_unix_millis())
}

pub fn now_unix_secs() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_secs()
}

fn now_unix_millis() -> u128 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_millis()
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn normalize_reasoning_disables_thinking() {
        let reasoning = ReasoningConfig {
            enabled: Some(false),
            ..ReasoningConfig::default()
        };

        let options =
            normalize_reasoning_template_options(Some(&reasoning), None, &BTreeMap::new()).unwrap();

        assert_eq!(options.enable_thinking, Some(false));
    }

    #[test]
    fn normalize_reasoning_effort_none_disables_thinking() {
        let options = normalize_reasoning_template_options(
            None,
            Some(ReasoningEffort::None),
            &BTreeMap::new(),
        )
        .unwrap();

        assert_eq!(options.enable_thinking, Some(false));
    }

    #[test]
    fn normalize_explicit_disable_wins_over_provider_and_template_toggles() {
        let reasoning = ReasoningConfig {
            enabled: Some(false),
            ..ReasoningConfig::default()
        };
        let mut extra = BTreeMap::new();
        extra.insert("enable_thinking".to_string(), json!(true));
        extra.insert(
            "chat_template_kwargs".to_string(),
            json!({"enableThinking": true}),
        );

        let options = normalize_reasoning_template_options(
            Some(&reasoning),
            Some(ReasoningEffort::High),
            &extra,
        )
        .unwrap();

        assert_eq!(options.enable_thinking, Some(false));
        assert_eq!(options.chat_template_kwargs["enableThinking"], json!(false));
        assert_eq!(
            options.chat_template_kwargs["reasoning_effort"],
            json!("none")
        );
    }

    #[test]
    fn normalize_chat_template_kwargs_aliases() {
        let mut extra = BTreeMap::new();
        extra.insert(
            "chat_template_kwargs".to_string(),
            json!({"enable_thinking": false}),
        );

        let options = normalize_reasoning_template_options(None, None, &extra).unwrap();

        assert_eq!(options.enable_thinking, Some(false));
    }

    #[test]
    fn normalize_typed_effort_wins_and_preserves_unrelated_template_kwargs() {
        let mut extra = BTreeMap::new();
        extra.insert(
            "chat_template_kwargs".to_string(),
            json!({"reasoning_effort": "custom", "temperature": 0.2}),
        );

        let options =
            normalize_reasoning_template_options(None, Some(ReasoningEffort::Max), &extra).unwrap();

        assert_eq!(options.enable_thinking, Some(true));
        assert_eq!(
            options.chat_template_kwargs.get("reasoning_effort"),
            Some(&json!("max"))
        );
        assert_eq!(
            options.chat_template_kwargs.get("temperature"),
            Some(&json!(0.2))
        );
    }

    #[test]
    fn normalize_thinking_budget_zero_disables_thinking() {
        let reasoning = ReasoningConfig {
            enabled: Some(true),
            ..ReasoningConfig::default()
        };
        let mut extra = BTreeMap::new();
        extra.insert("thinking_budget".to_string(), json!(0));

        let options = normalize_reasoning_template_options(Some(&reasoning), None, &extra).unwrap();

        assert_eq!(options.enable_thinking, Some(false));
    }

    #[test]
    fn stop_sequence_from_values_preserves_single_and_many_wire_shapes() {
        assert_eq!(
            StopSequence::from_values(vec!["stop".to_string()]),
            StopSequence::One("stop".to_string())
        );
        assert_eq!(
            StopSequence::from_values(vec!["a".to_string(), "b".to_string()]),
            StopSequence::Many(vec!["a".to_string(), "b".to_string()])
        );
    }

    #[test]
    fn reasoning_compatibility_golden_table() {
        let cases = [
            (
                json!({"reasoning_effort": "none"}),
                json!({
                    "reasoning_effort": "none",
                    "chat_template_kwargs": {"enable_thinking": false, "reasoning_effort": "none"}
                }),
                true,
            ),
            (
                json!({
                    "reasoning_effort": "high",
                    "chat_template_kwargs": {"enable_thinking": false, "custom": 7}
                }),
                json!({
                    "reasoning_effort": "high",
                    "chat_template_kwargs": {"enable_thinking": true, "reasoning_effort": "high", "custom": 7}
                }),
                true,
            ),
        ];

        for (input, expected, expected_changed) in cases {
            let mut object = input.as_object().expect("object fixture").clone();
            let changed = normalize_reasoning_compat_fields(&mut object).unwrap();
            assert_eq!(Value::Object(object), expected);
            assert_eq!(changed, expected_changed);
        }
    }
}
