//! Validation shared by owned generation inputs and their wire adapters.

use super::content::{GenerationMessage, messages_to_plain_prompt};
use crate::common::StreamOptions;
use crate::errors::InferenceError;
use serde_json::Value;

/// Highest fan-out fan Skippy serves. OpenAI documents `n` up to 128 for chat
/// models; sequential generation on one backend makes the same bound a
/// practical guard against absurd fan-out counts.
pub(crate) const MAX_CHOICES: u32 = 128;

/// Only the fields validation reads, borrowed without copying payloads.
pub(crate) struct RequestValidation<'a> {
    pub(crate) model: &'a str,
    pub(crate) messages: &'a [GenerationMessage],
    /// Whether the caller supplied `messages` at all. Chat Completions
    /// distinguishes an absent field (`missing_required_parameter`) from an
    /// empty array (`empty_array`); owned generation requests always set this.
    pub(crate) messages_present: bool,
    pub(crate) max_tokens: Option<u32>,
    pub(crate) max_completion_tokens: Option<u32>,
    pub(crate) n: Option<u32>,
    pub(crate) logprobs: Option<bool>,
    pub(crate) top_logprobs: Option<u32>,
    pub(crate) tools: Option<&'a Value>,
    pub(crate) response_format: Option<&'a Value>,
    pub(crate) temperature: Option<f32>,
    pub(crate) top_p: Option<f32>,
    pub(crate) presence_penalty: Option<f32>,
    pub(crate) frequency_penalty: Option<f32>,
    pub(crate) stream: bool,
    pub(crate) stream_options: Option<&'a StreamOptions>,
    pub(crate) metadata: Option<&'a Value>,
    pub(crate) store: Option<bool>,
}

impl RequestValidation<'_> {
    pub(crate) fn validate(self) -> Result<(), InferenceError> {
        if self.model.trim().is_empty() {
            return Err(
                InferenceError::invalid_request("you must provide a model parameter")
                    .without_code(),
            );
        }
        if !self.messages_present {
            return Err(
                InferenceError::invalid_request("Missing required parameter: 'messages'.")
                    .with_code("missing_required_parameter")
                    .with_param("messages"),
            );
        }
        if self.messages.is_empty() {
            return Err(InferenceError::invalid_request(
                "Invalid messages: empty array. Expected an array with minimum length 1, but got an empty array instead.",
            )
            .with_code("empty_array")
            .with_param("messages"));
        }
        if matches!(self.max_tokens, Some(0)) || matches!(self.max_completion_tokens, Some(0)) {
            return Err(InferenceError::invalid_request(
                "max_tokens must be greater than zero",
            ));
        }
        if self.n.is_some_and(|n| n == 0) {
            return Err(InferenceError::invalid_request(
                "n must be greater than zero",
            ));
        }
        if self.n.is_some_and(|n| n > MAX_CHOICES) {
            return Err(InferenceError::invalid_request(format!(
                "Invalid value for 'n': must be between 1 and {MAX_CHOICES}."
            ))
            .with_param("n"));
        }
        validate_sampling_params(
            self.temperature,
            self.top_p,
            self.presence_penalty,
            self.frequency_penalty,
        )?;
        if self.top_logprobs.is_some() && !self.logprobs.unwrap_or(false) {
            return Err(InferenceError::invalid_request(
                "top_logprobs requires logprobs=true",
            ));
        }
        validate_stream_options(self.stream, self.stream_options)?;
        validate_metadata_requires_store(self.metadata, self.store)?;
        if let Some(tools) = self.tools {
            validate_tools_value(tools)
                .map_err(|message| InferenceError::invalid_request(message).with_param("tools"))?;
        }
        if self
            .response_format
            .is_some_and(invalid_response_format_value)
        {
            return Err(InferenceError::invalid_request(
                "response_format must be an object with a type field",
            ));
        }
        let prompt_is_empty = messages_to_plain_prompt(self.messages).trim().is_empty();
        let media_can_supply_prompt = crate::hooks::first_chat_media(self.messages).is_some();
        if prompt_is_empty && !media_can_supply_prompt {
            return Err(InferenceError::invalid_request(
                "messages produced an empty prompt",
            ));
        }
        Ok(())
    }
}

/// OpenAI's documented sampling ranges: temperature [0, 2], top_p [0, 1] and
/// both penalties [-2, 2], with OpenAI's `decimal_above_max_value` /
/// `decimal_below_min_value` codes.
pub(crate) fn validate_sampling_params(
    temperature: Option<f32>,
    top_p: Option<f32>,
    presence_penalty: Option<f32>,
    frequency_penalty: Option<f32>,
) -> Result<(), InferenceError> {
    validate_decimal_range("temperature", temperature, 0.0, 2.0)?;
    validate_decimal_range("top_p", top_p, 0.0, 1.0)?;
    validate_decimal_range("presence_penalty", presence_penalty, -2.0, 2.0)?;
    validate_decimal_range("frequency_penalty", frequency_penalty, -2.0, 2.0)?;
    Ok(())
}

fn validate_decimal_range(
    param: &str,
    value: Option<f32>,
    min: f32,
    max: f32,
) -> Result<(), InferenceError> {
    let Some(value) = value else {
        return Ok(());
    };
    if value > max {
        return Err(
            InferenceError::invalid_request(format!(
                "Invalid {param}: decimal above maximum value. Expected a value <= {max}, but got {value} instead."
            ))
            .with_code("decimal_above_max_value")
            .with_param(param),
        );
    }
    if value < min {
        return Err(
            InferenceError::invalid_request(format!(
                "Invalid {param}: decimal below minimum value. Expected a value >= {min}, but got {value} instead."
            ))
            .with_code("decimal_below_min_value")
            .with_param(param),
        );
    }
    Ok(())
}

pub(crate) fn validate_stream_options(
    stream: bool,
    stream_options: Option<&StreamOptions>,
) -> Result<(), InferenceError> {
    let Some(stream_options) = stream_options else {
        return Ok(());
    };
    if !stream {
        return Err(InferenceError::invalid_request(
            "The stream_options parameter is only allowed when stream is enabled.",
        )
        .without_code()
        .with_param("stream_options"));
    }
    stream_options.validate_members()
}

/// OpenAI allows `metadata` only on stored completions. This backend has no
/// completion store, so an explicit `store: false` with `metadata` mirrors
/// OpenAI's rejection; `metadata` without `store` (the default-on case) is
/// accepted and carried as request metadata.
fn validate_metadata_requires_store(
    metadata: Option<&Value>,
    store: Option<bool>,
) -> Result<(), InferenceError> {
    if metadata.is_some_and(|value| !value.is_null()) && store == Some(false) {
        return Err(InferenceError::invalid_request(
            "The metadata parameter is only allowed when store is enabled.",
        )
        .without_code()
        .with_param("metadata"));
    }
    Ok(())
}

fn invalid_response_format_value(value: &Value) -> bool {
    !value
        .as_object()
        .and_then(|object| object.get("type"))
        .is_some_and(Value::is_string)
}

fn validate_tools_value(value: &Value) -> Result<(), String> {
    let Some(tools) = value.as_array() else {
        return Err("tools must be an array".to_string());
    };
    for (index, tool) in tools.iter().enumerate() {
        let Some(tool) = tool.as_object() else {
            return Err(format!("tools[{index}] must be an object"));
        };
        if tool.get("type").and_then(Value::as_str) != Some("function") {
            return Err(format!("tools[{index}].type must be `function`"));
        }
        let Some(function) = tool.get("function").and_then(Value::as_object) else {
            return Err(format!("tools[{index}].function must be an object"));
        };
        if function
            .get("name")
            .and_then(Value::as_str)
            .is_none_or(|name| name.trim().is_empty())
        {
            return Err(format!(
                "tools[{index}].function.name must be a non-empty string"
            ));
        }
        if function
            .get("parameters")
            .is_some_and(|parameters| !parameters.is_object())
        {
            return Err(format!(
                "tools[{index}].function.parameters must be an object"
            ));
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::generation::content::{GenerationMessage, MessageContent};

    fn base_validation<'a>(
        model: &'a str,
        messages: &'a [GenerationMessage],
    ) -> RequestValidation<'a> {
        RequestValidation {
            model,
            messages,
            messages_present: true,
            max_tokens: None,
            max_completion_tokens: None,
            n: None,
            logprobs: None,
            top_logprobs: None,
            tools: None,
            response_format: None,
            temperature: None,
            top_p: None,
            presence_penalty: None,
            frequency_penalty: None,
            stream: false,
            stream_options: None,
            metadata: None,
            store: None,
        }
    }

    fn user_message() -> GenerationMessage {
        GenerationMessage {
            role: "user".to_string(),
            content: Some(MessageContent::Text("hello".to_string())),
            extra: Default::default(),
        }
    }

    #[test]
    fn missing_model_matches_openai_envelope() {
        let model = String::new();
        let messages = vec![user_message()];
        let error = base_validation(&model, &messages).validate().unwrap_err();
        assert_eq!(error.message(), "you must provide a model parameter");
        let body = serde_json::to_value(error.body()).unwrap();
        assert_eq!(body["error"]["code"], serde_json::Value::Null);
    }

    #[test]
    fn missing_messages_matches_openai_envelope() {
        let model = "fixture-model".to_string();
        let mut validation = base_validation(&model, &[]);
        validation.messages_present = false;
        let error = validation.validate().unwrap_err();
        assert_eq!(error.message(), "Missing required parameter: 'messages'.");
        let body = serde_json::to_value(error.body()).unwrap();
        assert_eq!(body["error"]["code"], "missing_required_parameter");
        assert_eq!(body["error"]["param"], "messages");
    }

    #[test]
    fn empty_messages_matches_openai_envelope() {
        let model = "fixture-model".to_string();
        let error = base_validation(&model, &[]).validate().unwrap_err();
        assert_eq!(
            error.message(),
            "Invalid messages: empty array. Expected an array with minimum length 1, but got an empty array instead."
        );
        let body = serde_json::to_value(error.body()).unwrap();
        assert_eq!(body["error"]["code"], "empty_array");
        assert_eq!(body["error"]["param"], "messages");
    }

    #[test]
    fn n_above_one_is_fanned_out_not_rejected() {
        let model = "fixture-model".to_string();
        let messages = vec![user_message()];
        let mut validation = base_validation(&model, &messages);
        validation.n = Some(4);
        validation.validate().unwrap();
    }

    #[test]
    fn n_is_capped() {
        let model = "fixture-model".to_string();
        let messages = vec![user_message()];
        let mut validation = base_validation(&model, &messages);
        validation.n = Some(MAX_CHOICES + 1);
        let error = validation.validate().unwrap_err();
        let body = serde_json::to_value(error.body()).unwrap();
        assert_eq!(body["error"]["param"], "n");
    }

    #[test]
    fn temperature_above_two_matches_openai_code() {
        let model = "fixture-model".to_string();
        let messages = vec![user_message()];
        let mut validation = base_validation(&model, &messages);
        validation.temperature = Some(2.5);
        let error = validation.validate().unwrap_err();
        assert_eq!(
            error.message(),
            "Invalid temperature: decimal above maximum value. Expected a value <= 2, but got 2.5 instead."
        );
        let body = serde_json::to_value(error.body()).unwrap();
        assert_eq!(body["error"]["code"], "decimal_above_max_value");
        assert_eq!(body["error"]["param"], "temperature");
    }

    #[test]
    fn temperature_below_zero_matches_openai_code() {
        let model = "fixture-model".to_string();
        let messages = vec![user_message()];
        let mut validation = base_validation(&model, &messages);
        validation.temperature = Some(-0.5);
        let error = validation.validate().unwrap_err();
        let body = serde_json::to_value(error.body()).unwrap();
        assert_eq!(body["error"]["code"], "decimal_below_min_value");
        assert_eq!(body["error"]["param"], "temperature");
    }

    #[test]
    fn penalties_are_bounded() {
        let model = "fixture-model".to_string();
        let messages = vec![user_message()];
        let mut validation = base_validation(&model, &messages);
        validation.presence_penalty = Some(2.0);
        validation.frequency_penalty = Some(-2.0);
        validation.validate().unwrap();
        let mut over = base_validation(&model, &messages);
        over.presence_penalty = Some(2.5);
        let error = over.validate().unwrap_err();
        assert_eq!(
            error.message(),
            "Invalid presence_penalty: decimal above maximum value. Expected a value <= 2, but got 2.5 instead."
        );
    }

    #[test]
    fn stream_options_requires_stream() {
        let model = "fixture-model".to_string();
        let messages = vec![user_message()];
        let options = StreamOptions::default();
        let mut validation = base_validation(&model, &messages);
        validation.stream_options = Some(&options);
        let error = validation.validate().unwrap_err();
        assert_eq!(
            error.message(),
            "The stream_options parameter is only allowed when stream is enabled."
        );
        let body = serde_json::to_value(error.body()).unwrap();
        assert_eq!(body["error"]["code"], serde_json::Value::Null);
        assert_eq!(body["error"]["param"], "stream_options");
    }

    #[test]
    fn unknown_stream_options_member_is_rejected() {
        let model = "fixture-model".to_string();
        let messages = vec![user_message()];
        let mut extra = std::collections::BTreeMap::new();
        extra.insert("bogus_member".to_string(), serde_json::json!(true));
        let options = StreamOptions {
            extra,
            ..StreamOptions::default()
        };
        let mut validation = base_validation(&model, &messages);
        validation.stream = true;
        validation.stream_options = Some(&options);
        let error = validation.validate().unwrap_err();
        let body = serde_json::to_value(error.body()).unwrap();
        assert_eq!(body["error"]["code"], "unknown_parameter");
        assert_eq!(body["error"]["param"], "stream_options.bogus_member");
    }

    #[test]
    fn include_obfuscation_is_a_known_stream_option() {
        let model = "fixture-model".to_string();
        let messages = vec![user_message()];
        let mut extra = std::collections::BTreeMap::new();
        extra.insert("include_obfuscation".to_string(), serde_json::json!(false));
        let options = StreamOptions {
            extra,
            ..StreamOptions::default()
        };
        assert!(!options.include_obfuscation());
        let mut validation = base_validation(&model, &messages);
        validation.stream = true;
        validation.stream_options = Some(&options);
        validation.validate().unwrap();
    }

    #[test]
    fn metadata_requires_store() {
        let model = "fixture-model".to_string();
        let messages = vec![user_message()];
        let metadata = serde_json::json!({"order":"1"});
        let mut validation = base_validation(&model, &messages);
        validation.metadata = Some(&metadata);
        validation.store = Some(false);
        let error = validation.validate().unwrap_err();
        assert_eq!(
            error.message(),
            "The metadata parameter is only allowed when store is enabled."
        );
        let body = serde_json::to_value(error.body()).unwrap();
        assert_eq!(body["error"]["param"], "metadata");
        let mut unstored = base_validation(&model, &messages);
        unstored.metadata = Some(&metadata);
        unstored.validate().unwrap();
        let mut stored = base_validation(&model, &messages);
        stored.metadata = Some(&metadata);
        stored.store = Some(true);
        stored.validate().unwrap();
    }
}
