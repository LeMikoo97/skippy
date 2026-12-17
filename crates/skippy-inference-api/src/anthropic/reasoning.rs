//! Translate Anthropic thinking mode and effort into generation controls.

use std::num::NonZeroU32;

use serde::Deserialize;
use serde_json::Value;

use crate::InferenceError;
use crate::common::{ReasoningConfig, ReasoningEffort};

const MIN_THINKING_BUDGET: u32 = 1_024;

#[derive(Deserialize)]
#[serde(tag = "type", rename_all = "snake_case", deny_unknown_fields)]
enum Thinking {
    Adaptive {
        display: Option<ThinkingDisplay>,
    },
    Enabled {
        budget_tokens: NonZeroU32,
        display: Option<ThinkingDisplay>,
    },
    Disabled,
    BetweenTools,
}

#[derive(Deserialize)]
#[serde(rename_all = "snake_case")]
enum ThinkingDisplay {
    Omitted,
    Summarized,
}

pub(super) fn translate_thinking(
    thinking: Option<Value>,
    effort: Option<&Value>,
    max_tokens: Option<u32>,
) -> Result<(Option<ReasoningConfig>, Option<ReasoningEffort>), InferenceError> {
    let effort = effort
        .filter(|value| !value.is_null())
        .map(parse_effort)
        .transpose()?;
    let Some(thinking) = thinking.filter(|value| !value.is_null()) else {
        return Ok((None, effort));
    };
    let mode: Thinking = serde_json::from_value(thinking).map_err(|err| {
        InferenceError::invalid_request(format!("invalid thinking configuration: {err}"))
            .with_param("thinking")
    })?;
    if matches!(
        mode,
        Thinking::Adaptive {
            display: Some(ThinkingDisplay::Summarized)
        } | Thinking::Enabled {
            display: Some(ThinkingDisplay::Summarized),
            ..
        }
    ) {
        return Err(
            InferenceError::unsupported("thinking summaries are not supported")
                .with_param("thinking.display"),
        );
    }
    let (reasoning, effort) = match mode {
        Thinking::Adaptive { .. } => (
            ReasoningConfig {
                enabled: Some(true),
                ..Default::default()
            },
            effort.or(Some(ReasoningEffort::High)),
        ),
        Thinking::Enabled { budget_tokens, .. } => {
            let budget = budget_tokens.get();
            if budget < MIN_THINKING_BUDGET || max_tokens.is_some_and(|max| budget >= max) {
                return Err(InferenceError::invalid_request(format!(
                    "thinking.budget_tokens must be at least {MIN_THINKING_BUDGET} and less than max_tokens"
                ))
                .with_param("thinking.budget_tokens"));
            }
            (
                ReasoningConfig {
                    enabled: Some(true),
                    max_tokens: Some(budget),
                    ..Default::default()
                },
                effort.or(Some(ReasoningEffort::High)),
            )
        }
        Thinking::Disabled => (
            ReasoningConfig {
                enabled: Some(false),
                ..Default::default()
            },
            Some(ReasoningEffort::None),
        ),
        Thinking::BetweenTools => {
            return Err(
                InferenceError::unsupported("thinking between tools is not supported")
                    .with_param("thinking.type"),
            );
        }
    };
    Ok((Some(reasoning), effort))
}

fn parse_effort(value: &Value) -> Result<ReasoningEffort, InferenceError> {
    match value.as_str() {
        Some("low") => Ok(ReasoningEffort::Low),
        Some("medium") => Ok(ReasoningEffort::Medium),
        Some("high") => Ok(ReasoningEffort::High),
        Some("xhigh") => Ok(ReasoningEffort::Xhigh),
        Some("max") => Ok(ReasoningEffort::Max),
        _ => Err(InferenceError::invalid_request(
            "output_config.effort must be one of low, medium, high, xhigh, or max",
        )
        .with_param("output_config.effort")),
    }
}
