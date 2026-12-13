//! Report resolved launch settings without opening a model or cache store.

use serde_json::{Value, json};

use super::ServeSettings;

impl ServeSettings {
    /// Operator values with CLI defaults filled in, plus their sources.
    fn resolved_options(
        &self,
    ) -> (
        serde_json::Map<String, Value>,
        std::collections::BTreeMap<String, String>,
    ) {
        let command = super::command();
        let mut sources = self.sources.clone();
        let mut options = serde_json::Map::new();
        for argument in command
            .get_arguments()
            .chain(command.find_subcommand("serve").unwrap().get_arguments())
        {
            let Some(name) = argument.get_long() else {
                continue;
            };
            sources
                .entry(name.to_owned())
                .or_insert_with(|| "automatic/default".into());
            options.entry(name.to_owned()).or_insert_with(|| {
                argument
                    .get_default_values()
                    .first()
                    .map(|value| {
                        let value = value.to_string_lossy();
                        serde_json::from_str(&value)
                            .unwrap_or_else(|_| Value::String(value.into_owned()))
                    })
                    .unwrap_or(Value::Null)
            });
        }
        // Explicit values win over the argument defaults.
        for (name, value) in &self.values {
            options.insert(name.clone(), value.clone());
        }
        (options, sources)
    }

    /// Report resolved settings for a workload without a stage configuration,
    /// such as a Whisper speech-recognition model.
    pub fn speech_report(
        &self,
        speech: &crate::speech::SpeechModel,
        bind_addr: std::net::SocketAddr,
    ) -> serde_json::Value {
        let (options, sources) = self.resolved_options();
        json!({
            "schema_version": 1,
            "resolution_phase": "before-model-load",
            "workload": "speech-recognition",
            "speech": {
                "model_id": speech.model_id,
                "model_path": speech.path,
                "device": speech.device,
                "lanes": speech.lanes,
            },
            "bind_addr": bind_addr.to_string(),
            "options": options,
            "overrides": self.values,
            "sources": sources,
            "constraints": {
                "surfaces": "/v1/audio/transcriptions and /v1/audio/translations only",
                "lanes": "each concurrent transcription holds its own decoder state",
            },
        })
    }

    pub fn report(
        &self,
        stage: &skippy_protocol::StageConfig,
        frontend: Option<&skippy_api::serving::InferenceOptions>,
        tuning: &skippy_serving::settings::ServingTuning,
    ) -> serde_json::Value {
        let (options, sources) = self.resolved_options();
        let compaction = tuning
            .guardrails
            .as_ref()
            .and_then(|policy| policy.compaction)
            .map(|config| {
                json!({
                    "enabled": config.enabled,
                    "context_limit_tokens": config.context_limit_tokens,
                    "trigger_ratio_percent": config.trigger_ratio_percent,
                    "target_ratio_percent": config.target_ratio_percent,
                    "allow_reasoning_drop": config.allow_reasoning_drop,
                })
            });
        json!({
            "schema_version": 1,
            "resolution_phase": "before-model-load",
            "stage": stage,
            "frontend": frontend,
            "execution": {"threads": tuning.n_threads, "threads_batch": tuning.n_threads_batch},
            "guardrails": tuning.guardrails.as_ref().map(skippy_serving::InferenceGuardrailsConfig::status),
            "compaction": compaction,
            "options": options,
            "overrides": self.values,
            "sources": sources,
            "constraints": {
                "unified_kv": "required",
                "ram_cache_requires_disk": false,
                "prefix_budget": "retention target; loaded native cache capabilities determine accounting",
                "capabilities": "payload/backend compatibility resolves after model load",
            },
        })
    }
}
