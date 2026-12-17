use std::{error::Error, fmt, num::NonZeroUsize};

use serde::{Deserialize, Serialize};

use crate::common::now_unix_secs;

/// Opaque OpenAI-facing model identifier.
///
/// The frontend deliberately does not parse this value. Mesh-style ids such as
/// `org/repo:Q4_K_M` should flow through unchanged so the backend or router can
/// resolve them against its own model registry.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct ModelId(String);

impl ModelId {
    pub fn new(id: impl Into<String>) -> Result<Self, ModelIdError> {
        let id = id.into();
        if id.trim().is_empty() {
            return Err(ModelIdError);
        }
        Ok(Self(id))
    }

    pub fn as_str(&self) -> &str {
        &self.0
    }

    pub fn into_string(self) -> String {
        self.0
    }
}

impl fmt::Display for ModelId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ModelIdError;

impl fmt::Display for ModelIdError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("model id must not be empty")
    }
}

impl Error for ModelIdError {}

#[derive(Debug, Clone, Serialize, PartialEq, Eq)]
pub struct ModelsResponse {
    pub object: &'static str,
    pub data: Vec<ModelObject>,
}

/// Task models discoverable through `/skippy/v1/models`.
#[derive(Debug, Clone, Copy, Serialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum ModelTask {
    DocumentOcr,
    ImageTextSimilarity,
    Transcription,
    DepthEstimation,
    TextEmbedding,
    ImageClassification,
}

/// Keep an absent capability out of the serialized model metadata.
fn is_false(value: &bool) -> bool {
    !*value
}

/// Task and format facts produced by the model runtime and exposed through
/// Skippy model discovery. Consumers can preserve these facts when building
/// richer catalogs, while adding their own provider and availability data.
#[derive(Debug, Clone, Default, Deserialize, Serialize, PartialEq, Eq)]
pub struct ModelMetadata {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub workload_class: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub artifact_format: Option<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub operations: Vec<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub input_modalities: Vec<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub output_modalities: Vec<String>,
    /// Native embedding width, present for an embedding workload.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub embedding_dimensions: Option<u32>,
    /// Whether `POST /v1/embeddings` accepts a smaller `dimensions` and returns
    /// the shortened, renormalized vector.
    #[serde(default, skip_serializing_if = "is_false")]
    pub supports_embedding_dimensions: bool,
}

#[derive(Debug, Clone, Serialize, PartialEq, Eq)]
pub struct ModelObject {
    pub id: String,
    pub object: &'static str,
    pub created: u64,
    pub owned_by: String,
    /// A task-specific model is omitted from the compatibility model listing.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub task: Option<ModelTask>,
    /// Token capacity enforced by the serving backend for this loaded model.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub context_window_tokens: Option<NonZeroUsize>,
    /// Render-only observations of the reasoning controls the selected chat
    /// template reacted to, when this model was probed.
    ///
    /// Absent for a model that was never probed: an unprobed control is unknown,
    /// not off. See [`crate::thinking`] for what these observations can claim.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub thinking: Option<crate::thinking::ThinkingControls>,
    /// Runtime-produced task metadata for non-generation models and runtimes
    /// that expose more detail than the compatibility `task` field.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub metadata: Option<ModelMetadata>,
}

impl ModelObject {
    pub fn new(id: impl Into<String>) -> Self {
        Self::try_new(id).expect("model id must not be empty")
    }

    pub fn try_new(id: impl Into<String>) -> Result<Self, ModelIdError> {
        let id = ModelId::new(id)?;
        Ok(Self {
            id: id.into_string(),
            object: "model",
            created: now_unix_secs(),
            owned_by: "skippy-runtime".to_string(),
            context_window_tokens: None,
            thinking: None,
            task: None,
            metadata: None,
        })
    }

    pub fn with_task(mut self, task: ModelTask) -> Self {
        self.task = Some(task);
        self
    }

    /// Attaches runtime-produced discovery metadata to this model.
    pub fn with_metadata(mut self, metadata: ModelMetadata) -> Self {
        self.metadata = Some(metadata);
        self
    }

    pub fn with_context_window_tokens(mut self, limit: Option<NonZeroUsize>) -> Self {
        self.context_window_tokens = limit;
        self
    }

    /// Attaches render-only reasoning-control observations to this model object.
    pub fn with_thinking(mut self, thinking: Option<crate::thinking::ThinkingControls>) -> Self {
        self.thinking = thinking;
        self
    }
}

#[cfg(test)]
mod tests {
    use super::{ModelId, ModelObject};

    #[test]
    fn model_object_only_reports_a_known_context_window() {
        let model = ModelObject::new("example");
        let unknown = serde_json::to_value(&model).unwrap();
        assert!(unknown.get("context_window_tokens").is_none());

        let known = serde_json::to_value(
            model.with_context_window_tokens(std::num::NonZeroUsize::new(4096)),
        )
        .unwrap();
        assert_eq!(known["context_window_tokens"], 4096);
    }

    #[test]
    fn model_id_accepts_mesh_style_selector_refs_as_opaque_ids() {
        let id = ModelId::new("org/repo:Q4_K_M").unwrap();
        assert_eq!(id.as_str(), "org/repo:Q4_K_M");

        let object = ModelObject::try_new("org/repo:Q4_K_M").unwrap();
        assert_eq!(object.id, "org/repo:Q4_K_M");
    }

    #[test]
    fn model_id_rejects_empty_ids() {
        assert!(ModelId::new("").is_err());
        assert!(ModelId::new("   ").is_err());
        assert!(ModelObject::try_new("").is_err());
    }

    #[test]
    fn a_model_object_omits_thinking_until_the_probe_attaches_it() {
        let bare = serde_json::to_value(ModelObject::new("org/model:Q4_K_M")).unwrap();
        assert!(bare.get("thinking").is_none());

        let controls = crate::thinking::ThinkingControls {
            reasoning_parser: Some(true),
            efforts: vec![crate::ReasoningEffort::None, crate::ReasoningEffort::High],
        };
        let probed = serde_json::to_value(
            ModelObject::new("org/model:Q4_K_M").with_thinking(Some(controls)),
        )
        .unwrap();
        assert_eq!(
            probed["thinking"],
            serde_json::json!({ "reasoning_parser": true, "efforts": ["none", "high"] })
        );
    }
}
