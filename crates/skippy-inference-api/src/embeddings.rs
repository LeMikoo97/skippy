use base64::{Engine, engine::general_purpose::STANDARD};
use serde::{Deserialize, Deserializer, Serialize};
use serde_json::Value;

use crate::{InferenceError, InferenceResult};

const DEFAULT_ENCODING_FORMAT: &str = "float";
/// OpenAI rejects an `input` array longer than this.
pub const MAX_EMBEDDING_INPUTS: usize = 2048;
/// OpenAI rejects a request whose inputs sum to more than this many tokens.
pub const MAX_EMBEDDING_REQUEST_TOKENS: usize = 300_000;
/// OpenAI documents this many tokens for one input, and refuses a longer one.
/// A model whose context is shorter bounds its own inputs below this.
pub const MAX_EMBEDDING_INPUT_TOKENS: usize = 8192;
/// Shape of `input` accepted by the endpoint; also the deserialization message.
const INPUT_SHAPE: &str =
    "a string, an array of strings, an array of integers, or an array of token arrays";

/// OpenAI-compatible embedding input. Token arrays are preserved so clients
/// can avoid a second tokenizer pass when they already own tokenization.
#[derive(Debug, Clone, PartialEq)]
pub enum EmbeddingInput {
    Text(String),
    Texts(Vec<String>),
    Tokens(Vec<i32>),
    TokenArrays(Vec<Vec<i32>>),
}

impl<'de> Deserialize<'de> for EmbeddingInput {
    /// Name the accepted shapes instead of letting an untagged enum reduce a
    /// malformed member to "data did not match any variant".
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: Deserializer<'de>,
    {
        let value = Value::deserialize(deserializer)?;
        Self::from_value(value).map_err(serde::de::Error::custom)
    }
}

impl EmbeddingInput {
    fn from_value(value: Value) -> Result<Self, String> {
        let Value::Array(items) = value else {
            if let Value::String(text) = value {
                return Ok(Self::Text(text));
            }
            return Err(format!("expected {INPUT_SHAPE}"));
        };
        // An empty array is a valid request shape; validation reports it as an
        // empty batch rather than as a deserialization failure.
        if items.is_empty() {
            return Ok(Self::Texts(Vec::new()));
        }
        if items.iter().all(Value::is_string) {
            let texts = items
                .into_iter()
                .map(|item| item.as_str().expect("checked string").to_string())
                .collect();
            return Ok(Self::Texts(texts));
        }
        if items.iter().all(Value::is_i64) {
            return Ok(Self::Tokens(integer_array(items)?));
        }
        if items.iter().all(Value::is_array) {
            let mut inputs = Vec::with_capacity(items.len());
            for item in items {
                let Value::Array(tokens) = item else {
                    unreachable!("checked array");
                };
                if !tokens.iter().all(Value::is_i64) {
                    return Err("each token array must contain only integers".to_string());
                }
                inputs.push(integer_array(tokens)?);
            }
            return Ok(Self::TokenArrays(inputs));
        }
        Err(format!("expected {INPUT_SHAPE}"))
    }
}

/// Convert JSON integers to token ids, rejecting values outside `i32`.
fn integer_array(items: Vec<Value>) -> Result<Vec<i32>, String> {
    items
        .into_iter()
        .map(|item| {
            let value = item.as_i64().expect("checked integer");
            i32::try_from(value)
                .map_err(|_| format!("token id {value} does not fit in a signed 32-bit integer"))
        })
        .collect()
}

impl EmbeddingInput {
    /// Count independent inputs; a single token array is one input, not a batch.
    pub fn len(&self) -> usize {
        match self {
            Self::Text(_) | Self::Tokens(_) => 1,
            Self::Texts(values) => values.len(),
            Self::TokenArrays(values) => values.len(),
        }
    }

    /// Reject empty batches and empty members in text or pre-tokenized input.
    pub fn is_empty(&self) -> bool {
        match self {
            Self::Text(value) => value.is_empty(),
            Self::Texts(values) => values.is_empty() || values.iter().any(String::is_empty),
            Self::Tokens(values) => values.is_empty(),
            Self::TokenArrays(values) => values.is_empty() || values.iter().any(Vec::is_empty),
        }
    }

    /// The first empty member, with its index in `input` when it is a batch.
    fn empty_member(&self) -> Option<(Option<usize>, &'static str)> {
        match self {
            Self::Text(value) => value
                .is_empty()
                .then_some((None, "input cannot be an empty string")),
            Self::Tokens(values) => values
                .is_empty()
                .then_some((None, "input cannot be an empty array")),
            Self::Texts(values) if values.is_empty() => {
                Some((None, "input cannot be an empty array"))
            }
            Self::Texts(values) => values
                .iter()
                .position(String::is_empty)
                .map(|index| (Some(index), "input cannot be an empty string")),
            Self::TokenArrays(values) if values.is_empty() => {
                Some((None, "input cannot be an empty array"))
            }
            Self::TokenArrays(values) => values
                .iter()
                .position(Vec::is_empty)
                .map(|index| (Some(index), "array tokens cannot be empty")),
        }
    }

    /// The first member longer than OpenAI's documented per-input limit, with
    /// its index when it is a batch. Only pre-tokenized input has a length
    /// here; text is measured against the same limit after tokenization, where
    /// the tokenizer's output length is known.
    fn over_long_member(&self) -> Option<(Option<usize>, usize)> {
        let too_long =
            |tokens: &Vec<i32>| (tokens.len() > MAX_EMBEDDING_INPUT_TOKENS).then_some(tokens.len());
        match self {
            Self::Text(_) | Self::Texts(_) => None,
            Self::Tokens(tokens) => too_long(tokens).map(|length| (None, length)),
            Self::TokenArrays(inputs) => inputs
                .iter()
                .enumerate()
                .find_map(|(index, tokens)| too_long(tokens).map(|length| (Some(index), length))),
        }
    }

    /// The first negative token id, with its member index when it is a batch.
    /// Out-of-vocabulary ids are rejected later, where the vocabulary size is
    /// known.
    fn invalid_token(&self) -> Option<(Option<usize>, i32)> {
        match self {
            Self::Text(_) | Self::Texts(_) => None,
            Self::Tokens(tokens) => tokens
                .iter()
                .copied()
                .find(|token| *token < 0)
                .map(|token| (None, token)),
            Self::TokenArrays(inputs) => inputs.iter().enumerate().find_map(|(index, tokens)| {
                tokens
                    .iter()
                    .copied()
                    .find(|token| *token < 0)
                    .map(|token| (Some(index), token))
            }),
        }
    }
}

/// Build a 400 that names the offending member, matching OpenAI's
/// `Invalid 'input[i]': ...` message shape. `param` carries the same location so
/// an SDK can point the caller at the member.
pub fn embedding_input_error(
    index: Option<usize>,
    message: impl std::fmt::Display,
) -> InferenceError {
    let location = index.map_or_else(|| "input".to_string(), |index| format!("input[{index}]"));
    InferenceError::invalid_request(format!("Invalid '{location}': {message}")).with_param(location)
}

#[derive(Debug, Clone, Deserialize, PartialEq)]
pub struct EmbeddingsRequest {
    pub model: String,
    pub input: EmbeddingInput,
    #[serde(default = "default_encoding_format")]
    pub encoding_format: String,
    #[serde(default)]
    pub dimensions: Option<usize>,
    #[serde(default)]
    pub user: Option<String>,
}

/// Preserve the endpoint's default numeric-vector response representation.
fn default_encoding_format() -> String {
    DEFAULT_ENCODING_FORMAT.to_string()
}

impl EmbeddingsRequest {
    /// Validate batch content, output encoding, and optional positive
    /// dimensions. Every refusal is deterministic for the request, so it is a
    /// 400 that names the member the client has to fix.
    pub fn validate(&self) -> InferenceResult<()> {
        if self.model.trim().is_empty() {
            return Err(
                InferenceError::invalid_request("model must not be empty").with_param("model")
            );
        }
        if let Some((index, message)) = self.input.empty_member() {
            return Err(embedding_input_error(index, message));
        }
        if let Some((index, token)) = self.input.invalid_token() {
            return Err(embedding_input_error(
                index,
                format!("token id {token} must be non-negative"),
            ));
        }
        if let Some((index, length)) = self.input.over_long_member() {
            return Err(embedding_input_error(
                index,
                format!(
                    "maximum input length is {MAX_EMBEDDING_INPUT_TOKENS} tokens; this input has {length}"
                ),
            ));
        }
        if self.input.len() > MAX_EMBEDDING_INPUTS {
            return Err(embedding_input_error(
                None,
                format!(
                    "array length must be {MAX_EMBEDDING_INPUTS} or less; this request has {}",
                    self.input.len()
                ),
            ));
        }
        if !matches!(self.encoding_format.as_str(), "float" | "base64") {
            return Err(InferenceError::invalid_request(format!(
                "Invalid value for 'encoding_format' = {}. Supported values: ['float', 'base64']",
                self.encoding_format
            ))
            .with_param("encoding_format"));
        }
        if self.dimensions == Some(0) {
            return Err(InferenceError::invalid_request(
                "Invalid value for 'dimensions' = 0. Must be greater than 0.",
            )
            .with_param("dimensions"));
        }
        Ok(())
    }
}

/// Resolve the width the response must carry.
///
/// OpenAI returns a shortened vector only for a model trained with Matryoshka
/// Representation Learning. A model that has not declared that training keeps
/// its native width, and asking for any other width is a 400 that gives the
/// width, rather than silently truncating.
pub fn resolve_embedding_dimensions(
    requested: Option<usize>,
    native_width: usize,
    supports_mrl: bool,
) -> InferenceResult<usize> {
    let Some(requested) = requested else {
        return Ok(native_width);
    };
    if requested > native_width {
        return Err(InferenceError::invalid_request(format!(
            "Invalid value for 'dimensions' = {requested}. Must be less than or equal to {native_width}."
        ))
        .with_param("dimensions"));
    }
    if requested == native_width {
        return Ok(native_width);
    }
    if !supports_mrl {
        return Err(InferenceError::invalid_request(format!(
            "This model does not support specifying dimensions; omit 'dimensions' to receive its {native_width}-dimension vectors."
        ))
        .with_param("dimensions"));
    }
    Ok(requested)
}

/// Shorten an L2-normalized embedding the way an MRL model does: keep the
/// leading components and renormalize so the result is still a unit vector.
pub fn truncate_and_renormalize(mut values: Vec<f32>, dimensions: usize) -> Vec<f32> {
    if values.len() <= dimensions {
        return values;
    }
    values.truncate(dimensions);
    let squared_norm = values
        .iter()
        .map(|value| f64::from(*value) * f64::from(*value))
        .sum::<f64>();
    if squared_norm > 0.0 {
        let scale = (1.0 / squared_norm.sqrt()) as f32;
        for value in &mut values {
            *value *= scale;
        }
    }
    values
}

#[derive(Debug, Clone, PartialEq)]
pub struct Embedding {
    pub values: Vec<f32>,
    pub index: usize,
}

#[derive(Debug, Clone, Serialize, PartialEq)]
#[serde(untagged)]
pub enum EmbeddingOutput {
    Float(Vec<f32>),
    Base64(String),
}

#[derive(Debug, Clone, Serialize, PartialEq)]
pub struct EmbeddingObject {
    pub object: &'static str,
    pub embedding: EmbeddingOutput,
    pub index: usize,
}

/// Token accounting for an embedding request. An embedding request generates
/// no tokens, so OpenAI reports the prompt count twice and has no completion
/// count; this type keeps that shape instead of reusing the chat usage object,
/// which would serialize a `completion_tokens` member.
#[derive(Debug, Clone, Serialize, PartialEq, Eq)]
pub struct EmbeddingUsage {
    pub prompt_tokens: u32,
    pub total_tokens: u32,
}

#[derive(Debug, Clone, Serialize, PartialEq)]
pub struct EmbeddingResponse {
    pub object: &'static str,
    pub data: Vec<EmbeddingObject>,
    pub model: String,
    pub usage: EmbeddingUsage,
}

impl EmbeddingResponse {
    /// Preserve input indexes and encode vectors with the already-validated format.
    /// Embedding usage contains prompt tokens only; this endpoint generates none.
    pub fn from_embeddings(
        model: String,
        embeddings: Vec<Embedding>,
        prompt_tokens: u32,
        encoding_format: &str,
    ) -> Self {
        let data = embeddings
            .into_iter()
            .map(|embedding| EmbeddingObject {
                object: "embedding",
                embedding: if encoding_format == "base64" {
                    EmbeddingOutput::Base64(encode_f32_base64(&embedding.values))
                } else {
                    EmbeddingOutput::Float(embedding.values)
                },
                index: embedding.index,
            })
            .collect();
        Self {
            object: "list",
            data,
            model,
            usage: EmbeddingUsage {
                prompt_tokens,
                total_tokens: prompt_tokens,
            },
        }
    }
}

/// Encode little-endian IEEE-754 samples, independent of the host byte order.
fn encode_f32_base64(values: &[f32]) -> String {
    let mut bytes = Vec::with_capacity(std::mem::size_of_val(values));
    for value in values {
        bytes.extend_from_slice(&value.to_le_bytes());
    }
    STANDARD.encode(bytes)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    /// Verify embeddings use little-endian float32 base64 encoding.
    fn base64_encoding_is_little_endian_f32() {
        assert_eq!(encode_f32_base64(&[1.0, -2.0]), "AACAPwAAAMA=");
    }

    #[test]
    /// Reject embedding requests without inputs or with unsupported encodings.
    fn request_rejects_empty_batches_and_unknown_formats() {
        let mut request = EmbeddingsRequest {
            model: "embed".into(),
            input: EmbeddingInput::Texts(Vec::new()),
            encoding_format: "float".into(),
            dimensions: None,
            user: None,
        };
        assert!(request.validate().is_err());
        request.input = EmbeddingInput::Text("hello".into());
        request.encoding_format = "hex".into();
        assert!(request.validate().is_err());
    }

    #[test]
    /// Reject negative embedding token IDs before backend execution.
    fn request_rejects_negative_token_ids() {
        let request = EmbeddingsRequest {
            model: "embed".into(),
            input: EmbeddingInput::TokenArrays(vec![vec![1, 2], vec![3, -1]]),
            encoding_format: "float".into(),
            dimensions: None,
            user: None,
        };

        let error = request.validate().expect_err("negative IDs must fail");
        assert_eq!(error.status(), axum::http::StatusCode::BAD_REQUEST);
        let body = error.body();
        assert!(body.error.message.contains("non-negative"));
        // The member index is part of the message, as OpenAI writes
        // `Invalid 'input[1]': ...`, and `param` points at the same member.
        assert!(body.error.message.contains("input[1]"));
        assert_eq!(body.error.param.as_deref(), Some("input[1]"));
    }

    #[test]
    /// Name the empty member instead of failing the whole batch anonymously.
    fn request_names_the_empty_member() {
        for (input, location) in [
            (
                EmbeddingInput::Texts(vec!["ok".into(), String::new()]),
                "input[1]",
            ),
            (
                EmbeddingInput::TokenArrays(vec![vec![1], Vec::new()]),
                "input[1]",
            ),
        ] {
            let request = EmbeddingsRequest {
                model: "embed".into(),
                input,
                encoding_format: "float".into(),
                dimensions: None,
                user: None,
            };
            let error = request.validate().expect_err("empty member must fail");
            assert!(error.body().error.message.contains(location));
            assert_eq!(error.body().error.param.as_deref(), Some(location));
        }
    }

    #[test]
    /// Enforce OpenAI's 2048-input limit before any work is admitted.
    fn request_rejects_batches_over_openai_input_limit() {
        let request = EmbeddingsRequest {
            model: "embed".into(),
            input: EmbeddingInput::Texts(vec!["x".into(); MAX_EMBEDDING_INPUTS + 1]),
            encoding_format: "float".into(),
            dimensions: None,
            user: None,
        };
        let error = request.validate().expect_err("oversized batch must fail");
        assert_eq!(error.status(), axum::http::StatusCode::BAD_REQUEST);
        assert!(error.body().error.message.contains("2048"));
    }

    #[test]
    /// Enforce OpenAI's 8192-token per-input limit before any work is admitted.
    fn request_rejects_an_input_over_openai_per_input_limit() {
        let accepted = EmbeddingsRequest {
            model: "embed".into(),
            input: EmbeddingInput::Tokens(vec![1; MAX_EMBEDDING_INPUT_TOKENS]),
            encoding_format: "float".into(),
            dimensions: None,
            user: None,
        };
        accepted
            .validate()
            .expect("an input at the documented limit is admitted");

        let request = EmbeddingsRequest {
            model: "embed".into(),
            input: EmbeddingInput::TokenArrays(vec![
                vec![1; 4],
                vec![1; MAX_EMBEDDING_INPUT_TOKENS + 1],
            ]),
            encoding_format: "float".into(),
            dimensions: None,
            user: None,
        };
        let error = request.validate().expect_err("oversized input must fail");
        assert_eq!(error.status(), axum::http::StatusCode::BAD_REQUEST);
        let body = error.body();
        assert_eq!(
            body.error.message,
            "Invalid 'input[1]': maximum input length is 8192 tokens; this input has 8193"
        );
        assert_eq!(body.error.param.as_deref(), Some("input[1]"));
    }

    #[test]
    /// A malformed member says which shapes are accepted, not that an untagged
    /// enum did not match.
    fn input_deserialization_names_the_accepted_shapes() {
        let error = serde_json::from_str::<EmbeddingsRequest>(
            r#"{"model":"embed","input":["text",[1,2]]}"#,
        )
        .expect_err("mixed input must not deserialize");
        assert!(error.to_string().contains("array of strings"), "{error}");
        assert!(!error.to_string().contains("untagged"));
    }

    #[test]
    /// A model that did not declare MRL keeps its width, and the error names
    /// the width so the client does not have to probe.
    fn dimensions_below_width_require_a_declared_mrl_model() {
        let error = resolve_embedding_dimensions(Some(256), 1536, false)
            .expect_err("undeclared models cannot be shortened");
        assert_eq!(error.status(), axum::http::StatusCode::BAD_REQUEST);
        assert!(error.body().error.message.contains("1536"));
        assert_eq!(error.body().error.param.as_deref(), Some("dimensions"));
    }

    #[test]
    /// A declared MRL model may return any smaller width, up to its own.
    fn dimensions_below_width_are_served_for_a_declared_mrl_model() {
        assert_eq!(
            resolve_embedding_dimensions(Some(256), 1536, true).unwrap(),
            256
        );
        assert_eq!(
            resolve_embedding_dimensions(Some(1536), 1536, true).unwrap(),
            1536
        );
        assert_eq!(
            resolve_embedding_dimensions(None, 1536, true).unwrap(),
            1536
        );
    }

    #[test]
    /// A width above the model's own is refused with OpenAI's message shape.
    fn dimensions_above_width_are_refused() {
        let error = resolve_embedding_dimensions(Some(1537), 1536, true)
            .expect_err("a width above the model must be refused");
        assert_eq!(error.status(), axum::http::StatusCode::BAD_REQUEST);
        assert!(
            error
                .body()
                .error
                .message
                .contains("Must be less than or equal to 1536")
        );
    }

    #[test]
    /// Shortening is truncate-then-renormalize, so the result stays a unit
    /// vector and keeps the leading components.
    fn shortening_truncates_and_renormalizes() {
        let shortened = truncate_and_renormalize(vec![3.0, 4.0, 12.0], 2);
        assert_eq!(shortened, vec![0.6, 0.8]);
        let unchanged = truncate_and_renormalize(vec![0.6, 0.8], 2);
        assert_eq!(unchanged, vec![0.6, 0.8]);
    }

    #[test]
    /// An empty array is a request-shape error, not a parse error, so the client
    /// gets OpenAI's empty-array message.
    fn empty_input_array_parses_as_an_empty_batch() {
        let request: EmbeddingsRequest =
            serde_json::from_str(r#"{"model":"embed","input":[]}"#).expect("valid JSON shape");
        assert_eq!(request.input, EmbeddingInput::Texts(Vec::new()));
        let error = request.validate().expect_err("empty batch must fail");
        assert!(error.body().error.message.contains("empty array"));
    }

    #[test]
    /// OpenAI reports the prompt count twice and has no completion count,
    /// because an embedding request generates no tokens.
    fn usage_reports_only_prompt_and_total_tokens() {
        let response = EmbeddingResponse::from_embeddings(
            "embed".into(),
            vec![Embedding {
                values: vec![1.0, 0.0],
                index: 0,
            }],
            3,
            "float",
        );
        let body = serde_json::to_value(&response).expect("serialize embedding response");
        assert_eq!(
            body["usage"],
            serde_json::json!({ "prompt_tokens": 3, "total_tokens": 3 })
        );
    }
}
