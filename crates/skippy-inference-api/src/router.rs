use std::sync::{
    Mutex,
    atomic::{AtomicBool, Ordering},
};
use std::{convert::Infallible, sync::Arc, time::Duration};

use axum::{
    Json, Router,
    body::Body,
    extract::{
        DefaultBodyLimit, Extension, Multipart, State,
        multipart::{MultipartError, MultipartRejection},
        rejection::JsonRejection,
    },
    http::{
        HeaderMap, HeaderValue, Method, Request, StatusCode, Uri,
        header::{self, HeaderName},
    },
    middleware::{self, Next},
    response::{IntoResponse, Response, sse::Event},
    routing::{get, post},
};
use futures_util::{StreamExt, stream};
use serde::Serialize;
use serde_json::Value;
use skippy_events::usage::TokenUsage;

use crate::{
    audio::{AudioResponse, AudioSpeechRequest, AudioTranscriptionResponse},
    backend::{InferenceBackend, InferenceRequestContext, InferenceResult, SharedBackend},
    backend_lifecycle::{call_backend, call_backend_with_context},
    chat::{CapsuleMarker, ChatCompletionChunk, ChatCompletionRequest},
    common::{AgentSessionIdentity, AgentSessionSource, Usage, completion_id, now_unix_secs},
    completions::{CompletionChunk, CompletionRequest, CompletionResponse},
    decisions::{DecisionsRequest, DecisionsResponse},
    embeddings::{EmbeddingResponse, EmbeddingsRequest},
    errors::InferenceError,
    lifecycle::{
        CLIENT_NONCE_HEADER, CLIENT_NONCE_ORIGIN_HEADER, InferenceBackendOperation,
        InferenceFrontendRoute, InferenceLifecycleContext, InferenceLifecycleEvent,
        InferenceLifecycleObserver, InferenceRequestMethod, InferenceUsage,
        client_nonce_from_headers_or_generate, request_id_from_headers_or_generate,
        request_id_response_header,
    },
    models::ModelsResponse,
    request_lifecycle::RequestLifecycle,
    rerank::{RerankRequest, RerankResponse},
    responses::{ResponseAdapterMode, ResponseStore, normalize_openai_compat_request},
    sse::{done_event, json_event},
    stream_lifecycle::{
        StreamLifecycle, is_streaming_response, observe_backend_stream, sse_response,
    },
    system_one::{SystemOneRequest, SystemOneResponse},
};

const AGENT_SESSION_HEADER_ENV: &str = "SKIPPY_AGENT_SESSION_HEADER";
mod audio_upload;
mod generation;
mod responses;
mod responses_websocket;
use audio_upload::parse_audio_multipart;
use generation::chat_completions;
use responses::{responses, responses_compact};
use responses_websocket::responses_websocket;
const BACKEND_TIMEOUT_SECS_ENV: &str = "SKIPPY_OPENAI_BACKEND_TIMEOUT_SECS";
const MAX_AUDIO_MULTIPART_BODY_BYTES: usize = 64 * 1024 * 1024 + 1024 * 1024;

/// Backend timeout override, in whole seconds. `0` disables the timeout.
///
/// Returning `None` means "no override configured", which leaves
/// [`InferenceFrontendConfig::DEFAULT_BACKEND_TIMEOUT`] in place. Returning
/// `Some(None)` means the operator explicitly disabled the timeout.
///
/// Public because the standalone Skippy CLI sits in front of this frontend and
/// must not impose a shorter first-byte deadline than the one configured here:
/// it reads this so its own budget covers it (see the host runtime's
/// `network/openai/response/probe.rs`).
pub fn configured_backend_timeout() -> Option<Option<Duration>> {
    let value = match std::env::var(BACKEND_TIMEOUT_SECS_ENV) {
        Ok(value) => value,
        Err(std::env::VarError::NotPresent) => return None,
        Err(std::env::VarError::NotUnicode(_)) => {
            tracing::warn!(
                env = BACKEND_TIMEOUT_SECS_ENV,
                "ignoring non-UTF-8 backend timeout configuration"
            );
            return None;
        }
    };
    match parse_backend_timeout_secs(&value) {
        Some(timeout) => Some(timeout),
        None => {
            tracing::warn!(
                env = BACKEND_TIMEOUT_SECS_ENV,
                value = %value,
                "ignoring invalid backend timeout configuration; expected whole seconds"
            );
            None
        }
    }
}

fn parse_backend_timeout_secs(value: &str) -> Option<Option<Duration>> {
    match value.trim().parse::<u64>() {
        Ok(0) => Some(None),
        Ok(secs) => Some(Some(Duration::from_secs(secs))),
        Err(_) => None,
    }
}

fn parse_agent_session_header(value: &str) -> Option<HeaderName> {
    HeaderName::from_bytes(value.as_bytes()).ok()
}

fn configured_agent_session_header() -> Option<HeaderName> {
    let value = match std::env::var(AGENT_SESSION_HEADER_ENV) {
        Ok(value) => value,
        Err(std::env::VarError::NotPresent) => return None,
        Err(std::env::VarError::NotUnicode(_)) => {
            tracing::warn!(
                env = AGENT_SESSION_HEADER_ENV,
                "ignoring non-UTF-8 trusted agent-session header configuration"
            );
            return None;
        }
    };
    match parse_agent_session_header(&value) {
        Some(header) => Some(header),
        None => {
            tracing::warn!(
                env = AGENT_SESSION_HEADER_ENV,
                value = %value,
                "ignoring invalid trusted agent-session header configuration"
            );
            None
        }
    }
}

pub use crate::lifecycle::RequestId;

#[derive(Clone)]
pub(crate) struct FrontendState {
    pub(crate) backend: SharedBackend,
    pub(crate) config: InferenceFrontendConfig,
}

impl FrontendState {
    pub(crate) fn observe(&self, event: InferenceLifecycleEvent) {
        if let Some(observer) = &self.config.lifecycle_observer {
            observer.observe(&event);
        }
    }

    pub(crate) fn stream_lifecycle(
        &self,
        context: InferenceLifecycleContext,
        operation: InferenceBackendOperation,
    ) -> StreamLifecycle {
        StreamLifecycle::new(self.config.lifecycle_observer.clone(), context, operation)
    }

    pub(crate) fn response_completed(
        &self,
        context: &InferenceLifecycleContext,
        operation: InferenceBackendOperation,
        usage: &crate::Usage,
    ) {
        self.observe(InferenceLifecycleEvent::ResponseCompleted {
            context: context.clone(),
            operation,
            usage: InferenceUsage::from(usage),
        });
    }
}

#[derive(Clone)]
pub struct InferenceFrontendConfig {
    pub max_request_body_bytes: usize,
    pub backend_timeout: Option<Duration>,
    /// Header accepted as stable agent-session identity from the endpoint's
    /// trusted immediate upstream. `None` disables header-derived identity.
    pub agent_session_header: Option<HeaderName>,
    trust_request_class_headers: bool,
    pub(crate) lifecycle_observer: Option<Arc<dyn InferenceLifecycleObserver>>,
    pub http_exchange_policy: Option<Arc<dyn crate::http_exchange::HttpExchangePolicy>>,
    /// Completed responses kept for `previous_response_id`. `None`, the
    /// default, keeps the frontend stateless: nothing is saved and every
    /// continuation is not found. Only the front door a client connects to
    /// should hold a store.
    pub response_store: Option<Arc<ResponseStore>>,
    /// Bounds and absolute lifetime for direct Responses WebSockets.
    pub responses_websocket: crate::responses::ResponsesSessionConfig,
}

impl std::fmt::Debug for InferenceFrontendConfig {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("InferenceFrontendConfig")
            .field("max_request_body_bytes", &self.max_request_body_bytes)
            .field("backend_timeout", &self.backend_timeout)
            .field("agent_session_header", &self.agent_session_header)
            .field(
                "trust_request_class_headers",
                &self.trust_request_class_headers,
            )
            .field("has_lifecycle_observer", &self.lifecycle_observer.is_some())
            .field(
                "has_http_exchange_policy",
                &self.http_exchange_policy.is_some(),
            )
            .field("response_storage", &self.response_store.is_some())
            .field("responses_websocket", &self.responses_websocket)
            .finish()
    }
}

impl InferenceFrontendConfig {
    pub const DEFAULT_MAX_REQUEST_BODY_BYTES: usize = 4 * 1024 * 1024;
    /// Safety net for a wedged backend, not a latency budget.
    ///
    /// A cold prefill of a large prompt on a single local machine is measured
    /// in minutes: a 60k-token prompt takes ~250s on an M5 Max. A tighter
    /// budget here makes the frontend give up while the runtime is still
    /// legitimately working. This matches the proxy's own local first-byte
    /// safety net so neither layer aborts a healthy long prefill.
    pub const DEFAULT_BACKEND_TIMEOUT: Duration = Duration::from_secs(600);

    pub fn with_max_request_body_bytes(mut self, max_request_body_bytes: usize) -> Self {
        self.max_request_body_bytes = max_request_body_bytes;
        self
    }

    pub fn with_backend_timeout(mut self, backend_timeout: Duration) -> Self {
        self.backend_timeout = Some(backend_timeout);
        self
    }

    pub fn without_backend_timeout(mut self) -> Self {
        self.backend_timeout = None;
        self
    }

    pub fn with_agent_session_header(mut self, header: HeaderName) -> Self {
        self.agent_session_header = Some(header);
        self
    }

    /// Accept request tier and cache partition headers from a trusted immediate upstream.
    /// The upstream must strip client-supplied values and stamp its own classification.
    pub fn with_trusted_request_class_headers(mut self) -> Self {
        self.trust_request_class_headers = true;
        self
    }

    /// Observe metadata-only lifecycle boundaries for frontend ingress.
    pub fn with_lifecycle_observer(
        mut self,
        observer: Arc<dyn InferenceLifecycleObserver>,
    ) -> Self {
        self.lifecycle_observer = Some(observer);
        self
    }

    /// Keep completed responses in `store` for `previous_response_id`.
    pub fn with_response_store(mut self, store: Arc<ResponseStore>) -> Self {
        self.response_store = Some(store);
        self
    }

    /// Keep completed responses when this frontend is the front door a client
    /// connects to, unless [`crate::responses::RESPONSE_STORAGE_ENV`] turns it
    /// off. Backends that only serve turns another front door prepared must
    /// stay stateless and not call this.
    pub fn with_configured_response_storage(self) -> Self {
        if crate::responses::configured_response_storage() {
            self.with_response_store(Arc::new(ResponseStore::default()))
        } else {
            self
        }
    }

    /// Turn response storage and continuation off: nothing is saved and
    /// every `previous_response_id` is not found.
    pub fn without_response_storage(mut self) -> Self {
        self.response_store = None;
        self
    }

    pub fn with_responses_websocket_config(
        mut self,
        responses_websocket: crate::responses::ResponsesSessionConfig,
    ) -> Self {
        self.responses_websocket = responses_websocket;
        self
    }

    pub fn with_http_exchange_policy(
        mut self,
        policy: Arc<dyn crate::http_exchange::HttpExchangePolicy>,
    ) -> Self {
        self.http_exchange_policy = Some(policy);
        self
    }
}

impl Default for InferenceFrontendConfig {
    fn default() -> Self {
        Self {
            max_request_body_bytes: Self::DEFAULT_MAX_REQUEST_BODY_BYTES,
            backend_timeout: configured_backend_timeout()
                .unwrap_or(Some(Self::DEFAULT_BACKEND_TIMEOUT)),
            agent_session_header: configured_agent_session_header(),
            trust_request_class_headers: false,
            lifecycle_observer: None,
            http_exchange_policy: None,
            response_store: None,
            responses_websocket: crate::responses::ResponsesSessionConfig::default(),
        }
    }
}

pub fn router<B>(backend: Arc<B>) -> Router
where
    B: InferenceBackend,
{
    router_for(backend)
}

pub fn router_for(backend: Arc<dyn InferenceBackend>) -> Router {
    router_for_with_config(backend, InferenceFrontendConfig::default())
}

pub fn router_with_config<B>(backend: Arc<B>, config: InferenceFrontendConfig) -> Router
where
    B: InferenceBackend,
{
    router_for_with_config(backend, config)
}

pub fn router_for_with_config(
    backend: Arc<dyn InferenceBackend>,
    mut config: InferenceFrontendConfig,
) -> Router {
    if config.http_exchange_policy.is_none() {
        config.http_exchange_policy = backend.http_exchange_policy();
    }
    let state = FrontendState { backend, config };
    Router::new()
        .route("/health", get(health))
        .route("/healthz", get(health))
        .route("/readyz", get(ready))
        .route("/v1/models", get(models))
        .route("/v1/models/{*id}", get(model_by_id))
        .route("/skippy/v1/models", get(skippy_models))
        .route("/v1/embeddings", post(embeddings))
        .route("/v1/rerank", post(rerank))
        .route("/v1/audio/speech", post(audio_speech))
        .route("/v1/realtime", get(crate::realtime::realtime))
        .route(
            "/v1/audio/transcriptions",
            post(audio_transcriptions).layer(DefaultBodyLimit::max(MAX_AUDIO_MULTIPART_BODY_BYTES)),
        )
        .route(
            "/v1/audio/translations",
            post(audio_translations).layer(DefaultBodyLimit::max(MAX_AUDIO_MULTIPART_BODY_BYTES)),
        )
        .route("/v1/chat/completions", post(chat_completions))
        .route("/v1/completions", post(completions))
        .route("/v1/responses", post(responses).get(responses_websocket))
        .route("/v1/responses/compact", post(responses_compact))
        .route("/v1/decisions", post(decisions))
        .route("/v1/messages", post(crate::anthropic::messages))
        .route(
            "/v1/messages/count_tokens",
            post(crate::anthropic::messages_count_tokens),
        )
        .route("/v1/systemone", post(system_one))
        .route("/systemone", post(system_one))
        .method_not_allowed_fallback(method_not_allowed)
        .fallback(not_found)
        .layer(middleware::from_fn_with_state(
            state.clone(),
            crate::http_exchange::http_exchange_middleware,
        ))
        .layer(middleware::from_fn_with_state(
            state.clone(),
            frontend_lifecycle_middleware,
        ))
        .layer(DefaultBodyLimit::max(state.config.max_request_body_bytes))
        .with_state(state)
}

#[derive(Debug, Clone, Copy, Serialize)]
struct HealthResponse {
    status: &'static str,
}

async fn health() -> Json<HealthResponse> {
    Json(HealthResponse { status: "ok" })
}

async fn ready(
    State(state): State<FrontendState>,
    Extension(context): Extension<InferenceLifecycleContext>,
) -> Result<Json<HealthResponse>, InferenceError> {
    call_backend(
        state.config.lifecycle_observer.clone(),
        &context,
        InferenceBackendOperation::Models,
        "models",
        state.config.backend_timeout,
        state.backend.models(),
    )
    .await?;
    Ok(Json(HealthResponse { status: "ready" }))
}

async fn models(
    State(state): State<FrontendState>,
    Extension(context): Extension<InferenceLifecycleContext>,
    headers: HeaderMap,
    uri: Uri,
) -> Result<Response, Response> {
    let anthropic = crate::anthropic::models::wants_anthropic_shape(&headers);
    // Pick the error envelope before the backend call so a backend or
    // lifecycle failure reaches Anthropic clients as an Anthropic error.
    let reject = |error: InferenceError| {
        if anthropic {
            crate::anthropic::AnthropicRejection::from(error).into_response()
        } else {
            error.into_response()
        }
    };
    let query = if anthropic {
        let query = axum::extract::Query::<crate::anthropic::models::ListQuery>::try_from_uri(&uri)
            .map_err(|_| {
                reject(InferenceError::invalid_request(
                    "invalid query parameters for GET /v1/models",
                ))
            })?
            .0;
        Some(query)
    } else {
        None
    };
    let Json(mut response) = skippy_models(State(state), Extension(context))
        .await
        .map_err(reject)?;
    response.data.retain(|model| model.task.is_none());
    let Some(query) = query else {
        return Ok(Json(response).into_response());
    };
    let (page, has_more) =
        crate::anthropic::models::page(&response.data, &query).map_err(|error| {
            reject(match error {
                crate::anthropic::models::PageError::InvalidRequest(message) => {
                    InferenceError::invalid_request(message)
                }
                crate::anthropic::models::PageError::UnknownCursor(id) => {
                    InferenceError::model_not_found(id)
                }
            })
        })?;
    Ok(Json(crate::anthropic::models::list_value(&page, has_more)).into_response())
}

/// `GET /v1/models/{id}` — OpenAI's model retrieve, or an Anthropic model
/// object when the request asks for that shape. Task models stay hidden
/// behind `/skippy/v1/models` exactly like the list endpoint. The wildcard
/// segment keeps repo-style ids that contain `/` (e.g. `org/repo:Q4_K_M`)
/// reachable.
async fn model_by_id(
    State(state): State<FrontendState>,
    Extension(context): Extension<InferenceLifecycleContext>,
    headers: HeaderMap,
    axum::extract::Path(id): axum::extract::Path<String>,
) -> Result<Response, Response> {
    let anthropic = crate::anthropic::models::wants_anthropic_shape(&headers);
    let reject = |error: InferenceError| {
        if anthropic {
            crate::anthropic::AnthropicRejection::from(error).into_response()
        } else {
            error.into_response()
        }
    };
    let Json(response) = skippy_models(State(state), Extension(context))
        .await
        .map_err(reject)?;
    let Some(model) = response
        .data
        .into_iter()
        .find(|model| model.task.is_none() && model.id == id)
    else {
        return Err(reject(InferenceError::model_not_found(id)));
    };
    if anthropic {
        return Ok(Json(crate::anthropic::models::model_value(&model)).into_response());
    }
    Ok(Json(model).into_response())
}

async fn skippy_models(
    State(state): State<FrontendState>,
    Extension(context): Extension<InferenceLifecycleContext>,
) -> Result<Json<ModelsResponse>, InferenceError> {
    let data = call_backend(
        state.config.lifecycle_observer.clone(),
        &context,
        InferenceBackendOperation::Models,
        "models",
        state.config.backend_timeout,
        state.backend.models(),
    )
    .await?;
    Ok(Json(ModelsResponse {
        object: "list",
        data,
    }))
}

async fn system_one(
    State(state): State<FrontendState>,
    Extension(context): Extension<InferenceLifecycleContext>,
    headers: HeaderMap,
    payload: Result<Json<SystemOneRequest>, JsonRejection>,
) -> Result<Json<SystemOneResponse>, InferenceError> {
    let Json(mut request) = json_payload(payload)?;
    if request.model.is_empty() {
        // A Strands Decider or Jev-shape client may omit `model`; it then
        // means the model this backend serves. A backend without a single
        // served identity leaves the request unchanged and validates it.
        if let Some(served_model) = state.backend.served_model_id() {
            request.model = served_model.to_string();
        }
    }
    let response = call_backend(
        state.config.lifecycle_observer.clone(),
        &context,
        InferenceBackendOperation::SystemOne,
        "system_one",
        state.config.backend_timeout,
        state
            .backend
            .system_one_with_context(request, plain_request_context(context.request_id, &headers)),
    )
    .await?;
    state.response_completed(
        &context,
        InferenceBackendOperation::SystemOne,
        &Usage::new(response.usage.input_tokens, response.usage.output_tokens),
    );
    Ok(Json(response))
}

async fn decisions(
    State(state): State<FrontendState>,
    Extension(context): Extension<InferenceLifecycleContext>,
    headers: HeaderMap,
    payload: Result<Json<DecisionsRequest>, JsonRejection>,
) -> Result<Json<DecisionsResponse>, InferenceError> {
    let Json(request) = json_payload(payload)?;
    let response = call_backend(
        state.config.lifecycle_observer.clone(),
        &context,
        InferenceBackendOperation::SystemOne,
        "decisions",
        state.config.backend_timeout,
        state.backend.system_one_with_context(
            request.to_system_one()?,
            plain_request_context(context.request_id, &headers),
        ),
    )
    .await?;
    let usage = response.usage;
    let decisions_response = request.response(response)?;
    state.response_completed(
        &context,
        InferenceBackendOperation::SystemOne,
        &Usage::new(usage.input_tokens, usage.output_tokens),
    );
    Ok(Json(decisions_response))
}

/// Validate embedding input and preserve cancellation, usage, and lifecycle identity.
async fn embeddings(
    State(state): State<FrontendState>,
    Extension(context): Extension<InferenceLifecycleContext>,
    headers: HeaderMap,
    payload: Result<Json<EmbeddingsRequest>, JsonRejection>,
) -> Result<Response, InferenceError> {
    let Json(request) = json_payload(payload)?;
    request.validate()?;
    let backend_context = plain_request_context(context.request_id, &headers);
    let response: EmbeddingResponse = call_backend_with_context(
        state.config.lifecycle_observer.clone(),
        &context,
        InferenceBackendOperation::Embeddings,
        "embeddings",
        state.config.backend_timeout,
        &backend_context,
        state.backend.embeddings(request, backend_context.clone()),
    )
    .await?;
    // Telemetry still wants the chat-shaped usage; the response body must not
    // carry a completion count that never existed.
    let usage = Usage::new(response.usage.prompt_tokens, 0);
    state.response_completed(&context, InferenceBackendOperation::Embeddings, &usage);
    Ok(json_response_with_usage(response, &usage))
}

/// Validate query/documents before invoking the context-bound rerank backend.
async fn rerank(
    State(state): State<FrontendState>,
    Extension(context): Extension<InferenceLifecycleContext>,
    headers: HeaderMap,
    payload: Result<Json<RerankRequest>, JsonRejection>,
) -> Result<Response, InferenceError> {
    let Json(request) = json_payload(payload)?;
    request.validate()?;
    let backend_context = plain_request_context(context.request_id, &headers);
    let response: RerankResponse = call_backend_with_context(
        state.config.lifecycle_observer.clone(),
        &context,
        InferenceBackendOperation::Rerank,
        "rerank",
        state.config.backend_timeout,
        &backend_context,
        state.backend.rerank(request, backend_context.clone()),
    )
    .await?;
    state.response_completed(&context, InferenceBackendOperation::Rerank, &response.usage);
    let usage = response.usage.clone();
    Ok(json_response_with_usage(response, &usage))
}

/// Dispatch validated speech input and return binary audio without JSON wrapping.
async fn audio_speech(
    State(state): State<FrontendState>,
    Extension(context): Extension<InferenceLifecycleContext>,
    headers: HeaderMap,
    payload: Result<Json<AudioSpeechRequest>, JsonRejection>,
) -> Result<Response, InferenceError> {
    let Json(request) = json_payload(payload)?;
    request.validate()?;
    let backend_context = plain_request_context(context.request_id, &headers);
    let response = call_backend_with_context(
        state.config.lifecycle_observer.clone(),
        &context,
        InferenceBackendOperation::AudioSpeech,
        "audio_speech",
        state.config.backend_timeout,
        &backend_context,
        state.backend.audio_speech(request, backend_context.clone()),
    )
    .await?;
    audio_response(response)
}

/// Validate the backend media type before placing audio bytes in the response.
fn audio_response(audio: AudioResponse) -> Result<Response, InferenceError> {
    let content_type = HeaderValue::from_str(&audio.content_type)
        .map_err(|_| InferenceError::backend("audio backend returned an invalid content type"))?;
    let mut response = Response::new(Body::from(audio.bytes));
    response
        .headers_mut()
        .insert(header::CONTENT_TYPE, content_type);
    Ok(response)
}

/// Handle source-language transcription through the shared multipart path.
async fn audio_transcriptions(
    State(state): State<FrontendState>,
    Extension(context): Extension<InferenceLifecycleContext>,
    headers: HeaderMap,
    multipart: Result<Multipart, MultipartRejection>,
) -> Result<Response, InferenceError> {
    audio_text_request(
        state,
        context,
        &headers,
        multipart_payload(multipart)?,
        false,
    )
    .await
}

/// Select English translation without changing the multipart upload contract.
async fn audio_translations(
    State(state): State<FrontendState>,
    Extension(context): Extension<InferenceLifecycleContext>,
    headers: HeaderMap,
    multipart: Result<Multipart, MultipartRejection>,
) -> Result<Response, InferenceError> {
    audio_text_request(
        state,
        context,
        &headers,
        multipart_payload(multipart)?,
        true,
    )
    .await
}

/// Convert extractor rejection into the frontend's structured invalid-request error.
fn multipart_payload(
    multipart: Result<Multipart, MultipartRejection>,
) -> InferenceResult<Multipart> {
    multipart.map_err(|error| {
        InferenceError::invalid_request(format!("invalid multipart request: {error}"))
    })
}

/// Preserve payload-too-large status when a bounded multipart field cannot be read.
fn multipart_error(error: MultipartError, field: &str) -> InferenceError {
    if error.status() == StatusCode::PAYLOAD_TOO_LARGE {
        InferenceError::payload_too_large(format!("{field} is too large: {error}"))
    } else {
        InferenceError::invalid_request(format!("invalid {field}: {error}"))
    }
}

/// Share upload validation and cancellation while retaining endpoint-specific dispatch.
async fn audio_text_request(
    state: FrontendState,
    context: InferenceLifecycleContext,
    headers: &HeaderMap,
    multipart: Multipart,
    translate: bool,
) -> Result<Response, InferenceError> {
    let request = parse_audio_multipart(multipart).await?;
    request.validate()?;
    let response_format = request.response_format.clone();
    let backend_context = plain_request_context(context.request_id, headers);
    let operation = if translate {
        InferenceBackendOperation::AudioTranslation
    } else {
        InferenceBackendOperation::AudioTranscription
    };
    let response: AudioTranscriptionResponse = call_backend_with_context(
        state.config.lifecycle_observer.clone(),
        &context,
        operation,
        if translate {
            "audio_translation"
        } else {
            "audio_transcription"
        },
        state.config.backend_timeout,
        &backend_context,
        if translate {
            state
                .backend
                .audio_translation(request, backend_context.clone())
        } else {
            state
                .backend
                .audio_transcription(request, backend_context.clone())
        },
    )
    .await?;
    render_transcription(&response_format, response, translate)
}

/// Render a transcript in the requested OpenAI `response_format`. Timed
/// formats need a model that reports segment timing.
fn render_transcription(
    response_format: &str,
    response: AudioTranscriptionResponse,
    translate: bool,
) -> Result<Response, InferenceError> {
    let plain = |content_type: &'static str, body: String| {
        Ok(([(header::CONTENT_TYPE, content_type)], body).into_response())
    };
    let timing = || {
        response.timing.as_ref().ok_or_else(|| {
            InferenceError::unsupported(format!(
                "response_format '{response_format}' needs a model that reports segment timing"
            ))
        })
    };
    match response_format {
        "text" => plain("text/plain; charset=utf-8", response.text),
        "verbose_json" => {
            Ok(Json(crate::audio::verbose_json(&response, timing()?, translate)).into_response())
        }
        "srt" => plain(
            "application/x-subrip; charset=utf-8",
            crate::audio::srt(timing()?),
        ),
        "vtt" => plain("text/vtt; charset=utf-8", crate::audio::vtt(timing()?)),
        "json" => Ok(Json(response).into_response()),
        other => Err(InferenceError::unsupported(format!(
            "response_format '{other}' is not supported"
        ))),
    }
}

async fn completions(
    State(state): State<FrontendState>,
    Extension(context): Extension<InferenceLifecycleContext>,
    headers: HeaderMap,
    payload: Result<Json<CompletionRequest>, JsonRejection>,
) -> Result<Response, InferenceError> {
    let Json(mut request) = json_payload(payload)?;
    let class = crate::InferenceRequestClass::from_headers(&headers);
    let header_session = agent_session_from_header(&state.config, &headers)?;
    let trusted_agent_session = header_session.is_some();
    request.set_agent_session(header_session);
    request.validate()?;
    let prompt_count = request.prompt.prompts().len();
    let choices = request.n.unwrap_or(1).max(1) as usize;
    if prompt_count > 1 || choices > 1 {
        // OpenAI assigns choice indexes prompt-major: prompt p's choice i is
        // `p * n + i`.
        let generations = prompt_count * choices;
        if request.stream {
            completions_fan_out_stream(
                &state,
                &context,
                class,
                trusted_agent_session,
                request,
                choices,
                generations,
            )
            .await
        } else {
            completions_fan_out(
                &state,
                &context,
                class,
                trusted_agent_session,
                request,
                choices,
                generations,
            )
            .await
        }
    } else if request.stream {
        completions_stream(&state, &context, class, trusted_agent_session, request).await
    } else {
        let backend_context = request_context(&context, class, trusted_agent_session, false);
        let response = call_backend_with_context(
            state.config.lifecycle_observer.clone(),
            &context,
            InferenceBackendOperation::Completion,
            "completion",
            state.config.backend_timeout,
            &backend_context,
            state
                .backend
                .completion_with_context(request, backend_context.clone()),
        )
        .await?;
        state.response_completed(
            &context,
            InferenceBackendOperation::Completion,
            &response.usage,
        );
        let usage = response.usage.clone();
        Ok(json_response_with_usage(response, &usage))
    }
}

/// One response identity for the whole completions stream, matching OpenAI's
/// reused `cmpl-` id across chunks.
async fn completions_stream(
    state: &FrontendState,
    context: &InferenceLifecycleContext,
    class: crate::InferenceRequestClass,
    trusted_agent_session: bool,
    request: CompletionRequest,
) -> Result<Response, InferenceError> {
    let include_usage = request.include_usage();
    let shared_id = completion_id("cmpl");
    let created = now_unix_secs();
    let backend_context = request_context(context, class, trusted_agent_session, true);
    let cancellation = backend_context.cancellation_token();
    let stream = call_backend_with_context(
        state.config.lifecycle_observer.clone(),
        context,
        InferenceBackendOperation::CompletionStream,
        "completion_stream",
        state.config.backend_timeout,
        &backend_context,
        state
            .backend
            .completion_stream(request, backend_context.clone()),
    )
    .await?;
    let lifecycle =
        state.stream_lifecycle(context.clone(), InferenceBackendOperation::CompletionStream);
    let stream = observe_backend_stream(stream, lifecycle.clone());
    let usage_lifecycle = lifecycle.clone();
    let completion_lifecycle = lifecycle.clone();
    let events = stream
        .filter_map(move |item| {
            let usage_lifecycle = usage_lifecycle.clone();
            let shared_id = shared_id.clone();
            async move {
                match item {
                    Ok(mut chunk) => {
                        chunk.id = shared_id;
                        chunk.created = created;
                        if let Some(usage) = chunk.usage.as_ref() {
                            usage_lifecycle.capture_usage(usage);
                        }
                        if !include_usage && chunk.usage.is_some() {
                            None
                        } else {
                            Some(json_event(&chunk))
                        }
                    }
                    Err(error) => Some(json_event(&error.body())),
                }
            }
        })
        .chain(stream::once(async move {
            completion_lifecycle.mark_protocol_complete();
            done_event()
        }));
    Ok(sse_response(events, cancellation, lifecycle))
}

/// Prompt-array / multi-choice completions streaming: one generation per
/// (prompt, choice), sequential on the backend, all under one shared response
/// identity with prompt-major choice indexes and one aggregated usage chunk.
#[allow(clippy::too_many_arguments)]
async fn completions_fan_out_stream(
    state: &FrontendState,
    context: &InferenceLifecycleContext,
    class: crate::InferenceRequestClass,
    trusted_agent_session: bool,
    request: CompletionRequest,
    choices: usize,
    generations: usize,
) -> Result<Response, InferenceError> {
    let include_usage = request.include_usage();
    let shared_id = completion_id("cmpl");
    let created = now_unix_secs();
    let backend_context = request_context(context, class, trusted_agent_session, true);
    let cancellation = backend_context.cancellation_token();
    let lifecycle =
        state.stream_lifecycle(context.clone(), InferenceBackendOperation::CompletionStream);

    let aggregate: Arc<Mutex<Usage>> = Arc::new(Mutex::new(Usage::new(0, 0)));
    let aborted = Arc::new(AtomicBool::new(false));

    let generation_backend = state.backend.clone();
    let generation_observer = state.config.lifecycle_observer.clone();
    let generation_timeout = state.config.backend_timeout;
    let generation_context = context.clone();
    let generation_lifecycle = lifecycle.clone();
    let generation_aborted = aborted.clone();
    let generation_prompts = request.prompt.prompts();
    let request_model = request.model.clone();
    let generation_request = request;
    let generation_events = stream::iter(0..generations)
        .then(move |generation| {
            let backend = generation_backend.clone();
            let observer = generation_observer.clone();
            let lifecycle = generation_lifecycle.clone();
            let aborted = generation_aborted.clone();
            let context = generation_context.clone();
            let mut generation_request = generation_request.clone();
            generation_request.prompt = generation_prompts[generation / choices].clone();
            generation_request.seed = generation_request
                .seed
                .map(|seed| seed.wrapping_add(generation as u64));
            async move {
                let result = if aborted.load(Ordering::Acquire) {
                    Ok(Box::pin(stream::empty()) as crate::backend::CompletionStream)
                } else {
                    let backend_context =
                        request_context(&context, class, trusted_agent_session, true);
                    call_backend_with_context(
                        observer,
                        &context,
                        InferenceBackendOperation::CompletionStream,
                        "completion_stream",
                        generation_timeout,
                        &backend_context,
                        backend.completion_stream(generation_request, backend_context.clone()),
                    )
                    .await
                    .map(|stream| {
                        Box::pin(observe_backend_stream(stream, lifecycle))
                            as crate::backend::CompletionStream
                    })
                };
                (generation, result)
            }
        })
        .flat_map(|(generation, result)| match result {
            Ok(stream) => {
                futures_util::future::Either::Left(stream.map(move |item| (generation, item)))
            }
            Err(error) => futures_util::future::Either::Right(stream::once(async move {
                (generation, Err(error))
            })),
        });

    let usage_lifecycle = lifecycle.clone();
    let convert_aggregate = aggregate.clone();
    let convert_aborted = aborted;
    let chunk_id = shared_id.clone();
    let converted = generation_events.filter_map(move |item| {
        let aggregate = convert_aggregate.clone();
        let aborted = convert_aborted.clone();
        let usage_lifecycle = usage_lifecycle.clone();
        let shared_id = chunk_id.clone();
        async move {
            match item {
                (generation, Ok(mut chunk)) => {
                    chunk.id = shared_id;
                    chunk.created = created;
                    for choice_field in &mut chunk.choices {
                        choice_field.index = generation as u32;
                    }
                    if let Some(usage) = chunk.usage.as_ref() {
                        usage_lifecycle.capture_usage(usage);
                        let mut aggregate = aggregate.lock().expect("fan-out usage lock");
                        // OpenAI counts each prompt once: the first choice of
                        // a prompt contributes its prompt tokens.
                        if generation % choices == 0 {
                            aggregate.prompt_tokens =
                                aggregate.prompt_tokens.saturating_add(usage.prompt_tokens);
                        }
                        aggregate.completion_tokens = aggregate
                            .completion_tokens
                            .saturating_add(usage.completion_tokens);
                        aggregate.total_tokens = aggregate
                            .prompt_tokens
                            .saturating_add(aggregate.completion_tokens);
                        return None;
                    }
                    Some(json_event(&chunk))
                }
                (_, Err(error)) => {
                    aborted.store(true, Ordering::Release);
                    Some(json_event(&error.body()))
                }
            }
        }
    });

    let final_aggregate = aggregate;
    let final_id = shared_id;
    let final_model = request_model;
    let completion_lifecycle = lifecycle.clone();
    let finalize = stream::once(async move {
        if !include_usage {
            return None;
        }
        let usage = final_aggregate.lock().expect("fan-out usage lock").clone();
        let mut chunk = CompletionChunk::usage(final_model, usage);
        chunk.id = final_id;
        chunk.created = created;
        Some(json_event(&chunk))
    })
    .filter_map(|option| async move { option });

    let events = converted.chain(finalize).chain(stream::once(async move {
        completion_lifecycle.mark_protocol_complete();
        done_event()
    }));
    Ok(sse_response(events, cancellation, lifecycle))
}

/// Prompt-array / multi-choice completions fan-out: one backend generation per
/// (prompt, choice), merged into one response with prompt-major indexes.
/// Usage follows OpenAI: each prompt is counted once, completion tokens sum.
#[allow(clippy::too_many_arguments)]
async fn completions_fan_out(
    state: &FrontendState,
    context: &InferenceLifecycleContext,
    class: crate::InferenceRequestClass,
    trusted_agent_session: bool,
    request: CompletionRequest,
    choices: usize,
    generations: usize,
) -> Result<Response, InferenceError> {
    let model = request.model.clone();
    let prompts = request.prompt.prompts();
    let mut merged_choices = Vec::with_capacity(generations);
    let mut usage = Usage::new(0, 0);
    let mut envelope: Option<CompletionResponse> = None;
    for generation in 0..generations {
        let prompt_index = generation / choices;
        let choice_index = generation % choices;
        let mut generation_request = request.clone();
        generation_request.prompt = prompts[prompt_index].clone();
        generation_request.seed = generation_request
            .seed
            .map(|seed| seed.wrapping_add(generation as u64));
        let backend_context = request_context(context, class, trusted_agent_session, false);
        let mut response = call_backend_with_context(
            state.config.lifecycle_observer.clone(),
            context,
            InferenceBackendOperation::Completion,
            "completion",
            state.config.backend_timeout,
            &backend_context,
            state
                .backend
                .completion_with_context(generation_request, backend_context.clone()),
        )
        .await?;
        if choice_index == 0 {
            usage.prompt_tokens = usage
                .prompt_tokens
                .saturating_add(response.usage.prompt_tokens);
        }
        usage.completion_tokens = usage
            .completion_tokens
            .saturating_add(response.usage.completion_tokens);
        for mut choice in std::mem::take(&mut response.choices) {
            choice.index = generation as u32;
            merged_choices.push(choice);
        }
        envelope.get_or_insert_with(|| CompletionResponse {
            id: response.id.clone(),
            object: "text_completion",
            created: response.created,
            model: model.clone(),
            choices: Vec::new(),
            usage: Usage::new(0, 0),
            timings: response.timings.clone(),
            receipt: response.receipt.clone(),
        });
    }
    usage.total_tokens = usage.prompt_tokens.saturating_add(usage.completion_tokens);
    state.response_completed(context, InferenceBackendOperation::Completion, &usage);
    let mut response = envelope.expect("at least one generation ran");
    response.choices = merged_choices;
    response.usage = usage.clone();
    Ok(json_response_with_usage(response, &usage))
}

#[derive(Clone, Copy)]
struct TerminalUsage(TokenUsage);

/// Threads a hook-minted [`CapsuleMarker`] from the handler to
/// `frontend_lifecycle_middleware`, the same `Response::extensions()` relay
/// [`TerminalUsage`] already uses to get authoritative usage from inside the
/// handler out to the one layer that can write response headers.
#[derive(Clone)]
pub(crate) struct CapsuleMarkerExtension(pub(crate) CapsuleMarker);

/// The rung-ladder response-leg header: see
/// `mesh/docs/plugins/openai-exchange-lifecycle-design-note.md`.
static X_CAPSULE_ID_HEADER: HeaderName = HeaderName::from_static("x-capsule-id");

/// Threads [`crate::chat::ChatCompletionResponse::exchange_id`] from the handler to
/// `frontend_lifecycle_middleware`, mirroring [`CapsuleMarkerExtension`] —
/// the same relay, for the exchange id rather than the response
/// marker.
#[derive(Clone)]
struct ExchangeIdExtension(String);

/// The per-exchange join-key header shared with other consumers of the exchange —
/// see [`crate::hooks::ChatExchangeRoute::exchange_id`].
static X_EXCHANGE_ID_HEADER: HeaderName = HeaderName::from_static("x-exchange-id");

fn authoritative_usage(usage: &Usage) -> Option<TokenUsage> {
    TokenUsage::from_counts(
        Some(u64::from(usage.prompt_tokens)),
        Some(u64::from(usage.completion_tokens)),
        Some(u64::from(usage.total_tokens)),
    )
    .map(|authoritative| {
        authoritative.with_cached_prompt_tokens(
            usage
                .prompt_tokens_details
                .as_ref()
                .map(|details| u64::from(details.cached_tokens)),
        )
    })
}

pub(crate) fn json_response_with_usage<T: Serialize>(value: T, usage: &Usage) -> Response {
    let mut response = Json(value).into_response();
    if let Some(usage) = authoritative_usage(usage) {
        response.extensions_mut().insert(TerminalUsage(usage));
    }
    response
}

pub(crate) fn agent_session_from_header(
    config: &InferenceFrontendConfig,
    headers: &HeaderMap,
) -> InferenceResult<Option<AgentSessionIdentity>> {
    let Some(name) = config.agent_session_header.as_ref() else {
        return Ok(None);
    };
    let Some(value) = headers.get(name) else {
        return Ok(None);
    };
    let value = value.to_str().map_err(|_| {
        InferenceError::invalid_request("configured agent-session header is not valid UTF-8")
    })?;
    AgentSessionIdentity::new(
        value,
        AgentSessionSource::TrustedHeader(name.as_str().to_owned()),
    )
    .map(Some)
}

/// A backend context for routes without agent sessions or stream usage,
/// carrying the tier and cache partition the front end stamped on it.
pub(crate) fn plain_request_context(
    request_id: RequestId,
    headers: &HeaderMap,
) -> InferenceRequestContext {
    let context = InferenceRequestContext::with_request_id(request_id)
        .with_request_class(crate::InferenceRequestClass::from_headers(headers));
    #[cfg(feature = "trace")]
    let context = context.with_trace_context(crate::lifecycle::trace_context_from_headers(headers));
    #[cfg(not(feature = "trace"))]
    let _ = headers;
    context
}

pub(crate) fn request_context(
    lifecycle: &InferenceLifecycleContext,
    class: crate::InferenceRequestClass,
    trusted_agent_session: bool,
    observe_stream_usage: bool,
) -> InferenceRequestContext {
    let mut context = InferenceRequestContext::with_request_id(lifecycle.request_id)
        .with_receipt(lifecycle.receipt)
        .with_request_class(class);
    #[cfg(feature = "trace")]
    {
        context = context.with_trace_context(lifecycle.trace_context.clone());
    }
    if let Some(id) = crate::http_exchange::current_host_exchange_id() {
        context.publish_exchange_id(id);
    }
    if trusted_agent_session {
        context = context.with_trusted_agent_session();
    }
    if observe_stream_usage {
        context = context.with_stream_usage_observation();
    }
    context
}

pub(crate) fn json_payload<T>(
    payload: Result<Json<T>, JsonRejection>,
) -> Result<Json<T>, InferenceError> {
    payload.map_err(|rejection| {
        if rejection.status() == StatusCode::PAYLOAD_TOO_LARGE {
            return InferenceError::payload_too_large(format!(
                "request body too large: {rejection}"
            ));
        }
        // A body that is valid JSON but does not match the request shape keeps
        // the endpoint's explanation, so the caller learns what to send; an
        // endpoint can name the accepted shapes itself. A malformed body gets
        // OpenAI's parse-failure message, without the framework's detail, and no
        // machine-readable `code`.
        if matches!(rejection, JsonRejection::JsonDataError(_)) {
            let detail = rejection.to_string();
            let detail = detail
                .strip_prefix("Failed to deserialize the JSON body into the target type: ")
                .unwrap_or(&detail);
            // Drop serde_json's byte position: the member that failed is the
            // part the caller can act on, and the position would change with a
            // harmless reformat of the same request.
            let detail = detail
                .rsplit_once(" at line ")
                .map_or(detail, |(message, _)| message);
            return InferenceError::invalid_request(format!("invalid request body: {detail}"))
                .without_code();
        }
        InferenceError::invalid_request("We could not parse the JSON body of your request.")
            .without_code()
    })
}

async fn not_found(uri: Uri) -> Response {
    route_error(&uri, InferenceError::route_not_found(&uri))
}

async fn method_not_allowed(method: Method, uri: Uri) -> Response {
    route_error(&uri, InferenceError::method_not_allowed(method))
}

fn route_error(uri: &Uri, error: InferenceError) -> Response {
    if uri.path() == "/v1/messages" || uri.path().starts_with("/v1/messages/") {
        crate::anthropic::AnthropicRejection::from(error).into_response()
    } else {
        error.into_response()
    }
}

/// Ensure every request past this ingress carries a client nonce: forward one
/// the harness already sent unchanged, or mint a fresh one and mark its
/// origin. This is the one seam every harness talking to the local frontend
/// goes through, mirroring how `x-request-id` is already guaranteed present
/// by this same middleware. Returns the resolved nonce and, only when this
/// call minted it, the origin-marker value — both echoed onto the response
/// as well, so the resolution is externally observable in either direction.
fn apply_client_nonce_headers(request: &mut Request<Body>) -> (HeaderValue, Option<HeaderValue>) {
    let (nonce_value, nonce_origin) = client_nonce_from_headers_or_generate(request.headers());
    // The origin marker asserts this frontend minted the nonce. Always remove
    // an inbound marker first so a caller can never forge a `frontend` origin on
    // a nonce it supplied itself — only re-insert it when we minted the value.
    request.headers_mut().remove(&CLIENT_NONCE_ORIGIN_HEADER);
    request
        .headers_mut()
        .insert(CLIENT_NONCE_HEADER.clone(), nonce_value.clone());
    if let Some(origin_value) = &nonce_origin {
        request
            .headers_mut()
            .insert(CLIENT_NONCE_ORIGIN_HEADER.clone(), origin_value.clone());
    }
    (nonce_value, nonce_origin)
}

async fn frontend_lifecycle_middleware(
    State(state): State<FrontendState>,
    mut request: Request<Body>,
    next: Next,
) -> Response {
    if !state.config.trust_request_class_headers {
        request.headers_mut().remove(crate::REQUEST_TIER_HEADER);
        request.headers_mut().remove(crate::CACHE_PARTITION_HEADER);
    }
    let (nonce_value, nonce_origin) = apply_client_nonce_headers(&mut request);
    let request_id = request_id_from_headers_or_generate(request.headers());
    let method = request.method().clone();
    let uri = request.uri().clone();
    let context = InferenceLifecycleContext::new(
        request_id,
        lifecycle_method(&method),
        lifecycle_route(&uri),
    )
    .with_receipt(crate::receipts::ReceiptRequest::from_headers(
        request.headers(),
    ));
    #[cfg(feature = "trace")]
    let context = context.with_trace_context(crate::lifecycle::trace_context_from_headers(
        request.headers(),
    ));
    request.extensions_mut().insert(request_id);
    request.extensions_mut().insert(context.clone());
    let mut lifecycle =
        RequestLifecycle::admit(state.config.lifecycle_observer.clone(), context.clone());

    let mut response = next.run(request).await;
    let (header_name, header_value) = request_id_response_header(&request_id);
    response.headers_mut().insert(header_name, header_value);
    response
        .headers_mut()
        .insert(CLIENT_NONCE_HEADER.clone(), nonce_value);
    if let Some(origin_value) = nonce_origin {
        response
            .headers_mut()
            .insert(CLIENT_NONCE_ORIGIN_HEADER.clone(), origin_value);
    }
    if let Some(marker) = response
        .extensions()
        .get::<CapsuleMarkerExtension>()
        .map(|extension| extension.0.clone())
        && let Ok(value) = HeaderValue::from_str(&marker.capsule_id)
    {
        response
            .headers_mut()
            .insert(X_CAPSULE_ID_HEADER.clone(), value);
    }
    let exchange_id = response
        .extensions()
        .get::<ExchangeIdExtension>()
        .map(|extension| extension.0.clone());
    let host_exchange_id = response
        .extensions()
        .get::<crate::http_exchange::HostExchangeId>()
        .map(|id| id.0.clone());
    if host_exchange_id.is_none()
        && let Some(exchange_id) = &exchange_id
        && let Ok(value) = HeaderValue::from_str(exchange_id)
    {
        response
            .headers_mut()
            .insert(X_EXCHANGE_ID_HEADER.clone(), value);
    }
    if is_streaming_response(&response) {
        lifecycle.transfer_to_stream();
    } else {
        let usage = response
            .extensions()
            .get::<TerminalUsage>()
            .map(|usage| usage.0);
        lifecycle.finish_with_usage(response.status(), usage, host_exchange_id.or(exchange_id));
    }
    tracing::info!(
        request_id = %request_id.as_ref(),
        method = ?context.method,
        route = ?context.route,
        status = %response.status(),
        "openai frontend request"
    );
    response
}

fn lifecycle_method(method: &Method) -> InferenceRequestMethod {
    match *method {
        Method::GET => InferenceRequestMethod::Get,
        Method::POST => InferenceRequestMethod::Post,
        _ => InferenceRequestMethod::Other,
    }
}

/// Classify the endpoint path for lifecycle events without retaining query parameters.
fn lifecycle_route(uri: &Uri) -> InferenceFrontendRoute {
    match uri.path() {
        "/health" => InferenceFrontendRoute::Health,
        "/healthz" => InferenceFrontendRoute::Healthz,
        "/readyz" => InferenceFrontendRoute::Readyz,
        "/v1/models" | "/skippy/v1/models" => InferenceFrontendRoute::Models,
        path if path.starts_with("/v1/models/") => InferenceFrontendRoute::Models,
        "/v1/embeddings" => InferenceFrontendRoute::Embeddings,
        "/v1/rerank" => InferenceFrontendRoute::Rerank,
        "/v1/audio/speech" => InferenceFrontendRoute::AudioSpeech,
        "/v1/audio/transcriptions" => InferenceFrontendRoute::AudioTranscriptions,
        "/v1/audio/translations" => InferenceFrontendRoute::AudioTranslations,
        "/v1/chat/completions" => InferenceFrontendRoute::ChatCompletions,
        "/v1/completions" => InferenceFrontendRoute::Completions,
        "/v1/responses" => InferenceFrontendRoute::Responses,
        "/v1/responses/compact" => InferenceFrontendRoute::Responses,
        "/v1/decisions" => InferenceFrontendRoute::Decisions,
        "/v1/messages/count_tokens" => InferenceFrontendRoute::MessagesCountTokens,
        "/v1/messages" => InferenceFrontendRoute::Messages,
        "/v1/systemone" | "/systemone" => InferenceFrontendRoute::SystemOne,
        "/v1/realtime" => InferenceFrontendRoute::Realtime,
        _ => InferenceFrontendRoute::Unknown,
    }
}

#[cfg(test)]
#[path = "router/max_tool_calls_tests.rs"]
mod max_tool_calls_tests;
#[cfg(test)]
#[path = "router_tests.rs"]
mod tests;
