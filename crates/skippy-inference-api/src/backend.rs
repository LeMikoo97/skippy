use std::{
    num::NonZeroUsize,
    pin::Pin,
    sync::{
        Arc, OnceLock,
        atomic::{AtomicU8, Ordering},
    },
};

use async_trait::async_trait;
use futures_core::Stream;
use tokio::sync::Notify;

use crate::{
    audio::{
        AudioResponse, AudioSpeechRequest, AudioTranscriptionRequest, AudioTranscriptionResponse,
    },
    completions::{CompletionChunk, CompletionRequest, CompletionResponse},
    embeddings::{EmbeddingResponse, EmbeddingsRequest},
    errors::InferenceError,
    generation::{GenerationEventStream, GenerationRequest, GenerationResponse},
    lifecycle::RequestId,
    models::ModelObject,
    rerank::{RerankRequest, RerankResponse},
    system_one::{SystemOneRequest, SystemOneResponse},
};

pub type CompletionStream =
    Pin<Box<dyn Stream<Item = InferenceResult<CompletionChunk>> + Send + 'static>>;

pub type InferenceResult<T> = Result<T, InferenceError>;

/// Why an inference request or stream was cancelled.
#[repr(u8)]
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum StreamCancelReason {
    Unspecified = 1,
    ClientDisconnected = 2,
    DownstreamWriteTimeout = 3,
    PeerHedged = 4,
    NodeDraining = 5,
    DeadlineExceeded = 6,
}

impl StreamCancelReason {
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Unspecified => "unspecified",
            Self::ClientDisconnected => "client_disconnected",
            Self::DownstreamWriteTimeout => "downstream_write_timeout",
            Self::PeerHedged => "peer_hedged",
            Self::NodeDraining => "node_draining",
            Self::DeadlineExceeded => "deadline_exceeded",
        }
    }

    const fn from_raw(raw: u8) -> Option<Self> {
        match raw {
            0 => None,
            1 => Some(Self::Unspecified),
            2 => Some(Self::ClientDisconnected),
            3 => Some(Self::DownstreamWriteTimeout),
            4 => Some(Self::PeerHedged),
            5 => Some(Self::NodeDraining),
            6 => Some(Self::DeadlineExceeded),
            _ => Some(Self::Unspecified),
        }
    }
}

impl std::fmt::Display for StreamCancelReason {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter.write_str(self.as_str())
    }
}

#[derive(Debug, Default)]
struct CancellationState {
    reason: AtomicU8,
    notify: Notify,
}

#[derive(Debug, Clone, Default)]
pub struct CancellationToken {
    state: Arc<CancellationState>,
}

impl CancellationToken {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    pub fn cancel(&self) {
        self.cancel_with_reason(StreamCancelReason::Unspecified);
    }

    /// Record the first cancellation reason and wake any waiters.
    pub fn cancel_with_reason(&self, reason: StreamCancelReason) {
        if self
            .state
            .reason
            .compare_exchange(0, reason as u8, Ordering::AcqRel, Ordering::Acquire)
            .is_ok()
        {
            self.state.notify.notify_waiters();
        }
    }

    #[must_use]
    pub fn is_cancelled(&self) -> bool {
        self.state.reason.load(Ordering::Acquire) != 0
    }

    #[must_use]
    pub fn cancel_reason(&self) -> Option<StreamCancelReason> {
        StreamCancelReason::from_raw(self.state.reason.load(Ordering::Acquire))
    }

    pub async fn cancelled(&self) {
        loop {
            let notified = self.state.notify.notified();
            tokio::pin!(notified);
            notified.as_mut().enable();
            if self.is_cancelled() {
                return;
            }
            notified.await;
        }
    }
}

#[derive(Debug, Clone)]
pub struct InferenceRequestContext {
    cancellation: CancellationToken,
    request_id: Option<RequestId>,
    exchange_id: Arc<OnceLock<String>>,
    stream_usage_observation: bool,
    trusted_agent_session: bool,
    execution_scope: Option<crate::InferenceExecutionScope>,
    execution_lease: Option<Arc<dyn crate::InferenceExecutionLease>>,
    backend_lease: Option<crate::model_dispatch::BackendLease>,
    receipt: Option<crate::receipts::ReceiptRequest>,
    request_class: crate::InferenceRequestClass,
    #[cfg(feature = "trace")]
    trace_context: Option<skippy_trace::SpanContext>,
}

impl InferenceRequestContext {
    pub fn new() -> Self {
        Self::default()
    }

    /// Create a backend context correlated to a frontend request identifier.
    pub fn with_request_id(request_id: RequestId) -> Self {
        Self {
            request_id: Some(request_id),
            ..Self::default()
        }
    }

    /// Enable internal usage observation for an HTTP streaming adapter.
    ///
    /// This is deliberately independent of the client's `include_usage` wire
    /// option: a backend may provide usage to the frontend for lifecycle
    /// accounting while the frontend still suppresses it on the client wire.
    pub fn with_stream_usage_observation(mut self) -> Self {
        self.stream_usage_observation = true;
        self
    }

    /// Return whether an HTTP adapter requested internal stream usage.
    pub fn observes_stream_usage(&self) -> bool {
        self.stream_usage_observation
    }

    pub(crate) fn with_trusted_agent_session(mut self) -> Self {
        self.trusted_agent_session = true;
        self
    }

    /// Return whether the endpoint's configured trusted header supplied the
    /// agent-session identity. Request body metadata cannot set this marker.
    pub fn has_trusted_agent_session(&self) -> bool {
        self.trusted_agent_session
    }

    /// Bind execution to a trusted backend owner's isolation and admission domain.
    /// The HTTP adapters never populate these fields from client-supplied data.
    pub fn with_execution_scope(
        mut self,
        scope: crate::InferenceExecutionScope,
        lease: Arc<dyn crate::InferenceExecutionLease>,
    ) -> Self {
        self.execution_scope = Some(scope);
        self.execution_lease = Some(lease);
        self
    }

    /// Return the trusted in-process isolation scope, if the backend owner installed one.
    pub fn execution_scope(&self) -> Option<crate::InferenceExecutionScope> {
        self.execution_scope
    }

    /// Carry the receipt binding the request asked for.
    pub fn with_receipt(mut self, receipt: Option<crate::receipts::ReceiptRequest>) -> Self {
        self.receipt = receipt;
        self
    }

    /// The receipt binding the request asked for: the client's VRF key and
    /// the parent turn.
    pub fn receipt(&self) -> Option<crate::receipts::ReceiptRequest> {
        self.receipt
    }

    /// Set the tier and cache partition a trusted front end assigned to this
    /// request. Without it a request is `local` and unpartitioned.
    pub fn with_request_class(mut self, class: crate::InferenceRequestClass) -> Self {
        self.request_class = class;
        self
    }

    /// Return the request's tier and cache partition.
    pub fn request_class(&self) -> crate::InferenceRequestClass {
        self.request_class
    }

    /// Attach an inbound or caller-supplied W3C Trace Context for span parenting.
    #[cfg(feature = "trace")]
    pub fn with_trace_context(mut self, trace_context: Option<skippy_trace::SpanContext>) -> Self {
        self.trace_context = trace_context;
        self
    }

    /// Return the W3C Trace Context associated with this request, if any.
    #[cfg(feature = "trace")]
    pub fn trace_context(&self) -> Option<&skippy_trace::SpanContext> {
        self.trace_context.as_ref()
    }

    /// Return the frontend request identifier when the caller supplied one.
    pub fn request_id(&self) -> Option<RequestId> {
        self.request_id
    }

    /// Publish the join key minted by the backend for a hook-tracked exchange.
    pub fn publish_exchange_id(&self, exchange_id: String) {
        let _ = self.exchange_id.set(exchange_id);
    }

    /// Return the join key published by a hook-tracked backend exchange.
    pub fn exchange_id(&self) -> Option<String> {
        self.exchange_id.get().cloned()
    }

    pub fn cancellation_token(&self) -> CancellationToken {
        self.cancellation.clone()
    }

    pub(crate) fn with_backend_lease(mut self, lease: crate::model_dispatch::BackendLease) -> Self {
        self.backend_lease = Some(lease);
        self
    }

    pub fn cancel(&self) {
        self.cancellation.cancel();
    }

    pub fn cancel_with_reason(&self, reason: StreamCancelReason) {
        self.cancellation.cancel_with_reason(reason);
    }

    #[must_use]
    pub fn is_cancelled(&self) -> bool {
        self.cancellation.is_cancelled()
    }

    #[must_use]
    pub fn cancel_reason(&self) -> Option<StreamCancelReason> {
        self.cancellation.cancel_reason()
    }
}

impl Default for InferenceRequestContext {
    /// Create an uncancelled request context without trusted identity or an execution lease.
    fn default() -> Self {
        Self {
            cancellation: CancellationToken::new(),
            request_id: None,
            exchange_id: Arc::new(OnceLock::new()),
            stream_usage_observation: false,
            trusted_agent_session: false,
            execution_scope: None,
            execution_lease: None,
            backend_lease: None,
            receipt: None,
            request_class: crate::InferenceRequestClass::default(),
            #[cfg(feature = "trace")]
            trace_context: None,
        }
    }
}

#[async_trait]
pub trait InferenceBackend: Send + Sync + 'static {
    /// HTTP lifecycle contract inherited by routers and transparent wrappers.
    fn http_exchange_policy(&self) -> Option<Arc<dyn crate::http_exchange::HttpExchangePolicy>> {
        None
    }

    /// The identity of the one model this backend serves, when it serves one.
    ///
    /// The frontend resolves a System One request that omits `model` to this
    /// identity: Strands Decider and other Jev-shape clients may leave the
    /// field out, and an omitted model means "the model this server serves".
    /// A backend without a single served model leaves the default `None`, and
    /// an omitted model then reaches it unchanged. Transparent wrappers
    /// delegate this to the backend they wrap.
    fn served_model_id(&self) -> Option<&str> {
        None
    }

    async fn models(&self) -> InferenceResult<Vec<ModelObject>>;

    /// Effective token capacity for a single loaded model, when known.
    fn context_window_tokens(&self) -> Option<NonZeroUsize> {
        None
    }

    /// Count the model-rendered chat prompt without generating or running hooks.
    async fn count_chat_tokens(&self, _request: GenerationRequest) -> InferenceResult<u32> {
        Err(InferenceError::unsupported(
            "token counting is unavailable for this backend",
        ))
    }

    async fn chat_completion(
        &self,
        request: GenerationRequest,
    ) -> InferenceResult<GenerationResponse>;

    async fn chat_completion_with_context(
        &self,
        request: GenerationRequest,
        _context: InferenceRequestContext,
    ) -> InferenceResult<GenerationResponse> {
        self.chat_completion(request).await
    }

    async fn chat_completion_stream(
        &self,
        request: GenerationRequest,
        context: InferenceRequestContext,
    ) -> InferenceResult<GenerationEventStream>;

    async fn completion(&self, _request: CompletionRequest) -> InferenceResult<CompletionResponse> {
        Err(InferenceError::unsupported(
            "/v1/completions is not supported by this backend",
        ))
    }

    async fn completion_with_context(
        &self,
        request: CompletionRequest,
        _context: InferenceRequestContext,
    ) -> InferenceResult<CompletionResponse> {
        self.completion(request).await
    }

    async fn completion_stream(
        &self,
        _request: CompletionRequest,
        _context: InferenceRequestContext,
    ) -> InferenceResult<CompletionStream> {
        Err(InferenceError::unsupported(
            "/v1/completions streaming is not supported by this backend",
        ))
    }

    async fn system_one(&self, _request: SystemOneRequest) -> InferenceResult<SystemOneResponse> {
        Err(InferenceError::unsupported(
            "/v1/systemone is not supported by this backend",
        ))
    }

    /// Serve System One with the request's tier and isolation. The default
    /// ignores the context for backends without tiered caches.
    async fn system_one_with_context(
        &self,
        request: SystemOneRequest,
        _context: InferenceRequestContext,
    ) -> InferenceResult<SystemOneResponse> {
        self.system_one(request).await
    }

    /// Embed text or token batches. The default rejects unsupported backends.
    async fn embeddings(
        &self,
        _request: EmbeddingsRequest,
        _context: InferenceRequestContext,
    ) -> InferenceResult<EmbeddingResponse> {
        Err(InferenceError::unsupported(
            "/v1/embeddings is not supported by this backend",
        ))
    }

    /// Rank documents against a query, preserving their original indexes.
    async fn rerank(
        &self,
        _request: RerankRequest,
        _context: InferenceRequestContext,
    ) -> InferenceResult<RerankResponse> {
        Err(InferenceError::unsupported(
            "/v1/rerank is not supported by this backend",
        ))
    }

    /// Synthesize binary audio; unsupported codecs and voices must return errors.
    async fn audio_speech(
        &self,
        _request: AudioSpeechRequest,
        _context: InferenceRequestContext,
    ) -> InferenceResult<AudioResponse> {
        Err(InferenceError::unsupported(
            "/v1/audio/speech is not supported by this backend",
        ))
    }

    /// Transcribe uploaded audio in its source language using the request context.
    async fn audio_transcription(
        &self,
        _request: AudioTranscriptionRequest,
        _context: InferenceRequestContext,
    ) -> InferenceResult<AudioTranscriptionResponse> {
        Err(InferenceError::unsupported(
            "/v1/audio/transcriptions is not supported by this backend",
        ))
    }

    /// Translate uploaded audio into English; unsupported backends fail explicitly.
    async fn audio_translation(
        &self,
        _request: AudioTranscriptionRequest,
        _context: InferenceRequestContext,
    ) -> InferenceResult<AudioTranscriptionResponse> {
        Err(InferenceError::unsupported(
            "/v1/audio/translations is not supported by this backend",
        ))
    }

    /// Open a live transcription session; unsupported backends fail explicitly.
    async fn realtime_transcription(
        &self,
        _config: crate::realtime::RealtimeTranscriptionConfig,
        _context: InferenceRequestContext,
    ) -> InferenceResult<crate::realtime::RealtimeTranscriptionSession> {
        Err(InferenceError::unsupported(
            "/v1/realtime transcription is not supported by this backend",
        ))
    }
}

pub(crate) type SharedBackend = Arc<dyn InferenceBackend>;

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn cancellation_reason_is_first_writer_wins_and_wakes_waiters() {
        let context = InferenceRequestContext::new();
        let token = context.cancellation_token();
        assert!(!context.is_cancelled());
        assert_eq!(context.cancel_reason(), None);
        assert_eq!(token.cancel_reason(), None);

        let waiter_token = token.clone();
        let waiter = tokio::spawn(async move {
            waiter_token.cancelled().await;
            waiter_token.cancel_reason()
        });
        tokio::task::yield_now().await;

        context.cancel_with_reason(StreamCancelReason::ClientDisconnected);
        token.cancel_with_reason(StreamCancelReason::DeadlineExceeded);
        context.cancel();

        assert!(context.is_cancelled());
        assert!(token.is_cancelled());
        assert_eq!(
            context.cancel_reason(),
            Some(StreamCancelReason::ClientDisconnected)
        );
        assert_eq!(
            token.cancel_reason(),
            Some(StreamCancelReason::ClientDisconnected)
        );
        assert_eq!(
            waiter.await.expect("waiter completes"),
            Some(StreamCancelReason::ClientDisconnected)
        );
    }

    #[test]
    fn stream_cancel_reason_variants_round_trip_token_and_serde() {
        let default_token = CancellationToken::new();
        default_token.cancel();
        assert_eq!(
            default_token.cancel_reason(),
            Some(StreamCancelReason::Unspecified)
        );

        for reason in [
            StreamCancelReason::Unspecified,
            StreamCancelReason::ClientDisconnected,
            StreamCancelReason::DownstreamWriteTimeout,
            StreamCancelReason::PeerHedged,
            StreamCancelReason::NodeDraining,
            StreamCancelReason::DeadlineExceeded,
        ] {
            let token = CancellationToken::new();
            token.cancel_with_reason(reason);
            assert_eq!(token.cancel_reason(), Some(reason));

            let json = serde_json::to_string(&reason).expect("serialize");
            let parsed: StreamCancelReason = serde_json::from_str(&json).expect("deserialize");
            assert_eq!(parsed, reason);
            assert_eq!(reason.to_string(), reason.as_str());
        }
    }
}
