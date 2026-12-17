//! Dispatch typed inference operations through a model-specific backend lease.

use std::{
    any::Any,
    future::Future,
    pin::Pin,
    sync::Arc,
    task::{Context, Poll},
};

use async_trait::async_trait;
use futures_core::Stream;

use crate::{
    AudioResponse, AudioSpeechRequest, AudioTranscriptionRequest, AudioTranscriptionResponse,
    CompletionRequest, CompletionResponse, CompletionStream, EmbeddingResponse, EmbeddingsRequest,
    InferenceBackend, InferenceRequestContext, InferenceResult, ModelObject, RerankRequest,
    RerankResponse, SystemOneRequest, SystemOneResponse,
    generation::{GenerationEventStream, GenerationRequest, GenerationResponse},
    http_exchange::HttpExchangePolicy,
    realtime::{RealtimeTranscriptionConfig, RealtimeTranscriptionSession},
};

/// Keeps the backend and its owning runtime or admission permit alive through
/// the entire request, including consumption or drop of a streaming response.
#[derive(Clone)]
pub struct BackendLease {
    backend: Arc<dyn InferenceBackend>,
    extensions: axum::http::Extensions,
    _owner: Arc<dyn Any + Send + Sync>,
}

impl std::fmt::Debug for BackendLease {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("BackendLease").finish_non_exhaustive()
    }
}

impl BackendLease {
    pub fn new(backend: Arc<dyn InferenceBackend>, owner: Arc<dyn Any + Send + Sync>) -> Self {
        Self {
            backend,
            _owner: owner,
            extensions: axum::http::Extensions::new(),
        }
    }

    pub fn backend(&self) -> &Arc<dyn InferenceBackend> {
        &self.backend
    }

    /// Attach task data to the same lifetime as the loaded backend.
    pub fn with_extension<T: Clone + Send + Sync + 'static>(mut self, value: T) -> Self {
        self.extensions.insert(value);
        self
    }

    pub fn extension<T: Send + Sync + 'static>(&self) -> Option<&T> {
        self.extensions.get::<T>()
    }

    /// Wrap an existing backend in an admission lease while preserving its task data.
    pub fn with_owner(&self, owner: Arc<dyn Any + Send + Sync>) -> Self {
        Self {
            backend: self.backend.clone(),
            _owner: owner,
            extensions: self.extensions.clone(),
        }
    }
}

pub trait ModelLookup: Send + Sync + 'static {
    fn ready_models(&self) -> impl Future<Output = InferenceResult<Vec<ModelObject>>> + Send;

    fn acquire(
        &self,
        id: &str,
        context: Option<&InferenceRequestContext>,
    ) -> impl Future<Output = InferenceResult<BackendLease>> + Send;

    /// A policy applying to the public HTTP listener, before model dispatch.
    fn http_exchange_policy(&self) -> Option<Arc<dyn HttpExchangePolicy>> {
        None
    }
}

pub struct ModelDispatcher<L>(pub L);

/// Serve a composed registry on a caller-owned listener.
pub async fn serve_models(
    listener: tokio::net::TcpListener,
    backend: Arc<dyn InferenceBackend>,
    shutdown: impl Future<Output = ()> + Send + 'static,
) -> std::io::Result<()> {
    axum::serve(listener, crate::router_for(backend))
        .with_graceful_shutdown(shutdown)
        .await
}

#[async_trait]
impl<L: ModelLookup> InferenceBackend for ModelDispatcher<L> {
    fn http_exchange_policy(&self) -> Option<Arc<dyn HttpExchangePolicy>> {
        self.0.http_exchange_policy()
    }

    async fn models(&self) -> InferenceResult<Vec<ModelObject>> {
        self.0.ready_models().await
    }

    async fn count_chat_tokens(&self, request: GenerationRequest) -> InferenceResult<u32> {
        let lease = self.0.acquire(&request.model, None).await?;
        lease.backend.count_chat_tokens(request).await
    }

    async fn chat_completion(
        &self,
        request: GenerationRequest,
    ) -> InferenceResult<GenerationResponse> {
        self.chat_completion_with_context(request, InferenceRequestContext::new())
            .await
    }

    async fn chat_completion_with_context(
        &self,
        request: GenerationRequest,
        context: InferenceRequestContext,
    ) -> InferenceResult<GenerationResponse> {
        let lease = self.0.acquire(&request.model, Some(&context)).await?;
        lease
            .backend
            .chat_completion_with_context(request, context)
            .await
    }

    async fn chat_completion_stream(
        &self,
        request: GenerationRequest,
        context: InferenceRequestContext,
    ) -> InferenceResult<GenerationEventStream> {
        let lease = self.0.acquire(&request.model, Some(&context)).await?;
        let stream = lease
            .backend
            .chat_completion_stream(request, context)
            .await?;
        Ok(retain_stream(stream, lease))
    }

    async fn completion(&self, request: CompletionRequest) -> InferenceResult<CompletionResponse> {
        self.completion_with_context(request, InferenceRequestContext::new())
            .await
    }

    async fn completion_with_context(
        &self,
        request: CompletionRequest,
        context: InferenceRequestContext,
    ) -> InferenceResult<CompletionResponse> {
        let lease = self.0.acquire(&request.model, Some(&context)).await?;
        lease
            .backend
            .completion_with_context(request, context)
            .await
    }

    async fn completion_stream(
        &self,
        request: CompletionRequest,
        context: InferenceRequestContext,
    ) -> InferenceResult<CompletionStream> {
        let lease = self.0.acquire(&request.model, Some(&context)).await?;
        let stream = lease.backend.completion_stream(request, context).await?;
        Ok(retain_stream(stream, lease))
    }

    async fn system_one(&self, request: SystemOneRequest) -> InferenceResult<SystemOneResponse> {
        self.system_one_with_context(request, InferenceRequestContext::new())
            .await
    }

    async fn system_one_with_context(
        &self,
        request: SystemOneRequest,
        context: InferenceRequestContext,
    ) -> InferenceResult<SystemOneResponse> {
        if context.is_cancelled() {
            return Err(crate::InferenceError::cancelled(
                "decision request cancelled",
            ));
        }
        // A Strands Decider or Jev-shape client may omit `model`; a registry
        // serving exactly one ready model resolves the omission to it. With
        // several ready models the omission stands and `acquire` rejects it.
        let mut request = request;
        if request.model.is_empty()
            && let [only] = self.0.ready_models().await?.as_slice()
        {
            request.model = only.id.clone();
        }
        let lease = self.0.acquire(&request.model, Some(&context)).await?;
        lease
            .backend
            .system_one_with_context(request, context.with_backend_lease(lease.clone()))
            .await
    }

    async fn embeddings(
        &self,
        request: EmbeddingsRequest,
        context: InferenceRequestContext,
    ) -> InferenceResult<EmbeddingResponse> {
        let lease = self.0.acquire(&request.model, Some(&context)).await?;
        lease
            .backend
            .embeddings(request, context.with_backend_lease(lease.clone()))
            .await
    }

    async fn rerank(
        &self,
        request: RerankRequest,
        context: InferenceRequestContext,
    ) -> InferenceResult<RerankResponse> {
        let lease = self.0.acquire(&request.model, Some(&context)).await?;
        lease.backend.rerank(request, context).await
    }

    async fn audio_speech(
        &self,
        request: AudioSpeechRequest,
        context: InferenceRequestContext,
    ) -> InferenceResult<AudioResponse> {
        let lease = self.0.acquire(&request.model, Some(&context)).await?;
        lease.backend.audio_speech(request, context).await
    }

    async fn audio_transcription(
        &self,
        request: AudioTranscriptionRequest,
        context: InferenceRequestContext,
    ) -> InferenceResult<AudioTranscriptionResponse> {
        let lease = self.0.acquire(&request.model, Some(&context)).await?;
        lease
            .backend
            .audio_transcription(request, context.with_backend_lease(lease.clone()))
            .await
    }

    async fn audio_translation(
        &self,
        request: AudioTranscriptionRequest,
        context: InferenceRequestContext,
    ) -> InferenceResult<AudioTranscriptionResponse> {
        let lease = self.0.acquire(&request.model, Some(&context)).await?;
        lease.backend.audio_translation(request, context).await
    }

    async fn realtime_transcription(
        &self,
        request: RealtimeTranscriptionConfig,
        context: InferenceRequestContext,
    ) -> InferenceResult<RealtimeTranscriptionSession> {
        let lease = self.0.acquire(&request.model, Some(&context)).await?;
        let session = lease
            .backend
            .realtime_transcription(request, context.with_backend_lease(lease.clone()))
            .await?;
        Ok(retain_realtime(session, lease))
    }
}

fn retain_stream<T: 'static>(
    stream: Pin<Box<dyn Stream<Item = T> + Send>>,
    lease: BackendLease,
) -> Pin<Box<dyn Stream<Item = T> + Send>> {
    Box::pin(RetainedStream {
        stream: Some(stream),
        lease: Some(lease),
    })
}

struct RetainedStream<T> {
    stream: Option<Pin<Box<dyn Stream<Item = T> + Send>>>,
    lease: Option<BackendLease>,
}

impl<T> Stream for RetainedStream<T> {
    type Item = T;

    fn poll_next(mut self: Pin<&mut Self>, context: &mut Context<'_>) -> Poll<Option<T>> {
        let Some(stream) = self.stream.as_mut() else {
            return Poll::Ready(None);
        };
        let item = stream.as_mut().poll_next(context);
        if matches!(item, Poll::Ready(None)) {
            self.stream = None;
            self.lease = None;
        }
        item
    }
}

fn retain_realtime(
    session: RealtimeTranscriptionSession,
    lease: BackendLease,
) -> RealtimeTranscriptionSession {
    let RealtimeTranscriptionSession { input, mut output } = session;
    let (sender, receiver) = tokio::sync::mpsc::channel(16);
    tokio::spawn(async move {
        let _lease = lease;
        loop {
            let item = tokio::select! {
                () = sender.closed() => break,
                item = output.recv() => item,
            };
            let Some(item) = item else { break };
            if sender.send(item).await.is_err() {
                break;
            }
        }
    });
    RealtimeTranscriptionSession {
        input,
        output: receiver,
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Mutex;

    use crate::{
        InferenceError, SystemOneUsage,
        system_one::{SystemOneJson, SystemOneQuestion},
    };

    use super::*;

    fn system_one_request(model: &str) -> SystemOneRequest {
        SystemOneRequest {
            state: SystemOneJson::Null,
            model: model.to_string(),
            questions: [(
                "q".to_string(),
                SystemOneQuestion::Noul {
                    instructions: None,
                    criteria: None,
                },
            )]
            .into(),
            images: None,
            steps: None,
            samples: None,
            think: None,
            sequential: None,
        }
    }

    #[derive(Default)]
    struct RecordingSystemOneBackend {
        seen: Mutex<Vec<String>>,
        cancellation: Mutex<Option<crate::CancellationToken>>,
    }

    #[async_trait]
    impl InferenceBackend for RecordingSystemOneBackend {
        async fn models(&self) -> InferenceResult<Vec<ModelObject>> {
            Ok(vec![ModelObject::new("served-model")])
        }

        async fn system_one_with_context(
            &self,
            request: SystemOneRequest,
            context: InferenceRequestContext,
        ) -> InferenceResult<SystemOneResponse> {
            *self.cancellation.lock().unwrap() = Some(context.cancellation_token());
            self.seen.lock().unwrap().push(request.model.clone());
            Ok(SystemOneResponse {
                model: request.model,
                answers: Default::default(),
                readouts: Default::default(),
                readout_usage: None,
                usage: SystemOneUsage {
                    input_tokens: 1,
                    output_tokens: 0,
                    cached_tokens: 0,
                },
            })
        }

        async fn chat_completion(
            &self,
            _request: GenerationRequest,
        ) -> InferenceResult<GenerationResponse> {
            unreachable!("System One dispatch tests do not chat")
        }

        async fn chat_completion_stream(
            &self,
            _request: GenerationRequest,
            _context: InferenceRequestContext,
        ) -> InferenceResult<GenerationEventStream> {
            unreachable!("System One dispatch tests do not chat")
        }
    }

    struct FixedRegistry {
        ids: Vec<String>,
        backend: Arc<RecordingSystemOneBackend>,
    }

    impl ModelLookup for FixedRegistry {
        async fn ready_models(&self) -> InferenceResult<Vec<ModelObject>> {
            Ok(self
                .ids
                .iter()
                .map(|id| ModelObject::new(id.clone()))
                .collect())
        }

        async fn acquire(
            &self,
            id: &str,
            _context: Option<&InferenceRequestContext>,
        ) -> InferenceResult<BackendLease> {
            if !self.ids.iter().any(|known| known == id) {
                return Err(InferenceError::model_not_found(id));
            }
            Ok(BackendLease::new(self.backend.clone(), Arc::new(())))
        }
    }

    /// A Strands Decider or Jev-shape client may omit `model`; a registry
    /// serving exactly one ready model resolves the omission to it before
    /// dispatch, so the request validates against the served identity.
    #[tokio::test]
    async fn a_single_ready_model_resolves_an_omitted_system_one_model() {
        let backend = Arc::new(RecordingSystemOneBackend::default());
        let dispatcher = ModelDispatcher(FixedRegistry {
            ids: vec!["served-model".to_string()],
            backend: backend.clone(),
        });
        let response = dispatcher
            .system_one(system_one_request(""))
            .await
            .expect("the omission resolves to the single ready model");
        assert_eq!(response.model, "served-model");
        assert_eq!(
            *backend.seen.lock().unwrap(),
            vec!["served-model".to_string()]
        );
    }

    #[tokio::test]
    async fn decision_dispatch_forwards_the_callers_cancellation() {
        let backend = Arc::new(RecordingSystemOneBackend::default());
        let dispatcher = ModelDispatcher(FixedRegistry {
            ids: vec!["served-model".to_string()],
            backend: backend.clone(),
        });
        let context = InferenceRequestContext::new();
        dispatcher
            .system_one_with_context(system_one_request("served-model"), context.clone())
            .await
            .unwrap();
        context.cancel();
        assert!(
            backend
                .cancellation
                .lock()
                .unwrap()
                .as_ref()
                .unwrap()
                .is_cancelled()
        );
    }

    /// With several ready models the omission is ambiguous: it must stand and
    /// be rejected by dispatch rather than silently pick a model.
    #[tokio::test]
    async fn several_ready_models_leave_an_omitted_model_unresolved() {
        let backend = Arc::new(RecordingSystemOneBackend::default());
        let dispatcher = ModelDispatcher(FixedRegistry {
            ids: vec!["first".to_string(), "second".to_string()],
            backend: backend.clone(),
        });
        dispatcher
            .system_one(system_one_request(""))
            .await
            .unwrap_err();
        assert!(backend.seen.lock().unwrap().is_empty());
    }
}
