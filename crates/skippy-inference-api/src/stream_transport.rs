//! Experimental local chat calls and embedded pressure reporting.
//!
//! Callers choose direct chat explicitly through [`InferenceSessionStream`].
//! The pressure setting does not change how chat requests are routed.

use async_trait::async_trait;
use std::task::Poll;

use crate::{
    InferenceBackend, InferenceRequestContext, InferenceResult,
    generation::{GenerationEventStream, GenerationRequest, GenerationResponse},
};

/// Enables pressure updates for an embedded runtime in experimental mode.
#[derive(
    Clone, Copy, Debug, Default, Eq, Hash, PartialEq, serde::Serialize, serde::Deserialize,
)]
#[serde(rename_all = "snake_case")]
pub enum LocalStreamMode {
    #[default]
    Legacy,
    ExperimentalStreaming,
}

impl LocalStreamMode {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Legacy => "legacy",
            Self::ExperimentalStreaming => "experimental_streaming",
        }
    }

    pub const fn is_experimental_streaming(self) -> bool {
        matches!(self, Self::ExperimentalStreaming)
    }
}

impl std::fmt::Display for LocalStreamMode {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter.write_str(self.as_str())
    }
}

/// Observational runtime load snapshot from the embedded generation controller.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct LocalPressureSnapshot {
    pub generation: u64,
    pub active_lanes: u32,
    pub queued_requests: u32,
    #[serde(default)]
    pub lane_limit: u32,
    #[serde(default)]
    pub queue_capacity: u32,
    pub captured_at_unix_nanos: u64,
}

/// Direct chat calls on an [`InferenceBackend`]. Use a fresh context per request.
/// Dropping a pending call or an unfinished stream cancels its context.
#[async_trait]
pub trait InferenceSessionStream: Send + Sync {
    async fn open_chat_stream(
        &self,
        request: GenerationRequest,
        context: InferenceRequestContext,
    ) -> InferenceResult<GenerationEventStream>;

    async fn complete_chat(
        &self,
        request: GenerationRequest,
        context: InferenceRequestContext,
    ) -> InferenceResult<GenerationResponse>;
}

// Direct calls bypass the HTTP request and SSE cancellation guards.
struct CancelOnDrop(Option<crate::CancellationToken>);

impl CancelOnDrop {
    fn disarm(&mut self) {
        self.0 = None;
    }
}

impl Drop for CancelOnDrop {
    fn drop(&mut self) {
        if let Some(token) = &self.0 {
            token.cancel();
        }
    }
}

#[async_trait]
impl<T> InferenceSessionStream for T
where
    T: InferenceBackend + ?Sized,
{
    async fn open_chat_stream(
        &self,
        request: GenerationRequest,
        context: InferenceRequestContext,
    ) -> InferenceResult<GenerationEventStream> {
        let mut guard = CancelOnDrop(Some(context.cancellation_token()));
        let mut stream = match self.chat_completion_stream(request, context).await {
            Ok(stream) => stream,
            Err(error) => {
                guard.disarm();
                return Err(error);
            }
        };
        Ok(Box::pin(futures_util::stream::poll_fn(move |cx| {
            let next = stream.as_mut().poll_next(cx);
            if matches!(next, Poll::Ready(None | Some(Err(_)))) {
                guard.disarm();
            }
            next
        })))
    }

    async fn complete_chat(
        &self,
        request: GenerationRequest,
        context: InferenceRequestContext,
    ) -> InferenceResult<GenerationResponse> {
        let mut guard = CancelOnDrop(Some(context.cancellation_token()));
        let result = self.chat_completion_with_context(request, context).await;
        guard.disarm();
        result
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        InferenceRequestClass, InferenceRequestTier, RequestId, Usage,
        generation::{GenerationEvent, GenerationMessage, MessageContent},
        models::ModelObject,
    };
    use futures_util::{StreamExt, stream};
    use std::{
        collections::BTreeMap,
        sync::{Arc, Mutex},
    };

    struct ContextCaptureBackend {
        seen_context: Mutex<Option<InferenceRequestContext>>,
    }

    impl ContextCaptureBackend {
        fn new() -> Self {
            Self {
                seen_context: Mutex::new(None),
            }
        }
    }

    #[async_trait]
    impl InferenceBackend for ContextCaptureBackend {
        async fn models(&self) -> InferenceResult<Vec<ModelObject>> {
            Ok(Vec::new())
        }

        async fn chat_completion(
            &self,
            request: GenerationRequest,
        ) -> InferenceResult<GenerationResponse> {
            Ok(GenerationResponse::new(
                request.model,
                "ok",
                Usage::default(),
            ))
        }

        async fn chat_completion_with_context(
            &self,
            request: GenerationRequest,
            context: InferenceRequestContext,
        ) -> InferenceResult<GenerationResponse> {
            *self.seen_context.lock().expect("lock") = Some(context);
            tokio::task::yield_now().await;
            self.chat_completion(request).await
        }

        async fn chat_completion_stream(
            &self,
            request: GenerationRequest,
            context: InferenceRequestContext,
        ) -> InferenceResult<GenerationEventStream> {
            *self.seen_context.lock().expect("lock") = Some(context);
            tokio::task::yield_now().await;
            let model = request.model;
            Ok(Box::pin(stream::iter(vec![
                Ok(GenerationEvent::delta(model.clone(), "hi")),
                Ok(GenerationEvent::done(model)),
            ])))
        }
    }

    #[test]
    fn local_stream_mode_defaults_to_legacy_and_round_trips_serde() {
        assert_eq!(LocalStreamMode::default(), LocalStreamMode::Legacy);
        assert!(!LocalStreamMode::Legacy.is_experimental_streaming());
        assert!(LocalStreamMode::ExperimentalStreaming.is_experimental_streaming());

        for mode in [
            LocalStreamMode::Legacy,
            LocalStreamMode::ExperimentalStreaming,
        ] {
            let json = serde_json::to_string(&mode).expect("serialize");
            let parsed: LocalStreamMode = serde_json::from_str(&json).expect("deserialize");
            assert_eq!(parsed, mode);
        }
    }

    #[tokio::test]
    async fn dropping_pending_calls_cancels_the_backend_context() {
        let backend = ContextCaptureBackend::new();
        let context = InferenceRequestContext::new();
        let mut open = backend.open_chat_stream(GenerationRequest::default(), context.clone());
        assert!(futures_util::poll!(&mut open).is_pending());
        drop(open);
        assert!(context.is_cancelled());

        let context = InferenceRequestContext::new();
        let mut complete = backend.complete_chat(GenerationRequest::default(), context.clone());
        assert!(futures_util::poll!(&mut complete).is_pending());
        drop(complete);
        assert!(context.is_cancelled());
    }

    #[tokio::test]
    async fn only_unfinished_streams_cancel_on_drop() {
        let backend = ContextCaptureBackend::new();
        let context = InferenceRequestContext::new();
        let stream = backend
            .open_chat_stream(GenerationRequest::default(), context.clone())
            .await
            .expect("open stream");
        assert!(!context.is_cancelled());
        drop(stream);
        assert!(context.is_cancelled());

        let context = InferenceRequestContext::new();
        let stream = backend
            .open_chat_stream(GenerationRequest::default(), context.clone())
            .await
            .expect("open stream");
        assert_eq!(stream.count().await, 2);
        assert!(!context.is_cancelled());
    }

    #[tokio::test]
    async fn session_stream_delegation_preserves_request_context() {
        let backend = Arc::new(ContextCaptureBackend::new());
        let session: Arc<dyn InferenceSessionStream> = backend.clone();
        let req_id = RequestId::new();
        let class = InferenceRequestClass::new(InferenceRequestTier::Trusted, true);
        let ctx = InferenceRequestContext::with_request_id(req_id).with_request_class(class);

        let request = GenerationRequest {
            model: "test-model".to_owned(),
            messages: vec![GenerationMessage {
                role: "user".to_owned(),
                content: Some(MessageContent::Text("hello".to_owned())),
                extra: BTreeMap::new(),
            }],
            stream: true,
            ..GenerationRequest::default()
        };

        let mut stream = session
            .open_chat_stream(request.clone(), ctx.clone())
            .await
            .expect("open stream");
        let first = stream.next().await.expect("first").expect("ok");
        assert_eq!(first.choices[0].delta.content.as_deref(), Some("hi"));

        let captured = backend
            .seen_context
            .lock()
            .expect("lock")
            .take()
            .expect("captured context");
        assert_eq!(captured.request_id(), Some(req_id));
        assert_eq!(captured.request_class(), class);

        ctx.cancel();
        let _ = session
            .complete_chat(request, ctx)
            .await
            .expect("complete chat");
        let captured = backend
            .seen_context
            .lock()
            .expect("lock")
            .take()
            .expect("captured complete context");
        assert!(captured.is_cancelled());
        assert_eq!(captured.request_id(), Some(req_id));
        assert_eq!(captured.request_class(), class);
    }
}
