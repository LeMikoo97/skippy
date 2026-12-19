//! Exercise the production router and prepared hook pipeline without model generation.
use super::*;
use axum::{
    body::{Body, to_bytes},
    http::{HeaderMap, Request, StatusCode},
};
use skippy_inference_api::{
    InferenceFrontendConfig, InferenceHookPolicy, RequestId, Usage,
    generation::GenerationEvent,
    http_exchange::{
        HttpExchangeAdmission, HttpExchangePolicy, current_http_exchange_observation_id,
    },
};
use tower::ServiceExt;

const HOST_ID: &str = "host-exchange";
const OBSERVATION_ID: &str = "separate-observation";

struct HostAdmission;

#[async_trait]
impl HttpExchangePolicy for HostAdmission {
    async fn received(
        &self,
        _method: &str,
        _path: &str,
        _headers: &HeaderMap,
        _body: &[u8],
        _request_id: RequestId,
    ) -> HttpExchangeAdmission {
        HttpExchangeAdmission {
            exchange_id: Some(HOST_ID.into()),
            observation_id: Some(OBSERVATION_ID.into()),
            ..Default::default()
        }
    }
}

#[derive(Default)]
struct HookIds {
    admissions: Mutex<Vec<String>>,
    routes: Mutex<Vec<String>>,
    terminals: Mutex<Vec<String>>,
}

#[async_trait]
impl InferenceHookPolicy for HookIds {
    fn requires_exchange_lifecycle(&self) -> bool {
        true
    }
    async fn admit_effective_chat_completion(
        &self,
        _request: &GenerationRequest,
        route: &ChatExchangeRoute,
    ) -> InferenceResult<()> {
        assert_eq!(
            current_http_exchange_observation_id().as_deref(),
            Some(OBSERVATION_ID)
        );
        self.admissions
            .lock()
            .unwrap()
            .push(route.exchange_id.clone());
        Ok(())
    }
    async fn on_effective_chat_completion(
        &self,
        _request: &GenerationRequest,
        route: &ChatExchangeRoute,
    ) {
        self.routes.lock().unwrap().push(route.exchange_id.clone());
    }
    async fn on_chat_completion_terminal(
        &self,
        _request: &GenerationRequest,
        id: &str,
        outcome: &ChatCompletionOutcome<'_>,
    ) {
        match outcome {
            ChatCompletionOutcome::Success { response } => {
                assert_eq!(response.exchange_id.as_deref(), Some(HOST_ID));
            }
            ChatCompletionOutcome::StreamCompleted => {}
            _ => panic!("unexpected terminal outcome"),
        }
        self.terminals.lock().unwrap().push(id.into());
    }
}

// Only generation is substituted: the serving hooks and HTTP routing are real.
struct PreparedBackend(StageOpenAiBackend);

#[async_trait]
impl InferenceBackend for PreparedBackend {
    async fn models(&self) -> InferenceResult<Vec<ModelObject>> {
        Ok(Vec::new())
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
        self.0
            .chat_completion_with_prepared_hooks(
                request,
                &context,
                |request, admission| async move {
                    admission.admit(&request).await?;
                    Ok(GenerationResponse::new(
                        request.model,
                        "hello",
                        Usage::new(2, 1),
                    ))
                },
            )
            .await
    }
    async fn chat_completion_stream(
        &self,
        request: GenerationRequest,
        context: InferenceRequestContext,
    ) -> InferenceResult<GenerationEventStream> {
        self.0
            .chat_completion_stream_with_prepared_hooks(
                request,
                &context,
                |request, admission| async move {
                    admission.admit(&request).await?;
                    let events = stream::iter([Ok(GenerationEvent::done(request.model))]);
                    Ok(Box::pin(events) as GenerationEventStream)
                },
            )
            .await
    }
}

#[tokio::test]
async fn host_id_reaches_prepared_hooks_and_headers_independently_of_lifecycle_hooks() {
    for tracked in [false, true] {
        for stream in [false, true] {
            let hooks = Arc::new(HookIds::default());
            let policy = tracked.then(|| hooks.clone() as Arc<dyn InferenceHookPolicy>);
            let backend = PreparedBackend(super::tests::hooks_test_backend(policy));
            let config = InferenceFrontendConfig::default()
                .with_http_exchange_policy(Arc::new(HostAdmission));
            let request = Request::builder()
                .method("POST")
                .uri("/v1/chat/completions")
                .header("content-type", "application/json")
                .body(Body::from(
                    json!({
                        "model": "tiny",
                        "messages": [{"role": "user", "content": "hi"}],
                        "skippy_hooks": false,
                        "stream": stream,
                    })
                    .to_string(),
                ))
                .unwrap();
            let response = skippy_inference_api::router_with_config(Arc::new(backend), config)
                .oneshot(request)
                .await
                .unwrap();
            assert_eq!(response.status(), StatusCode::OK);
            assert_eq!(response.headers()["x-exchange-id"], HOST_ID);
            let _ = to_bytes(response.into_body(), 1024 * 1024).await.unwrap();
            if tracked {
                tokio::time::timeout(Duration::from_secs(2), async {
                    while hooks.terminals.lock().unwrap().is_empty() {
                        tokio::task::yield_now().await;
                    }
                })
                .await
                .expect("stream terminal delivered");
            }
            let expected = if tracked { vec![HOST_ID] } else { vec![] };
            assert_eq!(*hooks.admissions.lock().unwrap(), expected);
            assert_eq!(*hooks.routes.lock().unwrap(), expected);
            assert_eq!(*hooks.terminals.lock().unwrap(), expected);
        }
    }
}
