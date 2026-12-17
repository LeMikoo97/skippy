//! Serve native decision models through the common inference API.

use std::{num::NonZeroUsize, sync::Arc};

use async_trait::async_trait;
use skippy_inference_api::{
    InferenceBackend, InferenceError, InferenceRequestContext, InferenceResult, ModelObject,
    SystemOneRequest, SystemOneResponse, generation::GenerationEventStream,
    generation::GenerationRequest, generation::GenerationResponse,
};
use skippy_runtime::DecisionModel;
use tokio::{sync::Semaphore, task};

use super::{CancelDecisionOnDrop, run_on_model};

/// Serves `POST /v1/decisions` and `POST /v1/systemone` from a native decision model.
#[derive(Clone)]
pub struct DecisionModelBackend {
    model_id: String,
    model: Arc<dyn DecisionModel + Send + Sync>,
    lane: Arc<Semaphore>,
}

impl DecisionModelBackend {
    pub fn new(model_id: impl Into<String>, model: Arc<dyn DecisionModel + Send + Sync>) -> Self {
        Self {
            model_id: model_id.into(),
            model,
            lane: Arc::new(Semaphore::new(1)),
        }
    }
}

#[async_trait]
impl InferenceBackend for DecisionModelBackend {
    fn served_model_id(&self) -> Option<&str> {
        Some(&self.model_id)
    }

    async fn models(&self) -> InferenceResult<Vec<ModelObject>> {
        Ok(vec![
            ModelObject::new(self.model_id.clone())
                .with_context_window_tokens(self.context_window_tokens()),
        ])
    }

    fn context_window_tokens(&self) -> Option<NonZeroUsize> {
        self.model.context_window_tokens()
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
        let cancellation = context.cancellation_token();
        let mut cancel_on_drop = CancelDecisionOnDrop(Some(cancellation.clone()));
        // Dedicated decision models serialize native reads. Queue here so
        // cancelled waiters never consume a blocking worker or native lane.
        let permit = tokio::select! {
            biased;
            _ = cancellation.cancelled() => {
                return Err(InferenceError::cancelled("decision request cancelled"));
            }
            permit = self.lane.clone().acquire_owned() => {
                permit.map_err(|_| InferenceError::cancelled("decision lane is closed"))?
            }
        };
        let backend = self.clone();
        let result = task::spawn_blocking(crate::telemetry::trace_context::propagate(move || {
            let _permit = permit;
            let result = run_on_model(
                backend.model.as_ref(),
                &backend.model_id,
                request,
                context.cancellation_token(),
            );
            // Keep the execution lease until the blocking model call exits.
            drop(context);
            result
        }))
        .await
        .map_err(|error| {
            InferenceError::backend(format!("System One execution task failed: {error}"))
        })?;
        cancel_on_drop.0 = None;
        result
    }

    async fn chat_completion(
        &self,
        _request: GenerationRequest,
    ) -> InferenceResult<GenerationResponse> {
        Err(decision_only())
    }

    async fn chat_completion_stream(
        &self,
        _request: GenerationRequest,
        _context: InferenceRequestContext,
    ) -> InferenceResult<GenerationEventStream> {
        Err(decision_only())
    }
}

fn decision_only() -> InferenceError {
    InferenceError::unsupported(
        "this model serves decisions; use POST /v1/decisions or POST /v1/systemone",
    )
}

#[cfg(test)]
mod tests {
    use std::sync::Mutex;

    use axum::body::{Body, to_bytes};
    use axum::http::{Request, StatusCode};
    use serde_json::{Value, json};
    use skippy_runtime::{DecisionError, DecisionOutput, DecisionQuestionKind, DecisionRequest};
    use tower::ServiceExt;

    use super::*;

    /// Answers every question with a fixed distribution and records what it
    /// was asked, so the tests see exactly what reached the model.
    #[derive(Default)]
    struct FakeModel {
        seen: Mutex<Vec<DecisionRequest>>,
        refuse: Option<&'static str>,
    }

    impl DecisionModel for FakeModel {
        fn context_window_tokens(&self) -> Option<NonZeroUsize> {
            NonZeroUsize::new(2048)
        }

        fn decide(&self, request: &DecisionRequest) -> Result<DecisionOutput, DecisionError> {
            self.seen.lock().unwrap().push(request.clone());
            if let Some(reason) = self.refuse {
                return Err(DecisionError::InvalidRequest(reason.into()));
            }
            let probabilities = request
                .questions
                .iter()
                .map(|question| match &question.kind {
                    DecisionQuestionKind::Noul { .. } => vec![0.8, 0.2],
                    DecisionQuestionKind::Choice { options } => {
                        // The last option in request order wins.
                        let mut distribution =
                            vec![0.1 / (options.len() - 1) as f32; options.len()];
                        *distribution.last_mut().unwrap() = 0.9;
                        distribution
                    }
                    DecisionQuestionKind::Score { levels } => {
                        vec![1.0 / levels.len() as f32; levels.len()]
                    }
                })
                .collect();
            Ok(DecisionOutput {
                probabilities,
                input_tokens: 42,
            })
        }
    }

    struct ParkedDecision {
        worker_started: Mutex<Option<tokio::sync::oneshot::Sender<()>>>,
        worker_cancelled: Mutex<Option<tokio::sync::oneshot::Sender<()>>>,
        worker_exit: Mutex<std::sync::mpsc::Receiver<()>>,
    }

    impl DecisionModel for ParkedDecision {
        fn decide(&self, _: &DecisionRequest) -> Result<DecisionOutput, DecisionError> {
            unreachable!("the context-aware path must be used")
        }

        fn decide_cancellable(
            &self,
            _: &DecisionRequest,
            cancellation: skippy_runtime::DecisionCancellation<'_>,
        ) -> Result<DecisionOutput, DecisionError> {
            self.worker_started
                .lock()
                .unwrap()
                .take()
                .unwrap()
                .send(())
                .unwrap();
            let deadline = std::time::Instant::now() + WAIT_LIMIT;
            while cancellation.checkpoint().is_ok() {
                assert!(
                    std::time::Instant::now() < deadline,
                    "worker was never cancelled"
                );
                std::thread::yield_now();
            }
            self.worker_cancelled
                .lock()
                .unwrap()
                .take()
                .unwrap()
                .send(())
                .unwrap();
            self.worker_exit
                .lock()
                .unwrap()
                .recv_timeout(WAIT_LIMIT)
                .unwrap();
            Err(DecisionError::cancelled())
        }
    }

    #[derive(Debug)]
    struct ObservedLease(Option<tokio::sync::oneshot::Sender<()>>);

    impl skippy_inference_api::InferenceExecutionLease for ObservedLease {}

    impl Drop for ObservedLease {
        fn drop(&mut self) {
            if let Some(released) = self.0.take() {
                let _ = released.send(());
            }
        }
    }

    const WAIT_LIMIT: std::time::Duration = std::time::Duration::from_secs(10);

    fn request() -> SystemOneRequest {
        serde_json::from_value(json!({
            "model": "decision",
            "state": "pending",
            "questions": {"work": {"type": "noul"}}
        }))
        .unwrap()
    }

    #[tokio::test]
    async fn a_pre_cancelled_decision_does_not_enter_the_model() {
        let model = Arc::new(FakeModel::default());
        let backend = DecisionModelBackend::new("decision", model.clone());
        let context = InferenceRequestContext::new();
        context.cancel();
        let error = backend
            .system_one_with_context(request(), context)
            .await
            .unwrap_err();
        assert_eq!(
            error.kind(),
            skippy_inference_api::InferenceErrorKind::Cancelled
        );
        assert!(model.seen.lock().unwrap().is_empty());
    }

    #[tokio::test]
    async fn a_cancelled_waiter_does_not_enter_the_decision_lane() {
        let model = Arc::new(FakeModel::default());
        let backend = DecisionModelBackend::new("decision", model.clone());
        let _occupied = backend.lane.acquire().await.unwrap();
        let context = InferenceRequestContext::new();
        let mut waiting = Box::pin(backend.system_one_with_context(request(), context.clone()));
        assert!(futures_util::poll!(&mut waiting).is_pending());

        context.cancel();
        let error = tokio::time::timeout(WAIT_LIMIT, waiting)
            .await
            .unwrap()
            .unwrap_err();
        assert_eq!(
            error.kind(),
            skippy_inference_api::InferenceErrorKind::Cancelled
        );
        assert!(model.seen.lock().unwrap().is_empty());
    }

    #[tokio::test]
    async fn abandoning_a_decision_signals_the_worker_and_retains_its_lease() {
        let (started, worker_started) = tokio::sync::oneshot::channel();
        let (cancelled, worker_cancelled) = tokio::sync::oneshot::channel();
        let (finish, worker_exit) = std::sync::mpsc::channel();
        let (release, mut released) = tokio::sync::oneshot::channel();
        let backend = DecisionModelBackend::new(
            "decision",
            Arc::new(ParkedDecision {
                worker_started: Mutex::new(Some(started)),
                worker_cancelled: Mutex::new(Some(cancelled)),
                worker_exit: Mutex::new(worker_exit),
            }),
        );
        let context = InferenceRequestContext::new().with_execution_scope(
            skippy_inference_api::InferenceExecutionScope::new(),
            Arc::new(ObservedLease(Some(release))),
        );
        let waiter =
            task::spawn(async move { backend.system_one_with_context(request(), context).await });
        tokio::time::timeout(WAIT_LIMIT, worker_started)
            .await
            .unwrap()
            .unwrap();
        waiter.abort();
        assert!(waiter.await.unwrap_err().is_cancelled());
        tokio::time::timeout(WAIT_LIMIT, worker_cancelled)
            .await
            .unwrap()
            .unwrap();
        assert_eq!(
            released.try_recv(),
            Err(tokio::sync::oneshot::error::TryRecvError::Empty)
        );

        finish.send(()).unwrap();
        tokio::time::timeout(WAIT_LIMIT, released)
            .await
            .unwrap()
            .unwrap();
    }

    async fn post(model: Arc<FakeModel>, path: &str, body: Value) -> (StatusCode, Value) {
        post_raw(model, path, body.to_string()).await
    }

    /// Sends the body text as given. `json!` goes through serde_json's sorted
    /// map, so tests about request order must spell the JSON out.
    async fn post_raw(model: Arc<FakeModel>, path: &str, body: String) -> (StatusCode, Value) {
        let router = skippy_inference_api::router_for(Arc::new(DecisionModelBackend::new(
            "laya-test",
            model,
        )));
        let response = router
            .oneshot(
                Request::post(path)
                    .header("content-type", "application/json")
                    .body(Body::from(body))
                    .unwrap(),
            )
            .await
            .unwrap();
        let status = response.status();
        let bytes = to_bytes(response.into_body(), 1 << 20).await.unwrap();
        (
            status,
            serde_json::from_slice(&bytes).unwrap_or(Value::Null),
        )
    }

    #[tokio::test]
    async fn systemone_reaches_the_model_and_maps_answers() {
        let model = Arc::new(FakeModel::default());
        let (status, body) = post_raw(
            model.clone(),
            "/systemone",
            r#"{"model":"laya-test","state":{"zeta":1,"alpha":2},"questions":{"billing":{"type":"noul","instructions":"Billing?"},"team":{"type":"choice","criteria":{"support":"","billing":""}},"urgency":{"type":"score","criteria":["low","high"]}}}"#.to_string(),
        )
        .await;
        assert_eq!(status, StatusCode::OK, "{body}");
        assert_eq!(body["model"], "laya-test");
        assert_eq!(
            body["usage"],
            json!({"input_tokens": 42, "output_tokens": 0})
        );
        assert!((body["answers"]["billing"]["noul"].as_f64().unwrap() - 0.8).abs() < 1e-6);
        // Request order reaches the model: `billing` is the last option given.
        assert_eq!(body["answers"]["team"]["choice"], "billing");
        assert!((body["answers"]["urgency"]["score"].as_f64().unwrap() - 0.5).abs() < 1e-6);

        let seen = model.seen.lock().unwrap();
        let skippy_runtime::DecisionValue::Object(state) = &seen[0].state else {
            panic!("object state")
        };
        assert_eq!(state[0].0, "zeta");
    }

    #[tokio::test]
    async fn a_jev_alias_is_accepted() {
        let (status, body) = post(
            Arc::new(FakeModel::default()),
            "/systemone",
            json!({"model": "openjev-latest", "state": "s", "questions": {"q": {"type": "noul"}}}),
        )
        .await;
        assert_eq!(status, StatusCode::OK, "{body}");
        assert_eq!(body["model"], "openjev-latest");
    }

    #[tokio::test]
    async fn a_strands_decider_alias_is_accepted() {
        // Strands Decider clients may hard-code their reference server's
        // default model name; like the Jev aliases it names the served model.
        let (status, body) = post(
            Arc::new(FakeModel::default()),
            "/systemone",
            json!({"model": "strands-decider-latest", "state": "s", "questions": {"q": {"type": "noul"}}}),
        )
        .await;
        assert_eq!(status, StatusCode::OK, "{body}");
        assert_eq!(body["model"], "strands-decider-latest");
    }

    #[tokio::test]
    async fn an_omitted_model_resolves_to_the_served_model() {
        // The Strands Decider server defaults `model`, and its published
        // examples omit it. The frontend resolves the omission to this
        // backend's served identity, so validation passes and the response
        // echoes the served name.
        let (status, body) = post_raw(
            Arc::new(FakeModel::default()),
            "/systemone",
            r#"{"state":"s","questions":{"q":{"type":"noul","instructions":"Urgent?"}}}"#
                .to_string(),
        )
        .await;
        assert_eq!(status, StatusCode::OK, "{body}");
        assert_eq!(body["model"], "laya-test");
    }

    #[tokio::test]
    async fn requests_are_validated_before_the_model() {
        let model = Arc::new(FakeModel::default());
        let (status, _) = post(
            model.clone(),
            "/systemone",
            json!({"model": "other", "state": "s", "questions": {"q": {"type": "noul"}}}),
        )
        .await;
        assert_eq!(status, StatusCode::BAD_REQUEST);
        let (status, _) = post(
            model.clone(),
            "/systemone",
            json!({"model": "laya-test", "state": "s", "questions": {"q": {"type": "choice", "criteria": {"only": ""}}}}),
        )
        .await;
        assert_eq!(status, StatusCode::BAD_REQUEST);
        assert!(model.seen.lock().unwrap().is_empty());
    }

    #[tokio::test]
    async fn a_model_refusal_is_a_bad_request() {
        let model = Arc::new(FakeModel {
            refuse: Some("question options do not fit in the Laya sequence budget"),
            ..FakeModel::default()
        });
        let (status, body) = post(
            model,
            "/systemone",
            json!({"model": "laya-test", "state": "s", "questions": {"q": {"type": "noul"}}}),
        )
        .await;
        assert_eq!(status, StatusCode::BAD_REQUEST);
        assert!(body.to_string().contains("sequence budget"), "{body}");
    }

    #[tokio::test]
    async fn decisions_route_serves_the_native_model_backend() {
        let model = Arc::new(FakeModel::default());
        let (status, answer) = post(
            model.clone(),
            "/v1/decisions",
            json!({
                "model": "laya-test",
                "input": "I was charged twice",
                "questions": [{
                    "type": "choice",
                    "instructions": "Which team?",
                    "choices": [{"value": "technical"}, {"value": "billing"}]
                }]
            }),
        )
        .await;
        assert_eq!(status, StatusCode::OK, "{answer}");
        assert_eq!(answer["answers"][0]["choice"], "billing");
        assert_eq!(model.seen.lock().unwrap().len(), 1);
    }

    #[tokio::test]
    async fn chat_is_refused_and_models_lists_the_id_and_context_window() {
        let (status, _) = post(
            Arc::new(FakeModel::default()),
            "/v1/chat/completions",
            json!({"model": "laya-test", "messages": [{"role": "user", "content": "hi"}]}),
        )
        .await;
        assert!(!status.is_success(), "{status}");

        let router = skippy_inference_api::router_for(Arc::new(DecisionModelBackend::new(
            "laya-test",
            Arc::new(FakeModel::default()),
        )));
        let response = router
            .oneshot(Request::get("/v1/models").body(Body::empty()).unwrap())
            .await
            .unwrap();
        let bytes = to_bytes(response.into_body(), 1 << 20).await.unwrap();
        let models: Value = serde_json::from_slice(&bytes).unwrap();
        assert_eq!(models["data"][0]["id"], "laya-test");
        assert_eq!(models["data"][0]["context_window_tokens"], 2048);
    }
}
