use super::*;

#[tokio::test]
async fn system_one_is_mounted_under_openai_v1() {
    let response = post_json(
        "/v1/systemone",
        json!({
            "state": "release candidate",
            "model": "openjev-latest",
            "questions": {
                "safe": {
                    "type": "noul",
                    "instructions": "Is this safe?"
                }
            }
        }),
    )
    .await;
    assert_eq!(response.status(), StatusCode::OK);
    let body = response_body_json(response).await;
    assert_eq!(body["model"], "openjev-latest");
    assert_eq!(body["answers"]["safe"]["type"], "noul");
    assert_eq!(body["answers"]["safe"]["noul"], 0.875);
    assert_eq!(body["usage"]["input_tokens"], 12);
    assert_eq!(body["usage"]["output_tokens"], 0);
}

#[tokio::test]
async fn system_one_legacy_mount_matches_canonical_mount() {
    // Both mounts share one handler, so the answers must be identical.
    let payload = json!({
        "state": "release candidate",
        "model": "openjev-latest",
        "questions": {
            "safe": {
                "type": "noul",
                "instructions": "Is this safe?"
            }
        }
    });
    let canonical = post_json("/v1/systemone", payload.clone()).await;
    let legacy = post_json("/systemone", payload).await;
    assert_eq!(canonical.status(), StatusCode::OK);
    assert_eq!(legacy.status(), StatusCode::OK);
    assert_eq!(
        response_body_json(canonical).await,
        response_body_json(legacy).await
    );
}

#[tokio::test]
async fn system_one_route_preserves_jev_response_shape() {
    let response = post_json(
        "/systemone",
        json!({
            "state": "release candidate",
            "model": "openjev-latest",
            "questions": {
                "safe": {
                    "type": "noul",
                    "instructions": "Is this safe?"
                }
            }
        }),
    )
    .await;
    assert_eq!(response.status(), StatusCode::OK);
    let body = response_body_json(response).await;
    assert_eq!(body["model"], "openjev-latest");
    assert_eq!(body["answers"]["safe"]["type"], "noul");
    assert_eq!(body["answers"]["safe"]["noul"], 0.875);
    assert_eq!(body["usage"]["input_tokens"], 12);
    assert_eq!(body["usage"]["output_tokens"], 0);
}

/// A backend without a single served identity: an omitted `model` must reach
/// it unchanged, for its own validation to judge.
#[derive(Default)]
struct SystemOneCaptureBackend {
    requests: Arc<Mutex<Vec<SystemOneRequest>>>,
}

#[async_trait]
impl InferenceBackend for SystemOneCaptureBackend {
    async fn models(&self) -> InferenceResult<Vec<ModelObject>> {
        Ok(vec![ModelObject::new("capture-model")])
    }

    async fn system_one(&self, request: SystemOneRequest) -> InferenceResult<SystemOneResponse> {
        self.requests.lock().unwrap().push(request.clone());
        Ok(SystemOneResponse {
            model: request.model.clone(),
            answers: [(
                "safe".to_string(),
                crate::SystemOneAnswer::Noul { noul: 0.5 },
            )]
            .into_iter()
            .collect(),
            readouts: Default::default(),
            readout_usage: None,
            usage: crate::SystemOneUsage {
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
        unreachable!("System One capture tests do not chat")
    }

    async fn chat_completion_stream(
        &self,
        _request: GenerationRequest,
        _context: InferenceRequestContext,
    ) -> InferenceResult<GenerationEventStream> {
        unreachable!("System One capture tests do not chat")
    }
}

/// POST a raw JSON body verbatim. `json!` builds a sorted `serde_json::Map`,
/// which would erase the document order the request-order-preserving
/// deserializer exists to keep; wire smoke tests send their bytes as written.
async fn post_raw_json(path: &str, body: &str) -> axum::response::Response {
    let request = Request::builder()
        .method("POST")
        .uri(path)
        .header("content-type", "application/json")
        .body(Body::from(body.to_string()))
        .unwrap();
    router_for(Arc::new(FakeBackend))
        .oneshot(request)
        .await
        .unwrap()
}

/// The Strands Decider wire contract: `state` plus a `questions` object and
/// no `model` — their server defaults the field, and their published examples
/// omit it. The frontend resolves the omission to the served model identity
/// and answers in the Strands/Jev shape, including null choice criteria as
/// bare option labels. The body is the documented example, sent verbatim so
/// the option order survives to the order-preserving deserializer.
#[tokio::test]
async fn system_one_smoke_accepts_strands_decider_requests_without_model() {
    let response = post_raw_json(
        "/v1/systemone",
        r#"{
            "state": "Help! My payouts have been failing for 3 days! ",
            "questions": {
                "which_team": {
                    "type": "choice",
                    "instructions": "Which team should handle this?",
                    "criteria": {"billing": null, "sales": null, "retail": null}
                },
                "is_urgent": {
                    "type": "noul",
                    "instructions": "Does this convey urgency?"
                },
                "sentiment": {
                    "type": "score",
                    "instructions": "How frustrated is the customer?",
                    "criteria": ["negative", "neutral", "positive"]
                }
            }
        }"#,
    )
    .await;
    assert_eq!(response.status(), StatusCode::OK);
    let body = response_body_json(response).await;
    // The omitted model resolved to the backend's served identity.
    assert_eq!(body["model"], "org/repo:Q4_K_M");
    // Choice: the documented routing example, with null criteria.
    assert_eq!(body["answers"]["which_team"]["type"], "choice");
    assert_eq!(body["answers"]["which_team"]["choice"], "billing");
    assert_eq!(
        body["answers"]["which_team"]["probabilities"]["billing"],
        0.773
    );
    assert_eq!(
        body["answers"]["which_team"]["probabilities"]["sales"],
        0.121
    );
    assert_eq!(
        body["answers"]["which_team"]["probabilities"]["retail"],
        0.106
    );
    assert_eq!(body["answers"]["which_team"]["confidence"], 0.66);
    // Noul: the documented urgency example.
    assert_eq!(body["answers"]["is_urgent"]["type"], "noul");
    assert_eq!(body["answers"]["is_urgent"]["noul"], 0.858);
    // Score: the expected value over the ordered level indices.
    assert_eq!(body["answers"]["sentiment"]["type"], "score");
    assert_eq!(body["answers"]["sentiment"]["score"], 1.6);
    assert_eq!(body["answers"]["sentiment"]["legend"]["0"], "negative");
    assert_eq!(body["answers"]["sentiment"]["legend"]["2"], "positive");
    assert_eq!(body["answers"]["sentiment"]["probabilities"]["2"], 0.7);
    assert_eq!(body["answers"]["sentiment"]["confidence"], 0.55);
    assert_eq!(body["usage"]["input_tokens"], 37);
    assert_eq!(body["usage"]["output_tokens"], 0);
}

#[tokio::test]
async fn system_one_passes_an_omitted_model_to_a_backend_without_a_served_identity() {
    let backend = Arc::new(SystemOneCaptureBackend::default());
    let response = post_json_with_app_and_request_id(
        router_for(backend.clone()),
        "/v1/systemone",
        json!({
            "state": "release candidate",
            "questions": {
                "safe": {
                    "type": "noul",
                    "instructions": "Is this safe?"
                }
            }
        }),
        None,
    )
    .await;
    assert_eq!(response.status(), StatusCode::OK);
    let body = response_body_json(response).await;
    assert_eq!(body["model"], "");
    let seen = backend.requests.lock().unwrap();
    assert_eq!(seen.len(), 1);
    assert_eq!(seen[0].model, "");
}

#[tokio::test]
async fn system_one_keeps_an_explicit_model_name() {
    let response = post_json(
        "/v1/systemone",
        json!({
            "state": "release candidate",
            "model": "strands-decider-latest",
            "questions": {
                "safe": {
                    "type": "noul",
                    "instructions": "Is this safe?"
                }
            }
        }),
    )
    .await;
    assert_eq!(response.status(), StatusCode::OK);
    let body = response_body_json(response).await;
    // Resolution fills only an omitted model; an explicit name reaches the
    // backend for its own validation.
    assert_eq!(body["model"], "strands-decider-latest");
}
