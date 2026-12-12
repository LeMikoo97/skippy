use super::*;
use crate::common::{ReasoningEffort, normalize_reasoning_template_options};

#[tokio::test]
async fn canonical_reasoning_controls_reach_generation() {
    let backend = Arc::new(SessionCaptureBackend::default());
    let app = router_for(backend.clone());
    let messages = json!([{"role":"user","content":"hello"}]);
    let cases = [
        (
            "/v1/chat/completions",
            json!({
                "model":"capture-model", "messages":messages,
                "reasoning_effort":"none",
                "chat_template_kwargs":{"enable_thinking":true,"reasoning_effort":"high"}
            }),
            ReasoningEffort::None,
            None,
        ),
        (
            "/v1/responses",
            json!({"model":"capture-model","input":"hello","reasoning":{"effort":"xhigh"}}),
            ReasoningEffort::Xhigh,
            None,
        ),
        (
            "/v1/responses",
            json!({"model":"capture-model","input":"hello","reasoning":{"effort":"none"}}),
            ReasoningEffort::None,
            None,
        ),
        (
            "/v1/responses",
            json!({"model":"capture-model","input":"hello","reasoning":{"effort":"high"}}),
            ReasoningEffort::High,
            None,
        ),
        (
            "/v1/messages",
            json!({
                "model":"capture-model", "messages":messages, "max_tokens":2048,
                "thinking":{"type":"adaptive","display":"omitted"},
                "output_config":{"effort":"low"}
            }),
            ReasoningEffort::Low,
            None,
        ),
        (
            "/v1/messages",
            json!({
                "model":"capture-model", "messages":messages, "max_tokens":2048,
                "thinking":{"type":"enabled","budget_tokens":1024}
            }),
            ReasoningEffort::High,
            Some(1024),
        ),
        (
            "/v1/messages",
            json!({
                "model":"capture-model", "messages":messages, "max_tokens":2048,
                "thinking":{"type":"enabled","budget_tokens":1024,"display":"omitted"},
                "output_config":{"effort":"medium"}
            }),
            ReasoningEffort::Medium,
            Some(1024),
        ),
        (
            "/v1/messages",
            json!({
                "model":"capture-model", "messages":messages, "max_tokens":2048,
                "thinking":{"type":"disabled"}, "output_config":{"effort":"high"}
            }),
            ReasoningEffort::None,
            None,
        ),
    ];
    for (path, body, effort, budget) in cases {
        let response = post_json_with_app_and_request_id(app.clone(), path, body, None).await;
        let status = response.status();
        let json = response_body_json(response).await;
        assert_eq!(status, StatusCode::OK, "{json}");
        if path == "/v1/responses" {
            assert_eq!(json["reasoning"]["effort"], effort.as_str());
        }
        let request = backend.requests.lock().unwrap().pop().unwrap();
        assert_eq!(request.reasoning_effort, Some(effort));
        assert_eq!(
            request
                .reasoning
                .as_ref()
                .and_then(|config| config.max_tokens),
            budget
        );
        let template = normalize_reasoning_template_options(
            request.reasoning.as_ref(),
            request.reasoning_effort,
            &request.extra,
        )
        .unwrap();
        assert_eq!(
            template.enable_thinking,
            Some(effort != ReasoningEffort::None)
        );
        assert_eq!(
            template.chat_template_kwargs["reasoning_effort"],
            effort.as_str()
        );
        if path == "/v1/messages" {
            assert_eq!(request.effective_max_tokens(), Some(2048));
        }
    }
}

#[tokio::test]
async fn responses_rejects_reasoning_fields_outside_its_schema() {
    let backend = Arc::new(SessionCaptureBackend::default());
    let app = router_for(backend.clone());
    for (fields, param) in [
        (
            json!({"reasoning":{"effort":"high"},"reasoning_effort":"none"}),
            "reasoning_effort",
        ),
        (json!({"thinking_budget":2048}), "thinking_budget"),
        (json!({"reasoning":{"enabled":false}}), "reasoning.enabled"),
        (json!({"reasoning":{"effort":"on"}}), "reasoning.effort"),
        (
            json!({"reasoning":{"max_tokens":2048}}),
            "reasoning.max_tokens",
        ),
        (json!({"reasoning":{"exclude":true}}), "reasoning.exclude"),
    ] {
        let mut request = json!({"model":"capture-model","input":"hi"});
        request
            .as_object_mut()
            .unwrap()
            .extend(fields.as_object().unwrap().clone());
        let response =
            post_json_with_app_and_request_id(app.clone(), "/v1/responses", request, None).await;
        assert_eq!(response.status(), StatusCode::BAD_REQUEST);
        assert_eq!(response_body_json(response).await["error"]["param"], param);
    }
    assert!(backend.requests.lock().unwrap().is_empty());
}

#[tokio::test]
async fn anthropic_rejects_invalid_manual_budgets_and_unsupported_thinking_display() {
    let backend = Arc::new(SessionCaptureBackend::default());
    let app = router_for(backend.clone());
    for (thinking, message) in [
        (
            json!({"type":"enabled","budget_tokens":1023}),
            "thinking.budget_tokens",
        ),
        (
            json!({"type":"enabled","budget_tokens":2048}),
            "thinking.budget_tokens",
        ),
        (
            json!({"type":"adaptive","display":"summarized"}),
            "thinking summaries",
        ),
        (json!({"type":"between_tools"}), "thinking between tools"),
    ] {
        let response = post_json_with_app_and_request_id(
            app.clone(),
            "/v1/messages",
            json!({
                "model":"capture-model", "messages":[{"role":"user","content":"hello"}],
                "max_tokens":2048, "thinking":thinking
            }),
            None,
        )
        .await;
        assert_eq!(response.status(), StatusCode::BAD_REQUEST);
        assert!(
            response_body_json(response).await["error"]["message"]
                .as_str()
                .unwrap()
                .contains(message)
        );
    }
    assert!(backend.requests.lock().unwrap().is_empty());
}
