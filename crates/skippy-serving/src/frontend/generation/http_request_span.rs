//! One span per OpenAI HTTP request. Everything the handler does, including
//! blocking work it hands off, nests beneath it. A streamed response keeps the
//! span open until its body ends or the client goes away, so the span covers
//! the whole generation instead of stopping at the response headers.

use std::{
    pin::Pin,
    task::{Context, Poll},
};

use axum::{
    body::{Body, BodyDataStream, Bytes},
    extract::State,
    http::{Request, header},
    middleware::Next,
    response::Response,
};
use futures_util::Stream;
use serde_json::json;

use crate::telemetry::{
    Telemetry,
    active_span::{ActiveSpan, SpanLevel},
    trace_context,
};

pub(crate) async fn openai_http_telemetry(
    State(telemetry): State<Telemetry>,
    request: Request<Body>,
    next: Next,
) -> Response {
    if !telemetry.is_enabled() {
        return next.run(request).await;
    }
    #[cfg(feature = "trace")]
    let remote = skippy_inference_api::lifecycle::trace_context_from_headers(request.headers());
    #[cfg(feature = "trace")]
    let mut span = ActiveSpan::start_request(
        Some(&telemetry),
        remote,
        "stage.openai_http_request",
        SpanLevel::Summary,
    )
    .with_metrics();
    #[cfg(not(feature = "trace"))]
    let mut span = ActiveSpan::start(
        Some(&telemetry),
        "stage.openai_http_request",
        SpanLevel::Summary,
    )
    .with_metrics();
    telemetry.record_resources_on(span.frame(), "request_start");
    let method = request.method().to_string();
    let path = request.uri().path().to_string();
    let response = trace_context::in_task(span.frame().clone(), next.run(request)).await;
    telemetry.record_resources_on(span.frame(), "request_response");
    let streamed = is_event_stream(&response);
    let status = response.status();
    // A 4xx is the client's mistake; only a 5xx is this server failing.
    if status.is_server_error() {
        span.fail(status.as_str());
    }
    span.extend_attributes([
        ("llama_stage.http_method".to_string(), json!(method)),
        ("llama_stage.http_path".to_string(), json!(path)),
        (
            "llama_stage.http_status".to_string(),
            json!(status.as_u16()),
        ),
        // Time to response headers; the span itself runs to the body's end.
        (
            "llama_stage.elapsed_ms".to_string(),
            json!(span.elapsed().as_secs_f64() * 1_000.0),
        ),
        ("llama_stage.http_streamed".to_string(), json!(streamed)),
    ]);
    if !streamed {
        span.end();
        return response;
    }
    response.map(|body| {
        Body::from_stream(SpannedBody {
            inner: body.into_data_stream(),
            _span: span,
        })
    })
}

fn is_event_stream(response: &Response) -> bool {
    response
        .headers()
        .get(header::CONTENT_TYPE)
        .and_then(|value| value.to_str().ok())
        .is_some_and(|value| value.starts_with("text/event-stream"))
}

/// A response body that ends the request span when it is dropped: after the
/// last chunk is sent, or when the client disconnects.
struct SpannedBody {
    inner: BodyDataStream,
    _span: ActiveSpan,
}

impl Stream for SpannedBody {
    type Item = Result<Bytes, axum::Error>;

    fn poll_next(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Option<Self::Item>> {
        Pin::new(&mut self.inner).poll_next(cx)
    }
}

#[cfg(all(test, feature = "trace"))]
mod tests {
    use axum::{Router, http::StatusCode, middleware, routing::get};
    use serde_json::json;
    use skippy_metrics::semconv;
    use tower::ServiceExt;

    use super::*;
    use crate::telemetry::{
        TelemetryLevel, capture_stage_config,
        sink::{SpanKind, SpanStatus},
    };

    fn router(telemetry: Telemetry) -> Router {
        let child_telemetry = telemetry.clone();
        let debug_telemetry = telemetry.clone();
        Router::new()
            .route(
                "/stream",
                get(|| async {
                    Response::builder()
                        .header(header::CONTENT_TYPE, "text/event-stream")
                        .body(Body::from_stream(futures_util::stream::iter([Ok::<
                            _,
                            std::io::Error,
                        >(
                            "data: x\n\n",
                        )])))
                        .expect("stream response")
                }),
            )
            .route("/json", get(|| async { "{}" }))
            .route(
                "/child",
                get(move || async move {
                    ActiveSpan::start(Some(&child_telemetry), "stage.child", SpanLevel::Summary)
                        .end();
                    "{}"
                }),
            )
            .route(
                "/debug-child",
                get(move || async move {
                    ActiveSpan::start(
                        Some(&debug_telemetry),
                        "stage.debug_child",
                        SpanLevel::Debug,
                    )
                    .end();
                    "{}"
                }),
            )
            .route("/rejected", get(|| async { StatusCode::BAD_REQUEST }))
            .route(
                "/failed",
                get(|| async { StatusCode::INTERNAL_SERVER_ERROR }),
            )
            .layer(middleware::from_fn_with_state(
                telemetry,
                openai_http_telemetry,
            ))
    }

    fn get_request(path: &str) -> Request<Body> {
        Request::get(path).body(Body::empty()).expect("request")
    }

    #[tokio::test]
    async fn a_streamed_response_keeps_its_span_open_until_the_body_ends() {
        let (telemetry, rx) = Telemetry::captured(capture_stage_config(), TelemetryLevel::Summary);
        let response = router(telemetry)
            .oneshot(get_request("/stream"))
            .await
            .expect("response");
        assert!(
            rx.try_recv().is_err(),
            "headers alone must not end the span"
        );

        let body = axum::body::to_bytes(response.into_body(), usize::MAX)
            .await
            .expect("body");
        assert_eq!(body, "data: x\n\n");
        let span = rx.try_recv().expect("span ends with the body");
        assert_eq!(span.event, "stage.openai_http_request");
        assert_eq!(span.attributes["llama_stage.http_streamed"], json!(true));
    }

    #[tokio::test]
    async fn a_buffered_response_ends_its_span_at_the_response() {
        let (telemetry, rx) = Telemetry::captured(capture_stage_config(), TelemetryLevel::Summary);
        let _response = router(telemetry)
            .oneshot(get_request("/json"))
            .await
            .expect("response");
        let span = rx.try_recv().expect("span ends with the response");
        assert_eq!(span.attributes["llama_stage.http_streamed"], json!(false));
        assert_eq!(span.attributes["llama_stage.http_status"], json!(200));
    }

    #[tokio::test]
    async fn only_a_server_error_fails_its_request_span() {
        let (telemetry, rx) = Telemetry::captured(capture_stage_config(), TelemetryLevel::Summary);
        let app = router(telemetry);
        let _rejected = app
            .clone()
            .oneshot(get_request("/rejected"))
            .await
            .expect("response");
        let _failed = app.oneshot(get_request("/failed")).await.expect("response");

        let rejected = rx.try_recv().expect("rejected span");
        assert!(!rejected.attributes.contains_key(semconv::ERROR_TYPE));
        assert_eq!(rejected.kind, SpanKind::Server);
        assert_eq!(rejected.status, SpanStatus::Unset);
        let failed = rx.try_recv().expect("failed span");
        assert_eq!(failed.attributes[semconv::ERROR_TYPE], json!("500"));
        assert_eq!(failed.kind, SpanKind::Server);
        assert_eq!(failed.status, SpanStatus::Error);
    }

    #[tokio::test]
    async fn valid_traceparent_and_tracestate_parent_the_http_request_span() {
        let (telemetry, rx) = Telemetry::captured(capture_stage_config(), TelemetryLevel::Summary);
        let request = Request::get("/child")
            .header(
                skippy_inference_api::lifecycle::TRACEPARENT_HEADER.clone(),
                "00-4bf92f3577b34da6a3ce929d0e0e4736-00f067aa0ba902b7-01",
            )
            .header(
                skippy_inference_api::lifecycle::TRACESTATE_HEADER.clone(),
                "vendor=value,other=42",
            )
            .body(Body::empty())
            .expect("request");
        let response = router(telemetry).oneshot(request).await.expect("response");
        assert_eq!(response.status(), StatusCode::OK);

        let first = rx.try_recv().expect("child span");
        let second = rx.try_recv().expect("http span");
        let (child_span, http_span) = if first.event == "stage.child" {
            (first, second)
        } else {
            (second, first)
        };
        assert_eq!(http_span.event, "stage.openai_http_request");
        assert_eq!(http_span.kind, SpanKind::Server);
        let (http_ctx, http_parent) = http_span.span.expect("http span context");
        assert_eq!(
            http_ctx.trace_id.to_hex(),
            "4bf92f3577b34da6a3ce929d0e0e4736"
        );
        assert_eq!(
            http_parent.expect("remote parent span id").to_hex(),
            "00f067aa0ba902b7"
        );
        assert_eq!(
            http_ctx.trace_state.as_ref().map(|s| s.as_str()),
            Some("vendor=value,other=42")
        );

        assert_eq!(child_span.event, "stage.child");
        let (child_ctx, child_parent) = child_span.span.expect("child span context");
        assert_eq!(child_ctx.trace_id, http_ctx.trace_id);
        assert_eq!(child_parent, Some(http_ctx.span_id));
    }

    #[tokio::test]
    async fn malformed_traceparent_falls_back_to_process_trace_without_failing_request() {
        let (telemetry, rx) = Telemetry::captured(capture_stage_config(), TelemetryLevel::Summary);
        let request = Request::get("/json")
            .header(
                skippy_inference_api::lifecycle::TRACEPARENT_HEADER.clone(),
                "not-a-traceparent",
            )
            .body(Body::empty())
            .expect("request");
        let response = router(telemetry).oneshot(request).await.expect("response");
        assert_eq!(response.status(), StatusCode::OK);

        let http_span = rx.try_recv().expect("http span");
        assert_eq!(http_span.event, "stage.openai_http_request");
        let (http_ctx, _) = http_span.span.expect("http span context");
        assert_eq!(
            http_ctx.trace_id,
            trace_context::process().root().context().trace_id
        );
    }

    #[tokio::test]
    async fn incoming_sampled_traceparent_never_enables_off_or_escalates_summary_telemetry() {
        let (off_telemetry, off_rx) =
            Telemetry::captured(capture_stage_config(), TelemetryLevel::Off);
        let off_req = Request::get("/json")
            .header(
                skippy_inference_api::lifecycle::TRACEPARENT_HEADER.clone(),
                "00-4bf92f3577b34da6a3ce929d0e0e4736-00f067aa0ba902b7-01",
            )
            .body(Body::empty())
            .expect("request");
        let off_resp = router(off_telemetry)
            .oneshot(off_req)
            .await
            .expect("response");
        assert_eq!(off_resp.status(), StatusCode::OK);
        assert!(off_rx.try_recv().is_err());

        let (summary_telemetry, summary_rx) =
            Telemetry::captured(capture_stage_config(), TelemetryLevel::Summary);
        let summary_req = Request::get("/debug-child")
            .header(
                skippy_inference_api::lifecycle::TRACEPARENT_HEADER.clone(),
                "00-4bf92f3577b34da6a3ce929d0e0e4736-00f067aa0ba902b7-01",
            )
            .body(Body::empty())
            .expect("request");
        let summary_resp = router(summary_telemetry)
            .oneshot(summary_req)
            .await
            .expect("response");
        assert_eq!(summary_resp.status(), StatusCode::OK);
        let req_span = summary_rx.try_recv().expect("request span");
        assert_eq!(req_span.event, "stage.openai_http_request");
        assert!(
            summary_rx.try_recv().is_err(),
            "sampled incoming traceparent must not escalate Summary to Debug"
        );
    }
}
