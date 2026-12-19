//! Admission and final encoded-byte observation at the typed HTTP boundary.

use std::sync::Arc;

use async_trait::async_trait;
use axum::{
    body::{Body, to_bytes},
    extract::State,
    http::{HeaderMap, Request, StatusCode},
    middleware::Next,
    response::{IntoResponse, Response},
};

use crate::{
    InferenceError, InferenceErrorKind, RequestId,
    router::FrontendState,
    wire_bytes::{WireBytesObserver, observe_response_body},
};

/// The host's admission result and optional observer for the final response.
/// Denial still passes through the observer, so its exact emitted error is visible.
#[derive(Default)]
pub struct HttpExchangeAdmission {
    pub observer: Option<Arc<dyn WireBytesObserver>>,
    pub denial: Option<InferenceError>,
    /// Observation metadata, independent of the dispatch exchange ID.
    pub observation_id: Option<String>,
    /// Opaque host-assigned ID for dispatch and request-log correlation.
    /// Published as `X-Exchange-Id` when header-safe; the host can customize
    /// that header in [`HttpExchangePolicy::write_response_headers`].
    pub exchange_id: Option<String>,
    /// Bounded host-validated metadata supplied before response headers commit.
    pub response_headers: Vec<(String, String)>,
}

tokio::task_local! { static HTTP_EXCHANGE_OBSERVATION: String; }
tokio::task_local! { static HTTP_EXCHANGE_ID: String; }

#[derive(Clone)]
pub(crate) struct HostExchangeId(pub(crate) String);

/// The id for a typed dispatch's exchange: the one the host named at HTTP
/// admission ([`HttpExchangeAdmission::exchange_id`]) when there is one, a
/// fresh UUID otherwise.
pub fn dispatch_exchange_id() -> String {
    current_host_exchange_id().unwrap_or_else(|| uuid::Uuid::new_v4().to_string())
}

pub(crate) fn current_host_exchange_id() -> Option<String> {
    HTTP_EXCHANGE_ID.try_with(Clone::clone).ok()
}

/// Exact host-owned observation correlated with this typed backend dispatch.
pub fn current_http_exchange_observation_id() -> Option<String> {
    HTTP_EXCHANGE_OBSERVATION.try_with(Clone::clone).ok()
}

/// Host-owned grant checking and admission over the original HTTP entity.
///
/// Implementations must apply their own bounded deadline and deny/abstain
/// aggregation. An installed plugin is not implicitly granted access here.
#[async_trait]
pub trait HttpExchangePolicy: Send + Sync + 'static {
    /// Avoid body observation overhead when no operator-granted subscriber exists.
    async fn is_enabled(&self) -> bool {
        true
    }
    /// Customize trusted host headers after the default `X-Exchange-Id` is set.
    fn write_response_headers(&self, _exchange_id: &str, _headers: &mut HeaderMap) {}

    async fn received(
        &self,
        method: &str,
        path: &str,
        headers: &HeaderMap,
        body: &[u8],
        request_id: RequestId,
    ) -> HttpExchangeAdmission;
}

/// One Responses WebSocket turn, admitted through the host's policy as the
/// `POST /v1/responses` it stands for. The upgrade itself carries no turn, so
/// each turn is checked on its own; otherwise a socket would bypass the
/// policy that every HTTP turn passes.
#[derive(Default)]
pub(crate) struct WebSocketTurnAdmission {
    pub(crate) observer: Option<Arc<dyn WireBytesObserver>>,
    pub(crate) denial: Option<InferenceError>,
    observation_id: Option<String>,
    exchange_id: Option<String>,
}

impl WebSocketTurnAdmission {
    pub(crate) async fn admit(
        policy: Option<&Arc<dyn HttpExchangePolicy>>,
        headers: &HeaderMap,
        body: &[u8],
        request_id: RequestId,
    ) -> Self {
        let Some(policy) = policy else {
            return Self::default();
        };
        if !policy.is_enabled().await {
            return Self::default();
        }
        let admission = policy
            .received("POST", "/v1/responses", headers, body, request_id)
            .await;
        Self {
            observer: admission.observer,
            denial: admission.denial,
            observation_id: admission.observation_id,
            exchange_id: admission.exchange_id,
        }
    }

    /// Run a turn with the host's exchange and observation ids in scope, as
    /// the HTTP middleware does for a request.
    pub(crate) async fn scope<F: std::future::Future>(&self, call: F) -> F::Output {
        let exchange_id = self.exchange_id.clone();
        let call = async move {
            match exchange_id {
                Some(id) => HTTP_EXCHANGE_ID.scope(id, call).await,
                None => call.await,
            }
        };
        match self.observation_id.clone() {
            Some(id) => HTTP_EXCHANGE_OBSERVATION.scope(id, call).await,
            None => call.await,
        }
    }
}

pub(crate) async fn http_exchange_middleware(
    State(state): State<FrontendState>,
    request: Request<Body>,
    next: Next,
) -> Response {
    let Some(policy) = &state.config.http_exchange_policy else {
        return next.run(request).await;
    };
    if !policy.is_enabled().await {
        return next.run(request).await;
    }
    // `GET /v1/responses` is the WebSocket upgrade, which carries no turn;
    // each of its turns is admitted on its own (`WebSocketTurnAdmission`).
    if request.method() != axum::http::Method::POST
        || !matches!(
            request.uri().path(),
            "/v1/chat/completions" | "/v1/completions" | "/v1/responses" | "/v1/responses/compact"
        )
    {
        return next.run(request).await;
    }
    let request_id = request
        .extensions()
        .get::<RequestId>()
        .copied()
        .unwrap_or_else(|| crate::request_id_from_headers_or_generate(request.headers()));
    let (parts, body) = request.into_parts();
    let limit = state.config.max_request_body_bytes;
    let body = match to_bytes(body, limit).await {
        Ok(body) => body,
        Err(_) => {
            return InferenceError::from_kind(
                StatusCode::PAYLOAD_TOO_LARGE,
                InferenceErrorKind::PayloadTooLarge,
                "request body exceeds lifecycle observation limit",
            )
            .into_response();
        }
    };
    let admission = policy
        .received(
            parts.method.as_str(),
            parts.uri.path(),
            &parts.headers,
            &body,
            request_id,
        )
        .await;
    let host_exchange_id = admission.exchange_id;
    let response = match admission.denial {
        Some(error) => error.into_response(),
        None => {
            let call = next.run(Request::from_parts(parts, Body::from(body)));
            let scoped_exchange_id = host_exchange_id.clone();
            let call = async move {
                match scoped_exchange_id {
                    Some(id) => HTTP_EXCHANGE_ID.scope(id, call).await,
                    None => call.await,
                }
            };
            match admission.observation_id {
                Some(id) => HTTP_EXCHANGE_OBSERVATION.scope(id, call).await,
                None => call.await,
            }
        }
    };
    finalize_exchange_response(
        response,
        policy.as_ref(),
        host_exchange_id,
        admission.response_headers,
        admission.observer,
    )
}

fn finalize_exchange_response(
    mut response: Response,
    policy: &dyn HttpExchangePolicy,
    host_exchange_id: Option<String>,
    admission_headers: Vec<(String, String)>,
    observer: Option<Arc<dyn WireBytesObserver>>,
) -> Response {
    let mut headers = std::collections::BTreeMap::new();
    for (name, value) in admission_headers {
        headers.insert(name.to_ascii_lowercase(), value);
    }
    if let Some(observer) = &observer {
        for (name, value) in observer.response_headers() {
            headers.insert(name.to_ascii_lowercase(), value);
        }
    }
    for (name, value) in headers
        .into_iter()
        .filter(|(name, _)| name.starts_with("x-plugin-"))
        .take(16)
    {
        if let (Ok(name), Ok(value)) = (
            axum::http::HeaderName::try_from(name),
            axum::http::HeaderValue::try_from(value),
        ) {
            response.headers_mut().append(name, value);
        }
    }
    if let Some(id) = host_exchange_id {
        if let Ok(value) = axum::http::HeaderValue::from_str(&id) {
            response.headers_mut().insert("x-exchange-id", value);
        }
        policy.write_response_headers(&id, response.headers_mut());
        response.extensions_mut().insert(HostExchangeId(id));
    }
    match observer {
        Some(observer) => {
            observer.response_status(response.status().as_u16());
            let (parts, body) = response.into_parts();
            Response::from_parts(parts, observe_response_body(body, observer))
        }
        None => response,
    }
}

#[cfg(test)]
#[path = "http_exchange_tests.rs"]
mod tests;
