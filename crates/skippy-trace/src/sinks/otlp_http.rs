//! Batched OTLP/HTTP (`application/x-protobuf`) trace sink.

use std::{
    collections::VecDeque,
    fmt,
    sync::{Arc, atomic::Ordering},
    thread,
    time::{Duration, Instant},
};

use opentelemetry_proto::tonic::collector::trace::v1::ExportTraceServiceRequest;
use prost::Message;
use reqwest::{
    Url,
    header::{HeaderMap, HeaderName, HeaderValue},
};
use tokio::sync::mpsc;

use crate::{
    context::{Frame, SpanEvent},
    sink::{OpenSpan, SpanRecord, SpanStart, TraceSink},
    sinks::{
        otlp_encoding::{ResourceResolver, default_resource_resolver, encode_export_request},
        without_starving_runtime,
    },
    tracer::{ResourceConfig, TelemetryCounters},
};

const DEFAULT_TIMEOUT: Duration = Duration::from_secs(5);
const EXPORT_BATCH_MAX: usize = 128;
const RETRY_BUFFER_CAPACITY: usize = 4096;

#[derive(Clone, Debug, Eq, PartialEq)]
pub enum OtlpHttpError {
    InvalidEndpoint(String),
    InvalidHeader(String),
    PlaintextCredential { header: String },
    ClientBuild(String),
}

impl fmt::Display for OtlpHttpError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidEndpoint(msg) => write!(f, "invalid OTLP HTTP endpoint: {msg}"),
            Self::InvalidHeader(msg) => write!(f, "invalid OTLP HTTP header: {msg}"),
            Self::PlaintextCredential { header } => {
                write!(
                    f,
                    "OTLP header {header} requires https, collector scheme is http"
                )
            }
            Self::ClientBuild(msg) => write!(f, "failed to construct OTLP HTTP client: {msg}"),
        }
    }
}

impl std::error::Error for OtlpHttpError {}

#[derive(Clone, Debug)]
pub struct OtlpHttpConfig {
    pub endpoint: String,
    pub queue_capacity: usize,
    /// (name, value, sensitive). Mark custom credentials sensitive. HTTP rejects
    /// sensitive headers and any name with a case-insensitive '-' or '_' delimited
    /// component of authorization, auth, authentication, cookie, key, apikey,
    /// token, secret, password, credential, credentials, or signature.
    pub headers: Vec<(String, String, bool)>,
    pub timeout: Duration,
}

impl OtlpHttpConfig {
    pub fn new(endpoint: impl Into<String>) -> Self {
        Self {
            endpoint: endpoint.into(),
            queue_capacity: 1024,
            headers: Vec::new(),
            timeout: DEFAULT_TIMEOUT,
        }
    }
}

pub struct OtlpHttpSink {
    tx: mpsc::Sender<SpanRecord>,
    stats: Arc<TelemetryCounters>,
}

impl OtlpHttpSink {
    pub fn start(
        config: OtlpHttpConfig,
        stats: Arc<TelemetryCounters>,
        resource: ResourceConfig,
    ) -> Result<Self, OtlpHttpError> {
        let resolver =
            Arc::new(move |record: &SpanRecord| default_resource_resolver(&resource, record));
        Self::start_with_resolver(config, stats, resolver)
    }

    pub fn start_with_resolver(
        config: OtlpHttpConfig,
        stats: Arc<TelemetryCounters>,
        resolver: Arc<ResourceResolver>,
    ) -> Result<Self, OtlpHttpError> {
        Self::start_raw_transform(config, stats, resolver, SpanRecord::clone)
    }

    pub(crate) fn start_raw_transform<F>(
        config: OtlpHttpConfig,
        stats: Arc<TelemetryCounters>,
        resolver: Arc<ResourceResolver>,
        transform: F,
    ) -> Result<Self, OtlpHttpError>
    where
        F: Fn(&SpanRecord) -> SpanRecord + Send + Sync + 'static,
    {
        let url = validate_http_url(&config.endpoint)?;
        let header_map = build_headers(&url, &config.headers)?;
        let client = reqwest::Client::builder()
            .timeout(config.timeout)
            .redirect(reqwest::redirect::Policy::none())
            .default_headers(header_map)
            .build()
            .map_err(|err| OtlpHttpError::ClientBuild(err.to_string()))?;

        let bounded = if config.queue_capacity == 0 {
            1024
        } else {
            config.queue_capacity
        };
        let (tx, rx) = mpsc::channel(bounded);
        tokio::spawn(export_loop_transformed(
            client,
            url,
            rx,
            stats.clone(),
            resolver,
            Arc::new(transform),
        ));
        Ok(Self { tx, stats })
    }
}

impl TraceSink for OtlpHttpSink {
    fn create_span_with(&self, _: &SpanStart) -> OpenSpan {
        OpenSpan::NONE
    }

    fn end_span(&self, _: OpenSpan, span: &SpanRecord) {
        self.record_span(span);
    }

    fn discard_span(&self, _: OpenSpan) {}

    fn record_span(&self, span: &SpanRecord) {
        match self.tx.try_send(span.clone()) {
            Ok(()) => {
                self.stats.queued.fetch_add(1, Ordering::Relaxed);
            }
            Err(_) => {
                self.stats.dropped.fetch_add(1, Ordering::Relaxed);
            }
        }
    }

    fn record_event(&self, _: &SpanEvent, _: &Frame) {}

    fn folds_events_into_spans(&self) -> bool {
        true
    }

    fn flush(&self, deadline_duration: Duration) {
        let deadline = Instant::now() + deadline_duration;
        without_starving_runtime(|| {
            while self.stats.sent.load(Ordering::Relaxed)
                < self.stats.queued.load(Ordering::Relaxed)
                && Instant::now() < deadline
            {
                thread::sleep(Duration::from_millis(20));
            }
        });
    }
}

pub(crate) fn validate_http_url(raw: &str) -> Result<Url, OtlpHttpError> {
    let url = Url::parse(raw).map_err(|err| OtlpHttpError::InvalidEndpoint(err.to_string()))?;
    if !matches!(url.scheme(), "http" | "https")
        || url.host_str().is_none()
        || !url.username().is_empty()
        || url.password().is_some()
        || url.query().is_some()
        || url.fragment().is_some()
    {
        return Err(OtlpHttpError::InvalidEndpoint(
            "must be an HTTP(S) URL without credentials, query, or fragment".to_string(),
        ));
    }
    Ok(url)
}

fn credential_header(name: &HeaderName) -> bool {
    // HeaderName normalizes ASCII case before component matching.
    name.as_str().split(['-', '_']).any(|part| {
        matches!(
            part,
            "authorization"
                | "auth"
                | "authentication"
                | "cookie"
                | "key"
                | "apikey"
                | "token"
                | "secret"
                | "password"
                | "credential"
                | "credentials"
                | "signature"
        )
    })
}

fn build_headers(
    url: &Url,
    entries: &[(String, String, bool)],
) -> Result<HeaderMap, OtlpHttpError> {
    let mut map = HeaderMap::new();
    for (name, value, sensitive) in entries {
        let header_name = HeaderName::from_bytes(name.as_bytes())
            .map_err(|err| OtlpHttpError::InvalidHeader(err.to_string()))?;
        let sensitive = *sensitive || credential_header(&header_name);
        if url.scheme() == "http" && sensitive {
            return Err(OtlpHttpError::PlaintextCredential {
                header: name.clone(),
            });
        }
        let mut header_value = HeaderValue::from_str(value)
            .map_err(|err| OtlpHttpError::InvalidHeader(err.to_string()))?;
        header_value.set_sensitive(sensitive);
        map.insert(header_name, header_value);
    }
    Ok(map)
}

async fn export_loop_transformed(
    client: reqwest::Client,
    url: Url,
    mut rx: mpsc::Receiver<SpanRecord>,
    stats: Arc<TelemetryCounters>,
    resolver: Arc<ResourceResolver>,
    transform: Arc<dyn Fn(&SpanRecord) -> SpanRecord + Send + Sync>,
) {
    let mut retry_buffer = VecDeque::new();

    while let Some(first) = match retry_buffer.pop_front() {
        Some(item) => Some(item),
        None => rx.recv().await,
    } {
        let mut batch = Vec::with_capacity(EXPORT_BATCH_MAX);
        batch.push(transform(&first));
        while batch.len() < EXPORT_BATCH_MAX {
            if let Some(item) = retry_buffer.pop_front() {
                batch.push(transform(&item));
                continue;
            }
            match rx.try_recv() {
                Ok(item) => batch.push(transform(&item)),
                Err(_) => break,
            }
        }

        let count = batch.len() as u64;
        let payload: ExportTraceServiceRequest =
            encode_export_request(&batch, &stats, resolver.as_ref());
        let response = client
            .post(url.clone())
            .header("content-type", "application/x-protobuf")
            .body(payload.encode_to_vec())
            .send()
            .await;

        match response {
            Ok(resp) if resp.status().is_success() => {
                stats.sent.fetch_add(count, Ordering::Relaxed);
            }
            _ => {
                stats.export_errors.fetch_add(count, Ordering::Relaxed);
                let overflow = retry_buffer
                    .len()
                    .saturating_add(batch.len())
                    .saturating_sub(RETRY_BUFFER_CAPACITY);
                for _ in 0..overflow {
                    retry_buffer.pop_back();
                }
                for item in batch.into_iter().rev() {
                    retry_buffer.push_front(item);
                }
                if overflow > 0 {
                    stats.dropped.fetch_add(overflow as u64, Ordering::Relaxed);
                }
                tokio::time::sleep(Duration::from_millis(100)).await;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn plaintext_collectors_reject_credentials_before_starting_an_exporter() {
        for (name, sensitive) in [
            ("Authorization", false),
            ("Proxy-Authorization", false),
            ("api-key", false),
            ("X-API-KEY", false),
            ("x_api_key", false),
            ("X-Auth-Token", false),
            ("Cookie", false),
            ("X-Custom", true),
        ] {
            let mut config = OtlpHttpConfig::new("http://127.0.0.1:4318/v1/traces");
            config
                .headers
                .push((name.into(), "private-value".into(), sensitive));
            let error = OtlpHttpSink::start(config, Arc::default(), ResourceConfig::default())
                .err()
                .expect("plaintext credentials must fail configuration");
            assert_eq!(
                error,
                OtlpHttpError::PlaintextCredential {
                    header: name.into()
                }
            );
            let message = error.to_string();
            assert!(message.contains(name) && message.contains("scheme is http"));
            assert!(!message.contains("private-value"));
        }
    }

    #[tokio::test]
    async fn plaintext_collectors_accept_noncredential_metadata() {
        let mut config = OtlpHttpConfig::new("http://127.0.0.1:4318/v1/traces");
        OtlpHttpSink::start(config.clone(), Arc::default(), ResourceConfig::default()).unwrap();
        config
            .headers
            .push(("X-Tenant-Id".into(), "team".into(), false));
        OtlpHttpSink::start(config, Arc::default(), ResourceConfig::default()).unwrap();
    }

    #[tokio::test]
    async fn https_collectors_accept_credentials() {
        let mut config = OtlpHttpConfig::new("https://collector.example.com/v1/traces");
        config
            .headers
            .push(("Authorization".into(), "Bearer example".into(), false));
        config
            .headers
            .push(("X-API-Key".into(), "example".into(), true));
        OtlpHttpSink::start(config, Arc::default(), ResourceConfig::default()).unwrap();
    }

    #[test]
    fn http_url_validation_rejects_credentials_query_and_bad_schemes() {
        assert!(validate_http_url("http://127.0.0.1:4318/v1/traces").is_ok());
        assert!(validate_http_url("https://collector.example.com/v1/traces").is_ok());
        for bad in [
            "ftp://example.com/v1/traces",
            "https://user:pass@example.com/v1/traces",
            "https://example.com/v1/traces?token=secret",
            "https://example.com/v1/traces#frag",
        ] {
            assert!(validate_http_url(bad).is_err(), "accepted {bad}");
        }
    }
}
