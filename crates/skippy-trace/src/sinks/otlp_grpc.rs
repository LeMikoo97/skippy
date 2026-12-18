//! OTLP/gRPC trace sink with bounded retry buffer and non-starving flush.

use std::{
    collections::VecDeque,
    sync::{Arc, atomic::Ordering},
    thread,
    time::{Duration, Instant},
};

use opentelemetry_proto::tonic::collector::trace::v1::trace_service_client::TraceServiceClient;
use tokio::{
    sync::mpsc,
    time::{sleep, timeout},
};

use crate::{
    context::{Frame, SpanEvent},
    sink::{OpenSpan, SpanRecord, SpanStart, TraceSink},
    sinks::{
        otlp_encoding::{ResourceResolver, default_resource_resolver, encode_export_request},
        without_starving_runtime,
    },
    tracer::{ResourceConfig, TelemetryCounters},
};

const EXPORT_TIMEOUT: Duration = Duration::from_secs(10);
const EXPORT_BATCH_MAX: usize = 128;
const RETRY_BUFFER_CAPACITY: usize = 8192;
const RETRY_BACKOFF: Duration = Duration::from_millis(100);

pub struct OtlpGrpcSink {
    tx: mpsc::Sender<SpanRecord>,
    stats: Arc<TelemetryCounters>,
}

impl OtlpGrpcSink {
    pub fn start(
        endpoint: String,
        capacity: usize,
        stats: Arc<TelemetryCounters>,
        resource: ResourceConfig,
    ) -> Self {
        let resolver =
            Arc::new(move |record: &SpanRecord| default_resource_resolver(&resource, record));
        Self::start_with_resolver(endpoint, capacity, stats, resolver)
    }

    pub fn start_with_resolver(
        endpoint: String,
        capacity: usize,
        stats: Arc<TelemetryCounters>,
        resolver: Arc<ResourceResolver>,
    ) -> Self {
        let bounded = if capacity == 0 { 1024 } else { capacity };
        let (tx, rx) = mpsc::channel(bounded);
        tokio::spawn(telemetry_export_loop(endpoint, rx, stats.clone(), resolver));
        Self { tx, stats }
    }
}

impl TraceSink for OtlpGrpcSink {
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

async fn telemetry_export_loop(
    endpoint: String,
    mut rx: mpsc::Receiver<SpanRecord>,
    stats: Arc<TelemetryCounters>,
    resolver: Arc<ResourceResolver>,
) {
    let mut client = None;
    let mut retry_buffer = VecDeque::new();

    loop {
        let Some(first_event) = next_export_event(&mut rx, &mut retry_buffer).await else {
            break;
        };
        let mut batch = Vec::with_capacity(EXPORT_BATCH_MAX);
        batch.push(first_event);
        fill_export_batch(&mut rx, &mut retry_buffer, &mut batch);

        let event_count = batch.len() as u64;
        if export_batch(&endpoint, &mut client, resolver.as_ref(), &stats, &batch).await {
            stats.sent.fetch_add(event_count, Ordering::Relaxed);
        } else {
            stats
                .export_errors
                .fetch_add(event_count, Ordering::Relaxed);
            let dropped = requeue_failed_batch(&mut retry_buffer, batch);
            if dropped > 0 {
                stats.dropped.fetch_add(dropped as u64, Ordering::Relaxed);
            }
            sleep(RETRY_BACKOFF).await;
        }
    }
}

async fn next_export_event(
    rx: &mut mpsc::Receiver<SpanRecord>,
    retry_buffer: &mut VecDeque<SpanRecord>,
) -> Option<SpanRecord> {
    match retry_buffer.pop_front() {
        Some(event) => Some(event),
        None => rx.recv().await,
    }
}

fn fill_export_batch(
    rx: &mut mpsc::Receiver<SpanRecord>,
    retry_buffer: &mut VecDeque<SpanRecord>,
    batch: &mut Vec<SpanRecord>,
) {
    while batch.len() < EXPORT_BATCH_MAX {
        if let Some(event) = retry_buffer.pop_front() {
            batch.push(event);
            continue;
        }
        match rx.try_recv() {
            Ok(event) => batch.push(event),
            Err(_) => break,
        }
    }
}

async fn export_batch(
    endpoint: &str,
    client: &mut Option<TraceServiceClient<tonic::transport::Channel>>,
    resolver: &ResourceResolver,
    stats: &TelemetryCounters,
    events: &[SpanRecord],
) -> bool {
    if client.is_none() {
        match timeout(
            EXPORT_TIMEOUT,
            TraceServiceClient::connect(endpoint.to_string()),
        )
        .await
        {
            Ok(Ok(connected)) => *client = Some(connected),
            Ok(Err(_)) | Err(_) => return false,
        }
    }

    let request = encode_export_request(events, stats, resolver);
    let export = client
        .as_mut()
        .expect("client is connected above")
        .export(request);
    match timeout(EXPORT_TIMEOUT, export).await {
        Ok(Ok(_)) => true,
        Ok(Err(_)) | Err(_) => {
            *client = None;
            false
        }
    }
}

fn requeue_failed_batch(retry_buffer: &mut VecDeque<SpanRecord>, batch: Vec<SpanRecord>) -> usize {
    let overflow = retry_buffer
        .len()
        .saturating_add(batch.len())
        .saturating_sub(RETRY_BUFFER_CAPACITY);
    for _ in 0..overflow {
        retry_buffer.pop_back();
    }
    for event in batch.into_iter().rev() {
        retry_buffer.push_front(event);
    }
    overflow
}
