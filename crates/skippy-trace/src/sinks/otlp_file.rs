//! OTLP/JSON lines file sink for offline trace analysis.

use std::{
    fs::OpenOptions,
    io::{self, BufWriter, Write},
    path::Path,
    sync::{Arc, atomic::Ordering, mpsc as std_mpsc},
    thread::{self, JoinHandle},
    time::Duration,
};

use opentelemetry_proto::tonic::collector::trace::v1::ExportTraceServiceRequest;

use crate::{
    context::{Frame, SpanEvent},
    sink::{OpenSpan, SpanRecord, SpanStart, TraceSink},
    sinks::otlp_encoding::{ResourceResolver, default_resource_resolver, encode_export_request},
    tracer::{ResourceConfig, TelemetryCounters},
};

const EXPORT_BATCH_MAX: usize = 128;
const QUEUE_CAPACITY: usize = 8192;

enum FileItem {
    Request(Box<ExportTraceServiceRequest>),
    Flush(std_mpsc::SyncSender<()>),
}

pub struct OtlpFileSink {
    tx: Option<std_mpsc::SyncSender<FileItem>>,
    worker: Option<JoinHandle<()>>,
}

impl OtlpFileSink {
    pub fn open(path: &Path) -> io::Result<Self> {
        let file = OpenOptions::new().create(true).append(true).open(path)?;
        let (tx, rx) = std_mpsc::sync_channel(QUEUE_CAPACITY);
        let worker = thread::Builder::new()
            .name("skippy-telemetry-otlp-file".to_string())
            .spawn(move || write_loop(&rx, BufWriter::new(file)))?;
        Ok(Self {
            tx: Some(tx),
            worker: Some(worker),
        })
    }

    pub fn try_send(&self, request: ExportTraceServiceRequest) -> bool {
        self.tx
            .as_ref()
            .is_some_and(|tx| tx.try_send(FileItem::Request(Box::new(request))).is_ok())
    }

    pub fn flush(&self, timeout: Duration) {
        let Some(tx) = self.tx.as_ref() else {
            return;
        };
        let (ack, written) = std_mpsc::sync_channel(1);
        if tx.send(FileItem::Flush(ack)).is_ok() {
            let _ = written.recv_timeout(timeout);
        }
    }
}

impl Drop for OtlpFileSink {
    fn drop(&mut self) {
        self.tx.take();
        if let Some(worker) = self.worker.take() {
            let _ = worker.join();
        }
    }
}

pub struct OtlpFileTraceSink {
    file: Arc<OtlpFileSink>,
    stats: Arc<TelemetryCounters>,
    resolver: Arc<ResourceResolver>,
}

impl OtlpFileTraceSink {
    pub fn new(
        file: Arc<OtlpFileSink>,
        stats: Arc<TelemetryCounters>,
        resource: ResourceConfig,
    ) -> Self {
        let resolver =
            Arc::new(move |record: &SpanRecord| default_resource_resolver(&resource, record));
        Self {
            file,
            stats,
            resolver,
        }
    }

    pub fn with_resolver(
        file: Arc<OtlpFileSink>,
        stats: Arc<TelemetryCounters>,
        resolver: Arc<ResourceResolver>,
    ) -> Self {
        Self {
            file,
            stats,
            resolver,
        }
    }
}

impl TraceSink for OtlpFileTraceSink {
    fn create_span_with(&self, _: &SpanStart) -> OpenSpan {
        OpenSpan::NONE
    }

    fn end_span(&self, _: OpenSpan, span: &SpanRecord) {
        self.record_span(span);
    }

    fn discard_span(&self, _: OpenSpan) {}

    fn record_span(&self, span: &SpanRecord) {
        let request = encode_export_request(
            std::slice::from_ref(span),
            &self.stats,
            self.resolver.as_ref(),
        );
        if !self.file.try_send(request) {
            self.stats.dropped.fetch_add(1, Ordering::Relaxed);
        }
    }

    fn record_event(&self, _: &SpanEvent, _: &Frame) {}

    fn folds_events_into_spans(&self) -> bool {
        true
    }

    fn flush(&self, timeout: Duration) {
        self.file.flush(timeout);
    }
}

fn write_loop(rx: &std_mpsc::Receiver<FileItem>, mut out: impl Write) {
    while let Ok(first) = rx.recv() {
        let mut requests = Vec::new();
        let mut acks = Vec::new();
        for item in std::iter::once(first).chain(rx.try_iter().take(EXPORT_BATCH_MAX - 1)) {
            match item {
                FileItem::Request(request) => requests.push(*request),
                FileItem::Flush(ack) => acks.push(ack),
            }
        }
        if !requests.is_empty() {
            let merged = ExportTraceServiceRequest {
                resource_spans: requests
                    .into_iter()
                    .flat_map(|req| req.resource_spans)
                    .collect(),
            };
            if write_request(&mut out, &merged).is_err() {
                return;
            }
        }
        for ack in acks {
            let _ = ack.send(());
        }
    }
}

fn write_request(out: &mut impl Write, request: &ExportTraceServiceRequest) -> io::Result<()> {
    serde_json::to_writer(&mut *out, request)?;
    out.write_all(b"\n")?;
    out.flush()
}
