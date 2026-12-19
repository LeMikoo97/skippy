//! Mooncake-format JSONL trace file sink for privacy-preserving workload replay.
//!
//! `SKIPPY_TELEMETRY_MOONCAKE_FILE=<path>` appends one Mooncake request JSON
//! object per line (`timestamp`, `input_length`, `output_length`, `hash_ids`,
//! and optional `session_id` when `SKIPPY_TELEMETRY_MOONCAKE_INCLUDE_SESSION_ID=1`).
//! Block size defaults to 512 tokens (Mooncake FAST'25 / AIPerf default) and
//! can be overridden with `SKIPPY_TELEMETRY_MOONCAKE_BLOCK_SIZE=<tokens>`.
//!
//! Unlike the OTLP debug sinks, this sink runs at `Summary` level (one record
//! per completed generation, no per-token spans or resource polling).

use std::{
    ffi::OsString,
    fs::OpenOptions,
    io::{self, BufWriter, Write},
    path::{Path, PathBuf},
    sync::{
        Arc, OnceLock,
        atomic::{AtomicU64, Ordering},
        mpsc as std_mpsc,
    },
    thread::{self, JoinHandle},
    time::Duration,
};

use opentelemetry_proto::tonic::metrics::v1::Metric;
use serde::Serialize;

use super::{
    TelemetryCounters,
    mooncake_hash::{BlockSize, HashIdTable, PrefixBlockHasher},
    sink::{MooncakeRequestRecord, OpenSpan, SpanRecord, SpanStart, TraceSink},
    trace_context::{Frame, SpanEvent},
};

const PATH_ENV: &str = "SKIPPY_TELEMETRY_MOONCAKE_FILE";
const BLOCK_SIZE_ENV: &str = "SKIPPY_TELEMETRY_MOONCAKE_BLOCK_SIZE";
const INCLUDE_SESSION_ID_ENV: &str = "SKIPPY_TELEMETRY_MOONCAKE_INCLUDE_SESSION_ID";
const QUEUE_CAPACITY: usize = 8192;

static SINK: OnceLock<Option<MooncakeFileSink>> = OnceLock::new();

/// The process-wide Mooncake sink named by `SKIPPY_TELEMETRY_MOONCAKE_FILE`,
/// opened once.
pub(super) fn configured() -> Option<&'static MooncakeFileSink> {
    SINK.get_or_init(|| {
        let path = path_from_value(std::env::var_os(PATH_ENV))?;
        let block_size = match BlockSize::parse_env(std::env::var_os(BLOCK_SIZE_ENV).as_deref()) {
            Ok(size) => size,
            Err(error) => {
                tracing::warn!(
                    "{BLOCK_SIZE_ENV} is invalid ({error}); falling back to default {}",
                    BlockSize::DEFAULT.get()
                );
                BlockSize::DEFAULT
            }
        };
        let include_session_id = bool_from_env(std::env::var_os(INCLUDE_SESSION_ID_ENV).as_deref());
        MooncakeFileSink::open(
            &path,
            PrefixBlockHasher::random(block_size),
            include_session_id,
        )
        .inspect_err(|error| {
            tracing::warn!(
                "telemetry Mooncake file {} is unavailable: {error}",
                path.display()
            );
        })
        .ok()
    })
    .as_ref()
}

fn path_from_value(value: Option<OsString>) -> Option<PathBuf> {
    value.filter(|value| !value.is_empty()).map(PathBuf::from)
}

fn bool_from_env(value: Option<&std::ffi::OsStr>) -> bool {
    value
        .and_then(|v| v.to_str())
        .is_some_and(|v| matches!(v.trim().to_ascii_lowercase().as_str(), "1" | "true" | "yes"))
}

enum FileItem {
    Request(Box<MooncakeRequestRecord>),
    /// Acknowledged once every request queued before it is flushed to disk.
    Flush(std_mpsc::SyncSender<()>),
}

#[derive(Serialize)]
struct MooncakeLine<'a> {
    timestamp: u64,
    input_length: u32,
    output_length: u32,
    hash_ids: Vec<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    session_id: Option<&'a str>,
}

pub(super) struct MooncakeFileSink {
    hasher: PrefixBlockHasher,
    first_arrival_unix_nanos: Arc<AtomicU64>,
    tx: Option<std_mpsc::SyncSender<FileItem>>,
    worker: Option<JoinHandle<()>>,
}

impl MooncakeFileSink {
    fn open(path: &Path, hasher: PrefixBlockHasher, include_session_id: bool) -> io::Result<Self> {
        let file = OpenOptions::new().create(true).append(true).open(path)?;
        let (tx, rx) = std_mpsc::sync_channel(QUEUE_CAPACITY);
        let first_arrival_unix_nanos = Arc::new(AtomicU64::new(0));
        let worker_t0 = Arc::clone(&first_arrival_unix_nanos);
        let worker = thread::Builder::new()
            .name("skippy-telemetry-mooncake-file".to_string())
            .spawn(move || write_loop(&rx, BufWriter::new(file), &worker_t0, include_session_id))?;
        Ok(Self {
            hasher,
            first_arrival_unix_nanos,
            tx: Some(tx),
            worker: Some(worker),
        })
    }

    pub(super) fn hasher(&self) -> &PrefixBlockHasher {
        &self.hasher
    }

    /// Latch `t0` to the first arriving request so later-arriving requests that
    /// finish earlier still keep their true positive millisecond offset.
    pub(super) fn observe_arrival(&self, arrival_unix_nanos: u64) {
        if arrival_unix_nanos == 0 {
            return;
        }
        let _ = self.first_arrival_unix_nanos.compare_exchange(
            0,
            arrival_unix_nanos,
            Ordering::AcqRel,
            Ordering::Acquire,
        );
    }

    pub(super) fn try_send(&self, record: MooncakeRequestRecord) -> bool {
        self.observe_arrival(record.arrival_unix_nanos);
        self.tx
            .as_ref()
            .is_some_and(|tx| tx.try_send(FileItem::Request(Box::new(record))).is_ok())
    }

    pub(super) fn flush(&self, timeout: Duration) {
        let Some(tx) = self.tx.as_ref() else {
            return;
        };
        let (ack, written) = std_mpsc::sync_channel(1);
        if tx.send(FileItem::Flush(ack)).is_ok() {
            let _ = written.recv_timeout(timeout);
        }
    }
}

impl Drop for MooncakeFileSink {
    fn drop(&mut self) {
        self.tx.take();
        if let Some(worker) = self.worker.take() {
            let _ = worker.join();
        }
    }
}

/// One `Telemetry`'s view onto the process-wide Mooncake file sink.
pub(super) struct MooncakeFileTraceSink {
    file: &'static MooncakeFileSink,
    stats: Arc<TelemetryCounters>,
}

impl MooncakeFileTraceSink {
    pub(super) fn configured(stats: Arc<TelemetryCounters>) -> Option<Self> {
        configured().map(|file| Self { file, stats })
    }
}

impl TraceSink for MooncakeFileTraceSink {
    fn create_span_with(&self, _: &SpanStart) -> OpenSpan {
        OpenSpan::NONE
    }

    fn end_span(&self, _: OpenSpan, _: &SpanRecord) {}

    fn discard_span(&self, _: OpenSpan) {}

    fn record_span(&self, _: &SpanRecord) {}

    fn record_event(&self, _: &SpanEvent, _: &Frame) {}

    fn record_metrics(&self, _: &[Metric]) {}

    fn folds_events_into_spans(&self) -> bool {
        false
    }

    fn flush(&self, timeout: Duration) {
        self.file.flush(timeout);
    }
}

impl MooncakeFileTraceSink {
    pub(super) fn mooncake_hasher(&self) -> Option<&PrefixBlockHasher> {
        Some(self.file.hasher())
    }

    pub(super) fn observe_mooncake_arrival(&self, arrival_unix_nanos: u64) {
        self.file.observe_arrival(arrival_unix_nanos);
    }

    pub(super) fn record_mooncake_request(&self, record: &MooncakeRequestRecord) {
        if record.input_length == 0 {
            return;
        }
        if !self.file.try_send(record.clone()) {
            self.stats.dropped.fetch_add(1, Ordering::Relaxed);
        }
    }
}

fn write_loop(
    rx: &std_mpsc::Receiver<FileItem>,
    mut out: impl Write,
    first_arrival_unix_nanos: &AtomicU64,
    include_session_id: bool,
) {
    let mut table = HashIdTable::default();
    let mut first_model: Option<String> = None;
    let mut warned_mixed_models = false;

    while let Ok(item) = rx.recv() {
        match item {
            FileItem::Request(record) => {
                warn_if_mixed_models(&record.model_id, &mut first_model, &mut warned_mixed_models);
                let t0 = first_arrival_unix_nanos.load(Ordering::Acquire);
                let delta_ns = record.arrival_unix_nanos.saturating_sub(t0);
                let timestamp = delta_ns.saturating_add(500_000) / 1_000_000;
                let line = MooncakeLine {
                    timestamp,
                    input_length: record.input_length,
                    output_length: record.output_length,
                    hash_ids: table.map(&record.hash_digests),
                    session_id: include_session_id
                        .then_some(record.session_id.as_deref())
                        .flatten(),
                };
                if let Err(error) = write_line(&mut out, &line) {
                    tracing::warn!("telemetry Mooncake file write failed: {error}");
                    break;
                }
            }
            FileItem::Flush(ack) => {
                let _ = out.flush();
                let _ = ack.send(());
            }
        }
    }
    let _ = out.flush();
}

fn warn_if_mixed_models(
    model_id: &str,
    first_model: &mut Option<String>,
    warned_mixed_models: &mut bool,
) {
    if !model_id.is_empty() {
        match first_model.as_ref() {
            None => *first_model = Some(model_id.to_owned()),
            Some(first) if first != model_id && !*warned_mixed_models => {
                *warned_mixed_models = true;
                tracing::warn!(
                    first_model = %first,
                    second_model = %model_id,
                    "Mooncake trace file received requests for multiple models; \
                     Mooncake JSONL is single-model"
                );
            }
            Some(_) => {}
        }
    }
}

fn write_line(out: &mut impl Write, line: &MooncakeLine<'_>) -> io::Result<()> {
    serde_json::to_writer(&mut *out, line).map_err(io::Error::other)?;
    out.write_all(b"\n")?;
    out.flush()
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::Value;

    #[test]
    fn out_of_order_completions_preserve_arrival_offsets_and_prefix_hash_ids() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("trace.mooncake.jsonl");
        let hasher = PrefixBlockHasher::new([9u8; 32], BlockSize::new(4).unwrap());
        let sink = MooncakeFileSink::open(&path, hasher.clone(), false).unwrap();

        let t0 = 1_796_265_986_000_000_000_u64;
        let ms = 1_000_000_u64;
        // Request A arrives first, Request B arrives 75 ms later, but B completes first.
        sink.observe_arrival(t0);
        sink.observe_arrival(t0 + 75 * ms);

        let prompt_a = [1, 2, 3, 4, 10, 11];
        let prompt_b = [1, 2, 3, 4, 20, 21, 22];

        assert!(sink.try_send(MooncakeRequestRecord {
            arrival_unix_nanos: t0 + 75 * ms,
            input_length: prompt_b.len() as u32,
            output_length: 12,
            hash_digests: hasher.hash_tokens(&prompt_b),
            session_id: Some("sess-1".to_string()),
            model_id: "m".to_string(),
        }));
        assert!(sink.try_send(MooncakeRequestRecord {
            arrival_unix_nanos: t0,
            input_length: prompt_a.len() as u32,
            output_length: 20,
            hash_digests: hasher.hash_tokens(&prompt_a),
            session_id: Some("sess-1".to_string()),
            model_id: "m".to_string(),
        }));
        sink.flush(Duration::from_secs(2));

        let lines: Vec<Value> = std::fs::read_to_string(&path)
            .unwrap()
            .lines()
            .map(|line| serde_json::from_str(line).unwrap())
            .collect();
        assert_eq!(lines.len(), 2);
        // B finished first with exact +75 ms offset; A keeps 0 ms.
        assert_eq!(lines[0]["timestamp"], 75);
        assert_eq!(lines[0]["input_length"], 7);
        assert_eq!(lines[0]["output_length"], 12);
        assert_eq!(lines[0]["hash_ids"], serde_json::json!([0, 1]));
        assert!(lines[0].get("session_id").is_none());

        assert_eq!(lines[1]["timestamp"], 0);
        assert_eq!(lines[1]["input_length"], 6);
        assert_eq!(lines[1]["output_length"], 20);
        // Shared first 4-token block maps to 0; diverging second block gets 2.
        assert_eq!(lines[1]["hash_ids"], serde_json::json!([0, 2]));
    }

    #[test]
    fn include_session_id_opt_in_emits_trusted_session_id() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("trace-session.mooncake.jsonl");
        let hasher = PrefixBlockHasher::new([3u8; 32], BlockSize::new(4).unwrap());
        let sink = MooncakeFileSink::open(&path, hasher.clone(), true).unwrap();

        let prompt = [5, 6, 7];
        assert!(sink.try_send(MooncakeRequestRecord {
            arrival_unix_nanos: 10_000_000,
            input_length: 3,
            output_length: 4,
            hash_digests: hasher.hash_tokens(&prompt),
            session_id: Some("trusted-42".to_string()),
            model_id: "m".to_string(),
        }));
        sink.flush(Duration::from_secs(2));

        let line: Value =
            serde_json::from_str(std::fs::read_to_string(&path).unwrap().trim()).unwrap();
        assert_eq!(line["session_id"], "trusted-42");
        assert_eq!(line["hash_ids"], serde_json::json!([0]));
    }
}
