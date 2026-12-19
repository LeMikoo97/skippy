//! Local observations owned by one loaded stage and its generation frontend.

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, PoisonError, Weak};
use std::time::{Duration, Instant};

use skippy_runtime::ModelWorkload;

use crate::kv_integration::KvStageIntegration;
use crate::runtime_state::{RuntimeState, panic_recovery::lock_runtime};
use crate::telemetry::now_unix_nanos;

use super::generation::{GenerationConcurrencyController, StageOpenAiBackend};

const SAMPLE_INTERVAL: Duration = Duration::from_millis(200);

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct SharedKvPoolSnapshot {
    pub used_cells: u64,
    pub total_cells: u64,
    /// When both cell counts were read under the native runtime lock.
    pub captured_at_unix_nanos: i64,
}

/// Cache budget and cumulative observations for one tier.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CacheTierSnapshot {
    pub used_bytes: Option<u64>,
    pub budget_bytes: u64,
    pub hits: u64,
    pub misses: u64,
    pub bytes_read: Option<u64>,
    pub bytes_written: Option<u64>,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RuntimeMetricsSnapshot {
    pub captured_at_unix_nanos: i64,
    pub shared_kv_pool: Option<SharedKvPoolSnapshot>,
    /// Host RAM cache for this stage, when enabled.
    pub l2: Option<CacheTierSnapshot>,
    /// Durable cache shared by stages on this node, when enabled.
    pub l3: Option<CacheTierSnapshot>,
    pub active_requests: usize,
    pub waiting_requests: usize,
    /// Aggregate text generation output tokens per wall-clock second in the
    /// last measured interval, including tokens accepted by speculative decoding.
    /// Absent until a sampling interval has completed.
    pub decode_tokens_per_second: Option<f64>,
    /// End of the measured decode interval. Cached rates keep this timestamp.
    pub decode_captured_at_unix_nanos: Option<i64>,
}

/// Bounded in-process capture for a serving backend. Reading it does not start
/// a request, turn on debug tracing, or create an exporter. Clones share the
/// observation window and can be retained independently of the loaded model.
#[derive(Clone)]
pub struct RuntimeMetricsSource {
    runtime: Weak<Mutex<RuntimeState>>,
    kv: Arc<Mutex<KvPoolMonitor>>,
    cache: Option<Weak<KvStageIntegration>>,
    generation: Arc<GenerationConcurrencyController>,
    waiting_requests: Arc<AtomicUsize>,
    decode: Option<Arc<Mutex<DecodeRate>>>,
}

impl RuntimeMetricsSource {
    pub(super) fn new(backend: &StageOpenAiBackend) -> Self {
        let kv = {
            let mut stage = lock_runtime(&backend.runtime);
            let kv = stage
                .shared_kv_monitor
                .get_or_insert_with(Arc::default)
                .clone();
            stage.refresh_shared_kv_usage();
            kv
        };
        let decode = matches!(
            backend.model_workload(),
            Ok(ModelWorkload::CausalGeneration | ModelWorkload::EncoderDecoder)
        )
        .then(|| {
            Arc::new(Mutex::new(DecodeRate {
                at: Instant::now(),
                tokens: backend.generation_limit.output_tokens(),
                observation: None,
            }))
        });
        Self {
            runtime: Arc::downgrade(&backend.runtime),
            kv,
            cache: backend.kv.as_ref().map(Arc::downgrade),
            generation: backend.generation_limit.clone(),
            waiting_requests: backend.generation_queue_depth.clone(),
            decode,
        }
    }

    /// Returns current admission counts and the latest measurements. Never waits
    /// for the inference lock. A cached pool reading keeps its capture time.
    pub fn snapshot(&self) -> RuntimeMetricsSnapshot {
        if let Some(runtime) = self.runtime.upgrade()
            && let Ok(stage) = runtime.try_lock()
        {
            stage.refresh_shared_kv_usage();
        }
        let shared_kv_pool = self
            .kv
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .sample;
        let decode = self.decode.as_ref().and_then(|decode| {
            let mut rate = decode.lock().unwrap_or_else(PoisonError::into_inner);
            rate.observe(
                Instant::now(),
                self.generation.output_tokens(),
                now_unix_nanos(),
            )
        });
        let (l2, l3) = self
            .cache
            .as_ref()
            .and_then(Weak::upgrade)
            .map(|cache| cache.tier_snapshots())
            .unwrap_or_default();
        RuntimeMetricsSnapshot {
            l2,
            l3,
            captured_at_unix_nanos: now_unix_nanos(),
            shared_kv_pool,
            active_requests: self.generation.active_requests(),
            waiting_requests: self.waiting_requests.load(Ordering::Acquire),
            decode_tokens_per_second: decode.map(|sample| sample.tokens_per_second),
            decode_captured_at_unix_nanos: decode.map(|sample| sample.captured_at_unix_nanos),
        }
    }
}

#[derive(Default)]
pub(crate) struct KvPoolMonitor {
    last_attempt: Option<Instant>,
    sample: Option<SharedKvPoolSnapshot>,
}

impl RuntimeState {
    pub(crate) fn refresh_shared_kv_usage(&self) {
        let Some(monitor) = &self.shared_kv_monitor else {
            return;
        };
        let now = Instant::now();
        let mut monitor = monitor.lock().unwrap_or_else(PoisonError::into_inner);
        if monitor
            .last_attempt
            .is_some_and(|last| now.duration_since(last) < SAMPLE_INTERVAL)
        {
            return;
        }
        monitor.last_attempt = Some(now);
        // SAFETY: The owning runtime serializes all access to the shared context.
        monitor.sample =
            unsafe { self.model.shared_kv_usage() }.map(|usage| SharedKvPoolSnapshot {
                used_cells: usage.used_cells,
                total_cells: usage.total_cells,
                captured_at_unix_nanos: now_unix_nanos(),
            });
    }
}

struct DecodeRate {
    at: Instant,
    tokens: u64,
    observation: Option<DecodeObservation>,
}

#[derive(Clone, Copy, Debug, PartialEq)]
struct DecodeObservation {
    tokens_per_second: f64,
    captured_at_unix_nanos: i64,
}

impl DecodeRate {
    fn observe(
        &mut self,
        now: Instant,
        tokens: u64,
        captured_at_unix_nanos: i64,
    ) -> Option<DecodeObservation> {
        let elapsed = now.duration_since(self.at);
        if elapsed >= SAMPLE_INTERVAL {
            self.observation = Some(DecodeObservation {
                tokens_per_second: tokens.wrapping_sub(self.tokens) as f64 / elapsed.as_secs_f64(),
                captured_at_unix_nanos,
            });
            self.at = now;
            self.tokens = tokens;
        }
        self.observation
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn decode_rate_preserves_cached_timestamp_and_reports_measured_idle_as_zero() {
        let start = Instant::now();
        let mut rate = DecodeRate {
            at: start,
            tokens: 0,
            observation: None,
        };
        assert_eq!(rate.observe(start, 0, 100), None);
        let active = Some(DecodeObservation {
            tokens_per_second: 60.0,
            captured_at_unix_nanos: 200,
        });
        assert_eq!(
            rate.observe(start + Duration::from_millis(500), 30, 200),
            active,
        );
        assert_eq!(
            rate.observe(start + Duration::from_millis(600), 30, 300),
            active,
        );
        assert_eq!(
            rate.observe(start + Duration::from_secs(1), 30, 400),
            Some(DecodeObservation {
                tokens_per_second: 0.0,
                captured_at_unix_nanos: 400,
            }),
        );
    }
}
