//! Lock-free primary-device (GPU/prefill) activity tracking for UMA offload
//! coordination, plus an optional fixed-size cross-process activity file.

use std::{
    num::{NonZeroU16, NonZeroUsize},
    path::{Path, PathBuf},
    sync::{
        Arc, Mutex, OnceLock,
        atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering},
    },
    time::{Duration, SystemTime, UNIX_EPOCH},
};

use skippy_scheduler::offload::{HostMetrics, HostSample, PrimaryDeviceActivity};

const ACTIVITY_MAGIC: [u8; 4] = *b"SKHA";
const ACTIVITY_VERSION: u8 = 1;
const ACTIVITY_BYTES: usize = 16;
const DEFAULT_STALE_AFTER: Duration = Duration::from_secs(2);

/// Lock-free tracker for primary-device execution inside `skippy-serving`.
pub struct ServingHostMetrics {
    interactive_lanes: AtomicUsize,
    non_interactive_batches: AtomicUsize,
    recent_step_us: AtomicU64,
    has_activity_file: AtomicBool,
    notify_shared_schedulers: bool,
    activity_file: Mutex<Option<PathBuf>>,
}

impl Default for ServingHostMetrics {
    fn default() -> Self {
        Self {
            interactive_lanes: AtomicUsize::new(0),
            non_interactive_batches: AtomicUsize::new(0),
            recent_step_us: AtomicU64::new(0),
            has_activity_file: AtomicBool::new(false),
            notify_shared_schedulers: false,
            activity_file: Mutex::new(None),
        }
    }
}

impl ServingHostMetrics {
    /// Process-wide tracker installed into [`MetalHeadDevice`] and (when enabled)
    /// [`AneScheduler::shared_default`].
    pub fn shared() -> Arc<Self> {
        static SHARED: OnceLock<Arc<ServingHostMetrics>> = OnceLock::new();
        Arc::clone(SHARED.get_or_init(|| {
            let metrics = Arc::new(Self {
                notify_shared_schedulers: true,
                ..Self::default()
            });
            let _ = skippy_runtime::shared_metal_head_scheduler()
                .set_host_metrics(Box::new(SharedServingHostMetrics(Arc::clone(&metrics))));
            #[cfg(feature = "ane-scheduler")]
            {
                let _ = skippy_scheduler::ane_scheduler::AneScheduler::shared_default()
                    .set_host_metrics(Box::new(SharedServingHostMetrics(Arc::clone(&metrics))));
            }
            metrics
        }))
    }

    pub fn new() -> Arc<Self> {
        Arc::new(Self::default())
    }

    /// Configure an optional cross-process activity state file. Passing `None`
    /// disables file publication cleanly.
    pub fn set_activity_file(&self, path: Option<PathBuf>) {
        if let Ok(mut slot) = self.activity_file.lock() {
            self.has_activity_file
                .store(path.is_some(), Ordering::Release);
            *slot = path;
        }
        if self.has_activity_file.load(Ordering::Acquire) {
            self.publish_activity_file();
        }
    }

    /// Mark entry into a primary-device step. Dropping the returned guard clears
    /// the batch occupancy automatically.
    pub fn enter_batch(self: &Arc<Self>, interactive_decode_lanes: usize) -> PrimaryBatchGuard {
        let clamped_lanes = interactive_decode_lanes.min(usize::from(u16::MAX));
        if clamped_lanes > 0 {
            self.interactive_lanes
                .fetch_add(clamped_lanes, Ordering::SeqCst);
        } else {
            self.non_interactive_batches.fetch_add(1, Ordering::SeqCst);
        }
        if self.has_activity_file.load(Ordering::Acquire) {
            self.publish_activity_file();
        }
        PrimaryBatchGuard {
            metrics: Arc::clone(self),
            interactive_lanes: clamped_lanes,
        }
    }

    pub fn record_step_duration(&self, elapsed: Duration) {
        let micros = u64::try_from(elapsed.as_micros()).unwrap_or(u64::MAX);
        self.recent_step_us.store(micros, Ordering::Release);
    }

    pub fn recent_step_duration(&self) -> Duration {
        Duration::from_micros(self.recent_step_us.load(Ordering::Acquire))
    }

    pub fn sample_host(&self) -> HostSample {
        HostSample {
            primary_activity: self.primary_activity(),
            ..HostSample::default()
        }
    }

    pub fn primary_activity(&self) -> PrimaryDeviceActivity {
        let lanes = self.interactive_lanes.load(Ordering::SeqCst);
        if let Some(active_lanes) = u16::try_from(lanes).ok().and_then(NonZeroU16::new) {
            return PrimaryDeviceActivity::InteractiveServing { active_lanes };
        }
        if self.non_interactive_batches.load(Ordering::SeqCst) > 0 {
            return PrimaryDeviceActivity::BatchCompute;
        }
        PrimaryDeviceActivity::Idle
    }

    fn publish_activity_file(&self) {
        let Ok(guard) = self.activity_file.lock() else {
            return;
        };
        let Some(path) = guard.as_ref() else {
            return;
        };
        let payload = encode_activity(self.primary_activity(), now_unix_ms());
        let _ = std::fs::write(path, payload);
    }
}

/// RAII lease tracking an in-flight primary-device execution batch.
pub struct PrimaryBatchGuard {
    metrics: Arc<ServingHostMetrics>,
    interactive_lanes: usize,
}

impl Drop for PrimaryBatchGuard {
    fn drop(&mut self) {
        if self.interactive_lanes > 0 {
            self.metrics
                .interactive_lanes
                .fetch_sub(self.interactive_lanes, Ordering::SeqCst);
        } else {
            self.metrics
                .non_interactive_batches
                .fetch_sub(1, Ordering::SeqCst);
        }
        if self.metrics.has_activity_file.load(Ordering::Acquire) {
            self.metrics.publish_activity_file();
        }
        if self.metrics.notify_shared_schedulers
            && self.metrics.primary_activity() == PrimaryDeviceActivity::Idle
        {
            skippy_runtime::shared_metal_head_scheduler().notify_host_activity_changed();
            #[cfg(feature = "ane-scheduler")]
            skippy_scheduler::ane_scheduler::AneScheduler::shared_default()
                .notify_host_activity_changed();
        }
    }
}

/// [`HostMetrics`] adapter backed by a shared [`ServingHostMetrics`].
#[derive(Clone)]
pub struct SharedServingHostMetrics(pub Arc<ServingHostMetrics>);

impl HostMetrics for SharedServingHostMetrics {
    fn sample(&self) -> HostSample {
        self.0.sample_host()
    }
}

/// Cross-process [`HostMetrics`] reader consuming the compact 16-byte state file
/// emitted by [`ServingHostMetrics::set_activity_file`].
#[derive(Clone, Debug)]
pub struct FileHostMetrics {
    path: PathBuf,
    stale_after: Duration,
}

impl FileHostMetrics {
    pub fn new(path: impl Into<PathBuf>) -> Self {
        Self {
            path: path.into(),
            stale_after: DEFAULT_STALE_AFTER,
        }
    }

    pub fn with_stale_after(mut self, stale_after: Duration) -> Self {
        self.stale_after = stale_after;
        self
    }

    pub fn read_activity_at(&self, now_ms: u64) -> PrimaryDeviceActivity {
        let Ok(bytes) = std::fs::read(&self.path) else {
            return PrimaryDeviceActivity::Idle;
        };
        let Ok(buf): Result<[u8; ACTIVITY_BYTES], _> = bytes.try_into() else {
            return PrimaryDeviceActivity::Idle;
        };
        decode_activity(&buf, now_ms, self.stale_after).unwrap_or(PrimaryDeviceActivity::Idle)
    }
}

impl HostMetrics for FileHostMetrics {
    fn sample(&self) -> HostSample {
        HostSample {
            primary_activity: self.read_activity_at(now_unix_ms()),
            ..HostSample::default()
        }
    }
}

fn now_unix_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .ok()
        .and_then(|d| u64::try_from(d.as_millis()).ok())
        .unwrap_or(0)
}

fn encode_activity(activity: PrimaryDeviceActivity, unix_ms: u64) -> [u8; ACTIVITY_BYTES] {
    let (kind, lanes): (u8, u16) = match activity {
        PrimaryDeviceActivity::Idle => (0, 0),
        PrimaryDeviceActivity::BatchCompute => (1, 0),
        PrimaryDeviceActivity::InteractiveServing { active_lanes } => (2, active_lanes.get()),
    };
    let mut buf = [0u8; ACTIVITY_BYTES];
    buf[..4].copy_from_slice(&ACTIVITY_MAGIC);
    buf[4] = ACTIVITY_VERSION;
    buf[5] = kind;
    buf[6..8].copy_from_slice(&lanes.to_le_bytes());
    buf[8..16].copy_from_slice(&unix_ms.to_le_bytes());
    buf
}

fn decode_activity(
    buf: &[u8; ACTIVITY_BYTES],
    now_ms: u64,
    stale_after: Duration,
) -> Option<PrimaryDeviceActivity> {
    if buf[..4] != ACTIVITY_MAGIC || buf[4] != ACTIVITY_VERSION {
        return None;
    }
    let updated_ms = u64::from_le_bytes(buf[8..16].try_into().ok()?);
    let stale_ms = u64::try_from(stale_after.as_millis()).unwrap_or(u64::MAX);
    if now_ms.saturating_sub(updated_ms) > stale_ms {
        return None;
    }
    match buf[5] {
        0 => Some(PrimaryDeviceActivity::Idle),
        1 => Some(PrimaryDeviceActivity::BatchCompute),
        2 => {
            let lanes = NonZeroU16::new(u16::from_le_bytes(buf[6..8].try_into().ok()?))?;
            Some(PrimaryDeviceActivity::InteractiveServing {
                active_lanes: lanes,
            })
        }
        _ => None,
    }
}

/// Count interactive decode requests in a batch for [`ServingHostMetrics::enter_batch`].
pub fn count_decode_lanes(phases: &[skippy_runtime::IterationBatchPhase]) -> usize {
    phases
        .iter()
        .filter(|phase| **phase == skippy_runtime::IterationBatchPhase::Decode)
        .count()
}

/// Remove an empty placeholder import warning on platforms reading only [`Path`].
#[allow(dead_code)]
fn _path_check(_: &Path, _: NonZeroUsize) {}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn primary_batch_guard_tracks_interactive_and_batch_activity_and_resets_on_drop() {
        let metrics = ServingHostMetrics::new();
        assert_eq!(metrics.primary_activity(), PrimaryDeviceActivity::Idle);

        let batch_guard = metrics.enter_batch(0);
        assert_eq!(
            metrics.primary_activity(),
            PrimaryDeviceActivity::BatchCompute
        );

        let interactive_guard = metrics.enter_batch(3);
        assert_eq!(
            metrics.primary_activity(),
            PrimaryDeviceActivity::InteractiveServing {
                active_lanes: NonZeroU16::new(3).unwrap(),
            }
        );

        drop(interactive_guard);
        assert_eq!(
            metrics.primary_activity(),
            PrimaryDeviceActivity::BatchCompute
        );

        drop(batch_guard);
        assert_eq!(metrics.primary_activity(), PrimaryDeviceActivity::Idle);

        metrics.record_step_duration(Duration::from_millis(14));
        assert_eq!(metrics.recent_step_duration(), Duration::from_millis(14));
    }

    #[test]
    fn file_host_metrics_roundtrips_activity_and_expires_stale_entries() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("host-activity.bin");

        let metrics = ServingHostMetrics::new();
        metrics.set_activity_file(Some(path.clone()));
        let reader = FileHostMetrics::new(&path);
        assert_eq!(
            reader.sample().primary_activity,
            PrimaryDeviceActivity::Idle
        );

        let guard = metrics.enter_batch(2);
        assert_eq!(
            reader.sample().primary_activity,
            PrimaryDeviceActivity::InteractiveServing {
                active_lanes: NonZeroU16::new(2).unwrap(),
            }
        );
        drop(guard);
        assert_eq!(
            reader.sample().primary_activity,
            PrimaryDeviceActivity::Idle
        );

        let stale_payload = encode_activity(
            PrimaryDeviceActivity::InteractiveServing {
                active_lanes: NonZeroU16::new(4).unwrap(),
            },
            1_000,
        );
        std::fs::write(&path, stale_payload).unwrap();
        assert_eq!(reader.read_activity_at(5_000), PrimaryDeviceActivity::Idle);
        assert_eq!(
            reader.read_activity_at(2_000),
            PrimaryDeviceActivity::InteractiveServing {
                active_lanes: NonZeroU16::new(4).unwrap(),
            }
        );
    }

    #[test]
    fn shared_host_metrics_feeds_and_wakes_metal_head_scheduler() {
        use std::time::Instant;

        let shared = ServingHostMetrics::shared();
        let metal_head = skippy_runtime::shared_metal_head_scheduler();

        let guard = shared.enter_batch(1);
        let req = skippy_runtime::MetalHeadDevice::sample_request();
        assert!(metal_head.try_schedule_sync(req).unwrap().is_none());
        assert_eq!(
            metal_head.last_host_sample().unwrap().primary_activity,
            PrimaryDeviceActivity::InteractiveServing {
                active_lanes: NonZeroU16::new(1).unwrap(),
            }
        );

        let waiter = std::thread::spawn(move || {
            let assignment = metal_head.schedule_blocking(req, None).unwrap();
            let woke_at = Instant::now();
            drop(assignment);
            woke_at
        });

        while metal_head.snapshot().waiting == 0 {
            std::thread::yield_now();
        }
        let dropped_at = Instant::now();
        drop(guard);

        let woke_at = waiter.join().unwrap();
        assert!(woke_at >= dropped_at);
        assert!(
            woke_at.saturating_duration_since(dropped_at) < Duration::from_millis(30),
            "expected prompt MetalHeadDevice wakeup on PrimaryBatchGuard drop"
        );
    }
}
