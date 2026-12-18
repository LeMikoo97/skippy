//! Latest pressure readings from the embedded generation controller.
//!
//! Updates coalesce. The generation counter wraps and a reader can miss
//! intermediate snapshots. The two counters are sampled independently.

use skippy_inference_api::LocalPressureSnapshot;
use tokio::sync::watch;

/// In-process latest-state pressure stream exposed by [`crate::SkippyRuntimeHandle`]
/// when `LocalStreamMode::ExperimentalStreaming` is active.
#[derive(Debug)]
pub struct LocalStreamLink {
    pressure_tx: watch::Sender<LocalPressureSnapshot>,
}

impl Default for LocalStreamLink {
    fn default() -> Self {
        Self::new()
    }
}

impl LocalStreamLink {
    pub fn new() -> Self {
        let (pressure_tx, _) = watch::channel(LocalPressureSnapshot::default());
        Self { pressure_tx }
    }

    /// Publish a snapshot and wake pressure subscribers.
    pub fn publish_pressure(
        &self,
        active_lanes: u32,
        queued_requests: u32,
        captured_at_unix_nanos: u64,
    ) {
        self.pressure_tx.send_modify(|snap| {
            snap.generation = snap.generation.wrapping_add(1);
            snap.active_lanes = active_lanes;
            snap.queued_requests = queued_requests;
            snap.captured_at_unix_nanos = captured_at_unix_nanos;
        });
    }

    pub(crate) fn publish_from(&self, sample: impl FnOnce() -> (usize, usize)) {
        self.pressure_tx.send_modify(|snap| {
            let (active_lanes, queued_requests) = sample();
            snap.generation = snap.generation.wrapping_add(1);
            snap.active_lanes = u32::try_from(active_lanes).unwrap_or(u32::MAX);
            snap.queued_requests = u32::try_from(queued_requests).unwrap_or(u32::MAX);
            snap.captured_at_unix_nanos = crate::telemetry::now_unix_nanos().max(0) as u64;
        });
    }

    /// Subscribe to push-based pressure notifications (`rx.changed().await`).
    /// Copy each reading with `let snapshot = *rx.borrow_and_update();` before
    /// awaiting or calling back into serving. A live watch borrow blocks publishers.
    /// The channel closes when the last link owner drops it.
    pub fn subscribe_pressure(&self) -> watch::Receiver<LocalPressureSnapshot> {
        self.pressure_tx.subscribe()
    }

    /// Copy the most recently published snapshot.
    pub fn latest_pressure(&self) -> LocalPressureSnapshot {
        *self.pressure_tx.borrow()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn subscribe_pressure_wakes_on_publish_with_monotonic_generation() {
        let link = LocalStreamLink::new();
        assert_eq!(link.latest_pressure().generation, 0);

        let mut rx = link.subscribe_pressure();
        link.publish_pressure(2, 5, 123_456);
        rx.changed().await.expect("pressure update");

        let first = *rx.borrow_and_update();
        assert_eq!(first.generation, 1);
        assert_eq!(first.active_lanes, 2);
        assert_eq!(first.queued_requests, 5);
        assert_eq!(first.captured_at_unix_nanos, 123_456);

        link.publish_pressure(1, 0, 789_000);
        rx.changed().await.expect("second pressure update");
        let second = link.latest_pressure();
        assert_eq!(second.generation, 2);
        assert_eq!(second.active_lanes, 1);
        assert_eq!(second.queued_requests, 0);
        assert_eq!(second.captured_at_unix_nanos, 789_000);
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn concurrent_publish_from_keeps_generation_monotonic_and_snapshot_consistent() {
        use std::sync::Arc;
        use std::sync::atomic::{AtomicUsize, Ordering};

        let link = Arc::new(LocalStreamLink::new());
        let active = Arc::new(AtomicUsize::new(0));
        let queued = Arc::new(AtomicUsize::new(0));

        let mut rx = link.subscribe_pressure();
        let watcher = tokio::spawn(async move {
            let mut last_gen = 0u64;
            while rx.changed().await.is_ok() {
                let snap = *rx.borrow_and_update();
                assert!(
                    snap.generation > last_gen,
                    "generation moved backward: {last_gen} -> {}",
                    snap.generation
                );
                last_gen = snap.generation;
            }
        });

        let mut handles = Vec::new();
        for worker in 0..8usize {
            let link = Arc::clone(&link);
            let active = Arc::clone(&active);
            let queued = Arc::clone(&queued);
            handles.push(tokio::spawn(async move {
                for step in 0..50usize {
                    if (worker + step) % 2 == 0 {
                        active.fetch_add(1, Ordering::AcqRel);
                        link.publish_from(|| {
                            (
                                active.load(Ordering::Acquire),
                                queued.load(Ordering::Acquire),
                            )
                        });
                        active.fetch_sub(1, Ordering::AcqRel);
                    } else {
                        queued.fetch_add(1, Ordering::AcqRel);
                        link.publish_from(|| {
                            (
                                active.load(Ordering::Acquire),
                                queued.load(Ordering::Acquire),
                            )
                        });
                        queued.fetch_sub(1, Ordering::AcqRel);
                    }
                    link.publish_from(|| {
                        (
                            active.load(Ordering::Acquire),
                            queued.load(Ordering::Acquire),
                        )
                    });
                }
            }));
        }
        for handle in handles {
            handle.await.expect("worker completes");
        }

        let final_snap = link.latest_pressure();
        assert_eq!(final_snap.generation, 8 * 50 * 2);
        assert_eq!(final_snap.active_lanes, 0);
        assert_eq!(final_snap.queued_requests, 0);
        drop(link);
        watcher.await.expect("watcher completes");
    }
}
