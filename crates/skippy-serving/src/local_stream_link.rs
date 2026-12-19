//! Lock-free latest-state pressure readings from the embedded generation controller.
//!
//! Publishers mutate packed atomic counters and bump a monotonic generation counter
//! without acquiring locks or waiting on subscribers. Updates coalesce and a slow
//! reader can miss intermediate snapshots, while queue-to-lane handoffs transition
//! atomically in a single packed-word update.

use std::sync::{
    Arc,
    atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering},
};

use skippy_inference_api::LocalPressureSnapshot;
use tokio::sync::Notify;

const ACTIVE_ONE: u64 = 1 << 32;
const QUEUED_ONE: u64 = 1;
const PROMOTE_DELTA: u64 = ACTIVE_ONE - QUEUED_ONE;
const LOWER_U32_MASK: u64 = u32::MAX as u64;

#[derive(Debug)]
struct LocalStreamLinkInner {
    packed_counts: AtomicU64,
    packed_limits: AtomicU64,
    captured_at_unix_nanos: AtomicU64,
    generation: AtomicU64,
    subscriber_count: AtomicUsize,
    closed: AtomicBool,
    notify: Notify,
}

impl LocalStreamLinkInner {
    fn new() -> Self {
        Self {
            packed_counts: AtomicU64::new(0),
            packed_limits: AtomicU64::new(0),
            captured_at_unix_nanos: AtomicU64::new(0),
            generation: AtomicU64::new(0),
            subscriber_count: AtomicUsize::new(0),
            closed: AtomicBool::new(false),
            notify: Notify::new(),
        }
    }

    fn bump_generation(&self, explicit_timestamp_nanos: Option<u64>) {
        let timestamp = match explicit_timestamp_nanos {
            Some(ts) => ts,
            None if self.subscriber_count.load(Ordering::Relaxed) > 0 => {
                crate::telemetry::now_unix_nanos().max(0) as u64
            }
            None => 0,
        };
        self.captured_at_unix_nanos
            .store(timestamp, Ordering::Release);
        self.generation.fetch_add(1, Ordering::AcqRel);
        self.notify.notify_waiters();
    }

    fn publish_absolute_counts(
        &self,
        active_lanes: u32,
        queued_requests: u32,
        captured_at_unix_nanos: u64,
    ) {
        self.packed_counts
            .store(pack_pair(active_lanes, queued_requests), Ordering::Release);
        self.bump_generation(Some(captured_at_unix_nanos));
    }

    fn load_snapshot(&self) -> LocalPressureSnapshot {
        let mut attempt = 0u8;
        loop {
            let g1 = self.generation.load(Ordering::Acquire);
            let counts = self.packed_counts.load(Ordering::Acquire);
            let limits = self.packed_limits.load(Ordering::Acquire);
            let captured_at_unix_nanos = self.captured_at_unix_nanos.load(Ordering::Acquire);
            let g2 = self.generation.load(Ordering::Acquire);
            if g1 == g2 || attempt == 2 {
                return LocalPressureSnapshot {
                    generation: g1,
                    active_lanes: (counts >> 32) as u32,
                    queued_requests: (counts & LOWER_U32_MASK) as u32,
                    lane_limit: (limits >> 32) as u32,
                    queue_capacity: (limits & LOWER_U32_MASK) as u32,
                    captured_at_unix_nanos,
                };
            }
            attempt += 1;
        }
    }
}

/// In-process latest-state pressure stream exposed by [`crate::SkippyRuntimeHandle`]
/// when `LocalStreamMode::ExperimentalStreaming` is active.
#[derive(Debug)]
pub struct LocalStreamLink {
    inner: Arc<LocalStreamLinkInner>,
}

impl Default for LocalStreamLink {
    fn default() -> Self {
        Self::new()
    }
}

impl Drop for LocalStreamLink {
    fn drop(&mut self) {
        self.inner.closed.store(true, Ordering::Release);
        self.inner.notify.notify_waiters();
    }
}

impl LocalStreamLink {
    #[must_use]
    pub fn new() -> Self {
        Self {
            inner: Arc::new(LocalStreamLinkInner::new()),
        }
    }

    #[cfg(test)]
    pub(crate) fn publish_pressure(
        &self,
        active_lanes: u32,
        queued_requests: u32,
        captured_at_unix_nanos: u64,
    ) {
        self.inner
            .publish_absolute_counts(active_lanes, queued_requests, captured_at_unix_nanos);
    }

    pub(crate) fn set_limits(&self, lane_limit: usize, queue_capacity: usize) {
        let packed = pack_pair(clamp_u32(lane_limit), clamp_u32(queue_capacity));
        self.inner.packed_limits.store(packed, Ordering::Release);
        self.inner.bump_generation(None);
    }

    pub(crate) fn set_lane_limit(&self, lane_limit: usize) {
        let lane = u64::from(clamp_u32(lane_limit)) << 32;
        let mut current = self.inner.packed_limits.load(Ordering::Acquire);
        loop {
            let next = lane | (current & LOWER_U32_MASK);
            match self.inner.packed_limits.compare_exchange_weak(
                current,
                next,
                Ordering::AcqRel,
                Ordering::Acquire,
            ) {
                Ok(_) => break,
                Err(observed) => current = observed,
            }
        }
        self.inner.bump_generation(None);
    }

    pub(crate) fn on_lane_acquire(&self) {
        self.inner
            .packed_counts
            .fetch_add(ACTIVE_ONE, Ordering::AcqRel);
        self.inner.bump_generation(None);
    }

    pub(crate) fn decrement_active_lanes(&self) {
        let prev = self
            .inner
            .packed_counts
            .fetch_sub(ACTIVE_ONE, Ordering::AcqRel);
        debug_assert!((prev >> 32) >= 1, "active_lanes underflow");
    }

    pub(crate) fn notify_updated(&self) {
        self.inner.bump_generation(None);
    }

    pub(crate) fn on_enqueue(&self) {
        self.inner
            .packed_counts
            .fetch_add(QUEUED_ONE, Ordering::AcqRel);
        self.inner.bump_generation(None);
    }

    pub(crate) fn on_queue_exit(&self) {
        let prev = self
            .inner
            .packed_counts
            .fetch_sub(QUEUED_ONE, Ordering::AcqRel);
        debug_assert!((prev & LOWER_U32_MASK) >= 1, "queued_requests underflow");
        self.inner.bump_generation(None);
    }

    pub(crate) fn on_queue_promote(&self) {
        let prev = self
            .inner
            .packed_counts
            .fetch_add(PROMOTE_DELTA, Ordering::AcqRel);
        debug_assert!((prev & LOWER_U32_MASK) >= 1, "queued_requests underflow");
        self.inner.bump_generation(None);
    }

    /// Subscribe to push-based pressure notifications.
    ///
    /// Subscribers never block serving publishers and observe `None` from
    /// [`LocalPressureSubscriber::changed`] once the link is dropped.
    #[must_use]
    pub fn subscribe_pressure(&self) -> LocalPressureSubscriber {
        self.inner.subscriber_count.fetch_add(1, Ordering::AcqRel);
        let last_seen_gen = self.inner.generation.load(Ordering::Acquire);
        LocalPressureSubscriber {
            inner: Arc::clone(&self.inner),
            last_seen_gen,
        }
    }

    /// Copy the most recently published snapshot.
    #[must_use]
    pub fn latest_pressure(&self) -> LocalPressureSnapshot {
        self.inner.load_snapshot()
    }
}

/// Standalone publisher for synthetic pressure updates in external tests and benchmarks.
///
/// Owns a fresh, controller-unbound [`LocalStreamLink`] so callers holding an
/// `Arc<LocalStreamLink>` from [`crate::SkippyRuntimeHandle::local_stream_link`]
/// cannot overwrite controller-managed relative lane and queue counters.
#[doc(hidden)]
#[derive(Debug, Clone)]
pub struct LocalPressurePublisher {
    link: Arc<LocalStreamLink>,
}

impl Default for LocalPressurePublisher {
    fn default() -> Self {
        Self::new()
    }
}

impl LocalPressurePublisher {
    #[must_use]
    pub fn new() -> Self {
        Self {
            link: Arc::new(LocalStreamLink::new()),
        }
    }

    #[must_use]
    pub fn link(&self) -> Arc<LocalStreamLink> {
        Arc::clone(&self.link)
    }

    #[must_use]
    pub fn subscribe_pressure(&self) -> LocalPressureSubscriber {
        self.link.subscribe_pressure()
    }

    pub fn publish_pressure(
        &self,
        active_lanes: u32,
        queued_requests: u32,
        captured_at_unix_nanos: u64,
    ) {
        self.link.inner.publish_absolute_counts(
            active_lanes,
            queued_requests,
            captured_at_unix_nanos,
        );
    }
}

/// Lock-free receiver for [`LocalStreamLink`] pressure updates.
#[derive(Debug)]
pub struct LocalPressureSubscriber {
    inner: Arc<LocalStreamLinkInner>,
    last_seen_gen: u64,
}

impl Drop for LocalPressureSubscriber {
    fn drop(&mut self) {
        self.inner.subscriber_count.fetch_sub(1, Ordering::AcqRel);
    }
}

impl LocalPressureSubscriber {
    /// Read the latest snapshot without advancing the subscriber's watermark.
    #[must_use]
    pub fn latest(&self) -> LocalPressureSnapshot {
        self.inner.load_snapshot()
    }

    /// Wait for the next coalesced pressure snapshot, or `None` once the owning
    /// [`LocalStreamLink`] is dropped and all prior updates have been read.
    pub async fn changed(&mut self) -> Option<LocalPressureSnapshot> {
        loop {
            let notified = self.inner.notify.notified();
            tokio::pin!(notified);
            notified.as_mut().enable();
            let snap = self.inner.load_snapshot();
            if snap.generation != self.last_seen_gen {
                self.last_seen_gen = snap.generation;
                return Some(snap);
            }
            if self.inner.closed.load(Ordering::Acquire) {
                return None;
            }
            notified.await;
        }
    }
}

const fn pack_pair(upper: u32, lower: u32) -> u64 {
    ((upper as u64) << 32) | (lower as u64)
}

fn clamp_u32(value: usize) -> u32 {
    u32::try_from(value).unwrap_or(u32::MAX)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn subscribe_pressure_wakes_on_publish_with_monotonic_generation() {
        let link = LocalStreamLink::new();
        assert_eq!(link.latest_pressure().generation, 0);

        link.set_limits(4, 16);
        let seeded = link.latest_pressure();
        assert_eq!(seeded.generation, 1);
        assert_eq!(seeded.lane_limit, 4);
        assert_eq!(seeded.queue_capacity, 16);

        let mut rx = link.subscribe_pressure();
        link.publish_pressure(2, 5, 123_456);
        let first = rx.changed().await.expect("pressure update");
        assert_eq!(first.generation, 2);
        assert_eq!(first.active_lanes, 2);
        assert_eq!(first.queued_requests, 5);
        assert_eq!(first.lane_limit, 4);
        assert_eq!(first.queue_capacity, 16);
        assert_eq!(first.captured_at_unix_nanos, 123_456);

        link.publish_pressure(1, 0, 789_000);
        let second = rx.changed().await.expect("second pressure update");
        assert_eq!(second.generation, 3);
        assert_eq!(second.active_lanes, 1);
        assert_eq!(second.queued_requests, 0);
        assert_eq!(second.captured_at_unix_nanos, 789_000);

        drop(link);
        assert_eq!(rx.changed().await, None);
    }

    #[tokio::test]
    async fn standalone_publisher_publishes_and_closes_on_drop() {
        let publisher = LocalPressurePublisher::new();
        let mut rx = publisher.subscribe_pressure();
        publisher.publish_pressure(3, 7, 42_000);
        let snap = rx.changed().await.expect("standalone update");
        assert_eq!(snap.generation, 1);
        assert_eq!(snap.active_lanes, 3);
        assert_eq!(snap.queued_requests, 7);
        assert_eq!(snap.captured_at_unix_nanos, 42_000);
        assert_eq!(publisher.link().latest_pressure(), snap);

        drop(publisher);
        assert_eq!(rx.changed().await, None);
    }

    #[tokio::test]
    async fn drop_closes_waiting_subscriber() {
        let link = LocalStreamLink::new();
        let mut rx = link.subscribe_pressure();
        let waiter = tokio::spawn(async move { rx.changed().await });
        tokio::task::yield_now().await;
        drop(link);
        assert_eq!(waiter.await.expect("waiter completes"), None);
    }

    #[tokio::test]
    async fn unpolled_subscriber_does_not_block_publishers() {
        let link = LocalStreamLink::new();
        link.set_limits(2, 8);
        let mut idle_subscriber = link.subscribe_pressure();

        for _ in 0..1_000 {
            link.on_enqueue();
            link.on_queue_promote();
            link.decrement_active_lanes();
            link.notify_updated();
        }

        let snap = idle_subscriber
            .changed()
            .await
            .expect("coalesced latest update");
        assert_eq!(snap.generation, 1 + 3_000);
        assert_eq!(snap.active_lanes, 0);
        assert_eq!(snap.queued_requests, 0);
        assert_eq!(snap.lane_limit, 2);
        assert_eq!(snap.queue_capacity, 8);
        assert!(snap.captured_at_unix_nanos > 0);

        drop(link);
        assert_eq!(idle_subscriber.changed().await, None);
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn concurrent_transitions_keep_generation_monotonic_and_snapshot_consistent() {
        let link = Arc::new(LocalStreamLink::new());
        link.set_limits(8, 32);

        let mut rx = link.subscribe_pressure();
        let watcher = tokio::spawn(async move {
            let mut last_gen = 1u64;
            while let Some(snap) = rx.changed().await {
                assert!(
                    snap.generation > last_gen,
                    "generation moved backward: {last_gen} -> {}",
                    snap.generation
                );
                assert_eq!(snap.queue_capacity, 32);
                last_gen = snap.generation;
            }
        });

        let mut handles = Vec::new();
        for worker in 0..8usize {
            let link = Arc::clone(&link);
            handles.push(tokio::spawn(async move {
                for step in 0..50usize {
                    if (worker + step) % 2 == 0 {
                        link.on_lane_acquire();
                        link.decrement_active_lanes();
                        link.notify_updated();
                    } else {
                        link.on_enqueue();
                        link.on_queue_promote();
                        link.decrement_active_lanes();
                        link.notify_updated();
                    }
                }
            }));
        }
        for handle in handles {
            handle.await.expect("worker completes");
        }

        let final_snap = link.latest_pressure();
        assert_eq!(final_snap.active_lanes, 0);
        assert_eq!(final_snap.queued_requests, 0);
        assert_eq!(final_snap.lane_limit, 8);
        assert_eq!(final_snap.queue_capacity, 32);
        drop(link);
        watcher.await.expect("watcher completes");
    }
}
