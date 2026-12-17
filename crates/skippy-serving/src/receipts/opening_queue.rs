//! Which challenge or rows request a stage works on next, and which it
//! turns away.
//!
//! An opening replays a turn and a rows request reads stored rows; both
//! hold the runtime's lock while the stage serves requests, so a stage
//! works on [`RUNNING`] of them at a time. The others wait in a bounded
//! queue: at most [`MAX_WAITING`] in all and [`MAX_WAITING_PER_KEY`] of one
//! client key, each for at most [`MAX_WAIT`]. When several wait, the key
//! that has used the least time since the stage was last idle goes next,
//! so a client key that sends many challenges cannot hold the stage while
//! another client's challenge waits. The turns bound to no key count as one
//! key.
//!
//! A request past these bounds gets [`Busy`]: HTTP 503 with a
//! `Retry-After`. It is not signed, as a cannot-open answer is: the
//! receipt format has no busy answer a node signs. The challenge is not
//! admitted, so the client can send it again.

use std::collections::HashMap;
use std::sync::{Condvar, Mutex, MutexGuard, PoisonError};
use std::time::{Duration, Instant};

/// Openings and rows requests a stage works on at a time.
pub(super) const RUNNING: usize = 1;
/// Requests that wait for the stage, at most. With [`RUNNING`] and replays
/// of about a second each, the last one waits a few seconds. The turn a
/// waiting challenge names stays pinned while it waits and is opened
/// (`Recorder::hold_for_opening`).
pub(super) const MAX_WAITING: usize = 8;
/// Requests of one client key that wait, at most: a challenge and its rows
/// request, so one key cannot fill the queue.
pub(super) const MAX_WAITING_PER_KEY: usize = 2;
/// How long a request waits, at most, before it gets [`Busy`]: an answer
/// later than this would reach a client past the challenge window anyway.
pub(super) const MAX_WAIT: Duration = Duration::from_secs(8);
/// When a turned-away client should try again.
pub(super) const RETRY_AFTER: Duration = Duration::from_secs(2);

/// The client key a request is queued under; `None` for a turn bound to no
/// key.
pub(super) type QueueKey = Option<[u8; 32]>;

/// The stage turned a request away before admitting it; the client may
/// send it again after `retry_after`.
#[derive(Debug)]
pub(super) struct Busy {
    pub reason: String,
    pub retry_after: Duration,
}

impl std::fmt::Display for Busy {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "{}; try again in {} s",
            self.reason,
            self.retry_after.as_secs()
        )
    }
}

impl std::error::Error for Busy {}

fn busy(reason: impl Into<String>) -> anyhow::Error {
    anyhow::Error::new(Busy {
        reason: reason.into(),
        retry_after: RETRY_AFTER,
    })
}

struct Waiter {
    ticket: u64,
    key: QueueKey,
}

/// Maximum inactive client keys retained in virtual-time history while the
/// queue stays continuously busy.
const MAX_RETAINED_IDLE_KEYS: usize = 64;

#[derive(Default)]
struct QueueState {
    running: usize,
    /// Keys currently holding an active slot.
    running_keys: Vec<QueueKey>,
    /// In arrival order.
    waiting: Vec<Waiter>,
    /// By key, virtual service time used since the stage was last idle.
    used: HashMap<QueueKey, Duration>,
    /// Virtual time floor so newly arriving keys do not jump ahead of keys
    /// that have already waited.
    virtual_time: Duration,
    next_ticket: u64,
}

impl QueueState {
    fn key_used(&self, key: QueueKey) -> Duration {
        self.used.get(&key).copied().unwrap_or(self.virtual_time)
    }

    /// The waiter that goes next: of the key that used the least virtual
    /// time, the one that came first.
    fn next(&self) -> Option<u64> {
        self.waiting
            .iter()
            .min_by_key(|w| (self.key_used(w.key), w.ticket))
            .map(|w| w.ticket)
    }

    fn leave(&mut self, ticket: u64) {
        self.waiting.retain(|w| w.ticket != ticket);
    }

    fn advance_virtual_time(&mut self) {
        if self.running == 0 && self.waiting.is_empty() {
            self.used.clear();
            self.virtual_time = Duration::ZERO;
            return;
        }
        if let Some(min_waiting) = self.waiting.iter().map(|w| self.key_used(w.key)).min()
            && min_waiting > self.virtual_time
        {
            self.virtual_time = min_waiting;
        }
        if self.used.len() > MAX_RETAINED_IDLE_KEYS {
            let floor = self.virtual_time;
            let waiting = &self.waiting;
            let running_keys = &self.running_keys;
            let active = |key: &QueueKey| {
                running_keys.contains(key) || waiting.iter().any(|w| w.key == *key)
            };
            self.used.retain(|key, used| *used > floor || active(key));
            if self.used.len() > MAX_RETAINED_IDLE_KEYS {
                let mut idle: Vec<(QueueKey, Duration)> = self
                    .used
                    .iter()
                    .filter(|(key, _)| !active(key))
                    .map(|(&key, &used)| (key, used))
                    .collect();
                if idle.len() > MAX_RETAINED_IDLE_KEYS {
                    idle.sort_unstable_by_key(|(_, used)| *used);
                    let drop_count = idle.len() - MAX_RETAINED_IDLE_KEYS;
                    for (key, _) in idle.into_iter().take(drop_count) {
                        self.used.remove(&key);
                    }
                }
            }
        }
    }
}

#[derive(Default)]
pub(super) struct OpeningQueue {
    state: Mutex<QueueState>,
    changed: Condvar,
}

/// A request's turn at the stage; the next one goes when it is dropped.
pub(super) struct Slot<'a> {
    queue: &'a OpeningQueue,
    key: QueueKey,
    started: Instant,
}

impl Drop for Slot<'_> {
    fn drop(&mut self) {
        let mut state = self.queue.lock();
        state.running -= 1;
        if let Some(pos) = state.running_keys.iter().position(|k| *k == self.key) {
            state.running_keys.swap_remove(pos);
        }
        let floor = state.virtual_time;
        let entry = state.used.entry(self.key).or_insert(floor);
        if *entry < floor {
            *entry = floor;
        }
        *entry += self.started.elapsed();
        state.advance_virtual_time();
        self.queue.changed.notify_all();
    }
}

impl OpeningQueue {
    fn lock(&self) -> MutexGuard<'_, QueueState> {
        self.state.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// Waits for a request of `key` to have its turn at the stage, or
    /// fails with [`Busy`].
    pub(super) fn enter(&self, key: QueueKey) -> anyhow::Result<Slot<'_>> {
        self.enter_within(key, MAX_WAIT)
    }

    fn enter_within(&self, key: QueueKey, wait: Duration) -> anyhow::Result<Slot<'_>> {
        let mut state = self.lock();
        let floor = state.virtual_time;
        if state.running < RUNNING && state.waiting.is_empty() {
            return Ok(self.start(&mut state, key));
        }
        if state.waiting.len() >= MAX_WAITING {
            return Err(busy(format!(
                "the stage is opening other turns, and {MAX_WAITING} requests wait"
            )));
        }
        if state.waiting.iter().filter(|w| w.key == key).count() >= MAX_WAITING_PER_KEY {
            return Err(busy(format!(
                "{MAX_WAITING_PER_KEY} requests of this client key wait already"
            )));
        }
        let entry = state.used.entry(key).or_insert(floor);
        if *entry < floor {
            *entry = floor;
        }
        let ticket = state.next_ticket;
        state.next_ticket += 1;
        state.waiting.push(Waiter { ticket, key });
        let deadline = Instant::now() + wait;
        loop {
            if state.running < RUNNING && state.next() == Some(ticket) {
                state.leave(ticket);
                return Ok(self.start(&mut state, key));
            }
            let left = deadline.saturating_duration_since(Instant::now());
            if left.is_zero() {
                state.leave(ticket);
                state.advance_virtual_time();
                // another waiter may be next now
                self.changed.notify_all();
                return Err(busy(format!(
                    "the stage was opening other turns for {} s",
                    wait.as_secs_f64()
                )));
            }
            state = self
                .changed
                .wait_timeout(state, left)
                .unwrap_or_else(PoisonError::into_inner)
                .0;
        }
    }

    fn start(&self, state: &mut QueueState, key: QueueKey) -> Slot<'_> {
        let floor = state.virtual_time;
        let entry = state.used.entry(key).or_insert(floor);
        if *entry < floor {
            *entry = floor;
        }
        state.running += 1;
        state.running_keys.push(key);
        Slot {
            queue: self,
            key,
            started: Instant::now(),
        }
    }

    #[cfg(test)]
    pub(super) fn waiting(&self) -> usize {
        self.lock().waiting.len()
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;
    use std::sync::mpsc;

    use super::*;

    const A: QueueKey = Some([1; 32]);
    const B: QueueKey = Some([2; 32]);

    fn is_busy(result: &anyhow::Result<Slot<'_>>) -> bool {
        result
            .as_ref()
            .err()
            .is_some_and(|e| e.downcast_ref::<Busy>().is_some())
    }

    /// Waits until `n` requests wait in `queue`.
    fn until_waiting(queue: &OpeningQueue, n: usize) {
        let deadline = Instant::now() + Duration::from_secs(30);
        while queue.waiting() != n {
            assert!(
                Instant::now() < deadline,
                "{} wait, not {n}",
                queue.waiting()
            );
            std::thread::yield_now();
        }
    }

    // One key's flood waits behind no more than its share, and the
    // challenge of another key goes before the flood's next request.
    #[test]
    fn a_key_that_floods_the_stage_does_not_starve_another_key() {
        let queue = Arc::new(OpeningQueue::default());
        let running = queue.enter(A).unwrap();
        let (order, finished) = mpsc::channel();
        let waiter = |key: QueueKey, name: &'static str| {
            let (queue, order) = (queue.clone(), order.clone());
            std::thread::spawn(move || {
                let slot = queue.enter_within(key, Duration::from_secs(60));
                order.send((name, slot.is_ok())).unwrap();
            })
        };
        let flood = [waiter(A, "a1"), waiter(A, "a2")];
        until_waiting(&queue, 2);
        // past its share, the flood is turned away at once
        assert!(is_busy(&queue.enter_within(A, Duration::from_secs(60))));
        let other = waiter(B, "b");
        until_waiting(&queue, 3);
        drop(running);
        for thread in flood.into_iter().chain([other]) {
            thread.join().unwrap();
        }
        let order: Vec<_> = finished.try_iter().collect();
        assert_eq!(order[0], ("b", true), "{order:?}");
        assert!(order.iter().all(|(_, ok)| *ok), "{order:?}");
    }

    // The queue is bounded in all, and a request that waits too long is
    // turned away; a turned-away request leaves no trace.
    #[test]
    fn a_full_queue_and_a_long_wait_answer_busy() {
        let queue = Arc::new(OpeningQueue::default());
        let running = queue.enter(None).unwrap();
        let threads: Vec<_> = (0..MAX_WAITING)
            .map(|i| {
                let queue = queue.clone();
                std::thread::spawn(move || {
                    let key = Some([u8::try_from(i).unwrap() + 10; 32]);
                    queue
                        .enter_within(key, Duration::from_secs(60))
                        .map(|_| ())
                        .is_ok()
                })
            })
            .collect();
        until_waiting(&queue, MAX_WAITING);
        let error = queue.enter(B).err().unwrap();
        let busy = error.downcast_ref::<Busy>().unwrap();
        assert_eq!(busy.retry_after, RETRY_AFTER);
        drop(running);
        assert!(threads.into_iter().all(|t| t.join().unwrap()));
        let running = queue.enter(A).unwrap();
        assert!(is_busy(&queue.enter_within(B, Duration::ZERO)));
        assert_eq!(queue.waiting(), 0);
        drop(running);
        assert!(queue.enter(B).is_ok());
    }

    #[test]
    fn overlapping_distinct_keys_do_not_grow_used_unboundedly() {
        // Deterministic baton-pass: next waiter always arrives before current drops
        let queue = Arc::new(OpeningQueue::default());
        let (tx, rx) = mpsc::channel();
        let mut first = Some(queue.enter(Some([0; 32])).unwrap());
        let mut release: Option<mpsc::Sender<()>> = None;
        let mut handles = Vec::new();
        for i in 1u32..=150 {
            let mut raw = [0u8; 32];
            raw[..4].copy_from_slice(&i.to_le_bytes());
            let key = Some(raw);
            let q = queue.clone();
            let entered = tx.clone();
            let (rel_tx, rel_rx) = mpsc::channel();
            handles.push(std::thread::spawn(move || {
                let _slot = q.enter_within(key, Duration::from_secs(60)).unwrap();
                entered.send(()).unwrap();
                let _ = rel_rx.recv();
            }));
            until_waiting(&queue, 1);
            if let Some(slot) = first.take() {
                drop(slot);
            } else if let Some(prev) = release.take() {
                prev.send(()).unwrap();
            }
            rx.recv().unwrap();
            release = Some(rel_tx);
            let used_len = queue.lock().used.len();
            assert!(
                used_len <= MAX_RETAINED_IDLE_KEYS + MAX_WAITING + RUNNING,
                "used map grew to {used_len} at step {i}"
            );
        }
        if let Some(prev) = release.take() {
            prev.send(()).unwrap();
        }
        for h in handles {
            h.join().unwrap();
        }
        assert_eq!(queue.lock().used.len(), 0);
    }
}
