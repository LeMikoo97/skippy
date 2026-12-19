//! Recorder and durable-spill channel ownership; close both before joining workers.
use std::sync::Condvar;
use std::time::{Duration, Instant};

use super::*;

/// Longest drop waits for queued records and durable spills to finish when
/// the stage stopped without publishing a shutdown deadline, as it does when
/// no shutdown flush is configured. A write still running at the deadline is
/// left to its worker thread, which owns the L3 handle, payloads and pack
/// path it uses: dropping the `JoinHandle` detaches the thread instead of
/// releasing those resources. The bound keeps a drain alone inside the
/// harness stop grace.
const DRAIN_TIMEOUT: Duration = Duration::from_secs(5);

#[derive(Debug, Default)]
pub(super) struct WorkerCompletion {
    remaining: Mutex<usize>,
    finished: Condvar,
}

pub(super) struct WorkerCompletionGuard(Arc<WorkerCompletion>);

impl Drop for WorkerCompletionGuard {
    fn drop(&mut self) {
        let mut remaining = self
            .0
            .remaining
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        *remaining = remaining.saturating_sub(1);
        if *remaining == 0 {
            self.0.finished.notify_all();
        }
    }
}

impl WorkerCompletion {
    pub(super) fn register(self: &Arc<Self>) -> WorkerCompletionGuard {
        let mut remaining = self
            .remaining
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        *remaining += 1;
        WorkerCompletionGuard(Arc::clone(self))
    }

    fn wait_all(&self, timeout: Duration) -> bool {
        let guard = self
            .remaining
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let (guard, _) = self
            .finished
            .wait_timeout_while(guard, timeout, |remaining| *remaining > 0)
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        *guard == 0
    }
}

#[derive(Debug)]
pub(crate) struct ExactStateRecordWorker {
    sender: Mutex<Option<SyncSender<PendingExactStateRecord>>>,
    tasks: Mutex<Vec<JoinHandle<()>>>,
    completion: Arc<WorkerCompletion>,
    pub(super) durable_sender: Mutex<Option<config::durable_spill::DurableSpillSender>>,
    /// The deadline of the stop in progress, shared with the stage: the
    /// scheduler sets it when its shutdown flush begins, and the drain then
    /// waits for what remains of it rather than for a bound of its own.
    shutdown_deadline: Arc<Mutex<Option<Instant>>>,
    drain_timeout: Duration,
}

impl ExactStateRecordWorker {
    pub(super) fn new(
        sender: SyncSender<PendingExactStateRecord>,
        record_task: JoinHandle<()>,
        durable_task: Option<JoinHandle<()>>,
        durable_sender: Option<config::durable_spill::DurableSpillSender>,
        shutdown_deadline: Arc<Mutex<Option<Instant>>>,
        completion: Arc<WorkerCompletion>,
    ) -> Self {
        let mut tasks = vec![record_task];
        tasks.extend(durable_task);
        Self {
            sender: Mutex::new(Some(sender)),
            tasks: Mutex::new(tasks),
            completion,
            durable_sender: Mutex::new(durable_sender),
            shutdown_deadline,
            drain_timeout: DRAIN_TIMEOUT,
        }
    }

    #[cfg(test)]
    pub(super) fn with_drain_timeout(mut self, timeout: Duration) -> Self {
        self.drain_timeout = timeout;
        self
    }

    pub(super) fn with_sender<T>(
        &self,
        use_sender: impl FnOnce(Option<&SyncSender<PendingExactStateRecord>>) -> T,
    ) -> T {
        let sender = self
            .sender
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        use_sender(sender.as_ref())
    }
}

impl Drop for ExactStateRecordWorker {
    fn drop(&mut self) {
        self.sender
            .get_mut()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .take();
        self.durable_sender
            .get_mut()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .take();
        let tasks = std::mem::take(
            &mut *self
                .tasks
                .get_mut()
                .unwrap_or_else(std::sync::PoisonError::into_inner),
        );
        // A stop that published its deadline leaves the drain what remains of
        // it, nothing once it passed: the flush's captures and their drain
        // share one budget. A stop without one is bounded by the drain's own
        // timeout.
        let budget = self
            .shutdown_deadline
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .map_or(self.drain_timeout, |deadline| {
                deadline.saturating_duration_since(Instant::now())
            });
        let remaining = drain_tasks(tasks, &self.completion, budget);
        if !remaining.is_empty() {
            tracing::warn!(
                workers = remaining.len(),
                timeout = ?budget,
                "shutdown drain deadline reached; unfinished cache writes remain on their worker threads"
            );
        }
    }
}

/// Wait up to `timeout` for `tasks` to finish, returning the tasks still
/// running at the deadline. Dropping the returned handles detaches them.
fn drain_tasks(
    tasks: Vec<JoinHandle<()>>,
    completion: &WorkerCompletion,
    timeout: Duration,
) -> Vec<JoinHandle<()>> {
    if completion.wait_all(timeout) {
        for task in tasks {
            let _ = task.join();
        }
        return Vec::new();
    }
    let mut running = Vec::with_capacity(tasks.len());
    for task in tasks {
        if task.is_finished() {
            let _ = task.join();
        } else {
            running.push(task);
        }
    }
    running
}
