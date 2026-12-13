//! How a caller hands a command to the scheduler worker when its bounded
//! command queue has no room: new work is refused so the client can retry,
//! while work a request is already part way through waits for room.

use super::*;

/// How often a waiting command retries a full queue. Short beside a decode
/// step, so a waiting command lands within a millisecond of the worker taking
/// one off the queue.
const QUEUE_ROOM_POLL_INTERVAL: Duration = Duration::from_millis(1);

/// What a command does when the scheduler's command queue is full.
#[derive(Clone, Copy)]
pub(super) enum WhenQueueFull<'a> {
    /// Refuse with "generation queue is full". For new work, which the client
    /// can retry, and for best-effort work that may be queued from the worker
    /// thread itself, where waiting for the worker would never end.
    Refuse,
    /// Wait for room until the deadline passes or the request is cancelled.
    /// For work of a request that holds a lane and may already have streamed
    /// tokens. Its caller then waits for the result on another thread than
    /// the worker, so the worker keeps draining the queue. Queued from the
    /// worker itself, which is the only thread that makes room, it is refused
    /// instead.
    Wait {
        deadline: Option<Instant>,
        cancellation: Option<&'a skippy_inference_api::CancellationToken>,
    },
}

impl IterationScheduler {
    pub(super) fn enqueue_command(
        &self,
        mut command: SchedulerCommand,
        when_full: WhenQueueFull<'_>,
    ) -> InferenceResult<()> {
        loop {
            match self.shared.commands.try_send(command) {
                Ok(()) => return Ok(()),
                Err(std_mpsc::TrySendError::Disconnected(_)) => {
                    return Err(InferenceError::backend("iteration scheduler stopped"));
                }
                Err(std_mpsc::TrySendError::Full(returned)) => match when_full {
                    WhenQueueFull::Refuse => return Err(generation_queue_full_error()),
                    WhenQueueFull::Wait { .. } if self.on_worker_thread() => {
                        return Err(generation_queue_full_error());
                    }
                    WhenQueueFull::Wait {
                        deadline,
                        cancellation,
                    } => {
                        ensure_direct_iteration_active(deadline, cancellation)?;
                        command = returned;
                        thread::sleep(QUEUE_ROOM_POLL_INTERVAL);
                    }
                },
            }
        }
    }

    /// Whether the calling thread is this scheduler's worker.
    fn on_worker_thread(&self) -> bool {
        self.shared
            .worker
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .as_ref()
            .is_some_and(|worker| worker.thread().id() == thread::current().id())
    }
}
