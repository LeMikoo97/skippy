//! Per-attempt limits for a single stage. The embedding host admits attempts,
//! verifies updates and decides what to do with the final usage. This module
//! only accounts for target-model positions, never prices or generated text.

use std::sync::{Arc, Mutex, MutexGuard};

use anyhow::{Result, ensure};
use tokio::sync::Notify;

/// The two IDs already carried by a stage frame. Their scope is one loaded
/// stage in a specific topology run. They are not credentials.
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub struct StageAttempt {
    pub request_id: u64,
    pub session_id: u64,
}

/// A host-owned registry scoped to one stage load. Resolve only attempts whose
/// buyer, model revision, attempt and assigned layers the host has authorized.
/// Unknown attempts must fail. A lookup runs on the connection worker and
/// should only access local state.
pub trait StageSessions: Send + Sync {
    fn session(&self, attempt: StageAttempt) -> Result<Arc<StageSession>>;
}

/// Target positions submitted for one local operation. Verification includes
/// rejected proposals. Cached positions skipped by the runtime cost no work.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum StageWork {
    Prefill(u64),
    Decode(u64),
    Verify(u64),
}

impl StageWork {
    pub fn positions(self) -> u64 {
        match self {
            Self::Prefill(count) | Self::Decode(count) | Self::Verify(count) => count,
        }
    }
}

/// Successful local execution, independent of downstream delivery. A nonzero
/// reservation means that queued or in-flight work still has to settle.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct StageUsage {
    pub prefill: u64,
    pub decode: u64,
    pub verify: u64,
    pub reserved: u64,
}

#[derive(Debug)]
struct Allowance {
    limit: u64,
    closed: bool,
    usage: StageUsage,
}

/// One authorization shared by every connection and scheduler lane executing
/// this attempt. No lock is held over inference or a host callback.
#[derive(Debug)]
pub struct StageSession {
    state: Mutex<Allowance>,
    drained: Notify,
}

impl StageSession {
    /// Zero permits admission and control traffic only.
    pub fn new(limit: u64) -> Self {
        Self {
            state: Mutex::new(Allowance {
                limit,
                closed: false,
                usage: StageUsage::default(),
            }),
            drained: Notify::new(),
        }
    }

    fn state(&self) -> MutexGuard<'_, Allowance> {
        self.state.lock().expect("stage allowance lock poisoned")
    }

    /// A cache hit needs an open grant but consumes no positions. Recheck
    /// closure and the remaining balance in `reserve` if work is necessary.
    pub(crate) fn ensure_admitted(&self) -> Result<()> {
        let state = self.state();
        ensure!(!state.closed, "stage session is closed");
        ensure!(state.limit > 0, "stage session is awaiting authorization");
        Ok(())
    }

    /// A cumulative ceiling, not an increment. Duplicate and out-of-order
    /// grants cannot add credit or invalidate a newer grant.
    pub fn extend(&self, limit: u64) -> Result<()> {
        let mut state = self.state();
        ensure!(!state.closed, "stage session is closed");
        state.limit = state.limit.max(limit);
        Ok(())
    }

    /// Reserve before scheduler submission. Failed submission or execution
    /// releases the reservation when its guard is dropped.
    pub fn reserve(self: &Arc<Self>, work: StageWork) -> Result<StageReservation> {
        let mut state = self.state();
        ensure!(!state.closed, "stage session is closed");
        let count = work.positions();
        ensure!(count > 0, "stage work must include at least one position");
        // Each completed position was first reserved under the same lock.
        // Subtract from the ceiling to avoid overflow at u64::MAX.
        let usage = state.usage;
        let available = state.limit - usage.prefill - usage.decode - usage.verify - usage.reserved;
        ensure!(count <= available, "stage work limit exceeded");
        state.usage.reserved += count;
        Ok(StageReservation {
            session: Arc::clone(self),
            work,
            completed: false,
        })
    }

    /// Reject further work and extensions. Already reserved operations can
    /// finish. Once reserved reaches zero the snapshot is final.
    pub fn close(&self) -> StageUsage {
        let mut state = self.state();
        state.closed = true;
        let usage = state.usage;
        drop(state);
        if usage.reserved == 0 {
            self.drained.notify_waiters();
        }
        usage
    }

    /// Wait for close and settlement of every reservation, including those
    /// held by other scheduler lanes when a caller cancelled the attempt.
    pub async fn drained(&self) -> StageUsage {
        loop {
            // Register before checking the predicate to avoid losing a wakeup
            // if the final guard settles between the check and the await.
            let notified = self.drained.notified();
            {
                let state = self.state();
                if state.closed && state.usage.reserved == 0 {
                    return state.usage;
                }
            }
            notified.await;
        }
    }

    pub fn usage(&self) -> StageUsage {
        self.state().usage
    }
}

/// A single operation. Keep this alive through scheduler completion, then
/// call [`Self::complete`] before forwarding the result to the next stage.
#[must_use = "dropping a reservation without completing it returns the work allowance"]
#[derive(Debug)]
pub struct StageReservation {
    session: Arc<StageSession>,
    work: StageWork,
    completed: bool,
}

impl StageReservation {
    /// Consume this guard exactly once at the local completion boundary.
    pub fn complete(mut self) {
        self.completed = true;
    }
}

impl Drop for StageReservation {
    fn drop(&mut self) {
        let mut state = self.session.state();
        let usage = &mut state.usage;
        usage.reserved -= self.work.positions();
        if self.completed {
            match self.work {
                StageWork::Prefill(n) => usage.prefill += n,
                StageWork::Decode(n) => usage.decode += n,
                StageWork::Verify(n) => usage.verify += n,
            }
        }
        if state.closed && state.usage.reserved == 0 {
            drop(state);
            self.session.drained.notify_waiters();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn grants_are_absolute_and_pending_work_counts_against_the_limit() -> Result<()> {
        let session = Arc::new(StageSession::new(0));
        assert!(session.reserve(StageWork::Decode(1)).is_err());
        session.extend(7)?;
        let prefill = session.reserve(StageWork::Prefill(5))?;
        let rejected = session.reserve(StageWork::Verify(2))?;
        session.extend(7)?;
        assert!(session.reserve(StageWork::Decode(1)).is_err());
        drop(rejected);
        prefill.complete();
        session.extend(9)?;
        session.extend(6)?;
        session.reserve(StageWork::Verify(3))?.complete();
        session.reserve(StageWork::Decode(1))?.complete();
        assert!(session.reserve(StageWork::Decode(1)).is_err());
        assert_eq!(
            session.close(),
            StageUsage {
                prefill: 5,
                decode: 1,
                verify: 3,
                reserved: 0,
            }
        );
        Ok(())
    }

    #[test]
    fn close_rejects_new_work_and_drains_existing_operations() -> Result<()> {
        let session = Arc::new(StageSession::new(20));
        let failed = session.reserve(StageWork::Prefill(3))?;
        let still_running = session.reserve(StageWork::Decode(1))?;
        assert_eq!(session.close().reserved, 4);
        assert!(session.extend(30).is_err());
        assert!(session.reserve(StageWork::Decode(1)).is_err());
        drop(failed);
        assert_eq!(session.usage().reserved, 1);
        still_running.complete();
        assert_eq!(
            session.close(),
            StageUsage {
                decode: 1,
                ..Default::default()
            }
        );
        Ok(())
    }

    #[test]
    fn concurrent_lanes_cannot_spend_the_same_position() {
        let session = Arc::new(StageSession::new(1));
        let start = std::sync::Barrier::new(2);
        std::thread::scope(|scope| {
            let reserve = || {
                start.wait();
                session.reserve(StageWork::Decode(1))
            };
            let other = scope.spawn(reserve);
            let first = reserve();
            let second = other.join().unwrap();
            assert_ne!(first.is_ok(), second.is_ok());
            first.or(second).unwrap().complete();
        });
        assert_eq!(session.usage().decode, 1);
    }

    #[tokio::test]
    async fn drain_waits_for_close_and_for_cancelled_work_to_settle() -> Result<()> {
        let session = Arc::new(StageSession::new(4));
        let mut waiting = std::pin::pin!(session.drained());
        assert!(futures_util::poll!(&mut waiting).is_pending());
        let completed = session.reserve(StageWork::Verify(3))?;
        let cancelled = session.reserve(StageWork::Decode(1))?;
        session.close();
        completed.complete();
        assert!(futures_util::poll!(&mut waiting).is_pending());
        drop(cancelled);
        let usage = waiting.await;
        assert_eq!(
            usage,
            StageUsage {
                verify: 3,
                ..Default::default()
            }
        );
        assert_eq!(session.drained().await, usage);
        Ok(())
    }

    #[test]
    fn maximum_grant_cannot_wrap_available_work() -> Result<()> {
        let session = Arc::new(StageSession::new(u64::MAX));
        session
            .reserve(StageWork::Prefill(u64::MAX - 1))?
            .complete();
        let last = session.reserve(StageWork::Decode(1))?;
        assert!(session.reserve(StageWork::Verify(u64::MAX)).is_err());
        last.complete();
        assert!(session.reserve(StageWork::Decode(1)).is_err());
        Ok(())
    }
}
