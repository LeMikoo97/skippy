//! The request thread dispatches local iterations serially. Downstream frames
//! can still be in flight, so authorization follows the total sent, including
//! local activation hits and every position of speculative windows.

use std::{cell::Cell, sync::Arc};

use skippy_inference_api::{
    CancellationToken, InferenceError, InferenceErrorKind, InferenceResult,
};

use super::generation::InferenceGenerationIds;
use crate::stage_coordinator::{CoordinatedAttempt, StageCoordinator, StageOutcome};
use crate::stage_session::{StageAttempt, StageReservation, StageSession, StageWork};

pub(super) const STAGE_AUTHORIZATION_FAILED: &str = "stage_authorization_failed";

// The host's error can contain private authorization or transport details.
// Leave diagnostics to the host and expose a stable error to HTTP clients.
fn authorization_error(_: anyhow::Error) -> InferenceError {
    InferenceError::backend("split stage authorization failed")
        .with_code(STAGE_AUTHORIZATION_FAILED)
}

#[derive(Default)]
pub(super) struct StageExecution {
    attempt: Option<Box<dyn CoordinatedAttempt>>,
    session: Option<Arc<StageSession>>,
    cancellation: Option<CancellationToken>,
    positions: Cell<u64>,
    outcome: Option<StageOutcome>,
}

impl StageExecution {
    pub(super) fn begin(
        coordinator: Option<&dyn StageCoordinator>,
        ids: &InferenceGenerationIds,
        cancellation: Option<&CancellationToken>,
    ) -> InferenceResult<Self> {
        let Some(coordinator) = coordinator else {
            return Ok(Self::default());
        };
        let attempt = coordinator
            .begin(
                StageAttempt {
                    request_id: ids.request_id,
                    session_id: ids.session_id,
                },
                ids.frontend_request_id,
            )
            .map_err(authorization_error)?;
        let mut execution = Self {
            attempt: Some(attempt),
            session: None,
            cancellation: cancellation.cloned(),
            positions: Cell::new(0),
            outcome: None,
        };
        // Install the drop guard before opening the chain. A partial admission
        // must be closed even when the very first authorization is refused.
        execution.session = execution.authorize(0)?;
        Ok(execution)
    }

    fn cancelled(&self) -> bool {
        self.cancellation
            .as_ref()
            .is_some_and(CancellationToken::is_cancelled)
    }

    fn authorize(&self, positions: u64) -> InferenceResult<Option<Arc<StageSession>>> {
        let Some(attempt) = &self.attempt else {
            return Ok(None);
        };
        if self.cancelled() {
            return Err(InferenceError::cancelled("stage request cancelled"));
        }
        let session = attempt.authorize(positions).map_err(authorization_error)?;
        // An extension can wait for several peers. Do not submit more work if
        // the client disconnected while the chain was granting it.
        if self.cancelled() {
            return Err(InferenceError::cancelled("stage request cancelled"));
        }
        Ok(Some(session))
    }

    /// Cached predictions need an open grant even when no positions run.
    /// The coordinator extends the same allowance throughout this attempt.
    pub(super) fn ensure_cached_admission(&self) -> InferenceResult<()> {
        if self.cancelled() {
            return Err(InferenceError::cancelled("stage request cancelled"));
        }
        if let Some(session) = &self.session {
            session.ensure_admitted().map_err(authorization_error)?;
        }
        Ok(())
    }

    /// Reserve before enqueue. Batched work transfers the guard to the
    /// scheduler, which knows which requests completed before a batch error.
    pub(super) fn reserve(&self, work: StageWork) -> InferenceResult<StageStep<'_>> {
        let next = self
            .positions
            .get()
            .checked_add(work.positions())
            .ok_or_else(|| InferenceError::backend("stage work position count overflow"))?;
        let reservation = self
            .authorize(next)?
            .map(|session| session.reserve(work))
            .transpose()
            .map_err(authorization_error)?;
        Ok(StageStep {
            positions: &self.positions,
            next,
            reservation,
        })
    }

    pub(super) fn record_result<T>(&mut self, result: &InferenceResult<T>) {
        self.outcome = Some(match result {
            Ok(_) => StageOutcome::Completed,
            Err(error) if error.kind() == InferenceErrorKind::Cancelled => StageOutcome::Cancelled,
            Err(_) => StageOutcome::Failed,
        });
    }
}

impl Drop for StageExecution {
    fn drop(&mut self) {
        if let Some(attempt) = &self.attempt {
            attempt.finish(if self.cancelled() {
                StageOutcome::Cancelled
            } else {
                self.outcome.unwrap_or(StageOutcome::Failed)
            });
        }
    }
}

/// An unsuccessful speculative cache probe or a failed local enqueue drops
/// this guard without advancing the cumulative dispatch count.
#[must_use]
pub(super) struct StageStep<'a> {
    positions: &'a Cell<u64>,
    next: u64,
    reservation: Option<StageReservation>,
}

impl StageStep<'_> {
    /// The scheduler settles local usage even on partial failure. Only a
    /// successful reply lets the caller dispatch the next step.
    pub(super) fn run_batched<T>(
        self,
        run: impl FnOnce(Option<StageReservation>) -> InferenceResult<T>,
    ) -> InferenceResult<T> {
        let output = run(self.reservation)?;
        self.positions.set(self.next);
        Ok(output)
    }

    pub(super) fn complete(self) {
        self.positions.set(self.next);
        if let Some(reservation) = self.reservation {
            reservation.complete();
        }
    }

    pub(super) fn forward_cached(self) {
        self.positions.set(self.next);
    }
}
