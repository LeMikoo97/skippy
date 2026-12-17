//! Host coordination for a split generation, called on the stage-zero request
//! thread, outside the scheduler and runtime lock.

use std::sync::Arc;

use anyhow::Result;

use crate::stage_session::{StageAttempt, StageSession};

/// Opens one attempt for the loaded stage chain. The wire identity is scoped to
/// the current load. The optional frontend ID only correlates the HTTP request.
pub trait StageCoordinator: Send + Sync {
    fn begin(
        &self,
        attempt: StageAttempt,
        frontend_request_id: Option<[u8; 16]>,
    ) -> Result<Box<dyn CoordinatedAttempt>>;
}

/// Host-owned authorization for one execution of a request across the chain.
pub trait CoordinatedAttempt: Send + Sync {
    /// Return the same local allowance after all participating stages have
    /// accepted at least this cumulative number of positions. The first call
    /// requests zero, before any control frame. Cache hits can leave unused
    /// capacity on individual stages. Errors stop dispatch.
    fn authorize(&self, total_positions: u64) -> Result<Arc<StageSession>>;

    /// Called exactly once after a successful begin, including failed initial
    /// authorization and early returns. All local reservations have settled.
    fn finish(&self, outcome: StageOutcome);
}

/// Terminal outcome of a split attempt, independent of how many positions ran.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum StageOutcome {
    Completed,
    Cancelled,
    Failed,
}
