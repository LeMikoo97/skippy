//! Conversion and stateful Core ML execution for paired DFlash drafts.

#[cfg(feature = "conversion")]
pub mod conversion;
pub(crate) mod gguf_rows;
pub mod profile;
mod types;

#[cfg(target_os = "macos")]
mod runtime;

pub use crate::{AnePoolConfig, AnePoolPolicy, AneRunnerPoolCapacity, AppleSiliconChipClass};
pub use gguf_rows::{GgufOutputHeadProjector, OutputHeadProjector};
#[cfg(all(target_os = "macos", feature = "conversion"))]
pub use runtime::PairedGguf;
#[cfg(all(target_os = "macos", feature = "ane-scheduler"))]
pub use runtime::schedule_ane_grant;
#[cfg(target_os = "macos")]
pub use runtime::{
    AneBodyOutcome, AneBodyProposal, AneCancelledBeforeMutation, AneDraft, AneProposal,
    BatchedBodyRequest, CancellationToken as AneCancellationToken, PendingAneOutput,
    PendingAneProposal,
};
pub use types::{AtomicLaneGeneration, BucketRows, ContextSize, LaneGeneration};
