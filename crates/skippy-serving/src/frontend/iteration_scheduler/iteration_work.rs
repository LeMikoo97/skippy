//! What a direct iteration does. The chunks of one prompt carry the place the
//! prompt took when it began, so a batch policy can still order two prompts
//! while one of them is between chunks and has nothing queued.

use skippy_runtime::IterationBatchPhase;
use skippy_scheduler::step_plan::PrefixKey;
use std::num::{NonZeroU32, NonZeroUsize};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Instant;

static NEXT_PROMPT: AtomicU64 = AtomicU64::new(0);

/// A prompt's place in the order prompts began in. Taken once per prompt;
/// no two are equal.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) struct PromptStart(u64);

impl PromptStart {
    /// A place after every one taken before it.
    pub(crate) fn next() -> Self {
        Self(NEXT_PROMPT.fetch_add(1, Ordering::Relaxed))
    }

    pub(crate) const fn order(self) -> u64 {
        self.0
    }

    #[cfg(test)]
    pub(super) fn nth(place: u64) -> Self {
        Self(place)
    }
}

/// A shared-prefix checkpoint boundary and its prefix identity.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct CheckpointTarget {
    pub(crate) boundary: usize,
    pub(crate) key: PrefixKey,
}

/// Deterministic 64-bit FNV-1a key derived from a checkpoint `page_id`.
pub(crate) fn prefix_key_of(page_id: &str) -> PrefixKey {
    let hash = page_id
        .as_bytes()
        .iter()
        .fold(0xcbf2_9ce4_8422_2325_u64, |hash, &byte| {
            (hash ^ u64::from(byte)).wrapping_mul(0x0000_0100_0000_01b3)
        });
    PrefixKey(hash)
}

/// Per-iteration metadata the step planner reads when building a `StepView`.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct StepRequestMeta {
    /// Prompt tokens already in this session's state before this offer.
    pub(crate) done_tokens: usize,
    /// Total prompt tokens left to prefill (this offer included), for prompt offers.
    pub(crate) remaining_prompt_tokens: Option<usize>,
    /// When this prompt began prefilling.
    pub(crate) prompt_started_at: Option<Instant>,
    /// Whether the step planner may execute a grid-aligned prefix of this offer.
    pub(crate) splittable: bool,
    /// Tokens past `done_tokens` to the next checkpoint boundary, if any.
    pub(crate) next_checkpoint: Option<NonZeroUsize>,
    /// Shared prefix identity for the active checkpoint or restored prefix.
    pub(crate) prefix_key: Option<PrefixKey>,
    /// Prompt tokens already restored or captured for this session's prefix.
    pub(crate) restored_prefix_tokens: usize,
    /// Output tokens produced so far, for generating rows.
    pub(crate) produced_tokens: u32,
    /// Current context length of this session, for generating rows.
    pub(crate) context_tokens: usize,
    /// Configured `max_tokens` bound, when non-zero.
    pub(crate) output_bound: Option<NonZeroU32>,
}

/// A chunk of a prompt, or a generated token.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum IterationWork {
    Prompt(PromptStart),
    Generation,
}

impl IterationWork {
    /// The work of an iteration that is all of it: a prefill is a whole
    /// prompt, beginning now.
    #[cfg(test)]
    pub(crate) fn unchunked(phase: IterationBatchPhase) -> Self {
        match phase {
            IterationBatchPhase::Prefill => Self::Prompt(PromptStart::next()),
            IterationBatchPhase::Decode => Self::Generation,
        }
    }

    pub(crate) const fn phase(self) -> IterationBatchPhase {
        match self {
            Self::Prompt(_) => IterationBatchPhase::Prefill,
            Self::Generation => IterationBatchPhase::Decode,
        }
    }

    pub(crate) const fn prompt_start(self) -> Option<PromptStart> {
        match self {
            Self::Prompt(start) => Some(start),
            Self::Generation => None,
        }
    }
}
