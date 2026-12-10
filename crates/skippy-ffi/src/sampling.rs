//! Ergonomic aliases for the generated sampling ABI types.

use crate::bindings;

pub const MAX_SAMPLERS: usize = bindings::skippy::SKIPPY_MAX_SAMPLERS as usize;
pub const MAX_DRY_SEQUENCE_BREAKERS: usize =
    bindings::skippy::SKIPPY_MAX_DRY_SEQUENCE_BREAKERS as usize;
pub const MAX_DRY_SEQUENCE_BREAKER_BYTES: usize =
    bindings::skippy::SKIPPY_MAX_DRY_SEQUENCE_BREAKER_BYTES as usize;

pub type SamplingConfig = bindings::skippy::skippy_sampling_config;

/// Record each sampled token's log-probability and top alternatives.
pub const SAMPLING_FLAG_LOGPROBS: u32 = bindings::skippy::SKIPPY_SAMPLING_FLAG_LOGPROBS;

/// Draw each sampled token with a uniform derived from the seed and the
/// token's position, so a receipt's client can replay the draw.
pub const SAMPLING_FLAG_INDEXED_DRAW: u32 = bindings::skippy::SKIPPY_SAMPLING_FLAG_INDEXED_DRAW;

pub const NATIVE_MTP_MAX_DRAFT_TOKENS: usize =
    bindings::skippy::SKIPPY_NATIVE_MTP_MAX_DRAFT_TOKENS as usize;

pub type NativeMtpDraft = bindings::skippy::skippy_native_mtp_draft;

#[allow(clippy::derivable_impls)]
impl Default for NativeMtpDraft {
    fn default() -> Self {
        Self {
            version: 0,
            available: false,
            token_count: 0,
            token_ids: [0; NATIVE_MTP_MAX_DRAFT_TOKENS],
            proposal_compute_us: 0,
        }
    }
}
