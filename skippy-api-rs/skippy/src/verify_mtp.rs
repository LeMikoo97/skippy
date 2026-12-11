//! Pure-core verify checkpoint/ledger management and native MTP sidecar wrappers.
//!
//! Pure-core types ([`VerifyCheckpoint`], [`VerifyCheckpointPool`], [`VerifyWindowLedger`],
//! [`MtpPrefixState`], [`MtpSyncPlan`], [`MtpProposePlan`], and [`find_mtp_input_embedding_slice`])
//! operate in both native and `SKIPPY_SYS_CORE_ONLY=1` builds.
//!
//! Native `llama/verify_window` and `llama/mtp` operations (`StagedSession` verify/trim/retire
//! methods, [`MtpScratch`], [`MtpDrafter`], [`borrowed_trim_sequence`], and the NextN helpers)
//! return `Unsupported` when built with `SKIPPY_SYS_CORE_ONLY=1`.

use std::ffi::c_void;
use std::fmt;
use std::pin::Pin;

use skippy_sys as sys;
use sys::cxx::UniquePtr;

use crate::execution::{
    ActivationFrameDescriptor, ChatSampler, activation_frame_desc_from_sys, activation_frame_desc_to_sys,
    session_logprobs_from_sys,
};
use crate::state::{StateError, state_result};
use crate::{
    SessionState, StagedSession, Token, TokenLogprobs, TokenSignal, VerifyRollbackCounts, token_signal_from_sys,
    tokens_as_native, tokens_from_native, tokens_into_native, tokens_slice_from_native,
};

/// Maximum speculative tokens returned per native MTP draft proposal (`skippy::kMtpMaxDraftTokens`).
pub const MTP_MAX_DRAFT_TOKENS: usize = 8;

/// Maximum recent pre-norm target hidden rows retained by [`MtpPrefixState`].
pub const MTP_RECENT_HIDDEN_ROW_LIMIT: usize = 16;

/// Version tag stamped on native MTP draft proposals.
pub const MTP_DRAFT_VERSION: u32 = 1;

/// Default active checkpoint slot bound (`skippy::VerifyCheckpointPoolLimits`).
pub const VERIFY_CHECKPOINT_MAX_ACTIVE: usize = 64;

/// Default free-list pool depth (`skippy::VerifyCheckpointPoolLimits`).
pub const VERIFY_CHECKPOINT_MAX_POOL_DEPTH: usize = 2;

/// Activation part identity matching `SKIPPY_MTP_INPUT_EMBEDDING_IDENTITY` across stages.
pub fn mtp_input_embedding_identity() -> [u8; 32] {
    sys::mtp_input_embedding_identity()
}

// ---------------------------------------------------------------------------
// VerifyCheckpoint, VerifyCheckpointPool & VerifyWindowLedger (pure skippy_core)
// ---------------------------------------------------------------------------

/// Typed failure returned by pure-core verify-window, checkpoint, and ledger operations.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, thiserror::Error)]
pub enum VerifyWindowError {
    #[error("verify window must be non-empty")]
    EmptyWindow,
    #[error("verify window position overflow")]
    PositionOverflow,
    #[error("verify checkpoint pool or active limit exceeded")]
    DepthExceeded,
    #[error("matching verify checkpoint was not found")]
    CheckpointNotFound,
    #[error("cannot trim past active in-place verify window anchor")]
    TrimPastInPlaceAnchor,
    #[error("verify checkpoint requires a non-empty state snapshot")]
    MissingSnapshot,
    #[error("verify checkpoint rollback target or state offset is out of range")]
    RollbackPastStart,
    #[error("verify checkpoint allocation failed")]
    OutOfMemory,
    #[error("verify window operation failed unexpectedly")]
    Internal,
}

fn verify_window_result(status: sys::VerifyWindowStatus) -> Result<(), VerifyWindowError> {
    use sys::VerifyWindowStatus as S;
    Err(match status {
        S::Ok => return Ok(()),
        S::EmptyWindow => VerifyWindowError::EmptyWindow,
        S::PositionOverflow => VerifyWindowError::PositionOverflow,
        S::DepthExceeded => VerifyWindowError::DepthExceeded,
        S::CheckpointNotFound => VerifyWindowError::CheckpointNotFound,
        S::TrimPastInPlaceAnchor => VerifyWindowError::TrimPastInPlaceAnchor,
        S::MissingSnapshot => VerifyWindowError::MissingSnapshot,
        S::RollbackPastStart => VerifyWindowError::RollbackPastStart,
        S::OutOfMemory => VerifyWindowError::OutOfMemory,
        _ => VerifyWindowError::Internal,
    })
}

/// Strategy chosen when entering a speculative verify window.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum VerifyWindowMode {
    InPlace,
    Checkpointed,
}

impl From<sys::VerifyWindowMode> for VerifyWindowMode {
    fn from(mode: sys::VerifyWindowMode) -> Self {
        match mode {
            sys::VerifyWindowMode::InPlace => Self::InPlace,
            _ => Self::Checkpointed,
        }
    }
}

/// Validated half-open token interval `[token_start, token_end)` for a verify window.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
pub struct VerifyWindowBounds {
    pub token_start: i32,
    pub token_count: usize,
    pub token_end: i32,
}

impl VerifyWindowBounds {
    /// Validates `[token_start, token_start + token_count)` for a non-empty verify window.
    pub fn make(token_start: i32, token_count: usize) -> Result<Self, VerifyWindowError> {
        if token_count == 0 {
            return Err(VerifyWindowError::EmptyWindow);
        }
        if token_start < 0 {
            return Err(VerifyWindowError::PositionOverflow);
        }
        let delta = i32::try_from(token_count).map_err(|_| VerifyWindowError::PositionOverflow)?;
        let token_end = token_start.checked_add(delta).ok_or(VerifyWindowError::PositionOverflow)?;
        Ok(Self { token_start, token_count, token_end })
    }
}

impl From<VerifyWindowBounds> for sys::VerifyWindowBoundsRecord {
    fn from(bounds: VerifyWindowBounds) -> Self {
        Self { token_start: bounds.token_start, token_count: bounds.token_count, token_end: bounds.token_end }
    }
}

impl From<sys::VerifyWindowBoundsRecord> for VerifyWindowBounds {
    fn from(bounds: sys::VerifyWindowBoundsRecord) -> Self {
        Self { token_start: bounds.token_start, token_count: bounds.token_count, token_end: bounds.token_end }
    }
}

/// Architecture and recurrent-slot rollback policy governing in-place verify windows.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
pub struct VerifyRollbackEligibility {
    pub is_hybrid_iswa: bool,
    pub arch_supports_rollback: bool,
    pub n_rs_seq: u32,
}

impl From<VerifyRollbackEligibility> for sys::VerifyRollbackEligibilityRecord {
    fn from(eligibility: VerifyRollbackEligibility) -> Self {
        Self {
            is_hybrid_iswa: eligibility.is_hybrid_iswa,
            arch_supports_rollback: eligibility.arch_supports_rollback,
            n_rs_seq: eligibility.n_rs_seq,
        }
    }
}

/// Capacity bounds for [`VerifyCheckpointPool`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct VerifyCheckpointPoolConfig {
    pub max_active: usize,
    pub max_pool_depth: usize,
}

impl Default for VerifyCheckpointPoolConfig {
    fn default() -> Self {
        Self { max_active: VERIFY_CHECKPOINT_MAX_ACTIVE, max_pool_depth: VERIFY_CHECKPOINT_MAX_POOL_DEPTH }
    }
}

/// Metadata snapshot of a [`VerifyCheckpoint`] or pooled slot.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
pub struct VerifyCheckpointMeta {
    pub valid: bool,
    pub bounds: Option<VerifyWindowBounds>,
    pub state_offset: usize,
    pub state_capacity: usize,
    pub has_activation_input: bool,
}

impl From<sys::VerifyCheckpointMetaRecord> for VerifyCheckpointMeta {
    fn from(meta: sys::VerifyCheckpointMetaRecord) -> Self {
        Self {
            valid: meta.valid,
            bounds: meta.valid.then(|| meta.bounds.into()),
            state_offset: meta.state_offset,
            state_capacity: meta.state_capacity,
            has_activation_input: meta.has_activation_input,
        }
    }
}

/// Plan produced by [`VerifyWindowLedger::begin_window`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct VerifyWindowPlan {
    pub mode: VerifyWindowMode,
    pub settle_inplace_window: Option<VerifyWindowBounds>,
}

/// Input specification for recording tokens and optional activation bytes onto a checkpoint or
/// in-place verify window.
#[derive(Debug, Clone, Copy, Default)]
pub struct VerifyCheckpointInputSpec<'a> {
    pub bounds: VerifyWindowBounds,
    pub has_activation_input: bool,
    pub tokens: &'a [Token],
    pub desc_bytes: &'a [u8],
    pub payload: &'a [u8],
}

/// Combined specification for populating and pushing a checkpoint in one pooled acquisition.
#[derive(Debug, Clone, Copy, Default)]
pub struct VerifyCheckpointRecordSpec<'a> {
    pub bounds: VerifyWindowBounds,
    pub tokens: &'a [Token],
    pub state: &'a [u8],
    pub state_offset: usize,
    pub has_activation_input: bool,
    pub desc_bytes: &'a [u8],
    pub payload: &'a [u8],
}

/// Reusable pure-core verify checkpoint buffer (`skippy::VerifyCheckpoint`).
///
/// Not thread-affine (`Send`), not `Sync`: caller serialises access.
pub struct VerifyCheckpoint {
    handle: UniquePtr<sys::VerifyCheckpointHandle>,
}

impl fmt::Debug for VerifyCheckpoint {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.debug_struct("VerifyCheckpoint").field("meta", &self.meta()).finish_non_exhaustive()
    }
}

impl VerifyCheckpoint {
    /// Allocates an empty reusable verify checkpoint buffer.
    pub fn new() -> Result<Self, VerifyWindowError> {
        let result = sys::new_verify_checkpoint();
        verify_window_result(result.status)?;
        let handle = result.checkpoint;
        if handle.is_null() {
            return Err(VerifyWindowError::OutOfMemory);
        }
        Ok(Self { handle })
    }

    fn handle(&self) -> &sys::VerifyCheckpointHandle {
        self.handle.as_ref().expect("a VerifyCheckpoint always holds its handle")
    }

    fn handle_mut(&mut self) -> Pin<&mut sys::VerifyCheckpointHandle> {
        self.handle.pin_mut()
    }

    fn into_sys(self) -> UniquePtr<sys::VerifyCheckpointHandle> {
        self.handle
    }

    fn from_sys(handle: UniquePtr<sys::VerifyCheckpointHandle>) -> Result<Self, VerifyWindowError> {
        if handle.is_null() {
            return Err(VerifyWindowError::OutOfMemory);
        }
        Ok(Self { handle })
    }

    /// Records the window bounds, replay tokens, and optional activation input payload.
    pub fn record_inputs(&mut self, input: &VerifyCheckpointInputSpec<'_>) -> Result<(), VerifyWindowError> {
        let spec = sys::VerifyCheckpointInputSpecRecord {
            token_start: input.bounds.token_start,
            token_count: input.bounds.token_count,
            has_activation: input.has_activation_input,
        };
        let res =
            self.handle_mut().record_inputs(&spec, tokens_as_native(input.tokens), input.desc_bytes, input.payload);
        verify_window_result(res.status)
    }

    /// Replaces the state snapshot bytes, reusing buffer capacity where possible.
    pub fn assign_state(&mut self, bytes: &[u8]) -> Result<(), VerifyWindowError> {
        let res = self.handle_mut().assign_state(bytes);
        verify_window_result(res.status)
    }

    /// Sets the active prefix length within `state()` (or rolls back beyond start cleanly).
    pub fn set_state_offset(&mut self, offset: usize) -> Result<(), VerifyWindowError> {
        let res = self.handle_mut().set_state_offset(offset);
        verify_window_result(res.status)
    }

    /// Clears logical contents while retaining backing buffer capacities for reuse.
    pub fn reset_for_reuse(&mut self) {
        self.handle_mut().reset_for_reuse();
    }

    pub fn valid(&self) -> bool {
        self.handle().meta().valid
    }

    pub fn bounds(&self) -> Option<VerifyWindowBounds> {
        self.meta().bounds
    }

    pub fn state_offset(&self) -> usize {
        self.handle().meta().state_offset
    }

    pub fn state_capacity(&self) -> usize {
        self.handle().meta().state_capacity
    }

    pub fn has_activation_input(&self) -> bool {
        self.handle().meta().has_activation_input
    }

    pub fn meta(&self) -> VerifyCheckpointMeta {
        self.handle().meta().into()
    }

    /// Zero-copy slice view of the retained state snapshot bytes.
    pub fn state(&self) -> &[u8] {
        self.handle().state()
    }

    /// Zero-copy slice view of the retained token history for replay.
    pub fn token_ids(&self) -> &[Token] {
        tokens_slice_from_native(self.handle().token_ids())
    }

    /// Zero-copy slice view of the retained serialized activation descriptor bytes.
    pub fn input_desc_bytes(&self) -> &[u8] {
        self.handle().input_desc_bytes()
    }

    /// Zero-copy slice view of the retained activation payload bytes.
    pub fn input_payload(&self) -> &[u8] {
        self.handle().input_payload()
    }

    /// Returns the borrowed suffix of `token_ids()` that must be replayed after trimming to `target`.
    pub fn replay_tokens(&self, target: i32) -> Result<&[Token], VerifyWindowError> {
        let range = self.handle().replay_token_range(target);
        verify_window_result(range.status)?;
        Ok(&self.token_ids()[range.offset..range.offset + range.len])
    }
}

/// Borrowed read-only view of an active slot in [`VerifyCheckpointPool`].
#[derive(Clone, Copy)]
pub struct VerifyCheckpointSlotView<'a> {
    pool: &'a sys::VerifyCheckpointPoolHandle,
    index: usize,
}

impl fmt::Debug for VerifyCheckpointSlotView<'_> {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("VerifyCheckpointSlotView")
            .field("index", &self.index)
            .field("meta", &self.meta())
            .finish_non_exhaustive()
    }
}

impl<'a> VerifyCheckpointSlotView<'a> {
    pub fn meta(&self) -> VerifyCheckpointMeta {
        self.pool.slot_meta(self.index).into()
    }

    pub fn valid(&self) -> bool {
        self.pool.slot_meta(self.index).valid
    }

    pub fn bounds(&self) -> Option<VerifyWindowBounds> {
        self.meta().bounds
    }

    pub fn state_offset(&self) -> usize {
        self.pool.slot_meta(self.index).state_offset
    }

    pub fn state_capacity(&self) -> usize {
        self.pool.slot_meta(self.index).state_capacity
    }

    pub fn has_activation_input(&self) -> bool {
        self.pool.slot_meta(self.index).has_activation_input
    }

    pub fn state(&self) -> &'a [u8] {
        self.pool.slot_state(self.index)
    }

    pub fn token_ids(&self) -> &'a [Token] {
        tokens_slice_from_native(self.pool.slot_token_ids(self.index))
    }

    pub fn input_desc_bytes(&self) -> &'a [u8] {
        self.pool.slot_input_desc_bytes(self.index)
    }

    pub fn input_payload(&self) -> &'a [u8] {
        self.pool.slot_input_payload(self.index)
    }

    pub fn replay_tokens(&self, target: i32) -> Result<&'a [Token], VerifyWindowError> {
        let range = self.pool.slot_replay_token_range(self.index, target);
        verify_window_result(range.status)?;
        Ok(&self.token_ids()[range.offset..range.offset + range.len])
    }
}

/// Bounded pure-core pool of active and recycled verify checkpoints (`skippy::VerifyCheckpointPool`).
///
/// Not thread-affine (`Send`), not `Sync`: caller serialises access.
pub struct VerifyCheckpointPool {
    handle: UniquePtr<sys::VerifyCheckpointPoolHandle>,
}

impl fmt::Debug for VerifyCheckpointPool {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("VerifyCheckpointPool")
            .field("active_count", &self.active_count())
            .field("pooled_count", &self.pooled_count())
            .field("active_limit", &self.active_limit())
            .field("pool_depth_limit", &self.pool_depth_limit())
            .finish()
    }
}

impl VerifyCheckpointPool {
    /// Creates a pool with default limits (`max_active = 64`, `max_pool_depth = 2`).
    pub fn new() -> Result<Self, VerifyWindowError> {
        let result = sys::new_verify_checkpoint_pool();
        verify_window_result(result.status)?;
        let handle = result.pool;
        if handle.is_null() {
            return Err(VerifyWindowError::OutOfMemory);
        }
        Ok(Self { handle })
    }

    /// Creates a pool with explicit validated limits.
    pub fn with_config(config: VerifyCheckpointPoolConfig) -> Result<Self, VerifyWindowError> {
        let result = sys::new_verify_checkpoint_pool_with_limits(sys::VerifyCheckpointPoolConfigRecord {
            max_active: config.max_active,
            max_pool_depth: config.max_pool_depth,
        });
        verify_window_result(result.status)?;
        let handle = result.pool;
        if handle.is_null() {
            return Err(VerifyWindowError::OutOfMemory);
        }
        Ok(Self { handle })
    }

    fn handle(&self) -> &sys::VerifyCheckpointPoolHandle {
        self.handle.as_ref().expect("a VerifyCheckpointPool always holds its handle")
    }

    fn handle_mut(&mut self) -> Pin<&mut sys::VerifyCheckpointPoolHandle> {
        self.handle.pin_mut()
    }

    /// Acquires a recycled [`VerifyCheckpoint`] buffer (reset for reuse) or allocates a new one.
    pub fn acquire(&mut self) -> Result<VerifyCheckpoint, VerifyWindowError> {
        let result = self.handle_mut().acquire();
        verify_window_result(result.status)?;
        VerifyCheckpoint::from_sys(result.checkpoint)
    }

    /// Returns a checkpoint to the free list (retaining up to `pool_depth_limit()`).
    pub fn recycle(&mut self, checkpoint: VerifyCheckpoint) -> Result<(), VerifyWindowError> {
        let res = self.handle_mut().recycle(checkpoint.into_sys());
        verify_window_result(res.status)
    }

    /// Records a populated checkpoint into the active list (failing if empty or past limit).
    pub fn record(&mut self, checkpoint: VerifyCheckpoint) -> Result<(), VerifyWindowError> {
        let res = self.handle_mut().push_checkpoint(checkpoint.into_sys());
        verify_window_result(res.status)
    }

    /// Acquires, populates, and records a checkpoint from caller slices without forcing intermediate ownership hops.
    pub fn record_parts(&mut self, record: &VerifyCheckpointRecordSpec<'_>) -> Result<(), VerifyWindowError> {
        let spec = sys::VerifyCheckpointRecordPartsSpecRecord {
            token_start: record.bounds.token_start,
            token_count: record.bounds.token_count,
            state_offset: record.state_offset,
            has_activation: record.has_activation_input,
        };
        let res = self.handle_mut().record_parts(
            &spec,
            tokens_as_native(record.tokens),
            record.state,
            record.desc_bytes,
            record.payload,
        );
        verify_window_result(res.status)
    }

    /// Retires the active checkpoint matching exact `bounds`, recycling its buffers.
    pub fn retire_exact(&mut self, bounds: VerifyWindowBounds) -> Result<(), VerifyWindowError> {
        let res = self.handle_mut().retire_exact(bounds.into());
        verify_window_result(res.status)
    }

    /// Finds the active checkpoint covering `target` without removing or cloning it.
    pub fn find_restore(&self, target: i32) -> Result<Option<VerifyCheckpointSlotView<'_>>, VerifyWindowError> {
        let result = self.handle().find_restore_index(target);
        verify_window_result(result.status)?;
        Ok(result.found.then_some(VerifyCheckpointSlotView { pool: self.handle(), index: result.index }))
    }

    /// Borrows active checkpoint slot `index` if in bounds.
    pub fn slot(&self, index: usize) -> Option<VerifyCheckpointSlotView<'_>> {
        (index < self.active_count()).then_some(VerifyCheckpointSlotView { pool: self.handle(), index })
    }

    /// Iterates active checkpoints oldest-to-newest without allocating.
    pub fn active_slots(&self) -> impl ExactSizeIterator<Item = VerifyCheckpointSlotView<'_>> + '_ {
        let pool = self.handle();
        (0..pool.active_count()).map(move |index| VerifyCheckpointSlotView { pool, index })
    }

    pub fn clear(&mut self) {
        self.handle_mut().clear();
    }

    pub fn active_count(&self) -> usize {
        self.handle().active_count()
    }

    pub fn pooled_count(&self) -> usize {
        self.handle().pooled_count()
    }

    pub fn active_limit(&self) -> usize {
        self.handle().active_limit()
    }

    pub fn pool_depth_limit(&self) -> usize {
        self.handle().pool_depth_limit()
    }
}

/// Borrowed view of a checkpoint selected by [`VerifyWindowLedger::find_restore_checkpoint`].
#[derive(Clone, Copy)]
pub struct VerifyWindowRestoreView<'a> {
    ledger: &'a sys::VerifyWindowLedgerHandle,
    target: i32,
}

impl fmt::Debug for VerifyWindowRestoreView<'_> {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("VerifyWindowRestoreView")
            .field("target", &self.target)
            .field("meta", &self.meta())
            .finish_non_exhaustive()
    }
}

impl<'a> VerifyWindowRestoreView<'a> {
    pub fn meta(&self) -> VerifyCheckpointMeta {
        self.ledger.find_restore_checkpoint(self.target).meta.into()
    }

    pub fn bounds(&self) -> Option<VerifyWindowBounds> {
        self.meta().bounds
    }

    pub fn state_offset(&self) -> usize {
        self.meta().state_offset
    }

    pub fn state_capacity(&self) -> usize {
        self.meta().state_capacity
    }

    pub fn has_activation_input(&self) -> bool {
        self.meta().has_activation_input
    }

    pub fn state(&self) -> &'a [u8] {
        self.ledger.restore_state(self.target)
    }

    pub fn token_ids(&self) -> &'a [Token] {
        tokens_slice_from_native(self.ledger.restore_token_ids(self.target))
    }

    pub fn input_desc_bytes(&self) -> &'a [u8] {
        self.ledger.restore_input_desc_bytes(self.target)
    }

    pub fn input_payload(&self) -> &'a [u8] {
        self.ledger.restore_input_payload(self.target)
    }

    pub fn replay_tokens(&self, target: i32) -> Result<&'a [Token], VerifyWindowError> {
        let range = self.ledger.restore_replay_token_range(target);
        verify_window_result(range.status)?;
        let toks = tokens_slice_from_native(self.ledger.restore_token_ids(target));
        Ok(&toks[range.offset..range.offset + range.len])
    }
}

/// Borrowed view of the active in-place verify window inside [`VerifyWindowLedger`].
#[derive(Clone, Copy)]
pub struct VerifyInPlaceWindowView<'a> {
    ledger: &'a sys::VerifyWindowLedgerHandle,
}

impl fmt::Debug for VerifyInPlaceWindowView<'_> {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.debug_struct("VerifyInPlaceWindowView").field("meta", &self.meta()).finish_non_exhaustive()
    }
}

impl<'a> VerifyInPlaceWindowView<'a> {
    pub fn meta(&self) -> VerifyCheckpointMeta {
        self.ledger.inplace_meta().into()
    }

    pub fn valid(&self) -> bool {
        self.ledger.inplace_meta().valid
    }

    pub fn bounds(&self) -> Option<VerifyWindowBounds> {
        self.meta().bounds
    }

    pub fn state_offset(&self) -> usize {
        self.ledger.inplace_meta().state_offset
    }

    pub fn state_capacity(&self) -> usize {
        self.ledger.inplace_meta().state_capacity
    }

    pub fn has_activation_input(&self) -> bool {
        self.ledger.inplace_meta().has_activation_input
    }

    pub fn state(&self) -> &'a [u8] {
        self.ledger.inplace_state()
    }

    pub fn token_ids(&self) -> &'a [Token] {
        tokens_slice_from_native(self.ledger.inplace_token_ids())
    }

    pub fn input_desc_bytes(&self) -> &'a [u8] {
        self.ledger.inplace_input_desc_bytes()
    }

    pub fn input_payload(&self) -> &'a [u8] {
        self.ledger.inplace_input_payload()
    }

    pub fn replay_tokens(&self, target: i32) -> Result<&'a [Token], VerifyWindowError> {
        let range = self.ledger.inplace_replay_token_range(target);
        verify_window_result(range.status)?;
        Ok(&self.token_ids()[range.offset..range.offset + range.len])
    }
}

/// Pure-core speculative verify window state machine (`skippy::VerifyWindowTracker`).
///
/// Tracks whether a verify window runs in place (within recurrent rollback budget) or needs
/// host checkpoints, settles active in-place windows on demand, enforces trim invariants, and
/// counts in-place vs checkpointed rollbacks.
///
/// Not thread-affine (`Send`), not `Sync`: caller serialises access.
pub struct VerifyWindowLedger {
    handle: UniquePtr<sys::VerifyWindowLedgerHandle>,
}

/// Compatibility alias mirroring the underlying C++ name `skippy::VerifyWindowTracker`.
pub type VerifyWindowTracker = VerifyWindowLedger;

impl fmt::Debug for VerifyWindowLedger {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("VerifyWindowLedger")
            .field("active_checkpoint_count", &self.active_checkpoint_count())
            .field("pooled_checkpoint_count", &self.pooled_checkpoint_count())
            .field("has_inplace_window", &self.has_inplace_window())
            .field("counters", &self.counters())
            .finish()
    }
}

impl VerifyWindowLedger {
    /// Creates an empty verify window ledger.
    pub fn new() -> Result<Self, VerifyWindowError> {
        let result = sys::new_verify_window_ledger();
        verify_window_result(result.status)?;
        let handle = result.ledger;
        if handle.is_null() {
            return Err(VerifyWindowError::OutOfMemory);
        }
        Ok(Self { handle })
    }

    fn handle(&self) -> &sys::VerifyWindowLedgerHandle {
        self.handle.as_ref().expect("a VerifyWindowLedger always holds its handle")
    }

    fn handle_mut(&mut self) -> Pin<&mut sys::VerifyWindowLedgerHandle> {
        self.handle.pin_mut()
    }

    /// Plans how to open `[bounds.token_start, bounds.token_end)` given `current_pos` and `eligibility`.
    pub fn begin_window(
        &mut self,
        current_pos: i32,
        bounds: VerifyWindowBounds,
        eligibility: VerifyRollbackEligibility,
    ) -> Result<VerifyWindowPlan, VerifyWindowError> {
        let result = self.handle_mut().begin_window(&sys::VerifyBeginWindowSpecRecord {
            current_pos,
            bounds: bounds.into(),
            eligibility: eligibility.into(),
        });
        verify_window_result(result.status)?;
        Ok(VerifyWindowPlan {
            mode: result.plan.mode.into(),
            settle_inplace_window: result.plan.has_settle_window.then(|| result.plan.settle_window.into()),
        })
    }

    pub fn acquire_checkpoint(&mut self) -> Result<VerifyCheckpoint, VerifyWindowError> {
        let result = self.handle_mut().acquire_checkpoint();
        verify_window_result(result.status)?;
        VerifyCheckpoint::from_sys(result.checkpoint)
    }

    pub fn recycle_checkpoint(&mut self, checkpoint: VerifyCheckpoint) -> Result<(), VerifyWindowError> {
        let res = self.handle_mut().recycle_checkpoint(checkpoint.into_sys());
        verify_window_result(res.status)
    }

    /// Records the active in-place verify window inputs without host state export.
    pub fn record_inplace(&mut self, input: &VerifyCheckpointInputSpec<'_>) -> Result<(), VerifyWindowError> {
        let spec = sys::VerifyCheckpointInputSpecRecord {
            token_start: input.bounds.token_start,
            token_count: input.bounds.token_count,
            has_activation: input.has_activation_input,
        };
        let res =
            self.handle_mut().record_inplace(&spec, tokens_as_native(input.tokens), input.desc_bytes, input.payload);
        verify_window_result(res.status)
    }

    pub fn should_settle_inplace(&self, current_pos: i32) -> Result<bool, VerifyWindowError> {
        let result = self.handle().should_settle_inplace(current_pos);
        verify_window_result(result.status)?;
        Ok(result.value)
    }

    pub fn settle_inplace_to_checkpoint(&mut self, settled: VerifyCheckpoint) -> Result<(), VerifyWindowError> {
        let res = self.handle_mut().settle_inplace_to_checkpoint(settled.into_sys());
        verify_window_result(res.status)
    }

    pub fn settle_inplace_with_state(&mut self, state: &[u8]) -> Result<(), VerifyWindowError> {
        let res = self.handle_mut().settle_inplace_with_state(state);
        verify_window_result(res.status)
    }

    pub fn push_checkpoint(&mut self, checkpoint: VerifyCheckpoint) -> Result<(), VerifyWindowError> {
        let res = self.handle_mut().push_checkpoint(checkpoint.into_sys());
        verify_window_result(res.status)
    }

    pub fn push_checkpoint_parts(&mut self, record: &VerifyCheckpointRecordSpec<'_>) -> Result<(), VerifyWindowError> {
        let spec = sys::VerifyCheckpointRecordPartsSpecRecord {
            token_start: record.bounds.token_start,
            token_count: record.bounds.token_count,
            state_offset: record.state_offset,
            has_activation: record.has_activation_input,
        };
        let res = self.handle_mut().push_checkpoint_parts(
            &spec,
            tokens_as_native(record.tokens),
            record.state,
            record.desc_bytes,
            record.payload,
        );
        verify_window_result(res.status)
    }

    pub fn can_trim_to(&self, current_pos: i32, target: i32) -> Result<(), VerifyWindowError> {
        let res = self.handle().can_trim_to(sys::VerifyTrimRequestRecord { current_pos, target });
        verify_window_result(res.status)
    }

    pub fn resolve_trim(&mut self, current_pos: i32) -> Result<(), VerifyWindowError> {
        let res = self.handle_mut().resolve_trim(current_pos);
        verify_window_result(res.status)
    }

    pub fn find_restore_checkpoint(
        &self,
        target: i32,
    ) -> Result<Option<VerifyWindowRestoreView<'_>>, VerifyWindowError> {
        let res = self.handle().find_restore_checkpoint(target);
        verify_window_result(res.status)?;
        Ok(res.found.then_some(VerifyWindowRestoreView { ledger: self.handle(), target }))
    }

    pub fn retire_exact(
        &mut self,
        bounds: VerifyWindowBounds,
        eligibility: VerifyRollbackEligibility,
    ) -> Result<(), VerifyWindowError> {
        let res = self.handle_mut().retire_exact(&sys::VerifyRetireEligibilitySpecRecord {
            bounds: bounds.into(),
            eligibility: eligibility.into(),
        });
        verify_window_result(res.status)
    }

    pub fn clear(&mut self) {
        self.handle_mut().clear();
    }

    pub fn counters(&self) -> VerifyRollbackCounts {
        let counts = self.handle().counters();
        VerifyRollbackCounts { in_place: counts.in_place, checkpointed: counts.checkpointed }
    }

    pub fn active_checkpoint_count(&self) -> usize {
        self.handle().active_checkpoint_count()
    }

    pub fn pooled_checkpoint_count(&self) -> usize {
        self.handle().pooled_checkpoint_count()
    }

    pub fn has_inplace_window(&self) -> bool {
        self.handle().has_inplace_window()
    }

    pub fn inplace_window(&self) -> Option<VerifyInPlaceWindowView<'_>> {
        self.has_inplace_window().then_some(VerifyInPlaceWindowView { ledger: self.handle() })
    }
}

// ---------------------------------------------------------------------------
// Pure MTP Planning & Prefix State (skippy_core)
// ---------------------------------------------------------------------------

/// Typed failure returned by pure-core MTP planning and [`MtpPrefixState`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, thiserror::Error)]
pub enum MtpDraftError {
    #[error("MTP drafting is unavailable")]
    Unavailable,
    #[error("MTP draft proposal must be non-empty")]
    EmptyProposal,
    #[error("MTP draft proposal exceeds maximum draft token limit")]
    DraftLimitExceeded,
    #[error("MTP token id must be non-negative")]
    InvalidToken,
    #[error("MTP proposal compute duration must be non-negative")]
    InvalidDuration,
    #[error("MTP position must be non-negative")]
    InvalidPosition,
    #[error("MTP position exceeds i32::MAX")]
    PositionOverflow,
    #[error("MTP hidden width mismatch")]
    HiddenWidthMismatch,
    #[error("MTP hidden row must be non-empty")]
    EmptyHiddenRow,
    #[error("MTP input embedding row count is inconsistent with token count")]
    InvalidHiddenRowLength,
    #[error("MTP anchor row is out of range for the verified window")]
    AnchorOutOfRange,
    #[error("MTP depth count must be at least 1")]
    InvalidDepthCount,
    #[error("MTP sync batch row count must be positive")]
    InvalidBatchCount,
    #[error("MTP prefix allocation failed")]
    OutOfMemory,
    #[error("MTP prefix operation failed unexpectedly")]
    Internal,
}

fn mtp_draft_result(status: sys::MtpDraftStatus) -> Result<(), MtpDraftError> {
    use sys::MtpDraftStatus as S;
    Err(match status {
        S::Ok => return Ok(()),
        S::Unavailable => MtpDraftError::Unavailable,
        S::EmptyProposal => MtpDraftError::EmptyProposal,
        S::DraftLimitExceeded => MtpDraftError::DraftLimitExceeded,
        S::InvalidToken => MtpDraftError::InvalidToken,
        S::InvalidDuration => MtpDraftError::InvalidDuration,
        S::InvalidPosition => MtpDraftError::InvalidPosition,
        S::PositionOverflow => MtpDraftError::PositionOverflow,
        S::HiddenWidthMismatch => MtpDraftError::HiddenWidthMismatch,
        S::EmptyHiddenRow => MtpDraftError::EmptyHiddenRow,
        S::InvalidHiddenRowLength => MtpDraftError::InvalidHiddenRowLength,
        S::AnchorOutOfRange => MtpDraftError::AnchorOutOfRange,
        S::InvalidDepthCount => MtpDraftError::InvalidDepthCount,
        S::InvalidBatchCount => MtpDraftError::InvalidBatchCount,
        S::OutOfMemory => MtpDraftError::OutOfMemory,
        _ => MtpDraftError::Internal,
    })
}

/// How an MTP sidecar chains heads (`skippy::MtpChainingMode`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum MtpChainingMode {
    SingleHead,
    ChainedAdvancing,
    ChainedSamePosition,
}

impl From<sys::MtpChainingMode> for MtpChainingMode {
    fn from(mode: sys::MtpChainingMode) -> Self {
        match mode {
            sys::MtpChainingMode::ChainedAdvancing => Self::ChainedAdvancing,
            sys::MtpChainingMode::ChainedSamePosition => Self::ChainedSamePosition,
            _ => Self::SingleHead,
        }
    }
}

impl From<MtpChainingMode> for sys::MtpChainingMode {
    fn from(mode: MtpChainingMode) -> Self {
        match mode {
            MtpChainingMode::SingleHead => Self::SingleHead,
            MtpChainingMode::ChainedAdvancing => Self::ChainedAdvancing,
            MtpChainingMode::ChainedSamePosition => Self::ChainedSamePosition,
        }
    }
}

/// Action selected by [`plan_mtp_sync`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum MtpSyncAction {
    NoOp,
    PrimePendingHidden,
    SyncSidecar,
}

impl From<sys::MtpSyncAction> for MtpSyncAction {
    fn from(action: sys::MtpSyncAction) -> Self {
        match action {
            sys::MtpSyncAction::PrimePendingHidden => Self::PrimePendingHidden,
            sys::MtpSyncAction::SyncSidecar => Self::SyncSidecar,
            _ => Self::NoOp,
        }
    }
}

/// Reconciliation disposition for an active pending draft token during sync planning.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum MtpPendingDraftDisposition {
    None,
    PruneFullWindow,
    KeepAcceptedFirstPruneTail,
    PruneRejectedDraft,
}

impl From<sys::MtpPendingDraftDisposition> for MtpPendingDraftDisposition {
    fn from(disposition: sys::MtpPendingDraftDisposition) -> Self {
        match disposition {
            sys::MtpPendingDraftDisposition::PruneFullWindow => Self::PruneFullWindow,
            sys::MtpPendingDraftDisposition::KeepAcceptedFirstPruneTail => Self::KeepAcceptedFirstPruneTail,
            sys::MtpPendingDraftDisposition::PruneRejectedDraft => Self::PruneRejectedDraft,
            _ => Self::None,
        }
    }
}

/// Execution strategy selected by [`plan_mtp_propose`] / [`plan_mtp_propose_after_row`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum MtpProposeMode {
    Skip,
    ChainedPrefixRows,
    SingleRowIterative,
}

impl From<sys::MtpProposeMode> for MtpProposeMode {
    fn from(mode: sys::MtpProposeMode) -> Self {
        match mode {
            sys::MtpProposeMode::ChainedPrefixRows => Self::ChainedPrefixRows,
            sys::MtpProposeMode::SingleRowIterative => Self::SingleRowIterative,
            _ => Self::Skip,
        }
    }
}

/// Cache disposition returned by [`MtpPrefixState::apply_trim`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum MtpTrimDecision {
    ClearAll,
    KeepPrefix,
}

impl From<sys::MtpTrimDecision> for MtpTrimDecision {
    fn from(decision: sys::MtpTrimDecision) -> Self {
        match decision {
            sys::MtpTrimDecision::KeepPrefix => Self::KeepPrefix,
            _ => Self::ClearAll,
        }
    }
}

/// Bounded speculative draft proposal returned by native or host MTP proposing (`skippy::MtpDraftProposal`).
///
/// Stores up to [`MTP_MAX_DRAFT_TOKENS`] inline with zero heap allocation.
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
pub struct MtpDraftProposal {
    version: u32,
    available: bool,
    token_count: usize,
    token_ids: [Token; MTP_MAX_DRAFT_TOKENS],
    proposal_compute_us: i64,
}

impl fmt::Debug for MtpDraftProposal {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("MtpDraftProposal")
            .field("version", &self.version)
            .field("available", &self.available)
            .field("tokens", &self.tokens())
            .field("proposal_compute_us", &self.proposal_compute_us)
            .finish()
    }
}

impl MtpDraftProposal {
    pub const fn unavailable() -> Self {
        Self {
            version: MTP_DRAFT_VERSION,
            available: false,
            token_count: 0,
            token_ids: [Token(0); MTP_MAX_DRAFT_TOKENS],
            proposal_compute_us: 0,
        }
    }

    pub fn make(tokens: &[Token], proposal_compute_us: i64) -> Result<Self, MtpDraftError> {
        if tokens.is_empty() {
            return Err(MtpDraftError::EmptyProposal);
        }
        if tokens.len() > MTP_MAX_DRAFT_TOKENS {
            return Err(MtpDraftError::DraftLimitExceeded);
        }
        if proposal_compute_us < 0 {
            return Err(MtpDraftError::InvalidDuration);
        }
        if tokens.iter().any(|token| token.0 < 0) {
            return Err(MtpDraftError::InvalidToken);
        }
        let mut token_ids = [Token(0); MTP_MAX_DRAFT_TOKENS];
        token_ids[..tokens.len()].copy_from_slice(tokens);
        Ok(Self {
            version: MTP_DRAFT_VERSION,
            available: true,
            token_count: tokens.len(),
            token_ids,
            proposal_compute_us,
        })
    }

    pub const fn version(&self) -> u32 {
        self.version
    }

    pub const fn available(&self) -> bool {
        self.available
    }

    pub const fn token_count(&self) -> usize {
        self.token_count
    }

    pub const fn proposal_compute_us(&self) -> i64 {
        self.proposal_compute_us
    }

    pub fn tokens(&self) -> &[Token] {
        &self.token_ids[..self.token_count]
    }
}

impl From<sys::MtpDraftProposalRecord> for MtpDraftProposal {
    fn from(rec: sys::MtpDraftProposalRecord) -> Self {
        let len = rec.token_count.min(MTP_MAX_DRAFT_TOKENS);
        let mut token_ids = [Token(0); MTP_MAX_DRAFT_TOKENS];
        for (dst, src) in token_ids[..len].iter_mut().zip(rec.token_ids[..len].iter()) {
            *dst = Token(*src);
        }
        Self {
            version: rec.version,
            available: rec.available,
            token_count: len,
            token_ids,
            proposal_compute_us: rec.proposal_compute_us,
        }
    }
}

/// Pending draft anchor `[pos, end_pos)` for verifying/reconciling the next target step.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct MtpPendingDraft {
    pub pos: i32,
    pub token: Token,
    pub end_pos: i32,
}

impl Default for MtpPendingDraft {
    fn default() -> Self {
        Self { pos: 0, token: Token(0), end_pos: 0 }
    }
}

impl From<sys::MtpPendingDraftRecord> for MtpPendingDraft {
    fn from(rec: sys::MtpPendingDraftRecord) -> Self {
        Self { pos: rec.pos, token: Token(rec.token), end_pos: rec.end_pos }
    }
}

impl From<MtpPendingDraft> for sys::MtpPendingDraftRecord {
    fn from(draft: MtpPendingDraft) -> Self {
        Self { pos: draft.pos, token: draft.token.0, end_pos: draft.end_pos }
    }
}

/// Model/context metadata governing native or sidecar MTP execution (`skippy::MtpRuntimeCapabilities`).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
pub struct MtpRuntimeCapabilities {
    pub has_mtp_context: bool,
    pub is_terminal_stage: bool,
    pub depth: u32,
    pub is_inkling_arch: bool,
    pub ctx_other_matches_target: bool,
    pub target_hidden_width: Option<i32>,
    pub mtp_hidden_width: Option<i32>,
    pub target_input_width: Option<i32>,
}

impl MtpRuntimeCapabilities {
    pub const fn available(&self) -> bool {
        self.has_mtp_context && self.is_terminal_stage && self.depth > 0
    }

    pub const fn shares_target_memory(&self) -> bool {
        self.is_inkling_arch && self.ctx_other_matches_target
    }

    pub const fn chains_heads(&self) -> bool {
        self.depth > 1 && self.is_inkling_arch
    }

    pub const fn chains_at_same_position(&self) -> bool {
        self.chains_heads() && self.shares_target_memory()
    }

    pub const fn chaining_mode(&self) -> MtpChainingMode {
        if !self.chains_heads() {
            MtpChainingMode::SingleHead
        } else if self.chains_at_same_position() {
            MtpChainingMode::ChainedSamePosition
        } else {
            MtpChainingMode::ChainedAdvancing
        }
    }

    pub const fn hidden_widths_match(&self) -> bool {
        match (self.target_hidden_width, self.mtp_hidden_width) {
            (Some(target), Some(mtp)) => target == mtp,
            _ => false,
        }
    }
}

impl From<sys::MtpRuntimeCapabilitiesRecord> for MtpRuntimeCapabilities {
    fn from(rec: sys::MtpRuntimeCapabilitiesRecord) -> Self {
        Self {
            has_mtp_context: rec.has_mtp_context,
            is_terminal_stage: rec.is_terminal_stage,
            depth: rec.depth,
            is_inkling_arch: rec.is_inkling_arch,
            ctx_other_matches_target: rec.ctx_other_matches_target,
            target_hidden_width: rec.has_target_hidden_width.then_some(rec.target_hidden_width),
            mtp_hidden_width: rec.has_mtp_hidden_width.then_some(rec.mtp_hidden_width),
            target_input_width: rec.has_target_input_width.then_some(rec.target_input_width),
        }
    }
}

impl From<MtpRuntimeCapabilities> for sys::MtpRuntimeCapabilitiesRecord {
    fn from(caps: MtpRuntimeCapabilities) -> Self {
        Self {
            has_mtp_context: caps.has_mtp_context,
            is_terminal_stage: caps.is_terminal_stage,
            depth: caps.depth,
            is_inkling_arch: caps.is_inkling_arch,
            ctx_other_matches_target: caps.ctx_other_matches_target,
            has_target_hidden_width: caps.target_hidden_width.is_some(),
            target_hidden_width: caps.target_hidden_width.unwrap_or(0),
            has_mtp_hidden_width: caps.mtp_hidden_width.is_some(),
            mtp_hidden_width: caps.mtp_hidden_width.unwrap_or(0),
            has_target_input_width: caps.target_input_width.is_some(),
            target_input_width: caps.target_input_width.unwrap_or(0),
        }
    }
}

/// One scheduled decode row inside [`MtpSyncPlan`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
pub struct MtpSyncDecodeRow {
    pub src_index: usize,
    pub pos: i32,
    pub uses_pending_hidden: bool,
    pub target_hidden_row: i32,
    pub request_logits: bool,
}

impl From<sys::MtpSyncDecodeRowRecord> for MtpSyncDecodeRow {
    fn from(rec: sys::MtpSyncDecodeRowRecord) -> Self {
        Self {
            src_index: rec.src_index,
            pos: rec.pos,
            uses_pending_hidden: rec.uses_pending_hidden,
            target_hidden_row: rec.target_hidden_row,
            request_logits: rec.request_logits,
        }
    }
}

/// Specification passed to [`plan_mtp_sync`] / [`plan_mtp_sync_into`].
#[derive(Debug, Clone, Copy, Default)]
pub struct MtpSyncSpec<'a> {
    pub capabilities: MtpRuntimeCapabilities,
    pub token_start: i32,
    pub token_ids: &'a [Token],
    pub has_input_embeddings: bool,
    pub token_count: usize,
    pub prefix_valid: bool,
    pub has_pending_hidden: bool,
    pub next_pos: i32,
    pub pending_draft: Option<MtpPendingDraft>,
}

/// Planned NextN sidecar sync schedule (`skippy::MtpSyncPlan`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MtpSyncPlan {
    pub action: MtpSyncAction,
    pub chaining_mode: MtpChainingMode,
    pub pending_disposition: MtpPendingDraftDisposition,
    pub should_prune_memory: bool,
    pub prune_from_pos: i32,
    pub reprime_prefix: bool,
    pub should_decode_sidecar: bool,
    pub sync_depth_count: u32,
    pub decode_start_pos: i32,
    pub result_next_pos: i32,
    pub capture_last_row: i32,
    pub decode_rows: Vec<MtpSyncDecodeRow>,
}

impl Default for MtpSyncPlan {
    fn default() -> Self {
        Self {
            action: MtpSyncAction::NoOp,
            chaining_mode: MtpChainingMode::SingleHead,
            pending_disposition: MtpPendingDraftDisposition::None,
            should_prune_memory: false,
            prune_from_pos: 0,
            reprime_prefix: false,
            should_decode_sidecar: false,
            sync_depth_count: 1,
            decode_start_pos: 0,
            result_next_pos: 0,
            capture_last_row: -1,
            decode_rows: Vec::new(),
        }
    }
}

/// Specification passed to [`plan_mtp_propose`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MtpProposeSpec {
    pub capabilities: MtpRuntimeCapabilities,
    pub prefix_valid: bool,
    pub has_pending_hidden: bool,
    pub pending_hidden_size: usize,
    pub predicted_token: Token,
    pub max_draft_tokens: usize,
    pub resume_pos: i32,
}

impl Default for MtpProposeSpec {
    fn default() -> Self {
        Self {
            capabilities: MtpRuntimeCapabilities::default(),
            prefix_valid: false,
            has_pending_hidden: false,
            pending_hidden_size: 0,
            predicted_token: Token(-1),
            max_draft_tokens: 0,
            resume_pos: 0,
        }
    }
}

impl From<&MtpProposeSpec> for sys::MtpProposePlanSpecRecord {
    fn from(spec: &MtpProposeSpec) -> Self {
        Self {
            capabilities: spec.capabilities.into(),
            prefix_valid: spec.prefix_valid,
            has_pending_hidden: spec.has_pending_hidden,
            pending_hidden_size: spec.pending_hidden_size,
            predicted_token: spec.predicted_token.0,
            max_draft_tokens: spec.max_draft_tokens,
            resume_pos: spec.resume_pos,
        }
    }
}

/// Specification passed to [`plan_mtp_propose_after_row`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct MtpProposeAfterRowSpec {
    pub base: MtpProposeSpec,
    pub token_start: i32,
    pub anchor_row: usize,
    pub verified_end: i32,
}

/// Planned speculative draft execution (`skippy::MtpProposePlan`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MtpProposePlan {
    pub mode: MtpProposeMode,
    pub chaining_mode: MtpChainingMode,
    pub draft_limit: usize,
    pub shares_target_memory: bool,
    pub should_advance_pos: bool,
    pub needs_trim_before_propose: bool,
    pub resume_pos: i32,
    pub initial_proposal_end_pos: i32,
}

impl From<sys::MtpProposePlanRecord> for MtpProposePlan {
    fn from(rec: sys::MtpProposePlanRecord) -> Self {
        Self {
            mode: rec.mode.into(),
            chaining_mode: rec.chaining_mode.into(),
            draft_limit: rec.draft_limit,
            shares_target_memory: rec.shares_target_memory,
            should_advance_pos: rec.should_advance_pos,
            needs_trim_before_propose: rec.needs_trim_before_propose,
            resume_pos: rec.resume_pos,
            initial_proposal_end_pos: rec.initial_proposal_end_pos,
        }
    }
}

/// Plans how an MTP sidecar should sync a batch of target tokens/embeddings.
pub fn plan_mtp_sync(spec: &MtpSyncSpec<'_>) -> Result<MtpSyncPlan, MtpDraftError> {
    let mut plan = MtpSyncPlan::default();
    plan_mtp_sync_into(spec, &mut plan)?;
    Ok(plan)
}

/// Variant of [`plan_mtp_sync`] that reuses `out.decode_rows` capacity cleanly.
pub fn plan_mtp_sync_into(spec: &MtpSyncSpec<'_>, out: &mut MtpSyncPlan) -> Result<(), MtpDraftError> {
    let sys_spec = sys::MtpSyncPlanSpecRecord {
        capabilities: spec.capabilities.into(),
        token_start: spec.token_start,
        has_input_embeddings: spec.has_input_embeddings,
        token_count: spec.token_count,
        prefix_valid: spec.prefix_valid,
        has_pending_hidden: spec.has_pending_hidden,
        next_pos: spec.next_pos,
        has_pending_draft: spec.pending_draft.is_some(),
        pending_draft: spec.pending_draft.unwrap_or_default().into(),
    };
    let result = sys::plan_mtp_sync(&sys_spec, tokens_as_native(spec.token_ids));
    mtp_draft_result(result.status)?;

    out.action = result.plan.action.into();
    out.chaining_mode = result.plan.chaining_mode.into();
    out.pending_disposition = result.plan.pending_disposition.into();
    out.should_prune_memory = result.plan.should_prune_memory;
    out.prune_from_pos = result.plan.prune_from_pos;
    out.reprime_prefix = result.plan.reprime_prefix;
    out.should_decode_sidecar = result.plan.should_decode_sidecar;
    out.sync_depth_count = result.plan.sync_depth_count;
    out.decode_start_pos = result.plan.decode_start_pos;
    out.result_next_pos = result.plan.result_next_pos;
    out.capture_last_row = result.plan.capture_last_row;
    out.decode_rows.clear();
    out.decode_rows.extend(result.plan.decode_rows.into_iter().map(MtpSyncDecodeRow::from));
    Ok(())
}

/// Plans speculative proposing from the current committed position.
pub fn plan_mtp_propose(spec: &MtpProposeSpec) -> Result<MtpProposePlan, MtpDraftError> {
    let sys_spec = sys::MtpProposePlanSpecRecord::from(spec);
    let result = sys::plan_mtp_propose(&sys_spec);
    mtp_draft_result(result.status)?;
    Ok(result.plan.into())
}

/// Plans speculative proposing anchored at `spec.anchor_row` inside a verified batch.
pub fn plan_mtp_propose_after_row(spec: &MtpProposeAfterRowSpec) -> Result<MtpProposePlan, MtpDraftError> {
    let sys_spec = sys::MtpProposeAfterRowPlanSpecRecord {
        base: sys::MtpProposePlanSpecRecord::from(&spec.base),
        token_start: spec.token_start,
        anchor_row: spec.anchor_row,
        verified_end: spec.verified_end,
    };
    let result = sys::plan_mtp_propose_after_row(&sys_spec);
    mtp_draft_result(result.status)?;
    Ok(result.plan.into())
}

/// Returns a zero-copy borrow of the contiguous packed F32 MTP input embeddings part inside
/// `payload`, when `desc` contains a valid matching tensor part for `expected_token_count` rows.
pub fn find_mtp_input_embedding_slice<'a>(
    desc: &ActivationFrameDescriptor,
    payload: &'a [u8],
    expected_token_count: usize,
) -> Option<&'a [u8]> {
    let sys_desc = activation_frame_desc_to_sys(desc);
    let range = sys::find_mtp_input_embedding_range(&sys_desc, payload, expected_token_count);
    range.found.then(|| &payload[range.offset..range.offset + range.len])
}

/// Pure-core prefix & hidden-state retention tracker for an MTP sidecar (`skippy::MtpPrefixState`).
///
/// Not thread-affine (`Send`), not `Sync`: caller serialises access.
pub struct MtpPrefixState {
    handle: UniquePtr<sys::MtpPrefixStateHandle>,
}

impl fmt::Debug for MtpPrefixState {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("MtpPrefixState")
            .field("hidden_width", &self.hidden_width())
            .field("next_pos", &self.next_pos())
            .field("prefix_valid", &self.prefix_valid())
            .field("has_pending_hidden", &self.has_pending_hidden())
            .field("recent_hidden_rows", &self.recent_hidden_rows())
            .finish_non_exhaustive()
    }
}

impl MtpPrefixState {
    pub fn new(hidden_width: i32, initial_pos: i32) -> Result<Self, MtpDraftError> {
        let result = sys::new_mtp_prefix_state(sys::MtpPrefixStateInitRecord { hidden_width, initial_pos });
        mtp_draft_result(result.status)?;
        let handle = result.state;
        if handle.is_null() {
            return Err(MtpDraftError::OutOfMemory);
        }
        Ok(Self { handle })
    }

    fn handle(&self) -> &sys::MtpPrefixStateHandle {
        self.handle.as_ref().expect("an MtpPrefixState always holds its handle")
    }

    pub(crate) fn handle_mut(&mut self) -> Pin<&mut sys::MtpPrefixStateHandle> {
        self.handle.pin_mut()
    }

    pub fn hidden_width(&self) -> i32 {
        self.handle().hidden_width()
    }

    pub fn next_pos(&self) -> i32 {
        self.handle().next_pos()
    }

    pub fn prefix_valid(&self) -> bool {
        self.handle().prefix_valid()
    }

    pub fn has_pending_hidden(&self) -> bool {
        self.handle().has_pending_hidden()
    }

    pub fn pending_draft(&self) -> Option<MtpPendingDraft> {
        self.handle().has_pending_draft().then(|| self.handle().pending_draft().into())
    }

    pub fn recent_hidden_start(&self) -> i32 {
        self.handle().recent_hidden_start()
    }

    pub fn recent_hidden_rows(&self) -> usize {
        self.handle().recent_hidden_rows()
    }

    pub fn pending_hidden(&self) -> &[f32] {
        self.handle().pending_hidden()
    }

    pub fn seed_hidden(&self) -> &[f32] {
        self.handle().seed_hidden()
    }

    /// Returns a zero-copy borrow of the retained recent hidden row at `pos` if covered.
    pub fn recent_hidden_at(&self, pos: i32) -> Result<Option<&[f32]>, MtpDraftError> {
        let check = self.handle().has_recent_hidden_at(pos);
        mtp_draft_result(check.status)?;
        if !check.value {
            return Ok(None);
        }
        Ok(Some(self.handle().recent_hidden_at(pos)))
    }

    pub fn clear(&mut self, session_pos: i32) -> Result<(), MtpDraftError> {
        let res = self.handle_mut().clear(session_pos);
        mtp_draft_result(res.status)
    }

    pub fn set_pending_hidden(&mut self, row: &[f32]) -> Result<(), MtpDraftError> {
        let res = self.handle_mut().set_pending_hidden(row);
        mtp_draft_result(res.status)
    }

    pub fn begin_remember_recent_hidden(
        &mut self,
        token_start: i32,
        token_count: usize,
    ) -> Result<usize, MtpDraftError> {
        let res = self.handle_mut().begin_remember_recent_hidden(token_start, token_count);
        mtp_draft_result(res.status)?;
        Ok(res.index)
    }

    pub fn append_recent_hidden_row(&mut self, row: &[f32]) -> Result<(), MtpDraftError> {
        let res = self.handle_mut().append_recent_hidden_row(row);
        mtp_draft_result(res.status)
    }

    pub fn abort_remember_recent_hidden(&mut self) {
        self.handle_mut().abort_remember_recent_hidden();
    }

    pub fn record_pending_draft(&mut self, draft: MtpPendingDraft) -> Result<(), MtpDraftError> {
        let res = self.handle_mut().record_pending_draft(draft.into());
        mtp_draft_result(res.status)
    }

    pub fn clear_pending_draft(&mut self) {
        self.handle_mut().clear_pending_draft();
    }

    pub fn apply_trim(
        &mut self,
        target: i32,
        single_head: bool,
        shares_target_memory: bool,
    ) -> Result<MtpTrimDecision, MtpDraftError> {
        let res =
            self.handle_mut().apply_trim(sys::MtpApplyTrimSpecRecord { target, single_head, shares_target_memory });
        mtp_draft_result(res.status)?;
        Ok(res.decision.into())
    }

    pub fn complete_prime_sync(&mut self, next_pos: i32) -> Result<(), MtpDraftError> {
        let res = self.handle_mut().complete_prime_sync(next_pos);
        mtp_draft_result(res.status)
    }

    pub fn complete_sync(&mut self, next_pos: i32, mark_prefix_valid: bool) -> Result<(), MtpDraftError> {
        let res = self.handle_mut().complete_sync(next_pos, mark_prefix_valid);
        mtp_draft_result(res.status)
    }

    pub fn invalidate_prefix(&mut self) {
        self.handle_mut().invalidate_prefix();
    }
}

// ---------------------------------------------------------------------------
// Native llama/mtp Driver & Wrappers
// ---------------------------------------------------------------------------

/// Error categories for native `llama/mtp` operations (`skippy::llama::MtpErrorCode`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, thiserror::Error)]
pub enum MtpErrorKind {
    #[error("skippy-sys was built without llama.cpp headers (SKIPPY_SYS_CORE_ONLY)")]
    Unsupported,
    #[error("invalid native MTP argument")]
    InvalidArgument,
    #[error("MTP hidden width mismatch")]
    HiddenWidthMismatch,
    #[error("MTP hidden state unavailable")]
    HiddenStateUnavailable,
    #[error("MTP sidecar decode failed")]
    DecodeFailed,
    #[error("MTP sidecar greedy sampling failed")]
    SamplingFailed,
    #[error("MTP native allocation failed")]
    OutOfMemory,
    #[error("MTP native operation failed unexpectedly")]
    Internal,
}

/// Native MTP failure carrying a categorised kind and backend diagnostic text.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MtpError {
    pub kind: MtpErrorKind,
    pub message: String,
}

impl fmt::Display for MtpError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        if self.message.is_empty() {
            formatter.write_str(&self.kind.to_string())
        } else {
            formatter.write_str(&self.message)
        }
    }
}

impl std::error::Error for MtpError {}

impl From<MtpDraftError> for MtpError {
    fn from(err: MtpDraftError) -> Self {
        let kind = match err {
            MtpDraftError::HiddenWidthMismatch => MtpErrorKind::HiddenWidthMismatch,
            MtpDraftError::OutOfMemory => MtpErrorKind::OutOfMemory,
            MtpDraftError::EmptyHiddenRow
            | MtpDraftError::InvalidHiddenRowLength
            | MtpDraftError::InvalidPosition
            | MtpDraftError::PositionOverflow
            | MtpDraftError::InvalidToken
            | MtpDraftError::InvalidDuration
            | MtpDraftError::AnchorOutOfRange
            | MtpDraftError::InvalidDepthCount
            | MtpDraftError::InvalidBatchCount
            | MtpDraftError::EmptyProposal
            | MtpDraftError::DraftLimitExceeded
            | MtpDraftError::Unavailable => MtpErrorKind::InvalidArgument,
            MtpDraftError::Internal => MtpErrorKind::Internal,
        };
        Self { kind, message: err.to_string() }
    }
}

fn mtp_native_result(status: sys::MtpErrorCode, message: String) -> Result<(), MtpError> {
    let kind = match status {
        sys::MtpErrorCode::Ok => return Ok(()),
        sys::MtpErrorCode::Unsupported => MtpErrorKind::Unsupported,
        sys::MtpErrorCode::InvalidArgument => MtpErrorKind::InvalidArgument,
        sys::MtpErrorCode::HiddenWidthMismatch => MtpErrorKind::HiddenWidthMismatch,
        sys::MtpErrorCode::HiddenStateUnavailable => MtpErrorKind::HiddenStateUnavailable,
        sys::MtpErrorCode::DecodeFailed => MtpErrorKind::DecodeFailed,
        sys::MtpErrorCode::SamplingFailed => MtpErrorKind::SamplingFailed,
        sys::MtpErrorCode::OutOfMemory => MtpErrorKind::OutOfMemory,
        _ => MtpErrorKind::Internal,
    };
    Err(MtpError { kind, message })
}

/// Whether NextN embeddings extraction writes only logit-marked rows or all batch rows.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum MtpNextnMaskMode {
    Unmasked,
    MaskedOnly,
}

impl From<MtpNextnMaskMode> for sys::MtpNextnMaskMode {
    fn from(mode: MtpNextnMaskMode) -> Self {
        match mode {
            MtpNextnMaskMode::Unmasked => Self::Unmasked,
            MtpNextnMaskMode::MaskedOnly => Self::MaskedOnly,
        }
    }
}

/// Named row slice `[row0, row0 + n_rows)` in a context's NextN device buffer.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
pub struct MtpNextnRowSlice {
    pub row0: i64,
    pub n_rows: i64,
}

impl From<MtpNextnRowSlice> for sys::MtpNextnRowSliceRecord {
    fn from(slice: MtpNextnRowSlice) -> Self {
        Self { row0: slice.row0, n_rows: slice.n_rows }
    }
}

/// Borrowed non-owning `llama_context*` handles for a single native MTP call.
///
/// `!Send + !Sync`: raw pointers are valid only on the caller's serialised call.
#[derive(Debug, Clone, Copy)]
pub struct MtpTargetHandles {
    pub target_ctx: *mut c_void,
    pub mtp_ctx: *mut c_void,
    pub sequence_id: i32,
    pub is_terminal_stage: bool,
}

impl MtpTargetHandles {
    fn to_sys(self) -> sys::mtp_ffi::BorrowedMtpTargetHandles {
        sys::mtp_ffi::BorrowedMtpTargetHandles {
            target_ctx: self.target_ctx.cast::<sys::BorrowedLlamaContext>(),
            mtp_ctx: self.mtp_ctx.cast::<sys::BorrowedLlamaContext>(),
            sequence_id: self.sequence_id,
            is_terminal_stage: self.is_terminal_stage,
        }
    }
}

/// Borrowed handles for configuring device-side NextN forwarding from `target_ctx` into `mtp_ctx`.
#[derive(Debug, Clone, Copy)]
pub struct MtpDeviceTransferConfig {
    pub target_ctx: *mut c_void,
    pub mtp_ctx: *mut c_void,
    pub enabled: bool,
}

impl MtpDeviceTransferConfig {
    fn to_sys(self) -> sys::mtp_ffi::BorrowedMtpDeviceTransferConfig {
        sys::mtp_ffi::BorrowedMtpDeviceTransferConfig {
            target_ctx: self.target_ctx.cast::<sys::BorrowedLlamaContext>(),
            mtp_ctx: self.mtp_ctx.cast::<sys::BorrowedLlamaContext>(),
            enabled: self.enabled,
        }
    }
}

/// Inputs for syncing decoded target tokens/embeddings into the MTP sidecar.
#[derive(Debug, Clone, Copy, Default)]
pub struct MtpSyncInput<'a> {
    pub token_ids: &'a [Token],
    pub input_embeddings: &'a [f32],
    pub token_count: usize,
    pub token_start: i32,
}

/// Request for proposing speculative draft tokens from the committed position.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct MtpProposeRequest {
    pub predicted_token: Token,
    pub max_draft_tokens: usize,
    pub session_pos: i32,
}

impl Default for MtpProposeRequest {
    fn default() -> Self {
        Self { predicted_token: Token(-1), max_draft_tokens: 0, session_pos: 0 }
    }
}

impl From<MtpProposeRequest> for sys::MtpProposeRequestRecord {
    fn from(req: MtpProposeRequest) -> Self {
        Self {
            predicted_token: req.predicted_token.0,
            max_draft_tokens: req.max_draft_tokens,
            session_pos: req.session_pos,
        }
    }
}

/// Request for proposing speculative draft tokens after a verified batch anchor row.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct MtpProposeAfterRowRequest {
    pub token_start: i32,
    pub anchor_row: usize,
    pub predicted_token: Token,
    pub max_draft_tokens: usize,
    pub verified_end: i32,
}

impl Default for MtpProposeAfterRowRequest {
    fn default() -> Self {
        Self { token_start: 0, anchor_row: 0, predicted_token: Token(-1), max_draft_tokens: 0, verified_end: 0 }
    }
}

impl From<MtpProposeAfterRowRequest> for sys::MtpProposeAfterRowRequestRecord {
    fn from(req: MtpProposeAfterRowRequest) -> Self {
        Self {
            token_start: req.token_start,
            anchor_row: req.anchor_row,
            predicted_token: req.predicted_token.0,
            max_draft_tokens: req.max_draft_tokens,
            verified_end: req.verified_end,
        }
    }
}

/// Reusable scratch buffers for native MTP sync and proposing (`skippy::llama::MtpScratch`).
///
/// Retains zero `llama_context*` pointers. Not thread-affine (`Send`), not `Sync`.
pub struct MtpScratch {
    handle: UniquePtr<sys::MtpScratchHandle>,
}

impl fmt::Debug for MtpScratch {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.debug_struct("MtpScratch").finish_non_exhaustive()
    }
}

impl MtpScratch {
    pub fn new() -> Result<Self, MtpError> {
        let result = sys::new_mtp_scratch();
        mtp_native_result(result.status, result.error)?;
        let handle = result.scratch;
        if handle.is_null() {
            return Err(MtpError { kind: MtpErrorKind::OutOfMemory, message: String::new() });
        }
        Ok(Self { handle })
    }

    pub fn clear(&mut self) {
        self.handle_mut().clear();
    }

    pub(crate) fn handle_mut(&mut self) -> Pin<&mut sys::MtpScratchHandle> {
        self.handle.pin_mut()
    }
}

/// Owns paired [`MtpPrefixState`] and reusable [`MtpScratch`] for driving a native MTP sidecar.
///
/// Retains zero `llama_context*` pointers across calls.
#[derive(Debug)]
pub struct MtpDrafter {
    state: MtpPrefixState,
    scratch: MtpScratch,
}

impl MtpDrafter {
    /// Allocates both prefix state and native scratch buffers. Returns `MtpErrorKind::Unsupported`
    /// in `SKIPPY_SYS_CORE_ONLY=1` builds.
    pub fn new(hidden_width: i32, initial_pos: i32) -> Result<Self, MtpError> {
        let scratch = MtpScratch::new()?;
        let state = MtpPrefixState::new(hidden_width, initial_pos)?;
        Ok(Self { state, scratch })
    }

    pub fn from_parts(state: MtpPrefixState, scratch: MtpScratch) -> Self {
        Self { state, scratch }
    }

    pub fn into_parts(self) -> (MtpPrefixState, MtpScratch) {
        (self.state, self.scratch)
    }

    pub fn state(&self) -> &MtpPrefixState {
        &self.state
    }

    pub fn state_mut(&mut self) -> &mut MtpPrefixState {
        &mut self.state
    }

    pub fn scratch(&self) -> &MtpScratch {
        &self.scratch
    }

    pub fn scratch_mut(&mut self) -> &mut MtpScratch {
        &mut self.scratch
    }

    /// Queries MTP runtime capabilities for `handles`.
    ///
    /// # Safety
    ///
    /// `handles.target_ctx` and (if non-null) `handles.mtp_ctx` must be valid `llama_context`
    /// pointers with exclusive access for the duration of this call.
    pub unsafe fn inspect_capabilities(handles: MtpTargetHandles) -> Result<MtpRuntimeCapabilities, MtpError> {
        unsafe { inspect_mtp_capabilities(handles) }
    }

    /// Clears sidecar sequence memory and resets `state` to `session_pos`.
    ///
    /// # Safety
    ///
    /// Context pointers inside `handles` must either be null or valid `llama_context*` with
    /// exclusive access for the duration of this call.
    pub unsafe fn clear(&mut self, handles: MtpTargetHandles, session_pos: i32) -> Result<(), MtpError> {
        unsafe { clear_mtp_state(handles, session_pos, &mut self.state) }
    }

    /// Trims sidecar sequence memory and rewinds `state` to `token_count`.
    ///
    /// # Safety
    ///
    /// Context pointers inside `handles` must either be null or valid `llama_context*` with
    /// exclusive access for the duration of this call.
    pub unsafe fn trim(&mut self, handles: MtpTargetHandles, token_count: i32) -> Result<(), MtpError> {
        unsafe { trim_mtp_state(handles, token_count, &mut self.state) }
    }

    /// Syncs target tokens/embeddings and pre-norm hidden rows into the sidecar.
    ///
    /// # Safety
    ///
    /// Non-null context pointers inside `handles` must be valid `llama_context*` with exclusive
    /// access for the duration of this call.
    pub unsafe fn sync(&mut self, handles: MtpTargetHandles, input: &MtpSyncInput<'_>) -> Result<(), MtpError> {
        unsafe { sync_mtp_target_inputs(handles, input, &mut self.state, &mut self.scratch) }
    }

    /// Proposes speculative draft tokens continuing from `request.predicted_token`.
    ///
    /// # Safety
    ///
    /// Non-null context pointers inside `handles` must be valid `llama_context*` with exclusive
    /// access for the duration of this call.
    pub unsafe fn propose(
        &mut self,
        handles: MtpTargetHandles,
        request: MtpProposeRequest,
    ) -> Result<MtpDraftProposal, MtpError> {
        unsafe { propose_mtp_next_draft(handles, request, &mut self.state, &mut self.scratch) }
    }

    /// Trims suffix rows past `request.anchor_row` if needed and proposes speculative draft tokens.
    ///
    /// # Safety
    ///
    /// Non-null context pointers inside `handles` must be valid `llama_context*` with exclusive
    /// access for the duration of this call.
    pub unsafe fn propose_after_row(
        &mut self,
        handles: MtpTargetHandles,
        request: MtpProposeAfterRowRequest,
    ) -> Result<MtpDraftProposal, MtpError> {
        unsafe { propose_mtp_after_row(handles, request, &mut self.state, &mut self.scratch) }
    }
}

/// Queries public `llama.h` model and context metadata to build [`MtpRuntimeCapabilities`].
///
/// # Safety
///
/// Non-null context pointers in `handles` must point to valid `llama_context` objects with
/// exclusive access for the duration of this call.
pub unsafe fn inspect_mtp_capabilities(handles: MtpTargetHandles) -> Result<MtpRuntimeCapabilities, MtpError> {
    let result = unsafe { sys::inspect_mtp_capabilities(handles.to_sys()) };
    mtp_native_result(result.status, result.error)?;
    Ok(result.capabilities.into())
}

/// Enables or disables NextN hidden-state extraction on `ctx`.
///
/// # Safety
///
/// `ctx` must either be null or point to a valid `llama_context` with exclusive access for the
/// duration of this call.
pub unsafe fn configure_nextn_embeddings(
    ctx: *mut c_void,
    enabled: bool,
    mask_mode: MtpNextnMaskMode,
) -> Result<(), MtpError> {
    let result =
        unsafe { sys::configure_nextn_embeddings(ctx.cast::<sys::BorrowedLlamaContext>(), enabled, mask_mode.into()) };
    mtp_native_result(result.status, result.error)
}

/// Configures device-side NextN hidden-state forwarding from `config.target_ctx` into `config.mtp_ctx`.
///
/// # Safety
///
/// Non-null context pointers in `config` must point to valid `llama_context` objects with
/// exclusive access for the duration of this call.
pub unsafe fn configure_nextn_device_transfer(config: MtpDeviceTransferConfig) -> Result<bool, MtpError> {
    let result = unsafe { sys::configure_nextn_device_transfer(config.to_sys()) };
    mtp_native_result(result.status, result.error)?;
    Ok(result.value)
}

/// Copies `slice.n_rows` of `ctx`'s NextN device buffer starting at `slice.row0` into `out`.
///
/// # Safety
///
/// `ctx` must either be null or point to a valid `llama_context` with exclusive access for the
/// duration of this call.
pub unsafe fn read_nextn_embeddings_rows(
    ctx: *mut c_void,
    slice: MtpNextnRowSlice,
    out: &mut [f32],
) -> Result<(), MtpError> {
    let result = unsafe { sys::read_nextn_embeddings_rows(ctx.cast::<sys::BorrowedLlamaContext>(), slice.into(), out) };
    mtp_native_result(result.status, result.error)
}

/// Uploads `slice.n_rows` into `ctx`'s NextN device buffer starting at `slice.row0`.
///
/// # Safety
///
/// `ctx` must either be null or point to a valid `llama_context` with exclusive access for the
/// duration of this call.
pub unsafe fn write_nextn_embeddings_rows(
    ctx: *mut c_void,
    slice: MtpNextnRowSlice,
    data: &[f32],
) -> Result<(), MtpError> {
    let result =
        unsafe { sys::write_nextn_embeddings_rows(ctx.cast::<sys::BorrowedLlamaContext>(), slice.into(), data) };
    mtp_native_result(result.status, result.error)
}

/// Greedy-samples a single non-suppressed token from row `row_index` of `ctx`.
///
/// # Safety
///
/// `model` and `ctx` must either be null or point to valid `llama_model` / `llama_context` objects
/// with exclusive access to `ctx` for the duration of this call.
pub unsafe fn greedy_sample_context(model: *const c_void, ctx: *mut c_void, row_index: i32) -> Result<Token, MtpError> {
    let result = unsafe {
        sys::greedy_sample_context(
            model.cast::<sys::BorrowedLlamaModel>(),
            ctx.cast::<sys::BorrowedLlamaContext>(),
            row_index,
        )
    };
    mtp_native_result(result.status, result.error)?;
    Ok(Token(result.token))
}

/// Clears MTP sidecar sequence memory and resets `state` to `session_pos`.
///
/// # Safety
///
/// Non-null context pointers in `handles` must point to valid `llama_context` objects with
/// exclusive access for the duration of this call.
pub unsafe fn clear_mtp_state(
    handles: MtpTargetHandles,
    session_pos: i32,
    state: &mut MtpPrefixState,
) -> Result<(), MtpError> {
    let result = unsafe { sys::clear_mtp_state(handles.to_sys(), session_pos, state.handle_mut()) };
    mtp_native_result(result.status, result.error)
}

/// Trims MTP sidecar sequence memory and rewinds `state` to `token_count`.
///
/// # Safety
///
/// Non-null context pointers in `handles` must point to valid `llama_context` objects with
/// exclusive access for the duration of this call.
pub unsafe fn trim_mtp_state(
    handles: MtpTargetHandles,
    token_count: i32,
    state: &mut MtpPrefixState,
) -> Result<(), MtpError> {
    let result = unsafe { sys::trim_mtp_state(handles.to_sys(), token_count, state.handle_mut()) };
    mtp_native_result(result.status, result.error)
}

/// Syncs target tokens or embeddings and pre-norm hidden rows into the MTP sidecar.
///
/// # Safety
///
/// Non-null context pointers in `handles` must point to valid `llama_context` objects with
/// exclusive access for the duration of this call.
pub unsafe fn sync_mtp_target_inputs(
    handles: MtpTargetHandles,
    input: &MtpSyncInput<'_>,
    state: &mut MtpPrefixState,
    scratch: &mut MtpScratch,
) -> Result<(), MtpError> {
    let result = unsafe {
        sys::sync_mtp_target_inputs(
            handles.to_sys(),
            sys::MtpSyncInputSpecRecord { token_start: input.token_start, token_count: input.token_count },
            tokens_as_native(input.token_ids),
            input.input_embeddings,
            state.handle_mut(),
            scratch.handle_mut(),
        )
    };
    mtp_native_result(result.status, result.error)
}

/// Proposes up to [`MTP_MAX_DRAFT_TOKENS`] speculative tokens continuing from `request.predicted_token`.
///
/// # Safety
///
/// Non-null context pointers in `handles` must point to valid `llama_context` objects with
/// exclusive access for the duration of this call.
pub unsafe fn propose_mtp_next_draft(
    handles: MtpTargetHandles,
    request: MtpProposeRequest,
    state: &mut MtpPrefixState,
    scratch: &mut MtpScratch,
) -> Result<MtpDraftProposal, MtpError> {
    let result = unsafe {
        sys::propose_mtp_next_draft(handles.to_sys(), request.into(), state.handle_mut(), scratch.handle_mut())
    };
    mtp_native_result(result.status, result.error)?;
    Ok(result.proposal.into())
}

/// Trims rejected suffix rows past `request.anchor_row` if needed and proposes speculative tokens.
///
/// # Safety
///
/// Non-null context pointers in `handles` must point to valid `llama_context` objects with
/// exclusive access for the duration of this call.
pub unsafe fn propose_mtp_after_row(
    handles: MtpTargetHandles,
    request: MtpProposeAfterRowRequest,
    state: &mut MtpPrefixState,
    scratch: &mut MtpScratch,
) -> Result<MtpDraftProposal, MtpError> {
    let result = unsafe {
        sys::propose_mtp_after_row(handles.to_sys(), request.into(), state.handle_mut(), scratch.handle_mut())
    };
    mtp_native_result(result.status, result.error)?;
    Ok(result.proposal.into())
}

// ---------------------------------------------------------------------------
// Native llama/verify_window Operations on StagedSession & Borrowed Context
// ---------------------------------------------------------------------------

/// Host-owned verify window checkpoints, batch scratch, and optional MTP prefix state
/// (`skippy::llama::VerifyWindowHostState`).
///
/// Retains zero `llama_context*` pointers across calls. Not thread-affine (`Send`), not `Sync`.
pub struct VerifyWindowHost {
    handle: UniquePtr<sys::VerifyWindowHostHandle>,
}

impl fmt::Debug for VerifyWindowHost {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.debug_struct("VerifyWindowHost").finish_non_exhaustive()
    }
}

impl VerifyWindowHost {
    pub fn new() -> Result<Self, StateError> {
        let res = sys::new_verify_window_host();
        state_result(res.status, res.error)?;
        Ok(Self { handle: res.host })
    }

    pub fn reset(&mut self) {
        self.handle.pin_mut().reset();
    }

    /// Syncs target tokens/embeddings and hidden rows into the host-owned MTP prefix state.
    ///
    /// # Safety
    ///
    /// Non-null context pointers in `handles` must point to valid `llama_context` objects with
    /// exclusive access for the duration of this call.
    pub unsafe fn sync_mtp_target_inputs(
        &mut self,
        handles: MtpTargetHandles,
        input: &MtpSyncInput<'_>,
    ) -> Result<(), MtpError> {
        let input_spec = sys::MtpSyncInputSpecRecord { token_count: input.token_count, token_start: input.token_start };
        let res = unsafe {
            self.handle.pin_mut().sync_mtp_target_inputs(
                handles.to_sys(),
                input_spec,
                tokens_as_native(input.token_ids),
                input.input_embeddings,
            )
        };
        mtp_native_result(res.status, res.error)
    }

    /// Proposes speculative draft tokens using the host-owned MTP prefix state and scratch.
    ///
    /// # Safety
    ///
    /// Non-null context pointers in `handles` must point to valid `llama_context` objects with
    /// exclusive access for the duration of this call.
    pub unsafe fn propose_mtp_next_draft(
        &mut self,
        handles: MtpTargetHandles,
        request: MtpProposeRequest,
    ) -> Result<MtpDraftProposal, MtpError> {
        let res = unsafe { self.handle.pin_mut().propose_mtp_next_draft(handles.to_sys(), request.into()) };
        mtp_native_result(res.status, res.error)?;
        Ok(res.proposal.into())
    }

    pub(crate) fn handle(&self) -> &sys::VerifyWindowHostHandle {
        &self.handle
    }

    pub(crate) fn handle_mut(&mut self) -> Pin<&mut sys::VerifyWindowHostHandle> {
        self.handle.pin_mut()
    }
}

/// Request for speculative verify-window execution with optional activation frame I/O and MTP drafting.
#[derive(Debug, Clone, Copy, Default)]
pub struct VerifyFrameRequest<'a> {
    pub tokens: &'a [Token],
    pub input_desc: Option<&'a ActivationFrameDescriptor>,
    pub input_payload: &'a [u8],
    pub emit_activation_frame: bool,
    pub is_terminal_stage: bool,
    pub max_draft_tokens: usize,
    pub stage_layer_start: i32,
    pub stage_layer_end: i32,
    pub producer_stage_index: i32,
    pub output_frontier_identity: [u8; 32],
    pub top_logprobs: Option<u32>,
    pub record_signal: bool,
}

/// Owned outputs from `verify_tokens_frame_sampled`.
#[derive(Debug, Clone)]
pub struct VerifyFrameOutput {
    pub predicted_tokens: Vec<Token>,
    pub output_desc: Option<ActivationFrameDescriptor>,
    pub output_payload: Vec<u8>,
    pub mtp_draft: MtpDraftProposal,
    pub sampled_logprobs: Vec<TokenLogprobs>,
    pub last_signal: Option<TokenSignal>,
}

/// Metadata returned by `verify_tokens_frame_sampled_into` after writing into
/// caller-owned token and activation payload buffers.
#[derive(Debug, Clone)]
pub struct VerifyFrameMetadata {
    pub output_desc: Option<ActivationFrameDescriptor>,
    pub mtp_draft: MtpDraftProposal,
    pub sampled_logprobs: Vec<TokenLogprobs>,
    pub last_signal: Option<TokenSignal>,
}

fn verify_frame_request_to_sys(request: &VerifyFrameRequest<'_>) -> sys::VerifyFrameRequestRecord {
    sys::VerifyFrameRequestRecord {
        has_input_desc: request.input_desc.is_some(),
        input_desc: request
            .input_desc
            .map(activation_frame_desc_to_sys)
            .unwrap_or_else(empty_activation_frame_desc_record),
        emit_activation_frame: request.emit_activation_frame,
        is_terminal_stage: request.is_terminal_stage,
        max_draft_tokens: request.max_draft_tokens,
        stage_layer_start: request.stage_layer_start,
        stage_layer_end: request.stage_layer_end,
        producer_stage_index: request.producer_stage_index,
        output_frontier_identity: request.output_frontier_identity,
        has_top_logprobs: request.top_logprobs.is_some(),
        top_logprobs: request.top_logprobs.unwrap_or(0),
        record_signal: request.record_signal,
    }
}

fn verify_frame_meta_from_sys(res: sys::VerifyFrameResult) -> Result<VerifyFrameMetadata, StateError> {
    let has_output_desc = res.has_output_desc;
    let output_desc = res.output_desc;
    let mtp_draft = res.mtp_draft;
    let sampled_logprobs = res.sampled_logprobs;
    let has_last_signal = res.has_last_signal;
    let last_signal = res.last_signal;
    state_result(res.status, res.error)?;
    Ok(VerifyFrameMetadata {
        output_desc: has_output_desc.then(|| activation_frame_desc_from_sys(output_desc)),
        mtp_draft: mtp_draft.into(),
        sampled_logprobs: sampled_logprobs.into_iter().map(session_logprobs_from_sys).collect(),
        last_signal: has_last_signal.then(|| token_signal_from_sys(last_signal)),
    })
}

impl StagedSession<'_> {
    /// Settles an active in-place verify window before a subsequent decode overwrites snapshots.
    pub fn settle_verify_before_decode(
        &mut self,
        host: &mut VerifyWindowHost,
        session_state: &SessionState,
    ) -> Result<(), StateError> {
        let (runtime, handle) = self.split_mut();
        let res = runtime.lock().pin_mut().staged_settle_verify_before_decode(
            handle,
            host.handle_mut(),
            session_state.handle(),
        );
        state_result(res.status, res.error)
    }

    /// Verifies `tokens` on this staged session, returning predicted next tokens per position.
    pub fn verify_tokens(
        &mut self,
        host: &mut VerifyWindowHost,
        session_state: &mut SessionState,
        tokens: &[Token],
    ) -> Result<Vec<Token>, StateError> {
        let mut predicted = Vec::with_capacity(tokens.len());
        self.verify_tokens_into(host, session_state, tokens, &mut predicted)?;
        Ok(predicted)
    }

    /// Verifies `tokens`, reusing `predicted_out`'s buffer capacity across calls.
    pub fn verify_tokens_into(
        &mut self,
        host: &mut VerifyWindowHost,
        session_state: &mut SessionState,
        tokens: &[Token],
        predicted_out: &mut Vec<Token>,
    ) -> Result<(), StateError> {
        let mut native_out = tokens_into_native(std::mem::take(predicted_out));
        let (runtime, handle) = self.split_mut();
        let res = runtime.lock().pin_mut().staged_verify_tokens(
            handle,
            host.handle_mut(),
            session_state.handle_mut(),
            tokens_as_native(tokens),
            &mut native_out,
        );
        *predicted_out = tokens_from_native(native_out);
        state_result(res.status, res.error)
    }

    /// Verifies `request.tokens` with optional sampler, activation frame I/O, and native MTP drafting.
    pub fn verify_tokens_frame_sampled(
        &mut self,
        host: &mut VerifyWindowHost,
        session_state: &mut SessionState,
        sampler: Option<&mut ChatSampler>,
        request: &VerifyFrameRequest<'_>,
    ) -> Result<VerifyFrameOutput, StateError> {
        let mut predicted = Vec::with_capacity(request.tokens.len());
        let mut output_payload = Vec::new();
        let meta = self.verify_tokens_frame_sampled_into(
            host,
            session_state,
            sampler,
            request,
            &mut predicted,
            &mut output_payload,
        )?;
        Ok(VerifyFrameOutput {
            predicted_tokens: predicted,
            output_desc: meta.output_desc,
            output_payload,
            mtp_draft: meta.mtp_draft,
            sampled_logprobs: meta.sampled_logprobs,
            last_signal: meta.last_signal,
        })
    }

    /// Framed sampled verify writing directly into caller-owned `predicted_out` and
    /// `output_payload_out` buffers to reuse capacity.
    pub fn verify_tokens_frame_sampled_into(
        &mut self,
        host: &mut VerifyWindowHost,
        session_state: &mut SessionState,
        sampler: Option<&mut ChatSampler>,
        request: &VerifyFrameRequest<'_>,
        predicted_out: &mut Vec<Token>,
        output_payload_out: &mut Vec<u8>,
    ) -> Result<VerifyFrameMetadata, StateError> {
        let sys_request = verify_frame_request_to_sys(request);
        let sampler_ptr = sampler.map_or(std::ptr::null_mut(), |s| s.as_sys_mut_ptr());
        let mut native_predicted = tokens_into_native(std::mem::take(predicted_out));
        let (runtime, handle) = self.split_mut();
        let res = unsafe {
            runtime.lock().pin_mut().staged_verify_tokens_frame_sampled(
                handle,
                host.handle_mut(),
                session_state.handle_mut(),
                sampler_ptr,
                tokens_as_native(request.tokens),
                &sys_request,
                request.input_payload,
                &mut native_predicted,
                output_payload_out,
            )
        };
        *predicted_out = tokens_from_native(native_predicted);
        verify_frame_meta_from_sys(res)
    }

    /// Trims session state back to `target` tokens.
    pub fn trim(
        &mut self,
        host: &mut VerifyWindowHost,
        session_state: &mut SessionState,
        sampler: Option<&mut ChatSampler>,
        target: i32,
    ) -> Result<(), StateError> {
        let sampler_ptr = sampler.map_or(std::ptr::null_mut(), |s| s.as_sys_mut_ptr());
        let (runtime, handle) = self.split_mut();
        let res = unsafe {
            runtime.lock().pin_mut().staged_trim_session(
                handle,
                host.handle_mut(),
                session_state.handle_mut(),
                sampler_ptr,
                target,
            )
        };
        state_result(res.status, res.error)
    }

    /// Retires the verify checkpoint matching exact window `[token_start, token_start + token_count)`.
    pub fn retire_verify_checkpoint(
        &mut self,
        host: &mut VerifyWindowHost,
        token_start: u64,
        token_count: u64,
    ) -> Result<(), StateError> {
        let (runtime, handle) = self.split_mut();
        let res = runtime.lock().pin_mut().staged_retire_verify_checkpoint(
            handle,
            host.handle_mut(),
            sys::VerifyRetireSpecRecord { token_start, token_count },
        );
        state_result(res.status, res.error)
    }

    /// Returns cumulative verify rollback counts (in-place vs checkpointed) on this staged session.
    pub fn verify_rollback_counts(&self, host: &VerifyWindowHost) -> Result<VerifyRollbackCounts, StateError> {
        let res = self.runtime().lock().staged_verify_rollback_counts(self.handle(), host.handle());
        state_result(res.status, res.error)?;
        Ok(VerifyRollbackCounts { in_place: res.counts.in_place, checkpointed: res.counts.checkpointed })
    }
}

/// Settles any active in-place verify window before a subsequent decode on a borrowed `skippy_session*`.
///
/// # Safety
///
/// `session` must be null or point to a valid `skippy_session` for the duration of this call.
pub unsafe fn borrowed_settle_verify_before_decode(
    session: *mut c_void,
    host: &mut VerifyWindowHost,
    session_state: &SessionState,
) -> Result<(), StateError> {
    let res = unsafe {
        sys::borrowed_settle_verify_before_decode(
            session.cast::<sys::BorrowedSkippySession>(),
            host.handle_mut(),
            session_state.handle(),
        )
    };
    state_result(res.status, res.error)
}

/// Verifies `tokens` on a borrowed `skippy_session*`.
///
/// # Safety
///
/// `session` must be null or point to a valid `skippy_session` for the duration of this call.
pub unsafe fn borrowed_verify_tokens(
    session: *mut c_void,
    host: &mut VerifyWindowHost,
    session_state: &mut SessionState,
    tokens: &[Token],
) -> Result<Vec<Token>, StateError> {
    let mut native_out = Vec::with_capacity(tokens.len());
    let res = unsafe {
        sys::borrowed_verify_tokens(
            session.cast::<sys::BorrowedSkippySession>(),
            host.handle_mut(),
            session_state.handle_mut(),
            tokens_as_native(tokens),
            &mut native_out,
        )
    };
    state_result(res.status, res.error)?;
    Ok(tokens_from_native(native_out))
}

/// Runs framed sampled speculative verification + optional MTP drafting on a borrowed `skippy_session*`.
///
/// # Safety
///
/// `session` must be null or point to a valid `skippy_session` for the duration of this call.
pub unsafe fn borrowed_verify_tokens_frame_sampled(
    session: *mut c_void,
    host: &mut VerifyWindowHost,
    session_state: &mut SessionState,
    sampler: Option<&mut ChatSampler>,
    request: &VerifyFrameRequest<'_>,
) -> Result<VerifyFrameOutput, StateError> {
    let sys_request = verify_frame_request_to_sys(request);
    let sampler_ptr = sampler.map_or(std::ptr::null_mut(), |s| s.as_sys_mut_ptr());
    let mut native_predicted = Vec::with_capacity(request.tokens.len());
    let mut output_payload = Vec::new();
    let res = unsafe {
        sys::borrowed_verify_tokens_frame_sampled(
            session.cast::<sys::BorrowedSkippySession>(),
            host.handle_mut(),
            session_state.handle_mut(),
            sampler_ptr,
            tokens_as_native(request.tokens),
            &sys_request,
            request.input_payload,
            &mut native_predicted,
            &mut output_payload,
        )
    };
    let meta = verify_frame_meta_from_sys(res)?;
    Ok(VerifyFrameOutput {
        predicted_tokens: tokens_from_native(native_predicted),
        output_desc: meta.output_desc,
        output_payload,
        mtp_draft: meta.mtp_draft,
        sampled_logprobs: meta.sampled_logprobs,
        last_signal: meta.last_signal,
    })
}

/// Trims a borrowed `skippy_session*`, sampler, and MTP prefix state back to `target` tokens.
///
/// # Safety
///
/// `session` must be null or point to a valid `skippy_session` for the duration of this call.
pub unsafe fn borrowed_trim_session(
    session: *mut c_void,
    host: &mut VerifyWindowHost,
    session_state: &mut SessionState,
    sampler: Option<&mut ChatSampler>,
    target: i32,
) -> Result<(), StateError> {
    let sampler_ptr = sampler.map_or(std::ptr::null_mut(), |s| s.as_sys_mut_ptr());
    let res = unsafe {
        sys::borrowed_trim_session(
            session.cast::<sys::BorrowedSkippySession>(),
            host.handle_mut(),
            session_state.handle_mut(),
            sampler_ptr,
            target,
        )
    };
    state_result(res.status, res.error)
}

/// Retires an exact verify checkpoint window on a borrowed `skippy_session*`.
///
/// # Safety
///
/// `session` must be null or point to a valid `skippy_session` for the duration of this call.
pub unsafe fn borrowed_retire_verify_checkpoint(
    session: *mut c_void,
    host: &mut VerifyWindowHost,
    token_start: u64,
    token_count: u64,
) -> Result<(), StateError> {
    let res = unsafe {
        sys::borrowed_retire_verify_checkpoint(
            session.cast::<sys::BorrowedSkippySession>(),
            host.handle_mut(),
            sys::VerifyRetireSpecRecord { token_start, token_count },
        )
    };
    state_result(res.status, res.error)
}

/// Returns cumulative verify rollback counts on a borrowed `skippy_session*`.
///
/// # Safety
///
/// `session` must be null or point to a valid `skippy_session` for the duration of this call.
pub unsafe fn borrowed_verify_rollback_counts(
    session: *const c_void,
    host: &VerifyWindowHost,
) -> Result<VerifyRollbackCounts, StateError> {
    let res =
        unsafe { sys::borrowed_verify_rollback_counts(session.cast::<sys::BorrowedSkippySession>(), host.handle()) };
    state_result(res.status, res.error)?;
    Ok(VerifyRollbackCounts { in_place: res.counts.in_place, checkpointed: res.counts.checkpointed })
}

/// Returns the non-owning companion MTP sidecar `llama_context*` attached to `ctx`, if any.
///
/// # Safety
///
/// `ctx` must either be null or point to a valid `llama_context` for the duration of this call.
pub unsafe fn companion_mtp_context(ctx: *const c_void) -> *mut c_void {
    unsafe { sys::companion_mtp_context(ctx.cast::<sys::BorrowedLlamaContext>()).cast() }
}

/// Enables or disables external MTP embedding capture on `ctx`.
///
/// # Safety
///
/// `ctx` must either be null or point to a valid `llama_context` for the duration of this call.
pub unsafe fn configure_external_mtp_capture(ctx: *mut c_void, enable: bool) -> Result<(), MtpError> {
    let res = unsafe { sys::configure_external_mtp_capture(ctx.cast::<sys::BorrowedLlamaContext>(), enable) };
    mtp_native_result(res.status, res.error)
}

/// Takes any external MTP embeddings captured during the previous decode on `ctx`.
///
/// # Safety
///
/// `ctx` must either be null or point to a valid `llama_context` for the duration of this call.
pub unsafe fn take_external_mtp_embeddings(ctx: *mut c_void) -> Result<Option<Vec<f32>>, MtpError> {
    let res = unsafe { sys::take_external_mtp_embeddings(ctx.cast::<sys::BorrowedLlamaContext>()) };
    mtp_native_result(res.status, res.error)?;
    Ok((!res.data.is_empty()).then_some(res.data))
}

fn empty_activation_frame_desc_record() -> sys::ActivationFrameDescRecord {
    sys::ActivationFrameDescRecord {
        version: 0,
        producer_stage_index: 0,
        layer_start: 0,
        layer_end: 0,
        token_count: 0,
        sequence_count: 0,
        frontier_identity: [0; 32],
        parts: Vec::new(),
        payload_bytes: 0,
    }
}

/// Synchronizes `ctx` and removes tokens at positions `>= pos_start` from sequence `seq_id`.
///
/// # Safety
///
/// `ctx` must either be null or point to a valid `llama_context` with exclusive access for the
/// duration of this call.
pub unsafe fn borrowed_trim_sequence(ctx: *mut c_void, seq_id: i32, pos_start: i32) -> Result<(), StateError> {
    let res = unsafe {
        sys::borrowed_trim_sequence(
            ctx.cast::<sys::BorrowedLlamaContext>(),
            sys::BorrowedTrimSequenceSpecRecord { seq_id, pos_start },
        )
    };
    state_result(res.status, res.error)
}
