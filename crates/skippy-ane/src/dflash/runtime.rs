//! Stateful draft execution and lane state for a compiled DFlash profile.

use std::collections::VecDeque;
use std::fs::File;
use std::ops::{Deref, DerefMut};
use std::path::Path;
use std::ptr::{self, NonNull};
use std::sync::atomic::{AtomicBool, AtomicI32, AtomicPtr, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::time::{Duration, Instant};

use anyhow::{Context, Result, anyhow, bail};
use half::f16;
use memmap2::Mmap;
use serde::Deserialize;
#[cfg(feature = "ane-scheduler")]
use skippy_ane_scheduler::ane_scheduler::{
    AneAssignment, AneCostUnits, AneGrant, AneModelKey, AnePool, AnePriority, AneRequest,
    AneScheduler, AneWorkload,
};

use super::gguf_rows::{GgufOutputHeadProjector, GgufRowMatrix, OutputHeadProjector};
use super::profile::DFlashProfile;

#[path = "coreml.rs"]
mod coreml;

#[cfg(any(test, feature = "test-support"))]
use coreml::MockCoreMlModels;
use coreml::{
    CoreMlExecScratch, CoreMlLaneState, CoreMlModels, OutputKind, PredictOutput, ProposeBucketSpec,
};

#[cfg(feature = "ane-scheduler")]
fn ane_model_key_for_package(
    model: &Path,
    layers: usize,
    width: usize,
    context: usize,
    max_bucket_rows: usize,
) -> AneModelKey {
    let canonical = std::fs::canonicalize(model).unwrap_or_else(|_| model.to_path_buf());
    let path_bytes = canonical.as_os_str().as_encoded_bytes();
    let mut key_bytes = Vec::with_capacity(8 + path_bytes.len() + 32);
    key_bytes.extend_from_slice(&(path_bytes.len() as u64).to_le_bytes());
    key_bytes.extend_from_slice(path_bytes);
    for dim in [layers, width, context, max_bucket_rows] {
        key_bytes.extend_from_slice(&(dim as u64).to_le_bytes());
    }
    AneModelKey::from_bytes(&key_bytes)
}

struct FeatureRow {
    position: i32,
    values: Vec<u16>,
}

struct WaiterGuard<'a>(&'a AtomicUsize);

impl<'a> WaiterGuard<'a> {
    fn enter(waiters: &'a AtomicUsize) -> Self {
        waiters.fetch_add(1, Ordering::SeqCst);
        Self(waiters)
    }
}

impl Drop for WaiterGuard<'_> {
    fn drop(&mut self) {
        self.0.fetch_sub(1, Ordering::SeqCst);
    }
}

#[cfg(not(feature = "ane-scheduler"))]
struct DirectExecSlot<T: Send> {
    ptr: AtomicPtr<T>,
    waiters: AtomicUsize,
    wait_lock: Mutex<()>,
    wait_cv: Condvar,
}

#[cfg(not(feature = "ane-scheduler"))]
// SAFETY: `ptr` uniquely owns a heap-allocated `T: Send` when non-null and grants
// `&mut T` to at most one `DirectExecCheckout` at a time.
unsafe impl<T: Send> Send for DirectExecSlot<T> {}

#[cfg(not(feature = "ane-scheduler"))]
// SAFETY: Concurrent callers claim `ptr` via `swap(null_mut(), SeqCst)` and coordinate
// wait/wake via `waiters`, `wait_lock`, and `wait_cv` with `SeqCst` ordering.
unsafe impl<T: Send> Sync for DirectExecSlot<T> {}

#[cfg(not(feature = "ane-scheduler"))]
struct DirectExecCheckout<'a, T: Send> {
    slot: &'a DirectExecSlot<T>,
    ptr: NonNull<T>,
}

#[cfg(not(feature = "ane-scheduler"))]
impl<T: Send> Deref for DirectExecCheckout<'_, T> {
    type Target = T;

    fn deref(&self) -> &Self::Target {
        // SAFETY: `ptr` was atomically taken from `slot.ptr`, giving exclusive access.
        unsafe { self.ptr.as_ref() }
    }
}

#[cfg(not(feature = "ane-scheduler"))]
impl<T: Send> DerefMut for DirectExecCheckout<'_, T> {
    fn deref_mut(&mut self) -> &mut Self::Target {
        // SAFETY: `ptr` was atomically taken from `slot.ptr` and `&mut self` is unique.
        unsafe { self.ptr.as_mut() }
    }
}

#[cfg(not(feature = "ane-scheduler"))]
impl<T: Send> Drop for DirectExecCheckout<'_, T> {
    fn drop(&mut self) {
        self.slot.ptr.store(self.ptr.as_ptr(), Ordering::SeqCst);
        if self.slot.waiters.load(Ordering::SeqCst) > 0 {
            let _guard = self
                .slot
                .wait_lock
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            self.slot.wait_cv.notify_one();
        }
    }
}

#[cfg(not(feature = "ane-scheduler"))]
impl<T: Send> DirectExecSlot<T> {
    fn new(value: T) -> Self {
        Self {
            ptr: AtomicPtr::new(Box::into_raw(Box::new(value))),
            waiters: AtomicUsize::new(0),
            wait_lock: Mutex::new(()),
            wait_cv: Condvar::new(),
        }
    }

    fn checkout(&self) -> DirectExecCheckout<'_, T> {
        if let Some(ptr) = NonNull::new(self.ptr.swap(ptr::null_mut(), Ordering::SeqCst)) {
            return DirectExecCheckout { slot: self, ptr };
        }
        let _waiter = WaiterGuard::enter(&self.waiters);
        let mut guard = self
            .wait_lock
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let ptr = loop {
            if let Some(ptr) = NonNull::new(self.ptr.swap(ptr::null_mut(), Ordering::SeqCst)) {
                break ptr;
            }
            guard = self
                .wait_cv
                .wait(guard)
                .unwrap_or_else(|poisoned| poisoned.into_inner());
        };
        drop(guard);
        DirectExecCheckout { slot: self, ptr }
    }
}

#[cfg(not(feature = "ane-scheduler"))]
impl<T: Send> Drop for DirectExecSlot<T> {
    fn drop(&mut self) {
        let ptr = std::mem::replace(self.ptr.get_mut(), ptr::null_mut());
        if !ptr.is_null() {
            // SAFETY: `ptr` was allocated with `Box::into_raw` in `DirectExecSlot::new`
            // and is non-null once no `DirectExecCheckout` borrows `self`.
            unsafe { drop(Box::from_raw(ptr)) };
        }
    }
}

struct AneLane {
    pending: VecDeque<FeatureRow>,
    slots: Vec<Option<i32>>,
    coreml_state: CoreMlLaneState,
}

struct LaneSlot {
    ptr: AtomicPtr<AneLane>,
    generation: AtomicU64,
    pending_clear: AtomicBool,
    pending_truncate: AtomicI32,
    waiters: AtomicUsize,
    wait_lock: Mutex<()>,
    wait_cv: Condvar,
}

// SAFETY: `ptr` uniquely owns one heap-allocated `AneLane` when non-null and grants
// `&mut AneLane` to at most one caller at a time.
unsafe impl Send for LaneSlot {}

// SAFETY: Concurrent callers claim `ptr` atomically, coordinate wait/wake with
// `waiters`/`wait_lock`/`wait_cv`, and coalesce non-blocking clears/truncates via
// atomic pending flags drained on checkout/drop.
unsafe impl Sync for LaneSlot {}

struct CheckedOutLane<'a> {
    slot: &'a LaneSlot,
    coreml: &'a CoreMlModels,
    ptr: NonNull<AneLane>,
}

impl Deref for CheckedOutLane<'_> {
    type Target = AneLane;

    fn deref(&self) -> &Self::Target {
        // SAFETY: `ptr` was atomically taken from `slot.ptr`, giving exclusive access.
        unsafe { self.ptr.as_ref() }
    }
}

impl DerefMut for CheckedOutLane<'_> {
    fn deref_mut(&mut self) -> &mut Self::Target {
        // SAFETY: `ptr` was atomically taken from `slot.ptr` and `&mut self` is unique.
        unsafe { self.ptr.as_mut() }
    }
}

impl Drop for CheckedOutLane<'_> {
    fn drop(&mut self) {
        struct NotifyWaiters<'a>(&'a LaneSlot);

        impl Drop for NotifyWaiters<'_> {
            fn drop(&mut self) {
                if self.0.waiters.load(Ordering::SeqCst) > 0 {
                    let _guard = self
                        .0
                        .wait_lock
                        .lock()
                        .unwrap_or_else(|poisoned| poisoned.into_inner());
                    self.0.wait_cv.notify_all();
                }
            }
        }

        let _notify = NotifyWaiters(self.slot);
        // Preserve Dekker ordering: store `ptr` with `SeqCst` before draining or
        // reading `waiters` in `NotifyWaiters`.
        self.slot.ptr.store(self.ptr.as_ptr(), Ordering::SeqCst);
        if std::thread::panicking() {
            let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                self.slot.drain_pending(self.coreml);
            }));
        } else {
            self.slot.drain_pending(self.coreml);
        }
    }
}

impl LaneSlot {
    fn new(lane: AneLane) -> Self {
        Self {
            ptr: AtomicPtr::new(Box::into_raw(Box::new(lane))),
            generation: AtomicU64::new(0),
            pending_clear: AtomicBool::new(false),
            pending_truncate: AtomicI32::new(i32::MAX),
            waiters: AtomicUsize::new(0),
            wait_lock: Mutex::new(()),
            wait_cv: Condvar::new(),
        }
    }

    fn generation(&self) -> u64 {
        self.generation.load(Ordering::Acquire)
    }

    fn has_pending(&self) -> bool {
        self.pending_clear.load(Ordering::SeqCst)
            || self.pending_truncate.load(Ordering::SeqCst) < i32::MAX
    }

    fn apply_pending(&self, lane: &mut AneLane, coreml: &CoreMlModels) {
        let clear = self.pending_clear.swap(false, Ordering::AcqRel);
        let truncate_pos = self.pending_truncate.swap(i32::MAX, Ordering::AcqRel);
        if clear {
            clear_lane(lane, coreml);
        } else if truncate_pos < i32::MAX {
            truncate_lane(lane, truncate_pos);
        }
    }

    fn try_checkout<'a>(&'a self, coreml: &'a CoreMlModels) -> Option<CheckedOutLane<'a>> {
        let ptr = NonNull::new(self.ptr.swap(ptr::null_mut(), Ordering::AcqRel))?;
        let mut checked_out = CheckedOutLane {
            slot: self,
            coreml,
            ptr,
        };
        self.apply_pending(&mut checked_out, coreml);
        Some(checked_out)
    }

    fn checkout_blocking<'a>(&'a self, coreml: &'a CoreMlModels) -> CheckedOutLane<'a> {
        if let Some(checked_out) = self.try_checkout(coreml) {
            return checked_out;
        }
        let _waiter = WaiterGuard::enter(&self.waiters);
        let mut guard = self
            .wait_lock
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let ptr = loop {
            if let Some(ptr) = NonNull::new(self.ptr.swap(ptr::null_mut(), Ordering::SeqCst)) {
                break ptr;
            }
            guard = self
                .wait_cv
                .wait(guard)
                .unwrap_or_else(|poisoned| poisoned.into_inner());
        };
        drop(guard);
        let mut checked_out = CheckedOutLane {
            slot: self,
            coreml,
            ptr,
        };
        self.apply_pending(&mut checked_out, coreml);
        checked_out
    }

    fn drain_pending(&self, coreml: &CoreMlModels) {
        struct PtrGuard<'a> {
            slot: &'a LaneSlot,
            ptr: NonNull<AneLane>,
        }

        impl Drop for PtrGuard<'_> {
            fn drop(&mut self) {
                self.slot.ptr.store(self.ptr.as_ptr(), Ordering::SeqCst);
            }
        }

        while self.has_pending() {
            let Some(ptr) = NonNull::new(self.ptr.swap(ptr::null_mut(), Ordering::AcqRel)) else {
                return;
            };
            let mut guard = PtrGuard { slot: self, ptr };
            // SAFETY: `ptr` was atomically taken from `self.ptr`, giving exclusive access.
            unsafe { self.apply_pending(guard.ptr.as_mut(), coreml) };
            drop(guard);
        }
    }

    fn truncate(&self, position: i32, coreml: &CoreMlModels) {
        self.generation.fetch_add(1, Ordering::AcqRel);
        self.pending_truncate.fetch_min(position, Ordering::SeqCst);
        std::sync::atomic::fence(Ordering::SeqCst);
        drop(self.try_checkout(coreml));
    }

    fn clear(&self, coreml: &CoreMlModels) {
        self.generation.fetch_add(1, Ordering::AcqRel);
        self.pending_clear.store(true, Ordering::SeqCst);
        std::sync::atomic::fence(Ordering::SeqCst);
        drop(self.try_checkout(coreml));
    }

    fn clear_if_generation(&self, expected: u64, coreml: &CoreMlModels) {
        if self.generation() != expected {
            return;
        }
        let mut lane = self.checkout_blocking(coreml);
        if self
            .generation
            .compare_exchange(expected, expected + 1, Ordering::AcqRel, Ordering::Acquire)
            .is_err()
        {
            return;
        }
        clear_lane(&mut lane, coreml);
    }

    fn reclaim(&mut self) {
        let ptr = std::mem::replace(self.ptr.get_mut(), ptr::null_mut());
        if !ptr.is_null() {
            // SAFETY: `ptr` was allocated with `Box::into_raw` in `LaneSlot::new` and is
            // non-null once no `CheckedOutLane` borrows `self`.
            unsafe { drop(Box::from_raw(ptr)) };
        }
    }
}

/// Draft tokens returned by ANE DFlash and any lazy pre-propose ingest duration.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct AneProposal {
    pub tokens: Vec<i32>,
    pub ingest_elapsed: Duration,
}

/// Completed ANE body output before output-head projection, allowing a
/// scheduler to batch multiple lanes' hidden states into one head projection.
pub enum PendingAneOutput {
    Tokens(AneProposal),
    HiddenStates {
        rows: usize,
        width: usize,
        data: Vec<f32>,
        vocabulary: usize,
        ingest_elapsed: Duration,
    },
}

/// Output and pure Core ML execution duration (excluding scheduler/pool/lane
/// wait) returned by [`AneDraft::ingest_and_propose_body`].
pub struct AneBodyOutcome {
    pub output: PendingAneOutput,
    pub compute_elapsed: Duration,
}

/// Completed Core ML prediction ready for host-side head projection and token validation
/// outside ANE scheduler, pool, and lane locks.
pub struct PendingAneProposal {
    raw: PredictOutput,
    output_projector: Option<Arc<dyn OutputHeadProjector>>,
    max_tokens: usize,
    vocabulary: usize,
    ingest_elapsed: Duration,
}

fn validate_ane_tokens(tokens: &[i32], vocabulary: usize) -> Result<()> {
    if tokens
        .iter()
        .any(|&token| token < 0 || token as usize >= vocabulary)
    {
        bail!("ANE DFlash returned a token outside the target vocabulary");
    }
    Ok(())
}

fn project_and_validate_tokens(
    data: &[f32],
    rows: usize,
    width: usize,
    max_tokens: Option<usize>,
    vocabulary: usize,
    projector: Option<&dyn OutputHeadProjector>,
    cancel: Option<&AtomicBool>,
) -> Result<Vec<i32>> {
    let projector = projector.context("body_only ANE draft requires an OutputHeadProjector")?;
    let mut tokens = crate::trace_span("ane.dflash.head_project", || {
        projector.project_argmax_cancellable(data, rows, width, cancel)
    })?;
    if let Some(limit) = max_tokens {
        tokens.truncate(limit);
    }
    validate_ane_tokens(&tokens, vocabulary)?;
    Ok(tokens)
}

impl PendingAneProposal {
    /// Extracts raw hidden states (truncated to `max_tokens` rows) or validated
    /// tokens so callers can batch output-head projection across multiple lanes.
    pub fn into_output(self) -> Result<PendingAneOutput> {
        match self.raw {
            PredictOutput::Tokens(mut tokens) => {
                tokens.truncate(self.max_tokens);
                validate_ane_tokens(&tokens, self.vocabulary)?;
                Ok(PendingAneOutput::Tokens(AneProposal {
                    tokens,
                    ingest_elapsed: self.ingest_elapsed,
                }))
            }
            PredictOutput::HiddenStates {
                rows,
                width,
                mut data,
            } => {
                let keep_rows = rows.min(self.max_tokens);
                let keep_len = keep_rows
                    .checked_mul(width)
                    .context("ANE DFlash hidden buffer length overflow")?;
                if data.len() < keep_len {
                    bail!(
                        "ANE DFlash hidden buffer length {} < expected {keep_len}",
                        data.len()
                    );
                }
                data.truncate(keep_len);
                Ok(PendingAneOutput::HiddenStates {
                    rows: keep_rows,
                    width,
                    data,
                    vocabulary: self.vocabulary,
                    ingest_elapsed: self.ingest_elapsed,
                })
            }
        }
    }

    /// Projects hidden states (when `body_only`) and validates the resulting draft tokens.
    pub fn finish(self) -> Result<AneProposal> {
        self.finish_with_cancel(None)
    }

    /// Variant of [`PendingAneProposal::finish`] that honours cooperative cancellation
    /// before and during host output-head projection.
    pub fn finish_with_cancel(self, cancel: Option<&AtomicBool>) -> Result<AneProposal> {
        if cancel.is_some_and(|flag| flag.load(Ordering::Relaxed)) {
            bail!("ANE DFlash output head projection cancelled");
        }
        let tokens = match self.raw {
            PredictOutput::Tokens(mut tokens) => {
                tokens.truncate(self.max_tokens);
                validate_ane_tokens(&tokens, self.vocabulary)?;
                tokens
            }
            PredictOutput::HiddenStates { rows, width, data } => project_and_validate_tokens(
                &data,
                rows,
                width,
                Some(self.max_tokens),
                self.vocabulary,
                self.output_projector.as_deref(),
                cancel,
            )?,
        };
        Ok(AneProposal {
            tokens,
            ingest_elapsed: self.ingest_elapsed,
        })
    }
}

fn clear_lane(lane: &mut AneLane, coreml: &CoreMlModels) {
    lane.pending.clear();
    lane.slots.fill(None);
    lane.coreml_state = coreml.new_lane_state();
}

fn truncate_lane(lane: &mut AneLane, truncate_pos: i32) {
    lane.pending.retain(|row| row.position < truncate_pos);
    for slot in &mut lane.slots {
        if slot.is_some_and(|value| value >= truncate_pos) {
            *slot = None;
        }
    }
}

#[derive(Deserialize)]
struct ProposeBucketMeta {
    function: String,
    rows: usize,
}

#[derive(Deserialize)]
struct PackageMetadata {
    format_version: u32,
    draft_sha256: String,
    #[serde(default)]
    target_sha256: Option<String>,
    #[serde(default)]
    target_fingerprint: Option<String>,
    #[serde(default)]
    embeddings_sha256: Option<String>,
    #[serde(default)]
    body_only: bool,
    context: usize,
    rows: usize,
    #[serde(default)]
    propose_buckets: Vec<ProposeBucketMeta>,
    #[serde(default)]
    ingest_rows: Option<usize>,
    token_output: bool,
    taps: Vec<u32>,
    profile: DFlashProfile,
}

enum EmbeddingTable {
    MmapF16 {
        mmap: Mmap,
        vocabulary: usize,
        width: usize,
    },
    Gguf(GgufRowMatrix),
}

impl EmbeddingTable {
    fn open(path: &Path, vocabulary: usize, width: usize) -> Result<Self> {
        let expected_bytes = vocabulary
            .checked_mul(width)
            .and_then(|elements| elements.checked_mul(2))
            .context("ANE target embeddings size overflow")?;
        let expected_u64 = u64::try_from(expected_bytes).context("embeddings size exceeds u64")?;
        let file = File::open(path)
            .with_context(|| format!("open ANE target embeddings {}", path.display()))?;
        if file.metadata()?.len() != expected_u64 {
            bail!("ANE target embeddings have the wrong size");
        }
        // SAFETY: the embeddings table is read-only after conversion and its
        // exact byte length is verified against `vocabulary * width * 2`.
        let mmap = unsafe { Mmap::map(&file) }
            .with_context(|| format!("mmap ANE target embeddings {}", path.display()))?;
        if mmap.len() != expected_bytes {
            bail!("ANE target embeddings have the wrong size");
        }
        Ok(Self::MmapF16 {
            mmap,
            vocabulary,
            width,
        })
    }

    fn open_gguf(
        draft_path: &Path,
        target_path: &Path,
        vocabulary: usize,
        width: usize,
        scale: f32,
    ) -> Result<Self> {
        Ok(Self::Gguf(GgufRowMatrix::open_from_pair(
            draft_path,
            target_path,
            &["token_embd.weight"],
            vocabulary,
            width,
            scale,
        )?))
    }

    fn read_into(&self, token: i32, dst: &mut [u16]) -> Result<()> {
        match self {
            Self::MmapF16 {
                mmap,
                vocabulary,
                width,
            } => {
                if dst.len() != *width {
                    bail!("ANE DFlash anchor buffer length mismatch");
                }
                let token = usize::try_from(token)
                    .ok()
                    .filter(|&token| token < *vocabulary)
                    .ok_or_else(|| anyhow!("ANE DFlash anchor token {token} is invalid"))?;
                let row_bytes = *width * 2;
                let start = token
                    .checked_mul(row_bytes)
                    .context("ANE DFlash embedding offset overflow")?;
                let end = start
                    .checked_add(row_bytes)
                    .context("ANE DFlash embedding range overflow")?;
                let bytes = mmap
                    .get(start..end)
                    .context("ANE DFlash embedding slice out of bounds")?;
                for (slot, chunk) in dst.iter_mut().zip(bytes.as_chunks::<2>().0) {
                    *slot = u16::from_le_bytes(*chunk);
                }
                Ok(())
            }
            Self::Gguf(matrix) => {
                let row = usize::try_from(token)
                    .map_err(|_| anyhow!("ANE DFlash anchor token {token} is invalid"))?;
                matrix.read_row_fp16_bits(row, dst)
            }
        }
    }
}

struct IngestScratchBuffers {
    rows: usize,
    features: Vec<u16>,
    write: Vec<u16>,
    ctx_positions: Vec<i32>,
    ctx_cos: Vec<u16>,
    ctx_sin: Vec<u16>,
}

impl IngestScratchBuffers {
    fn new(context: usize, ingest_rows: usize, profile: &DFlashProfile) -> Result<Self> {
        let feature_width = profile
            .feature_width()
            .context("invalid DFlash feature width")?;
        Ok(Self {
            rows: ingest_rows,
            features: vec![0u16; feature_width * ingest_rows],
            write: vec![0u16; ingest_rows * context],
            ctx_positions: vec![0i32; ingest_rows],
            ctx_cos: vec![0u16; ingest_rows * profile.rotary_width],
            ctx_sin: vec![0u16; ingest_rows * profile.rotary_width],
        })
    }
}

struct ProposeScratchBuffers {
    rows: usize,
    features: Vec<u16>,
    write: Vec<u16>,
    ctx_positions: Vec<i32>,
    query_positions: Vec<i32>,
    ctx_cos: Vec<u16>,
    ctx_sin: Vec<u16>,
    q_cos: Vec<u16>,
    q_sin: Vec<u16>,
    mask: Vec<u16>,
}

impl ProposeScratchBuffers {
    fn new(context: usize, rows: usize, profile: &DFlashProfile) -> Result<Self> {
        let feature_width = profile
            .feature_width()
            .context("invalid DFlash feature width")?;
        Ok(Self {
            rows,
            features: vec![0u16; feature_width * rows],
            write: vec![0u16; rows * context],
            ctx_positions: vec![0i32; rows],
            query_positions: vec![0i32; rows],
            ctx_cos: vec![0u16; rows * profile.rotary_width],
            ctx_sin: vec![0u16; rows * profile.rotary_width],
            q_cos: vec![0u16; rows * profile.rotary_width],
            q_sin: vec![0u16; rows * profile.rotary_width],
            mask: vec![f16::MIN.to_bits(); rows * (context + rows)],
        })
    }
}

struct ScratchBuffers {
    anchor: Vec<u16>,
    slots: Vec<Option<i32>>,
    pending_rows: Vec<FeatureRow>,
    propose: Vec<ProposeScratchBuffers>,
    ingest: Option<IngestScratchBuffers>,
}

impl ScratchBuffers {
    fn new(
        context: usize,
        bucket_rows: &[usize],
        ingest_rows: Option<usize>,
        profile: &DFlashProfile,
    ) -> Result<Self> {
        let propose = bucket_rows
            .iter()
            .map(|&rows| ProposeScratchBuffers::new(context, rows, profile))
            .collect::<Result<Vec<_>>>()?;
        let ingest = ingest_rows
            .map(|n| IngestScratchBuffers::new(context, n, profile))
            .transpose()?;
        Ok(Self {
            anchor: vec![0u16; profile.width],
            slots: vec![None; context],
            pending_rows: Vec::with_capacity(context),
            propose,
            ingest,
        })
    }
}

struct DraftExecScratch {
    host: ScratchBuffers,
    coreml: CoreMlExecScratch,
}

/// One compiled model and one independent Core ML state per Skippy lane.
pub struct AneDraft {
    coreml: CoreMlModels,
    embeddings: EmbeddingTable,
    output_projector: Option<Arc<dyn OutputHeadProjector>>,
    #[cfg(feature = "ane-scheduler")]
    scheduler: Arc<AneScheduler>,
    #[cfg(feature = "ane-scheduler")]
    model_key: AneModelKey,
    #[cfg(feature = "ane-scheduler")]
    cost_units: AneCostUnits,
    #[cfg(feature = "ane-scheduler")]
    resident_warm: AtomicBool,
    #[cfg(feature = "ane-scheduler")]
    exec_pool: AnePool<DraftExecScratch>,
    #[cfg(not(feature = "ane-scheduler"))]
    exec_slot: DirectExecSlot<DraftExecScratch>,
    #[cfg(feature = "conversion")]
    _package_dir: Option<tempfile::TempDir>,
    context: usize,
    profile: DFlashProfile,
    max_proposals: usize,
    lanes: Vec<LaneSlot>,
}

impl Drop for AneDraft {
    fn drop(&mut self) {
        for lane in &mut self.lanes {
            lane.reclaim();
        }
    }
}

// Compile-time guard verifying `AneDraft` stays `Send + Sync` without unsafe overrides.
const _: fn() = || {
    fn assert_send_sync<T: Send + Sync>() {}
    assert_send_sync::<AneDraft>();
};

/// Local GGUF pair and Core ML graph dimensions for load-time conversion.
#[cfg(feature = "conversion")]
pub struct PairedGguf<'a> {
    pub draft: &'a Path,
    pub target: &'a Path,
    pub context: usize,
    pub rows: usize,
}

impl AneDraft {
    /// Converts one paired GGUF into a private package and loads it on ANE.
    #[cfg(feature = "conversion")]
    pub fn from_pair(
        lanes: usize,
        n_vocab: usize,
        mask_token: Option<i32>,
        pair: PairedGguf<'_>,
    ) -> Result<Self> {
        Self::from_pair_inner(
            lanes,
            n_vocab,
            mask_token,
            pair,
            #[cfg(feature = "ane-scheduler")]
            AneScheduler::shared_default(),
        )
    }

    /// Converts one paired GGUF into a private package and schedules its ANE
    /// predictions through `scheduler`.
    #[cfg(all(feature = "conversion", feature = "ane-scheduler"))]
    pub fn from_pair_with_scheduler(
        lanes: usize,
        n_vocab: usize,
        mask_token: Option<i32>,
        pair: PairedGguf<'_>,
        scheduler: Arc<AneScheduler>,
    ) -> Result<Self> {
        Self::from_pair_inner(lanes, n_vocab, mask_token, pair, scheduler)
    }

    #[cfg(feature = "conversion")]
    fn from_pair_inner(
        lanes: usize,
        n_vocab: usize,
        mask_token: Option<i32>,
        pair: PairedGguf<'_>,
        #[cfg(feature = "ane-scheduler")] scheduler: Arc<AneScheduler>,
    ) -> Result<Self> {
        let package_dir = tempfile::tempdir().context("create ANE draft package directory")?;
        let model = package_dir.path().join("draft.mlmodelc");
        super::conversion::convert(&super::conversion::ConversionOptions {
            draft: pair.draft.to_path_buf(),
            target: pair.target.to_path_buf(),
            out: model.clone(),
            embeddings_out: None,
            context: pair.context,
            rows: pair.rows,
            extra_propose_rows: Vec::new(),
            batch_lanes: Vec::new(),
            head_mode: crate::DFlashHeadMode::Baked(crate::WeightQuant::Int8PerChannel),
            body_quant: crate::WeightQuant::Int8PerChannel,
            keep_package: false,
        })?;
        let mut draft = Self::open_with_options(
            &model,
            None,
            lanes,
            n_vocab,
            mask_token,
            Some(pair.draft),
            pair.target,
            #[cfg(feature = "ane-scheduler")]
            scheduler,
        )?;
        draft._package_dir = Some(package_dir);
        Ok(draft)
    }

    pub fn from_env(
        lanes: usize,
        n_vocab: usize,
        mask_token: Option<i32>,
        draft_path: Option<&Path>,
        target_path: &Path,
    ) -> Result<Option<Self>> {
        Self::from_env_inner(
            lanes,
            n_vocab,
            mask_token,
            draft_path,
            target_path,
            #[cfg(feature = "ane-scheduler")]
            AneScheduler::shared_default(),
        )
    }

    #[cfg(feature = "ane-scheduler")]
    pub fn from_env_with_scheduler(
        lanes: usize,
        n_vocab: usize,
        mask_token: Option<i32>,
        draft_path: Option<&Path>,
        target_path: &Path,
        scheduler: Arc<AneScheduler>,
    ) -> Result<Option<Self>> {
        Self::from_env_inner(
            lanes,
            n_vocab,
            mask_token,
            draft_path,
            target_path,
            scheduler,
        )
    }

    fn from_env_inner(
        lanes: usize,
        n_vocab: usize,
        mask_token: Option<i32>,
        draft_path: Option<&Path>,
        target_path: &Path,
        #[cfg(feature = "ane-scheduler")] scheduler: Arc<AneScheduler>,
    ) -> Result<Option<Self>> {
        let Some(model) = std::env::var_os("SKIPPY_DFLASH_ANE_MODEL") else {
            return Ok(None);
        };
        let embeddings = std::env::var_os("SKIPPY_DFLASH_ANE_EMBEDDINGS");
        Self::open_with_options(
            Path::new(&model),
            embeddings.as_deref().map(Path::new),
            lanes,
            n_vocab,
            mask_token,
            draft_path,
            target_path,
            #[cfg(feature = "ane-scheduler")]
            scheduler,
        )
        .map(Some)
    }

    /// Opens a pre-compiled `.mlmodelc` package directly with optional
    /// external embeddings and optional draft GGUF verification.
    pub fn from_compiled(
        model: &Path,
        embeddings_path: Option<&Path>,
        lanes: usize,
        n_vocab: usize,
        mask_token: Option<i32>,
        draft_path: Option<&Path>,
        target_path: &Path,
    ) -> Result<Self> {
        Self::open_with_options(
            model,
            embeddings_path,
            lanes,
            n_vocab,
            mask_token,
            draft_path,
            target_path,
            #[cfg(feature = "ane-scheduler")]
            AneScheduler::shared_default(),
        )
    }

    /// Opens a pre-compiled `.mlmodelc` package directly and schedules its
    /// ANE predictions through `scheduler`.
    #[cfg(feature = "ane-scheduler")]
    #[expect(
        clippy::too_many_arguments,
        reason = "standalone Core ML loading takes model, optional embeddings, and verification paths"
    )]
    pub fn from_compiled_with_scheduler(
        model: &Path,
        embeddings_path: Option<&Path>,
        lanes: usize,
        n_vocab: usize,
        mask_token: Option<i32>,
        draft_path: Option<&Path>,
        target_path: &Path,
        scheduler: Arc<AneScheduler>,
    ) -> Result<Self> {
        Self::open_with_options(
            model,
            embeddings_path,
            lanes,
            n_vocab,
            mask_token,
            draft_path,
            target_path,
            scheduler,
        )
    }

    #[cfg_attr(
        feature = "ane-scheduler",
        expect(
            clippy::too_many_arguments,
            reason = "paired GGUF verification requires model, optional embeddings, and source paths"
        )
    )]
    fn open_with_options(
        model: &Path,
        embeddings_path: Option<&Path>,
        lanes: usize,
        n_vocab: usize,
        mask_token: Option<i32>,
        draft_path: Option<&Path>,
        target_path: &Path,
        #[cfg(feature = "ane-scheduler")] scheduler: Arc<AneScheduler>,
    ) -> Result<Self> {
        let metadata_path = Path::new(&model).with_extension("json");
        let metadata: PackageMetadata = serde_json::from_slice(
            &std::fs::read(&metadata_path)
                .with_context(|| format!("read ANE draft metadata {}", metadata_path.display()))?,
        )
        .with_context(|| format!("parse ANE draft metadata {}", metadata_path.display()))?;
        if !matches!(metadata.format_version, 2..=4) {
            bail!("ANE DFlash package format is incompatible with this runtime");
        }
        let context = metadata.context;
        let rows = metadata.rows;
        let mut bucket_specs: Vec<ProposeBucketSpec> = if metadata.propose_buckets.is_empty() {
            vec![ProposeBucketSpec {
                function: None,
                rows,
            }]
        } else {
            metadata
                .propose_buckets
                .into_iter()
                .map(|b| ProposeBucketSpec {
                    function: Some(b.function),
                    rows: b.rows,
                })
                .collect()
        };
        bucket_specs.sort_by_key(|b| b.rows);
        #[cfg(feature = "ane-scheduler")]
        let max_bucket_rows = bucket_specs
            .last()
            .map(|b| b.rows)
            .context("ANE DFlash package defines no propose buckets")?;
        if bucket_specs.is_empty() {
            bail!("ANE DFlash package defines no propose buckets");
        }
        let ingest_rows = metadata.ingest_rows.filter(|&n| n > rows && n <= context);
        let profile = metadata.profile;
        if n_vocab != profile.vocabulary
            || mask_token.is_some_and(|m| usize::try_from(m).ok() != Some(profile.mask_token))
            || bucket_specs.iter().any(|b| b.rows < 2 || context < b.rows)
            || lanes == 0
        {
            bail!("ANE DFlash package dimensions do not match the loaded draft");
        }
        if metadata.body_only == metadata.token_output {
            bail!("ANE DFlash package metadata has conflicting body_only and token_output flags");
        }
        if metadata.taps != profile.target_layers {
            bail!("ANE DFlash package metadata does not match the paired draft graph");
        }
        let draft_for_lookup = if let Some(draft) =
            draft_path.filter(|p| p.extension().is_none_or(|e| e != "mlmodelc"))
        {
            if crate::sha256_file(draft)? != metadata.draft_sha256 {
                bail!("ANE DFlash package was generated from a different draft GGUF");
            }
            draft
        } else {
            target_path
        };
        if let Some(expected_fp) = metadata.target_fingerprint.as_deref() {
            if crate::gguf_structural_fingerprint(target_path)? != expected_fp {
                bail!("ANE DFlash package was generated from a different target GGUF");
            }
        } else if let Some(expected_sha) = metadata.target_sha256.as_deref() {
            if crate::sha256_file(target_path)? != expected_sha {
                bail!("ANE DFlash package was generated from a different target GGUF");
            }
        } else {
            bail!("ANE DFlash package metadata lacks target integrity checksum");
        }
        let embeddings = match metadata.embeddings_sha256.as_deref() {
            Some(expected_sha) => {
                let path = embeddings_path.context(
                    "SKIPPY_DFLASH_ANE_EMBEDDINGS must name the paired target embeddings",
                )?;
                if crate::sha256_file(path)? != expected_sha {
                    bail!("ANE DFlash target embeddings do not match the package metadata");
                }
                EmbeddingTable::open(path, profile.vocabulary, profile.width)?
            }
            None => EmbeddingTable::open_gguf(
                draft_for_lookup,
                target_path,
                profile.vocabulary,
                profile.width,
                profile.embedding_scale,
            )?,
        };
        let output_kind = if metadata.body_only {
            OutputKind::HiddenStates
        } else {
            OutputKind::Tokens
        };
        let output_projector: Option<Arc<dyn OutputHeadProjector>> = if metadata.body_only {
            Some(Arc::new(GgufOutputHeadProjector::from_pair_paths(
                draft_for_lookup,
                target_path,
                profile.vocabulary,
                profile.width,
            )?))
        } else {
            None
        };
        let (coreml, coreml_scratch, coreml_states) = CoreMlModels::open(
            model,
            lanes,
            context,
            &bucket_specs,
            ingest_rows,
            output_kind,
            &profile,
        )?;
        let bucket_rows = coreml.bucket_rows();
        let host_scratch = ScratchBuffers::new(context, &bucket_rows, ingest_rows, &profile)?;
        let exec_scratch = DraftExecScratch {
            host: host_scratch,
            coreml: coreml_scratch,
        };
        let max_proposals = coreml.max_proposals();
        #[cfg(feature = "ane-scheduler")]
        let model_key = ane_model_key_for_package(
            model,
            profile.layers(),
            profile.width,
            context,
            max_bucket_rows,
        );
        #[cfg(feature = "ane-scheduler")]
        let exec_pool = scheduler
            .pool(model_key, vec![exec_scratch])
            .context("register ANE DFlash execution pool")?;
        #[cfg(not(feature = "ane-scheduler"))]
        let exec_slot = DirectExecSlot::new(exec_scratch);
        let lanes = coreml_states
            .into_iter()
            .map(|coreml_state| {
                LaneSlot::new(AneLane {
                    pending: VecDeque::new(),
                    slots: vec![None; context],
                    coreml_state,
                })
            })
            .collect();
        Ok(Self {
            coreml,
            embeddings,
            output_projector,
            #[cfg(feature = "ane-scheduler")]
            scheduler,
            #[cfg(feature = "ane-scheduler")]
            model_key,
            #[cfg(feature = "ane-scheduler")]
            cost_units: AneCostUnits::new((max_bucket_rows as f64 / 4.0).clamp(0.5, 16.0))
                .unwrap_or(AneCostUnits::ONE),
            #[cfg(feature = "ane-scheduler")]
            resident_warm: AtomicBool::new(false),
            #[cfg(feature = "ane-scheduler")]
            exec_pool,
            #[cfg(not(feature = "ane-scheduler"))]
            exec_slot,
            #[cfg(feature = "conversion")]
            _package_dir: None,
            context,
            profile,
            max_proposals,
            lanes,
        })
    }

    pub fn max_proposals(&self) -> usize {
        self.max_proposals
    }

    pub fn profile(&self) -> &DFlashProfile {
        &self.profile
    }

    pub fn is_body_only(&self) -> bool {
        self.coreml.is_body_only()
    }

    /// Replaces the output head projector used by `body_only` packages (for instance,
    /// with a Metal `llama.cpp` target `output.weight` projector).
    pub fn set_output_projector(&mut self, projector: Arc<dyn OutputHeadProjector>) {
        self.output_projector = Some(projector);
    }

    #[cfg(feature = "ane-scheduler")]
    pub fn scheduler(&self) -> &Arc<AneScheduler> {
        &self.scheduler
    }

    /// Estimated remaining duration for the earliest in-flight ANE draft of
    /// this model, if one is active under the ANE scheduler.
    pub fn predicted_completion_eta(&self) -> Option<Duration> {
        #[cfg(feature = "ane-scheduler")]
        {
            self.scheduler.predicted_completion_eta(self.model_key)
        }
        #[cfg(not(feature = "ane-scheduler"))]
        {
            None
        }
    }

    /// Lock-free point-in-time queue occupancy and ETA snapshot from the ANE
    /// scheduler.
    #[cfg(feature = "ane-scheduler")]
    pub fn queue_eta_snapshot(&self) -> Option<skippy_ane_scheduler::OffloadQueueEta> {
        Some(self.scheduler.queue_eta_snapshot())
    }

    #[cfg(feature = "ane-scheduler")]
    pub fn ane_request(&self) -> AneRequest {
        AneRequest::new(self.model_key, AneWorkload::CoreMlGraph)
            .with_priority(AnePriority::Interactive)
            .with_units(self.cost_units)
            .with_exclusive_model(true)
            .with_cpu_fallback(false)
            .with_resident_warm(self.resident_warm.load(Ordering::Relaxed))
    }

    pub fn lane_generation(&self, seq_id: i32) -> Result<u64> {
        let lane = self.lane_index(seq_id)?;
        Ok(self.lanes[lane].generation())
    }

    fn lane_index(&self, seq_id: i32) -> Result<usize> {
        usize::try_from(seq_id)
            .ok()
            .filter(|&index| index < self.lanes.len())
            .ok_or_else(|| anyhow!("ANE DFlash lane {seq_id} is invalid"))
    }

    pub fn ingest(&self, seq_id: i32, features: &[f32], positions: &[i32]) -> Result<()> {
        if positions.is_empty() {
            return Ok(());
        }
        let width = self
            .profile
            .feature_width()
            .context("invalid DFlash feature width")?;
        validate_pending_rows(width, features, positions)?;
        let lane_idx = self.lane_index(seq_id)?;
        let mut lane = self.lanes[lane_idx].checkout_blocking(&self.coreml);
        buffer_pending_rows(&mut lane.pending, self.context, width, features, positions)?;
        self.lanes[lane_idx]
            .generation
            .fetch_add(1, Ordering::AcqRel);
        Ok(())
    }

    /// Runs optional pre-ingest truncation and feature buffering under one
    /// `CheckedOutLane` checkout fenced on `expected_generation` without bumping
    /// the lane generation. Returns `Ok(None)` if the lane is absent or its
    /// generation no longer matches `expected_generation`, or `Ok(Some(elapsed))`
    /// measuring only post-checkout ingest work.
    pub fn ingest_fenced(
        &self,
        seq_id: i32,
        expected_generation: u64,
        clear_before_ingest: Option<u64>,
        features: &[f32],
        positions: &[i32],
    ) -> Result<Option<Duration>> {
        let Ok(lane_idx) = self.lane_index(seq_id) else {
            return Ok(None);
        };
        if self.lanes[lane_idx].generation() != expected_generation {
            return Ok(None);
        }
        let width = self
            .profile
            .feature_width()
            .context("invalid DFlash feature width")?;
        validate_pending_rows(width, features, positions)?;
        let mut lane = self.lanes[lane_idx].checkout_blocking(&self.coreml);
        if self.lanes[lane_idx].generation() != expected_generation {
            return Ok(None);
        }
        let compute_started = Instant::now();
        if let Some(from) = clear_before_ingest {
            truncate_lane(&mut lane, i32::try_from(from).unwrap_or(i32::MAX));
        }
        if !positions.is_empty() {
            buffer_pending_rows(&mut lane.pending, self.context, width, features, positions)?;
        }
        Ok(Some(compute_started.elapsed()))
    }

    /// Projects raw body hidden states through this draft's `OutputHeadProjector`
    /// or validates already-projected tokens with cooperative cancellation.
    pub fn finish_pending_output(
        &self,
        output: PendingAneOutput,
        cancel: Option<&AtomicBool>,
    ) -> Result<AneProposal> {
        if cancel.is_some_and(|flag| flag.load(Ordering::Relaxed)) {
            bail!("ANE DFlash output head projection cancelled");
        }
        match output {
            PendingAneOutput::Tokens(proposal) => {
                validate_ane_tokens(&proposal.tokens, self.profile.vocabulary)?;
                Ok(proposal)
            }
            PendingAneOutput::HiddenStates {
                rows,
                width,
                data,
                vocabulary,
                ingest_elapsed,
            } => {
                let tokens = if rows == 0 {
                    Vec::new()
                } else {
                    project_and_validate_tokens(
                        &data,
                        rows,
                        width,
                        None,
                        vocabulary,
                        self.output_projector.as_deref(),
                        cancel,
                    )?
                };
                Ok(AneProposal {
                    tokens,
                    ingest_elapsed,
                })
            }
        }
    }

    pub fn propose(
        &self,
        seq_id: i32,
        anchor_position: i32,
        anchor: i32,
        max_tokens: usize,
    ) -> Result<Vec<i32>> {
        self.validate_propose_inputs(seq_id, anchor_position, max_tokens)?;
        #[cfg(feature = "ane-scheduler")]
        let pending = {
            let grant = schedule_ane_grant(&self.scheduler, self.ane_request(), None)?;
            self.propose_ane_with_grant(grant, None, seq_id, anchor_position, anchor, max_tokens)?
        };
        #[cfg(not(feature = "ane-scheduler"))]
        let pending = self.propose_ane_direct(None, seq_id, anchor_position, anchor, max_tokens)?;
        let proposal = pending
            .context("ANE DFlash lane state changed during proposal")?
            .finish()?;
        Ok(proposal.tokens)
    }

    /// Execute a proposal without a caller-supplied `AneGrant`.
    /// When `ane-scheduler` is disabled, this checks out the lock-free direct
    /// execution slot directly; when enabled via workspace feature unification,
    /// it acquires an internal grant from `self.scheduler()`.
    /// Returns `Ok(None)` without mutating Core ML state when `expected_generation`
    /// no longer matches the lane.
    pub fn propose_ane_direct(
        &self,
        expected_generation: Option<u64>,
        seq_id: i32,
        anchor_position: i32,
        anchor: i32,
        max_tokens: usize,
    ) -> Result<Option<PendingAneProposal>> {
        self.validate_propose_inputs(seq_id, anchor_position, max_tokens)?;
        #[cfg(feature = "ane-scheduler")]
        {
            let grant = schedule_ane_grant(&self.scheduler, self.ane_request(), None)?;
            self.propose_ane_with_grant(
                grant,
                expected_generation,
                seq_id,
                anchor_position,
                anchor,
                max_tokens,
            )
        }
        #[cfg(not(feature = "ane-scheduler"))]
        {
            let mut scratch = self.exec_slot.checkout();
            self.propose_ane_inner(
                &mut scratch,
                expected_generation,
                seq_id,
                anchor_position,
                anchor,
                max_tokens,
            )
        }
    }

    /// Execute a proposal using a pre-acquired `AneGrant` so callers can
    /// acquire scheduler capacity without holding outer runtime or draft locks.
    /// Returns `Ok(None)` without mutating Core ML state when `expected_generation`
    /// no longer matches the lane.
    #[cfg(feature = "ane-scheduler")]
    pub fn propose_ane_with_grant(
        &self,
        grant: AneGrant,
        expected_generation: Option<u64>,
        seq_id: i32,
        anchor_position: i32,
        anchor: i32,
        max_tokens: usize,
    ) -> Result<Option<PendingAneProposal>> {
        self.validate_propose_inputs(seq_id, anchor_position, max_tokens)?;
        self.exec_pool
            .run_with(grant, |scratch, _grant| {
                self.propose_ane_inner(
                    scratch,
                    expected_generation,
                    seq_id,
                    anchor_position,
                    anchor,
                    max_tokens,
                )
            })
            .context("check out ANE DFlash execution scratch")?
    }

    /// Executes optional pre-ingest truncation, pending feature ingest,
    /// optional pre-propose truncation, and Core ML body proposal under one
    /// `CheckedOutLane` checkout fenced by `expected_generation`.
    /// Returns `Ok(None)` without mutating the lane when the lane is absent or
    /// `generation != expected_generation`.
    #[expect(
        clippy::too_many_arguments,
        reason = "single-checkout fenced ANE body transaction across optional truncate, ingest, and propose"
    )]
    pub fn ingest_and_propose_body(
        &self,
        seq_id: i32,
        expected_generation: u64,
        clear_before_ingest: Option<u64>,
        pending_ingest: Option<(u64, &[i32], &[f32])>,
        clear_before_propose: Option<u64>,
        anchor: i32,
        anchor_position: u64,
        max_drafts: usize,
        cancel: Option<&AtomicBool>,
    ) -> Result<Option<AneBodyOutcome>> {
        let Ok(lane_idx) = self.lane_index(seq_id) else {
            return Ok(None);
        };
        if self.lanes[lane_idx].generation() != expected_generation {
            return Ok(None);
        }
        if cancel.is_some_and(|flag| flag.load(Ordering::Relaxed)) {
            bail!("ANE DFlash body proposal cancelled");
        }
        let anchor_position = i32::try_from(anchor_position)
            .context("ANE DFlash anchor position exceeds i32::MAX")?;
        self.validate_propose_inputs(seq_id, anchor_position, max_drafts)?;
        let ingest_rows = match pending_ingest {
            Some((_, positions, features)) if !positions.is_empty() => {
                let width = self
                    .profile
                    .feature_width()
                    .context("invalid DFlash feature width")?;
                validate_pending_rows(width, features, positions)?;
                Some((width, positions, features))
            }
            _ => None,
        };
        #[cfg(feature = "ane-scheduler")]
        {
            let grant = schedule_ane_grant(&self.scheduler, self.ane_request(), cancel)?;
            self.exec_pool
                .run_with(grant, |scratch, _grant| {
                    self.ingest_and_propose_body_inner(
                        scratch,
                        lane_idx,
                        expected_generation,
                        clear_before_ingest,
                        ingest_rows,
                        clear_before_propose,
                        anchor,
                        anchor_position,
                        max_drafts,
                        cancel,
                    )
                })
                .context("check out ANE DFlash execution scratch")?
        }
        #[cfg(not(feature = "ane-scheduler"))]
        {
            let mut scratch = self.exec_slot.checkout();
            self.ingest_and_propose_body_inner(
                &mut scratch,
                lane_idx,
                expected_generation,
                clear_before_ingest,
                ingest_rows,
                clear_before_propose,
                anchor,
                anchor_position,
                max_drafts,
                cancel,
            )
        }
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "runs fenced truncate, ingest, and Core ML body proposal under one lane checkout"
    )]
    fn ingest_and_propose_body_inner(
        &self,
        scratch: &mut DraftExecScratch,
        lane_idx: usize,
        expected_generation: u64,
        clear_before_ingest: Option<u64>,
        pending_ingest: Option<(usize, &[i32], &[f32])>,
        clear_before_propose: Option<u64>,
        anchor: i32,
        anchor_position: i32,
        max_drafts: usize,
        cancel: Option<&AtomicBool>,
    ) -> Result<Option<AneBodyOutcome>> {
        let mut lane = self.lanes[lane_idx].checkout_blocking(&self.coreml);
        if self.lanes[lane_idx].generation() != expected_generation {
            return Ok(None);
        }
        if cancel.is_some_and(|flag| flag.load(Ordering::Relaxed)) {
            bail!("ANE DFlash body proposal cancelled");
        }
        let compute_started = Instant::now();
        if let Some(from) = clear_before_ingest {
            truncate_lane(&mut lane, i32::try_from(from).unwrap_or(i32::MAX));
        }
        if let Some((width, positions, features)) = pending_ingest {
            buffer_pending_rows(&mut lane.pending, self.context, width, features, positions)?;
        }
        if let Some(from) = clear_before_propose {
            truncate_lane(&mut lane, i32::try_from(from).unwrap_or(i32::MAX));
        }
        let pending =
            self.propose_checked_out_lane(scratch, &mut lane, anchor_position, anchor, max_drafts)?;
        let output = pending.into_output()?;
        Ok(Some(AneBodyOutcome {
            output,
            compute_elapsed: compute_started.elapsed(),
        }))
    }

    fn propose_ane_inner(
        &self,
        scratch: &mut DraftExecScratch,
        expected_generation: Option<u64>,
        seq_id: i32,
        anchor_position: i32,
        anchor: i32,
        max_tokens: usize,
    ) -> Result<Option<PendingAneProposal>> {
        let lane_idx = self.lane_index(seq_id)?;
        let mut lane = self.lanes[lane_idx].checkout_blocking(&self.coreml);
        if expected_generation.is_some_and(|expected| self.lanes[lane_idx].generation() != expected)
        {
            return Ok(None);
        }
        self.propose_checked_out_lane(scratch, &mut lane, anchor_position, anchor, max_tokens)
            .map(Some)
    }

    fn propose_checked_out_lane(
        &self,
        scratch: &mut DraftExecScratch,
        lane: &mut AneLane,
        anchor_position: i32,
        anchor: i32,
        max_tokens: usize,
    ) -> Result<PendingAneProposal> {
        let needed_tokens = max_tokens
            .max(lane.pending.len().saturating_sub(1))
            .min(self.max_proposals);
        let bucket_index = self.coreml.bucket_index_for(needed_tokens);
        let bucket_rows = scratch.host.propose[bucket_index].rows;
        let mut pending_rows = std::mem::take(&mut scratch.host.pending_rows);
        let ingest_elapsed = if lane.pending.len() > bucket_rows {
            let started = Instant::now();
            let ingest_res = crate::trace_span("ane.dflash.ingest", || -> Result<()> {
                if let Some(chunk_rows) = scratch.host.ingest.as_ref().map(|ing| ing.rows) {
                    while lane.pending.len() > bucket_rows {
                        let take = lane.pending.len().min(chunk_rows);
                        pending_rows.clear();
                        pending_rows.extend(lane.pending.drain(..take));
                        self.run_ingest_chunk(scratch, lane, &pending_rows)?;
                    }
                } else {
                    while lane.pending.len() > bucket_rows {
                        pending_rows.clear();
                        pending_rows.extend(lane.pending.drain(..bucket_rows));
                        let after = pending_rows.last().expect("nonempty chunk").position + 1;
                        let _ = self.run_predict(
                            scratch,
                            lane,
                            bucket_index,
                            after,
                            self.profile.mask_token as i32,
                            &pending_rows,
                        )?;
                    }
                }
                Ok(())
            });
            if let Err(err) = ingest_res {
                pending_rows.clear();
                scratch.host.pending_rows = pending_rows;
                return Err(err);
            }
            started.elapsed()
        } else {
            Duration::ZERO
        };
        pending_rows.clear();
        pending_rows.extend(lane.pending.drain(..));
        let outcome = self.run_predict(
            scratch,
            lane,
            bucket_index,
            anchor_position,
            anchor,
            &pending_rows,
        );
        pending_rows.clear();
        scratch.host.pending_rows = pending_rows;
        let raw = outcome?;
        Ok(PendingAneProposal {
            raw,
            output_projector: self.output_projector.clone(),
            max_tokens,
            vocabulary: self.profile.vocabulary,
            ingest_elapsed,
        })
    }

    fn validate_propose_inputs(
        &self,
        seq_id: i32,
        anchor_position: i32,
        max_tokens: usize,
    ) -> Result<()> {
        if max_tokens > self.max_proposals {
            bail!("ANE DFlash proposal count exceeds the compiled block width");
        }
        if anchor_position < 0 {
            bail!("ANE DFlash anchor position is negative");
        }
        if self.coreml.is_body_only() && self.output_projector.is_none() {
            bail!("body_only ANE draft requires an OutputHeadProjector");
        }
        let _ = self.lane_index(seq_id)?;
        Ok(())
    }

    fn run_ingest_chunk(
        &self,
        scratch: &mut DraftExecScratch,
        lane: &mut AneLane,
        rows: &[FeatureRow],
    ) -> Result<()> {
        let context = self.context;
        let rotary_width = self.profile.rotary_width;
        let rope_base = self.profile.rope_base;
        crate::trace_span("ane.dflash.host_prep", || -> Result<()> {
            let ingest = scratch
                .host
                .ingest
                .as_mut()
                .context("ANE DFlash ingest scratch missing")?;
            scratch.host.slots.copy_from_slice(&lane.slots);
            prepare_context_inputs(
                rows,
                context,
                ingest.rows,
                rotary_width,
                rope_base,
                &mut scratch.host.slots,
                &mut ingest.features,
                &mut ingest.write,
                &mut ingest.ctx_positions,
                &mut ingest.ctx_cos,
                &mut ingest.ctx_sin,
            )
        })?;
        crate::trace_span("ane.dflash.coreml_predict", || {
            let ingest = scratch
                .host
                .ingest
                .as_ref()
                .context("ANE DFlash ingest scratch missing")?;
            self.coreml.predict_ingest(
                &mut scratch.coreml,
                &mut lane.coreml_state,
                &ingest.features,
                &ingest.write,
                &ingest.ctx_cos,
                &ingest.ctx_sin,
            )
        })?;
        lane.slots.copy_from_slice(&scratch.host.slots);
        Ok(())
    }

    fn run_predict(
        &self,
        scratch: &mut DraftExecScratch,
        lane: &mut AneLane,
        bucket_index: usize,
        anchor_position: i32,
        anchor: i32,
        rows: &[FeatureRow],
    ) -> Result<PredictOutput> {
        let context = self.context;
        let block_rows = scratch.host.propose[bucket_index].rows;
        crate::trace_span("ane.dflash.host_prep", || -> Result<()> {
            let propose = &mut scratch.host.propose[bucket_index];
            scratch.host.slots.copy_from_slice(&lane.slots);
            prepare_context_inputs(
                rows,
                context,
                block_rows,
                self.profile.rotary_width,
                self.profile.rope_base,
                &mut scratch.host.slots,
                &mut propose.features,
                &mut propose.write,
                &mut propose.ctx_positions,
                &mut propose.ctx_cos,
                &mut propose.ctx_sin,
            )?;
            for (index, slot) in propose.query_positions.iter_mut().enumerate() {
                *slot = anchor_position + index as i32;
            }
            rope_into(
                &propose.query_positions,
                self.profile.rotary_width,
                self.profile.rope_base,
                &mut propose.q_cos,
                &mut propose.q_sin,
            );
            propose.mask.fill(f16::MIN.to_bits());
            for row in 0..block_rows {
                let offset = row * (context + block_rows);
                for (slot, position) in scratch.host.slots.iter().enumerate() {
                    if position.is_some_and(|position| {
                        position < anchor_position && position >= anchor_position - context as i32
                    }) {
                        propose.mask[offset + slot] = f16::ZERO.to_bits();
                    }
                }
                let visible = if self.profile.causal {
                    row + 1
                } else {
                    block_rows
                };
                propose.mask[offset + context..offset + context + visible]
                    .fill(f16::ZERO.to_bits());
            }
            Ok(())
        })?;
        crate::trace_span("ane.dflash.embed_read", || {
            self.embeddings.read_into(anchor, &mut scratch.host.anchor)
        })?;
        let predicted = crate::trace_span("ane.dflash.coreml_predict", || {
            let propose = &scratch.host.propose[bucket_index];
            self.coreml.predict(
                &mut scratch.coreml,
                &mut lane.coreml_state,
                bucket_index,
                &propose.features,
                &propose.write,
                &propose.ctx_cos,
                &propose.ctx_sin,
                &scratch.host.anchor,
                &propose.q_cos,
                &propose.q_sin,
                &propose.mask,
            )
        })?;
        #[cfg(feature = "ane-scheduler")]
        self.resident_warm.store(true, Ordering::Relaxed);
        lane.slots.copy_from_slice(&scratch.host.slots);
        Ok(predicted)
    }

    pub fn truncate(&self, seq_id: i32, position: i32) {
        if let Ok(lane) = self.lane_index(seq_id) {
            self.lanes[lane].truncate(position, &self.coreml);
        }
    }

    pub fn clear(&self, seq_id: i32) {
        if let Ok(lane) = self.lane_index(seq_id) {
            self.lanes[lane].clear(&self.coreml);
        }
    }

    /// Clears the lane only if `seq_id` exists and its current generation
    /// matches `expected`, incrementing its generation on clear.
    pub fn clear_if_generation(&self, seq_id: i32, expected: u64) {
        if let Ok(lane) = self.lane_index(seq_id) {
            self.lanes[lane].clear_if_generation(expected, &self.coreml);
        }
    }

    pub fn clear_all(&self) {
        for lane in &self.lanes {
            lane.clear(&self.coreml);
        }
    }

    #[cfg(any(test, feature = "test-support"))]
    pub fn mock_for_test(
        lanes: usize,
        output_projector: Option<Arc<dyn OutputHeadProjector>>,
    ) -> Result<(tempfile::TempDir, Self)> {
        #[cfg(feature = "ane-scheduler")]
        let scheduler = test_scheduler_for_mock();
        build_mock_draft_with_lanes(
            lanes,
            None,
            output_projector,
            #[cfg(feature = "ane-scheduler")]
            scheduler,
        )
    }

    #[cfg(any(test, feature = "test-support"))]
    pub fn lock_lane_for_test(&self, seq_id: i32) -> Result<impl Drop + '_> {
        let lane_idx = self.lane_index(seq_id)?;
        Ok(self.lanes[lane_idx].checkout_blocking(&self.coreml))
    }
}

#[cfg(any(test, feature = "test-support"))]
fn test_profile_for_mock(width: usize, vocab: usize, block_size: usize) -> Result<DFlashProfile> {
    Ok(serde_json::from_value(serde_json::json!({
        "width": width,
        "vocabulary": vocab,
        "mask_token": 1,
        "target_layers": [0],
        "query_heads": [1],
        "kv_heads": [1],
        "head_width": width,
        "rotary_width": width,
        "ffn_width": [2],
        "block_size": block_size,
        "decoder": "standard",
        "causal": false,
        "rope_base": 10000.0,
        "rms_epsilon": 1e-5,
        "embedding_scale": 1.0,
        "value_scale": 1.0,
        "attention_scale": 1.0,
        "activation": "silu"
    }))?)
}

#[cfg(all(feature = "ane-scheduler", any(test, feature = "test-support")))]
fn test_scheduler_for_mock() -> Arc<AneScheduler> {
    use skippy_ane_scheduler::ane_plan::{
        AneLimits, AneSlots, ContentionCap, FallbackWait, LatencyBoundedAnePolicy,
        LatencyBoundedParams, MaxWait,
    };
    use skippy_ane_scheduler::ane_scheduler::AneSchedulerConfig;
    use std::num::{NonZeroU32, NonZeroUsize};

    AneScheduler::new(AneSchedulerConfig {
        limits: AneLimits {
            max_in_flight: AneSlots::new(NonZeroUsize::new(1).unwrap()),
            max_batch_pick: NonZeroUsize::new(1).unwrap(),
            max_per_model: NonZeroUsize::new(1).unwrap(),
        },
        policy: Box::new(LatencyBoundedAnePolicy::new(LatencyBoundedParams {
            contention_cap: ContentionCap::from_millis(NonZeroU32::new(50).unwrap()),
            max_wait: MaxWait::DEFAULT,
            fallback_wait: FallbackWait::IMMEDIATE,
            ..LatencyBoundedParams::default()
        })),
        ..AneSchedulerConfig::default()
    })
}

#[cfg(any(test, feature = "test-support"))]
fn build_mock_draft_with_lanes(
    lanes: usize,
    on_predict: Option<Arc<dyn Fn() + Send + Sync>>,
    output_projector: Option<Arc<dyn OutputHeadProjector>>,
    #[cfg(feature = "ane-scheduler")] scheduler: Arc<AneScheduler>,
) -> Result<(tempfile::TempDir, AneDraft)> {
    let (context, rows, width, vocab) = (8, 3, 2, 4);
    let dir = tempfile::tempdir()?;
    let embeddings_path = dir.path().join("embeddings.f16");
    std::fs::write(&embeddings_path, vec![0u8; vocab * width * 2])?;
    let embeddings = EmbeddingTable::open(&embeddings_path, vocab, width)?;
    let profile = test_profile_for_mock(width, vocab, rows)?;
    let (coreml, coreml_scratch, coreml_states) = CoreMlModels::from_mock(
        MockCoreMlModels {
            output_kind: OutputKind::HiddenStates,
            bucket_rows: vec![rows],
            ingest_rows: None,
            canned_output: PredictOutput::HiddenStates {
                rows: rows - 1,
                width,
                data: vec![0.25; (rows - 1) * width],
            },
            on_predict,
            on_ingest: None,
            on_new_state: None,
        },
        lanes,
    );
    let host_scratch = ScratchBuffers::new(context, &[rows], None, &profile)?;
    let exec_scratch = DraftExecScratch {
        host: host_scratch,
        coreml: coreml_scratch,
    };
    let max_proposals = coreml.max_proposals();
    #[cfg(feature = "ane-scheduler")]
    let model_key = AneModelKey::from_name("mock-dflash");
    #[cfg(feature = "ane-scheduler")]
    let exec_pool = scheduler
        .pool(model_key, vec![exec_scratch])
        .context("register mock ANE DFlash execution pool")?;
    #[cfg(not(feature = "ane-scheduler"))]
    let exec_slot = DirectExecSlot::new(exec_scratch);
    let lanes = coreml_states
        .into_iter()
        .map(|coreml_state| {
            LaneSlot::new(AneLane {
                pending: VecDeque::new(),
                slots: vec![None; context],
                coreml_state,
            })
        })
        .collect();
    Ok((
        dir,
        AneDraft {
            coreml,
            embeddings,
            output_projector,
            #[cfg(feature = "ane-scheduler")]
            scheduler,
            #[cfg(feature = "ane-scheduler")]
            model_key,
            #[cfg(feature = "ane-scheduler")]
            cost_units: AneCostUnits::ONE,
            #[cfg(feature = "ane-scheduler")]
            resident_warm: AtomicBool::new(false),
            #[cfg(feature = "ane-scheduler")]
            exec_pool,
            #[cfg(not(feature = "ane-scheduler"))]
            exec_slot,
            #[cfg(feature = "conversion")]
            _package_dir: None,
            context,
            profile,
            max_proposals,
            lanes,
        },
    ))
}

#[expect(
    clippy::too_many_arguments,
    reason = "packs shared DFlash context tensors cleanly across ingest and propose"
)]
fn prepare_context_inputs(
    rows: &[FeatureRow],
    context: usize,
    block_rows: usize,
    rotary_width: usize,
    rope_base: f32,
    slots: &mut [Option<i32>],
    features: &mut [u16],
    write: &mut [u16],
    ctx_positions: &mut [i32],
    ctx_cos: &mut [u16],
    ctx_sin: &mut [u16],
) -> Result<()> {
    features.fill(0);
    write.fill(0);
    ctx_positions.fill(0);
    for (row, feature) in rows.iter().enumerate() {
        let position =
            usize::try_from(feature.position).context("negative ANE feature position")?;
        let slot = position % context;
        ctx_positions[row] = feature.position;
        write[row * context + slot] = f16::ONE.to_bits();
        slots[slot] = Some(feature.position);
        for (channel, &value) in feature.values.iter().enumerate() {
            features[channel * block_rows + row] = value;
        }
    }
    rope_into(ctx_positions, rotary_width, rope_base, ctx_cos, ctx_sin);
    Ok(())
}

fn validate_pending_rows(width: usize, features: &[f32], positions: &[i32]) -> Result<()> {
    if features.len() != positions.len() * width {
        bail!("ANE DFlash feature rows have the wrong width");
    }
    for &position in positions {
        if position < 0 {
            bail!("ANE DFlash feature position is negative");
        }
    }
    Ok(())
}

fn buffer_pending_rows(
    pending: &mut VecDeque<FeatureRow>,
    context: usize,
    width: usize,
    features: &[f32],
    positions: &[i32],
) -> Result<()> {
    validate_pending_rows(width, features, positions)?;
    let keep_from = positions.len().saturating_sub(context);
    for (&position, values) in positions[keep_from..]
        .iter()
        .zip(features[keep_from * width..].chunks_exact(width))
    {
        pending.push_back(FeatureRow {
            position,
            values: values
                .iter()
                .map(|&value| f16::from_f32(value).to_bits())
                .collect(),
        });
    }
    while pending.len() > context {
        pending.pop_front();
    }
    Ok(())
}

#[cfg(feature = "ane-scheduler")]
pub fn schedule_ane_grant(
    scheduler: &AneScheduler,
    request: AneRequest,
    cancel: Option<&AtomicBool>,
) -> Result<AneGrant> {
    crate::trace_span("ane.dflash.schedule_wait", || {
        match scheduler.schedule_blocking(request, cancel)? {
            AneAssignment::Ane(grant) => Ok(grant),
            AneAssignment::CpuFallback => bail!("ANE DFlash dispatch routed to CPU fallback"),
        }
    })
}

fn rope_into(
    positions: &[i32],
    head_width: usize,
    base: f32,
    cosine: &mut [u16],
    sine: &mut [u16],
) {
    let half = head_width / 2;
    for (row, &position) in positions.iter().enumerate() {
        let base_idx = row * head_width;
        for axis in 0..head_width {
            let exponent = -(((axis % half) * 2) as f32) / head_width as f32;
            let frequency = base.powf(exponent);
            let angle = position as f32 * frequency;
            cosine[base_idx + axis] = f16::from_f32(angle.cos()).to_bits();
            sine[base_idx + axis] = f16::from_f32(angle.sin()).to_bits();
        }
    }
}

#[cfg(all(test, feature = "conversion"))]
mod tests {
    use super::*;

    #[test]
    fn compiled_package_rejects_a_different_target_before_opening_core_ml() -> Result<()> {
        let files = tempfile::tempdir()?;
        let model = files.path().join("draft.mlmodelc");
        let embeddings = files.path().join("embeddings.f16");
        let draft = files.path().join("draft.gguf");
        let target = files.path().join("target.gguf");
        std::fs::write(&draft, b"draft")?;
        std::fs::write(&target, b"first")?;
        let metadata = serde_json::json!({
            "format_version": 2,
            "draft_sha256": crate::sha256_file(&draft)?,
            "target_sha256": crate::sha256_file(&target)?,
            "embeddings_sha256": "",
            "context": 2,
            "rows": 2,
            "token_output": true,
            "taps": [0],
            "profile": {
                "width": 2, "vocabulary": 2, "mask_token": 1, "target_layers": [0],
                "query_heads": [1], "kv_heads": [1], "head_width": 2, "rotary_width": 2,
                "ffn_width": [2], "block_size": 2, "decoder": "standard", "causal": false,
                "rope_base": 10000.0, "rms_epsilon": 1e-5, "embedding_scale": 1.0,
                "value_scale": 1.0, "attention_scale": 1.0, "activation": "silu"
            }
        });
        std::fs::write(model.with_extension("json"), serde_json::to_vec(&metadata)?)?;
        std::fs::write(&target, b"other")?;

        let Err(error) = AneDraft::open_with_options(
            &model,
            Some(&embeddings),
            1,
            2,
            Some(1),
            Some(&draft),
            &target,
            #[cfg(feature = "ane-scheduler")]
            AneScheduler::shared_default(),
        ) else {
            bail!("a package bound to another target should be rejected");
        };
        assert_eq!(
            error.to_string(),
            "ANE DFlash package was generated from a different target GGUF"
        );
        Ok(())
    }
}

#[cfg(test)]
mod runtime_tests {
    use super::*;
    use std::io::{Read, Seek, SeekFrom};

    #[cfg(feature = "ane-scheduler")]
    use skippy_ane_scheduler::ane_plan::{
        AneLimits, AnePolicy, AneSlots, ContentionCap, FallbackWait, LatencyBoundedAnePolicy,
        LatencyBoundedParams, MaxWait,
    };
    #[cfg(feature = "ane-scheduler")]
    use skippy_ane_scheduler::ane_scheduler::AneSchedulerConfig;
    #[cfg(feature = "ane-scheduler")]
    use std::num::{NonZeroU32, NonZeroUsize};

    #[test]
    fn mmap_embeddings_match_file_seek_and_reject_invalid_tokens_or_sizes() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let path = dir.path().join("embeddings.f16");
        let vocab = 5usize;
        let width = 4usize;
        let mut raw = Vec::with_capacity(vocab * width * 2);
        for token in 0..vocab {
            for col in 0..width {
                let bits = f16::from_f32((token * 10 + col) as f32 * 0.25).to_bits();
                raw.extend_from_slice(&bits.to_le_bytes());
            }
        }
        std::fs::write(&path, &raw)?;

        let table = EmbeddingTable::open(&path, vocab, width)?;
        let mut file = File::open(&path)?;
        let mut actual = vec![0u16; width];
        for token in 0..vocab {
            table.read_into(token as i32, &mut actual)?;
            file.seek(SeekFrom::Start((token * width * 2) as u64))?;
            let mut bytes = vec![0u8; width * 2];
            file.read_exact(&mut bytes)?;
            let expected: Vec<u16> = bytes
                .as_chunks::<2>()
                .0
                .iter()
                .map(|c| u16::from_le_bytes(*c))
                .collect();
            assert_eq!(actual, expected);
        }

        assert!(table.read_into(-1, &mut actual).is_err());
        assert!(table.read_into(vocab as i32, &mut actual).is_err());
        let mut wrong_dst = vec![0u16; width + 1];
        assert!(table.read_into(0, &mut wrong_dst).is_err());

        let bad_path = dir.path().join("truncated.f16");
        std::fs::write(&bad_path, &raw[..raw.len() - 2])?;
        assert!(EmbeddingTable::open(&bad_path, vocab, width).is_err());
        Ok(())
    }

    #[cfg(feature = "ane-scheduler")]
    #[test]
    fn scheduler_grant_helper_accounts_slot_and_rejects_cpu_fallback_and_cancellation() -> Result<()>
    {
        let scheduler = AneScheduler::new(AneSchedulerConfig {
            limits: AneLimits {
                max_in_flight: AneSlots::new(NonZeroUsize::new(1).unwrap()),
                max_batch_pick: NonZeroUsize::new(1).unwrap(),
                max_per_model: NonZeroUsize::new(1).unwrap(),
            },
            policy: Box::new(LatencyBoundedAnePolicy::new(LatencyBoundedParams {
                contention_cap: ContentionCap::from_millis(NonZeroU32::new(50).unwrap()),
                max_wait: MaxWait::DEFAULT,
                fallback_wait: FallbackWait::IMMEDIATE,
                ..LatencyBoundedParams::default()
            })),
            ..AneSchedulerConfig::default()
        });
        let req = AneRequest::new(AneModelKey::from_name("dflash"), AneWorkload::CoreMlGraph)
            .with_priority(AnePriority::Interactive)
            .with_cpu_fallback(false);
        let grant = schedule_ane_grant(&scheduler, req, None)?;
        assert_eq!(scheduler.snapshot().active, 1);

        let cancel = AtomicBool::new(true);
        let cancelled = schedule_ane_grant(&scheduler, req, Some(&cancel));
        assert!(cancelled.is_err());
        assert_eq!(scheduler.snapshot().waiting, 0);

        let fallback_req = req.with_cpu_fallback(true);
        let fallback_err = schedule_ane_grant(&scheduler, fallback_req, None)
            .err()
            .expect("cpu fallback should surface error");
        assert!(fallback_err.to_string().contains("CPU fallback"));

        drop(grant);
        assert_eq!(scheduler.snapshot().active, 0);
        let _ = LatencyBoundedAnePolicy::name;
        Ok(())
    }

    #[cfg(feature = "ane-scheduler")]
    #[test]
    fn ane_model_key_distinguishes_same_shape_packages_and_canonicalises_aliases() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let pkg_a = dir.path().join("a.mlmodelc");
        let pkg_b = dir.path().join("b.mlmodelc");
        std::fs::create_dir(&pkg_a)?;
        std::fs::create_dir(&pkg_b)?;
        let alias_a = dir.path().join(".").join("a.mlmodelc");

        let cases = [
            (
                &pkg_a,
                &pkg_b,
                false,
                "distinct packages with identical shapes",
            ),
            (&pkg_a, &alias_a, true, "canonical alias to same package"),
        ];
        for (lhs, rhs, expect_equal, label) in cases {
            let key_lhs = ane_model_key_for_package(lhs, 5, 2048, 256, 16);
            let key_rhs = ane_model_key_for_package(rhs, 5, 2048, 256, 16);
            assert_eq!(key_lhs == key_rhs, expect_equal, "{label}");
        }
        Ok(())
    }

    #[test]
    fn rope_into_matches_rope_fp16_tables() {
        let positions = [0, 5, 17, 63];
        let (expected_cos, expected_sin) = crate::rope_fp16_tables(&positions, 8, 10_000.0);
        let mut actual_cos = vec![0u16; positions.len() * 8];
        let mut actual_sin = vec![0u16; positions.len() * 8];
        rope_into(&positions, 8, 10_000.0, &mut actual_cos, &mut actual_sin);
        assert_eq!(actual_cos, expected_cos);
        assert_eq!(actual_sin, expected_sin);
    }

    #[test]
    fn buffer_pending_rows_bounds_to_context_preserves_fp16_and_validates() -> Result<()> {
        let mut pending = VecDeque::new();
        let width = 2usize;
        let context = 512usize;

        // Single batch exceeding context retains only the final `context` rows.
        let total = 700usize;
        let positions: Vec<i32> = (0..total as i32).collect();
        let features: Vec<f32> = (0..total * width).map(|i| i as f32 * 0.25).collect();
        buffer_pending_rows(&mut pending, context, width, &features, &positions)?;
        assert_eq!(pending.len(), context);
        assert_eq!(pending.front().unwrap().position, (total - context) as i32);
        assert_eq!(pending.back().unwrap().position, (total - 1) as i32);
        let expected_first = [
            f16::from_f32(((total - context) * width) as f32 * 0.25).to_bits(),
            f16::from_f32(((total - context) * width + 1) as f32 * 0.25).to_bits(),
        ];
        assert_eq!(pending.front().unwrap().values, expected_first);

        // Multi-chunk 4 x 512 keeps positions 1536..2048.
        pending.clear();
        for chunk in 0..4i32 {
            let start = chunk * 512;
            let chunk_pos: Vec<i32> = (start..start + 512).collect();
            let chunk_feat = vec![1.5f32; 512 * width];
            buffer_pending_rows(&mut pending, context, width, &chunk_feat, &chunk_pos)?;
        }
        assert_eq!(pending.len(), context);
        assert_eq!(pending.front().unwrap().position, 1536);
        assert_eq!(pending.back().unwrap().position, 2047);

        // Truncate removes positions >= target position cleanly.
        pending.retain(|row| row.position < 1600);
        assert_eq!(pending.len(), 64);
        assert_eq!(pending.back().unwrap().position, 1599);

        // Negative position in skipped prefix still errors; wrong width errors.
        let mut bad_pos: Vec<i32> = (0..600).collect();
        bad_pos[5] = -1;
        assert!(
            buffer_pending_rows(
                &mut pending,
                context,
                width,
                &vec![0.0; 600 * width],
                &bad_pos
            )
            .is_err()
        );
        assert!(buffer_pending_rows(&mut pending, context, width, &[0.0; 3], &[0, 1]).is_err());
        Ok(())
    }

    #[test]
    fn v3_package_rejects_mismatched_target_fingerprint_without_full_sha() -> Result<()> {
        let files = tempfile::tempdir()?;
        let model = files.path().join("draft.mlmodelc");
        let embeddings = files.path().join("embeddings.f16");
        let draft = files.path().join("draft.gguf");
        let target = files.path().join("target.gguf");
        std::fs::write(&draft, b"draft")?;
        std::fs::write(&target, b"first-gguf-payload")?;
        let metadata = serde_json::json!({
            "format_version": 3,
            "draft_sha256": crate::sha256_file(&draft)?,
            "target_fingerprint": crate::gguf_structural_fingerprint(&target)?,
            "embeddings_sha256": "",
            "context": 8,
            "rows": 3,
            "ingest_rows": 6,
            "token_output": true,
            "taps": [0],
            "profile": {
                "width": 2, "vocabulary": 2, "mask_token": 1, "target_layers": [0],
                "query_heads": [1], "kv_heads": [1], "head_width": 2, "rotary_width": 2,
                "ffn_width": [2], "block_size": 2, "decoder": "standard", "causal": false,
                "rope_base": 10000.0, "rms_epsilon": 1e-5, "embedding_scale": 1.0,
                "value_scale": 1.0, "attention_scale": 1.0, "activation": "silu"
            }
        });
        std::fs::write(model.with_extension("json"), serde_json::to_vec(&metadata)?)?;
        std::fs::write(&target, b"changed-gguf-payload")?;

        let Err(error) = AneDraft::open_with_options(
            &model,
            Some(&embeddings),
            1,
            2,
            Some(1),
            Some(&draft),
            &target,
            #[cfg(feature = "ane-scheduler")]
            AneScheduler::shared_default(),
        ) else {
            bail!("a v3 package bound to another target fingerprint should be rejected");
        };
        assert_eq!(
            error.to_string(),
            "ANE DFlash package was generated from a different target GGUF"
        );
        Ok(())
    }

    #[test]
    fn conflicting_body_only_and_token_output_metadata_is_rejected() -> Result<()> {
        let files = tempfile::tempdir()?;
        let model = files.path().join("draft.mlmodelc");
        let draft = files.path().join("draft.gguf");
        let target = files.path().join("target.gguf");
        std::fs::write(&draft, b"draft")?;
        std::fs::write(&target, b"target")?;
        let metadata = serde_json::json!({
            "format_version": 4,
            "draft_sha256": crate::sha256_file(&draft)?,
            "target_fingerprint": crate::gguf_structural_fingerprint(&target)?,
            "context": 8,
            "rows": 3,
            "body_only": true,
            "token_output": true,
            "taps": [0],
            "profile": {
                "width": 2, "vocabulary": 2, "mask_token": 1, "target_layers": [0],
                "query_heads": [1], "kv_heads": [1], "head_width": 2, "rotary_width": 2,
                "ffn_width": [2], "block_size": 2, "decoder": "standard", "causal": false,
                "rope_base": 10000.0, "rms_epsilon": 1e-5, "embedding_scale": 1.0,
                "value_scale": 1.0, "attention_scale": 1.0, "activation": "silu"
            }
        });
        std::fs::write(model.with_extension("json"), serde_json::to_vec(&metadata)?)?;

        let Err(error) = AneDraft::open_with_options(
            &model,
            None,
            1,
            2,
            Some(1),
            Some(&draft),
            &target,
            #[cfg(feature = "ane-scheduler")]
            AneScheduler::shared_default(),
        ) else {
            bail!("conflicting body_only and token_output metadata should be rejected");
        };
        assert!(error.to_string().contains("conflicting body_only"));
        Ok(())
    }

    #[test]
    fn from_compiled_without_draft_path_skips_draft_sha_and_validates_target_fingerprint()
    -> Result<()> {
        let files = tempfile::tempdir()?;
        let model = files.path().join("draft.mlmodelc");
        let embeddings = files.path().join("embeddings.f16");
        let target = files.path().join("target.gguf");
        std::fs::write(&target, b"first-gguf-payload")?;
        let metadata = serde_json::json!({
            "format_version": 4,
            "draft_sha256": "deadbeef",
            "target_fingerprint": crate::gguf_structural_fingerprint(&target)?,
            "embeddings_sha256": "",
            "context": 8,
            "rows": 3,
            "token_output": true,
            "taps": [0],
            "profile": {
                "width": 2, "vocabulary": 2, "mask_token": 1, "target_layers": [0],
                "query_heads": [1], "kv_heads": [1], "head_width": 2, "rotary_width": 2,
                "ffn_width": [2], "block_size": 2, "decoder": "standard", "causal": false,
                "rope_base": 10000.0, "rms_epsilon": 1e-5, "embedding_scale": 1.0,
                "value_scale": 1.0, "attention_scale": 1.0, "activation": "silu"
            }
        });
        std::fs::write(model.with_extension("json"), serde_json::to_vec(&metadata)?)?;
        std::fs::write(&target, b"changed-gguf-payload")?;

        let Err(error) =
            AneDraft::from_compiled(&model, Some(&embeddings), 1, 2, None, None, &target)
        else {
            bail!(
                "standalone compiled package bound to another target fingerprint should be rejected"
            );
        };
        assert_eq!(
            error.to_string(),
            "ANE DFlash package was generated from a different target GGUF"
        );
        Ok(())
    }

    fn test_profile(width: usize, vocab: usize, block_size: usize) -> Result<DFlashProfile> {
        test_profile_for_mock(width, vocab, block_size)
    }

    fn build_mock_draft(
        on_predict: Option<Arc<dyn Fn() + Send + Sync>>,
        output_projector: Option<Arc<dyn OutputHeadProjector>>,
        #[cfg(feature = "ane-scheduler")] scheduler: Arc<AneScheduler>,
    ) -> Result<(tempfile::TempDir, AneDraft)> {
        build_mock_draft_with_lanes(
            1,
            on_predict,
            output_projector,
            #[cfg(feature = "ane-scheduler")]
            scheduler,
        )
    }

    #[cfg(feature = "ane-scheduler")]
    fn test_scheduler() -> Arc<AneScheduler> {
        test_scheduler_for_mock()
    }

    #[cfg(feature = "ane-scheduler")]
    struct MockProjector {
        scheduler: Arc<AneScheduler>,
        observed_active: Arc<AtomicUsize>,
        token: i32,
    }

    #[cfg(feature = "ane-scheduler")]
    impl OutputHeadProjector for MockProjector {
        fn project_argmax(&self, _hidden: &[f32], rows: usize, _width: usize) -> Result<Vec<i32>> {
            self.observed_active
                .store(self.scheduler.snapshot().active, Ordering::SeqCst);
            Ok(vec![self.token; rows])
        }
    }

    #[cfg(feature = "ane-scheduler")]
    #[test]
    fn head_projection_runs_after_scheduler_grant_and_pool_release() -> Result<()> {
        let scheduler = test_scheduler();
        let coreml_active = Arc::new(AtomicUsize::new(usize::MAX));
        let projector_active = Arc::new(AtomicUsize::new(usize::MAX));
        let scheduler_for_hook = Arc::clone(&scheduler);
        let coreml_active_hook = Arc::clone(&coreml_active);
        let projector = Arc::new(MockProjector {
            scheduler: Arc::clone(&scheduler),
            observed_active: Arc::clone(&projector_active),
            token: 3,
        });
        let (_dir, draft) = build_mock_draft(
            Some(Arc::new(move || {
                coreml_active_hook.store(scheduler_for_hook.snapshot().active, Ordering::SeqCst);
            })),
            Some(projector),
            Arc::clone(&scheduler),
        )?;

        let grant = schedule_ane_grant(&scheduler, draft.ane_request(), None)?;
        let pending = draft
            .propose_ane_with_grant(grant, Some(0), 0, 0, 0, 2)?
            .expect("proposal should not be stale");
        assert_eq!(scheduler.snapshot().active, 0);
        let proposal = pending.finish()?;

        assert_eq!(coreml_active.load(Ordering::SeqCst), 1);
        assert_eq!(projector_active.load(Ordering::SeqCst), 0);
        assert_eq!(proposal.tokens, vec![3, 3]);
        assert!(draft.resident_warm.load(Ordering::Relaxed));

        // Body-only draft without an OutputHeadProjector must fail fast before mutating lane state.
        let (_dir_no_proj, draft_no_proj) = build_mock_draft(None, None, Arc::clone(&scheduler))?;
        let grant = schedule_ane_grant(&scheduler, draft_no_proj.ane_request(), None)?;
        let err = draft_no_proj
            .propose_ane_with_grant(grant, Some(0), 0, 0, 0, 1)
            .err()
            .expect("missing output projector should fail fast");
        assert!(err.to_string().contains("OutputHeadProjector"));
        assert_eq!(scheduler.snapshot().active, 0);
        assert_eq!(draft_no_proj.lane_generation(0)?, 0);
        Ok(())
    }

    #[cfg(feature = "ane-scheduler")]
    #[test]
    fn concurrent_truncate_and_clear_drain_on_checkout_drop_without_deadlock() -> Result<()> {
        let scheduler = test_scheduler();
        let armed = Arc::new(AtomicBool::new(false));
        let gate = Arc::new((Mutex::new((0usize, 0usize)), Condvar::new()));
        let armed_hook = Arc::clone(&armed);
        let gate_hook = Arc::clone(&gate);
        let projector = Arc::new(MockProjector {
            scheduler: Arc::clone(&scheduler),
            observed_active: Arc::new(AtomicUsize::new(usize::MAX)),
            token: 1,
        });
        let (_dir, draft) = build_mock_draft(
            Some(Arc::new(move || {
                if !armed_hook.load(Ordering::SeqCst) {
                    return;
                }
                let (lock, cv) = &*gate_hook;
                let mut state = lock.lock().unwrap();
                state.0 += 1;
                let ticket = state.0;
                cv.notify_all();
                while state.1 < ticket {
                    state = cv.wait(state).unwrap();
                }
            })),
            Some(projector),
            Arc::clone(&scheduler),
        )?;
        let draft = Arc::new(draft);

        // Seed slots [0..5] via one completed proposal, then queue [5..8] for the racing proposal.
        draft.ingest(0, &[0.1; 10], &[0, 1, 2, 3, 4])?;
        assert_eq!(draft.propose(0, 5, 0, 1)?, vec![1]);

        armed.store(true, Ordering::SeqCst);
        draft.ingest(0, &[0.2; 6], &[5, 6, 7])?;
        let gen0 = draft.lane_generation(0)?;
        let draft_worker = Arc::clone(&draft);
        let handle = std::thread::spawn(move || -> Result<Option<PendingAneProposal>> {
            let grant =
                schedule_ane_grant(draft_worker.scheduler(), draft_worker.ane_request(), None)?;
            draft_worker.propose_ane_with_grant(grant, Some(gen0), 0, 8, 0, 1)
        });

        // Wait until worker is inside Core ML predict (holding CheckedOutLane).
        {
            let (lock, cv) = &*gate;
            let mut state = lock.lock().unwrap();
            while state.0 < 1 {
                state = cv.wait(state).unwrap();
            }
        }

        // Concurrent narrower + wider truncates must be non-blocking and preserve min(6, 3, 7) == 3.
        draft.truncate(0, 6);
        draft.truncate(0, 3);
        draft.truncate(0, 7);
        assert_eq!(draft.lane_generation(0)?, gen0 + 3);

        {
            let (lock, cv) = &*gate;
            lock.lock().unwrap().1 = 1;
            cv.notify_all();
        }
        let pending = handle
            .join()
            .expect("worker thread panicked")?
            .expect("proposal should finish");
        let _ = pending.finish()?;

        {
            let lane = draft.lanes[0].checkout_blocking(&draft.coreml);
            assert!(lane.pending.is_empty());
            assert_eq!(
                lane.slots,
                vec![Some(0), Some(1), Some(2), None, None, None, None, None]
            );
        }

        // Now race clear(0) + a blocked ingest waiter against an in-flight proposal.
        let gen1 = draft.lane_generation(0)?;
        let draft_worker = Arc::clone(&draft);
        let propose_handle = std::thread::spawn(move || -> Result<Option<PendingAneProposal>> {
            let grant =
                schedule_ane_grant(draft_worker.scheduler(), draft_worker.ane_request(), None)?;
            draft_worker.propose_ane_with_grant(grant, Some(gen1), 0, 3, 0, 1)
        });

        {
            let (lock, cv) = &*gate;
            let mut state = lock.lock().unwrap();
            while state.0 < 2 {
                state = cv.wait(state).unwrap();
            }
        }

        let draft_ingest = Arc::clone(&draft);
        let ingest_handle = std::thread::spawn(move || draft_ingest.ingest(0, &[0.3, 0.4], &[6]));
        // Yield briefly so ingest enters wait_cv on the busy lane, then issue non-blocking clear.
        std::thread::yield_now();
        draft.clear(0);

        {
            let (lock, cv) = &*gate;
            lock.lock().unwrap().1 = 2;
            cv.notify_all();
        }

        let _ = propose_handle
            .join()
            .expect("propose worker panicked")?
            .expect("proposal should finish")
            .finish()?;
        ingest_handle.join().expect("ingest waiter panicked")?;

        let lane = draft.lanes[0].checkout_blocking(&draft.coreml);
        assert_eq!(lane.slots, vec![None; 8]);
        assert_eq!(lane.pending.len(), 1);
        assert_eq!(lane.pending[0].position, 6);
        Ok(())
    }

    #[cfg(not(feature = "ane-scheduler"))]
    #[test]
    fn direct_exec_slot_proposes_and_releases_without_scheduler() -> Result<()> {
        struct SimpleProjector;
        impl OutputHeadProjector for SimpleProjector {
            fn project_argmax(
                &self,
                _hidden: &[f32],
                rows: usize,
                _width: usize,
            ) -> Result<Vec<i32>> {
                Ok(vec![2; rows])
            }
        }

        let (_dir, draft) = build_mock_draft(None, Some(Arc::new(SimpleProjector)))?;
        let pending = draft
            .propose_ane_direct(Some(0), 0, 0, 0, 2)?
            .expect("direct proposal");
        assert_eq!(pending.finish()?.tokens, vec![2, 2]);
        Ok(())
    }

    #[test]
    fn finish_with_cancel_short_circuits_before_projector() -> Result<()> {
        struct BombProjector;
        impl OutputHeadProjector for BombProjector {
            fn project_argmax(
                &self,
                _hidden: &[f32],
                _rows: usize,
                _width: usize,
            ) -> Result<Vec<i32>> {
                panic!("projector should not be called once cancelled");
            }
        }

        let pending = PendingAneProposal {
            raw: PredictOutput::HiddenStates {
                rows: 2,
                width: 2,
                data: vec![0.0; 4],
            },
            output_projector: Some(Arc::new(BombProjector)),
            max_tokens: 2,
            vocabulary: 4,
            ingest_elapsed: Duration::ZERO,
        };
        let cancel = AtomicBool::new(true);
        let err = pending
            .finish_with_cancel(Some(&cancel))
            .expect_err("pre-cancelled finish should fail before calling projector");
        assert!(err.to_string().contains("cancelled"));
        Ok(())
    }

    #[test]
    fn clear_if_generation_ignores_stale_and_clears_matching_generation() -> Result<()> {
        struct DummyProjector;
        impl OutputHeadProjector for DummyProjector {
            fn project_argmax(
                &self,
                _hidden: &[f32],
                rows: usize,
                _width: usize,
            ) -> Result<Vec<i32>> {
                Ok(vec![0; rows])
            }
        }

        #[cfg(feature = "ane-scheduler")]
        let (_dir, draft) =
            build_mock_draft(None, Some(Arc::new(DummyProjector)), test_scheduler())?;
        #[cfg(not(feature = "ane-scheduler"))]
        let (_dir, draft) = build_mock_draft(None, Some(Arc::new(DummyProjector)))?;

        draft.ingest(0, &[0.1, 0.2, 0.3, 0.4], &[0, 1])?;
        assert_eq!(draft.lane_generation(0)?, 1);

        // Stale generation and missing lane must be no-ops.
        draft.clear_if_generation(0, 0);
        draft.clear_if_generation(99, 1);
        assert_eq!(draft.lane_generation(0)?, 1);
        {
            let lane = draft.lanes[0].checkout_blocking(&draft.coreml);
            assert_eq!(lane.pending.len(), 2);
        }

        // Matching generation clears pending/slots and increments generation.
        draft.clear_if_generation(0, 1);
        assert_eq!(draft.lane_generation(0)?, 2);
        {
            let lane = draft.lanes[0].checkout_blocking(&draft.coreml);
            assert!(lane.pending.is_empty());
            assert!(lane.slots.iter().all(Option::is_none));
        }

        // Repeated clear with now-stale generation 1 must remain a no-op after ingest bumps generation.
        draft.ingest(0, &[0.5, 0.6], &[0])?;
        draft.clear_if_generation(0, 1);
        assert_eq!(draft.lane_generation(0)?, 3);
        {
            let lane = draft.lanes[0].checkout_blocking(&draft.coreml);
            assert_eq!(lane.pending.len(), 1);
        }
        Ok(())
    }

    #[test]
    fn ingest_and_propose_body_fences_generation_in_single_checkout() -> Result<()> {
        struct DummyProjector;
        impl OutputHeadProjector for DummyProjector {
            fn project_argmax(
                &self,
                _hidden: &[f32],
                rows: usize,
                _width: usize,
            ) -> Result<Vec<i32>> {
                Ok(vec![0; rows])
            }
        }

        #[cfg(feature = "ane-scheduler")]
        let (_dir, draft) =
            build_mock_draft(None, Some(Arc::new(DummyProjector)), test_scheduler())?;
        #[cfg(not(feature = "ane-scheduler"))]
        let (_dir, draft) = build_mock_draft(None, Some(Arc::new(DummyProjector)))?;

        draft.ingest(0, &[0.1, 0.2, 0.3, 0.4], &[0, 1])?;
        let gen0 = draft.lane_generation(0)?;

        // Absent lane and stale generation return Ok(None) without mutating the lane.
        assert!(
            draft
                .ingest_and_propose_body(99, gen0, None, None, None, 0, 2, 1, None)?
                .is_none()
        );
        assert!(
            draft
                .ingest_and_propose_body(
                    0,
                    gen0 + 1,
                    Some(0),
                    Some((3, &[2], &[0.5, 0.6])),
                    None,
                    0,
                    3,
                    1,
                    None,
                )?
                .is_none()
        );
        {
            let lane = draft.lanes[0].checkout_blocking(&draft.coreml);
            assert_eq!(
                lane.pending
                    .iter()
                    .map(|row| row.position)
                    .collect::<Vec<_>>(),
                vec![0, 1]
            );
        }

        // Matching generation executes truncate + ingest + truncate + propose in one checkout.
        let outcome = draft
            .ingest_and_propose_body(
                0,
                gen0,
                Some(1),
                Some((4, &[1, 2, 3], &[0.5, 0.6, 0.7, 0.8, 0.9, 1.0])),
                Some(3),
                0,
                3,
                2,
                None,
            )?
            .expect("matching generation should produce body output");
        assert!(matches!(
            outcome.output,
            PendingAneOutput::HiddenStates {
                rows: 2,
                width: 2,
                ..
            }
        ));
        assert_eq!(draft.lane_generation(0)?, gen0);
        {
            let lane = draft.lanes[0].checkout_blocking(&draft.coreml);
            assert!(lane.pending.is_empty());
            assert_eq!(
                lane.slots,
                vec![Some(0), Some(1), Some(2), None, None, None, None, None]
            );
        }
        Ok(())
    }

    #[test]
    fn ingest_fenced_checks_generation_and_preserves_generation() -> Result<()> {
        #[cfg(feature = "ane-scheduler")]
        let (_dir, draft) = build_mock_draft(None, None, test_scheduler())?;
        #[cfg(not(feature = "ane-scheduler"))]
        let (_dir, draft) = build_mock_draft(None, None)?;

        draft.ingest(0, &[0.1, 0.2, 0.3, 0.4], &[0, 1])?;
        let gen0 = draft.lane_generation(0)?;

        assert!(
            draft
                .ingest_fenced(99, gen0, None, &[0.5, 0.6], &[2])?
                .is_none()
        );
        assert!(
            draft
                .ingest_fenced(0, gen0 + 1, Some(0), &[0.5, 0.6], &[2])?
                .is_none()
        );
        assert!(
            draft
                .ingest_fenced(0, gen0, Some(1), &[0.5, 0.6], &[1])?
                .is_some()
        );
        assert_eq!(draft.lane_generation(0)?, gen0);
        {
            let lane = draft.lanes[0].checkout_blocking(&draft.coreml);
            assert_eq!(
                lane.pending
                    .iter()
                    .map(|row| row.position)
                    .collect::<Vec<_>>(),
                vec![0, 1]
            );
        }
        Ok(())
    }

    #[test]
    fn finish_pending_output_projects_hidden_and_respects_cancel() -> Result<()> {
        struct TokenProjector;
        impl OutputHeadProjector for TokenProjector {
            fn project_argmax(
                &self,
                _hidden: &[f32],
                rows: usize,
                _width: usize,
            ) -> Result<Vec<i32>> {
                Ok(vec![3; rows])
            }
        }

        #[cfg(feature = "ane-scheduler")]
        let (_dir, draft) =
            build_mock_draft(None, Some(Arc::new(TokenProjector)), test_scheduler())?;
        #[cfg(not(feature = "ane-scheduler"))]
        let (_dir, draft) = build_mock_draft(None, Some(Arc::new(TokenProjector)))?;

        let output = PendingAneOutput::HiddenStates {
            rows: 2,
            width: 2,
            data: vec![0.0; 4],
            vocabulary: 4,
            ingest_elapsed: Duration::from_millis(5),
        };
        let proposal = draft.finish_pending_output(output, None)?;
        assert_eq!(proposal.tokens, vec![3, 3]);
        assert_eq!(proposal.ingest_elapsed, Duration::from_millis(5));

        let cancel = AtomicBool::new(true);
        let err = draft
            .finish_pending_output(
                PendingAneOutput::HiddenStates {
                    rows: 1,
                    width: 2,
                    data: vec![0.0; 2],
                    vocabulary: 4,
                    ingest_elapsed: Duration::ZERO,
                },
                Some(&cancel),
            )
            .expect_err("cancelled finish_pending_output must fail");
        assert!(err.to_string().contains("cancelled"));
        Ok(())
    }

    #[test]
    fn drain_pending_panic_restores_lane_ptr_and_wakes_waiters() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let embeddings_path = dir.path().join("embeddings.f16");
        std::fs::write(&embeddings_path, vec![0u8; 4 * 2 * 2])?;
        let embeddings = EmbeddingTable::open(&embeddings_path, 4, 2)?;
        let profile = test_profile(2, 4, 3)?;
        let panic_on_new_state = Arc::new(AtomicBool::new(false));
        let panic_flag = Arc::clone(&panic_on_new_state);
        let (coreml, coreml_scratch, coreml_states) = CoreMlModels::from_mock(
            MockCoreMlModels {
                output_kind: OutputKind::HiddenStates,
                bucket_rows: vec![3],
                ingest_rows: None,
                canned_output: PredictOutput::HiddenStates {
                    rows: 2,
                    width: 2,
                    data: vec![0.25; 4],
                },
                on_predict: None,
                on_ingest: None,
                on_new_state: Some(Arc::new(move || {
                    if panic_flag.load(Ordering::SeqCst) {
                        panic!("simulated new_lane_state panic");
                    }
                })),
            },
            1,
        );
        let host_scratch = ScratchBuffers::new(8, &[3], None, &profile)?;
        let exec_scratch = DraftExecScratch {
            host: host_scratch,
            coreml: coreml_scratch,
        };
        #[cfg(feature = "ane-scheduler")]
        let scheduler = test_scheduler();
        #[cfg(feature = "ane-scheduler")]
        let model_key = AneModelKey::from_name("mock-panic-restore");
        #[cfg(feature = "ane-scheduler")]
        let exec_pool = scheduler.pool(model_key, vec![exec_scratch])?;
        let lanes = coreml_states
            .into_iter()
            .map(|coreml_state| {
                LaneSlot::new(AneLane {
                    pending: VecDeque::new(),
                    slots: vec![None; 8],
                    coreml_state,
                })
            })
            .collect();
        let draft = Arc::new(AneDraft {
            coreml,
            embeddings,
            output_projector: None,
            #[cfg(feature = "ane-scheduler")]
            scheduler,
            #[cfg(feature = "ane-scheduler")]
            model_key,
            #[cfg(feature = "ane-scheduler")]
            cost_units: AneCostUnits::ONE,
            #[cfg(feature = "ane-scheduler")]
            resident_warm: AtomicBool::new(false),
            #[cfg(feature = "ane-scheduler")]
            exec_pool,
            #[cfg(not(feature = "ane-scheduler"))]
            exec_slot: DirectExecSlot::new(exec_scratch),
            #[cfg(feature = "conversion")]
            _package_dir: None,
            context: 8,
            profile,
            max_proposals: 2,
            lanes,
        });

        draft.ingest(0, &[0.1, 0.2], &[0])?;
        panic_on_new_state.store(true, Ordering::SeqCst);

        // Hold lane checkout while issuing a waiter and a pending clear, then unwind the holder.
        let draft_holder = Arc::clone(&draft);
        let holder = std::thread::spawn(move || {
            let _checked_out = draft_holder.lanes[0].checkout_blocking(&draft_holder.coreml);
            draft_holder.clear(0);
            panic!("holder unwinding with pending clear");
        });
        assert!(holder.join().is_err());

        // Disable panic hook and verify lane ptr is restored, pending was cleared, and waiters do not deadlock.
        panic_on_new_state.store(false, Ordering::SeqCst);
        let lane = draft.lanes[0].checkout_blocking(&draft.coreml);
        assert!(lane.pending.is_empty());
        assert!(lane.slots.iter().all(Option::is_none));
        drop(lane);

        // Also verify normal (non-unwinding) drop where drain_pending panics still restores ptr and wakes waiters.
        draft.ingest(0, &[0.3, 0.4], &[1])?;
        panic_on_new_state.store(true, Ordering::SeqCst);
        let waiter_draft = Arc::clone(&draft);
        let panic_off = Arc::clone(&panic_on_new_state);
        let (tx, rx) = std::sync::mpsc::channel();
        let dropper = std::thread::spawn(move || {
            let checked_out = waiter_draft.lanes[0].checkout_blocking(&waiter_draft.coreml);
            tx.send(()).unwrap();
            std::thread::sleep(Duration::from_millis(20));
            waiter_draft.clear(0);
            drop(checked_out);
        });
        rx.recv().unwrap();
        let waiter = std::thread::spawn({
            let waiter_draft = Arc::clone(&draft);
            move || {
                let lane = waiter_draft.lanes[0].checkout_blocking(&waiter_draft.coreml);
                assert!(lane.pending.is_empty());
            }
        });
        assert!(dropper.join().is_err());
        panic_off.store(false, Ordering::SeqCst);
        waiter.join().expect("waiter must not deadlock");
        Ok(())
    }

    #[test]
    fn ingest_and_propose_body_excludes_lane_wait_from_compute_elapsed() -> Result<()> {
        struct DummyProjector;
        impl OutputHeadProjector for DummyProjector {
            fn project_argmax(
                &self,
                _hidden: &[f32],
                rows: usize,
                _width: usize,
            ) -> Result<Vec<i32>> {
                Ok(vec![0; rows])
            }
        }

        let (_dir, draft) = AneDraft::mock_for_test(1, Some(Arc::new(DummyProjector)))?;
        draft.ingest(0, &[0.1, 0.2, 0.3, 0.4], &[0, 1])?;
        let gen0 = draft.lane_generation(0)?;

        let draft = Arc::new(draft);
        let holder_draft = Arc::clone(&draft);
        let (tx, rx) = std::sync::mpsc::channel();
        let holder = std::thread::spawn(move || {
            let _guard = holder_draft.lock_lane_for_test(0).unwrap();
            tx.send(()).unwrap();
            std::thread::sleep(Duration::from_millis(30));
        });
        rx.recv().unwrap();

        let started = Instant::now();
        let outcome = draft
            .ingest_and_propose_body(0, gen0, None, None, None, 0, 2, 1, None)?
            .expect("propose should succeed after lane release");
        let wall = started.elapsed();
        holder.join().unwrap();

        assert!(wall >= Duration::from_millis(25), "wall={wall:?}");
        assert!(
            outcome.compute_elapsed < Duration::from_millis(15),
            "compute_elapsed={:?} should exclude wait (wall={wall:?})",
            outcome.compute_elapsed
        );
        Ok(())
    }

    #[test]
    fn multi_bucket_selects_larger_bucket_for_pending_rows_without_ingest() -> Result<()> {
        let (context, width, vocab) = (64, 2, 4);
        let bucket_rows = vec![3, 7];
        let ingest_rows = Some(64);
        let dir = tempfile::tempdir()?;
        let embeddings_path = dir.path().join("embeddings.f16");
        std::fs::write(&embeddings_path, vec![0u8; vocab * width * 2])?;
        let embeddings = EmbeddingTable::open(&embeddings_path, vocab, width)?;
        let profile = test_profile_for_mock(width, vocab, 7)?;
        let ingest_calls = Arc::new(AtomicUsize::new(0));
        let predict_calls = Arc::new(AtomicUsize::new(0));
        let ingest_counter = Arc::clone(&ingest_calls);
        let predict_counter = Arc::clone(&predict_calls);
        let (coreml, coreml_scratch, coreml_states) = CoreMlModels::from_mock(
            MockCoreMlModels {
                output_kind: OutputKind::Tokens,
                bucket_rows: bucket_rows.clone(),
                ingest_rows,
                canned_output: PredictOutput::Tokens(vec![1, 2, 1, 2, 1, 2]),
                on_predict: Some(Arc::new(move || {
                    predict_counter.fetch_add(1, Ordering::SeqCst);
                })),
                on_ingest: Some(Arc::new(move || {
                    ingest_counter.fetch_add(1, Ordering::SeqCst);
                })),
                on_new_state: None,
            },
            1,
        );
        let host_scratch = ScratchBuffers::new(context, &bucket_rows, ingest_rows, &profile)?;
        let exec_scratch = DraftExecScratch {
            host: host_scratch,
            coreml: coreml_scratch,
        };
        #[cfg(feature = "ane-scheduler")]
        let scheduler = test_scheduler();
        #[cfg(feature = "ane-scheduler")]
        let model_key = AneModelKey::from_name("mock-multi-bucket");
        #[cfg(feature = "ane-scheduler")]
        let exec_pool = scheduler.pool(model_key, vec![exec_scratch])?;
        let lanes = coreml_states
            .into_iter()
            .map(|coreml_state| {
                LaneSlot::new(AneLane {
                    pending: VecDeque::new(),
                    slots: vec![None; context],
                    coreml_state,
                })
            })
            .collect();
        let draft = AneDraft {
            coreml,
            embeddings,
            output_projector: None,
            #[cfg(feature = "ane-scheduler")]
            scheduler,
            #[cfg(feature = "ane-scheduler")]
            model_key,
            #[cfg(feature = "ane-scheduler")]
            cost_units: AneCostUnits::ONE,
            #[cfg(feature = "ane-scheduler")]
            resident_warm: AtomicBool::new(false),
            #[cfg(feature = "ane-scheduler")]
            exec_pool,
            #[cfg(not(feature = "ane-scheduler"))]
            exec_slot: DirectExecSlot::new(exec_scratch),
            #[cfg(feature = "conversion")]
            _package_dir: None,
            context,
            profile,
            max_proposals: 6,
            lanes,
        };

        // 5 pending rows exceed bucket 0 (rows=3), but fit in bucket 1 (rows=7) even when max_tokens=2.
        draft.ingest(0, &[0.1; 10], &[0, 1, 2, 3, 4])?;
        let tokens = draft.propose(0, 5, 1, 2)?;
        assert_eq!(tokens, vec![1, 2]);
        assert_eq!(ingest_calls.load(Ordering::SeqCst), 0);
        assert_eq!(predict_calls.load(Ordering::SeqCst), 1);

        // True overflow beyond the largest bucket (8 > 7) still drains via ingest.
        draft.ingest(0, &[0.1; 16], &[5, 6, 7, 8, 9, 10, 11, 12])?;
        let tokens = draft.propose(0, 13, 1, 2)?;
        assert_eq!(tokens, vec![1, 2]);
        assert_eq!(ingest_calls.load(Ordering::SeqCst), 1);
        assert_eq!(predict_calls.load(Ordering::SeqCst), 2);
        Ok(())
    }
}
