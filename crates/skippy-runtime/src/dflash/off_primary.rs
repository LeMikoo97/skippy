//! Backend-neutral off-primary DFlash draft execution, telemetry, and RAII
//! lane abort primitives.

use std::any::{Any, TypeId};
use std::fmt;
use std::num::NonZeroUsize;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

use anyhow::{Result, bail};

use super::output_head::HiddenMatrixView;

/// Lock-free off-primary queue occupancy, service-time telemetry, and draft
/// execution mode shared with the speculative wave scheduler.
pub use skippy_offload::{DraftExecutionMode, OffloadQueueEta as OffPrimaryQueueEta};

/// Monotonic generation fencing one session's [`super::DFlashSessionLink`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Default)]
pub struct SessionLinkGeneration(u64);

impl SessionLinkGeneration {
    pub const ZERO: Self = Self(0);

    pub const fn new(raw: u64) -> Self {
        Self(raw)
    }

    pub const fn as_u64(self) -> u64 {
        self.0
    }

    pub const fn next(self) -> Self {
        Self(self.0.wrapping_add(1))
    }
}

impl fmt::Display for SessionLinkGeneration {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.0.fmt(f)
    }
}

/// Atomic counter storing a [`SessionLinkGeneration`].
#[derive(Debug, Default)]
pub(super) struct AtomicSessionLinkGeneration(AtomicU64);

impl AtomicSessionLinkGeneration {
    pub(super) const fn new(initial: SessionLinkGeneration) -> Self {
        Self(AtomicU64::new(initial.as_u64()))
    }

    pub(super) fn load(&self, ordering: Ordering) -> SessionLinkGeneration {
        SessionLinkGeneration::new(self.0.load(ordering))
    }

    pub(super) fn fetch_next(&self, ordering: Ordering) -> SessionLinkGeneration {
        SessionLinkGeneration::new(self.0.fetch_add(1, ordering))
    }
}

/// Backend-neutral generation fencing one off-primary draft lane (distinct from
/// [`SessionLinkGeneration`] so the two can never be swapped at compile time).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Default)]
pub struct BackendLaneGeneration(u64);

impl BackendLaneGeneration {
    pub const ZERO: Self = Self(0);

    pub const fn new(raw: u64) -> Self {
        Self(raw)
    }

    pub const fn as_u64(self) -> u64 {
        self.0
    }

    pub const fn next(self) -> Self {
        Self(self.0.wrapping_add(1))
    }
}

impl fmt::Display for BackendLaneGeneration {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.0.fmt(f)
    }
}

#[cfg(target_os = "macos")]
impl From<skippy_ane::dflash::LaneGeneration> for BackendLaneGeneration {
    fn from(generation: skippy_ane::dflash::LaneGeneration) -> Self {
        Self::new(generation.as_u64())
    }
}

#[cfg(target_os = "macos")]
impl From<BackendLaneGeneration> for skippy_ane::dflash::LaneGeneration {
    fn from(generation: BackendLaneGeneration) -> Self {
        Self::new(generation.as_u64())
    }
}

/// Checked `[rows, width]` hidden-state batch emitted by a body-only
/// off-primary draft prior to primary-device output-head projection.
#[derive(Debug, Clone, PartialEq)]
pub struct DraftHiddenBatch {
    rows: NonZeroUsize,
    width: NonZeroUsize,
    vocabulary: NonZeroUsize,
    data: Vec<f32>,
}

impl DraftHiddenBatch {
    /// Constructs a [`DraftHiddenBatch`], verifying that `data.len() == rows * width`.
    pub fn new(
        rows: NonZeroUsize,
        width: NonZeroUsize,
        vocabulary: NonZeroUsize,
        data: Vec<f32>,
    ) -> Result<Self> {
        let expected = rows.get().checked_mul(width.get());
        if expected != Some(data.len()) {
            bail!(
                "off-primary draft hidden batch length {} does not match {}x{}",
                data.len(),
                rows.get(),
                width.get()
            );
        }
        Ok(Self {
            rows,
            width,
            vocabulary,
            data,
        })
    }

    pub fn rows(&self) -> NonZeroUsize {
        self.rows
    }

    pub fn width(&self) -> NonZeroUsize {
        self.width
    }

    pub fn vocabulary(&self) -> NonZeroUsize {
        self.vocabulary
    }

    pub fn as_slice(&self) -> &[f32] {
        &self.data
    }

    pub fn as_view(&self) -> HiddenMatrixView<'_> {
        HiddenMatrixView::new_unchecked(&self.data, self.rows, self.width)
    }
}

/// Output produced by an off-primary draft execution prior to optional
/// primary-device output-head projection.
#[derive(Debug, Clone, PartialEq)]
pub enum OffPrimaryDraftOutput {
    Tokens(Vec<i32>),
    Hidden(DraftHiddenBatch),
}

/// Generation-fenced lane abort hook invoked if an off-primary draft is
/// dropped or aborted before committing back to its session.
pub trait OffPrimaryLaneAbort: Send + Sync {
    fn abort_lane(&self, seq_id: i32, generation: BackendLaneGeneration);
}

/// Deferred feature-ingest receipt captured during a single-checkout
/// off-primary draft execution.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct OffPrimaryIngestReceipt {
    pub(crate) next_position: u64,
    pub(crate) ingest_us: u64,
}

/// Whether an off-primary draft touched backend lane state before returning.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum OffPrimaryExecutionDisposition {
    Executed,
    #[cfg_attr(not(target_os = "macos"), allow(dead_code))]
    StaleBeforeExecution,
    #[cfg_attr(not(target_os = "macos"), allow(dead_code))]
    CancelledBeforeMutation,
}

/// Disarmed payload extracted when committing an [`UncommittedOffPrimaryDraft`].
pub(crate) struct DisarmedOffPrimaryDraft {
    pub(crate) seq_id: i32,
    pub(crate) ane_lane_generation: BackendLaneGeneration,
    pub(crate) abort: Arc<dyn OffPrimaryLaneAbort>,
    pub(crate) anchor_position: u64,
    pub(crate) can_propose: bool,
    pub(crate) consumed_pending: bool,
    pub(crate) consumed_clear: bool,
    pub(crate) ingest_receipt: Option<OffPrimaryIngestReceipt>,
    pub(crate) output: Result<Option<OffPrimaryDraftOutput>>,
    pub(crate) compute_us: u64,
    pub(crate) disposition: OffPrimaryExecutionDisposition,
}

/// Outcome of an off-primary draft execution that must be committed back to
/// its owning session; dropping it uncommitted aborts the backend lane for
/// `(seq_id, ane_lane_generation)`.
#[must_use = "off-primary draft outcome must be committed back to the session"]
pub struct UncommittedOffPrimaryDraft {
    link_id: u64,
    link_generation: SessionLinkGeneration,
    seq_id: i32,
    ane_lane_generation: BackendLaneGeneration,
    abort: Option<Arc<dyn OffPrimaryLaneAbort>>,
    anchor_position: u64,
    can_propose: bool,
    consumed_pending: bool,
    consumed_clear: bool,
    ingest_receipt: Option<OffPrimaryIngestReceipt>,
    output: Result<Option<OffPrimaryDraftOutput>>,
    compute_us: u64,
    draft_row_count: usize,
    disposition: OffPrimaryExecutionDisposition,
    committed: bool,
}

impl UncommittedOffPrimaryDraft {
    #[cfg_attr(not(target_os = "macos"), allow(dead_code))]
    #[expect(
        clippy::too_many_arguments,
        reason = "crate-internal constructor capturing all RAII-guarded off-primary outcome fields"
    )]
    pub(crate) fn new(
        link_id: u64,
        link_generation: SessionLinkGeneration,
        seq_id: i32,
        ane_lane_generation: BackendLaneGeneration,
        abort: Arc<dyn OffPrimaryLaneAbort>,
        anchor_position: u64,
        can_propose: bool,
        consumed_pending: bool,
        consumed_clear: bool,
        ingest_receipt: Option<OffPrimaryIngestReceipt>,
        output: Result<Option<OffPrimaryDraftOutput>>,
        compute_us: u64,
    ) -> Self {
        let draft_row_count = match output.as_ref() {
            Ok(Some(OffPrimaryDraftOutput::Tokens(tokens))) => tokens.len(),
            Ok(Some(OffPrimaryDraftOutput::Hidden(batch))) => batch.rows().get(),
            _ => 0,
        };
        Self {
            link_id,
            link_generation,
            seq_id,
            ane_lane_generation,
            abort: Some(abort),
            anchor_position,
            can_propose,
            consumed_pending,
            consumed_clear,
            ingest_receipt,
            output,
            compute_us,
            draft_row_count,
            disposition: OffPrimaryExecutionDisposition::Executed,
            committed: false,
        }
    }

    #[cfg_attr(not(target_os = "macos"), allow(dead_code))]
    pub(crate) fn new_disarmed(
        link_id: u64,
        link_generation: SessionLinkGeneration,
        seq_id: i32,
        ane_lane_generation: BackendLaneGeneration,
        abort: Arc<dyn OffPrimaryLaneAbort>,
        anchor_position: u64,
        disposition: OffPrimaryExecutionDisposition,
    ) -> Self {
        Self {
            link_id,
            link_generation,
            seq_id,
            ane_lane_generation,
            abort: Some(abort),
            anchor_position,
            can_propose: false,
            consumed_pending: false,
            consumed_clear: false,
            ingest_receipt: None,
            output: Ok(None),
            compute_us: 0,
            draft_row_count: 0,
            disposition,
            committed: true,
        }
    }

    pub(crate) fn disposition(&self) -> OffPrimaryExecutionDisposition {
        self.disposition
    }

    pub(crate) fn link_id(&self) -> u64 {
        self.link_id
    }

    pub(crate) fn seq_id(&self) -> i32 {
        self.seq_id
    }

    pub(crate) fn link_generation(&self) -> SessionLinkGeneration {
        self.link_generation
    }

    pub fn draft_row_count(&self) -> usize {
        self.draft_row_count
    }

    pub fn anchor_position(&self) -> u64 {
        self.anchor_position
    }

    pub fn compute_us(&self) -> u64 {
        self.compute_us
    }

    #[cfg(any(test, feature = "test-support"))]
    pub fn new_for_test(
        seq_id: i32,
        anchor_position: u64,
        output: Result<Option<OffPrimaryDraftOutput>>,
        compute_us: u64,
    ) -> Self {
        struct NoopAbort;
        impl OffPrimaryLaneAbort for NoopAbort {
            fn abort_lane(&self, _seq_id: i32, _generation: BackendLaneGeneration) {}
        }
        let mut draft = Self::new(
            0,
            SessionLinkGeneration::ZERO,
            seq_id,
            BackendLaneGeneration::ZERO,
            Arc::new(NoopAbort),
            anchor_position,
            true,
            false,
            false,
            None,
            output,
            compute_us,
        );
        draft.committed = true;
        draft
    }

    #[cfg(any(test, feature = "test-support"))]
    pub fn is_err(&self) -> bool {
        self.output.is_err()
    }

    /// Marks the draft committed so `Drop` will not abort the lane, and
    /// extracts its commit payload and abort handle.
    pub(crate) fn disarm_and_take(mut self) -> DisarmedOffPrimaryDraft {
        self.committed = true;
        let abort = self
            .abort
            .take()
            .expect("uncommitted off-primary draft holds abort handle until disarmed");
        let ingest_receipt = self.ingest_receipt.take();
        let output = std::mem::replace(&mut self.output, Ok(None));
        DisarmedOffPrimaryDraft {
            seq_id: self.seq_id,
            ane_lane_generation: self.ane_lane_generation,
            abort,
            anchor_position: self.anchor_position,
            can_propose: self.can_propose,
            consumed_pending: self.consumed_pending,
            consumed_clear: self.consumed_clear,
            ingest_receipt,
            output,
            compute_us: self.compute_us,
            disposition: self.disposition,
        }
    }
}

impl Drop for UncommittedOffPrimaryDraft {
    fn drop(&mut self) {
        if !self.committed
            && let Some(abort) = self.abort.take()
        {
            abort.abort_lane(self.seq_id, self.ane_lane_generation);
        }
    }
}

/// Prepared off-primary draft proposal ready to execute outside the primary
/// GPU runtime mutex.
pub trait PreparedOffPrimaryDraft: Send + 'static {
    fn draft_row_count(&self) -> usize;
    fn set_max_drafts(&mut self, max_drafts: usize);
    fn execute(self: Box<Self>, cancel: Option<&AtomicBool>) -> UncommittedOffPrimaryDraft;

    fn supported_batch_lanes(&self) -> &[usize] {
        &[]
    }

    fn batch_group_id(&self) -> Option<u64> {
        None
    }

    fn concrete_type_id(&self) -> Option<TypeId> {
        None
    }

    fn into_any(self: Box<Self>) -> Option<Box<dyn Any + Send>> {
        None
    }

    fn execute_batch(
        self: Box<Self>,
        cancel: Option<Arc<AtomicBool>>,
        rest: Vec<(OffPrimaryDraftJob, Option<Arc<AtomicBool>>)>,
    ) -> Vec<UncommittedOffPrimaryDraft> {
        let mut out = Vec::with_capacity(rest.len().saturating_add(1));
        out.push(self.execute(cancel.as_deref()));
        for (job, item_cancel) in rest {
            out.push(job.execute(item_cancel.as_deref()));
        }
        out
    }
}

/// Backend-neutral handle for executing a prepared off-primary draft proposal.
pub struct OffPrimaryDraftJob(Box<dyn PreparedOffPrimaryDraft>);

impl OffPrimaryDraftJob {
    pub fn new(inner: Box<dyn PreparedOffPrimaryDraft>) -> Self {
        Self(inner)
    }

    pub fn draft_row_count(&self) -> usize {
        self.0.draft_row_count()
    }

    pub fn set_max_drafts(&mut self, max_drafts: usize) {
        self.0.set_max_drafts(max_drafts);
    }

    pub fn supported_batch_lanes(&self) -> &[usize] {
        self.0.supported_batch_lanes()
    }

    pub fn batch_group_id(&self) -> Option<u64> {
        self.0.batch_group_id()
    }

    #[cfg_attr(not(target_os = "macos"), allow(dead_code))]
    pub(crate) fn concrete_type_id(&self) -> Option<TypeId> {
        self.0.concrete_type_id()
    }

    #[cfg_attr(not(target_os = "macos"), allow(dead_code))]
    pub(crate) fn into_any(self) -> Option<Box<dyn Any + Send>> {
        self.0.into_any()
    }

    pub fn execute(self, cancel: Option<&AtomicBool>) -> UncommittedOffPrimaryDraft {
        self.0.execute(cancel)
    }

    pub fn execute_batch(
        jobs: Vec<(OffPrimaryDraftJob, Option<Arc<AtomicBool>>)>,
    ) -> Vec<UncommittedOffPrimaryDraft> {
        if jobs.is_empty() {
            return Vec::new();
        }
        let mut iter = jobs.into_iter();
        let (first, first_cancel) = iter.next().expect("non-empty off-primary batch");
        let rest: Vec<_> = iter.collect();
        if rest.is_empty() || first.supported_batch_lanes().is_empty() {
            let mut out = Vec::with_capacity(rest.len().saturating_add(1));
            out.push(first.execute(first_cancel.as_deref()));
            for (job, cancel) in rest {
                out.push(job.execute(cancel.as_deref()));
            }
            return out;
        }
        first.0.execute_batch(first_cancel, rest)
    }
}

/// Directive for whether post-verify commit should also prepare the next
/// off-primary draft proposal while `&mut RuntimeState` is still held.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum NextOffPrimaryPrepare {
    Skip,
    Prepare { max_drafts: NonZeroUsize },
}

/// Off-primary draft proposal prepared immediately after a verify window commits.
pub struct PiggybackedOffPrimaryDraft {
    pub anchor: i32,
    pub anchor_position: u64,
    pub job: OffPrimaryDraftJob,
}

/// Lock-free telemetry provider reporting off-primary queue occupancy and ETA.
///
/// Backends wrap a `Weak` reference so consumers (such as `DirectSessions`)
/// never extend the lifetime of the underlying draft backend.
#[derive(Clone)]
pub struct OffPrimaryTelemetry {
    provider: Arc<dyn Fn() -> Option<OffPrimaryQueueEta> + Send + Sync>,
    supported_batch_lanes: Arc<[usize]>,
}

impl OffPrimaryTelemetry {
    pub fn new(provider: Arc<dyn Fn() -> Option<OffPrimaryQueueEta> + Send + Sync>) -> Self {
        Self {
            provider,
            supported_batch_lanes: Arc::from([]),
        }
    }

    pub fn with_batch_lanes(
        provider: Arc<dyn Fn() -> Option<OffPrimaryQueueEta> + Send + Sync>,
        supported_batch_lanes: Vec<usize>,
    ) -> Self {
        Self {
            provider,
            supported_batch_lanes: Arc::from(supported_batch_lanes),
        }
    }

    pub fn queue_eta(&self) -> Option<OffPrimaryQueueEta> {
        (self.provider)()
    }

    pub fn supported_batch_lanes(&self) -> &[usize] {
        &self.supported_batch_lanes
    }

    pub fn max_batch_lanes(&self) -> std::num::NonZeroUsize {
        std::num::NonZeroUsize::new(
            self.supported_batch_lanes
                .iter()
                .copied()
                .max()
                .unwrap_or(1)
                .max(1),
        )
        .expect("max_batch_lanes is at least 1")
    }
}

/// Backend interface for off-primary draft execution, telemetry, and lane aborts.
pub trait OffPrimaryDraftBackend: Send + Sync {
    fn execution_mode(&self) -> DraftExecutionMode;
    fn telemetry(&self) -> OffPrimaryTelemetry;
    fn abort_lane(&self, seq_id: i32, generation: BackendLaneGeneration);
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Weak;
    use std::sync::atomic::AtomicUsize;
    use std::time::Duration;

    struct CountingAbort {
        calls: AtomicUsize,
        last_seq: std::sync::Mutex<Option<(i32, BackendLaneGeneration)>>,
    }

    impl CountingAbort {
        fn new() -> Self {
            Self {
                calls: AtomicUsize::new(0),
                last_seq: std::sync::Mutex::new(None),
            }
        }
    }

    impl OffPrimaryLaneAbort for CountingAbort {
        fn abort_lane(&self, seq_id: i32, generation: BackendLaneGeneration) {
            self.calls.fetch_add(1, Ordering::Relaxed);
            *self.last_seq.lock().unwrap() = Some((seq_id, generation));
        }
    }

    #[test]
    fn uncommitted_draft_aborts_on_drop_and_not_after_disarm() {
        let abort = Arc::new(CountingAbort::new());
        let draft = UncommittedOffPrimaryDraft::new(
            11,
            SessionLinkGeneration::new(22),
            3,
            BackendLaneGeneration::new(42),
            abort.clone(),
            10,
            true,
            false,
            false,
            None,
            Ok(Some(OffPrimaryDraftOutput::Tokens(vec![1, 2]))),
            150,
        );
        assert_eq!(draft.link_id(), 11);
        assert_eq!(draft.link_generation(), SessionLinkGeneration::new(22));
        assert_eq!(draft.seq_id(), 3);
        assert_eq!(draft.draft_row_count(), 2);
        assert_eq!(draft.anchor_position(), 10);
        assert_eq!(draft.compute_us(), 150);
        drop(draft);
        assert_eq!(abort.calls.load(Ordering::Relaxed), 1);
        assert_eq!(
            *abort.last_seq.lock().unwrap(),
            Some((3, BackendLaneGeneration::new(42)))
        );

        let abort2 = Arc::new(CountingAbort::new());
        let draft2 = UncommittedOffPrimaryDraft::new(
            12,
            SessionLinkGeneration::new(23),
            5,
            BackendLaneGeneration::new(99),
            abort2.clone(),
            20,
            false,
            true,
            true,
            None,
            Ok(Some(OffPrimaryDraftOutput::Tokens(vec![7]))),
            80,
        );
        let disarmed = draft2.disarm_and_take();
        assert_eq!(
            (
                disarmed.seq_id,
                disarmed.ane_lane_generation,
                disarmed.anchor_position,
                disarmed.can_propose,
                disarmed.consumed_pending,
                disarmed.consumed_clear,
                disarmed.compute_us,
            ),
            (5, BackendLaneGeneration::new(99), 20, false, true, true, 80)
        );
        assert_eq!(abort2.calls.load(Ordering::Relaxed), 0);
    }

    #[test]
    fn telemetry_backed_by_weak_returns_none_after_backend_drops() {
        struct DummyBackend {
            eta: OffPrimaryQueueEta,
        }

        let backend = Arc::new(DummyBackend {
            eta: OffPrimaryQueueEta {
                device_slots: NonZeroUsize::new(1),
                effective_model_slots: NonZeroUsize::new(1),
                active_dispatches: 1,
                queued_dispatches: 2,
                earliest_remaining: Some(Duration::from_millis(3)),
                ewma_service_time: Some(Duration::from_millis(4)),
            },
        });
        let weak: Weak<DummyBackend> = Arc::downgrade(&backend);
        let telemetry =
            OffPrimaryTelemetry::new(Arc::new(move || weak.upgrade().map(|inner| inner.eta)));

        assert_eq!(
            telemetry.queue_eta().and_then(|q| q.earliest_remaining),
            Some(Duration::from_millis(3))
        );
        drop(backend);
        assert_eq!(telemetry.queue_eta(), None);
    }

    #[test]
    fn draft_hidden_batch_rejects_mismatched_lengths() {
        let rows = NonZeroUsize::new(2).unwrap();
        let width = NonZeroUsize::new(3).unwrap();
        let vocab = NonZeroUsize::new(100).unwrap();

        assert!(DraftHiddenBatch::new(rows, width, vocab, vec![0.0; 5]).is_err());
        assert!(DraftHiddenBatch::new(rows, width, vocab, vec![0.0; 7]).is_err());
        let ok = DraftHiddenBatch::new(rows, width, vocab, vec![1.0; 6]).unwrap();
        assert_eq!(ok.rows(), rows);
        assert_eq!(ok.width(), width);
        assert_eq!(ok.vocabulary(), vocab);
        assert_eq!(ok.as_slice().len(), 6);
        let view = ok.as_view();
        assert_eq!(view.rows(), rows);
        assert_eq!(view.width(), width);
        assert_eq!(view.as_slice(), ok.as_slice());
    }

    #[test]
    fn off_primary_job_set_max_drafts_updates_draft_row_count() {
        struct DummyPrepared {
            max_drafts: usize,
        }
        impl PreparedOffPrimaryDraft for DummyPrepared {
            fn draft_row_count(&self) -> usize {
                self.max_drafts
            }
            fn set_max_drafts(&mut self, max_drafts: usize) {
                self.max_drafts = max_drafts;
            }
            fn execute(
                self: Box<Self>,
                _cancel: Option<&AtomicBool>,
            ) -> UncommittedOffPrimaryDraft {
                UncommittedOffPrimaryDraft::new(
                    1,
                    SessionLinkGeneration::new(1),
                    0,
                    BackendLaneGeneration::ZERO,
                    Arc::new(CountingAbort::new()),
                    0,
                    true,
                    false,
                    false,
                    None,
                    Ok(None),
                    0,
                )
            }
        }

        let mut job = OffPrimaryDraftJob::new(Box::new(DummyPrepared { max_drafts: 8 }));
        assert_eq!(job.draft_row_count(), 8);
        job.set_max_drafts(4);
        assert_eq!(job.draft_row_count(), 4);
        let outcome = job.execute(None);
        drop(outcome);
    }

    #[test]
    fn off_primary_telemetry_exposes_supported_batch_lanes() {
        let empty = OffPrimaryTelemetry::new(Arc::new(|| None));
        assert!(empty.supported_batch_lanes().is_empty());

        let with_lanes = OffPrimaryTelemetry::with_batch_lanes(Arc::new(|| None), vec![2, 4]);
        assert_eq!(with_lanes.supported_batch_lanes(), &[2, 4]);
    }

    #[test]
    fn off_primary_job_execute_batch_handles_empty_singleton_fallback_and_batch() {
        struct BatchDummy {
            seq_id: i32,
            lanes: Vec<usize>,
            execute_calls: Arc<AtomicUsize>,
            batch_calls: Arc<AtomicUsize>,
        }
        impl PreparedOffPrimaryDraft for BatchDummy {
            fn draft_row_count(&self) -> usize {
                1
            }
            fn set_max_drafts(&mut self, _max_drafts: usize) {}
            fn supported_batch_lanes(&self) -> &[usize] {
                &self.lanes
            }
            fn execute(
                self: Box<Self>,
                _cancel: Option<&AtomicBool>,
            ) -> UncommittedOffPrimaryDraft {
                self.execute_calls.fetch_add(1, Ordering::SeqCst);
                UncommittedOffPrimaryDraft::new_for_test(
                    self.seq_id,
                    self.seq_id as u64,
                    Ok(Some(OffPrimaryDraftOutput::Tokens(vec![self.seq_id]))),
                    1,
                )
            }
            fn execute_batch(
                self: Box<Self>,
                cancel: Option<Arc<AtomicBool>>,
                rest: Vec<(OffPrimaryDraftJob, Option<Arc<AtomicBool>>)>,
            ) -> Vec<UncommittedOffPrimaryDraft> {
                self.batch_calls.fetch_add(1, Ordering::SeqCst);
                let mut out = Vec::with_capacity(rest.len() + 1);
                out.push(UncommittedOffPrimaryDraft::new_for_test(
                    self.seq_id,
                    self.seq_id as u64,
                    Ok(Some(OffPrimaryDraftOutput::Tokens(vec![self.seq_id]))),
                    2,
                ));
                let _ = cancel;
                for (job, item_cancel) in rest {
                    out.push(job.execute(item_cancel.as_deref()));
                }
                out
            }
        }

        assert!(OffPrimaryDraftJob::execute_batch(Vec::new()).is_empty());

        let exec_calls = Arc::new(AtomicUsize::new(0));
        let batch_calls = Arc::new(AtomicUsize::new(0));
        let mk = |seq_id: i32, lanes: Vec<usize>| {
            OffPrimaryDraftJob::new(Box::new(BatchDummy {
                seq_id,
                lanes,
                execute_calls: Arc::clone(&exec_calls),
                batch_calls: Arc::clone(&batch_calls),
            }))
        };

        // Singleton runs execute directly without entering execute_batch.
        let single = OffPrimaryDraftJob::execute_batch(vec![(mk(1, vec![2, 4]), None)]);
        assert_eq!(single.len(), 1);
        assert_eq!(exec_calls.load(Ordering::SeqCst), 1);
        assert_eq!(batch_calls.load(Ordering::SeqCst), 0);

        // Unsupported lanes fall back to sequential execute.
        let fallback =
            OffPrimaryDraftJob::execute_batch(vec![(mk(2, vec![]), None), (mk(3, vec![]), None)]);
        assert_eq!(fallback.len(), 2);
        assert_eq!(exec_calls.load(Ordering::SeqCst), 3);
        assert_eq!(batch_calls.load(Ordering::SeqCst), 0);

        // Multi-lane supported jobs delegate to execute_batch.
        let batched = OffPrimaryDraftJob::execute_batch(vec![
            (mk(4, vec![2, 4]), None),
            (mk(5, vec![2, 4]), None),
        ]);
        assert_eq!(batched.len(), 2);
        assert_eq!(batched[0].anchor_position(), 4);
        assert_eq!(batched[1].anchor_position(), 5);
        assert_eq!(batch_calls.load(Ordering::SeqCst), 1);
    }
}
