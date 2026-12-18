//! Backend-neutral off-primary DFlash draft execution, telemetry, and RAII
//! lane abort primitives.

use std::num::NonZeroUsize;
use std::sync::Arc;
use std::sync::atomic::AtomicBool;

use anyhow::{Result, bail};

/// Lock-free off-primary queue occupancy and service-time telemetry shared
/// with the speculative wave scheduler.
pub use skippy_offload::OffloadQueueEta as OffPrimaryQueueEta;

/// Where draft proposals execute relative to the primary target device.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum DraftExecutionMode {
    /// Draft runs on the primary target device, serialised with verification.
    #[default]
    InBand,
    /// Draft executes concurrently on a separate device (2nd GPU, NPU, ANE).
    OffPrimary,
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
    fn abort_lane(&self, seq_id: i32, generation: u64);
}

/// Deferred feature-ingest receipt captured during a single-checkout
/// off-primary draft execution.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct OffPrimaryIngestReceipt {
    pub(crate) next_position: u64,
    pub(crate) ingest_us: u64,
}

/// Outcome of an off-primary draft execution that must be committed back to
/// its owning session; dropping it uncommitted aborts the backend lane for
/// `(seq_id, generation)`.
#[must_use = "off-primary draft outcome must be committed back to the session"]
pub struct UncommittedOffPrimaryDraft {
    seq_id: i32,
    generation: u64,
    abort: Arc<dyn OffPrimaryLaneAbort>,
    anchor_position: u64,
    had_pending_ingest: bool,
    ingest_receipt: Option<OffPrimaryIngestReceipt>,
    output: Result<Option<OffPrimaryDraftOutput>>,
    compute_us: u64,
    draft_row_count: usize,
    committed: bool,
}

impl UncommittedOffPrimaryDraft {
    #[cfg_attr(not(target_os = "macos"), allow(dead_code))]
    #[expect(
        clippy::too_many_arguments,
        reason = "crate-internal constructor capturing all RAII-guarded off-primary outcome fields"
    )]
    pub(crate) fn new(
        seq_id: i32,
        generation: u64,
        abort: Arc<dyn OffPrimaryLaneAbort>,
        anchor_position: u64,
        had_pending_ingest: bool,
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
            seq_id,
            generation,
            abort,
            anchor_position,
            had_pending_ingest,
            ingest_receipt,
            output,
            compute_us,
            draft_row_count,
            committed: false,
        }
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

    /// Marks the draft committed so `Drop` will not abort the lane, and
    /// extracts its commit payload and abort handle.
    #[expect(
        clippy::type_complexity,
        reason = "crate-internal extraction of all RAII-guarded commit fields"
    )]
    pub(crate) fn disarm_and_take(
        mut self,
    ) -> (
        i32,
        u64,
        Arc<dyn OffPrimaryLaneAbort>,
        u64,
        bool,
        Option<OffPrimaryIngestReceipt>,
        Result<Option<OffPrimaryDraftOutput>>,
        u64,
    ) {
        self.committed = true;
        let abort = Arc::clone(&self.abort);
        let ingest_receipt = self.ingest_receipt.take();
        let output = std::mem::replace(&mut self.output, Ok(None));
        (
            self.seq_id,
            self.generation,
            abort,
            self.anchor_position,
            self.had_pending_ingest,
            ingest_receipt,
            output,
            self.compute_us,
        )
    }
}

impl Drop for UncommittedOffPrimaryDraft {
    fn drop(&mut self) {
        if !self.committed {
            self.abort.abort_lane(self.seq_id, self.generation);
        }
    }
}

/// Prepared off-primary draft proposal ready to execute outside the primary
/// GPU runtime mutex.
pub trait PreparedOffPrimaryDraft: Send {
    fn draft_row_count(&self) -> usize;
    fn execute(self: Box<Self>, cancel: Option<&AtomicBool>) -> UncommittedOffPrimaryDraft;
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

    pub fn execute(self, cancel: Option<&AtomicBool>) -> UncommittedOffPrimaryDraft {
        self.0.execute(cancel)
    }
}

/// Lock-free telemetry provider reporting off-primary queue occupancy and ETA.
///
/// Backends wrap a `Weak` reference so consumers (such as `DirectSessions`)
/// never extend the lifetime of the underlying draft backend.
#[derive(Clone)]
pub struct OffPrimaryTelemetry(Arc<dyn Fn() -> Option<OffPrimaryQueueEta> + Send + Sync>);

impl OffPrimaryTelemetry {
    pub fn new(provider: Arc<dyn Fn() -> Option<OffPrimaryQueueEta> + Send + Sync>) -> Self {
        Self(provider)
    }

    pub fn queue_eta(&self) -> Option<OffPrimaryQueueEta> {
        (self.0)()
    }
}

/// Backend interface for off-primary draft execution, telemetry, and lane aborts.
pub trait OffPrimaryDraftBackend: Send + Sync {
    fn execution_mode(&self) -> DraftExecutionMode;
    fn telemetry(&self) -> OffPrimaryTelemetry;
    fn abort_lane(&self, seq_id: i32, generation: u64);
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Weak;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::time::Duration;

    struct CountingAbort {
        calls: AtomicUsize,
        last_seq: std::sync::Mutex<Option<(i32, u64)>>,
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
        fn abort_lane(&self, seq_id: i32, generation: u64) {
            self.calls.fetch_add(1, Ordering::Relaxed);
            *self.last_seq.lock().unwrap() = Some((seq_id, generation));
        }
    }

    #[test]
    fn uncommitted_draft_aborts_on_drop_and_not_after_disarm() {
        let abort = Arc::new(CountingAbort::new());
        let draft = UncommittedOffPrimaryDraft::new(
            3,
            42,
            abort.clone(),
            10,
            false,
            None,
            Ok(Some(OffPrimaryDraftOutput::Tokens(vec![1, 2]))),
            150,
        );
        assert_eq!(draft.draft_row_count(), 2);
        assert_eq!(draft.anchor_position(), 10);
        assert_eq!(draft.compute_us(), 150);
        drop(draft);
        assert_eq!(abort.calls.load(Ordering::Relaxed), 1);
        assert_eq!(*abort.last_seq.lock().unwrap(), Some((3, 42)));

        let abort2 = Arc::new(CountingAbort::new());
        let draft2 = UncommittedOffPrimaryDraft::new(
            5,
            99,
            abort2.clone(),
            20,
            true,
            None,
            Ok(Some(OffPrimaryDraftOutput::Tokens(vec![7]))),
            80,
        );
        let (seq_id, generation, _, anchor_pos, had_pending_ingest, _, _, compute_us) =
            draft2.disarm_and_take();
        assert_eq!(
            (
                seq_id,
                generation,
                anchor_pos,
                had_pending_ingest,
                compute_us
            ),
            (5, 99, 20, true, 80)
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
    }
}
