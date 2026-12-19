//! Bounded flush of the most valuable resident prefixes to the durable tier
//! when the stage stops serving. Shutdown is the last chance to keep a
//! prefix, so the entries the eviction policy would give up first go last:
//! the flush orders resident entries with the scheduler's eviction policy,
//! inverted, and offers the highest retention priority and value density
//! (recompute cost per token) first. The cheap filters run on resident
//! metadata before any export is measured, and the flush stops at its byte
//! budget or its deadline, whichever comes first.

use std::collections::{BTreeSet, HashMap, VecDeque};
use std::time::{Duration, Instant};

use skippy_scheduler::{EvictableCacheEntry, rank_eviction_candidates};

use super::work::{PrefixCapture, ShutdownCaptureSizing, same_kv_layout};
use super::*;
use crate::kv_integration::config::{kv_page_geometry, kv_range_descriptor};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct FlushLimits {
    pub(crate) budget_bytes: u64,
    pub(crate) timeout: Duration,
}

impl FlushLimits {
    /// The flush's budget and deadline from the cache's persistence policy;
    /// `None` while the policy's shutdown flush is off.
    pub(crate) fn resolve(cache: &skippy_protocol::StageKvCacheConfig) -> Option<Self> {
        match cache
            .persistence
            .map_or(skippy_protocol::ShutdownFlushPolicy::default(), |policy| {
                policy.shutdown_flush
            }) {
            skippy_protocol::ShutdownFlushPolicy::Disabled => None,
            skippy_protocol::ShutdownFlushPolicy::Bounded {
                budget_bytes,
                timeout_ms,
            } => Some(Self {
                budget_bytes: budget_bytes.get(),
                timeout: Duration::from_millis(timeout_ms.get()),
            }),
        }
    }
}

/// One resident entry the flush may offer, copied out of the radix so the
/// flush never holds the radix lock. `export_bytes` is the payload size the
/// capture will allocate, zero until the entry is measured; the budget
/// charges what the export actually copies rather than resident metadata.
/// When the capture extends a durable ancestor, `delta_from` is the first
/// token it copies and `delta_layout` is the page layout that ancestor was
/// recorded with; the budget charges the rows past the ancestor, not the
/// whole page.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct FlushCandidate {
    pub(crate) namespace: String,
    pub(crate) tokens: Vec<i32>,
    pub(crate) token_count: u64,
    pub(crate) recompute_cost: u64,
    pub(crate) last_used: u64,
    pub(crate) retention_priority: u64,
    pub(crate) export_bytes: u64,
    pub(crate) delta_from: Option<u64>,
    pub(crate) delta_layout: Option<RuntimeKvPageDesc>,
}

impl FlushCandidate {
    fn new(entry: &skippy_cache::RadixEvictionCandidate<RadixResidentEntry>) -> Self {
        Self {
            namespace: entry.namespace.clone(),
            tokens: entry.tokens.clone(),
            token_count: entry.value.token_count,
            recompute_cost: entry.value.recompute_cost,
            last_used: entry.last_used,
            retention_priority: entry.value.retention_priority,
            export_bytes: 0,
            delta_from: None,
            delta_layout: None,
        }
    }

    fn with_export_bytes(mut self, export_bytes: u64) -> Self {
        self.export_bytes = export_bytes;
        self
    }

    /// The entry as the eviction ranker sees it: one unit per token it
    /// stands for, named by its prefix key so the rank is deterministic.
    fn evictable(&self) -> EvictableCacheEntry {
        EvictableCacheEntry {
            id: skippy_cache::l3_prefix_key(&self.namespace, &self.tokens),
            units: self.token_count.max(self.tokens.len() as u64),
            recompute_cost: self.recompute_cost,
            last_used: self.last_used,
            retention_priority: self.retention_priority,
        }
    }
}

/// The entries a flush offers, in capture order, and why it left the rest.
#[derive(Debug, Default, PartialEq, Eq)]
pub(crate) struct ShutdownFlushPlan {
    pub(crate) captures: Vec<FlushCandidate>,
    pub(crate) skipped_min_tokens: usize,
    pub(crate) skipped_durable: usize,
}

/// Filter and order resident entries for a shutdown flush.
///
/// An entry is skipped when it is shorter than `min_tokens`, a duplicate of
/// one already kept, or already durable (`durable_len` returns a recorded
/// length covering it). The survivors are ranked with the scheduler's
/// eviction policy, which lists the entry cheapest to lose first, and that
/// order is inverted: the highest retention priority goes first, then the
/// highest recompute cost per token, then the most recently used. Nothing
/// here measures an export, so the survivors still carry no byte count.
pub(crate) fn plan_shutdown_flush(
    candidates: Vec<FlushCandidate>,
    durable_len: impl Fn(&FlushCandidate) -> Option<u64>,
    min_tokens: u64,
) -> ShutdownFlushPlan {
    let mut plan = ShutdownFlushPlan::default();
    let mut seen = BTreeSet::new();
    let mut entries = Vec::new();
    let mut by_id = HashMap::new();
    for candidate in candidates {
        if !seen.insert((candidate.namespace.clone(), candidate.tokens.clone())) {
            continue;
        }
        if candidate.token_count < min_tokens {
            plan.skipped_min_tokens += 1;
        } else if durable_len(&candidate).is_some_and(|len| len >= candidate.token_count) {
            plan.skipped_durable += 1;
        } else {
            let entry = candidate.evictable();
            by_id.insert(entry.id.clone(), candidate);
            entries.push(entry);
        }
    }
    rank_eviction_candidates(&mut entries);
    plan.captures = entries
        .into_iter()
        .rev()
        .filter_map(|entry| by_id.remove(&entry.id))
        .collect();
    plan
}

/// Charge one measured candidate against `budget_bytes`, advancing
/// `offered_bytes` when it fits.
fn admit_to_budget(offered_bytes: &mut u64, export_bytes: u64, budget_bytes: u64) -> bool {
    if offered_bytes.saturating_add(export_bytes) > budget_bytes {
        false
    } else {
        *offered_bytes += export_bytes;
        true
    }
}

#[cfg(test)]
fn charge_budget(
    measured: Vec<FlushCandidate>,
    mut unmeasured: VecDeque<FlushCandidate>,
    budget_bytes: u64,
) -> (VecDeque<FlushCandidate>, usize) {
    let mut offered_bytes = 0u64;
    let mut pending = VecDeque::with_capacity(measured.len() + unmeasured.len());
    let mut skipped = 0;
    for candidate in measured {
        if admit_to_budget(&mut offered_bytes, candidate.export_bytes, budget_bytes) {
            pending.push_back(candidate);
        } else {
            skipped += 1;
        }
    }
    pending.append(&mut unmeasured);
    (pending, skipped)
}

/// How a flush ended.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum ShutdownFlushOutcome {
    /// The stage keeps no resident prefixes, has no durable tier or writer,
    /// or the flush is off; nothing was offered.
    Disabled,
    /// The deadline arrived with entries still to offer.
    TimedOut,
    /// Every planned entry was offered.
    Complete,
}

/// Counters for one flush. `bytes` sums the measured export bytes of the
/// entries offered; the durable writer completes them after the capture phase.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct ShutdownFlushSummary {
    pub(crate) outcome: ShutdownFlushOutcome,
    pub(crate) captured: usize,
    pub(crate) skipped_durable: usize,
    pub(crate) skipped_min_tokens: usize,
    pub(crate) skipped_budget: usize,
    pub(crate) failed: usize,
    pub(crate) bytes: u64,
    pub(crate) elapsed_ms: u64,
}

/// The lane a measurement runs under when no session is left: nothing is
/// scheduled on it, and it is released before the lock is.
const IDLE_SESSION: &str = "native-prefix-durable-capture";

/// How the capture of one entry stands, shared between the flush and the
/// capture job it installs in the runtime: the job reports each step back
/// and the flush keeps its counters off that report.
#[derive(Debug, Default)]
struct ShutdownCapture {
    /// Bytes the last step copied.
    copied: u64,
    /// Set once the capture ended.
    outcome: Option<ShutdownCaptureOutcome>,
}

/// How a shutdown capture ended.
#[derive(Debug, PartialEq, Eq)]
enum ShutdownCaptureOutcome {
    /// Handed to the durable writer.
    Queued,
    /// Stopped without reaching the writer.
    Stopped,
    Failed,
}

/// A shutdown flush in progress on the scheduler thread. The plan is made
/// under one short hold of the runtime lock; the flush then installs each
/// entry's capture in the runtime as a shutdown capture and advances it one
/// step per hold through the same step policy a request's capture goes
/// through, so the lock is never kept across the durable tier's reads or
/// across the pause before a refused step is tried again.
pub(crate) struct ShutdownFlush {
    kv: Arc<KvStageIntegration>,
    started: Instant,
    deadline: Instant,
    expects_native_kv: bool,
    /// Resident entries awaiting measurement and budget admission: copied out
    /// of the radix by [`Self::plan`], filtered and ordered by [`Self::rank`],
    /// then drained one entry per runtime lock hold by [`Self::measure_next`].
    unmeasured: VecDeque<FlushCandidate>,
    /// Measured entries admitted within the byte budget, first to capture first.
    pending: VecDeque<FlushCandidate>,
    budget_used: u64,
    /// The entry whose capture is installed in the runtime, and where that
    /// capture reports its progress.
    current: Option<FlushCandidate>,
    progress: Option<Arc<Mutex<ShutdownCapture>>>,
    /// A capture that ended without reaching the writer, to classify once
    /// the runtime lock is released: that asks the durable tier.
    stopped: Option<FlushCandidate>,
    summary: ShutdownFlushSummary,
}

fn kv_flush_enabled(kv: &KvStageIntegration) -> bool {
    kv.records_resident_prefixes()
        && kv.l3.is_some()
        && kv.durable_sender().is_some()
        && kv.turn_persistence != TurnPersistenceTrigger::Off
}

impl ShutdownFlush {
    fn new_empty(
        kv: Arc<KvStageIntegration>,
        started: Instant,
        deadline: Instant,
        outcome: ShutdownFlushOutcome,
    ) -> Self {
        let expects_native_kv = kv
            .loaded_memory_cache
            .is_some_and(|capabilities| capabilities.resident_attention);
        Self {
            kv,
            started,
            deadline,
            expects_native_kv,
            unmeasured: VecDeque::new(),
            pending: VecDeque::new(),
            budget_used: 0,
            current: None,
            progress: None,
            stopped: None,
            summary: ShutdownFlushSummary {
                outcome,
                captured: 0,
                skipped_durable: 0,
                skipped_min_tokens: 0,
                skipped_budget: 0,
                failed: 0,
                bytes: 0,
                elapsed_ms: 0,
            },
        }
    }

    /// Construct a flush that reached its deadline before it could take the
    /// runtime lock to plan.
    pub(crate) fn timed_out(
        kv: Arc<KvStageIntegration>,
        started: Instant,
        deadline: Instant,
    ) -> Self {
        let outcome = if kv_flush_enabled(&kv) {
            ShutdownFlushOutcome::TimedOut
        } else {
            ShutdownFlushOutcome::Disabled
        };
        Self::new_empty(kv, started, deadline, outcome)
    }

    /// Plan the flush while the runtime lock is held: drop the captures
    /// already queued, which would redo a copy this flush makes itself, and
    /// copy the resident entries out of the radix. Nothing here reads disk
    /// or measures an export.
    pub(crate) fn plan(
        kv: Arc<KvStageIntegration>,
        runtime: &mut RuntimeState,
        started: Instant,
        deadline: Instant,
    ) -> Self {
        runtime.cancel_prefix_captures();
        if !kv_flush_enabled(&kv) {
            return Self::new_empty(kv, started, deadline, ShutdownFlushOutcome::Disabled);
        }
        let mut flush = Self::new_empty(kv, started, deadline, ShutdownFlushOutcome::Complete);
        flush.unmeasured = flush
            .kv
            .radix
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .unreferenced_resident_snapshot()
            .iter()
            .map(FlushCandidate::new)
            .collect();
        flush
    }

    /// Filter and order the entries, and drop the ones the flush will not
    /// offer. Asks the durable tier which entries a record already covers,
    /// and resolves the durable ancestor each survivor would extend, so
    /// both L3 reads run once the runtime lock is released: the measurement
    /// that charges the delta never touches the disk.
    pub(crate) fn rank(&mut self) {
        if self.summary.outcome == ShutdownFlushOutcome::Disabled {
            return;
        }
        let expects_native_kv = self.expects_native_kv;
        let plan = plan_shutdown_flush(
            std::mem::take(&mut self.unmeasured).into(),
            |candidate| self.kv.durable_prefix_len(candidate, expects_native_kv),
            self.kv.checkpoint_policy.min_tokens,
        );
        self.summary.skipped_durable = plan.skipped_durable;
        self.summary.skipped_min_tokens = plan.skipped_min_tokens;
        self.unmeasured = plan.captures.into();
        for candidate in self.unmeasured.iter_mut() {
            if let Some((from_token, layout)) = self.kv.flush_delta_from(candidate) {
                candidate.delta_from = Some(from_token);
                candidate.delta_layout = Some(layout);
            }
        }
    }

    /// Whether ranked entries remain to measure under the runtime lock.
    pub(crate) fn has_unmeasured(&self) -> bool {
        !self.unmeasured.is_empty()
    }

    /// Measure one ranked entry under the runtime lock and charge it against
    /// the budget. Running one entry per lock hold avoids holding `&mut
    /// RuntimeState` across unbounded export copies. An entry that cannot be
    /// measured is counted as failed; when the deadline arrives with entries
    /// still unmeasured, they stay unmeasured and the flush is marked timed
    /// out so `Complete` is never emitted after a measurement timeout.
    pub(crate) fn measure_next(&mut self, runtime: &mut RuntimeState) -> bool {
        if self.unmeasured.is_empty() {
            return false;
        }
        if Instant::now() >= self.deadline {
            if self.summary.outcome != ShutdownFlushOutcome::Disabled {
                self.summary.outcome = ShutdownFlushOutcome::TimedOut;
            }
            return false;
        }
        let budget = self
            .kv
            .shutdown_flush_limits
            .map_or(0, |limits| limits.budget_bytes);
        let active = runtime.active_session_id();
        let borrowed_idle = active.is_none();
        let Some(session) = active.or_else(|| {
            runtime
                .ensure_session_active(IDLE_SESSION)
                .inspect_err(|error| {
                    tracing::debug!(%error, "shutdown prefix flush could not acquire idle lane");
                })
                .ok()
                .map(|()| IDLE_SESSION.to_owned())
        }) else {
            self.summary.failed += self.unmeasured.len();
            self.unmeasured.clear();
            return false;
        };
        if let Some(candidate) = self.unmeasured.pop_front() {
            if let Some(candidate) = self.measure_candidate(runtime, &session, candidate) {
                if admit_to_budget(&mut self.budget_used, candidate.export_bytes, budget) {
                    self.pending.push_back(candidate);
                } else {
                    self.summary.skipped_budget += 1;
                }
            } else {
                self.summary.failed += 1;
            }
        }
        if borrowed_idle {
            let _ = runtime.drop_session_timed(&session).inspect_err(|error| {
                tracing::debug!(%error, "shutdown prefix flush could not release idle lane");
            });
        }
        if !self.unmeasured.is_empty() && Instant::now() >= self.deadline {
            if self.summary.outcome != ShutdownFlushOutcome::Disabled {
                self.summary.outcome = ShutdownFlushOutcome::TimedOut;
            }
            return false;
        }
        !self.unmeasured.is_empty()
    }

    fn measure_candidate(
        &self,
        runtime: &mut RuntimeState,
        session: &str,
        candidate: FlushCandidate,
    ) -> Option<FlushCandidate> {
        let entry = self
            .kv
            .radix
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .resident_exact(&candidate.namespace, &candidate.tokens)
            .map(|entry| entry.value);
        let Some(entry) = entry else {
            tracing::debug!(
                namespace = %candidate.namespace,
                "shutdown flush skipped a resident prefix that is no longer resident"
            );
            return None;
        };
        let export_bytes = self
            .kv
            .shutdown_export_bytes(runtime, session, entry.seq_id, &candidate)
            .inspect_err(|error| {
                tracing::debug!(%error, "shutdown flush could not measure a resident prefix");
            })
            .ok()?;
        if export_bytes.is_none() {
            tracing::debug!(
                namespace = %candidate.namespace,
                "shutdown flush skipped a resident prefix with no exportable state"
            );
        }
        export_bytes.map(|bytes| candidate.with_export_bytes(bytes))
    }

    #[cfg(test)]
    pub(in crate::kv_integration) fn measure(&mut self, runtime: &mut RuntimeState) {
        while self.measure_next(runtime) {}
    }

    /// Whether nothing is left to measure or capture.
    pub(crate) fn finished(&self) -> bool {
        self.unmeasured.is_empty() && self.pending.is_empty() && self.current.is_none()
    }

    /// Install the next entry's capture in the runtime as a shutdown
    /// capture, unless one is in progress there. The job copies through the
    /// path a request's capture uses, under the step policy, and reports
    /// each step back; the flush itself holds no state the lock guards.
    pub(crate) fn offer(&mut self, runtime: &mut RuntimeState) {
        if let Some(candidate) = self.current.take() {
            if runtime.has_prefix_capture() {
                self.current = Some(candidate);
                return;
            }
            // The runtime dropped the job without a report: it could not get
            // a lane for the step, and the entry is not retried.
            tracing::debug!(
                namespace = %candidate.namespace,
                "shutdown flush lost the capture of a resident prefix"
            );
            self.summary.failed += 1;
            self.progress = None;
        }
        let Some(candidate) = self.pending.pop_front() else {
            return;
        };
        let kv = Arc::clone(&self.kv);
        let progress = Arc::new(Mutex::new(ShutdownCapture::default()));
        let namespace = candidate.namespace.clone();
        let tokens = candidate.tokens.clone();
        let sizing = ShutdownCaptureSizing {
            deadline: self.deadline,
            measured_bytes: std::num::NonZeroU64::new(candidate.export_bytes),
        };
        let reported = Arc::clone(&progress);
        let mut capture: Option<PrefixCapture> = None;
        runtime.offer_shutdown_prefix_capture(move |runtime, session| {
            let step = kv.advance_prefix_capture(
                runtime,
                session,
                &namespace,
                &tokens,
                &mut capture,
                Some(sizing),
            );
            let mut reported = reported
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            match step {
                Ok(std::ops::ControlFlow::Continue(progress)) => {
                    reported.copied = progress.copied;
                    CaptureStep::Continue {
                        copied: progress.copied,
                        next: progress.next,
                    }
                }
                Ok(std::ops::ControlFlow::Break(done)) => {
                    reported.copied = done.copied;
                    reported.outcome = Some(if done.committed {
                        ShutdownCaptureOutcome::Queued
                    } else {
                        ShutdownCaptureOutcome::Stopped
                    });
                    CaptureStep::Break {
                        copied: done.copied,
                    }
                }
                Err(error) => {
                    tracing::debug!(%error, "shutdown prefix capture abandoned");
                    reported.outcome = Some(ShutdownCaptureOutcome::Failed);
                    CaptureStep::Break { copied: 0 }
                }
            }
        });
        self.current = Some(candidate);
        self.progress = Some(progress);
    }

    /// Account for the step that ran: whether it copied anything or ended
    /// the entry's capture. A step that only laid the capture out or found
    /// the writer's queue full returns false, and the caller waits before
    /// the next one rather than spinning on the lock.
    pub(crate) fn resolve(&mut self) -> bool {
        let Some(progress) = self.progress.clone() else {
            return false;
        };
        let mut progress = progress
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let copied = std::mem::take(&mut progress.copied);
        let Some(outcome) = progress.outcome.take() else {
            return copied > 0;
        };
        let Some(candidate) = self.current.take() else {
            unreachable!("a reported capture belongs to an entry");
        };
        self.progress = None;
        match outcome {
            ShutdownCaptureOutcome::Queued => {
                self.summary.captured += 1;
                self.summary.bytes += candidate.export_bytes;
            }
            ShutdownCaptureOutcome::Stopped => self.stopped = Some(candidate),
            ShutdownCaptureOutcome::Failed => self.summary.failed += 1,
        }
        true
    }

    /// Account for a capture that ended without reaching the writer. Asks
    /// the durable tier; run it without the runtime lock.
    pub(crate) fn resolve_stopped(&mut self) {
        let Some(candidate) = self.stopped.take() else {
            return;
        };
        if self
            .kv
            .durable_covering_len(
                &candidate.namespace,
                &candidate.tokens,
                self.expects_native_kv,
            )
            .is_some_and(|len| len >= candidate.token_count)
        {
            self.summary.skipped_durable += 1;
        } else if Instant::now() >= self.deadline {
            self.summary.outcome = ShutdownFlushOutcome::TimedOut;
        } else {
            self.summary.failed += 1;
        }
    }

    /// The flush's deadline arrived: nothing still pending is offered.
    pub(crate) fn time_out(&mut self) {
        if !self.finished() && self.summary.outcome != ShutdownFlushOutcome::Disabled {
            self.summary.outcome = ShutdownFlushOutcome::TimedOut;
        }
    }

    /// Report the flush through the lifecycle observer and the log.
    pub(crate) fn finish(mut self) -> ShutdownFlushSummary {
        self.summary.elapsed_ms =
            u64::try_from(self.started.elapsed().as_millis()).unwrap_or(u64::MAX);
        self.kv
            .notify_kv_lifecycle(KvLifecycleEvent::ShutdownFlush {
                captured: self.summary.captured,
                skipped_durable: self.summary.skipped_durable,
                skipped_min_tokens: self.summary.skipped_min_tokens,
                skipped_budget: self.summary.skipped_budget,
                failed: self.summary.failed,
                bytes: self.summary.bytes,
                elapsed_ms: self.summary.elapsed_ms,
            });
        tracing::info!(
            captured = self.summary.captured,
            skipped_durable = self.summary.skipped_durable,
            skipped_min_tokens = self.summary.skipped_min_tokens,
            skipped_budget = self.summary.skipped_budget,
            failed = self.summary.failed,
            bytes = self.summary.bytes,
            elapsed_ms = self.summary.elapsed_ms,
            outcome = ?self.summary.outcome,
            "resident prefix shutdown flush"
        );
        self.summary
    }

    /// Whether [`Self::plan`] found nothing to flush, for a test that stops
    /// before the plan is ranked and measured.
    #[cfg(test)]
    pub(in crate::kv_integration) fn is_disabled(&self) -> bool {
        self.summary.outcome == ShutdownFlushOutcome::Disabled
    }
}

impl KvStageIntegration {
    /// Export bytes one planned capture will allocate, measured from the
    /// same state selection the capture path uses: the native record's
    /// attention page plus recurrent checkpoint, or the full-state export.
    /// When the entry extends a durable ancestor, the measure is the range
    /// the capture copies — the rows past the ancestor — not the whole page.
    /// The range survives only while the resident page still holds the
    /// layout the ancestor was recorded with and still describes the range;
    /// a changed layout sends the capture whole, and the budget charges the
    /// whole page.
    fn shutdown_export_bytes(
        &self,
        runtime: &mut RuntimeState,
        session: &str,
        sequence: i32,
        candidate: &FlushCandidate,
    ) -> Result<Option<u64>> {
        if self.durable_payload == Some(StagePrefixCachePayload::FullState) {
            return runtime.resident_full_state_export_bytes(sequence, &candidate.tokens);
        }
        let Some(capabilities) = self.loaded_memory_cache else {
            return Ok(None);
        };
        let attention_bytes = if capabilities.resident_attention {
            let full =
                runtime.resident_kv_page_desc(session, sequence, 0..candidate.token_count)?;
            let mut range_bytes = None;
            if let (Some(from_token), Some(layout)) =
                (candidate.delta_from, candidate.delta_layout.as_ref())
                && same_kv_layout(layout, &full)
                && let Ok(range) = runtime.resident_kv_page_desc(
                    session,
                    sequence,
                    from_token..candidate.token_count,
                )
                && kv_range_descriptor(&full, from_token).as_ref() == Some(&range)
            {
                range_bytes = Some(range.payload_bytes);
            }
            range_bytes.unwrap_or(full.payload_bytes)
        } else {
            0
        };
        let recurrent_bytes = if capabilities.resident_checkpoint {
            u64::try_from(runtime.resident_recurrent_state_bytes(session, sequence)?)?
        } else {
            0
        };
        let bytes = attention_bytes.checked_add(recurrent_bytes);
        Ok(bytes.filter(|bytes| *bytes > 0 && *bytes <= super::work::MAX_CAPTURE_BYTES))
    }

    /// The durable ancestor a flush capture of `candidate` would extend, and
    /// the layout it was recorded with, resolved the way a capture's ancestor
    /// probe resolves it — but off the runtime lock, where rank already asks
    /// the durable tier. `None` sends the capture whole: the record format
    /// does not chain, no eligible ancestor exists, or the ancestor cannot
    /// continue on whole windows. The ancestor's layout travels back so the
    /// measurement can check the live page against it without a disk read.
    fn flush_delta_from(&self, candidate: &FlushCandidate) -> Option<(u64, RuntimeKvPageDesc)> {
        if self.record_format != L3RecordFormat::AppendOnlyDelta
            || self.durable_payload == Some(StagePrefixCachePayload::FullState)
            || !self
                .loaded_memory_cache
                .is_some_and(|capabilities| capabilities.resident_attention)
        {
            return None;
        }
        let l3 = self.l3.as_ref()?;
        let ancestor = l3
            .locate_longest(&candidate.namespace, &candidate.tokens, 4)
            .ok()
            .flatten()?;
        if !ancestor.native_kv_passthrough
            || ancestor.cachegen_kv
            || ancestor.token_count < self.checkpoint_policy.min_tokens
            || ancestor.token_count >= candidate.token_count
        {
            return None;
        }
        let ancestor_desc = ancestor
            .kv_desc_json
            .as_deref()
            .and_then(|json| serde_json::from_str::<RuntimeKvPageDesc>(json).ok())?;
        // Only a single-component page extends: a composite page reuses rows
        // as they fall out of the window, so a range of it is not a suffix
        // of an earlier record.
        if ancestor_desc.has_sliding_window_component() {
            return None;
        }
        let geometry = kv_page_geometry(&ancestor_desc, ancestor_desc.payload_bytes)?;
        let from_token = l3
            .delta_capture_start(&ancestor, geometry.window_rows, geometry.blocks.len())
            .ok()
            .flatten()
            .filter(|from_token| *from_token > 0)?;
        Some((from_token, ancestor_desc))
    }

    /// The recorded length of the longest durable record covering this
    /// prefix, verified against the L3 index.
    fn durable_prefix_len(
        &self,
        candidate: &FlushCandidate,
        expects_native_kv: bool,
    ) -> Option<u64> {
        self.durable_covering_len(&candidate.namespace, &candidate.tokens, expects_native_kv)
            .filter(|len| *len >= candidate.token_count)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use skippy_protocol::{StageKvCacheConfig, StageKvCacheMode, StageKvRetention};

    fn candidate(
        namespace: &str,
        tokens: &[i32],
        bytes: u64,
        cost: u64,
        last_used: u64,
    ) -> FlushCandidate {
        FlushCandidate {
            namespace: namespace.to_owned(),
            tokens: tokens.to_vec(),
            token_count: tokens.len() as u64,
            export_bytes: bytes,
            recompute_cost: cost,
            last_used,
            retention_priority: 0,
            delta_from: None,
            delta_layout: None,
        }
    }

    fn offered(plan: &ShutdownFlushPlan) -> Vec<Vec<i32>> {
        plan.captures
            .iter()
            .map(|entry| entry.tokens.clone())
            .collect()
    }

    #[test]
    fn shutdown_flush_offers_the_highest_value_density_prefix_first() {
        let plan = plan_shutdown_flush(
            vec![
                candidate("m", &[1, 1], 10, 5, 9),
                candidate("m", &[2, 2, 2], 10, 5, 3),
                candidate("m", &[3, 3], 10, 5, 3),
                candidate("m", &[4], 10, 5, 1),
                candidate("m", &[5], 10, 2, 9),
                FlushCandidate {
                    retention_priority: 1,
                    ..candidate("m", &[6, 6, 6, 6], 10, 1, 1)
                },
            ],
            |_| None,
            1,
        );
        // The eviction order is the one to lose first: the lowest retention
        // priority, then the lowest recompute cost per token, then the least
        // recently used. Inverted, the entry with the higher priority goes
        // first despite its low density; among the rest the density decides,
        // then recency.
        assert_eq!(
            offered(&plan),
            [
                vec![6, 6, 6, 6],
                vec![4],
                vec![1, 1],
                vec![3, 3],
                vec![5],
                vec![2, 2, 2]
            ]
        );
        assert_eq!((plan.skipped_min_tokens, plan.skipped_durable), (0, 0));
    }

    #[test]
    fn shutdown_flush_keeps_one_entry_per_prefix() {
        let plan = plan_shutdown_flush(
            vec![
                candidate("m", &[1], 10, 5, 1),
                candidate("m", &[1], 10, 5, 1),
            ],
            |_| None,
            1,
        );
        assert_eq!(offered(&plan), [vec![1]]);
    }

    #[test]
    fn shutdown_flush_skips_short_and_durable_entries_before_measuring() {
        let plan = plan_shutdown_flush(
            vec![
                candidate("m", &[1, 1], 100, 9, 1),
                candidate("m", &[2, 2, 2], 30, 8, 1),
                candidate("m", &[3], 10, 7, 1),
            ],
            |entry| (entry.tokens == [2, 2, 2]).then_some(3),
            2,
        );
        // [3] is too short and [2 2 2] is already durable; neither reaches
        // the measurement.
        assert_eq!(offered(&plan), [vec![1, 1]]);
        assert_eq!(plan.skipped_min_tokens, 1);
        assert_eq!(plan.skipped_durable, 1);
    }

    #[test]
    fn a_durable_ancestor_shorter_than_the_entry_does_not_cover_it() {
        let plan = plan_shutdown_flush(
            vec![candidate("m", &[1, 2, 3], 10, 1, 1)],
            |entry| Some(entry.token_count - 1),
            1,
        );
        assert_eq!(offered(&plan), [vec![1, 2, 3]]);
        assert_eq!(plan.skipped_durable, 0);
    }

    #[test]
    fn the_budget_charges_the_measured_entries_in_capture_order() {
        // [1 1] exceeds the budget on its own; the smaller entries behind
        // the oversize one fit.
        let (pending, skipped) = charge_budget(
            vec![
                candidate("m", &[1, 1], 100, 9, 1),
                candidate("m", &[4, 4], 30, 6, 1),
                candidate("m", &[5, 5, 5], 30, 5, 1),
                candidate("m", &[6], 30, 4, 1),
            ],
            VecDeque::new(),
            60,
        );
        assert_eq!(
            pending
                .iter()
                .map(|entry| entry.tokens.clone())
                .collect::<Vec<_>>(),
            [vec![4, 4], vec![5, 5, 5]]
        );
        assert_eq!(skipped, 2);
    }

    #[test]
    fn the_entries_the_deadline_arrived_first_stay_pending_behind_the_admitted_ones() {
        // [7 7 7] was still unmeasured when the deadline arrived: it follows
        // the admitted entry without a byte count, in neither the budget nor
        // the failed count, and the flush is not finished while it waits, so
        // the stop reports a timed-out flush rather than a complete one.
        let (pending, skipped) = charge_budget(
            vec![candidate("m", &[4, 4], 30, 6, 1)],
            [candidate("m", &[7, 7, 7], 0, 1, 1)].into(),
            60,
        );
        assert_eq!(
            pending
                .iter()
                .map(|entry| (entry.tokens.clone(), entry.export_bytes))
                .collect::<Vec<_>>(),
            [(vec![4, 4], 30), (vec![7, 7, 7], 0)]
        );
        assert_eq!(skipped, 0);
        // A deadline that arrived before the first measurement leaves the
        // whole plan pending.
        let (pending, skipped) = charge_budget(
            Vec::new(),
            [candidate("m", &[7], 0, 1, 1), candidate("m", &[8], 0, 1, 1)].into(),
            60,
        );
        assert_eq!(
            pending
                .iter()
                .map(|entry| entry.tokens.clone())
                .collect::<Vec<_>>(),
            [vec![7], vec![8]]
        );
        assert_eq!(skipped, 0);
    }

    fn cache_with(policy: skippy_protocol::CachePersistencePolicy) -> StageKvCacheConfig {
        StageKvCacheConfig {
            mode: StageKvCacheMode::LookupRecord,
            max_entries: 0,
            max_bytes: 0,
            l2_max_bytes: 0,
            l1_checkpoint_max_bytes: None,
            exact_max_bytes: None,
            codec: Default::default(),
            min_tokens: 1,
            shared_prefix_stride_tokens: 1,
            shared_prefix_record_limit: 1,
            prefill_admission: Default::default(),
            retention: StageKvRetention::default(),
            pending_record_wait: Default::default(),
            persistence: Some(policy),
        }
    }

    #[test]
    fn flush_limits_follow_the_persistence_policy() {
        use skippy_protocol::{CachePersistencePolicy, ShutdownFlushPolicy};
        // Without a policy the flush is off: the protocol default is the
        // operator's, and the serving defaults turn it on with the disk tier.
        let mut cache = cache_with(CachePersistencePolicy::default());
        cache.persistence = None;
        assert_eq!(FlushLimits::resolve(&cache), None);
        assert_eq!(
            FlushLimits::resolve(&cache_with(CachePersistencePolicy::default())),
            None,
            "the policy's own default leaves the flush off"
        );
        let bounded = cache_with(CachePersistencePolicy {
            shutdown_flush: ShutdownFlushPolicy::Bounded {
                budget_bytes: NonZeroU64::new(1 << 30).unwrap(),
                timeout_ms: NonZeroU64::new(5_000).unwrap(),
            },
            ..CachePersistencePolicy::default()
        });
        assert_eq!(
            FlushLimits::resolve(&bounded),
            Some(FlushLimits {
                budget_bytes: 1 << 30,
                timeout: Duration::from_millis(5_000),
            })
        );
        let small = cache_with(CachePersistencePolicy {
            shutdown_flush: ShutdownFlushPolicy::Bounded {
                budget_bytes: NonZeroU64::new(64).unwrap(),
                timeout_ms: NonZeroU64::new(250).unwrap(),
            },
            ..CachePersistencePolicy::default()
        });
        assert_eq!(
            FlushLimits::resolve(&small),
            Some(FlushLimits {
                budget_bytes: 64,
                timeout: Duration::from_millis(250),
            })
        );
    }

    #[test]
    fn measure_deadline_expiry_emits_timed_out_even_when_admitted_is_empty() {
        use skippy_protocol::{CachePersistencePolicy, ShutdownFlushPolicy, StageConfig};
        let root = tempfile::tempdir().unwrap();
        let manager = skippy_cache::L3CacheManager::acquire(
            root.path(),
            skippy_cache::StoreLimits::new(1 << 30, 0),
        )
        .unwrap();
        let config = StageConfig {
            source_model_sha256: Some("0".repeat(64)),
            kv_cache: Some(cache_with(CachePersistencePolicy {
                shutdown_flush: ShutdownFlushPolicy::Bounded {
                    budget_bytes: NonZeroU64::new(1 << 20).unwrap(),
                    timeout_ms: NonZeroU64::new(50).unwrap(),
                },
                ..Default::default()
            })),
            ..StageConfig::default()
        };
        let kv = Arc::new(
            KvStageIntegration::from_loaded_model_with_l3_manager(
                &config,
                Some(skippy_runtime::ModelStateKind::Hybrid),
                Some(skippy_runtime::MemoryCacheCapabilities {
                    resident: true,
                    resident_attention: true,
                    resident_checkpoint: true,
                    kv_recurrent: true,
                    full_state: true,
                }),
                Some(manager),
                None,
            )
            .unwrap()
            .expect("resident hybrid stage with L3 builds integration"),
        );
        let mut runtime = RuntimeState::new_modelless_for_test(1);
        let started = Instant::now();
        let expired = started
            .checked_sub(Duration::from_millis(1))
            .unwrap_or(started);
        let mut flush = ShutdownFlush::plan(kv, &mut runtime, started, expired);
        flush
            .unmeasured
            .push_back(candidate("m", &[1, 2, 3], 0, 5, 1));

        flush.measure(&mut runtime);

        assert!(!flush.finished(), "unmeasured entry remains pending");
        assert!(flush.pending.is_empty(), "nothing was admitted");
        assert_eq!(flush.summary.outcome, ShutdownFlushOutcome::TimedOut);
        let summary = flush.finish();
        assert_eq!(summary.outcome, ShutdownFlushOutcome::TimedOut);
        assert_eq!(summary.captured, 0);
    }
}
