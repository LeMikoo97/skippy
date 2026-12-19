//! Multi-lane cohort rendezvous batcher for off-primary speculative draft execution.

use std::any::Any;
use std::collections::HashMap;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Condvar, Mutex, PoisonError};
use std::time::{Duration, Instant};

use skippy_inference_api::{CancellationToken, InferenceError, InferenceResult};
use skippy_runtime::{OffPrimaryDraftJob, UncommittedOffPrimaryDraft};

use super::direct_sessions::DirectSessions;

const DEFAULT_COHORT_WINDOW: Duration = Duration::from_micros(1_500);
const MAX_COHORT_LANES: usize = 4;
const CANCEL_POLL_SLICE: Duration = Duration::from_micros(250);

struct PeerCompletion {
    result: Mutex<Option<InferenceResult<UncommittedOffPrimaryDraft>>>,
    cv: Condvar,
}

impl PeerCompletion {
    fn new() -> Self {
        Self {
            result: Mutex::new(None),
            cv: Condvar::new(),
        }
    }

    fn complete(&self, outcome: InferenceResult<UncommittedOffPrimaryDraft>) {
        let mut slot = self.result.lock().unwrap_or_else(PoisonError::into_inner);
        if slot.is_none() {
            *slot = Some(outcome);
        }
        self.cv.notify_all();
    }

    fn wait(&self) -> InferenceResult<UncommittedOffPrimaryDraft> {
        let mut slot = self.result.lock().unwrap_or_else(PoisonError::into_inner);
        while slot.is_none() {
            slot = self.cv.wait(slot).unwrap_or_else(PoisonError::into_inner);
        }
        slot.take().expect("peer completion populated")
    }
}

struct CohortEntry {
    job: OffPrimaryDraftJob,
    cancel: Option<Arc<AtomicBool>>,
    peer_slot: Option<Arc<PeerCompletion>>,
}

impl CohortEntry {
    fn is_cancelled(&self) -> bool {
        self.cancel
            .as_ref()
            .is_some_and(|flag| flag.load(Ordering::Acquire))
    }
}

struct OpenCohort {
    target_b: usize,
    entries: Vec<CohortEntry>,
}

impl OpenCohort {
    fn leader_cancelled(&self) -> bool {
        self.entries.first().is_some_and(CohortEntry::is_cancelled)
    }

    fn drain_cancelled_followers(&mut self) -> Vec<CohortEntry> {
        let mut pruned = Vec::new();
        let mut idx = 1usize;
        while idx < self.entries.len() {
            if self.entries[idx].is_cancelled() {
                pruned.push(self.entries.remove(idx));
            } else {
                idx += 1;
            }
        }
        pruned
    }

    fn has_cancel_token(&self) -> bool {
        self.entries.iter().any(|entry| entry.cancel.is_some())
    }
}

#[derive(Default)]
struct BatcherState {
    next_cohort_id: u64,
    accepting: HashMap<u64, u64>,
    cohorts: HashMap<u64, OpenCohort>,
}

struct CohortCompletionGuard {
    peer_slots: Vec<Option<Arc<PeerCompletion>>>,
}

impl CohortCompletionGuard {
    fn deliver(
        mut self,
        outcomes: Vec<UncommittedOffPrimaryDraft>,
    ) -> InferenceResult<UncommittedOffPrimaryDraft> {
        let mut leader_result: Option<InferenceResult<UncommittedOffPrimaryDraft>> = None;
        let mut outcomes_iter = outcomes.into_iter();
        for (idx, slot) in self.peer_slots.drain(..).enumerate() {
            let outcome = outcomes_iter.next().ok_or_else(|| {
                InferenceError::backend(
                    "off-primary draft batch returned fewer outcomes than submitted lanes",
                )
            });
            if idx == 0 {
                leader_result = Some(outcome);
            } else if let Some(peer) = slot {
                peer.complete(outcome);
            }
        }
        leader_result.unwrap_or_else(|| {
            Err(InferenceError::backend(
                "off-primary draft batch produced no leader outcome",
            ))
        })
    }

    fn fail_peers(&mut self, message: &str) {
        for peer in self.peer_slots.drain(..).flatten() {
            peer.complete(Err(InferenceError::backend(format!(
                "off-primary draft batch panicked: {message}"
            ))));
        }
    }
}

impl Drop for CohortCompletionGuard {
    fn drop(&mut self) {
        for peer in self.peer_slots.drain(..).flatten() {
            peer.complete(Err(InferenceError::backend(
                "off-primary draft batch leader aborted before completing peer lane",
            )));
        }
    }
}

fn select_target_batch_size(supported_lanes: &[usize], active_off_primary: usize) -> Option<usize> {
    let cap = active_off_primary.min(MAX_COHORT_LANES);
    if cap < 2 {
        return None;
    }
    supported_lanes
        .iter()
        .copied()
        .filter(|&b| (2..=cap).contains(&b))
        .max()
}

fn panic_message(payload: &(dyn Any + Send)) -> String {
    if let Some(msg) = payload.downcast_ref::<&str>() {
        (*msg).to_string()
    } else if let Some(msg) = payload.downcast_ref::<String>() {
        msg.clone()
    } else {
        "unknown panic payload".to_string()
    }
}

/// Coalesces concurrent off-primary draft jobs sharing a backend group into
/// batched multi-lane calls while keeping singleton/unsupported callers
/// lock-free on the fast path.
pub(super) struct OffPrimaryWaveBatcher {
    cohort_window: Duration,
    state: Mutex<BatcherState>,
    cv: Condvar,
}

impl Default for OffPrimaryWaveBatcher {
    fn default() -> Self {
        Self::with_window(DEFAULT_COHORT_WINDOW)
    }
}

impl OffPrimaryWaveBatcher {
    pub(super) fn with_window(cohort_window: Duration) -> Self {
        Self {
            cohort_window,
            state: Mutex::new(BatcherState::default()),
            cv: Condvar::new(),
        }
    }

    pub(super) fn notify_peer_exited(&self) {
        let _state = self.state.lock().unwrap_or_else(PoisonError::into_inner);
        self.cv.notify_all();
    }

    pub(super) fn execute(
        &self,
        job: OffPrimaryDraftJob,
        cancel: Option<&CancellationToken>,
        direct_sessions: &DirectSessions,
    ) -> InferenceResult<UncommittedOffPrimaryDraft> {
        self.execute_with_cohort_source(
            job,
            cancel,
            direct_sessions
                .off_primary_cohort_geometry()
                .live_cohort_lanes(),
            Some(direct_sessions),
        )
    }

    #[cfg(test)]
    fn execute_with_active_count(
        &self,
        job: OffPrimaryDraftJob,
        cancel: Option<&CancellationToken>,
        cohort_lanes: usize,
    ) -> InferenceResult<UncommittedOffPrimaryDraft> {
        self.execute_with_cohort_source(job, cancel, cohort_lanes, None)
    }

    fn execute_with_cohort_source(
        &self,
        job: OffPrimaryDraftJob,
        cancel: Option<&CancellationToken>,
        cohort_lanes: usize,
        direct_sessions: Option<&DirectSessions>,
    ) -> InferenceResult<UncommittedOffPrimaryDraft> {
        if cancel.is_some_and(CancellationToken::is_cancelled) {
            let _executing = direct_sessions.map(|sessions| {
                super::direct_sessions::OffPrimaryExecutingGuard::enter(sessions, 1)
            });
            return Ok(job.execute(cancel.map(CancellationToken::as_atomic)));
        }
        let supported = job.supported_batch_lanes();
        if supported.is_empty() {
            let _executing = direct_sessions.map(|sessions| {
                super::direct_sessions::OffPrimaryExecutingGuard::enter(sessions, 1)
            });
            return Ok(job.execute(cancel.map(CancellationToken::as_atomic)));
        }
        let Some(target_b) = select_target_batch_size(supported, cohort_lanes) else {
            let _executing = direct_sessions.map(|sessions| {
                super::direct_sessions::OffPrimaryExecutingGuard::enter(sessions, 1)
            });
            return Ok(job.execute(cancel.map(CancellationToken::as_atomic)));
        };
        let Some(group_id) = job.batch_group_id() else {
            let _executing = direct_sessions.map(|sessions| {
                super::direct_sessions::OffPrimaryExecutingGuard::enter(sessions, 1)
            });
            return Ok(job.execute(cancel.map(CancellationToken::as_atomic)));
        };

        self.execute_in_cohort(
            job,
            cancel.map(CancellationToken::clone_atomic),
            group_id,
            target_b,
            direct_sessions,
        )
    }

    fn execute_in_cohort(
        &self,
        job: OffPrimaryDraftJob,
        cancel: Option<Arc<AtomicBool>>,
        group_id: u64,
        target_b: usize,
        direct_sessions: Option<&DirectSessions>,
    ) -> InferenceResult<UncommittedOffPrimaryDraft> {
        let mut state = self.state.lock().unwrap_or_else(PoisonError::into_inner);
        if let Some(&cohort_id) = state.accepting.get(&group_id) {
            let peer_slot = Arc::new(PeerCompletion::new());
            let cohort = state
                .cohorts
                .get_mut(&cohort_id)
                .expect("accepting cohort id present");
            let had_cancel_before = cohort.has_cancel_token();
            let follower_has_cancel = cancel.is_some();
            let next_len = cohort.entries.len() + 1;
            let min_aligned = job
                .supported_batch_lanes()
                .iter()
                .copied()
                .filter(|&b| b >= next_len)
                .min()
                .unwrap_or(cohort.target_b);
            cohort.target_b = cohort.target_b.min(target_b.max(min_aligned)).max(2);
            cohort.entries.push(CohortEntry {
                job,
                cancel,
                peer_slot: Some(Arc::clone(&peer_slot)),
            });
            let reached_target = cohort.entries.len() >= cohort.target_b;
            if reached_target {
                state.accepting.remove(&group_id);
                self.cv.notify_all();
            } else if follower_has_cancel && !had_cancel_before {
                self.cv.notify_all();
            }
            drop(state);
            return peer_slot.wait();
        }

        let cohort_id = state.next_cohort_id;
        state.next_cohort_id = state.next_cohort_id.wrapping_add(1);
        let deadline = Instant::now() + self.cohort_window;
        state.cohorts.insert(
            cohort_id,
            OpenCohort {
                target_b,
                entries: vec![CohortEntry {
                    job,
                    cancel,
                    peer_slot: None,
                }],
            },
        );
        state.accepting.insert(group_id, cohort_id);

        loop {
            let (pruned, ready, has_cancel) = {
                let closed = state.accepting.get(&group_id) != Some(&cohort_id);
                let cohort = state
                    .cohorts
                    .get_mut(&cohort_id)
                    .expect("leader owns open cohort");
                let pruned = cohort.drain_cancelled_followers();
                if let Some(sessions) = direct_sessions {
                    let live_cohort = sessions.off_primary_cohort_geometry().live_cohort_lanes();
                    if live_cohort < cohort.target_b {
                        let shrunk = cohort
                            .entries
                            .first()
                            .and_then(|leader| {
                                select_target_batch_size(
                                    leader.job.supported_batch_lanes(),
                                    live_cohort,
                                )
                            })
                            .unwrap_or(cohort.entries.len());
                        cohort.target_b = cohort.target_b.min(shrunk);
                    }
                }
                let ready =
                    closed || cohort.entries.len() >= cohort.target_b || cohort.leader_cancelled();
                let has_cancel = cohort.has_cancel_token();
                (pruned, ready, has_cancel)
            };
            if !pruned.is_empty() {
                drop(state);
                for entry in pruned {
                    let Some(peer) = entry.peer_slot else {
                        continue;
                    };
                    let outcome = match catch_unwind(AssertUnwindSafe(|| {
                        entry.job.execute(entry.cancel.as_deref())
                    })) {
                        Ok(draft) => Ok(draft),
                        Err(payload) => Err(InferenceError::backend(format!(
                            "off-primary draft cancel cleanup panicked: {}",
                            panic_message(payload.as_ref())
                        ))),
                    };
                    peer.complete(outcome);
                }
                state = self.state.lock().unwrap_or_else(PoisonError::into_inner);
                continue;
            }
            if ready {
                break;
            }
            let now = Instant::now();
            if now >= deadline {
                break;
            }
            let remaining = deadline.saturating_duration_since(now);
            let wait_for = if has_cancel {
                remaining.min(CANCEL_POLL_SLICE)
            } else {
                remaining
            };
            let (guard, _) = self
                .cv
                .wait_timeout(state, wait_for)
                .unwrap_or_else(PoisonError::into_inner);
            state = guard;
        }

        if state.accepting.get(&group_id) == Some(&cohort_id) {
            state.accepting.remove(&group_id);
        }
        let cohort = state
            .cohorts
            .remove(&cohort_id)
            .expect("leader removes owned cohort");
        drop(state);

        let mut jobs = Vec::with_capacity(cohort.entries.len());
        let mut peer_slots = Vec::with_capacity(cohort.entries.len());
        for entry in cohort.entries {
            jobs.push((entry.job, entry.cancel));
            peer_slots.push(entry.peer_slot);
        }

        let _executing = direct_sessions.map(|sessions| {
            super::direct_sessions::OffPrimaryExecutingGuard::enter(sessions, jobs.len())
        });
        let mut guard = CohortCompletionGuard { peer_slots };
        match catch_unwind(AssertUnwindSafe(|| OffPrimaryDraftJob::execute_batch(jobs))) {
            Ok(outcomes) => guard.deliver(outcomes),
            Err(payload) => {
                let message = panic_message(payload.as_ref());
                guard.fail_peers(&message);
                Err(InferenceError::backend(format!(
                    "off-primary draft batch panicked: {message}"
                )))
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use anyhow::anyhow;
    use skippy_runtime::dflash::off_primary::{OffPrimaryDraftOutput, PreparedOffPrimaryDraft};
    use std::sync::Barrier;
    use std::sync::atomic::AtomicUsize;
    use std::thread;

    struct MockStats {
        execute_calls: AtomicUsize,
        batch_calls: AtomicUsize,
        batch_sizes: Mutex<Vec<usize>>,
    }

    impl MockStats {
        fn new() -> Self {
            Self {
                execute_calls: AtomicUsize::new(0),
                batch_calls: AtomicUsize::new(0),
                batch_sizes: Mutex::new(Vec::new()),
            }
        }
    }

    struct MockDraft {
        seq_id: i32,
        anchor_position: u64,
        max_drafts: usize,
        supported_lanes: Vec<usize>,
        group_id: Option<u64>,
        stats: Arc<MockStats>,
        panic_in_batch: bool,
    }

    impl MockDraft {
        fn into_job(self) -> OffPrimaryDraftJob {
            OffPrimaryDraftJob::new(Box::new(self))
        }

        fn make_outcome(&self, cancel: Option<&AtomicBool>) -> UncommittedOffPrimaryDraft {
            if cancel.is_some_and(|flag| flag.load(Ordering::Acquire)) {
                return UncommittedOffPrimaryDraft::new_for_test(
                    self.seq_id,
                    self.anchor_position,
                    Err(anyhow!("mock off-primary draft cancelled")),
                    0,
                );
            }
            let tokens = (0..self.max_drafts)
                .map(|idx| self.seq_id * 100 + idx as i32)
                .collect();
            UncommittedOffPrimaryDraft::new_for_test(
                self.seq_id,
                self.anchor_position,
                Ok(Some(OffPrimaryDraftOutput::Tokens(tokens))),
                42,
            )
        }
    }

    impl PreparedOffPrimaryDraft for MockDraft {
        fn draft_row_count(&self) -> usize {
            self.max_drafts
        }

        fn set_max_drafts(&mut self, max_drafts: usize) {
            self.max_drafts = max_drafts;
        }

        fn supported_batch_lanes(&self) -> &[usize] {
            &self.supported_lanes
        }

        fn batch_group_id(&self) -> Option<u64> {
            self.group_id
        }

        fn concrete_type_id(&self) -> Option<std::any::TypeId> {
            Some(std::any::TypeId::of::<Self>())
        }

        fn into_any(self: Box<Self>) -> Option<Box<dyn Any + Send>> {
            Some(self)
        }

        fn execute(self: Box<Self>, cancel: Option<&AtomicBool>) -> UncommittedOffPrimaryDraft {
            self.stats.execute_calls.fetch_add(1, Ordering::SeqCst);
            self.make_outcome(cancel)
        }

        fn execute_batch(
            self: Box<Self>,
            cancel: Option<Arc<AtomicBool>>,
            rest: Vec<(OffPrimaryDraftJob, Option<Arc<AtomicBool>>)>,
        ) -> Vec<UncommittedOffPrimaryDraft> {
            let total = rest.len() + 1;
            self.stats.batch_calls.fetch_add(1, Ordering::SeqCst);
            self.stats.batch_sizes.lock().unwrap().push(total);
            if self.panic_in_batch {
                panic!("simulated ANE batch failure");
            }
            let mut out = Vec::with_capacity(total);
            out.push(self.make_outcome(cancel.as_deref()));
            for (job, item_cancel) in rest {
                let draft = job.execute(item_cancel.as_deref());
                // Compensate for delegating mock peer construction through execute.
                self.stats.execute_calls.fetch_sub(1, Ordering::SeqCst);
                out.push(draft);
            }
            out
        }
    }

    #[test]
    fn fast_path_bypasses_batcher_for_unsupported_or_solo_sessions() {
        let batcher = OffPrimaryWaveBatcher::with_window(Duration::from_millis(200));
        let cases = [
            ("empty_lanes", vec![], Some(7), 4),
            ("single_active_session", vec![2, 4], Some(7), 1),
            ("missing_group_id", vec![2, 4], None, 4),
        ];

        for (label, lanes, group_id, active_count) in cases {
            let stats = Arc::new(MockStats::new());
            let started = Instant::now();
            let draft = batcher
                .execute_with_active_count(
                    MockDraft {
                        seq_id: 1,
                        anchor_position: 10,
                        max_drafts: 3,
                        supported_lanes: lanes,
                        group_id,
                        stats: Arc::clone(&stats),
                        panic_in_batch: false,
                    }
                    .into_job(),
                    None,
                    active_count,
                )
                .unwrap_or_else(|err| panic!("{label}: unexpected error {err}"));
            assert!(
                started.elapsed() < Duration::from_millis(50),
                "{label}: fast path should not wait for cohort window"
            );
            assert_eq!(draft.draft_row_count(), 3, "{label}");
            assert_eq!(stats.execute_calls.load(Ordering::SeqCst), 1, "{label}");
            assert_eq!(stats.batch_calls.load(Ordering::SeqCst), 0, "{label}");
        }
    }

    #[test]
    fn two_concurrent_lanes_coalesce_into_one_execute_batch() {
        let batcher = Arc::new(OffPrimaryWaveBatcher::with_window(Duration::from_millis(
            200,
        )));
        let stats = Arc::new(MockStats::new());
        let barrier = Arc::new(Barrier::new(2));

        let mut handles = Vec::new();
        for (seq_id, anchor_position, max_drafts) in [(1, 100, 3), (2, 200, 5)] {
            let batcher = Arc::clone(&batcher);
            let stats = Arc::clone(&stats);
            let barrier = Arc::clone(&barrier);
            handles.push(thread::spawn(move || {
                barrier.wait();
                batcher
                    .execute_with_active_count(
                        MockDraft {
                            seq_id,
                            anchor_position,
                            max_drafts,
                            supported_lanes: vec![2, 4],
                            group_id: Some(99),
                            stats,
                            panic_in_batch: false,
                        }
                        .into_job(),
                        None,
                        2,
                    )
                    .expect("coalesced draft succeeds")
            }));
        }

        let results: Vec<_> = handles
            .into_iter()
            .map(|h| h.join().expect("thread joins"))
            .collect();
        assert_eq!(results[0].anchor_position(), 100);
        assert_eq!(results[0].draft_row_count(), 3);
        assert_eq!(results[1].anchor_position(), 200);
        assert_eq!(results[1].draft_row_count(), 5);
        assert_eq!(stats.batch_calls.load(Ordering::SeqCst), 1);
        assert_eq!(stats.execute_calls.load(Ordering::SeqCst), 0);
        assert_eq!(*stats.batch_sizes.lock().unwrap(), vec![2]);
    }

    #[test]
    fn single_lane_dispatches_at_deadline_and_cancellation_wakes_and_isolates() {
        // 1. Deadline expiry dispatches singleton cleanly without hanging.
        let short_batcher = OffPrimaryWaveBatcher::default();
        let stats = Arc::new(MockStats::new());
        let started = Instant::now();
        let draft = short_batcher
            .execute_with_active_count(
                MockDraft {
                    seq_id: 3,
                    anchor_position: 30,
                    max_drafts: 4,
                    supported_lanes: vec![2, 4],
                    group_id: Some(11),
                    stats: Arc::clone(&stats),
                    panic_in_batch: false,
                }
                .into_job(),
                None,
                2,
            )
            .expect("deadline dispatch succeeds");
        assert!(started.elapsed() < Duration::from_millis(100));
        assert_eq!(draft.draft_row_count(), 4);
        assert_eq!(stats.execute_calls.load(Ordering::SeqCst), 1);
        assert_eq!(stats.batch_calls.load(Ordering::SeqCst), 0);

        // 2. Peer cancellation wakes an unfilled 4-lane cohort early and isolates the error.
        let long_batcher = Arc::new(OffPrimaryWaveBatcher::with_window(Duration::from_millis(
            250,
        )));
        let cancel_stats = Arc::new(MockStats::new());
        let healthy_token = CancellationToken::new();
        let peer_token = CancellationToken::new();
        let barrier = Arc::new(Barrier::new(3));

        let b1 = Arc::clone(&long_batcher);
        let s1 = Arc::clone(&cancel_stats);
        let t1 = healthy_token.clone();
        let bar1 = Arc::clone(&barrier);
        let h1 = thread::spawn(move || {
            bar1.wait();
            b1.execute_with_active_count(
                MockDraft {
                    seq_id: 10,
                    anchor_position: 1000,
                    max_drafts: 4,
                    supported_lanes: vec![2, 4],
                    group_id: Some(77),
                    stats: s1,
                    panic_in_batch: false,
                }
                .into_job(),
                Some(&t1),
                4,
            )
            .expect("healthy lane returns Ok")
        });

        let b2 = Arc::clone(&long_batcher);
        let s2 = Arc::clone(&cancel_stats);
        let t2 = peer_token.clone();
        let bar2 = Arc::clone(&barrier);
        let h2 = thread::spawn(move || {
            bar2.wait();
            b2.execute_with_active_count(
                MockDraft {
                    seq_id: 11,
                    anchor_position: 1100,
                    max_drafts: 4,
                    supported_lanes: vec![2, 4],
                    group_id: Some(77),
                    stats: s2,
                    panic_in_batch: false,
                }
                .into_job(),
                Some(&t2),
                4,
            )
            .expect("cancelled peer returns Ok(ErrDraft)")
        });

        barrier.wait();
        let started = Instant::now();
        thread::sleep(Duration::from_millis(10));
        peer_token.cancel();

        let cancelled_draft = h2.join().expect("peer thread joins");
        assert!(
            started.elapsed() < Duration::from_millis(120),
            "cancelled peer should exit before 250ms deadline"
        );
        let healthy_draft = h1.join().expect("healthy thread joins");
        assert_eq!(healthy_draft.draft_row_count(), 4);
        assert!(!healthy_draft.is_err());
        assert_eq!(cancelled_draft.draft_row_count(), 0);
        assert!(cancelled_draft.is_err());
    }

    #[test]
    fn panic_in_execute_batch_wakes_all_peers_with_error() {
        let batcher = Arc::new(OffPrimaryWaveBatcher::with_window(Duration::from_millis(
            200,
        )));
        let stats = Arc::new(MockStats::new());
        let barrier = Arc::new(Barrier::new(2));

        let mut handles = Vec::new();
        for seq_id in [1, 2] {
            let batcher = Arc::clone(&batcher);
            let stats = Arc::clone(&stats);
            let barrier = Arc::clone(&barrier);
            handles.push(thread::spawn(move || {
                barrier.wait();
                batcher.execute_with_active_count(
                    MockDraft {
                        seq_id,
                        anchor_position: 50,
                        max_drafts: 4,
                        supported_lanes: vec![2, 4],
                        group_id: Some(55),
                        stats,
                        panic_in_batch: true,
                    }
                    .into_job(),
                    None,
                    2,
                )
            }));
        }

        for handle in handles {
            let err = match handle
                .join()
                .expect("panic must be caught without unwinding worker thread")
            {
                Ok(_) => panic!("both leader and peer must receive Err on batch panic"),
                Err(err) => err,
            };
            assert!(
                err.to_string().contains("simulated ANE batch failure"),
                "unexpected error message: {err}"
            );
        }

        // Batcher remains usable after a panicked cohort.
        let recovery = batcher
            .execute_with_active_count(
                MockDraft {
                    seq_id: 9,
                    anchor_position: 90,
                    max_drafts: 2,
                    supported_lanes: vec![2, 4],
                    group_id: Some(55),
                    stats: Arc::clone(&stats),
                    panic_in_batch: false,
                }
                .into_job(),
                None,
                1,
            )
            .expect("batcher recovers cleanly after panic");
        assert_eq!(recovery.draft_row_count(), 2);
    }

    #[test]
    fn single_key_coalescing_and_wave_aware_target_avoid_stalls() {
        let batcher = Arc::new(OffPrimaryWaveBatcher::with_window(Duration::from_millis(
            250,
        )));
        let stats = Arc::new(MockStats::new());

        // Dynamic concurrency change (leader sees 4, follower sees 2) still shares one group_id cohort.
        let b1 = Arc::clone(&batcher);
        let s1 = Arc::clone(&stats);
        let h1 = thread::spawn(move || {
            b1.execute_with_active_count(
                MockDraft {
                    seq_id: 1,
                    anchor_position: 10,
                    max_drafts: 3,
                    supported_lanes: vec![2, 4],
                    group_id: Some(88),
                    stats: s1,
                    panic_in_batch: false,
                }
                .into_job(),
                None,
                4,
            )
            .unwrap()
        });
        thread::sleep(Duration::from_millis(10));
        let started = Instant::now();
        let d2 = batcher
            .execute_with_active_count(
                MockDraft {
                    seq_id: 2,
                    anchor_position: 20,
                    max_drafts: 3,
                    supported_lanes: vec![2, 4],
                    group_id: Some(88),
                    stats: Arc::clone(&stats),
                    panic_in_batch: false,
                }
                .into_job(),
                None,
                2,
            )
            .unwrap();
        let d1 = h1.join().unwrap();
        assert!(started.elapsed() < Duration::from_millis(80));
        assert_eq!(d1.draft_row_count(), 3);
        assert_eq!(d2.draft_row_count(), 3);
        assert_eq!(stats.batch_sizes.lock().unwrap().as_slice(), &[2]);

        // Wave-aware cohort size for c=4 ping-pong (overlap_waves=2) targets 2 lanes, not 4.
        let sessions = Arc::new(DirectSessions::default());
        let _guards = [
            super::super::direct_sessions::DirectSession::enter(
                &sessions,
                super::super::direct_sessions::DirectRole::OffPrimarySpeculating,
            ),
            super::super::direct_sessions::DirectSession::enter(
                &sessions,
                super::super::direct_sessions::DirectRole::OffPrimarySpeculating,
            ),
            super::super::direct_sessions::DirectSession::enter(
                &sessions,
                super::super::direct_sessions::DirectRole::OffPrimarySpeculating,
            ),
            super::super::direct_sessions::DirectSession::enter(
                &sessions,
                super::super::direct_sessions::DirectRole::OffPrimarySpeculating,
            ),
        ];
        sessions.record_verify_wave_partition(skippy_scheduler::CohortWavePartition::MultiWave(
            std::num::NonZeroUsize::new(2).unwrap(),
        ));
        assert_eq!(
            sessions.off_primary_cohort_geometry().target_batch_lanes(),
            2
        );

        let wave_stats = Arc::new(MockStats::new());
        let bar = Arc::new(Barrier::new(2));
        let mut wave_handles = Vec::new();
        let wave_started = Instant::now();
        for seq_id in [10, 11] {
            let b = Arc::clone(&batcher);
            let s = Arc::clone(&wave_stats);
            let sess = Arc::clone(&sessions);
            let bar = Arc::clone(&bar);
            wave_handles.push(thread::spawn(move || {
                bar.wait();
                b.execute(
                    MockDraft {
                        seq_id,
                        anchor_position: 30,
                        max_drafts: 4,
                        supported_lanes: vec![2, 4],
                        group_id: Some(89),
                        stats: s,
                        panic_in_batch: false,
                    }
                    .into_job(),
                    None,
                    &sess,
                )
                .unwrap()
            }));
        }
        for handle in wave_handles {
            assert_eq!(handle.join().unwrap().draft_row_count(), 4);
        }
        assert!(
            wave_started.elapsed() < Duration::from_millis(80),
            "c=4 ping-pong wave must flush at B=2 without waiting for 250ms timeout"
        );
        assert_eq!(wave_stats.batch_sizes.lock().unwrap().as_slice(), &[2]);
    }

    #[test]
    fn follower_cancel_wakes_uncancellable_leader_and_preserves_healthy_peers() {
        let batcher = Arc::new(OffPrimaryWaveBatcher::with_window(Duration::from_millis(
            300,
        )));
        let stats = Arc::new(MockStats::new());

        // Leader has cancel: None and target_b = 4.
        let b_leader = Arc::clone(&batcher);
        let s_leader = Arc::clone(&stats);
        let h_leader = thread::spawn(move || {
            b_leader
                .execute_with_active_count(
                    MockDraft {
                        seq_id: 1,
                        anchor_position: 100,
                        max_drafts: 4,
                        supported_lanes: vec![2, 4],
                        group_id: Some(91),
                        stats: s_leader,
                        panic_in_batch: false,
                    }
                    .into_job(),
                    None,
                    4,
                )
                .unwrap()
        });
        thread::sleep(Duration::from_millis(15));

        // Cancellable follower joins while leader is parked on the full 300ms timeout.
        let follower_cancel = CancellationToken::new();
        let b_cancel = Arc::clone(&batcher);
        let s_cancel = Arc::clone(&stats);
        let tok = follower_cancel.clone();
        let h_cancelled = thread::spawn(move || {
            b_cancel
                .execute_with_active_count(
                    MockDraft {
                        seq_id: 2,
                        anchor_position: 200,
                        max_drafts: 4,
                        supported_lanes: vec![2, 4],
                        group_id: Some(91),
                        stats: s_cancel,
                        panic_in_batch: false,
                    }
                    .into_job(),
                    Some(&tok),
                    4,
                )
                .unwrap()
        });
        thread::sleep(Duration::from_millis(15));
        let cancel_at = Instant::now();
        follower_cancel.cancel();

        let cancelled = h_cancelled.join().unwrap();
        assert!(
            cancel_at.elapsed() < Duration::from_millis(100),
            "cancellable follower must wake cancel:None leader and exit promptly"
        );
        assert!(cancelled.is_err());

        // Healthy peer arrives afterward and batches with the still-open healthy leader.
        let d_healthy = batcher
            .execute_with_active_count(
                MockDraft {
                    seq_id: 3,
                    anchor_position: 300,
                    max_drafts: 4,
                    supported_lanes: vec![2, 4],
                    group_id: Some(91),
                    stats: Arc::clone(&stats),
                    panic_in_batch: false,
                }
                .into_job(),
                None,
                2,
            )
            .unwrap();
        let d_leader = h_leader.join().unwrap();
        assert!(!d_leader.is_err() && d_leader.draft_row_count() == 4);
        assert!(!d_healthy.is_err() && d_healthy.draft_row_count() == 4);
        assert_eq!(stats.batch_sizes.lock().unwrap().as_slice(), &[2]);
    }

    #[test]
    fn third_follower_with_lower_active_count_keeps_aligned_target_b() {
        let batcher = Arc::new(OffPrimaryWaveBatcher::with_window(Duration::from_millis(
            250,
        )));
        let stats = Arc::new(MockStats::new());

        let spawn_lane = |seq_id: i32, active_count: usize| {
            let b = Arc::clone(&batcher);
            let s = Arc::clone(&stats);
            thread::spawn(move || {
                b.execute_with_active_count(
                    MockDraft {
                        seq_id,
                        anchor_position: (seq_id as u64) * 10,
                        max_drafts: 4,
                        supported_lanes: vec![2, 4],
                        group_id: Some(92),
                        stats: s,
                        panic_in_batch: false,
                    }
                    .into_job(),
                    None,
                    active_count,
                )
                .unwrap()
            })
        };

        let h1 = spawn_lane(1, 4);
        thread::sleep(Duration::from_millis(10));
        let h2 = spawn_lane(2, 4);
        thread::sleep(Duration::from_millis(10));
        // Cohort size drops 4 -> 3 when 3rd lane joins: must not shrink target_b to 2 and fire a 3-lane batch.
        let h3 = spawn_lane(3, 3);
        thread::sleep(Duration::from_millis(10));
        let h4 = spawn_lane(4, 4);

        for h in [h1, h2, h3, h4] {
            let d = h.join().unwrap();
            assert!(!d.is_err() && d.draft_row_count() == 4);
        }
        assert_eq!(stats.batch_sizes.lock().unwrap().as_slice(), &[4]);
    }

    #[test]
    fn peer_exit_wakes_waiting_leader_when_cohort_shrinks_below_target() {
        let batcher = Arc::new(OffPrimaryWaveBatcher::with_window(Duration::from_millis(
            250,
        )));
        let sessions = Arc::new(DirectSessions::default());
        sessions.attach_off_primary_batcher(Arc::downgrade(&batcher));

        let _g1 = super::super::direct_sessions::DirectSession::enter(
            &sessions,
            super::super::direct_sessions::DirectRole::OffPrimarySpeculating,
        );
        let g2 = super::super::direct_sessions::DirectSession::enter(
            &sessions,
            super::super::direct_sessions::DirectRole::OffPrimarySpeculating,
        );
        sessions.record_verify_wave_partition(skippy_scheduler::CohortWavePartition::FullCohort);
        assert_eq!(
            sessions.off_primary_cohort_geometry().target_batch_lanes(),
            2
        );

        let stats = Arc::new(MockStats::new());
        let b = Arc::clone(&batcher);
        let s = Arc::clone(&stats);
        let sess = Arc::clone(&sessions);
        let started = Instant::now();
        let leader = thread::spawn(move || {
            b.execute(
                MockDraft {
                    seq_id: 1,
                    anchor_position: 10,
                    max_drafts: 4,
                    supported_lanes: vec![2, 4],
                    group_id: Some(93),
                    stats: s,
                    panic_in_batch: false,
                }
                .into_job(),
                None,
                &sess,
            )
            .unwrap()
        });

        thread::sleep(Duration::from_millis(15));
        drop(g2);

        let draft = leader.join().unwrap();
        let elapsed = started.elapsed();
        assert!(!draft.is_err() && draft.draft_row_count() == 4);
        assert!(
            elapsed < Duration::from_millis(150),
            "peer exit must wake batcher leader instead of waiting full cohort window ({elapsed:?})"
        );
        assert_eq!(stats.execute_calls.load(Ordering::Acquire), 1);
    }

    #[test]
    fn peer_entering_primary_verify_wakes_waiting_leader_without_dropping_drafting_peers() {
        let batcher = Arc::new(OffPrimaryWaveBatcher::with_window(Duration::from_millis(
            250,
        )));
        let sessions = Arc::new(DirectSessions::default());
        sessions.attach_off_primary_batcher(Arc::downgrade(&batcher));
        let (tx, _rx) = std::sync::mpsc::sync_channel(4);

        let _g1 = super::super::direct_sessions::DirectSession::enter(
            &sessions,
            super::super::direct_sessions::DirectRole::OffPrimarySpeculating,
        );
        let _g2 = super::super::direct_sessions::DirectSession::enter(
            &sessions,
            super::super::direct_sessions::DirectRole::OffPrimarySpeculating,
        );
        sessions.record_verify_wave_partition(skippy_scheduler::CohortWavePartition::FullCohort);
        let _l1 = super::super::direct_sessions::OffPrimaryWaveLease::mint(&sessions, tx.clone());
        let l2 = super::super::direct_sessions::OffPrimaryWaveLease::mint(&sessions, tx);
        assert_eq!(
            sessions.off_primary_cohort_geometry().live_cohort_lanes(),
            2
        );

        let stats = Arc::new(MockStats::new());
        let b = Arc::clone(&batcher);
        let s = Arc::clone(&stats);
        let sess = Arc::clone(&sessions);
        let started = Instant::now();
        let leader = thread::spawn(move || {
            b.execute(
                MockDraft {
                    seq_id: 1,
                    anchor_position: 10,
                    max_drafts: 4,
                    supported_lanes: vec![2, 4],
                    group_id: Some(94),
                    stats: s,
                    panic_in_batch: false,
                }
                .into_job(),
                None,
                &sess,
            )
            .unwrap()
        });

        thread::sleep(Duration::from_millis(15));
        let _verifying = l2.into_verify_submission();

        let draft = leader.join().unwrap();
        let elapsed = started.elapsed();
        assert!(!draft.is_err() && draft.draft_row_count() == 4);
        assert!(
            elapsed < Duration::from_millis(150),
            "peer entering primary verify must wake batcher leader ({elapsed:?})"
        );
        assert_eq!(stats.execute_calls.load(Ordering::Acquire), 1);
    }
}
