//! The sessions that hand the worker direct iterations one step at a time:
//! prompts in their chunked prefill and requests generating tokens. Each
//! counts itself in with a guard, so the worker waits for these rather than
//! for every session the runtime holds, and a prompt can size its chunk by
//! the generated tokens that will share its step.

use std::fmt;
use std::num::NonZeroUsize;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::mpsc as std_mpsc;
use std::sync::{Arc, OnceLock, RwLock, Weak};
#[cfg(test)]
use std::time::Duration;

use super::SchedulerCommand;
use super::off_primary_batcher::OffPrimaryWaveBatcher;
use skippy_runtime::{OffPrimaryQueueEta, OffPrimaryTelemetry};
use skippy_scheduler::CohortWavePartition;

/// Pure off-primary cohort sizing geometry shared by session tracking,
/// the off-primary wave batcher, verification gather planning, and adaptive
/// block sizing.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct OffPrimaryCohortGeometry {
    target_batch_lanes: usize,
    available_lanes: usize,
    effective_batch_lanes: NonZeroUsize,
}

impl OffPrimaryCohortGeometry {
    pub(crate) fn compute(
        active_speculating: usize,
        in_primary_verify: usize,
        in_off_primary_execute: usize,
        recorded_waves: usize,
        runner_slots: NonZeroUsize,
        max_supported_batch_lanes: Option<NonZeroUsize>,
    ) -> Self {
        let target_batch_lanes = if active_speculating <= 1 {
            active_speculating
        } else {
            let waves = if recorded_waves == 0 {
                2
            } else {
                recorded_waves
            }
            .min(active_speculating);
            let per_wave = active_speculating.div_ceil(waves);
            per_wave.div_ceil(runner_slots.get()).max(1)
        };
        let available_lanes = active_speculating
            .saturating_sub(in_primary_verify.saturating_add(in_off_primary_execute));
        let cohort_cap = target_batch_lanes.max(1);
        let effective = match max_supported_batch_lanes {
            Some(max) => cohort_cap.min(max.get()),
            None => cohort_cap,
        };
        let effective_batch_lanes = NonZeroUsize::new(effective).unwrap_or(NonZeroUsize::MIN);
        Self {
            target_batch_lanes,
            available_lanes,
            effective_batch_lanes,
        }
    }

    pub(crate) const fn target_batch_lanes(&self) -> usize {
        self.target_batch_lanes
    }

    pub(crate) const fn live_cohort_lanes(&self) -> usize {
        let target = self.target_batch_lanes();
        if target < self.available_lanes {
            target
        } else {
            self.available_lanes
        }
    }

    pub(crate) const fn effective_batch_lanes(&self) -> NonZeroUsize {
        self.effective_batch_lanes
    }
}

#[cfg_attr(target_arch = "aarch64", repr(align(128)))]
#[cfg_attr(not(target_arch = "aarch64"), repr(align(64)))]
#[derive(Default)]
pub(crate) struct CacheAligned<T>(pub(crate) T);

#[derive(Default)]
struct AdmissionCounters {
    prefilling: AtomicUsize,
    generating: AtomicUsize,
    speculating: AtomicUsize,
    off_primary_speculating: AtomicUsize,
}

#[derive(Default)]
pub(super) struct InFlightWaveState {
    #[cfg(test)]
    off_primary_drafting: AtomicUsize,
    off_primary_cycling: AtomicUsize,
    off_primary_executing: AtomicUsize,
    off_primary_verifying: AtomicUsize,
    gather_parked: AtomicBool,
    peer_exited_wakeup_pending: AtomicBool,
    overlap_waves: AtomicUsize,
}

#[derive(Default)]
struct TelemetrySlot {
    has_provider: AtomicBool,
    provider: RwLock<Option<OffPrimaryTelemetry>>,
}

#[derive(Default)]
pub(crate) struct DirectSessions {
    counters: CacheAligned<AdmissionCounters>,
    in_flight: CacheAligned<InFlightWaveState>,
    off_primary_telemetry: CacheAligned<TelemetrySlot>,
    off_primary_batcher: OnceLock<Weak<OffPrimaryWaveBatcher>>,
}

impl fmt::Debug for DirectSessions {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let mut dbg = f.debug_struct("DirectSessions");
        dbg.field(
            "prefilling",
            &self.counters.0.prefilling.load(Ordering::Relaxed),
        )
        .field(
            "generating",
            &self.counters.0.generating.load(Ordering::Relaxed),
        )
        .field(
            "speculating",
            &self.counters.0.speculating.load(Ordering::Relaxed),
        )
        .field(
            "off_primary_speculating",
            &self
                .counters
                .0
                .off_primary_speculating
                .load(Ordering::Relaxed),
        )
        .field(
            "off_primary_cycling",
            &self.in_flight.0.off_primary_cycling.load(Ordering::Relaxed),
        )
        .field(
            "off_primary_executing",
            &self
                .in_flight
                .0
                .off_primary_executing
                .load(Ordering::Relaxed),
        )
        .field(
            "off_primary_verifying",
            &self
                .in_flight
                .0
                .off_primary_verifying
                .load(Ordering::Relaxed),
        )
        .field(
            "gather_parked",
            &self.in_flight.0.gather_parked.load(Ordering::Relaxed),
        );
        #[cfg(test)]
        dbg.field(
            "off_primary_drafting",
            &self
                .in_flight
                .0
                .off_primary_drafting
                .load(Ordering::Relaxed),
        );
        dbg.finish()
    }
}

impl DirectSessions {
    /// Sessions whose next direct iteration is on its way.
    pub(super) fn expected(&self) -> usize {
        self.counters
            .0
            .prefilling
            .load(Ordering::Relaxed)
            .saturating_add(self.counters.0.generating.load(Ordering::Relaxed))
    }

    /// Sessions generating tokens.
    pub(super) fn generating(&self) -> usize {
        self.counters.0.generating.load(Ordering::Relaxed)
    }

    /// Sessions actively running speculative draft/verify windows.
    pub(super) fn speculating(&self) -> usize {
        self.counters.0.speculating.load(Ordering::Relaxed)
    }

    /// Speculative sessions whose draft backend executes off the primary GPU.
    pub(super) fn off_primary_speculating(&self) -> usize {
        self.counters
            .0
            .off_primary_speculating
            .load(Ordering::Relaxed)
    }

    /// Sessions currently executing an off-primary draft call.
    #[cfg(test)]
    pub(super) fn off_primary_drafting(&self) -> usize {
        self.in_flight.0.off_primary_drafting.load(Ordering::SeqCst)
    }

    /// Active off-primary peers carrying a wave lease across draft and verify.
    pub(super) fn off_primary_cycling(&self) -> usize {
        self.in_flight.0.off_primary_cycling.load(Ordering::SeqCst)
    }

    /// Off-primary peers currently executing inside a closed off-primary batch.
    pub(super) fn off_primary_executing(&self) -> usize {
        self.in_flight
            .0
            .off_primary_executing
            .load(Ordering::SeqCst)
    }

    /// Off-primary peers currently submitted to or running primary verification.
    pub(super) fn off_primary_verifying(&self) -> usize {
        self.in_flight
            .0
            .off_primary_verifying
            .load(Ordering::SeqCst)
    }

    /// Total off-primary peers in flight (active wave leases, plus legacy test guards).
    pub(super) fn in_flight_off_primary(&self) -> usize {
        #[cfg(test)]
        {
            self.off_primary_drafting()
                .saturating_add(self.off_primary_cycling())
        }
        #[cfg(not(test))]
        {
            self.off_primary_cycling()
        }
    }

    /// Records whether the scheduler worker is parked gathering a verify cohort.
    pub(super) fn set_gather_parked(&self, parked: bool) {
        self.in_flight
            .0
            .gather_parked
            .store(parked, Ordering::SeqCst);
        if !parked {
            self.in_flight
                .0
                .peer_exited_wakeup_pending
                .store(false, Ordering::Release);
        }
    }

    /// Consumes any coalesced peer-exit wakeup flag set since the last check.
    pub(super) fn take_peer_exit_wakeup(&self) -> bool {
        self.in_flight
            .0
            .peer_exited_wakeup_pending
            .swap(false, Ordering::AcqRel)
    }

    /// Records the most recent verify wave partition for cohort batching.
    /// [`CohortWavePartition::StreamingSingle`] yields `None` and never
    /// overwrites the multi-lane wave divisor.
    pub(super) fn record_verify_wave_partition(&self, partition: CohortWavePartition) {
        if let Some(waves) = partition.cohort_waves() {
            self.in_flight
                .0
                .overlap_waves
                .store(waves.get(), Ordering::Relaxed);
        }
    }

    /// Attaches the cohort wave batcher so peer exits wake waiting leaders.
    pub(super) fn attach_off_primary_batcher(&self, batcher: Weak<OffPrimaryWaveBatcher>) {
        let _ = self.off_primary_batcher.set(batcher);
    }

    fn notify_off_primary_batcher(&self) {
        if let Some(batcher) = self.off_primary_batcher.get().and_then(Weak::upgrade) {
            batcher.notify_peer_exited();
        }
    }

    fn off_primary_telemetry_snapshot(&self) -> Option<OffPrimaryTelemetry> {
        if !self.has_off_primary_telemetry() {
            return None;
        }
        let slot = self
            .off_primary_telemetry
            .0
            .provider
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        slot.clone()
    }

    /// Unified off-primary cohort geometry for batching, verification planning,
    /// and adaptive block sizing.
    pub(super) fn off_primary_cohort_geometry(&self) -> OffPrimaryCohortGeometry {
        let telemetry = self.off_primary_telemetry_snapshot();
        let slots = telemetry
            .as_ref()
            .and_then(OffPrimaryTelemetry::queue_eta)
            .and_then(|eta| eta.effective_model_slots)
            .unwrap_or(NonZeroUsize::MIN);
        let max_batch_lanes = telemetry
            .as_ref()
            .map_or(NonZeroUsize::MIN, OffPrimaryTelemetry::max_batch_lanes);
        OffPrimaryCohortGeometry::compute(
            self.off_primary_speculating(),
            self.off_primary_verifying(),
            self.off_primary_executing(),
            self.in_flight.0.overlap_waves.load(Ordering::Relaxed),
            slots,
            Some(max_batch_lanes),
        )
    }

    #[cfg(test)]
    pub(super) fn is_gather_parked(&self) -> bool {
        self.in_flight.0.gather_parked.load(Ordering::SeqCst)
    }

    /// Whether an off-primary draft telemetry provider is currently installed.
    pub(super) fn has_off_primary_telemetry(&self) -> bool {
        self.off_primary_telemetry
            .0
            .has_provider
            .load(Ordering::Acquire)
    }

    /// Installs or clears the optional off-primary draft telemetry provider.
    pub(super) fn set_off_primary_telemetry(&self, provider: Option<OffPrimaryTelemetry>) {
        let mut slot = self
            .off_primary_telemetry
            .0
            .provider
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        self.off_primary_telemetry
            .0
            .has_provider
            .store(provider.is_some(), Ordering::Release);
        *slot = provider;
    }

    /// Queries the optional off-primary queue ETA snapshot, if any.
    pub(super) fn off_primary_queue_eta(&self) -> Option<OffPrimaryQueueEta> {
        self.off_primary_telemetry_snapshot()
            .and_then(|telemetry| telemetry.queue_eta())
    }

    /// Queries the optional off-primary draft completion ETA provider, if any.
    #[cfg(test)]
    pub(super) fn predicted_off_primary_draft_eta(&self) -> Option<Duration> {
        self.off_primary_queue_eta()
            .and_then(|eta| eta.earliest_remaining.or(eta.ewma_service_time))
    }

    fn counter(&self, role: DirectRole) -> &AtomicUsize {
        match role {
            DirectRole::Prefilling => &self.counters.0.prefilling,
            DirectRole::Generating => &self.counters.0.generating,
            DirectRole::Speculating => &self.counters.0.speculating,
            DirectRole::OffPrimarySpeculating => &self.counters.0.off_primary_speculating,
            #[cfg(test)]
            DirectRole::OffPrimaryDrafting => &self.in_flight.0.off_primary_drafting,
        }
    }
}

fn release_cycling_peer(
    sessions: &DirectSessions,
    wake_tx: &std_mpsc::SyncSender<SchedulerCommand>,
) {
    sessions
        .in_flight
        .0
        .off_primary_cycling
        .fetch_sub(1, Ordering::SeqCst);
    sessions.notify_off_primary_batcher();
    if sessions.in_flight.0.gather_parked.load(Ordering::SeqCst)
        && !sessions
            .in_flight
            .0
            .peer_exited_wakeup_pending
            .swap(true, Ordering::SeqCst)
    {
        // Only the false -> true transition sends a channel wakeup; if the
        // channel is full, queued work will wake the worker and the gather loop
        // will observe the pending flag.
        let _ = wake_tx.try_send(SchedulerCommand::OffPrimaryPeerExited);
    }
}

/// RAII guard tracking lanes actively executing on the off-primary backend so
/// tail lanes do not wait on peers already sealed into a closed cohort.
pub(super) struct OffPrimaryExecutingGuard<'a> {
    sessions: &'a DirectSessions,
    lanes: usize,
}

impl<'a> OffPrimaryExecutingGuard<'a> {
    pub(super) fn enter(sessions: &'a DirectSessions, lanes: usize) -> Self {
        if lanes > 0 {
            sessions
                .in_flight
                .0
                .off_primary_executing
                .fetch_add(lanes, Ordering::SeqCst);
            sessions.notify_off_primary_batcher();
        }
        Self { sessions, lanes }
    }
}

impl Drop for OffPrimaryExecutingGuard<'_> {
    fn drop(&mut self) {
        if self.lanes > 0 {
            self.sessions
                .in_flight
                .0
                .off_primary_executing
                .fetch_sub(self.lanes, Ordering::SeqCst);
            self.sessions.notify_off_primary_batcher();
        }
    }
}

/// RAII lease keeping an off-primary peer counted in `off_primary_cycling`
/// across prepare, execution, and verify submission.
pub(crate) struct OffPrimaryWaveLease {
    sessions: Arc<DirectSessions>,
    wake_tx: std_mpsc::SyncSender<SchedulerCommand>,
    armed: bool,
}

impl fmt::Debug for OffPrimaryWaveLease {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("OffPrimaryWaveLease")
            .field("armed", &self.armed)
            .finish()
    }
}

impl OffPrimaryWaveLease {
    pub(super) fn mint(
        sessions: &Arc<DirectSessions>,
        wake_tx: std_mpsc::SyncSender<SchedulerCommand>,
    ) -> Self {
        sessions
            .in_flight
            .0
            .off_primary_cycling
            .fetch_add(1, Ordering::SeqCst);
        Self {
            sessions: Arc::clone(sessions),
            wake_tx,
            armed: true,
        }
    }

    pub(crate) fn into_verify_submission(mut self) -> ConsumedWaveLease {
        self.armed = false;
        self.sessions
            .in_flight
            .0
            .off_primary_verifying
            .fetch_add(1, Ordering::SeqCst);
        self.sessions.notify_off_primary_batcher();
        ConsumedWaveLease {
            sessions: Arc::clone(&self.sessions),
            wake_tx: self.wake_tx.clone(),
            armed: true,
        }
    }
}

impl Drop for OffPrimaryWaveLease {
    fn drop(&mut self) {
        if self.armed {
            release_cycling_peer(&self.sessions, &self.wake_tx);
        }
    }
}

/// Verification-owned portion of [`OffPrimaryWaveLease`] that keeps
/// `off_primary_cycling` elevated while a verify waits in the queue.
pub(crate) struct ConsumedWaveLease {
    sessions: Arc<DirectSessions>,
    wake_tx: std_mpsc::SyncSender<SchedulerCommand>,
    armed: bool,
}

impl fmt::Debug for ConsumedWaveLease {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ConsumedWaveLease")
            .field("armed", &self.armed)
            .finish()
    }
}

impl ConsumedWaveLease {
    pub(crate) fn into_next_wave(mut self) -> OffPrimaryWaveLease {
        self.armed = false;
        self.sessions
            .in_flight
            .0
            .off_primary_verifying
            .fetch_sub(1, Ordering::SeqCst);
        OffPrimaryWaveLease {
            sessions: Arc::clone(&self.sessions),
            wake_tx: self.wake_tx.clone(),
            armed: true,
        }
    }
}

impl Drop for ConsumedWaveLease {
    fn drop(&mut self) {
        if self.armed {
            self.sessions
                .in_flight
                .0
                .off_primary_verifying
                .fetch_sub(1, Ordering::SeqCst);
            release_cycling_peer(&self.sessions, &self.wake_tx);
        }
    }
}

/// What a session hands the worker while its guard lives.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum DirectRole {
    /// Chunks of its prompt.
    Prefilling,
    /// One generated token a step.
    Generating,
    /// Speculative draft and verify windows.
    Speculating,
    /// Speculative lanes backed by an off-primary draft accelerator.
    OffPrimarySpeculating,
    /// Off-primary draft execution guard used by gather unit tests.
    #[cfg(test)]
    OffPrimaryDrafting,
}

/// One session's place among the direct ones; it leaves on drop.
#[derive(Debug)]
pub(crate) struct DirectSession {
    sessions: Arc<DirectSessions>,
    role: DirectRole,
}

impl DirectSession {
    pub(super) fn enter(sessions: &Arc<DirectSessions>, role: DirectRole) -> Self {
        sessions.counter(role).fetch_add(1, Ordering::Relaxed);
        Self {
            sessions: Arc::clone(sessions),
            role,
        }
    }
}

impl Drop for DirectSession {
    fn drop(&mut self) {
        let ordering = if self.role == DirectRole::OffPrimarySpeculating {
            Ordering::SeqCst
        } else {
            Ordering::Relaxed
        };
        self.sessions.counter(self.role).fetch_sub(1, ordering);
        if self.role == DirectRole::OffPrimarySpeculating {
            self.sessions.notify_off_primary_batcher();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{
        AdmissionCounters, CacheAligned, CohortWavePartition, DirectRole, DirectSession,
        DirectSessions, InFlightWaveState, OffPrimaryCohortGeometry, OffPrimaryQueueEta,
        OffPrimaryTelemetry, OffPrimaryWaveLease, SchedulerCommand,
    };
    use std::mem::align_of;
    use std::num::NonZeroUsize;
    use std::sync::Arc;
    use std::sync::mpsc as std_mpsc;

    #[test]
    fn sessions_count_while_their_guards_live() {
        let sessions = Arc::new(DirectSessions::default());
        assert!(!sessions.has_off_primary_telemetry());
        let prompt = DirectSession::enter(&sessions, DirectRole::Prefilling);
        let first = DirectSession::enter(&sessions, DirectRole::Generating);
        let second = DirectSession::enter(&sessions, DirectRole::Generating);
        let spec = DirectSession::enter(&sessions, DirectRole::Speculating);
        let off_spec = DirectSession::enter(&sessions, DirectRole::OffPrimarySpeculating);
        let off_draft = DirectSession::enter(&sessions, DirectRole::OffPrimaryDrafting);
        sessions.set_off_primary_telemetry(Some(OffPrimaryTelemetry::new(Arc::new(|| {
            Some(OffPrimaryQueueEta {
                earliest_remaining: Some(std::time::Duration::from_millis(2)),
                ..Default::default()
            })
        }))));
        assert!(sessions.has_off_primary_telemetry());
        assert_eq!(
            (
                sessions.expected(),
                sessions.generating(),
                sessions.speculating(),
                sessions.off_primary_speculating(),
                sessions.off_primary_drafting(),
                sessions.predicted_off_primary_draft_eta(),
            ),
            (3, 2, 1, 1, 1, Some(std::time::Duration::from_millis(2)))
        );
        drop(prompt);
        drop(first);
        drop(off_draft);
        assert_eq!(
            (
                sessions.expected(),
                sessions.generating(),
                sessions.speculating(),
                sessions.off_primary_speculating(),
                sessions.off_primary_drafting(),
            ),
            (1, 1, 1, 1, 0)
        );
        drop(off_spec);
        drop(spec);
        drop(second);
        sessions.set_off_primary_telemetry(None);
        assert_eq!(
            (
                sessions.expected(),
                sessions.speculating(),
                sessions.off_primary_speculating(),
                sessions.predicted_off_primary_draft_eta(),
            ),
            (0, 0, 0, None)
        );
    }

    #[test]
    fn cache_aligned_uses_target_cache_line_alignment() {
        let expected = if cfg!(target_arch = "aarch64") {
            128
        } else {
            64
        };
        assert_eq!(align_of::<CacheAligned<AdmissionCounters>>(), expected);
        assert_eq!(align_of::<CacheAligned<InFlightWaveState>>(), expected);
    }

    #[test]
    fn off_primary_wave_lease_stays_elevated_and_wakes_parked_gather_on_exit() {
        let sessions = Arc::new(DirectSessions::default());
        let (tx, rx) = std_mpsc::sync_channel(4);
        let lease = OffPrimaryWaveLease::mint(&sessions, tx.clone());
        assert_eq!(sessions.off_primary_cycling(), 1);
        assert_eq!(sessions.in_flight_off_primary(), 1);

        let consumed = lease.into_verify_submission();
        assert_eq!(sessions.off_primary_cycling(), 1);
        assert!(rx.try_recv().is_err());

        sessions.set_gather_parked(true);
        let next_wave = consumed.into_next_wave();
        assert_eq!(sessions.off_primary_cycling(), 1);
        assert!(rx.try_recv().is_err());

        drop(next_wave);
        assert_eq!(sessions.off_primary_cycling(), 0);
        assert!(matches!(
            rx.try_recv(),
            Ok(SchedulerCommand::OffPrimaryPeerExited)
        ));

        // Duplicate exit before the worker clears the coalesced flag does not
        // send a redundant channel message.
        let lease_dup = OffPrimaryWaveLease::mint(&sessions, tx.clone());
        drop(lease_dup);
        assert!(rx.try_recv().is_err());
        assert!(sessions.take_peer_exit_wakeup());

        let lease2 = OffPrimaryWaveLease::mint(&sessions, tx);
        let consumed2 = lease2.into_verify_submission();
        drop(consumed2);
        assert_eq!(sessions.off_primary_cycling(), 0);
        assert!(matches!(
            rx.try_recv(),
            Ok(SchedulerCommand::OffPrimaryPeerExited)
        ));
        assert!(sessions.take_peer_exit_wakeup());
    }

    #[test]
    fn off_primary_cohort_geometry_computes_target_live_and_effective_lanes() {
        struct Case {
            active: usize,
            verifying: usize,
            executing: usize,
            waves: usize,
            slots: usize,
            max_sup: Option<usize>,
            exp_target: usize,
            exp_live: usize,
            exp_eff: usize,
        }
        let nz = |n: usize| NonZeroUsize::new(n).unwrap();
        let cases = [
            Case {
                active: 0,
                verifying: 0,
                executing: 0,
                waves: 0,
                slots: 1,
                max_sup: None,
                exp_target: 0,
                exp_live: 0,
                exp_eff: 1,
            },
            Case {
                active: 1,
                verifying: 0,
                executing: 0,
                waves: 0,
                slots: 1,
                max_sup: None,
                exp_target: 1,
                exp_live: 1,
                exp_eff: 1,
            },
            Case {
                active: 1,
                verifying: 1,
                executing: 0,
                waves: 1,
                slots: 2,
                max_sup: Some(4),
                exp_target: 1,
                exp_live: 0,
                exp_eff: 1,
            },
            Case {
                active: 2,
                verifying: 0,
                executing: 0,
                waves: 0,
                slots: 1,
                max_sup: Some(4),
                exp_target: 1,
                exp_live: 1,
                exp_eff: 1,
            },
            Case {
                active: 2,
                verifying: 0,
                executing: 0,
                waves: 2,
                slots: 1,
                max_sup: Some(4),
                exp_target: 1,
                exp_live: 1,
                exp_eff: 1,
            },
            Case {
                active: 2,
                verifying: 0,
                executing: 0,
                waves: 4,
                slots: 1,
                max_sup: Some(4),
                exp_target: 1,
                exp_live: 1,
                exp_eff: 1,
            },
            Case {
                active: 2,
                verifying: 0,
                executing: 0,
                waves: 1,
                slots: 1,
                max_sup: Some(4),
                exp_target: 2,
                exp_live: 2,
                exp_eff: 2,
            },
            Case {
                active: 2,
                verifying: 0,
                executing: 0,
                waves: 1,
                slots: 2,
                max_sup: Some(4),
                exp_target: 1,
                exp_live: 1,
                exp_eff: 1,
            },
            Case {
                active: 4,
                verifying: 0,
                executing: 0,
                waves: 1,
                slots: 1,
                max_sup: Some(4),
                exp_target: 4,
                exp_live: 4,
                exp_eff: 4,
            },
            Case {
                active: 4,
                verifying: 0,
                executing: 0,
                waves: 1,
                slots: 1,
                max_sup: Some(2),
                exp_target: 4,
                exp_live: 4,
                exp_eff: 2,
            },
            Case {
                active: 4,
                verifying: 0,
                executing: 0,
                waves: 2,
                slots: 1,
                max_sup: Some(4),
                exp_target: 2,
                exp_live: 2,
                exp_eff: 2,
            },
            Case {
                active: 4,
                verifying: 2,
                executing: 0,
                waves: 2,
                slots: 1,
                max_sup: Some(4),
                exp_target: 2,
                exp_live: 2,
                exp_eff: 2,
            },
            Case {
                active: 4,
                verifying: 3,
                executing: 0,
                waves: 2,
                slots: 1,
                max_sup: Some(4),
                exp_target: 2,
                exp_live: 1,
                exp_eff: 2,
            },
            Case {
                active: 4,
                verifying: 0,
                executing: 0,
                waves: 1,
                slots: 2,
                max_sup: None,
                exp_target: 2,
                exp_live: 2,
                exp_eff: 2,
            },
            Case {
                active: 4,
                verifying: 0,
                executing: 0,
                waves: 2,
                slots: 2,
                max_sup: Some(4),
                exp_target: 1,
                exp_live: 1,
                exp_eff: 1,
            },
            Case {
                active: 8,
                verifying: 0,
                executing: 0,
                waves: 2,
                slots: 1,
                max_sup: Some(4),
                exp_target: 4,
                exp_live: 4,
                exp_eff: 4,
            },
            Case {
                active: 8,
                verifying: 0,
                executing: 0,
                waves: 2,
                slots: 1,
                max_sup: Some(2),
                exp_target: 4,
                exp_live: 4,
                exp_eff: 2,
            },
            Case {
                active: 8,
                verifying: 0,
                executing: 0,
                waves: 2,
                slots: 2,
                max_sup: Some(4),
                exp_target: 2,
                exp_live: 2,
                exp_eff: 2,
            },
            Case {
                active: 8,
                verifying: 0,
                executing: 0,
                waves: 1,
                slots: 2,
                max_sup: Some(4),
                exp_target: 4,
                exp_live: 4,
                exp_eff: 4,
            },
            // Tail-lane geometry with closed off-primary cohorts executing (P1-4):
            // P=2 Ultra N=3 FullCohort: cohort 0 executes 2 lanes, tail lane sees 1.
            Case {
                active: 3,
                verifying: 0,
                executing: 2,
                waves: 1,
                slots: 2,
                max_sup: Some(4),
                exp_target: 2,
                exp_live: 1,
                exp_eff: 2,
            },
            // P=2 Ultra N=6 PingPongHalf: wave 1 verifies 3, cohort 0 executes 2, tail sees 1.
            Case {
                active: 6,
                verifying: 3,
                executing: 2,
                waves: 2,
                slots: 2,
                max_sup: Some(4),
                exp_target: 2,
                exp_live: 1,
                exp_eff: 2,
            },
            // P=2 Ultra N=6 PingPongHalf with V=0 and cohort 0 executing 2: 4 remain -> capped to 2.
            Case {
                active: 6,
                verifying: 0,
                executing: 2,
                waves: 2,
                slots: 2,
                max_sup: Some(4),
                exp_target: 2,
                exp_live: 2,
                exp_eff: 2,
            },
            // P=1 N=3 FullCohort: cohort 0 executes 2, tail lane sees 1.
            Case {
                active: 3,
                verifying: 0,
                executing: 2,
                waves: 1,
                slots: 1,
                max_sup: Some(2),
                exp_target: 3,
                exp_live: 1,
                exp_eff: 2,
            },
            // P=1 N=5 FullCohort: cohort 0 executes 4, tail lane sees 1.
            Case {
                active: 5,
                verifying: 0,
                executing: 4,
                waves: 1,
                slots: 1,
                max_sup: Some(4),
                exp_target: 5,
                exp_live: 1,
                exp_eff: 4,
            },
        ];

        for c in cases {
            let geom = OffPrimaryCohortGeometry::compute(
                c.active,
                c.verifying,
                c.executing,
                c.waves,
                nz(c.slots),
                c.max_sup.map(nz),
            );
            assert_eq!(
                (
                    geom.target_batch_lanes(),
                    geom.live_cohort_lanes(),
                    geom.effective_batch_lanes().get(),
                ),
                (c.exp_target, c.exp_live, c.exp_eff),
                "active={} verifying={} executing={} waves={} slots={} max_sup={:?}",
                c.active,
                c.verifying,
                c.executing,
                c.waves,
                c.slots,
                c.max_sup
            );
        }
    }

    #[test]
    fn record_verify_wave_partition_ignores_streaming_single_and_updates_geometry() {
        let sessions = Arc::new(DirectSessions::default());
        let (tx, _rx) = std_mpsc::sync_channel(4);
        let _guards: Vec<_> = (0..4)
            .map(|_| DirectSession::enter(&sessions, DirectRole::OffPrimarySpeculating))
            .collect();
        sessions.record_verify_wave_partition(CohortWavePartition::MultiWave(
            NonZeroUsize::new(2).unwrap(),
        ));
        assert_eq!(
            sessions.off_primary_cohort_geometry().target_batch_lanes(),
            2
        );

        sessions.record_verify_wave_partition(CohortWavePartition::StreamingSingle);
        assert_eq!(
            sessions.off_primary_cohort_geometry().target_batch_lanes(),
            2
        );

        let l1 = OffPrimaryWaveLease::mint(&sessions, tx.clone());
        let l2 = OffPrimaryWaveLease::mint(&sessions, tx.clone());
        assert_eq!(sessions.off_primary_verifying(), 0);
        assert_eq!(
            sessions.off_primary_cohort_geometry().live_cohort_lanes(),
            2
        );

        let v3 = OffPrimaryWaveLease::mint(&sessions, tx.clone()).into_verify_submission();
        let v4 = OffPrimaryWaveLease::mint(&sessions, tx).into_verify_submission();
        assert_eq!(sessions.off_primary_verifying(), 2);
        assert_eq!(
            sessions.off_primary_cohort_geometry().live_cohort_lanes(),
            2
        );

        let v2 = l2.into_verify_submission();
        assert_eq!(sessions.off_primary_verifying(), 3);
        assert_eq!(
            sessions.off_primary_cohort_geometry().live_cohort_lanes(),
            1
        );

        let _l2_again = v2.into_next_wave();
        assert_eq!(sessions.off_primary_verifying(), 2);
        assert_eq!(
            sessions.off_primary_cohort_geometry().live_cohort_lanes(),
            2
        );

        sessions.record_verify_wave_partition(CohortWavePartition::FullCohort);
        assert_eq!(
            sessions.off_primary_cohort_geometry().target_batch_lanes(),
            4
        );

        drop((l1, v3, v4));
        assert_eq!(sessions.off_primary_verifying(), 0);
    }
}
