//! The sessions that hand the worker direct iterations one step at a time:
//! prompts in their chunked prefill and requests generating tokens. Each
//! counts itself in with a guard, so the worker waits for these rather than
//! for every session the runtime holds, and a prompt can size its chunk by
//! the generated tokens that will share its step.

use std::fmt;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, RwLock};
use std::time::Duration;

use skippy_runtime::{OffPrimaryQueueEta, OffPrimaryTelemetry};

#[derive(Default)]
pub(crate) struct DirectSessions {
    prefilling: AtomicUsize,
    generating: AtomicUsize,
    speculating: AtomicUsize,
    off_primary_speculating: AtomicUsize,
    off_primary_drafting: AtomicUsize,
    off_primary_telemetry: RwLock<Option<OffPrimaryTelemetry>>,
}

impl fmt::Debug for DirectSessions {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("DirectSessions")
            .field("prefilling", &self.prefilling.load(Ordering::Relaxed))
            .field("generating", &self.generating.load(Ordering::Relaxed))
            .field("speculating", &self.speculating.load(Ordering::Relaxed))
            .field(
                "off_primary_speculating",
                &self.off_primary_speculating.load(Ordering::Relaxed),
            )
            .field(
                "off_primary_drafting",
                &self.off_primary_drafting.load(Ordering::Relaxed),
            )
            .finish()
    }
}

impl DirectSessions {
    /// Sessions whose next direct iteration is on its way.
    pub(super) fn expected(&self) -> usize {
        self.prefilling
            .load(Ordering::Relaxed)
            .saturating_add(self.generating.load(Ordering::Relaxed))
    }

    /// Sessions generating tokens.
    pub(super) fn generating(&self) -> usize {
        self.generating.load(Ordering::Relaxed)
    }

    /// Sessions actively running speculative draft/verify windows.
    pub(super) fn speculating(&self) -> usize {
        self.speculating.load(Ordering::Relaxed)
    }

    /// Speculative sessions whose draft backend executes off the primary GPU.
    pub(super) fn off_primary_speculating(&self) -> usize {
        self.off_primary_speculating.load(Ordering::Relaxed)
    }

    /// Sessions currently executing an off-primary draft call.
    pub(super) fn off_primary_drafting(&self) -> usize {
        self.off_primary_drafting.load(Ordering::Relaxed)
    }

    /// Whether an off-primary draft telemetry provider is currently installed.
    pub(super) fn has_off_primary_telemetry(&self) -> bool {
        self.off_primary_telemetry
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .is_some()
    }

    /// Installs or clears the optional off-primary draft telemetry provider.
    pub(super) fn set_off_primary_telemetry(&self, provider: Option<OffPrimaryTelemetry>) {
        let mut slot = self
            .off_primary_telemetry
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        *slot = provider;
    }

    /// Queries the optional off-primary queue ETA snapshot, if any.
    pub(super) fn off_primary_queue_eta(&self) -> Option<OffPrimaryQueueEta> {
        let provider = {
            let slot = self
                .off_primary_telemetry
                .read()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            slot.clone()
        };
        provider.and_then(|telemetry| telemetry.queue_eta())
    }

    /// Queries the optional off-primary draft completion ETA provider, if any.
    pub(super) fn predicted_off_primary_draft_eta(&self) -> Option<Duration> {
        self.off_primary_queue_eta()
            .and_then(|eta| eta.earliest_remaining.or(eta.ewma_service_time))
    }

    fn counter(&self, role: DirectRole) -> &AtomicUsize {
        match role {
            DirectRole::Prefilling => &self.prefilling,
            DirectRole::Generating => &self.generating,
            DirectRole::Speculating => &self.speculating,
            DirectRole::OffPrimarySpeculating => &self.off_primary_speculating,
            DirectRole::OffPrimaryDrafting => &self.off_primary_drafting,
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
    /// Off-primary draft execution currently in flight outside the runtime lock.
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
        self.sessions
            .counter(self.role)
            .fetch_sub(1, Ordering::Relaxed);
    }
}

#[cfg(test)]
mod tests {
    use super::{
        DirectRole, DirectSession, DirectSessions, OffPrimaryQueueEta, OffPrimaryTelemetry,
    };
    use std::sync::Arc;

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
}
