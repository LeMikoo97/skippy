//! Opt-in hardware PMU counter session (Linux `perf_event_open`, macOS `kperf`).

use std::marker::PhantomData;

use serde::{Deserialize, Serialize};

#[cfg(target_os = "linux")]
mod linux;
#[cfg(target_os = "linux")]
use linux as platform;

#[cfg(target_os = "macos")]
mod macos;
#[cfg(target_os = "macos")]
use macos as platform;

#[cfg(not(any(target_os = "linux", target_os = "macos")))]
mod noop;
#[cfg(not(any(target_os = "linux", target_os = "macos")))]
use noop as platform;

#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PmuBackend {
    LinuxPerfEvent,
    MacosKperf,
    Unavailable,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct PmuSnapshot {
    pub backend: PmuBackend,
    pub available: bool,
    pub llc_loads: Option<u64>,
    pub llc_load_misses: Option<u64>,
    pub llc_miss_rate_pct: Option<f64>,
    pub instructions: Option<u64>,
    pub cycles: Option<u64>,
    pub ipc: Option<f64>,
    pub note: Option<String>,
}

impl PmuSnapshot {
    pub(crate) fn unavailable(backend: PmuBackend, note: impl Into<String>) -> Self {
        Self {
            backend,
            available: false,
            llc_loads: None,
            llc_load_misses: None,
            llc_miss_rate_pct: None,
            instructions: None,
            cycles: None,
            ipc: None,
            note: Some(note.into()),
        }
    }
}

/// Scoped, thread-affine (`!Send`, `!Sync`) hardware performance counter
/// measurement session.
pub struct PmuSession {
    state: SessionState,
    _not_send_sync: PhantomData<*const ()>,
}

enum SessionState {
    Active(platform::PlatformPmuSession),
    Unavailable { backend: PmuBackend, note: String },
}

impl PmuSession {
    /// Start counting hardware PMU events, degrading gracefully when unavailable
    /// or unprivileged.
    pub fn start() -> Self {
        let state = match platform::PlatformPmuSession::start() {
            Ok(session) => SessionState::Active(session),
            Err(note) => SessionState::Unavailable {
                backend: platform::BACKEND,
                note,
            },
        };
        Self {
            state,
            _not_send_sync: PhantomData,
        }
    }

    pub fn backend(&self) -> PmuBackend {
        match &self.state {
            SessionState::Active(_) => platform::BACKEND,
            SessionState::Unavailable { backend, .. } => *backend,
        }
    }

    pub fn is_available(&self) -> bool {
        matches!(self.state, SessionState::Active(_))
    }

    /// Stop counting, restore PMU state, and return the captured counter snapshot.
    pub fn finish(mut self) -> PmuSnapshot {
        match std::mem::replace(
            &mut self.state,
            SessionState::Unavailable {
                backend: platform::BACKEND,
                note: String::new(),
            },
        ) {
            SessionState::Active(session) => session.finish(),
            SessionState::Unavailable { backend, note } => PmuSnapshot::unavailable(backend, note),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pmu_session_starts_and_finishes_without_panicking() {
        let session = PmuSession::start();
        #[cfg(target_os = "macos")]
        assert_eq!(session.backend(), PmuBackend::MacosKperf);
        #[cfg(target_os = "linux")]
        assert_eq!(session.backend(), PmuBackend::LinuxPerfEvent);
        #[cfg(not(any(target_os = "macos", target_os = "linux")))]
        assert_eq!(session.backend(), PmuBackend::Unavailable);

        let mut acc = 0_u64;
        for i in 0..10_000_u64 {
            acc = acc.wrapping_add(i.wrapping_mul(3));
        }
        std::hint::black_box(acc);

        let snapshot = session.finish();
        if snapshot.available {
            assert!(snapshot.cycles.is_some());
            assert!(snapshot.instructions.is_some());
        } else {
            assert!(snapshot.note.is_some());
        }
    }
}
