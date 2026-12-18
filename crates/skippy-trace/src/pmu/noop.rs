//! Fallback unavailable PMU session for unsupported platforms.

use super::{PmuBackend, PmuSnapshot};

pub(super) const BACKEND: PmuBackend = PmuBackend::Unavailable;

pub(super) struct PlatformPmuSession;

impl PlatformPmuSession {
    pub(super) fn start() -> Result<Self, String> {
        Err("hardware PMU counters are not supported on this platform".to_string())
    }

    pub(super) fn finish(self) -> PmuSnapshot {
        PmuSnapshot::unavailable(
            BACKEND,
            "hardware PMU counters are not supported on this platform",
        )
    }
}
