//! Cross-platform thread and process CPU, fault, context-switch, and memory
//! resource snapshots and deltas.

use serde::{Deserialize, Serialize};

#[cfg(target_os = "macos")]
mod macos;
#[cfg(target_os = "macos")]
use macos as platform;

#[cfg(target_os = "linux")]
mod linux;
#[cfg(target_os = "linux")]
use linux as platform;

#[cfg(target_os = "windows")]
mod windows;
#[cfg(target_os = "windows")]
use windows as platform;

#[cfg(not(any(target_os = "macos", target_os = "linux", target_os = "windows")))]
mod noop;
#[cfg(not(any(target_os = "macos", target_os = "linux", target_os = "windows")))]
use noop as platform;

/// Snapshot of operating-system CPU, fault, context-switch, and memory counters.
///
/// Counter scope follows the narrowest granularity exposed by each OS:
/// - **Linux**: CPU time, faults, context switches, and `pageins` are
///   thread-scoped (`getrusage(RUSAGE_THREAD)`); `resident_bytes` and
///   `footprint_bytes` are process-scoped (`/proc/self/statm`).
/// - **macOS**: All counters are process-scoped (`getrusage(RUSAGE_SELF)` and
///   `proc_pid_rusage(RUSAGE_INFO_V2)`).
/// - **Windows**: `user_ns` and `system_ns` are thread-scoped
///   (`GetThreadTimes`); `minor_faults`, `resident_bytes`, and
///   `footprint_bytes` are process-scoped (`GetProcessMemoryInfo`).
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq, Serialize, Deserialize)]
pub struct ThreadResourceSnapshot {
    pub user_ns: u64,
    pub system_ns: u64,
    pub minor_faults: u64,
    pub major_faults: u64,
    pub voluntary_ctx_switches: u64,
    pub involuntary_ctx_switches: u64,
    pub resident_bytes: u64,
    pub footprint_bytes: u64,
    pub pageins: u64,
    pub disk_read_bytes: u64,
}

#[derive(Clone, Copy, Debug, Default, Eq, PartialEq, Serialize, Deserialize)]
pub struct ThreadResourceDelta {
    pub user_ns: u64,
    pub system_ns: u64,
    pub minor_faults: u64,
    pub major_faults: u64,
    pub voluntary_ctx_switches: u64,
    pub involuntary_ctx_switches: u64,
    pub resident_bytes_delta: i64,
    pub footprint_bytes_delta: i64,
    pub pageins: u64,
    pub disk_read_bytes: u64,
}

impl ThreadResourceSnapshot {
    /// Capture current thread/process resource counters from the operating system.
    pub fn capture() -> Option<Self> {
        platform::capture()
    }

    /// Compute the counter delta from `earlier` to `self`.
    ///
    /// Monotonic counters saturate at zero; memory gauges (`resident_bytes_delta`,
    /// `footprint_bytes_delta`) are signed so memory drops are preserved.
    pub fn delta(&self, earlier: &Self) -> ThreadResourceDelta {
        ThreadResourceDelta {
            user_ns: self.user_ns.saturating_sub(earlier.user_ns),
            system_ns: self.system_ns.saturating_sub(earlier.system_ns),
            minor_faults: self.minor_faults.saturating_sub(earlier.minor_faults),
            major_faults: self.major_faults.saturating_sub(earlier.major_faults),
            voluntary_ctx_switches: self
                .voluntary_ctx_switches
                .saturating_sub(earlier.voluntary_ctx_switches),
            involuntary_ctx_switches: self
                .involuntary_ctx_switches
                .saturating_sub(earlier.involuntary_ctx_switches),
            resident_bytes_delta: signed_gauge_delta(self.resident_bytes, earlier.resident_bytes),
            footprint_bytes_delta: signed_gauge_delta(
                self.footprint_bytes,
                earlier.footprint_bytes,
            ),
            pageins: self.pageins.saturating_sub(earlier.pageins),
            disk_read_bytes: self.disk_read_bytes.saturating_sub(earlier.disk_read_bytes),
        }
    }
}

fn signed_gauge_delta(later: u64, earlier: u64) -> i64 {
    let diff = i128::from(later) - i128::from(earlier);
    diff.clamp(i128::from(i64::MIN), i128::from(i64::MAX)) as i64
}

#[cfg(any(target_os = "macos", target_os = "linux"))]
pub(super) fn capture_rusage(who: libc::c_int) -> Option<ThreadResourceSnapshot> {
    let mut usage = std::mem::MaybeUninit::<libc::rusage>::zeroed();
    // SAFETY: `getrusage` initializes `usage` when it returns 0.
    if unsafe { libc::getrusage(who, usage.as_mut_ptr()) } != 0 {
        return None;
    }
    // SAFETY: initialized by the successful `getrusage` call above.
    let usage = unsafe { usage.assume_init() };
    Some(ThreadResourceSnapshot {
        user_ns: timeval_to_ns(usage.ru_utime),
        system_ns: timeval_to_ns(usage.ru_stime),
        minor_faults: non_neg_u64(usage.ru_minflt),
        major_faults: non_neg_u64(usage.ru_majflt),
        voluntary_ctx_switches: non_neg_u64(usage.ru_nvcsw),
        involuntary_ctx_switches: non_neg_u64(usage.ru_nivcsw),
        ..ThreadResourceSnapshot::default()
    })
}

#[cfg(any(target_os = "macos", target_os = "linux"))]
fn timeval_to_ns(tv: libc::timeval) -> u64 {
    let secs = non_neg_u64(tv.tv_sec).saturating_mul(1_000_000_000);
    let usecs = non_neg_u64(tv.tv_usec).saturating_mul(1_000);
    secs.saturating_add(usecs)
}

#[cfg(any(target_os = "macos", target_os = "linux"))]
fn non_neg_u64<T>(value: T) -> u64
where
    u64: TryFrom<T>,
{
    u64::try_from(value).unwrap_or(0)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn delta_preserves_negative_memory_deltas_and_clamps_extremes() {
        let earlier = ThreadResourceSnapshot {
            resident_bytes: 10_000,
            footprint_bytes: u64::MAX,
            ..ThreadResourceSnapshot::default()
        };
        let later = ThreadResourceSnapshot {
            resident_bytes: 4_000,
            footprint_bytes: 0,
            ..ThreadResourceSnapshot::default()
        };
        let delta = later.delta(&earlier);
        assert_eq!(delta.resident_bytes_delta, -6_000);
        assert_eq!(delta.footprint_bytes_delta, i64::MIN);

        let rev = earlier.delta(&later);
        assert_eq!(rev.resident_bytes_delta, 6_000);
        assert_eq!(rev.footprint_bytes_delta, i64::MAX);
    }

    #[cfg(any(target_os = "macos", target_os = "linux", target_os = "windows"))]
    #[test]
    fn snapshot_and_delta_observe_minor_faults_for_fresh_buffer() {
        let before = ThreadResourceSnapshot::capture().expect("initial snapshot");
        let mut buf = vec![0_u8; 2 * 1024 * 1024];
        for offset in (0..buf.len()).step_by(4096) {
            buf[offset] = 1;
        }
        std::hint::black_box(&buf);

        let after = ThreadResourceSnapshot::capture().expect("after snapshot");
        let delta = after.delta(&before);
        assert!(delta.minor_faults > 0);
        assert!(after.resident_bytes > 0);
        assert!(after.user_ns >= before.user_ns);
        assert!(after.system_ns >= before.system_ns);
    }
}
