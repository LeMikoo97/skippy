use std::num::NonZeroUsize;

use super::metrics::LatencySummary;

/// Opaque monotonic hardware tick count captured without heap allocation.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) struct Ticks(u64);

#[derive(Clone, Copy, Debug)]
pub(crate) struct MonotonicClock {
    #[cfg(target_os = "macos")]
    numer: u64,
    #[cfg(target_os = "macos")]
    denom: u64,
    #[cfg(not(any(target_os = "macos", target_os = "linux")))]
    origin: std::time::Instant,
}

#[cfg(target_os = "macos")]
#[repr(C)]
struct MachTimebaseInfo {
    numer: u32,
    denom: u32,
}

#[cfg(target_os = "macos")]
unsafe extern "C" {
    fn mach_absolute_time() -> u64;
    fn mach_timebase_info(info: *mut MachTimebaseInfo) -> i32;
}

impl MonotonicClock {
    pub(crate) fn new() -> Self {
        #[cfg(target_os = "macos")]
        {
            let mut info = MachTimebaseInfo { numer: 1, denom: 1 };
            // SAFETY: `info` is a valid aligned out-pointer for Darwin's timebase query.
            let rc = unsafe { mach_timebase_info(&mut info) };
            let (numer, denom) = if rc == 0 && info.denom != 0 {
                (u64::from(info.numer), u64::from(info.denom))
            } else {
                (1, 1)
            };
            Self { numer, denom }
        }
        #[cfg(target_os = "linux")]
        {
            Self {}
        }
        #[cfg(not(any(target_os = "macos", target_os = "linux")))]
        {
            Self {
                origin: std::time::Instant::now(),
            }
        }
    }

    #[inline(always)]
    pub(crate) fn now(&self) -> Ticks {
        #[cfg(target_os = "macos")]
        {
            // SAFETY: `mach_absolute_time` is lock-free and reads the architectural timer.
            Ticks(unsafe { mach_absolute_time() })
        }
        #[cfg(target_os = "linux")]
        {
            let mut ts = libc::timespec {
                tv_sec: 0,
                tv_nsec: 0,
            };
            // SAFETY: `ts` is a valid out-pointer; `CLOCK_MONOTONIC_RAW` is vDSO-backed.
            unsafe {
                libc::clock_gettime(libc::CLOCK_MONOTONIC_RAW, &mut ts);
            }
            let secs = u64::try_from(ts.tv_sec).unwrap_or(0);
            let nsecs = u64::try_from(ts.tv_nsec).unwrap_or(0);
            Ticks(secs.saturating_mul(1_000_000_000).saturating_add(nsecs))
        }
        #[cfg(not(any(target_os = "macos", target_os = "linux")))]
        {
            let ns = self.origin.elapsed().as_nanos();
            Ticks(u64::try_from(ns).unwrap_or(u64::MAX))
        }
    }

    #[inline(always)]
    pub(crate) fn delta_ns(&self, start: Ticks, end: Ticks) -> u64 {
        let raw = end.0.saturating_sub(start.0);
        #[cfg(target_os = "macos")]
        {
            let scaled = (u128::from(raw) * u128::from(self.numer)) / u128::from(self.denom);
            u64::try_from(scaled).unwrap_or(u64::MAX)
        }
        #[cfg(not(target_os = "macos"))]
        {
            raw
        }
    }
}

/// Pre-allocated ring buffer for hot-path latency recording with zero heap
/// traffic during measurement.
pub(crate) struct SampleRing {
    samples: Box<[u64]>,
    cursor: usize,
    recorded: usize,
}

impl SampleRing {
    pub(crate) fn new(capacity: NonZeroUsize) -> Self {
        Self {
            samples: vec![0u64; capacity.get()].into_boxed_slice(),
            cursor: 0,
            recorded: 0,
        }
    }

    #[inline(always)]
    pub(crate) fn record(&mut self, duration_ns: u64) {
        self.samples[self.cursor] = duration_ns;
        self.cursor += 1;
        if self.cursor == self.samples.len() {
            self.cursor = 0;
        }
        self.recorded = self.recorded.saturating_add(1);
    }

    pub(crate) fn reset(&mut self) {
        self.cursor = 0;
        self.recorded = 0;
    }

    pub(crate) fn len(&self) -> usize {
        self.recorded.min(self.samples.len())
    }

    pub(crate) fn as_ordered_vec(&self) -> Vec<u64> {
        let count = self.len();
        if count == 0 {
            return Vec::new();
        }
        if self.recorded <= self.samples.len() {
            return self.samples[..count].to_vec();
        }
        let mut ordered = Vec::with_capacity(count);
        ordered.extend_from_slice(&self.samples[self.cursor..]);
        ordered.extend_from_slice(&self.samples[..self.cursor]);
        ordered
    }

    pub(crate) fn summarize(&self, wall_ns: u64, total_ops: u64) -> LatencySummary {
        let mut sorted = self.as_ordered_vec();
        summarize_sorted(&mut sorted, wall_ns, total_ops)
    }
}

pub(crate) fn summarize_slice(samples: &[u64], wall_ns: u64, total_ops: u64) -> LatencySummary {
    let mut sorted = samples.to_vec();
    summarize_sorted(&mut sorted, wall_ns, total_ops)
}

fn summarize_sorted(sorted: &mut [u64], wall_ns: u64, total_ops: u64) -> LatencySummary {
    if sorted.is_empty() {
        return LatencySummary::default();
    }
    sorted.sort_unstable();
    let p50_ns = percentile(sorted, 0.50);
    let p99_ns = percentile(sorted, 0.99);
    let p999_ns = percentile(sorted, 0.999);
    let min_ns = sorted[0];
    let max_ns = sorted[sorted.len() - 1];
    let sum: u128 = sorted.iter().map(|&value| u128::from(value)).sum();
    let mean_ns = (sum as f64) / (sorted.len() as f64);
    let p99_p50_ratio = if p50_ns == 0 {
        0.0
    } else {
        (p99_ns as f64) / (p50_ns as f64)
    };
    let wall_secs = (wall_ns.max(1) as f64) / 1_000_000_000.0;
    let throughput_ops_sec = (total_ops as f64) / wall_secs;

    LatencySummary {
        samples: sorted.len(),
        p50_ns,
        p99_ns,
        p999_ns,
        min_ns,
        max_ns,
        mean_ns,
        p99_p50_ratio,
        throughput_ops_sec,
        wall_ns,
    }
}

fn percentile(sorted: &[u64], fraction: f64) -> u64 {
    let len = sorted.len();
    if len == 0 {
        return 0;
    }
    let rank = ((len as f64) * fraction).ceil() as usize;
    let index = rank.saturating_sub(1).min(len - 1);
    sorted[index]
}
