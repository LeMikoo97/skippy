//! Linux grouped, time-scaled `perf_event_open` hardware PMU session.
//!
//! Counters are opened for the calling thread (`pid = 0, cpu = -1`) with
//! `PERF_ATTR_INHERIT`, so measurements cover the calling thread and any child
//! threads spawned while the session is active (excluding kernel and
//! hypervisor time). Sessions must start and finish on the same thread.

use std::mem::size_of;

use super::{PmuBackend, PmuSnapshot};

pub(super) const BACKEND: PmuBackend = PmuBackend::LinuxPerfEvent;

const PERF_TYPE_HARDWARE: u32 = 0;
const PERF_TYPE_HW_CACHE: u32 = 3;

const PERF_COUNT_HW_CPU_CYCLES: u64 = 0;
const PERF_COUNT_HW_INSTRUCTIONS: u64 = 1;

const PERF_COUNT_HW_CACHE_LL: u64 = 2;
const PERF_COUNT_HW_CACHE_OP_READ: u64 = 0;
const PERF_COUNT_HW_CACHE_RESULT_ACCESS: u64 = 0;
const PERF_COUNT_HW_CACHE_RESULT_MISS: u64 = 1;

const PERF_FORMAT_TOTAL_TIME_ENABLED: u64 = 1 << 0;
const PERF_FORMAT_TOTAL_TIME_RUNNING: u64 = 1 << 1;

const ATTR_DISABLED: u64 = 1 << 0;
const ATTR_INHERIT: u64 = 1 << 1;
const ATTR_EXCLUDE_KERNEL: u64 = 1 << 5;
const ATTR_EXCLUDE_HV: u64 = 1 << 6;

const PERF_FLAG_FD_CLOEXEC: libc::c_ulong = 0x8;

const PERF_EVENT_IOC_ENABLE: libc::Ioctl = 0x2400;
const PERF_EVENT_IOC_DISABLE: libc::Ioctl = 0x2401;
const PERF_EVENT_IOC_RESET: libc::Ioctl = 0x2403;
const PERF_IOC_FLAG_NONE: libc::c_ulong = 0;
const PERF_IOC_FLAG_GROUP: libc::c_ulong = 1;

#[allow(dead_code)]
#[repr(C)]
#[derive(Default)]
struct PerfEventAttr {
    type_: u32,
    size: u32,
    config: u64,
    sample_period_or_freq: u64,
    sample_type: u64,
    read_format: u64,
    flags: u64,
    wakeup_events_or_watermark: u32,
    bp_type: u32,
    config1: u64,
    config2: u64,
    branch_sample_type: u64,
    sample_regs_user: u64,
    sample_stack_user: u32,
    clockid: i32,
    sample_regs_intr: u64,
    aux_watermark: u32,
    sample_max_stack: u16,
    reserved_2: u16,
    aux_sample_size: u32,
    reserved_3: u32,
    sig_data: u64,
    config3: u64,
}

struct PerfFd(libc::c_int);

impl Drop for PerfFd {
    fn drop(&mut self) {
        if self.0 >= 0 {
            // SAFETY: `self.0` is an owned file descriptor returned by `perf_event_open`.
            unsafe {
                libc::close(self.0);
            }
        }
    }
}

struct CounterFd {
    fd: PerfFd,
    grouped: bool,
}

pub(super) struct PlatformPmuSession {
    leader: PerfFd,
    instructions: Option<CounterFd>,
    llc_loads: Option<CounterFd>,
    llc_load_misses: Option<CounterFd>,
}

impl PlatformPmuSession {
    pub(super) fn start() -> Result<Self, String> {
        let leader =
            open_event(PERF_TYPE_HARDWARE, PERF_COUNT_HW_CPU_CYCLES, -1, true).map_err(|err| {
                format!(
                    "perf_event_open failed: {}",
                    std::io::Error::from_raw_os_error(err)
                )
            })?;

        let instructions =
            open_optional_sibling(leader.0, PERF_TYPE_HARDWARE, PERF_COUNT_HW_INSTRUCTIONS);
        let llc_loads = open_optional_sibling(
            leader.0,
            PERF_TYPE_HW_CACHE,
            cache_config(
                PERF_COUNT_HW_CACHE_LL,
                PERF_COUNT_HW_CACHE_OP_READ,
                PERF_COUNT_HW_CACHE_RESULT_ACCESS,
            ),
        );
        let llc_load_misses = open_optional_sibling(
            leader.0,
            PERF_TYPE_HW_CACHE,
            cache_config(
                PERF_COUNT_HW_CACHE_LL,
                PERF_COUNT_HW_CACHE_OP_READ,
                PERF_COUNT_HW_CACHE_RESULT_MISS,
            ),
        );

        let session = Self {
            leader,
            instructions,
            llc_loads,
            llc_load_misses,
        };
        session.control_all(PERF_EVENT_IOC_RESET, "RESET")?;
        session.control_all(PERF_EVENT_IOC_ENABLE, "ENABLE")?;
        Ok(session)
    }

    pub(super) fn finish(self) -> PmuSnapshot {
        if let Err(note) = self.control_all(PERF_EVENT_IOC_DISABLE, "DISABLE") {
            return PmuSnapshot::unavailable(BACKEND, note);
        }

        let cycles = read_scaled(&self.leader);
        let instructions = self.instructions.as_ref().and_then(|c| read_scaled(&c.fd));
        let (Some(cycles), Some(instructions)) = (cycles, instructions) else {
            return PmuSnapshot::unavailable(
                BACKEND,
                "perf_event_open failed to read cycles or instructions counters",
            );
        };
        let llc_loads = self.llc_loads.as_ref().and_then(|c| read_scaled(&c.fd));
        let llc_load_misses = self
            .llc_load_misses
            .as_ref()
            .and_then(|c| read_scaled(&c.fd));

        let ipc = (cycles > 0).then(|| instructions as f64 / cycles as f64);
        let llc_miss_rate_pct = match (llc_load_misses, llc_loads) {
            (Some(misses), Some(loads)) if loads > 0 => {
                Some((misses as f64 / loads as f64) * 100.0)
            }
            _ => None,
        };

        PmuSnapshot {
            backend: BACKEND,
            available: true,
            llc_loads,
            llc_load_misses,
            llc_miss_rate_pct,
            instructions: Some(instructions),
            cycles: Some(cycles),
            ipc,
            note: None,
        }
    }

    fn control_all(&self, request: libc::Ioctl, op: &str) -> Result<(), String> {
        // SAFETY: `self.leader.0` is a valid perf_event fd; passing `PERF_IOC_FLAG_GROUP`
        // as `c_ulong` matches the kernel's `unsigned long` ioctl argument.
        if unsafe { libc::ioctl(self.leader.0, request, PERF_IOC_FLAG_GROUP) } != 0 {
            return Err(format!(
                "perf_event ioctl {op} failed on group leader: {}",
                std::io::Error::last_os_error()
            ));
        }
        for counter in [&self.instructions, &self.llc_loads, &self.llc_load_misses]
            .into_iter()
            .flatten()
        {
            if !counter.grouped {
                // SAFETY: `counter.fd.0` is a valid ungrouped perf_event fd.
                if unsafe { libc::ioctl(counter.fd.0, request, PERF_IOC_FLAG_NONE) } != 0 {
                    return Err(format!(
                        "perf_event ioctl {op} failed on counter: {}",
                        std::io::Error::last_os_error()
                    ));
                }
            }
        }
        Ok(())
    }
}

const fn cache_config(cache: u64, op: u64, result: u64) -> u64 {
    cache | (op << 8) | (result << 16)
}

fn open_optional_sibling(leader_fd: libc::c_int, type_: u32, config: u64) -> Option<CounterFd> {
    if let Ok(fd) = open_event(type_, config, leader_fd, false) {
        return Some(CounterFd { fd, grouped: true });
    }
    open_event(type_, config, -1, true)
        .ok()
        .map(|fd| CounterFd { fd, grouped: false })
}

fn open_event(
    type_: u32,
    config: u64,
    group_fd: libc::c_int,
    disabled: bool,
) -> Result<PerfFd, i32> {
    let mut flags = ATTR_INHERIT | ATTR_EXCLUDE_KERNEL | ATTR_EXCLUDE_HV;
    if disabled {
        flags |= ATTR_DISABLED;
    }
    let attr = PerfEventAttr {
        type_,
        size: size_of::<PerfEventAttr>() as u32,
        config,
        read_format: PERF_FORMAT_TOTAL_TIME_ENABLED | PERF_FORMAT_TOTAL_TIME_RUNNING,
        flags,
        ..PerfEventAttr::default()
    };
    let pid: libc::pid_t = 0;
    let cpu: libc::c_int = -1;
    // SAFETY: `attr` is initialized and valid for the duration of `perf_event_open`.
    let fd = unsafe {
        libc::syscall(
            libc::SYS_perf_event_open,
            &raw const attr,
            pid,
            cpu,
            group_fd,
            PERF_FLAG_FD_CLOEXEC,
        )
    };
    if fd < 0 {
        return Err(std::io::Error::last_os_error()
            .raw_os_error()
            .unwrap_or(libc::EINVAL));
    }
    Ok(PerfFd(fd as libc::c_int))
}

fn read_scaled(fd: &PerfFd) -> Option<u64> {
    let mut buf = [0_u64; 3];
    let byte_len = size_of::<[u64; 3]>();
    // SAFETY: `buf` is 24 bytes matching `[value, time_enabled, time_running]`.
    let read_bytes = unsafe { libc::read(fd.0, buf.as_mut_ptr().cast(), byte_len) };
    if read_bytes != byte_len as isize {
        return None;
    }
    let [raw, enabled, running] = buf;
    if enabled > 0 && running == 0 {
        return None;
    }
    if running == 0 || enabled == running {
        return Some(raw);
    }
    let scaled = (u128::from(raw) * u128::from(enabled)) / u128::from(running);
    u64::try_from(scaled).ok()
}
