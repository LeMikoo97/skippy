use serde::Serialize;

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize)]
#[serde(rename_all = "kebab-case")]
pub(crate) enum CounterBackend {
    #[cfg(target_os = "linux")]
    LinuxPerfEventOpen,
    #[cfg(target_os = "macos")]
    MacosKpc,
    #[default]
    Unavailable,
}

#[derive(Debug, Clone, Default, Serialize)]
pub(crate) struct HardwareCounterSnapshot {
    pub(crate) backend: CounterBackend,
    pub(crate) available: bool,
    pub(crate) llc_loads: Option<u64>,
    pub(crate) llc_load_misses: Option<u64>,
    pub(crate) llc_miss_rate_pct: Option<f64>,
    pub(crate) instructions: Option<u64>,
    pub(crate) cycles: Option<u64>,
    pub(crate) ipc: Option<f64>,
    pub(crate) effective_bandwidth_gbps: f64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) note: Option<String>,
}

pub(crate) struct HardwareCounterSession {
    inner: PlatformCounters,
}

impl HardwareCounterSession {
    pub(crate) fn start() -> Self {
        Self {
            inner: PlatformCounters::start(),
        }
    }

    pub(crate) fn finish(self, bytes_moved: u64, wall_ns: u64) -> HardwareCounterSnapshot {
        let effective_bandwidth_gbps = (bytes_moved as f64) / (wall_ns.max(1) as f64);
        let mut snapshot = self.inner.finish();
        snapshot.effective_bandwidth_gbps = effective_bandwidth_gbps;
        snapshot.llc_miss_rate_pct = match (snapshot.llc_loads, snapshot.llc_load_misses) {
            (Some(loads), Some(misses)) if loads > 0 => {
                Some((misses as f64) * 100.0 / (loads as f64))
            }
            _ => None,
        };
        snapshot.ipc = match (snapshot.instructions, snapshot.cycles) {
            (Some(inst), Some(cyc)) if cyc > 0 => Some((inst as f64) / (cyc as f64)),
            _ => None,
        };
        snapshot
    }
}

#[cfg(target_os = "linux")]
struct PlatformCounters {
    fds: [Option<i32>; 4],
    note: Option<String>,
}

#[cfg(target_os = "linux")]
impl PlatformCounters {
    fn start() -> Self {
        const PERF_TYPE_HARDWARE: u32 = 0;
        const PERF_TYPE_HW_CACHE: u32 = 3;
        const PERF_COUNT_HW_CPU_CYCLES: u64 = 0;
        const PERF_COUNT_HW_INSTRUCTIONS: u64 = 1;
        const PERF_COUNT_HW_CACHE_LL: u64 = 2;
        const PERF_COUNT_HW_CACHE_OP_READ: u64 = 0;
        const PERF_COUNT_HW_CACHE_RESULT_ACCESS: u64 = 0;
        const PERF_COUNT_HW_CACHE_RESULT_MISS: u64 = 1;

        let llc_loads_cfg = PERF_COUNT_HW_CACHE_LL
            | (PERF_COUNT_HW_CACHE_OP_READ << 8)
            | (PERF_COUNT_HW_CACHE_RESULT_ACCESS << 16);
        let llc_misses_cfg = PERF_COUNT_HW_CACHE_LL
            | (PERF_COUNT_HW_CACHE_OP_READ << 8)
            | (PERF_COUNT_HW_CACHE_RESULT_MISS << 16);

        let configs = [
            (PERF_TYPE_HW_CACHE, llc_loads_cfg),
            (PERF_TYPE_HW_CACHE, llc_misses_cfg),
            (PERF_TYPE_HARDWARE, PERF_COUNT_HW_INSTRUCTIONS),
            (PERF_TYPE_HARDWARE, PERF_COUNT_HW_CPU_CYCLES),
        ];
        let mut fds = [None; 4];
        let mut leader_fd: i32 = -1;
        let mut last_err = None;
        for (slot, (kind, config)) in fds.iter_mut().zip(configs) {
            match open_perf_counter(kind, config, leader_fd) {
                Ok(fd) => {
                    if leader_fd < 0 {
                        leader_fd = fd;
                    }
                    *slot = Some(fd);
                }
                Err(err) => last_err = Some(err),
            }
        }
        let any_open = fds.iter().any(Option::is_some);
        let note = if any_open {
            Some("linux perf_event_open grouped thread counters active (time-scaled)".to_string())
        } else {
            Some(format!(
                "perf_event_open unavailable ({}); run via `just cache-residency-bench-counters` or lower perf_event_paranoid",
                last_err.unwrap_or_else(|| "permission denied".to_string())
            ))
        };
        Self { fds, note }
    }

    fn finish(mut self) -> HardwareCounterSnapshot {
        let values = [
            self.fds[0].take().and_then(read_scaled_and_close_fd),
            self.fds[1].take().and_then(read_scaled_and_close_fd),
            self.fds[2].take().and_then(read_scaled_and_close_fd),
            self.fds[3].take().and_then(read_scaled_and_close_fd),
        ];
        let available = values.iter().any(Option::is_some);
        HardwareCounterSnapshot {
            backend: if available {
                CounterBackend::LinuxPerfEventOpen
            } else {
                CounterBackend::Unavailable
            },
            available,
            llc_loads: values[0],
            llc_load_misses: values[1],
            instructions: values[2],
            cycles: values[3],
            note: self.note.take(),
            ..HardwareCounterSnapshot::default()
        }
    }
}

#[cfg(target_os = "linux")]
impl Drop for PlatformCounters {
    fn drop(&mut self) {
        for fd in self.fds.iter_mut().filter_map(Option::take) {
            // SAFETY: each fd is owned exclusively and taken once.
            unsafe {
                libc::close(fd);
            }
        }
    }
}

#[cfg(target_os = "linux")]
#[repr(C)]
struct PerfEventAttr {
    kind: u32,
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
}

#[cfg(target_os = "linux")]
fn open_perf_counter(kind: u32, config: u64, group_fd: i32) -> Result<i32, String> {
    const PERF_FORMAT_TOTAL_TIME_ENABLED: u64 = 1 << 0;
    const PERF_FORMAT_TOTAL_TIME_RUNNING: u64 = 1 << 1;
    // Flags: inherit (bit 1) | exclude_kernel (bit 5) | exclude_hv (bit 6).
    let flags = (1u64 << 1) | (1u64 << 5) | (1u64 << 6);
    let attr = PerfEventAttr {
        kind,
        size: u32::try_from(size_of::<PerfEventAttr>()).unwrap_or(112),
        config,
        sample_period_or_freq: 0,
        sample_type: 0,
        read_format: PERF_FORMAT_TOTAL_TIME_ENABLED | PERF_FORMAT_TOTAL_TIME_RUNNING,
        flags,
        wakeup_events_or_watermark: 0,
        bp_type: 0,
        config1: 0,
        config2: 0,
        branch_sample_type: 0,
        sample_regs_user: 0,
        sample_stack_user: 0,
        clockid: 0,
        sample_regs_intr: 0,
        aux_watermark: 0,
        sample_max_stack: 0,
        reserved_2: 0,
    };
    // SAFETY: `perf_event_open` reads `attr` for the calling thread (`pid=0, cpu=-1`);
    // flags argument is passed as `libc::c_ulong` for variadic syscall ABI safety.
    let fd = unsafe {
        libc::syscall(
            libc::SYS_perf_event_open,
            &attr as *const PerfEventAttr,
            0 as libc::pid_t,
            -1 as libc::c_int,
            group_fd as libc::c_int,
            0 as libc::c_ulong,
        )
    };
    if fd < 0 {
        return Err(std::io::Error::last_os_error().to_string());
    }
    Ok(fd as i32)
}

#[cfg(target_os = "linux")]
fn read_scaled_and_close_fd(fd: i32) -> Option<u64> {
    let mut words = [0u64; 3];
    // SAFETY: `fd` is a valid perf event fd configured with `TOTAL_TIME_ENABLED | TOTAL_TIME_RUNNING`.
    let n = unsafe {
        libc::read(
            fd,
            words.as_mut_ptr().cast::<libc::c_void>(),
            size_of_val(&words),
        )
    };
    // SAFETY: closing our owned perf fd exactly once.
    unsafe {
        libc::close(fd);
    }
    if n != size_of_val(&words) as isize {
        return None;
    }
    let [raw, enabled, running] = words;
    if running == 0 {
        return Some(0);
    }
    if enabled > running {
        let scaled = (u128::from(raw) * u128::from(enabled)) / u128::from(running);
        return Some(u64::try_from(scaled).unwrap_or(u64::MAX));
    }
    Some(raw)
}

#[cfg(target_os = "macos")]
struct PlatformCounters {
    kpc: Option<MacosKpcGuard>,
    note: Option<String>,
}

#[cfg(target_os = "macos")]
struct MacosKpcGuard {
    lib: *mut libc::c_void,
    set_counting: unsafe extern "C" fn(u32) -> i32,
    set_thread_counting: unsafe extern "C" fn(u32) -> i32,
    force_all_ctrs: unsafe extern "C" fn(i32) -> i32,
    get_thread_counters: unsafe extern "C" fn(u32, u32, *mut u64) -> i32,
    start_cycles: u64,
    start_instructions: u64,
}

#[cfg(target_os = "macos")]
impl Drop for MacosKpcGuard {
    fn drop(&mut self) {
        // SAFETY: restore global/thread PMU counting state and release dlopen handle even on unwind.
        unsafe {
            let _ = (self.set_thread_counting)(0);
            let _ = (self.set_counting)(0);
            let _ = (self.force_all_ctrs)(0);
            libc::dlclose(self.lib);
        }
    }
}

#[cfg(target_os = "macos")]
impl PlatformCounters {
    fn start() -> Self {
        match try_start_macos_kpc() {
            Ok(kpc) => Self {
                kpc: Some(kpc),
                note: Some(
                    "macOS kpc fixed counters active (cycles/instructions); wrap with `just cache-residency-bench-counters` (xctrace) for L2/SLC refill counters"
                        .to_string(),
                ),
            },
            Err(reason) => Self {
                kpc: None,
                note: Some(reason),
            },
        }
    }

    fn finish(self) -> HardwareCounterSnapshot {
        let Some(kpc) = self.kpc else {
            return HardwareCounterSnapshot {
                backend: CounterBackend::Unavailable,
                available: false,
                note: self.note,
                ..HardwareCounterSnapshot::default()
            };
        };
        let mut end = [0u64; 32];
        // SAFETY: `get_thread_counters` was resolved from kperf.framework with matching ABI.
        let rc = unsafe { (kpc.get_thread_counters)(0, end.len() as u32, end.as_mut_ptr()) };
        let (end_cycles, end_instructions) = extract_macos_fixed_counters(&end);
        let cycles = end_cycles.saturating_sub(kpc.start_cycles);
        let instructions = end_instructions.saturating_sub(kpc.start_instructions);
        drop(kpc);
        if rc != 0 {
            return HardwareCounterSnapshot {
                backend: CounterBackend::Unavailable,
                available: false,
                note: Some("kpc_get_thread_counters failed at finish".to_string()),
                ..HardwareCounterSnapshot::default()
            };
        }
        let available = cycles > 0 && instructions > 0;
        HardwareCounterSnapshot {
            backend: if available {
                CounterBackend::MacosKpc
            } else {
                CounterBackend::Unavailable
            },
            available,
            cycles: available.then_some(cycles),
            instructions: available.then_some(instructions),
            note: self.note,
            ..HardwareCounterSnapshot::default()
        }
    }
}

#[cfg(target_os = "macos")]
fn extract_macos_fixed_counters(buf: &[u64; 32]) -> (u64, u64) {
    // Apple Silicon fixed counters report [cycles, instructions]; Intel x86_64
    // reports [instructions, cycles].
    #[cfg(target_arch = "aarch64")]
    {
        (buf[0], buf[1])
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        (buf[1], buf[0])
    }
}

#[cfg(target_os = "macos")]
fn try_start_macos_kpc() -> Result<MacosKpcGuard, String> {
    const KPC_CLASS_FIXED_MASK: u32 = 1 << 0;
    const FALLBACK_NOTE: &str = "Apple Silicon kpc requires root/entitlement; run `just cache-residency-bench-counters` (xctrace CPU Counters) for L2/SLC/IPC hardware counters";

    let path = c"/System/Library/PrivateFrameworks/kperf.framework/kperf";
    // SAFETY: probing standard Darwin private framework dynamically; failure degrades gracefully.
    let lib = unsafe { libc::dlopen(path.as_ptr(), libc::RTLD_LAZY | libc::RTLD_LOCAL) };
    if lib.is_null() {
        return Err(FALLBACK_NOTE.to_string());
    }
    // SAFETY: resolving well-known kperf C symbol names.
    let force_ptr = unsafe { libc::dlsym(lib, c"kpc_force_all_ctrs_set".as_ptr()) };
    let set_cnt_ptr = unsafe { libc::dlsym(lib, c"kpc_set_counting".as_ptr()) };
    let set_thr_ptr = unsafe { libc::dlsym(lib, c"kpc_set_thread_counting".as_ptr()) };
    let get_thr_ptr = unsafe { libc::dlsym(lib, c"kpc_get_thread_counters".as_ptr()) };
    if force_ptr.is_null()
        || set_cnt_ptr.is_null()
        || set_thr_ptr.is_null()
        || get_thr_ptr.is_null()
    {
        // SAFETY: `lib` is non-null from `dlopen`.
        unsafe { libc::dlclose(lib) };
        return Err(FALLBACK_NOTE.to_string());
    }
    // SAFETY: symbol signatures match Apple's kperf C ABI.
    let force_all: unsafe extern "C" fn(i32) -> i32 = unsafe { std::mem::transmute(force_ptr) };
    let set_counting: unsafe extern "C" fn(u32) -> i32 =
        unsafe { std::mem::transmute(set_cnt_ptr) };
    let set_thread: unsafe extern "C" fn(u32) -> i32 = unsafe { std::mem::transmute(set_thr_ptr) };
    let get_thread: unsafe extern "C" fn(u32, u32, *mut u64) -> i32 =
        unsafe { std::mem::transmute(get_thr_ptr) };

    // SAFETY: enabling fixed counters returns non-zero (EPERM) when unprivileged.
    let enabled = unsafe {
        force_all(1) == 0
            && set_counting(KPC_CLASS_FIXED_MASK) == 0
            && set_thread(KPC_CLASS_FIXED_MASK) == 0
    };
    if !enabled {
        // SAFETY: undo any partial enable and release `lib`.
        unsafe {
            let _ = set_thread(0);
            let _ = set_counting(0);
            let _ = force_all(0);
            libc::dlclose(lib);
        }
        return Err(FALLBACK_NOTE.to_string());
    }
    let mut start = [0u64; 32];
    // SAFETY: `start` is valid writable storage for fixed counter readout.
    let rc = unsafe { get_thread(0, start.len() as u32, start.as_mut_ptr()) };
    if rc != 0 {
        // SAFETY: disable counters and release `lib`.
        unsafe {
            let _ = set_thread(0);
            let _ = set_counting(0);
            let _ = force_all(0);
            libc::dlclose(lib);
        }
        return Err(FALLBACK_NOTE.to_string());
    }
    let (start_cycles, start_instructions) = extract_macos_fixed_counters(&start);
    Ok(MacosKpcGuard {
        lib,
        set_counting,
        set_thread_counting: set_thread,
        force_all_ctrs: force_all,
        get_thread_counters: get_thread,
        start_cycles,
        start_instructions,
    })
}

#[cfg(not(any(target_os = "macos", target_os = "linux")))]
struct PlatformCounters;

#[cfg(not(any(target_os = "macos", target_os = "linux")))]
impl PlatformCounters {
    fn start() -> Self {
        Self
    }

    fn finish(self) -> HardwareCounterSnapshot {
        HardwareCounterSnapshot {
            backend: CounterBackend::Unavailable,
            available: false,
            note: Some("hardware counters are not supported on this OS".to_string()),
            ..HardwareCounterSnapshot::default()
        }
    }
}
