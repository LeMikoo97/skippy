//! macOS `kperf.framework` dynamic `kpc` fixed hardware PMU counter session.

use std::{
    ffi::{CStr, c_int, c_void},
    sync::{Mutex, OnceLock},
};

use super::{PmuBackend, PmuSnapshot};

pub(super) const BACKEND: PmuBackend = PmuBackend::MacosKperf;

const KPERF_PATH: &CStr = c"/System/Library/PrivateFrameworks/kperf.framework/kperf";
const KPC_CLASS_FIXED_MASK: u32 = 1 << 0;
const MAX_KPC_COUNTERS: usize = 256;

type FnGetCounting = unsafe extern "C" fn() -> u32;
type FnSetCounting = unsafe extern "C" fn(u32) -> c_int;
type FnGetCounterCount = unsafe extern "C" fn(u32) -> u32;
type FnGetThreadCounters = unsafe extern "C" fn(u32, u32, *mut u64) -> c_int;
type FnForceAllCtrsGet = unsafe extern "C" fn(*mut c_int) -> c_int;
type FnForceAllCtrsSet = unsafe extern "C" fn(c_int) -> c_int;

#[derive(Clone, Copy)]
struct KpcApi {
    get_counting: FnGetCounting,
    set_counting: FnSetCounting,
    get_thread_counting: FnGetCounting,
    set_thread_counting: FnSetCounting,
    get_counter_count: FnGetCounterCount,
    get_thread_counters: FnGetThreadCounters,
    force_all_ctrs_get: FnForceAllCtrsGet,
    force_all_ctrs_set: FnForceAllCtrsSet,
}

impl KpcApi {
    /// Resolve a `kperf.framework` function pointer by symbol name.
    ///
    /// # Safety
    /// `handle` must be an open `dlopen` handle and `T` must match the exact C
    /// ABI signature of `symbol`.
    unsafe fn symbol<T: Copy>(handle: *mut c_void, symbol: &CStr) -> Option<T> {
        // SAFETY: `handle` is an open `dlopen` handle and `symbol` is NUL-terminated.
        let ptr = unsafe { libc::dlsym(handle, symbol.as_ptr()) };
        if ptr.is_null() {
            return None;
        }
        // SAFETY: caller guarantees `T` matches the symbol's C function pointer ABI.
        Some(unsafe { std::mem::transmute_copy::<*mut c_void, T>(&ptr) })
    }

    fn load(handle: *mut c_void) -> Option<Self> {
        // SAFETY: each signature matches Apple's private `kpc` C API.
        unsafe {
            Some(Self {
                get_counting: Self::symbol(handle, c"kpc_get_counting")?,
                set_counting: Self::symbol(handle, c"kpc_set_counting")?,
                get_thread_counting: Self::symbol(handle, c"kpc_get_thread_counting")?,
                set_thread_counting: Self::symbol(handle, c"kpc_set_thread_counting")?,
                get_counter_count: Self::symbol(handle, c"kpc_get_counter_count")?,
                get_thread_counters: Self::symbol(handle, c"kpc_get_thread_counters")?,
                force_all_ctrs_get: Self::symbol(handle, c"kpc_force_all_ctrs_get")?,
                force_all_ctrs_set: Self::symbol(handle, c"kpc_force_all_ctrs_set")?,
            })
        }
    }
}

static KPC_API: OnceLock<Result<KpcApi, &'static str>> = OnceLock::new();

fn load_kpc_api() -> Result<KpcApi, &'static str> {
    *KPC_API.get_or_init(|| {
        // SAFETY: `KPERF_PATH` is a static NUL-terminated path; handle stays loaded
        // for the lifetime of the process so cached function pointers stay valid.
        let handle = unsafe { libc::dlopen(KPERF_PATH.as_ptr(), libc::RTLD_LAZY) };
        if handle.is_null() {
            return Err("kperf.framework could not be loaded");
        }
        match KpcApi::load(handle) {
            Some(api) => Ok(api),
            None => {
                // SAFETY: `handle` was opened via `dlopen` and no symbols were cached.
                unsafe {
                    libc::dlclose(handle);
                }
                Err("kperf.framework missing expected kpc symbols")
            }
        }
    })
}

struct KpcState {
    active_sessions: usize,
    prev_counting: u32,
    prev_thread_counting: u32,
    prev_forced: c_int,
    fixed_count: usize,
    readout_count: usize,
}

impl KpcState {
    const fn new() -> Self {
        Self {
            active_sessions: 0,
            prev_counting: 0,
            prev_thread_counting: 0,
            prev_forced: 0,
            fixed_count: 0,
            readout_count: 0,
        }
    }
}

static KPC_STATE: Mutex<KpcState> = Mutex::new(KpcState::new());

struct KpcGuard {
    api: KpcApi,
}

impl Drop for KpcGuard {
    fn drop(&mut self) {
        let mut state = KPC_STATE.lock().unwrap_or_else(|e| e.into_inner());
        state.active_sessions = state.active_sessions.saturating_sub(1);
        if state.active_sessions == 0 {
            // SAFETY: last active session restores prior kernel-global PMU state.
            unsafe {
                (self.api.set_thread_counting)(state.prev_thread_counting);
                (self.api.set_counting)(state.prev_counting);
                (self.api.force_all_ctrs_set)(state.prev_forced);
            }
        }
    }
}

pub(super) struct PlatformPmuSession {
    guard: KpcGuard,
    fixed_count: usize,
    start_counters: Vec<u64>,
}

impl PlatformPmuSession {
    pub(super) fn start() -> Result<Self, String> {
        let api = load_kpc_api().map_err(str::to_string)?;
        let (guard, fixed_count, readout_count) = acquire_kpc_session(api)?;
        let start_counters = read_thread_counters(&guard.api, readout_count)?;
        Ok(Self {
            guard,
            fixed_count,
            start_counters,
        })
    }

    pub(super) fn finish(self) -> PmuSnapshot {
        let count = self.start_counters.len();
        let Ok(end_counters) = read_thread_counters(&self.guard.api, count) else {
            return PmuSnapshot::unavailable(BACKEND, kpc_error("kpc_get_thread_counters"));
        };
        let Some((cycles, instructions)) = extract_cycles_instructions(
            &self.start_counters[..self.fixed_count],
            &end_counters[..self.fixed_count],
        ) else {
            return PmuSnapshot::unavailable(
                BACKEND,
                "fixed kpc counter layout unsupported on this architecture",
            );
        };
        let ipc = (cycles > 0).then(|| instructions as f64 / cycles as f64);
        PmuSnapshot {
            backend: BACKEND,
            available: true,
            llc_loads: None,
            llc_load_misses: None,
            llc_miss_rate_pct: None,
            instructions: Some(instructions),
            cycles: Some(cycles),
            ipc,
            note: None,
        }
    }
}

fn acquire_kpc_session(api: KpcApi) -> Result<(KpcGuard, usize, usize), String> {
    let mut state = KPC_STATE.lock().unwrap_or_else(|e| e.into_inner());
    if state.active_sessions == 0 {
        // SAFETY: queries fixed counter class width and current kernel-global PMU config.
        let (fixed_count, prev_counting, prev_thread_counting, prev_forced) = unsafe {
            let mut forced: c_int = 0;
            let prev_forced = if (api.force_all_ctrs_get)(&mut forced) == 0 {
                forced
            } else {
                0
            };
            (
                (api.get_counter_count)(KPC_CLASS_FIXED_MASK) as usize,
                (api.get_counting)(),
                (api.get_thread_counting)(),
                prev_forced,
            )
        };
        if fixed_count < 2 {
            return Err(format!("unexpected fixed kpc counter count: {fixed_count}"));
        }

        let enabled_mask = prev_thread_counting | KPC_CLASS_FIXED_MASK;
        // SAFETY: queries total thread readout slots for `enabled_mask`; fixed counters occupy
        // `[0..fixed_count]`.
        let readout_count = unsafe { (api.get_counter_count)(enabled_mask) as usize };
        if readout_count < fixed_count || readout_count > MAX_KPC_COUNTERS {
            return Err(format!(
                "unexpected kpc thread counter count: {readout_count} (fixed: {fixed_count})"
            ));
        }

        // SAFETY: mutates kernel-global PMU enablement under `KPC_STATE`, rolling back
        // immediately on partial failure.
        unsafe {
            if (api.force_all_ctrs_set)(1) != 0 {
                return Err(kpc_error("kpc_force_all_ctrs_set"));
            }
            if (api.set_counting)(prev_counting | KPC_CLASS_FIXED_MASK) != 0 {
                (api.force_all_ctrs_set)(prev_forced);
                return Err(kpc_error("kpc_set_counting"));
            }
            if (api.set_thread_counting)(enabled_mask) != 0 {
                (api.set_counting)(prev_counting);
                (api.force_all_ctrs_set)(prev_forced);
                return Err(kpc_error("kpc_set_thread_counting"));
            }
        }

        state.prev_counting = prev_counting;
        state.prev_thread_counting = prev_thread_counting;
        state.prev_forced = prev_forced;
        state.fixed_count = fixed_count;
        state.readout_count = readout_count;
    }

    state.active_sessions = state
        .active_sessions
        .checked_add(1)
        .ok_or_else(|| "kpc active session count overflow".to_string())?;
    Ok((KpcGuard { api }, state.fixed_count, state.readout_count))
}

fn read_thread_counters(api: &KpcApi, count: usize) -> Result<Vec<u64>, String> {
    let mut buf = vec![0_u64; count];
    // SAFETY: `buf` has length `count`, matching `kpc_get_counter_count(enabled_mask)`.
    let status = unsafe { (api.get_thread_counters)(0, count as u32, buf.as_mut_ptr()) };
    if status != 0 {
        return Err(kpc_error("kpc_get_thread_counters"));
    }
    Ok(buf)
}

fn extract_cycles_instructions(start: &[u64], end: &[u64]) -> Option<(u64, u64)> {
    #[cfg(target_arch = "aarch64")]
    {
        let cycles = end.first()?.saturating_sub(*start.first()?);
        let instructions = end.get(1)?.saturating_sub(*start.get(1)?);
        Some((cycles, instructions))
    }
    #[cfg(target_arch = "x86_64")]
    {
        let instructions = end.first()?.saturating_sub(*start.first()?);
        let cycles = end.get(1)?.saturating_sub(*start.get(1)?);
        Some((cycles, instructions))
    }
    #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
    {
        let _ = (start, end);
        None
    }
}

fn kpc_error(op: &str) -> String {
    let err = std::io::Error::last_os_error();
    format!("{op} failed ({err}); requires root or Apple PMU entitlement")
}
