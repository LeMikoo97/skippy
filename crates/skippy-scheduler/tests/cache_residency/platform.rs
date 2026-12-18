use std::alloc::{Layout, alloc_zeroed, dealloc};
use std::num::NonZeroUsize;
use std::path::{Path, PathBuf};
use std::ptr::NonNull;
use std::sync::atomic::{AtomicU64, Ordering};

use serde::Serialize;

const FALLBACK_L1D_BYTES: usize = 64 * 1024;
const FALLBACK_L2_BYTES: usize = 4 * 1024 * 1024;
#[cfg(not(any(target_os = "macos", target_os = "linux")))]
const FALLBACK_LLC_BYTES: usize = 8 * 1024 * 1024;
const FALLBACK_CACHE_LINE_BYTES: usize = 64;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "kebab-case")]
pub(crate) enum LlcTierKind {
    #[cfg(any(target_os = "macos", target_os = "linux"))]
    L3,
    #[cfg(target_os = "macos")]
    AppleSharedL2,
    #[cfg(target_os = "linux")]
    L2Fallback,
    EnvOverride,
    #[cfg(not(any(target_os = "macos", target_os = "linux")))]
    Fallback,
}

#[derive(Debug, Clone, Serialize)]
pub(crate) struct CacheTopology {
    pub(crate) cpu_brand: String,
    pub(crate) os: String,
    pub(crate) arch: String,
    pub(crate) logical_cpus: usize,
    pub(crate) cache_line_bytes: usize,
    pub(crate) l1d_bytes: usize,
    pub(crate) l2_bytes: usize,
    pub(crate) llc_bytes: usize,
    pub(crate) llc_tier: LlcTierKind,
}

impl CacheTopology {
    pub(crate) fn detect() -> Self {
        let mut topology = detect_platform_topology();
        if let Some(override_bytes) = env_nonzero_bytes("SKIPPY_BENCH_L3_BYTES") {
            topology.llc_bytes = override_bytes.get();
            topology.llc_tier = LlcTierKind::EnvOverride;
        }
        topology
    }

    pub(crate) fn working_set_for_pct(&self, pct: usize) -> usize {
        let raw = self.llc_bytes.saturating_mul(pct) / 100;
        let granularity = 64 * 1024usize;
        let aligned = (raw / granularity) * granularity;
        aligned.max(4096)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum ThreadRole {
    HotDecode,
    BackgroundSpill(usize),
    ColdStaging,
    Worker(usize),
}

pub(crate) fn apply_thread_placement(role: ThreadRole) {
    #[cfg(target_os = "macos")]
    apply_macos_qos(role);
    #[cfg(target_os = "linux")]
    apply_linux_affinity(role);
    #[cfg(not(any(target_os = "macos", target_os = "linux")))]
    let _ = role;
}

#[cfg(target_os = "macos")]
unsafe extern "C" {
    fn pthread_set_qos_class_self_np(qos_class: u32, relative_priority: i32) -> i32;
}

#[cfg(target_os = "macos")]
fn apply_macos_qos(role: ThreadRole) {
    const QOS_CLASS_USER_INTERACTIVE: u32 = 0x21;
    const QOS_CLASS_UTILITY: u32 = 0x11;
    let qos = match role {
        // Place competing unpaced spill workers at the same P-core QoS tier as
        // the hot decode thread so they contend for shared P-cluster L2/SLC
        // instead of being parked on E-cores by macOS.
        ThreadRole::HotDecode | ThreadRole::BackgroundSpill(_) | ThreadRole::Worker(_) => {
            QOS_CLASS_USER_INTERACTIVE
        }
        ThreadRole::ColdStaging => QOS_CLASS_UTILITY,
    };
    // SAFETY: `pthread_set_qos_class_self_np` only adjusts the calling thread's QoS.
    unsafe {
        let _ = pthread_set_qos_class_self_np(qos, 0);
    }
}

#[cfg(target_os = "linux")]
fn apply_linux_affinity(role: ThreadRole) {
    let cpus = std::thread::available_parallelism()
        .map(NonZeroUsize::get)
        .unwrap_or(1);
    let cpu = match role {
        ThreadRole::HotDecode => 0,
        ThreadRole::BackgroundSpill(idx) => {
            if cpus <= 1 {
                0
            } else {
                1 + (idx % (cpus - 1))
            }
        }
        ThreadRole::ColdStaging => cpus.saturating_sub(1),
        ThreadRole::Worker(index) => index % cpus,
    };
    if cpu >= libc::CPU_SETSIZE as usize {
        return;
    }
    unsafe {
        let mut set: libc::cpu_set_t = std::mem::zeroed();
        libc::CPU_ZERO(&mut set);
        libc::CPU_SET(cpu, &mut set);
        let _ = libc::sched_setaffinity(0, size_of::<libc::cpu_set_t>(), &set);
    }
}

fn env_nonzero_bytes(key: &str) -> Option<NonZeroUsize> {
    let raw = std::env::var(key).ok()?;
    let trimmed = raw.trim();
    let parsed = if let Some(mib) = trimmed
        .strip_suffix("MiB")
        .or_else(|| trimmed.strip_suffix('M'))
    {
        mib.trim()
            .parse::<usize>()
            .ok()
            .and_then(|v| v.checked_shl(20))
    } else if let Some(kib) = trimmed
        .strip_suffix("KiB")
        .or_else(|| trimmed.strip_suffix('K'))
    {
        kib.trim()
            .parse::<usize>()
            .ok()
            .and_then(|v| v.checked_shl(10))
    } else {
        trimmed.parse::<usize>().ok()
    }?;
    NonZeroUsize::new(parsed)
}

fn detect_platform_topology() -> CacheTopology {
    let logical_cpus = std::thread::available_parallelism()
        .map(NonZeroUsize::get)
        .unwrap_or(1);

    #[cfg(target_os = "macos")]
    {
        let cpu_brand = sysctl_string("machdep.cpu.brand_string").unwrap_or_else(|| "apple".into());
        let cache_line_bytes =
            sysctl_usize("hw.cachelinesize").unwrap_or(FALLBACK_CACHE_LINE_BYTES);
        let l1d_bytes = sysctl_usize("hw.perflevel0.l1dcachesize")
            .or_else(|| sysctl_usize("hw.l1dcachesize"))
            .unwrap_or(FALLBACK_L1D_BYTES);
        let l2_bytes = sysctl_usize("hw.perflevel0.l2cachesize")
            .or_else(|| sysctl_usize("hw.l2cachesize"))
            .unwrap_or(FALLBACK_L2_BYTES);
        let l3 = sysctl_usize("hw.l3cachesize").unwrap_or(0);
        let (llc_bytes, llc_tier) = if l3 > 0 {
            (l3, LlcTierKind::L3)
        } else {
            // Apple Silicon omits SLC from sysctl; use P-cluster shared L2
            // unless overridden via SKIPPY_BENCH_L3_BYTES (e.g. `48MiB` for M4 Max SLC).
            (l2_bytes, LlcTierKind::AppleSharedL2)
        };
        CacheTopology {
            cpu_brand,
            os: std::env::consts::OS.to_string(),
            arch: std::env::consts::ARCH.to_string(),
            logical_cpus,
            cache_line_bytes,
            l1d_bytes,
            l2_bytes,
            llc_bytes,
            llc_tier,
        }
    }

    #[cfg(target_os = "linux")]
    {
        let cpu_brand = read_linux_cpu_brand().unwrap_or_else(|| "linux-cpu".into());
        let cache_line_bytes = read_linux_cache_line().unwrap_or(FALLBACK_CACHE_LINE_BYTES);
        let l1d_bytes = read_linux_cache_size(1).unwrap_or(FALLBACK_L1D_BYTES);
        let l2_bytes = read_linux_cache_size(2).unwrap_or(FALLBACK_L2_BYTES);
        let l3 = read_linux_cache_size(3).unwrap_or(0);
        let (llc_bytes, llc_tier) = if l3 > 0 {
            (l3, LlcTierKind::L3)
        } else {
            (l2_bytes, LlcTierKind::L2Fallback)
        };
        CacheTopology {
            cpu_brand,
            os: std::env::consts::OS.to_string(),
            arch: std::env::consts::ARCH.to_string(),
            logical_cpus,
            cache_line_bytes,
            l1d_bytes,
            l2_bytes,
            llc_bytes,
            llc_tier,
        }
    }

    #[cfg(not(any(target_os = "macos", target_os = "linux")))]
    {
        CacheTopology {
            cpu_brand: "unknown".to_string(),
            os: std::env::consts::OS.to_string(),
            arch: std::env::consts::ARCH.to_string(),
            logical_cpus,
            cache_line_bytes: FALLBACK_CACHE_LINE_BYTES,
            l1d_bytes: FALLBACK_L1D_BYTES,
            l2_bytes: FALLBACK_L2_BYTES,
            llc_bytes: FALLBACK_LLC_BYTES,
            llc_tier: LlcTierKind::Fallback,
        }
    }
}

#[cfg(target_os = "macos")]
fn sysctl_usize(name: &str) -> Option<usize> {
    let cname = std::ffi::CString::new(name).ok()?;
    let mut value: u64 = 0;
    let mut size = size_of::<u64>();
    // SAFETY: `cname` is NUL-terminated and `value`/`size` match a u64 sysctl scalar.
    let rc = unsafe {
        libc::sysctlbyname(
            cname.as_ptr(),
            (&mut value as *mut u64).cast::<libc::c_void>(),
            &mut size,
            std::ptr::null_mut(),
            0,
        )
    };
    if rc == 0 && value > 0 {
        usize::try_from(value).ok()
    } else {
        None
    }
}

#[cfg(target_os = "macos")]
fn sysctl_string(name: &str) -> Option<String> {
    let cname = std::ffi::CString::new(name).ok()?;
    let mut size: usize = 0;
    // SAFETY: first call probes buffer length for a string sysctl.
    let rc = unsafe {
        libc::sysctlbyname(
            cname.as_ptr(),
            std::ptr::null_mut(),
            &mut size,
            std::ptr::null_mut(),
            0,
        )
    };
    if rc != 0 || size == 0 {
        return None;
    }
    let mut buf = vec![0u8; size];
    // SAFETY: `buf` has exact length `size` returned by the probe.
    let rc = unsafe {
        libc::sysctlbyname(
            cname.as_ptr(),
            buf.as_mut_ptr().cast::<libc::c_void>(),
            &mut size,
            std::ptr::null_mut(),
            0,
        )
    };
    if rc != 0 {
        return None;
    }
    let nul = buf.iter().position(|&b| b == 0).unwrap_or(buf.len());
    Some(String::from_utf8_lossy(&buf[..nul]).trim().to_string())
}

#[cfg(target_os = "linux")]
fn read_linux_cache_size(level: u8) -> Option<usize> {
    let base = Path::new("/sys/devices/system/cpu/cpu0/cache");
    for idx in 0..8 {
        let dir = base.join(format!("index{idx}"));
        let lvl = std::fs::read_to_string(dir.join("level")).ok()?;
        let kind = std::fs::read_to_string(dir.join("type")).ok()?;
        if lvl.trim().parse::<u8>().ok() == Some(level) && kind.trim() != "Instruction" {
            let raw = std::fs::read_to_string(dir.join("size")).ok()?;
            return parse_linux_cache_size(raw.trim());
        }
    }
    None
}

#[cfg(target_os = "linux")]
fn read_linux_cache_line() -> Option<usize> {
    let raw =
        std::fs::read_to_string("/sys/devices/system/cpu/cpu0/cache/index0/coherency_line_size")
            .ok()?;
    raw.trim().parse::<usize>().ok()
}

#[cfg(target_os = "linux")]
fn read_linux_cpu_brand() -> Option<String> {
    let text = std::fs::read_to_string("/proc/cpuinfo").ok()?;
    text.lines()
        .find(|line| line.starts_with("model name") || line.starts_with("Hardware"))
        .and_then(|line| line.split_once(':'))
        .map(|(_, value)| value.trim().to_string())
}

#[cfg(target_os = "linux")]
fn parse_linux_cache_size(text: &str) -> Option<usize> {
    if let Some(k) = text.strip_suffix('K') {
        return k.parse::<usize>().ok().map(|v| v << 10);
    }
    if let Some(m) = text.strip_suffix('M') {
        return m.parse::<usize>().ok().map(|v| v << 20);
    }
    text.parse::<usize>().ok()
}

pub(crate) fn fill_deterministic_bytes(slice: &mut [u8], seed: u64) {
    let mut state = seed.wrapping_add(1).wrapping_mul(0x9e37_79b9_7f4a_7c15);
    for chunk in slice.as_chunks_mut::<8>().0 {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        *chunk = state.to_le_bytes();
    }
}

pub(crate) fn deterministic_bytes(seed: u64, len: usize) -> Vec<u8> {
    let mut out = vec![0u8; len];
    fill_deterministic_bytes(&mut out, seed);
    out
}

/// Writes a single Sattolo random cycle across every cache line of `buf`:
/// the first 8 bytes of line `i` store the next line index `next[i]`.
/// Traversing the cycle issues true data-dependent loads that hardware stride
/// prefetchers cannot hide, with zero extra pointer-chase memory.
pub(crate) fn encode_pointer_chase_cycle(buf: &mut [u8], cache_line_bytes: usize, seed: u64) {
    let stride = cache_line_bytes.max(64);
    let lines = buf.len() / stride;
    if lines == 0 {
        return;
    }
    let mut perm: Vec<usize> = (0..lines).collect();
    let mut rng = seed.wrapping_add(1).wrapping_mul(0x517c_c1b7_2722_0a95);
    for i in (1..lines).rev() {
        rng ^= rng << 13;
        rng ^= rng >> 7;
        rng ^= rng << 17;
        let j = (rng as usize) % i;
        perm.swap(i, j);
    }
    for (idx, &next_line) in perm.iter().enumerate() {
        let offset = idx * stride;
        buf[offset..offset + 8].copy_from_slice(&(next_line as u64).to_le_bytes());
    }
}

/// Power-of-2 aligned buffer allocated via `std::alloc` with exact `Layout`
/// parity, guaranteeing deterministic low-bit alignment for cache-set aliasing.
pub(crate) struct AlignedArena {
    ptr: NonNull<u8>,
    layout: Layout,
}

// SAFETY: `AlignedArena` owns its heap allocation exclusively; sharing immutable
// slices across worker threads is equivalent to `Arc<[u8]>`.
unsafe impl Send for AlignedArena {}
unsafe impl Sync for AlignedArena {}

impl AlignedArena {
    pub(crate) fn new_zeroed(size: usize, align: usize) -> Self {
        let align = align.max(64).next_power_of_two();
        let size = size.max(align);
        let layout = Layout::from_size_align(size, align).expect("valid aligned arena layout");
        // SAFETY: `layout` has non-zero size and power-of-two alignment.
        let raw = unsafe { alloc_zeroed(layout) };
        let ptr = NonNull::new(raw).expect("aligned arena allocation failed");
        Self { ptr, layout }
    }

    pub(crate) fn as_slice(&self) -> &[u8] {
        // SAFETY: `ptr` points to `layout.size()` initialized bytes for `&self`'s lifetime.
        unsafe { std::slice::from_raw_parts(self.ptr.as_ptr(), self.layout.size()) }
    }

    pub(crate) fn as_mut_slice(&mut self) -> &mut [u8] {
        // SAFETY: `ptr` points to `layout.size()` exclusively owned initialized bytes.
        unsafe { std::slice::from_raw_parts_mut(self.ptr.as_ptr(), self.layout.size()) }
    }

    pub(crate) fn addr(&self) -> usize {
        self.ptr.as_ptr() as usize
    }
}

impl Drop for AlignedArena {
    fn drop(&mut self) {
        // SAFETY: `self.ptr` was allocated with `self.layout` via `alloc_zeroed`.
        unsafe {
            dealloc(self.ptr.as_ptr(), self.layout);
        }
    }
}

pub(crate) struct ScopedTempDir {
    path: PathBuf,
}

static TEMP_SEQ: AtomicU64 = AtomicU64::new(0);

impl ScopedTempDir {
    pub(crate) fn new(prefix: &str) -> Self {
        let seq = TEMP_SEQ.fetch_add(1, Ordering::Relaxed);
        let pid = std::process::id();
        let path = std::env::temp_dir().join(format!("skippy-{prefix}-{pid}-{seq}"));
        let _ = std::fs::remove_dir_all(&path);
        std::fs::create_dir_all(&path).expect("create isolated benchmark temp dir");
        Self { path }
    }

    pub(crate) fn path(&self) -> &Path {
        &self.path
    }
}

impl Drop for ScopedTempDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.path);
    }
}
