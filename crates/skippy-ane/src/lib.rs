//! Apple Neural Engine integration for Skippy workloads.

use std::num::NonZeroUsize;
use std::str::FromStr;
use std::sync::OnceLock;

use serde::{Deserialize, Serialize};

#[cfg(target_os = "macos")]
#[allow(dead_code)]
mod coreml_common;
#[cfg(feature = "conversion")]
#[allow(dead_code)]
mod mil_common;

pub mod dflash;

/// Weight storage representation for Core ML ANE constant tensors.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum WeightQuant {
    #[default]
    Int8PerChannel,
    Lut4PerChannel,
    Int4Blockwise {
        group_size: NonZeroUsize,
    },
}

impl FromStr for WeightQuant {
    type Err = String;

    fn from_str(value: &str) -> Result<Self, Self::Err> {
        match value {
            "int8" | "int8_per_channel" => Ok(Self::Int8PerChannel),
            "lut4" | "lut4_per_channel" => Ok(Self::Lut4PerChannel),
            "q4_32" | "int4_block32" => Ok(Self::Int4Blockwise {
                group_size: NonZeroUsize::new(32).expect("32 is non-zero"),
            }),
            other => Err(format!(
                "unsupported weight quant '{other}' (expected int8, lut4, or q4_32)"
            )),
        }
    }
}

/// Whether DFlash projects logits inside Core ML or emits normalized hidden states
/// (`body_only`) for projection against the already-resident target LM head.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "mode", content = "quant", rename_all = "snake_case")]
pub enum DFlashHeadMode {
    Baked(WeightQuant),
    BodyOnly,
}

impl Default for DFlashHeadMode {
    fn default() -> Self {
        Self::Baked(WeightQuant::Int8PerChannel)
    }
}

/// Separate weight quantisation selection for DFlash draft head and body.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct DFlashQuantConfig {
    #[serde(default)]
    pub head: WeightQuant,
    #[serde(default)]
    pub body: WeightQuant,
}

impl DFlashQuantConfig {
    /// Converts this quantisation pair into a [`DFlashHeadMode`].
    pub const fn head_mode(self, body_only: bool) -> DFlashHeadMode {
        if body_only {
            DFlashHeadMode::BodyOnly
        } else {
            DFlashHeadMode::Baked(self.head)
        }
    }
}

/// Observer for process-wide ANE execution spans (`ane.*`).
pub trait SpanObserver: Send + Sync {
    /// Starts a named span on the calling thread and returns a token for [`SpanObserver::exit`].
    fn enter(&self, name: &'static str) -> u64;
    /// Completes the span started with `token` on the calling thread.
    fn exit(&self, token: u64);
}

static SPAN_OBSERVER: OnceLock<Box<dyn SpanObserver>> = OnceLock::new();

/// Installs the process-wide ANE span observer. The first installation wins.
pub fn set_span_observer(observer: Box<dyn SpanObserver>) -> bool {
    SPAN_OBSERVER.set(observer).is_ok()
}

struct SpanExit<'a> {
    observer: &'a dyn SpanObserver,
    token: u64,
}

impl Drop for SpanExit<'_> {
    fn drop(&mut self) {
        self.observer.exit(self.token);
    }
}

/// Runs `work`, reporting its wall span under `name` when a process observer is installed.
pub fn trace_span<T>(name: &'static str, work: impl FnOnce() -> T) -> T {
    let Some(observer) = SPAN_OBSERVER.get() else {
        return work();
    };
    trace_span_with(observer.as_ref(), name, work)
}

fn trace_span_with<T>(
    observer: &dyn SpanObserver,
    name: &'static str,
    work: impl FnOnce() -> T,
) -> T {
    let token = observer.enter(name);
    let _exit = SpanExit { observer, token };
    work()
}

/// Host Apple Silicon die class relevant to ANE runner pool sizing.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AppleSiliconChipClass {
    SingleDie,
    AppleUltra,
}

impl AppleSiliconChipClass {
    /// Classifies a CPU brand string; only genuine Apple Ultra parts qualify as dual-die.
    pub fn from_brand(brand: &str) -> Self {
        if brand.starts_with("Apple ") && brand.contains("Ultra") {
            Self::AppleUltra
        } else {
            Self::SingleDie
        }
    }

    /// Detects the current host's Apple Silicon chip class via `sysctlbyname`.
    pub fn detect_host() -> Self {
        Self::from_brand(&host_cpu_brand())
    }

    /// Returns the default ANE runner pool capacity for this chip class.
    pub const fn default_pool_capacity(self) -> AneRunnerPoolCapacity {
        match self {
            Self::SingleDie => AneRunnerPoolCapacity::SINGLE,
            Self::AppleUltra => AneRunnerPoolCapacity::ULTRA_DUAL,
        }
    }
}

/// Bounded ANE runner pool capacity in `1..=4`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct AneRunnerPoolCapacity(NonZeroUsize);

impl AneRunnerPoolCapacity {
    pub const MAX: usize = 4;
    pub const SINGLE: Self = Self(NonZeroUsize::new(1).expect("1 is non-zero"));
    pub const ULTRA_DUAL: Self = Self(NonZeroUsize::new(2).expect("2 is non-zero"));

    /// Constructs a bounded runner pool capacity in `1..=MAX`.
    pub const fn try_new(n: usize) -> Option<Self> {
        if n == 0 || n > Self::MAX {
            return None;
        }
        match NonZeroUsize::new(n) {
            Some(nz) => Some(Self(nz)),
            None => None,
        }
    }

    pub const fn get(self) -> usize {
        self.0.get()
    }

    pub const fn as_non_zero(self) -> NonZeroUsize {
        self.0
    }

    pub const fn is_exclusive(self) -> bool {
        self.0.get() == 1
    }

    #[cfg(feature = "ane-scheduler")]
    pub const fn default_concurrency(self) -> ModelConcurrency {
        if self.is_exclusive() {
            ModelConcurrency::Exclusive
        } else {
            ModelConcurrency::Shared
        }
    }
}

impl Default for AneRunnerPoolCapacity {
    fn default() -> Self {
        Self::SINGLE
    }
}

impl Serialize for AneRunnerPoolCapacity {
    fn serialize<S: serde::Serializer>(
        &self,
        serializer: S,
    ) -> std::result::Result<S::Ok, S::Error> {
        self.0.serialize(serializer)
    }
}

impl<'de> Deserialize<'de> for AneRunnerPoolCapacity {
    fn deserialize<D: serde::Deserializer<'de>>(
        deserializer: D,
    ) -> std::result::Result<Self, D::Error> {
        let raw = usize::deserialize(deserializer)?;
        Self::try_new(raw).ok_or_else(|| {
            serde::de::Error::custom(format!(
                "ANE runner pool capacity {raw} out of range 1..={}",
                Self::MAX
            ))
        })
    }
}

/// Optional startup-only env override for ANE runner pool capacity (`1..=4`).
pub const ANE_RUNNER_POOL_CAPACITY_ENV: &str = "SKIPPY_ANE_RUNNER_POOL_CAPACITY";

/// Startup policy for resolving [`AnePoolConfig`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AnePoolPolicy {
    #[default]
    AutoHost,
    Fixed(AneRunnerPoolCapacity),
}

impl AnePoolPolicy {
    /// Strictly parses `SKIPPY_ANE_RUNNER_POOL_CAPACITY` (`1..=MAX`), returning
    /// [`Self::AutoHost`] when unset or empty and `Err` on invalid values such as `"0"`.
    pub fn try_from_env() -> std::result::Result<Self, String> {
        let env_override = std::env::var(ANE_RUNNER_POOL_CAPACITY_ENV).ok();
        Self::try_from_override(env_override.as_deref())
    }

    /// Parses `SKIPPY_ANE_RUNNER_POOL_CAPACITY` once at startup, falling back to `AutoHost`
    /// when absent or invalid (never silently clamping out-of-range values like `"0"`).
    pub fn from_env_or_auto() -> Self {
        let env_override = std::env::var(ANE_RUNNER_POOL_CAPACITY_ENV).ok();
        Self::from_override(env_override.as_deref())
    }

    /// Strictly parses an optional capacity override string (`1..=MAX`).
    /// Returns [`Self::AutoHost`] when absent or blank, and `Err` for non-numeric or
    /// out-of-range values (consistent with [`AneRunnerPoolCapacity`]'s `Deserialize`).
    pub fn try_from_override(raw: Option<&str>) -> std::result::Result<Self, String> {
        let Some(trimmed) = raw.map(str::trim).filter(|s| !s.is_empty()) else {
            return Ok(Self::AutoHost);
        };
        let parsed = trimmed.parse::<usize>().map_err(|_| {
            format!(
                "invalid {ANE_RUNNER_POOL_CAPACITY_ENV}='{trimmed}': expected integer in 1..={}",
                AneRunnerPoolCapacity::MAX
            )
        })?;
        let capacity = AneRunnerPoolCapacity::try_new(parsed).ok_or_else(|| {
            format!(
                "invalid {ANE_RUNNER_POOL_CAPACITY_ENV}='{trimmed}': capacity {parsed} out of range 1..={}",
                AneRunnerPoolCapacity::MAX
            )
        })?;
        Ok(Self::Fixed(capacity))
    }

    /// Parses an optional capacity override string (`1..=MAX`), falling back to
    /// [`Self::AutoHost`] when absent, unparseable, or out of range.
    pub fn from_override(raw: Option<&str>) -> Self {
        Self::try_from_override(raw).unwrap_or(Self::AutoHost)
    }

    pub const fn resolve_for_chip(self, chip: AppleSiliconChipClass) -> AneRunnerPoolCapacity {
        match self {
            Self::AutoHost => chip.default_pool_capacity(),
            Self::Fixed(capacity) => capacity,
        }
    }

    pub fn resolve_for_host(self) -> AneRunnerPoolCapacity {
        match self {
            Self::AutoHost => AppleSiliconChipClass::detect_host().default_pool_capacity(),
            Self::Fixed(capacity) => capacity,
        }
    }
}

/// Configuration for ANE execution runner pools bound to one compiled model.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct AnePoolConfig {
    /// Bounded number of independent Core ML / scratch runners registered in `AnePool`.
    runner_pool_capacity: AneRunnerPoolCapacity,
}

impl AnePoolConfig {
    /// Creates an [`AnePoolConfig`] with the given bounded runner pool capacity.
    pub const fn for_capacity(runner_pool_capacity: AneRunnerPoolCapacity) -> Self {
        Self {
            runner_pool_capacity,
        }
    }

    /// Resolves an [`AnePoolConfig`] from an explicit [`AnePoolPolicy`] against the current host.
    pub fn resolve(policy: AnePoolPolicy) -> Self {
        Self::for_capacity(policy.resolve_for_host())
    }

    /// Resolves an [`AnePoolConfig`] from an [`AnePoolPolicy`] and explicit chip class.
    pub const fn resolve_for_chip(policy: AnePoolPolicy, chip: AppleSiliconChipClass) -> Self {
        Self::for_capacity(policy.resolve_for_chip(chip))
    }

    /// Detects host ANE capacity: `2` runners on Apple Silicon Ultra, `1` otherwise,
    /// with an optional startup-only `SKIPPY_ANE_RUNNER_POOL_CAPACITY` override in `1..=4`.
    pub fn auto_for_host() -> Self {
        Self::resolve(AnePoolPolicy::from_env_or_auto())
    }

    pub const fn runner_pool_capacity(self) -> AneRunnerPoolCapacity {
        self.runner_pool_capacity
    }

    /// Returns `true` when requests must exclude concurrent dispatches of this model.
    pub const fn is_exclusive_model(self) -> bool {
        self.runner_pool_capacity.is_exclusive()
    }

    #[cfg(feature = "ane-scheduler")]
    pub const fn model_concurrency(self) -> ModelConcurrency {
        self.runner_pool_capacity.default_concurrency()
    }
}

#[cfg(target_os = "macos")]
fn host_cpu_brand() -> String {
    unsafe extern "C" {
        fn sysctlbyname(
            name: *const std::ffi::c_char,
            oldp: *mut std::ffi::c_void,
            oldlenp: *mut usize,
            newp: *mut std::ffi::c_void,
            newlen: usize,
        ) -> std::ffi::c_int;
    }
    let mut buf = [0u8; 128];
    let mut len = buf.len();
    // SAFETY: `buf` is valid for `len` bytes and `machdep.cpu.brand_string` is NUL-terminated.
    let rc = unsafe {
        sysctlbyname(
            c"machdep.cpu.brand_string".as_ptr(),
            buf.as_mut_ptr().cast(),
            &mut len,
            std::ptr::null_mut(),
            0,
        )
    };
    if rc != 0 || len == 0 {
        return String::new();
    }
    let end = len.min(buf.len());
    std::str::from_utf8(&buf[..end])
        .unwrap_or("")
        .trim_end_matches('\0')
        .to_owned()
}

#[cfg(not(target_os = "macos"))]
fn host_cpu_brand() -> String {
    String::new()
}

use anyhow::Result;
#[cfg(feature = "ane-scheduler")]
use skippy_ane_scheduler::ane_scheduler::{
    AneAssignment, AneCostUnits, AneModelKey, AnePriority, AneRequest, AneScheduler, AneWorkload,
    FallbackPolicy, ModelConcurrency, ProgramResidency,
};

/// Execution backend selected by `AneScheduler`.
#[cfg(feature = "ane-scheduler")]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DispatchBackend {
    Ane,
    CpuFallback,
}

#[cfg(feature = "ane-scheduler")]
#[allow(dead_code, clippy::too_many_arguments)]
pub(crate) fn dispatch_with_scheduler<T>(
    scheduler: &AneScheduler,
    model_key: AneModelKey,
    priority: AnePriority,
    cost_units: AneCostUnits,
    pool_config: AnePoolConfig,
    fallback_policy: FallbackPolicy,
    program_residency: ProgramResidency,
    output: &mut [f32],
    run_ane: impl FnOnce(&mut [f32]) -> Result<T>,
    run_cpu: impl FnOnce(&mut [f32]) -> Result<T>,
) -> Result<(DispatchBackend, T)> {
    let request = AneRequest::new(model_key, AneWorkload::CoreMlGraph)
        .with_priority(priority)
        .with_units(cost_units)
        .with_model_concurrency(pool_config.model_concurrency())
        .with_fallback_policy(fallback_policy)
        .with_program_residency(program_residency);
    match scheduler.schedule_blocking(request, None)? {
        AneAssignment::Ane(grant) => {
            // Scheduler lock is not held while executing Core ML; run() scopes grant drop.
            Ok((DispatchBackend::Ane, grant.run(|_| run_ane(output))?))
        }
        AneAssignment::CpuFallback => Ok((DispatchBackend::CpuFallback, run_cpu(output)?)),
    }
}

#[cfg(any(test, feature = "ane-scheduler"))]
#[allow(dead_code)]
pub(crate) fn rope_fp16_tables(
    positions: &[i32],
    rotary_width: usize,
    base: f32,
) -> (Vec<u16>, Vec<u16>) {
    use half::f16;

    let half = rotary_width / 2;
    let mut cosine = Vec::with_capacity(positions.len() * rotary_width);
    let mut sine = Vec::with_capacity(positions.len() * rotary_width);
    for &position in positions {
        for axis in 0..rotary_width {
            let exponent = -(((axis % half) * 2) as f32) / rotary_width as f32;
            let angle = position as f32 * base.powf(exponent);
            cosine.push(f16::from_f32(angle.cos()).to_bits());
            sine.push(f16::from_f32(angle.sin()).to_bits());
        }
    }
    (cosine, sine)
}

pub(crate) fn sha256_file(path: &std::path::Path) -> Result<String> {
    use std::io::Read;

    use anyhow::Context;
    use sha2::{Digest, Sha256};

    let mut stream =
        std::fs::File::open(path).with_context(|| format!("open {}", path.display()))?;
    let mut hash = Sha256::new();
    let mut buffer = [0u8; 64 * 1024];
    loop {
        let count = stream.read(&mut buffer)?;
        if count == 0 {
            break;
        }
        hash.update(&buffer[..count]);
    }
    Ok(hex::encode(hash.finalize()))
}

/// Fast structural fingerprint for multi-gigabyte GGUF target weights.
///
/// Hashes total file length, up to the first 4 MiB (GGUF header, metadata KV,
/// and tensor index), and up to the last 64 KiB so opening a 22+ GiB target
/// takes milliseconds instead of hashing the entire weight payload.
pub fn gguf_structural_fingerprint(path: &std::path::Path) -> Result<String> {
    use std::io::{Read, Seek, SeekFrom};

    use anyhow::Context;
    use sha2::{Digest, Sha256};

    const HEAD_BYTES: usize = 4 * 1024 * 1024;
    const TAIL_BYTES: usize = 64 * 1024;

    let mut file = std::fs::File::open(path).with_context(|| format!("open {}", path.display()))?;
    let len = file.metadata()?.len();
    let mut hash = Sha256::new();
    hash.update(len.to_le_bytes());

    let head_len = usize::try_from(len.min(HEAD_BYTES as u64)).unwrap_or(HEAD_BYTES);
    let mut head = vec![0u8; head_len];
    file.read_exact(&mut head)?;
    hash.update(&head);

    if len > HEAD_BYTES as u64 {
        let tail_start = len.saturating_sub(TAIL_BYTES as u64).max(HEAD_BYTES as u64);
        let tail_len = usize::try_from(len - tail_start).unwrap_or(TAIL_BYTES);
        let mut tail = vec![0u8; tail_len];
        file.seek(SeekFrom::Start(tail_start))?;
        file.read_exact(&mut tail)?;
        hash.update(&tail);
    }

    Ok(format!("gguf-fp-v1:{}", hex::encode(hash.finalize())))
}

#[cfg(test)]
mod span_tests {
    use std::sync::{
        Arc, Mutex,
        atomic::{AtomicU64, Ordering},
    };

    use super::*;

    struct Recorder {
        next: AtomicU64,
        events: Mutex<Vec<(&'static str, u64)>>,
    }

    impl SpanObserver for Recorder {
        fn enter(&self, name: &'static str) -> u64 {
            let token = self.next.fetch_add(1, Ordering::Relaxed);
            self.events.lock().unwrap().push((name, token));
            token
        }

        fn exit(&self, token: u64) {
            self.events.lock().unwrap().push(("exit", token));
        }
    }

    #[test]
    fn nested_trace_spans_exit_in_lifo_order_on_early_return() {
        let recorder = Recorder {
            next: AtomicU64::new(1),
            events: Mutex::new(Vec::new()),
        };
        let err: Result<(), &'static str> = trace_span_with(&recorder, "ane.dflash.ingest", || {
            trace_span_with(&recorder, "ane.dflash.host_prep", || Err("boom"))
        });
        assert_eq!(err, Err("boom"));
        assert_eq!(
            *recorder.events.lock().unwrap(),
            vec![
                ("ane.dflash.ingest", 1),
                ("ane.dflash.host_prep", 2),
                ("exit", 2),
                ("exit", 1),
            ]
        );
    }

    #[test]
    fn trace_span_without_observer_runs_closure_directly() {
        let out = trace_span("ane.test.noop", || 42usize);
        assert_eq!(out, 42);
    }

    #[test]
    fn set_span_observer_installs_first_observer_once() {
        let recorder = Arc::new(Recorder {
            next: AtomicU64::new(10),
            events: Mutex::new(Vec::new()),
        });
        struct Shared(Arc<Recorder>);
        impl SpanObserver for Shared {
            fn enter(&self, name: &'static str) -> u64 {
                self.0.enter(name)
            }
            fn exit(&self, token: u64) {
                self.0.exit(token);
            }
        }
        assert!(set_span_observer(Box::new(Shared(Arc::clone(&recorder)))));
        assert!(!set_span_observer(Box::new(Shared(Arc::clone(&recorder)))));
        let value = trace_span("ane.dflash.coreml_predict", || 99);
        assert_eq!(value, 99);
        assert_eq!(
            *recorder.events.lock().unwrap(),
            vec![("ane.dflash.coreml_predict", 10), ("exit", 10)]
        );
    }

    #[test]
    fn ane_runner_pool_capacity_and_chip_defaults() {
        assert_eq!(AneRunnerPoolCapacity::try_new(0), None);
        assert_eq!(AneRunnerPoolCapacity::try_new(5), None);
        assert_eq!(
            AneRunnerPoolCapacity::try_new(1),
            Some(AneRunnerPoolCapacity::SINGLE)
        );
        assert_eq!(
            AneRunnerPoolCapacity::try_new(2),
            Some(AneRunnerPoolCapacity::ULTRA_DUAL)
        );
        assert_eq!(AneRunnerPoolCapacity::try_new(4).map(|c| c.get()), Some(4));
        assert_eq!(
            AneRunnerPoolCapacity::ULTRA_DUAL.as_non_zero(),
            NonZeroUsize::new(2).unwrap()
        );
        assert!(serde_json::from_str::<AneRunnerPoolCapacity>("0").is_err());
        assert!(serde_json::from_str::<AneRunnerPoolCapacity>("5").is_err());
        assert_eq!(
            serde_json::from_str::<AneRunnerPoolCapacity>("2").unwrap(),
            AneRunnerPoolCapacity::ULTRA_DUAL
        );

        for (brand, expected_class, expected_cap) in [
            ("Apple M2 Ultra", AppleSiliconChipClass::AppleUltra, 2),
            ("Apple M3 Ultra", AppleSiliconChipClass::AppleUltra, 2),
            ("Apple M4 Max", AppleSiliconChipClass::SingleDie, 1),
            (
                "Intel(R) Core(TM) Ultra 9",
                AppleSiliconChipClass::SingleDie,
                1,
            ),
            ("", AppleSiliconChipClass::SingleDie, 1),
        ] {
            let class = AppleSiliconChipClass::from_brand(brand);
            assert_eq!(class, expected_class, "brand={brand}");
            assert_eq!(
                class.default_pool_capacity().get(),
                expected_cap,
                "brand={brand}"
            );
        }
    }

    #[test]
    fn ane_pool_config_derives_exclusivity_and_ultra_capacity() {
        for invalid in [Some("0"), Some("5"), Some(" 9 "), Some("invalid")] {
            assert!(
                AnePoolPolicy::try_from_override(invalid).is_err(),
                "override={invalid:?}"
            );
        }
        assert_eq!(
            AnePoolPolicy::try_from_override(None).unwrap(),
            AnePoolPolicy::AutoHost
        );
        assert_eq!(
            AnePoolPolicy::try_from_override(Some("  ")).unwrap(),
            AnePoolPolicy::AutoHost
        );
        assert_eq!(
            AnePoolPolicy::try_from_override(Some(" 4 ")).unwrap(),
            AnePoolPolicy::Fixed(AneRunnerPoolCapacity::try_new(4).unwrap())
        );

        for (brand, env_override, expected_cap) in [
            ("Apple M3 Ultra", None, 2),
            ("Apple M3 Ultra", Some(""), 2),
            ("Apple M3 Ultra", Some("invalid"), 2),
            ("Apple M3 Ultra", Some("0"), 2),
            ("Apple M3 Ultra", Some("1"), 1),
            ("Apple M4 Max", Some("2"), 2),
            ("Apple M4 Max", Some(" 4 "), 4),
            ("Apple M4 Max", Some(" 9 "), 1),
        ] {
            let policy = AnePoolPolicy::from_override(env_override);
            let cfg =
                AnePoolConfig::resolve_for_chip(policy, AppleSiliconChipClass::from_brand(brand));
            assert_eq!(
                cfg.runner_pool_capacity().get(),
                expected_cap,
                "brand={brand}, override={env_override:?}"
            );
        }

        let default_cfg = AnePoolConfig::default();
        assert_eq!(
            default_cfg.runner_pool_capacity(),
            AneRunnerPoolCapacity::SINGLE
        );
        assert!(default_cfg.is_exclusive_model());

        let dual_cfg = AnePoolConfig::for_capacity(AneRunnerPoolCapacity::ULTRA_DUAL);
        assert!(!dual_cfg.is_exclusive_model());

        #[cfg(feature = "ane-scheduler")]
        {
            assert_eq!(
                AneRunnerPoolCapacity::SINGLE.default_concurrency(),
                ModelConcurrency::Exclusive
            );
            assert_eq!(
                AneRunnerPoolCapacity::ULTRA_DUAL.default_concurrency(),
                ModelConcurrency::Shared
            );
            assert_eq!(default_cfg.model_concurrency(), ModelConcurrency::Exclusive);
            assert_eq!(dual_cfg.model_concurrency(), ModelConcurrency::Shared);
        }

        let host_cfg = AnePoolConfig::auto_for_host();
        assert!((1..=AneRunnerPoolCapacity::MAX).contains(&host_cfg.runner_pool_capacity().get()));
    }
}
