//! Typed view of one device offload scheduling tick: dispatches in flight,
//! dispatches waiting for a slot, and concurrency bounds.

use std::collections::HashSet;
use std::fmt;
use std::num::{NonZeroU32, NonZeroU64, NonZeroUsize};
use std::time::Duration;

use crate::device::OffloadDevice;

use super::sources::HostSample;

/// Bounded share in `[0.0, 1.0]`.
#[derive(Clone, Copy, Debug, PartialEq, PartialOrd)]
pub struct OffloadShare(f64);

impl OffloadShare {
    pub fn new(share: f64) -> Option<Self> {
        (0.0..=1.0).contains(&share).then_some(Self(share))
    }

    pub const fn get(self) -> f64 {
        self.0
    }
}

/// Concurrent dispatches permitted in flight across the target device.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct OffloadSlots(NonZeroUsize);

impl OffloadSlots {
    pub const DEFAULT: Self = Self(NonZeroUsize::new(4).unwrap());

    pub const fn new(slots: NonZeroUsize) -> Self {
        Self(slots)
    }

    pub const fn get(self) -> usize {
        self.0.get()
    }
}

/// Stable identity for a compiled model or graph family.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct OffloadModelKey(pub u64);

impl OffloadModelKey {
    /// Deterministic FNV-1a 64-bit key from a model identifier.
    pub fn from_name(name: &str) -> Self {
        const OFFSET: u64 = 0xcbf2_9ce4_8422_2325;
        const PRIME: u64 = 0x0100_0000_01b3;
        let hash = name.as_bytes().iter().fold(OFFSET, |acc, &byte| {
            (acc ^ u64::from(byte)).wrapping_mul(PRIME)
        });
        Self(hash)
    }

    /// Deterministic SHA-256 64-bit key truncated from raw identity bytes.
    pub fn from_bytes(bytes: &[u8]) -> Self {
        use sha2::{Digest, Sha256};

        let digest = Sha256::digest(bytes);
        let prefix: [u8; 8] = digest[..8]
            .try_into()
            .expect("SHA-256 digest must contain at least 8 bytes");
        Self(u64::from_le_bytes(prefix))
    }
}

/// Strictly positive, finite relative work estimate for a device dispatch.
#[derive(Clone, Copy, Debug, PartialEq, PartialOrd)]
pub struct OffloadCostUnits(f64);

impl OffloadCostUnits {
    pub const ONE: Self = Self(1.0);

    pub fn new(units: f64) -> Option<Self> {
        (units.is_finite() && units > 0.0).then_some(Self(units))
    }

    pub const fn get(self) -> f64 {
        self.0
    }
}

/// Relative urgency for waiting dispatches.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum OffloadPriority {
    Background = 0,
    #[default]
    Normal = 1,
    Interactive = 2,
}

/// A dispatch currently occupying a device slot.
pub struct ActiveDispatch<D: OffloadDevice> {
    pub model: OffloadModelKey,
    pub workload: D::Workload,
    pub units: OffloadCostUnits,
    pub elapsed: Duration,
    /// True when the model's runtime handle cannot overlap with another
    /// dispatch for the same model.
    pub exclusive_model: bool,
    pub residency: ResidencyTier,
    pub transfer_bytes: TransferBytes,
}

impl<D: OffloadDevice> Clone for ActiveDispatch<D> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<D: OffloadDevice> Copy for ActiveDispatch<D> {}

impl<D: OffloadDevice> PartialEq for ActiveDispatch<D> {
    fn eq(&self, other: &Self) -> bool {
        self.model == other.model
            && self.workload == other.workload
            && self.units == other.units
            && self.elapsed == other.elapsed
            && self.exclusive_model == other.exclusive_model
            && self.residency == other.residency
            && self.transfer_bytes == other.transfer_bytes
    }
}

impl<D: OffloadDevice> fmt::Debug for ActiveDispatch<D> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ActiveDispatch")
            .field("device", &D::NAME)
            .field("model", &self.model)
            .field("workload", &self.workload)
            .field("units", &self.units)
            .field("elapsed", &self.elapsed)
            .field("exclusive_model", &self.exclusive_model)
            .field("residency", &self.residency)
            .field("transfer_bytes", &self.transfer_bytes)
            .finish()
    }
}

/// A dispatch waiting for a scheduling decision.
pub struct WaitingDispatch<D: OffloadDevice> {
    /// Strictly unique arrival sequence number.
    pub order: u64,
    pub model: OffloadModelKey,
    pub workload: D::Workload,
    pub priority: OffloadPriority,
    pub units: OffloadCostUnits,
    pub waited: Duration,
    pub exclusive_model: bool,
    pub can_fallback: bool,
    pub resident_warm: bool,
    pub residency: ResidencyTier,
    pub transfer_bytes: TransferBytes,
}

impl<D: OffloadDevice> Clone for WaitingDispatch<D> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<D: OffloadDevice> Copy for WaitingDispatch<D> {}

impl<D: OffloadDevice> PartialEq for WaitingDispatch<D> {
    fn eq(&self, other: &Self) -> bool {
        self.order == other.order
            && self.model == other.model
            && self.workload == other.workload
            && self.priority == other.priority
            && self.units == other.units
            && self.waited == other.waited
            && self.exclusive_model == other.exclusive_model
            && self.can_fallback == other.can_fallback
            && self.resident_warm == other.resident_warm
            && self.residency == other.residency
            && self.transfer_bytes == other.transfer_bytes
    }
}

impl<D: OffloadDevice> fmt::Debug for WaitingDispatch<D> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("WaitingDispatch")
            .field("device", &D::NAME)
            .field("order", &self.order)
            .field("model", &self.model)
            .field("workload", &self.workload)
            .field("priority", &self.priority)
            .field("units", &self.units)
            .field("waited", &self.waited)
            .field("exclusive_model", &self.exclusive_model)
            .field("can_fallback", &self.can_fallback)
            .field("resident_warm", &self.resident_warm)
            .field("residency", &self.residency)
            .field("transfer_bytes", &self.transfer_bytes)
            .finish()
    }
}

/// Opaque, non-zero identifier allocated by an offload scheduler for one
/// active anticipatory dispatch hint.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct HintId(NonZeroU64);

impl HintId {
    pub const fn new(id: NonZeroU64) -> Self {
        Self(id)
    }

    pub const fn get(self) -> u64 {
        self.0.get()
    }
}

/// Estimated delay before an anticipated dispatch is submitted.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord)]
pub struct HintEta(Duration);

impl HintEta {
    pub const ZERO: Self = Self(Duration::ZERO);

    pub const fn from_duration(duration: Duration) -> Self {
        Self(duration)
    }

    pub const fn from_millis(millis: u64) -> Self {
        Self(Duration::from_millis(millis))
    }

    pub const fn get(self) -> Duration {
        self.0
    }
}

/// Hard validity window after which an unfulfilled anticipation hint expires.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct HintTtl(Duration);

impl HintTtl {
    pub const DEFAULT: Self = Self(Duration::from_millis(250));

    pub const fn from_millis(millis: NonZeroU32) -> Self {
        Self(Duration::from_millis(millis.get() as u64))
    }

    pub fn new(ttl: Duration) -> Option<Self> {
        (!ttl.is_zero()).then_some(Self(ttl))
    }

    pub const fn get(self) -> Duration {
        self.0
    }
}

/// Advance notice that a caller expects to submit a dispatch soon.
pub struct OffloadHint<D: OffloadDevice> {
    pub model: OffloadModelKey,
    pub workload: D::Workload,
    pub priority: OffloadPriority,
    pub units: OffloadCostUnits,
    pub eta: HintEta,
    pub ttl: HintTtl,
    pub exclusive_model: bool,
    pub resident_warm: bool,
    pub residency: ResidencyTier,
    pub transfer_bytes: TransferBytes,
}

impl<D: OffloadDevice> Clone for OffloadHint<D> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<D: OffloadDevice> Copy for OffloadHint<D> {}

impl<D: OffloadDevice> PartialEq for OffloadHint<D> {
    fn eq(&self, other: &Self) -> bool {
        self.model == other.model
            && self.workload == other.workload
            && self.priority == other.priority
            && self.units == other.units
            && self.eta == other.eta
            && self.ttl == other.ttl
            && self.exclusive_model == other.exclusive_model
            && self.resident_warm == other.resident_warm
            && self.residency == other.residency
            && self.transfer_bytes == other.transfer_bytes
    }
}

impl<D: OffloadDevice> fmt::Debug for OffloadHint<D> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("OffloadHint")
            .field("device", &D::NAME)
            .field("model", &self.model)
            .field("workload", &self.workload)
            .field("priority", &self.priority)
            .field("units", &self.units)
            .field("eta", &self.eta)
            .field("ttl", &self.ttl)
            .field("exclusive_model", &self.exclusive_model)
            .field("resident_warm", &self.resident_warm)
            .field("residency", &self.residency)
            .field("transfer_bytes", &self.transfer_bytes)
            .finish()
    }
}

impl<D: OffloadDevice> OffloadHint<D> {
    /// Construct an interactive, warm, exclusive hint with [`HintTtl::DEFAULT`].
    pub const fn new(model: OffloadModelKey, workload: D::Workload, eta: HintEta) -> Self {
        Self {
            model,
            workload,
            priority: OffloadPriority::Interactive,
            units: OffloadCostUnits::ONE,
            eta,
            ttl: HintTtl::DEFAULT,
            exclusive_model: true,
            resident_warm: true,
            residency: ResidencyTier::DeviceLocal,
            transfer_bytes: TransferBytes::ZERO,
        }
    }

    pub const fn with_priority(mut self, priority: OffloadPriority) -> Self {
        self.priority = priority;
        self
    }

    pub const fn with_units(mut self, units: OffloadCostUnits) -> Self {
        self.units = units;
        self
    }

    pub const fn with_ttl(mut self, ttl: HintTtl) -> Self {
        self.ttl = ttl;
        self
    }

    pub const fn with_exclusive_model(mut self, exclusive: bool) -> Self {
        self.exclusive_model = exclusive;
        self
    }

    pub const fn with_resident_warm(mut self, resident_warm: bool) -> Self {
        self.resident_warm = resident_warm;
        self
    }

    pub const fn with_residency(mut self, residency: ResidencyTier) -> Self {
        self.residency = residency;
        self
    }

    pub const fn with_transfer_bytes(mut self, transfer_bytes: TransferBytes) -> Self {
        self.transfer_bytes = transfer_bytes;
        self
    }
}

/// Live, unexpired anticipatory hint visible on one [`OffloadView`] tick.
pub struct UpcomingDispatch<D: OffloadDevice> {
    pub id: HintId,
    pub model: OffloadModelKey,
    pub workload: D::Workload,
    pub priority: OffloadPriority,
    pub units: OffloadCostUnits,
    pub remaining_eta: Duration,
    pub exclusive_model: bool,
    pub resident_warm: bool,
    pub residency: ResidencyTier,
    pub transfer_bytes: TransferBytes,
}

impl<D: OffloadDevice> Clone for UpcomingDispatch<D> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<D: OffloadDevice> Copy for UpcomingDispatch<D> {}

impl<D: OffloadDevice> PartialEq for UpcomingDispatch<D> {
    fn eq(&self, other: &Self) -> bool {
        self.id == other.id
            && self.model == other.model
            && self.workload == other.workload
            && self.priority == other.priority
            && self.units == other.units
            && self.remaining_eta == other.remaining_eta
            && self.exclusive_model == other.exclusive_model
            && self.resident_warm == other.resident_warm
            && self.residency == other.residency
            && self.transfer_bytes == other.transfer_bytes
    }
}

impl<D: OffloadDevice> fmt::Debug for UpcomingDispatch<D> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("UpcomingDispatch")
            .field("device", &D::NAME)
            .field("id", &self.id)
            .field("model", &self.model)
            .field("workload", &self.workload)
            .field("priority", &self.priority)
            .field("units", &self.units)
            .field("remaining_eta", &self.remaining_eta)
            .field("exclusive_model", &self.exclusive_model)
            .field("resident_warm", &self.resident_warm)
            .field("residency", &self.residency)
            .field("transfer_bytes", &self.transfer_bytes)
            .finish()
    }
}

/// Hardware and per-tick admission limits for an offload scheduler.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct OffloadLimits {
    pub max_in_flight: OffloadSlots,
    pub max_batch_pick: NonZeroUsize,
    /// Concurrent non-exclusive dispatches permitted for any single model.
    pub max_per_model: NonZeroUsize,
}

impl OffloadLimits {
    pub fn for_device<D: OffloadDevice>() -> Self {
        Self {
            max_in_flight: D::DEFAULT_SLOTS,
            max_batch_pick: NonZeroUsize::new(4).unwrap(),
            max_per_model: NonZeroUsize::new(4).unwrap(),
        }
    }
}

impl Default for OffloadLimits {
    fn default() -> Self {
        Self {
            max_in_flight: OffloadSlots::DEFAULT,
            max_batch_pick: NonZeroUsize::new(4).unwrap(),
            max_per_model: NonZeroUsize::new(4).unwrap(),
        }
    }
}

/// Memory residency tier of a model's backing weights or state on the target device.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum ResidencyTier {
    /// Working set fits in device-local SRAM / scratchpad without spill.
    #[default]
    DeviceLocal,
    /// Working set spills from device SRAM into shared unified memory (LPDDR / UMA).
    UnifiedMemorySpill,
    /// Backing weights or KV state reside in host/L2 memory or storage and require staging.
    HostStaged,
}

/// Estimated host or unified-memory byte transfer for a dispatch (weight reads,
/// SRAM spill traffic, or KV staging), used by cost models to price bandwidth contention.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct TransferBytes(u64);

impl TransferBytes {
    pub const ZERO: Self = Self(0);

    pub const fn from_bytes(bytes: u64) -> Self {
        Self(bytes)
    }

    pub const fn from_kib(kib: u64) -> Self {
        Self(kib.saturating_mul(1_024))
    }

    pub const fn from_mib(mib: u64) -> Self {
        Self(mib.saturating_mul(1_024 * 1_024))
    }

    pub const fn get(self) -> u64 {
        self.0
    }

    pub fn as_mib(self) -> f64 {
        self.0 as f64 / (1_024.0 * 1_024.0)
    }
}

/// Registered per-model pool capabilities exposed to policies before dispatch.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ModelPoolInfo {
    pub model: OffloadModelKey,
    pub capacity: NonZeroUsize,
    pub residency: ResidencyTier,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, thiserror::Error)]
pub enum OffloadViewError {
    #[error("no waiting dispatches to schedule")]
    NoWork,
    #[error("duplicate arrival order among waiting dispatches")]
    OrderTwice,
    #[error("active dispatches exceed configured device slot capacity")]
    OverInFlight,
    #[error("two active dispatches claim exclusive access to the same model")]
    DuplicateExclusiveActive,
}

/// Everything an [`super::OffloadPolicy`] may read at one scheduling tick.
pub struct OffloadView<'a, D: OffloadDevice> {
    active: &'a [ActiveDispatch<D>],
    waiting: &'a [WaitingDispatch<D>],
    upcoming: &'a [UpcomingDispatch<D>],
    model_pools: &'a [ModelPoolInfo],
    host: HostSample,
    since_last_background_complete: Option<Duration>,
    limits: OffloadLimits,
}

impl<D: OffloadDevice> Clone for OffloadView<'_, D> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<D: OffloadDevice> Copy for OffloadView<'_, D> {}

impl<D: OffloadDevice> fmt::Debug for OffloadView<'_, D> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("OffloadView")
            .field("device", &D::NAME)
            .field("active", &self.active)
            .field("waiting", &self.waiting)
            .field("upcoming", &self.upcoming)
            .field("model_pools", &self.model_pools)
            .field("host", &self.host)
            .field(
                "since_last_background_complete",
                &self.since_last_background_complete,
            )
            .field("limits", &self.limits)
            .finish()
    }
}

impl<'a, D: OffloadDevice> OffloadView<'a, D> {
    pub fn new(
        active: &'a [ActiveDispatch<D>],
        waiting: &'a [WaitingDispatch<D>],
        limits: OffloadLimits,
    ) -> Result<Self, OffloadViewError> {
        if waiting.is_empty() {
            return Err(OffloadViewError::NoWork);
        }
        if active.len() > limits.max_in_flight.get() {
            return Err(OffloadViewError::OverInFlight);
        }
        let mut exclusive_models = HashSet::new();
        for item in active {
            if item.exclusive_model && !exclusive_models.insert(item.model) {
                return Err(OffloadViewError::DuplicateExclusiveActive);
            }
        }
        let mut orders: Vec<u64> = waiting.iter().map(|item| item.order).collect();
        orders.sort_unstable();
        if orders.windows(2).any(|pair| pair[0] == pair[1]) {
            return Err(OffloadViewError::OrderTwice);
        }
        Ok(Self {
            active,
            waiting,
            upcoming: &[],
            model_pools: &[],
            host: HostSample::default(),
            since_last_background_complete: None,
            limits,
        })
    }

    pub fn with_upcoming(mut self, upcoming: &'a [UpcomingDispatch<D>]) -> Self {
        self.upcoming = upcoming;
        self
    }

    pub fn with_model_pools(mut self, model_pools: &'a [ModelPoolInfo]) -> Self {
        self.model_pools = model_pools;
        self
    }

    pub fn with_host(mut self, host: HostSample) -> Self {
        self.host = host;
        self
    }

    pub fn with_since_last_background_complete(mut self, elapsed: Option<Duration>) -> Self {
        self.since_last_background_complete = elapsed;
        self
    }

    pub fn active(&self) -> &'a [ActiveDispatch<D>] {
        self.active
    }

    pub fn waiting(&self) -> &'a [WaitingDispatch<D>] {
        self.waiting
    }

    pub fn upcoming(&self) -> &'a [UpcomingDispatch<D>] {
        self.upcoming
    }

    pub fn model_pools(&self) -> &'a [ModelPoolInfo] {
        self.model_pools
    }

    pub fn max_per_model_for(&self, model: OffloadModelKey) -> NonZeroUsize {
        self.model_pools
            .iter()
            .filter(|entry| entry.model == model)
            .map(|entry| entry.capacity)
            .min()
            .map_or(self.limits.max_per_model, |cap| {
                cap.min(self.limits.max_per_model)
            })
    }

    pub fn residency_for(&self, model: OffloadModelKey) -> Option<ResidencyTier> {
        self.model_pools
            .iter()
            .filter(|entry| entry.model == model)
            .map(|entry| entry.residency)
            .max()
    }

    pub fn host(&self) -> HostSample {
        self.host
    }

    pub fn since_last_background_complete(&self) -> Option<Duration> {
        self.since_last_background_complete
    }

    pub fn limits(&self) -> OffloadLimits {
        self.limits
    }

    pub fn available_slots(&self) -> usize {
        self.limits.max_in_flight.get() - self.active.len()
    }
}
