//! Typed view of one device offload scheduling tick: dispatches in flight,
//! dispatches waiting for a slot, and concurrency bounds.

use std::collections::HashSet;
use std::fmt;
use std::num::NonZeroUsize;
use std::time::Duration;

use crate::device::OffloadDevice;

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
            limits,
        })
    }

    pub fn active(&self) -> &'a [ActiveDispatch<D>] {
        self.active
    }

    pub fn waiting(&self) -> &'a [WaitingDispatch<D>] {
        self.waiting
    }

    pub fn limits(&self) -> OffloadLimits {
        self.limits
    }

    pub fn available_slots(&self) -> usize {
        self.limits.max_in_flight.get() - self.active.len()
    }
}
