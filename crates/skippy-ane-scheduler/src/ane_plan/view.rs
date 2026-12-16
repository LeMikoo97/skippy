//! Typed view of one ANE scheduling tick: dispatches in flight, dispatches
//! waiting for a slot, and hardware concurrency bounds.

use std::collections::HashSet;
use std::num::NonZeroUsize;
use std::time::Duration;

/// A bounded share in `[0.0, 1.0]`.
#[derive(Clone, Copy, Debug, PartialEq, PartialOrd)]
pub struct AneShare(f64);

impl AneShare {
    pub fn new(share: f64) -> Option<Self> {
        (0.0..=1.0).contains(&share).then_some(Self(share))
    }

    pub const fn get(self) -> f64 {
        self.0
    }
}

/// Concurrent ANE dispatches permitted in flight across the host.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct AneSlots(NonZeroUsize);

impl AneSlots {
    pub const DEFAULT: Self = Self(NonZeroUsize::new(4).unwrap());

    pub const fn new(slots: NonZeroUsize) -> Self {
        Self(slots)
    }

    pub const fn get(self) -> usize {
        self.0.get()
    }
}

/// Stable identity for a compiled ANE model or graph family.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct AneModelKey(pub u64);

impl AneModelKey {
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

/// Strictly positive, finite relative work estimate for an ANE dispatch.
#[derive(Clone, Copy, Debug, PartialEq, PartialOrd)]
pub struct AneCostUnits(f64);

impl AneCostUnits {
    pub const ONE: Self = Self(1.0);

    pub fn new(units: f64) -> Option<Self> {
        (units.is_finite() && units > 0.0).then_some(Self(units))
    }

    pub const fn get(self) -> f64 {
        self.0
    }
}

/// Execution shape of an ANE workload.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum AneWorkload {
    /// Core ML EP graph dispatch (CLIP, Depth, MiniLM, MobileNetV2, OCR stages).
    CoreMlGraph,
    /// Independent OCR line-recognition crops running across parallel sessions.
    OcrLineBatch,
    /// Direct E5RT MIL sequence (encoder + prefill + decoder, e.g. Whisper).
    PackedSequence,
    /// Latency-critical speculative draft pass (e.g. DFlash).
    SpeculativeDraft,
}

impl AneWorkload {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::CoreMlGraph => "coreml_graph",
            Self::OcrLineBatch => "ocr_line_batch",
            Self::PackedSequence => "packed_sequence",
            Self::SpeculativeDraft => "speculative_draft",
        }
    }

    pub(super) const fn is_sequence(self) -> bool {
        matches!(self, Self::PackedSequence)
    }
}

/// Relative urgency for waiting ANE dispatches.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum AnePriority {
    Background = 0,
    #[default]
    Normal = 1,
    Interactive = 2,
}

/// A dispatch currently occupying an ANE slot.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ActiveDispatch {
    pub model: AneModelKey,
    pub workload: AneWorkload,
    pub units: AneCostUnits,
    pub elapsed: Duration,
    /// True when the model's runtime handle cannot overlap with another ANE
    /// dispatch for the same model.
    pub exclusive_model: bool,
}

/// A dispatch waiting for an ANE decision.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct WaitingDispatch {
    /// Strictly unique arrival sequence number.
    pub order: u64,
    pub model: AneModelKey,
    pub workload: AneWorkload,
    pub priority: AnePriority,
    pub units: AneCostUnits,
    pub waited: Duration,
    pub exclusive_model: bool,
    pub can_fallback_cpu: bool,
    pub resident_warm: bool,
}

/// Hardware and per-tick admission limits for the ANE scheduler.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AneLimits {
    pub max_in_flight: AneSlots,
    pub max_batch_pick: NonZeroUsize,
    /// Concurrent non-exclusive dispatches permitted for any single model.
    pub max_per_model: NonZeroUsize,
}

impl Default for AneLimits {
    fn default() -> Self {
        Self {
            max_in_flight: AneSlots::DEFAULT,
            max_batch_pick: NonZeroUsize::new(4).unwrap(),
            max_per_model: NonZeroUsize::new(4).unwrap(),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, thiserror::Error)]
pub enum AneViewError {
    #[error("no waiting dispatches to schedule")]
    NoWork,
    #[error("duplicate arrival order among waiting dispatches")]
    OrderTwice,
    #[error("active dispatches exceed configured ANE slot capacity")]
    OverInFlight,
    #[error("two active dispatches claim exclusive access to the same model")]
    DuplicateExclusiveActive,
}

/// Everything an [`super::AnePolicy`] may read at one scheduling tick.
#[derive(Clone, Copy, Debug)]
pub struct AneView<'a> {
    active: &'a [ActiveDispatch],
    waiting: &'a [WaitingDispatch],
    limits: AneLimits,
}

impl<'a> AneView<'a> {
    pub fn new(
        active: &'a [ActiveDispatch],
        waiting: &'a [WaitingDispatch],
        limits: AneLimits,
    ) -> Result<Self, AneViewError> {
        if waiting.is_empty() {
            return Err(AneViewError::NoWork);
        }
        if active.len() > limits.max_in_flight.get() {
            return Err(AneViewError::OverInFlight);
        }
        let mut exclusive_models = HashSet::new();
        for item in active {
            if item.exclusive_model && !exclusive_models.insert(item.model) {
                return Err(AneViewError::DuplicateExclusiveActive);
            }
        }
        let mut orders: Vec<u64> = waiting.iter().map(|item| item.order).collect();
        orders.sort_unstable();
        if orders.windows(2).any(|pair| pair[0] == pair[1]) {
            return Err(AneViewError::OrderTwice);
        }
        Ok(Self {
            active,
            waiting,
            limits,
        })
    }

    pub fn active(&self) -> &'a [ActiveDispatch] {
        self.active
    }

    pub fn waiting(&self) -> &'a [WaitingDispatch] {
        self.waiting
    }

    pub fn limits(&self) -> AneLimits {
        self.limits
    }

    pub fn available_slots(&self) -> usize {
        self.limits.max_in_flight.get() - self.active.len()
    }
}
