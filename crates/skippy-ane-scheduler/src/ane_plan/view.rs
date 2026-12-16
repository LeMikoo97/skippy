//! Apple Neural Engine device descriptor and typed scheduling view types
//! backed by [`skippy_offload::plan`].

use std::time::Duration;

use skippy_offload::{
    OffloadCostTerms, OffloadDevice, OffloadSlots, OffloadView, OffloadWorkload,
    WaitingDispatch as OffloadWaitingDispatch,
};

use super::cost::AneCostTerms;
use super::sources::AneHostSample;

pub use skippy_offload::plan::{
    HintEta as AneHintEta, HintId as AneHintId, HintTtl as AneHintTtl,
    ModelPoolInfo as AneModelPoolInfo, OffloadCostUnits as AneCostUnits,
    OffloadLimits as AneLimits, OffloadModelKey as AneModelKey, OffloadPriority as AnePriority,
    OffloadShare as AneShare, OffloadSlots as AneSlots, OffloadViewError as AneViewError,
    ResidencyTier as AneResidencyTier, TransferBytes as AneTransferBytes,
};

/// Apple Neural Engine [`OffloadDevice`] specialisation.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct AppleNeuralEngine;

impl OffloadDevice for AppleNeuralEngine {
    type Workload = AneWorkload;
    const NAME: &'static str = "ane";
    const DEFAULT_COST_TERMS: OffloadCostTerms = AneCostTerms::APPLE_SILICON_DEFAULT.into_offload();
    const DEFAULT_SLOTS: OffloadSlots = AneSlots::DEFAULT;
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
}

impl OffloadWorkload for AneWorkload {
    fn as_str(self) -> &'static str {
        AneWorkload::as_str(self)
    }

    fn is_sequence(self) -> bool {
        matches!(self, Self::PackedSequence)
    }
}

/// A dispatch currently occupying an ANE slot.
pub type ActiveDispatch = skippy_offload::plan::ActiveDispatch<AppleNeuralEngine>;

/// Advance notice of an upcoming ANE dispatch.
pub type AneHint = skippy_offload::plan::OffloadHint<AppleNeuralEngine>;

/// Live, unexpired anticipatory ANE hint visible on one [`AneView`] tick.
pub type AneUpcomingDispatch = skippy_offload::plan::UpcomingDispatch<AppleNeuralEngine>;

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
    pub residency: AneResidencyTier,
    pub transfer_bytes: AneTransferBytes,
}

impl WaitingDispatch {
    pub(crate) fn to_offload(self) -> OffloadWaitingDispatch<AppleNeuralEngine> {
        OffloadWaitingDispatch {
            order: self.order,
            model: self.model,
            workload: self.workload,
            priority: self.priority,
            units: self.units,
            waited: self.waited,
            exclusive_model: self.exclusive_model,
            can_fallback: self.can_fallback_cpu,
            resident_warm: self.resident_warm,
            residency: self.residency,
            transfer_bytes: self.transfer_bytes,
        }
    }

    pub(crate) fn from_offload(waiting: OffloadWaitingDispatch<AppleNeuralEngine>) -> Self {
        Self {
            order: waiting.order,
            model: waiting.model,
            workload: waiting.workload,
            priority: waiting.priority,
            units: waiting.units,
            waited: waiting.waited,
            exclusive_model: waiting.exclusive_model,
            can_fallback_cpu: waiting.can_fallback,
            resident_warm: waiting.resident_warm,
            residency: waiting.residency,
            transfer_bytes: waiting.transfer_bytes,
        }
    }
}

/// Everything an [`super::AnePolicy`] may read at one scheduling tick.
#[derive(Clone, Copy, Debug)]
pub struct AneView<'a> {
    active: &'a [ActiveDispatch],
    waiting: &'a [WaitingDispatch],
    upcoming: &'a [AneUpcomingDispatch],
    model_pools: &'a [AneModelPoolInfo],
    host: AneHostSample,
    since_last_background_complete: Option<Duration>,
    limits: AneLimits,
}

impl<'a> AneView<'a> {
    pub fn new(
        active: &'a [ActiveDispatch],
        waiting: &'a [WaitingDispatch],
        limits: AneLimits,
    ) -> Result<Self, AneViewError> {
        let offload_waiting: Vec<_> = waiting
            .iter()
            .copied()
            .map(WaitingDispatch::to_offload)
            .collect();
        OffloadView::new(active, &offload_waiting, limits)?;
        Ok(Self {
            active,
            waiting,
            upcoming: &[],
            model_pools: &[],
            host: AneHostSample::default(),
            since_last_background_complete: None,
            limits,
        })
    }

    pub fn with_upcoming(mut self, upcoming: &'a [AneUpcomingDispatch]) -> Self {
        self.upcoming = upcoming;
        self
    }

    pub fn with_model_pools(mut self, model_pools: &'a [AneModelPoolInfo]) -> Self {
        self.model_pools = model_pools;
        self
    }

    pub fn with_host(mut self, host: AneHostSample) -> Self {
        self.host = host;
        self
    }

    pub fn with_since_last_background_complete(mut self, elapsed: Option<Duration>) -> Self {
        self.since_last_background_complete = elapsed;
        self
    }

    pub fn active(&self) -> &'a [ActiveDispatch] {
        self.active
    }

    pub fn waiting(&self) -> &'a [WaitingDispatch] {
        self.waiting
    }

    pub fn upcoming(&self) -> &'a [AneUpcomingDispatch] {
        self.upcoming
    }

    pub fn model_pools(&self) -> &'a [AneModelPoolInfo] {
        self.model_pools
    }

    pub fn max_per_model_for(&self, model: AneModelKey) -> std::num::NonZeroUsize {
        self.model_pools
            .iter()
            .filter(|entry| entry.model == model)
            .map(|entry| entry.capacity)
            .min()
            .map_or(self.limits.max_per_model, |cap| {
                cap.min(self.limits.max_per_model)
            })
    }

    pub fn residency_for(&self, model: AneModelKey) -> Option<AneResidencyTier> {
        self.model_pools
            .iter()
            .filter(|entry| entry.model == model)
            .map(|entry| entry.residency)
            .max()
    }

    pub fn host(&self) -> AneHostSample {
        self.host
    }

    pub fn since_last_background_complete(&self) -> Option<Duration> {
        self.since_last_background_complete
    }

    pub fn limits(&self) -> AneLimits {
        self.limits
    }

    pub fn available_slots(&self) -> usize {
        self.limits.max_in_flight.get() - self.active.len()
    }

    pub(crate) fn with_offload<R>(
        &self,
        f: impl FnOnce(&OffloadView<'_, AppleNeuralEngine>) -> R,
    ) -> R {
        let offload_waiting: Vec<_> = self
            .waiting
            .iter()
            .copied()
            .map(WaitingDispatch::to_offload)
            .collect();
        let view = OffloadView::new(self.active, &offload_waiting, self.limits)
            .expect("AneView invariants were verified by AneView::new")
            .with_upcoming(self.upcoming)
            .with_model_pools(self.model_pools)
            .with_host(self.host)
            .with_since_last_background_complete(self.since_last_background_complete);
        f(&view)
    }
}
