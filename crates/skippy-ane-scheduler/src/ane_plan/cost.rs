//! ANE dispatch cost models delegating to [`skippy_offload::plan`].

use std::sync::{Arc, Mutex};
use std::time::Duration;

use skippy_offload::plan::{
    FixedOffloadCost, OffloadCostModel, OffloadCostTerms, OffloadShape, OnlineOffloadCost,
};

use super::sources::AneHostSample;
use super::view::{AneModelKey, AneWorkload, AppleNeuralEngine};

/// Feature summary of one ANE dispatch as far as its wall time depends on it.
pub type AneShape = OffloadShape<AppleNeuralEngine>;

/// Linear terms of an ANE dispatch's wall time, in milliseconds.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AneCostTerms {
    /// Fixed submission and completion overhead per ANE dispatch.
    pub fixed_ms: f64,
    /// Marginal execution cost per work unit.
    pub per_unit_ms: f64,
    /// Extra latency per additional concurrent ANE dispatch (`concurrency - 1`).
    pub per_concurrent_ms: f64,
    /// Contention interaction `(concurrency - 1) * units`.
    pub concurrent_per_unit_ms: f64,
    /// Cold-shape / first-compile penalty when a compiled program is not resident.
    pub cold_ms: f64,
    /// Multi-stage setup overhead for packed sequence decoders.
    pub sequence_overhead_ms: f64,
    /// Marginal memory-transfer latency per MiB of host or UMA traffic.
    pub per_mib_ms: f64,
}

impl AneCostTerms {
    /// Baseline seed anchored to Apple Silicon warm ANE dispatch measurements
    /// (~0.8 ms floor for MiniLM/MobileNetV2 up to ~12-25 ms for Whisper/CLIP/Indra).
    pub const APPLE_SILICON_DEFAULT: Self = Self {
        fixed_ms: 0.5,
        per_unit_ms: 1.5,
        per_concurrent_ms: 0.8,
        concurrent_per_unit_ms: 0.35,
        cold_ms: 25.0,
        sequence_overhead_ms: 6.0,
        per_mib_ms: 0.005,
    };

    pub const fn into_offload(self) -> OffloadCostTerms {
        OffloadCostTerms {
            fixed_ms: self.fixed_ms,
            per_unit_ms: self.per_unit_ms,
            per_concurrent_ms: self.per_concurrent_ms,
            concurrent_per_unit_ms: self.concurrent_per_unit_ms,
            cold_ms: self.cold_ms,
            sequence_overhead_ms: self.sequence_overhead_ms,
            per_mib_ms: self.per_mib_ms,
        }
    }

    pub const fn from_offload(terms: OffloadCostTerms) -> Self {
        Self {
            fixed_ms: terms.fixed_ms,
            per_unit_ms: terms.per_unit_ms,
            per_concurrent_ms: terms.per_concurrent_ms,
            concurrent_per_unit_ms: terms.concurrent_per_unit_ms,
            cold_ms: terms.cold_ms,
            sequence_overhead_ms: terms.sequence_overhead_ms,
            per_mib_ms: terms.per_mib_ms,
        }
    }

    pub fn named(&self) -> [(&'static str, f64); OffloadCostTerms::COUNT] {
        self.into_offload().named()
    }

    pub fn durations_representable(&self) -> bool {
        self.into_offload().durations_representable()
    }
}

impl From<AneCostTerms> for OffloadCostTerms {
    fn from(terms: AneCostTerms) -> Self {
        terms.into_offload()
    }
}

impl From<OffloadCostTerms> for AneCostTerms {
    fn from(terms: OffloadCostTerms) -> Self {
        Self::from_offload(terms)
    }
}

/// Object-safe ANE cost model queried by policies and updated on completion.
pub trait AneCostModel: Send {
    fn predict(&self, shape: &AneShape) -> Duration;
    fn observe(&mut self, shape: &AneShape, actual: Duration);
    fn terms(&self) -> Option<AneCostTerms>;
    fn set_terms(&mut self, terms: AneCostTerms);
    fn note_host(&mut self, host: &AneHostSample);
}

/// Static linear ANE cost model; never refits from observations.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FixedAneCost {
    pub terms: AneCostTerms,
}

impl Default for FixedAneCost {
    fn default() -> Self {
        Self {
            terms: AneCostTerms::APPLE_SILICON_DEFAULT,
        }
    }
}

impl AneCostModel for FixedAneCost {
    fn predict(&self, shape: &AneShape) -> Duration {
        FixedOffloadCost::<AppleNeuralEngine>::new(self.terms.into_offload()).predict(shape)
    }

    fn observe(&mut self, _shape: &AneShape, _actual: Duration) {}

    fn terms(&self) -> Option<AneCostTerms> {
        Some(self.terms)
    }

    fn set_terms(&mut self, terms: AneCostTerms) {
        self.terms = terms;
    }

    fn note_host(&mut self, _host: &AneHostSample) {}
}

/// Online linear ANE cost model updated per dispatch via recursive least squares
/// with directional forgetting and per-direction covariance bounds.
#[derive(Clone, Debug, Default)]
pub struct OnlineAneCost(OnlineOffloadCost<AppleNeuralEngine>);

impl OnlineAneCost {
    pub fn seeded(seed: AneCostTerms) -> Self {
        Self(OnlineOffloadCost::seeded(seed.into_offload()))
    }

    pub fn terms(&self) -> AneCostTerms {
        AneCostTerms::from_offload(self.0.terms())
    }

    pub fn observed(&self) -> u64 {
        self.0.observed()
    }

    pub fn bucket_count(&self) -> usize {
        self.0.bucket_count()
    }

    pub fn terms_for(&self, workload: AneWorkload, model: AneModelKey) -> Option<AneCostTerms> {
        self.0
            .terms_for(workload, model)
            .map(AneCostTerms::from_offload)
    }
}

impl AneCostModel for OnlineAneCost {
    fn predict(&self, shape: &AneShape) -> Duration {
        self.0.predict(shape)
    }

    fn observe(&mut self, shape: &AneShape, actual: Duration) {
        self.0.observe(shape, actual);
    }

    fn terms(&self) -> Option<AneCostTerms> {
        Some(OnlineAneCost::terms(self))
    }

    fn set_terms(&mut self, terms: AneCostTerms) {
        self.0.set_terms(terms.into_offload());
    }

    fn note_host(&mut self, host: &AneHostSample) {
        self.0.note_host(host);
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum AneCostSource {
    Fixed,
    #[default]
    Online,
}

impl AneCostSource {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Fixed => "fixed",
            Self::Online => "online",
        }
    }

    pub fn model(self) -> Box<dyn AneCostModel> {
        match self {
            Self::Fixed => Box::new(FixedAneCost::default()),
            Self::Online => Box::new(OnlineAneCost::default()),
        }
    }
}

pub(crate) struct OffloadSharedCost(pub(crate) Arc<Mutex<Box<dyn AneCostModel>>>);

impl OffloadCostModel<AppleNeuralEngine> for OffloadSharedCost {
    fn predict(&self, shape: &AneShape) -> Duration {
        self.0
            .lock()
            .map_or(Duration::ZERO, |guard| guard.predict(shape))
    }

    fn observe(&mut self, shape: &AneShape, actual: Duration) {
        if let Ok(mut guard) = self.0.lock() {
            guard.observe(shape, actual);
        }
    }

    fn terms(&self) -> Option<OffloadCostTerms> {
        self.0
            .lock()
            .ok()
            .and_then(|guard| guard.terms().map(AneCostTerms::into_offload))
    }

    fn set_terms(&mut self, terms: OffloadCostTerms) {
        if let Ok(mut guard) = self.0.lock() {
            guard.set_terms(AneCostTerms::from_offload(terms));
        }
    }

    fn note_host(&mut self, host: &AneHostSample) {
        if let Ok(mut guard) = self.0.lock() {
            guard.note_host(host);
        }
    }
}
