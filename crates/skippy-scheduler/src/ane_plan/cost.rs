//! ANE dispatch cost models. Policies price candidate dispatches through
//! [`AneCostModel::predict`]; completions report actual wall time via
//! [`AneCostModel::observe`].

use super::sources::AneHostSample;
use super::view::{AneCostUnits, AneWorkload};
use std::num::NonZeroUsize;
use std::time::Duration;

/// Feature summary of one ANE dispatch as far as its wall time depends on it.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AneShape {
    pub workload: AneWorkload,
    pub units: AneCostUnits,
    /// Total ANE dispatches in flight concurrently with this one (>= 1).
    pub concurrency: NonZeroUsize,
    pub cold_compile: bool,
}

impl AneShape {
    pub fn solo(workload: AneWorkload, units: AneCostUnits, cold_compile: bool) -> Self {
        Self {
            workload,
            units,
            concurrency: NonZeroUsize::MIN,
            cold_compile,
        }
    }

    pub fn at_concurrency(
        workload: AneWorkload,
        units: AneCostUnits,
        concurrency: NonZeroUsize,
        cold_compile: bool,
    ) -> Self {
        Self {
            workload,
            units,
            concurrency,
            cold_compile,
        }
    }
}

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
}

impl AneCostTerms {
    pub(super) const COUNT: usize = 6;

    /// Baseline seed anchored to Apple Silicon warm ANE dispatch measurements
    /// (~0.8 ms floor for MiniLM/MobileNetV2 up to ~12-25 ms for Whisper/CLIP/Indra).
    pub const APPLE_SILICON_DEFAULT: Self = Self {
        fixed_ms: 0.5,
        per_unit_ms: 1.5,
        per_concurrent_ms: 0.8,
        concurrent_per_unit_ms: 0.35,
        cold_ms: 25.0,
        sequence_overhead_ms: 6.0,
    };

    fn features(shape: &AneShape) -> [f64; Self::COUNT] {
        let units = shape.units.get();
        let extra_concurrent = shape.concurrency.get().saturating_sub(1) as f64;
        let cold = f64::from(u8::from(shape.cold_compile));
        let sequence = f64::from(u8::from(shape.workload.is_sequence()));
        [
            1.0,
            units,
            extra_concurrent,
            extra_concurrent * units,
            cold,
            sequence,
        ]
    }

    pub fn named(&self) -> [(&'static str, f64); Self::COUNT] {
        const NAMES: [&str; AneCostTerms::COUNT] = [
            "fixed_ms",
            "per_unit_ms",
            "per_concurrent_ms",
            "concurrent_per_unit_ms",
            "cold_ms",
            "sequence_overhead_ms",
        ];
        let values = self.as_array();
        std::array::from_fn(|i| (NAMES[i], values[i]))
    }

    pub(crate) fn durations_representable(&self) -> bool {
        self.as_array()
            .into_iter()
            .all(|value| Duration::try_from_secs_f64(value.abs() / 1_000.0).is_ok())
    }

    pub(super) fn as_array(&self) -> [f64; Self::COUNT] {
        [
            self.fixed_ms,
            self.per_unit_ms,
            self.per_concurrent_ms,
            self.concurrent_per_unit_ms,
            self.cold_ms,
            self.sequence_overhead_ms,
        ]
    }

    pub(super) fn from_array(values: [f64; Self::COUNT]) -> Self {
        let [
            fixed_ms,
            per_unit_ms,
            per_concurrent_ms,
            concurrent_per_unit_ms,
            cold_ms,
            sequence_overhead_ms,
        ] = values;
        Self {
            fixed_ms,
            per_unit_ms,
            per_concurrent_ms,
            concurrent_per_unit_ms,
            cold_ms,
            sequence_overhead_ms,
        }
    }

    fn millis(&self, shape: &AneShape) -> f64 {
        Self::features(shape)
            .iter()
            .zip(self.as_array())
            .map(|(feature, term)| feature * term)
            .sum()
    }
}

fn duration_from_millis(millis: f64) -> Duration {
    if millis.is_nan() || millis <= 0.0 {
        Duration::ZERO
    } else {
        Duration::try_from_secs_f64(millis / 1_000.0).unwrap_or(Duration::MAX)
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
        duration_from_millis(self.terms.millis(shape))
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
#[derive(Clone, Debug)]
pub struct OnlineAneCost {
    terms: [f64; AneCostTerms::COUNT],
    covariance: [[f64; AneCostTerms::COUNT]; AneCostTerms::COUNT],
    forgetting: f64,
    observed: u64,
}

impl OnlineAneCost {
    const SCALE: [f64; AneCostTerms::COUNT] = [1.0, 10.0, 4.0, 40.0, 1.0, 1.0];
    const SEED_VARIANCE: f64 = 100.0;
    const MAX_VARIANCE: f64 = 1.0e4;
    const FORGETTING: f64 = 0.995;

    pub fn seeded(seed: AneCostTerms) -> Self {
        let mut terms = seed.as_array();
        terms
            .iter_mut()
            .zip(Self::SCALE)
            .for_each(|(term, scale)| *term *= scale);
        let mut covariance = [[0.0; AneCostTerms::COUNT]; AneCostTerms::COUNT];
        (0..AneCostTerms::COUNT).for_each(|i| covariance[i][i] = Self::SEED_VARIANCE);
        Self {
            terms,
            covariance,
            forgetting: Self::FORGETTING,
            observed: 0,
        }
    }

    fn scaled_features(shape: &AneShape) -> [f64; AneCostTerms::COUNT] {
        let mut features = AneCostTerms::features(shape);
        features
            .iter_mut()
            .zip(Self::SCALE)
            .for_each(|(feature, scale)| *feature /= scale);
        features
    }

    pub fn terms(&self) -> AneCostTerms {
        let mut terms = self.terms;
        terms
            .iter_mut()
            .zip(Self::SCALE)
            .for_each(|(term, scale)| *term /= scale);
        AneCostTerms::from_array(terms)
    }

    pub fn observed(&self) -> u64 {
        self.observed
    }
}

impl Default for OnlineAneCost {
    fn default() -> Self {
        Self::seeded(AneCostTerms::APPLE_SILICON_DEFAULT)
    }
}

impl AneCostModel for OnlineAneCost {
    fn predict(&self, shape: &AneShape) -> Duration {
        let millis: f64 = Self::scaled_features(shape)
            .iter()
            .zip(self.terms)
            .map(|(feature, term)| feature * term)
            .sum();
        duration_from_millis(millis)
    }

    fn observe(&mut self, shape: &AneShape, actual: Duration) {
        const N: usize = AneCostTerms::COUNT;
        let x = Self::scaled_features(shape);
        let px: [f64; N] =
            std::array::from_fn(|i| (0..N).map(|j| self.covariance[i][j] * x[j]).sum());
        let denominator = self.forgetting + x.iter().zip(px).map(|(a, b)| a * b).sum::<f64>();
        if !denominator.is_finite() || denominator <= 0.0 {
            return;
        }
        let gain: [f64; N] = std::array::from_fn(|i| px[i] / denominator);
        let predicted: f64 = x.iter().zip(self.terms).map(|(a, b)| a * b).sum();
        let error = actual.as_secs_f64() * 1_000.0 - predicted;
        (0..N).for_each(|i| self.terms[i] += gain[i] * error);
        // Stretch only directions this dispatch excited so unexcited features
        // retain their seed covariance without drifting on unrelated noise.
        let stretch = (1.0 / self.forgetting).sqrt();
        let d: [f64; N] = std::array::from_fn(|i| if x[i] != 0.0 { stretch } else { 1.0 });
        let covariance = self.covariance;
        (0..N).for_each(|i| {
            (0..N).for_each(|j| {
                self.covariance[i][j] = (covariance[i][j] - gain[i] * px[j]) * d[i] * d[j];
            });
        });
        (0..N).for_each(|i| {
            (i + 1..N).for_each(|j| {
                let mean = (self.covariance[i][j] + self.covariance[j][i]) / 2.0;
                self.covariance[i][j] = mean;
                self.covariance[j][i] = mean;
            });
        });
        let shrink: [f64; N] = std::array::from_fn(|i| {
            let diagonal = self.covariance[i][i];
            if diagonal > Self::MAX_VARIANCE {
                (Self::MAX_VARIANCE / diagonal).sqrt()
            } else {
                1.0
            }
        });
        (0..N).for_each(|i| {
            (0..N).for_each(|j| self.covariance[i][j] *= shrink[i] * shrink[j]);
        });
        self.observed += 1;
    }

    fn terms(&self) -> Option<AneCostTerms> {
        Some(OnlineAneCost::terms(self))
    }

    fn set_terms(&mut self, terms: AneCostTerms) {
        self.terms = terms.as_array();
        self.terms
            .iter_mut()
            .zip(Self::SCALE)
            .for_each(|(term, scale)| *term *= scale);
    }

    fn note_host(&mut self, _host: &AneHostSample) {}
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
