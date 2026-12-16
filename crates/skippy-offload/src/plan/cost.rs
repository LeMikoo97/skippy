//! Device dispatch cost models. Policies price candidate dispatches through
//! [`OffloadCostModel::predict`]; completions report actual wall time via
//! [`OffloadCostModel::observe`].

use std::fmt;
use std::marker::PhantomData;
use std::num::NonZeroUsize;
use std::time::Duration;

use crate::device::{OffloadDevice, OffloadWorkload};

use super::sources::HostSample;
use super::view::OffloadCostUnits;

/// Feature summary of one device dispatch as far as its wall time depends on it.
pub struct OffloadShape<D: OffloadDevice> {
    pub workload: D::Workload,
    pub units: OffloadCostUnits,
    /// Total device dispatches in flight concurrently with this one (>= 1).
    pub concurrency: NonZeroUsize,
    pub cold_compile: bool,
}

impl<D: OffloadDevice> Clone for OffloadShape<D> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<D: OffloadDevice> Copy for OffloadShape<D> {}

impl<D: OffloadDevice> PartialEq for OffloadShape<D> {
    fn eq(&self, other: &Self) -> bool {
        self.workload == other.workload
            && self.units == other.units
            && self.concurrency == other.concurrency
            && self.cold_compile == other.cold_compile
    }
}

impl<D: OffloadDevice> fmt::Debug for OffloadShape<D> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("OffloadShape")
            .field("device", &D::NAME)
            .field("workload", &self.workload)
            .field("units", &self.units)
            .field("concurrency", &self.concurrency)
            .field("cold_compile", &self.cold_compile)
            .finish()
    }
}

impl<D: OffloadDevice> OffloadShape<D> {
    pub fn solo(workload: D::Workload, units: OffloadCostUnits, cold_compile: bool) -> Self {
        Self {
            workload,
            units,
            concurrency: NonZeroUsize::MIN,
            cold_compile,
        }
    }

    pub fn at_concurrency(
        workload: D::Workload,
        units: OffloadCostUnits,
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

/// Linear terms of a device dispatch's wall time, in milliseconds.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct OffloadCostTerms {
    /// Fixed submission and completion overhead per dispatch.
    pub fixed_ms: f64,
    /// Marginal execution cost per work unit.
    pub per_unit_ms: f64,
    /// Extra latency per additional concurrent dispatch (`concurrency - 1`).
    pub per_concurrent_ms: f64,
    /// Contention interaction `(concurrency - 1) * units`.
    pub concurrent_per_unit_ms: f64,
    /// Cold-shape / first-compile penalty when a compiled program is not resident.
    pub cold_ms: f64,
    /// Multi-stage setup overhead for sequence workloads.
    pub sequence_overhead_ms: f64,
}

impl OffloadCostTerms {
    pub const COUNT: usize = 6;

    /// Neutral baseline seed for device offloads that do not provide calibrated terms.
    pub const GENERIC_DEFAULT: Self = Self {
        fixed_ms: 1.0,
        per_unit_ms: 1.0,
        per_concurrent_ms: 0.5,
        concurrent_per_unit_ms: 0.25,
        cold_ms: 10.0,
        sequence_overhead_ms: 4.0,
    };

    fn features<D: OffloadDevice>(shape: &OffloadShape<D>) -> [f64; Self::COUNT] {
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
        const NAMES: [&str; OffloadCostTerms::COUNT] = [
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

    pub fn as_array(&self) -> [f64; Self::COUNT] {
        [
            self.fixed_ms,
            self.per_unit_ms,
            self.per_concurrent_ms,
            self.concurrent_per_unit_ms,
            self.cold_ms,
            self.sequence_overhead_ms,
        ]
    }

    pub fn from_array(values: [f64; Self::COUNT]) -> Self {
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

    fn millis<D: OffloadDevice>(&self, shape: &OffloadShape<D>) -> f64 {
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

/// Object-safe offload cost model queried by policies and updated on completion.
pub trait OffloadCostModel<D: OffloadDevice>: Send {
    fn predict(&self, shape: &OffloadShape<D>) -> Duration;
    fn observe(&mut self, shape: &OffloadShape<D>, actual: Duration);
    fn terms(&self) -> Option<OffloadCostTerms>;
    fn set_terms(&mut self, terms: OffloadCostTerms);
    fn note_host(&mut self, host: &HostSample);
}

/// Static linear offload cost model; never refits from observations.
pub struct FixedOffloadCost<D: OffloadDevice> {
    pub terms: OffloadCostTerms,
    _device: PhantomData<fn() -> D>,
}

impl<D: OffloadDevice> FixedOffloadCost<D> {
    pub const fn new(terms: OffloadCostTerms) -> Self {
        Self {
            terms,
            _device: PhantomData,
        }
    }
}

impl<D: OffloadDevice> Clone for FixedOffloadCost<D> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<D: OffloadDevice> Copy for FixedOffloadCost<D> {}

impl<D: OffloadDevice> PartialEq for FixedOffloadCost<D> {
    fn eq(&self, other: &Self) -> bool {
        self.terms == other.terms
    }
}

impl<D: OffloadDevice> fmt::Debug for FixedOffloadCost<D> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("FixedOffloadCost")
            .field("device", &D::NAME)
            .field("terms", &self.terms)
            .finish()
    }
}

impl<D: OffloadDevice> Default for FixedOffloadCost<D> {
    fn default() -> Self {
        Self::new(D::DEFAULT_COST_TERMS)
    }
}

impl<D: OffloadDevice> OffloadCostModel<D> for FixedOffloadCost<D> {
    fn predict(&self, shape: &OffloadShape<D>) -> Duration {
        duration_from_millis(self.terms.millis(shape))
    }

    fn observe(&mut self, _shape: &OffloadShape<D>, _actual: Duration) {}

    fn terms(&self) -> Option<OffloadCostTerms> {
        Some(self.terms)
    }

    fn set_terms(&mut self, terms: OffloadCostTerms) {
        self.terms = terms;
    }

    fn note_host(&mut self, _host: &HostSample) {}
}

/// Online linear offload cost model updated per dispatch via recursive least
/// squares with directional forgetting and per-direction covariance bounds.
pub struct OnlineOffloadCost<D: OffloadDevice> {
    terms: [f64; OffloadCostTerms::COUNT],
    covariance: [[f64; OffloadCostTerms::COUNT]; OffloadCostTerms::COUNT],
    forgetting: f64,
    observed: u64,
    _device: PhantomData<fn() -> D>,
}

impl<D: OffloadDevice> Clone for OnlineOffloadCost<D> {
    fn clone(&self) -> Self {
        Self {
            terms: self.terms,
            covariance: self.covariance,
            forgetting: self.forgetting,
            observed: self.observed,
            _device: PhantomData,
        }
    }
}

impl<D: OffloadDevice> fmt::Debug for OnlineOffloadCost<D> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("OnlineOffloadCost")
            .field("device", &D::NAME)
            .field("terms", &self.terms())
            .field("forgetting", &self.forgetting)
            .field("observed", &self.observed)
            .finish()
    }
}

impl<D: OffloadDevice> OnlineOffloadCost<D> {
    const SCALE: [f64; OffloadCostTerms::COUNT] = [1.0, 10.0, 4.0, 40.0, 1.0, 1.0];
    const SEED_VARIANCE: f64 = 100.0;
    const MAX_VARIANCE: f64 = 1.0e4;
    const FORGETTING: f64 = 0.995;

    pub fn seeded(seed: OffloadCostTerms) -> Self {
        let mut terms = seed.as_array();
        terms
            .iter_mut()
            .zip(Self::SCALE)
            .for_each(|(term, scale)| *term *= scale);
        let mut covariance = [[0.0; OffloadCostTerms::COUNT]; OffloadCostTerms::COUNT];
        (0..OffloadCostTerms::COUNT).for_each(|i| covariance[i][i] = Self::SEED_VARIANCE);
        Self {
            terms,
            covariance,
            forgetting: Self::FORGETTING,
            observed: 0,
            _device: PhantomData,
        }
    }

    fn scaled_features(shape: &OffloadShape<D>) -> [f64; OffloadCostTerms::COUNT] {
        let mut features = OffloadCostTerms::features(shape);
        features
            .iter_mut()
            .zip(Self::SCALE)
            .for_each(|(feature, scale)| *feature /= scale);
        features
    }

    pub fn terms(&self) -> OffloadCostTerms {
        let mut terms = self.terms;
        terms
            .iter_mut()
            .zip(Self::SCALE)
            .for_each(|(term, scale)| *term /= scale);
        OffloadCostTerms::from_array(terms)
    }

    pub fn observed(&self) -> u64 {
        self.observed
    }
}

impl<D: OffloadDevice> Default for OnlineOffloadCost<D> {
    fn default() -> Self {
        Self::seeded(D::DEFAULT_COST_TERMS)
    }
}

impl<D: OffloadDevice> OffloadCostModel<D> for OnlineOffloadCost<D> {
    fn predict(&self, shape: &OffloadShape<D>) -> Duration {
        let millis: f64 = Self::scaled_features(shape)
            .iter()
            .zip(self.terms)
            .map(|(feature, term)| feature * term)
            .sum();
        duration_from_millis(millis)
    }

    fn observe(&mut self, shape: &OffloadShape<D>, actual: Duration) {
        const N: usize = OffloadCostTerms::COUNT;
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

    fn terms(&self) -> Option<OffloadCostTerms> {
        Some(OnlineOffloadCost::terms(self))
    }

    fn set_terms(&mut self, terms: OffloadCostTerms) {
        self.terms = terms.as_array();
        self.terms
            .iter_mut()
            .zip(Self::SCALE)
            .for_each(|(term, scale)| *term *= scale);
    }

    fn note_host(&mut self, _host: &HostSample) {}
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum OffloadCostSource {
    Fixed,
    #[default]
    Online,
}

impl OffloadCostSource {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Fixed => "fixed",
            Self::Online => "online",
        }
    }

    pub fn model<D: OffloadDevice>(self) -> Box<dyn OffloadCostModel<D>> {
        match self {
            Self::Fixed => Box::new(FixedOffloadCost::<D>::default()),
            Self::Online => Box::new(OnlineOffloadCost::<D>::default()),
        }
    }
}
