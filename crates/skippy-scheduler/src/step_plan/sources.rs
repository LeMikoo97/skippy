//! What a cost model may read besides the steps it observes: cost terms fed
//! in from outside (mesh-llm, from hosts of the same build and device), and
//! the host's own state. Neither is wired to a producer yet; both read
//! without a lock from the scheduler's thread.

use super::cost::StepCostTerms;
use super::view::Share;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

const TERMS: usize = StepCostTerms::COUNT;

/// Step cost terms another thread publishes and the scheduler reads, as
/// plain data. One writer at a time is the caller's to ensure; a reader never
/// waits and never sees a half-written set.
#[derive(Clone, Debug, Default)]
pub struct SharedCostTerms(Arc<TermsCell>);

#[derive(Debug, Default)]
struct TermsCell {
    /// Even while stable, odd while a write is under way; 0 before the first.
    sequence: AtomicU64,
    terms: [AtomicU64; TERMS],
}

/// A set of terms read from a [`SharedCostTerms`], and which write it was.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PublishedTerms {
    pub terms: StepCostTerms,
    pub version: u64,
}

impl SharedCostTerms {
    pub fn new() -> Self {
        Self::default()
    }

    /// Publishes `terms`.
    pub fn publish(&self, terms: &StepCostTerms) {
        let cell = &self.0;
        cell.sequence.fetch_add(1, Ordering::AcqRel);
        cell.terms
            .iter()
            .zip(terms.as_array())
            .for_each(|(slot, term)| slot.store(term.to_bits(), Ordering::Release));
        cell.sequence.fetch_add(1, Ordering::AcqRel);
    }

    /// The last terms published, unless none were or a write is under way.
    pub fn read(&self) -> Option<PublishedTerms> {
        let cell = &self.0;
        let before = cell.sequence.load(Ordering::Acquire);
        if before == 0 || before % 2 == 1 {
            return None;
        }
        let terms: [f64; TERMS] =
            std::array::from_fn(|i| f64::from_bits(cell.terms[i].load(Ordering::Acquire)));
        (cell.sequence.load(Ordering::Acquire) == before).then(|| PublishedTerms {
            terms: StepCostTerms::from_array(terms),
            version: before / 2,
        })
    }
}

/// What the host says about itself at one moment. Every field is optional:
/// a host reports what it can.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct HostSample {
    /// Share of memory in use.
    pub memory_pressure: Option<Share>,
    /// Hottest device temperature, in degrees Celsius.
    pub device_temperature_c: Option<f32>,
    /// Device clock as a share of its maximum.
    pub device_clock_share: Option<Share>,
}

/// A source of host state a cost model may read each step.
pub trait HostMetrics: Send {
    fn sample(&self) -> HostSample;
}

/// The host reports nothing.
#[derive(Clone, Copy, Debug, Default)]
pub struct NoHostMetrics;

impl HostMetrics for NoHostMetrics {
    fn sample(&self) -> HostSample {
        HostSample::default()
    }
}
