//! Lock-free external cost terms and host state for device offload scheduling.
//! Neither waits on a mutex on the scheduling hot path.

use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use super::cost::OffloadCostTerms;
use super::view::OffloadShare;

const TERMS: usize = OffloadCostTerms::COUNT;

/// Offload cost terms published from another thread and read without a lock.
/// Single-writer is the caller's contract; readers never observe torn terms.
#[derive(Clone, Debug, Default)]
pub struct SharedCostTerms(Arc<TermsCell>);

#[derive(Debug, Default)]
struct TermsCell {
    /// Even while stable, odd while a write is in progress; 0 before first write.
    sequence: AtomicU64,
    terms: [AtomicU64; TERMS],
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PublishedCostTerms {
    pub terms: OffloadCostTerms,
    pub version: u64,
}

impl SharedCostTerms {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn publish(&self, terms: &OffloadCostTerms) {
        let cell = &self.0;
        cell.sequence.fetch_add(1, Ordering::AcqRel);
        cell.terms
            .iter()
            .zip(terms.as_array())
            .for_each(|(slot, term)| slot.store(term.to_bits(), Ordering::Release));
        cell.sequence.fetch_add(1, Ordering::AcqRel);
    }

    pub fn read(&self) -> Option<PublishedCostTerms> {
        let cell = &self.0;
        let before = cell.sequence.load(Ordering::Acquire);
        if before == 0 || before % 2 == 1 {
            return None;
        }
        let terms: [f64; TERMS] =
            std::array::from_fn(|i| f64::from_bits(cell.terms[i].load(Ordering::Acquire)));
        (cell.sequence.load(Ordering::Acquire) == before).then(|| PublishedCostTerms {
            terms: OffloadCostTerms::from_array(terms),
            version: before / 2,
        })
    }
}

/// Optional host telemetry sampled at scheduling time.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct HostSample {
    pub memory_pressure: Option<OffloadShare>,
    pub device_temperature_c: Option<f32>,
    pub device_clock_share: Option<OffloadShare>,
}

/// Source of host state a cost model may sample before pricing a tick.
pub trait HostMetrics: Send {
    fn sample(&self) -> HostSample;
}

#[derive(Clone, Copy, Debug, Default)]
pub struct NoHostMetrics;

impl HostMetrics for NoHostMetrics {
    fn sample(&self) -> HostSample {
        HostSample::default()
    }
}
