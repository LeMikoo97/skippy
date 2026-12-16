//! Lock-free external cost terms and host state for ANE scheduling,
//! wrapping [`skippy_offload::plan`] sources.

use skippy_offload::plan::{PublishedCostTerms, SharedCostTerms};

use super::cost::AneCostTerms;

pub use skippy_offload::plan::{
    HostMetrics as AneHostMetrics, HostSample as AneHostSample, NoHostMetrics as NoAneHostMetrics,
    PrimaryDeviceActivity,
};

/// ANE cost terms published from another thread and read without a lock.
/// Single-writer is the caller's contract; readers never observe torn terms.
#[derive(Clone, Debug, Default)]
pub struct SharedAneCostTerms(SharedCostTerms);

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PublishedAneTerms {
    pub terms: AneCostTerms,
    pub version: u64,
}

impl SharedAneCostTerms {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn publish(&self, terms: &AneCostTerms) {
        self.0.publish(&terms.into_offload());
    }

    pub fn read(&self) -> Option<PublishedAneTerms> {
        self.0
            .read()
            .map(|PublishedCostTerms { terms, version }| PublishedAneTerms {
                terms: AneCostTerms::from_offload(terms),
                version,
            })
    }

    pub(crate) fn clone_offload(&self) -> SharedCostTerms {
        self.0.clone()
    }
}
