//! Compile-time device and workload abstractions for [`crate`].

use std::fmt;
use std::hash::Hash;

use crate::plan::{OffloadCostTerms, OffloadSlots};

/// Classification of work shapes executed on an [`OffloadDevice`].
pub trait OffloadWorkload: Copy + Eq + Hash + fmt::Debug + Send + Sync + 'static {
    fn as_str(self) -> &'static str;

    fn is_sequence(self) -> bool {
        false
    }
}

/// Compile-time descriptor of an offload accelerator target.
pub trait OffloadDevice: Send + Sync + 'static {
    type Workload: OffloadWorkload;
    const NAME: &'static str;
    const DEFAULT_COST_TERMS: OffloadCostTerms;
    const DEFAULT_SLOTS: OffloadSlots;
}
