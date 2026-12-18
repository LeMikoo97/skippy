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

/// Where draft proposals execute relative to the primary target device.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum DraftExecutionMode {
    /// Draft runs on the primary target device, serialised with verification.
    #[default]
    InBand,
    /// Draft executes concurrently on a separate device (2nd GPU, NPU, ANE).
    OffPrimary,
}

/// Compile-time descriptor of an offload accelerator target.
pub trait OffloadDevice: Send + Sync + 'static {
    type Workload: OffloadWorkload;
    const NAME: &'static str;
    const DEFAULT_COST_TERMS: OffloadCostTerms;
    const DEFAULT_SLOTS: OffloadSlots;
}
