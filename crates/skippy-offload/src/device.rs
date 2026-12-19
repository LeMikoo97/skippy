//! Compile-time device and workload abstractions for [`crate`].

use std::fmt;
use std::hash::Hash;
use std::marker::PhantomData;

use crate::plan::{OffloadCostTerms, OffloadSlots};

/// Classification of work shapes executed on an [`OffloadDevice`].
pub trait OffloadWorkload: Copy + Eq + Hash + fmt::Debug + Send + Sync + 'static {
    fn as_str(self) -> &'static str;

    fn is_sequence(self) -> bool {
        false
    }
}

/// Zero-sized borrowed capability token proving adaptive block sizing is paused
/// in serial calibration and authorized to suspend DFlash feature capture.
///
/// Bound to `&'a AdaptiveBlockSession` and non-`Copy` so it cannot be cached
/// across steps. Constructible only by `skippy-scheduler`'s
/// `AdaptiveBlockSession::pause_token`.
#[derive(Debug, PartialEq, Eq, Hash)]
pub struct AdaptivePauseToken<'a>(PhantomData<&'a ()>);

#[doc(hidden)]
pub mod __adaptive_pause_seal {
    use std::marker::PhantomData;

    use super::AdaptivePauseToken;

    pub const fn mint_for_adaptive_pause<'a>() -> AdaptivePauseToken<'a> {
        AdaptivePauseToken(PhantomData)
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
