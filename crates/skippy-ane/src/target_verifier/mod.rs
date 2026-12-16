//! Batched speculative target verification with KV-cache rollback on Apple Neural Engine.

#[cfg(feature = "conversion")]
pub mod conversion;
pub mod profile;
#[cfg(feature = "ane-scheduler")]
pub mod runtime;

pub use profile::{TargetLayerWeights, TargetModelWeights, TargetVerifierProfile};
#[cfg(feature = "ane-scheduler")]
pub use runtime::{
    AneTargetVerifier, PrefillOutcome, VerifyWindowOutcome, target_verifier_cost_units,
};
