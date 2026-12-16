//! Batched speculative target verification with KV-cache rollback on Apple Neural Engine.

#[cfg(feature = "conversion")]
pub mod conversion;
pub mod profile;
pub mod runtime;

pub use profile::{TargetLayerWeights, TargetModelWeights, TargetVerifierProfile};
pub use runtime::{
    AneTargetVerifier, PrefillOutcome, VerifyWindowOutcome, target_verifier_cost_units,
};
