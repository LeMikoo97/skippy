//! Dense SwiGLU transformer FFN hybrid prefill on Apple Neural Engine.

#[cfg(feature = "conversion")]
pub mod conversion;
pub mod profile;
#[cfg(feature = "ane-scheduler")]
pub mod runtime;

pub use profile::{FfnLayerWeights, FfnPrefillProfile};
#[cfg(feature = "ane-scheduler")]
pub use runtime::{AneFfnPrefill, cpu_ffn_tile, ffn_tile_cost_units};
