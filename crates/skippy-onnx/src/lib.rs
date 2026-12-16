//! ONNX graph execution and native task adapters for Skippy.

#[cfg(feature = "ane-scheduler")]
pub use skippy_ane_scheduler::{ane_plan, ane_scheduler};

pub mod adapters;
mod ane_coord;
pub mod backend;
pub mod execution;
mod inference_pool;
#[cfg(feature = "live-transcription")]
mod live_transcription;
pub mod model;
pub mod ocr;
pub mod pdf;
pub mod registry;
mod representation;
mod requests;
mod residency;
pub mod server;
