//! ONNX graph execution and native task adapters for Skippy.

pub mod adapters;
pub mod backend;
pub mod execution;
mod inference_pool;
pub mod model;
pub mod ocr;
pub mod pdf;
pub mod registry;
mod representation;
mod requests;
mod residency;
pub mod server;
