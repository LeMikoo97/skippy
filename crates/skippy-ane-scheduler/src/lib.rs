//! Std-only work-unit planning and runtime scheduling coordinator for Apple
//! Neural Engine dispatches, specialised over [`skippy_offload`].

pub mod ane_plan;
pub mod ane_scheduler;

pub use ane_plan::AppleNeuralEngine;
pub use ane_scheduler::{
    AnePool, AnePoolError, AnePoolOutcome, AnePoolRunError, OffloadQueueEta, RunnerAffinity,
};
