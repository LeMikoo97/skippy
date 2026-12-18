//! ONNX task mapping for the shared Apple Neural Engine coordinator.

pub use skippy_scheduler::ane_scheduler::*;

use crate::model::OnnxTask;

pub(crate) fn request_for_task(model_id: &str, task: OnnxTask, resident_warm: bool) -> AneRequest {
    let (workload, priority, units) = match task {
        OnnxTask::TextEmbedding | OnnxTask::ImageClassification => {
            (AneWorkload::CoreMlGraph, AnePriority::Interactive, 1.0)
        }
        OnnxTask::ImageTextSimilarity => (AneWorkload::CoreMlGraph, AnePriority::Normal, 6.0),
        OnnxTask::DocumentOcr => (AneWorkload::CoreMlGraph, AnePriority::Normal, 8.0),
        OnnxTask::DepthEstimation => (AneWorkload::CoreMlGraph, AnePriority::Background, 16.0),
        OnnxTask::Transcription => (AneWorkload::PackedSequence, AnePriority::Normal, 5.0),
    };
    AneRequest {
        model: AneModelKey::from_name(model_id),
        workload,
        priority,
        units: AneCostUnits::new(units).unwrap_or(AneCostUnits::ONE),
        exclusive_model: true,
        can_fallback_cpu: false,
        resident_warm,
    }
}
