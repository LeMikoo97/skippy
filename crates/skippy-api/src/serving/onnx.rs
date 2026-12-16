//! ONNX backends for embedders and managed Skippy listeners.

use std::{path::PathBuf, sync::Arc};

use anyhow::Result;
use axum::Router;
use skippy_inference_api::{
    InferenceRequestContext, InferenceResult, ModelObject,
    model_dispatch::{BackendLease, ModelLookup},
};
use skippy_onnx::{
    backend::Backend,
    registry::Model,
    server::{ServerState, TaskLease, TaskModelLookup, task_router},
};

use super::managed::{Loader, ManagedModels};

#[cfg(feature = "ane-scheduler")]
pub use skippy_onnx::{
    ane_plan::{AneHostMetrics, AneHostSample, NoAneHostMetrics},
    ane_scheduler::{AneScheduler, AneSchedulerConfig, AneSchedulerSnapshot},
    registry::SharedAneHostMetrics,
};
pub use skippy_onnx::{
    execution::{DeviceSelection, SessionOptions},
    model::{ModelBundle, OnnxTask, OnnxVariant},
    registry::ModelConfig,
    server::DEFAULT_MAX_BYTES,
};

/// Load a task backend for direct calls or composition with other models.
/// This performs blocking model initialization.
pub fn load(config: ModelConfig) -> Result<(ModelObject, BackendLease)> {
    Ok(Backend::entry(Model::load_eager(config)?))
}

/// Load a task backend coordinated by an explicit [`AneScheduler`].
#[cfg(feature = "ane-scheduler")]
pub fn load_with_scheduler(
    config: ModelConfig,
    ane_scheduler: Arc<AneScheduler>,
) -> Result<(ModelObject, BackendLease)> {
    Ok(Backend::entry(Model::load_eager_with_scheduler(
        config,
        ane_scheduler,
    )?))
}

/// Use the same load, drain and unload operations as other managed models.
pub fn loader(config: ModelConfig) -> Loader {
    Box::new(move || load(config))
}

/// Managed loader variant sharing an explicit [`AneScheduler`].
#[cfg(feature = "ane-scheduler")]
pub fn loader_with_scheduler(config: ModelConfig, ane_scheduler: Arc<AneScheduler>) -> Loader {
    Box::new(move || load_with_scheduler(config, ane_scheduler))
}

/// Mount discovery, embeddings, speech transcription, and the ONNX media routes
/// on the caller's listener. Requests share the registry's admission policy.
pub fn managed_router(models: ManagedModels, pdfium: Option<PathBuf>, max_bytes: usize) -> Router {
    let backend = models.backend();
    let state = ServerState::with_lookup(Arc::new(ManagedTaskLookup(models)), pdfium, max_bytes);
    skippy_inference_api::router_for(backend).merge(task_router(state))
}

struct ManagedTaskLookup(ManagedModels);

#[async_trait::async_trait]
impl TaskModelLookup for ManagedTaskLookup {
    async fn select(&self, id: &str, task: OnnxTask) -> InferenceResult<TaskLease> {
        let context = InferenceRequestContext::new();
        let lease = self.0.acquire(id, Some(&context)).await?;
        TaskLease::from_backend(lease, task, context.cancellation_token())
    }
}
