//! Admission, lazy loading, and residency for resolved ONNX bundles.

use std::{
    collections::BTreeMap,
    sync::{Arc, Mutex},
    time::{Duration, Instant},
};

use anyhow::{Context, Result, ensure};
use serde_json::Value;

use crate::{
    ane_scheduler::{AneAssignment, AneScheduler, AneSchedulerConfig, request_for_task},
    execution::{Device, SessionOptions},
    model::{Model as Engine, ModelBundle, OnnxTask},
    residency::{EngineLease, Residency},
};

pub struct ModelConfig {
    pub model: String,
    pub bundle: ModelBundle,
    pub options: SessionOptions,
    pub math: bool,
    pub idle_timeout: Option<Duration>,
    pub request_defaults: BTreeMap<String, Value>,
}

impl ModelConfig {
    pub fn validate(&self) -> Result<()> {
        ensure!(!self.model.trim().is_empty(), "empty ONNX model ID");
        self.options.validate()?;
        crate::requests::validate_defaults(self.bundle.task(), &self.request_defaults)
    }
}

pub struct Model {
    pub(crate) config: ModelConfig,
    residency: Residency<Engine>,
    ane_scheduler: Arc<AneScheduler>,
    failure: Arc<Mutex<Option<(Instant, String)>>>,
}

pub struct Registry {
    pub(crate) models: BTreeMap<String, Arc<Model>>,
    ane_scheduler: Arc<AneScheduler>,
}

impl Registry {
    pub fn new(configs: Vec<ModelConfig>) -> Result<Self> {
        Self::with_ane_scheduler(configs, AneScheduler::new(AneSchedulerConfig::default()))
    }

    pub fn with_ane_scheduler(
        configs: Vec<ModelConfig>,
        ane_scheduler: Arc<AneScheduler>,
    ) -> Result<Self> {
        let mut models = BTreeMap::new();
        for config in configs {
            config.validate()?;
            let id = config.model.clone();
            let model = Model::new(config, None, Arc::clone(&ane_scheduler));
            ensure!(
                models.insert(id.clone(), model).is_none(),
                "duplicate model ID: {id}"
            );
        }
        Ok(Self {
            models,
            ane_scheduler,
        })
    }

    pub fn ane_scheduler(&self) -> &Arc<AneScheduler> {
        &self.ane_scheduler
    }

    pub fn select(&self, id: &str, task: OnnxTask) -> Result<Arc<Model>> {
        let model = self
            .get(id)
            .with_context(|| format!("model is not configured: {id}"))?;
        ensure!(model.task() == task, "model does not support this task");
        Ok(model)
    }

    pub fn get(&self, id: &str) -> Option<Arc<Model>> {
        self.models.get(id).cloned()
    }

    /// Refresh idle models outside the request path. The task ends with the registry.
    pub fn start_idle_reaper(self: &Arc<Self>) {
        if self
            .models
            .values()
            .all(|model| model.config.idle_timeout.is_none())
        {
            return;
        }
        let registry = Arc::downgrade(self);
        tokio::spawn(async move {
            let mut timer = tokio::time::interval(Duration::from_secs(1));
            while let Some(registry) = registry.upgrade() {
                let now = Instant::now();
                for model in registry.models.values() {
                    let model = model.clone();
                    tokio::task::spawn_blocking(move || model.residency.evict_idle(now));
                }
                drop(registry);
                timer.tick().await;
            }
        });
    }
}

impl Model {
    fn new(
        config: ModelConfig,
        engine: Option<Engine>,
        ane_scheduler: Arc<AneScheduler>,
    ) -> Arc<Self> {
        Arc::new(Self {
            residency: Residency::new(config.idle_timeout, 32, engine),
            config,
            ane_scheduler,
            failure: Arc::new(Mutex::new(None)),
        })
    }

    /// Load before publishing a managed model. Call on the manager's blocking worker.
    pub fn load_eager(config: ModelConfig) -> Result<Arc<Self>> {
        Self::load_eager_with_scheduler(config, AneScheduler::shared_default())
    }

    /// Load before publishing a managed model using an explicit ANE scheduler.
    pub fn load_eager_with_scheduler(
        config: ModelConfig,
        ane_scheduler: Arc<AneScheduler>,
    ) -> Result<Arc<Self>> {
        config.validate()?;
        let engine = config.bundle.load_with_scheduler(
            &config.options,
            config.math,
            Arc::clone(&ane_scheduler),
        )?;
        Ok(Self::new(config, Some(engine), ane_scheduler))
    }

    pub fn ane_scheduler(&self) -> &Arc<AneScheduler> {
        &self.ane_scheduler
    }
    pub fn id(&self) -> &str {
        &self.config.model
    }

    pub fn task(&self) -> OnnxTask {
        self.config.bundle.task()
    }

    pub fn assets_ready(&self) -> bool {
        self.config.bundle.primary_file().is_file()
    }

    pub fn state(&self) -> &'static str {
        if self.recent_failure().is_some() {
            "failed"
        } else {
            self.residency.state()
        }
    }

    fn recent_failure(&self) -> Option<String> {
        self.failure.lock().ok().and_then(|failure| {
            failure
                .as_ref()
                .filter(|(at, _)| at.elapsed() < Duration::from_secs(5))
                .map(|(_, message)| message.clone())
        })
    }

    pub async fn load(&self) -> Result<()> {
        self.acquire_loaded().await.map(drop)
    }

    async fn acquire_loaded(&self) -> Result<(EngineLease<Engine>, bool)> {
        let mut lease = self.residency.acquire().await?;
        if lease.engine().is_some() {
            return Ok((lease, true));
        }
        if let Some(message) = self.recent_failure() {
            anyhow::bail!("{message}");
        }
        let bundle = self.config.bundle.clone();
        let options = self.config.options.clone();
        let math = self.config.math;
        let ane_scheduler = Arc::clone(&self.ane_scheduler);
        let failure = self.failure.clone();
        let lease = tokio::task::spawn_blocking(move || {
            let loaded = bundle.load_with_scheduler(&options, math, ane_scheduler);
            if let Ok(mut failure) = failure.lock() {
                *failure = loaded
                    .as_ref()
                    .err()
                    .map(|error| (Instant::now(), error.to_string()));
            }
            *lease.engine() = Some(loaded?);
            Ok::<_, anyhow::Error>(lease)
        })
        .await
        .context("ONNX model loading worker failed")??;
        Ok((lease, false))
    }

    pub(crate) async fn acquire(&self) -> Result<EngineLease<Engine>> {
        let (mut lease, resident_warm) = self.acquire_loaded().await?;
        if self.config.options.device == Device::Ane {
            let request =
                request_for_task(&self.config.model, self.config.bundle.task(), resident_warm);
            if let AneAssignment::Ane(grant) =
                self.ane_scheduler.schedule_async(request, None).await?
            {
                lease.attach_ane_grant(grant);
            }
        }
        Ok(lease)
    }
}
