//! Admission, lazy loading, and residency for resolved ONNX bundles.

use std::{
    collections::BTreeMap,
    sync::{Arc, Mutex},
    time::{Duration, Instant},
};

use anyhow::{Context, Result, ensure};
use serde_json::Value;
use skippy_ane_scheduler::ane_scheduler::{
    AneAssignment, AneHostMetrics, AneHostSample, AneScheduler, AneSchedulerConfig,
};

use crate::{
    execution::{Device, SessionOptions},
    model::{Model as Engine, ModelBundle, OnnxTask, ane_request_for_task},
    residency::{EngineLease, Residency},
};

/// Adapter allowing a shared [`AneHostMetrics`] source to satisfy [`AneSchedulerConfig::host_metrics`].
pub struct SharedAneHostMetrics<T: AneHostMetrics + Sync + ?Sized>(pub Arc<T>);

impl<T: AneHostMetrics + Sync + ?Sized> AneHostMetrics for SharedAneHostMetrics<T> {
    fn sample(&self) -> AneHostSample {
        self.0.sample()
    }
}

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
        Self::with_ane_scheduler(configs, AneScheduler::shared_default())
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

    pub fn with_host_metrics(
        configs: Vec<ModelConfig>,
        host_metrics: Box<dyn AneHostMetrics>,
    ) -> Result<Self> {
        Self::with_ane_scheduler(
            configs,
            AneScheduler::new(AneSchedulerConfig {
                host_metrics,
                ..AneSchedulerConfig::default()
            }),
        )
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

    /// Load before publishing a managed model using an explicit [`AneScheduler`].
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
                ane_request_for_task(&self.config.model, self.config.bundle.task(), resident_warm);
            if let AneAssignment::Ane(grant) =
                self.ane_scheduler.schedule_async(request, None).await?
            {
                lease.attach_ane_grant(grant);
            }
        }
        Ok(lease)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use skippy_ane_scheduler::ane_plan::{
        AneCostModel, AneCostTerms, AneLimits, AneShape, AneShare, AneSlots, AneWorkload,
        ContentionCap, FallbackWait, FixedAneCost, LatencyBoundedAnePolicy, LatencyBoundedParams,
        MaxWait,
    };
    use skippy_ane_scheduler::ane_scheduler::{AneModelKey, AnePriority, AneRequest};
    use std::num::{NonZeroU32, NonZeroUsize};
    use std::sync::atomic::{AtomicBool, Ordering};

    struct ToggleHostMetrics(Arc<AtomicBool>);

    impl AneHostMetrics for ToggleHostMetrics {
        fn sample(&self) -> AneHostSample {
            if self.0.load(Ordering::Acquire) {
                AneHostSample {
                    memory_pressure: AneShare::new(0.95),
                    device_temperature_c: Some(82.0),
                    device_clock_share: AneShare::new(0.2),
                }
            } else {
                AneHostSample::default()
            }
        }
    }

    struct HostAwareCostModel {
        base: FixedAneCost,
        pressure_scale: f64,
    }

    impl AneCostModel for HostAwareCostModel {
        fn predict(&self, shape: &AneShape) -> Duration {
            let base = self.base.predict(shape);
            if shape.concurrency.get() > 1 {
                Duration::from_secs_f64(base.as_secs_f64() * self.pressure_scale)
            } else {
                base
            }
        }

        fn observe(&mut self, shape: &AneShape, actual: Duration) {
            self.base.observe(shape, actual);
        }

        fn terms(&self) -> Option<AneCostTerms> {
            self.base.terms()
        }

        fn set_terms(&mut self, terms: AneCostTerms) {
            self.base.set_terms(terms);
        }

        fn note_host(&mut self, host: &AneHostSample) {
            self.pressure_scale = host
                .device_clock_share
                .map_or(1.0, |share| 1.0 / share.get().max(0.1));
        }
    }

    fn model_config(id: &str, task: OnnxTask, device: Device) -> ModelConfig {
        ModelConfig {
            model: id.to_owned(),
            bundle: ModelBundle::absent_for_test(task),
            options: SessionOptions {
                device,
                cpu_threads: 1,
                diagnostics: None,
            },
            math: false,
            idle_timeout: None,
            request_defaults: BTreeMap::new(),
        }
    }

    #[tokio::test]
    async fn registry_scheduler_serializes_ane_grants_and_releases_on_lease_drop() {
        let device = if cfg!(all(feature = "coreml", target_os = "macos")) {
            Device::Ane
        } else {
            Device::Cpu
        };
        let scheduler = AneScheduler::new(AneSchedulerConfig {
            limits: AneLimits {
                max_in_flight: AneSlots::new(NonZeroUsize::new(1).unwrap()),
                max_batch_pick: NonZeroUsize::new(1).unwrap(),
                max_per_model: NonZeroUsize::new(1).unwrap(),
            },
            ..AneSchedulerConfig::default()
        });
        let registry = Registry::with_ane_scheduler(
            vec![
                model_config("clip-a", OnnxTask::ImageTextSimilarity, device),
                model_config("embed-b", OnnxTask::TextEmbedding, device),
            ],
            Arc::clone(&scheduler),
        )
        .unwrap();
        assert!(Arc::ptr_eq(registry.ane_scheduler(), &scheduler));

        let clip = registry
            .select("clip-a", OnnxTask::ImageTextSimilarity)
            .unwrap();
        let embed = registry.select("embed-b", OnnxTask::TextEmbedding).unwrap();

        let mut first_lease = clip.residency.acquire().await.unwrap();
        let AneAssignment::Ane(grant) = scheduler
            .schedule_async(ane_request_for_task(clip.id(), clip.task(), true), None)
            .await
            .unwrap()
        else {
            panic!("expected ANE grant");
        };
        first_lease.attach_ane_grant(grant);
        assert_eq!(scheduler.snapshot().active, 1);

        let sched_wait = Arc::clone(&scheduler);
        let embed_id = embed.id().to_owned();
        let embed_task = embed.task();
        let waiter = tokio::spawn(async move {
            sched_wait
                .schedule_async(ane_request_for_task(&embed_id, embed_task, true), None)
                .await
        });
        tokio::time::sleep(Duration::from_millis(20)).await;
        assert_eq!(scheduler.snapshot().waiting, 1);

        drop(first_lease);
        let second = waiter.await.unwrap().unwrap();
        assert!(matches!(second, AneAssignment::Ane(_)));
        drop(second);
        assert_eq!(scheduler.snapshot().active, 0);
        assert_eq!(scheduler.snapshot().waiting, 0);
    }

    #[test]
    fn host_metrics_throttles_background_depth_under_pressure() {
        let pressure = Arc::new(AtomicBool::new(false));
        let metrics = Arc::new(ToggleHostMetrics(Arc::clone(&pressure)));
        let registry = Registry::with_host_metrics(
            vec![model_config(
                "depth",
                OnnxTask::DepthEstimation,
                Device::Cpu,
            )],
            Box::new(SharedAneHostMetrics(Arc::clone(&metrics))),
        )
        .unwrap();
        assert_eq!(registry.ane_scheduler().snapshot().max_in_flight, 4);

        let scheduler = AneScheduler::new(AneSchedulerConfig {
            limits: AneLimits {
                max_in_flight: AneSlots::new(NonZeroUsize::new(2).unwrap()),
                max_batch_pick: NonZeroUsize::new(2).unwrap(),
                max_per_model: NonZeroUsize::new(1).unwrap(),
            },
            policy: Box::new(LatencyBoundedAnePolicy::new(LatencyBoundedParams {
                contention_cap: ContentionCap::from_millis(NonZeroU32::new(15).unwrap()),
                max_wait: MaxWait::DEFAULT,
                fallback_wait: FallbackWait::IMMEDIATE,
                ..LatencyBoundedParams::default()
            })),
            cost: Box::new(HostAwareCostModel {
                base: FixedAneCost::default(),
                pressure_scale: 1.0,
            }),
            shared_terms: None,
            host_metrics: Box::new(SharedAneHostMetrics(Arc::clone(&metrics))),
        });

        // Hold one active interactive slot (e.g. DFlash or TextEmbedding).
        let active = scheduler
            .try_schedule_sync(
                AneRequest::new(
                    AneModelKey::from_name("dflash"),
                    AneWorkload::SpeculativeDraft,
                )
                .with_priority(AnePriority::Interactive),
            )
            .unwrap()
            .unwrap();
        assert!(matches!(active, AneAssignment::Ane(_)));

        // Without pressure, a heavy background Depth job fits alongside the active slot.
        let depth_req =
            ane_request_for_task("depth", OnnxTask::DepthEstimation, true).with_cpu_fallback(true);
        let under_calm = scheduler.try_schedule_sync(depth_req).unwrap().unwrap();
        assert!(matches!(under_calm, AneAssignment::Ane(_)));
        drop(under_calm);

        // When host metrics signal contention/TPOT climb, Depth sheds to CPU fallback.
        pressure.store(true, Ordering::Release);
        let under_pressure = scheduler.try_schedule_sync(depth_req).unwrap().unwrap();
        assert!(matches!(under_pressure, AneAssignment::CpuFallback));

        // While Depth was throttled, a lightweight interactive embedding request still fits.
        let embed_req = ane_request_for_task("embed", OnnxTask::TextEmbedding, true);
        let interactive = scheduler.try_schedule_sync(embed_req).unwrap().unwrap();
        assert!(matches!(interactive, AneAssignment::Ane(_)));
        drop(interactive);
        drop(active);

        let held_reasons = scheduler.snapshot().telemetry;
        assert!(
            held_reasons
                .iter()
                .any(|(name, value)| *name == "routed_cpu_fallback" && *value >= 1.0)
        );
    }
}
