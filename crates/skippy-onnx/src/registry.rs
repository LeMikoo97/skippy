//! Admission, lazy loading, and residency for resolved ONNX bundles.

use std::{
    collections::BTreeMap,
    sync::{Arc, Mutex},
    time::{Duration, Instant},
};

use anyhow::{Context, Result, ensure};
use serde_json::Value;
#[cfg(feature = "ane-scheduler")]
use skippy_ane_scheduler::ane_scheduler::{
    AneHostMetrics, AneHostSample, AneScheduler, AneSchedulerConfig,
};

use crate::{
    ane_coord::AneCoord,
    execution::{Device, SessionOptions},
    model::{Model as Engine, ModelBundle, OnnxTask},
    residency::{EngineLease, Residency},
};

/// Adapter allowing a shared [`AneHostMetrics`] source to satisfy [`AneSchedulerConfig::host_metrics`].
#[cfg(feature = "ane-scheduler")]
pub struct SharedAneHostMetrics<T: AneHostMetrics + Sync + ?Sized>(pub Arc<T>);

#[cfg(feature = "ane-scheduler")]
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
    ane: AneCoord,
    failure: Arc<Mutex<Option<(Instant, String)>>>,
}

pub struct Registry {
    pub(crate) models: BTreeMap<String, Arc<Model>>,
    #[cfg_attr(not(feature = "ane-scheduler"), allow(dead_code))]
    ane: AneCoord,
}

impl Registry {
    pub fn new(configs: Vec<ModelConfig>) -> Result<Self> {
        Self::with_coord(configs, AneCoord::shared_default())
    }

    #[cfg(feature = "ane-scheduler")]
    pub fn with_ane_scheduler(
        configs: Vec<ModelConfig>,
        ane_scheduler: Arc<AneScheduler>,
    ) -> Result<Self> {
        Self::with_coord(configs, AneCoord::from_scheduler(ane_scheduler))
    }

    fn with_coord(configs: Vec<ModelConfig>, ane: AneCoord) -> Result<Self> {
        let mut models = BTreeMap::new();
        for config in configs {
            config.validate()?;
            let id = config.model.clone();
            let model = Model::new(config, None, ane.clone());
            ensure!(
                models.insert(id.clone(), model).is_none(),
                "duplicate model ID: {id}"
            );
        }
        Ok(Self { models, ane })
    }

    #[cfg(feature = "ane-scheduler")]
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

    #[cfg(feature = "ane-scheduler")]
    pub fn ane_scheduler(&self) -> &Arc<AneScheduler> {
        self.ane.scheduler()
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
    fn new(config: ModelConfig, engine: Option<Engine>, ane: AneCoord) -> Arc<Self> {
        Arc::new(Self {
            residency: Residency::new(config.idle_timeout, 32, engine),
            config,
            ane,
            failure: Arc::new(Mutex::new(None)),
        })
    }

    /// Load before publishing a managed model. Call on the manager's blocking worker.
    pub fn load_eager(config: ModelConfig) -> Result<Arc<Self>> {
        Self::load_eager_with_coord(config, AneCoord::shared_default())
    }

    /// Load before publishing a managed model using an explicit [`AneScheduler`].
    #[cfg(feature = "ane-scheduler")]
    pub fn load_eager_with_scheduler(
        config: ModelConfig,
        ane_scheduler: Arc<AneScheduler>,
    ) -> Result<Arc<Self>> {
        Self::load_eager_with_coord(config, AneCoord::from_scheduler(ane_scheduler))
    }

    fn load_eager_with_coord(config: ModelConfig, ane: AneCoord) -> Result<Arc<Self>> {
        config.validate()?;
        let engine = config
            .bundle
            .load_with_coord(&config.options, config.math, ane.clone())?;
        Ok(Self::new(config, Some(engine), ane))
    }

    #[cfg(feature = "ane-scheduler")]
    pub fn ane_scheduler(&self) -> &Arc<AneScheduler> {
        self.ane.scheduler()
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
        let ane = self.ane.clone();
        let failure = self.failure.clone();
        let lease = tokio::task::spawn_blocking(move || {
            let loaded = bundle.load_with_coord(&options, math, ane);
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
        if self.config.options.device == Device::Ane
            && let Some(grant) = self
                .ane
                .schedule_model(&self.config.model, self.config.bundle.task(), resident_warm)
                .await?
        {
            lease.attach_ane_grant(grant);
        }
        Ok(lease)
    }
}

#[cfg(all(test, feature = "ane-scheduler"))]
mod tests {
    use super::*;
    use skippy_ane_scheduler::ane_plan::{
        AneCostModel, AneCostTerms, AneCostUnits, AneLimits, AneShape, AneShare, AneSlots,
        AneWorkload, ContentionCap, FallbackWait, FixedAneCost, LatencyBoundedAnePolicy,
        LatencyBoundedParams, MaxWait,
    };
    use skippy_ane_scheduler::ane_scheduler::{
        AneAssignment, AneModelKey, AnePriority, AneRequest,
    };
    use std::num::{NonZeroU32, NonZeroUsize};
    use std::sync::atomic::{AtomicBool, Ordering};

    fn ane_request_for_task(model_id: &str, task: OnnxTask, resident_warm: bool) -> AneRequest {
        let (workload, priority, units) = match task {
            OnnxTask::TextEmbedding | OnnxTask::ImageClassification => {
                (AneWorkload::CoreMlGraph, AnePriority::Interactive, 1.0)
            }
            OnnxTask::ImageTextSimilarity => (AneWorkload::CoreMlGraph, AnePriority::Normal, 6.0),
            OnnxTask::DocumentOcr => (AneWorkload::CoreMlGraph, AnePriority::Normal, 8.0),
            OnnxTask::DepthEstimation => (AneWorkload::CoreMlGraph, AnePriority::Background, 16.0),
            OnnxTask::Transcription => (AneWorkload::PackedSequence, AnePriority::Normal, 5.0),
        };
        AneRequest::new(AneModelKey::from_name(model_id), workload)
            .with_priority(priority)
            .with_units(AneCostUnits::new(units).unwrap_or(AneCostUnits::ONE))
            .with_exclusive_model(true)
            .with_cpu_fallback(false)
            .with_resident_warm(resident_warm)
    }

    struct ToggleHostMetrics(Arc<AtomicBool>);

    impl AneHostMetrics for ToggleHostMetrics {
        fn sample(&self) -> AneHostSample {
            if self.0.load(Ordering::Acquire) {
                AneHostSample {
                    memory_pressure: AneShare::new(0.95),
                    device_temperature_c: Some(82.0),
                    device_clock_share: AneShare::new(0.2),
                    ..AneHostSample::default()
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
        first_lease.attach_ane_grant(crate::ane_coord::AneSlotLease(grant));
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
