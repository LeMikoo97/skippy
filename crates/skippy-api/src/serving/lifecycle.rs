//! Model loading and backend composition shared by embedding applications.
use std::sync::Arc;
use std::time::Duration;

use anyhow::{Context, Result, ensure};
use skippy_inference_api::model_dispatch::BackendLease;
use skippy_inference_api::thinking::ThinkingControls;
use skippy_inference_api::{
    GuardrailTelemetrySink, InferenceBackend, InferenceHookPolicy, ModelObject,
};
use skippy_protocol::{LoadMode, StageConfig};
use skippy_serving::{
    EmbeddedRuntimeOptions, InferenceGuardrailsConfig, SkippyRuntimeHandle, StageShutdown,
    binary_transport::{PredictionReturnListener, WireCondition},
    embedded_openai_backend,
    frontend::{GenerationLifecycleConfig, GenerationLifecycleIngress},
    kv_integration::KvLifecycleObserver,
    serving_hooks::{ModelServingHooks, SharedModelServingHooksFactory},
    telemetry::Telemetry,
};

use super::{InferenceOptions, ModelOpenEvents, ServingTelemetryOptions, model_open};

/// Explicit inputs; product configuration, plugin loading and event storage stay outside Skippy.
pub struct ModelLoadRequest {
    pub runtime: EmbeddedRuntimeOptions,
    pub openai: InferenceOptions,
    pub open_events: ModelOpenEvents,
    pub hooks_factory: Option<SharedModelServingHooksFactory>,
    pub generation_observer: Option<Arc<dyn GenerationLifecycleIngress>>,
    pub kv_observer: Option<Arc<dyn KvLifecycleObserver>>,
    pub hook_policy: Option<Arc<dyn InferenceHookPolicy>>,
    pub guardrails: Option<InferenceGuardrailsConfig>,
    pub guardrail_telemetry: Option<Arc<dyn GuardrailTelemetrySink>>,
    pub downstream_wire_condition: WireCondition,
    pub serving_telemetry: Option<ServingTelemetryOptions>,
    pub l3_manager: Option<skippy_cache::L3CacheManager>,
}

/// Keep the native runtime and prediction listener alive for the backend's lifetime.
pub struct LoadedModelBackend {
    pub runtime: SkippyRuntimeHandle,
    pub backend: Arc<dyn InferenceBackend>,
    /// Clone before calling `serve_http_with_shutdown` to observe the running server.
    pub runtime_metrics: skippy_serving::RuntimeMetricsSource,
    pub config: StageConfig,
    pub prediction_return_listener: Option<PredictionReturnListener>,
    /// Render-only observations of the reasoning controls the selected template
    /// reacts to, keyed by artifact/template/renderer. Skippy names and produces
    /// these; the host only carries them to `/v1/models`. See
    /// [`skippy_serving::thinking_probe`] for what they can and cannot claim.
    pub thinking: Option<ThinkingControls>,
    telemetry: Telemetry,
    /// Stops the stage scheduler with its shutdown prefix flush. Every unload
    /// path ends in this type's drop, so the flush runs before the fields
    /// release the backend and its durable record worker.
    stage_shutdown: StageShutdown,
    _device_reservation: Option<crate::placement::DeviceReservation>,
}

/// The longest an unload waits for the scheduler to stop when its worker
/// published no deadline of its own, as when no shutdown flush is configured.
/// Once a flush begins, the scheduler publishes its deadline
/// (`kv_cache.persistence.shutdown_flush.timeout_ms`, 5 s by default) and the
/// wait ends there: the flush, the durable writer's drain and this join share
/// that one budget instead of adding a bound each.
const STAGE_SHUTDOWN_JOIN_TIMEOUT: Duration = Duration::from_secs(30);

impl Drop for LoadedModelBackend {
    fn drop(&mut self) {
        if !self
            .stage_shutdown
            .flush_and_join(STAGE_SHUTDOWN_JOIN_TIMEOUT)
        {
            tracing::warn!(
                "stage scheduler did not stop within its shutdown deadline (at most {:?}); the prefix flush may be incomplete",
                STAGE_SHUTDOWN_JOIN_TIMEOUT
            );
        }
    }
}

/// A loaded model as a listener or registry serves it. The model's GGUF picks
/// the variant, so serving paths load through
/// [`ModelLoadRequest::load_served`] and never choose a loader themselves.
pub enum ServedModel {
    /// A llama stage runtime behind the OpenAI surface.
    Stage(Box<LoadedModelBackend>),
    /// A native decision model. Its backend owns the weights and serves
    /// decisions only.
    Decision(Arc<dyn InferenceBackend>),
}

/// Boundaries of one target stage-runtime load attempt, before draft attachment.
#[derive(Clone, Copy, Debug)]
pub enum StageRuntimeLoad {
    Starting,
    Finished,
}

type StageRuntimeObserver<'a> = Option<&'a mut dyn FnMut(StageRuntimeLoad)>;

impl ModelLoadRequest {
    /// Load the backend this model's GGUF calls for: its native decision
    /// backend when the metadata names one, otherwise the stage runtime, with
    /// `draft` tried first as the default DFlash draft. [`Self::load`] opens
    /// the stage runtime whatever the GGUF holds.
    pub fn load_served(
        self,
        draft: Option<&crate::speculative::PreparedDraft>,
    ) -> Result<ServedModel> {
        self.load_served_inner(draft, None)
    }

    /// Load a stage-backed model with synchronous observations around each target load.
    /// A fallback from a default draft opens a fresh target and reports a new attempt.
    pub fn load_served_with_stage_observer(
        self,
        draft: Option<&crate::speculative::PreparedDraft>,
        mut observe: impl FnMut(StageRuntimeLoad),
    ) -> Result<ServedModel> {
        self.load_served_inner(draft, Some(&mut observe))
    }

    fn load_served_inner(
        mut self,
        draft: Option<&crate::speculative::PreparedDraft>,
        mut observe: StageRuntimeObserver<'_>,
    ) -> Result<ServedModel> {
        if let Some(backend) = super::decision_model::open(&self, observe.is_some())? {
            return Ok(ServedModel::Decision(backend));
        }
        let loaded = match draft {
            Some(draft) => self.load_draft_candidate(draft, &mut observe),
            None => {
                let mut open_events = std::mem::take(&mut self.open_events);
                self.load_attempt(&mut open_events, &mut observe)
            }
        }?;
        Ok(ServedModel::Stage(Box::new(loaded)))
    }

    /// Try a verified default DFlash draft, then retry the original plan only
    /// when the runtime cannot attach the draft.
    pub fn load_with_default_draft(
        self,
        draft: &crate::speculative::PreparedDraft,
    ) -> Result<LoadedModelBackend> {
        self.load_draft_candidate(draft, &mut None)
    }

    fn load_draft_candidate(
        mut self,
        draft: &crate::speculative::PreparedDraft,
        observe: &mut StageRuntimeObserver<'_>,
    ) -> Result<LoadedModelBackend> {
        let mut open_events = std::mem::take(&mut self.open_events);
        let mut candidate = self.draft_candidate();
        draft.apply_to(&mut candidate.openai);
        candidate.runtime.config.native_mtp_enabled = false;
        candidate.runtime.mtp_source = skippy_runtime::MtpSource::Disabled;
        match candidate.load_attempt(&mut open_events, observe) {
            Err(error) if skippy_serving::DFlashDraftAttachFailed::caused(&error) => {
                tracing::warn!(%error, provenance = ?draft.provenance(), "default DFlash draft could not attach");
                self.load_attempt(&mut open_events, observe)
            }
            result => result,
        }
    }

    fn draft_candidate(&self) -> Self {
        Self {
            runtime: self.runtime.clone(),
            openai: self.openai.clone(),
            open_events: ModelOpenEvents::Disabled,
            hooks_factory: self.hooks_factory.clone(),
            generation_observer: self.generation_observer.clone(),
            kv_observer: self.kv_observer.clone(),
            hook_policy: self.hook_policy.clone(),
            guardrails: self.guardrails.clone(),
            guardrail_telemetry: self.guardrail_telemetry.clone(),
            downstream_wire_condition: self.downstream_wire_condition,
            serving_telemetry: self.serving_telemetry.clone(),
            l3_manager: self.l3_manager.clone(),
        }
    }

    /// Bind a model to the chosen accelerator and retain its capacity while
    /// the loaded model is alive. Dropping an unsuccessful or cancelled load
    /// releases the reservation.
    pub fn load_with_placement(
        mut self,
        allocator: &crate::placement::DeviceAllocator,
        placement: &crate::placement::PlacementRequest,
        required_bytes: u64,
    ) -> Result<LoadedModelBackend> {
        ensure!(
            self.runtime.config.n_gpu_layers != 0,
            "GPU placement requires GPU layer offload"
        );
        let reservation = allocator.reserve(placement, required_bytes)?;
        self.runtime.config.selected_device = Some(reservation.device().clone());
        let mut loaded = self.load()?;
        loaded._device_reservation = Some(reservation);
        Ok(loaded)
    }

    /// Load and compose the backend. Observations are best-effort and the
    /// returned result settles the load.
    pub fn load(mut self) -> Result<LoadedModelBackend> {
        let mut open_events = std::mem::take(&mut self.open_events);
        self.load_attempt(&mut open_events, &mut None)
    }

    fn load_attempt(
        self,
        open_events: &mut ModelOpenEvents,
        observe: &mut StageRuntimeObserver<'_>,
    ) -> Result<LoadedModelBackend> {
        match open_events {
            ModelOpenEvents::Disabled => self.load_inner(SkippyRuntimeHandle::load, observe),
            ModelOpenEvents::Enabled(observer) => {
                model_open::run_observed(observer.as_mut(), |queue| {
                    self.load_inner(
                        |options| SkippyRuntimeHandle::load_with_open_events(options, queue),
                        observe,
                    )
                })
            }
        }
    }

    fn load_inner(
        mut self,
        load_runtime: impl FnOnce(EmbeddedRuntimeOptions) -> Result<SkippyRuntimeHandle>,
        observe: &mut StageRuntimeObserver<'_>,
    ) -> Result<LoadedModelBackend> {
        self.size_recurrent_rollback();
        let config = self.runtime.config.clone();
        ensure!(
            config.stage_index == 0 && config.layer_start == 0 && config.upstream.is_none(),
            "OpenAI model loading requires stage 0"
        );
        ensure!(
            config.load_mode != LoadMode::LayerPackage,
            "layer-package schema v1 is offline-only; split serving requires package-v2 graph admission"
        );
        let settings = self
            .serving_telemetry
            .unwrap_or_else(|| ServingTelemetryOptions {
                metrics_otlp_grpc: self.runtime.metrics_otlp_grpc.clone(),
                queue_capacity: self.runtime.telemetry_queue_capacity,
                level: self.runtime.telemetry_level,
            });
        let telemetry = Telemetry::new(
            settings.metrics_otlp_grpc,
            settings.queue_capacity,
            config.clone(),
            settings.level,
        );
        if let Some(observe) = observe.as_mut() {
            observe(StageRuntimeLoad::Starting);
        }
        let runtime = load_runtime(self.runtime);
        if let Some(observe) = observe.as_mut() {
            observe(StageRuntimeLoad::Finished);
        }
        let runtime = runtime.with_context(|| {
            format!(
                "load Skippy runtime for model {} from {:?}",
                config.model_id, config.model_path
            )
        })?;
        let hooks = resolve_hooks(
            self.hooks_factory.as_ref(),
            &runtime,
            self.generation_observer,
            self.kv_observer,
        )?;
        let prediction_return_listener = if config.downstream.is_some() {
            Some(PredictionReturnListener::start(config.bind_addr.parse()?)?)
        } else {
            None
        };
        let mut args = self.openai.build(
            ([127, 0, 0, 1], 0).into(),
            config.clone(),
            runtime.runtime(),
            telemetry.clone(),
            self.hook_policy,
        );
        // The loaded graph, not a caller's width estimate, binds the stage boundary.
        if config.downstream.is_some() {
            args.activation_width = runtime
                .output_activation_boundary()
                .context("stage 0 graph did not expose its output activation boundary")?
                .primary_token_width("output")?;
        }
        args.prediction_returns = prediction_return_listener
            .as_ref()
            .map(PredictionReturnListener::hub);
        args.downstream_wire_condition = self.downstream_wire_condition;
        args.generation_receipt = hooks.generation_receipt();
        args.generation_lifecycle = hooks.generation_lifecycle();
        args.linear_proposal_ingress = hooks.linear_proposal_ingress();
        args.kv_lifecycle_observer = hooks.kv_lifecycle_observer();
        args.l3_manager = self.l3_manager;
        let binding = match hooks.stage_coordinator() {
            Some(coordinator) => args.into_backend_with_stage_coordinator(coordinator),
            None => embedded_openai_backend(args),
        }
        .context("construct Skippy OpenAI backend")?;
        // Skippy owns the probe; the host only carries the observation through.
        let thinking = binding.thinking.clone();
        let stage_shutdown = binding.stage_shutdown;
        let backend = match self.guardrails {
            Some(guardrails) => guardrails.wrap_backend_with_telemetry(
                binding.backend,
                Some(usize::try_from(config.ctx_size).unwrap_or(usize::MAX)),
                self.guardrail_telemetry,
            ),
            None => binding.backend,
        };
        Ok(LoadedModelBackend {
            runtime,
            backend,
            runtime_metrics: binding.runtime_metrics,
            config,
            prediction_return_listener,
            thinking,
            telemetry,
            stage_shutdown,
            _device_reservation: None,
        })
    }
}

impl ModelLoadRequest {
    /// Size the target before any proposal model attaches or verification runs.
    fn size_recurrent_rollback(&mut self) {
        let planned = self.openai.speculative.recurrent_rollback_tokens(
            self.openai
                .native_mtp_enabled
                .then_some(self.openai.native_mtp_max_tokens),
            self.openai
                .draft_model_path
                .as_ref()
                .map(|_| self.openai.speculative_window),
        );
        self.runtime.recurrent_rollback_tokens =
            self.runtime.recurrent_rollback_tokens.max(planned);
    }
}

fn resolve_hooks(
    factory: Option<&SharedModelServingHooksFactory>,
    runtime: &SkippyRuntimeHandle,
    generation_observer: Option<Arc<dyn GenerationLifecycleIngress>>,
    kv_observer: Option<Arc<dyn KvLifecycleObserver>>,
) -> Result<ModelServingHooks> {
    let mut hooks = match factory {
        Some(factory) => factory
            .create(
                runtime
                    .tokenizer_capability()
                    .context("loaded Skippy runtime cannot provide its tokenizer capability")?,
                generation_observer,
            )
            .context("serving hook factory rejected the loaded model")?,
        None => match generation_observer {
            Some(observer) => ModelServingHooks::default()
                .with_generation_lifecycle(GenerationLifecycleConfig::from_ingress(observer)),
            None => ModelServingHooks::default(),
        },
    };
    if let Some(observer) = kv_observer {
        hooks = hooks.with_kv_lifecycle_observer(observer);
    }
    Ok(hooks)
}

impl LoadedModelBackend {
    pub async fn serve_http_with_shutdown(
        self,
        bind_addr: std::net::SocketAddr,
        shutdown: impl std::future::Future<Output = ()> + Send + 'static,
    ) -> Result<()> {
        let tokenizer = self
            .runtime
            .tokenizer_capability()
            .context("construct tokenizer capability for OpenAI serving")?;
        let result = skippy_serving::frontend::serve_openai_backend_with_shutdown(
            bind_addr,
            self.backend.clone(),
            tokenizer,
            self.telemetry.clone(),
            shutdown,
        )
        .await;
        // The drop stops the scheduler with its prefix flush before the
        // backend and its durable record worker go away.
        drop(self);
        result
    }
}

impl ServedModel {
    pub fn backend(&self) -> &Arc<dyn InferenceBackend> {
        match self {
            Self::Stage(loaded) => &loaded.backend,
            Self::Decision(backend) => backend,
        }
    }

    /// Reasoning controls to publish on `/v1/models`. A decision model renders
    /// no chat template, so it has none.
    pub fn thinking(&self) -> Option<ThinkingControls> {
        match self {
            Self::Stage(loaded) => loaded.thinking.clone(),
            Self::Decision(_) => None,
        }
    }

    pub(super) fn model_object(&self, id: String) -> Result<ModelObject> {
        Ok(ModelObject::try_new(id)?
            .with_thinking(self.thinking())
            .with_context_window_tokens(self.backend().context_window_tokens()))
    }

    /// Hand the backend to a model registry. The lease keeps a stage runtime
    /// alive through every request and stream; a decision backend owns its
    /// native model itself.
    pub fn into_lease(self) -> BackendLease {
        match self {
            Self::Stage(loaded) => {
                let loaded: Arc<LoadedModelBackend> = Arc::from(loaded);
                BackendLease::new(loaded.backend.clone(), loaded)
            }
            Self::Decision(backend) => BackendLease::new(backend, Arc::new(())),
        }
    }

    /// Serve this model alone on `bind_addr` until `shutdown` resolves.
    pub async fn serve_http_with_shutdown(
        self,
        bind_addr: std::net::SocketAddr,
        shutdown: impl std::future::Future<Output = ()> + Send + 'static,
    ) -> Result<()> {
        match self {
            Self::Stage(stage) => stage.serve_http_with_shutdown(bind_addr, shutdown).await,
            Self::Decision(backend) => {
                let listener = tokio::net::TcpListener::bind(bind_addr).await?;
                skippy_inference_api::model_dispatch::serve_models(listener, backend, shutdown)
                    .await?;
                Ok(())
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn request() -> ModelLoadRequest {
        let config: StageConfig = serde_json::from_value(skippy_config::example_config()).unwrap();
        ModelLoadRequest {
            openai: InferenceOptions::direct_single_stage_defaults(
                config.model_id.clone(),
                32,
                1,
                false,
            ),
            runtime: EmbeddedRuntimeOptions {
                config,
                topology: None,
                n_threads: None,
                n_threads_batch: None,
                mtp_source: skippy_runtime::MtpSource::Disabled,
                recurrent_rollback_tokens: 0,
                metrics_otlp_grpc: None,
                trace: Default::default(),
                telemetry_queue_capacity: 0,
                telemetry_level: skippy_serving::telemetry::TelemetryLevel::Off,
                session_lifecycle_observer: None,
                receipts: None,
                local_stream_mode: skippy_inference_api::LocalStreamMode::Legacy,
            },
            open_events: ModelOpenEvents::Disabled,
            hooks_factory: None,
            generation_observer: None,
            kv_observer: None,
            hook_policy: None,
            guardrails: None,
            guardrail_telemetry: None,
            downstream_wire_condition: WireCondition::new(0.0, None).unwrap(),
            serving_telemetry: None,
            l3_manager: None,
        }
    }

    #[test]
    fn a_dflash_plan_sizes_the_target_rollback_to_its_window() {
        let mut without_dflash = request();
        without_dflash.size_recurrent_rollback();
        assert_eq!(without_dflash.runtime.recurrent_rollback_tokens, 0);

        for (cap, depth) in [(15, 16), (6, 7)] {
            let mut request = request();
            request.openai.speculative.dflash = Some(skippy_serving::DFlashProposalConfig {
                draft_model_path: "draft-dflash.gguf".into(),
                max_draft_tokens: Some(cap),
                target_layers: Vec::new(),
                context_window: None,
                feature_encoding: None,
            });
            request.size_recurrent_rollback();
            assert_eq!(
                request.runtime.recurrent_rollback_tokens, depth,
                "cap {cap}"
            );
        }
    }

    #[test]
    fn rollback_plan_covers_mtp_and_external_draft_before_open() {
        let mut request = request();
        request.openai.native_mtp_enabled = true;
        request.openai.native_mtp_max_tokens = 9;
        request.size_recurrent_rollback();
        assert_eq!(request.runtime.recurrent_rollback_tokens, 10);

        request.openai.native_mtp_enabled = false;
        request.openai.draft_model_path = Some("draft.gguf".into());
        request.openai.speculative_window = 12;
        request.size_recurrent_rollback();
        assert_eq!(request.runtime.recurrent_rollback_tokens, 12);
        request.runtime.recurrent_rollback_tokens = 20;
        request.size_recurrent_rollback();
        assert_eq!(request.runtime.recurrent_rollback_tokens, 20);
    }

    #[test]
    fn worker_stage_is_rejected_before_native_loading() {
        let mut request = request();
        request.runtime.config.stage_index = 1;
        request.runtime.config.layer_start = 1;
        request.runtime.config.model_path = Some("missing.gguf".into());
        let error = request
            .load()
            .err()
            .expect("worker is not an OpenAI entrypoint");
        assert!(error.to_string().contains("requires stage 0"));
    }

    #[test]
    fn stage_zero_with_an_upstream_is_rejected_before_native_loading() {
        let mut request = request();
        request.runtime.config.upstream = Some(skippy_protocol::PeerConfig {
            persistent_lane_marker: false,
            stage_id: "foreign-stage".into(),
            stage_index: 1,
            endpoint: "127.0.0.1:19001".into(),
        });
        request.open_events = ModelOpenEvents::Enabled(None);
        let error = request.load().err().expect("ambiguous stage zero accepted");
        assert!(error.to_string().contains("requires stage 0"));
    }

    #[test]
    fn legacy_package_is_rejected_before_native_loading_or_event_callbacks() {
        let mut request = request();
        request.runtime.config.load_mode = LoadMode::LayerPackage;
        request.open_events = ModelOpenEvents::Enabled(None);
        let error = request
            .load()
            .err()
            .expect("legacy package must fail closed");
        assert!(error.to_string().contains("package-v2 graph admission"));
    }

    /// A header-only GGUF that declares `architecture` and nothing else.
    fn gguf_declaring(architecture: &str) -> Vec<u8> {
        fn string(bytes: &mut Vec<u8>, value: &str) {
            bytes.extend_from_slice(&(value.len() as u64).to_le_bytes());
            bytes.extend_from_slice(value.as_bytes());
        }
        let mut bytes = Vec::from(*b"GGUF");
        // Version 3, no tensors, one string key.
        bytes.extend_from_slice(&3u32.to_le_bytes());
        bytes.extend_from_slice(&0u64.to_le_bytes());
        bytes.extend_from_slice(&1u64.to_le_bytes());
        string(&mut bytes, "general.architecture");
        bytes.extend_from_slice(&8u32.to_le_bytes());
        string(&mut bytes, architecture);
        bytes
    }

    /// A worker-stage request for a GGUF declaring `architecture`. Each loader
    /// refuses a worker stage before any native call, in its own words, so the
    /// refusal names the loader the request reached.
    fn worker_request(directory: &std::path::Path, architecture: &str) -> ModelLoadRequest {
        let model = directory.join(format!("{architecture}.gguf"));
        std::fs::write(&model, gguf_declaring(architecture)).unwrap();
        let mut request = request();
        request.runtime.config.stage_index = 1;
        request.runtime.config.layer_start = 1;
        request.runtime.config.model_path = Some(model.to_string_lossy().into_owned());
        request
    }

    fn refusal<T>(loaded: Result<T>) -> String {
        format!("{:#}", loaded.err().expect("the load must be refused"))
    }

    #[test]
    fn the_gguf_chooses_between_the_decision_and_stage_loaders() {
        let directory = tempfile::tempdir().unwrap();
        let clef = worker_request(directory.path(), "clef").load_served(None);
        assert!(refusal(clef).contains("Clef requires the complete model"));
        let llama = worker_request(directory.path(), "llama").load_served(None);
        assert!(refusal(llama).contains("requires stage 0"));
    }

    #[test]
    fn registries_load_a_decision_gguf_through_its_own_loader() {
        use crate::serving::{
            managed::ManagedModels,
            multi_model::{LocalModelDefinition, MultiModelServer},
        };
        let directory = tempfile::tempdir().unwrap();
        let managed =
            ManagedModels::local_loader("clef".into(), worker_request(directory.path(), "clef"))();
        assert!(refusal(managed).contains("Clef requires the complete model"));
        let listed = MultiModelServer::load(
            vec![LocalModelDefinition {
                id: "clef".into(),
                request: worker_request(directory.path(), "clef"),
            }],
            None,
        );
        assert!(refusal(listed).contains("Clef requires the complete model"));
    }

    #[test]
    fn a_decision_gguf_refuses_an_oversized_context_before_its_weights_load() {
        let directory = tempfile::tempdir().unwrap();
        let model = directory.path().join("clef.gguf");
        std::fs::write(&model, gguf_declaring("clef")).unwrap();
        let mut request = request();
        request.runtime.config.model_path = Some(model.to_string_lossy().into_owned());
        request.runtime.config.ctx_size = 32_768;
        assert!(refusal(request.load_served(None)).contains("ctx_size 32768"));
    }
}
