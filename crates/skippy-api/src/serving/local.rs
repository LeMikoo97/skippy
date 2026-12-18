//! Standalone HTTP serving through the same lifecycle used by embedding applications.
use super::{InferenceOptions, ModelLoadRequest, ModelOpenEvents};
use anyhow::{Result, bail};
use skippy_protocol::{StageConfig, StageTopology};
use skippy_serving::{EmbeddedRuntimeOptions, SpeculativeDecodeConfig};
use std::{future::Future, net::SocketAddr, path::PathBuf};

/// Node disk cache settings, resolved by the caller from its configuration.
#[derive(Clone)]
pub struct LocalDiskCacheOptions {
    pub directory: PathBuf,
    pub budget: skippy_cache::disk_policy::DiskCacheBudget,
    pub minimum_free_bytes: u64,
    /// The cap on the loaded model's own records inside the node's root,
    /// registered on the shared manager once it is acquired. `None` leaves
    /// the model under the node-wide budget alone.
    pub model_limits: Option<LocalModelDiskLimits>,
}

/// One model's cap on its own records in the node's disk cache root.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LocalModelDiskLimits {
    /// The model's numerical identity, as the manifests it writes name it.
    pub model_identity: String,
    pub limits: skippy_cache::ModelLimits,
}

impl LocalDiskCacheOptions {
    /// Acquire the node's shared manager for this root and register the
    /// model's cap on it. The manager is shared by every model the node
    /// serves from the root, so the registration is what makes a cap take
    /// effect; a registration that fails leaves the model under the node-wide
    /// budget alone rather than without a cache. A budget pass on the root
    /// ranks its victims through the scheduler's eviction policy.
    pub fn acquire(self) -> Option<skippy_cache::L3CacheManager> {
        let manager = match skippy_cache::disk_policy::acquire_disk_cache_with_eviction_ranker(
            &self.directory,
            self.budget,
            self.minimum_free_bytes,
            std::sync::Arc::new(skippy_serving::kv_integration::SchedulerL3EvictionRanker),
        ) {
            Ok(Some(manager)) => manager,
            Ok(None) => return None,
            Err(error) => {
                tracing::warn!(%error, "disk prompt cache unavailable; using cold prefill");
                return None;
            }
        };
        if let Some(model) = &self.model_limits
            && let Err(error) = manager.update_model_limits(&model.model_identity, model.limits)
        {
            tracing::warn!(
                %error,
                model_identity = %model.model_identity,
                "per-model disk cache budget not enforced; the node-wide budget alone applies"
            );
        }
        Some(manager)
    }
}

/// Prepared local OpenAI serving options. Model acquisition and argument parsing belong to callers.
pub struct LocalOpenAiOptions {
    pub tuning: skippy_serving::settings::ServingTuning,
    pub config: StageConfig,
    pub topology: Option<StageTopology>,
    pub speculative: Option<SpeculativeDecodeConfig>,
    pub bind_addr: SocketAddr,
    pub model_id: Option<String>,
    pub default_max_tokens: u32,
    pub generation_concurrency: Option<usize>,
    pub adaptive_generation_concurrency: bool,
    pub adaptive_generation_min_concurrency: Option<usize>,
    pub generation_queue_capacity: Option<usize>,
    pub generation_admission_timeout_secs: u64,
    pub prefill_chunk_size: usize,
    pub prefill_chunk_policy: String,
    pub prefill_chunk_schedule: Option<String>,
    pub prefill_adaptive_start: usize,
    pub prefill_adaptive_step: usize,
    pub prefill_adaptive_max: usize,
    pub prefill_adaptive_target_ms: f64,
    pub metrics_otlp_grpc: Option<String>,
    pub trace: skippy_serving::telemetry::TraceOptions,
    pub telemetry_queue_capacity: usize,
    pub telemetry_level: skippy_serving::telemetry::TelemetryLevel,
    pub openai_guardrails: skippy_serving::frontend::InferenceGuardrailsMode,
    pub model_open_events: ModelOpenEvents,
    pub disk_cache: Option<LocalDiskCacheOptions>,
}

impl LocalOpenAiOptions {
    /// Keep the target's native MTP or plain decode baseline when a higher
    /// priority package or catalog default owns the draft choice.
    pub fn keep_native_speculation_default(&mut self) {
        self.speculative = Some(
            InferenceOptions::embedded_stage_defaults(
                None,
                self.default_max_tokens,
                1,
                0,
                self.config.native_mtp_enabled,
            )
            .speculative,
        );
    }

    pub fn resolved_openai_options(&self) -> Result<InferenceOptions> {
        self.tuning.validate()?;
        skippy_config::validate_config(&self.config, self.topology.as_ref())?;
        if self.config.downstream.is_some() {
            bail!(
                "serve-openai local backend requires a final/single-stage config with no downstream"
            );
        }
        if self.prefill_chunk_size == 0 {
            bail!("--prefill-chunk-size must be greater than zero");
        }
        if self.generation_concurrency == Some(0) {
            bail!("--generation-concurrency must be greater than zero");
        }
        let concurrency = self
            .generation_concurrency
            .unwrap_or_else(|| usize::try_from(self.config.lane_count).unwrap_or(usize::MAX));
        let adaptive_minimum =
            skippy_serving::frontend::resolve_adaptive_generation_min_concurrency(
                self.adaptive_generation_concurrency,
                self.adaptive_generation_min_concurrency,
                concurrency,
                "--adaptive-generation-min-concurrency",
            )?;
        if let Some(speculative) = self.speculative.as_ref() {
            speculative.validate()?;
        }
        let mut openai = InferenceOptions::direct_single_stage_defaults(
            self.model_id
                .clone()
                .unwrap_or_else(|| self.config.model_id.clone()),
            self.default_max_tokens,
            concurrency,
            self.config.native_mtp_enabled,
        );
        if self.speculative.is_none()
            && self.tuning.draft_model_path.is_none()
            && self.tuning.native_mtp_draft_model_path.is_none()
            && let Some(path) = self
                .config
                .source_model_path
                .as_deref()
                .or(self.config.model_path.as_deref())
        {
            crate::speculative::apply_auto_speculation(&mut openai, std::path::Path::new(path));
        }
        openai.adaptive_generation_min_concurrency = adaptive_minimum;
        openai.generation_queue_capacity = self.generation_queue_capacity.unwrap_or_else(|| {
            skippy_serving::frontend::default_generation_queue_capacity(concurrency)
        });
        openai.generation_admission_timeout_secs = self.generation_admission_timeout_secs;
        openai.prefill_chunk_size = self.prefill_chunk_size;
        openai.prefill_chunk_policy = self.prefill_chunk_policy.clone();
        openai.prefill_chunk_schedule = self.prefill_chunk_schedule.clone();
        openai.prefill_adaptive_start = self.prefill_adaptive_start;
        openai.prefill_adaptive_step = self.prefill_adaptive_step;
        openai.prefill_adaptive_max = self.prefill_adaptive_max;
        openai.prefill_adaptive_target_ms = self.prefill_adaptive_target_ms;
        if let Some(speculative) = self.speculative.clone() {
            openai.native_mtp_enabled = speculative.native_mtp.enabled;
            openai.native_mtp_max_tokens = speculative.native_mtp.max_draft_tokens;
            openai.native_mtp_min_tokens = speculative.native_mtp.min_draft_tokens;
            openai.speculative = speculative;
        }
        if let Some(path) = self.tuning.draft_model_path.clone() {
            openai.draft_model_path = Some(path);
            if self.speculative.is_none() {
                openai.native_mtp_enabled = false;
                openai.speculative.native_mtp.enabled = false;
            }
            openai.speculative_window = self
                .tuning
                .speculative_window
                .unwrap_or(skippy_config::local_serving::DRAFT_MODEL_TOKENS);
        }
        if let Some(path) = self.tuning.native_mtp_draft_model_path.clone() {
            openai.native_mtp_draft_model_path = Some(path);
        }
        if let Some(window) = self.tuning.speculative_window {
            openai.speculative_window = window;
        }
        if let Some(adaptive) = self.tuning.adaptive_speculative_window {
            openai.adaptive_speculative_window = adaptive;
        }
        openai.draft_n_gpu_layers = self.tuning.draft_n_gpu_layers;
        openai.continuous_batching = self
            .tuning
            .continuous_batching
            .unwrap_or(openai.continuous_batching);
        openai.pipeline_decode_groups = self.tuning.pipeline_decode_groups;
        openai.request_defaults = self.tuning.request_defaults.clone();
        Ok(openai)
    }

    /// Resolve local options to a load request without opening the native model.
    pub fn into_request(mut self) -> Result<(SocketAddr, ModelLoadRequest)> {
        let events = std::mem::take(&mut self.model_open_events);
        self.load_request(events)
    }

    /// Prepare a fresh load from the same options with a per-load observer.
    pub fn load_request(
        &self,
        open_events: ModelOpenEvents,
    ) -> Result<(SocketAddr, ModelLoadRequest)> {
        let openai = self.resolved_openai_options()?;
        let native_mtp_enabled = openai.native_mtp_enabled;
        let mtp_source = if native_mtp_enabled {
            if openai.native_mtp_draft_model_path.is_some() {
                skippy_runtime::MtpSource::External
            } else {
                skippy_runtime::MtpSource::Integrated
            }
        } else {
            skippy_runtime::MtpSource::Disabled
        };
        let mut config = self.config.clone();
        config.native_mtp_enabled = native_mtp_enabled;
        let l3_manager = self
            .disk_cache
            .clone()
            .and_then(LocalDiskCacheOptions::acquire);
        Ok((
            self.bind_addr,
            ModelLoadRequest {
                runtime: EmbeddedRuntimeOptions {
                    config,
                    topology: self.topology.clone(),
                    n_threads: self.tuning.n_threads,
                    n_threads_batch: self.tuning.n_threads_batch,
                    mtp_source,
                    recurrent_rollback_tokens: 0,
                    metrics_otlp_grpc: self.metrics_otlp_grpc.clone(),
                    trace: self.trace.clone(),
                    telemetry_queue_capacity: self.telemetry_queue_capacity,
                    telemetry_level: self.telemetry_level,
                    session_lifecycle_observer: None,
                    receipts: None,
                    local_stream_mode: skippy_inference_api::LocalStreamMode::Legacy,
                },
                openai,
                open_events,
                hooks_factory: None,
                generation_observer: None,
                kv_observer: None,
                hook_policy: None,
                guardrails: self.tuning.guardrails.clone().or_else(|| {
                    Some(
                        skippy_serving::InferenceGuardrailsConfig::for_standalone_mode(
                            self.openai_guardrails,
                        ),
                    )
                }),
                guardrail_telemetry: None,
                downstream_wire_condition: skippy_serving::binary_transport::WireCondition::new(
                    0.0, None,
                )?,
                serving_telemetry: None,
                l3_manager,
            },
        ))
    }
}

pub async fn serve_local_openai_with_shutdown(
    options: LocalOpenAiOptions,
    shutdown: impl Future<Output = ()> + Send + 'static,
) -> Result<()> {
    serve_local_openai_with_default_draft(options, None, shutdown).await
}

/// Serve using a caller-prepared default draft and the existing fallback plan.
pub async fn serve_local_openai_with_default_draft(
    options: LocalOpenAiOptions,
    draft: Option<&crate::speculative::PreparedDraft>,
    shutdown: impl Future<Output = ()> + Send + 'static,
) -> Result<()> {
    let (bind_addr, request) = options.into_request()?;
    let served = request.load_served(draft)?;
    served.serve_http_with_shutdown(bind_addr, shutdown).await
}

#[cfg(test)]
mod tests {
    use super::*;

    fn options() -> LocalOpenAiOptions {
        LocalOpenAiOptions {
            tuning: Default::default(),
            config: serde_json::from_value(skippy_config::example_config()).unwrap(),
            topology: None,
            speculative: None,
            bind_addr: "127.0.0.1:0".parse().unwrap(),
            model_id: Some("served-model".into()),
            default_max_tokens: 37,
            generation_concurrency: None,
            adaptive_generation_concurrency: false,
            adaptive_generation_min_concurrency: None,
            generation_queue_capacity: None,
            generation_admission_timeout_secs: 0,
            prefill_chunk_size: 64,
            prefill_chunk_policy: "fixed".into(),
            prefill_chunk_schedule: None,
            prefill_adaptive_start: 64,
            prefill_adaptive_step: 64,
            prefill_adaptive_max: 512,
            prefill_adaptive_target_ms: 100.0,
            metrics_otlp_grpc: None,
            trace: Default::default(),
            telemetry_queue_capacity: 0,
            telemetry_level: skippy_serving::telemetry::TelemetryLevel::Off,
            openai_guardrails: skippy_serving::frontend::InferenceGuardrailsMode::Disabled,
            model_open_events: ModelOpenEvents::Disabled,
            disk_cache: None,
        }
    }

    #[test]
    fn standalone_defaults_use_lane_capacity_and_shared_lifecycle() {
        let (_, request) = options().into_request().unwrap();
        assert_eq!(request.openai.generation_concurrency, 4);
        assert_eq!(request.openai.generation_queue_capacity, 32);
        assert_eq!(request.openai.adaptive_generation_min_concurrency, None);
        assert_eq!(request.openai.generation_admission_timeout_secs, 0);
        assert_eq!(request.openai.model_id.as_deref(), Some("served-model"));
        assert_eq!(request.openai.default_max_tokens, 37);
        assert_eq!(
            request.runtime.mtp_source,
            skippy_runtime::MtpSource::Integrated
        );
    }

    #[test]
    fn explicit_speculation_controls_override_automatic_runtime_defaults() {
        let mut options = options();
        let mut plan = SpeculativeDecodeConfig::default();
        plan.native_mtp.enabled = false;
        plan.native_mtp.max_draft_tokens = 7;
        options.speculative = Some(plan);
        let (_, request) = options.into_request().unwrap();
        assert!(!request.runtime.config.native_mtp_enabled);
        assert_eq!(
            request.runtime.mtp_source,
            skippy_runtime::MtpSource::Disabled
        );
        assert!(!request.openai.native_mtp_enabled);
        assert_eq!(request.openai.native_mtp_max_tokens, 7);
    }

    #[test]
    fn standalone_attaches_shared_disk_cache_manager() {
        let directory = tempfile::tempdir().unwrap();
        let mut options = options();
        options.disk_cache = Some(LocalDiskCacheOptions {
            directory: directory.path().to_path_buf(),
            budget: skippy_cache::disk_policy::DiskCacheBudget::Fixed(1024 * 1024),
            minimum_free_bytes: 0,
            model_limits: None,
        });
        let (_, request) = options.into_request().unwrap();
        assert!(request.l3_manager.is_some());
    }

    #[test]
    fn standalone_registers_each_models_disk_limits_on_the_shared_manager() {
        let directory = tempfile::tempdir().unwrap();
        let budget = |bytes: u64| skippy_cache::ModelLimits {
            budget_bytes: std::num::NonZeroU64::new(bytes),
            low_water_percent: std::num::NonZeroU8::new(50),
        };
        let mut first = options();
        first.disk_cache = Some(LocalDiskCacheOptions {
            directory: directory.path().to_path_buf(),
            budget: skippy_cache::disk_policy::DiskCacheBudget::Fixed(1024 * 1024),
            minimum_free_bytes: 0,
            model_limits: Some(LocalModelDiskLimits {
                model_identity: "model-a".to_string(),
                limits: budget(4096),
            }),
        });
        let mut second = options();
        second.disk_cache = Some(LocalDiskCacheOptions {
            model_limits: Some(LocalModelDiskLimits {
                model_identity: "model-b".to_string(),
                limits: budget(8192),
            }),
            ..first.disk_cache.clone().unwrap()
        });
        let (_, first_request) = first.into_request().unwrap();
        let (_, second_request) = second.into_request().unwrap();
        let first_manager = first_request.l3_manager.unwrap();
        let second_manager = second_request.l3_manager.unwrap();
        assert!(first_manager.shares_root_with(&second_manager));
        assert_eq!(first_manager.model_limits("model-a"), Some(budget(4096)));
        assert_eq!(first_manager.model_limits("model-b"), Some(budget(8192)));
        assert_eq!(first_manager.model_limits("model-c"), None);
    }

    #[test]
    fn standalone_admission_overrides_survive_lifecycle_conversion() {
        let mut options = options();
        options.generation_concurrency = Some(3);
        options.adaptive_generation_concurrency = true;
        options.adaptive_generation_min_concurrency = Some(2);
        options.generation_queue_capacity = Some(7);
        options.generation_admission_timeout_secs = 11;
        let (_, request) = options.into_request().unwrap();
        assert_eq!(request.openai.generation_concurrency, 3);
        assert_eq!(request.openai.adaptive_generation_min_concurrency, Some(2));
        assert_eq!(request.openai.generation_queue_capacity, 7);
        assert_eq!(request.openai.generation_admission_timeout_secs, 11);
    }

    #[test]
    fn standalone_disables_native_mtp_when_stage_does_not_support_it() {
        let mut options = options();
        options.config.native_mtp_enabled = false;
        let (_, request) = options.into_request().unwrap();
        assert_eq!(
            request.runtime.mtp_source,
            skippy_runtime::MtpSource::Disabled
        );
        assert!(!request.openai.speculative.native_mtp.enabled);
    }

    #[test]
    fn standalone_entrypoint_rejects_split_config_before_model_loading() {
        let mut options = options();
        options.config.model_path = Some("does-not-exist.gguf".into());
        options.config.downstream = Some(skippy_protocol::PeerConfig {
            persistent_lane_marker: false,
            stage_id: "stage-1".into(),
            stage_index: 1,
            endpoint: "127.0.0.1:19001".into(),
        });
        let error = options
            .into_request()
            .err()
            .expect("split configuration accepted");
        assert!(error.to_string().contains("no downstream"));
    }

    #[test]
    fn invalid_adaptive_admission_is_rejected_before_model_loading() {
        for (enabled, minimum, message) in [
            (false, 1, "requires adaptive generation concurrency"),
            (true, 0, "must be greater than zero"),
            (true, 5, "exceeds generation concurrency"),
        ] {
            let mut options = options();
            options.config.model_path = Some("does-not-exist.gguf".into());
            options.adaptive_generation_concurrency = enabled;
            options.adaptive_generation_min_concurrency = Some(minimum);
            let error = options
                .into_request()
                .err()
                .expect("invalid admission accepted");
            assert!(error.to_string().contains(message), "{error}");
        }
    }
}
