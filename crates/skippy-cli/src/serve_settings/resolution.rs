//! Translate catalog entries into typed runtime controls.

use anyhow::{Context, Result, bail};
use serde_json::{Value, json};
use skippy_protocol::{
    L3RecordFormat, LowWaterPercent, PendingRecordWait, ShutdownFlushPolicy, StageConfig,
    StageKvCacheMode, StagePrefillAdmission, TurnPersistenceTrigger,
};
use std::num::NonZeroU64;
use std::path::Path;

use skippy_serving::{
    DFLASH_STRATEGY, DFlashProposalConfig, SpeculativeDecodeConfig, settings::ServingTuning,
};

use super::{
    ServeSettings,
    catalog::{Kind, OPTIONS},
};

/// Read only on stage 0 of a split model.
const SPLIT_PREFILL_CHUNKING: [&str; 7] = [
    "prefill-chunk-size",
    "prefill-chunk-policy",
    "prefill-chunk-schedule",
    "prefill-adaptive-start",
    "prefill-adaptive-step",
    "prefill-adaptive-max",
    "prefill-adaptive-target-ms",
];

/// Read only by a single-stage server's cooperative prefill.
const COOPERATIVE_PREFILL_CHUNKING: [&str; 2] =
    ["batch-prefill-chunk", "batch-prefill-shared-tokens"];

/// The flags that name one tagged `kv_cache.persistence.shutdown_flush`
/// policy; the patch carries the composed policy, never the flags alone.
const SHUTDOWN_FLUSH_SETTINGS: [&str; 3] = [
    "prefix-cache-flush-on-shutdown",
    "prefix-cache-flush-budget",
    "prefix-cache-flush-timeout",
];

/// What a model flushes at unload when the disk tier is on and no flag says
/// otherwise: serving defaults, where the protocol policy defaults to off.
pub(crate) const DEFAULT_SHUTDOWN_FLUSH_BUDGET_BYTES: u64 = 1 << 30;
pub(crate) const DEFAULT_SHUTDOWN_FLUSH_TIMEOUT_MS: u64 = 5_000;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum ShutdownFlushOrigin {
    Omitted,
    ExplicitStageFile,
}

impl ServeSettings {
    pub fn validate_mode(&self, args: &crate::cli::ServeCommandArgs) -> Result<()> {
        for name in self.values.keys() {
            let section = super::section(name);
            let disabled_receipt_bool = (name == "receipts" && !args.stage.receipts.receipts)
                || (name == "receipts-allow-remote" && !args.stage.receipts.receipts_allow_remote);
            if args.stage_transport.is_none()
                && !disabled_receipt_bool
                && (section == "network"
                    || crate::receipts::is_serve_setting(name)
                    || matches!(
                        name.as_str(),
                        "activation-codec"
                            | "activation-codec-policy"
                            | "max-inflight"
                            | "reply-credit-limit"
                            | "async-prefill-forward"
                            | "no-async-prefill-forward"
                            | "downstream-connect-timeout-secs"
                            | "topology"
                    ))
            {
                bail!("--{name} requires --stage-transport binary");
            }
            if args.worker_only
                && (matches!(section, "sampling" | "chat")
                    || (section == "api" && name != "bind-addr")
                    || (section == "scheduling"
                        && !matches!(
                            name.as_str(),
                            "continuous-batching" | "generation-signal-window"
                        ))
                    || (section == "speculative" && name != "native-mtp"))
            {
                bail!("--{name} requires a public API and cannot be used with --worker-only");
            }
        }
        args.stage.receipts.validate()?;
        Ok(())
    }

    pub fn guardrail_mode(&self) -> Result<crate::cli::OpenAiGuardrailsCliMode> {
        use crate::cli::OpenAiGuardrailsCliMode;
        match self.text("guardrails").unwrap_or("disabled") {
            "disabled" => Ok(OpenAiGuardrailsCliMode::Disabled),
            "metrics" => Ok(OpenAiGuardrailsCliMode::Metrics),
            "enforce" => Ok(OpenAiGuardrailsCliMode::Enforce),
            _ => bail!("guardrails must be disabled, metrics, or enforce"),
        }
    }

    pub fn validate_cache_dependencies(&self, config: &StageConfig) -> Result<()> {
        if let Some(cache) = &config.kv_cache {
            anyhow::ensure!(
                cache.mode != StageKvCacheMode::Disabled
                    || (cache.l2_max_bytes == 0 && cache.l1_checkpoint_max_bytes.is_none()),
                "RAM caching requires enabled prefix caching"
            );
        }
        if self.text("prefix-cache").is_some_and(|mode| mode != "off") {
            for name in ["SKIPPY_KV_CACHE", "SKIPPY_PREFIX_CACHE"] {
                let disabled = std::env::var(name).ok().is_some_and(|value| {
                    matches!(
                        value.trim().to_ascii_lowercase().as_str(),
                        "off" | "false" | "0" | "disabled" | "disable"
                    )
                });
                anyhow::ensure!(
                    !disabled,
                    "{name} is an active legacy cache kill switch; unset it before enabling --prefix-cache"
                );
            }
        }
        Ok(())
    }

    /// Reject explicit chunk sizing that the prefill path `config` selects
    /// never reads. Stage 0 of a split model sizes chunks by `prefill-chunk-*`,
    /// a single-stage server by `batch-prefill-*` under cooperative admission,
    /// and serialized admission by the microbatch alone.
    pub fn validate_prefill_chunking(&self, config: &StageConfig) -> Result<()> {
        let admission_override = skippy_serving::kv_integration::prefill_admission_override(
            std::env::var(skippy_serving::kv_integration::PREFILL_ADMISSION_ENV)
                .ok()
                .as_deref(),
        );
        self.validate_prefill_chunking_with(config, admission_override)
    }

    /// `admission_override` is the escape hatch: forcing cooperative admission
    /// lets `batch-prefill-*` through a serialized plan, and forcing serialized
    /// admission over a cooperative one is warned about when the stage starts
    /// rather than refused here.
    pub(super) fn validate_prefill_chunking_with(
        &self,
        config: &StageConfig,
        admission_override: Option<StagePrefillAdmission>,
    ) -> Result<()> {
        let split = config.downstream.is_some();
        let serialized = config.kv_cache.as_ref().is_some_and(|cache| {
            cache.mode == StageKvCacheMode::Disabled
                || (cache.prefill_admission == StagePrefillAdmission::Serialized
                    && admission_override != Some(StagePrefillAdmission::Cooperative))
        });
        for name in self.values.keys().map(String::as_str) {
            if !split && SPLIT_PREFILL_CHUNKING.contains(&name) {
                bail!(
                    "--{name} sizes prefill chunks only on stage 0 of a split model; a single-stage server sizes them with --batch-prefill-chunk"
                );
            }
            if !COOPERATIVE_PREFILL_CHUNKING.contains(&name) {
                continue;
            }
            if split {
                bail!(
                    "--{name} applies only to a single-stage server; stage 0 of a split model sizes prefill chunks with --prefill-chunk-size or --prefill-chunk-policy"
                );
            }
            if serialized {
                bail!(
                    "--{name} requires cooperative prefill admission with prefix caching on; serialized admission prefills one --microbatch-size at a time"
                );
            }
        }
        Ok(())
    }

    pub fn stage_patch(&self) -> Result<Value> {
        let mut patch = json!({});
        for spec in OPTIONS {
            if spec.target.starts_with("request.")
                || spec.target.starts_with("tuning.")
                || spec.target.starts_with("spec.")
                || spec.target.starts_with("guardrails.")
                || spec.target.starts_with("compaction.")
            {
                continue;
            }
            if SHUTDOWN_FLUSH_SETTINGS.contains(&spec.name) {
                continue;
            }
            let Some(value) = self.values.get(spec.name) else {
                continue;
            };
            if matches!(spec.kind, Kind::Bytes) && value.as_str() == Some("auto") {
                continue;
            }
            anyhow::ensure!(
                spec.name != "prefix-cache-disk-low-water"
                    || value
                        .as_u64()
                        .and_then(|percent| u8::try_from(percent).ok())
                        .and_then(LowWaterPercent::new)
                        .is_some(),
                "prefix-cache-disk-low-water must be a percentage from 1 to 99"
            );
            let value = if matches!(spec.kind, Kind::Bytes) {
                anyhow::ensure!(
                    spec.name != "prefix-cache-ram"
                        || !matches!(value.as_str(), Some("unbounded" | "auto")),
                    "prefix-cache-ram requires off or a fixed IEC budget"
                );
                anyhow::ensure!(
                    spec.name != "prefix-cache-budget" || value.as_str() != Some("off"),
                    "use --prefix-cache off to disable caching"
                );
                let budget = bytes(value)?;
                anyhow::ensure!(
                    spec.name != "prefix-cache-checkpoint-ram"
                        || budget.as_u64().is_some_and(|bytes| bytes > 0),
                    "prefix-cache-checkpoint-ram requires auto or a positive fixed IEC budget"
                );
                anyhow::ensure!(
                    spec.name != "prefix-cache-disk-budget"
                        || budget
                            .as_u64()
                            .and_then(std::num::NonZeroU64::new)
                            .is_some(),
                    "prefix-cache-disk-budget requires auto or a positive fixed IEC size"
                );
                budget
            } else if spec.name == "prefix-cache-record-format" {
                let format = value
                    .as_str()
                    .and_then(|text| {
                        serde_json::from_value::<L3RecordFormat>(Value::String(text.into())).ok()
                    })
                    .context(
                        "prefix-cache-record-format must be append-only-delta or full-snapshot",
                    )?;
                serde_json::to_value(format).expect("a record format serializes")
            } else if spec.name == "prefix-cache-turn-persistence" {
                let trigger = value
                    .as_str()
                    .and_then(|text| {
                        serde_json::from_value::<TurnPersistenceTrigger>(Value::String(text.into()))
                            .ok()
                    })
                    .context("prefix-cache-turn-persistence must be idle-only, turn-end, or off")?;
                serde_json::to_value(trigger).expect("a turn persistence trigger serializes")
            } else if spec.name == "prefix-cache-pending-record-wait" {
                let wait = value
                    .as_str()
                    .and_then(|text| {
                        serde_json::from_value::<PendingRecordWait>(Value::String(text.into())).ok()
                    })
                    .context("prefix-cache-pending-record-wait must be bounded or off")?;
                serde_json::to_value(wait).expect("a pending record wait serializes")
            } else if spec.name == "prefix-cache-retention-tokens" {
                retention(value)?
            } else if spec.name == "batch-prefill-prompts" {
                prefill_prompts(value)
            } else if spec.name == "prefix-cache" {
                Value::String(
                    match value.as_str().context("prefix-cache must be a string")? {
                        "on" | "auto" => "lookup-record",
                        "off" => "disabled",
                        "record" => "record",
                        other => bail!("unsupported prefix-cache mode {other}"),
                    }
                    .into(),
                )
            } else {
                value.clone()
            };
            set(&mut patch, spec.target, value);
        }
        if let Some(policy) = self.shutdown_flush_policy()? {
            set(&mut patch, "kv_cache.persistence.shutdown_flush", policy);
        }
        Ok(patch)
    }

    /// The shutdown flush policy as the flush flags name it:
    /// `--prefix-cache-flush-on-shutdown=false` disables the flush, and any
    /// other flag keeps it on with the documented default for a bound the
    /// flags leave out. No flag leaves the policy to the serving defaults.
    fn shutdown_flush_policy(&self) -> Result<Option<Value>> {
        let flag = |name: &str| self.values.get(name);
        let (on_shutdown, budget, timeout) = (
            flag("prefix-cache-flush-on-shutdown"),
            flag("prefix-cache-flush-budget"),
            flag("prefix-cache-flush-timeout"),
        );
        if on_shutdown.is_none() && budget.is_none() && timeout.is_none() {
            return Ok(None);
        }
        let budget_bytes = parse_positive_flush_budget(budget)?;
        let timeout_ms = parse_positive_flush_timeout(timeout)?;
        if on_shutdown == Some(&Value::Bool(false)) {
            return Ok(Some(json!({ "mode": "disabled" })));
        }
        let policy = ShutdownFlushPolicy::Bounded {
            budget_bytes,
            timeout_ms,
        };
        Ok(Some(
            serde_json::to_value(policy).expect("a shutdown flush policy serializes"),
        ))
    }

    /// The serving default for a model the flush flags leave alone: once the
    /// node's disk tier is on, its hot prefixes flush at unload within
    /// `DEFAULT_SHUTDOWN_FLUSH_BUDGET_BYTES` and `DEFAULT_SHUTDOWN_FLUSH_TIMEOUT_MS`.
    /// Preserve any shutdown flush explicitly named in the stage file or
    /// serving settings, including an explicit disabled policy.
    pub(crate) fn apply_default_shutdown_flush(
        &self,
        config: &mut StageConfig,
        origin: ShutdownFlushOrigin,
        disk_tier_on: bool,
    ) {
        if !disk_tier_on
            || origin == ShutdownFlushOrigin::ExplicitStageFile
            || SHUTDOWN_FLUSH_SETTINGS
                .iter()
                .any(|name| self.values.contains_key(*name))
        {
            return;
        }
        let Some(cache) = config.kv_cache.as_mut() else {
            return;
        };
        let policy = cache.persistence.get_or_insert_with(Default::default);
        if policy.shutdown_flush == ShutdownFlushPolicy::Disabled {
            policy.shutdown_flush = ShutdownFlushPolicy::Bounded {
                budget_bytes: NonZeroU64::new(DEFAULT_SHUTDOWN_FLUSH_BUDGET_BYTES)
                    .expect("the default flush budget is nonzero"),
                timeout_ms: NonZeroU64::new(DEFAULT_SHUTDOWN_FLUSH_TIMEOUT_MS)
                    .expect("the default flush timeout is nonzero"),
            };
        }
    }

    pub(crate) fn load_stage(&self, path: &Path) -> Result<(StageConfig, ShutdownFlushOrigin)> {
        let read_error = || format!("load stage config {}", path.display());
        let contents = std::fs::read_to_string(path).with_context(read_error)?;
        let mut config = serde_json::from_str(&contents).with_context(read_error)?;
        // Read explicitness from the original JSON. Deserialize the typed
        // config directly from the same text so it still rejects duplicates.
        let document: Value = serde_json::from_str(&contents).with_context(read_error)?;
        let origin = if document
            .pointer("/kv_cache/persistence/shutdown_flush")
            .is_some()
        {
            ShutdownFlushOrigin::ExplicitStageFile
        } else {
            ShutdownFlushOrigin::Omitted
        };
        self.apply_stage(&mut config)?;
        Ok((config, origin))
    }

    pub fn apply_stage(&self, config: &mut StageConfig) -> Result<()> {
        *config = skippy_api::serving_profile::apply_stage_overrides(config, self.stage_patch()?)?;
        Ok(())
    }

    pub fn tuning(&self, mode: crate::cli::OpenAiGuardrailsCliMode) -> Result<ServingTuning> {
        let mut request = json!({});
        let mut tuning = ServingTuning::default();
        for spec in OPTIONS
            .iter()
            .filter(|spec| spec.target.starts_with("request."))
        {
            if let Some(value) = self.values.get(spec.name) {
                set(&mut request, &spec.target[8..], value.clone());
            }
        }
        fill_sampler_defaults(&mut request);
        tuning.request_defaults =
            serde_json::from_value(request).context("invalid request defaults")?;
        tuning.n_threads = self.number("threads")?;
        tuning.n_threads_batch = self.number("threads-batch")?;
        tuning.pipeline_decode_groups = self.number("pipeline-decode-groups")?;
        tuning.continuous_batching = self.boolean("continuous-batching")?;
        // A DFlash draft is carried by the speculative plan, not the
        // separate draft-model runner.
        if !matches!(
            self.text("speculative-strategy"),
            Some("disabled" | DFLASH_STRATEGY)
        ) {
            tuning.draft_model_path = self.text("draft-model-path").map(Into::into);
            tuning.native_mtp_draft_model_path =
                self.text("native-mtp-draft-model-path").map(Into::into);
        }
        tuning.speculative_window = self.number("speculative-window")?;
        tuning.adaptive_speculative_window = self.boolean("adaptive-speculative-window")?;
        tuning.draft_n_gpu_layers = self.number("draft-n-gpu-layers")?;
        tuning.guardrails = Some(self.guardrails(mode)?);
        tuning.validate()?;
        Ok(tuning)
    }

    pub fn speculative(
        &self,
        mut base: SpeculativeDecodeConfig,
        draft_model_path: Option<&Path>,
    ) -> Result<SpeculativeDecodeConfig> {
        // An explicit --draft-model-path overrides a loaded DFlash plan's draft,
        // as individual flags override loaded plan fields. `draft_model_path`
        // may instead be a discovered default, which must not replace it.
        if let (Some(path), Some(dflash)) = (self.text("draft-model-path"), base.dflash.as_mut()) {
            dflash.draft_model_path = path.into();
        }
        let has_draft = draft_model_path.is_some();
        if !self.has_speculative_overrides() {
            base.validate()?;
            return Ok(base);
        }
        let mut value = serde_json::to_value(base)?;
        for spec in OPTIONS
            .iter()
            .filter(|spec| spec.target.starts_with("spec."))
        {
            if let Some(setting) = self.values.get(spec.name) {
                if spec.target.starts_with("spec.ngram.") && value["ngram"].is_null() {
                    value["ngram"] = json!({"kind":"cache", "min_ngram":2, "max_ngram":4, "max_proposal_tokens":4});
                }
                if spec.target.starts_with("spec.dflash.") && value["dflash"].is_null() {
                    // DFlash is opt-in: a tuning flag must not turn it on.
                    anyhow::ensure!(
                        self.text("speculative-strategy") == Some(DFLASH_STRATEGY),
                        "--{} requires --speculative-strategy dflash",
                        spec.name
                    );
                    let path =
                        draft_model_path.context("DFlash settings require --draft-model-path")?;
                    value["dflash"] = json!({"draft_model_path": path});
                }
                set(&mut value, &spec.target[5..], setting.clone());
            }
        }
        let mut plan: SpeculativeDecodeConfig =
            serde_json::from_value(value).context("invalid speculative settings")?;
        let strategy = self.text("speculative-strategy").unwrap_or("auto");
        let explicit_mtp = self.boolean("native-mtp")?;
        anyhow::ensure!(
            !matches!(
                strategy,
                "disabled" | "draft-model" | "ngram" | DFLASH_STRATEGY
            ) || explicit_mtp != Some(true),
            "--native-mtp=true conflicts with speculative strategy {strategy}"
        );
        anyhow::ensure!(
            !matches!(strategy, "native-mtp" | "mtp-ngram") || explicit_mtp != Some(false),
            "--native-mtp=false conflicts with speculative strategy {strategy}"
        );
        if strategy == "auto" && plan.ngram.is_some() && plan.extension.is_none() {
            anyhow::ensure!(
                explicit_mtp != Some(true),
                "native MTP with an N-gram proposer requires an extension policy"
            );
            plan.native_mtp.enabled = false;
        }
        if let Some(strategy) = self.text("speculative-strategy") {
            match strategy {
                "auto" => {}
                "disabled" => {
                    plan.native_mtp.enabled = false;
                    plan.ngram = None;
                    plan.extension = None;
                    plan.dflash = None;
                }
                "draft-model" => {
                    anyhow::ensure!(
                        has_draft,
                        "draft-model strategy requires --draft-model-path"
                    );
                    plan.native_mtp.enabled = false;
                    plan.ngram = None;
                    plan.extension = None;
                    plan.dflash = None;
                }
                "native-mtp" => {
                    plan.native_mtp.enabled = true;
                    plan.ngram = None;
                    plan.extension = None;
                    plan.dflash = None;
                }
                "ngram" => {
                    plan.native_mtp.enabled = false;
                    plan.extension = None;
                    plan.dflash = None;
                    anyhow::ensure!(
                        plan.ngram.is_some(),
                        "ngram strategy requires N-gram bounds or --ngram-kind"
                    );
                }
                "mtp-ngram" => {
                    plan.native_mtp.enabled = true;
                    plan.dflash = None;
                    anyhow::ensure!(
                        plan.ngram.is_some() && plan.extension.is_some(),
                        "mtp-ngram requires N-gram and extension settings"
                    );
                }
                DFLASH_STRATEGY => {
                    plan.native_mtp.enabled = false;
                    plan.ngram = None;
                    plan.extension = None;
                    // A loaded DFlash plan keeps its draft (an explicit
                    // --draft-model-path was already applied to it); a
                    // discovered default path must not replace it.
                    if plan.dflash.is_none() {
                        let path = draft_model_path
                            .context("dflash strategy requires --draft-model-path")?;
                        plan.dflash = Some(DFlashProposalConfig {
                            draft_model_path: path.to_path_buf(),
                            max_draft_tokens: None,
                            target_layers: Vec::new(),
                            context_window: None,
                            feature_encoding: None,
                        });
                    }
                }
                other => bail!("unsupported speculative strategy {other}"),
            }
        }
        plan.effective_strategy = if self.text("speculative-strategy") == Some("disabled") {
            "disabled"
        } else if plan.dflash.is_some() {
            DFLASH_STRATEGY
        } else if plan.extension.is_some() {
            "mtp-ngram"
        } else if plan.ngram.is_some() {
            "ngram"
        } else if plan.native_mtp.enabled {
            "native-mtp"
        } else if has_draft {
            "draft-model"
        } else {
            "disabled"
        }
        .into();
        anyhow::ensure!(
            !plan.ngram_fallback_draft || has_draft,
            "ngram-fallback-draft requires --draft-model-path"
        );
        plan.validate()?;
        Ok(plan)
    }

    pub(crate) fn allows_default_draft(&self) -> bool {
        OPTIONS
            .iter()
            .filter(|spec| spec.target.starts_with("spec.") && self.values.contains_key(spec.name))
            .all(|spec| spec.name == "speculative-strategy" && self.text(spec.name) == Some("auto"))
    }

    pub fn has_speculative_overrides(&self) -> bool {
        OPTIONS
            .iter()
            .any(|spec| spec.target.starts_with("spec.") && self.values.contains_key(spec.name))
    }

    pub fn text(&self, name: &str) -> Option<&str> {
        self.values.get(name).and_then(Value::as_str)
    }

    pub fn number<T: serde::de::DeserializeOwned>(&self, name: &str) -> Result<Option<T>> {
        self.values
            .get(name)
            .map(|value| {
                let value = if let Some(text) = value.as_str() {
                    serde_json::from_str(text)?
                } else {
                    value.clone()
                };
                serde_json::from_value(value).with_context(|| format!("invalid {name}"))
            })
            .transpose()
    }

    pub fn boolean(&self, name: &str) -> Result<Option<bool>> {
        self.values
            .get(name)
            .map(|value| {
                if let Some(text) = value.as_str() {
                    text.parse()
                        .with_context(|| format!("{name} must be true or false"))
                } else {
                    value
                        .as_bool()
                        .with_context(|| format!("{name} must be true or false"))
                }
            })
            .transpose()
    }

    fn guardrails(
        &self,
        mode: crate::cli::OpenAiGuardrailsCliMode,
    ) -> Result<skippy_serving::InferenceGuardrailsConfig> {
        use skippy_serving::frontend::InferenceGuardrailsConfig;
        let mut config = InferenceGuardrailsConfig::for_standalone_mode(mode.into());
        let mut policy = config.policy.snapshot();
        if let Some(value) = self.number("guardrails-tool-retries")? {
            policy.max_tool_retries = value;
        }
        if let Some(value) = self.number("guardrails-structured-retries")? {
            policy.max_structured_retries = value;
        }
        if let Some(value) = self.boolean("guardrails-all-models")? {
            policy.apply_to_all_models = value;
        }
        if let Some(value) = self.number::<f32>("guardrails-small-model-threshold")? {
            anyhow::ensure!(
                value.is_finite() && value >= 0.0,
                "guardrails-small-model-threshold must be finite and nonnegative"
            );
            policy.small_param_threshold_b = value;
        }
        if let Some(value) = self.text("guardrails-reserved-tool-prefix") {
            policy.reserved_tool_prefix = value.into();
        }
        if let Some(value) = self.text("guardrails-retry-exhaustion") {
            policy.retry_exhaustion_mode = match value {
                "error" => skippy_inference_api::RetryExhaustionMode::Error,
                "pass-last-text" => skippy_inference_api::RetryExhaustionMode::PassLastText,
                _ => bail!("guardrails-retry-exhaustion must be error or pass-last-text"),
            };
        }
        config.policy = policy.into();
        let mut compact = config.compaction.unwrap_or_default();
        if let Some(value) = self.boolean("compact")? {
            compact.enabled = value;
        }
        if let Some(value) = self.boolean("compact-drop-reasoning")? {
            compact.allow_reasoning_drop = value;
        }
        if let Some(value) = self.number("compact-context-limit")? {
            compact.context_limit_tokens = Some(value);
        }
        if let Some(value) = self.number("compact-trigger-percent")? {
            compact.trigger_ratio_percent = value;
        }
        if let Some(value) = self.number("compact-target-percent")? {
            compact.target_ratio_percent = value;
        }
        anyhow::ensure!(
            compact.context_limit_tokens != Some(0),
            "compact-context-limit must be positive"
        );
        anyhow::ensure!(
            compact.target_ratio_percent < compact.trigger_ratio_percent
                && compact.trigger_ratio_percent <= 100,
            "compaction requires target < trigger <= 100"
        );
        config.compaction = Some(compact);
        Ok(config)
    }
}

fn fill_sampler_defaults(request: &mut Value) {
    let defaults = skippy_runtime::SamplingConfig::default();
    if request.get("dry").is_some() {
        let mut dry = json!({"multiplier":defaults.dry.multiplier, "base":defaults.dry.base, "allowed_length":defaults.dry.allowed_length, "penalty_last_n":defaults.dry.penalty_last_n, "sequence_breakers":defaults.dry.sequence_breakers});
        merge(&mut dry, request["dry"].take());
        request["dry"] = dry;
    }
    if request.get("xtc").is_some() {
        let mut xtc =
            json!({"probability":defaults.xtc.probability, "threshold":defaults.xtc.threshold});
        merge(&mut xtc, request["xtc"].take());
        request["xtc"] = xtc;
    }
}

fn parse_positive_flush_budget(value: Option<&Value>) -> Result<NonZeroU64> {
    let raw = match value {
        Some(value) => bytes(value)?
            .as_u64()
            .context("prefix-cache-flush-budget requires a positive fixed IEC budget")?,
        None => DEFAULT_SHUTDOWN_FLUSH_BUDGET_BYTES,
    };
    NonZeroU64::new(raw).context("prefix-cache-flush-budget requires a positive fixed IEC budget")
}

fn parse_positive_flush_timeout(value: Option<&Value>) -> Result<NonZeroU64> {
    let raw = match value {
        Some(value) => value
            .as_u64()
            .context("prefix-cache-flush-timeout requires a positive number of milliseconds")?,
        None => DEFAULT_SHUTDOWN_FLUSH_TIMEOUT_MS,
    };
    NonZeroU64::new(raw)
        .context("prefix-cache-flush-timeout requires a positive number of milliseconds")
}

fn bytes(value: &Value) -> Result<Value> {
    use skippy_cache::disk_policy::{DiskCacheBudget, parse_disk_budget};
    let text = value
        .as_str()
        .context("budget must be off, unbounded, auto, or an IEC size")?;
    if matches!(text, "off" | "unbounded") {
        return Ok(Value::from(0));
    }
    match parse_disk_budget(text)? {
        DiskCacheBudget::Fixed(value) => Ok(Value::from(value)),
        _ => bail!("expected a fixed IEC byte budget"),
    }
}

/// A token count, or `unbounded` for whatever the pool has room for, as
/// `StageKvRetention` serializes.
fn retention(value: &Value) -> Result<Value> {
    if value.as_str() == Some("unbounded") {
        return Ok(json!("unbounded"));
    }
    let tokens = value
        .as_u64()
        .or_else(|| value.as_str().and_then(|text| text.parse::<u64>().ok()))
        .context("prefix-cache-retention-tokens must be a token count or unbounded")?;
    Ok(json!({ "tokens": tokens }))
}

/// A count given as text becomes a number, so `PrefillPrompts` alone decides
/// which values are valid.
fn prefill_prompts(value: &Value) -> Value {
    value
        .as_str()
        .and_then(|text| text.parse::<u64>().ok())
        .map_or_else(|| value.clone(), Value::from)
}

pub(super) fn set(object: &mut Value, path: &str, value: Value) {
    if !object.is_object() {
        *object = json!({});
    }
    if let Some((head, tail)) = path.split_once('.') {
        set(&mut object[head], tail, value);
    } else {
        object[path] = value;
    }
}

pub(super) fn merge(base: &mut Value, patch: Value) {
    if let (Some(base), Some(patch)) = (base.as_object_mut(), patch.as_object()) {
        for (key, value) in patch {
            merge(base.entry(key).or_insert(Value::Null), value.clone());
        }
    } else {
        *base = patch;
    }
}
