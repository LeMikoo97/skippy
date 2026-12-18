//! Prepare local models through the same API used by Mesh.
use crate::cli::ServeOpenAiArgs;
use anyhow::{Context, Result};
use skippy_api::SingleStageOptions;
use skippy_config::load_json;
use skippy_protocol::StageConfig;

use crate::local_resource_planning::{LocalResourcePlanningInput, plan_local_resources};

pub(crate) fn prepare_openai_stage(args: &ServeOpenAiArgs) -> Result<StageConfig> {
    match (&args.config, &args.model_path) {
        (Some(path), None) => {
            let mut config =
                load_json(path).with_context(|| format!("load stage config {}", path.display()))?;
            args.settings.apply_stage(&mut config)?;
            Ok(config)
        }
        (None, Some(path)) => {
            // Preserve the final path component so strict source verification
            // can reject user-provided symlinks rather than silently following them.
            let path = if path.is_absolute() {
                path.clone()
            } else {
                std::env::current_dir()
                    .context("resolve local model directory")?
                    .join(path)
            };
            let model_id = args.model_id.clone().unwrap_or_else(|| {
                path.file_stem()
                    .and_then(|name| name.to_str())
                    .unwrap_or("local-model")
                    .to_string()
            });
            let mut options = SingleStageOptions::new(&model_id, &path);
            options.ctx_size = args.ctx_size.unwrap_or(options.ctx_size);
            options.n_gpu_layers = args.n_gpu_layers.unwrap_or(options.n_gpu_layers);
            options.generation_concurrency = args
                .generation_concurrency
                .unwrap_or(options.generation_concurrency);
            let patch = args.settings.stage_patch()?;
            if let Some(value) = patch
                .get("cache_type_k")
                .and_then(serde_json::Value::as_str)
            {
                options.cache_type_k = value.into();
            }
            if let Some(value) = patch
                .get("cache_type_v")
                .and_then(serde_json::Value::as_str)
            {
                options.cache_type_v = value.into();
            }
            options.kv_offload = patch.get("kv_offload").and_then(serde_json::Value::as_bool);
            options.selected_device = patch
                .get("selected_device")
                .map(|value| serde_json::from_value(value.clone()))
                .transpose()?;
            if let Some(id) = &args.gpu_id {
                anyhow::ensure!(
                    options.selected_device.is_none(),
                    "--gpu-id conflicts with --device"
                );
                anyhow::ensure!(
                    options.n_gpu_layers != 0,
                    "--gpu-id requires GPU layer offload"
                );
                let allocator = skippy_api::placement::DeviceAllocator::from_loaded_runtime()?;
                options.selected_device = Some(allocator.pinned(id)?.0);
            }
            skippy_runtime::parse_cache_type(&options.cache_type_k)?;
            skippy_runtime::parse_cache_type(&options.cache_type_v)?;
            options.flash_attn_type =
                skippy_api::kv_cache::effective_flash_attention(&options.cache_type_v);
            options.native_mtp_enabled = skippy_model_artifact::gguf::supports_native_mtp(&path);
            options.projector_path = args
                .mmproj
                .clone()
                .or_else(|| skippy_model_hf::store::local::find_mmproj_path(&model_id, &path));
            if let Some(projector) = options.projector_path.as_ref() {
                anyhow::ensure!(
                    projector.is_file(),
                    "multimodal projector path is not a file: {}",
                    projector.display()
                );
            }
            options.validate()?;
            let identity = skippy_api::source::synthetic_direct_gguf_package(&model_id, &path)?;
            let plan = plan_local_resources(LocalResourcePlanningInput {
                model_path: &identity.source_model_path,
                model_bytes: identity.source_model_bytes,
                projector_path: options.projector_path.as_deref(),
                n_gpu_layers: options.n_gpu_layers,
                kv_offload: options.kv_offload,
                selected_device: options
                    .selected_device
                    .as_ref()
                    .map(|device| device.backend_device.as_str()),
                ctx_size_override: args.ctx_size,
                parallel_override: args.generation_concurrency,
                cache_type_k: &options.cache_type_k,
                cache_type_v: &options.cache_type_v,
            })?;
            options.ctx_size = plan.context_length;
            options.generation_concurrency = plan.slots;
            options.validate()?;
            // Load from the verified source locator (including managed multipart
            // views), not from an independently resolved input path.
            options.model_path = identity.source_model_path.clone();
            let mut config = skippy_api::single_stage_config(
                &options,
                identity.into(),
                format!("skippy-{}", uuid::Uuid::new_v4()),
            )?;
            args.settings.apply_stage(&mut config)?;
            if let Some(id) = &args.gpu_id {
                check_pinned_device_capacity(
                    id,
                    options
                        .selected_device
                        .as_ref()
                        .and_then(|device| device.vram_bytes)
                        .unwrap_or(0),
                    &plan,
                    &config,
                )?;
            }
            Ok(config)
        }
        _ => anyhow::bail!("provide exactly one of --config or --model-path"),
    }
}

/// A load pinned to one device has no placement to fall back on, so it is
/// checked against that device before anything is allocated: the resident
/// parts and everything the stage allocates beside them — its KV at the pool
/// the resolved config holds, not the per-lane default — must fit the device,
/// and stay within the budget the plan's cost model reserves for them. The
/// CLI plans without a measurement, so for an explicit context the static
/// estimate's reserve is all the check has; a planner-chosen context satisfies
/// it by construction.
fn check_pinned_device_capacity(
    id: &str,
    budget: u64,
    plan: &skippy_coordinator::resource_planning::RuntimeResourcePlan,
    config: &StageConfig,
) -> Result<()> {
    let breakdown = plan
        .breakdown
        .context("no capacity estimate for explicit GPU pin")?;
    let resident = breakdown
        .model_bytes
        .saturating_add(breakdown.projector_bytes)
        .saturating_add(breakdown.speculative_bytes);
    let post_weight = breakdown
        .kv_bytes_per_token
        .saturating_mul(skippy_api::family_policy::stage_kv_pool_cells(config))
        .saturating_add(breakdown.recurrent_bytes)
        .saturating_add(breakdown.compute_charge_bytes);
    let required = resident.saturating_add(post_weight);
    let exhausted = |available: u64| skippy_api::placement::PlacementError::Exhausted {
        device: Some(id.to_string()),
        requested: required,
        available,
    };
    if !plan.fits() || required > budget {
        return Err(exhausted(budget).into());
    }
    if post_weight > breakdown.usable_post_weight_budget_bytes {
        let available = resident.saturating_add(breakdown.usable_post_weight_budget_bytes);
        return Err(exhausted(available).into());
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cli::{Cli, Command};
    use clap::Parser;
    use skippy_api::placement::PlacementError;
    use skippy_coordinator::resource_planning::{
        RuntimeResourcePlan, RuntimeResourcePlanFit, RuntimeResourcePlanInput,
        RuntimeResourcePlanningProfile, plan_runtime_resources,
    };
    use skippy_model_artifact::gguf::{GgufCompactMeta, GgufKvCacheQuant};
    use std::num::NonZeroU32;

    fn args(values: &[&str]) -> ServeOpenAiArgs {
        let cli = Cli::try_parse_from(values).unwrap();
        let Command::Serve(args) = cli.command else {
            panic!("expected serve")
        };
        args.public
    }

    #[test]
    fn local_source_and_stage_config_are_exclusive() {
        for values in [
            vec![
                "skippy",
                "serve",
                "--config",
                "stage.json",
                "--model-path",
                "model.gguf",
            ],
            vec![
                "skippy",
                "serve",
                "--config",
                "stage.json",
                "--ctx-size",
                "512",
            ],
        ] {
            assert!(Cli::try_parse_from(values).is_err());
        }
    }

    #[test]
    fn local_model_rejects_invalid_options_before_reading_weights() {
        let args = args(&[
            "skippy",
            "serve",
            "--model-path",
            "missing.gguf",
            "--ctx-size",
            "0",
        ]);
        assert!(
            prepare_openai_stage(&args)
                .unwrap_err()
                .to_string()
                .contains("ctx_size")
        );
    }

    /// A header whose KV the static estimate prices, for the pin check.
    fn priced_metadata() -> GgufCompactMeta {
        GgufCompactMeta {
            context_length: 32_768,
            head_count: 32,
            kv_head_count: 8,
            layer_count: 32,
            key_length: 128,
            value_length: 128,
            ..Default::default()
        }
    }

    /// A plan for four lanes of a 1 GB model on a device of `vram_bytes`, on
    /// the CLI's own terms: no measurement.
    fn pinned_plan(
        metadata: &GgufCompactMeta,
        ctx_size_override: Option<u32>,
        vram_bytes: u64,
    ) -> RuntimeResourcePlan {
        plan_runtime_resources(RuntimeResourcePlanInput {
            ctx_size_override,
            parallel_override: Some(4),
            model_bytes: 1_000_000_000,
            projector_bytes: 0,
            vram_bytes,
            metadata: Some(metadata),
            kv_cache_quant: GgufKvCacheQuant::Q8_0,
            local_layer_fraction: None,
            planning_profile: RuntimeResourcePlanningProfile::DedicatedLocal,
            measured_buffers: None,
        })
    }

    fn pinned_stage_config(ctx_size: u32, kv_pool_tokens: Option<NonZeroU32>) -> StageConfig {
        StageConfig {
            ctx_size,
            lane_count: 4,
            kv_pool_tokens,
            ..Default::default()
        }
    }

    fn exhausted(error: anyhow::Error) -> PlacementError {
        error.downcast().expect("a placement error")
    }

    /// The pin check charges the KV pool the resolved config allocates. With
    /// the default pool every lane holds the full context (context x lanes
    /// cells); a configured shared pool holds fewer cells, and a pinned load
    /// the default pool could not fit is admitted.
    #[test]
    fn a_pinned_load_is_charged_the_configured_shared_pool() {
        let metadata = priced_metadata();
        let device = 2_000_000_000;
        let plan = pinned_plan(&metadata, Some(8_192), device);
        let breakdown = plan.breakdown.unwrap();
        assert!(matches!(
            breakdown.fit,
            RuntimeResourcePlanFit::UnverifiedOverride(_)
        ));
        // 32 layers of 8 q8_0 heads of 128: 2176 B a layer.
        let per_cell = breakdown.kv_bytes_per_token;
        assert_eq!(per_cell, 32 * 2176);

        let error = exhausted(
            check_pinned_device_capacity("gpu-0", device, &plan, &pinned_stage_config(8_192, None))
                .unwrap_err(),
        );
        assert!(matches!(
            error,
            PlacementError::Exhausted {
                requested,
                available,
                ..
            } if requested == 1_000_000_000 + per_cell * 8_192 * 4 && available == device
        ));

        check_pinned_device_capacity(
            "gpu-0",
            device,
            &plan,
            &pinned_stage_config(8_192, NonZeroU32::new(8_192)),
        )
        .unwrap();
    }

    /// An explicit context only the static estimate priced is kept as asked by
    /// the planner, but a pinned load has nothing else to confirm it: the
    /// estimate's reserve is the check's limit too, and an override whose KV
    /// exceeds it is refused on a device with the raw bytes to hold it. A
    /// context the planner chose sits within the reserve and is admitted.
    #[test]
    fn a_pinned_override_the_static_reserve_cannot_afford_is_refused() {
        let metadata = priced_metadata();
        let device = 3_500_000_000;
        let plan = pinned_plan(&metadata, Some(8_192), device);
        let breakdown = plan.breakdown.unwrap();
        assert!(plan.fits());
        let required = 1_000_000_000 + breakdown.kv_bytes_per_token * 8_192 * 4;
        assert!(required <= device);
        assert!(
            breakdown.kv_bytes_per_token * 8_192 * 4 > breakdown.usable_post_weight_budget_bytes
        );

        let error = exhausted(
            check_pinned_device_capacity("gpu-0", device, &plan, &pinned_stage_config(8_192, None))
                .unwrap_err(),
        );
        assert!(matches!(
            error,
            PlacementError::Exhausted {
                requested,
                available,
                ..
            } if requested == required
                && available == 1_000_000_000 + breakdown.usable_post_weight_budget_bytes
        ));

        let auto = pinned_plan(&metadata, None, device);
        assert!(matches!(
            auto.breakdown.unwrap().fit,
            RuntimeResourcePlanFit::VerifiedFit(_)
        ));
        check_pinned_device_capacity(
            "gpu-0",
            device,
            &auto,
            &pinned_stage_config(auto.context_length, None),
        )
        .unwrap();
    }

    #[test]
    fn local_model_preparation_requires_gguf_for_checkpoint_inputs() {
        let root = tempfile::tempdir().unwrap();
        let weights = root.path().join("model.safetensors");
        let index = root.path().join("model.safetensors.index.json");
        std::fs::write(&weights, b"checkpoint").unwrap();
        std::fs::write(&index, b"{}").unwrap();
        for path in [root.path(), weights.as_path(), index.as_path()] {
            let args = args(&["skippy", "serve", "--model-path", path.to_str().unwrap()]);
            let error = prepare_openai_stage(&args).unwrap_err();
            assert!(format!("{error:#}").contains("Convert the SafeTensors checkpoint to GGUF"));
        }
    }

    #[test]
    fn local_model_uses_verified_identity_and_shared_stage_options() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("tiny.gguf");
        let mut bytes = Vec::from(*b"GGUF");
        bytes.extend_from_slice(&3u32.to_le_bytes());
        bytes.extend_from_slice(&0u64.to_le_bytes());
        bytes.extend_from_slice(&4u64.to_le_bytes());
        let string = |bytes: &mut Vec<u8>, value: &str| {
            bytes.extend_from_slice(&(value.len() as u64).to_le_bytes());
            bytes.extend_from_slice(value.as_bytes());
        };
        string(&mut bytes, "general.architecture");
        bytes.extend_from_slice(&8u32.to_le_bytes());
        string(&mut bytes, "llama");
        for (key, value) in [
            ("llama.block_count", 2u32),
            ("llama.embedding_length", 128),
            ("llama.context_length", 4096),
        ] {
            string(&mut bytes, key);
            bytes.extend_from_slice(&4u32.to_le_bytes());
            bytes.extend_from_slice(&value.to_le_bytes());
        }
        std::fs::write(&path, bytes).unwrap();
        let explicit_args = args(&[
            "skippy",
            "serve",
            "--model-path",
            path.to_str().unwrap(),
            "--model-id",
            "tiny",
            "--ctx-size",
            "512",
            "--n-gpu-layers",
            "0",
            "--generation-concurrency",
            "2",
        ]);
        let config = prepare_openai_stage(&explicit_args).unwrap();
        let identity = skippy_api::source::synthetic_direct_gguf_package("tiny", &path).unwrap();
        assert_eq!(
            config.source_model_sha256.as_deref(),
            Some(identity.source_model_sha256.as_str())
        );
        assert_eq!(
            config.manifest_sha256.as_deref(),
            Some(identity.manifest_sha256.as_str())
        );
        assert_eq!(
            config.model_path,
            Some(identity.source_model_path.to_string_lossy().into_owned())
        );
        assert_eq!(config.layer_end, 2);
        assert_eq!(config.ctx_size, 512);
        assert_eq!(config.lane_count, 2);
        assert_eq!(config.n_gpu_layers, 0);
        assert!(config.resident_tensor_names.is_empty());
        assert!(config.execution_contract.is_empty());
        assert!(config.run_id.starts_with("skippy-"));

        let default_args = args(&["skippy", "serve", "--model-path", path.to_str().unwrap()]);
        let default_config = prepare_openai_stage(&default_args).unwrap();
        assert_eq!(default_config.ctx_size, 4096);
        assert_eq!(default_config.lane_count, 4);
    }

    #[test]
    fn local_model_passes_projector_to_shared_stage() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("tiny.gguf");
        let mut bytes = Vec::from(*b"GGUF");
        bytes.extend_from_slice(&3u32.to_le_bytes());
        bytes.extend_from_slice(&0u64.to_le_bytes());
        bytes.extend_from_slice(&4u64.to_le_bytes());
        let string = |bytes: &mut Vec<u8>, value: &str| {
            bytes.extend_from_slice(&(value.len() as u64).to_le_bytes());
            bytes.extend_from_slice(value.as_bytes());
        };
        string(&mut bytes, "general.architecture");
        bytes.extend_from_slice(&8u32.to_le_bytes());
        string(&mut bytes, "llama");
        for (key, value) in [
            ("llama.block_count", 2u32),
            ("llama.embedding_length", 128),
            ("llama.context_length", 4096),
        ] {
            string(&mut bytes, key);
            bytes.extend_from_slice(&4u32.to_le_bytes());
            bytes.extend_from_slice(&value.to_le_bytes());
        }
        std::fs::write(&path, bytes).unwrap();
        let projector = dir.path().join("mmproj-tiny.gguf");
        std::fs::write(&projector, b"projector").unwrap();
        let args = args(&[
            "skippy",
            "serve",
            "--model-path",
            path.to_str().unwrap(),
            "--mmproj",
            projector.to_str().unwrap(),
        ]);
        let config = prepare_openai_stage(&args).unwrap();
        assert_eq!(config.projector_path.as_deref(), projector.to_str());
    }
}
