use std::path::Path;

use skippy_protocol::{StageConfig, StageKvCacheConfig, StageKvCacheMode};

use skippy_model_artifact::gguf::{GgufCompactMeta, GgufKvCacheType, scan_gguf_compact_meta};

const DEFAULT_PREFIX_CACHE_MIN_TOKENS: u64 = 256;
const DEFAULT_PREFIX_CACHE_MAX_ENTRIES: usize = 512;
const MOE_MIN_EXPERT_COUNT: u32 = 16;
const MOE_DEFAULT_N_UBATCH: u32 = 2048;

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct FamilyPolicy {
    pub prefix_cache: FamilyPrefixCachePolicy,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub enum FamilyPrefixCachePolicy {
    Auto { min_tokens: u64, max_entries: usize },
}

impl FamilyPolicy {
    pub fn stage_kv_cache_config_for_stage(
        &self,
        config: &StageConfig,
    ) -> Option<StageKvCacheConfig> {
        self.stage_kv_cache_config_for_stage_with_meta(config, None)
    }

    pub fn stage_kv_cache_config_for_package(
        &self,
        config: &StageConfig,
        package_dir: &Path,
    ) -> Option<StageKvCacheConfig> {
        let metadata = scan_gguf_compact_meta(&package_dir.join("shared/metadata.gguf"));
        self.stage_kv_cache_config_for_stage_with_meta(config, metadata.as_ref())
    }

    fn stage_kv_cache_config_for_stage_with_meta(
        &self,
        config: &StageConfig,
        package_meta: Option<&GgufCompactMeta>,
    ) -> Option<StageKvCacheConfig> {
        let FamilyPrefixCachePolicy::Auto {
            min_tokens,
            max_entries,
        } = self.prefix_cache;
        let max_bytes = derive_stage_cache_max_bytes(config, package_meta).unwrap_or(0);
        let bounded_entries = derive_max_entries_from_kv_cells(config, min_tokens, max_entries);
        Some(StageKvCacheConfig {
            exact_max_bytes: None,
            mode: StageKvCacheMode::LookupRecord,
            // The host sets cache budgets. The loaded native graph and memory
            // determine the concrete representation inside the server.
            max_entries: bounded_entries,
            max_bytes,
            l2_max_bytes: 0,
            l1_checkpoint_max_bytes: None,
            codec: skippy_protocol::StageKvCacheCodec::Native,
            min_tokens,
            shared_prefix_stride_tokens: 128,
            shared_prefix_record_limit: derive_shared_prefix_record_limit(bounded_entries),
            prefill_admission: Default::default(),
            retention: Default::default(),
            persistence: None,
        })
    }
}

const MIN_SHARED_PREFIX_RECORD_LIMIT: u64 = 2;
const MAX_SHARED_PREFIX_RECORD_LIMIT: u64 = 6;

fn derive_shared_prefix_record_limit(max_entries: usize) -> u64 {
    let quarter_of_cache = (max_entries as u64) / 4;
    quarter_of_cache.clamp(
        MIN_SHARED_PREFIX_RECORD_LIMIT,
        MAX_SHARED_PREFIX_RECORD_LIMIT,
    )
}

/// Cells the native KV pool of a stage holds, as the shared-pool patch
/// allocates them: `context_length × lane_count` when no pool size is set, the
/// configured `kv_pool_tokens` otherwise, and never fewer than one lane's
/// context.
pub fn stage_kv_pool_cells(config: &StageConfig) -> u64 {
    let per_lane = u64::from(config.ctx_size.max(1));
    let lanes = u64::from(config.lane_count.max(1));
    config
        .kv_pool_tokens
        .map_or_else(
            || per_lane.saturating_mul(lanes),
            |pool| u64::from(pool.get()),
        )
        .max(per_lane)
}

fn derive_max_entries_from_kv_cells(
    config: &StageConfig,
    min_tokens: u64,
    policy_default: usize,
) -> usize {
    if min_tokens == 0 {
        return policy_default;
    }
    let cache_budget_cells = stage_kv_pool_cells(config) / 2;
    let kv_capped = usize::try_from(cache_budget_cells / min_tokens).unwrap_or(usize::MAX);
    kv_capped.clamp(1, policy_default)
}

pub fn family_policy_for_stage_config(config: &StageConfig) -> FamilyPolicy {
    generic_model_policy(stage_model_meta(config).as_ref())
}

fn stage_model_meta(config: &StageConfig) -> Option<GgufCompactMeta> {
    [
        config.materialized_path.as_deref(),
        config.source_model_path.as_deref(),
        config.model_path.as_deref(),
    ]
    .into_iter()
    .flatten()
    .find_map(|path| scan_stage_cache_meta(Path::new(path)))
}

pub fn family_policy_for_compact_meta(meta: &GgufCompactMeta) -> FamilyPolicy {
    generic_model_policy(Some(meta))
}

pub fn family_policy_for_model_path(path: impl AsRef<Path>) -> FamilyPolicy {
    let metadata = scan_stage_cache_meta(path.as_ref());
    generic_model_policy(metadata.as_ref())
}

/// Sets an unset `n_ubatch` for an MoE stage: its expert routing amortizes over a
/// 2048-token chunk bounded by `n_batch`. Everything else, including a stage
/// exporting an activation frame (one microbatch bounds what a step reads of its
/// exports), keeps the unset default.
pub(crate) fn apply_default_n_ubatch(config: &mut StageConfig) {
    if config.n_ubatch.is_some() || config.emits_activation_frame() {
        return;
    }
    let Some(meta) = stage_model_meta(config) else {
        return;
    };
    if meta.expert_count >= MOE_MIN_EXPERT_COUNT {
        config.n_ubatch = Some(
            MOE_DEFAULT_N_UBATCH.min(
                config
                    .n_batch
                    .unwrap_or(skippy_runtime::LLAMA_SERVER_DEFAULT_N_BATCH),
            ),
        );
    }
}

fn generic_model_policy(_meta: Option<&GgufCompactMeta>) -> FamilyPolicy {
    FamilyPolicy {
        prefix_cache: FamilyPrefixCachePolicy::Auto {
            min_tokens: DEFAULT_PREFIX_CACHE_MIN_TOKENS,
            max_entries: DEFAULT_PREFIX_CACHE_MAX_ENTRIES,
        },
    }
}

fn derive_stage_cache_max_bytes(
    config: &StageConfig,
    package_meta: Option<&GgufCompactMeta>,
) -> Option<u64> {
    if let Some(max_bytes) =
        package_meta.and_then(|meta| estimate_stage_cache_max_bytes(config, meta))
    {
        return Some(max_bytes);
    }

    stage_model_meta(config).and_then(|meta| estimate_stage_cache_max_bytes(config, &meta))
}

fn scan_stage_cache_meta(path: &Path) -> Option<GgufCompactMeta> {
    scan_gguf_compact_meta(path)
        .or_else(|| scan_gguf_compact_meta(&path.join("shared/metadata.gguf")))
}

fn estimate_stage_cache_max_bytes(config: &StageConfig, meta: &GgufCompactMeta) -> Option<u64> {
    let stage_layers = config.layer_end.checked_sub(config.layer_start)?;
    if stage_layers == 0 {
        return None;
    }

    let kv_heads = if meta.kv_head_count > 0 {
        meta.kv_head_count
    } else {
        meta.head_count
    };
    let key_width = if meta.key_length > 0 {
        meta.key_length
    } else if meta.embedding_size > 0 && kv_heads > 0 {
        meta.embedding_size.checked_div(kv_heads)?
    } else {
        return None;
    };
    let value_width = if meta.value_length > 0 {
        meta.value_length
    } else if meta.embedding_size > 0 && kv_heads > 0 {
        meta.embedding_size.checked_div(kv_heads)?
    } else {
        return None;
    };

    let key_elems_per_token = u64::from(key_width).checked_mul(u64::from(kv_heads))?;
    let value_elems_per_token = u64::from(value_width).checked_mul(u64::from(kv_heads))?;
    let key_bytes_per_token = dtype_bytes(key_elems_per_token, &config.cache_type_k)?;
    let value_bytes_per_token = dtype_bytes(value_elems_per_token, &config.cache_type_v)?;
    let bytes_per_token_layer = key_bytes_per_token.checked_add(value_bytes_per_token)?;

    let full_pool_bytes = bytes_per_token_layer
        .checked_mul(u64::from(stage_layers))?
        .checked_mul(u64::from(config.ctx_size.max(1)))?;
    let cache_budget_bytes = full_pool_bytes / 2;
    (cache_budget_bytes > 0).then_some(cache_budget_bytes)
}

fn dtype_bytes(elements: u64, dtype: &str) -> Option<u64> {
    match dtype.trim().to_ascii_lowercase().as_str() {
        "f32" => elements.checked_mul(4),
        "bf16" => elements.checked_mul(2),
        "q8" => GgufKvCacheType::Q8_0.bytes_for_elements(elements),
        "q8_1" => ggml_block_bytes(elements, 32, 36),
        "q4" | "iq4_nl" => GgufKvCacheType::Q4_0.bytes_for_elements(elements),
        "q4_1" => ggml_block_bytes(elements, 32, 20),
        dtype => GgufKvCacheType::from_llama_arg(dtype)?.bytes_for_elements(elements),
    }
}

fn ggml_block_bytes(elements: u64, block_size: u64, type_size: u64) -> Option<u64> {
    elements.div_ceil(block_size).checked_mul(type_size)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;

    fn stage_config() -> StageConfig {
        StageConfig {
            model_id: "misleading/model-name".to_string(),
            layer_start: 0,
            layer_end: 2,
            ctx_size: 1024,
            cache_type_k: "f16".to_string(),
            cache_type_v: "q8_0".to_string(),
            ..StageConfig::default()
        }
    }

    fn kv_meta(architecture: &str) -> GgufCompactMeta {
        GgufCompactMeta {
            architecture: architecture.to_string(),
            head_count: 8,
            kv_head_count: 4,
            key_length: 64,
            value_length: 64,
            ..Default::default()
        }
    }

    #[test]
    fn every_model_name_requests_runtime_selected_payload() {
        for model_id in [
            "nvidia/Nemotron-3-Super-120B-A12B-NVFP4-MTPv2",
            "Qwen/Qwen3-8B",
            "future/unknown-architecture",
        ] {
            let mut config = stage_config();
            config.model_id = model_id.to_string();
            let cache = family_policy_for_stage_config(&config)
                .stage_kv_cache_config_for_stage(&config)
                .expect("generic cache policy");
            assert_eq!(cache.mode, StageKvCacheMode::LookupRecord);
        }
    }

    #[test]
    fn stage_cache_cap_tracks_ctx_layers_and_kv_types() {
        let config = stage_config();
        let bytes = estimate_stage_cache_max_bytes(&config, &kv_meta("future_arch"));
        // Per token/layer: K = 4*64*2, V = 4*64*34/32. Two layers and
        // 1024 context cells, with half reserved for active lanes.
        assert_eq!(bytes, Some((512 + 272) * 2 * 1024 / 2));
    }

    #[test]
    fn stage_cache_cap_tracks_turbo4_values() {
        let config = StageConfig {
            cache_type_k: "q8_0".into(),
            cache_type_v: "turbo4".into(),
            ..stage_config()
        };
        let meta = GgufCompactMeta {
            key_length: 128,
            value_length: 128,
            ..kv_meta("qwen3")
        };
        assert_eq!(
            estimate_stage_cache_max_bytes(&config, &meta),
            Some(827_392)
        );
    }

    #[test]
    fn max_entries_scales_with_kv_pool_cells() {
        let mut config = StageConfig {
            ctx_size: 8192,
            lane_count: 1,
            kv_pool_tokens: None,
            ..stage_config()
        };
        assert_eq!(derive_max_entries_from_kv_cells(&config, 256, 512), 16);
        config.lane_count = 4;
        assert_eq!(derive_max_entries_from_kv_cells(&config, 256, 512), 64);
        config.kv_pool_tokens = std::num::NonZeroU32::new(16384);
        assert_eq!(derive_max_entries_from_kv_cells(&config, 256, 512), 32);
        config.kv_pool_tokens = std::num::NonZeroU32::new(4096);
        assert_eq!(derive_max_entries_from_kv_cells(&config, 256, 512), 16);
    }

    #[test]
    fn record_limit_stays_bounded() {
        assert_eq!(derive_shared_prefix_record_limit(1), 2);
        assert_eq!(derive_shared_prefix_record_limit(16), 4);
        assert_eq!(derive_shared_prefix_record_limit(512), 6);
    }

    fn gguf_with_experts(expert_count: u32) -> PathBuf {
        let mut bytes = b"GGUF".to_vec();
        bytes.extend_from_slice(&3u32.to_le_bytes());
        bytes.extend_from_slice(&0i64.to_le_bytes());
        bytes.extend_from_slice(&2i64.to_le_bytes());
        let string = |bytes: &mut Vec<u8>, value: &str| {
            bytes.extend_from_slice(&(value.len() as u64).to_le_bytes());
            bytes.extend_from_slice(value.as_bytes());
        };
        string(&mut bytes, "general.architecture");
        bytes.extend_from_slice(&8u32.to_le_bytes());
        string(&mut bytes, "moe");
        string(&mut bytes, "moe.expert_count");
        bytes.extend_from_slice(&4u32.to_le_bytes());
        bytes.extend_from_slice(&expert_count.to_le_bytes());
        let path = std::env::temp_dir().join(format!(
            "skippy-api-n-ubatch-{expert_count}-{}.gguf",
            std::process::id()
        ));
        std::fs::write(&path, bytes).unwrap();
        path
    }

    #[test]
    fn unset_microbatch_follows_the_model_header() {
        // (experts, n_batch, exports activation frame, explicit n_ubatch)
        for (experts, n_batch, exports, explicit, expected) in [
            (128, None, false, None, Some(2048)),
            (128, Some(1024), false, None, Some(1024)),
            (0, None, false, None, None),
            (128, None, true, None, None),
            (128, None, false, Some(256), Some(256)),
        ] {
            let model = gguf_with_experts(experts);
            let mut config = StageConfig {
                model_path: Some(model.to_string_lossy().into_owned()),
                n_batch,
                n_ubatch: explicit,
                ..stage_config()
            };
            if exports {
                config.resident_tensor_names = vec!["hidden".to_string()];
                config.activation_export_identities = vec!["export".to_string()];
            }
            apply_default_n_ubatch(&mut config);
            assert_eq!(
                config.n_ubatch, expected,
                "experts={experts} n_batch={n_batch:?} exports={exports} explicit={explicit:?}"
            );
            std::fs::remove_file(model).unwrap();
        }
    }
}
