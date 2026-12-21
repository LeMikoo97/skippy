use anyhow::{Result, ensure};
use skippy_ffi::bindings::llama::ggml_type;

use super::{FlashAttentionType, GGML_TYPE_Q8_0, RuntimeConfig, SplitMode};

pub(super) const TYPE: u32 = ggml_type::Turbo4 as u32;

pub(super) fn validate_layout(config: &RuntimeConfig) -> Result<(), &'static str> {
    if config.cache_type_k == TYPE {
        return Err("Turbo4 is supported only for the value cache");
    }
    if config.cache_type_v != TYPE {
        return Ok(());
    }
    if config.cache_type_k != GGML_TYPE_Q8_0 {
        return Err("Turbo4 values require q8_0 keys");
    }
    if config.flash_attn_type != FlashAttentionType::Enabled {
        return Err("Turbo4 values require Flash Attention to be enabled");
    }
    if config.n_gpu_layers == 0 || config.kv_offload == Some(false) {
        return Err("Turbo4 values require GPU layer placement and KV offload");
    }
    if matches!(
        config.selected_backend_device.as_deref(),
        Some("CPU" | "CPU0")
    ) {
        return Err("Turbo4 values require CUDA or Metal placement; the selected device is CPU");
    }
    if config.split_mode == SplitMode::Tensor {
        return Err("Turbo4 values do not support tensor splitting");
    }
    if config.kv_row_attention == Some(true) {
        return Err("Turbo4 values require dense attention instead of KV row lists");
    }
    Ok(())
}

pub(super) fn require_runtime_capability() -> Result<()> {
    ensure!(
        skippy_ffi::try_abi_features()
            .is_some_and(|bits| bits & skippy_ffi::FEATURE_TURBO4_KV != 0),
        "the loaded native runtime does not advertise Q8-key/Turbo4-value KV support"
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn turbo4_requires_q8_keys_offloaded_values_and_dense_flash_attention() {
        let supported = RuntimeConfig {
            cache_type_k: GGML_TYPE_Q8_0,
            cache_type_v: TYPE,
            flash_attn_type: FlashAttentionType::Enabled,
            n_gpu_layers: -1,
            ..Default::default()
        };
        assert_eq!(super::super::parse_cache_type("turbo4").unwrap(), TYPE);
        assert_ne!(TYPE, ggml_type::F8E4M3 as u32);
        assert!(validate_layout(&supported).is_ok());
        for unsupported in [
            RuntimeConfig {
                cache_type_k: TYPE,
                ..supported.clone()
            },
            RuntimeConfig {
                cache_type_k: ggml_type::F16 as u32,
                ..supported.clone()
            },
            RuntimeConfig {
                flash_attn_type: FlashAttentionType::Auto,
                ..supported.clone()
            },
            RuntimeConfig {
                kv_offload: Some(false),
                ..supported.clone()
            },
            RuntimeConfig {
                selected_backend_device: Some("CPU".into()),
                ..supported.clone()
            },
            RuntimeConfig {
                selected_backend_device: Some("CPU0".into()),
                ..supported.clone()
            },
            RuntimeConfig {
                split_mode: SplitMode::Tensor,
                ..supported.clone()
            },
            RuntimeConfig {
                kv_row_attention: Some(true),
                ..supported
            },
        ] {
            assert!(validate_layout(&unsupported).is_err());
        }
    }
}
