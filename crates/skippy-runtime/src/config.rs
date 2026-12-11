use std::num::NonZeroU32;

use anyhow::{Context, Result, anyhow};
use skippy::{
    StagedModelLoadMode, StagedModelSplitMode, StagedMtpSourceMode, StagedOpenConfig,
    StagedTristateOverride,
};
use skippy_ffi::LoadMode;

mod host_expert_layers;
pub use host_expert_layers::HostExpertLayers;

pub const GGML_TYPE_F32: u32 = 0;
pub const GGML_TYPE_F16: u32 = 1;
pub const GGML_TYPE_Q4_0: u32 = 2;
pub const GGML_TYPE_Q8_0: u32 = 8;
pub const GGML_TYPE_I32: u32 = 26;
pub const LLAMA_SERVER_DEFAULT_N_BATCH: u32 = 2048;
pub const LLAMA_SERVER_DEFAULT_N_UBATCH: u32 = 512;
/// Unified-KV prefill batch default. Keep llama-server's 2048-token batch so
/// the always-unified serving cutover does not regress the N=1 baseline.
pub const SKIPPY_UNIFIED_KV_DEFAULT_N_BATCH: u32 = LLAMA_SERVER_DEFAULT_N_BATCH;

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
#[repr(i32)]
pub enum FlashAttentionType {
    #[default]
    Auto = -1,
    Disabled = 0,
    Enabled = 1,
}

/// Selects whether this target keeps no MTP tensors, its integrated MTP heads,
/// or waits for an external MTP sidecar to attach.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum MtpSource {
    #[default]
    Disabled,
    Integrated,
    External,
}

impl MtpSource {
    const fn to_staged(self) -> StagedMtpSourceMode {
        match self {
            Self::Disabled => StagedMtpSourceMode::Disabled,
            Self::Integrated => StagedMtpSourceMode::Integrated,
            Self::External => StagedMtpSourceMode::External,
        }
    }
}

/// How to split the model across multiple GPUs, mirroring upstream
/// `llama_split_mode`. `Auto` preserves llama.cpp's derived default.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum SplitMode {
    #[default]
    Auto,
    None,
    Layer,
    Row,
    Tensor,
}

impl SplitMode {
    const fn to_staged(self) -> StagedModelSplitMode {
        match self {
            Self::Auto => StagedModelSplitMode::Auto,
            Self::None => StagedModelSplitMode::None,
            Self::Layer => StagedModelSplitMode::Layer,
            Self::Row => StagedModelSplitMode::Row,
            Self::Tensor => StagedModelSplitMode::Tensor,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RuntimeConfig {
    pub stage_index: u32,
    pub layer_start: u32,
    pub layer_end: u32,
    pub ctx_size: u32,
    pub lane_count: u32,
    pub n_batch: Option<u32>,
    pub n_ubatch: Option<u32>,
    pub n_threads: Option<u32>,
    pub n_threads_batch: Option<u32>,
    pub n_gpu_layers: i32,
    pub mmap: Option<bool>,
    pub mlock: bool,
    pub repack: bool,
    pub selected_backend_device: Option<String>,
    pub cache_type_k: u32,
    pub cache_type_v: u32,
    pub flash_attn_type: FlashAttentionType,
    pub load_mode: LoadMode,
    pub projector_path: Option<String>,
    pub projector_use_gpu: Option<bool>,
    pub media_marker: Option<String>,
    pub image_min_tokens: Option<u32>,
    pub image_max_tokens: Option<u32>,
    pub batch_max_tokens: Option<u32>,
    pub glm_dsa_policy: GlmDsaPolicy,
    pub mtp_source: MtpSource,
    /// Exact native tensor names admitted for this stage. An empty set means
    /// an unsplit full-model load; split stages have no range-based fallback.
    pub resident_tensor_names: Vec<String>,
    /// Opaque planner-produced contract for decoder and auxiliary dependencies.
    pub execution_contract: String,
    /// Planner value identities imported by this stage, in native frontier order.
    pub activation_import_identities: Vec<String>,
    /// Stable live-graph tensor bindings paired with imported planner identities.
    pub activation_import_bindings: Vec<String>,
    /// Planner value identities exported by this stage, in native frontier order.
    pub activation_export_identities: Vec<String>,
    /// Stable live-graph tensor bindings paired with exported planner identities.
    pub activation_export_bindings: Vec<String>,
    /// K/V cache backend offload. `None` preserves llama.cpp's derived
    /// default (offloaded); `Some` forces the value.
    pub kv_offload: Option<bool>,
    /// Whether the KV cache is unified across lanes. `None` derives the value
    /// from lane count; `Some(true)` and `Some(false)` select it explicitly.
    /// Recurrent and hybrid models always use unified KV.
    pub kv_unified: Option<bool>,
    /// Sliding-window-attention full (unshifted) cache window. `None`
    /// preserves llama.cpp's built-in default (full).
    pub swa_full: Option<bool>,
    /// Cells in the unified KV pool, which the lanes share; at least
    /// `ctx_size`. `None` reserves `ctx_size` for every lane.
    pub kv_pool_tokens: Option<NonZeroU32>,
    /// Zero KV cells as the pool's high-water mark advances rather than all
    /// at load. `None` and `Some(true)` are lazy wherever the cache supports
    /// it; `Some(false)` zeroes the whole pool at load and keeps every page.
    pub kv_lazy_clear: Option<bool>,
    /// Hand the pages of free KV cells back to the system. `None` and
    /// `Some(true)` release wherever the pool's memory is host-visible.
    pub kv_release_pages: Option<bool>,
    /// Read a unified pool through per-owner row lists. `None` and
    /// `Some(true)` use them wherever the backend supports it; `Some(false)`
    /// keeps ordinary attention over the whole pool.
    pub kv_row_attention: Option<bool>,
    /// Threads that sample the requests of one decode wave. `None` uses the
    /// calling thread plus as many pooled helpers as the wave and the
    /// hardware allow; one samples on the calling thread alone; any other
    /// value caps the calling thread plus helpers.
    pub sample_threads: Option<NonZeroU32>,
    /// Whether the backend offloads host tensor operations to device. `None`
    /// preserves llama.cpp's derived default (enabled).
    pub op_offload: Option<bool>,
    /// Whether model loading bypasses the host buffer, allowing extra
    /// buffers to be used.
    pub no_host_buffer: bool,
    /// Whether to validate model tensor data while loading.
    pub check_tensors: bool,
    /// Forces direct I/O for model loading, taking precedence over `mmap`
    /// and `mlock` when set.
    pub direct_io: bool,
    /// Explicit GPU index used for the entire model when `split_mode`
    /// resolves to `none`. `None` preserves llama.cpp's derived default.
    pub main_gpu: Option<u32>,
    /// How to split the model across multiple GPUs.
    pub split_mode: SplitMode,
    /// Absolute block range whose routed-expert tensors load into host memory
    /// instead of accelerator memory. `None` keeps every expert on the
    /// accelerator.
    pub host_expert_layers: Option<HostExpertLayers>,
    /// Recurrent-state rollback depth for recurrent and hybrid models. A
    /// speculative plan sets it to its largest verify window so verify rolls
    /// back in place; `0` disables snapshots. Windows outside native retention
    /// use the existing checkpoint/replay fallback.
    pub recurrent_rollback_tokens: u32,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum GlmDsaPolicy {
    #[default]
    Auto,
    V1,
}

const fn tristate(value: Option<bool>) -> StagedTristateOverride {
    match value {
        None => StagedTristateOverride::Auto,
        Some(false) => StagedTristateOverride::ForceFalse,
        Some(true) => StagedTristateOverride::ForceTrue,
    }
}

const fn load_mode_to_staged(mode: LoadMode) -> StagedModelLoadMode {
    match mode {
        LoadMode::RuntimeSlice => StagedModelLoadMode::RuntimeSlice,
        LoadMode::LayerPackage => StagedModelLoadMode::LayerPackage,
        LoadMode::ArtifactSlice => StagedModelLoadMode::ArtifactSlice,
    }
}

fn validate_string_list(values: &[String], label: &str) -> Result<Vec<String>> {
    values
        .iter()
        .map(|value| {
            anyhow::ensure!(!value.is_empty(), "{label} must not be empty");
            anyhow::ensure!(
                !value.as_bytes().contains(&0),
                "{label} contains an interior NUL byte"
            );
            Ok(value.clone())
        })
        .collect()
}

impl RuntimeConfig {
    pub fn has_stage_plan(&self) -> bool {
        !self.resident_tensor_names.is_empty()
    }

    pub fn is_source_stage(&self) -> bool {
        !self.has_stage_plan() || self.activation_import_identities.is_empty()
    }

    pub fn is_terminal_stage(&self) -> bool {
        !self.has_stage_plan() || self.activation_export_identities.is_empty()
    }

    pub fn validate(&self) -> Result<(), &'static str> {
        if self.layer_start >= self.layer_end {
            return Err("layer_start must be less than layer_end");
        }
        if self
            .host_expert_layers
            .is_some_and(|layers| HostExpertLayers::new(layers.start, layers.end).is_none())
        {
            return Err("host_expert_layers must contain between 1 and 4096 blocks");
        }
        if self
            .selected_backend_device
            .as_deref()
            .is_some_and(str::is_empty)
        {
            return Err("selected_backend_device must not be empty");
        }
        if self.projector_path.as_deref().is_some_and(str::is_empty) {
            return Err("projector_path must not be empty");
        }
        if self.n_batch == Some(0) {
            return Err("n_batch must be greater than zero when provided");
        }
        if self.n_ubatch == Some(0) {
            return Err("n_ubatch must be greater than zero when provided");
        }
        if self.n_threads == Some(0) {
            return Err("n_threads must be greater than zero when provided");
        }
        if self.n_threads_batch == Some(0) {
            return Err("n_threads_batch must be greater than zero when provided");
        }
        Ok(())
    }

    pub(crate) fn to_staged_open_config(&self) -> Result<StagedOpenConfig> {
        self.validate().map_err(anyhow::Error::msg)?;
        let mmap = self.mmap.or_else(|| {
            (self.has_stage_plan() && self.load_mode == LoadMode::RuntimeSlice).then_some(false)
        });
        let n_batch = self
            .n_batch
            .unwrap_or_else(|| default_n_batch_for_lane_count(self.lane_count));
        let n_ubatch = self.n_ubatch.unwrap_or(LLAMA_SERVER_DEFAULT_N_UBATCH);
        let selected_backend_device = match self.selected_backend_device.as_ref() {
            Some(device) => {
                anyhow::ensure!(
                    !device.as_bytes().contains(&0),
                    "selected_backend_device contains an interior NUL byte"
                );
                device.clone()
            }
            None => String::new(),
        };
        let resident_identities =
            validate_string_list(&self.resident_tensor_names, "resident tensor name")?;
        anyhow::ensure!(
            resident_identities
                .windows(2)
                .all(|window| window[0].as_bytes() < window[1].as_bytes()),
            "resident tensor names must be strictly sorted and unique"
        );
        let import_identities = validate_string_list(
            &self.activation_import_identities,
            "activation import identity",
        )?;
        anyhow::ensure!(
            self.activation_import_bindings.len() == self.activation_import_identities.len(),
            "activation import bindings must match activation import identities"
        );
        let import_bindings = validate_string_list(
            &self.activation_import_bindings,
            "activation import binding",
        )?;
        let export_identities = validate_string_list(
            &self.activation_export_identities,
            "activation export identity",
        )?;
        anyhow::ensure!(
            self.activation_export_bindings.len() == self.activation_export_identities.len(),
            "activation export bindings must match activation export identities"
        );
        let export_bindings = validate_string_list(
            &self.activation_export_bindings,
            "activation export binding",
        )?;
        anyhow::ensure!(
            !self.execution_contract.as_bytes().contains(&0),
            "execution_contract contains an interior NUL byte"
        );
        Ok(StagedOpenConfig {
            stage_index: i32::try_from(self.stage_index).context("stage_index exceeds i32")?,
            layer_start: i32::try_from(self.layer_start).context("layer_start exceeds i32")?,
            layer_end: i32::try_from(self.layer_end).context("layer_end exceeds i32")?,
            ctx_size: self.ctx_size,
            lane_count: self.lane_count,
            n_batch,
            n_ubatch,
            n_threads: self
                .n_threads
                .map(i32::try_from)
                .transpose()
                .context("n_threads exceeds i32")?
                .unwrap_or(0),
            n_threads_batch: self
                .n_threads_batch
                .or(self.n_threads)
                .map(i32::try_from)
                .transpose()
                .context("n_threads_batch exceeds i32")?
                .unwrap_or(0),
            n_gpu_layers: self.n_gpu_layers,
            mmap,
            mlock: self.mlock,
            disable_repack: !self.repack,
            direct_io: self.direct_io,
            check_tensors: self.check_tensors,
            no_host_buffer: self.no_host_buffer,
            cache_type_k: i32::try_from(self.cache_type_k).context("cache_type_k exceeds i32")?,
            cache_type_v: i32::try_from(self.cache_type_v).context("cache_type_v exceeds i32")?,
            flash_attn_type: self.flash_attn_type as i32,
            load_mode: load_mode_to_staged(self.load_mode),
            mtp_source: self.mtp_source.to_staged(),
            selected_backend_device,
            main_gpu: self
                .main_gpu
                .map(i32::try_from)
                .transpose()
                .context("main_gpu exceeds i32")?,
            split_mode: self.split_mode.to_staged(),
            glm_dsa_policy_profile: match self.glm_dsa_policy {
                GlmDsaPolicy::Auto => 0,
                GlmDsaPolicy::V1 => 1,
            },
            glm_dsa_policy_flags: 0,
            glm_dsa_short_prefill_max_tokens: match self.glm_dsa_policy {
                GlmDsaPolicy::Auto => 0,
                GlmDsaPolicy::V1 => 2048,
            },
            glm_dsa_direct_sparse_decode_max_top_k: 0,
            glm_dsa_dense_sparse_mask_max_bytes: match self.glm_dsa_policy {
                GlmDsaPolicy::Auto => 0,
                GlmDsaPolicy::V1 => 512 * 1024 * 1024,
            },
            glm_dsa_compact_flash_min_kv: match self.glm_dsa_policy {
                GlmDsaPolicy::Auto => 0,
                GlmDsaPolicy::V1 => 1,
            },
            kv_offload: tristate(self.kv_offload),
            kv_unified: tristate(self.kv_unified),
            swa_full: tristate(self.swa_full),
            kv_pool_tokens: self.kv_pool_tokens.map_or(0, NonZeroU32::get),
            kv_lazy_clear: tristate(self.kv_lazy_clear),
            kv_release_pages: tristate(self.kv_release_pages),
            kv_row_attention: tristate(self.kv_row_attention),
            op_offload: tristate(self.op_offload),
            host_expert_start: self
                .host_expert_layers
                .map(|layers| i32::try_from(layers.start))
                .transpose()
                .context("host_expert_layers.start exceeds i32")?
                .unwrap_or(0),
            host_expert_end: self
                .host_expert_layers
                .map(|layers| i32::try_from(layers.end))
                .transpose()
                .context("host_expert_layers.end exceeds i32")?
                .unwrap_or(0),
            recurrent_rollback_tokens: self.recurrent_rollback_tokens,
            n_rs_resident: 0,
            execution_contract: self.execution_contract.clone(),
            resident_identities,
            import_identities,
            import_bindings,
            export_identities,
            export_bindings,
        })
    }

    pub(crate) fn native_log_summary(&self) -> String {
        let n_batch = self
            .n_batch
            .unwrap_or_else(|| default_n_batch_for_lane_count(self.lane_count));
        let n_ubatch = self.n_ubatch.unwrap_or(LLAMA_SERVER_DEFAULT_N_UBATCH);
        format!(
            "stage_index={} layers={}..{} ctx={} lanes={} n_batch={} n_ubatch={} n_gpu_layers={} mmap={} mlock={} repack={} backend={} cache_k={} cache_v={} flash_attn={:?} load_mode={:?} source_stage={} terminal_stage={} mtp_source={:?} resident_tensor_count={} host_expert_layers={}",
            self.stage_index,
            self.layer_start,
            self.layer_end,
            self.ctx_size,
            self.lane_count,
            n_batch,
            n_ubatch,
            self.n_gpu_layers,
            self.mmap
                .map(|value| value.to_string())
                .unwrap_or_else(|| "auto".to_string()),
            self.mlock,
            self.repack,
            self.selected_backend_device.as_deref().unwrap_or("auto"),
            self.cache_type_k,
            self.cache_type_v,
            self.flash_attn_type,
            self.load_mode,
            self.is_source_stage(),
            self.is_terminal_stage(),
            self.mtp_source,
            self.resident_tensor_names.len(),
            self.host_expert_layers
                .map(|layers| format!("{}..{}", layers.start, layers.end))
                .unwrap_or_else(|| "none".to_string()),
        )
    }

    /// Effective decode microbatch for a non-causal projector image chunk,
    /// mirroring how native context creation resolves the batches: the context
    /// size bounds n_batch, and n_batch bounds n_ubatch. A projector image
    /// that does not fit this microbatch is rejected at decode time. A
    /// ctx_size of 0 means automatic on the native side (it resolves to the
    /// model's training context, which the runtime does not know here); keep
    /// the conservative 512-token cap so the automatic configuration still
    /// bounds the image budget instead of collapsing it to zero.
    pub(crate) fn projector_decode_batch(&self) -> u32 {
        self.n_ubatch
            .unwrap_or(LLAMA_SERVER_DEFAULT_N_UBATCH)
            .min(
                self.n_batch
                    .unwrap_or_else(|| default_n_batch_for_lane_count(self.lane_count)),
            )
            .min(if self.ctx_size > 0 {
                self.ctx_size
            } else {
                512
            })
    }
}

/// Unified KV is always enabled; the per-lane batch distinction is removed.
pub(crate) fn default_n_batch_for_lane_count(_lane_count: u32) -> u32 {
    SKIPPY_UNIFIED_KV_DEFAULT_N_BATCH
}

impl Default for RuntimeConfig {
    fn default() -> Self {
        Self {
            stage_index: 0,
            layer_start: 0,
            layer_end: 1,
            ctx_size: 512,
            lane_count: 1,
            n_batch: Some(SKIPPY_UNIFIED_KV_DEFAULT_N_BATCH),
            n_ubatch: Some(LLAMA_SERVER_DEFAULT_N_UBATCH),
            n_threads: None,
            n_threads_batch: None,
            n_gpu_layers: 0,
            mmap: None,
            mlock: false,
            repack: false,
            selected_backend_device: None,
            cache_type_k: GGML_TYPE_F16,
            cache_type_v: GGML_TYPE_F16,
            flash_attn_type: FlashAttentionType::Auto,
            load_mode: LoadMode::RuntimeSlice,
            projector_path: None,
            projector_use_gpu: None,
            media_marker: None,
            image_min_tokens: None,
            image_max_tokens: None,
            batch_max_tokens: None,
            glm_dsa_policy: GlmDsaPolicy::Auto,
            mtp_source: MtpSource::Disabled,
            resident_tensor_names: Vec::new(),
            execution_contract: String::new(),
            activation_import_identities: Vec::new(),
            activation_import_bindings: Vec::new(),
            activation_export_identities: Vec::new(),
            activation_export_bindings: Vec::new(),

            kv_offload: None,
            kv_unified: None,
            swa_full: None,
            kv_pool_tokens: None,
            kv_lazy_clear: None,
            kv_release_pages: None,
            kv_row_attention: None,
            sample_threads: None,
            op_offload: None,
            no_host_buffer: false,
            check_tensors: false,
            direct_io: false,
            main_gpu: None,
            split_mode: SplitMode::Auto,
            host_expert_layers: None,
            recurrent_rollback_tokens: 0,
        }
    }
}

pub fn parse_cache_type(value: &str) -> Result<u32> {
    let normalized = value.trim().to_ascii_lowercase().replace('-', "_");
    match normalized.as_str() {
        "" | "f16" => Ok(GGML_TYPE_F16),
        "q4" | "q4_0" => Ok(GGML_TYPE_Q4_0),
        "q8" | "q8_0" => Ok(GGML_TYPE_Q8_0),
        _ => Err(anyhow!("unsupported KV cache type {value:?}")),
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn recurrent_rollback_zero_and_positive_values_reach_native_unchanged() -> anyhow::Result<()> {
        for depth in [0, 1, 2, 16, 100] {
            let config = super::RuntimeConfig {
                recurrent_rollback_tokens: depth,
                ..super::RuntimeConfig::default()
            };
            assert_eq!(
                config.to_staged_open_config()?.recurrent_rollback_tokens,
                depth
            );
        }
        Ok(())
    }

    use super::*;

    #[test]
    fn runtime_config_rejects_empty_selected_backend_device() {
        let config = RuntimeConfig {
            selected_backend_device: Some(String::new()),
            ..RuntimeConfig::default()
        };

        assert_eq!(
            config.validate(),
            Err("selected_backend_device must not be empty")
        );
    }

    #[test]
    fn runtime_config_rejects_zero_thread_counts() {
        let thread_config = RuntimeConfig {
            n_threads: Some(0),
            ..RuntimeConfig::default()
        };
        let batch_thread_config = RuntimeConfig {
            n_threads_batch: Some(0),
            ..RuntimeConfig::default()
        };

        assert_eq!(
            thread_config.validate(),
            Err("n_threads must be greater than zero when provided")
        );
        assert_eq!(
            batch_thread_config.validate(),
            Err("n_threads_batch must be greater than zero when provided")
        );
    }

    #[test]
    fn projector_decode_batch_is_bounded_by_ctx_size() {
        // Native context creation clamps n_batch to n_ctx and n_ubatch to
        // n_batch; the projector decode cap must fold the context size in too.
        let small_ctx = RuntimeConfig {
            ctx_size: 256,
            n_batch: Some(2048),
            n_ubatch: Some(512),
            ..RuntimeConfig::default()
        };
        assert_eq!(small_ctx.projector_decode_batch(), 256);

        let batches_smaller_than_ctx = RuntimeConfig {
            ctx_size: 4096,
            n_batch: Some(1024),
            n_ubatch: Some(512),
            ..RuntimeConfig::default()
        };
        assert_eq!(batches_smaller_than_ctx.projector_decode_batch(), 512);

        let default_batches_small_ctx = RuntimeConfig {
            ctx_size: 128,
            n_batch: None,
            n_ubatch: None,
            ..RuntimeConfig::default()
        };
        assert_eq!(default_batches_small_ctx.projector_decode_batch(), 128);

        let defaults = RuntimeConfig::default();
        assert_eq!(
            defaults.projector_decode_batch(),
            LLAMA_SERVER_DEFAULT_N_UBATCH.min(SKIPPY_UNIFIED_KV_DEFAULT_N_BATCH)
        );

        let auto_ctx = RuntimeConfig {
            ctx_size: 0,
            n_batch: Some(2048),
            n_ubatch: Some(512),
            ..RuntimeConfig::default()
        };
        assert_eq!(auto_ctx.projector_decode_batch(), 512);
    }

    #[test]
    fn runtime_config_raw_mmap_override_and_mlock_are_distinct() -> anyhow::Result<()> {
        let forced_config = RuntimeConfig {
            mmap: Some(false),
            mlock: true,
            ..RuntimeConfig::default()
        };
        let forced = forced_config.to_staged_open_config()?;

        assert_eq!(forced.mmap, Some(false));
        assert!(forced.mlock);

        let auto_config = RuntimeConfig {
            mmap: None,
            mlock: false,
            ..RuntimeConfig::default()
        };
        let auto = auto_config.to_staged_open_config()?;

        assert_eq!(auto.mmap, None);
        assert!(!auto.mlock);

        Ok(())
    }

    #[test]
    fn graph_admitted_runtime_slice_disables_mmap_by_default() -> anyhow::Result<()> {
        let admitted = RuntimeConfig {
            mmap: None,
            resident_tensor_names: vec!["output.weight".into()],
            ..RuntimeConfig::default()
        }
        .to_staged_open_config()?;
        let explicitly_enabled = RuntimeConfig {
            mmap: Some(true),
            resident_tensor_names: vec!["output.weight".into()],
            ..RuntimeConfig::default()
        }
        .to_staged_open_config()?;

        assert_eq!(admitted.mmap, Some(false));
        assert_eq!(explicitly_enabled.mmap, Some(true));

        let materialized = RuntimeConfig {
            mmap: None,
            load_mode: LoadMode::LayerPackage,
            ..RuntimeConfig::default()
        }
        .to_staged_open_config()?;
        assert_eq!(materialized.mmap, None);

        Ok(())
    }

    #[test]
    fn runtime_config_raw_preserves_exact_resident_tensor_names() -> anyhow::Result<()> {
        let cfg = RuntimeConfig {
            resident_tensor_names: vec!["blk.0.attn.weight".into(), "output.weight".into()],
            execution_contract: "planner-owned-contract".into(),
            ..RuntimeConfig::default()
        }
        .to_staged_open_config()?;

        assert_eq!(cfg.execution_contract, "planner-owned-contract");
        assert_eq!(
            cfg.resident_identities,
            vec!["blk.0.attn.weight".to_string(), "output.weight".to_string()]
        );

        let empty = RuntimeConfig::default().to_staged_open_config()?;
        assert!(empty.resident_identities.is_empty());
        Ok(())
    }

    #[test]
    fn runtime_config_rejects_noncanonical_resident_tensor_names() {
        for names in [
            vec!["output.weight".into(), "blk.0.attn.weight".into()],
            vec!["output.weight".into(), "output.weight".into()],
            vec![String::new()],
        ] {
            let error = RuntimeConfig {
                resident_tensor_names: names,
                ..RuntimeConfig::default()
            }
            .to_staged_open_config()
            .expect_err("noncanonical resident tensor names must fail");
            assert!(error.to_string().contains("resident tensor name"));
        }
    }

    #[test]
    fn runtime_config_derives_stage_ownership_from_frontiers() {
        let source = RuntimeConfig {
            resident_tensor_names: vec!["blk.0.attn.weight".into()],
            activation_export_identities: vec!["activation-0".into()],
            ..RuntimeConfig::default()
        };
        let terminal = RuntimeConfig {
            resident_tensor_names: vec!["output.weight".into()],
            execution_contract: String::new(),
            activation_import_identities: vec!["activation-0".into()],
            ..RuntimeConfig::default()
        };

        assert!(source.has_stage_plan());
        assert!(source.is_source_stage());
        assert!(!source.is_terminal_stage());
        assert!(!terminal.is_source_stage());
        assert!(terminal.is_terminal_stage());
    }

    #[test]
    fn runtime_config_raw_inverts_repack_into_disable_repack() -> anyhow::Result<()> {
        let repack_enabled = RuntimeConfig {
            repack: true,
            ..RuntimeConfig::default()
        }
        .to_staged_open_config()?;
        let repack_disabled = RuntimeConfig {
            repack: false,
            ..RuntimeConfig::default()
        }
        .to_staged_open_config()?;

        assert!(!repack_enabled.disable_repack);
        assert!(repack_disabled.disable_repack);
        assert_ne!(
            repack_enabled.disable_repack,
            repack_disabled.disable_repack
        );

        Ok(())
    }

    #[test]
    fn runtime_config_raw_defaults_op_offload_to_auto() -> anyhow::Result<()> {
        let cfg = RuntimeConfig::default().to_staged_open_config()?;
        assert_eq!(cfg.op_offload, StagedTristateOverride::Auto);
        Ok(())
    }

    #[test]
    fn runtime_config_raw_forces_op_offload_when_configured() -> anyhow::Result<()> {
        let enabled = RuntimeConfig {
            op_offload: Some(true),
            ..RuntimeConfig::default()
        }
        .to_staged_open_config()?;
        let disabled = RuntimeConfig {
            op_offload: Some(false),
            ..RuntimeConfig::default()
        }
        .to_staged_open_config()?;

        assert_eq!(enabled.op_offload, StagedTristateOverride::ForceTrue);
        assert_eq!(disabled.op_offload, StagedTristateOverride::ForceFalse);
        assert_ne!(enabled.op_offload, disabled.op_offload);
        Ok(())
    }

    #[test]
    fn runtime_config_raw_no_host_buffer_true_and_false_are_distinct() -> anyhow::Result<()> {
        let enabled = RuntimeConfig {
            no_host_buffer: true,
            ..RuntimeConfig::default()
        }
        .to_staged_open_config()?;
        let disabled = RuntimeConfig {
            no_host_buffer: false,
            ..RuntimeConfig::default()
        }
        .to_staged_open_config()?;

        assert!(enabled.no_host_buffer);
        assert!(!disabled.no_host_buffer);
        assert_ne!(enabled.no_host_buffer, disabled.no_host_buffer);
        Ok(())
    }

    #[test]
    fn runtime_config_raw_check_tensors_true_and_false_are_distinct() -> anyhow::Result<()> {
        let enabled = RuntimeConfig {
            check_tensors: true,
            ..RuntimeConfig::default()
        }
        .to_staged_open_config()?;
        let disabled = RuntimeConfig {
            check_tensors: false,
            ..RuntimeConfig::default()
        }
        .to_staged_open_config()?;

        assert!(enabled.check_tensors);
        assert!(!disabled.check_tensors);
        assert_ne!(enabled.check_tensors, disabled.check_tensors);
        Ok(())
    }

    #[test]
    fn runtime_config_raw_direct_io_true_and_false_are_distinct() -> anyhow::Result<()> {
        let enabled = RuntimeConfig {
            direct_io: true,
            ..RuntimeConfig::default()
        }
        .to_staged_open_config()?;
        let disabled = RuntimeConfig {
            direct_io: false,
            ..RuntimeConfig::default()
        }
        .to_staged_open_config()?;

        assert!(enabled.direct_io);
        assert!(!disabled.direct_io);
        assert_ne!(enabled.direct_io, disabled.direct_io);
        Ok(())
    }

    #[test]
    fn runtime_config_raw_main_gpu_override_and_unset_are_distinct() -> anyhow::Result<()> {
        let forced = RuntimeConfig {
            main_gpu: Some(2),
            ..RuntimeConfig::default()
        }
        .to_staged_open_config()?;
        let unset = RuntimeConfig {
            main_gpu: None,
            ..RuntimeConfig::default()
        }
        .to_staged_open_config()?;

        assert_eq!(forced.main_gpu, Some(2));
        assert_eq!(unset.main_gpu, None);
        assert_ne!(forced.main_gpu, unset.main_gpu);
        Ok(())
    }

    #[test]
    fn runtime_config_raw_split_mode_variants_are_distinct() -> anyhow::Result<()> {
        let auto = RuntimeConfig {
            split_mode: SplitMode::Auto,
            ..RuntimeConfig::default()
        }
        .to_staged_open_config()?;
        let none = RuntimeConfig {
            split_mode: SplitMode::None,
            ..RuntimeConfig::default()
        }
        .to_staged_open_config()?;
        let layer = RuntimeConfig {
            split_mode: SplitMode::Layer,
            ..RuntimeConfig::default()
        }
        .to_staged_open_config()?;
        let row = RuntimeConfig {
            split_mode: SplitMode::Row,
            ..RuntimeConfig::default()
        }
        .to_staged_open_config()?;
        let tensor = RuntimeConfig {
            split_mode: SplitMode::Tensor,
            ..RuntimeConfig::default()
        }
        .to_staged_open_config()?;

        assert_eq!(auto.split_mode, StagedModelSplitMode::Auto);
        assert_eq!(none.split_mode, StagedModelSplitMode::None);
        assert_eq!(layer.split_mode, StagedModelSplitMode::Layer);
        assert_eq!(row.split_mode, StagedModelSplitMode::Row);
        assert_eq!(tensor.split_mode, StagedModelSplitMode::Tensor);
        Ok(())
    }

    #[test]
    fn parse_cache_type_accepts_legacy_mesh_kv_defaults() -> anyhow::Result<()> {
        assert_eq!(parse_cache_type("f16")?, GGML_TYPE_F16);
        assert_eq!(parse_cache_type("q8_0")?, GGML_TYPE_Q8_0);
        assert_eq!(parse_cache_type("q4_0")?, GGML_TYPE_Q4_0);
        Ok(())
    }

    #[test]
    fn runtime_config_raw_preserves_selected_backend_device() -> anyhow::Result<()> {
        let config = RuntimeConfig {
            selected_backend_device: Some("MTL0".to_string()),
            ..RuntimeConfig::default()
        };

        let cfg = config.to_staged_open_config()?;

        assert_eq!(cfg.selected_backend_device, "MTL0");
        Ok(())
    }

    #[test]
    fn runtime_config_raw_defaults_glm_dsa_controls_to_disabled() -> anyhow::Result<()> {
        let cfg = RuntimeConfig::default().to_staged_open_config()?;

        assert_eq!(cfg.glm_dsa_policy_profile, 0);
        assert_eq!(cfg.glm_dsa_policy_flags, 0);
        assert_eq!(cfg.glm_dsa_short_prefill_max_tokens, 0);
        assert_eq!(cfg.glm_dsa_direct_sparse_decode_max_top_k, 0);
        assert_eq!(cfg.glm_dsa_dense_sparse_mask_max_bytes, 0);
        assert_eq!(cfg.glm_dsa_compact_flash_min_kv, 0);
        assert_eq!(cfg.mtp_source, StagedMtpSourceMode::Disabled);
        assert!(cfg.selected_backend_device.is_empty());
        Ok(())
    }

    #[test]
    fn runtime_config_raw_maps_glm_dsa_v1_policy() -> anyhow::Result<()> {
        let config = RuntimeConfig {
            glm_dsa_policy: GlmDsaPolicy::V1,
            ..RuntimeConfig::default()
        };

        let cfg = config.to_staged_open_config()?;

        assert_eq!(cfg.glm_dsa_policy_profile, 1);
        assert_eq!(cfg.glm_dsa_policy_flags, 0);
        assert_eq!(cfg.glm_dsa_short_prefill_max_tokens, 2048);
        assert_eq!(cfg.glm_dsa_direct_sparse_decode_max_top_k, 0);
        assert_eq!(cfg.glm_dsa_dense_sparse_mask_max_bytes, 512 * 1024 * 1024);
        assert_eq!(cfg.glm_dsa_compact_flash_min_kv, 1);
        Ok(())
    }

    #[test]
    fn runtime_config_raw_preserves_explicit_mtp_source() -> anyhow::Result<()> {
        for (source, expected) in [
            (MtpSource::Disabled, StagedMtpSourceMode::Disabled),
            (MtpSource::Integrated, StagedMtpSourceMode::Integrated),
            (MtpSource::External, StagedMtpSourceMode::External),
        ] {
            let cfg = RuntimeConfig {
                mtp_source: source,
                ..RuntimeConfig::default()
            }
            .to_staged_open_config()?;

            assert_eq!(cfg.mtp_source, expected);
        }
        Ok(())
    }

    #[test]
    fn runtime_config_raw_uses_unified_kv_batch_default_for_all_lanes() -> anyhow::Result<()> {
        let config = RuntimeConfig {
            lane_count: 1,
            n_batch: None,
            n_ubatch: None,
            ..RuntimeConfig::default()
        };

        let cfg = config.to_staged_open_config()?;

        assert_eq!(cfg.n_batch, SKIPPY_UNIFIED_KV_DEFAULT_N_BATCH);
        assert_eq!(cfg.n_ubatch, LLAMA_SERVER_DEFAULT_N_UBATCH);
        Ok(())
    }

    #[test]
    fn runtime_config_raw_uses_unified_kv_batch_default_for_multi_lane() -> anyhow::Result<()> {
        let config = RuntimeConfig {
            lane_count: 4,
            n_batch: None,
            n_ubatch: None,
            ..RuntimeConfig::default()
        };

        let cfg = config.to_staged_open_config()?;

        assert_eq!(cfg.n_batch, SKIPPY_UNIFIED_KV_DEFAULT_N_BATCH);
        assert_eq!(cfg.n_ubatch, LLAMA_SERVER_DEFAULT_N_UBATCH);
        Ok(())
    }

    #[test]
    fn runtime_config_raw_preserves_explicit_unified_kv_batch() -> anyhow::Result<()> {
        let config = RuntimeConfig {
            lane_count: 4,
            n_batch: Some(2048),
            n_ubatch: Some(256),
            ..RuntimeConfig::default()
        };

        let cfg = config.to_staged_open_config()?;

        assert_eq!(cfg.n_batch, 2048);
        assert_eq!(cfg.n_ubatch, 256);
        Ok(())
    }

    #[test]
    fn runtime_config_raw_preserves_thread_counts_and_batch_defaults() -> anyhow::Result<()> {
        let config = RuntimeConfig {
            n_batch: None,
            n_ubatch: None,
            n_threads: Some(12),
            n_threads_batch: Some(6),
            ..RuntimeConfig::default()
        };

        let cfg = config.to_staged_open_config()?;

        assert_eq!(cfg.n_batch, SKIPPY_UNIFIED_KV_DEFAULT_N_BATCH);
        assert_eq!(cfg.n_ubatch, LLAMA_SERVER_DEFAULT_N_UBATCH);
        assert_eq!(cfg.n_threads, 12);
        assert_eq!(cfg.n_threads_batch, 6);
        Ok(())
    }

    #[test]
    fn runtime_config_raw_preserves_kv_auto_by_default() -> anyhow::Result<()> {
        let default_cfg = RuntimeConfig::default();
        assert_eq!(default_cfg.sample_threads, None);
        let cfg = default_cfg.to_staged_open_config()?;

        assert_eq!(cfg.kv_offload, StagedTristateOverride::Auto);
        assert_eq!(cfg.kv_unified, StagedTristateOverride::Auto);
        assert_eq!(cfg.swa_full, StagedTristateOverride::Auto);
        assert_eq!(cfg.kv_pool_tokens, 0);
        assert_eq!(cfg.kv_lazy_clear, StagedTristateOverride::Auto);
        assert_eq!(cfg.kv_release_pages, StagedTristateOverride::Auto);
        assert_eq!(cfg.kv_row_attention, StagedTristateOverride::Auto);
        Ok(())
    }

    /// The pool and what it does with unused memory reach native as
    /// configured: a shared pool by its cell count, each switch as a tristate.
    #[test]
    fn runtime_config_raw_carries_kv_memory_settings() -> anyhow::Result<()> {
        let runtime_cfg = RuntimeConfig {
            kv_pool_tokens: NonZeroU32::new(32_768),
            kv_lazy_clear: Some(false),
            kv_release_pages: Some(false),
            kv_row_attention: Some(true),
            sample_threads: NonZeroU32::new(6),
            ..RuntimeConfig::default()
        };
        assert_eq!(runtime_cfg.sample_threads, NonZeroU32::new(6));
        let cfg = runtime_cfg.to_staged_open_config()?;

        assert_eq!(cfg.kv_pool_tokens, 32_768);
        assert_eq!(cfg.kv_lazy_clear, StagedTristateOverride::ForceFalse);
        assert_eq!(cfg.kv_release_pages, StagedTristateOverride::ForceFalse);
        assert_eq!(cfg.kv_row_attention, StagedTristateOverride::ForceTrue);
        Ok(())
    }

    #[test]
    fn runtime_config_raw_forces_kv_offload_when_configured() -> anyhow::Result<()> {
        let enabled = RuntimeConfig {
            kv_offload: Some(true),
            ..RuntimeConfig::default()
        }
        .to_staged_open_config()?;
        let disabled = RuntimeConfig {
            kv_offload: Some(false),
            ..RuntimeConfig::default()
        }
        .to_staged_open_config()?;

        assert_eq!(enabled.kv_offload, StagedTristateOverride::ForceTrue);
        assert_eq!(disabled.kv_offload, StagedTristateOverride::ForceFalse);
        assert_ne!(enabled.kv_offload, disabled.kv_offload);
        Ok(())
    }

    #[test]
    fn runtime_config_raw_forces_kv_unified_when_configured() -> anyhow::Result<()> {
        let enabled = RuntimeConfig {
            kv_unified: Some(true),
            ..RuntimeConfig::default()
        }
        .to_staged_open_config()?;
        let disabled = RuntimeConfig {
            kv_unified: Some(false),
            ..RuntimeConfig::default()
        }
        .to_staged_open_config()?;

        assert_eq!(enabled.kv_unified, StagedTristateOverride::ForceTrue);
        assert_eq!(disabled.kv_unified, StagedTristateOverride::ForceFalse);
        Ok(())
    }

    #[test]
    fn runtime_config_raw_forces_swa_full_when_configured() -> anyhow::Result<()> {
        let enabled = RuntimeConfig {
            swa_full: Some(true),
            ..RuntimeConfig::default()
        }
        .to_staged_open_config()?;
        let disabled = RuntimeConfig {
            swa_full: Some(false),
            ..RuntimeConfig::default()
        }
        .to_staged_open_config()?;

        assert_eq!(enabled.swa_full, StagedTristateOverride::ForceTrue);
        assert_eq!(disabled.swa_full, StagedTristateOverride::ForceFalse);
        assert_ne!(enabled.swa_full, disabled.swa_full);
        Ok(())
    }
}
