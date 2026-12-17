//! Size a standalone model with the same pure planner used by Mesh.

use std::path::Path;

use anyhow::Result;
use skippy_api::serving::{check_decision_context_tokens, default_decision_context_tokens};
use skippy_coordinator::resource_planning::{
    RuntimeResourcePlan, RuntimeResourcePlanInput, RuntimeResourcePlanningProfile,
    plan_runtime_resources,
};
use skippy_model_artifact::gguf::{
    GgufKvCacheQuant, scan_gguf_compact_meta, scan_gguf_tied_output_embedding_bytes,
};
use skippy_runtime::{BackendDevice, BackendDeviceType, backend_devices};

pub(crate) struct LocalResourcePlanningInput<'a> {
    pub(crate) model_path: &'a Path,
    pub(crate) model_bytes: u64,
    pub(crate) projector_path: Option<&'a Path>,
    pub(crate) n_gpu_layers: i32,
    pub(crate) kv_offload: Option<bool>,
    pub(crate) selected_device: Option<&'a str>,
    pub(crate) ctx_size_override: Option<u32>,
    pub(crate) parallel_override: Option<usize>,
    pub(crate) cache_type_k: &'a str,
    pub(crate) cache_type_v: &'a str,
}

pub(crate) fn plan_local_resources(
    input: LocalResourcePlanningInput<'_>,
) -> Result<RuntimeResourcePlan> {
    let metadata = scan_gguf_compact_meta(input.model_path);
    let kv_cache_quant = GgufKvCacheQuant::from_llama_args(input.cache_type_k, input.cache_type_v)
        .unwrap_or(GgufKvCacheQuant::F16);
    let devices = if skippy_runtime::native_runtime_loaded() {
        backend_devices().unwrap_or_default()
    } else {
        Vec::new()
    };
    let vram_bytes = metadata
        .as_ref()
        .and_then(|meta| kv_cache_quant.kv_cache_bytes_per_token(meta))
        .map(|_| {
            available_memory_from_devices(
                &devices,
                input.n_gpu_layers,
                input.kv_offload,
                input.selected_device,
            )
        })
        .unwrap_or(0);
    // An integrated GPU's memory is the system RAM, where the host copy of
    // tied token embeddings comes on top of the weights. Metal maps that copy
    // from the file instead, so macOS is left as it was.
    let host_embedding_bytes = if !cfg!(target_os = "macos")
        && budget_is_integrated_gpu(
            &devices,
            input.n_gpu_layers,
            input.kv_offload,
            input.selected_device,
        ) {
        scan_gguf_tied_output_embedding_bytes(input.model_path).unwrap_or(0)
    } else {
        0
    };
    let projector_bytes = input
        .projector_path
        .and_then(|path| path.metadata().ok())
        .map(|metadata| metadata.len())
        .unwrap_or(0);
    let ctx_size_override = input
        .ctx_size_override
        .or_else(|| metadata.as_ref().and_then(default_decision_context_tokens));
    if let (Some(meta), Some(ctx_size)) = (metadata.as_ref(), ctx_size_override) {
        check_decision_context_tokens(meta, ctx_size)?;
    }

    Ok(plan_runtime_resources(RuntimeResourcePlanInput {
        ctx_size_override,
        parallel_override: input.parallel_override,
        model_bytes: input.model_bytes.saturating_add(host_embedding_bytes),
        projector_bytes,
        vram_bytes,
        metadata: metadata.as_ref(),
        kv_cache_quant,
        local_layer_fraction: None,
        planning_profile: RuntimeResourcePlanningProfile::DedicatedLocal,
        measured_buffers: None,
    }))
}

fn available_memory_from_devices(
    devices: &[BackendDevice],
    n_gpu_layers: i32,
    kv_offload: Option<bool>,
    selected_device: Option<&str>,
) -> u64 {
    let mut gpu_bytes = 0u64;
    let mut gpu_present = false;
    let mut cpu_bytes = 0u64;
    for device in devices {
        if device.device_type != BackendDeviceType::Cpu
            && selected_device.is_some_and(|name| name != device.name)
        {
            continue;
        }
        match device.device_type {
            BackendDeviceType::Gpu | BackendDeviceType::IntegratedGpu => {
                gpu_present = true;
                gpu_bytes = gpu_bytes.max(device.memory_free);
            }
            BackendDeviceType::Cpu => cpu_bytes = cpu_bytes.max(device.memory_free),
            BackendDeviceType::Accelerator | BackendDeviceType::Meta => {}
        }
    }
    if n_gpu_layers == 0 || kv_offload == Some(false) || !gpu_present {
        cpu_bytes
    } else {
        gpu_bytes
    }
}

/// Whether [`available_memory_from_devices`] budgets on an integrated GPU:
/// the GPU it picks, the one with the most free memory, is integrated.
fn budget_is_integrated_gpu(
    devices: &[BackendDevice],
    n_gpu_layers: i32,
    kv_offload: Option<bool>,
    selected_device: Option<&str>,
) -> bool {
    if n_gpu_layers == 0 || kv_offload == Some(false) {
        return false;
    }
    devices
        .iter()
        .filter(|device| {
            matches!(
                device.device_type,
                BackendDeviceType::Gpu | BackendDeviceType::IntegratedGpu
            ) && selected_device.is_none_or(|name| name == device.name)
        })
        .max_by_key(|device| device.memory_free)
        .is_some_and(|device| device.device_type == BackendDeviceType::IntegratedGpu)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn device(device_type: BackendDeviceType, memory_free: u64) -> BackendDevice {
        BackendDevice {
            name: "test".into(),
            description: None,
            device_id: None,
            memory_free,
            memory_total: memory_free,
            device_type,
            caps: 0,
        }
    }

    #[test]
    fn uses_one_gpu_budget_without_falling_back_to_cpu_when_gpu_is_exhausted() {
        let devices = [
            device(BackendDeviceType::Cpu, 64_000_000_000),
            device(BackendDeviceType::IntegratedGpu, 0),
            device(BackendDeviceType::Gpu, 12_000_000_000),
        ];
        assert_eq!(
            available_memory_from_devices(&devices, -1, None, None),
            12_000_000_000
        );
        assert_eq!(
            available_memory_from_devices(&devices[..2], -1, None, None),
            0
        );
        assert_eq!(
            available_memory_from_devices(&devices, 0, None, None),
            64_000_000_000
        );
    }

    #[test]
    fn an_integrated_gpu_budget_is_recognised_and_a_discrete_one_is_not() {
        let mut integrated = device(BackendDeviceType::IntegratedGpu, 7_000_000_000);
        integrated.name = "Vulkan0".into();
        let mut discrete = device(BackendDeviceType::Gpu, 12_000_000_000);
        discrete.name = "CUDA0".into();
        let cpu = device(BackendDeviceType::Cpu, 64_000_000_000);
        // A laptop with only its integrated GPU.
        let laptop = [cpu.clone(), integrated.clone()];
        assert!(budget_is_integrated_gpu(&laptop, -1, None, None));
        // The CPU path and host KV don't use the GPU's budget.
        assert!(!budget_is_integrated_gpu(&laptop, 0, None, None));
        assert!(!budget_is_integrated_gpu(&laptop, -1, Some(false), None));
        // Beside a discrete GPU the larger one is budgeted, unless selected.
        let desktop = [cpu, integrated, discrete];
        assert!(!budget_is_integrated_gpu(&desktop, -1, None, None));
        assert!(budget_is_integrated_gpu(
            &desktop,
            -1,
            None,
            Some("Vulkan0")
        ));
    }

    #[test]
    fn selected_device_and_host_kv_controls_choose_the_correct_memory_budget() {
        let mut selected = device(BackendDeviceType::Gpu, 4_000_000_000);
        selected.name = "GPU0".into();
        let mut other = device(BackendDeviceType::Gpu, 16_000_000_000);
        other.name = "GPU1".into();
        let devices = [
            device(BackendDeviceType::Cpu, 64_000_000_000),
            selected,
            other,
        ];
        assert_eq!(
            available_memory_from_devices(&devices, -1, Some(true), Some("GPU0")),
            4_000_000_000
        );
        assert_eq!(
            available_memory_from_devices(&devices, -1, Some(false), Some("GPU0")),
            64_000_000_000
        );
    }

    /// Plans a header-only GGUF that declares `architecture` and nothing else.
    fn plan(architecture: &str, ctx_size_override: Option<u32>) -> Result<RuntimeResourcePlan> {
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
        let directory = tempfile::tempdir().unwrap();
        let model = directory.path().join("model.gguf");
        std::fs::write(&model, bytes).unwrap();
        plan_local_resources(LocalResourcePlanningInput {
            model_path: &model,
            model_bytes: 0,
            projector_path: None,
            n_gpu_layers: 0,
            kv_offload: None,
            selected_device: None,
            ctx_size_override,
            parallel_override: None,
            cache_type_k: "f16",
            cache_type_v: "f16",
        })
    }

    #[test]
    fn a_decision_model_plans_its_default_context_and_refuses_an_oversized_one() {
        assert_eq!(plan("clef", None).unwrap().context_length, 2048);
        assert_eq!(plan("clef", Some(8192)).unwrap().context_length, 8192);
        let error = plan("clef", Some(32_768)).unwrap_err();
        assert!(error.to_string().contains("ctx_size 32768"), "{error}");
        assert_eq!(plan("llama", Some(32_768)).unwrap().context_length, 32_768);
    }
}
