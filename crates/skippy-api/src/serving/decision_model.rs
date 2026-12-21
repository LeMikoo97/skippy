//! Open native decision models identified by their GGUF metadata.

use std::{path::Path, sync::Arc};

use anyhow::{Context, Result, ensure};
use skippy_inference_api::InferenceBackend;
use skippy_model_artifact::gguf::{GgufCompactMeta, scan_gguf_compact_meta};
use skippy_runtime::ClefModel;
use skippy_serving::DecisionModelBackend;

use super::ModelLoadRequest;

const CLEF_DEFAULT_CONTEXT_TOKENS: u32 = 2048;

/// Largest context a Clef model opens with. Its joint read reserves compute
/// for the full context when the model opens, that compute scales
/// quadratically with the context, and the ordinary KV-cache budget does not
/// account for it. 8192 is the largest read this repository runs against a
/// real Clef GGUF.
const CLEF_MAX_CONTEXT_TOKENS: u32 = 8192;

/// Default for a model whose decision graph reserves one batch for the entire input.
/// An explicit context size takes precedence over this default.
pub fn default_decision_context_tokens(meta: &GgufCompactMeta) -> Option<u32> {
    is_clef(meta).then_some(CLEF_DEFAULT_CONTEXT_TOKENS)
}

/// Refuse a context size a decision model cannot open with, before any weights
/// load. An explicit size counts however it was set, including one shared with
/// the language models beside it. Other models pass at every size.
pub fn check_decision_context_tokens(meta: &GgufCompactMeta, ctx_size: u32) -> Result<()> {
    ensure!(
        !is_clef(meta) || ctx_size <= CLEF_MAX_CONTEXT_TOKENS,
        "Clef reads its whole context in one batch, so ctx_size {ctx_size} is over its \
         {CLEF_MAX_CONTEXT_TOKENS}-token limit; set ctx_size for this model \
         (default {CLEF_DEFAULT_CONTEXT_TOKENS})"
    );
    Ok(())
}

fn is_clef(meta: &GgufCompactMeta) -> bool {
    meta.architecture == "clef"
}

pub(super) fn open(
    request: &ModelLoadRequest,
    stage_required: bool,
) -> Result<Option<Arc<dyn InferenceBackend>>> {
    let config = &request.runtime.config;
    let Some(path) = config.model_path.as_deref().map(Path::new) else {
        return Ok(None);
    };
    let Some(meta) = scan_gguf_compact_meta(path).filter(is_clef) else {
        return Ok(None);
    };
    ensure!(
        !stage_required,
        "Clef decision models have no stage runtime to observe"
    );
    ensure!(
        config.stage_index == 0
            && config.layer_start == 0
            && config.upstream.is_none()
            && config.downstream.is_none()
            && config.resident_tensor_names.is_empty(),
        "Clef requires the complete model on a single worker"
    );
    ensure!(
        config.selected_device.is_none(),
        "Clef uses the runtime's default GPU placement; explicit device selection is unsupported"
    );
    check_decision_context_tokens(&meta, config.ctx_size)?;
    let model_id = request
        .openai
        .model_id
        .as_deref()
        .unwrap_or(&config.model_id);
    let context = usize::try_from(config.ctx_size).context("convert the Clef context size")?;
    let threads = request
        .runtime
        .n_threads
        .unwrap_or_else(|| std::thread::available_parallelism().map_or(1, usize::from));
    let gpu_layers = usize::try_from(config.n_gpu_layers).ok();
    let model = Arc::new(ClefModel::open(path, context, threads, gpu_layers)?);
    let backend: Arc<dyn InferenceBackend> = Arc::new(DecisionModelBackend::new(model_id, model));
    let backend = match &request.guardrails {
        Some(guardrails) => guardrails.wrap_backend_with_telemetry(
            backend,
            Some(context),
            request.guardrail_telemetry.clone(),
        ),
        None => backend,
    };
    Ok(Some(backend))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn clef_defaults_to_a_bounded_joint_batch() {
        let mut meta = GgufCompactMeta {
            architecture: "clef".into(),
            context_length: 131_072,
            ..Default::default()
        };
        assert_eq!(default_decision_context_tokens(&meta), Some(2048));
        meta.architecture = "qwen3".into();
        assert_eq!(default_decision_context_tokens(&meta), None);
    }

    #[test]
    fn clef_refuses_a_context_over_its_read_limit() {
        let mut meta = GgufCompactMeta {
            architecture: "clef".into(),
            ..Default::default()
        };
        assert!(check_decision_context_tokens(&meta, 2048).is_ok());
        assert!(check_decision_context_tokens(&meta, 8192).is_ok());
        let error = check_decision_context_tokens(&meta, 8193).unwrap_err();
        assert!(error.to_string().contains("ctx_size 8193"), "{error}");
        meta.architecture = "qwen3".into();
        assert!(check_decision_context_tokens(&meta, 131_072).is_ok());
    }
}
