//! Serve ONNX and native models through the same Skippy listener.

use std::{collections::BTreeSet, path::PathBuf, sync::Arc, time::Duration};

use anyhow::{Context, Result, ensure};
use serde_json::json;
use skippy_api::serving::multi_model::{LocalModelDefinition, MultiModelServer};
use skippy_commands::console;
use skippy_onnx::{
    backend::Backend,
    execution::SessionOptions,
    model::ModelBundle,
    registry::{ModelConfig, Registry},
    server::{DEFAULT_MAX_BYTES, ServerState, task_router},
};
use tokio::sync::oneshot;

use crate::{
    cli::{ServeCommandArgs, ServeOpenAiArgs},
    conversion::local_openai_options,
    serve::{default_public_bind_addr, readiness_addr, run_prompt},
};

pub(crate) fn bundle(args: &ServeOpenAiArgs) -> Result<Option<ModelBundle>> {
    let bundle = args.model_path.as_deref().and_then(ModelBundle::from_path);
    if bundle.is_none() {
        if let Some(path) = args.model_path.as_deref() {
            ensure!(
                path.extension().is_none_or(|ext| ext != "onnx"),
                "incomplete or unsupported ONNX model bundle at {}",
                path.display()
            );
        }
        ensure!(
            args.onnx_device.is_none()
                && !args.onnx_math
                && args.onnx_request_defaults.is_none()
                && args.onnx_pdfium_library.is_none(),
            "ONNX execution and media options require an ONNX model bundle"
        );
    }
    Ok(bundle)
}

pub(crate) async fn serve(args: ServeCommandArgs) -> Result<()> {
    ensure!(
        args.stage_transport.is_none(),
        "serve ONNX models on an unsplit local listener"
    );
    let bind = args
        .public
        .bind_addr
        .unwrap_or_else(default_public_bind_addr);
    let print_effective_config = args.print_effective_config;
    let models = if args.local_models.is_empty() {
        vec![args.public]
    } else {
        args.local_models
    };
    let mut configs = Vec::new();
    let mut startup = Vec::new();
    let mut native = Vec::new();
    let mut ids = BTreeSet::new();
    let mut report = Vec::new();
    let mut pdfium = None;
    for args in models {
        if let Some(bundle) = bundle(&args)? {
            let config = model_config(&args, bundle)?;
            let id = config.model.clone();
            ensure!(ids.insert(id.clone()), "duplicate served model ID {id:?}");
            if let Some(path) = args.onnx_pdfium_library {
                ensure!(
                    pdfium.as_ref().is_none_or(|current| current == &path),
                    "ONNX models on one listener require a shared Pdfium library"
                );
                pdfium = Some(path);
            }
            if !args.on_demand {
                startup.push((
                    id.clone(),
                    Duration::from_secs(args.startup_timeout_secs.max(1)),
                ));
            }
            if print_effective_config {
                report.push(json!({
                    "id":id, "config":{
                        "format":"onnx", "task":config.bundle.task(), "variant":config.bundle.variant(),
                        "model_path":config.bundle.primary_file(), "device":config.options.device,
                        "requested_device":args.onnx_device.unwrap_or_default(),
                        "cpu_threads":config.options.cpu_threads, "math":config.math,
                        "on_demand":args.on_demand, "idle_evict_secs":args.idle_evict_secs,
                        "request_defaults":config.request_defaults,
                    },
                }));
            }
            configs.push(config);
        } else {
            let settings = args.settings.clone();
            let options = local_openai_options(args)?;
            let id = options
                .model_id
                .as_ref()
                .unwrap_or(&options.config.model_id)
                .clone();
            ensure!(ids.insert(id.clone()), "duplicate served model ID {id:?}");
            if print_effective_config {
                let frontend = options.resolved_openai_options()?;
                report.push(json!({
                    "id":id, "config":settings.report(&options.config, Some(&frontend), &options.tuning),
                }));
            } else {
                let (_, request) = options.into_request()?;
                native.push(LocalModelDefinition { id, request });
            }
        }
    }
    if print_effective_config {
        return console::write_json(&json!({
            "schema_version":1, "resolution_phase":"before-model-load", "bind_addr":bind,
            "models":report,
        }));
    }
    let prompt_model = native.first().map(|model| model.id.clone());
    ensure!(
        !args.prompt || prompt_model.is_some(),
        "interactive prompting requires a chat-capable model"
    );
    let entries = configs
        .iter()
        .map(|config| config.model.clone())
        .collect::<Vec<_>>();
    let registry = Arc::new(Registry::new(configs)?);
    for (id, timeout) in startup {
        let model = registry
            .get(&id)
            .context("registered ONNX model disappeared")?;
        tokio::time::timeout(timeout, model.load())
            .await
            .with_context(|| format!("startup timed out for model {id:?}"))?
            .with_context(|| format!("load ONNX model {id:?}"))?;
    }
    let entries = entries
        .iter()
        .map(|id| {
            registry
                .get(id)
                .map(Backend::entry)
                .context("registered ONNX model disappeared")
        })
        .collect::<Result<Vec<_>>>()?;
    let models = tokio::task::spawn_blocking(move || {
        MultiModelServer::load_with_backends(native, entries, None)
    })
    .await??;
    let listener = tokio::net::TcpListener::bind(bind).await?;
    let bound = listener.local_addr()?;
    let (pdfium, max_bytes) = task_options(pdfium)?;
    registry.start_idle_reaper();
    let router = skippy_inference_api::router_for(models.backend())
        .merge(task_router(ServerState::new(registry, pdfium, max_bytes)));
    console::status(&format!("Serving local models at {bound}"))?;
    let shutdown = crate::shutdown_signal()?;
    if !args.prompt {
        axum::serve(listener, router)
            .with_graceful_shutdown(shutdown)
            .await?;
        return Ok(());
    }
    let (stop, stopped) = oneshot::channel();
    let server = tokio::spawn(async move {
        axum::serve(listener, router)
            .with_graceful_shutdown(async move {
                tokio::select! { _ = shutdown => {}, _ = stopped => {} }
            })
            .await?;
        Ok(())
    });
    let api_base = format!("http://{}/v1", readiness_addr(bound));
    run_prompt(
        &api_base,
        &prompt_model.context("no chat model selected")?,
        server,
        stop,
    )
    .await
}

pub(crate) fn task_options(pdfium: Option<PathBuf>) -> Result<(Option<PathBuf>, usize)> {
    let max_bytes = std::env::var("ONNX_MAX_BYTES")
        .ok()
        .map(|value| value.parse())
        .transpose()?
        .unwrap_or(DEFAULT_MAX_BYTES);
    ensure!(max_bytes > 0, "ONNX_MAX_BYTES must be positive");
    let pdfium = pdfium.or_else(|| std::env::var_os("ONNX_PDFIUM_LIBRARY").map(PathBuf::from));
    Ok((pdfium, max_bytes))
}

pub(crate) fn model_config(args: &ServeOpenAiArgs, bundle: ModelBundle) -> Result<ModelConfig> {
    ensure!(
        args.config.is_none()
            && args.ctx_size.is_none()
            && args.n_gpu_layers.is_none()
            && args.gpu_id.is_none()
            && args.mmproj.is_none()
            && args.topology.is_none()
            && args.speculative_config.is_none(),
        "ONNX models use local execution and task options rather than GGUF placement and generation settings"
    );
    if let Some(budget) = args.residency_budget_bytes {
        let bytes = bundle.asset_bytes()?;
        ensure!(
            bytes <= budget,
            "ONNX model requires {bytes} bytes of bundle capacity, above the configured {budget} bytes"
        );
    }
    let model = args
        .model_id
        .clone()
        .or_else(|| {
            args.model
                .clone()
                .filter(|value| !std::path::Path::new(value).exists())
        })
        .unwrap_or_else(|| {
            let primary = bundle.primary_file();
            bundle
                .directory()
                .file_name()
                .or_else(|| primary.file_stem())
                .unwrap_or_default()
                .to_string_lossy()
                .into_owned()
        });
    let device = args.onnx_device.unwrap_or_default().resolve()?;
    let options = SessionOptions {
        cpu_threads: args.settings.number("threads")?.unwrap_or(4),
        device,
        diagnostics: None,
    };
    let request_defaults = args
        .onnx_request_defaults
        .as_deref()
        .map(serde_json::from_str)
        .transpose()
        .context("parse ONNX request defaults")?
        .unwrap_or_default();
    let config = ModelConfig {
        model,
        bundle,
        options,
        math: args.onnx_math,
        request_defaults,
        idle_timeout: args.idle_evict_secs.map(Duration::from_secs),
    };
    config.validate()?;
    Ok(config)
}
