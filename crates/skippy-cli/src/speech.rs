//! Serve a Whisper speech-recognition model from `skippy serve`.
//!
//! Speech recognition does not load through the generation pipeline: a
//! whisper.cpp model file is detected by its header, opened on its own native
//! path, and served as `/v1/audio/transcriptions` and
//! `/v1/audio/translations` only.

use std::{path::PathBuf, sync::Arc, time::Duration};

use anyhow::{Context, Result, bail};
use skippy_commands::console;
use tokio::sync::oneshot;

use crate::cli::ServeCommandArgs;

/// Concurrent transcriptions when the operator sets no bound. Each holds its
/// own decoder state.
pub const DEFAULT_SPEECH_LANES: usize = 2;

/// The Whisper model a `skippy serve` invocation resolved to.
#[derive(Debug)]
pub struct SpeechModel {
    pub path: PathBuf,
    pub device: Option<String>,
    pub lanes: usize,
    pub model_id: String,
}

/// Detect a Whisper model among the resolved serving targets.
///
/// Returns `None` when the model is not a whisper.cpp file. Speech settings
/// that name a non-Whisper model, and controls a speech model cannot honor,
/// are errors rather than ignored inputs.
pub fn detect(args: &ServeCommandArgs) -> Result<Option<SpeechModel>> {
    let speech_settings = args.public.speech_device.is_some() || args.public.speech_lanes.is_some();
    let whisper = args
        .public
        .model_path
        .as_deref()
        .is_some_and(skippy_runtime::is_speech_recognition_model_file);
    if !whisper {
        if speech_settings {
            bail!(
                "--speech-device and --speech-lanes apply only to Whisper speech-recognition \
                 models (whisper.cpp ggml files); the selected model serves no speech recognition"
            );
        }
        return Ok(None);
    }
    if args.stage_transport.is_some() {
        bail!(
            "a Whisper speech model serves the public API directly; --stage-transport does not apply to it"
        );
    }
    if args.prompt {
        bail!(
            "--prompt is a chat surface; a Whisper speech model serves /v1/audio/transcriptions and /v1/audio/translations"
        );
    }
    if let Some(projector) = args.public.mmproj.as_ref() {
        bail!(
            "--mmproj does not apply to a Whisper speech model: {}",
            projector.display()
        );
    }
    if args.public.gpu_id.is_some() {
        bail!(
            "--gpu-id does not apply to a Whisper speech model; select its device with --speech-device"
        );
    }
    let path = args
        .public
        .model_path
        .clone()
        .context("Whisper model path")?;
    if let Some(device) = args.public.speech_device.as_deref() {
        anyhow::ensure!(
            !device.trim().is_empty(),
            "--speech-device must not be empty"
        );
    }
    if args.public.speech_lanes == Some(0) {
        bail!("--speech-lanes must be greater than zero");
    }
    let model_id = args.public.model_id.clone().unwrap_or_else(|| {
        // The whole file name, as mesh advertises it, e.g.
        // `ggml-large-v3-turbo-q5_0.bin`.
        path.file_name()
            .and_then(|name| name.to_str())
            .unwrap_or("whisper")
            .to_string()
    });
    Ok(Some(SpeechModel {
        path,
        device: args.public.speech_device.clone(),
        lanes: args.public.speech_lanes.unwrap_or(DEFAULT_SPEECH_LANES),
        model_id,
    }))
}

/// Serve a detected Whisper model on the public API address.
pub async fn serve(args: ServeCommandArgs, speech: SpeechModel) -> Result<()> {
    let bind_addr = args
        .public
        .bind_addr
        .unwrap_or_else(crate::serve::default_public_bind_addr);
    if args.print_effective_config {
        return console::write_json(&args.public.settings.speech_report(&speech, bind_addr));
    }
    if !skippy_runtime::speech_recognition_supported() {
        bail!(
            "the selected native runtime was built without speech recognition; \
             select a runtime that includes it with --runtime-selection"
        );
    }
    console::status(&format!("🧠 Preparing {}", speech.model_id))?;
    let model = {
        let path = speech.path.clone();
        // The native open takes no device for the CPU backend; "cpu" is a
        // readable spelling of it.
        let device = speech
            .device
            .as_deref()
            .filter(|device| !device.eq_ignore_ascii_case("cpu"))
            .map(str::to_owned);
        tokio::task::spawn_blocking(move || {
            skippy_runtime::SpeechRecognitionModel::open(path, device.as_deref())
        })
        .await
        .context("join speech model load")??
    };
    let info = model.info();
    console::event(
        "speech_model",
        &serde_json::json!({
            "model_id": speech.model_id,
            "multilingual": info.multilingual,
            "on_accelerator": info.on_accelerator,
            "weights_bytes": info.weights_bytes,
            "lanes": speech.lanes,
        }),
    )?;
    let backend = Arc::new(skippy_serving::SpeechRecognitionBackend::new(
        speech.model_id.clone(),
        Arc::new(model),
        speech.lanes,
    ));
    let (stop, stopped) = oneshot::channel();
    let shutdown = crate::shutdown_signal()?;
    let (shutdown, shutdown_requested) = crate::serve::track_shutdown_request(async move {
        tokio::select! { _ = shutdown => {}, _ = stopped => {} }
    });
    let startup_timeout = Duration::from_secs(args.public.startup_timeout_secs.max(1));
    let server = async move {
        let handle = skippy_serving::start_openai_backend(bind_addr, backend);
        // The backend binds its listener on a spawned task; watch its status
        // so a failed bind surfaces instead of stalling until readiness times
        // out.
        let mut shutdown = Box::pin(shutdown);
        loop {
            tokio::select! {
                _ = &mut shutdown => return handle.shutdown().await,
                _ = tokio::time::sleep(Duration::from_millis(250)) => {
                    let status = handle.status();
                    if matches!(status.state, skippy_serving::EmbeddedState::Failed) {
                        bail!(
                            "speech server failed to start: {}",
                            status
                                .last_error
                                .unwrap_or_else(|| "unknown error".to_owned())
                        );
                    }
                    if matches!(status.state, skippy_serving::EmbeddedState::Stopped) {
                        bail!("speech server exited before shutdown was requested");
                    }
                }
            }
        }
    };
    crate::serve::serve_with_readiness(
        crate::serve::ReadinessServer {
            future: server,
            shutdown_requested,
            startup_receipt: None,
        },
        bind_addr,
        speech.model_id,
        false,
        stop,
        startup_timeout,
    )
    .await
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cli::{Cli, Command};
    use clap::FromArgMatches;
    use std::ffi::OsString;

    /// A whisper.cpp header: the `ggml` magic, a shipped vocabulary size, the
    /// 1500-position audio context, and 80 mel bins.
    fn write_whisper_file(path: &std::path::Path) {
        let words: [i32; 11] = [0x6767_6d6c, 51_864, 1500, 512, 8, 6, 448, 512, 8, 6, 80];
        let bytes = words
            .iter()
            .flat_map(|word| word.to_le_bytes())
            .collect::<Vec<_>>();
        std::fs::write(path, bytes).unwrap();
    }

    fn detect_for(argv: &[&str], model: &std::path::Path) -> Result<Option<SpeechModel>> {
        let command = crate::serve_settings::command();
        let mut args = vec![OsString::from("skippy"), OsString::from("serve")];
        args.extend(argv.iter().map(OsString::from));
        args.push(OsString::from("--model-path"));
        args.push(model.as_os_str().to_os_string());
        let matches = command.try_get_matches_from(args)?;
        let Cli {
            command: Command::Serve(args),
            ..
        } = Cli::from_arg_matches(&matches).unwrap()
        else {
            panic!("expected serve")
        };
        detect(&args)
    }

    #[test]
    fn whisper_files_are_detected_with_default_settings() {
        let temp = tempfile::tempdir().unwrap();
        let model = temp.path().join("ggml-base.en.bin");
        write_whisper_file(&model);
        let speech = detect_for(&[], &model).unwrap().unwrap();
        assert_eq!(speech.path, model);
        assert_eq!(speech.model_id, "ggml-base.en.bin");
        assert_eq!(speech.device, None);
        assert_eq!(speech.lanes, DEFAULT_SPEECH_LANES);
    }

    #[test]
    fn speech_settings_reach_the_detected_model() {
        let temp = tempfile::tempdir().unwrap();
        let model = temp.path().join("whisper.bin");
        write_whisper_file(&model);
        let speech = detect_for(
            &[
                "--speech-device",
                "MTL0",
                "--speech-lanes",
                "3",
                "--model-id",
                "whisper",
            ],
            &model,
        )
        .unwrap()
        .unwrap();
        assert_eq!(speech.device.as_deref(), Some("MTL0"));
        assert_eq!(speech.lanes, 3);
        assert_eq!(speech.model_id, "whisper");
    }

    #[test]
    fn non_whisper_models_are_not_speech_models() {
        let temp = tempfile::tempdir().unwrap();
        let model = temp.path().join("model.gguf");
        std::fs::write(&model, b"GGUF").unwrap();
        assert!(detect_for(&[], &model).unwrap().is_none());
        let error = detect_for(&["--speech-lanes", "2"], &model).unwrap_err();
        assert!(error.to_string().contains("Whisper"));
    }

    #[test]
    fn generation_controls_that_a_speech_model_cannot_honor_are_rejected() {
        let temp = tempfile::tempdir().unwrap();
        let model = temp.path().join("whisper.bin");
        write_whisper_file(&model);
        let cases: [&[&str]; 5] = [
            &["--prompt"],
            &["--mmproj", "/tmp/mmproj.gguf"],
            &["--gpu-id", "0"],
            &["--speech-lanes", "0"],
            &["--speech-device", " "],
        ];
        for argv in cases {
            let error = detect_for(argv, &model).unwrap_err().to_string();
            assert!(error.contains(argv[0]), "{argv:?}: {error}");
        }
    }
}
