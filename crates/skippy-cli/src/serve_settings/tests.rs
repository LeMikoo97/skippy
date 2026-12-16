use super::*;

#[test]
fn cache_representation_is_not_an_operator_setting() {
    let args = ["skippy", "serve", "--model-path", "model.gguf"];
    let mut retired = args.to_vec();
    retired.extend(["--prefix-cache-payload", "resident-kv"]);
    assert!(parse_with_environment(retired.into_iter().map(Into::into), |_| None).is_err());
    for retired in [
        "SKIPPY_SERVE_PREFIX_CACHE_PAYLOAD",
        "SKIPPY_KV_CACHE_PAYLOAD",
    ] {
        let error = parse_with_environment(args.into_iter().map(Into::into), |name| {
            (name == retired).then(|| "resident-kv".into())
        })
        .err()
        .expect("retired environment override must fail");
        assert!(error.to_string().contains("was removed"));
    }
}
use crate::cli::Command;
use skippy_protocol::{StageConfig, StageKvTurnPersistence};
use std::num::NonZeroU64;

fn parse_test(args: &[&str]) -> Result<Cli> {
    parse_with_environment(args.iter().map(OsString::from), |_| None)
}

#[test]
fn complete_help_groups_every_catalog_option() {
    let mut command = command();
    let help = command
        .find_subcommand_mut("serve")
        .unwrap()
        .render_long_help()
        .to_string();
    for spec in OPTIONS {
        assert!(help.contains(&format!("--{}", spec.name)), "{}", spec.name);
    }
    for section in [
        "Model loading:",
        "Devices and execution:",
        "Sampling defaults:",
        "Chat and reasoning:",
        "Speculative decoding:",
        "Multimodal:",
        "Prompt caching:",
        "Distributed stages:",
    ] {
        assert!(help.contains(section), "{section}");
    }
    assert!(!help.contains("Binary stage tuning:"));
    let sections = [
        "Settings:",
        "Model loading:",
        "Devices and execution:",
        "Context and KV memory:",
        "Prompt caching:",
        "Scheduling and prefill:",
        "Sampling defaults:",
        "Chat and reasoning:",
        "Speculative decoding:",
        "Multimodal:",
        "API and compatibility:",
        "Distributed stages:",
        "Native runtime:",
        "Diagnostics:",
        "Network simulation (testing):",
    ];
    for pair in sections.windows(2) {
        assert!(help.find(pair[0]).unwrap() < help.find(pair[1]).unwrap());
    }
}

#[test]
fn cli_and_environment_override_file_including_false() {
    let dir = tempfile::tempdir().unwrap();
    let settings = dir.path().join("serve.toml");
    std::fs::write(&settings, "version = 1\n[model]\nmodel_path = 'tiny.gguf'\nmlock = true\n[sampling]\ntemperature = 0.2\n[execution]\nthreads = 2\n").unwrap();
    let cli = parse_with_environment(
        [
            "skippy",
            "serve",
            "--settings",
            settings.to_str().unwrap(),
            "--mlock=false",
            "--temperature",
            "0.7",
        ]
        .into_iter()
        .map(OsString::from),
        |name| (name == "SKIPPY_SERVE_THREADS").then(|| "5".into()),
    )
    .unwrap();
    let Command::Serve(args) = cli.command else {
        panic!()
    };
    assert_eq!(args.public.model_path, Some(dir.path().join("tiny.gguf")));
    assert_eq!(args.public.settings.values["mlock"], false);
    let tuning = args
        .public
        .settings
        .tuning(args.public.openai_guardrails)
        .unwrap();
    assert_eq!(tuning.n_threads, Some(5));
    assert_eq!(tuning.request_defaults.temperature, Some(0.7));
    assert_eq!(args.public.settings.sources["temperature"], "cli");
    assert_eq!(
        args.public.settings.sources["threads"],
        "environment:SKIPPY_SERVE_THREADS"
    );
}

#[test]
fn explicit_worker_false_does_not_require_a_stage_configuration() {
    let Command::Serve(args) = parse_test(&[
        "skippy",
        "serve",
        "--model",
        "missing.gguf",
        "--worker-only=false",
    ])
    .unwrap()
    .command
    else {
        panic!()
    };
    assert!(!args.worker_only);
    args.public.settings.validate_mode(&args).unwrap();
}

#[test]
fn structured_values_and_text_files_are_relative_to_settings_file() {
    let dir = tempfile::tempdir().unwrap();
    std::fs::write(dir.path().join("prompt.txt"), "You are concise.").unwrap();
    std::fs::write(dir.path().join("schema.json"), r#"{"type":"object"}"#).unwrap();
    let path = dir.path().join("serve.toml");
    std::fs::write(&path, "[model]\nmodel = 'some/repo'\n[chat]\nsystem_prompt = '@prompt.txt'\njson_schema = '@schema.json'\n[sampling]\nstop = ['END']\ndry_multiplier = 0.4\n").unwrap();
    let cli = parse_test(&["skippy", "serve", "--settings", path.to_str().unwrap()]).unwrap();
    let Command::Serve(args) = cli.command else {
        panic!()
    };
    let tuning = args
        .public
        .settings
        .tuning(args.public.openai_guardrails)
        .unwrap();
    assert_eq!(
        tuning.request_defaults.system_prompt.as_deref(),
        Some("You are concise.")
    );
    assert_eq!(
        tuning.request_defaults.json_schema.unwrap()["type"],
        "object"
    );
    assert_eq!(tuning.request_defaults.stop, Some(vec!["END".into()]));
    let dry = tuning.request_defaults.dry.unwrap();
    assert_eq!(dry.multiplier, 0.4);
    assert_eq!(dry.base, skippy_runtime::SamplingConfig::default().dry.base);
}

#[test]
fn file_rejects_unknown_keys_and_wrong_sections() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("bad.toml");
    for (content, message) in [
        ("[sampling]\ntemperatur = 0.5", "unknown serving setting"),
        ("[model]\ntemperature = 0.5", "belongs in [sampling]"),
    ] {
        std::fs::write(&path, content).unwrap();
        let error = parse_test(&["skippy", "serve", "--settings", path.to_str().unwrap()])
            .err()
            .unwrap();
        assert!(error.to_string().contains(message), "{error}");
    }
}

fn stage_file(dir: &Path) -> std::path::PathBuf {
    let path = dir.join("stage.json");
    std::fs::write(&path, skippy_config::example_config().to_string()).unwrap();
    path
}

#[test]
fn local_and_binary_settings_reach_runtime_consumers() {
    let dir = tempfile::tempdir().unwrap();
    let path = stage_file(dir.path());
    let cli = parse_test(&[
        "skippy",
        "serve",
        "--config",
        path.to_str().unwrap(),
        "--threads",
        "3",
        "--batch-size",
        "256",
        "--mmap=false",
        "--projector-gpu=false",
        "--temperature",
        "0.4",
        "--continuous-batching=false",
        "--compact=false",
        "--guardrails",
        "enforce",
        "--prefix-cache",
        "on",
        "--prefix-cache-max-entries",
        "5",
    ])
    .unwrap();
    let Command::Serve(mut args) = cli.command else {
        panic!()
    };
    let binary_settings = args.public.settings.clone();
    let local = crate::conversion::local_openai_options(args.public).unwrap();
    assert_eq!(local.config.n_batch, Some(256));
    assert_eq!(local.config.mmap, Some(false));
    assert_eq!(local.config.projector_use_gpu, Some(false));
    assert_eq!(local.config.kv_cache.as_ref().unwrap().max_entries, 5);
    assert_eq!(local.tuning.n_threads, Some(3));
    let frontend = local.resolved_openai_options().unwrap();
    assert_eq!(frontend.request_defaults.temperature, Some(0.4));
    assert!(!frontend.continuous_batching);
    assert!(
        !local
            .tuning
            .guardrails
            .as_ref()
            .unwrap()
            .compaction
            .unwrap()
            .enabled
    );
    args.stage.config = path;
    args.stage.api_bind_addr = Some("127.0.0.1:9337".parse().unwrap());
    args.stage.settings = binary_settings;
    let binary = crate::conversion::binary_stage_options(args.stage).unwrap();
    assert_eq!(binary.config.n_batch, local.config.n_batch);
    assert_eq!(
        binary.tuning.request_defaults,
        local.tuning.request_defaults
    );
    assert_eq!(binary.tuning.n_threads, Some(3));
    assert!(!binary.continuous_batching);
    assert_eq!(
        binary.tuning.guardrails.unwrap().policy.snapshot().mode,
        skippy_inference_api::GuardrailMode::Enforce
    );
}

#[test]
fn local_explicit_draft_controls_and_speculative_plan_are_consumed() {
    let dir = tempfile::tempdir().unwrap();
    let path = stage_file(dir.path());
    let cli = parse_test(&[
        "skippy",
        "serve",
        "--config",
        path.to_str().unwrap(),
        "--draft-model-path",
        "draft.gguf",
        "--speculative-window",
        "7",
        "--draft-n-gpu-layers",
        "-1",
        "--draft-threads",
        "2",
        "--speculative-strategy",
        "draft-model",
    ])
    .unwrap();
    let Command::Serve(args) = cli.command else {
        panic!()
    };
    let local = crate::conversion::local_openai_options(args.public).unwrap();
    let frontend = local.resolved_openai_options().unwrap();
    assert_eq!(
        frontend.draft_model_path.unwrap(),
        std::path::PathBuf::from("draft.gguf")
    );
    assert_eq!(frontend.speculative_window, 7);
    assert_eq!(frontend.draft_n_gpu_layers, Some(-1));
    assert_eq!(frontend.speculative.draft_threads, Some(2));
    assert!(!frontend.native_mtp_enabled);
}

#[test]
fn disabled_speculation_suppresses_configured_draft_model_path() {
    assert_disabled_speculation_suppresses_draft_path("--draft-model-path");
}

#[test]
fn disabled_speculation_suppresses_configured_native_mtp_draft_model_path() {
    assert_disabled_speculation_suppresses_draft_path("--native-mtp-draft-model-path");
}

fn assert_disabled_speculation_suppresses_draft_path(draft_flag: &str) {
    let dir = tempfile::tempdir().unwrap();
    let path = stage_file(dir.path());
    let missing_draft = dir.path().join("unavailable-draft.gguf");
    assert!(!missing_draft.exists());
    let Command::Serve(args) = parse_test(&[
        "skippy",
        "serve",
        "--config",
        path.to_str().unwrap(),
        draft_flag,
        missing_draft.to_str().unwrap(),
        "--speculative-strategy",
        "disabled",
    ])
    .unwrap()
    .command
    else {
        panic!()
    };
    let local = crate::conversion::local_openai_options(args.public).unwrap();
    assert_eq!(local.tuning.draft_model_path, None);
    assert_eq!(local.tuning.native_mtp_draft_model_path, None);
    let frontend = local.resolved_openai_options().unwrap();
    assert_eq!(frontend.speculative.effective_strategy, "disabled");
    assert_eq!(frontend.draft_model_path, None);
    assert_eq!(frontend.native_mtp_draft_model_path, None);
    assert!(!frontend.native_mtp_enabled);
}

#[test]
fn disabled_speculation_suppresses_binary_configured_draft_model_path() {
    assert_binary_disabled_speculation_suppresses_draft_path("--draft-model-path");
}

#[test]
fn disabled_speculation_suppresses_binary_configured_native_mtp_draft_model_path() {
    assert_binary_disabled_speculation_suppresses_draft_path("--native-mtp-draft-model-path");
}

fn binary_test_options(argv: &[&str]) -> skippy_serving::binary_transport::BinaryStageOptions {
    let Command::Serve(mut args) = parse_test(argv).unwrap().command else {
        panic!()
    };
    crate::serve::apply_public_frontend_tuning(&args.public, &mut args.stage);
    args.stage.settings = args.public.settings;
    args.stage.config = args.public.config.unwrap();
    args.stage.api_bind_addr = Some("127.0.0.1:9337".parse().unwrap());
    crate::conversion::binary_stage_options(args.stage).unwrap()
}

fn assert_binary_disabled_speculation_suppresses_draft_path(draft_flag: &str) {
    let dir = tempfile::tempdir().unwrap();
    let path = stage_file(dir.path());
    let missing_draft = dir.path().join("unavailable-draft.gguf");
    assert!(!missing_draft.exists());
    let binary = binary_test_options(&[
        "skippy",
        "serve",
        "--config",
        path.to_str().unwrap(),
        "--stage-transport",
        "binary",
        draft_flag,
        missing_draft.to_str().unwrap(),
        "--speculative-strategy",
        "disabled",
    ]);
    let frontend = binary.openai.unwrap();
    assert_eq!(frontend.speculative.effective_strategy, "disabled");
    assert_eq!(frontend.draft_model_path, None);
    assert_eq!(frontend.native_mtp_draft_model_path, None);
    assert!(!binary.native_mtp_enabled);
}

fn stage_file_with_discoverable_sibling_draft(dir: &Path, native_mtp: bool) -> std::path::PathBuf {
    // Only the architecture header is needed for automatic pairing; no weights are loaded.
    let mut metadata = b"GGUF".to_vec();
    metadata.extend_from_slice(&3_u32.to_le_bytes());
    metadata.extend_from_slice(&0_u64.to_le_bytes());
    metadata.extend_from_slice(&1_u64.to_le_bytes());
    let key = "general.architecture";
    metadata.extend_from_slice(&(key.len() as u64).to_le_bytes());
    metadata.extend_from_slice(key.as_bytes());
    metadata.extend_from_slice(&8_u32.to_le_bytes());
    metadata.extend_from_slice(&5_u64.to_le_bytes());
    metadata.extend_from_slice(b"llama");
    let target = dir.join("target.gguf");
    let draft = dir.join("sibling-draft.gguf");
    std::fs::write(&target, &metadata).unwrap();
    std::fs::write(&draft, &metadata).unwrap();
    let mut automatic = skippy_api::serving::InferenceOptions::direct_single_stage_defaults(
        "test-model".into(),
        32,
        1,
        native_mtp,
    );
    skippy_api::speculative::apply_auto_speculation(&mut automatic, &target);
    if native_mtp {
        assert_eq!(automatic.native_mtp_draft_model_path, Some(draft));
    } else {
        assert_eq!(automatic.draft_model_path, Some(draft));
    }
    let mut config = skippy_config::example_config();
    config["model_path"] = serde_json::json!(target);
    config["native_mtp_enabled"] = serde_json::json!(native_mtp);
    let path = dir.join("stage.json");
    std::fs::write(&path, config.to_string()).unwrap();
    path
}

#[test]
fn disabled_speculation_suppresses_local_automatically_discovered_draft_paths() {
    for native_mtp in [false, true] {
        let dir = tempfile::tempdir().unwrap();
        let path = stage_file_with_discoverable_sibling_draft(dir.path(), native_mtp);
        let Command::Serve(args) = parse_test(&[
            "skippy",
            "serve",
            "--config",
            path.to_str().unwrap(),
            "--speculative-strategy",
            "disabled",
        ])
        .unwrap()
        .command
        else {
            panic!()
        };
        let local = crate::conversion::local_openai_options(args.public).unwrap();
        let frontend = local.resolved_openai_options().unwrap();
        assert_eq!(frontend.speculative.effective_strategy, "disabled");
        assert_eq!(frontend.draft_model_path, None, "native_mtp={native_mtp}");
        assert_eq!(
            frontend.native_mtp_draft_model_path, None,
            "native_mtp={native_mtp}"
        );
        assert!(!frontend.native_mtp_enabled);
    }
}

#[test]
fn disabled_speculation_suppresses_binary_automatically_discovered_draft_paths() {
    for native_mtp in [false, true] {
        let dir = tempfile::tempdir().unwrap();
        let path = stage_file_with_discoverable_sibling_draft(dir.path(), native_mtp);
        let binary = binary_test_options(&[
            "skippy",
            "serve",
            "--config",
            path.to_str().unwrap(),
            "--stage-transport",
            "binary",
            "--speculative-strategy",
            "disabled",
        ]);
        let frontend = binary.openai.unwrap();
        assert_eq!(frontend.speculative.effective_strategy, "disabled");
        assert_eq!(frontend.draft_model_path, None, "native_mtp={native_mtp}");
        assert_eq!(
            frontend.native_mtp_draft_model_path, None,
            "native_mtp={native_mtp}"
        );
        assert!(!binary.native_mtp_enabled);
    }
}

#[test]
fn auto_speculation_preserves_local_and_binary_discovered_draft_paths() {
    for native_mtp in [false, true] {
        let dir = tempfile::tempdir().unwrap();
        let path = stage_file_with_discoverable_sibling_draft(dir.path(), native_mtp);
        let expected_draft = dir.path().join("sibling-draft.gguf");
        let argv = [
            "skippy",
            "serve",
            "--config",
            path.to_str().unwrap(),
            "--speculative-strategy",
            "auto",
        ];
        let Command::Serve(args) = parse_test(&argv).unwrap().command else {
            panic!()
        };
        let local = crate::conversion::local_openai_options(args.public).unwrap();
        let frontend = local.resolved_openai_options().unwrap();
        let binary = binary_test_options(&argv);
        let binary_frontend = binary.openai.unwrap();
        if native_mtp {
            assert_eq!(
                frontend.native_mtp_draft_model_path,
                Some(expected_draft.clone())
            );
            assert_eq!(
                binary_frontend.native_mtp_draft_model_path,
                Some(expected_draft)
            );
        } else {
            assert_eq!(frontend.draft_model_path, Some(expected_draft.clone()));
            assert_eq!(binary_frontend.draft_model_path, Some(expected_draft));
            assert_eq!(frontend.speculative.effective_strategy, "draft-model");
            assert_eq!(
                binary_frontend.speculative.effective_strategy,
                "draft-model"
            );
        }
    }
}

#[test]
fn binary_default_strategy_preserves_explicit_draft_paths() {
    let dir = tempfile::tempdir().unwrap();
    let path = stage_file(dir.path());
    for draft_flag in ["--draft-model-path", "--native-mtp-draft-model-path"] {
        let draft = dir.path().join("configured-draft.gguf");
        let binary = binary_test_options(&[
            "skippy",
            "serve",
            "--config",
            path.to_str().unwrap(),
            "--stage-transport",
            "binary",
            draft_flag,
            draft.to_str().unwrap(),
        ]);
        let frontend = binary.openai.unwrap();
        if draft_flag == "--draft-model-path" {
            assert_eq!(frontend.draft_model_path, Some(draft));
        } else {
            assert_eq!(frontend.native_mtp_draft_model_path, Some(draft));
        }
    }
}

#[test]
fn other_speculative_strategies_preserve_configured_draft_paths() {
    for strategy in ["auto", "draft-model", "native-mtp", "ngram", "mtp-ngram"] {
        let Command::Serve(args) = parse_test(&[
            "skippy",
            "serve",
            "--model",
            "missing.gguf",
            "--draft-model-path",
            "draft.gguf",
            "--native-mtp-draft-model-path",
            "mtp-draft.gguf",
            "--speculative-strategy",
            strategy,
        ])
        .unwrap()
        .command
        else {
            panic!()
        };
        let tuning = args
            .public
            .settings
            .tuning(args.public.openai_guardrails)
            .unwrap();
        assert_eq!(
            tuning.draft_model_path.as_deref(),
            Some(Path::new("draft.gguf")),
            "{strategy}"
        );
        assert_eq!(
            tuning.native_mtp_draft_model_path.as_deref(),
            Some(Path::new("mtp-draft.gguf")),
            "{strategy}"
        );
    }
}

#[test]
fn speculative_strategy_native_mtp_conflicts_are_rejected() {
    for (strategy, native_mtp) in [
        ("disabled", "--native-mtp=true"),
        ("draft-model", "--native-mtp=true"),
        ("ngram", "--native-mtp=true"),
        ("dflash", "--native-mtp=true"),
        ("native-mtp", "--native-mtp=false"),
        ("mtp-ngram", "--native-mtp=false"),
    ] {
        let Command::Serve(args) = parse_test(&[
            "skippy",
            "serve",
            "--model",
            "missing.gguf",
            "--draft-model-path",
            "draft.gguf",
            "--native-mtp-draft-model-path",
            "mtp-draft.gguf",
            "--speculative-strategy",
            strategy,
            native_mtp,
        ])
        .unwrap()
        .command
        else {
            panic!()
        };
        let error = args
            .public
            .settings
            .speculative(
                skippy_serving::SpeculativeDecodeConfig::default(),
                Some(std::path::Path::new("draft.gguf")),
            )
            .unwrap_err();
        assert!(
            error.to_string().contains("conflicts"),
            "{strategy}: {error}"
        );
    }
}

#[test]
fn dflash_strategy_moves_the_draft_into_the_plan() {
    let Command::Serve(args) = parse_test(&[
        "skippy",
        "serve",
        "--model",
        "missing.gguf",
        "--draft-model-path",
        "draft-dflash.gguf",
        "--speculative-strategy",
        "dflash",
        "--dflash-max-tokens",
        "8",
    ])
    .unwrap()
    .command
    else {
        panic!()
    };
    let settings = &args.public.settings;
    let tuning = settings.tuning(args.public.openai_guardrails).unwrap();
    assert_eq!(tuning.draft_model_path, None);

    let plan = settings
        .speculative(
            skippy_serving::SpeculativeDecodeConfig::default(),
            Some(std::path::Path::new("draft-dflash.gguf")),
        )
        .unwrap();
    assert_eq!(plan.effective_strategy, "dflash");
    assert!(!plan.native_mtp.enabled);
    let dflash = plan.dflash.unwrap();
    assert_eq!(
        dflash.draft_model_path,
        std::path::PathBuf::from("draft-dflash.gguf")
    );
    assert_eq!(dflash.max_draft_tokens, Some(8));

    let error = settings
        .speculative(skippy_serving::SpeculativeDecodeConfig::default(), None)
        .unwrap_err();
    assert!(error.to_string().contains("--draft-model-path"), "{error}");
}

#[test]
fn dflash_settings_do_not_select_dflash_without_the_strategy() {
    let Command::Serve(args) = parse_test(&[
        "skippy",
        "serve",
        "--model",
        "missing.gguf",
        "--draft-model-path",
        "draft.gguf",
        "--dflash-max-tokens",
        "8",
    ])
    .unwrap()
    .command
    else {
        panic!()
    };

    let error = args
        .public
        .settings
        .speculative(
            skippy_serving::SpeculativeDecodeConfig::default(),
            Some(std::path::Path::new("draft.gguf")),
        )
        .unwrap_err();

    assert!(
        error.to_string().contains("--speculative-strategy dflash"),
        "{error}"
    );
}

#[test]
fn draft_model_path_overrides_a_configured_dflash_draft() {
    let Command::Serve(args) = parse_test(&[
        "skippy",
        "serve",
        "--model",
        "missing.gguf",
        "--draft-model-path",
        "other-dflash.gguf",
    ])
    .unwrap()
    .command
    else {
        panic!()
    };
    let base = skippy_serving::SpeculativeDecodeConfig {
        effective_strategy: "dflash".into(),
        dflash: Some(skippy_serving::DFlashProposalConfig {
            draft_model_path: "draft-dflash.gguf".into(),
            max_draft_tokens: Some(6),
            target_layers: Vec::new(),
            context_window: None,
            feature_encoding: None,
        }),
        ..Default::default()
    };
    let settings = &args.public.settings;

    let plan = settings
        .speculative(
            base.clone(),
            Some(std::path::Path::new("other-dflash.gguf")),
        )
        .unwrap();
    let dflash = plan.dflash.unwrap();
    assert_eq!(
        dflash.draft_model_path,
        std::path::PathBuf::from("other-dflash.gguf")
    );
    assert_eq!(dflash.max_draft_tokens, Some(6));

    // A discovered default path is not an override.
    let Command::Serve(args) = parse_test(&["skippy", "serve", "--model", "missing.gguf"])
        .unwrap()
        .command
    else {
        panic!()
    };
    let plan = args
        .public
        .settings
        .speculative(base, Some(std::path::Path::new("discovered.gguf")))
        .unwrap();
    assert_eq!(
        plan.dflash.unwrap().draft_model_path,
        std::path::PathBuf::from("draft-dflash.gguf")
    );
}

#[test]
fn dflash_strategy_keeps_a_configured_dflash_draft() {
    let Command::Serve(args) = parse_test(&[
        "skippy",
        "serve",
        "--model",
        "missing.gguf",
        "--speculative-strategy",
        "dflash",
    ])
    .unwrap()
    .command
    else {
        panic!()
    };
    let base = skippy_serving::SpeculativeDecodeConfig {
        dflash: Some(skippy_serving::DFlashProposalConfig {
            draft_model_path: "draft-dflash.gguf".into(),
            max_draft_tokens: Some(6),
            target_layers: Vec::new(),
            context_window: None,
            feature_encoding: None,
        }),
        ..Default::default()
    };
    let settings = &args.public.settings;

    for discovered in [None, Some(std::path::Path::new("discovered.gguf"))] {
        let plan = settings.speculative(base.clone(), discovered).unwrap();
        assert_eq!(plan.effective_strategy, "dflash");
        assert_eq!(
            plan.dflash.unwrap(),
            skippy_serving::DFlashProposalConfig {
                draft_model_path: "draft-dflash.gguf".into(),
                max_draft_tokens: Some(6),
                target_layers: Vec::new(),
                context_window: None,
                feature_encoding: None,
            },
            "{discovered:?}"
        );
    }
}

#[test]
fn cli_strategy_overrides_a_configured_dflash_plan() {
    let Command::Serve(args) = parse_test(&[
        "skippy",
        "serve",
        "--model",
        "missing.gguf",
        "--draft-model-path",
        "draft.gguf",
        "--speculative-strategy",
        "draft-model",
    ])
    .unwrap()
    .command
    else {
        panic!()
    };
    let base = skippy_serving::SpeculativeDecodeConfig {
        effective_strategy: "dflash".into(),
        dflash: Some(skippy_serving::DFlashProposalConfig {
            draft_model_path: "draft-dflash.gguf".into(),
            max_draft_tokens: None,
            target_layers: Vec::new(),
            context_window: None,
            feature_encoding: None,
        }),
        ..Default::default()
    };

    let plan = args
        .public
        .settings
        .speculative(base, Some(std::path::Path::new("draft.gguf")))
        .unwrap();

    assert!(plan.dflash.is_none());
    assert_eq!(plan.effective_strategy, "draft-model");
}

#[test]
fn invalid_controls_fail_before_loading_models() {
    for (flags, message) in [
        (vec!["--threads", "0"], "threads"),
        (vec!["--temperature", "-1"], "sampling"),
        (
            vec![
                "--compact-target-percent",
                "99",
                "--compact-trigger-percent",
                "90",
            ],
            "compaction",
        ),
    ] {
        let mut argv = vec!["skippy", "serve", "--model", "missing.gguf"];
        argv.extend(flags);
        let Command::Serve(args) = parse_test(&argv).unwrap().command else {
            panic!()
        };
        let error = args
            .public
            .settings
            .tuning(args.public.openai_guardrails)
            .unwrap_err();
        assert!(error.to_string().contains(message), "{error}");
    }
}

#[test]
fn prefix_cache_delta_capture_defaults_on_and_can_be_disabled() {
    let stage: StageConfig = serde_json::from_value(skippy_config::example_config()).unwrap();
    assert!(
        stage
            .kv_cache
            .as_ref()
            .is_none_or(|cache| cache.delta_capture),
        "delta capture is on by default"
    );
    let Command::Serve(args) = parse_test(&[
        "skippy",
        "serve",
        "--model",
        "missing.gguf",
        "--prefix-cache",
        "on",
        "--prefix-cache-delta-capture=false",
    ])
    .unwrap()
    .command
    else {
        panic!()
    };
    let mut stage: StageConfig = serde_json::from_value(skippy_config::example_config()).unwrap();
    args.public.settings.apply_stage(&mut stage).unwrap();
    assert!(!stage.kv_cache.as_ref().unwrap().delta_capture);
}

#[test]
fn prefix_cache_turn_persistence_defaults_to_idle_and_parses_every_variant() {
    let example: StageConfig = serde_json::from_value(skippy_config::example_config()).unwrap();
    assert!(
        example.kv_cache.as_ref().is_none_or(|cache| {
            cache.turn_persistence == StageKvTurnPersistence::Idle
                && cache.turn_persist_min_tokens.is_none()
                && cache.turn_persist_budget_bytes.is_none()
        }),
        "turn-end persistence is off and its limits unset by default"
    );
    for (text, expected) in [
        ("idle", StageKvTurnPersistence::Idle),
        ("turn-end", StageKvTurnPersistence::TurnEnd),
        ("off", StageKvTurnPersistence::Off),
    ] {
        let Command::Serve(args) = parse_test(&[
            "skippy",
            "serve",
            "--model",
            "missing.gguf",
            "--prefix-cache",
            "on",
            "--prefix-cache-turn-persistence",
            text,
        ])
        .unwrap()
        .command
        else {
            panic!()
        };
        let mut stage: StageConfig =
            serde_json::from_value(skippy_config::example_config()).unwrap();
        args.public.settings.apply_stage(&mut stage).unwrap();
        assert_eq!(
            stage.kv_cache.as_ref().unwrap().turn_persistence,
            expected,
            "{text}"
        );
    }
}

#[test]
fn prefix_cache_turn_persist_limits_reach_the_stage_and_reject_empty_values() {
    let Command::Serve(args) = parse_test(&[
        "skippy",
        "serve",
        "--model",
        "missing.gguf",
        "--prefix-cache",
        "on",
        "--prefix-cache-turn-persistence",
        "turn-end",
        "--prefix-cache-turn-persist-min-tokens",
        "128",
        "--prefix-cache-turn-persist-budget",
        "512MiB",
    ])
    .unwrap()
    .command
    else {
        panic!()
    };
    let mut stage: StageConfig = serde_json::from_value(skippy_config::example_config()).unwrap();
    args.public.settings.apply_stage(&mut stage).unwrap();
    let cache = stage.kv_cache.as_ref().unwrap();
    assert_eq!(cache.turn_persist_min_tokens, NonZeroU64::new(128));
    assert_eq!(
        cache.turn_persist_budget_bytes,
        NonZeroU64::new(512 * 1024 * 1024)
    );

    for (flag, value, message) in [
        (
            "--prefix-cache-turn-persist-min-tokens",
            "0",
            "requires a positive token count",
        ),
        (
            "--prefix-cache-turn-persist-budget",
            "off",
            "requires a positive fixed IEC budget",
        ),
        (
            "--prefix-cache-turn-persist-budget",
            "0MiB",
            "must be a positive whole number",
        ),
        (
            "--prefix-cache-turn-persistence",
            "always",
            "must be idle, turn-end, or off",
        ),
    ] {
        let Command::Serve(args) = parse_test(&[
            "skippy",
            "serve",
            "--model",
            "missing.gguf",
            "--prefix-cache",
            "on",
            flag,
            value,
        ])
        .unwrap()
        .command
        else {
            panic!()
        };
        let mut stage: StageConfig =
            serde_json::from_value(skippy_config::example_config()).unwrap();
        let error = args.public.settings.apply_stage(&mut stage).unwrap_err();
        assert!(
            error.to_string().contains(message),
            "{flag} {value}: {error}"
        );
    }
}

#[test]
fn checkpoint_ram_budget_does_not_require_disk() {
    let Command::Serve(args) = parse_test(&[
        "skippy",
        "serve",
        "--model",
        "missing.gguf",
        "--prefix-cache",
        "on",
        "--prefix-cache-checkpoint-ram",
        "1GiB",
    ])
    .unwrap()
    .command
    else {
        panic!()
    };
    let mut stage: StageConfig = serde_json::from_value(skippy_config::example_config()).unwrap();
    args.public.settings.apply_stage(&mut stage).unwrap();
    args.public
        .settings
        .validate_cache_dependencies(&stage)
        .unwrap();
    assert_eq!(
        stage.kv_cache.as_ref().unwrap().l1_checkpoint_max_bytes,
        std::num::NonZeroU64::new(1024 * 1024 * 1024)
    );
    assert_eq!(stage.kv_cache.as_ref().unwrap().l2_max_bytes, 0);
    let tuning = args
        .public
        .settings
        .tuning(args.public.openai_guardrails)
        .unwrap();
    let report = args.public.settings.report(&stage, None, &tuning);
    assert_eq!(report["constraints"]["ram_cache_requires_disk"], false);
    stage.kv_cache.as_mut().unwrap().mode = skippy_protocol::StageKvCacheMode::Disabled;
    assert!(
        args.public
            .settings
            .validate_cache_dependencies(&stage)
            .is_err()
    );
}

fn check_prefill_chunking(
    flags: &[&str],
    split: bool,
    admission_override: Option<skippy_protocol::StagePrefillAdmission>,
) -> Result<()> {
    let mut argv = vec!["skippy", "serve", "--model", "missing.gguf"];
    argv.extend_from_slice(flags);
    let Command::Serve(args) = parse_test(&argv).unwrap().command else {
        panic!()
    };
    let mut stage: StageConfig = serde_json::from_value(skippy_config::example_config()).unwrap();
    if split {
        stage.downstream = Some(skippy_protocol::PeerConfig {
            stage_id: "stage-1".into(),
            stage_index: 1,
            endpoint: "127.0.0.1:19001".into(),
            persistent_lane_marker: false,
        });
    }
    args.public.settings.apply_stage(&mut stage).unwrap();
    args.public
        .settings
        .validate_prefill_chunking_with(&stage, admission_override)
}

#[test]
fn chunk_settings_the_selected_prefill_path_ignores_are_rejected() {
    for (flags, split, message) in [
        (
            &["--prefill-chunk-size", "512"][..],
            false,
            "only on stage 0 of a split model",
        ),
        (
            &["--prefill-chunk-policy", "adaptive-ramp"][..],
            false,
            "only on stage 0 of a split model",
        ),
        (
            &["--batch-prefill-chunk", "adaptive"][..],
            true,
            "applies only to a single-stage server",
        ),
        (
            &[
                "--batch-prefill-chunk",
                "adaptive",
                "--batch-prefill-shared-tokens",
                "512",
            ][..],
            true,
            "applies only to a single-stage server",
        ),
        (
            &[
                "--batch-prefill-chunk",
                "adaptive",
                "--prefill-admission",
                "serialized",
            ][..],
            false,
            "requires cooperative prefill admission",
        ),
        (
            &["--batch-prefill-chunk", "adaptive", "--prefix-cache", "off"][..],
            false,
            "requires cooperative prefill admission",
        ),
    ] {
        let error = check_prefill_chunking(flags, split, None).unwrap_err();
        assert!(error.to_string().contains(message), "{flags:?}: {error}");
    }
}

#[test]
fn chunk_settings_the_selected_prefill_path_reads_are_accepted() {
    for (flags, split) in [
        (&[][..], false),
        (&[][..], true),
        (
            &[
                "--batch-prefill-chunk",
                "adaptive",
                "--batch-prefill-shared-tokens",
                "512",
            ][..],
            false,
        ),
        (
            &[
                "--prefill-chunk-policy",
                "fixed",
                "--prefill-chunk-size",
                "4096",
            ][..],
            true,
        ),
    ] {
        check_prefill_chunking(flags, split, None).unwrap();
    }
}

#[test]
fn the_admission_override_stays_an_escape_hatch_for_batch_prefill_chunking() {
    use skippy_protocol::StagePrefillAdmission::{Cooperative, Serialized};
    let adaptive = ["--batch-prefill-chunk", "adaptive"];
    let serialized_plan = [
        "--batch-prefill-chunk",
        "adaptive",
        "--prefill-admission",
        "serialized",
    ];
    check_prefill_chunking(&serialized_plan, false, Some(Cooperative)).unwrap();
    check_prefill_chunking(&adaptive, false, Some(Serialized)).unwrap();
    assert!(check_prefill_chunking(&serialized_plan, false, Some(Serialized)).is_err());
    assert!(
        check_prefill_chunking(
            &["--batch-prefill-chunk", "adaptive", "--prefix-cache", "off"],
            false,
            Some(Cooperative),
        )
        .is_err()
    );
}

#[test]
fn request_default_catalog_covers_all_operator_fields() {
    let fields =
        serde_json::to_value(skippy_serving::EmbeddedOpenAiRequestDefaults::default()).unwrap();
    for field in fields.as_object().unwrap().keys() {
        let target = format!("request.{field}");
        assert!(OPTIONS.iter().any(|spec| spec.target == target || spec.target.starts_with(&format!("{target}."))), "missing control for {field}");
    }
}

#[test]
fn global_booleans_and_automatic_forwarding_can_be_explicitly_disabled() {
    let cli = parse_test(&[
        "skippy",
        "serve",
        "--model",
        "missing.gguf",
        "--debug=false",
    ])
    .unwrap();
    assert!(!cli.debug);
    let Command::Serve(args) = cli.command else {
        panic!()
    };
    assert!(!args.prompt);
    let dir = tempfile::tempdir().unwrap();
    let path = stage_file(dir.path());
    let Command::Serve(mut args) = parse_test(&[
        "skippy",
        "serve",
        "--config",
        path.to_str().unwrap(),
        "--stage-transport",
        "binary",
        "--async-prefill-forward=false",
        "--adaptive-speculative-window=false",
    ])
    .unwrap()
    .command
    else {
        panic!()
    };
    args.stage.config = path;
    args.stage.settings = args.public.settings;
    let options = crate::conversion::binary_stage_options(args.stage).unwrap();
    assert!(!options.async_prefill_forward);
}

#[test]
fn modes_and_budget_dependencies_produce_actionable_errors() {
    let Command::Serve(args) = parse_test(&[
        "skippy",
        "serve",
        "--model",
        "missing.gguf",
        "--activation-codec",
        "f16-rne-v1",
    ])
    .unwrap()
    .command
    else {
        panic!()
    };
    assert!(
        args.public
            .settings
            .validate_mode(&args)
            .unwrap_err()
            .to_string()
            .contains("requires --stage-transport")
    );
    let Command::Serve(args) = parse_test(&[
        "skippy",
        "serve",
        "--config",
        "stage.json",
        "--stage-transport",
        "binary",
        "--worker-only",
        "--temperature",
        "0.2",
    ])
    .unwrap()
    .command
    else {
        panic!()
    };
    assert!(
        args.public
            .settings
            .validate_mode(&args)
            .unwrap_err()
            .to_string()
            .contains("cannot be used with --worker-only")
    );
    let Command::Serve(args) = parse_test(&[
        "skippy",
        "serve",
        "--model",
        "missing.gguf",
        "--prefix-cache-exact-budget",
        "2GiB",
    ])
    .unwrap()
    .command
    else {
        panic!()
    };
    let mut stage: StageConfig = serde_json::from_value(skippy_config::example_config()).unwrap();
    args.public.settings.apply_stage(&mut stage).unwrap();
    assert_eq!(
        stage.kv_cache.unwrap().exact_max_bytes,
        Some(2 * 1024 * 1024 * 1024)
    );
}

#[test]
fn batch_settings_reach_the_stage_config() {
    let Command::Serve(args) = parse_test(&[
        "skippy",
        "serve",
        "--model",
        "missing.gguf",
        "--batch-policy",
        "prompt_order",
        "--batch-prefill-prompts",
        "2",
        "--batch-prefill-wait",
        "active",
        "--batch-mixing",
        "separate",
        "--batch-wait-sessions",
        "direct",
        "--batch-prefill-chunk",
        "adaptive",
        "--batch-prefill-shared-tokens",
        "1024",
        "--batch-checkpoint-align",
        "microbatch",
        "--batch-decode-window-us",
        "500",
        "--batch-prefill-window-per-token-us",
        "40",
        "--sample-threads",
        "6",
    ])
    .unwrap()
    .command
    else {
        panic!()
    };
    let mut stage: StageConfig = serde_json::from_value(skippy_config::example_config()).unwrap();
    assert!(stage.batch.is_default());
    args.public.settings.apply_stage(&mut stage).unwrap();
    assert_eq!(
        stage.batch.policy,
        Some(skippy_protocol::BatchPolicyKind::PromptOrder)
    );
    assert_eq!(
        stage.batch.prefill_prompts,
        std::num::NonZeroU32::new(2).map(skippy_protocol::PrefillPrompts::AtMost)
    );
    assert_eq!(
        stage.batch.prefill_wait,
        Some(skippy_protocol::PrefillWait::Active)
    );
    assert_eq!(
        stage.batch.mixing,
        Some(skippy_protocol::BatchMixing::Separate)
    );
    assert_eq!(
        stage.batch.wait_sessions,
        Some(skippy_protocol::WaitSessions::Direct)
    );
    assert_eq!(
        stage.batch.prefill_chunk,
        Some(skippy_protocol::PrefillChunk::Adaptive {
            shared_tokens: std::num::NonZeroU32::new(1024)
        })
    );
    assert_eq!(
        stage.batch.checkpoint_align,
        Some(skippy_protocol::CheckpointAlign::Microbatch)
    );
    assert_eq!(stage.batch.decode_window_us, Some(500));
    assert_eq!(stage.batch.prefill_window_per_token_us, Some(40));
    assert_eq!(
        stage.sample_threads,
        skippy_protocol::SampleThreads::from(Some(6))
    );
}

#[test]
fn shared_prefill_tokens_need_an_adaptive_chunk() {
    for flags in [
        &["--batch-prefill-shared-tokens", "512"][..],
        &[
            "--batch-prefill-chunk",
            "microbatch",
            "--batch-prefill-shared-tokens",
            "512",
        ][..],
    ] {
        let mut argv = vec!["skippy", "serve", "--model", "missing.gguf"];
        argv.extend_from_slice(flags);
        let Command::Serve(args) = parse_test(&argv).unwrap().command else {
            panic!()
        };
        let mut stage: StageConfig =
            serde_json::from_value(skippy_config::example_config()).unwrap();
        let error = args.public.settings.apply_stage(&mut stage).unwrap_err();
        assert!(
            format!("{error:#}").contains("applies only to an adaptive prefill_chunk"),
            "{flags:?}: {error:#}"
        );
    }
}

#[test]
fn speech_settings_parse_from_files_and_environment() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("serve.toml");
    std::fs::write(
        &path,
        "[media]\nspeech_device = \"MTL0\"\nspeech_lanes = 3\n",
    )
    .unwrap();
    let parse = |argv: &[&str]| -> Result<Cli> { parse_test(argv) };
    let from_file = parse(&["skippy", "serve", "--settings", path.to_str().unwrap()])
        .unwrap()
        .command;
    let Command::Serve(args) = from_file else {
        panic!()
    };
    assert_eq!(args.public.speech_device.as_deref(), Some("MTL0"));
    assert_eq!(args.public.speech_lanes, Some(3));

    // The CLI overrides the file.
    let overridden = parse(&[
        "skippy",
        "serve",
        "--settings",
        path.to_str().unwrap(),
        "--speech-lanes",
        "5",
    ])
    .unwrap()
    .command;
    let Command::Serve(args) = overridden else {
        panic!()
    };
    assert_eq!(args.public.speech_device.as_deref(), Some("MTL0"));
    assert_eq!(args.public.speech_lanes, Some(5));

    // The environment reaches the same fields.
    let from_environment = crate::serve_settings::parse_with_environment(
        ["skippy", "serve"]
            .into_iter()
            .map(std::ffi::OsString::from),
        |name| (name == "SKIPPY_SERVE_SPEECH_DEVICE").then(|| "CUDA0".to_owned()),
    )
    .unwrap()
    .command;
    let Command::Serve(args) = from_environment else {
        panic!()
    };
    assert_eq!(args.public.speech_device.as_deref(), Some("CUDA0"));
    assert_eq!(args.public.speech_lanes, None);
}

#[test]
fn documented_example_is_a_valid_complete_settings_file() {
    let package_root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"));
    let path = package_root.join("../../docs/SERVING_SETTINGS.md");
    // The repository guide is outside the published crate package.
    if !path.exists() {
        assert!(
            !package_root.join("../../.git").exists(),
            "missing repository serving settings guide"
        );
        return;
    }
    let guide = std::fs::read_to_string(path).unwrap();
    let (_, text) = guide.split_once("```toml\n").unwrap();
    let (text, _) = text.split_once("```").unwrap();
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("serve.toml");
    std::fs::write(&path, text).unwrap();
    let Command::Serve(args) =
        parse_test(&["skippy", "serve", "--settings", path.to_str().unwrap()])
            .unwrap()
            .command
    else {
        panic!()
    };
    let tuning = args
        .public
        .settings
        .tuning(args.public.openai_guardrails)
        .unwrap();
    assert_eq!(tuning.n_threads, Some(4));
    assert_eq!(
        tuning.request_defaults.reasoning_budget,
        Some(skippy_serving::EmbeddedReasoningBudget::Auto)
    );
    for spec in OPTIONS {
        assert!(
            text.contains("[model]") && guide.contains(&format!("`--{}`", spec.name)),
            "undocumented {}",
            spec.name
        );
    }
}

#[test]
fn receipts_flags_are_binary_stage_settings() {
    assert_eq!(section("receipts-listen"), "distributed");
    assert_eq!(section("receipts"), "distributed");
    let Command::Serve(args) = parse_test(&[
        "skippy",
        "serve",
        "--model",
        "missing.gguf",
        "--receipts-listen",
        "127.0.0.1:9501",
    ])
    .unwrap()
    .command
    else {
        panic!()
    };
    assert!(
        args.public
            .settings
            .validate_mode(&args)
            .unwrap_err()
            .to_string()
            .contains("--receipts-listen requires --stage-transport binary")
    );
    // the bare flag is the same setting without an API
    let Command::Serve(args) =
        parse_test(&["skippy", "serve", "--model", "missing.gguf", "--receipts"])
            .unwrap()
            .command
    else {
        panic!()
    };
    assert!(
        args.public
            .settings
            .validate_mode(&args)
            .unwrap_err()
            .to_string()
            .contains("--receipts requires --stage-transport binary")
    );
    assert!(
        parse_test(&[
            "skippy",
            "serve",
            "--model",
            "missing.gguf",
            "--receipts-allow-remote",
        ])
        .is_err()
    );
    // explicit --receipts=false stays allowed in local mode
    let Command::Serve(args) = parse_test(&[
        "skippy",
        "serve",
        "--model",
        "missing.gguf",
        "--receipts=false",
    ])
    .unwrap()
    .command
    else {
        panic!()
    };
    assert!(args.public.settings.validate_mode(&args).is_ok());
    // relative receipts_signing_key in a settings file resolves against its dir
    assert!(is_path("receipts-signing-key"));
}
