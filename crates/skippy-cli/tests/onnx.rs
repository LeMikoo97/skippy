use std::{path::Path, process::Command};

use serde_json::Value;

fn create_bundle(directory: &Path, files: &[&str]) {
    for file in files {
        let path = directory.join(file);
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        std::fs::write(path, b"fixture").unwrap();
    }
}

fn skippy(root: &Path) -> Command {
    let mut command = Command::new(env!("CARGO_BIN_EXE_skippy"));
    command
        .current_dir(root)
        .env("HF_HUB_CACHE", root.join("hub"))
        .env("SKIPPY_ANALYTICS", "0");
    command
}

fn json_output(command: &mut Command) -> Value {
    let output = command.output().unwrap();
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    serde_json::from_slice(&output.stdout).unwrap()
}

#[test]
fn selects_a_local_onnx_bundle_with_normal_serve_flags() {
    let root = tempfile::tempdir().unwrap();
    create_bundle(root.path(), &["mobile/mobilenetv2-12.onnx"]);
    let config = json_output(skippy(root.path()).args([
        "serve",
        "--model-path",
        "mobile",
        "--model-id",
        "classifier",
        "--onnx-device",
        "cpu",
        "--print-effective-config",
    ]));
    let model = &config["models"][0];
    assert_eq!(model["id"], "classifier");
    assert_eq!(model["config"]["format"], "onnx");
    assert_eq!(model["config"]["task"], "image_classification");
    assert_eq!(model["config"]["device"], "cpu");
    assert_eq!(model["config"]["requested_device"], "cpu");
}

#[test]
fn automatic_onnx_device_is_the_default_and_explicitly_selectable() {
    let root = tempfile::tempdir().unwrap();
    create_bundle(root.path(), &["mobilenetv2-12.onnx"]);
    let command = || {
        let mut command = skippy(root.path());
        command.args([
            "serve",
            "--model-path",
            "mobilenetv2-12.onnx",
            "--print-effective-config",
        ]);
        command
    };
    let default = json_output(&mut command());
    let explicit = json_output(command().args(["--onnx-device", "auto"]));
    let expected = if cfg!(all(target_os = "macos", target_arch = "aarch64"))
        && skippy_onnx::execution::Device::Ane.validate().is_ok()
    {
        "ane"
    } else {
        "cpu"
    };
    assert_eq!(default["models"][0]["config"]["device"], expected);
    assert_eq!(default["models"][0]["config"]["requested_device"], "auto");
    assert_eq!(default, explicit);
}

#[test]
fn resolves_onnx_model_settings_and_request_defaults_per_model() {
    let root = tempfile::tempdir().unwrap();
    create_bundle(root.path(), &["models/vision/mobilenetv2-12.onnx"]);
    create_bundle(
        root.path(),
        &[
            "models/text/onnx/model.onnx",
            "models/text/tokenizer.json",
            "models/text/config.json",
        ],
    );
    std::fs::write(
        root.path().join("serve.toml"),
        r#"
version = 1
bind_addr = "127.0.0.1:0"

[defaults]
onnx_device = "cpu"

[[models]]
id = "images"
model_path = "models/vision"
[models.settings]
onnx_request_defaults = { top_k = 3 }

[[models]]
id = "embedding"
model_path = "models/text/onnx/model.onnx"
[models.settings]
threads = 2
"#,
    )
    .unwrap();
    let config = json_output(skippy(root.path()).args([
        "serve",
        "--settings",
        "serve.toml",
        "--print-effective-config",
    ]));
    let models = config["models"].as_array().unwrap();
    assert_eq!(models.len(), 2);
    assert_eq!(models[0]["id"], "images");
    assert_eq!(models[0]["config"]["request_defaults"]["top_k"], 3);
    assert_eq!(models[1]["id"], "embedding");
    assert_eq!(models[1]["config"]["task"], "text_embedding");
    assert_eq!(models[1]["config"]["device"], "cpu");
    assert_eq!(models[1]["config"]["cpu_threads"], 2);
}

#[test]
fn resolves_onnx_model_download_references_from_the_existing_cache() {
    let root = tempfile::tempdir().unwrap();
    create_bundle(
        root.path(),
        &["hub/models--org--mobile/snapshots/abc/mobilenetv2-12.onnx"],
    );
    let config = json_output(skippy(root.path()).args([
        "serve",
        "--model",
        "org/mobile@abc:onnx",
        "--onnx-device",
        "cpu",
        "--print-effective-config",
    ]));
    assert_eq!(config["models"][0]["id"], "org/mobile@abc:onnx");
    assert_eq!(
        config["models"][0]["config"]["task"],
        "image_classification"
    );
}

#[cfg(unix)]
#[test]
fn cache_inspection_and_deletion_preserve_other_onnx_variants_and_revisions() {
    use std::{fs, os::unix::fs::symlink};

    let root = tempfile::tempdir().unwrap();
    let repo = root.path().join("hub/models--org--clip");
    let snapshot = repo.join("snapshots/current");
    let old = repo.join("snapshots/previous");
    let shared = [
        "tokenizer.json",
        "config.json",
        "preprocessor_config.json",
        "tokenizer_config.json",
    ];
    create_bundle(&snapshot, &shared);
    create_bundle(&old, &shared);
    create_bundle(
        &snapshot,
        &[
            "onnx/vision_model_int8.onnx",
            "onnx/text_model_int8.onnx",
            "onnx/text_model.onnx",
        ],
    );
    create_bundle(&old, &["onnx/text_model.onnx", "onnx/unused.onnx"]);
    create_bundle(&repo, &["blobs/vision", "refs/main"]);
    fs::write(repo.join("refs/main"), "current").unwrap();
    for directory in [&snapshot, &old] {
        symlink(
            repo.join("blobs/vision"),
            directory.join("onnx/vision_model.onnx"),
        )
        .unwrap();
    }
    let model = "org/clip@current:onnx/vision_model.onnx";
    let installed = json_output(skippy(root.path()).args(["models", "installed", "--json"]));
    let row = installed["results"]
        .as_array()
        .unwrap()
        .iter()
        .find(|row| row["ref"] == model)
        .unwrap();
    assert_eq!(row["type"], "onnx");
    assert_eq!(row["capabilities"]["text"], false);
    let shown = json_output(skippy(root.path()).args(["models", "show", model, "--json"]));
    assert_eq!(shown["type"], "onnx", "{shown}");
    assert_eq!(shown["ref"], model, "{shown}");
    assert_eq!(shown["task"], "image_text_similarity", "{shown}");
    assert_eq!(shown["variant"], "fp32", "{shown}");
    assert_eq!(shown["variants"].as_array().unwrap().len(), 2, "{shown}");
    assert_eq!(shown["variants"][1]["variant"], "int8", "{shown}");
    let preview = json_output(skippy(root.path()).args(["models", "delete", model, "--json"]));
    assert_eq!(preview["file_count"], 2, "{preview}");
    assert!(snapshot.join("onnx/vision_model.onnx").is_file());
    json_output(skippy(root.path()).args(["models", "delete", model, "--yes", "--json"]));
    assert!(!snapshot.join("onnx/vision_model.onnx").exists());
    assert!(!snapshot.join("onnx/text_model.onnx").exists());
    assert!(snapshot.join("onnx/vision_model_int8.onnx").is_file());
    assert!(snapshot.join("tokenizer.json").is_file());
    assert!(old.join("onnx/vision_model.onnx").is_file());
    assert!(repo.join("blobs/vision").is_file());
}
