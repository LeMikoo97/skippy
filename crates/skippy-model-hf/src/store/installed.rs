//! Installed model artifacts in the shared Hugging Face cache.

use std::{
    collections::BTreeMap,
    path::{Path, PathBuf},
};

use serde::Serialize;
use skippy_model_artifact::{ModelFormat, onnx::OnnxBundle};
use skippy_model_ref::format_model_ref;

use super::local;

#[derive(Clone, Debug, Serialize)]
pub struct InstalledModelArtifact {
    pub model_ref: String,
    pub path: PathBuf,
    pub load_path: PathBuf,
    pub format: ModelFormat,
    pub size_bytes: u64,
}

/// Scan named Hub snapshots and directly cached models without contacting the Hub.
pub fn scan_installed_artifacts_in(cache_root: &Path) -> Vec<InstalledModelArtifact> {
    let mut paths = local::direct_hf_cache_root_gguf_paths(cache_root);
    let Ok(entries) = std::fs::read_dir(cache_root) else {
        return Vec::new();
    };
    for entry in entries.flatten() {
        if !entry.file_name().to_string_lossy().starts_with("models--") {
            continue;
        }
        let snapshots = entry.path().join("snapshots");
        collect_model_files(&snapshots, &mut paths);
    }
    paths.sort();
    let mut installed = BTreeMap::new();
    for path in paths {
        let (format, model_ref, size_bytes) = if is_primary_gguf(&path) {
            let size = std::fs::metadata(&path).map_or(0, |metadata| metadata.len());
            (ModelFormat::Gguf, local::model_ref_for_path(&path), size)
        } else if is_primary_speech_ggml(&path) {
            let size = std::fs::metadata(&path).map_or(0, |metadata| metadata.len());
            (
                ModelFormat::SpeechGgml,
                local::model_ref_for_path(&path),
                size,
            )
        } else if let Some((directory, bundle)) = OnnxBundle::from_local(&path)
            && let Some(identity) = crate::huggingface_identity_for_path_in_cache(&path, cache_root)
        {
            let model_ref = format_model_ref(
                &identity.repo_id,
                Some(&identity.revision),
                Some(bundle.primary()),
            );
            local::remember_model_ref_path(&model_ref, &path);
            let size = bundle
                .local_files(&directory)
                .filter_map(|file| file.metadata().ok())
                .map(|metadata| metadata.len())
                .sum();
            (ModelFormat::Onnx, model_ref, size)
        } else {
            continue;
        };
        let load_path = path.clone();
        installed
            .entry(model_ref.clone())
            .or_insert(InstalledModelArtifact {
                model_ref,
                path,
                load_path,
                format,
                size_bytes,
            });
    }
    installed.into_values().collect()
}

pub fn scan_installed_artifacts() -> Vec<InstalledModelArtifact> {
    scan_installed_artifacts_in(&crate::huggingface_hub_cache_dir())
}

fn collect_model_files(dir: &Path, paths: &mut Vec<PathBuf>) {
    let Ok(entries) = std::fs::read_dir(dir) else {
        return;
    };
    for entry in entries.flatten() {
        let path = entry.path();
        if entry.file_type().is_ok_and(|kind| kind.is_dir()) {
            collect_model_files(&path, paths);
        } else if path.is_file() {
            paths.push(path);
        }
    }
}

fn is_primary_gguf(path: &Path) -> bool {
    let Some(name) = path.file_name().and_then(|name| name.to_str()) else {
        return false;
    };
    let name = name.to_ascii_lowercase();
    name.ends_with(".gguf")
        && !name.starts_with("mmproj")
        && skippy_model_ref::split_gguf_shard_info(&name).is_none_or(|shard| shard.part == "00001")
}

fn is_primary_speech_ggml(path: &Path) -> bool {
    let Some(name) = path.file_name().and_then(|name| name.to_str()) else {
        return false;
    };
    let name = name.to_ascii_lowercase();
    skippy_model_ref::is_speech_ggml_reference(&name)
        && skippy_model_ref::normalize_speech_distribution_id(&name).is_some()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn scans_gguf_without_checkpoints_or_sidecars() {
        let temp = tempfile::tempdir().unwrap();
        let snapshot = temp.path().join("models--org--repo/snapshots/rev");
        std::fs::create_dir_all(&snapshot).unwrap();
        for file in [
            "model-00001-of-00002.safetensors",
            "model-00002-of-00002.safetensors",
            "model-Q4_K_M.gguf",
            "mmproj.gguf",
            "ggml-base.en.bin",
        ] {
            std::fs::write(snapshot.join(file), b"weight").unwrap();
        }
        let found = scan_installed_artifacts_in(temp.path());
        assert_eq!(found.len(), 2);
        assert!(found.iter().any(|entry| entry.format == ModelFormat::Gguf));
        assert!(found.iter().any(|entry| {
            entry.format == ModelFormat::SpeechGgml
                && entry
                    .load_path
                    .file_name()
                    .is_some_and(|name| name == "ggml-base.en.bin")
        }));
    }

    #[test]
    fn scans_complete_onnx_bundles_once_with_a_pinned_reference() {
        let temp = tempfile::tempdir().unwrap();
        let snapshot = temp.path().join("models--org--repo/snapshots/rev");
        std::fs::create_dir_all(snapshot.join("onnx")).unwrap();
        for file in [
            "onnx/model.onnx",
            "onnx/model.onnx_data",
            "config.json",
            "preprocessor_config.json",
            "onnx/model_quantized.onnx",
        ] {
            std::fs::write(snapshot.join(file), b"test").unwrap();
        }
        let found = scan_installed_artifacts_in(temp.path());
        assert_eq!(found.len(), 1, "{found:?}");
        assert_eq!(found[0].model_ref, "org/repo@rev:onnx/model.onnx");
        assert_eq!(found[0].format, ModelFormat::Onnx);
        assert_eq!(found[0].load_path, snapshot.join("onnx/model.onnx"));
        assert_eq!(found[0].size_bytes, 16);
    }
}
