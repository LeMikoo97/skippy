//! File contracts shared by ONNX resolution, download, and local loading.

use std::{
    collections::HashSet,
    path::{Path, PathBuf},
};

use serde::{Deserialize, Serialize};

use crate::ModelArtifactFile;

#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum OnnxTask {
    DocumentOcr,
    ImageTextSimilarity,
    Transcription,
    DepthEstimation,
    TextEmbedding,
    ImageClassification,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum OnnxVariant {
    Fp32,
    Int8,
}

/// One bundle layout whose model graphs and task assets can be acquired together.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct OnnxBundle {
    pub task: OnnxTask,
    pub variant: OnnxVariant,
}

const MATH_FILES: &[&str] = &[
    "mathcls.onnx",
    "math_enc.onnx",
    "math_dec_init.onnx",
    "math_dec_step.onnx",
    "math_meta.json",
];

impl OnnxBundle {
    /// FP32 is the default when both variants of a task are present.
    fn candidates() -> impl Iterator<Item = Self> {
        use OnnxTask::*;
        [
            DocumentOcr,
            ImageTextSimilarity,
            Transcription,
            DepthEstimation,
            TextEmbedding,
            ImageClassification,
        ]
        .into_iter()
        .flat_map(|task| {
            let variants: &[_] = match task {
                ImageTextSimilarity | Transcription | DepthEstimation => {
                    &[OnnxVariant::Fp32, OnnxVariant::Int8]
                }
                _ => &[OnnxVariant::Fp32],
            };
            variants
                .iter()
                .copied()
                .map(move |variant| Self { task, variant })
        })
    }

    /// Returns the stable entry file used to identify the bundle.
    pub fn primary(self) -> &'static str {
        self.required_files()[0]
    }

    fn required_files(self) -> &'static [&'static str] {
        use OnnxTask::*;
        use OnnxVariant::*;
        match (self.task, self.variant) {
            (DocumentOcr, _) => &[
                "det.onnx",
                "rec.onnx",
                "script.onnx",
                "order.onnx",
                "orient.onnx",
                "rec_cjk.onnx",
                "rec_rtl.onnx",
                "rec_world.onnx",
                "meta.json",
            ],
            (ImageTextSimilarity, Fp32) => &[
                "onnx/vision_model.onnx",
                "onnx/text_model.onnx",
                "tokenizer.json",
                "config.json",
                "preprocessor_config.json",
                "tokenizer_config.json",
            ],
            (ImageTextSimilarity, Int8) => &[
                "onnx/vision_model_int8.onnx",
                "onnx/text_model_int8.onnx",
                "tokenizer.json",
                "config.json",
                "preprocessor_config.json",
                "tokenizer_config.json",
            ],
            (Transcription, Fp32) => &[
                "onnx/encoder_model.onnx",
                "onnx/decoder_model_merged.onnx",
                "tokenizer.json",
                "config.json",
                "preprocessor_config.json",
                "tokenizer_config.json",
                "generation_config.json",
            ],
            (Transcription, Int8) => &[
                "onnx/encoder_model_int8.onnx",
                "onnx/decoder_model_merged_int8.onnx",
                "tokenizer.json",
                "config.json",
                "preprocessor_config.json",
                "tokenizer_config.json",
                "generation_config.json",
            ],
            (DepthEstimation, Fp32) => &[
                "onnx/model.onnx",
                "onnx/model.onnx_data",
                "config.json",
                "preprocessor_config.json",
            ],
            (DepthEstimation, Int8) => &[
                "onnx/model_quantized.onnx",
                "onnx/model_quantized.onnx_data",
                "config.json",
                "preprocessor_config.json",
            ],
            (TextEmbedding, _) => &["onnx/model.onnx", "config.json", "tokenizer.json"],
            (ImageClassification, _) => &["mobilenetv2-12.onnx"],
        }
    }

    fn accepts_selector(self, selector: Option<&str>) -> bool {
        match selector {
            None | Some("onnx") => true,
            Some("onnx-fp32") => self.variant == OnnxVariant::Fp32,
            Some("onnx-int8") => self.variant == OnnxVariant::Int8,
            Some(file) => file == self.primary(),
        }
    }

    /// Resolve one complete bundle. Keep the publisher's paths for graph sidecars.
    pub fn resolve(
        files: &[ModelArtifactFile],
        selector: Option<&str>,
    ) -> Option<(Self, Vec<ModelArtifactFile>)> {
        Self::matching_bundles(files, selector).next()
    }

    /// List every complete supported bundle in the same selection order as loading.
    pub fn resolve_all(files: &[ModelArtifactFile]) -> Vec<(Self, Vec<ModelArtifactFile>)> {
        Self::matching_bundles(files, None).collect()
    }

    fn matching_bundles<'a>(
        files: &'a [ModelArtifactFile],
        selector: Option<&'a str>,
    ) -> impl Iterator<Item = (Self, Vec<ModelArtifactFile>)> + 'a {
        let available: std::collections::HashMap<_, _> = files
            .iter()
            .map(|file| (file.path.as_str(), file))
            .collect();
        Self::candidates().filter_map(move |bundle| {
            let exists = |name: &str| available.contains_key(name);
            if !bundle.accepts_selector(selector)
                || !bundle.required_files().iter().all(|name| exists(name))
            {
                return None;
            }
            let selected = bundle
                .files(exists)
                .into_iter()
                .map(|name| available[name.as_str()].clone())
                .collect();
            Some((bundle, selected))
        })
    }

    /// Open either a bundle directory or its selected graph, keeping cache symlinks intact.
    pub fn from_local(path: &Path) -> Option<(PathBuf, Self)> {
        if path.is_dir() {
            let bundle = Self::in_directory(path, None)?;
            return Some((path.to_path_buf(), bundle));
        }
        if path.extension().is_none_or(|ext| ext != "onnx") || !path.is_file() {
            return None;
        }
        Self::candidates().find_map(|bundle| {
            let mut directory = path;
            for _ in Path::new(bundle.primary()).components() {
                directory = directory.parent()?;
            }
            (directory.join(bundle.primary()) == path
                && bundle
                    .required_files()
                    .iter()
                    .all(|name| directory.join(name).is_file()))
            .then(|| (directory.to_path_buf(), bundle))
        })
    }

    pub fn in_directory(path: &Path, selector: Option<&str>) -> Option<Self> {
        Self::candidates().find(|bundle| {
            bundle.accepts_selector(selector)
                && bundle
                    .required_files()
                    .iter()
                    .all(|f| path.join(f).is_file())
        })
    }

    /// List every complete supported bundle available in a local snapshot.
    pub fn local_bundles(directory: &Path) -> impl Iterator<Item = Self> {
        Self::candidates().filter(|bundle| {
            bundle
                .required_files()
                .iter()
                .all(|name| directory.join(name).is_file())
        })
    }

    pub fn local_files(self, directory: &Path) -> impl Iterator<Item = PathBuf> {
        self.files(|name| directory.join(name).is_file())
            .into_iter()
            .map(|name| directory.join(name))
    }

    /// Files that can be removed while preserving other locally cached bundles.
    pub fn exclusively_owned_files(self, directory: &Path) -> Vec<PathBuf> {
        let shared: HashSet<_> = Self::candidates()
            .filter(|other| *other != self)
            .filter(|other| {
                if other.primary() == self.primary() {
                    other
                        .required_files()
                        .iter()
                        .all(|file| directory.join(file).is_file())
                } else {
                    directory.join(other.primary()).is_file()
                }
            })
            .flat_map(|other| other.local_files(directory))
            .collect();
        self.local_files(directory)
            .filter(|file| !shared.contains(file))
            .collect()
    }

    pub fn has_math(self, directory: &Path) -> bool {
        self.task == OnnxTask::DocumentOcr
            && MATH_FILES.iter().all(|name| directory.join(name).is_file())
    }

    fn files(self, exists: impl Fn(&str) -> bool) -> Vec<String> {
        let required = self.required_files();
        let mut result = required
            .iter()
            .map(|name| (*name).into())
            .collect::<Vec<_>>();
        for file in required.iter().filter(|name| name.ends_with(".onnx")) {
            let sidecar = format!("{file}_data");
            if exists(&sidecar) && !required.contains(&sidecar.as_str()) {
                result.push(sidecar);
            }
        }
        if self.task == OnnxTask::DocumentOcr && MATH_FILES.iter().all(|name| exists(name)) {
            result.extend(MATH_FILES.iter().map(|name| (*name).to_owned()));
        }
        result
    }
}

pub fn is_onnx_selector(selector: &str) -> bool {
    matches!(selector, "onnx" | "onnx-fp32" | "onnx-int8") || selector.ends_with(".onnx")
}
