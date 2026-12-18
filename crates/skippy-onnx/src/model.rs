//! A complete ONNX model bundle selected by Skippy's artifact resolver.

use std::path::{Path, PathBuf};
use std::sync::Arc;

use anyhow::{Context, Result, ensure};
use skippy_model_artifact::onnx::OnnxBundle;

pub use skippy_model_artifact::onnx::{OnnxTask, OnnxVariant};

use crate::{
    adapters::{self, ModelKind, Variant, classification::Classifier, embedding::TextEncoder},
    ane_scheduler::AneScheduler,
    execution::SessionOptions,
    ocr,
};

#[derive(Clone, Debug)]
pub struct ModelBundle {
    directory: PathBuf,
    bundle: OnnxBundle,
}

impl ModelBundle {
    pub fn from_path(path: &Path) -> Option<Self> {
        let (directory, bundle) = OnnxBundle::from_local(path)?;
        Some(Self { directory, bundle })
    }

    pub fn task(&self) -> OnnxTask {
        self.bundle.task
    }

    pub fn variant(&self) -> OnnxVariant {
        self.bundle.variant
    }

    pub fn directory(&self) -> &Path {
        &self.directory
    }

    pub fn primary_file(&self) -> PathBuf {
        self.directory.join(self.bundle.primary())
    }

    pub fn asset_bytes(&self) -> Result<u64> {
        self.bundle
            .local_files(&self.directory)
            .try_fold(0u64, |total, path| {
                let bytes = path
                    .metadata()
                    .with_context(|| format!("read asset {}", path.display()))?
                    .len();
                total
                    .checked_add(bytes)
                    .context("ONNX bundle size overflow")
            })
    }

    #[cfg(test)]
    pub(crate) fn absent_for_test(task: OnnxTask) -> Self {
        Self {
            directory: PathBuf::from("tests/nonexistent-model-bundle"),
            bundle: OnnxBundle {
                task,
                variant: OnnxVariant::Fp32,
            },
        }
    }

    pub fn load(&self, options: &SessionOptions, math: bool) -> Result<Model> {
        self.load_inner(options, math, AneScheduler::shared_default(), false)
    }

    pub(crate) fn load_with_scheduler(
        &self,
        options: &SessionOptions,
        math: bool,
        ane_scheduler: Arc<AneScheduler>,
    ) -> Result<Model> {
        self.load_inner(options, math, ane_scheduler, true)
    }

    fn load_inner(
        &self,
        options: &SessionOptions,
        math: bool,
        ane_scheduler: Arc<AneScheduler>,
        model_managed_ane: bool,
    ) -> Result<Model> {
        options.validate()?;
        if math {
            ensure!(
                self.bundle.has_math(&self.directory),
                "ONNX math recognition requires the Indra math graphs"
            );
        }
        let kind = match self.bundle.task {
            OnnxTask::DocumentOcr => {
                return Ok(Model::Ocr(Box::new(ocr::Engine::load_with_scheduler(
                    &self.directory,
                    options,
                    math,
                    ane_scheduler,
                    model_managed_ane,
                )?)));
            }
            OnnxTask::TextEmbedding => {
                return Ok(Model::Embedding(Box::new(TextEncoder::load(
                    &self.directory,
                    options,
                )?)));
            }
            OnnxTask::ImageClassification => {
                return Ok(Model::Classification(Box::new(Classifier::load(
                    &self.primary_file(),
                    options,
                )?)));
            }
            OnnxTask::ImageTextSimilarity => ModelKind::Clip,
            OnnxTask::Transcription => ModelKind::Whisper,
            OnnxTask::DepthEstimation => ModelKind::Depth,
        };
        let variant = match self.bundle.variant {
            OnnxVariant::Fp32 => Variant::Fp32,
            OnnxVariant::Int8 => Variant::Int8,
        };
        // When managed by `registry::Model`, the outer model lease already holds
        // the ANE slot for the transcription request, avoiding double-charging.
        let adapter_scheduler = (!model_managed_ane).then_some(ane_scheduler);
        let task = adapters::Engine::load_with_scheduler(
            kind,
            &self.directory,
            options,
            variant,
            adapter_scheduler,
        )
        .with_context(|| format!("load ONNX bundle from {}", self.directory.display()))?;
        Ok(Model::Adapter(task))
    }
}

pub enum Model {
    Ocr(Box<ocr::Engine>),
    Adapter(adapters::Engine),
    Embedding(Box<TextEncoder>),
    Classification(Box<Classifier>),
}
