use std::path::Path;

use anyhow::{Result, anyhow};

use crate::TensorInfo;
use crate::native_timing::timed;

pub struct ModelInfo {
    inner: skippy::ModelPackageInfo,
}

impl ModelInfo {
    pub fn open(path: impl AsRef<Path>) -> Result<Self> {
        let inner = timed("skippy::model_package_open", || {
            skippy::ModelPackageInfo::open(path)
        })?;
        Ok(Self { inner })
    }

    pub fn tensor_count(&self) -> Result<usize> {
        Ok(self.inner.tensor_count())
    }

    pub fn tensor_at(&self, index: usize) -> Result<TensorInfo> {
        let tensor = self.inner.tensor_at(index)?;
        Ok(TensorInfo::from(tensor))
    }

    pub fn tensors(&self) -> Result<Vec<TensorInfo>> {
        let tensors = self.inner.tensors()?;
        Ok(tensors.into_iter().map(TensorInfo::from).collect())
    }
}

impl From<skippy::PackageTensorInfo> for TensorInfo {
    fn from(tensor: skippy::PackageTensorInfo) -> Self {
        Self {
            name: tensor.name,
            layer_index: tensor.layer_index,
            role: tensor.role,
            ggml_type: tensor.ggml_type,
            byte_size: tensor.byte_size,
            element_count: tensor.element_count,
        }
    }
}

pub fn write_gguf_from_parts(
    input_paths: &[impl AsRef<Path>],
    output_path: impl AsRef<Path>,
) -> Result<()> {
    if input_paths.is_empty() {
        return Err(anyhow!("at least one GGUF part path is required"));
    }
    timed("skippy::write_gguf_from_parts", || {
        skippy::write_gguf_from_parts(input_paths, output_path)
    })
    .map_err(anyhow::Error::from)
}

/// Materialize GGUF parts into one file, unlinking each input part as soon as
/// its tensors have been absorbed into the output.
///
/// Use this only when the inputs are scratch files owned by the caller. The
/// per-artifact staging peak drops from parts-plus-output to roughly one
/// output file, which keeps sharded splits inside ephemeral-storage budgets
/// such as the HF Jobs 50G container limit. Bench materialization reads
/// published package files and must keep using [`write_gguf_from_parts`].
pub fn write_gguf_from_parts_consuming(
    input_paths: &[impl AsRef<Path>],
    output_path: impl AsRef<Path>,
) -> Result<()> {
    if input_paths.is_empty() {
        return Err(anyhow!("at least one GGUF part path is required"));
    }
    timed("skippy::write_gguf_from_parts_consuming", || {
        skippy::write_gguf_from_parts_consuming(input_paths, output_path)
    })
    .map_err(anyhow::Error::from)
}

pub fn write_gguf_metadata_from_parts(
    input_paths: &[impl AsRef<Path>],
    output_path: impl AsRef<Path>,
) -> Result<()> {
    if input_paths.is_empty() {
        return Err(anyhow!(
            "at least one GGUF metadata source path is required"
        ));
    }
    timed("skippy::write_gguf_metadata_from_parts", || {
        skippy::write_gguf_metadata_from_parts(input_paths, output_path)
    })
    .map_err(anyhow::Error::from)
}
