//! Float16 constants and per-output-channel quantized Core ML weights.

use std::path::Path;

use anyhow::{Context, Result, bail};

use crate::WeightQuant;
use crate::mil_common::{BlobF16Ref, BlobWeightRef, BlobWeights};

use super::gguf::Pair;

pub(super) struct Weights<'a> {
    pair: &'a Pair,
    blob: BlobWeights,
}

impl<'a> Weights<'a> {
    pub(super) fn create(pair: &'a Pair, path: &Path) -> Result<Self> {
        let blob = BlobWeights::create(path)?;
        Ok(Self { pair, blob })
    }

    pub(super) fn write_draft_matrix(
        &mut self,
        tensor: &str,
        output: usize,
        input: usize,
        quant: WeightQuant,
    ) -> Result<BlobWeightRef> {
        let values = self.pair.draft_tensor(tensor, &[output, input])?;
        self.blob
            .write_matrix(tensor, output, input, &values, quant)
    }

    pub(super) fn write_folded_draft_matrix(
        &mut self,
        tensor: &str,
        output: usize,
        input: usize,
        input_scale: &[f32],
        quant: WeightQuant,
    ) -> Result<BlobWeightRef> {
        let mut values = self.pair.draft_tensor(tensor, &[output, input])?;
        fold_input_scale(tensor, &mut values, input, input_scale)?;
        self.blob
            .write_matrix(tensor, output, input, &values, quant)
    }

    pub(super) fn write_folded_optional_draft_matrix(
        &mut self,
        tensor: &str,
        input: usize,
        allowed_outputs: &[usize],
        input_scale: &[f32],
        quant: WeightQuant,
    ) -> Result<Option<(BlobWeightRef, usize)>> {
        let Some(info) = self.pair.draft.tensor(tensor) else {
            return Ok(None);
        };
        let output = usize::try_from(*info.dims.get(1).context("attention gate is not a matrix")?)?;
        if !allowed_outputs.contains(&output) {
            bail!("{tensor} output width {output} does not match the draft attention layout");
        }
        let value = self.write_folded_draft_matrix(tensor, output, input, input_scale, quant)?;
        Ok(Some((value, output)))
    }

    pub(super) fn write_head_chunks(
        &mut self,
        output: usize,
        input: usize,
        input_scale: Option<&[f32]>,
        quant: WeightQuant,
    ) -> Result<Vec<(BlobWeightRef, usize)>> {
        let mut values = self.pair.output_tensor()?;
        if values.len() != output * input {
            bail!("DFlash output head does not match the paired vocabulary and hidden width");
        }
        if let Some(scale) = input_scale {
            fold_input_scale("output.weight", &mut values, input, scale)?;
        }
        let chunk = output.div_ceil(8);
        (0..output.div_ceil(chunk))
            .map(|part| {
                let start = part * chunk * input;
                let count = chunk.min(output - part * chunk);
                let weight = self.blob.write_matrix(
                    &format!("output.weight.{part}"),
                    count,
                    input,
                    &values[start..start + count * input],
                    quant,
                )?;
                Ok((weight, count))
            })
            .collect()
    }

    pub(super) fn draft_vector(&self, tensor: &str, width: usize) -> Result<Vec<f32>> {
        self.pair.draft_tensor(tensor, &[width])
    }

    pub(super) fn draft_array(&self, tensor: &str, dims: &[usize]) -> Result<Vec<f32>> {
        self.pair.draft_tensor(tensor, dims)
    }

    pub(super) fn write_draft_vector(
        &mut self,
        tensor: &str,
        width: usize,
        shape: &[i64],
    ) -> Result<BlobF16Ref> {
        let values = self.pair.draft_tensor(tensor, &[width])?;
        self.blob.write_f16_tensor(tensor, &values, shape)
    }

    pub(super) fn write_optional_draft_vector(
        &mut self,
        tensor: &str,
        width: usize,
        shape: &[i64],
    ) -> Result<Option<BlobF16Ref>> {
        if self.pair.draft.tensor(tensor).is_some() {
            Ok(Some(self.write_draft_vector(tensor, width, shape)?))
        } else {
            Ok(None)
        }
    }

    pub(super) fn write_vector(
        &mut self,
        name: &str,
        values: &[f32],
        shape: &[i64],
    ) -> Result<BlobF16Ref> {
        self.blob.write_f16_tensor(name, values, shape)
    }

    pub(super) fn finish(self) -> Result<()> {
        self.blob.finish()
    }
}

fn fold_input_scale(tensor: &str, values: &mut [f32], input: usize, scale: &[f32]) -> Result<()> {
    if scale.len() != input {
        bail!("{tensor} input scale width {} != {input}", scale.len());
    }
    for row in values.chunks_exact_mut(input) {
        for (w, &s) in row.iter_mut().zip(scale) {
            *w *= s;
        }
    }
    Ok(())
}
