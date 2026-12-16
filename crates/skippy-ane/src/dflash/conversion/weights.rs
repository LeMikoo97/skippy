//! Float16 constants and per-output-channel INT8 Core ML weights.

use std::path::Path;

use anyhow::{Context, Result, bail};
use mil_spec::Block;

use crate::mil_common::{BlobF16Ref, BlobQ8Ref, BlobWeights};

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
    ) -> Result<BlobQ8Ref> {
        let values = self.pair.draft_tensor(tensor, &[output, input])?;
        self.blob.write_q8_matrix(tensor, output, input, &values)
    }

    pub(super) fn draft_matrix(
        &mut self,
        graph: &mut Block,
        tensor: &str,
        output: usize,
        input: usize,
    ) -> Result<String> {
        let values = self.pair.draft_tensor(tensor, &[output, input])?;
        self.blob.matrix_q8(graph, tensor, output, input, &values)
    }

    pub(super) fn optional_draft_matrix(
        &mut self,
        graph: &mut Block,
        tensor: &str,
        input: usize,
        allowed_outputs: &[usize],
    ) -> Result<Option<(String, usize)>> {
        let Some(info) = self.pair.draft.tensor(tensor) else {
            return Ok(None);
        };
        let output = usize::try_from(*info.dims.get(1).context("attention gate is not a matrix")?)?;
        if !allowed_outputs.contains(&output) {
            bail!("{tensor} output width {output} does not match the draft attention layout");
        }
        let value = self.draft_matrix(graph, tensor, output, input)?;
        Ok(Some((value, output)))
    }

    pub(super) fn head(
        &mut self,
        graph: &mut Block,
        output: usize,
        input: usize,
    ) -> Result<Vec<(String, usize)>> {
        let values = self.pair.output_tensor()?;
        if values.len() != output * input {
            bail!("DFlash output head does not match the paired vocabulary and hidden width");
        }
        let chunk = output.div_ceil(8);
        (0..output.div_ceil(chunk))
            .map(|part| {
                let start = part * chunk * input;
                let count = chunk.min(output - part * chunk);
                let weight = self.blob.matrix_q8(
                    graph,
                    &format!("output.weight.{part}"),
                    count,
                    input,
                    &values[start..start + count * input],
                )?;
                Ok((weight, count))
            })
            .collect()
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

    pub(super) fn draft_vector(
        &mut self,
        graph: &mut Block,
        tensor: &str,
        width: usize,
        shape: &[i64],
    ) -> Result<String> {
        let values = self.pair.draft_tensor(tensor, &[width])?;
        self.vector(graph, tensor, &values, shape)
    }

    pub(super) fn optional_draft_vector(
        &mut self,
        graph: &mut Block,
        tensor: &str,
        width: usize,
        shape: &[i64],
    ) -> Result<Option<String>> {
        if self.pair.draft.tensor(tensor).is_some() {
            Ok(Some(self.draft_vector(graph, tensor, width, shape)?))
        } else {
            Ok(None)
        }
    }

    pub(super) fn write_draft_array(
        &mut self,
        tensor: &str,
        dims: &[usize],
        shape: &[i64],
    ) -> Result<BlobF16Ref> {
        let values = self.pair.draft_tensor(tensor, dims)?;
        self.blob.write_f16_tensor(tensor, &values, shape)
    }

    pub(super) fn vector(
        &mut self,
        graph: &mut Block,
        name: &str,
        values: &[f32],
        shape: &[i64],
    ) -> Result<String> {
        self.blob.tensor_f16(graph, name, values, shape)
    }

    pub(super) fn finish(self) -> Result<()> {
        self.blob.finish()
    }
}
