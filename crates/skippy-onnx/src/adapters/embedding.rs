//! Tokenization and mean pooling for encoder-only ONNX embedding bundles.

use std::collections::BTreeMap;
use std::num::NonZeroUsize;
use std::path::Path;

use anyhow::{Context, Result, anyhow, ensure};
use ort::value::Tensor;
use tokenizers::Tokenizer;

use crate::ane_coord::AneCoord;
use crate::execution::{Device, Graph, SessionOptions};

use super::{
    BucketingPolicy, InvalidRequest, acquire_ane_slot, load_text_encoder_contract,
    prepare_padded_batch, validate_text_batch_size,
};

pub struct TextEncoder {
    graph: Graph,
    tokenizer: Tokenizer,
    pad: u32,
    limit: NonZeroUsize,
    has_token_type_ids: bool,
    policy: BucketingPolicy,
    bucket_hits: BTreeMap<usize, u64>,
    ane: Option<AneCoord>,
    model_key: String,
    use_ane: bool,
    resident_warm: bool,
}

pub struct Embeddings {
    pub vectors: Vec<Vec<f32>>,
    pub token_count: u32,
}

impl TextEncoder {
    pub fn load(directory: &Path, options: &SessionOptions) -> Result<Self> {
        Self::load_with_coord(
            directory,
            options,
            BucketingPolicy::default_for_device(options.device),
            None,
        )
    }

    pub fn load_with_policy(
        directory: &Path,
        options: &SessionOptions,
        policy: BucketingPolicy,
    ) -> Result<Self> {
        Self::load_with_coord(directory, options, policy, None)
    }

    pub(crate) fn load_with_coord(
        directory: &Path,
        options: &SessionOptions,
        policy: BucketingPolicy,
        ane: Option<AneCoord>,
    ) -> Result<Self> {
        let graph_path = directory.join("onnx/model.onnx");
        let (graph, tokenizer, pad, limit, has_token_type_ids) =
            load_text_encoder_contract(directory, options, &graph_path, "embedding")?;
        let use_ane = graph.execution_info().resolved_device == Device::Ane;
        Ok(Self {
            graph,
            tokenizer,
            pad,
            limit,
            has_token_type_ids,
            policy,
            bucket_hits: BTreeMap::new(),
            ane,
            model_key: directory.display().to_string(),
            use_ane,
            resident_warm: false,
        })
    }

    pub fn with_bucketing_policy(mut self, policy: BucketingPolicy) -> Self {
        self.policy = policy;
        self
    }

    pub fn bucketing_policy(&self) -> &BucketingPolicy {
        &self.policy
    }

    pub fn bucket_hits(&self) -> &BTreeMap<usize, u64> {
        &self.bucket_hits
    }

    pub fn reset_bucket_hits(&mut self) {
        self.bucket_hits.clear();
    }

    pub fn max_tokens(&self) -> usize {
        self.limit.get()
    }

    pub fn token_count(&self, text: &str) -> Result<usize> {
        let encoding = self
            .tokenizer
            .encode(text, true)
            .map_err(|error| anyhow!("tokenize embedding text: {error}"))?;
        Ok(encoding.len())
    }

    pub fn embed_texts(&mut self, texts: &[String]) -> Result<Embeddings> {
        validate_text_batch_size(texts.len(), "embedding")?;
        ensure!(
            texts
                .iter()
                .all(|text| !text.is_empty() && text.len() <= 64 * 1024),
            "each embedding text must contain between 1 and 65536 UTF-8 bytes"
        );
        let tokens = self
            .tokenizer
            .encode_batch(texts.iter().map(String::as_str).collect(), true)
            .map_err(|error| anyhow!("tokenize embedding text: {error}"))?;
        let ids = tokens.iter().map(|row| row.get_ids()).collect::<Vec<_>>();
        let types = tokens
            .iter()
            .map(|row| row.get_type_ids())
            .collect::<Vec<_>>();
        self.embed_batch(&ids, Some(&types))
    }

    pub fn embed_tokens(&mut self, tokens: &[Vec<u32>]) -> Result<Embeddings> {
        validate_text_batch_size(tokens.len(), "embedding")?;
        for (index, input) in tokens.iter().enumerate() {
            if let Some(id) = input
                .iter()
                .find(|&&id| self.tokenizer.id_to_token(id).is_none())
            {
                return Err(InvalidRequest::new(format!(
                    "input[{index}]: token id {id} is outside the embedding vocabulary"
                ))
                .into());
            }
        }
        let ids = tokens.iter().map(Vec::as_slice).collect::<Vec<_>>();
        self.embed_batch(&ids, None)
    }

    fn embed_batch(&mut self, ids: &[&[u32]], types: Option<&[&[u32]]>) -> Result<Embeddings> {
        let padded = prepare_padded_batch(ids, types, self.pad, self.limit, &self.policy)?;
        let batch = ids.len();
        let length = padded.length;
        let shape = [batch, length];
        let mut values = ort::inputs! {
            "input_ids" => Tensor::from_array((shape, padded.tokens))?,
            "attention_mask" => Tensor::from_array((shape, padded.mask))?
        };
        if self.has_token_type_ids {
            values.push((
                "token_type_ids".into(),
                Tensor::from_array((shape, padded.type_ids))?.into(),
            ));
        }
        let _ane_grant = self
            .use_ane
            .then(|| acquire_ane_slot(self.ane.as_ref(), &self.model_key, self.resident_warm))
            .flatten();
        let output = self.graph.run(values)?;
        self.resident_warm = true;
        *self.bucket_hits.entry(length).or_insert(0) += 1;
        let mut matching = (0..output.len()).filter_map(|index| {
            let (shape, data) = output[index].try_extract_tensor::<f32>().ok()?;
            let &[rows, tokens, hidden] = shape.as_ref() else {
                return None;
            };
            (rows == batch as i64 && tokens == length as i64 && hidden > 0)
                .then_some((hidden as usize, data))
        });
        let (hidden, data) = matching.next().context("missing embedding token output")?;
        ensure!(
            matching.next().is_none(),
            "ambiguous embedding token output"
        );
        let real_lengths = ids.iter().map(|input| input.len()).collect::<Vec<_>>();
        let vectors = mean_pool_l2(data, length, &real_lengths, hidden)?;
        Ok(Embeddings {
            vectors,
            token_count: u32::try_from(real_lengths.iter().sum::<usize>())?,
        })
    }
}

fn mean_pool_l2(
    data: &[f32],
    seq_len: usize,
    real_lengths: &[usize],
    hidden: usize,
) -> Result<Vec<Vec<f32>>> {
    ensure!(
        data.len() == real_lengths.len() * seq_len * hidden,
        "unexpected embedding output element count"
    );
    real_lengths
        .iter()
        .zip(data.chunks_exact(seq_len * hidden))
        .map(|(&real_len, rows)| {
            ensure!(
                real_len > 0 && real_len <= seq_len,
                "invalid real token length for mean pooling"
            );
            let mut pooled = vec![0.0; hidden];
            for row in rows.chunks_exact(hidden).take(real_len) {
                for (target, value) in pooled.iter_mut().zip(row) {
                    *target += value;
                }
            }
            let count = real_len as f32;
            for value in &mut pooled {
                *value /= count;
            }
            let norm = pooled.iter().map(|value| value * value).sum::<f32>().sqrt();
            ensure!(
                norm.is_finite(),
                "embedding output contains nonfinite values"
            );
            for value in &mut pooled {
                *value /= norm.max(1e-12);
            }
            Ok(pooled)
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mean_pool_l2_ignores_pad_positions() {
        let unpadded = [1.0_f32, 0.0, 3.0, 0.0];
        let padded = [1.0_f32, 0.0, 3.0, 0.0, 999.0, -999.0, 42.0, 123.0];
        let a = mean_pool_l2(&unpadded, 2, &[2], 2).unwrap();
        let b = mean_pool_l2(&padded, 4, &[2], 2).unwrap();
        assert_eq!(a, b);
        assert!((a[0][0] - 1.0).abs() < 1e-6);
        assert!((a[0][1] - 0.0).abs() < 1e-6);
    }
}
