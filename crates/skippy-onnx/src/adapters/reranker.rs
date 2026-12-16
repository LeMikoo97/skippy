//! Tokenization and logit scoring for cross-encoder ONNX reranker bundles.

use std::collections::BTreeMap;
use std::num::NonZeroUsize;
use std::path::Path;

use anyhow::{Context, Result, anyhow, ensure};
use ort::session::SessionOutputs;
use ort::value::Tensor;
use serde::{Deserialize, Serialize};
use tokenizers::{EncodeInput, Tokenizer};

use crate::ane_coord::AneCoord;
use crate::execution::{Device, Graph, SessionOptions};

use super::{
    BucketingPolicy, acquire_ane_slot, load_text_encoder_contract, prepare_padded_batch,
    validate_text_batch_size,
};

#[derive(Clone, Copy, Debug, Default, Eq, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ScoreActivation {
    #[default]
    Logits,
    Sigmoid,
}

#[derive(Clone, Debug, Serialize)]
pub struct RerankScores {
    pub scores: Vec<f32>,
    pub token_count: u32,
}

pub struct TextReranker {
    graph: Graph,
    tokenizer: Tokenizer,
    pad: u32,
    limit: NonZeroUsize,
    has_token_type_ids: bool,
    policy: BucketingPolicy,
    activation: ScoreActivation,
    bucket_hits: BTreeMap<usize, u64>,
    ane: Option<AneCoord>,
    model_key: String,
    use_ane: bool,
    resident_warm: bool,
}

impl TextReranker {
    pub fn load(directory: &Path, options: &SessionOptions) -> Result<Self> {
        Self::load_with_coord(
            directory,
            options,
            BucketingPolicy::default_for_device(options.device),
            Some(AneCoord::shared_default()),
        )
    }

    pub fn load_with_policy(
        directory: &Path,
        options: &SessionOptions,
        policy: BucketingPolicy,
    ) -> Result<Self> {
        Self::load_with_coord(directory, options, policy, Some(AneCoord::shared_default()))
    }

    pub(crate) fn load_with_coord(
        directory: &Path,
        options: &SessionOptions,
        policy: BucketingPolicy,
        ane: Option<AneCoord>,
    ) -> Result<Self> {
        let nested = directory.join("onnx/model.onnx");
        let root = directory.join("model.onnx");
        let graph_path = if nested.is_file() || !root.is_file() {
            nested
        } else {
            root
        };
        let (graph, tokenizer, pad, limit, has_token_type_ids) =
            load_text_encoder_contract(directory, options, &graph_path, "reranker")?;
        let use_ane = graph.execution_info().resolved_device == Device::Ane;
        Ok(Self {
            graph,
            tokenizer,
            pad,
            limit,
            has_token_type_ids,
            policy,
            activation: ScoreActivation::Logits,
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

    pub fn with_activation(mut self, activation: ScoreActivation) -> Self {
        self.activation = activation;
        self
    }

    pub fn bucketing_policy(&self) -> &BucketingPolicy {
        &self.policy
    }

    pub fn activation(&self) -> ScoreActivation {
        self.activation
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

    pub fn pair_token_count(&self, query: &str, document: &str) -> Result<usize> {
        let encoding = self
            .tokenizer
            .encode((query, document), true)
            .map_err(|error| anyhow!("tokenize reranker pair: {error}"))?;
        Ok(encoding.len())
    }

    pub fn rerank(&mut self, query: &str, documents: &[String]) -> Result<RerankScores> {
        let pairs = documents
            .iter()
            .map(|doc| (query, doc.as_str()))
            .collect::<Vec<_>>();
        self.rerank_pairs(&pairs)
    }

    pub fn rerank_pairs(&mut self, pairs: &[(&str, &str)]) -> Result<RerankScores> {
        validate_text_batch_size(pairs.len(), "reranker")?;
        ensure!(
            pairs.iter().all(|(query, doc)| !query.is_empty()
                && !doc.is_empty()
                && query.len() <= 64 * 1024
                && doc.len() <= 64 * 1024),
            "each reranker query and document must contain between 1 and 65536 UTF-8 bytes"
        );
        let inputs = pairs
            .iter()
            .map(|&(query, doc)| EncodeInput::Dual(query.into(), doc.into()))
            .collect::<Vec<_>>();
        let tokens = self
            .tokenizer
            .encode_batch(inputs, true)
            .map_err(|error| anyhow!("tokenize reranker pairs: {error}"))?;
        let ids = tokens.iter().map(|row| row.get_ids()).collect::<Vec<_>>();
        let types = tokens
            .iter()
            .map(|row| row.get_type_ids())
            .collect::<Vec<_>>();
        self.rerank_batch(&ids, Some(&types))
    }

    fn rerank_batch(&mut self, ids: &[&[u32]], types: Option<&[&[u32]]>) -> Result<RerankScores> {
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
        let scores = extract_rerank_scores(&output, batch, self.activation)?;
        let token_count = u32::try_from(ids.iter().map(|input| input.len()).sum::<usize>())?;
        Ok(RerankScores {
            scores,
            token_count,
        })
    }
}

fn extract_rerank_scores(
    outputs: &SessionOutputs<'_>,
    batch: usize,
    activation: ScoreActivation,
) -> Result<Vec<f32>> {
    let mut matching = (0..outputs.len()).filter_map(|index| {
        let (shape, data) = outputs[index].try_extract_tensor::<f32>().ok()?;
        extract_logits_from_tensor(shape, data, batch, activation)
    });
    let scores = matching
        .next()
        .context("missing reranker logits output")??;
    ensure!(
        matching.next().is_none(),
        "ambiguous reranker logits output"
    );
    Ok(scores)
}

fn extract_logits_from_tensor(
    shape: &[i64],
    data: &[f32],
    batch: usize,
    activation: ScoreActivation,
) -> Option<Result<Vec<f32>>> {
    let rows = i64::try_from(batch).ok()?;
    let raw: Vec<f32> = match shape {
        [r] if *r == rows && data.len() == batch => data.to_vec(),
        [r, 1] if *r == rows && data.len() == batch => data.to_vec(),
        [r, 2] if *r == rows && data.len() == batch * 2 => {
            data.as_chunks::<2>().0.iter().map(|pair| pair[1]).collect()
        }
        _ => return None,
    };
    Some(finalize_scores(raw, activation))
}

fn finalize_scores(mut scores: Vec<f32>, activation: ScoreActivation) -> Result<Vec<f32>> {
    for score in &mut scores {
        ensure!(
            score.is_finite(),
            "reranker output contains nonfinite values"
        );
        if activation == ScoreActivation::Sigmoid {
            *score = 1.0 / (1.0 + (-*score).exp());
        }
    }
    Ok(scores)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn extract_logits_supports_standard_cross_encoder_shapes_and_sigmoid() {
        let raw_1d = extract_logits_from_tensor(&[2], &[0.0, 2.0], 2, ScoreActivation::Logits)
            .unwrap()
            .unwrap();
        assert_eq!(raw_1d, vec![0.0, 2.0]);

        let raw_col =
            extract_logits_from_tensor(&[2, 1], &[-1.0, 1.0], 2, ScoreActivation::Sigmoid)
                .unwrap()
                .unwrap();
        assert!((raw_col[0] - 1.0 / (1.0 + 1.0_f32.exp())).abs() < 1e-6);
        assert!((raw_col[1] - 1.0 / (1.0 + (-1.0_f32).exp())).abs() < 1e-6);

        let two_class = extract_logits_from_tensor(
            &[2, 2],
            &[-3.0, 1.5, 4.0, -2.5],
            2,
            ScoreActivation::Logits,
        )
        .unwrap()
        .unwrap();
        assert_eq!(two_class, vec![1.5, -2.5]);

        assert!(
            extract_logits_from_tensor(&[2, 3], &[0.0; 6], 2, ScoreActivation::Logits).is_none()
        );
        assert!(
            extract_logits_from_tensor(&[2, 1], &[0.0, f32::NAN], 2, ScoreActivation::Logits)
                .unwrap()
                .is_err()
        );
    }
}
