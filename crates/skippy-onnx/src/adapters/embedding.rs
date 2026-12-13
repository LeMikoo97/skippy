//! Tokenization and mean pooling for encoder-only ONNX embedding bundles.

use std::path::Path;

use anyhow::{Context, Result, anyhow, ensure};
use ort::value::Tensor;
use tokenizers::Tokenizer;

use crate::execution::{Graph, SessionOptions};

use super::{InvalidRequest, read_json};

pub struct TextEncoder {
    graph: Graph,
    tokenizer: Tokenizer,
    pad: u32,
    limit: usize,
}

pub struct Embeddings {
    pub vectors: Vec<Vec<f32>>,
    pub token_count: u32,
}

impl TextEncoder {
    pub fn load(directory: &Path, options: &SessionOptions) -> Result<Self> {
        let config = read_json(directory, "config.json")?;
        let pad = u32::try_from(
            config["pad_token_id"]
                .as_u64()
                .context("missing pad token")?,
        )?;
        let limit = usize::try_from(
            config["max_position_embeddings"]
                .as_u64()
                .context("missing text context length")?,
        )?;
        ensure!(limit > 0, "text context length must be positive");
        let mut tokenizer = Tokenizer::from_file(directory.join("tokenizer.json"))
            .map_err(|error| anyhow!("load embedding tokenizer: {error}"))?;
        tokenizer
            .id_to_token(pad)
            .context("pad token is absent from the vocabulary")?;
        tokenizer.with_padding(None);
        // Do not truncate: silently dropping tokens changes the vector the
        // caller asked for. An over-long input is refused by `embed_batch`,
        // which names the member and the limit. The limit is still recorded
        // for that check.
        ensure!(
            limit <= i32::MAX as usize,
            "embedding context length exceeds the supported range"
        );
        let graph = options.load(&directory.join("onnx/model.onnx"))?;
        let has = |name| graph.inputs().iter().any(|input| input.name() == name);
        ensure!(
            has("input_ids")
                && has("attention_mask")
                && graph.inputs().iter().all(|input| matches!(
                    input.name(),
                    "input_ids" | "attention_mask" | "token_type_ids"
                )),
            "unsupported embedding graph input contract"
        );
        Ok(Self {
            graph,
            tokenizer,
            pad,
            limit,
        })
    }

    pub fn embed_texts(&mut self, texts: &[String]) -> Result<Embeddings> {
        validate_batch(texts.len())?;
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
        validate_batch(tokens.len())?;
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
        ensure!(!ids.is_empty(), "empty embedding batch");
        for (index, input) in ids.iter().enumerate() {
            if input.is_empty() {
                return Err(InvalidRequest::new(format!(
                    "input[{index}]: array tokens cannot be empty"
                ))
                .into());
            }
            if input.len() > self.limit {
                return Err(InvalidRequest::new(format!(
                    "input[{index}]: maximum input length is {} tokens; this input has {}",
                    self.limit,
                    input.len()
                ))
                .into());
            }
        }
        let batch = ids.len();
        let length = ids
            .iter()
            .map(|input| input.len())
            .max()
            .expect("checked non-empty batch");
        let mut tokens = vec![i64::from(self.pad); batch * length];
        let mut mask = vec![0i64; batch * length];
        let mut type_ids = vec![0i64; batch * length];
        for (index, input) in ids.iter().enumerate() {
            let start = index * length;
            let end = start + input.len();
            mask[start..end].fill(1);
            for (target, &id) in tokens[start..end].iter_mut().zip(*input) {
                *target = i64::from(id);
            }
            if let Some(types) = types {
                for (target, &id) in type_ids[start..end].iter_mut().zip(types[index]) {
                    *target = i64::from(id);
                }
            }
        }
        let shape = [batch, length];
        let mut values = ort::inputs! {
            "input_ids" => Tensor::from_array((shape, tokens))?,
            "attention_mask" => Tensor::from_array((shape, mask))?
        };
        if self
            .graph
            .inputs()
            .iter()
            .any(|input| input.name() == "token_type_ids")
        {
            values.push((
                "token_type_ids".into(),
                Tensor::from_array((shape, type_ids))?.into(),
            ));
        }
        let output = self.graph.run(values)?;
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
        let vectors = ids
            .iter()
            .zip(data.chunks_exact(length * hidden))
            .map(|(tokens, rows)| {
                let mut pooled = vec![0.0; hidden];
                for row in rows.chunks_exact(hidden).take(tokens.len()) {
                    for (target, value) in pooled.iter_mut().zip(row) {
                        *target += value;
                    }
                }
                let count = tokens.len() as f32;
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
            .collect::<Result<Vec<_>>>()?;
        Ok(Embeddings {
            vectors,
            token_count: u32::try_from(ids.iter().map(|input| input.len()).sum::<usize>())?,
        })
    }
}

fn validate_batch(size: usize) -> Result<()> {
    if !(1..=256).contains(&size) {
        return Err(InvalidRequest::new(format!(
            "input: provide between 1 and 256 embedding inputs; this request has {size}"
        ))
        .into());
    }
    Ok(())
}
