//! Native ONNX task adapters. Asset acquisition and residency belong to the host.

pub mod classification;
pub mod clip;
pub mod depth;
pub mod embedding;
pub(crate) mod pixels;
pub mod reranker;
pub mod whisper;

use std::num::NonZeroUsize;
use std::path::{Path, PathBuf};
use std::sync::atomic::AtomicBool;

use crate::ane_coord::{AneCoord, AneSlotLease};
use crate::execution::{Device, Graph, SessionOptions};
use anyhow::{Context, Result, bail, ensure};
use image::DynamicImage;
use serde::{Deserialize, Serialize};
use tokenizers::Tokenizer;

pub use clip::LabelScore;
pub use depth::{DepthMap, OutputResolution};
pub use embedding::{Embeddings, TextEncoder};
pub use pixels::resize_rgb;
pub use reranker::{RerankScores, ScoreActivation, TextReranker};
pub use whisper::Transcription;

const DEFAULT_BUCKET_LENGTHS: [usize; 4] = [64, 128, 256, 512];
const MAX_TEXT_BATCH_SIZE: usize = 256;

/// Validated, strictly increasing sequence-length buckets used to bound Core ML
/// shape specialization.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct SequenceBuckets(Vec<NonZeroUsize>);

impl SequenceBuckets {
    pub fn new(buckets: Vec<NonZeroUsize>) -> Result<Self> {
        ensure!(!buckets.is_empty(), "sequence buckets cannot be empty");
        ensure!(
            buckets.windows(2).all(|pair| pair[0] < pair[1]),
            "sequence buckets must be strictly increasing"
        );
        Ok(Self(buckets))
    }

    pub fn from_lengths(lengths: &[usize]) -> Result<Self> {
        let buckets = lengths
            .iter()
            .map(|&len| NonZeroUsize::new(len).context("sequence bucket length must be positive"))
            .collect::<Result<Vec<_>>>()?;
        Self::new(buckets)
    }

    pub fn as_slice(&self) -> &[NonZeroUsize] {
        &self.0
    }

    /// Smallest bucket `>= max_input_len` clamped to `limit`, or `max_input_len`
    /// clamped to `limit` if it exceeds the largest bucket.
    pub fn select_for(&self, max_input_len: NonZeroUsize, limit: NonZeroUsize) -> NonZeroUsize {
        match self
            .0
            .iter()
            .copied()
            .find(|bucket| bucket.get() >= max_input_len.get())
        {
            Some(bucket) => bucket.min(limit),
            None => max_input_len.min(limit),
        }
    }
}

impl Default for SequenceBuckets {
    fn default() -> Self {
        let buckets = DEFAULT_BUCKET_LENGTHS
            .into_iter()
            .filter_map(NonZeroUsize::new)
            .collect();
        Self(buckets)
    }
}

/// Sequence padding policy for encoder-only ONNX text adapters.
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub enum BucketingPolicy {
    #[default]
    Dynamic,
    Static(SequenceBuckets),
}

impl BucketingPolicy {
    pub fn default_for_device(device: Device) -> Self {
        match device {
            Device::Ane => Self::Static(SequenceBuckets::default()),
            Device::Cpu => Self::Dynamic,
        }
    }

    pub fn target_length(&self, max_input_len: NonZeroUsize, limit: NonZeroUsize) -> NonZeroUsize {
        match self {
            Self::Dynamic => max_input_len.min(limit),
            Self::Static(buckets) => buckets.select_for(max_input_len, limit),
        }
    }

    pub fn label(&self) -> &'static str {
        match self {
            Self::Dynamic => "dynamic",
            Self::Static(_) => "static",
        }
    }
}

#[derive(Debug)]
pub struct InvalidRequest(pub String);
impl InvalidRequest {
    pub fn new(message: impl Into<String>) -> Self {
        Self(message.into())
    }
}
impl std::fmt::Display for InvalidRequest {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}
impl std::error::Error for InvalidRequest {}

/// Native task implementation selected by a compatible model recipe.
#[derive(Clone, Copy, Debug, Deserialize, Serialize, Eq, PartialEq)]
#[serde(rename_all = "snake_case")]
pub enum ModelKind {
    Clip,
    Whisper,
    Depth,
}

/// Pre-exported precision variant. The adapter never quantizes at startup.
#[derive(Clone, Copy, Debug, Default, Deserialize, Serialize, Eq, PartialEq)]
#[serde(rename_all = "lowercase")]
pub enum Variant {
    #[default]
    Fp32,
    Int8,
}

impl Variant {
    fn filename(self, stem: &str) -> String {
        match self {
            Self::Fp32 => format!("{stem}.onnx"),
            Self::Int8 => format!("{stem}_int8.onnx"),
        }
    }
}

/// One loaded task instance. Drop releases its sessions and model-owned buffers.
pub enum Engine {
    Clip(Box<clip::Clip>),
    Whisper(Box<whisper::Whisper>),
    Depth(Box<depth::Depth>),
}

impl Engine {
    /// Load a complete, already acquired model bundle from its local directory.
    pub fn load(
        kind: ModelKind,
        directory: &Path,
        threads: usize,
        variant: Variant,
    ) -> Result<Self> {
        Self::load_with_execution(kind, directory, &SessionOptions::cpu(threads), variant)
    }

    pub fn load_with_execution(
        kind: ModelKind,
        directory: &Path,
        options: &SessionOptions,
        variant: Variant,
    ) -> Result<Self> {
        Self::load_with_coord(
            kind,
            directory,
            options,
            variant,
            Some(AneCoord::shared_default()),
        )
    }

    pub(crate) fn load_with_coord(
        kind: ModelKind,
        directory: &Path,
        options: &SessionOptions,
        variant: Variant,
        ane: Option<AneCoord>,
    ) -> Result<Self> {
        options.validate()?;
        match kind {
            ModelKind::Clip => Ok(Self::Clip(Box::new(clip::Clip::load_with_execution(
                directory, options, variant,
            )?))),
            ModelKind::Whisper => Ok(Self::Whisper(Box::new(whisper::Whisper::load_with_coord(
                directory, options, variant, ane,
            )?))),
            ModelKind::Depth => Ok(Self::Depth(Box::new(depth::Depth::load_with_execution(
                directory, options, variant,
            )?))),
        }
    }

    pub fn clip_rank(
        &mut self,
        image: &DynamicImage,
        labels: &[String],
        top_k: usize,
        truncate_text: bool,
        cancel: &AtomicBool,
    ) -> Result<Vec<LabelScore>> {
        match self {
            Self::Clip(engine) => engine.rank(image, labels, top_k, truncate_text, cancel),
            _ => bail!("model does not support image/text ranking"),
        }
    }

    pub fn clip_image_embedding(&mut self, image: &DynamicImage) -> Result<Vec<f32>> {
        match self {
            Self::Clip(engine) => engine.image_embedding(image),
            _ => bail!("model does not support image embeddings"),
        }
    }

    pub fn clip_text_embedding(&mut self, text: &str, truncate_text: bool) -> Result<Vec<f32>> {
        match self {
            Self::Clip(engine) => engine.text_embedding(text, truncate_text),
            _ => bail!("model does not support text embeddings"),
        }
    }

    pub fn depth(
        &mut self,
        image: &DynamicImage,
        resolution: OutputResolution,
    ) -> Result<DepthMap> {
        match self {
            Self::Depth(engine) => engine.estimate(image, resolution),
            _ => bail!("model does not support depth estimation"),
        }
    }

    pub fn transcribe_wav(
        &mut self,
        wav: &[u8],
        language: &str,
        max_output_tokens: usize,
        cancel: &AtomicBool,
    ) -> Result<Transcription> {
        match self {
            Self::Whisper(engine) => {
                engine.transcribe_wav(wav, language, max_output_tokens, cancel)
            }
            _ => bail!("model does not support transcription"),
        }
    }

    #[cfg(feature = "live-transcription")]
    pub(crate) fn transcribe_pcm(
        &mut self,
        samples: &[f32],
        language: &str,
        max_output_tokens: usize,
        cancel: &AtomicBool,
    ) -> Result<Transcription> {
        match self {
            Self::Whisper(engine) => {
                engine.transcribe_pcm(samples, language, max_output_tokens, cancel)
            }
            _ => bail!("model does not support transcription"),
        }
    }
}

fn graph(directory: &Path, stem: &str, variant: Variant) -> PathBuf {
    directory.join("onnx").join(variant.filename(stem))
}

/// The Depth Anything export does not follow the `_int8` file convention: its
/// 4-bit `MatMulNBits` weights are published as `model_quantized.onnx`. An ONNX
/// external-data graph names its weights file internally, so this pair cannot be
/// renamed to a precision-neutral name — the loader has to use the published
/// names for both the graph and its `_data` sibling.
fn depth_graph(directory: &Path, variant: Variant) -> PathBuf {
    directory.join("onnx").join(match variant {
        Variant::Fp32 => "model.onnx",
        Variant::Int8 => "model_quantized.onnx",
    })
}

fn read_json(directory: &Path, name: &str) -> Result<serde_json::Value> {
    let path = directory.join(name);
    serde_json::from_slice(
        &std::fs::read(&path).with_context(|| format!("read {}", path.display()))?,
    )
    .with_context(|| format!("parse {}", path.display()))
}

fn vector_output(
    outputs: &ort::session::SessionOutputs<'_>,
    name: &str,
    expected: usize,
) -> Result<Vec<f32>> {
    let output = outputs
        .get(name)
        .with_context(|| format!("model output {name} missing"))?;
    let (shape, data) = output.try_extract_tensor::<f32>()?;
    validate_vector(shape, data, name, expected)?;
    Ok(data.to_vec())
}

fn validate_vector(shape: &[i64], data: &[f32], name: &str, expected: usize) -> Result<()> {
    if !matches!(shape, [n] if *n == expected as i64)
        && !matches!(shape, [1, n] if *n == expected as i64)
    {
        bail!("invalid {name} embedding shape: {shape:?}");
    }
    if data.len() != expected || data.iter().any(|value| !value.is_finite()) {
        bail!("invalid {name} embedding: expected {expected} finite elements");
    }
    Ok(())
}

pub(crate) struct PaddedBatch {
    pub(crate) tokens: Vec<i64>,
    pub(crate) mask: Vec<i64>,
    pub(crate) type_ids: Vec<i64>,
    pub(crate) length: usize,
}

pub(crate) fn validate_text_batch_size(size: usize, kind: &str) -> Result<()> {
    if !(1..=MAX_TEXT_BATCH_SIZE).contains(&size) {
        return Err(InvalidRequest::new(format!(
            "input: provide between 1 and {MAX_TEXT_BATCH_SIZE} {kind} inputs; this request has {size}"
        ))
        .into());
    }
    Ok(())
}

pub(crate) fn prepare_padded_batch(
    ids: &[&[u32]],
    types: Option<&[&[u32]]>,
    pad: u32,
    limit: NonZeroUsize,
    policy: &BucketingPolicy,
) -> Result<PaddedBatch> {
    ensure!(!ids.is_empty(), "empty text batch");
    if let Some(types) = types {
        ensure!(types.len() == ids.len(), "mismatched token_type_ids batch");
    }
    let mut max_len = 0usize;
    for (index, input) in ids.iter().enumerate() {
        if input.is_empty() {
            return Err(InvalidRequest::new(format!(
                "input[{index}]: array tokens cannot be empty"
            ))
            .into());
        }
        if input.len() > limit.get() {
            return Err(InvalidRequest::new(format!(
                "input[{index}]: maximum input length is {} tokens; this input has {}",
                limit.get(),
                input.len()
            ))
            .into());
        }
        if let Some(types) = types {
            ensure!(
                types[index].len() == input.len(),
                "mismatched token_type_ids length at input[{index}]"
            );
        }
        max_len = max_len.max(input.len());
    }
    let max_input_len = NonZeroUsize::new(max_len).context("checked non-empty input")?;
    let length = policy.target_length(max_input_len, limit).get();
    let batch = ids.len();
    let mut tokens = vec![i64::from(pad); batch * length];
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
    Ok(PaddedBatch {
        tokens,
        mask,
        type_ids,
        length,
    })
}

pub(crate) fn load_text_encoder_contract(
    directory: &Path,
    options: &SessionOptions,
    graph_path: &Path,
    kind: &str,
) -> Result<(Graph, Tokenizer, u32, NonZeroUsize, bool)> {
    options.validate()?;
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
    let limit = NonZeroUsize::new(limit).context("text context length must be positive")?;
    ensure!(
        limit.get() <= i32::MAX as usize,
        "{kind} context length exceeds the supported range"
    );
    let mut tokenizer = Tokenizer::from_file(directory.join("tokenizer.json"))
        .map_err(|error| anyhow::anyhow!("load {kind} tokenizer: {error}"))?;
    tokenizer
        .id_to_token(pad)
        .context("pad token is absent from the vocabulary")?;
    tokenizer.with_padding(None);
    tokenizer
        .with_truncation(None)
        .map_err(|error| anyhow::anyhow!("configure {kind} tokenizer: {error}"))?;
    let graph = options.load(graph_path)?;
    let has = |name| graph.inputs().iter().any(|input| input.name() == name);
    ensure!(
        has("input_ids")
            && has("attention_mask")
            && graph.inputs().iter().all(|input| matches!(
                input.name(),
                "input_ids" | "attention_mask" | "token_type_ids"
            )),
        "unsupported {kind} graph input contract"
    );
    let has_token_type_ids = has("token_type_ids");
    Ok((graph, tokenizer, pad, limit, has_token_type_ids))
}

#[cfg(feature = "ane-scheduler")]
pub(crate) fn acquire_ane_slot(
    ane: Option<&AneCoord>,
    model_key: &str,
    resident_warm: bool,
) -> Option<AneSlotLease> {
    use skippy_ane_scheduler::ane_scheduler::{
        AneAssignment, AneCostUnits, AneModelKey, AnePriority, AneRequest, AneWorkload,
    };
    let coord = ane?;
    let request = AneRequest::new(AneModelKey::from_name(model_key), AneWorkload::CoreMlGraph)
        .with_priority(AnePriority::Interactive)
        .with_units(AneCostUnits::ONE)
        .with_exclusive_model(true)
        .with_cpu_fallback(false)
        .with_resident_warm(resident_warm);
    match coord.scheduler().schedule_blocking(request, None).ok()? {
        AneAssignment::Ane(grant) => Some(AneSlotLease(grant)),
        AneAssignment::CpuFallback => None,
    }
}

#[cfg(not(feature = "ane-scheduler"))]
pub(crate) fn acquire_ane_slot(
    _ane: Option<&AneCoord>,
    _model_key: &str,
    _resident_warm: bool,
) -> Option<AneSlotLease> {
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn embedding_output_requires_one_vector_not_just_matching_element_count() {
        let values = [0.0; 4];
        for shape in [&[4][..], &[1, 4][..]] {
            assert!(validate_vector(shape, &values, "embedding", 4).is_ok());
        }
        for shape in [&[2, 2][..], &[1, 1, 4][..], &[4, 1][..]] {
            assert!(validate_vector(shape, &values, "embedding", 4).is_err());
        }
        assert!(validate_vector(&[4], &[f32::NAN; 4], "embedding", 4).is_err());
        assert!(validate_vector(&[4], &[0.0; 3], "embedding", 4).is_err());
    }

    #[test]
    fn depth_graph_names_track_the_published_export() {
        let root = Path::new("/models/depth");
        assert_eq!(
            depth_graph(root, Variant::Fp32),
            root.join("onnx/model.onnx")
        );
        assert_eq!(
            depth_graph(root, Variant::Int8),
            root.join("onnx/model_quantized.onnx")
        );
        // The loader derives the external-data sibling from this name, so the
        // pair has to agree with what the graph references internally.
        let data = depth_graph(root, Variant::Int8).with_file_name("model_quantized.onnx_data");
        assert_eq!(data, root.join("onnx/model_quantized.onnx_data"));
        // Models that do follow the convention are unaffected.
        assert_eq!(
            graph(root, "vision_model", Variant::Int8),
            root.join("onnx/vision_model_int8.onnx")
        );
    }

    #[test]
    fn sequence_buckets_validation_and_selection() {
        assert!(SequenceBuckets::from_lengths(&[]).is_err());
        assert!(SequenceBuckets::from_lengths(&[0, 64]).is_err());
        assert!(SequenceBuckets::from_lengths(&[128, 64]).is_err());
        assert!(SequenceBuckets::from_lengths(&[64, 64]).is_err());

        let buckets = SequenceBuckets::default();
        let limit = NonZeroUsize::new(512).unwrap();
        let tight_limit = NonZeroUsize::new(220).unwrap();
        let high_limit = NonZeroUsize::new(1024).unwrap();
        for (input_len, cap, expected) in [
            (1, limit, 64),
            (64, limit, 64),
            (65, limit, 128),
            (200, tight_limit, 220),
            (600, high_limit, 600),
        ] {
            let selected = buckets.select_for(NonZeroUsize::new(input_len).unwrap(), cap);
            assert_eq!(selected.get(), expected);
        }
        assert_eq!(
            BucketingPolicy::Dynamic
                .target_length(NonZeroUsize::new(37).unwrap(), limit)
                .get(),
            37
        );
    }

    #[test]
    fn prepare_padded_batch_pads_ids_zeroes_mask_and_rejects_oversize() {
        let policy = BucketingPolicy::Static(SequenceBuckets::from_lengths(&[4, 8]).unwrap());
        let limit = NonZeroUsize::new(6).unwrap();
        let a: &[u32] = &[10, 11];
        let b: &[u32] = &[20, 21, 22, 23, 24];
        let types_a: &[u32] = &[0, 0];
        let types_b: &[u32] = &[0, 0, 1, 1, 1];
        let batch =
            prepare_padded_batch(&[a, b], Some(&[types_a, types_b]), 99, limit, &policy).unwrap();
        // Smallest bucket >= 5 is 8, clamped to limit 6.
        assert_eq!(batch.length, 6);
        assert_eq!(
            batch.tokens,
            vec![10, 11, 99, 99, 99, 99, 20, 21, 22, 23, 24, 99]
        );
        assert_eq!(batch.mask, vec![1, 1, 0, 0, 0, 0, 1, 1, 1, 1, 1, 0]);
        assert_eq!(batch.type_ids, vec![0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 0]);

        let too_long: &[u32] = &[1, 2, 3, 4, 5, 6, 7];
        assert!(prepare_padded_batch(&[too_long], None, 99, limit, &policy).is_err());
        assert!(prepare_padded_batch(&[&[]], None, 99, limit, &policy).is_err());
    }
}
