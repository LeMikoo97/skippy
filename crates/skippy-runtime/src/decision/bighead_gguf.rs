//! Loads a trained BigHead pointer head embedded in a model GGUF.
//!
//! The head ships inside the model file: fp32 tensors `bighead.norm.weight`,
//! `bighead.norm.bias`, `bighead.q.weight`, `bighead.k.weight` (torch Linear
//! `[out][in]`), optional `bighead.q.bias`/`bighead.k.bias` for a
//! torch-default `nn.Linear` head, plus `bighead.*` metadata (schema version,
//! hidden size, pointer dimension, per-kind temperatures). This module reads
//! that head through skippy-model's existing GGUF catalog reader — no second
//! parser.
//!
//! Presence rule: a GGUF with NO `bighead.*` keys at all is an ordinary model
//! and yields `Ok(None)`, leaving every other backend unaffected. A GGUF with
//! SOME `bighead.*` keys but an incomplete head (missing required metadata or
//! tensors, wrong dtype or shape) is a hard error: a partially written head
//! must never silently disable the backend and fall through to a logit
//! readout with different probability semantics.

use std::collections::BTreeMap;
use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::Path;

use anyhow::{Context, Result, ensure};
use serde_json::Value;
use skippy_model::gguf_catalog::{
    GgufCatalog, GgufTensor, read_gguf_catalog, read_gguf_metadata_catalog,
    read_gguf_tensor_catalog_keys,
};

use super::bighead::{
    BigHeadConfig, BigHeadWeights, CALIBRATED_SCORE_READOUT_SCHEMA_VERSION,
    CHOICE_READOUT_SCHEMA_VERSION, SCORE_READOUT_SCHEMA_VERSION,
};
use super::bighead_choice::{ChoiceReadout, SLOT_COUNT};
use super::bighead_score::{ScoreReadout, ScoreTable};
use super::bighead_serve::BigHeadModel;

/// GGML type id for fp32 payloads; the head trains and serves in f32.
const GGML_TYPE_F32: u32 = 0;
const BIGHEAD_PREFIX: &str = "bighead.";
const METADATA_ONLY_KEY: &str = "skippy.package.metadata_only";

/// Reads the embedded BigHead, if any, from a model GGUF.
///
/// `Ok(None)` when the file carries no `bighead.*` metadata or tensors.
/// Errors when it carries some but the head is incomplete or malformed.
pub fn load_bighead_from_gguf(path: &Path) -> Result<Option<(BigHeadConfig, BigHeadWeights)>> {
    load_bighead_from_gguf_parts(&[path])
}

/// Reads BigHead metadata from the primary GGUF and head tensors from all ordered parts.
pub fn load_bighead_from_gguf_parts(
    paths: &[impl AsRef<Path>],
) -> Result<Option<(BigHeadConfig, BigHeadWeights)>> {
    Ok(read_bighead(paths)?.map(|artifact| (artifact.config, artifact.weights)))
}

struct BigHeadArtifact {
    config: BigHeadConfig,
    weights: BigHeadWeights,
    score_readout: Option<ScoreReadout>,
    choice_readout: Option<ChoiceReadout>,
}

fn read_bighead(paths: &[impl AsRef<Path>]) -> Result<Option<BigHeadArtifact>> {
    let Some(catalog) = read_head_catalog(paths)? else {
        return Ok(None);
    };
    let config = read_config(&catalog)?;
    config
        .validate()
        .context("validate BigHead metadata in model GGUF")?;
    let weights = read_weights(&catalog, &config)?;
    weights
        .validate(&config)
        .context("validate BigHead tensor shapes in model GGUF")?;
    let score_readout = read_score_readout(&catalog, &config)?;
    let choice_readout = read_choice_readout(&catalog, &config)?;
    Ok(Some(BigHeadArtifact {
        config,
        weights,
        score_readout,
        choice_readout,
    }))
}

/// The decision-dispatch seam for model load: a GGUF carrying a BigHead
/// registers the trained-pointer-head backend, reporting
/// [`BigHeadModel::SEMANTICS`]; an ordinary GGUF yields `None` and the
/// existing causal/laya/diffusion dispatch continues unchanged.
///
/// The returned model has no hidden-state provider yet; it is attached at
/// serve time over the llama context (see [`super::bighead_hidden`]), and
/// `decide` fails closed until then.
pub fn load_bighead_backend(path: &Path) -> Result<Option<BigHeadModel>> {
    load_bighead_backend_from_parts(&[path])
}

pub(crate) fn load_bighead_backend_from_parts(
    paths: &[impl AsRef<Path>],
) -> Result<Option<BigHeadModel>> {
    Ok(read_bighead(paths)?.map(|artifact| {
        let model = BigHeadModel::new(artifact.config, artifact.weights);
        let model = match artifact.score_readout {
            Some(readout) => model.with_score_readout(readout),
            None => model,
        };
        match artifact.choice_readout {
            Some(readout) => model.with_choice_readout(readout),
            None => model,
        }
    }))
}

struct TensorSource<'a> {
    path: &'a Path,
    artifact_bytes: u64,
    tensor: GgufTensor,
}

#[derive(Default)]
struct BigHeadCatalog<'a> {
    metadata: BTreeMap<String, Value>,
    tensors: BTreeMap<String, TensorSource<'a>>,
}

impl<'a> BigHeadCatalog<'a> {
    fn add_tensors(&mut self, path: &'a Path, catalog: GgufCatalog) -> Result<()> {
        for tensor in catalog
            .tensors
            .into_iter()
            .filter(|tensor| tensor.name.starts_with(BIGHEAD_PREFIX))
        {
            if let Some(previous) = self.tensors.insert(
                tensor.name.clone(),
                TensorSource {
                    path,
                    artifact_bytes: catalog.artifact_bytes,
                    tensor,
                },
            ) {
                anyhow::bail!(
                    "duplicate BigHead tensor {} in {} and {}",
                    previous.tensor.name,
                    previous.path.display(),
                    path.display(),
                );
            }
        }
        Ok(())
    }
}

fn read_head_catalog(paths: &[impl AsRef<Path>]) -> Result<Option<BigHeadCatalog<'_>>> {
    let (primary, extra_parts) = paths.split_first().context("no GGUF model parts")?;
    let mut head = BigHeadCatalog::default();
    if let Some(mut catalog) = read_catalog(primary.as_ref(), !extra_parts.is_empty())? {
        catalog
            .metadata
            .retain(|key, _| key.starts_with(BIGHEAD_PREFIX));
        head.metadata = std::mem::take(&mut catalog.metadata);
        head.add_tensors(primary.as_ref(), catalog)?;
    }

    // The first GGUF owns model metadata; later parts contribute tensor payloads.
    let mut has_extra_head_metadata = false;
    for part in extra_parts {
        let path = part.as_ref();
        let (catalog, keys) = read_gguf_tensor_catalog_keys(path)
            .with_context(|| format!("read GGUF part for BigHead head in {}", path.display()))?;
        has_extra_head_metadata |= keys.iter().any(|key| key.starts_with(BIGHEAD_PREFIX));
        head.add_tensors(path, catalog)?;
    }

    let has_head = !head.metadata.is_empty() || !head.tensors.is_empty() || has_extra_head_metadata;
    Ok(has_head.then_some(head))
}

/// The full catalog, or `None` for an ordinary model whose metadata the full
/// reader cannot represent.
///
/// The native loader accepts a GGUF holding a non-finite float among its
/// metadata values, which [`serde_json::Value`] cannot carry. Such a file must
/// stay loadable when no head is in it, so presence is decided from the keys
/// and tensor names that still parse; a head behind unreadable metadata fails
/// closed instead of being skipped.
fn read_catalog(path: &Path, allow_metadata_carrier: bool) -> Result<Option<GgufCatalog>> {
    let strict = read_gguf_catalog(path)
        .or_else(|error| {
            if allow_metadata_carrier {
                read_gguf_metadata_catalog(path)
                    .ok()
                    .filter(is_metadata_only)
                    .ok_or(error)
            } else {
                Err(error)
            }
        })
        .with_context(|| format!("read GGUF catalog for BigHead head in {}", path.display()));
    match strict {
        Ok(mut catalog) => {
            // Ordered loading uses the carrier for metadata and obtains every tensor from
            // the payload parts. Its descriptors can have offsets at or beyond EOF.
            if allow_metadata_carrier && is_metadata_only(&catalog) {
                catalog.tensors.clear();
            }
            Ok(Some(catalog))
        }
        Err(strict) => {
            let (lenient, keys) =
                read_gguf_tensor_catalog_keys(path).with_context(|| format!("{strict:#}"))?;
            let carries = keys.iter().any(|key| key.starts_with(BIGHEAD_PREFIX))
                || lenient
                    .tensors
                    .iter()
                    .any(|tensor| tensor.name.starts_with(BIGHEAD_PREFIX));
            if carries {
                return Err(strict);
            }
            Ok(None)
        }
    }
}

fn is_metadata_only(catalog: &GgufCatalog) -> bool {
    catalog.metadata.get(METADATA_ONLY_KEY) == Some(&Value::Bool(true))
}

fn read_config(catalog: &BigHeadCatalog<'_>) -> Result<BigHeadConfig> {
    let metadata = &catalog.metadata;
    let hidden_size = required_usize(metadata, "bighead.hidden_size")?;
    let pointer_dim = required_usize(metadata, "bighead.pointer_dim")?;
    let schema_version = match metadata.get("bighead.schema_version") {
        Some(value) => Some(
            value
                .as_u64()
                .map(|version| version.to_string())
                .context("bighead.schema_version must be an integer")?,
        ),
        None => None,
    };
    let lora_required = metadata
        .get("bighead.lora_required")
        .map(|value| {
            value
                .as_bool()
                .context("bighead.lora_required must be a boolean")
        })
        .transpose()?
        .unwrap_or(false);
    let mut kinds = BTreeMap::new();
    for (key, value) in metadata {
        if let Some(kind) = key.strip_prefix("bighead.kind.") {
            let temperature = value.as_f64().with_context(|| {
                format!("bighead temperature for kind {kind:?} must be a float")
            })?;
            kinds.insert(kind.to_string(), temperature);
        }
    }
    Ok(BigHeadConfig {
        schema_version,
        hidden_size,
        pointer_dim,
        lora_required,
        kinds,
    })
}

fn read_score_readout(
    catalog: &BigHeadCatalog<'_>,
    config: &BigHeadConfig,
) -> Result<Option<ScoreReadout>> {
    let prefix = "bighead.score.";
    let schema = config.schema_version.as_deref();
    if !matches!(
        schema,
        Some(
            SCORE_READOUT_SCHEMA_VERSION
                | CALIBRATED_SCORE_READOUT_SCHEMA_VERSION
                | CHOICE_READOUT_SCHEMA_VERSION
        )
    ) {
        ensure!(
            !catalog.metadata.keys().any(|key| key.starts_with(prefix))
                && !catalog.tensors.keys().any(|name| name.starts_with(prefix)),
            "BigHead score route data requires schema 6, 7 or 8"
        );
        return Ok(None);
    }
    let number = |key: &str| -> Result<f64> {
        let key = format!("{prefix}{key}");
        catalog
            .metadata
            .get(&key)
            .and_then(Value::as_f64)
            .filter(|v| v.is_finite())
            .with_context(|| format!("{key} must be a finite number"))
    };
    let positive = |key: &str| -> Result<f64> {
        let value = number(key)?;
        ensure!(value > 0.0, "BigHead {prefix}{key} must be positive");
        Ok(value)
    };
    let table = |kind: &str, widths: &[usize]| -> Result<ScoreTable> {
        let mut weights = BTreeMap::new();
        for &width in widths {
            let name = format!("{prefix}{kind}.width_{width}.weight");
            let values =
                read_f32_tensor(catalog, &name, &[width as u64, config.hidden_size as u64])?;
            ensure!(
                values.iter().all(|v| v.is_finite()),
                "{name} must be finite"
            );
            weights.insert(width, values);
        }
        Ok(ScoreTable {
            weights,
            pointer_gain: positive(&format!("{kind}.pointer_logit_multiplier"))?,
            temperature: positive(&format!("{kind}.temperature"))?,
        })
    };
    const QA_POST_TEMPERATURE: &str = "pointwise.width_four_qa_post_temperature";
    let qa_post_temperature = if matches!(
        schema,
        Some(CALIBRATED_SCORE_READOUT_SCHEMA_VERSION | CHOICE_READOUT_SCHEMA_VERSION)
    ) {
        positive(QA_POST_TEMPERATURE)?
    } else {
        ensure!(
            !catalog
                .metadata
                .contains_key(&format!("{prefix}{QA_POST_TEMPERATURE}")),
            "BigHead width-four QA post temperature requires schema 7 or 8"
        );
        1.0
    };
    let readout = ScoreReadout {
        pairwise: table("pairwise", &[5, 7])?,
        pointwise: table("pointwise", &[4, 5, 7])?,
        grade_temperature: positive("pointwise.generic_grade_temperature")?,
        qa_temperature: positive("pointwise.width_four_qa_temperature")?,
        qa_post_temperature,
        confidence_intercept: number("pointwise.confidence_intercept")?,
        confidence_slope: number("pointwise.confidence_slope")?,
    };
    for (prior, post) in [
        (readout.grade_temperature, 1.0),
        (readout.qa_temperature, readout.qa_post_temperature),
    ] {
        let initial = readout.pointwise.temperature * prior;
        ensure!(
            initial.is_finite() && initial > 0.0,
            "BigHead pointwise initial temperature must be positive and finite"
        );
        for bound in [-1.0, 1.0] {
            let temperature = initial
                * (readout.confidence_intercept + bound * readout.confidence_slope).exp()
                * post;
            ensure!(
                temperature.is_finite() && temperature > 0.0,
                "BigHead pointwise effective temperature must stay positive and finite"
            );
        }
    }
    Ok(Some(readout))
}

fn read_choice_readout(
    catalog: &BigHeadCatalog<'_>,
    config: &BigHeadConfig,
) -> Result<Option<ChoiceReadout>> {
    let prefix = "bighead.choice.";
    if config.schema_version.as_deref() != Some(CHOICE_READOUT_SCHEMA_VERSION) {
        ensure!(
            !catalog.metadata.keys().any(|key| key.starts_with(prefix))
                && !catalog.tensors.keys().any(|name| name.starts_with(prefix)),
            "BigHead choice route data requires schema 8"
        );
        return Ok(None);
    }
    ensure!(
        config.hidden_size == 2048
            && config.temperature("choice").is_finite()
            && config.temperature("choice") > 0.0,
        "BigHead choice requires the pinned hidden width and a finite positive pointer temperature"
    );
    let number = |suffix: &str| -> Result<f64> {
        let key = format!("{prefix}{suffix}");
        catalog
            .metadata
            .get(&key)
            .and_then(Value::as_f64)
            .filter(|value| value.is_finite())
            .with_context(|| format!("{key} must be finite"))
    };
    let coefficients = |suffix: &str| -> Result<Vec<f64>> {
        let length = if suffix == "trust" { 5 } else { 4 };
        (0..length)
            .map(|i| number(&format!("{suffix}.{i}")))
            .collect()
    };
    let qwen_temperature = number("qwen_temperature")?;
    let uniform_mass = number("uniform_mass")?;
    ensure!(
        qwen_temperature > 0.0 && (0.0..1.0).contains(&uniform_mass),
        "BigHead choice calibration has an invalid temperature or uniform mass"
    );
    let weights = read_f32_tensor(
        catalog,
        "bighead.choice.token_rows",
        &[SLOT_COUNT as u64, config.hidden_size as u64],
    )?;
    ensure!(
        weights.iter().all(|v| v.is_finite()),
        "BigHead choice token rows must be finite"
    );
    Ok(Some(ChoiceReadout {
        weights,
        qwen_temperature,
        trust: coefficients("trust")?
            .try_into()
            .expect("five trust coefficients"),
        calibration: coefficients("calibration")?
            .try_into()
            .expect("four calibration coefficients"),
        uniform_mass,
    }))
}

fn required_usize(metadata: &BTreeMap<String, Value>, key: &str) -> Result<usize> {
    let value = metadata
        .get(key)
        .with_context(|| format!("model GGUF carries bighead.* keys but is missing {key}"))?;
    usize::try_from(
        value
            .as_u64()
            .with_context(|| format!("{key} must be a non-negative integer"))?,
    )
    .context("{key} exceeds usize")
}

fn read_weights(catalog: &BigHeadCatalog<'_>, cfg: &BigHeadConfig) -> Result<BigHeadWeights> {
    let h = cfg.hidden_size as u64;
    let d = cfg.pointer_dim as u64;
    let mut weights = BigHeadWeights {
        norm_weight: read_f32_tensor(catalog, "bighead.norm.weight", &[h])?,
        norm_bias: read_f32_tensor(catalog, "bighead.norm.bias", &[h])?,
        q: read_f32_tensor(catalog, "bighead.q.weight", &[d, h])?,
        k: read_f32_tensor(catalog, "bighead.k.weight", &[d, h])?,
        q_bias: None,
        k_bias: None,
    };
    // Projection biases are required only when the head was packaged with a
    // torch-default nn.Linear; a bias=False head ships without them.
    if catalog.tensors.contains_key("bighead.q.bias")
        || catalog.tensors.contains_key("bighead.k.bias")
    {
        weights.q_bias = Some(read_f32_tensor(catalog, "bighead.q.bias", &[d])?);
        weights.k_bias = Some(read_f32_tensor(catalog, "bighead.k.bias", &[d])?);
    }
    // A NaN or infinity in any pointer tensor survives decoding and the shape
    // check, and would turn every score it touches into a NaN probability.
    for (name, values) in [
        ("bighead.norm.weight", weights.norm_weight.as_slice()),
        ("bighead.norm.bias", weights.norm_bias.as_slice()),
        ("bighead.q.weight", weights.q.as_slice()),
        ("bighead.k.weight", weights.k.as_slice()),
        (
            "bighead.q.bias",
            weights.q_bias.as_deref().unwrap_or_default(),
        ),
        (
            "bighead.k.bias",
            weights.k_bias.as_deref().unwrap_or_default(),
        ),
    ] {
        ensure!(
            values.iter().all(|v| v.is_finite()),
            "bighead tensor {name} must be finite"
        );
    }
    Ok(weights)
}

/// Reads one fp32 tensor payload from the artifact. The catalog reader parses
/// the GGUF structure and resolves absolute payload offsets; the bytes
/// themselves are read here, once, per tensor the head needs.
fn read_f32_tensor(catalog: &BigHeadCatalog<'_>, name: &str, dims: &[u64]) -> Result<Vec<f32>> {
    let source = catalog.tensors.get(name).with_context(|| {
        format!("model GGUF carries bighead.* keys but is missing tensor {name}")
    })?;
    let tensor = &source.tensor;
    ensure!(
        tensor.ggml_type == GGML_TYPE_F32,
        "bighead tensor {name} must be fp32 (ggml type {GGML_TYPE_F32}), got type {}",
        tensor.ggml_type
    );
    ensure!(
        tensor.dimensions == dims,
        "bighead tensor {name} has dimensions {:?}, expected {dims:?} (torch Linear [out][in])",
        tensor.dimensions
    );
    let elements: u64 = dims
        .iter()
        .try_fold(1_u64, |acc, &dim| acc.checked_mul(dim))
        .with_context(|| format!("bighead tensor {name} element count overflows"))?;
    let byte_len: usize = elements
        .checked_mul(4)
        .and_then(|len| usize::try_from(len).ok())
        .context("bighead tensor {name} byte length exceeds usize")?;
    let end = tensor
        .data_offset
        .checked_add(byte_len as u64)
        .context("bighead tensor {name} payload offset overflow")?;
    ensure!(
        end <= source.artifact_bytes,
        "bighead tensor {name} payload extends past the artifact"
    );
    let mut file = File::open(source.path)
        .with_context(|| format!("open GGUF artifact {}", source.path.display()))?;
    file.seek(SeekFrom::Start(tensor.data_offset))
        .with_context(|| format!("seek to bighead tensor {name}"))?;
    let mut bytes = vec![0_u8; byte_len];
    file.read_exact(&mut bytes)
        .with_context(|| format!("read bighead tensor {name} payload"))?;
    let (chunks, tail) = bytes.as_chunks::<4>();
    assert!(
        tail.is_empty(),
        "GGUF fp32 tensor payload is not a multiple of four bytes"
    );
    Ok(chunks.iter().map(|c| f32::from_le_bytes(*c)).collect())
}

#[cfg(test)]
mod tests {
    use std::fs;
    use std::path::PathBuf;

    use super::*;

    const GGUF_TYPE_FLOAT32: u32 = 6;
    const GGUF_TYPE_UINT32: u32 = 4;

    struct TensorSpec {
        name: &'static str,
        dims: Vec<u64>,
        values: Vec<f32>,
    }

    /// Builds a synthetic GGUF on disk, following the byte-layout pattern of
    /// skippy-model's gguf_catalog tests: header, metadata, tensor table,
    /// alignment padding, then fp32 payloads at aligned offsets.
    fn write_gguf(metadata: &[(&str, u32, Vec<u8>)], tensors: &[TensorSpec]) -> PathBuf {
        let mut bytes = Vec::new();
        bytes.extend_from_slice(b"GGUF");
        bytes.extend_from_slice(&3_u32.to_le_bytes());
        bytes.extend_from_slice(&(tensors.len() as u64).to_le_bytes());
        bytes.extend_from_slice(&(metadata.len() as u64).to_le_bytes());
        for (key, value_type, payload) in metadata {
            write_string(&mut bytes, key);
            bytes.extend_from_slice(&value_type.to_le_bytes());
            bytes.extend_from_slice(payload);
        }
        // Reserve the tensor table; payload offsets are relative to the
        // aligned data start, so write the table with placeholder offsets and
        // patch them after the table size is known.
        let table_start = bytes.len();
        for spec in tensors {
            write_string(&mut bytes, spec.name);
            bytes.extend_from_slice(&(spec.dims.len() as u32).to_le_bytes());
            for dim in &spec.dims {
                bytes.extend_from_slice(&dim.to_le_bytes());
            }
            bytes.extend_from_slice(&GGML_TYPE_F32.to_le_bytes());
            bytes.extend_from_slice(&0_u64.to_le_bytes()); // offset placeholder
        }
        let entry_offset = |index: usize| {
            table_start
                + tensors[..index]
                    .iter()
                    .map(|prior| 8 + prior.name.len() + 4 + 8 * prior.dims.len() + 4 + 8)
                    .sum::<usize>()
                + 8
                + tensors[index].name.len()
                + 4
                + 8 * tensors[index].dims.len()
                + 4
        };
        while !bytes.len().is_multiple_of(32) {
            bytes.push(0);
        }
        let data_start = bytes.len() as u64;
        for (index, spec) in tensors.iter().enumerate() {
            let offset = u64::try_from(bytes.len()).unwrap() - data_start;
            bytes[entry_offset(index)..entry_offset(index) + 8]
                .copy_from_slice(&offset.to_le_bytes());
            for value in &spec.values {
                bytes.extend_from_slice(&value.to_le_bytes());
            }
            while !bytes.len().is_multiple_of(32) {
                bytes.push(0);
            }
        }
        let path = temp_path();
        fs::write(&path, bytes).unwrap();
        path
    }

    fn kv_u32(key: &str, value: u32) -> (&str, u32, Vec<u8>) {
        (
            Box::leak(key.to_string().into_boxed_str()),
            GGUF_TYPE_UINT32,
            value.to_le_bytes().to_vec(),
        )
    }

    fn kv_f32(key: &str, value: f32) -> (&str, u32, Vec<u8>) {
        (
            Box::leak(key.to_string().into_boxed_str()),
            GGUF_TYPE_FLOAT32,
            value.to_le_bytes().to_vec(),
        )
    }

    fn kv_u64(key: &str, value: u64) -> (&str, u32, Vec<u8>) {
        (
            Box::leak(key.to_string().into_boxed_str()),
            10,
            value.to_le_bytes().to_vec(),
        )
    }

    fn kv_bool(key: &str, value: bool) -> (&str, u32, Vec<u8>) {
        (
            Box::leak(key.to_string().into_boxed_str()),
            7,
            vec![u8::from(value)],
        )
    }

    fn write_string(bytes: &mut Vec<u8>, value: &str) {
        bytes.extend_from_slice(&(value.len() as u64).to_le_bytes());
        bytes.extend_from_slice(value.as_bytes());
    }

    fn temp_path() -> PathBuf {
        // Nanoseconds alone collide when parallel tests call this in the same
        // tick (one test then deletes another's fixture); the atomic counter
        // makes every fixture path unique.
        static SEQ: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        let unique = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let seq = SEQ.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        std::env::temp_dir().join(format!("skippy-bighead-gguf-{unique}-{seq}.gguf"))
    }

    /// A complete head: h=4, d=2, both projection biases packaged.
    type MetadataSpec = Vec<(&'static str, u32, Vec<u8>)>;

    fn head_specs() -> (MetadataSpec, Vec<TensorSpec>) {
        let metadata = vec![
            kv_u32("bighead.schema_version", 1),
            kv_u32("bighead.hidden_size", 4),
            kv_u32("bighead.pointer_dim", 2),
            kv_bool("bighead.lora_required", true),
            kv_f32("bighead.kind.noul", 0.9),
            kv_f32("bighead.kind.choice", 1.1),
        ];
        let tensors = vec![
            TensorSpec {
                name: "bighead.norm.weight",
                dims: vec![4],
                values: vec![1.0, 1.1, 1.2, 1.3],
            },
            TensorSpec {
                name: "bighead.norm.bias",
                dims: vec![4],
                values: vec![0.1, 0.2, 0.3, 0.4],
            },
            TensorSpec {
                name: "bighead.q.weight",
                dims: vec![2, 4],
                values: vec![0.0, 8.0, 1.0, 9.0, 2.0, 10.0, 3.0, 11.0],
            },
            TensorSpec {
                name: "bighead.k.weight",
                dims: vec![2, 4],
                values: vec![4.0, 12.0, 5.0, 13.0, 6.0, 14.0, 7.0, 15.0],
            },
            TensorSpec {
                name: "bighead.q.bias",
                dims: vec![2],
                values: vec![0.5, 0.6],
            },
            TensorSpec {
                name: "bighead.k.bias",
                dims: vec![2],
                values: vec![0.7, 0.8],
            },
        ];
        (metadata, tensors)
    }

    #[test]
    fn round_trips_head_from_gguf() {
        let (metadata, tensors) = head_specs();
        let path = write_gguf(&metadata, &tensors);
        let (config, weights) = load_bighead_from_gguf(&path).unwrap().unwrap();
        assert_eq!(config.schema_version.as_deref(), Some("1"));
        assert_eq!(config.hidden_size, 4);
        assert_eq!(config.pointer_dim, 2);
        assert!(config.lora_required);
        assert_eq!(config.kinds.len(), 2);
        assert!((config.kinds["noul"] - 0.9).abs() < 1e-6);
        assert!((config.kinds["choice"] - 1.1).abs() < 1e-6);
        assert_eq!(weights.norm_weight, vec![1.0, 1.1, 1.2, 1.3]);
        assert_eq!(weights.norm_bias, vec![0.1, 0.2, 0.3, 0.4]);
        assert_eq!(weights.q, vec![0.0, 8.0, 1.0, 9.0, 2.0, 10.0, 3.0, 11.0]);
        assert_eq!(weights.k, vec![4.0, 12.0, 5.0, 13.0, 6.0, 14.0, 7.0, 15.0]);
        assert_eq!(weights.q_bias.as_deref(), Some(&[0.5, 0.6][..]));
        assert_eq!(weights.k_bias.as_deref(), Some(&[0.7, 0.8][..]));
        fs::remove_file(path).unwrap();
    }

    #[test]
    fn reads_head_tensors_from_later_gguf_parts() {
        let (metadata, tensors) = head_specs();
        let parts = [
            write_gguf(&metadata, &[]),
            write_gguf(&[], &tensors[..3]),
            write_gguf(&[], &tensors[3..]),
        ];
        let result = load_bighead_from_gguf_parts(&parts);
        for part in parts {
            fs::remove_file(part).unwrap();
        }
        let (config, weights) = result.unwrap().unwrap();
        assert!(config.lora_required);
        assert_eq!(weights.norm_weight, tensors[0].values);
        assert_eq!(weights.q, tensors[2].values);
        assert_eq!(weights.k, tensors[3].values);
        assert_eq!(weights.k_bias.as_ref(), Some(&tensors[5].values));
    }

    #[test]
    fn reads_head_payloads_instead_of_metadata_carrier_descriptors() {
        let (mut metadata, tensors) = head_specs();
        metadata.push(kv_bool(METADATA_ONLY_KEY, true));
        let primary = write_gguf(&metadata, &tensors);
        let data_start = read_gguf_metadata_catalog(&primary).unwrap().data_start;
        File::options()
            .write(true)
            .open(&primary)
            .unwrap()
            .set_len(data_start)
            .unwrap();
        let payload = write_gguf(&[], &tensors);
        let result = load_bighead_from_gguf_parts(&[&primary, &payload]);
        fs::remove_file(primary).unwrap();
        fs::remove_file(payload).unwrap();
        let (config, weights) = result.unwrap().unwrap();
        assert!(config.lora_required);
        assert_eq!(weights.q, tensors[2].values);
        assert_eq!(weights.k, tensors[3].values);
    }

    #[test]
    fn bias_free_head_loads_without_biases() {
        let (metadata, mut tensors) = head_specs();
        tensors.retain(|spec| spec.name != "bighead.q.bias" && spec.name != "bighead.k.bias");
        let path = write_gguf(&metadata, &tensors);
        let (_, weights) = load_bighead_from_gguf(&path).unwrap().unwrap();
        assert_eq!(weights.q_bias, None);
        assert_eq!(weights.k_bias, None);
        fs::remove_file(path).unwrap();
    }

    #[test]
    fn ordinary_model_without_bighead_keys_loads_none() {
        let metadata = vec![kv_u32("general.alignment", 32)];
        let tensors = vec![TensorSpec {
            name: "blk.0.attn_q.weight",
            dims: vec![2, 2],
            values: vec![1.0, 2.0, 3.0, 4.0],
        }];
        let path = write_gguf(&metadata, &tensors);
        assert!(load_bighead_from_gguf(&path).unwrap().is_none());
        assert!(load_bighead_backend(&path).unwrap().is_none());
        fs::remove_file(path).unwrap();
    }

    #[test]
    fn partial_head_is_a_hard_error_not_silence() {
        // Only one tensor and no metadata: the file claims a head it does not have.
        let metadata = vec![kv_u32("general.alignment", 32)];
        let tensors = vec![TensorSpec {
            name: "bighead.norm.weight",
            dims: vec![4],
            values: vec![1.0; 4],
        }];
        let path = write_gguf(&metadata, &tensors);
        let error = load_bighead_from_gguf(&path).unwrap_err();
        let message = format!("{error:#}");
        assert!(
            message.contains("bighead.hidden_size"),
            "error should name the missing metadata: {message}"
        );
        fs::remove_file(path).unwrap();

        // Metadata but a missing tensor is equally hard.
        let (metadata, mut tensors) = head_specs();
        tensors.retain(|spec| spec.name != "bighead.k.weight");
        let path = write_gguf(&metadata, &tensors);
        let error = load_bighead_from_gguf(&path).unwrap_err();
        let message = format!("{error:#}");
        assert!(
            message.contains("bighead.k.weight"),
            "error should name the missing tensor: {message}"
        );
        fs::remove_file(path).unwrap();
    }

    #[test]
    fn width_four_post_temperature_is_required_only_for_schema_seven() {
        let (mut metadata, tensors) = head_specs();
        metadata[0] = kv_u32("bighead.schema_version", 7);
        let path = write_gguf(&metadata, &tensors);
        let error = load_bighead_from_gguf(&path).unwrap_err();
        fs::remove_file(path).unwrap();
        assert!(format!("{error:#}").contains("width_four_qa_post_temperature"));

        metadata[0] = kv_u32("bighead.schema_version", 6);
        metadata.push(kv_f32(
            "bighead.score.pointwise.width_four_qa_post_temperature",
            1.5,
        ));
        let path = write_gguf(&metadata, &tensors);
        let error = load_bighead_from_gguf(&path).unwrap_err();
        fs::remove_file(path).unwrap();
        assert!(format!("{error:#}").contains("requires schema 7"));
    }

    #[test]
    fn non_finite_pointer_weights_fail_at_load() {
        for (name, index) in [
            ("bighead.q.weight", 3),
            ("bighead.norm.bias", 1),
            ("bighead.k.bias", 0),
        ] {
            let (metadata, mut tensors) = head_specs();
            tensors
                .iter_mut()
                .find(|spec| spec.name == name)
                .unwrap()
                .values[index] = f32::NAN;
            let path = write_gguf(&metadata, &tensors);
            let error = format!("{:#}", load_bighead_from_gguf(&path).unwrap_err());
            fs::remove_file(path).unwrap();
            assert!(
                error.contains(&format!("{name} must be finite")),
                "{name}: {error}"
            );
        }
    }

    /// The native loader accepts a model holding a metadata value no JSON value
    /// can carry. Such a file stays an ordinary model, while a head behind
    /// such a value still fails closed.
    #[test]
    fn unreadable_metadata_keeps_an_ordinary_model_and_still_exposes_a_head() {
        let metadata = vec![
            kv_u32("general.alignment", 32),
            kv_f32("model.gate_lower_bound", f32::NEG_INFINITY),
        ];
        let tensors = vec![TensorSpec {
            name: "blk.0.attn_q.weight",
            dims: vec![2, 2],
            values: vec![1.0; 4],
        }];
        let path = write_gguf(&metadata, &tensors);
        assert!(load_bighead_backend(&path).unwrap().is_none());
        let mut with_head = metadata;
        with_head.push(kv_u64("bighead.hidden_size", 1 << 40));
        with_head.push(kv_u64("bighead.pointer_dim", 1 << 40));
        let path = write_gguf(&with_head, &tensors);
        let error = load_bighead_backend(&path)
            .err()
            .expect("a head behind unreadable metadata fails closed");
        fs::remove_file(path).unwrap();
        assert!(
            format!("{error:#}").contains("read GGUF catalog"),
            "{error:#}"
        );
    }

    #[test]
    fn widths_whose_product_overflows_fail_at_load() {
        let (metadata, tensors) = head_specs();
        let metadata: MetadataSpec = metadata
            .into_iter()
            .map(|(key, kind, value)| match key {
                "bighead.hidden_size" => kv_u64(key, 1 << 40),
                "bighead.pointer_dim" => kv_u64(key, 1 << 40),
                _ => (key, kind, value),
            })
            .collect();
        let path = write_gguf(&metadata, &tensors);
        let error = format!("{:#}", load_bighead_from_gguf(&path).unwrap_err());
        fs::remove_file(path).unwrap();
        assert!(error.contains("overflows"), "{error}");
    }

    #[test]
    fn backend_dispatch_reports_trained_pointer_semantics() {
        let (metadata, tensors) = head_specs();
        let path = write_gguf(&metadata, &tensors);
        let model = load_bighead_backend(&path).unwrap().unwrap();
        assert_eq!(
            model.semantics,
            "trained_pointer_head_probability_measure_v1"
        );
        fs::remove_file(path).unwrap();
    }
}
