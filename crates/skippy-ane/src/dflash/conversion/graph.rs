//! Stateful DFlash MIL graph generated from a paired draft profile.

use std::collections::HashMap;

use anyhow::Result;
use mil_spec::{Block, DType, NVT, TensorType, ValueType, encode_model};

use super::normalization::rms;
use super::weights::Weights;
use crate::dflash::profile::{DFlashProfile, DecoderContract, HiddenActivation};
use crate::mil_common::{
    BlobF16Ref, BlobWeightRef, BoundWeight, RopeShape, conv1x1_weighted as conv, feature, heads,
    merge_multifunction_specs, rope, write_state_and_read_back,
};
use crate::{DFlashHeadMode, WeightQuant};

/// Proven M4 Max throughput sweet spot for context-only `ingest_N` sweeps
/// (`2.78 ms` p50, `11.1 ms` / 256 prompt tokens).
pub(super) const DEFAULT_INGEST_ROWS: usize = 64;

#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct ProposeBucketSpec {
    pub(super) function_name: String,
    pub(super) batch_lanes: usize,
    pub(super) rows: usize,
}

struct SharedIngestLayerWeights {
    k: BlobWeightRef,
    v: BlobWeightRef,
    attn_norm: Option<BlobF16Ref>,
    k_norm: BlobF16Ref,
}

struct SharedIngestWeights {
    fc: BlobWeightRef,
    enc_norm: BlobF16Ref,
    layers: Vec<SharedIngestLayerWeights>,
}

impl SharedIngestWeights {
    fn write(
        weights: &mut Weights<'_>,
        profile: &DFlashProfile,
        body_quant: crate::WeightQuant,
    ) -> Result<Self> {
        let width = profile.width;
        let head_width = profile.head_width as i64;
        let feature_width = profile.feature_width().expect("validated profile width");
        let fc = if profile.decoder == DecoderContract::Laguna {
            let aux_norm = weights
                .draft_array("enc.aux_norm.weight", &[profile.target_layers.len(), width])?;
            weights.write_folded_draft_matrix(
                "fc.weight",
                width,
                feature_width,
                &aux_norm,
                body_quant,
            )?
        } else {
            weights.write_draft_matrix("fc.weight", width, feature_width, body_quant)?
        };
        let enc_norm = weights.write_draft_vector(
            "enc.output_norm.weight",
            width,
            &[1, width as i64, 1, 1],
        )?;
        let mut layers = Vec::with_capacity(profile.layers());
        for index in 0..profile.layers() {
            let kv_width = profile.kv_heads[index] * profile.head_width;
            let prefix = format!("blk.{index}.");
            let (k, v, attn_norm) = if profile.decoder == DecoderContract::Laguna {
                let norm = weights.draft_vector(&format!("{prefix}attn_norm.weight"), width)?;
                let k = weights.write_folded_draft_matrix(
                    &format!("{prefix}attn_k.weight"),
                    kv_width,
                    width,
                    &norm,
                    body_quant,
                )?;
                let v = weights.write_folded_draft_matrix(
                    &format!("{prefix}attn_v.weight"),
                    kv_width,
                    width,
                    &norm,
                    body_quant,
                )?;
                (k, v, None)
            } else {
                let k = weights.write_draft_matrix(
                    &format!("{prefix}attn_k.weight"),
                    kv_width,
                    width,
                    body_quant,
                )?;
                let v = weights.write_draft_matrix(
                    &format!("{prefix}attn_v.weight"),
                    kv_width,
                    width,
                    body_quant,
                )?;
                let attn_norm = weights.write_draft_vector(
                    &format!("{prefix}attn_norm.weight"),
                    width,
                    &[1, width as i64, 1, 1],
                )?;
                (k, v, Some(attn_norm))
            };
            layers.push(SharedIngestLayerWeights {
                k,
                v,
                attn_norm,
                k_norm: weights.write_draft_vector(
                    &format!("{prefix}attn_k_norm.weight"),
                    head_width as usize,
                    &[1, head_width, 1, 1],
                )?,
            });
        }
        Ok(Self {
            fc,
            enc_norm,
            layers,
        })
    }

    fn bind(&self, b: &mut Block) -> IngestFusionBinding {
        IngestFusionBinding {
            projection: self.fc.bind(b, "fc.weight"),
            norm: self.enc_norm.bind(b, "enc.output_norm.weight"),
            layers: self
                .layers
                .iter()
                .enumerate()
                .map(|(index, layer)| {
                    let prefix = format!("blk.{index}.");
                    IngestLayerBinding {
                        k: layer.k.bind(b, &format!("{prefix}attn_k.weight")),
                        v: layer.v.bind(b, &format!("{prefix}attn_v.weight")),
                        attn_norm: layer
                            .attn_norm
                            .as_ref()
                            .map(|w| w.bind(b, &format!("{prefix}attn_norm.weight"))),
                        k_norm: layer.k_norm.bind(b, &format!("{prefix}attn_k_norm.weight")),
                    }
                })
                .collect(),
        }
    }
}

struct SharedLayerWeights {
    q: BlobWeightRef,
    output: BlobWeightRef,
    gate: BlobWeightRef,
    up: BlobWeightRef,
    down: BlobWeightRef,
    q_norm: BlobF16Ref,
    attn_gate: Option<(BlobWeightRef, usize)>,
    attn_post_norm: Option<BlobF16Ref>,
    ffn_post_norm: Option<BlobF16Ref>,
    output_scale: Option<BlobF16Ref>,
}

struct SharedProposeWeights {
    mask_embedding: BlobF16Ref,
    output_norm: Option<BlobF16Ref>,
    layers: Vec<SharedLayerWeights>,
    head_chunks: Vec<(BlobWeightRef, usize)>,
}

impl SharedProposeWeights {
    fn write(
        weights: &mut Weights<'_>,
        mask_embedding: &[f32],
        profile: &DFlashProfile,
        head_mode: DFlashHeadMode,
        body_quant: WeightQuant,
    ) -> Result<Self> {
        let width = profile.width;
        let head_width = profile.head_width as i64;
        let mask_embedding =
            weights.write_vector("mask_embedding", mask_embedding, &[1, width as i64, 1, 1])?;
        let (output_norm, head_chunks) = match head_mode {
            DFlashHeadMode::Baked(head_quant) => {
                let norm = weights.draft_vector("output_norm.weight", width)?;
                let chunks = weights.write_head_chunks(
                    profile.vocabulary,
                    width,
                    Some(&norm),
                    head_quant,
                )?;
                (None, chunks)
            }
            DFlashHeadMode::BodyOnly => (
                Some(weights.write_draft_vector(
                    "output_norm.weight",
                    width,
                    &[1, width as i64, 1, 1],
                )?),
                Vec::new(),
            ),
        };
        let mut layers = Vec::with_capacity(profile.layers());
        for index in 0..profile.layers() {
            let query_width = profile.query_heads[index] * profile.head_width;
            let ffn_width = profile.ffn_width[index];
            let prefix = format!("blk.{index}.");
            let ffn_norm = weights.draft_vector(&format!("{prefix}ffn_norm.weight"), width)?;
            let (q, attn_gate) = if profile.decoder == DecoderContract::Laguna {
                let attn_norm =
                    weights.draft_vector(&format!("{prefix}attn_norm.weight"), width)?;
                let q = weights.write_folded_draft_matrix(
                    &format!("{prefix}attn_q.weight"),
                    query_width,
                    width,
                    &attn_norm,
                    body_quant,
                )?;
                let attn_gate = weights.write_folded_optional_draft_matrix(
                    &format!("{prefix}attn_gate.weight"),
                    width,
                    &[profile.query_heads[index], query_width],
                    &attn_norm,
                    body_quant,
                )?;
                (q, attn_gate)
            } else {
                let q = weights.write_draft_matrix(
                    &format!("{prefix}attn_q.weight"),
                    query_width,
                    width,
                    body_quant,
                )?;
                (q, None)
            };
            layers.push(SharedLayerWeights {
                q,
                output: weights.write_draft_matrix(
                    &format!("{prefix}attn_output.weight"),
                    width,
                    query_width,
                    body_quant,
                )?,
                gate: weights.write_folded_draft_matrix(
                    &format!("{prefix}ffn_gate.weight"),
                    ffn_width,
                    width,
                    &ffn_norm,
                    body_quant,
                )?,
                up: weights.write_folded_draft_matrix(
                    &format!("{prefix}ffn_up.weight"),
                    ffn_width,
                    width,
                    &ffn_norm,
                    body_quant,
                )?,
                down: weights.write_draft_matrix(
                    &format!("{prefix}ffn_down.weight"),
                    width,
                    ffn_width,
                    body_quant,
                )?,
                q_norm: weights.write_draft_vector(
                    &format!("{prefix}attn_q_norm.weight"),
                    head_width as usize,
                    &[1, head_width, 1, 1],
                )?,
                attn_gate,
                attn_post_norm: weights.write_optional_draft_vector(
                    &format!("{prefix}post_attention_norm.weight"),
                    width,
                    &[1, width as i64, 1, 1],
                )?,
                ffn_post_norm: weights.write_optional_draft_vector(
                    &format!("{prefix}post_ffw_norm.weight"),
                    width,
                    &[1, width as i64, 1, 1],
                )?,
                output_scale: weights.write_optional_draft_vector(
                    &format!("{prefix}layer_output_scale.weight"),
                    1,
                    &[1],
                )?,
            });
        }
        Ok(Self {
            mask_embedding,
            output_norm,
            layers,
            head_chunks,
        })
    }

    fn bind_layers(&self, b: &mut Block, ingest_bound: &IngestFusionBinding) -> Vec<Layer> {
        self.layers
            .iter()
            .enumerate()
            .map(|(index, layer)| {
                let prefix = format!("blk.{index}.");
                let ing = &ingest_bound.layers[index];
                Layer {
                    q: layer.q.bind(b, &format!("{prefix}attn_q.weight")),
                    k: ing.k.clone(),
                    v: ing.v.clone(),
                    output: layer.output.bind(b, &format!("{prefix}attn_output.weight")),
                    gate: layer.gate.bind(b, &format!("{prefix}ffn_gate.weight")),
                    up: layer.up.bind(b, &format!("{prefix}ffn_up.weight")),
                    down: layer.down.bind(b, &format!("{prefix}ffn_down.weight")),
                    attn_norm: ing.attn_norm.clone(),
                    q_norm: layer.q_norm.bind(b, &format!("{prefix}attn_q_norm.weight")),
                    k_norm: ing.k_norm.clone(),
                    attn_gate: layer
                        .attn_gate
                        .as_ref()
                        .map(|(w, out)| (w.bind(b, &format!("{prefix}attn_gate.weight")), *out)),
                    attn_post_norm: layer
                        .attn_post_norm
                        .as_ref()
                        .map(|w| w.bind(b, &format!("{prefix}post_attention_norm.weight"))),
                    ffn_post_norm: layer
                        .ffn_post_norm
                        .as_ref()
                        .map(|w| w.bind(b, &format!("{prefix}post_ffw_norm.weight"))),
                    output_scale: layer
                        .output_scale
                        .as_ref()
                        .map(|w| w.bind(b, &format!("{prefix}layer_output_scale.weight"))),
                }
            })
            .collect()
    }

    fn bind_head(&self, b: &mut Block) -> Vec<(BoundWeight, usize)> {
        self.head_chunks
            .iter()
            .enumerate()
            .map(|(part, (w, out))| (w.bind(b, &format!("output.weight.{part}")), *out))
            .collect()
    }
}

struct IngestLayerBinding {
    k: BoundWeight,
    v: BoundWeight,
    attn_norm: Option<String>,
    k_norm: String,
}

struct IngestFusionBinding {
    projection: BoundWeight,
    norm: String,
    layers: Vec<IngestLayerBinding>,
}

struct Layer {
    q: BoundWeight,
    k: BoundWeight,
    v: BoundWeight,
    output: BoundWeight,
    gate: BoundWeight,
    up: BoundWeight,
    down: BoundWeight,
    attn_norm: Option<String>,
    q_norm: String,
    k_norm: String,
    attn_gate: Option<(BoundWeight, usize)>,
    attn_post_norm: Option<String>,
    ffn_post_norm: Option<String>,
    output_scale: Option<String>,
}

struct LayerGeometry<'a> {
    profile: &'a DFlashProfile,
    index: usize,
    context: i64,
    batch_lanes: i64,
    rows: i64,
}

struct BatchedPrep {
    batch_lanes: i64,
    context: i64,
    rows: i64,
    rotary_width: i64,
    cos_sin: HashMap<(String, i64), String>,
    keep_by_kv: HashMap<i64, String>,
    put_by_kv: HashMap<i64, String>,
    mask_4d: Option<String>,
}

impl BatchedPrep {
    fn new(batch_lanes: i64, context: i64, rows: i64, rotary_width: i64) -> Self {
        Self {
            batch_lanes,
            context,
            rows,
            rotary_width,
            cos_sin: HashMap::new(),
            keep_by_kv: HashMap::new(),
            put_by_kv: HashMap::new(),
            mask_4d: None,
        }
    }

    fn rope_table(&mut self, b: &mut Block, input: &str, heads: i64, tag: &str) -> String {
        if self.batch_lanes == 1 {
            return input.to_string();
        }
        if let Some(existing) = self.cos_sin.get(&(input.to_owned(), heads)) {
            return existing.clone();
        }
        let tiled = if heads == 1 {
            b.reshape(
                input,
                &[self.batch_lanes, self.rows, self.rotary_width],
                tag,
            )
        } else {
            let expanded = b.reshape(
                input,
                &[self.batch_lanes, 1, self.rows, self.rotary_width],
                &format!("{tag}_4d"),
            );
            let replicated = b.tile(
                &expanded,
                &[1, heads as i32, 1, 1],
                &[self.batch_lanes, heads, self.rows, self.rotary_width],
                &format!("{tag}_tile"),
            );
            b.reshape(
                &replicated,
                &[self.batch_lanes * heads, self.rows, self.rotary_width],
                tag,
            )
        };
        self.cos_sin
            .insert((input.to_owned(), heads), tiled.clone());
        tiled
    }

    fn write_masks(
        &mut self,
        b: &mut Block,
        keep: &str,
        put: &str,
        kv_heads: i64,
    ) -> (String, String) {
        if self.batch_lanes == 1 {
            return (keep.to_string(), put.to_string());
        }
        if let (Some(k), Some(p)) = (
            self.keep_by_kv.get(&kv_heads),
            self.put_by_kv.get(&kv_heads),
        ) {
            return (k.clone(), p.clone());
        }
        let (k_tiled, p_tiled) = if kv_heads == 1 {
            (
                b.reshape(keep, &[self.batch_lanes, self.context, 1], "keep_3d_h1"),
                put.to_string(),
            )
        } else {
            let k4 = b.reshape(keep, &[self.batch_lanes, 1, self.context, 1], "keep_4d");
            let kt = b.tile(
                &k4,
                &[1, kv_heads as i32, 1, 1],
                &[self.batch_lanes, kv_heads, self.context, 1],
                &format!("keep_tile_h{kv_heads}"),
            );
            let k3 = b.reshape(
                &kt,
                &[self.batch_lanes * kv_heads, self.context, 1],
                &format!("keep_3d_h{kv_heads}"),
            );
            let p4 = b.reshape(
                put,
                &[self.batch_lanes, 1, self.context, self.rows],
                "put_4d",
            );
            let pt = b.tile(
                &p4,
                &[1, kv_heads as i32, 1, 1],
                &[self.batch_lanes, kv_heads, self.context, self.rows],
                &format!("put_tile_h{kv_heads}"),
            );
            let p3 = b.reshape(
                &pt,
                &[self.batch_lanes * kv_heads, self.context, self.rows],
                &format!("put_3d_h{kv_heads}"),
            );
            (k3, p3)
        };
        self.keep_by_kv.insert(kv_heads, k_tiled.clone());
        self.put_by_kv.insert(kv_heads, p_tiled.clone());
        (k_tiled, p_tiled)
    }

    fn attention_mask(&mut self, b: &mut Block, total_kv: i64) -> String {
        if self.batch_lanes == 1 {
            return "mask".to_string();
        }
        if let Some(existing) = &self.mask_4d {
            return existing.clone();
        }
        let m = b.reshape(
            "mask",
            &[self.batch_lanes, 1, self.rows, total_kv],
            "mask_4d",
        );
        self.mask_4d = Some(m.clone());
        m
    }
}

#[expect(
    clippy::too_many_arguments,
    reason = "converter passes context, base/extra buckets, batch lanes, ingest size, quantisation, and profile"
)]
pub(super) fn build(
    weights: &mut Weights<'_>,
    mask_embedding: &[f32],
    context: usize,
    rows: usize,
    extra_propose_rows: &[usize],
    batch_lanes: &[usize],
    ingest_rows: Option<usize>,
    head_mode: DFlashHeadMode,
    body_quant: WeightQuant,
    profile: &DFlashProfile,
) -> Result<(Vec<u8>, Vec<ProposeBucketSpec>)> {
    let shared_ingest = SharedIngestWeights::write(weights, profile, body_quant)?;
    let shared_propose =
        SharedProposeWeights::write(weights, mask_embedding, profile, head_mode, body_quant)?;
    let uses_int4_blocks = matches!(body_quant, WeightQuant::Int4Blockwise { .. })
        || matches!(
            head_mode,
            DFlashHeadMode::Baked(WeightQuant::Int4Blockwise { .. })
        );
    let main_spec = build_propose_spec(
        &shared_ingest,
        &shared_propose,
        context,
        1,
        rows,
        head_mode,
        uses_int4_blocks,
        profile,
    );

    let mut bucket_rows = vec![rows];
    for &extra in extra_propose_rows {
        if extra > rows && extra <= context && !bucket_rows.contains(&extra) {
            bucket_rows.push(extra);
        }
    }
    bucket_rows.sort_unstable();

    let mut extra_lanes: Vec<usize> = batch_lanes.iter().copied().filter(|&b| b > 1).collect();
    extra_lanes.sort_unstable();
    extra_lanes.dedup();

    let mut functions: Vec<(String, Vec<u8>)> = Vec::new();
    let mut bucket_specs = Vec::with_capacity(bucket_rows.len() * (1 + extra_lanes.len()));
    if let Some(ingest_rows) = ingest_rows.filter(|&n| n > rows && n <= context) {
        functions.push((
            "ingest".to_owned(),
            build_ingest_spec(
                &shared_ingest,
                context,
                ingest_rows,
                matches!(body_quant, WeightQuant::Int4Blockwise { .. }),
                profile,
            ),
        ));
    }
    functions.push(("main".to_owned(), main_spec));
    bucket_specs.push(ProposeBucketSpec {
        function_name: "main".to_owned(),
        batch_lanes: 1,
        rows,
    });
    for &extra in bucket_rows.iter().filter(|&&r| r != rows) {
        let name = format!("propose_{extra}");
        let spec = build_propose_spec(
            &shared_ingest,
            &shared_propose,
            context,
            1,
            extra,
            head_mode,
            uses_int4_blocks,
            profile,
        );
        functions.push((name.clone(), spec));
        bucket_specs.push(ProposeBucketSpec {
            function_name: name,
            batch_lanes: 1,
            rows: extra,
        });
    }
    for &lanes in &extra_lanes {
        for &bucket_r in &bucket_rows {
            let name = format!("propose_b{lanes}_r{bucket_r}");
            let spec = build_propose_spec(
                &shared_ingest,
                &shared_propose,
                context,
                lanes,
                bucket_r,
                head_mode,
                uses_int4_blocks,
                profile,
            );
            functions.push((name.clone(), spec));
            bucket_specs.push(ProposeBucketSpec {
                function_name: name,
                batch_lanes: lanes,
                rows: bucket_r,
            });
        }
    }

    if functions.len() == 1 {
        return Ok((functions.remove(0).1, bucket_specs));
    }
    let refs: Vec<(&str, &[u8])> = functions
        .iter()
        .map(|(name, spec)| (name.as_str(), spec.as_slice()))
        .collect();
    let merged = merge_multifunction_specs(&refs, "main")?;
    Ok((merged, bucket_specs))
}

fn kv_state_name(kind: &str, index: usize, batch_lanes: i64) -> String {
    if batch_lanes == 1 {
        format!("{kind}{index}")
    } else {
        format!("{kind}{index}_b{batch_lanes}")
    }
}

fn kv_state_features(
    context: i64,
    batch_lanes: usize,
    profile: &DFlashProfile,
) -> Vec<mil_spec::Feature> {
    let head_width = profile.head_width as i64;
    let b_lanes = batch_lanes as i64;
    let mut states = Vec::with_capacity(profile.layers() * 2);
    for (index, &kv_heads) in profile.kv_heads.iter().enumerate().take(profile.layers()) {
        let kv_heads = kv_heads as i64;
        for kind in ["k", "v"] {
            states.push(feature(
                &kv_state_name(kind, index, b_lanes),
                &[b_lanes * kv_heads, context, head_width],
                DType::Fp16,
                true,
            ));
        }
    }
    states
}

fn fn_input_types(inputs: &[mil_spec::Feature], states: &[mil_spec::Feature]) -> Vec<NVT> {
    inputs
        .iter()
        .map(|feature| NVT {
            name: feature.name.clone(),
            ty: ValueType::Tensor(TensorType::f16(&feature.shape)),
        })
        .chain(states.iter().map(|feature| NVT {
            name: feature.name.clone(),
            ty: ValueType::State(TensorType::f16(&feature.shape)),
        }))
        .collect()
}

fn model_meta(
    uses_int4_blocks: bool,
    description: &str,
    profile: &DFlashProfile,
) -> mil_spec::ModelMeta {
    let meta = if uses_int4_blocks {
        mil_spec::ModelMeta::new(10, "CoreML9")
    } else {
        mil_spec::ModelMeta::new(9, "CoreML8")
    };
    meta.creator("Skippy Rust DFlash converter")
        .description(description)
        .user_meta("skippy.dflash.layers", &profile.layers().to_string())
}

fn build_ingest_spec(
    shared: &SharedIngestWeights,
    context: usize,
    rows: usize,
    uses_int4_blocks: bool,
    profile: &DFlashProfile,
) -> Vec<u8> {
    let context = context as i64;
    let rows = rows as i64;
    let mut b = Block::new();
    let bound = shared.bind(&mut b);
    let mut prep = BatchedPrep::new(1, context, rows, profile.rotary_width as i64);
    let history = ingest(&mut b, &bound, &mut prep, context, 1, rows, profile);
    let mut ack_terms = Vec::with_capacity(history.len() * 2);
    for (index, (k_upd, v_upd)) in history.iter().enumerate() {
        for (kind, tensor) in [("k", k_upd), ("v", v_upd)] {
            ack_terms.push(b.slice(
                tensor,
                &[0, 0, 0],
                &[1, 1, 1],
                &[1, 1, 1],
                &format!("ingest_{index}_{kind}_tap"),
            ));
        }
    }
    let mut ack = ack_terms.remove(0);
    if ack_terms.is_empty() {
        let zero = b.konst_f16("ack_zero", 0.0);
        ack = b.add(&ack, &zero, &[1, 1, 1], "ack");
    } else {
        let last = ack_terms.len() - 1;
        for (idx, term) in ack_terms.into_iter().enumerate() {
            let out_name = if idx == last {
                "ack".to_owned()
            } else {
                format!("ack_sum_{idx}")
            };
            ack = b.add(&ack, &term, &[1, 1, 1], &out_name);
        }
    }
    b.outputs = vec![ack];

    let taps = profile.target_layers.len() as i64;
    let inputs = vec![
        feature(
            "features",
            &[1, profile.width as i64, 1, taps * rows],
            DType::Fp16,
            false,
        ),
        feature("write", &[rows, context], DType::Fp16, false),
        feature(
            "ctx_cos",
            &[rows, profile.rotary_width as i64],
            DType::Fp16,
            false,
        ),
        feature(
            "ctx_sin",
            &[rows, profile.rotary_width as i64],
            DType::Fp16,
            false,
        ),
    ];
    let states = kv_state_features(context, 1, profile);
    let fn_inputs = fn_input_types(&inputs, &states);
    let outputs = [feature("ack", &[1, 1, 1], DType::Fp16, false)];
    let meta = model_meta(
        uses_int4_blocks,
        "DFlash context ingest on Apple Neural Engine",
        profile,
    );
    encode_model(&inputs, &outputs, &states, &b, &fn_inputs, &meta)
}

#[expect(
    clippy::too_many_arguments,
    reason = "propose spec builder receives shared weights, geometry, quantisation, and profile"
)]
fn build_propose_spec(
    shared_ingest: &SharedIngestWeights,
    shared_propose: &SharedProposeWeights,
    context: usize,
    batch_lanes: usize,
    rows: usize,
    head_mode: DFlashHeadMode,
    uses_int4_blocks: bool,
    profile: &DFlashProfile,
) -> Vec<u8> {
    let width = profile.width;
    let context = context as i64;
    let b_lanes = batch_lanes as i64;
    let rows = rows as i64;
    let total_rows = b_lanes * rows;
    let out_rows = b_lanes * (rows - 1);
    let mut b = Block::new();
    let bound_ingest = shared_ingest.bind(&mut b);
    let output_norm = shared_propose
        .output_norm
        .as_ref()
        .map(|w| w.bind(&mut b, "output_norm.weight"));
    let layers = shared_propose.bind_layers(&mut b, &bound_ingest);
    let mask_unit = shared_propose.mask_embedding.bind(&mut b, "mask_embedding");
    let repeat_count = rows as usize - 1;
    let mask_embed = if b_lanes == 1 {
        if repeat_count == 1 {
            mask_unit
        } else {
            let mask_units = vec![mask_unit; repeat_count];
            b.concat(
                &mask_units,
                3,
                &[1, width as i64, 1, rows - 1],
                &format!("mask_embed_r{rows}"),
            )
        }
    } else {
        b.tile(
            &mask_unit,
            &[1, 1, b_lanes as i32, repeat_count as i32],
            &[1, width as i64, b_lanes, rows - 1],
            &format!("mask_embed_b{b_lanes}_r{rows}"),
        )
    };
    let mut prep = BatchedPrep::new(b_lanes, context, rows, profile.rotary_width as i64);
    let history = ingest(
        &mut b,
        &bound_ingest,
        &mut prep,
        context,
        b_lanes,
        rows,
        profile,
    );
    let hidden = draft_block(
        &mut b,
        &layers,
        &history,
        &mut prep,
        &mask_embed,
        context,
        b_lanes,
        rows,
        profile,
    );
    let normalized = rms(
        &mut b,
        &hidden,
        output_norm.as_deref(),
        &[1, width as i64, 1, total_rows],
        1,
        "output_norm",
        profile.rms_epsilon,
    );
    let predicted = if b_lanes == 1 {
        b.slice(
            &normalized,
            &[0, 0, 0, 1],
            &[1, width as i32, 1, rows as i32],
            &[1, width as i64, 1, rows - 1],
            "draft_hidden",
        )
    } else {
        let norm_4d = b.reshape(
            &normalized,
            &[1, width as i64, b_lanes, rows],
            "output_norm_4d",
        );
        let pred_4d = b.slice(
            &norm_4d,
            &[0, 0, 0, 1],
            &[1, width as i32, b_lanes as i32, rows as i32],
            &[1, width as i64, b_lanes, rows - 1],
            "draft_hidden_4d",
        );
        b.reshape(&pred_4d, &[1, width as i64, 1, out_rows], "draft_hidden")
    };
    let outputs = match head_mode {
        DFlashHeadMode::Baked(_) => {
            let vocabulary = profile.vocabulary;
            let head_weights = shared_propose.bind_head(&mut b);
            // Keep full-vocab concat + single reduce_argmax on one graph boundary; per-chunk
            // reduce_max + reduce_argmax fragmented ANE->CPU handoffs (29.34 vs 11.99 ms/win).
            let mut logits = Vec::with_capacity(head_weights.len());
            for (part, (weight, output)) in head_weights.iter().enumerate() {
                logits.push(conv(
                    &mut b,
                    &predicted,
                    weight,
                    *output as i64,
                    out_rows,
                    &format!("head_{part}"),
                ));
            }
            let logits = b.concat(&logits, 1, &[1, vocabulary as i64, 1, out_rows], "logits");
            let tokens = b.reduce_argmax(&logits, 1, false, &[1, 1, out_rows], "tokens");
            b.outputs = vec![tokens];
            vec![feature("tokens", &[1, 1, out_rows], DType::Int32, false)]
        }
        DFlashHeadMode::BodyOnly => {
            b.outputs = vec![predicted];
            vec![feature(
                "draft_hidden",
                &[1, width as i64, 1, out_rows],
                DType::Fp16,
                false,
            )]
        }
    };

    let taps = profile.target_layers.len() as i64;
    let rotary_width = profile.rotary_width as i64;
    let inputs = if b_lanes == 1 {
        vec![
            feature(
                "features",
                &[1, width as i64, 1, taps * rows],
                DType::Fp16,
                false,
            ),
            feature("write", &[rows, context], DType::Fp16, false),
            feature("ctx_cos", &[rows, rotary_width], DType::Fp16, false),
            feature("ctx_sin", &[rows, rotary_width], DType::Fp16, false),
            feature("anchor", &[1, width as i64, 1, 1], DType::Fp16, false),
            feature("q_cos", &[rows, rotary_width], DType::Fp16, false),
            feature("q_sin", &[rows, rotary_width], DType::Fp16, false),
            feature("mask", &[rows, context + rows], DType::Fp16, false),
        ]
    } else {
        vec![
            feature(
                "features",
                &[1, width as i64, 1, taps * total_rows],
                DType::Fp16,
                false,
            ),
            feature("write", &[b_lanes, rows, context], DType::Fp16, false),
            feature(
                "ctx_cos",
                &[b_lanes, rows, rotary_width],
                DType::Fp16,
                false,
            ),
            feature(
                "ctx_sin",
                &[b_lanes, rows, rotary_width],
                DType::Fp16,
                false,
            ),
            feature("anchor", &[1, width as i64, 1, b_lanes], DType::Fp16, false),
            feature("q_cos", &[b_lanes, rows, rotary_width], DType::Fp16, false),
            feature("q_sin", &[b_lanes, rows, rotary_width], DType::Fp16, false),
            feature("mask", &[b_lanes, rows, context + rows], DType::Fp16, false),
        ]
    };
    let states = kv_state_features(context, batch_lanes, profile);
    let fn_inputs = fn_input_types(&inputs, &states);
    let meta = model_meta(
        uses_int4_blocks,
        "DFlash draft on Apple Neural Engine",
        profile,
    );
    encode_model(&inputs, &outputs, &states, &b, &fn_inputs, &meta)
}

#[expect(
    clippy::too_many_arguments,
    reason = "4D channel-axis RMSNorm layout helper before RoPE"
)]
fn norm_heads(
    b: &mut Block,
    proj: &str,
    weight: &str,
    count: i64,
    head_width: i64,
    batch_lanes: i64,
    rows: i64,
    name: &str,
    epsilon: f32,
) -> String {
    let total_rows = batch_lanes * rows;
    let shaped = b.reshape(
        proj,
        &[count, head_width, 1, total_rows],
        &format!("{name}_4d"),
    );
    let channel_major = b.transpose(
        &shaped,
        &[2, 1, 0, 3],
        &[1, head_width, count, total_rows],
        &format!("{name}_ch"),
    );
    let normed = rms(
        b,
        &channel_major,
        Some(weight),
        &[1, head_width, count, total_rows],
        1,
        name,
        epsilon,
    );
    if batch_lanes == 1 {
        let packed = b.reshape(&normed, &[head_width, count, rows], &format!("{name}_3d"));
        b.transpose(
            &packed,
            &[1, 2, 0],
            &[count, rows, head_width],
            &format!("{name}_rope_in"),
        )
    } else {
        let packed = b.reshape(
            &normed,
            &[head_width, count, batch_lanes, rows],
            &format!("{name}_4d_out"),
        );
        let lane_major = b.transpose(
            &packed,
            &[2, 1, 3, 0],
            &[batch_lanes, count, rows, head_width],
            &format!("{name}_lane_major"),
        );
        b.reshape(
            &lane_major,
            &[batch_lanes * count, rows, head_width],
            &format!("{name}_rope_in"),
        )
    }
}

fn pack_heads(
    b: &mut Block,
    proj: &str,
    count: i64,
    head_width: i64,
    batch_lanes: i64,
    rows: i64,
    name: &str,
) -> String {
    if batch_lanes == 1 {
        heads(b, proj, count, head_width, rows, name)
    } else {
        let reshaped = b.reshape(
            proj,
            &[count, head_width, batch_lanes, rows],
            &format!("{name}_reshape"),
        );
        let transposed = b.transpose(
            &reshaped,
            &[2, 0, 3, 1],
            &[batch_lanes, count, rows, head_width],
            &format!("{name}_lane_major"),
        );
        b.reshape(&transposed, &[batch_lanes * count, rows, head_width], name)
    }
}

fn ingest(
    b: &mut Block,
    fusion: &IngestFusionBinding,
    prep: &mut BatchedPrep,
    context: i64,
    batch_lanes: i64,
    rows: i64,
    profile: &DFlashProfile,
) -> Vec<(String, String)> {
    let width = profile.width;
    let head_width = profile.head_width as i64;
    let total_rows = batch_lanes * rows;
    let taps = profile.target_layers.len() as i64;
    let unpacked_features = if taps == 1 {
        "features".to_string()
    } else {
        let split = b.reshape(
            "features",
            &[1, width as i64, taps, total_rows],
            "features_4d",
        );
        b.transpose(
            &split,
            &[0, 2, 1, 3],
            &[1, taps, width as i64, total_rows],
            "features_tap_major",
        )
    };
    let features = if profile.decoder == DecoderContract::Laguna {
        let shape = &[taps, width as i64, total_rows];
        let reshaped = b.reshape(&unpacked_features, shape, "aux_features");
        let normed = rms(
            b,
            &reshaped,
            None,
            shape,
            1,
            "aux_norm",
            profile.rms_epsilon,
        );
        b.reshape(
            &normed,
            &[1, taps * width as i64, 1, total_rows],
            "aux_flattened",
        )
    } else if taps == 1 {
        unpacked_features
    } else {
        b.reshape(
            &unpacked_features,
            &[1, taps * width as i64, 1, total_rows],
            "features_flat",
        )
    };
    let fused = conv(
        b,
        &features,
        &fusion.projection,
        width as i64,
        total_rows,
        "fused_projection",
    );
    let fused = rms(
        b,
        &fused,
        Some(&fusion.norm),
        &[1, width as i64, 1, total_rows],
        1,
        "fused_norm",
        profile.rms_epsilon,
    );
    let (keep, put) = if batch_lanes == 1 {
        let write_sum = b.reduce_sum("write", &[0], true, &[1, context], "write_sum");
        let one = b.konst_f16("write_one", 1.0);
        let keep = b.sub(&one, &write_sum, &[1, context], "keep");
        let keep = b.reshape(&keep, &[1, context, 1], "keep_3d");
        let put = b.transpose("write", &[1, 0], &[context, rows], "write_transposed");
        let put = b.reshape(&put, &[1, context, rows], "write_3d");
        (keep, put)
    } else {
        let write_sum = b.reduce_sum("write", &[1], true, &[batch_lanes, 1, context], "write_sum");
        let one = b.konst_f16("write_one", 1.0);
        let keep = b.sub(&one, &write_sum, &[batch_lanes, 1, context], "keep");
        let put = b.transpose(
            "write",
            &[0, 2, 1],
            &[batch_lanes, context, rows],
            "write_transposed",
        );
        (keep, put)
    };
    let mut history = Vec::with_capacity(fusion.layers.len());
    for (index, layer) in fusion.layers.iter().enumerate() {
        let kv_heads = profile.kv_heads[index] as i64;
        let kv_width = kv_heads * head_width;
        let state_heads = batch_lanes * kv_heads;
        let label = format!("ingest_{index}");
        let kv_input = if profile.decoder == DecoderContract::Laguna {
            rms(
                b,
                &fused,
                layer.attn_norm.as_deref(),
                &[1, width as i64, 1, total_rows],
                1,
                &format!("{label}_attn_norm"),
                profile.rms_epsilon,
            )
        } else {
            fused.clone()
        };
        let k_proj = conv(
            b,
            &kv_input,
            &layer.k,
            kv_width,
            total_rows,
            &format!("{label}_k_proj"),
        );
        let k = norm_heads(
            b,
            &k_proj,
            &layer.k_norm,
            kv_heads,
            head_width,
            batch_lanes,
            rows,
            &format!("{label}_k_norm"),
            profile.rms_epsilon,
        );
        let ctx_cos = prep.rope_table(b, "ctx_cos", kv_heads, &format!("ctx_cos_h{kv_heads}"));
        let ctx_sin = prep.rope_table(b, "ctx_sin", kv_heads, &format!("ctx_sin_h{kv_heads}"));
        let k = rope(
            b,
            &k,
            &ctx_cos,
            &ctx_sin,
            RopeShape {
                heads: state_heads,
                head_width,
                rotary_width: profile.rotary_width as i64,
                rows,
            },
            &format!("{label}_rope"),
        );
        let v_proj = conv(
            b,
            &kv_input,
            &layer.v,
            kv_width,
            total_rows,
            &format!("{label}_v_proj"),
        );
        let v = pack_heads(
            b,
            &v_proj,
            kv_heads,
            head_width,
            batch_lanes,
            rows,
            &format!("{label}_v"),
        );
        let (layer_keep, layer_put) = prep.write_masks(b, &keep, &put, kv_heads);
        let mut updated = Vec::with_capacity(2);
        for (kind, value) in [("k", k), ("v", v)] {
            let state = kv_state_name(kind, index, batch_lanes);
            let old = b.read_state(
                &state,
                &[state_heads, context, head_width],
                &format!("{label}_{kind}_old"),
            );
            let retained = b.mul(
                &old,
                &layer_keep,
                &[state_heads, context, head_width],
                &format!("{label}_{kind}_retained"),
            );
            let inserted = b.matmul(
                &layer_put,
                &value,
                false,
                &[state_heads, context, head_width],
                &format!("{label}_{kind}_inserted"),
            );
            let merged = b.add(
                &retained,
                &inserted,
                &[state_heads, context, head_width],
                &format!("{label}_{kind}_merged"),
            );
            updated.push(write_state_and_read_back(
                b,
                &state,
                &merged,
                &[state_heads, context, head_width],
                &format!("{label}_{kind}_updated"),
            ));
        }
        history.push((updated.remove(0), updated.remove(0)));
    }
    history
}

#[expect(
    clippy::too_many_arguments,
    reason = "draft block iterates layers over shared history, batch prep tables, and profile"
)]
fn draft_block(
    b: &mut Block,
    layers: &[Layer],
    history: &[(String, String)],
    prep: &mut BatchedPrep,
    mask_embed: &str,
    context: i64,
    batch_lanes: i64,
    rows: i64,
    profile: &DFlashProfile,
) -> String {
    let width = profile.width;
    let total_rows = batch_lanes * rows;
    let mut x = if batch_lanes == 1 {
        b.concat(
            &["anchor".into(), mask_embed.into()],
            3,
            &[1, width as i64, 1, rows],
            "block_input",
        )
    } else {
        let anchor_4d = b.reshape("anchor", &[1, width as i64, batch_lanes, 1], "anchor_4d");
        let block_4d = b.concat(
            &[anchor_4d, mask_embed.into()],
            3,
            &[1, width as i64, batch_lanes, rows],
            "block_input_4d",
        );
        b.reshape(&block_4d, &[1, width as i64, 1, total_rows], "block_input")
    };
    for (index, layer) in layers.iter().enumerate() {
        let p = format!("block_{index}");
        let geometry = LayerGeometry {
            profile,
            index,
            context,
            batch_lanes,
            rows,
        };
        let projected = draft_attention(b, &x, layer, &history[index], prep, &geometry, &p);
        let projected = if let Some(weight) = &layer.attn_post_norm {
            rms(
                b,
                &projected,
                Some(weight),
                &[1, width as i64, 1, total_rows],
                1,
                &format!("{p}_attn_post_norm"),
                profile.rms_epsilon,
            )
        } else {
            projected
        };
        x = b.add(
            &x,
            &projected,
            &[1, width as i64, 1, total_rows],
            &format!("{p}_attn_residual"),
        );
        let down = draft_ffn(b, &x, layer, total_rows, &p, profile, index);
        let down = if let Some(weight) = &layer.ffn_post_norm {
            rms(
                b,
                &down,
                Some(weight),
                &[1, width as i64, 1, total_rows],
                1,
                &format!("{p}_ffn_post_norm"),
                profile.rms_epsilon,
            )
        } else {
            down
        };
        x = b.add(
            &x,
            &down,
            &[1, width as i64, 1, total_rows],
            &format!("{p}_ffn_residual"),
        );
        if let Some(weight) = &layer.output_scale {
            x = b.mul(
                &x,
                weight,
                &[1, width as i64, 1, total_rows],
                &format!("{p}_output_scaled"),
            );
        }
    }
    x
}

fn draft_attention(
    b: &mut Block,
    x: &str,
    layer: &Layer,
    history: &(String, String),
    prep: &mut BatchedPrep,
    geometry: &LayerGeometry<'_>,
    p: &str,
) -> String {
    let profile = geometry.profile;
    let index = geometry.index;
    let context = geometry.context;
    let batch_lanes = geometry.batch_lanes;
    let rows = geometry.rows;
    let total_rows = batch_lanes * rows;
    let width = profile.width;
    let head_width = profile.head_width as i64;
    let query_heads = profile.query_heads[index] as i64;
    let kv_heads = profile.kv_heads[index] as i64;
    let state_heads = batch_lanes * kv_heads;
    let group = query_heads / kv_heads;
    let query_width = query_heads * head_width;
    let kv_width = kv_heads * head_width;
    let norm = rms(
        b,
        x,
        layer.attn_norm.as_deref(),
        &[1, width as i64, 1, total_rows],
        1,
        &format!("{p}_attn_norm"),
        profile.rms_epsilon,
    );
    let q_proj = conv(
        b,
        &norm,
        &layer.q,
        query_width,
        total_rows,
        &format!("{p}_q_proj"),
    );
    let k_proj = conv(
        b,
        &norm,
        &layer.k,
        kv_width,
        total_rows,
        &format!("{p}_k_proj"),
    );
    let v_proj = conv(
        b,
        &norm,
        &layer.v,
        kv_width,
        total_rows,
        &format!("{p}_v_proj"),
    );
    let v = pack_heads(
        b,
        &v_proj,
        kv_heads,
        head_width,
        batch_lanes,
        rows,
        &format!("{p}_v"),
    );
    let q = norm_heads(
        b,
        &q_proj,
        &layer.q_norm,
        query_heads,
        head_width,
        batch_lanes,
        rows,
        &format!("{p}_q_norm"),
        profile.rms_epsilon,
    );
    let k = norm_heads(
        b,
        &k_proj,
        &layer.k_norm,
        kv_heads,
        head_width,
        batch_lanes,
        rows,
        &format!("{p}_k_norm"),
        profile.rms_epsilon,
    );
    let q_cos_q = prep.rope_table(b, "q_cos", query_heads, &format!("q_cos_h{query_heads}"));
    let q_sin_q = prep.rope_table(b, "q_sin", query_heads, &format!("q_sin_h{query_heads}"));
    let q_cos_k = prep.rope_table(b, "q_cos", kv_heads, &format!("q_cos_h{kv_heads}"));
    let q_sin_k = prep.rope_table(b, "q_sin", kv_heads, &format!("q_sin_h{kv_heads}"));
    let q = rope(
        b,
        &q,
        &q_cos_q,
        &q_sin_q,
        RopeShape {
            heads: batch_lanes * query_heads,
            head_width,
            rotary_width: profile.rotary_width as i64,
            rows,
        },
        &format!("{p}_q_rope"),
    );
    let k = rope(
        b,
        &k,
        &q_cos_k,
        &q_sin_k,
        RopeShape {
            heads: state_heads,
            head_width,
            rotary_width: profile.rotary_width as i64,
            rows,
        },
        &format!("{p}_k_rope"),
    );
    let query = b.reshape(
        &q,
        &[state_heads, group * rows, head_width],
        &format!("{p}_query"),
    );
    let scores_history = b.matmul(
        &query,
        &history.0,
        true,
        &[state_heads, group * rows, context],
        &format!("{p}_history_score"),
    );
    let scores_block = b.matmul(
        &query,
        &k,
        true,
        &[state_heads, group * rows, rows],
        &format!("{p}_block_score"),
    );
    let total_kv = context + rows;
    let score = b.concat(
        &[scores_history, scores_block],
        2,
        &[state_heads, group * rows, total_kv],
        &format!("{p}_score"),
    );
    let score_4d_shape = if batch_lanes == 1 {
        [kv_heads, group, rows, total_kv]
    } else {
        [batch_lanes, query_heads, rows, total_kv]
    };
    let score = b.reshape(&score, &score_4d_shape, &format!("{p}_score_4d"));
    let scale = b.konst_f16(&format!("{p}_attention_scale"), profile.attention_scale);
    let score = b.mul(
        &score,
        &scale,
        &score_4d_shape,
        &format!("{p}_scaled_score"),
    );
    let mask = prep.attention_mask(b, total_kv);
    let score = b.add(&score, &mask, &score_4d_shape, &format!("{p}_masked_score"));
    let prob = b.softmax(&score, -1, &score_4d_shape, &format!("{p}_prob"), false);
    let prob = b.reshape(
        &prob,
        &[state_heads, group * rows, total_kv],
        &format!("{p}_prob_3d"),
    );
    let ph = b.slice(
        &prob,
        &[0, 0, 0],
        &[state_heads as i32, (group * rows) as i32, context as i32],
        &[state_heads, group * rows, context],
        &format!("{p}_prob_history"),
    );
    let pb = b.slice(
        &prob,
        &[0, 0, context as i32],
        &[state_heads as i32, (group * rows) as i32, total_kv as i32],
        &[state_heads, group * rows, rows],
        &format!("{p}_prob_block"),
    );
    let ah = b.matmul(
        &ph,
        &history.1,
        false,
        &[state_heads, group * rows, head_width],
        &format!("{p}_attn_history"),
    );
    let ab = b.matmul(
        &pb,
        &v,
        false,
        &[state_heads, group * rows, head_width],
        &format!("{p}_attn_block"),
    );
    let attended = b.add(
        &ah,
        &ab,
        &[state_heads, group * rows, head_width],
        &format!("{p}_attended"),
    );
    project_draft_attention(b, &attended, &norm, layer, geometry, p)
}

fn project_draft_attention(
    b: &mut Block,
    attended: &str,
    norm: &str,
    layer: &Layer,
    geometry: &LayerGeometry<'_>,
    p: &str,
) -> String {
    let profile = geometry.profile;
    let batch_lanes = geometry.batch_lanes;
    let rows = geometry.rows;
    let total_rows = batch_lanes * rows;
    let width = profile.width;
    let query_heads = profile.query_heads[geometry.index] as i64;
    let head_width = profile.head_width as i64;
    let query_width = query_heads * head_width;
    let attended = if batch_lanes == 1 {
        let attended = b.reshape(
            attended,
            &[query_heads, rows, head_width],
            &format!("{p}_attended_heads"),
        );
        let attended = b.transpose(
            &attended,
            &[0, 2, 1],
            &[query_heads, head_width, rows],
            &format!("{p}_attended_transposed"),
        );
        b.reshape(
            &attended,
            &[1, query_heads * head_width, 1, rows],
            &format!("{p}_attended_conv"),
        )
    } else {
        let attended = b.reshape(
            attended,
            &[batch_lanes, query_heads, rows, head_width],
            &format!("{p}_attended_heads"),
        );
        let attended = b.transpose(
            &attended,
            &[1, 3, 0, 2],
            &[query_heads, head_width, batch_lanes, rows],
            &format!("{p}_attended_transposed"),
        );
        b.reshape(
            &attended,
            &[1, query_heads * head_width, 1, total_rows],
            &format!("{p}_attended_conv"),
        )
    };
    let attended = if let Some((gate_weight, gate_width)) = &layer.attn_gate {
        let gate_width = *gate_width as i64;
        let gate = conv(
            b,
            norm,
            gate_weight,
            gate_width,
            total_rows,
            &format!("{p}_gate_proj"),
        );
        let gate = b.softplus(
            &gate,
            &[1, gate_width, 1, total_rows],
            &format!("{p}_gate_softplus"),
        );
        if gate_width == query_heads {
            let shaped = b.reshape(
                &attended,
                &[query_heads, head_width, total_rows],
                &format!("{p}_gated_heads"),
            );
            let gate = b.reshape(
                &gate,
                &[query_heads, 1, total_rows],
                &format!("{p}_gate_heads"),
            );
            let gated = b.mul(
                &shaped,
                &gate,
                &[query_heads, head_width, total_rows],
                &format!("{p}_attn_gated"),
            );
            b.reshape(
                &gated,
                &[1, query_width, 1, total_rows],
                &format!("{p}_gated_conv"),
            )
        } else {
            b.mul(
                &attended,
                &gate,
                &[1, query_width, 1, total_rows],
                &format!("{p}_attn_gated"),
            )
        }
    } else {
        attended
    };
    let projected = conv(
        b,
        &attended,
        &layer.output,
        width as i64,
        total_rows,
        &format!("{p}_output_proj"),
    );
    if profile.value_scale == 1.0 {
        projected
    } else {
        let scale = b.konst_f16(&format!("{p}_value_scale"), profile.value_scale);
        b.mul(
            &projected,
            &scale,
            &[1, width as i64, 1, total_rows],
            &format!("{p}_value_scaled"),
        )
    }
}

fn draft_ffn(
    b: &mut Block,
    x: &str,
    layer: &Layer,
    rows: i64,
    p: &str,
    profile: &DFlashProfile,
    index: usize,
) -> String {
    let width = profile.width;
    let ffn_width = profile.ffn_width[index];
    let norm = rms(
        b,
        x,
        None,
        &[1, width as i64, 1, rows],
        1,
        &format!("{p}_ffn_norm"),
        profile.rms_epsilon,
    );
    let gate = conv(
        b,
        &norm,
        &layer.gate,
        ffn_width as i64,
        rows,
        &format!("{p}_gate"),
    );
    let shape = &[1, ffn_width as i64, 1, rows];
    let gate = match profile.activation {
        HiddenActivation::Silu => {
            let sigmoid = b.sigmoid(&gate, shape, &format!("{p}_sigmoid"));
            b.mul(&gate, &sigmoid, shape, &format!("{p}_silu"))
        }
        HiddenActivation::Gelu => b.gelu(&gate, false, shape, &format!("{p}_gelu")),
        HiddenActivation::GeluTanh => b.gelu(&gate, true, shape, &format!("{p}_gelu_tanh")),
    };
    let up = conv(
        b,
        &norm,
        &layer.up,
        ffn_width as i64,
        rows,
        &format!("{p}_up"),
    );
    let hidden = b.mul(
        &gate,
        &up,
        &[1, ffn_width as i64, 1, rows],
        &format!("{p}_ffn_hidden"),
    );
    conv(
        b,
        &hidden,
        &layer.down,
        width as i64,
        rows,
        &format!("{p}_down"),
    )
}
