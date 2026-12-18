//! Stateful DFlash MIL graph generated from a paired draft profile.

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
    rows: i64,
}

#[expect(
    clippy::too_many_arguments,
    reason = "converter passes context, base/extra buckets, ingest size, quantisation, and profile"
)]
pub(super) fn build(
    weights: &mut Weights<'_>,
    mask_embedding: &[f32],
    context: usize,
    rows: usize,
    extra_propose_rows: &[usize],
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

    let mut functions: Vec<(String, Vec<u8>)> = Vec::new();
    let mut bucket_specs = Vec::with_capacity(bucket_rows.len());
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
        rows,
    });
    for extra in bucket_rows.into_iter().filter(|&r| r != rows) {
        let name = format!("propose_{extra}");
        let spec = build_propose_spec(
            &shared_ingest,
            &shared_propose,
            context,
            extra,
            head_mode,
            uses_int4_blocks,
            profile,
        );
        functions.push((name.clone(), spec));
        bucket_specs.push(ProposeBucketSpec {
            function_name: name,
            rows: extra,
        });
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

fn kv_state_features(context: i64, profile: &DFlashProfile) -> Vec<mil_spec::Feature> {
    let head_width = profile.head_width as i64;
    let mut states = Vec::with_capacity(profile.layers() * 2);
    for (index, &kv_heads) in profile.kv_heads.iter().enumerate().take(profile.layers()) {
        let kv_heads = kv_heads as i64;
        for kind in ["k", "v"] {
            states.push(feature(
                &format!("{kind}{index}"),
                &[kv_heads, context, head_width],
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
    let history = ingest(&mut b, &bound, context, rows, profile);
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

    let inputs = vec![
        feature(
            "features",
            &[
                1,
                profile.feature_width().expect("validated profile width") as i64,
                1,
                rows,
            ],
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
    let states = kv_state_features(context, profile);
    let fn_inputs = fn_input_types(&inputs, &states);
    let outputs = [feature("ack", &[1, 1, 1], DType::Fp16, false)];
    let meta = model_meta(
        uses_int4_blocks,
        "DFlash context ingest on Apple Neural Engine",
        profile,
    );
    encode_model(&inputs, &outputs, &states, &b, &fn_inputs, &meta)
}

fn build_propose_spec(
    shared_ingest: &SharedIngestWeights,
    shared_propose: &SharedProposeWeights,
    context: usize,
    rows: usize,
    head_mode: DFlashHeadMode,
    uses_int4_blocks: bool,
    profile: &DFlashProfile,
) -> Vec<u8> {
    let width = profile.width;
    let context = context as i64;
    let rows = rows as i64;
    let mut b = Block::new();
    let bound_ingest = shared_ingest.bind(&mut b);
    let output_norm = shared_propose
        .output_norm
        .as_ref()
        .map(|w| w.bind(&mut b, "output_norm.weight"));
    let layers = shared_propose.bind_layers(&mut b, &bound_ingest);
    let mask_unit = shared_propose.mask_embedding.bind(&mut b, "mask_embedding");
    let repeat_count = rows as usize - 1;
    let mask_embed = if repeat_count == 1 {
        mask_unit
    } else {
        let mask_units = vec![mask_unit; repeat_count];
        b.concat(
            &mask_units,
            3,
            &[1, width as i64, 1, rows - 1],
            &format!("mask_embed_r{rows}"),
        )
    };
    let history = ingest(&mut b, &bound_ingest, context, rows, profile);
    let hidden = draft_block(
        &mut b,
        &layers,
        &history,
        &mask_embed,
        context,
        rows,
        profile,
    );
    let normalized = rms(
        &mut b,
        &hidden,
        output_norm.as_deref(),
        &[1, width as i64, 1, rows],
        1,
        "output_norm",
        profile.rms_epsilon,
    );
    let predicted = b.slice(
        &normalized,
        &[0, 0, 0, 1],
        &[1, width as i32, 1, rows as i32],
        &[1, width as i64, 1, rows - 1],
        "draft_hidden",
    );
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
                    rows - 1,
                    &format!("head_{part}"),
                ));
            }
            let logits = b.concat(&logits, 1, &[1, vocabulary as i64, 1, rows - 1], "logits");
            let tokens = b.reduce_argmax(&logits, 1, false, &[1, 1, rows - 1], "tokens");
            b.outputs = vec![tokens];
            vec![feature("tokens", &[1, 1, rows - 1], DType::Int32, false)]
        }
        DFlashHeadMode::BodyOnly => {
            b.outputs = vec![predicted];
            vec![feature(
                "draft_hidden",
                &[1, width as i64, 1, rows - 1],
                DType::Fp16,
                false,
            )]
        }
    };

    let inputs = vec![
        feature(
            "features",
            &[
                1,
                profile.feature_width().expect("validated profile width") as i64,
                1,
                rows,
            ],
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
        feature("anchor", &[1, width as i64, 1, 1], DType::Fp16, false),
        feature(
            "q_cos",
            &[rows, profile.rotary_width as i64],
            DType::Fp16,
            false,
        ),
        feature(
            "q_sin",
            &[rows, profile.rotary_width as i64],
            DType::Fp16,
            false,
        ),
        feature("mask", &[rows, context + rows], DType::Fp16, false),
    ];
    let states = kv_state_features(context, profile);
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
    rows: i64,
    name: &str,
    epsilon: f32,
) -> String {
    let shaped = b.reshape(proj, &[count, head_width, 1, rows], &format!("{name}_4d"));
    let channel_major = b.transpose(
        &shaped,
        &[2, 1, 0, 3],
        &[1, head_width, count, rows],
        &format!("{name}_ch"),
    );
    let normed = rms(
        b,
        &channel_major,
        Some(weight),
        &[1, head_width, count, rows],
        1,
        name,
        epsilon,
    );
    let packed = b.reshape(&normed, &[head_width, count, rows], &format!("{name}_3d"));
    b.transpose(
        &packed,
        &[1, 2, 0],
        &[count, rows, head_width],
        &format!("{name}_rope_in"),
    )
}

fn ingest(
    b: &mut Block,
    fusion: &IngestFusionBinding,
    context: i64,
    rows: i64,
    profile: &DFlashProfile,
) -> Vec<(String, String)> {
    let width = profile.width;
    let head_width = profile.head_width as i64;
    let features = if profile.decoder == DecoderContract::Laguna {
        let taps = profile.target_layers.len() as i64;
        let shape = &[taps, width as i64, rows];
        let reshaped = b.reshape("features", shape, "aux_features");
        let normed = rms(
            b,
            &reshaped,
            None,
            shape,
            1,
            "aux_norm",
            profile.rms_epsilon,
        );
        b.reshape(&normed, &[1, taps * width as i64, 1, rows], "aux_flattened")
    } else {
        "features".to_string()
    };
    let fused = conv(
        b,
        &features,
        &fusion.projection,
        width as i64,
        rows,
        "fused_projection",
    );
    let fused = rms(
        b,
        &fused,
        Some(&fusion.norm),
        &[1, width as i64, 1, rows],
        1,
        "fused_norm",
        profile.rms_epsilon,
    );
    let write_sum = b.reduce_sum("write", &[0], true, &[1, context], "write_sum");
    let one = b.konst_f16("write_one", 1.0);
    let keep = b.sub(&one, &write_sum, &[1, context], "keep");
    let keep = b.reshape(&keep, &[1, context, 1], "keep_3d");
    let put = b.transpose("write", &[1, 0], &[context, rows], "write_transposed");
    let put = b.reshape(&put, &[1, context, rows], "write_3d");
    let mut history = Vec::with_capacity(fusion.layers.len());
    for (index, layer) in fusion.layers.iter().enumerate() {
        let kv_heads = profile.kv_heads[index] as i64;
        let kv_width = kv_heads * head_width;
        let label = format!("ingest_{index}");
        let kv_input = if profile.decoder == DecoderContract::Laguna {
            rms(
                b,
                &fused,
                layer.attn_norm.as_deref(),
                &[1, width as i64, 1, rows],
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
            rows,
            &format!("{label}_k_proj"),
        );
        let k = norm_heads(
            b,
            &k_proj,
            &layer.k_norm,
            kv_heads,
            head_width,
            rows,
            &format!("{label}_k_norm"),
            profile.rms_epsilon,
        );
        let k = rope(
            b,
            &k,
            "ctx_cos",
            "ctx_sin",
            RopeShape {
                heads: kv_heads,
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
            rows,
            &format!("{label}_v_proj"),
        );
        let v = heads(
            b,
            &v_proj,
            kv_heads,
            head_width,
            rows,
            &format!("{label}_v"),
        );
        let mut updated = Vec::with_capacity(2);
        for (kind, value) in [("k", k), ("v", v)] {
            let state = format!("{kind}{index}");
            let old = b.read_state(
                &state,
                &[kv_heads, context, head_width],
                &format!("{label}_{kind}_old"),
            );
            let retained = b.mul(
                &old,
                &keep,
                &[kv_heads, context, head_width],
                &format!("{label}_{kind}_retained"),
            );
            let inserted = b.matmul(
                &put,
                &value,
                false,
                &[kv_heads, context, head_width],
                &format!("{label}_{kind}_inserted"),
            );
            let merged = b.add(
                &retained,
                &inserted,
                &[kv_heads, context, head_width],
                &format!("{label}_{kind}_merged"),
            );
            updated.push(write_state_and_read_back(
                b,
                &state,
                &merged,
                &[kv_heads, context, head_width],
                &format!("{label}_{kind}_updated"),
            ));
        }
        history.push((updated.remove(0), updated.remove(0)));
    }
    history
}

fn draft_block(
    b: &mut Block,
    layers: &[Layer],
    history: &[(String, String)],
    mask_embed: &str,
    context: i64,
    rows: i64,
    profile: &DFlashProfile,
) -> String {
    let width = profile.width;
    let mut x = b.concat(
        &["anchor".into(), mask_embed.into()],
        3,
        &[1, width as i64, 1, rows],
        "block_input",
    );
    for (index, layer) in layers.iter().enumerate() {
        let p = format!("block_{index}");
        let geometry = LayerGeometry {
            profile,
            index,
            context,
            rows,
        };
        let projected = draft_attention(b, &x, layer, &history[index], &geometry, &p);
        let projected = if let Some(weight) = &layer.attn_post_norm {
            rms(
                b,
                &projected,
                Some(weight),
                &[1, width as i64, 1, rows],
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
            &[1, width as i64, 1, rows],
            &format!("{p}_attn_residual"),
        );
        let down = draft_ffn(b, &x, layer, rows, &p, profile, index);
        let down = if let Some(weight) = &layer.ffn_post_norm {
            rms(
                b,
                &down,
                Some(weight),
                &[1, width as i64, 1, rows],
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
            &[1, width as i64, 1, rows],
            &format!("{p}_ffn_residual"),
        );
        if let Some(weight) = &layer.output_scale {
            x = b.mul(
                &x,
                weight,
                &[1, width as i64, 1, rows],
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
    geometry: &LayerGeometry<'_>,
    p: &str,
) -> String {
    let profile = geometry.profile;
    let index = geometry.index;
    let context = geometry.context;
    let rows = geometry.rows;
    let width = profile.width;
    let head_width = profile.head_width as i64;
    let query_heads = profile.query_heads[index] as i64;
    let kv_heads = profile.kv_heads[index] as i64;
    let group = query_heads / kv_heads;
    let query_width = query_heads * head_width;
    let kv_width = kv_heads * head_width;
    let norm = rms(
        b,
        x,
        layer.attn_norm.as_deref(),
        &[1, width as i64, 1, rows],
        1,
        &format!("{p}_attn_norm"),
        profile.rms_epsilon,
    );
    let q_proj = conv(
        b,
        &norm,
        &layer.q,
        query_width,
        rows,
        &format!("{p}_q_proj"),
    );
    let k_proj = conv(b, &norm, &layer.k, kv_width, rows, &format!("{p}_k_proj"));
    let v_proj = conv(b, &norm, &layer.v, kv_width, rows, &format!("{p}_v_proj"));
    let v = heads(b, &v_proj, kv_heads, head_width, rows, &format!("{p}_v"));
    let q = norm_heads(
        b,
        &q_proj,
        &layer.q_norm,
        query_heads,
        head_width,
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
        rows,
        &format!("{p}_k_norm"),
        profile.rms_epsilon,
    );
    let q = rope(
        b,
        &q,
        "q_cos",
        "q_sin",
        RopeShape {
            heads: query_heads,
            head_width,
            rotary_width: profile.rotary_width as i64,
            rows,
        },
        &format!("{p}_q_rope"),
    );
    let k = rope(
        b,
        &k,
        "q_cos",
        "q_sin",
        RopeShape {
            heads: kv_heads,
            head_width,
            rotary_width: profile.rotary_width as i64,
            rows,
        },
        &format!("{p}_k_rope"),
    );
    let query = b.reshape(
        &q,
        &[kv_heads, group * rows, head_width],
        &format!("{p}_query"),
    );
    let scores_history = b.matmul(
        &query,
        &history.0,
        true,
        &[kv_heads, group * rows, context],
        &format!("{p}_history_score"),
    );
    let scores_block = b.matmul(
        &query,
        &k,
        true,
        &[kv_heads, group * rows, rows],
        &format!("{p}_block_score"),
    );
    let score = b.concat(
        &[scores_history, scores_block],
        2,
        &[kv_heads, group * rows, context + rows],
        &format!("{p}_score"),
    );
    let score = b.reshape(
        &score,
        &[kv_heads, group, rows, context + rows],
        &format!("{p}_score_4d"),
    );
    let scale = b.konst_f16(&format!("{p}_attention_scale"), profile.attention_scale);
    let score = b.mul(
        &score,
        &scale,
        &[kv_heads, group, rows, context + rows],
        &format!("{p}_scaled_score"),
    );
    let score = b.add(
        &score,
        "mask",
        &[kv_heads, group, rows, context + rows],
        &format!("{p}_masked_score"),
    );
    let prob = b.softmax(
        &score,
        -1,
        &[kv_heads, group, rows, context + rows],
        &format!("{p}_prob"),
        false,
    );
    let prob = b.reshape(
        &prob,
        &[kv_heads, group * rows, context + rows],
        &format!("{p}_prob_3d"),
    );
    let ph = b.slice(
        &prob,
        &[0, 0, 0],
        &[kv_heads as i32, (group * rows) as i32, context as i32],
        &[kv_heads, group * rows, context],
        &format!("{p}_prob_history"),
    );
    let pb = b.slice(
        &prob,
        &[0, 0, context as i32],
        &[
            kv_heads as i32,
            (group * rows) as i32,
            (context + rows) as i32,
        ],
        &[kv_heads, group * rows, rows],
        &format!("{p}_prob_block"),
    );
    let ah = b.matmul(
        &ph,
        &history.1,
        false,
        &[kv_heads, group * rows, head_width],
        &format!("{p}_attn_history"),
    );
    let ab = b.matmul(
        &pb,
        &v,
        false,
        &[kv_heads, group * rows, head_width],
        &format!("{p}_attn_block"),
    );
    let attended = b.add(
        &ah,
        &ab,
        &[kv_heads, group * rows, head_width],
        &format!("{p}_attended"),
    );
    let attended = b.reshape(
        &attended,
        &[query_heads, rows, head_width],
        &format!("{p}_attended_heads"),
    );
    let attended = b.transpose(
        &attended,
        &[0, 2, 1],
        &[query_heads, head_width, rows],
        &format!("{p}_attended_transposed"),
    );
    let attended = b.reshape(
        &attended,
        &[1, query_heads * head_width, 1, rows],
        &format!("{p}_attended_conv"),
    );
    let attended = if let Some((gate_weight, gate_width)) = &layer.attn_gate {
        let gate_width = *gate_width as i64;
        let gate = conv(
            b,
            &norm,
            gate_weight,
            gate_width,
            rows,
            &format!("{p}_gate_proj"),
        );
        let gate = b.softplus(
            &gate,
            &[1, gate_width, 1, rows],
            &format!("{p}_gate_softplus"),
        );
        if gate_width == query_heads {
            let shaped = b.reshape(
                &attended,
                &[query_heads, head_width, rows],
                &format!("{p}_gated_heads"),
            );
            let gate = b.reshape(&gate, &[query_heads, 1, rows], &format!("{p}_gate_heads"));
            let gated = b.mul(
                &shaped,
                &gate,
                &[query_heads, head_width, rows],
                &format!("{p}_attn_gated"),
            );
            b.reshape(
                &gated,
                &[1, query_width, 1, rows],
                &format!("{p}_gated_conv"),
            )
        } else {
            b.mul(
                &attended,
                &gate,
                &[1, query_width, 1, rows],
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
        rows,
        &format!("{p}_output_proj"),
    );
    if profile.value_scale == 1.0 {
        projected
    } else {
        let scale = b.konst_f16(&format!("{p}_value_scale"), profile.value_scale);
        b.mul(
            &projected,
            &scale,
            &[1, width as i64, 1, rows],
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
