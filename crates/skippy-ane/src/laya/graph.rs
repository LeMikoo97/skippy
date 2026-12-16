//! Multi-function MIL graph builder for Laya ModernBERT encoder and head transformer.

use anyhow::{Result, bail};
use mil_spec::{Block, DType, NVT, TensorType, ValueType, encode_model};

use crate::mil_common::{
    RopeShape, conv1x1 as conv, feature, heads, merge_multifunction_specs, rope,
};

use super::gguf::LayaProfile;
use super::weights::{LayaBlobWeights, LayaEncoderBlobLayer, LayaHeadBlobLayer};

/// Metadata for one compiled sequence-length function inside the multi-function `.mlmodelc`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LayaBucketSpec {
    pub function_name: String,
    pub seq_len: usize,
}

struct BoundEncoderLayer {
    attn_norm: Option<String>,
    attn_qkv: String,
    attn_output: String,
    ffn_norm: String,
    ffn_up: String,
    ffn_down: String,
}

struct BoundHeadLayer {
    attn_norm_w: String,
    attn_norm_b: String,
    attn_qkv_w: String,
    attn_qkv_b: String,
    attn_output_w: String,
    attn_output_b: String,
    ffn_norm_w: String,
    ffn_norm_b: String,
    ffn_up_w: String,
    ffn_up_b: String,
    ffn_down_w: String,
    ffn_down_b: String,
}

/// Builds a multi-function Core ML MIL program over static sequence buckets `buckets`.
pub(super) fn build(
    weights: &LayaBlobWeights,
    profile: &LayaProfile,
    buckets: &[usize],
) -> Result<(Vec<u8>, Vec<LayaBucketSpec>)> {
    if buckets.is_empty() {
        bail!("Laya conversion requires at least one sequence bucket");
    }
    let mut specs = Vec::with_capacity(buckets.len());
    let mut bucket_meta = Vec::with_capacity(buckets.len());
    for (idx, &seq_len) in buckets.iter().enumerate() {
        let fn_name = if idx == 0 {
            "main".to_owned()
        } else {
            format!("seq_{seq_len}")
        };
        specs.push((
            fn_name.clone(),
            build_bucket_spec(weights, profile, seq_len),
        ));
        bucket_meta.push(LayaBucketSpec {
            function_name: fn_name,
            seq_len,
        });
    }
    if specs.len() == 1 {
        return Ok((specs.remove(0).1, bucket_meta));
    }
    let refs: Vec<(&str, &[u8])> = specs
        .iter()
        .map(|(n, s)| (n.as_str(), s.as_slice()))
        .collect();
    let merged = merge_multifunction_specs(&refs, "main")?;
    Ok((merged, bucket_meta))
}

fn build_bucket_spec(weights: &LayaBlobWeights, profile: &LayaProfile, seq_len: usize) -> Vec<u8> {
    let c = profile.n_embd as i64;
    let s = seq_len as i64;
    let n_head = profile.n_head as i64;
    let d = profile.n_embd_head as i64;
    let n_ff = profile.n_ff as i64;
    let kq_scale = 1.0 / (profile.n_embd_head as f32).sqrt();

    let mut b = Block::new();
    let token_embd_norm = weights
        .token_embd_norm
        .as_ref()
        .map(|w| w.bind(&mut b, "token_embd_norm.weight"));
    let output_norm = weights
        .output_norm
        .as_ref()
        .map(|w| w.bind(&mut b, "output_norm.weight"));
    let enc_layers = bind_encoder_layers(&mut b, &weights.encoder_layers);
    let head_layers = bind_head_layers(&mut b, &weights.head_layers);

    let mut x = if let Some(norm_w) = &token_embd_norm {
        b.layer_norm(
            "embeds",
            &[1],
            Some(norm_w),
            None,
            profile.norm_eps,
            &[1, c, 1, s],
            "token_embd_norm",
        )
    } else {
        "embeds".to_owned()
    };

    let distinct_swa_rope = profile.has_distinct_swa_rope();
    for (il, layer) in enc_layers.iter().enumerate() {
        let p = format!("enc_{il}");
        let attn_in = if let Some(norm_w) = &layer.attn_norm {
            b.layer_norm(
                &x,
                &[1],
                Some(norm_w),
                None,
                profile.norm_eps,
                &[1, c, 1, s],
                &format!("{p}_attn_norm"),
            )
        } else {
            x.clone()
        };
        let is_swa = profile.is_swa_layer(il);
        let (cos_in, sin_in) = if is_swa && distinct_swa_rope {
            ("cos_swa", "sin_swa")
        } else {
            ("cos", "sin")
        };
        let mask_in = if is_swa { "mask_swa" } else { "mask" };
        let attn_out = build_mha(
            &mut b,
            &attn_in,
            &layer.attn_qkv,
            None,
            &layer.attn_output,
            None,
            Some((cos_in, sin_in)),
            mask_in,
            c,
            n_head,
            d,
            s,
            kq_scale,
            &p,
        );
        x = b.add(&x, &attn_out, &[1, c, 1, s], &format!("{p}_attn_res"));

        let ffn_in = b.layer_norm(
            &x,
            &[1],
            Some(&layer.ffn_norm),
            None,
            profile.norm_eps,
            &[1, c, 1, s],
            &format!("{p}_ffn_norm"),
        );
        let up_proj = conv(
            &mut b,
            &ffn_in,
            &layer.ffn_up,
            2 * n_ff,
            s,
            &format!("{p}_ffn_up"),
        );
        let gate = b.slice(
            &up_proj,
            &[0, 0, 0, 0],
            &[1, n_ff as i32, 1, s as i32],
            &[1, n_ff, 1, s],
            &format!("{p}_ffn_gate"),
        );
        let value = b.slice(
            &up_proj,
            &[0, n_ff as i32, 0, 0],
            &[1, (2 * n_ff) as i32, 1, s as i32],
            &[1, n_ff, 1, s],
            &format!("{p}_ffn_val"),
        );
        let gate_act = b.gelu(&gate, false, &[1, n_ff, 1, s], &format!("{p}_ffn_gelu"));
        let geglu = b.mul(
            &gate_act,
            &value,
            &[1, n_ff, 1, s],
            &format!("{p}_ffn_geglu"),
        );
        let down = conv(
            &mut b,
            &geglu,
            &layer.ffn_down,
            c,
            s,
            &format!("{p}_ffn_down"),
        );
        x = b.add(&x, &down, &[1, c, 1, s], &format!("{p}_ffn_res"));
    }

    if let Some(norm_w) = &output_norm {
        x = b.layer_norm(
            &x,
            &[1],
            Some(norm_w),
            None,
            profile.norm_eps,
            &[1, c, 1, s],
            "enc_output_norm",
        );
    }

    let final_is_hidden = head_layers.is_empty();
    let type_added_name = if final_is_hidden {
        "hidden".to_owned()
    } else {
        "head_input".to_owned()
    };
    x = b.add(&x, "type_emb", &[1, c, 1, s], &type_added_name);

    let last_head = head_layers.len().saturating_sub(1);
    for (il, layer) in head_layers.iter().enumerate() {
        let p = format!("head_{il}");
        let attn_in = b.layer_norm(
            &x,
            &[1],
            Some(&layer.attn_norm_w),
            Some(&layer.attn_norm_b),
            profile.norm_eps,
            &[1, c, 1, s],
            &format!("{p}_attn_norm"),
        );
        let attn_out = build_mha(
            &mut b,
            &attn_in,
            &layer.attn_qkv_w,
            Some(&layer.attn_qkv_b),
            &layer.attn_output_w,
            Some(&layer.attn_output_b),
            None,
            "mask",
            c,
            n_head,
            d,
            s,
            kq_scale,
            &p,
        );
        x = b.add(&x, &attn_out, &[1, c, 1, s], &format!("{p}_attn_res"));

        let ffn_in = b.layer_norm(
            &x,
            &[1],
            Some(&layer.ffn_norm_w),
            Some(&layer.ffn_norm_b),
            profile.norm_eps,
            &[1, c, 1, s],
            &format!("{p}_ffn_norm"),
        );
        let up = conv(
            &mut b,
            &ffn_in,
            &layer.ffn_up_w,
            4 * c,
            s,
            &format!("{p}_ffn_up"),
        );
        let up = b.add(
            &up,
            &layer.ffn_up_b,
            &[1, 4 * c, 1, s],
            &format!("{p}_ffn_up_b"),
        );
        let act = b.relu(&up, &[1, 4 * c, 1, s], &format!("{p}_ffn_relu"));
        let down = conv(
            &mut b,
            &act,
            &layer.ffn_down_w,
            c,
            s,
            &format!("{p}_ffn_down"),
        );
        let down = b.add(
            &down,
            &layer.ffn_down_b,
            &[1, c, 1, s],
            &format!("{p}_ffn_down_b"),
        );
        let res_name = if il == last_head {
            "hidden".to_owned()
        } else {
            format!("{p}_ffn_res")
        };
        x = b.add(&x, &down, &[1, c, 1, s], &res_name);
    }

    b.outputs = vec![x];

    let mut inputs = vec![
        feature("embeds", &[1, c, 1, s], DType::Fp16, false),
        feature("type_emb", &[1, c, 1, 1], DType::Fp16, false),
        feature("cos", &[s, d], DType::Fp16, false),
        feature("sin", &[s, d], DType::Fp16, false),
        feature("mask", &[s, s], DType::Fp16, false),
    ];
    if profile.uses_swa() {
        inputs.push(feature("mask_swa", &[s, s], DType::Fp16, false));
        if distinct_swa_rope {
            inputs.push(feature("cos_swa", &[s, d], DType::Fp16, false));
            inputs.push(feature("sin_swa", &[s, d], DType::Fp16, false));
        }
    }
    let fn_inputs: Vec<NVT> = inputs
        .iter()
        .map(|f| NVT {
            name: f.name.clone(),
            ty: ValueType::Tensor(TensorType::f16(&f.shape)),
        })
        .collect();
    let outputs = [feature("hidden", &[1, c, 1, s], DType::Fp16, false)];
    let meta = mil_spec::ModelMeta::new(9, "CoreML8")
        .creator("Skippy Rust Laya converter")
        .description("Laya ModernBERT encoder and head transformer on Apple Neural Engine")
        .user_meta("skippy.laya.layers", &profile.n_layer.to_string())
        .user_meta(
            "skippy.laya.head_layers",
            &profile.n_head_layers.to_string(),
        )
        .user_meta("skippy.laya.seq_len", &seq_len.to_string());
    encode_model(&inputs, &outputs, &[], &b, &fn_inputs, &meta)
}

#[allow(clippy::too_many_arguments)]
fn build_mha(
    b: &mut Block,
    x: &str,
    qkv_w: &str,
    qkv_b: Option<&str>,
    out_w: &str,
    out_b: Option<&str>,
    rope_pair: Option<(&str, &str)>,
    mask: &str,
    c: i64,
    n_head: i64,
    d: i64,
    s: i64,
    kq_scale: f32,
    p: &str,
) -> String {
    let mut qkv = conv(b, x, qkv_w, 3 * c, s, &format!("{p}_qkv"));
    if let Some(bias) = qkv_b {
        qkv = b.add(&qkv, bias, &[1, 3 * c, 1, s], &format!("{p}_qkv_b"));
    }
    let q_proj = b.slice(
        &qkv,
        &[0, 0, 0, 0],
        &[1, c as i32, 1, s as i32],
        &[1, c, 1, s],
        &format!("{p}_q_proj"),
    );
    let k_proj = b.slice(
        &qkv,
        &[0, c as i32, 0, 0],
        &[1, (2 * c) as i32, 1, s as i32],
        &[1, c, 1, s],
        &format!("{p}_k_proj"),
    );
    let v_proj = b.slice(
        &qkv,
        &[0, (2 * c) as i32, 0, 0],
        &[1, (3 * c) as i32, 1, s as i32],
        &[1, c, 1, s],
        &format!("{p}_v_proj"),
    );
    let mut q = heads(b, &q_proj, n_head, d, s, &format!("{p}_q"));
    let mut k = heads(b, &k_proj, n_head, d, s, &format!("{p}_k"));
    let v = heads(b, &v_proj, n_head, d, s, &format!("{p}_v"));
    if let Some((cos, sin)) = rope_pair {
        q = rope(
            b,
            &q,
            cos,
            sin,
            RopeShape {
                heads: n_head,
                head_width: d,
                rotary_width: d,
                rows: s,
            },
            &format!("{p}_q_rope"),
        );
        k = rope(
            b,
            &k,
            cos,
            sin,
            RopeShape {
                heads: n_head,
                head_width: d,
                rotary_width: d,
                rows: s,
            },
            &format!("{p}_k_rope"),
        );
    }
    let scores = b.matmul(&q, &k, true, &[n_head, s, s], &format!("{p}_scores"));
    let scale = b.konst_f16(&format!("{p}_scale"), kq_scale);
    let scaled = b.mul(&scores, &scale, &[n_head, s, s], &format!("{p}_scaled"));
    let masked = b.add(&scaled, mask, &[n_head, s, s], &format!("{p}_masked"));
    let probs = b.softmax(&masked, -1, &[n_head, s, s], &format!("{p}_probs"), false);
    let attended = b.matmul(&probs, &v, false, &[n_head, s, d], &format!("{p}_attended"));
    let attended_t = b.transpose(
        &attended,
        &[0, 2, 1],
        &[n_head, d, s],
        &format!("{p}_attn_t"),
    );
    let attended_flat = b.reshape(&attended_t, &[1, c, 1, s], &format!("{p}_attn_flat"));
    let mut out = conv(b, &attended_flat, out_w, c, s, &format!("{p}_attn_out"));
    if let Some(bias) = out_b {
        out = b.add(&out, bias, &[1, c, 1, s], &format!("{p}_attn_out_b"));
    }
    out
}

fn bind_encoder_layers(b: &mut Block, layers: &[LayaEncoderBlobLayer]) -> Vec<BoundEncoderLayer> {
    layers
        .iter()
        .enumerate()
        .map(|(il, layer)| BoundEncoderLayer {
            attn_norm: layer
                .attn_norm
                .as_ref()
                .map(|w| w.bind(b, &format!("blk.{il}.attn_norm.weight"))),
            attn_qkv: layer.attn_qkv.bind(b, &format!("blk.{il}.attn_qkv.weight")),
            attn_output: layer
                .attn_output
                .bind(b, &format!("blk.{il}.attn_output.weight")),
            ffn_norm: layer.ffn_norm.bind(b, &format!("blk.{il}.ffn_norm.weight")),
            ffn_up: layer.ffn_up.bind(b, &format!("blk.{il}.ffn_up.weight")),
            ffn_down: layer.ffn_down.bind(b, &format!("blk.{il}.ffn_down.weight")),
        })
        .collect()
}

fn bind_head_layers(b: &mut Block, layers: &[LayaHeadBlobLayer]) -> Vec<BoundHeadLayer> {
    layers
        .iter()
        .enumerate()
        .map(|(il, layer)| BoundHeadLayer {
            attn_norm_w: layer
                .attn_norm_w
                .bind(b, &format!("head.{il}.attn_norm.weight")),
            attn_norm_b: layer
                .attn_norm_b
                .bind(b, &format!("head.{il}.attn_norm.bias")),
            attn_qkv_w: layer
                .attn_qkv_w
                .bind(b, &format!("head.{il}.attn_qkv.weight")),
            attn_qkv_b: layer
                .attn_qkv_b
                .bind(b, &format!("head.{il}.attn_qkv.bias")),
            attn_output_w: layer
                .attn_output_w
                .bind(b, &format!("head.{il}.attn_output.weight")),
            attn_output_b: layer
                .attn_output_b
                .bind(b, &format!("head.{il}.attn_output.bias")),
            ffn_norm_w: layer
                .ffn_norm_w
                .bind(b, &format!("head.{il}.ffn_norm.weight")),
            ffn_norm_b: layer
                .ffn_norm_b
                .bind(b, &format!("head.{il}.ffn_norm.bias")),
            ffn_up_w: layer.ffn_up_w.bind(b, &format!("head.{il}.ffn_up.weight")),
            ffn_up_b: layer.ffn_up_b.bind(b, &format!("head.{il}.ffn_up.bias")),
            ffn_down_w: layer
                .ffn_down_w
                .bind(b, &format!("head.{il}.ffn_down.weight")),
            ffn_down_b: layer
                .ffn_down_b
                .bind(b, &format!("head.{il}.ffn_down.bias")),
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use std::num::NonZeroUsize;

    use crate::WeightQuant;
    use crate::laya::gguf::{
        LAYA_DEFAULT_BUCKETS, LayaGguf, SyntheticLayaConfig, write_synthetic_laya_gguf,
    };

    use super::*;

    #[test]
    fn builds_multifunction_graph_across_quants_and_skips_blk0_norm() {
        let dir = tempfile::tempdir().unwrap();
        let gguf_path = dir.path().join("laya.gguf");
        write_synthetic_laya_gguf(
            &gguf_path,
            &SyntheticLayaConfig {
                n_vocab: 64,
                n_embd: 64,
                n_layer: 4,
                n_head: 2,
                n_ff: 128,
                n_head_layers: 2,
                n_swa: 16,
                swa_pattern: 3,
                rope_freq_base: 160_000.0,
                rope_freq_base_swa: 10_000.0,
                ..Default::default()
            },
        )
        .unwrap();
        let laya_gguf = LayaGguf::open(&gguf_path).unwrap();
        let buckets = laya_gguf
            .profile
            .resolve_buckets(&LAYA_DEFAULT_BUCKETS)
            .unwrap();
        assert_eq!(buckets, vec![64, 128, 256, 512]);

        let quants = [
            WeightQuant::Int8PerChannel,
            WeightQuant::Lut4PerChannel,
            WeightQuant::Int4Blockwise {
                group_size: NonZeroUsize::new(32).unwrap(),
            },
        ];
        for (idx, quant) in quants.into_iter().enumerate() {
            let weight_path = dir.path().join(format!("weight_{idx}.bin"));
            let weights =
                LayaBlobWeights::write_from_gguf(&laya_gguf, &weight_path, quant).unwrap();
            let (spec, meta) = build(&weights, &laya_gguf.profile, &buckets).unwrap();
            assert_eq!(
                meta.iter()
                    .map(|b| b.function_name.as_str())
                    .collect::<Vec<_>>(),
                vec!["main", "seq_128", "seq_256", "seq_512"]
            );
            let decoded = mil_spec::proto::decode(&spec).unwrap();
            let prog = decoded.msg(502).unwrap();
            let fn_names: Vec<_> = prog.map_entries(2).into_iter().map(|(k, _)| k).collect();
            assert_eq!(fn_names, vec!["main", "seq_128", "seq_256", "seq_512"]);

            let has_tok = |s: &str| spec.windows(s.len()).any(|w| w == s.as_bytes());
            assert!(!has_tok("enc_0_attn_norm"));
            assert!(!has_tok("blk.0.attn_norm.weight"));
            assert!(has_tok("enc_1_attn_norm"));
            assert!(has_tok("enc_1_q_rope"));
            assert!(has_tok("cos_swa"));
            assert!(has_tok("mask_swa"));
            assert!(has_tok("head_0_ffn_relu"));
            assert!(!has_tok("token_embd.weight"));
        }
    }
}
