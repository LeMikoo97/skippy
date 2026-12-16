//! Core ML MIL conversion and ANE placement check for batched target verification.

use std::path::{Path, PathBuf};

use anyhow::{Context, Result, bail};
use mil_spec::{
    Block, DType, ModelMeta, NVT, TensorType, ValueType, encode_model, write_mlpackage_stream,
};
use serde_json::json;

use crate::mil_common::{
    BlobWeights, RopeShape, compile_package, conv1x1, feature, heads, install_artifacts,
    output_parent, rms_norm, rope, sha256_file, validate_output_destinations,
};

use super::profile::{TargetLayerWeights, TargetModelWeights, TargetVerifierProfile};

/// Inputs and destination `.mlpackage` path for batched target verifier conversion.
pub struct TargetConversionOptions {
    pub profile: TargetVerifierProfile,
    pub weights: TargetModelWeights,
    pub out: PathBuf,
    pub gguf_sha256: Option<String>,
}

/// Artifact bundle emitted beside `--out`.
#[derive(Clone, Debug)]
pub struct TargetConversionArtifacts {
    pub mlpackage: PathBuf,
    pub mlmodelc: PathBuf,
    pub manifest: PathBuf,
    pub weights_bin: PathBuf,
    pub neural_operations: usize,
    pub neural_operations_on_ane: usize,
}

struct EncodedLayer {
    attn_norm: String,
    q: String,
    k: String,
    v: String,
    o: String,
    q_norm: Option<String>,
    k_norm: Option<String>,
    ffn_norm: String,
    gate: String,
    up: String,
    down: String,
}

/// Convert a dense transformer model into a stateful batched verifier `.mlpackage`
/// + `.mlmodelc` and verify ANE placement.
pub fn convert_target_verifier(
    options: &TargetConversionOptions,
) -> Result<TargetConversionArtifacts> {
    if options.out.extension().is_none_or(|ext| ext != "mlpackage") {
        bail!("target verifier --out must end in .mlpackage");
    }
    let compiled = options.out.with_extension("mlmodelc");
    let manifest_path = options.out.with_extension("json");
    let weights_bin = options.out.with_extension("weights.f32");
    validate_output_destinations(&[&options.out, &compiled, &manifest_path, &weights_bin])?;

    let parent = output_parent(&options.out);
    let staging =
        tempfile::tempdir_in(parent).context("create target verifier staging directory")?;
    let package = staging.path().join("target_verifier.mlpackage");
    let staged_weights = staging.path().join("target_verifier.weights.f32");
    options
        .weights
        .write_f32_file(&staged_weights, &options.profile)?;

    let weight_path = package.join("Data/com.apple.CoreML/weights/weight.bin");
    std::fs::create_dir_all(weight_path.parent().expect("weight path has parent"))?;
    let mut blob = BlobWeights::create(&weight_path)?;
    let spec = build_target_verifier_mil_graph(&mut blob, &options.profile, &options.weights)?;
    blob.finish()?;
    write_mlpackage_stream(&package, &spec, Some(&weight_path))?;

    let compiled_temp = compile_package(&package)?;
    #[cfg(target_os = "macos")]
    let placement = crate::mil_common::inspect_ane_placement(&compiled_temp, "target_verifier")?;
    #[cfg(not(target_os = "macos"))]
    let placement = crate::mil_common::PlacementReport {
        neural_operations: 0,
        neural_operations_on_ane: 0,
    };

    let mut manifest = json!({
        "format_version": 1,
        "workload": "target_verifier",
        "weights_sha256": sha256_file(&staged_weights)?,
        "profile": options.profile,
        "compiled_model": compiled
            .file_name()
            .context("compiled model has no name")?
            .to_string_lossy(),
        "neural_operations": placement.neural_operations,
        "neural_operations_on_ane": placement.neural_operations_on_ane,
    });
    if let Some(gguf_sha256) = &options.gguf_sha256 {
        manifest
            .as_object_mut()
            .expect("manifest is an object")
            .insert("gguf_sha256".into(), json!(gguf_sha256));
    }

    let staged_manifest = staging.path().join("target_verifier.json");
    std::fs::write(&staged_manifest, serde_json::to_vec_pretty(&manifest)?)?;
    install_artifacts(&[
        (&package, &options.out),
        (&compiled_temp, &compiled),
        (&staged_weights, &weights_bin),
        (&staged_manifest, &manifest_path),
    ])?;

    Ok(TargetConversionArtifacts {
        mlpackage: options.out.clone(),
        mlmodelc: compiled,
        manifest: manifest_path,
        weights_bin,
        neural_operations: placement.neural_operations,
        neural_operations_on_ane: placement.neural_operations_on_ane,
    })
}

/// Load a dense transformer GGUF and compile its batched ANE target verifier.
pub fn convert_target_verifier_from_gguf(
    gguf_path: &Path,
    context: usize,
    window_tokens: usize,
    out: &Path,
) -> Result<TargetConversionArtifacts> {
    let (profile, weights) = TargetModelWeights::from_gguf_path(gguf_path, context, window_tokens)?;
    let gguf_sha256 = sha256_file(gguf_path)?;
    convert_target_verifier(&TargetConversionOptions {
        profile,
        weights,
        out: out.to_path_buf(),
        gguf_sha256: Some(gguf_sha256),
    })
}

pub(crate) fn build_target_verifier_mil_graph(
    blob: &mut BlobWeights,
    profile: &TargetVerifierProfile,
    weights: &TargetModelWeights,
) -> Result<Vec<u8>> {
    let h = profile.hidden_size as i64;
    let w = profile.window_tokens as i64;
    let c = profile.context as i64;
    let v = profile.vocab_size;

    let mut b = Block::new();
    let output_norm_w = blob.tensor_f16(
        &mut b,
        "output_norm.weight",
        &weights.output_norm,
        &[1, h, 1, 1],
    )?;
    let mut layers = Vec::with_capacity(profile.layers);
    for (idx, layer) in weights.layers.iter().enumerate() {
        layers.push(encode_layer_weights(blob, &mut b, idx, profile, layer)?);
    }
    let head_parts = encode_head_weights(blob, &mut b, v, profile.hidden_size, &weights.lm_head)?;

    let write_sum = b.reduce_sum("write", &[0], true, &[1, c], "kv_write_sum");
    let one = b.konst_f16("kv_write_one", 1.0);
    let keep = b.sub(&one, &write_sum, &[1, c], "kv_keep");
    let keep = b.reshape(&keep, &[1, c, 1], "kv_keep_3d");
    let put = b.transpose("write", &[1, 0], &[c, w], "kv_write_t");
    let put = b.reshape(&put, &[1, c, w], "kv_put_3d");

    let mut hidden = "x".to_string();
    for (idx, layer) in layers.iter().enumerate() {
        let p = format!("blk_{idx}");
        let attended = encode_attention(&mut b, &hidden, layer, &keep, &put, idx, profile, &p);
        let after_attn = b.add(&hidden, &attended, &[1, h, 1, w], &format!("{p}_attn_res"));
        let ffn_out = encode_ffn(&mut b, &after_attn, layer, profile, &p);
        hidden = b.add(
            &after_attn,
            &ffn_out,
            &[1, h, 1, w],
            &format!("{p}_ffn_res"),
        );
    }

    let normed = rms_norm(
        &mut b,
        &hidden,
        &output_norm_w,
        &[1, h, 1, w],
        1,
        "output_norm",
        profile.rms_epsilon,
    );
    let mut logits = Vec::with_capacity(head_parts.len());
    for (part, (weight, out_dim)) in head_parts.iter().enumerate() {
        logits.push(conv1x1(
            &mut b,
            &normed,
            weight,
            *out_dim as i64,
            w,
            &format!("lm_head_{part}"),
        ));
    }
    let logits = if logits.len() == 1 {
        logits.pop().expect("single head part")
    } else {
        b.concat(&logits, 1, &[1, v as i64, 1, w], "logits")
    };
    let tokens = b.reduce_argmax(&logits, 1, false, &[1, 1, w], "tokens");
    b.outputs = vec![tokens];

    let inputs = vec![
        feature("x", &[1, h, 1, w], DType::Fp16, false),
        feature("write", &[w, c], DType::Fp16, false),
        feature(
            "pos_cos",
            &[w, profile.rotary_dim as i64],
            DType::Fp16,
            false,
        ),
        feature(
            "pos_sin",
            &[w, profile.rotary_dim as i64],
            DType::Fp16,
            false,
        ),
        feature("mask", &[w, c], DType::Fp16, false),
    ];
    let mut states = Vec::with_capacity(profile.layers * 2);
    let kv_heads = profile.kv_heads as i64;
    let head_dim = profile.head_dim as i64;
    for idx in 0..profile.layers {
        for kind in ["k", "v"] {
            states.push(feature(
                &format!("{kind}{idx}"),
                &[kv_heads, c, head_dim],
                DType::Fp16,
                true,
            ));
        }
    }
    let fn_inputs = inputs
        .iter()
        .map(|f| NVT {
            name: f.name.clone(),
            ty: ValueType::Tensor(TensorType::f16(&f.shape)),
        })
        .chain(states.iter().map(|f| NVT {
            name: f.name.clone(),
            ty: ValueType::State(TensorType::f16(&f.shape)),
        }))
        .collect::<Vec<_>>();
    let outputs = [feature("tokens", &[1, 1, w], DType::Int32, false)];
    let meta = ModelMeta::new(9, "CoreML8")
        .creator("Skippy Rust target verifier converter")
        .description("Batched speculative target verifier on Apple Neural Engine")
        .user_meta("skippy.verifier.layers", &profile.layers.to_string());
    Ok(encode_model(
        &inputs, &outputs, &states, &b, &fn_inputs, &meta,
    ))
}

fn encode_layer_weights(
    blob: &mut BlobWeights,
    b: &mut Block,
    idx: usize,
    profile: &TargetVerifierProfile,
    layer: &TargetLayerWeights,
) -> Result<EncodedLayer> {
    let h = profile.hidden_size;
    let m = profile.intermediate_size;
    let q_w = profile.query_width();
    let kv_w = profile.kv_width();
    let d = profile.head_dim as i64;
    let p = format!("blk.{idx}.");
    Ok(EncodedLayer {
        attn_norm: blob.tensor_f16(
            b,
            &format!("{p}attn_norm.weight"),
            &layer.attn_norm,
            &[1, h as i64, 1, 1],
        )?,
        q: blob.matrix_q8(b, &format!("{p}attn_q.weight"), q_w, h, &layer.q_proj)?,
        k: blob.matrix_q8(b, &format!("{p}attn_k.weight"), kv_w, h, &layer.k_proj)?,
        v: blob.matrix_q8(b, &format!("{p}attn_v.weight"), kv_w, h, &layer.v_proj)?,
        o: blob.matrix_q8(b, &format!("{p}attn_output.weight"), h, q_w, &layer.o_proj)?,
        q_norm: layer
            .q_norm
            .as_ref()
            .map(|vals| blob.tensor_f16(b, &format!("{p}attn_q_norm.weight"), vals, &[d]))
            .transpose()?,
        k_norm: layer
            .k_norm
            .as_ref()
            .map(|vals| blob.tensor_f16(b, &format!("{p}attn_k_norm.weight"), vals, &[d]))
            .transpose()?,
        ffn_norm: blob.tensor_f16(
            b,
            &format!("{p}ffn_norm.weight"),
            &layer.ffn_norm,
            &[1, h as i64, 1, 1],
        )?,
        gate: blob.matrix_q8(b, &format!("{p}ffn_gate.weight"), m, h, &layer.ffn_gate)?,
        up: blob.matrix_q8(b, &format!("{p}ffn_up.weight"), m, h, &layer.ffn_up)?,
        down: blob.matrix_q8(b, &format!("{p}ffn_down.weight"), h, m, &layer.ffn_down)?,
    })
}

fn encode_head_weights(
    blob: &mut BlobWeights,
    b: &mut Block,
    vocab: usize,
    hidden: usize,
    values: &[f32],
) -> Result<Vec<(String, usize)>> {
    let chunk = vocab.div_ceil(8).max(1);
    (0..vocab.div_ceil(chunk))
        .map(|part| {
            let start = part * chunk * hidden;
            let count = chunk.min(vocab - part * chunk);
            let w = blob.matrix_q8(
                b,
                &format!("output.weight.{part}"),
                count,
                hidden,
                &values[start..start + count * hidden],
            )?;
            Ok((w, count))
        })
        .collect()
}

#[allow(clippy::too_many_arguments)]
fn encode_attention(
    b: &mut Block,
    x: &str,
    layer: &EncodedLayer,
    keep: &str,
    put: &str,
    layer_idx: usize,
    profile: &TargetVerifierProfile,
    p: &str,
) -> String {
    let h = profile.hidden_size as i64;
    let w = profile.window_tokens as i64;
    let c = profile.context as i64;
    let hq = profile.query_heads as i64;
    let hkv = profile.kv_heads as i64;
    let d = profile.head_dim as i64;
    let g = hq / hkv;
    let dr = profile.rotary_dim as i64;

    let norm = rms_norm(
        b,
        x,
        &layer.attn_norm,
        &[1, h, 1, w],
        1,
        &format!("{p}_anorm"),
        profile.rms_epsilon,
    );
    let qp = conv1x1(b, &norm, &layer.q, hq * d, w, &format!("{p}_qp"));
    let kp = conv1x1(b, &norm, &layer.k, hkv * d, w, &format!("{p}_kp"));
    let vp = conv1x1(b, &norm, &layer.v, hkv * d, w, &format!("{p}_vp"));
    let q = heads(b, &qp, hq, d, w, &format!("{p}_qh"));
    let k = heads(b, &kp, hkv, d, w, &format!("{p}_kh"));
    let v = heads(b, &vp, hkv, d, w, &format!("{p}_vh"));

    let q = if let Some(qn) = &layer.q_norm {
        rms_norm(
            b,
            &q,
            qn,
            &[hq, w, d],
            2,
            &format!("{p}_qnorm"),
            profile.rms_epsilon,
        )
    } else {
        q
    };
    let k = if let Some(kn) = &layer.k_norm {
        rms_norm(
            b,
            &k,
            kn,
            &[hkv, w, d],
            2,
            &format!("{p}_knorm"),
            profile.rms_epsilon,
        )
    } else {
        k
    };

    let q = rope(
        b,
        &q,
        "pos_cos",
        "pos_sin",
        RopeShape {
            heads: hq,
            head_width: d,
            rotary_width: dr,
            rows: w,
        },
        &format!("{p}_qrope"),
    );
    let k = rope(
        b,
        &k,
        "pos_cos",
        "pos_sin",
        RopeShape {
            heads: hkv,
            head_width: d,
            rotary_width: dr,
            rows: w,
        },
        &format!("{p}_krope"),
    );

    // Re-read state after write_state so no pre-write SSA handle stays live across the mutation
    // (Core ML's planner fails with error -14 otherwise).
    let mut updated_kv = Vec::with_capacity(2);
    for (kind, value) in [("k", k), ("v", v)] {
        let state = format!("{kind}{layer_idx}");
        let old = b.read_state(&state, &[hkv, c, d], &format!("{p}_{kind}_old"));
        let retained = b.mul(&old, keep, &[hkv, c, d], &format!("{p}_{kind}_ret"));
        let inserted = b.matmul(put, &value, false, &[hkv, c, d], &format!("{p}_{kind}_ins"));
        let merged = b.add(
            &retained,
            &inserted,
            &[hkv, c, d],
            &format!("{p}_{kind}_mrg"),
        );
        b.write_state(&state, &merged);
        updated_kv.push(b.read_state(&state, &[hkv, c, d], &format!("{p}_{kind}_upd")));
    }
    let updated_k = updated_kv.remove(0);
    let updated_v = updated_kv.remove(0);

    let query = b.reshape(&q, &[hkv, g * w, d], &format!("{p}_q3d"));
    let score = b.matmul(
        &query,
        &updated_k,
        true,
        &[hkv, g * w, c],
        &format!("{p}_s"),
    );
    let score = b.reshape(&score, &[hkv, g, w, c], &format!("{p}_s4d"));
    let scale = b.konst_f16(&format!("{p}_scale"), profile.attention_scale);
    let score = b.mul(&score, &scale, &[hkv, g, w, c], &format!("{p}_ss"));
    let score = b.add(&score, "mask", &[hkv, g, w, c], &format!("{p}_ms"));
    let prob = b.softmax(&score, -1, &[hkv, g, w, c], &format!("{p}_prob"), false);
    let prob = b.reshape(&prob, &[hkv, g * w, c], &format!("{p}_prob3d"));
    let attended = b.matmul(
        &prob,
        &updated_v,
        false,
        &[hkv, g * w, d],
        &format!("{p}_att"),
    );
    let attended = b.reshape(&attended, &[hq, w, d], &format!("{p}_att_h"));
    let attended = b.transpose(&attended, &[0, 2, 1], &[hq, d, w], &format!("{p}_att_t"));
    let attended = b.reshape(&attended, &[1, hq * d, 1, w], &format!("{p}_att_c"));
    conv1x1(b, &attended, &layer.o, h, w, &format!("{p}_o"))
}

fn encode_ffn(
    b: &mut Block,
    x: &str,
    layer: &EncodedLayer,
    profile: &TargetVerifierProfile,
    p: &str,
) -> String {
    let h = profile.hidden_size as i64;
    let m = profile.intermediate_size as i64;
    let w = profile.window_tokens as i64;
    let norm = rms_norm(
        b,
        x,
        &layer.ffn_norm,
        &[1, h, 1, w],
        1,
        &format!("{p}_fnorm"),
        profile.rms_epsilon,
    );
    let gate = conv1x1(b, &norm, &layer.gate, m, w, &format!("{p}_gate"));
    let sig = b.sigmoid(&gate, &[1, m, 1, w], &format!("{p}_sig"));
    let silu = b.mul(&gate, &sig, &[1, m, 1, w], &format!("{p}_silu"));
    let up = conv1x1(b, &norm, &layer.up, m, w, &format!("{p}_up"));
    let hid = b.mul(&silu, &up, &[1, m, 1, w], &format!("{p}_hid"));
    conv1x1(b, &hid, &layer.down, h, w, &format!("{p}_down"))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn builds_stateful_target_verifier_mil_program_without_macos() {
        let temp = tempfile::tempdir().unwrap();
        let profile = TargetVerifierProfile::new(
            2, 64, 128, 4, 2, 16, 16, 256, 32, 4, 10_000.0, 1e-6, None, true,
        )
        .unwrap();
        let weights = TargetModelWeights::synthetic(&profile, 9);
        let mut blob = BlobWeights::create(&temp.path().join("weight.bin")).unwrap();
        let spec = build_target_verifier_mil_graph(&mut blob, &profile, &weights).unwrap();
        blob.finish().unwrap();
        for name in ["k0", "v0", "k1", "v1", "blk_0_prob", "blk_1_down", "tokens"] {
            assert!(
                spec.windows(name.len()).any(|w| w == name.as_bytes()),
                "missing MIL symbol {name}"
            );
        }
    }
}
