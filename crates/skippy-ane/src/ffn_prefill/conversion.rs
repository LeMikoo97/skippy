//! Core ML MIL conversion and ANE placement verification for FFN prefill.

use std::path::{Path, PathBuf};

use anyhow::{Context, Result, bail};
use mil_spec::{
    Block, DType, ModelMeta, NVT, TensorType, ValueType, encode_model, write_mlpackage_stream,
};
use serde_json::json;

use crate::mil_common::{
    BlobWeights, compile_package, conv1x1, feature, install_artifacts, output_parent, rms_norm,
    sha256_file, validate_output_destinations,
};

use super::profile::{FfnLayerWeights, FfnPrefillProfile};

/// Inputs and destination `.mlpackage` path for FFN prefill conversion.
pub struct FfnConversionOptions {
    pub profile: FfnPrefillProfile,
    pub weights: FfnLayerWeights,
    pub out: PathBuf,
    pub gguf_sha256: Option<String>,
}

/// Artifact bundle emitted beside `--out`.
#[derive(Clone, Debug)]
pub struct FfnConversionArtifacts {
    pub mlpackage: PathBuf,
    pub mlmodelc: PathBuf,
    pub manifest: PathBuf,
    pub weights_bin: PathBuf,
    pub neural_operations: usize,
    pub neural_operations_on_ane: usize,
}

/// Convert one dense SwiGLU transformer FFN block into a static FP16 `.mlpackage`
/// + compiled `.mlmodelc` and verify ANE placement.
pub fn convert_ffn(options: &FfnConversionOptions) -> Result<FfnConversionArtifacts> {
    if options.out.extension().is_none_or(|ext| ext != "mlpackage") {
        bail!("FFN prefill --out must end in .mlpackage");
    }
    let compiled = options.out.with_extension("mlmodelc");
    let manifest_path = options.out.with_extension("json");
    let weights_bin = options.out.with_extension("weights.f32");
    validate_output_destinations(&[&options.out, &compiled, &manifest_path, &weights_bin])?;

    let parent = output_parent(&options.out);
    let staging = tempfile::tempdir_in(parent).context("create FFN prefill staging directory")?;
    let package = staging.path().join("ffn_prefill.mlpackage");
    let staged_weights = staging.path().join("ffn_prefill.weights.f32");
    options
        .weights
        .write_f32_file(&staged_weights, &options.profile)?;

    let weight_path = package.join("Data/com.apple.CoreML/weights/weight.bin");
    std::fs::create_dir_all(weight_path.parent().expect("weight path has parent"))?;
    let mut blob = BlobWeights::create(&weight_path)?;
    let spec = build_ffn_mil_graph(&mut blob, &options.profile, &options.weights)?;
    blob.finish()?;
    write_mlpackage_stream(&package, &spec, Some(&weight_path))?;

    let compiled_temp = compile_package(&package)?;
    #[cfg(target_os = "macos")]
    let placement = crate::mil_common::inspect_ane_placement(&compiled_temp, "ffn_prefill")?;
    #[cfg(not(target_os = "macos"))]
    let placement = crate::mil_common::PlacementReport {
        neural_operations: 0,
        neural_operations_on_ane: 0,
    };

    let mut manifest = json!({
        "format_version": 1,
        "workload": "ffn_prefill",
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

    let staged_manifest = staging.path().join("ffn_prefill.json");
    std::fs::write(&staged_manifest, serde_json::to_vec_pretty(&manifest)?)?;
    install_artifacts(&[
        (&package, &options.out),
        (&compiled_temp, &compiled),
        (&staged_weights, &weights_bin),
        (&staged_manifest, &manifest_path),
    ])?;

    Ok(FfnConversionArtifacts {
        mlpackage: options.out.clone(),
        mlmodelc: compiled,
        manifest: manifest_path,
        weights_bin,
        neural_operations: placement.neural_operations,
        neural_operations_on_ane: placement.neural_operations_on_ane,
    })
}

/// Load a dense SwiGLU FFN layer from a GGUF file and compile it to Core ML.
pub fn convert_ffn_from_gguf(
    gguf_path: &Path,
    layer_index: usize,
    tile_tokens: usize,
    out: &Path,
) -> Result<FfnConversionArtifacts> {
    let (profile, weights) = FfnLayerWeights::from_gguf_path(gguf_path, layer_index, tile_tokens)?;
    let gguf_sha256 = sha256_file(gguf_path)?;
    convert_ffn(&FfnConversionOptions {
        profile,
        weights,
        out: out.to_path_buf(),
        gguf_sha256: Some(gguf_sha256),
    })
}

pub(crate) fn build_ffn_mil_graph(
    blob: &mut BlobWeights,
    profile: &FfnPrefillProfile,
    weights: &FfnLayerWeights,
) -> Result<Vec<u8>> {
    let h = profile.hidden_size;
    let m = profile.intermediate_size;
    let t = profile.tile_tokens as i64;
    let x_shape = [1, h as i64, 1, t];
    let inter_shape = [1, m as i64, 1, t];

    let mut b = Block::new();
    let norm_w = blob.tensor_f16(
        &mut b,
        "ffn_norm.weight",
        &weights.ffn_norm,
        &[1, h as i64, 1, 1],
    )?;
    let gate_w = blob.matrix_q8(&mut b, "ffn_gate.weight", m, h, &weights.gate_proj)?;
    let up_w = blob.matrix_q8(&mut b, "ffn_up.weight", m, h, &weights.up_proj)?;
    let down_w = blob.matrix_q8(&mut b, "ffn_down.weight", h, m, &weights.down_proj)?;

    let normed = rms_norm(
        &mut b,
        "x",
        &norm_w,
        &x_shape,
        1,
        "ffn_norm",
        profile.rms_epsilon,
    );
    let gate = conv1x1(&mut b, &normed, &gate_w, m as i64, t, "ffn_gate");
    let sig = b.sigmoid(&gate, &inter_shape, "ffn_sigmoid");
    let silu = b.mul(&gate, &sig, &inter_shape, "ffn_silu");
    let up = conv1x1(&mut b, &normed, &up_w, m as i64, t, "ffn_up");
    let hidden = b.mul(&silu, &up, &inter_shape, "ffn_hidden");
    let down = conv1x1(&mut b, &hidden, &down_w, h as i64, t, "ffn_down");
    let y = b.add("x", &down, &x_shape, "y");
    b.outputs = vec![y];

    let inputs = [feature("x", &x_shape, DType::Fp16, false)];
    let outputs = [feature("y", &x_shape, DType::Fp16, false)];
    let fn_inputs = [NVT {
        name: "x".into(),
        ty: ValueType::Tensor(TensorType::f16(&x_shape)),
    }];
    let meta = ModelMeta::new(9, "CoreML8")
        .creator("Skippy Rust FFN prefill converter")
        .description("SwiGLU transformer FFN tile on Apple Neural Engine");
    Ok(encode_model(&inputs, &outputs, &[], &b, &fn_inputs, &meta))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn builds_swiglu_mil_program_without_macos() {
        let temp = tempfile::tempdir().unwrap();
        let profile = FfnPrefillProfile::new(16, 32, 8, 1e-6, 0).unwrap();
        let weights = FfnLayerWeights::synthetic(&profile, 7);
        let mut blob = BlobWeights::create(&temp.path().join("weight.bin")).unwrap();
        let spec = build_ffn_mil_graph(&mut blob, &profile, &weights).unwrap();
        blob.finish().unwrap();
        for name in ["ffn_norm", "ffn_gate", "ffn_silu", "ffn_up", "ffn_down"] {
            assert!(
                spec.windows(name.len()).any(|w| w == name.as_bytes()),
                "missing MIL op {name}"
            );
        }
    }

    #[test]
    fn loads_dense_swiglu_layer_from_gguf_metadata_and_tensors() {
        let temp = tempfile::tempdir().unwrap();
        let gguf_path = temp.path().join("dense.gguf");
        let h = 16usize;
        let m = 32usize;
        let entries = [
            ("general.architecture", "llama", 8u32),
            ("llama.block_count", "1", 4u32),
            ("llama.embedding_length", "16", 4u32),
            ("llama.feed_forward_length", "32", 4u32),
        ];
        let mut bytes = Vec::new();
        bytes.extend_from_slice(b"GGUF");
        bytes.extend_from_slice(&3u32.to_le_bytes());
        bytes.extend_from_slice(&4u64.to_le_bytes());
        bytes.extend_from_slice(&(entries.len() as u64).to_le_bytes());
        let push_str = |buf: &mut Vec<u8>, s: &str| {
            buf.extend_from_slice(&(s.len() as u64).to_le_bytes());
            buf.extend_from_slice(s.as_bytes());
        };
        for (k, v, ty) in entries {
            push_str(&mut bytes, k);
            bytes.extend_from_slice(&ty.to_le_bytes());
            if ty == 8 {
                push_str(&mut bytes, v);
            } else {
                bytes.extend_from_slice(&v.parse::<u32>().unwrap().to_le_bytes());
            }
        }
        let mut data = Vec::new();
        for (name, dims) in [
            ("blk.0.ffn_norm.weight", vec![h]),
            ("blk.0.ffn_gate.weight", vec![h, m]),
            ("blk.0.ffn_up.weight", vec![h, m]),
            ("blk.0.ffn_down.weight", vec![m, h]),
        ] {
            push_str(&mut bytes, name);
            bytes.extend_from_slice(&(dims.len() as u32).to_le_bytes());
            for &d in &dims {
                bytes.extend_from_slice(&(d as u64).to_le_bytes());
            }
            bytes.extend_from_slice(&0u32.to_le_bytes());
            data.resize(data.len().next_multiple_of(32), 0);
            bytes.extend_from_slice(&(data.len() as u64).to_le_bytes());
            for i in 0..dims.iter().product::<usize>() {
                data.extend_from_slice(&(((i % 7) as f32 - 3.0) * 0.05).to_le_bytes());
            }
        }
        bytes.resize(bytes.len().next_multiple_of(32), 0);
        bytes.extend(data);
        std::fs::write(&gguf_path, bytes).unwrap();

        let (profile, weights) = FfnLayerWeights::from_gguf_path(&gguf_path, 0, 8).unwrap();
        assert_eq!(profile.hidden_size, h);
        assert_eq!(profile.intermediate_size, m);
        assert_eq!(profile.tile_tokens, 8);
        assert_eq!(weights.ffn_norm.len(), h);
        assert_eq!(weights.gate_proj.len(), m * h);
    }
}
