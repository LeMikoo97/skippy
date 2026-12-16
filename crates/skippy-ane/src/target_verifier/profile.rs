//! Profile, weights, and GGUF loader for batched ANE speculative target verification.

#[cfg(any(feature = "conversion", feature = "ane-scheduler"))]
use std::fs::File;
#[cfg(feature = "ane-scheduler")]
use std::io::{BufReader, Read};
#[cfg(any(feature = "conversion", feature = "ane-scheduler"))]
use std::path::Path;

use anyhow::{Context, Result, bail};
use serde::{Deserialize, Serialize};

#[cfg(any(feature = "conversion", feature = "ane-scheduler"))]
const WEIGHT_FILE_MAGIC: &[u8; 8] = b"SKPTV001";

/// Static shape and decoder contract for one compiled batched target verifier.
#[derive(Clone, Debug, Deserialize, Serialize, PartialEq)]
pub struct TargetVerifierProfile {
    pub layers: usize,
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub query_heads: usize,
    pub kv_heads: usize,
    pub head_dim: usize,
    pub rotary_dim: usize,
    pub vocab_size: usize,
    pub context: usize,
    pub window_tokens: usize,
    pub rope_base: f32,
    pub rms_epsilon: f32,
    pub attention_scale: f32,
    pub has_qk_norm: bool,
}

impl TargetVerifierProfile {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        layers: usize,
        hidden_size: usize,
        intermediate_size: usize,
        query_heads: usize,
        kv_heads: usize,
        head_dim: usize,
        rotary_dim: usize,
        vocab_size: usize,
        context: usize,
        window_tokens: usize,
        rope_base: f32,
        rms_epsilon: f32,
        attention_scale: Option<f32>,
        has_qk_norm: bool,
    ) -> Result<Self> {
        if layers == 0
            || hidden_size == 0
            || intermediate_size == 0
            || query_heads == 0
            || kv_heads == 0
            || head_dim < 2
            || vocab_size == 0
            || window_tokens == 0
            || context < window_tokens
        {
            bail!("invalid target verifier dimensions");
        }
        if !query_heads.is_multiple_of(kv_heads) {
            bail!("query_heads {query_heads} must be divisible by kv_heads {kv_heads}");
        }
        if !head_dim.is_multiple_of(2)
            || rotary_dim == 0
            || rotary_dim > head_dim
            || !rotary_dim.is_multiple_of(2)
        {
            bail!(
                "head_dim and rotary_dim must be positive even integers with rotary_dim <= head_dim"
            );
        }
        let attention_scale = attention_scale.unwrap_or_else(|| (head_dim as f32).powf(-0.5));
        for (name, value) in [
            ("rope_base", rope_base),
            ("rms_epsilon", rms_epsilon),
            ("attention_scale", attention_scale),
        ] {
            if !value.is_finite() || value <= 0.0 {
                bail!("target verifier {name} must be positive and finite");
            }
        }
        query_heads
            .checked_mul(head_dim)
            .and_then(|q| q.checked_mul(hidden_size))
            .context("target attention projection size overflow")?;
        vocab_size
            .checked_mul(hidden_size)
            .context("target embedding table size overflow")?;
        Ok(Self {
            layers,
            hidden_size,
            intermediate_size,
            query_heads,
            kv_heads,
            head_dim,
            rotary_dim,
            vocab_size,
            context,
            window_tokens,
            rope_base,
            rms_epsilon,
            attention_scale,
            has_qk_norm,
        })
    }

    pub fn query_width(&self) -> usize {
        self.query_heads * self.head_dim
    }

    pub fn kv_width(&self) -> usize {
        self.kv_heads * self.head_dim
    }
}

/// Dense transformer layer weights stored row-major `[out, in]`.
#[derive(Clone, Debug)]
pub struct TargetLayerWeights {
    pub attn_norm: Vec<f32>,
    pub q_proj: Vec<f32>,
    pub k_proj: Vec<f32>,
    pub v_proj: Vec<f32>,
    pub o_proj: Vec<f32>,
    pub q_norm: Option<Vec<f32>>,
    pub k_norm: Option<Vec<f32>>,
    pub ffn_norm: Vec<f32>,
    pub ffn_gate: Vec<f32>,
    pub ffn_up: Vec<f32>,
    pub ffn_down: Vec<f32>,
}

/// Complete dense transformer model weights for target verification.
#[derive(Clone, Debug)]
pub struct TargetModelWeights {
    pub token_embd: Vec<f32>,
    pub output_norm: Vec<f32>,
    pub lm_head: Vec<f32>,
    pub layers: Vec<TargetLayerWeights>,
}

impl TargetModelWeights {
    pub fn new(
        profile: &TargetVerifierProfile,
        token_embd: Vec<f32>,
        output_norm: Vec<f32>,
        lm_head: Vec<f32>,
        layers: Vec<TargetLayerWeights>,
    ) -> Result<Self> {
        let h = profile.hidden_size;
        let v = profile.vocab_size;
        let q_w = profile.query_width();
        let kv_w = profile.kv_width();
        let m = profile.intermediate_size;
        check_vec("token_embd", &token_embd, v * h)?;
        check_vec("output_norm", &output_norm, h)?;
        check_vec("lm_head", &lm_head, v * h)?;
        if layers.len() != profile.layers {
            bail!(
                "expected {} target layers, got {}",
                profile.layers,
                layers.len()
            );
        }
        for (idx, layer) in layers.iter().enumerate() {
            check_vec(&format!("blk.{idx}.attn_norm"), &layer.attn_norm, h)?;
            check_vec(&format!("blk.{idx}.q_proj"), &layer.q_proj, q_w * h)?;
            check_vec(&format!("blk.{idx}.k_proj"), &layer.k_proj, kv_w * h)?;
            check_vec(&format!("blk.{idx}.v_proj"), &layer.v_proj, kv_w * h)?;
            check_vec(&format!("blk.{idx}.o_proj"), &layer.o_proj, h * q_w)?;
            match (profile.has_qk_norm, &layer.q_norm, &layer.k_norm) {
                (true, Some(qn), Some(kn)) => {
                    check_vec(&format!("blk.{idx}.q_norm"), qn, profile.head_dim)?;
                    check_vec(&format!("blk.{idx}.k_norm"), kn, profile.head_dim)?;
                }
                (false, None, None) => {}
                _ => bail!("layer {idx} QK-norm presence does not match profile.has_qk_norm"),
            }
            check_vec(&format!("blk.{idx}.ffn_norm"), &layer.ffn_norm, h)?;
            check_vec(&format!("blk.{idx}.ffn_gate"), &layer.ffn_gate, m * h)?;
            check_vec(&format!("blk.{idx}.ffn_up"), &layer.ffn_up, m * h)?;
            check_vec(&format!("blk.{idx}.ffn_down"), &layer.ffn_down, h * m)?;
        }
        Ok(Self {
            token_embd,
            output_norm,
            lm_head,
            layers,
        })
    }

    /// Deterministic well-conditioned synthetic transformer weights for testing & benchmarks.
    pub fn synthetic(profile: &TargetVerifierProfile, seed: u64) -> Self {
        let h = profile.hidden_size;
        let m = profile.intermediate_size;
        let q_w = profile.query_width();
        let kv_w = profile.kv_width();
        let v = profile.vocab_size;

        let embd_scale = (1.0 / (h as f32).sqrt()).min(0.2);
        let proj_scale = (1.0 / (h as f32).sqrt()).min(0.08);
        let down_scale = (1.0 / (m as f32).sqrt()).min(0.08);
        let head_scale = (1.0 / (h as f32).sqrt()).min(0.15);

        let token_embd = fill_matrix(v * h, seed ^ 0x1001, embd_scale);
        let output_norm = vec![1.0f32; h];
        let lm_head = fill_matrix(v * h, seed ^ 0x2002, head_scale);

        let layers = (0..profile.layers)
            .map(|idx| {
                let s = seed.wrapping_add((idx as u64 + 1).wrapping_mul(0x9e37_79b9));
                TargetLayerWeights {
                    attn_norm: vec![1.0f32; h],
                    q_proj: fill_matrix(q_w * h, s ^ 0x11, proj_scale),
                    k_proj: fill_matrix(kv_w * h, s ^ 0x22, proj_scale),
                    v_proj: fill_matrix(kv_w * h, s ^ 0x33, proj_scale),
                    o_proj: fill_matrix(h * q_w, s ^ 0x44, proj_scale),
                    q_norm: profile.has_qk_norm.then(|| vec![1.0f32; profile.head_dim]),
                    k_norm: profile.has_qk_norm.then(|| vec![1.0f32; profile.head_dim]),
                    ffn_norm: vec![1.0f32; h],
                    ffn_gate: fill_matrix(m * h, s ^ 0x55, proj_scale),
                    ffn_up: fill_matrix(m * h, s ^ 0x66, proj_scale),
                    ffn_down: fill_matrix(h * m, s ^ 0x77, down_scale),
                }
            })
            .collect();

        Self {
            token_embd,
            output_norm,
            lm_head,
            layers,
        }
    }

    #[cfg(feature = "conversion")]
    pub fn from_gguf(
        gguf: &runtimed_gguf::GgufFile,
        context: usize,
        window_tokens: usize,
    ) -> Result<(TargetVerifierProfile, Self)> {
        use crate::mil_common::{
            gguf_optional_float, gguf_optional_positive, gguf_per_layer, gguf_positive,
            load_gguf_tensor,
        };

        let arch = gguf
            .meta_str("general.architecture")
            .context("GGUF lacks general.architecture")?;
        let layers = gguf_positive(gguf, &format!("{arch}.block_count"))?;
        let hidden_size = gguf_positive(gguf, &format!("{arch}.embedding_length"))?;
        let ffn_widths = gguf_per_layer(gguf, &format!("{arch}.feed_forward_length"), layers)?;
        let intermediate_size = ffn_widths[0];
        if ffn_widths.iter().any(|&w| w != intermediate_size) {
            bail!("target verifier requires uniform feed_forward_length across layers");
        }
        let q_heads = gguf_per_layer(gguf, &format!("{arch}.attention.head_count"), layers)?;
        let query_heads = q_heads[0];
        if q_heads.iter().any(|&h| h != query_heads) {
            bail!("target verifier requires uniform head_count across layers");
        }
        let kv_heads = if gguf
            .metadata
            .contains_key(&format!("{arch}.attention.head_count_kv"))
        {
            let kvh = gguf_per_layer(gguf, &format!("{arch}.attention.head_count_kv"), layers)?;
            if kvh.iter().any(|&h| h != kvh[0]) {
                bail!("target verifier requires uniform head_count_kv across layers");
            }
            kvh[0]
        } else {
            query_heads
        };
        let head_dim = gguf_optional_positive(gguf, &format!("{arch}.attention.key_length"))?
            .unwrap_or_else(|| hidden_size / query_heads);
        let rotary_dim = gguf_optional_positive(gguf, &format!("{arch}.rope.dimension_count"))?
            .unwrap_or(head_dim);
        let rope_base =
            gguf_optional_float(gguf, &format!("{arch}.rope.freq_base"))?.unwrap_or(10_000.0);
        let rms_epsilon =
            gguf_optional_float(gguf, &format!("{arch}.attention.layer_norm_rms_epsilon"))?
                .unwrap_or(1e-6);
        let attention_scale = gguf_optional_float(gguf, &format!("{arch}.attention.scale"))?;

        let embd_info = gguf
            .tensor("token_embd.weight")
            .context("target GGUF lacks token_embd.weight")?;
        if embd_info.dims.len() != 2 || embd_info.dims[0] != hidden_size as u64 {
            bail!("token_embd.weight dimensions do not match embedding_length");
        }
        let vocab_size = usize::try_from(embd_info.dims[1])?;
        let has_qk_norm = gguf.tensor("blk.0.attn_q_norm.weight").is_some();

        let profile = TargetVerifierProfile::new(
            layers,
            hidden_size,
            intermediate_size,
            query_heads,
            kv_heads,
            head_dim,
            rotary_dim,
            vocab_size,
            context,
            window_tokens,
            rope_base,
            rms_epsilon,
            attention_scale,
            has_qk_norm,
        )?;

        let token_embd = load_gguf_tensor(gguf, "token_embd.weight", &[vocab_size, hidden_size])?;
        let output_norm = load_gguf_tensor(gguf, "output_norm.weight", &[hidden_size])?;
        let lm_head = if gguf.tensor("output.weight").is_some() {
            load_gguf_tensor(gguf, "output.weight", &[vocab_size, hidden_size])?
        } else {
            token_embd.clone()
        };

        let q_w = profile.query_width();
        let kv_w = profile.kv_width();
        let mut layer_weights = Vec::with_capacity(layers);
        for idx in 0..layers {
            let p = format!("blk.{idx}.");
            layer_weights.push(TargetLayerWeights {
                attn_norm: load_gguf_tensor(gguf, &format!("{p}attn_norm.weight"), &[hidden_size])?,
                q_proj: load_gguf_tensor(gguf, &format!("{p}attn_q.weight"), &[q_w, hidden_size])?,
                k_proj: load_gguf_tensor(gguf, &format!("{p}attn_k.weight"), &[kv_w, hidden_size])?,
                v_proj: load_gguf_tensor(gguf, &format!("{p}attn_v.weight"), &[kv_w, hidden_size])?,
                o_proj: load_gguf_tensor(
                    gguf,
                    &format!("{p}attn_output.weight"),
                    &[hidden_size, q_w],
                )?,
                q_norm: has_qk_norm
                    .then(|| load_gguf_tensor(gguf, &format!("{p}attn_q_norm.weight"), &[head_dim]))
                    .transpose()?,
                k_norm: has_qk_norm
                    .then(|| load_gguf_tensor(gguf, &format!("{p}attn_k_norm.weight"), &[head_dim]))
                    .transpose()?,
                ffn_norm: load_gguf_tensor(gguf, &format!("{p}ffn_norm.weight"), &[hidden_size])?,
                ffn_gate: load_gguf_tensor(
                    gguf,
                    &format!("{p}ffn_gate.weight"),
                    &[intermediate_size, hidden_size],
                )?,
                ffn_up: load_gguf_tensor(
                    gguf,
                    &format!("{p}ffn_up.weight"),
                    &[intermediate_size, hidden_size],
                )?,
                ffn_down: load_gguf_tensor(
                    gguf,
                    &format!("{p}ffn_down.weight"),
                    &[hidden_size, intermediate_size],
                )?,
            });
        }
        let weights = Self::new(&profile, token_embd, output_norm, lm_head, layer_weights)?;
        Ok((profile, weights))
    }

    #[cfg(feature = "conversion")]
    pub fn from_gguf_path(
        path: &Path,
        context: usize,
        window_tokens: usize,
    ) -> Result<(TargetVerifierProfile, Self)> {
        let gguf = runtimed_gguf::GgufFile::open(path)
            .with_context(|| format!("open target GGUF {}", path.display()))?;
        Self::from_gguf(&gguf, context, window_tokens)
    }

    #[cfg(feature = "conversion")]
    pub(crate) fn write_f32_file(
        &self,
        path: &Path,
        profile: &TargetVerifierProfile,
    ) -> Result<()> {
        use std::io::{BufWriter, Write};

        let mut writer = BufWriter::new(
            File::create(path).with_context(|| format!("create {}", path.display()))?,
        );
        writer.write_all(WEIGHT_FILE_MAGIC)?;
        for dim in [
            profile.layers,
            profile.hidden_size,
            profile.intermediate_size,
            profile.query_heads,
            profile.kv_heads,
            profile.head_dim,
            profile.rotary_dim,
            profile.vocab_size,
            profile.context,
            profile.window_tokens,
            usize::from(profile.has_qk_norm),
        ] {
            writer.write_all(&(dim as u64).to_le_bytes())?;
        }
        for val in [
            profile.rope_base,
            profile.rms_epsilon,
            profile.attention_scale,
        ] {
            writer.write_all(&val.to_le_bytes())?;
        }
        write_f32_slice(&mut writer, &self.token_embd)?;
        write_f32_slice(&mut writer, &self.output_norm)?;
        write_f32_slice(&mut writer, &self.lm_head)?;
        for layer in &self.layers {
            for slice in [
                &layer.attn_norm,
                &layer.q_proj,
                &layer.k_proj,
                &layer.v_proj,
                &layer.o_proj,
                &layer.ffn_norm,
                &layer.ffn_gate,
                &layer.ffn_up,
                &layer.ffn_down,
            ] {
                write_f32_slice(&mut writer, slice)?;
            }
            if let (Some(qn), Some(kn)) = (&layer.q_norm, &layer.k_norm) {
                write_f32_slice(&mut writer, qn)?;
                write_f32_slice(&mut writer, kn)?;
            }
        }
        writer.flush()?;
        Ok(())
    }

    #[cfg(feature = "ane-scheduler")]
    pub(crate) fn read_f32_file(path: &Path, profile: &TargetVerifierProfile) -> Result<Self> {
        let mut reader =
            BufReader::new(File::open(path).with_context(|| format!("open {}", path.display()))?);
        let mut magic = [0u8; 8];
        reader.read_exact(&mut magic)?;
        if &magic != WEIGHT_FILE_MAGIC {
            bail!("invalid target verifier weight header");
        }
        let dims = read_u64_array::<11>(&mut reader)?;
        let floats = read_f32_array::<3>(&mut reader)?;
        let expected_dims = [
            profile.layers as u64,
            profile.hidden_size as u64,
            profile.intermediate_size as u64,
            profile.query_heads as u64,
            profile.kv_heads as u64,
            profile.head_dim as u64,
            profile.rotary_dim as u64,
            profile.vocab_size as u64,
            profile.context as u64,
            profile.window_tokens as u64,
            u64::from(profile.has_qk_norm),
        ];
        if dims != expected_dims
            || floats[0].to_bits() != profile.rope_base.to_bits()
            || floats[1].to_bits() != profile.rms_epsilon.to_bits()
            || floats[2].to_bits() != profile.attention_scale.to_bits()
        {
            bail!("target verifier weights file does not match package profile");
        }
        let h = profile.hidden_size;
        let v = profile.vocab_size;
        let q_w = profile.query_width();
        let kv_w = profile.kv_width();
        let m = profile.intermediate_size;
        let token_embd = read_f32_vec(&mut reader, v * h)?;
        let output_norm = read_f32_vec(&mut reader, h)?;
        let lm_head = read_f32_vec(&mut reader, v * h)?;
        let mut layers = Vec::with_capacity(profile.layers);
        for _ in 0..profile.layers {
            let attn_norm = read_f32_vec(&mut reader, h)?;
            let q_proj = read_f32_vec(&mut reader, q_w * h)?;
            let k_proj = read_f32_vec(&mut reader, kv_w * h)?;
            let v_proj = read_f32_vec(&mut reader, kv_w * h)?;
            let o_proj = read_f32_vec(&mut reader, h * q_w)?;
            let ffn_norm = read_f32_vec(&mut reader, h)?;
            let ffn_gate = read_f32_vec(&mut reader, m * h)?;
            let ffn_up = read_f32_vec(&mut reader, m * h)?;
            let ffn_down = read_f32_vec(&mut reader, h * m)?;
            let (q_norm, k_norm) = if profile.has_qk_norm {
                (
                    Some(read_f32_vec(&mut reader, profile.head_dim)?),
                    Some(read_f32_vec(&mut reader, profile.head_dim)?),
                )
            } else {
                (None, None)
            };
            layers.push(TargetLayerWeights {
                attn_norm,
                q_proj,
                k_proj,
                v_proj,
                o_proj,
                q_norm,
                k_norm,
                ffn_norm,
                ffn_gate,
                ffn_up,
                ffn_down,
            });
        }
        Self::new(profile, token_embd, output_norm, lm_head, layers)
    }
}

fn check_vec(name: &str, values: &[f32], expected: usize) -> Result<()> {
    if values.len() != expected {
        bail!("{name} length {} != {expected}", values.len());
    }
    if values.iter().any(|v| !v.is_finite()) {
        bail!("{name} contains non-finite values");
    }
    Ok(())
}

fn fill_matrix(len: usize, seed: u64, scale: f32) -> Vec<f32> {
    (0..len)
        .map(|i| {
            let mut x = seed.wrapping_add((i as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15));
            x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
            x = (x ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
            x ^= x >> 31;
            let unit = ((x >> 40) as f32) / ((1u32 << 24) as f32);
            (unit * 2.0 - 1.0) * scale
        })
        .collect()
}

#[cfg(feature = "conversion")]
fn write_f32_slice(writer: &mut impl std::io::Write, values: &[f32]) -> Result<()> {
    for &value in values {
        writer.write_all(&value.to_le_bytes())?;
    }
    Ok(())
}

#[cfg(feature = "ane-scheduler")]
fn read_u64_array<const N: usize>(reader: &mut impl Read) -> Result<[u64; N]> {
    let mut out = [0u64; N];
    for slot in &mut out {
        let mut buf = [0u8; 8];
        reader.read_exact(&mut buf)?;
        *slot = u64::from_le_bytes(buf);
    }
    Ok(out)
}

#[cfg(feature = "ane-scheduler")]
fn read_f32_array<const N: usize>(reader: &mut impl Read) -> Result<[f32; N]> {
    let mut out = [0.0f32; N];
    for slot in &mut out {
        let mut buf = [0u8; 4];
        reader.read_exact(&mut buf)?;
        *slot = f32::from_le_bytes(buf);
    }
    Ok(out)
}

#[cfg(feature = "ane-scheduler")]
fn read_f32_vec(reader: &mut impl Read, len: usize) -> Result<Vec<f32>> {
    let mut bytes = vec![0u8; len * 4];
    reader.read_exact(&mut bytes)?;
    Ok(bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|chunk| f32::from_le_bytes(*chunk))
        .collect())
}
