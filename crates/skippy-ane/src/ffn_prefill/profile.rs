//! Profile, validated weights, and GGUF loader for dense SwiGLU FFN prefill.

#[cfg(any(feature = "conversion", feature = "ane-scheduler"))]
use std::fs::File;
#[cfg(feature = "ane-scheduler")]
use std::io::{BufReader, Read};
#[cfg(any(feature = "conversion", feature = "ane-scheduler"))]
use std::path::Path;

use anyhow::{Context, Result, bail};
use serde::{Deserialize, Serialize};

#[cfg(any(feature = "conversion", feature = "ane-scheduler"))]
const WEIGHT_FILE_MAGIC: &[u8; 8] = b"SKPFN001";

/// Static shape and normalization contract for one compiled FFN prefill tile.
#[derive(Clone, Debug, Deserialize, Serialize, PartialEq)]
pub struct FfnPrefillProfile {
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub tile_tokens: usize,
    pub rms_epsilon: f32,
    pub layer_index: usize,
}

impl FfnPrefillProfile {
    pub fn new(
        hidden_size: usize,
        intermediate_size: usize,
        tile_tokens: usize,
        rms_epsilon: f32,
        layer_index: usize,
    ) -> Result<Self> {
        if hidden_size == 0 || intermediate_size == 0 || tile_tokens == 0 {
            bail!("FFN prefill dimensions must be positive");
        }
        if !rms_epsilon.is_finite() || rms_epsilon <= 0.0 {
            bail!("FFN prefill RMS epsilon must be positive and finite");
        }
        hidden_size
            .checked_mul(intermediate_size)
            .context("FFN weight matrix size overflow")?;
        hidden_size
            .checked_mul(tile_tokens)
            .context("FFN tile element count overflow")?;
        Ok(Self {
            hidden_size,
            intermediate_size,
            tile_tokens,
            rms_epsilon,
            layer_index,
        })
    }

    pub fn tile_elements(&self) -> usize {
        self.hidden_size * self.tile_tokens
    }
}

/// Validated dense SwiGLU FFN layer weights stored row-major `[out, in]`.
#[derive(Clone, Debug)]
pub struct FfnLayerWeights {
    pub ffn_norm: Vec<f32>,
    pub gate_proj: Vec<f32>,
    pub up_proj: Vec<f32>,
    pub down_proj: Vec<f32>,
}

impl FfnLayerWeights {
    pub fn new(
        profile: &FfnPrefillProfile,
        ffn_norm: Vec<f32>,
        gate_proj: Vec<f32>,
        up_proj: Vec<f32>,
        down_proj: Vec<f32>,
    ) -> Result<Self> {
        let proj_len = profile.intermediate_size * profile.hidden_size;
        if ffn_norm.len() != profile.hidden_size {
            bail!(
                "ffn_norm length {} != {}",
                ffn_norm.len(),
                profile.hidden_size
            );
        }
        if gate_proj.len() != proj_len {
            bail!("gate_proj length {} != {proj_len}", gate_proj.len());
        }
        if up_proj.len() != proj_len {
            bail!("up_proj length {} != {proj_len}", up_proj.len());
        }
        if down_proj.len() != proj_len {
            bail!("down_proj length {} != {proj_len}", down_proj.len());
        }
        for (name, slice) in [
            ("ffn_norm", ffn_norm.as_slice()),
            ("gate_proj", gate_proj.as_slice()),
            ("up_proj", up_proj.as_slice()),
            ("down_proj", down_proj.as_slice()),
        ] {
            if slice.iter().any(|v| !v.is_finite()) {
                bail!("FFN weight tensor {name} contains non-finite values");
            }
        }
        Ok(Self {
            ffn_norm,
            gate_proj,
            up_proj,
            down_proj,
        })
    }

    /// Deterministic bounded synthetic SwiGLU weights for testing and benchmarking.
    pub fn synthetic(profile: &FfnPrefillProfile, seed: u64) -> Self {
        let h = profile.hidden_size;
        let m = profile.intermediate_size;
        let in_scale = (1.0 / (h as f32).sqrt()).min(0.125);
        let down_scale = (1.0 / (m as f32).sqrt()).min(0.125);
        let ffn_norm = (0..h)
            .map(|i| 0.9 + 0.2 * pseudo_unit(seed, i as u64).abs())
            .collect();
        let gate_proj = fill_matrix(m * h, seed ^ 0x1111_2222_3333_4444, in_scale);
        let up_proj = fill_matrix(m * h, seed ^ 0x5555_6666_7777_8888, in_scale);
        let down_proj = fill_matrix(h * m, seed ^ 0x9999_aaaa_bbbb_cccc, down_scale);
        Self {
            ffn_norm,
            gate_proj,
            up_proj,
            down_proj,
        }
    }

    #[cfg(feature = "conversion")]
    pub fn from_gguf(
        gguf: &runtimed_gguf::GgufFile,
        layer_index: usize,
        tile_tokens: usize,
    ) -> Result<(FfnPrefillProfile, Self)> {
        use crate::mil_common::{
            gguf_optional_float, gguf_per_layer, gguf_positive, load_gguf_tensor,
        };

        let arch = gguf
            .meta_str("general.architecture")
            .context("GGUF lacks general.architecture")?;
        let layers = gguf_positive(gguf, &format!("{arch}.block_count"))?;
        if layer_index >= layers {
            bail!("layer_index {layer_index} out of range for block_count {layers}");
        }
        let hidden_size = gguf_positive(gguf, &format!("{arch}.embedding_length"))?;
        let ffn_widths = gguf_per_layer(gguf, &format!("{arch}.feed_forward_length"), layers)?;
        let intermediate_size = ffn_widths[layer_index];
        let rms_epsilon =
            gguf_optional_float(gguf, &format!("{arch}.attention.layer_norm_rms_epsilon"))?
                .unwrap_or(1e-6);
        let profile = FfnPrefillProfile::new(
            hidden_size,
            intermediate_size,
            tile_tokens,
            rms_epsilon,
            layer_index,
        )?;
        let prefix = format!("blk.{layer_index}.");
        let ffn_norm = load_gguf_tensor(gguf, &format!("{prefix}ffn_norm.weight"), &[hidden_size])?;
        let gate_proj = load_gguf_tensor(
            gguf,
            &format!("{prefix}ffn_gate.weight"),
            &[intermediate_size, hidden_size],
        )?;
        let up_proj = load_gguf_tensor(
            gguf,
            &format!("{prefix}ffn_up.weight"),
            &[intermediate_size, hidden_size],
        )?;
        let down_proj = load_gguf_tensor(
            gguf,
            &format!("{prefix}ffn_down.weight"),
            &[hidden_size, intermediate_size],
        )?;
        let weights = Self::new(&profile, ffn_norm, gate_proj, up_proj, down_proj)?;
        Ok((profile, weights))
    }

    #[cfg(feature = "conversion")]
    pub fn from_gguf_path(
        path: &Path,
        layer_index: usize,
        tile_tokens: usize,
    ) -> Result<(FfnPrefillProfile, Self)> {
        let gguf = runtimed_gguf::GgufFile::open(path)
            .with_context(|| format!("open GGUF {}", path.display()))?;
        Self::from_gguf(&gguf, layer_index, tile_tokens)
    }

    #[cfg(feature = "conversion")]
    pub(crate) fn write_f32_file(&self, path: &Path, profile: &FfnPrefillProfile) -> Result<()> {
        use std::io::{BufWriter, Write};

        let mut writer = BufWriter::new(
            File::create(path).with_context(|| format!("create {}", path.display()))?,
        );
        writer.write_all(WEIGHT_FILE_MAGIC)?;
        for dim in [
            profile.hidden_size,
            profile.intermediate_size,
            profile.tile_tokens,
            profile.layer_index,
        ] {
            writer.write_all(&(dim as u64).to_le_bytes())?;
        }
        writer.write_all(&profile.rms_epsilon.to_le_bytes())?;
        for slice in [
            &self.ffn_norm,
            &self.gate_proj,
            &self.up_proj,
            &self.down_proj,
        ] {
            for &value in slice {
                writer.write_all(&value.to_le_bytes())?;
            }
        }
        writer.flush()?;
        Ok(())
    }

    #[cfg(feature = "ane-scheduler")]
    pub(crate) fn read_f32_file(path: &Path, profile: &FfnPrefillProfile) -> Result<Self> {
        let mut reader =
            BufReader::new(File::open(path).with_context(|| format!("open {}", path.display()))?);
        let mut magic = [0u8; 8];
        reader.read_exact(&mut magic)?;
        if &magic != WEIGHT_FILE_MAGIC {
            bail!("invalid FFN prefill weight header");
        }
        let dims = read_u64_array::<4>(&mut reader)?;
        let eps = read_f32(&mut reader)?;
        if dims
            != [
                profile.hidden_size as u64,
                profile.intermediate_size as u64,
                profile.tile_tokens as u64,
                profile.layer_index as u64,
            ]
            || eps.to_bits() != profile.rms_epsilon.to_bits()
        {
            bail!("FFN weights file does not match package profile");
        }
        let proj_len = profile.intermediate_size * profile.hidden_size;
        let ffn_norm = read_f32_vec(&mut reader, profile.hidden_size)?;
        let gate_proj = read_f32_vec(&mut reader, proj_len)?;
        let up_proj = read_f32_vec(&mut reader, proj_len)?;
        let down_proj = read_f32_vec(&mut reader, proj_len)?;
        Self::new(profile, ffn_norm, gate_proj, up_proj, down_proj)
    }
}

fn fill_matrix(len: usize, seed: u64, scale: f32) -> Vec<f32> {
    (0..len)
        .map(|i| pseudo_unit(seed, i as u64) * scale)
        .collect()
}

fn pseudo_unit(seed: u64, index: u64) -> f32 {
    let mut x = seed.wrapping_add(index.wrapping_mul(0x9e37_79b9_7f4a_7c15));
    x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    x ^= x >> 31;
    let unit = ((x >> 40) as f32) / ((1u32 << 24) as f32);
    unit * 2.0 - 1.0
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
fn read_f32(reader: &mut impl Read) -> Result<f32> {
    let mut buf = [0u8; 4];
    reader.read_exact(&mut buf)?;
    Ok(f32::from_le_bytes(buf))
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
