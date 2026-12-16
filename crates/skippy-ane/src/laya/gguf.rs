//! GGUF metadata, mmap'd token embedding lookup, BPE tokenizer, and CPU f32 reference for Laya.

use std::collections::HashMap;
use std::path::Path;

use anyhow::{Context, Result, anyhow, bail};
use half::f16;
use runtimed_gguf::quant::dequant::dequant_tensor;
use runtimed_gguf::{GgmlDtype, GgufFile, MetaValue};
use serde::{Deserialize, Serialize};

/// Maximum option markers scored in a single Laya decision sequence (`tools/laya/laya.h`).
pub const LAYA_MAX_MARKERS: usize = 16;
/// Hard sequence budget cap matching `SKIPPY_LAYA_MAX_SEQUENCE_TOKENS`.
pub const LAYA_MAX_SEQUENCE_TOKENS: usize = 4096;
/// Number of Laya question types (`Choice`, `Score`, `Noul`).
pub const LAYA_QTYPE_COUNT: usize = 3;
/// Static sequence length buckets compiled into a Laya Core ML package.
pub const LAYA_DEFAULT_BUCKETS: [usize; 4] = [64, 128, 256, 512];

/// Structural configuration extracted from a `general.architecture == "laya"` GGUF.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct LayaProfile {
    pub n_vocab: usize,
    pub n_embd: usize,
    pub n_layer: usize,
    pub n_head: usize,
    pub n_embd_head: usize,
    pub n_ff: usize,
    pub n_qtype: usize,
    pub n_head_layers: usize,
    pub n_act: usize,
    pub act_hidden: usize,
    pub max_len: usize,
    pub head_max_len: usize,
    pub n_swa: usize,
    pub swa_pattern: usize,
    pub norm_eps: f32,
    pub rope_freq_base: f32,
    pub rope_freq_base_swa: f32,
    pub temperature: Vec<f32>,
    pub has_token_embd_norm: bool,
    pub has_output_norm: bool,
    pub cls_token_id: i32,
    pub sep_token_id: i32,
    pub mask_token_id: i32,
    pub unk_token_id: i32,
    pub pad_token_id: i32,
    pub parameter_count: u64,
}

impl LayaProfile {
    /// Returns `true` when encoder layer `il` uses sliding-window attention and SWA RoPE.
    pub fn is_swa_layer(&self, il: usize) -> bool {
        self.n_swa > 0 && self.swa_pattern > 0 && !il.is_multiple_of(self.swa_pattern)
    }

    /// Returns `true` if any encoder layer uses sliding-window attention.
    pub fn uses_swa(&self) -> bool {
        (0..self.n_layer).any(|il| self.is_swa_layer(il))
    }

    /// Returns `true` if SWA layers use a distinct RoPE frequency base from global layers.
    pub fn has_distinct_swa_rope(&self) -> bool {
        self.uses_swa() && (self.rope_freq_base_swa - self.rope_freq_base).abs() > f32::EPSILON
    }

    /// Returns the half-window bound `n_swa / 2 + 1` when `n_swa / 2 > 0`.
    pub fn swa_half_window(&self) -> Option<usize> {
        let half = self.n_swa / 2;
        (half > 0).then_some(half + 1)
    }

    /// Returns the RoPE frequency base for encoder layer `il`.
    pub fn layer_rope_base(&self, il: usize) -> f32 {
        if self.is_swa_layer(il) {
            self.rope_freq_base_swa
        } else {
            self.rope_freq_base
        }
    }

    /// Returns the fixed `[LAYA_QTYPE_COUNT]` temperature array (`0.0` when absent in GGUF).
    pub fn info_temperature(&self) -> [f32; LAYA_QTYPE_COUNT] {
        let mut out = [0.0f32; LAYA_QTYPE_COUNT];
        if self.temperature.is_empty() {
            return out;
        }
        let fallback = *self.temperature.last().unwrap_or(&1.0);
        for (idx, slot) in out.iter_mut().enumerate() {
            *slot = self.temperature.get(idx).copied().unwrap_or(fallback);
        }
        out
    }

    /// Filters `buckets` to valid buckets `<= self.max_len`, sorted and deduplicated.
    pub fn resolve_buckets(&self, requested: &[usize]) -> Result<Vec<usize>> {
        let mut buckets: Vec<usize> = requested
            .iter()
            .copied()
            .filter(|&s| s > 0 && s <= self.max_len)
            .collect();
        buckets.sort_unstable();
        buckets.dedup();
        if buckets.is_empty() {
            bail!(
                "no requested sequence buckets fit within laya.max_len ({})",
                self.max_len
            );
        }
        Ok(buckets)
    }
}

/// Memory-mapped GGUF 2D matrix `[rows, cols]` (`GGML` dims `[cols, rows]`) supporting
/// single-row dequantisation without materialising `token_embd.weight`.
pub struct LayaEmbeddingTable {
    gguf: GgufFile,
    tensor_name: String,
    rows: usize,
    cols: usize,
    dtype: GgmlDtype,
    row_bytes: usize,
}

impl LayaEmbeddingTable {
    pub fn from_gguf(
        gguf: GgufFile,
        tensor_name: &str,
        expected_rows: usize,
        expected_cols: usize,
    ) -> Result<Self> {
        if expected_rows == 0 || expected_cols == 0 {
            bail!("GGUF embedding dimensions must be non-zero");
        }
        let info = gguf
            .tensor(tensor_name)
            .with_context(|| format!("missing GGUF tensor {tensor_name}"))?;
        let expected_dims = [expected_cols as u64, expected_rows as u64];
        if info.dims != expected_dims {
            bail!(
                "GGUF tensor {tensor_name} shape {:?} != {:?}",
                info.dims,
                expected_dims
            );
        }
        let (block_elems, block_bytes) = info
            .dtype
            .block()
            .with_context(|| format!("unsupported GGUF tensor dtype {:?}", info.dtype))?;
        if !expected_cols.is_multiple_of(block_elems) {
            bail!(
                "GGUF tensor {tensor_name} width {expected_cols} is not aligned to block size {block_elems}"
            );
        }
        let row_bytes = (expected_cols / block_elems)
            .checked_mul(block_bytes)
            .context("GGUF embedding row byte size overflow")?;
        let total_bytes = expected_rows
            .checked_mul(row_bytes)
            .context("GGUF embedding byte size overflow")?;
        let raw_len = gguf
            .tensor_bytes(info)
            .with_context(|| format!("validate GGUF tensor {tensor_name}"))?
            .len();
        if raw_len != total_bytes {
            bail!("GGUF tensor {tensor_name} byte length {raw_len} != expected {total_bytes}");
        }
        Ok(Self {
            dtype: info.dtype,
            tensor_name: tensor_name.to_owned(),
            gguf,
            rows: expected_rows,
            cols: expected_cols,
            row_bytes,
        })
    }

    pub fn vocab_size(&self) -> usize {
        self.rows
    }

    pub fn width(&self) -> usize {
        self.cols
    }

    /// Reads and dequantises one token row into `f32`, touching only that row's pages.
    pub fn read_row_f32(&self, row: usize) -> Result<Vec<f32>> {
        if row >= self.rows {
            bail!("GGUF token id {row} >= vocabulary {}", self.rows);
        }
        let info = self
            .gguf
            .tensor(&self.tensor_name)
            .with_context(|| format!("missing GGUF tensor {}", self.tensor_name))?;
        let start = row
            .checked_mul(self.row_bytes)
            .context("GGUF row offset overflow")?;
        let end = start
            .checked_add(self.row_bytes)
            .context("GGUF row end overflow")?;
        let slice = self
            .gguf
            .tensor_bytes(info)?
            .get(start..end)
            .with_context(|| format!("GGUF row {row} out of bounds"))?;
        dequant_tensor(self.dtype, slice, self.cols)
            .with_context(|| format!("dequantise GGUF row {row} of {}", self.tensor_name))
    }

    /// Reads one token row and writes IEEE FP16 bit patterns into `dst` (column-strided or contiguous).
    pub fn read_row_fp16_strided(
        &self,
        row: usize,
        dst: &mut [u16],
        offset: usize,
        stride: usize,
    ) -> Result<()> {
        let values = self.read_row_f32(row)?;
        for (c, value) in values.into_iter().enumerate() {
            let idx = c * stride + offset;
            let slot = dst
                .get_mut(idx)
                .with_context(|| format!("embedding write index {idx} out of bounds"))?;
            *slot = f16::from_f32(value).to_bits();
        }
        Ok(())
    }
}

/// Metaspace + byte-level BPE tokenizer matching `.deps/llama.cpp/tools/laya/laya.cpp`.
#[derive(Clone, Debug)]
pub struct LayaTokenizer {
    token_to_id: HashMap<String, i32>,
    merges: HashMap<(String, String), usize>,
    unk_token_id: i32,
}

impl LayaTokenizer {
    /// Builds a tokenizer from GGUF metadata keys (`tokenizer.ggml.tokens` & `.merges`).
    pub fn from_gguf(gguf: &GgufFile, unk_token_id: i32) -> Result<Self> {
        let tokens = meta_string_array(gguf, "tokenizer.ggml.tokens")
            .context("missing tokenizer.ggml.tokens in Laya GGUF")?;
        let mut token_to_id = HashMap::with_capacity(tokens.len());
        for (idx, token) in tokens.into_iter().enumerate() {
            let id = i32::try_from(idx).context("vocabulary index exceeds i32")?;
            token_to_id.insert(token, id);
        }

        let merge_entries = match gguf.metadata.get("tokenizer.ggml.merges") {
            Some(_) => meta_string_array(gguf, "tokenizer.ggml.merges")?,
            None => Vec::new(),
        };
        let mut merges = HashMap::with_capacity(merge_entries.len());
        for (rank, entry) in merge_entries.into_iter().enumerate() {
            if let Some(first_len) = entry.chars().next().map(char::len_utf8)
                && let Some(rel) = entry[first_len..].find(' ')
            {
                let split = first_len + rel;
                let left = entry[..split].to_owned();
                let right = entry[split + 1..].to_owned();
                merges.entry((left, right)).or_insert(rank);
            }
        }
        Ok(Self {
            token_to_id,
            merges,
            unk_token_id,
        })
    }

    /// Tokenizes raw text without special tokens, matching `laya_tokenize`.
    pub fn tokenize(&self, text: &str) -> Result<Vec<i32>> {
        if text.is_empty() {
            return Ok(Vec::new());
        }
        let mut normalized = String::with_capacity(text.len() + 4);
        if !text.starts_with(' ') && !text.starts_with('\u{2581}') {
            normalized.push('\u{2581}');
        }
        for ch in text.chars() {
            if ch == ' ' {
                normalized.push('\u{2581}');
            } else {
                normalized.push(ch);
            }
        }

        // Split into words preserving the leading U+2581 on each word.
        let mut words: Vec<&str> = Vec::new();
        let mut start = 0usize;
        for (idx, ch) in normalized.char_indices() {
            if ch == '\u{2581}' && idx > start {
                words.push(&normalized[start..idx]);
                start = idx;
            }
        }
        if start < normalized.len() {
            words.push(&normalized[start..]);
        }

        let mut out = Vec::with_capacity(words.len() * 2);
        for word in words {
            let mut syms: Vec<String> = Vec::new();
            let mut char_buf = [0u8; 4];
            for ch in word.chars() {
                let s = ch.encode_utf8(&mut char_buf);
                if self.token_to_id.contains_key(s) {
                    syms.push(s.to_owned());
                } else {
                    for &byte in s.as_bytes() {
                        syms.push(format!("<0x{byte:02X}>"));
                    }
                }
            }
            while syms.len() >= 2 {
                let mut best: Option<(usize, usize)> = None;
                for i in 0..syms.len() - 1 {
                    if let Some(&rank) = self.merges.get(&(syms[i].clone(), syms[i + 1].clone()))
                        && best.is_none_or(|(_, best_rank)| rank < best_rank)
                    {
                        best = Some((i, rank));
                    }
                }
                let Some((merge_idx, _)) = best else {
                    break;
                };
                let right = syms.remove(merge_idx + 1);
                syms[merge_idx].push_str(&right);
            }
            for sym in syms {
                out.push(
                    self.token_to_id
                        .get(&sym)
                        .copied()
                        .unwrap_or(self.unk_token_id),
                );
            }
        }
        Ok(out)
    }
}

/// CPU-resident weights for `type_emb`, `scorer`, and `act_head`.
#[derive(Clone, Debug)]
pub struct LayaPostHeadWeights {
    pub type_emb: Vec<f32>,
    pub scorer_norm_w: Vec<f32>,
    pub scorer_norm_b: Vec<f32>,
    pub scorer_fc1_w: Vec<f32>,
    pub scorer_fc1_b: Vec<f32>,
    pub scorer_fc2_w: Vec<f32>,
    pub scorer_fc2_b: Vec<f32>,
    pub act_fc1_w: Vec<f32>,
    pub act_fc1_b: Vec<f32>,
    pub act_fc2_w: Vec<f32>,
    pub act_fc2_b: Vec<f32>,
}

/// Output of one scored Laya decision sequence.
#[derive(Clone, Debug, PartialEq)]
pub struct LayaReadOutput {
    pub logits: Vec<f32>,
    pub act_logits: Vec<f32>,
}

impl LayaPostHeadWeights {
    /// Extracts the `type_emb` vector `[n_embd]` for question type `qtype`.
    pub fn type_embedding(&self, qtype: usize, n_embd: usize) -> Result<&[f32]> {
        let start = qtype
            .checked_mul(n_embd)
            .context("qtype embedding offset overflow")?;
        let end = start
            .checked_add(n_embd)
            .context("qtype embedding range overflow")?;
        self.type_emb
            .get(start..end)
            .with_context(|| format!("Laya question type {qtype} is out of bounds"))
    }

    /// Runs CPU `f32` `scorer` + masked softmax/entropy/top2 + `act_head` over
    /// `cls_hidden` (`h[0]`) and `marker_hidden` (one `[n_embd]` row per marker).
    pub fn score(
        &self,
        profile: &LayaProfile,
        cls_hidden: &[f32],
        marker_hidden: &[&[f32]],
    ) -> Result<LayaReadOutput> {
        let n_embd = profile.n_embd;
        if cls_hidden.len() != n_embd {
            bail!("cls_hidden width {} != n_embd {n_embd}", cls_hidden.len());
        }
        if marker_hidden.is_empty() || marker_hidden.len() > LAYA_MAX_MARKERS {
            bail!(
                "Laya marker count {} must be in 1..={LAYA_MAX_MARKERS}",
                marker_hidden.len()
            );
        }

        let mut logits = Vec::with_capacity(marker_hidden.len());
        for (idx, h) in marker_hidden.iter().enumerate() {
            if h.len() != n_embd {
                bail!("marker {idx} hidden width {} != n_embd {n_embd}", h.len());
            }
            let normed = layer_norm_f32(
                h,
                &self.scorer_norm_w,
                Some(&self.scorer_norm_b),
                profile.norm_eps,
            );
            let mut hid = linear_f32(
                &normed,
                &self.scorer_fc1_w,
                Some(&self.scorer_fc1_b),
                n_embd,
                n_embd,
            );
            for v in &mut hid {
                *v = gelu_erf_f32(*v);
            }
            let out = linear_f32(
                &hid,
                &self.scorer_fc2_w,
                Some(&self.scorer_fc2_b),
                1,
                n_embd,
            );
            logits.push(out[0]);
        }

        let mut masked = [-1e4f32; LAYA_MAX_MARKERS];
        for (slot, &val) in masked.iter_mut().zip(&logits) {
            *slot = val;
        }
        let max_val = masked.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let mut probs = [0.0f32; LAYA_MAX_MARKERS];
        let mut sum_exp = 0.0f32;
        for (p, &s) in probs.iter_mut().zip(&masked) {
            let e = (s - max_val).exp();
            *p = e;
            sum_exp += e;
        }
        let inv_sum = 1.0 / sum_exp;
        for p in &mut probs {
            *p *= inv_sum;
        }

        let k = marker_hidden.len().max(2) as f32;
        let mut entropy = 0.0f32;
        let mut top1 = 0.0f32;
        let mut top2 = 0.0f32;
        for &p in &probs {
            entropy -= p * p.max(1e-9).ln();
            if p >= top1 {
                top2 = top1;
                top1 = p;
            } else if p > top2 {
                top2 = p;
            }
        }
        entropy /= k.ln();

        let mut act_in = Vec::with_capacity(n_embd + 4);
        act_in.extend_from_slice(cls_hidden);
        act_in.extend_from_slice(&[
            top1,
            top1 - top2,
            entropy,
            marker_hidden.len() as f32 / 255.0,
        ]);
        let mut act_hid = linear_f32(
            &act_in,
            &self.act_fc1_w,
            Some(&self.act_fc1_b),
            profile.act_hidden,
            n_embd + 4,
        );
        for v in &mut act_hid {
            *v = gelu_erf_f32(*v);
        }
        let act_logits = linear_f32(
            &act_hid,
            &self.act_fc2_w,
            Some(&self.act_fc2_b),
            profile.n_act,
            profile.act_hidden,
        );

        Ok(LayaReadOutput { logits, act_logits })
    }
}

/// Encoder layer weights in `f32` (for reference verification).
#[derive(Clone, Debug)]
pub struct CpuEncoderLayer {
    pub attn_norm_w: Option<Vec<f32>>,
    pub attn_qkv_w: Vec<f32>,
    pub attn_output_w: Vec<f32>,
    pub ffn_norm_w: Vec<f32>,
    pub ffn_up_w: Vec<f32>,
    pub ffn_down_w: Vec<f32>,
}

/// Head transformer layer weights in `f32` (for reference verification).
#[derive(Clone, Debug)]
pub struct CpuHeadLayer {
    pub attn_norm_w: Vec<f32>,
    pub attn_norm_b: Vec<f32>,
    pub attn_qkv_w: Vec<f32>,
    pub attn_qkv_b: Vec<f32>,
    pub attn_output_w: Vec<f32>,
    pub attn_output_b: Vec<f32>,
    pub ffn_norm_w: Vec<f32>,
    pub ffn_norm_b: Vec<f32>,
    pub ffn_up_w: Vec<f32>,
    pub ffn_up_b: Vec<f32>,
    pub ffn_down_w: Vec<f32>,
    pub ffn_down_b: Vec<f32>,
}

/// Complete `f32` Laya weights for exact CPU reference verification.
#[derive(Clone, Debug)]
pub struct LayaCpuWeights {
    pub token_embd_norm_w: Option<Vec<f32>>,
    pub output_norm_w: Option<Vec<f32>>,
    pub encoder_layers: Vec<CpuEncoderLayer>,
    pub head_layers: Vec<CpuHeadLayer>,
    pub post_head: LayaPostHeadWeights,
}

/// Opened Laya GGUF container + validated profile.
pub struct LayaGguf {
    pub gguf: GgufFile,
    pub profile: LayaProfile,
}

impl LayaGguf {
    /// Opens and validates a Laya GGUF file.
    pub fn open(path: &Path) -> Result<Self> {
        let gguf =
            GgufFile::open(path).with_context(|| format!("open Laya GGUF {}", path.display()))?;
        let arch = gguf
            .meta_str("general.architecture")
            .context("Laya GGUF lacks general.architecture")?;
        if arch != "laya" {
            bail!("expected general.architecture == \"laya\", got \"{arch}\"");
        }

        let n_embd = meta_positive(&gguf, "laya.embedding_length")?;
        let n_layer = meta_positive(&gguf, "laya.block_count")?;
        let n_head = meta_positive(&gguf, "laya.attention.head_count")?;
        if !n_embd.is_multiple_of(n_head) {
            bail!("laya.embedding_length ({n_embd}) is not divisible by head_count ({n_head})");
        }
        let n_embd_head = n_embd / n_head;
        if !n_embd_head.is_multiple_of(2) {
            bail!("Laya head dimension ({n_embd_head}) must be even for RoPE");
        }
        if let Some(n_head_kv) = meta_optional_positive(&gguf, "laya.attention.head_count_kv")?
            && n_head_kv != n_head
        {
            bail!("Laya GQA (head_count_kv={n_head_kv} != head_count={n_head}) is unsupported");
        }
        let n_ff = meta_positive(&gguf, "laya.feed_forward_length")?;

        let embd_info = gguf
            .tensor("token_embd.weight")
            .context("Laya GGUF lacks token_embd.weight")?;
        if embd_info.dims.len() != 2 || embd_info.dims[0] != n_embd as u64 {
            bail!(
                "token_embd.weight dims {:?} do not match n_embd {n_embd}",
                embd_info.dims
            );
        }
        let n_vocab_tensor = usize::try_from(embd_info.dims[1])?;
        let n_vocab = meta_optional_positive(&gguf, "laya.vocab_size")?.unwrap_or(n_vocab_tensor);
        if n_vocab != n_vocab_tensor {
            bail!("laya.vocab_size ({n_vocab}) != token_embd rows ({n_vocab_tensor})");
        }

        let n_qtype = meta_optional_positive(&gguf, "laya.n_qtype")?.unwrap_or(LAYA_QTYPE_COUNT);
        let max_len = meta_optional_positive(&gguf, "laya.max_len")?.unwrap_or(1024);
        if max_len > LAYA_MAX_SEQUENCE_TOKENS {
            bail!("laya.max_len ({max_len}) exceeds limit {LAYA_MAX_SEQUENCE_TOKENS}");
        }
        let head_max_len = meta_optional_positive(&gguf, "laya.head_max_len")?.unwrap_or(256);
        if head_max_len > max_len {
            bail!("laya.head_max_len ({head_max_len}) exceeds laya.max_len ({max_len})");
        }
        let n_act = meta_optional_positive(&gguf, "laya.act_classes")?.unwrap_or(2);
        let n_head_layers = meta_optional_nonneg(&gguf, "laya.head_layers")?.unwrap_or(2);
        let n_swa = meta_optional_nonneg(&gguf, "laya.attention.sliding_window")?.unwrap_or(0);
        let swa_pattern =
            meta_optional_nonneg(&gguf, "laya.attention.sliding_window_pattern")?.unwrap_or(0);
        let norm_eps =
            meta_optional_float(&gguf, "laya.attention.layer_norm_rms_epsilon")?.unwrap_or(1e-5);
        if !norm_eps.is_finite() || norm_eps <= 0.0 {
            bail!("invalid Laya norm epsilon {norm_eps}");
        }
        let rope_freq_base = meta_optional_float(&gguf, "laya.rope.freq_base")?.unwrap_or(10_000.0);
        let rope_freq_base_swa =
            meta_optional_float(&gguf, "laya.rope.freq_base_swa")?.unwrap_or(rope_freq_base);
        if !rope_freq_base.is_finite()
            || rope_freq_base <= 0.0
            || !rope_freq_base_swa.is_finite()
            || rope_freq_base_swa <= 0.0
        {
            bail!("invalid Laya RoPE frequency base");
        }

        let mut temperature = match gguf.metadata.get("laya.temperature") {
            Some(MetaValue::Arr(items)) => {
                let mut vals = Vec::with_capacity(items.len());
                for item in items {
                    let v = match item {
                        MetaValue::F32(v) => *v,
                        MetaValue::F64(v) => *v as f32,
                        _ => bail!("laya.temperature elements must be float"),
                    };
                    vals.push(v);
                }
                vals
            }
            Some(_) => bail!("laya.temperature must be a float array"),
            None => Vec::new(),
        };
        if !temperature.is_empty() {
            let last = *temperature.last().unwrap_or(&1.0);
            if temperature.len() < n_qtype {
                temperature.resize(n_qtype, last);
            } else {
                temperature.truncate(n_qtype);
            }
        }

        let bos_token_id = meta_optional_i32(&gguf, "tokenizer.ggml.bos_token_id")?.unwrap_or(2);
        let eos_token_id = meta_optional_i32(&gguf, "tokenizer.ggml.eos_token_id")?.unwrap_or(1);
        let sep_token_id =
            meta_optional_i32(&gguf, "tokenizer.ggml.seperator_token_id")?.unwrap_or(eos_token_id);
        let mask_token_id = meta_optional_i32(&gguf, "laya.marker_token_id")?
            .or(meta_optional_i32(&gguf, "tokenizer.ggml.mask_token_id")?)
            .unwrap_or(4);
        let unk_token_id =
            meta_optional_i32(&gguf, "tokenizer.ggml.unknown_token_id")?.unwrap_or(3);
        let pad_token_id =
            meta_optional_i32(&gguf, "tokenizer.ggml.padding_token_id")?.unwrap_or(0);

        let act0 = gguf
            .tensor("act_head.0.weight")
            .context("Laya GGUF lacks act_head.0.weight")?;
        if act0.dims.len() != 2 || act0.dims[0] != (n_embd + 4) as u64 {
            bail!(
                "act_head.0.weight dims {:?} incompatible with n_embd + 4 = {}",
                act0.dims,
                n_embd + 4
            );
        }
        let act_hidden = usize::try_from(act0.dims[1])?;
        if act_hidden == 0 {
            bail!("act_head.0.weight output width must be non-zero");
        }

        let parameter_count: u64 = gguf
            .tensors
            .iter()
            .map(|t| t.dims.iter().copied().product::<u64>())
            .sum();

        let profile = LayaProfile {
            n_vocab,
            n_embd,
            n_layer,
            n_head,
            n_embd_head,
            n_ff,
            n_qtype,
            n_head_layers,
            n_act,
            act_hidden,
            max_len,
            head_max_len,
            n_swa,
            swa_pattern,
            norm_eps,
            rope_freq_base,
            rope_freq_base_swa,
            temperature,
            has_token_embd_norm: gguf.tensor("token_embd_norm.weight").is_some(),
            has_output_norm: gguf.tensor("output_norm.weight").is_some(),
            cls_token_id: bos_token_id,
            sep_token_id,
            mask_token_id,
            unk_token_id,
            pad_token_id,
            parameter_count,
        };
        Ok(Self { gguf, profile })
    }

    pub fn tensor_f32(&self, name: &str, expected_shape: &[usize]) -> Result<Vec<f32>> {
        let info = self
            .gguf
            .tensor(name)
            .with_context(|| format!("missing GGUF tensor {name}"))?;
        let actual: Vec<usize> = info.dims.iter().rev().map(|&d| d as usize).collect();
        if actual != expected_shape {
            bail!("GGUF tensor {name} shape {actual:?} != expected {expected_shape:?}");
        }
        let count: usize = expected_shape.iter().product();
        let bytes = self.gguf.tensor_bytes(info)?;
        dequant_tensor(info.dtype, bytes, count)
            .with_context(|| format!("dequantise GGUF tensor {name}"))
    }

    pub fn optional_tensor_f32(
        &self,
        name: &str,
        expected_shape: &[usize],
    ) -> Result<Option<Vec<f32>>> {
        if self.gguf.tensor(name).is_some() {
            Ok(Some(self.tensor_f32(name, expected_shape)?))
        } else {
            Ok(None)
        }
    }

    pub fn embedding_table(self) -> Result<LayaEmbeddingTable> {
        let rows = self.profile.n_vocab;
        let cols = self.profile.n_embd;
        LayaEmbeddingTable::from_gguf(self.gguf, "token_embd.weight", rows, cols)
    }

    pub fn tokenizer(&self) -> Result<LayaTokenizer> {
        LayaTokenizer::from_gguf(&self.gguf, self.profile.unk_token_id)
    }

    pub fn load_post_head_weights(&self) -> Result<LayaPostHeadWeights> {
        let p = &self.profile;
        Ok(LayaPostHeadWeights {
            type_emb: self.tensor_f32("type_emb.weight", &[p.n_qtype, p.n_embd])?,
            scorer_norm_w: self.tensor_f32("scorer.0.weight", &[p.n_embd])?,
            scorer_norm_b: self.tensor_f32("scorer.0.bias", &[p.n_embd])?,
            scorer_fc1_w: self.tensor_f32("scorer.1.weight", &[p.n_embd, p.n_embd])?,
            scorer_fc1_b: self.tensor_f32("scorer.1.bias", &[p.n_embd])?,
            scorer_fc2_w: self.tensor_f32("scorer.3.weight", &[1, p.n_embd])?,
            scorer_fc2_b: self.tensor_f32("scorer.3.bias", &[1])?,
            act_fc1_w: self.tensor_f32("act_head.0.weight", &[p.act_hidden, p.n_embd + 4])?,
            act_fc1_b: self.tensor_f32("act_head.0.bias", &[p.act_hidden])?,
            act_fc2_w: self.tensor_f32("act_head.2.weight", &[p.n_act, p.act_hidden])?,
            act_fc2_b: self.tensor_f32("act_head.2.bias", &[p.n_act])?,
        })
    }

    pub fn load_cpu_weights(&self) -> Result<LayaCpuWeights> {
        let p = &self.profile;
        let token_embd_norm_w = self.optional_tensor_f32("token_embd_norm.weight", &[p.n_embd])?;
        let output_norm_w = self.optional_tensor_f32("output_norm.weight", &[p.n_embd])?;
        let mut encoder_layers = Vec::with_capacity(p.n_layer);
        for il in 0..p.n_layer {
            // blk.0.attn_norm.weight is skipped intentionally to match ModernBERT / laya.cpp.
            let attn_norm_w = if il > 0 {
                Some(self.tensor_f32(&format!("blk.{il}.attn_norm.weight"), &[p.n_embd])?)
            } else {
                None
            };
            encoder_layers.push(CpuEncoderLayer {
                attn_norm_w,
                attn_qkv_w: self.tensor_f32(
                    &format!("blk.{il}.attn_qkv.weight"),
                    &[3 * p.n_embd, p.n_embd],
                )?,
                attn_output_w: self.tensor_f32(
                    &format!("blk.{il}.attn_output.weight"),
                    &[p.n_embd, p.n_embd],
                )?,
                ffn_norm_w: self.tensor_f32(&format!("blk.{il}.ffn_norm.weight"), &[p.n_embd])?,
                ffn_up_w: self
                    .tensor_f32(&format!("blk.{il}.ffn_up.weight"), &[2 * p.n_ff, p.n_embd])?,
                ffn_down_w: self
                    .tensor_f32(&format!("blk.{il}.ffn_down.weight"), &[p.n_embd, p.n_ff])?,
            });
        }
        let mut head_layers = Vec::with_capacity(p.n_head_layers);
        for il in 0..p.n_head_layers {
            head_layers.push(CpuHeadLayer {
                attn_norm_w: self
                    .tensor_f32(&format!("head.{il}.attn_norm.weight"), &[p.n_embd])?,
                attn_norm_b: self.tensor_f32(&format!("head.{il}.attn_norm.bias"), &[p.n_embd])?,
                attn_qkv_w: self.tensor_f32(
                    &format!("head.{il}.attn_qkv.weight"),
                    &[3 * p.n_embd, p.n_embd],
                )?,
                attn_qkv_b: self
                    .tensor_f32(&format!("head.{il}.attn_qkv.bias"), &[3 * p.n_embd])?,
                attn_output_w: self.tensor_f32(
                    &format!("head.{il}.attn_output.weight"),
                    &[p.n_embd, p.n_embd],
                )?,
                attn_output_b: self
                    .tensor_f32(&format!("head.{il}.attn_output.bias"), &[p.n_embd])?,
                ffn_norm_w: self.tensor_f32(&format!("head.{il}.ffn_norm.weight"), &[p.n_embd])?,
                ffn_norm_b: self.tensor_f32(&format!("head.{il}.ffn_norm.bias"), &[p.n_embd])?,
                ffn_up_w: self.tensor_f32(
                    &format!("head.{il}.ffn_up.weight"),
                    &[4 * p.n_embd, p.n_embd],
                )?,
                ffn_up_b: self.tensor_f32(&format!("head.{il}.ffn_up.bias"), &[4 * p.n_embd])?,
                ffn_down_w: self.tensor_f32(
                    &format!("head.{il}.ffn_down.weight"),
                    &[p.n_embd, 4 * p.n_embd],
                )?,
                ffn_down_b: self.tensor_f32(&format!("head.{il}.ffn_down.bias"), &[p.n_embd])?,
            });
        }
        Ok(LayaCpuWeights {
            token_embd_norm_w,
            output_norm_w,
            encoder_layers,
            head_layers,
            post_head: self.load_post_head_weights()?,
        })
    }
}

/// Builds the FP16 attention mask `[bucket_len, bucket_len]` (row `q`, col `k`) with `0.0`
/// for valid attended pairs and `-1e4` elsewhere. Padding query rows `q >= seq_len` keep
/// `(q, q) = 0.0` so `softmax` remains finite without affecting valid queries `q < seq_len`.
pub fn build_attention_mask_f16(
    seq_len: usize,
    bucket_len: usize,
    half_window: Option<usize>,
    dst: &mut [u16],
) {
    let zero = f16::ZERO.to_bits();
    let masked = f16::from_f32(-1e4).to_bits();
    for q in 0..bucket_len {
        let row = q * bucket_len;
        if q >= seq_len {
            for k in 0..bucket_len {
                dst[row + k] = if k == q { zero } else { masked };
            }
            continue;
        }
        for k in 0..bucket_len {
            let allow = k < seq_len && half_window.is_none_or(|limit| q.abs_diff(k) <= limit);
            dst[row + k] = if allow { zero } else { masked };
        }
    }
}

/// Exact `f32` reference forward pass matching `laya.cpp` (encoder + `type_emb` + `head` + CPU post-head).
pub fn cpu_reference_forward(
    profile: &LayaProfile,
    weights: &LayaCpuWeights,
    embeddings: &LayaEmbeddingTable,
    tokens: &[i32],
    qtype: usize,
    markers: &[u32],
) -> Result<(Vec<f32>, LayaReadOutput)> {
    if tokens.is_empty() || tokens.len() > profile.max_len {
        bail!(
            "sequence length {} out of bounds 1..={}",
            tokens.len(),
            profile.max_len
        );
    }
    let s = tokens.len();
    let c = profile.n_embd;
    let mut h = vec![0.0f32; s * c];
    for (pos, &tok) in tokens.iter().enumerate() {
        let tok_idx = usize::try_from(tok).map_err(|_| anyhow!("negative token id {tok}"))?;
        let row = embeddings.read_row_f32(tok_idx)?;
        h[pos * c..(pos + 1) * c].copy_from_slice(&row);
    }
    if let Some(norm_w) = &weights.token_embd_norm_w {
        for pos in 0..s {
            let normed = layer_norm_f32(&h[pos * c..(pos + 1) * c], norm_w, None, profile.norm_eps);
            h[pos * c..(pos + 1) * c].copy_from_slice(&normed);
        }
    }

    let swa_limit = profile.swa_half_window();
    for (il, layer) in weights.encoder_layers.iter().enumerate() {
        let mut attn_in = vec![0.0f32; s * c];
        if let Some(norm_w) = &layer.attn_norm_w {
            for pos in 0..s {
                let normed =
                    layer_norm_f32(&h[pos * c..(pos + 1) * c], norm_w, None, profile.norm_eps);
                attn_in[pos * c..(pos + 1) * c].copy_from_slice(&normed);
            }
        } else {
            attn_in.copy_from_slice(&h);
        }

        let is_swa = profile.is_swa_layer(il);
        let rope_base = profile.layer_rope_base(il);
        let attn_out = mha_f32(
            &attn_in,
            s,
            profile.n_head,
            profile.n_embd_head,
            &layer.attn_qkv_w,
            None,
            &layer.attn_output_w,
            None,
            Some(rope_base),
            if is_swa { swa_limit } else { None },
        );
        for (dst, src) in h.iter_mut().zip(&attn_out) {
            *dst += *src;
        }

        for pos in 0..s {
            let ffn_in = layer_norm_f32(
                &h[pos * c..(pos + 1) * c],
                &layer.ffn_norm_w,
                None,
                profile.norm_eps,
            );
            let up = linear_f32(&ffn_in, &layer.ffn_up_w, None, 2 * profile.n_ff, c);
            let mut gated = vec![0.0f32; profile.n_ff];
            for i in 0..profile.n_ff {
                gated[i] = gelu_erf_f32(up[i]) * up[profile.n_ff + i];
            }
            let down = linear_f32(&gated, &layer.ffn_down_w, None, c, profile.n_ff);
            for (dst, src) in h[pos * c..(pos + 1) * c].iter_mut().zip(down) {
                *dst += src;
            }
        }
    }

    if let Some(norm_w) = &weights.output_norm_w {
        for pos in 0..s {
            let normed = layer_norm_f32(&h[pos * c..(pos + 1) * c], norm_w, None, profile.norm_eps);
            h[pos * c..(pos + 1) * c].copy_from_slice(&normed);
        }
    }

    let type_emb = weights.post_head.type_embedding(qtype, c)?;
    for pos in 0..s {
        for (dst, &te) in h[pos * c..(pos + 1) * c].iter_mut().zip(type_emb) {
            *dst += te;
        }
    }

    for head_layer in &weights.head_layers {
        let mut attn_in = vec![0.0f32; s * c];
        for pos in 0..s {
            let normed = layer_norm_f32(
                &h[pos * c..(pos + 1) * c],
                &head_layer.attn_norm_w,
                Some(&head_layer.attn_norm_b),
                profile.norm_eps,
            );
            attn_in[pos * c..(pos + 1) * c].copy_from_slice(&normed);
        }
        let attn_out = mha_f32(
            &attn_in,
            s,
            profile.n_head,
            profile.n_embd_head,
            &head_layer.attn_qkv_w,
            Some(&head_layer.attn_qkv_b),
            &head_layer.attn_output_w,
            Some(&head_layer.attn_output_b),
            None,
            None,
        );
        for (dst, src) in h.iter_mut().zip(&attn_out) {
            *dst += *src;
        }
        for pos in 0..s {
            let ffn_in = layer_norm_f32(
                &h[pos * c..(pos + 1) * c],
                &head_layer.ffn_norm_w,
                Some(&head_layer.ffn_norm_b),
                profile.norm_eps,
            );
            let mut up = linear_f32(
                &ffn_in,
                &head_layer.ffn_up_w,
                Some(&head_layer.ffn_up_b),
                4 * c,
                c,
            );
            for v in &mut up {
                *v = v.max(0.0);
            }
            let down = linear_f32(
                &up,
                &head_layer.ffn_down_w,
                Some(&head_layer.ffn_down_b),
                c,
                4 * c,
            );
            for (dst, src) in h[pos * c..(pos + 1) * c].iter_mut().zip(down) {
                *dst += src;
            }
        }
    }

    let cls_hidden = &h[0..c];
    let mut marker_slices = Vec::with_capacity(markers.len());
    for &pos in markers {
        let pos = usize::try_from(pos).context("marker position overflow")?;
        if pos >= s {
            bail!("marker position {pos} >= sequence length {s}");
        }
        marker_slices.push(&h[pos * c..(pos + 1) * c]);
    }
    let scored = weights
        .post_head
        .score(profile, cls_hidden, &marker_slices)?;
    Ok((h, scored))
}

#[allow(clippy::too_many_arguments)]
fn mha_f32(
    x: &[f32],
    s: usize,
    n_head: usize,
    d: usize,
    qkv_w: &[f32],
    qkv_b: Option<&[f32]>,
    out_w: &[f32],
    out_b: Option<&[f32]>,
    rope_base: Option<f32>,
    half_window: Option<usize>,
) -> Vec<f32> {
    let c = n_head * d;
    let mut q = vec![0.0f32; n_head * s * d];
    let mut k = vec![0.0f32; n_head * s * d];
    let mut v = vec![0.0f32; n_head * s * d];
    for pos in 0..s {
        let qkv = linear_f32(&x[pos * c..(pos + 1) * c], qkv_w, qkv_b, 3 * c, c);
        for head in 0..n_head {
            let dst = (head * s + pos) * d;
            let q_off = head * d;
            let k_off = c + head * d;
            let v_off = 2 * c + head * d;
            q[dst..dst + d].copy_from_slice(&qkv[q_off..q_off + d]);
            k[dst..dst + d].copy_from_slice(&qkv[k_off..k_off + d]);
            v[dst..dst + d].copy_from_slice(&qkv[v_off..v_off + d]);
        }
    }
    if let Some(base) = rope_base {
        let half = d / 2;
        for head in 0..n_head {
            for pos in 0..s {
                let off = (head * s + pos) * d;
                for i in 0..half {
                    let freq = base.powf(-((i * 2) as f32) / d as f32);
                    let angle = pos as f32 * freq;
                    let (sin_a, cos_a) = angle.sin_cos();
                    let q0 = q[off + i];
                    let q1 = q[off + half + i];
                    q[off + i] = q0 * cos_a - q1 * sin_a;
                    q[off + half + i] = q1 * cos_a + q0 * sin_a;
                    let k0 = k[off + i];
                    let k1 = k[off + half + i];
                    k[off + i] = k0 * cos_a - k1 * sin_a;
                    k[off + half + i] = k1 * cos_a + k0 * sin_a;
                }
            }
        }
    }

    let scale = 1.0 / (d as f32).sqrt();
    let mut ctx = vec![0.0f32; s * c];
    for head in 0..n_head {
        let base_off = head * s * d;
        for iq in 0..s {
            let mut scores = vec![f32::NEG_INFINITY; s];
            let mut max_s = f32::NEG_INFINITY;
            for ik in 0..s {
                if half_window.is_some_and(|limit| iq.abs_diff(ik) > limit) {
                    continue;
                }
                let q_row = &q[base_off + iq * d..base_off + (iq + 1) * d];
                let k_row = &k[base_off + ik * d..base_off + (ik + 1) * d];
                let dot: f32 = q_row.iter().zip(k_row).map(|(&a, &b)| a * b).sum();
                let sc = dot * scale;
                scores[ik] = sc;
                if sc > max_s {
                    max_s = sc;
                }
            }
            let mut sum_exp = 0.0f32;
            for sc in &mut scores {
                let e = if sc.is_finite() {
                    (*sc - max_s).exp()
                } else {
                    0.0
                };
                *sc = e;
                sum_exp += e;
            }
            let inv = 1.0 / sum_exp;
            let dst = &mut ctx[iq * c + head * d..iq * c + (head + 1) * d];
            for ik in 0..s {
                let p = scores[ik] * inv;
                if p == 0.0 {
                    continue;
                }
                let v_row = &v[base_off + ik * d..base_off + (ik + 1) * d];
                for (acc, &vv) in dst.iter_mut().zip(v_row) {
                    *acc += p * vv;
                }
            }
        }
    }

    let mut out = vec![0.0f32; s * c];
    for pos in 0..s {
        let proj = linear_f32(&ctx[pos * c..(pos + 1) * c], out_w, out_b, c, c);
        out[pos * c..(pos + 1) * c].copy_from_slice(&proj);
    }
    out
}

pub(crate) fn layer_norm_f32(
    x: &[f32],
    weight: &[f32],
    bias: Option<&[f32]>,
    eps: f32,
) -> Vec<f32> {
    let n = x.len() as f32;
    let mean = x.iter().sum::<f32>() / n;
    let var = x.iter().map(|&v| (v - mean) * (v - mean)).sum::<f32>() / n;
    let inv_std = 1.0 / (var + eps).sqrt();
    let mut out = Vec::with_capacity(x.len());
    for (idx, (&v, &w)) in x.iter().zip(weight).enumerate() {
        let mut y = (v - mean) * inv_std * w;
        if let Some(b) = bias {
            y += b[idx];
        }
        out.push(y);
    }
    out
}

fn linear_f32(x: &[f32], w: &[f32], b: Option<&[f32]>, out_dim: usize, in_dim: usize) -> Vec<f32> {
    let mut out = Vec::with_capacity(out_dim);
    for row in 0..out_dim {
        let w_row = &w[row * in_dim..(row + 1) * in_dim];
        let mut acc: f32 = x.iter().zip(w_row).map(|(&xv, &wv)| xv * wv).sum();
        if let Some(bias) = b {
            acc += bias[row];
        }
        out.push(acc);
    }
    out
}

/// High-precision `0.5 * x * (1 + erf(x / sqrt(2)))` matching `libm::erff` across `f32`.
pub(crate) fn gelu_erf_f32(x: f32) -> f32 {
    let xd = f64::from(x);
    let z = xd * std::f64::consts::FRAC_1_SQRT_2;
    (0.5 * xd * (1.0 + erf_f64(z))) as f32
}

fn erf_f64(x: f64) -> f64 {
    // Sun/Abramowitz-Stegun 7.1.26 is ~1.5e-7; rational approximation via continued fraction /
    // Maclaurin + asymptotic series gives <1e-15 across all real inputs.
    let sign = if x < 0.0 { -1.0 } else { 1.0 };
    let ax = x.abs();
    if ax == 0.0 {
        return 0.0;
    }
    if ax >= 6.0 {
        return sign;
    }
    let val = if ax < 2.2 {
        // Convergent power series: erf(x) = (2/sqrt(pi)) * exp(-x^2) * sum_{n>=0} (2^n x^(2n+1)) / (1*3*...*(2n+1))
        let x2 = ax * ax;
        let mut term = ax;
        let mut sum = term;
        for n in 1..48 {
            term *= (2.0 * x2) / ((2 * n + 1) as f64);
            sum += term;
            if term.abs() < 1e-16 * sum.abs() {
                break;
            }
        }
        2.0 * std::f64::consts::FRAC_2_SQRT_PI * 0.5 * (-x2).exp() * sum
    } else {
        // Clean Lentz continued fraction for erfc(x):
        // erfc(x) = (x / sqrt(pi)) * exp(-x^2) * CF, CF = 1/(x^2 + 0.5/(1 + 1.0/(x^2 + 1.5/(1 + ...))))
        let x2 = ax * ax;
        let mut cf_b = x2 + 0.5;
        let mut cf_c = 1e30;
        let mut cf_d = 1.0 / cf_b;
        let mut cf_h = cf_d;
        for i in 1..64 {
            let an = -(i as f64) * (i as f64 - 0.5);
            cf_b += 2.0;
            cf_d = an * cf_d + cf_b;
            if cf_d.abs() < 1e-30 {
                cf_d = 1e-30;
            }
            cf_c = cf_b + an / cf_c;
            if cf_c.abs() < 1e-30 {
                cf_c = 1e-30;
            }
            cf_d = 1.0 / cf_d;
            let delta = cf_d * cf_c;
            cf_h *= delta;
            if (delta - 1.0).abs() < 1e-16 {
                break;
            }
        }
        let erfc = (ax * (-x2).exp() * std::f64::consts::FRAC_2_SQRT_PI * 0.5) * cf_h;
        1.0 - erfc
    };
    sign * val
}

/// Configuration for generating a valid synthetic Laya GGUF fixture.
#[derive(Clone, Debug)]
pub struct SyntheticLayaConfig {
    pub n_vocab: usize,
    pub n_embd: usize,
    pub n_layer: usize,
    pub n_head: usize,
    pub n_ff: usize,
    pub n_head_layers: usize,
    pub n_qtype: usize,
    pub n_act: usize,
    pub act_hidden: usize,
    pub max_len: usize,
    pub head_max_len: usize,
    pub n_swa: usize,
    pub swa_pattern: usize,
    pub rope_freq_base: f32,
    pub rope_freq_base_swa: f32,
    pub norm_eps: f32,
    pub include_blk0_attn_norm_poison: bool,
    pub seed: u64,
}

impl Default for SyntheticLayaConfig {
    fn default() -> Self {
        Self {
            n_vocab: 256,
            n_embd: 128,
            n_layer: 4,
            n_head: 4,
            n_ff: 256,
            n_head_layers: 2,
            n_qtype: 3,
            n_act: 2,
            act_hidden: 256,
            max_len: 512,
            head_max_len: 256,
            n_swa: 64,
            swa_pattern: 3,
            rope_freq_base: 10_000.0,
            rope_freq_base_swa: 10_000.0,
            norm_eps: 1e-5,
            include_blk0_attn_norm_poison: true,
            seed: 0x1A7A_5EED,
        }
    }
}

/// Writes a valid deterministic synthetic Laya GGUF (`general.architecture = "laya"`) to `path`.
pub fn write_synthetic_laya_gguf(path: &Path, cfg: &SyntheticLayaConfig) -> Result<()> {
    if cfg.n_vocab < 16 {
        bail!("synthetic Laya vocab must be >= 16");
    }
    let mut tokens = vec![
        "<pad>".to_owned(),
        "</s>".to_owned(),
        "<s>".to_owned(),
        "<unk>".to_owned(),
        "[MASK]".to_owned(),
        "\u{2581}".to_owned(),
        "a".to_owned(),
        "b".to_owned(),
        "c".to_owned(),
        "\u{2581}a".to_owned(),
        "\u{2581}b".to_owned(),
        "q".to_owned(),
        "s".to_owned(),
        ":".to_owned(),
        " ".to_owned(),
        "<0xF0>".to_owned(),
    ];
    while tokens.len() < cfg.n_vocab {
        tokens.push(format!("tok_{}", tokens.len()));
    }
    let merges = vec!["\u{2581} a".to_owned(), "\u{2581} b".to_owned()];

    let meta: Vec<(&str, MetaValue)> = vec![
        ("general.architecture", MetaValue::Str("laya".into())),
        ("laya.embedding_length", MetaValue::U32(cfg.n_embd as u32)),
        ("laya.block_count", MetaValue::U32(cfg.n_layer as u32)),
        (
            "laya.attention.head_count",
            MetaValue::U32(cfg.n_head as u32),
        ),
        ("laya.feed_forward_length", MetaValue::U32(cfg.n_ff as u32)),
        ("laya.vocab_size", MetaValue::U32(cfg.n_vocab as u32)),
        ("laya.n_qtype", MetaValue::U32(cfg.n_qtype as u32)),
        ("laya.max_len", MetaValue::U32(cfg.max_len as u32)),
        ("laya.head_max_len", MetaValue::U32(cfg.head_max_len as u32)),
        ("laya.act_classes", MetaValue::U32(cfg.n_act as u32)),
        ("laya.head_layers", MetaValue::U32(cfg.n_head_layers as u32)),
        (
            "laya.attention.sliding_window",
            MetaValue::U32(cfg.n_swa as u32),
        ),
        (
            "laya.attention.sliding_window_pattern",
            MetaValue::U32(cfg.swa_pattern as u32),
        ),
        (
            "laya.attention.layer_norm_rms_epsilon",
            MetaValue::F32(cfg.norm_eps),
        ),
        ("laya.rope.freq_base", MetaValue::F32(cfg.rope_freq_base)),
        (
            "laya.rope.freq_base_swa",
            MetaValue::F32(cfg.rope_freq_base_swa),
        ),
        (
            "laya.temperature",
            MetaValue::Arr(vec![MetaValue::F32(1.0); cfg.n_qtype]),
        ),
        ("laya.marker_token_id", MetaValue::U32(4)),
        ("tokenizer.ggml.bos_token_id", MetaValue::U32(2)),
        ("tokenizer.ggml.eos_token_id", MetaValue::U32(1)),
        ("tokenizer.ggml.seperator_token_id", MetaValue::U32(1)),
        ("tokenizer.ggml.mask_token_id", MetaValue::U32(4)),
        ("tokenizer.ggml.unknown_token_id", MetaValue::U32(3)),
        ("tokenizer.ggml.padding_token_id", MetaValue::U32(0)),
        (
            "tokenizer.ggml.tokens",
            MetaValue::Arr(tokens.into_iter().map(MetaValue::Str).collect()),
        ),
        (
            "tokenizer.ggml.merges",
            MetaValue::Arr(merges.into_iter().map(MetaValue::Str).collect()),
        ),
    ];

    let mut rng = cfg.seed;
    let mut gen_mat = |rows: usize, cols: usize, scale: f32| -> Vec<f32> {
        let mut out = Vec::with_capacity(rows * cols);
        for _ in 0..rows * cols {
            rng = rng
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let unit = ((rng >> 32) as u32) as f32 / (u32::MAX as f32);
            out.push((unit * 2.0 - 1.0) * scale);
        }
        out
    };
    let ones = |n: usize| vec![1.0f32; n];
    let zeros = |n: usize| vec![0.0f32; n];

    let c = cfg.n_embd;
    let mut tensors: Vec<(String, Vec<usize>, Vec<f32>)> = vec![
        (
            "token_embd.weight".into(),
            vec![cfg.n_vocab, c],
            gen_mat(cfg.n_vocab, c, 0.2),
        ),
        ("token_embd_norm.weight".into(), vec![c], ones(c)),
        ("output_norm.weight".into(), vec![c], ones(c)),
    ];
    for il in 0..cfg.n_layer {
        if il > 0 || cfg.include_blk0_attn_norm_poison {
            let norm = if il == 0 { vec![123.0f32; c] } else { ones(c) };
            tensors.push((format!("blk.{il}.attn_norm.weight"), vec![c], norm));
        }
        tensors.push((
            format!("blk.{il}.attn_qkv.weight"),
            vec![3 * c, c],
            gen_mat(3 * c, c, 0.08),
        ));
        tensors.push((
            format!("blk.{il}.attn_output.weight"),
            vec![c, c],
            gen_mat(c, c, 0.08),
        ));
        tensors.push((format!("blk.{il}.ffn_norm.weight"), vec![c], ones(c)));
        tensors.push((
            format!("blk.{il}.ffn_up.weight"),
            vec![2 * cfg.n_ff, c],
            gen_mat(2 * cfg.n_ff, c, 0.08),
        ));
        tensors.push((
            format!("blk.{il}.ffn_down.weight"),
            vec![c, cfg.n_ff],
            gen_mat(c, cfg.n_ff, 0.08),
        ));
    }
    tensors.push((
        "type_emb.weight".into(),
        vec![cfg.n_qtype, c],
        gen_mat(cfg.n_qtype, c, 0.05),
    ));
    for il in 0..cfg.n_head_layers {
        tensors.push((format!("head.{il}.attn_norm.weight"), vec![c], ones(c)));
        tensors.push((format!("head.{il}.attn_norm.bias"), vec![c], zeros(c)));
        tensors.push((
            format!("head.{il}.attn_qkv.weight"),
            vec![3 * c, c],
            gen_mat(3 * c, c, 0.08),
        ));
        tensors.push((
            format!("head.{il}.attn_qkv.bias"),
            vec![3 * c],
            gen_mat(3 * c, 1, 0.02),
        ));
        tensors.push((
            format!("head.{il}.attn_output.weight"),
            vec![c, c],
            gen_mat(c, c, 0.08),
        ));
        tensors.push((
            format!("head.{il}.attn_output.bias"),
            vec![c],
            gen_mat(c, 1, 0.02),
        ));
        tensors.push((format!("head.{il}.ffn_norm.weight"), vec![c], ones(c)));
        tensors.push((format!("head.{il}.ffn_norm.bias"), vec![c], zeros(c)));
        tensors.push((
            format!("head.{il}.ffn_up.weight"),
            vec![4 * c, c],
            gen_mat(4 * c, c, 0.06),
        ));
        tensors.push((
            format!("head.{il}.ffn_up.bias"),
            vec![4 * c],
            gen_mat(4 * c, 1, 0.02),
        ));
        tensors.push((
            format!("head.{il}.ffn_down.weight"),
            vec![c, 4 * c],
            gen_mat(c, 4 * c, 0.06),
        ));
        tensors.push((
            format!("head.{il}.ffn_down.bias"),
            vec![c],
            gen_mat(c, 1, 0.02),
        ));
    }
    tensors.push(("scorer.0.weight".into(), vec![c], ones(c)));
    tensors.push(("scorer.0.bias".into(), vec![c], zeros(c)));
    tensors.push(("scorer.1.weight".into(), vec![c, c], gen_mat(c, c, 0.08)));
    tensors.push(("scorer.1.bias".into(), vec![c], gen_mat(c, 1, 0.02)));
    tensors.push(("scorer.3.weight".into(), vec![1, c], gen_mat(1, c, 0.1)));
    tensors.push(("scorer.3.bias".into(), vec![1], gen_mat(1, 1, 0.02)));
    tensors.push((
        "act_head.0.weight".into(),
        vec![cfg.act_hidden, c + 4],
        gen_mat(cfg.act_hidden, c + 4, 0.08),
    ));
    tensors.push((
        "act_head.0.bias".into(),
        vec![cfg.act_hidden],
        gen_mat(cfg.act_hidden, 1, 0.02),
    ));
    tensors.push((
        "act_head.2.weight".into(),
        vec![cfg.n_act, cfg.act_hidden],
        gen_mat(cfg.n_act, cfg.act_hidden, 0.08),
    ));
    tensors.push((
        "act_head.2.bias".into(),
        vec![cfg.n_act],
        gen_mat(cfg.n_act, 1, 0.02),
    ));

    write_gguf_f32(path, &meta, &tensors)
}

fn write_gguf_f32(
    path: &Path,
    entries: &[(&str, MetaValue)],
    tensors: &[(String, Vec<usize>, Vec<f32>)],
) -> Result<()> {
    let mut bytes = Vec::new();
    bytes.extend_from_slice(b"GGUF");
    bytes.extend_from_slice(&3u32.to_le_bytes());
    bytes.extend_from_slice(&(tensors.len() as u64).to_le_bytes());
    bytes.extend_from_slice(&(entries.len() as u64).to_le_bytes());
    for (key, value) in entries {
        encode_gguf_str(&mut bytes, key);
        encode_gguf_value(&mut bytes, value)?;
    }
    let mut data = Vec::new();
    for (name, shape, values) in tensors {
        encode_gguf_str(&mut bytes, name);
        bytes.extend_from_slice(&(shape.len() as u32).to_le_bytes());
        for &dim in shape.iter().rev() {
            bytes.extend_from_slice(&(dim as u64).to_le_bytes());
        }
        bytes.extend_from_slice(&0u32.to_le_bytes()); // F32
        data.resize(data.len().next_multiple_of(32), 0);
        bytes.extend_from_slice(&(data.len() as u64).to_le_bytes());
        for &v in values {
            data.extend_from_slice(&v.to_le_bytes());
        }
    }
    bytes.resize(bytes.len().next_multiple_of(32), 0);
    bytes.extend_from_slice(&data);
    std::fs::write(path, bytes).with_context(|| format!("write GGUF {}", path.display()))
}

fn encode_gguf_str(out: &mut Vec<u8>, s: &str) {
    out.extend_from_slice(&(s.len() as u64).to_le_bytes());
    out.extend_from_slice(s.as_bytes());
}

fn encode_gguf_value(out: &mut Vec<u8>, val: &MetaValue) -> Result<()> {
    match val {
        MetaValue::U32(v) => {
            out.extend_from_slice(&4u32.to_le_bytes());
            out.extend_from_slice(&v.to_le_bytes());
        }
        MetaValue::F32(v) => {
            out.extend_from_slice(&6u32.to_le_bytes());
            out.extend_from_slice(&v.to_le_bytes());
        }
        MetaValue::Str(s) => {
            out.extend_from_slice(&8u32.to_le_bytes());
            encode_gguf_str(out, s);
        }
        MetaValue::Arr(items) => {
            out.extend_from_slice(&9u32.to_le_bytes());
            let elem_tag = match items.first() {
                Some(MetaValue::F32(_)) => 6u32,
                Some(MetaValue::Str(_)) => 8u32,
                Some(MetaValue::U32(_)) | None => 4u32,
                _ => bail!("unsupported synthetic GGUF array element type"),
            };
            out.extend_from_slice(&elem_tag.to_le_bytes());
            out.extend_from_slice(&(items.len() as u64).to_le_bytes());
            for item in items {
                match (elem_tag, item) {
                    (4, MetaValue::U32(v)) => out.extend_from_slice(&v.to_le_bytes()),
                    (6, MetaValue::F32(v)) => out.extend_from_slice(&v.to_le_bytes()),
                    (8, MetaValue::Str(s)) => encode_gguf_str(out, s),
                    _ => bail!("mixed GGUF array element types"),
                }
            }
        }
        _ => bail!("unsupported synthetic GGUF metadata type"),
    }
    Ok(())
}

fn meta_unsigned(val: &MetaValue) -> Option<usize> {
    match val {
        MetaValue::U8(v) => Some(*v as usize),
        MetaValue::I8(v) => usize::try_from(*v).ok(),
        MetaValue::U16(v) => Some(*v as usize),
        MetaValue::I16(v) => usize::try_from(*v).ok(),
        MetaValue::U32(v) => Some(*v as usize),
        MetaValue::I32(v) => usize::try_from(*v).ok(),
        MetaValue::U64(v) => usize::try_from(*v).ok(),
        MetaValue::I64(v) => usize::try_from(*v).ok(),
        _ => None,
    }
}

fn meta_positive(gguf: &GgufFile, key: &str) -> Result<usize> {
    let val = gguf
        .metadata
        .get(key)
        .with_context(|| format!("missing GGUF key {key}"))?;
    meta_unsigned(val)
        .filter(|&v| v > 0)
        .with_context(|| format!("GGUF key {key} must be a positive integer"))
}

fn meta_optional_positive(gguf: &GgufFile, key: &str) -> Result<Option<usize>> {
    let Some(val) = gguf.metadata.get(key) else {
        return Ok(None);
    };
    let parsed = meta_unsigned(val)
        .filter(|&v| v > 0)
        .with_context(|| format!("GGUF key {key} must be a positive integer"))?;
    Ok(Some(parsed))
}

fn meta_optional_nonneg(gguf: &GgufFile, key: &str) -> Result<Option<usize>> {
    let Some(val) = gguf.metadata.get(key) else {
        return Ok(None);
    };
    let parsed = meta_unsigned(val)
        .with_context(|| format!("GGUF key {key} must be a non-negative integer"))?;
    Ok(Some(parsed))
}

fn meta_optional_i32(gguf: &GgufFile, key: &str) -> Result<Option<i32>> {
    let Some(val) = gguf.metadata.get(key) else {
        return Ok(None);
    };
    let parsed = match val {
        MetaValue::U8(v) => i32::from(*v),
        MetaValue::I8(v) => i32::from(*v),
        MetaValue::U16(v) => i32::from(*v),
        MetaValue::I16(v) => i32::from(*v),
        MetaValue::U32(v) => i32::try_from(*v)?,
        MetaValue::I32(v) => *v,
        MetaValue::U64(v) => i32::try_from(*v)?,
        MetaValue::I64(v) => i32::try_from(*v)?,
        _ => bail!("GGUF key {key} must be an integer"),
    };
    Ok(Some(parsed))
}

fn meta_optional_float(gguf: &GgufFile, key: &str) -> Result<Option<f32>> {
    let Some(val) = gguf.metadata.get(key) else {
        return Ok(None);
    };
    let parsed = match val {
        MetaValue::F32(v) => *v,
        MetaValue::F64(v) => *v as f32,
        _ => bail!("GGUF key {key} must be a float"),
    };
    Ok(Some(parsed))
}

fn meta_string_array(gguf: &GgufFile, key: &str) -> Result<Vec<String>> {
    let val = gguf
        .metadata
        .get(key)
        .with_context(|| format!("missing GGUF key {key}"))?;
    let MetaValue::Arr(items) = val else {
        bail!("GGUF key {key} must be a string array");
    };
    items
        .iter()
        .map(|item| match item {
            MetaValue::Str(s) => Ok(s.clone()),
            _ => bail!("GGUF key {key} contains non-string element"),
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn swa_pattern_and_window_rules_match_modernbert_contract() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("laya.gguf");
        let cfg = SyntheticLayaConfig {
            n_vocab: 32,
            n_embd: 32,
            n_layer: 6,
            n_head: 4,
            n_ff: 64,
            n_head_layers: 1,
            n_swa: 6,
            swa_pattern: 3,
            rope_freq_base: 160_000.0,
            rope_freq_base_swa: 10_000.0,
            ..Default::default()
        };
        write_synthetic_laya_gguf(&path, &cfg).unwrap();
        let opened = LayaGguf::open(&path).unwrap();
        let p = &opened.profile;

        // Layer 0 and multiples of swa_pattern are global; others are SWA.
        let cases = [
            (0, false, 160_000.0),
            (1, true, 10_000.0),
            (2, true, 10_000.0),
            (3, false, 160_000.0),
            (4, true, 10_000.0),
        ];
        for (il, expected_swa, expected_base) in cases {
            assert_eq!(p.is_swa_layer(il), expected_swa, "layer {il}");
            assert_eq!(p.layer_rope_base(il), expected_base, "layer {il}");
        }
        assert_eq!(p.swa_half_window(), Some(4)); // 6 / 2 + 1

        let mut mask = vec![0u16; 8 * 8];
        build_attention_mask_f16(6, 8, p.swa_half_window(), &mut mask);
        let zero = f16::ZERO.to_bits();
        let neg = f16::from_f32(-1e4).to_bits();
        assert_eq!(mask[0], zero); // (0, 0)
        assert_eq!(mask[4], zero); // |0 - 4| == 4 <= 4
        assert_eq!(mask[5], neg); // |0 - 5| == 5 > 4
        assert_eq!(mask[6], neg); // padding key
        assert_eq!(mask[7 * 8 + 7], zero); // padding self-diag avoids NaN
        assert_eq!(mask[7 * 8], neg);
    }

    #[test]
    fn blk0_attn_norm_poison_is_ignored_in_cpu_reference() {
        let dir = tempfile::tempdir().unwrap();
        let clean = dir.path().join("clean.gguf");
        let poisoned = dir.path().join("poison.gguf");
        let base = SyntheticLayaConfig {
            n_vocab: 32,
            n_embd: 32,
            n_layer: 2,
            n_head: 2,
            n_ff: 64,
            n_head_layers: 1,
            include_blk0_attn_norm_poison: false,
            ..Default::default()
        };
        write_synthetic_laya_gguf(&clean, &base).unwrap();
        let mut with_poison = base;
        with_poison.include_blk0_attn_norm_poison = true;
        write_synthetic_laya_gguf(&poisoned, &with_poison).unwrap();

        let run = |p: &Path| {
            let g = LayaGguf::open(p).unwrap();
            let cpu = g.load_cpu_weights().unwrap();
            let prof = g.profile.clone();
            let emb = g.embedding_table().unwrap();
            cpu_reference_forward(&prof, &cpu, &emb, &[2, 6, 4, 7, 1], 0, &[2]).unwrap()
        };
        let (h0, o0) = run(&clean);
        let (h1, o1) = run(&poisoned);
        assert_eq!(h0, h1);
        assert_eq!(o0, o1);
    }

    #[test]
    fn tokenizer_handles_empty_metaspace_merges_and_byte_fallback() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("tok.gguf");
        write_synthetic_laya_gguf(
            &path,
            &SyntheticLayaConfig {
                n_vocab: 32,
                n_embd: 32,
                n_layer: 1,
                n_head: 2,
                n_ff: 64,
                n_head_layers: 0,
                ..Default::default()
            },
        )
        .unwrap();
        let tok = LayaGguf::open(&path).unwrap().tokenizer().unwrap();
        assert_eq!(tok.tokenize("").unwrap(), Vec::<i32>::new());
        // "a b" -> "▁a▁b" -> words ["▁a", "▁b"] -> merges ["▁ a" -> 9, "▁ b" -> 10]
        assert_eq!(tok.tokenize("a b").unwrap(), vec![9, 10]);
        // Unknown UTF-8 4-byte emoji starts with <0xF0> (id 15) followed by <unk> (3) for missing bytes.
        let emoji = tok.tokenize("😀").unwrap();
        assert_eq!(emoji[0], 5); // "▁"
        assert_eq!(emoji[1], 15); // <0xF0>
        assert_eq!(emoji[2], 3); // missing <0x9F> -> unk
    }
}
