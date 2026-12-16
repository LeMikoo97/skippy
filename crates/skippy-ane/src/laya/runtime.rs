//! Stateful-free bucketed ANE + CPU post-head runtime for Laya decision models.

use std::path::{Path, PathBuf};
#[cfg(feature = "ane-scheduler")]
use std::sync::Arc;

use anyhow::{Context, Result, bail};
use half::f16;
#[cfg(feature = "ane-scheduler")]
use skippy_ane_scheduler::ane_scheduler::{
    AneAssignment, AneCostUnits, AneModelKey, AnePriority, AneRequest, AneScheduler, AneWorkload,
};

use super::LayaPackageMetadata;
use super::coreml::{BucketDescriptor, CoreMlLaya};
use super::gguf::{
    LAYA_MAX_MARKERS, LayaEmbeddingTable, LayaGguf, LayaPostHeadWeights, LayaProfile,
    LayaReadOutput, LayaTokenizer, build_attention_mask_f16,
};

/// Measured memory footprint of a loaded ANE Laya runtime.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LayaMemoryStats {
    pub weights_bytes: u64,
    pub compute_bytes: u64,
    pub host_scratch_bytes: u64,
    pub on_accelerator: bool,
}

struct LayaScratch {
    embeds: Vec<u16>,
    mask: Vec<u16>,
    mask_swa: Vec<u16>,
    hidden_planar: Vec<f32>,
    cls_row: Vec<f32>,
    marker_rows: Vec<Vec<f32>>,
}

impl LayaScratch {
    fn new(max_bucket: usize, n_embd: usize, uses_swa: bool) -> Self {
        Self {
            embeds: vec![0u16; n_embd * max_bucket],
            mask: vec![0u16; max_bucket * max_bucket],
            mask_swa: if uses_swa {
                vec![0u16; max_bucket * max_bucket]
            } else {
                Vec::new()
            },
            hidden_planar: vec![0.0f32; n_embd * max_bucket],
            cls_row: vec![0.0f32; n_embd],
            marker_rows: (0..LAYA_MAX_MARKERS)
                .map(|_| vec![0.0f32; n_embd])
                .collect(),
        }
    }

    fn host_bytes(&self) -> u64 {
        let u16_bytes = (self.embeds.len() + self.mask.len() + self.mask_swa.len()) * 2;
        let f32_bytes = (self.hidden_planar.len()
            + self.cls_row.len()
            + self.marker_rows.iter().map(Vec::len).sum::<usize>())
            * 4;
        (u16_bytes + f32_bytes) as u64
    }
}

/// Hybrid ANE + CPU Laya runtime:
/// - `token_embd.weight` single-row mmap lookup on CPU
/// - ModernBERT encoder + `type_emb` + head transformer on ANE
/// - `scorer` + marker gather + softmax/entropy/top2 + `act_head` in `f32` on CPU
pub struct LayaRuntime {
    coreml: CoreMlLaya,
    embeddings: LayaEmbeddingTable,
    post_head: LayaPostHeadWeights,
    tokenizer: LayaTokenizer,
    profile: LayaProfile,
    type_embs_fp16: Vec<Vec<u16>>,
    cos_global: Vec<u16>,
    sin_global: Vec<u16>,
    cos_swa: Vec<u16>,
    sin_swa: Vec<u16>,
    scratch: LayaScratch,
    compiled_path: PathBuf,
    #[cfg(feature = "ane-scheduler")]
    scheduler: Arc<AneScheduler>,
    #[cfg(feature = "ane-scheduler")]
    model_key: AneModelKey,
    #[cfg(feature = "ane-scheduler")]
    cost_units: AneCostUnits,
}

impl LayaRuntime {
    /// Opens a Laya GGUF paired with its compiled `.mlmodelc` using the shared ANE scheduler.
    pub fn open(gguf_path: &Path, mlmodelc_path: &Path) -> Result<Self> {
        Self::open_inner(
            gguf_path,
            mlmodelc_path,
            #[cfg(feature = "ane-scheduler")]
            AneScheduler::shared_default(),
        )
    }

    /// Opens a Laya GGUF paired with its compiled `.mlmodelc` using an explicit [`AneScheduler`].
    #[cfg(feature = "ane-scheduler")]
    pub fn open_with_scheduler(
        gguf_path: &Path,
        mlmodelc_path: &Path,
        scheduler: Arc<AneScheduler>,
    ) -> Result<Self> {
        Self::open_inner(gguf_path, mlmodelc_path, scheduler)
    }

    fn open_inner(
        gguf_path: &Path,
        mlmodelc_path: &Path,
        #[cfg(feature = "ane-scheduler")] scheduler: Arc<AneScheduler>,
    ) -> Result<Self> {
        let metadata_path = mlmodelc_path.with_extension("json");
        let meta_bytes = std::fs::read(&metadata_path)
            .with_context(|| format!("read ANE Laya metadata {}", metadata_path.display()))?;
        let metadata: LayaPackageMetadata = serde_json::from_slice(&meta_bytes)
            .with_context(|| format!("parse ANE Laya metadata {}", metadata_path.display()))?;
        if metadata.format_version != 1 {
            bail!(
                "unsupported ANE Laya metadata format_version {}",
                metadata.format_version
            );
        }
        let actual_sha = crate::sha256_file(gguf_path)?;
        if actual_sha != metadata.gguf_sha256 {
            bail!(
                "ANE Laya package {} was compiled for a different GGUF checksum",
                mlmodelc_path.display()
            );
        }

        let laya_gguf = LayaGguf::open(gguf_path)?;
        if laya_gguf.profile != metadata.profile {
            bail!(
                "ANE Laya package metadata profile does not match {}",
                gguf_path.display()
            );
        }
        let profile = laya_gguf.profile.clone();
        let tokenizer = laya_gguf.tokenizer()?;
        let post_head = laya_gguf.load_post_head_weights()?;
        let embeddings = laya_gguf.embedding_table()?;

        let descriptors: Vec<BucketDescriptor> = if metadata.buckets.is_empty() {
            bail!("ANE Laya metadata defines no compiled sequence buckets");
        } else {
            metadata
                .buckets
                .iter()
                .map(|b| BucketDescriptor {
                    function_name: (metadata.buckets.len() > 1).then(|| b.function.clone()),
                    seq_len: b.seq_len,
                })
                .collect()
        };
        let coreml = CoreMlLaya::open(mlmodelc_path, &descriptors, &profile)?;
        let max_bucket = coreml.max_seq_len();

        let type_embs_fp16 = (0..profile.n_qtype)
            .map(|qt| {
                let row = post_head.type_embedding(qt, profile.n_embd)?;
                Ok(row
                    .iter()
                    .map(|&v| f16::from_f32(v).to_bits())
                    .collect::<Vec<u16>>())
            })
            .collect::<Result<Vec<_>>>()?;

        let (cos_global, sin_global) =
            rope_fp16_tables(max_bucket, profile.n_embd_head, profile.rope_freq_base);
        let (cos_swa, sin_swa) = if profile.has_distinct_swa_rope() {
            rope_fp16_tables(max_bucket, profile.n_embd_head, profile.rope_freq_base_swa)
        } else {
            (Vec::new(), Vec::new())
        };

        let scratch = LayaScratch::new(max_bucket, profile.n_embd, profile.uses_swa());

        #[cfg(feature = "ane-scheduler")]
        let model_key = AneModelKey::from_name(&format!(
            "laya-l{}-hl{}-w{}-s{}",
            profile.n_layer, profile.n_head_layers, profile.n_embd, max_bucket
        ));
        #[cfg(feature = "ane-scheduler")]
        let cost_units = AneCostUnits::new(
            ((profile.n_layer + profile.n_head_layers) as f64 * (max_bucket as f64 / 512.0))
                .clamp(0.5, 16.0),
        )
        .unwrap_or(AneCostUnits::ONE);

        Ok(Self {
            coreml,
            embeddings,
            post_head,
            tokenizer,
            profile,
            type_embs_fp16,
            cos_global,
            sin_global,
            cos_swa,
            sin_swa,
            scratch,
            compiled_path: mlmodelc_path.to_path_buf(),
            #[cfg(feature = "ane-scheduler")]
            scheduler,
            #[cfg(feature = "ane-scheduler")]
            model_key,
            #[cfg(feature = "ane-scheduler")]
            cost_units,
        })
    }

    pub fn profile(&self) -> &LayaProfile {
        &self.profile
    }

    pub fn tokenizer(&self) -> &LayaTokenizer {
        &self.tokenizer
    }

    pub fn buckets(&self) -> Vec<usize> {
        self.coreml.bucket_seq_lens()
    }

    pub fn max_bucket(&self) -> usize {
        self.coreml.max_seq_len()
    }

    /// Runs the ANE encoder + head and returns `(bucket_seq_len, hidden_planar)` (`[n_embd, S]`).
    pub fn predict_hidden_planar(
        &mut self,
        tokens: &[i32],
        qtype: usize,
    ) -> Result<(usize, Vec<f32>)> {
        let bucket_len = self.run_ane_bucket(tokens, qtype)?;
        let out_len = self.profile.n_embd * bucket_len;
        Ok((bucket_len, self.scratch.hidden_planar[..out_len].to_vec()))
    }

    /// Executes one Laya decision sequence on ANE followed by `f32` CPU post-head scoring.
    pub fn read_sequence(
        &mut self,
        tokens: &[i32],
        qtype: usize,
        markers: &[u32],
    ) -> Result<LayaReadOutput> {
        if markers.is_empty() || markers.len() > LAYA_MAX_MARKERS {
            bail!(
                "Laya marker count {} must be in 1..={LAYA_MAX_MARKERS}",
                markers.len()
            );
        }
        for &pos in markers {
            if usize::try_from(pos).ok().is_none_or(|p| p >= tokens.len()) {
                bail!(
                    "Laya marker position {pos} >= sequence length {}",
                    tokens.len()
                );
            }
        }
        let bucket_len = self.run_ane_bucket(tokens, qtype)?;
        let c = self.profile.n_embd;
        let hidden = &self.scratch.hidden_planar[..c * bucket_len];
        for (dim, dst) in self.scratch.cls_row.iter_mut().enumerate() {
            *dst = hidden[dim * bucket_len];
        }
        for (m_idx, &pos) in markers.iter().enumerate() {
            let pos = pos as usize;
            let row = &mut self.scratch.marker_rows[m_idx];
            for (dim, dst) in row.iter_mut().enumerate() {
                *dst = hidden[dim * bucket_len + pos];
            }
        }
        let marker_refs: Vec<&[f32]> = self.scratch.marker_rows[..markers.len()]
            .iter()
            .map(Vec::as_slice)
            .collect();
        self.post_head
            .score(&self.profile, &self.scratch.cls_row, &marker_refs)
    }

    pub fn memory_stats(&self) -> Result<LayaMemoryStats> {
        let weights_bytes = dir_bytes(&self.compiled_path)?;
        let max_s = self.max_bucket() as u64;
        let n_embd = self.profile.n_embd as u64;
        // Double-buffered ANE I/O + activation estimate at the largest bucket.
        let compute_bytes = (n_embd * max_s * 4).saturating_mul(4);
        Ok(LayaMemoryStats {
            weights_bytes,
            compute_bytes,
            host_scratch_bytes: self.scratch.host_bytes(),
            on_accelerator: true,
        })
    }

    fn run_ane_bucket(&mut self, tokens: &[i32], qtype: usize) -> Result<usize> {
        if tokens.is_empty() {
            bail!("Laya sequence cannot be empty");
        }
        let seq_len = tokens.len();
        let bucket_index = self.coreml.bucket_index_for(seq_len)?;
        let bucket_len = self.coreml.bucket_seq_lens()[bucket_index];
        let c = self.profile.n_embd;
        let d = self.profile.n_embd_head;

        let embeds = &mut self.scratch.embeds[..c * bucket_len];
        embeds.fill(0);
        for (pos, &tok) in tokens.iter().enumerate() {
            let tok_idx =
                usize::try_from(tok).map_err(|_| anyhow::anyhow!("negative token id {tok}"))?;
            self.embeddings
                .read_row_fp16_strided(tok_idx, embeds, pos, bucket_len)?;
        }

        let type_emb = self
            .type_embs_fp16
            .get(qtype)
            .with_context(|| format!("Laya question type {qtype} is out of bounds"))?;
        let mask_len = bucket_len * bucket_len;
        build_attention_mask_f16(
            seq_len,
            bucket_len,
            None,
            &mut self.scratch.mask[..mask_len],
        );
        let mask_swa = if self.profile.uses_swa() {
            build_attention_mask_f16(
                seq_len,
                bucket_len,
                self.profile.swa_half_window(),
                &mut self.scratch.mask_swa[..mask_len],
            );
            Some(&self.scratch.mask_swa[..mask_len])
        } else {
            None
        };
        let rope_len = bucket_len * d;
        let rope_swa = if self.profile.has_distinct_swa_rope() {
            Some((&self.cos_swa[..rope_len], &self.sin_swa[..rope_len]))
        } else {
            None
        };
        let out_slice = &mut self.scratch.hidden_planar[..c * bucket_len];

        #[cfg(feature = "ane-scheduler")]
        {
            let request = AneRequest::new(self.model_key, AneWorkload::CoreMlGraph)
                .with_priority(AnePriority::Interactive)
                .with_units(self.cost_units)
                .with_exclusive_model(true)
                .with_cpu_fallback(false)
                .with_resident_warm(false);
            let grant = crate::trace_span("ane.laya.schedule_wait", || {
                match self.scheduler.schedule_blocking(request, None)? {
                    AneAssignment::Ane(grant) => Ok(grant),
                    AneAssignment::CpuFallback => {
                        bail!("ANE Laya dispatch routed unexpectedly to CPU fallback")
                    }
                }
            })?;
            grant.run(|_| {
                crate::trace_span("ane.laya.coreml_predict", || {
                    self.coreml.predict_bucket(
                        bucket_index,
                        embeds,
                        type_emb,
                        &self.cos_global[..rope_len],
                        &self.sin_global[..rope_len],
                        &self.scratch.mask[..mask_len],
                        mask_swa,
                        rope_swa,
                        out_slice,
                    )
                })
            })?;
        }
        #[cfg(not(feature = "ane-scheduler"))]
        {
            crate::trace_span("ane.laya.coreml_predict", || {
                self.coreml.predict_bucket(
                    bucket_index,
                    embeds,
                    type_emb,
                    &self.cos_global[..rope_len],
                    &self.sin_global[..rope_len],
                    &self.scratch.mask[..mask_len],
                    mask_swa,
                    rope_swa,
                    out_slice,
                )
            })?;
        }

        Ok(bucket_len)
    }
}

fn rope_fp16_tables(max_pos: usize, head_width: usize, base: f32) -> (Vec<u16>, Vec<u16>) {
    let half = head_width / 2;
    let mut cosine = Vec::with_capacity(max_pos * head_width);
    let mut sine = Vec::with_capacity(max_pos * head_width);
    for pos in 0..max_pos {
        for axis in 0..head_width {
            let exponent = -(((axis % half) * 2) as f32) / head_width as f32;
            let angle = pos as f32 * base.powf(exponent);
            cosine.push(f16::from_f32(angle.cos()).to_bits());
            sine.push(f16::from_f32(angle.sin()).to_bits());
        }
    }
    (cosine, sine)
}

fn dir_bytes(path: &Path) -> Result<u64> {
    if !path.is_dir() {
        return Ok(std::fs::metadata(path).map(|m| m.len()).unwrap_or(0));
    }
    let mut total = 0u64;
    for entry in std::fs::read_dir(path)? {
        let entry = entry?;
        let meta = entry.metadata()?;
        if meta.is_dir() {
            total = total.saturating_add(dir_bytes(&entry.path())?);
        } else {
            total = total.saturating_add(meta.len());
        }
    }
    Ok(total)
}
