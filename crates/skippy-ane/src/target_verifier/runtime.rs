//! Scheduled batched target verification runtime with KV rollback and CPU fallback.

use std::path::Path;
use std::sync::Arc;

use anyhow::{Context, Result, bail};
use half::f16;
use serde::Deserialize;
use skippy_ane_scheduler::ane_scheduler::{AneCostUnits, AneModelKey, AnePriority, AneScheduler};

use crate::{DispatchBackend, dispatch_with_scheduler, rope_fp16_tables};

use super::profile::{TargetLayerWeights, TargetModelWeights, TargetVerifierProfile};

#[derive(Deserialize)]
struct VerifierPackageManifest {
    format_version: u32,
    workload: String,
    weights_sha256: String,
    profile: TargetVerifierProfile,
}

/// Result of prefilling prompt tokens into a verifier lane.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PrefillOutcome {
    pub kv_len: usize,
    pub next_token: i32,
    pub backend: DispatchBackend,
}

/// Result of verifying one draft window `[d_0 .. d_{m-1}]` in a single batch.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct VerifyWindowOutcome {
    pub target_tokens: Vec<i32>,
    pub accepted_len: usize,
    pub bonus_token: i32,
    pub kv_len_before: usize,
    pub keep_len: usize,
    pub backend: DispatchBackend,
}

struct LaneState {
    kv_len: usize,
    next_token_at: Vec<i32>,
    cpu_k: Vec<Vec<f32>>,
    cpu_v: Vec<Vec<f32>>,
    cpu_kv_valid_len: usize,
}

impl LaneState {
    fn new(profile: &TargetVerifierProfile) -> Self {
        let kv_stride = profile.kv_heads * profile.context * profile.head_dim;
        Self {
            kv_len: 0,
            next_token_at: vec![0],
            cpu_k: vec![vec![0.0; kv_stride]; profile.layers],
            cpu_v: vec![vec![0.0; kv_stride]; profile.layers],
            cpu_kv_valid_len: 0,
        }
    }

    fn reset(&mut self) {
        self.kv_len = 0;
        self.next_token_at.clear();
        self.next_token_at.push(0);
        for buf in &mut self.cpu_k {
            buf.fill(0.0);
        }
        for buf in &mut self.cpu_v {
            buf.fill(0.0);
        }
        self.cpu_kv_valid_len = 0;
    }
}

struct ScratchBuffers {
    x_f16: Vec<u16>,
    write_f16: Vec<u16>,
    mask_f16: Vec<u16>,
    positions: Vec<i32>,
}

impl ScratchBuffers {
    fn new(profile: &TargetVerifierProfile) -> Self {
        let w = profile.window_tokens;
        let c = profile.context;
        Self {
            x_f16: vec![0; profile.hidden_size * w],
            write_f16: vec![0; w * c],
            mask_f16: vec![f16::MIN.to_bits(); w * c],
            positions: vec![0; w],
        }
    }
}

/// Stateful batched speculative target verifier coordinated by [`AneScheduler`].
pub struct AneTargetVerifier {
    profile: TargetVerifierProfile,
    weights: Arc<TargetModelWeights>,
    scheduler: Arc<AneScheduler>,
    model_key: AneModelKey,
    cost_units: AneCostUnits,
    allow_cpu_fallback: bool,
    resident_warm: bool,
    lanes: Vec<LaneState>,
    scratch: ScratchBuffers,
    #[cfg(target_os = "macos")]
    coreml: Option<macos::CoreMlVerifier>,
    #[cfg(feature = "conversion")]
    _package_dir: Option<tempfile::TempDir>,
}

impl AneTargetVerifier {
    /// Load a compiled `.mlmodelc` target verifier and its sibling manifest/weights.
    pub fn open(compiled_model: &Path, lanes: usize, scheduler: Arc<AneScheduler>) -> Result<Self> {
        let manifest_path = compiled_model.with_extension("json");
        let weights_path = compiled_model.with_extension("weights.f32");
        let manifest: VerifierPackageManifest = serde_json::from_slice(
            &std::fs::read(&manifest_path)
                .with_context(|| format!("read verifier manifest {}", manifest_path.display()))?,
        )
        .with_context(|| format!("parse verifier manifest {}", manifest_path.display()))?;
        if manifest.format_version != 1 || manifest.workload != "target_verifier" {
            bail!("target verifier package metadata is incompatible with this runtime");
        }
        if crate::sha256_file(&weights_path)? != manifest.weights_sha256 {
            bail!("target verifier weights checksum mismatch");
        }
        let weights = TargetModelWeights::read_f32_file(&weights_path, &manifest.profile)?;
        Self::open_with_weights(
            compiled_model,
            manifest.profile,
            Arc::new(weights),
            lanes,
            scheduler,
        )
    }

    /// Open a compiled `.mlmodelc` using already-loaded weights.
    pub fn open_with_weights(
        compiled_model: &Path,
        profile: TargetVerifierProfile,
        weights: Arc<TargetModelWeights>,
        lanes: usize,
        scheduler: Arc<AneScheduler>,
    ) -> Result<Self> {
        if lanes == 0 {
            bail!("target verifier requires at least one lane");
        }
        let key_name = format!(
            "target-verifier-l{}-h{}-c{}-w{}",
            profile.layers, profile.hidden_size, profile.context, profile.window_tokens
        );
        let cost_units = target_verifier_cost_units(&profile);
        #[cfg(target_os = "macos")]
        let coreml = Some(macos::CoreMlVerifier::open(
            compiled_model,
            lanes,
            &profile,
        )?);
        #[cfg(not(target_os = "macos"))]
        let _ = compiled_model;
        let scratch = ScratchBuffers::new(&profile);
        let lane_states = (0..lanes).map(|_| LaneState::new(&profile)).collect();
        Ok(Self {
            profile,
            weights,
            scheduler,
            model_key: AneModelKey::from_name(&key_name),
            cost_units,
            allow_cpu_fallback: true,
            resident_warm: false,
            lanes: lane_states,
            scratch,
            #[cfg(target_os = "macos")]
            coreml,
            #[cfg(feature = "conversion")]
            _package_dir: None,
        })
    }

    /// Convert weights into an isolated temporary `.mlmodelc` and attach it.
    #[cfg(feature = "conversion")]
    pub fn from_weights(
        profile: TargetVerifierProfile,
        weights: TargetModelWeights,
        lanes: usize,
        scheduler: Arc<AneScheduler>,
    ) -> Result<Self> {
        let dir = tempfile::tempdir().context("create temporary verifier package directory")?;
        let mlpackage = dir.path().join("target_verifier.mlpackage");
        let artifacts = super::conversion::convert_target_verifier(
            &super::conversion::TargetConversionOptions {
                profile,
                weights,
                out: mlpackage,
                gguf_sha256: None,
            },
        )?;
        let mut instance = Self::open(&artifacts.mlmodelc, lanes, scheduler)?;
        instance._package_dir = Some(dir);
        Ok(instance)
    }

    /// Construct a CPU-reference verifier (useful on non-macOS hosts or tests).
    pub fn cpu_only(
        profile: TargetVerifierProfile,
        weights: Arc<TargetModelWeights>,
        lanes: usize,
        scheduler: Arc<AneScheduler>,
    ) -> Result<Self> {
        if lanes == 0 {
            bail!("target verifier requires at least one lane");
        }
        let key_name = format!(
            "target-verifier-cpu-l{}-h{}-c{}-w{}",
            profile.layers, profile.hidden_size, profile.context, profile.window_tokens
        );
        let scratch = ScratchBuffers::new(&profile);
        let lane_states = (0..lanes).map(|_| LaneState::new(&profile)).collect();
        Ok(Self {
            cost_units: target_verifier_cost_units(&profile),
            profile,
            weights,
            scheduler,
            model_key: AneModelKey::from_name(&key_name),
            allow_cpu_fallback: true,
            resident_warm: true,
            lanes: lane_states,
            scratch,
            #[cfg(target_os = "macos")]
            coreml: None,
            #[cfg(feature = "conversion")]
            _package_dir: None,
        })
    }

    pub fn with_cpu_fallback(mut self, allow: bool) -> Self {
        self.allow_cpu_fallback = allow;
        self
    }

    pub fn profile(&self) -> &TargetVerifierProfile {
        &self.profile
    }

    pub fn kv_len(&self, lane: usize) -> Result<usize> {
        Ok(self.lane_ref(lane)?.kv_len)
    }

    pub fn pending_next_token(&self, lane: usize) -> Result<Option<i32>> {
        let st = self.lane_ref(lane)?;
        Ok((st.kv_len > 0).then(|| st.next_token_at[st.kv_len]))
    }

    /// Prefill prompt or repair tokens into `lane`, chunked by `window_tokens`.
    pub fn prefill(&mut self, lane: usize, tokens: &[i32]) -> Result<PrefillOutcome> {
        if tokens.is_empty() {
            bail!("target verifier prefill requires at least one token");
        }
        let base_len = self.lane_ref(lane)?.kv_len;
        if base_len + tokens.len() > self.profile.context {
            bail!(
                "target verifier context {} exceeded ({} + {})",
                self.profile.context,
                base_len,
                tokens.len()
            );
        }
        let mut last_backend = DispatchBackend::CpuFallback;
        let window = self.profile.window_tokens;
        for chunk in tokens.chunks(window) {
            let cur_pos = self.lanes[lane].kv_len;
            let (backend, predicted) = self.forward_window(lane, cur_pos, chunk)?;
            last_backend = backend;
            let st = &mut self.lanes[lane];
            st.next_token_at.truncate(cur_pos + 1);
            st.next_token_at.extend_from_slice(&predicted);
            st.kv_len = cur_pos + chunk.len();
        }
        let st = &self.lanes[lane];
        Ok(PrefillOutcome {
            kv_len: st.kv_len,
            next_token: st.next_token_at[st.kv_len],
            backend: last_backend,
        })
    }

    /// Run one batched forward pass over `draft_tokens` (`1..=window_tokens`) and
    /// compute the accepted prefix length and bonus token.
    pub fn verify_window(
        &mut self,
        lane: usize,
        draft_tokens: &[i32],
    ) -> Result<VerifyWindowOutcome> {
        if draft_tokens.is_empty() || draft_tokens.len() > self.profile.window_tokens {
            bail!(
                "verify_window expects 1..={} draft tokens, got {}",
                self.profile.window_tokens,
                draft_tokens.len()
            );
        }
        let kv_len_before = self.lane_ref(lane)?.kv_len;
        if kv_len_before == 0 || self.lanes[lane].next_token_at.len() <= kv_len_before {
            bail!("verify_window requires prefilled context before verifying drafts");
        }
        if kv_len_before + draft_tokens.len() > self.profile.context {
            bail!(
                "target verifier context {} exceeded during verify_window",
                self.profile.context
            );
        }

        let expected_first = self.lanes[lane].next_token_at[kv_len_before];
        let (backend, target_tokens) = self.forward_window(lane, kv_len_before, draft_tokens)?;
        let expected_seq = std::iter::once(expected_first).chain(target_tokens.iter().copied());
        let accepted_len = draft_tokens
            .iter()
            .zip(expected_seq)
            .take_while(|&(&draft, target)| draft == target)
            .count();
        let bonus_token = if accepted_len == 0 {
            expected_first
        } else {
            target_tokens[accepted_len - 1]
        };

        let st = &mut self.lanes[lane];
        st.next_token_at.truncate(kv_len_before + 1);
        st.next_token_at.extend_from_slice(&target_tokens);
        st.kv_len = kv_len_before + draft_tokens.len();

        Ok(VerifyWindowOutcome {
            target_tokens,
            accepted_len,
            bonus_token,
            kv_len_before,
            keep_len: kv_len_before + accepted_len,
            backend,
        })
    }

    /// Rewind the logical KV cursor on `lane` to `keep_len` so subsequent steps
    /// mask and overwrite rejected KV slots without corrupting accepted state.
    pub fn rollback(&mut self, lane: usize, keep_len: usize) -> Result<()> {
        let st = self.lane_mut(lane)?;
        if keep_len > st.kv_len {
            bail!(
                "rollback keep_len {keep_len} exceeds current kv_len {}",
                st.kv_len
            );
        }
        st.kv_len = keep_len;
        st.next_token_at.truncate(keep_len + 1);
        st.cpu_kv_valid_len = st.cpu_kv_valid_len.min(keep_len);
        Ok(())
    }

    /// Clear all KV state on `lane`.
    pub fn reset(&mut self, lane: usize) -> Result<()> {
        let st = self.lane_mut(lane)?;
        st.reset();
        #[cfg(target_os = "macos")]
        if let Some(coreml) = &mut self.coreml {
            coreml.reset(lane)?;
        }
        Ok(())
    }

    fn lane_ref(&self, lane: usize) -> Result<&LaneState> {
        self.lanes
            .get(lane)
            .with_context(|| format!("target verifier lane {lane} is invalid"))
    }

    fn lane_mut(&mut self, lane: usize) -> Result<&mut LaneState> {
        self.lanes
            .get_mut(lane)
            .with_context(|| format!("target verifier lane {lane} is invalid"))
    }

    fn prepare_inputs(&mut self, base_pos: usize, tokens: &[i32]) -> Result<()> {
        let w = self.profile.window_tokens;
        let c = self.profile.context;
        let h = self.profile.hidden_size;
        let vocab = self.profile.vocab_size;

        self.scratch.x_f16.fill(0);
        self.scratch.write_f16.fill(0);
        self.scratch.mask_f16.fill(f16::MIN.to_bits());
        self.scratch.positions.fill(0);

        for (row, &tok) in tokens.iter().enumerate() {
            let tok_idx = usize::try_from(tok)
                .ok()
                .filter(|&id| id < vocab)
                .with_context(|| format!("token {tok} out of vocabulary range {vocab}"))?;
            let embd_row = &self.weights.token_embd[tok_idx * h..(tok_idx + 1) * h];
            for (ch, &val) in embd_row.iter().enumerate() {
                self.scratch.x_f16[ch * w + row] = f16::from_f32(val).to_bits();
            }
            let pos = base_pos + row;
            self.scratch.positions[row] = i32::try_from(pos)?;
            self.scratch.write_f16[row * c + pos] = f16::ONE.to_bits();
            let mask_off = row * c;
            self.scratch.mask_f16[mask_off..=mask_off + pos].fill(f16::ZERO.to_bits());
        }
        for row in tokens.len()..w {
            let mask_off = row * c;
            self.scratch.mask_f16[mask_off] = f16::ZERO.to_bits();
        }
        Ok(())
    }

    fn forward_window(
        &mut self,
        lane: usize,
        base_pos: usize,
        tokens: &[i32],
    ) -> Result<(DispatchBackend, Vec<i32>)> {
        self.prepare_inputs(base_pos, tokens)?;
        let (pos_cos, pos_sin) = rope_fp16_tables(
            &self.scratch.positions,
            self.profile.rotary_dim,
            self.profile.rope_base,
        );
        let active_len = tokens.len();

        #[cfg(target_os = "macos")]
        if let Some(coreml) = &self.coreml {
            let profile = &self.profile;
            let weights = &self.weights;
            let scratch = &self.scratch;
            let lane_state = &mut self.lanes[lane];
            let resident_warm = &mut self.resident_warm;
            let mut dummy = [];
            return dispatch_with_scheduler(
                &self.scheduler,
                self.model_key,
                AnePriority::Interactive,
                self.cost_units,
                self.allow_cpu_fallback,
                *resident_warm,
                &mut dummy,
                |_| {
                    let out = coreml.predict(
                        lane,
                        &scratch.x_f16,
                        &scratch.write_f16,
                        &pos_cos,
                        &pos_sin,
                        &scratch.mask_f16,
                    )?;
                    *resident_warm = true;
                    Ok(out[..active_len].to_vec())
                },
                |_| {
                    if lane_state.cpu_kv_valid_len < base_pos {
                        coreml.read_kv_into_cpu(
                            lane,
                            profile,
                            base_pos,
                            &mut lane_state.cpu_k,
                            &mut lane_state.cpu_v,
                        )?;
                        lane_state.cpu_kv_valid_len = base_pos;
                    }
                    let predicted = cpu_forward_window(
                        profile,
                        weights,
                        base_pos,
                        tokens,
                        &mut lane_state.cpu_k,
                        &mut lane_state.cpu_v,
                    )?;
                    lane_state.cpu_kv_valid_len = base_pos + active_len;
                    coreml.write_cpu_kv_slots(
                        lane,
                        profile,
                        base_pos,
                        active_len,
                        &lane_state.cpu_k,
                        &lane_state.cpu_v,
                    )?;
                    Ok(predicted)
                },
            );
        }

        let lane_state = &mut self.lanes[lane];
        let predicted = cpu_forward_window(
            &self.profile,
            &self.weights,
            base_pos,
            tokens,
            &mut lane_state.cpu_k,
            &mut lane_state.cpu_v,
        )?;
        lane_state.cpu_kv_valid_len = base_pos + active_len;
        Ok((DispatchBackend::CpuFallback, predicted))
    }
}

/// Work estimate scaled to MAC count of one batched target verification pass.
pub fn target_verifier_cost_units(profile: &TargetVerifierProfile) -> AneCostUnits {
    let w = profile.window_tokens as f64;
    let h = profile.hidden_size as f64;
    let m = profile.intermediate_size as f64;
    let q_w = profile.query_width() as f64;
    let kv_w = profile.kv_width() as f64;
    let layer_macs = w * (2.0 * h * q_w + 2.0 * h * kv_w + 3.0 * h * m);
    let head_macs = w * h * (profile.vocab_size as f64);
    let total_macs = (profile.layers as f64) * layer_macs + head_macs;
    let units = (total_macs / 1.0e9).clamp(0.1, 1000.0);
    AneCostUnits::new(units).unwrap_or(AneCostUnits::ONE)
}

fn cpu_forward_window(
    profile: &TargetVerifierProfile,
    weights: &TargetModelWeights,
    base_pos: usize,
    tokens: &[i32],
    cpu_k: &mut [Vec<f32>],
    cpu_v: &mut [Vec<f32>],
) -> Result<Vec<i32>> {
    let h = profile.hidden_size;
    let n = tokens.len();
    let mut hidden = vec![0.0f32; n * h];
    for (row, &tok) in tokens.iter().enumerate() {
        let tok_idx = usize::try_from(tok)
            .ok()
            .filter(|&id| id < profile.vocab_size)
            .context("CPU verifier token out of range")?;
        hidden[row * h..(row + 1) * h]
            .copy_from_slice(&weights.token_embd[tok_idx * h..(tok_idx + 1) * h]);
    }

    for (layer_idx, layer) in weights.layers.iter().enumerate() {
        cpu_layer_step(
            profile,
            layer,
            base_pos,
            n,
            &mut hidden,
            &mut cpu_k[layer_idx],
            &mut cpu_v[layer_idx],
        );
    }

    let mut out_tokens = Vec::with_capacity(n);
    let mut normed = vec![0.0f32; h];
    for row in 0..n {
        cpu_rms_norm(
            &hidden[row * h..(row + 1) * h],
            &weights.output_norm,
            profile.rms_epsilon,
            &mut normed,
        );
        let mut best_id = 0i32;
        let mut best_logit = f32::NEG_INFINITY;
        for (tok_id, head_row) in weights.lm_head.chunks_exact(h).enumerate() {
            let logit: f32 = head_row.iter().zip(&normed).map(|(&w, &x)| w * x).sum();
            if logit > best_logit {
                best_logit = logit;
                best_id = tok_id as i32;
            }
        }
        out_tokens.push(best_id);
    }
    Ok(out_tokens)
}

fn cpu_layer_step(
    profile: &TargetVerifierProfile,
    layer: &TargetLayerWeights,
    base_pos: usize,
    n: usize,
    hidden: &mut [f32],
    k_cache: &mut [f32],
    v_cache: &mut [f32],
) {
    let h = profile.hidden_size;
    let hq = profile.query_heads;
    let hkv = profile.kv_heads;
    let d = profile.head_dim;
    let c = profile.context;
    let group = hq / hkv;

    let mut norm = vec![0.0f32; h];
    let mut q_all = vec![0.0f32; n * hq * d];
    for row in 0..n {
        let x = &hidden[row * h..(row + 1) * h];
        cpu_rms_norm(x, &layer.attn_norm, profile.rms_epsilon, &mut norm);
        let pos = base_pos + row;
        let q_slice = &mut q_all[row * hq * d..(row + 1) * hq * d];
        cpu_matvec(&layer.q_proj, &norm, q_slice);
        let mut k_vec = vec![0.0f32; hkv * d];
        let mut v_vec = vec![0.0f32; hkv * d];
        cpu_matvec(&layer.k_proj, &norm, &mut k_vec);
        cpu_matvec(&layer.v_proj, &norm, &mut v_vec);

        if let (Some(qn), Some(kn)) = (&layer.q_norm, &layer.k_norm) {
            for head in q_slice.chunks_exact_mut(d) {
                cpu_rms_norm_inplace(head, qn, profile.rms_epsilon);
            }
            for head in k_vec.chunks_exact_mut(d) {
                cpu_rms_norm_inplace(head, kn, profile.rms_epsilon);
            }
        }
        for head in q_slice.chunks_exact_mut(d) {
            cpu_rope_inplace(head, pos, profile.rotary_dim, profile.rope_base);
        }
        for (kv_h, (kh, vh)) in k_vec.chunks_exact(d).zip(v_vec.chunks_exact(d)).enumerate() {
            let mut k_rot = kh.to_vec();
            cpu_rope_inplace(&mut k_rot, pos, profile.rotary_dim, profile.rope_base);
            let slot_off = (kv_h * c + pos) * d;
            k_cache[slot_off..slot_off + d].copy_from_slice(&k_rot);
            v_cache[slot_off..slot_off + d].copy_from_slice(vh);
        }
    }

    let mut attn_out = vec![0.0f32; hq * d];
    let mut o_proj_buf = vec![0.0f32; h];
    let mut scores = Vec::with_capacity(base_pos + n);
    for row in 0..n {
        let visible_len = base_pos + row + 1;
        let q_row = &q_all[row * hq * d..(row + 1) * hq * d];
        for (head_idx, q_head) in q_row.chunks_exact(d).enumerate() {
            let kv_h = head_idx / group;
            let cache_base = kv_h * c * d;
            scores.clear();
            let mut max_score = f32::NEG_INFINITY;
            for pos in 0..visible_len {
                let k_head = &k_cache[cache_base + pos * d..cache_base + (pos + 1) * d];
                let s: f32 = q_head.iter().zip(k_head).map(|(&q, &k)| q * k).sum::<f32>()
                    * profile.attention_scale;
                max_score = max_score.max(s);
                scores.push(s);
            }
            let mut sum_exp = 0.0f32;
            for s in &mut scores {
                *s = (*s - max_score).exp();
                sum_exp += *s;
            }
            let out_head = &mut attn_out[head_idx * d..(head_idx + 1) * d];
            out_head.fill(0.0);
            for (pos, &prob) in scores.iter().enumerate() {
                let weight = prob / sum_exp;
                let v_head = &v_cache[cache_base + pos * d..cache_base + (pos + 1) * d];
                for (dst, &v_val) in out_head.iter_mut().zip(v_head) {
                    *dst += weight * v_val;
                }
            }
        }
        cpu_matvec(&layer.o_proj, &attn_out, &mut o_proj_buf);
        for (dst, &delta) in hidden[row * h..(row + 1) * h].iter_mut().zip(&o_proj_buf) {
            *dst += delta;
        }
    }

    let m = profile.intermediate_size;
    let mut ffn_act = vec![0.0f32; m];
    let mut down_buf = vec![0.0f32; h];
    for row in 0..n {
        let x = &mut hidden[row * h..(row + 1) * h];
        cpu_rms_norm(x, &layer.ffn_norm, profile.rms_epsilon, &mut norm);
        for ((slot, g_row), u_row) in ffn_act
            .iter_mut()
            .zip(layer.ffn_gate.chunks_exact(h))
            .zip(layer.ffn_up.chunks_exact(h))
        {
            let gate: f32 = g_row.iter().zip(&norm).map(|(&w, &v)| w * v).sum();
            let up: f32 = u_row.iter().zip(&norm).map(|(&w, &v)| w * v).sum();
            let silu = gate / (1.0 + (-gate).exp());
            *slot = silu * up;
        }
        cpu_matvec(&layer.ffn_down, &ffn_act, &mut down_buf);
        for (dst, &delta) in x.iter_mut().zip(&down_buf) {
            *dst += delta;
        }
    }
}

fn cpu_matvec(mat: &[f32], x: &[f32], out: &mut [f32]) {
    let cols = x.len();
    for (dst, row) in out.iter_mut().zip(mat.chunks_exact(cols)) {
        *dst = row.iter().zip(x).map(|(&w, &v)| w * v).sum();
    }
}

fn cpu_rms_norm(x: &[f32], weight: &[f32], eps: f32, out: &mut [f32]) {
    let mean_sq = x.iter().map(|&v| v * v).sum::<f32>() / (x.len() as f32);
    let inv = 1.0 / (mean_sq + eps).sqrt();
    for ((dst, &val), &w) in out.iter_mut().zip(x).zip(weight) {
        *dst = val * inv * w;
    }
}

fn cpu_rms_norm_inplace(x: &mut [f32], weight: &[f32], eps: f32) {
    let mean_sq = x.iter().map(|&v| v * v).sum::<f32>() / (x.len() as f32);
    let inv = 1.0 / (mean_sq + eps).sqrt();
    for (val, &w) in x.iter_mut().zip(weight) {
        *val = *val * inv * w;
    }
}

fn cpu_rope_inplace(head: &mut [f32], position: usize, rotary_dim: usize, base: f32) {
    let half = rotary_dim / 2;
    for i in 0..half {
        let exponent = -((i * 2) as f32) / rotary_dim as f32;
        let angle = (position as f32) * base.powf(exponent);
        let (sin, cos) = angle.sin_cos();
        let a = head[i];
        let b = head[i + half];
        head[i] = a * cos - b * sin;
        head[i + half] = a * sin + b * cos;
    }
}

#[cfg(target_os = "macos")]
mod macos {
    use std::cell::RefCell;
    use std::path::Path;

    use anyhow::{Context, Result, anyhow};
    use block2::StackBlock;
    use half::f16;
    use objc2::rc::{Retained, autoreleasepool};
    use objc2_core_ml::{
        MLDictionaryFeatureProvider, MLModel, MLMultiArray, MLPredictionOptions, MLState,
    };
    use objc2_foundation::NSString;

    use crate::coreml_common::{
        ReusableArray, build_input_provider, build_output_options, load_ane_model, provider_ref,
        read_int32_output, validate_input_shapes,
    };

    use super::super::profile::TargetVerifierProfile;

    pub(super) struct CoreMlVerifier {
        model: Retained<MLModel>,
        states: Vec<Retained<MLState>>,
        input_x: ReusableArray,
        input_write: ReusableArray,
        input_cos: ReusableArray,
        input_sin: ReusableArray,
        input_mask: ReusableArray,
        _output_tokens: ReusableArray,
        provider: Retained<MLDictionaryFeatureProvider>,
        options: Retained<MLPredictionOptions>,
        window_tokens: usize,
    }

    impl CoreMlVerifier {
        pub(super) fn open(
            path: &Path,
            lanes: usize,
            profile: &TargetVerifierProfile,
        ) -> Result<Self> {
            autoreleasepool(|_| {
                let model = load_ane_model(path, "ANE target verifier")?;
                let w = profile.window_tokens;
                let c = profile.context;
                let h = profile.hidden_size;
                let dr = profile.rotary_dim;
                validate_input_shapes(
                    &model,
                    &[
                        ("x", &[1, h, 1, w]),
                        ("write", &[w, c]),
                        ("pos_cos", &[w, dr]),
                        ("pos_sin", &[w, dr]),
                        ("mask", &[w, c]),
                    ],
                    "ANE target verifier",
                )?;
                let states = (0..lanes).map(|_| unsafe { model.newState() }).collect();
                let input_x = ReusableArray::new_fp16(&[1, h, 1, w], "verifier x")?;
                let input_write = ReusableArray::new_fp16(&[w, c], "verifier write")?;
                let input_cos = ReusableArray::new_fp16(&[w, dr], "verifier pos_cos")?;
                let input_sin = ReusableArray::new_fp16(&[w, dr], "verifier pos_sin")?;
                let input_mask = ReusableArray::new_fp16(&[w, c], "verifier mask")?;
                let output_tokens = ReusableArray::new_int32(&[1, 1, w], "verifier tokens")?;
                let provider = build_input_provider(
                    &[
                        ("x", input_x.feature_value()),
                        ("write", input_write.feature_value()),
                        ("pos_cos", input_cos.feature_value()),
                        ("pos_sin", input_sin.feature_value()),
                        ("mask", input_mask.feature_value()),
                    ],
                    "ANE target verifier",
                )?;
                let options = build_output_options(&[("tokens", output_tokens.array())]);
                Ok(Self {
                    model,
                    states,
                    input_x,
                    input_write,
                    input_cos,
                    input_sin,
                    input_mask,
                    _output_tokens: output_tokens,
                    provider,
                    options,
                    window_tokens: w,
                })
            })
        }

        pub(super) fn reset(&mut self, lane: usize) -> Result<()> {
            let state = self
                .states
                .get_mut(lane)
                .context("target verifier lane is invalid")?;
            *state = unsafe { self.model.newState() };
            Ok(())
        }

        pub(super) fn predict(
            &self,
            lane: usize,
            x: &[u16],
            write: &[u16],
            pos_cos: &[u16],
            pos_sin: &[u16],
            mask: &[u16],
        ) -> Result<Vec<i32>> {
            let state = self
                .states
                .get(lane)
                .context("target verifier lane is invalid")?;
            autoreleasepool(|_| {
                self.input_x.write_fp16_bits(x)?;
                self.input_write.write_fp16_bits(write)?;
                self.input_cos.write_fp16_bits(pos_cos)?;
                self.input_sin.write_fp16_bits(pos_sin)?;
                self.input_mask.write_fp16_bits(mask)?;
                let output = unsafe {
                    self.model.predictionFromFeatures_usingState_options_error(
                        provider_ref(&self.provider),
                        state,
                        &self.options,
                    )
                }
                .map_err(|error| anyhow!("Core ML target verifier failed: {error:?}"))?;
                read_int32_output(
                    &output,
                    "tokens",
                    &[1, 1, self.window_tokens],
                    "ANE target verifier",
                )
            })
        }

        pub(super) fn read_kv_into_cpu(
            &self,
            lane: usize,
            profile: &TargetVerifierProfile,
            valid_len: usize,
            cpu_k: &mut [Vec<f32>],
            cpu_v: &mut [Vec<f32>],
        ) -> Result<()> {
            let state = self.states.get(lane).context("invalid lane")?;
            for idx in 0..profile.layers {
                read_state_tensor(
                    state,
                    &format!("k{idx}"),
                    profile,
                    valid_len,
                    &mut cpu_k[idx],
                )?;
                read_state_tensor(
                    state,
                    &format!("v{idx}"),
                    profile,
                    valid_len,
                    &mut cpu_v[idx],
                )?;
            }
            Ok(())
        }

        pub(super) fn write_cpu_kv_slots(
            &self,
            lane: usize,
            profile: &TargetVerifierProfile,
            base_pos: usize,
            active_len: usize,
            cpu_k: &[Vec<f32>],
            cpu_v: &[Vec<f32>],
        ) -> Result<()> {
            let state = self.states.get(lane).context("invalid lane")?;
            for idx in 0..profile.layers {
                write_state_tensor(
                    state,
                    &format!("k{idx}"),
                    profile,
                    base_pos,
                    active_len,
                    &cpu_k[idx],
                )?;
                write_state_tensor(
                    state,
                    &format!("v{idx}"),
                    profile,
                    base_pos,
                    active_len,
                    &cpu_v[idx],
                )?;
            }
            Ok(())
        }
    }

    fn read_state_tensor(
        state: &MLState,
        name: &str,
        profile: &TargetVerifierProfile,
        valid_len: usize,
        dst: &mut [f32],
    ) -> Result<()> {
        let hkv = profile.kv_heads;
        let c = profile.context;
        let d = profile.head_dim;
        let dst_cell = RefCell::new(dst);
        let dst_ref = &dst_cell;
        let state_name = NSString::from_str(name);
        let handler = StackBlock::new(move |arr_ptr: std::ptr::NonNull<MLMultiArray>| {
            let arr = unsafe { arr_ptr.as_ref() };
            let copy = StackBlock::new(
                move |src: std::ptr::NonNull<std::ffi::c_void>, size: isize| {
                    let Ok(size) = usize::try_from(size) else {
                        return;
                    };
                    if size % 2 != 0 || !src.as_ptr().cast::<u16>().is_aligned() {
                        return;
                    }
                    let storage =
                        unsafe { std::slice::from_raw_parts(src.as_ptr().cast::<u16>(), size / 2) };
                    let mut out = dst_ref.borrow_mut();
                    for head in 0..hkv {
                        let row_start = head * c * d;
                        let len = valid_len * d;
                        if row_start + len <= storage.len() && row_start + len <= out.len() {
                            for (slot, &bits) in out[row_start..row_start + len]
                                .iter_mut()
                                .zip(&storage[row_start..row_start + len])
                            {
                                *slot = f16::from_bits(bits).to_f32();
                            }
                        }
                    }
                },
            );
            unsafe { arr.getBytesWithHandler(&copy) };
        });
        unsafe { state.getMultiArrayForStateNamed_handler(&state_name, &handler) };
        Ok(())
    }

    fn write_state_tensor(
        state: &MLState,
        name: &str,
        profile: &TargetVerifierProfile,
        base_pos: usize,
        active_len: usize,
        src: &[f32],
    ) -> Result<()> {
        let hkv = profile.kv_heads;
        let c = profile.context;
        let d = profile.head_dim;
        let state_name = NSString::from_str(name);
        let handler = StackBlock::new(move |arr_ptr: std::ptr::NonNull<MLMultiArray>| {
            let arr = unsafe { arr_ptr.as_ref() };
            let copy = StackBlock::new(
                move |dst: std::ptr::NonNull<std::ffi::c_void>, size: isize, _| {
                    let Ok(size) = usize::try_from(size) else {
                        return;
                    };
                    if size % 2 != 0 || !dst.as_ptr().cast::<u16>().is_aligned() {
                        return;
                    }
                    let storage = unsafe {
                        std::slice::from_raw_parts_mut(dst.as_ptr().cast::<u16>(), size / 2)
                    };
                    for head in 0..hkv {
                        let start = (head * c + base_pos) * d;
                        let len = active_len * d;
                        if start + len <= storage.len() && start + len <= src.len() {
                            for (slot, &val) in storage[start..start + len]
                                .iter_mut()
                                .zip(&src[start..start + len])
                            {
                                *slot = f16::from_f32(val).to_bits();
                            }
                        }
                    }
                },
            );
            unsafe { arr.getMutableBytesWithHandler(&copy) };
        });
        unsafe { state.getMultiArrayForStateNamed_handler(&state_name, &handler) };
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use skippy_ane_scheduler::ane_scheduler::{AneScheduler, AneSchedulerConfig};

    use super::*;

    fn synthetic_cpu_profile(window: usize) -> TargetVerifierProfile {
        TargetVerifierProfile::new(
            2, 64, 128, 4, 2, 16, 16, 128, 48, window, 10_000.0, 1e-6, None, true,
        )
        .unwrap()
    }

    #[test]
    fn cpu_verifier_covers_full_partial_zero_acceptance_and_rollback_parity() {
        let profile = synthetic_cpu_profile(4);
        let weights = Arc::new(TargetModelWeights::synthetic(&profile, 77));
        let scheduler = AneScheduler::new(AneSchedulerConfig::default());
        let mut verifier =
            AneTargetVerifier::cpu_only(profile.clone(), weights, 2, scheduler).unwrap();

        let prompt = [3i32, 11, 29];
        let p0 = verifier.prefill(0, &prompt).unwrap();
        // Reference 1-token sequential decode on lane 1.
        let r0 = verifier.prefill(1, &prompt).unwrap();
        assert_eq!(p0.next_token, r0.next_token);

        let mut seq = Vec::new();
        let mut tok = r0.next_token;
        for _ in 0..14 {
            seq.push(tok);
            tok = verifier.prefill(1, &[tok]).unwrap().next_token;
        }
        seq.push(tok);

        // 1. Full acceptance (4 drafts).
        let full = verifier.verify_window(0, &seq[0..4]).unwrap();
        assert_eq!(full.accepted_len, 4);
        assert_eq!(full.bonus_token, seq[4]);
        assert_eq!(verifier.kv_len(0).unwrap(), 7);

        // 2. Partial acceptance (2 match, 2 mismatch) + rollback + next step parity.
        let wrong_a = (seq[6] + 1) % (profile.vocab_size as i32);
        let wrong_b = (seq[7] + 2) % (profile.vocab_size as i32);
        let partial = verifier
            .verify_window(0, &[seq[4], seq[5], wrong_a, wrong_b])
            .unwrap();
        assert_eq!(partial.accepted_len, 2);
        assert_eq!(partial.bonus_token, seq[6]);
        assert_eq!(partial.keep_len, 9);
        verifier.rollback(0, partial.keep_len).unwrap();
        assert_eq!(verifier.kv_len(0).unwrap(), 9);
        assert_eq!(verifier.pending_next_token(0).unwrap(), Some(seq[6]));

        let after_partial = verifier.verify_window(0, &seq[6..10]).unwrap();
        assert_eq!(after_partial.accepted_len, 4);
        assert_eq!(after_partial.bonus_token, seq[10]);

        // 3. Zero acceptance + rollback + next step parity.
        let bad0 = (seq[10] + 1) % (profile.vocab_size as i32);
        let zero = verifier
            .verify_window(0, &[bad0, bad0, bad0, bad0])
            .unwrap();
        assert_eq!(zero.accepted_len, 0);
        assert_eq!(zero.bonus_token, seq[10]);
        assert_eq!(zero.keep_len, 13);
        verifier.rollback(0, zero.keep_len).unwrap();

        let recovered = verifier.verify_window(0, &seq[10..14]).unwrap();
        assert_eq!(recovered.accepted_len, 4);
        assert_eq!(recovered.bonus_token, seq[14]);
    }

    #[cfg(all(target_os = "macos", feature = "conversion"))]
    #[test]
    fn ane_verifier_places_on_ane_verifies_rollback_and_releases_grants() {
        use std::num::NonZeroUsize;

        use skippy_ane_scheduler::ane_plan::{
            AneLimits, AneSlots, ContentionCap, FallbackWait, LatencyBoundedAnePolicy,
            LatencyBoundedParams, MaxWait,
        };
        use skippy_ane_scheduler::ane_scheduler::{AneAssignment, AneRequest, AneWorkload};

        let dir = tempfile::tempdir().unwrap();
        let profile = TargetVerifierProfile::new(
            2, 1024, 2048, 8, 2, 128, 128, 1024, 64, 4, 10_000.0, 1e-6, None, true,
        )
        .unwrap();
        let weights = TargetModelWeights::synthetic(&profile, 991);
        let artifacts = super::super::conversion::convert_target_verifier(
            &super::super::conversion::TargetConversionOptions {
                profile: profile.clone(),
                weights,
                out: dir.path().join("verifier.mlpackage"),
                gguf_sha256: None,
            },
        )
        .unwrap();
        assert!(artifacts.neural_operations > 0);
        assert_eq!(
            artifacts.neural_operations,
            artifacts.neural_operations_on_ane
        );

        let scheduler = AneScheduler::new(AneSchedulerConfig {
            limits: AneLimits {
                max_in_flight: AneSlots::new(NonZeroUsize::new(1).unwrap()),
                ..AneLimits::default()
            },
            policy: Box::new(LatencyBoundedAnePolicy::new(LatencyBoundedParams {
                contention_cap: ContentionCap::DEFAULT,
                max_wait: MaxWait::DEFAULT,
                fallback_wait: FallbackWait::IMMEDIATE,
                ..LatencyBoundedParams::default()
            })),
            ..AneSchedulerConfig::default()
        });
        let mut verifier =
            AneTargetVerifier::open(&artifacts.mlmodelc, 2, Arc::clone(&scheduler)).unwrap();

        let prompt = [5i32, 42, 123];
        let p0 = verifier.prefill(0, &prompt).unwrap();
        assert_eq!(p0.backend, DispatchBackend::Ane);
        assert_eq!(scheduler.snapshot().active, 0);

        // Sequential 1-token ANE decode on lane 1 as ground truth.
        let r0 = verifier.prefill(1, &prompt).unwrap();
        assert_eq!(p0.next_token, r0.next_token);
        let mut seq = Vec::new();
        let mut tok = r0.next_token;
        for _ in 0..14 {
            seq.push(tok);
            let step = verifier.prefill(1, &[tok]).unwrap();
            assert_eq!(step.backend, DispatchBackend::Ane);
            tok = step.next_token;
        }
        seq.push(tok);

        // Full acceptance on ANE.
        let full = verifier.verify_window(0, &seq[0..4]).unwrap();
        assert_eq!(full.backend, DispatchBackend::Ane);
        assert_eq!(full.accepted_len, 4);
        assert_eq!(full.bonus_token, seq[4]);

        // Partial acceptance + rollback + exact next-step parity on ANE.
        let wrong_a = (seq[6] + 7) % (profile.vocab_size as i32);
        let wrong_b = (seq[7] + 13) % (profile.vocab_size as i32);
        let partial = verifier
            .verify_window(0, &[seq[4], seq[5], wrong_a, wrong_b])
            .unwrap();
        assert_eq!(partial.accepted_len, 2);
        assert_eq!(partial.bonus_token, seq[6]);
        verifier.rollback(0, partial.keep_len).unwrap();
        let next = verifier.verify_window(0, &seq[6..10]).unwrap();
        assert_eq!(next.accepted_len, 4);
        assert_eq!(next.bonus_token, seq[10]);

        // Zero acceptance + rollback + exact recovery on ANE.
        let bad0 = (seq[10] + 11) % (profile.vocab_size as i32);
        let zero = verifier
            .verify_window(0, &[bad0, bad0, bad0, bad0])
            .unwrap();
        assert_eq!(zero.accepted_len, 0);
        assert_eq!(zero.bonus_token, seq[10]);
        verifier.rollback(0, zero.keep_len).unwrap();
        let recovered = verifier.verify_window(0, &seq[10..14]).unwrap();
        assert_eq!(recovered.accepted_len, 4);
        assert_eq!(recovered.bonus_token, seq[14]);
        assert_eq!(scheduler.snapshot().active, 0);

        // Saturate scheduler slot -> CPU fallback works and releases on error.
        let held = scheduler
            .schedule_blocking(
                AneRequest::new(AneModelKey::from_name("busy"), AneWorkload::CoreMlGraph),
                None,
            )
            .unwrap();
        let AneAssignment::Ane(grant) = held else {
            panic!("expected grant");
        };
        let fb = verifier.prefill(0, &[seq[14]]).unwrap();
        assert_eq!(fb.backend, DispatchBackend::CpuFallback);
        assert_eq!(scheduler.snapshot().active, 1);
        drop(grant);
        assert_eq!(scheduler.snapshot().active, 0);

        // Verify error inside scheduled ANE execution releases the grant.
        let mut dummy = [];
        let err = dispatch_with_scheduler::<()>(
            &scheduler,
            AneModelKey::from_name("verifier-err"),
            AnePriority::Interactive,
            AneCostUnits::ONE,
            false,
            true,
            &mut dummy,
            |_| bail!("injected verifier failure"),
            |_| unreachable!(),
        )
        .unwrap_err();
        assert!(err.to_string().contains("injected verifier failure"));
        assert_eq!(scheduler.snapshot().active, 0);
    }
}
