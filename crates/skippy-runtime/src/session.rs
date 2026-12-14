use std::ptr;
use std::sync::Arc;

use anyhow::{Context, Result, anyhow};

use crate::chat_sampling_metadata::{
    chat_sampling_metadata_for_native, parse_chat_sampling_metadata,
};
use crate::dflash::DecodedRows;
use crate::error::{chat_sampler_error, execution_error, mtp_error, stage_error, state_error};
use crate::{GenerationSignalWindow, NativeMtpDraft, SamplingConfig, TokenLogprobs, TokenSignal};

/// Graph reuse counters read from the native context.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct GraphReuseStats {
    pub graphs_reused: u64,
    pub tokens_evaluated: u64,
}

impl GraphReuseStats {
    /// Graph reuses per single-token evaluation, if any evaluation happened.
    ///
    /// `tokens_evaluated` counts single-token decode calls -- llama.cpp routes
    /// multi-token work to the prompt-eval counters -- while a reuse on a
    /// multi-token decode still increments the numerator, so a batched or
    /// speculative step can push this above 1. The raw counters are the
    /// authoritative fields for diagnosis.
    pub fn reuse_rate(self) -> Option<f64> {
        (self.tokens_evaluated > 0)
            .then(|| self.graphs_reused as f64 / self.tokens_evaluated as f64)
    }
}

pub struct StageSession {
    // Dropped before `model` so the C++ session releases its context lease
    // while `StageModelInner::staged` is still live.
    pub(crate) staged: Option<skippy::StagedSession<'static>>,
    pub(crate) session_id: u64,
    pub(crate) model_raw: *const skippy_ffi::Opaque,
    pub(crate) model: Option<Arc<crate::native::StageModelInner>>,
    pub(crate) token_count: u64,
    pub(crate) borrowed_prefix_tokens: Option<usize>,
    pub(crate) terminal_stage: bool,
    pub(crate) full_model_only: bool,
    /// Whether one native batch may carry activation exports for more than one
    /// request. False for memory layouts that split an all-output batch by
    /// sequence, where only the last microbatch's exports stay live.
    pub(crate) batched_activation_exports: bool,
    /// Attached DFlash draft that mirrors this session's target positions.
    pub(crate) dflash: Option<crate::dflash::DFlashSessionLink>,
    /// Split-DFlash feature capture and the rows an earlier stage sent.
    pub(crate) dflash_split: Option<Box<crate::dflash::DFlashSplitSession>>,
    pub(crate) signal_history: Vec<skippy::TokenSignal>,
    pub(crate) token_history: Vec<i32>,
    pub(crate) state: skippy::SessionState,
    pub(crate) sampler: Option<skippy::ChatSampler>,
    pub(crate) sampler_metadata_json: Option<String>,
    pub(crate) sampler_policy: Option<skippy::SamplingPolicy>,
    pub(crate) chat_sampler_configured: bool,
    pub(crate) scratch: Option<skippy::NativeBatchScratch>,
    pub(crate) mtp_embd_scratch: Vec<f32>,
    pub(crate) verify_host: skippy::VerifyWindowHost,
}

pub struct DecodeBatchRequest<'a> {
    pub session: &'a mut StageSession,
    pub token_id: i32,
    pub sampling: Option<&'a SamplingConfig>,
}

fn native_position_to_u64(native_position: i32) -> Result<u64> {
    u64::try_from(native_position)
        .map_err(|_| anyhow!("skippy session has no valid native position"))
}

fn validate_native_sequence_id(sequence_id: i32) -> Result<i32> {
    if sequence_id < 0 {
        return Err(anyhow!("skippy session has no valid native sequence ID"));
    }
    Ok(sequence_id)
}

// `StageSession` owns per-session host/native handles and requires external
// caller serialization per session; it does not synchronize concurrent use internally.
unsafe impl Send for StageSession {}

impl StageSession {
    #[allow(dead_code)]
    pub(crate) fn detached_with(
        token_count: u64,
        terminal_stage: bool,
        full_model_only: bool,
        batched_activation_exports: bool,
    ) -> Self {
        Self {
            staged: None,
            session_id: 0,
            model_raw: std::ptr::null(),
            model: None,
            token_count,
            borrowed_prefix_tokens: None,
            terminal_stage,
            full_model_only,
            batched_activation_exports,
            dflash: None,
            dflash_split: None,
            signal_history: Vec::new(),
            token_history: Vec::new(),
            state: skippy::SessionState::new().expect("detached session state"),
            sampler: None,
            sampler_metadata_json: None,
            sampler_policy: None,
            chat_sampler_configured: false,
            scratch: Some(skippy::NativeBatchScratch::new().expect("detached batch scratch")),
            mtp_embd_scratch: Vec::new(),
            verify_host: skippy::VerifyWindowHost::new().expect("detached verify host"),
        }
    }

    pub(crate) fn is_active(&self) -> bool {
        self.staged.is_some()
    }

    pub(crate) fn session_handle_id(&self) -> u64 {
        self.session_id
    }

    pub(crate) fn staged(&self) -> Result<&skippy::StagedSession<'static>> {
        self.staged
            .as_ref()
            .ok_or_else(|| anyhow!("an active session is required"))
    }

    pub(crate) fn staged_mut(&mut self) -> Result<&mut skippy::StagedSession<'static>> {
        self.staged
            .as_mut()
            .ok_or_else(|| anyhow!("an active session is required"))
    }

    pub(crate) fn llama_context_ptr(&self) -> Result<*mut skippy_ffi::Opaque> {
        let ctx: *mut skippy_ffi::Opaque = self.staged()?.llama_context().cast();
        if ctx.is_null() {
            return Err(anyhow!("skippy session has no active native llama_context"));
        }
        Ok(ctx)
    }

    pub(crate) fn begin_external_decode(&mut self) -> Result<()> {
        self.staged_mut()?
            .begin_external_decode()
            .map_err(stage_error)
    }

    pub(crate) fn end_external_decode(&mut self) -> Result<()> {
        self.staged_mut()?
            .end_external_decode()
            .map_err(stage_error)
    }

    pub(crate) fn with_external_decode<T>(
        &mut self,
        body: impl FnOnce(&mut Self) -> Result<T>,
    ) -> Result<T> {
        self.begin_external_decode()?;
        let res = body(self);
        let end_res = self.end_external_decode();
        let val = res?;
        end_res?;
        Ok(val)
    }

    pub(crate) fn sync_state_position(&mut self, token_count: u64) {
        if let Ok(position) = i32::try_from(token_count) {
            let _ = self.state.set_position(position);
        }
    }

    pub(crate) fn record_sampled_logprobs(
        &mut self,
        predicted_token: i32,
        logits_index: i32,
        sampling: Option<&SamplingConfig>,
    ) {
        if !self.terminal_stage {
            return;
        }
        let Some(top_logprobs) = sampling.and_then(|config| config.top_logprobs) else {
            return;
        };
        let Some(staged) = self.staged.as_ref() else {
            return;
        };
        let ctx: *mut skippy_ffi::Opaque = staged.llama_context().cast();
        let computed = unsafe {
            skippy::compute_context_token_logprobs(
                self.model_raw.cast(),
                ctx.cast(),
                logits_index,
                skippy::Token(predicted_token),
                top_logprobs,
            )
        };
        let entry = match computed {
            Ok(logprobs) => logprobs,
            Err(_) => skippy::TokenLogprobs {
                token: skippy::Token(predicted_token),
                logprob: f32::NAN,
                top: Vec::new(),
            },
        };
        let _ = self.state.record_token_logprobs(&entry);
    }

    pub(crate) fn truncate_histories(&mut self, token_count: u64) {
        let limit = usize::try_from(token_count).unwrap_or(usize::MAX);
        self.token_history.truncate(limit);
        self.signal_history.truncate(limit);
    }

    pub(crate) fn clear_histories(&mut self) {
        self.token_history.clear();
        self.signal_history.clear();
        self.state.clear_for_non_chat_workload();
    }

    /// Restore the actual prefix tokens after importing KV/recurrent state.
    /// Native sampling retains its chat configuration and restarts acceptance
    /// over this history, including penalties and generated-token grammar state.
    pub fn restore_token_history(&mut self, token_ids: &[i32]) -> Result<()> {
        let skippy_tokens = skippy::Token::from_i32_slice(token_ids);
        self.staged_mut()?
            .restore_token_history(skippy_tokens)
            .map_err(stage_error)?;
        self.token_history.clear();
        self.token_history.extend_from_slice(token_ids);
        self.signal_history.clear();
        self.sync_state_position(self.token_count);
        let _ = self.state.restore_token_history(token_ids);
        Ok(())
    }

    /// Graph reuse counters for this session's llama context.
    ///
    /// `n_reused` counts compute graphs reused instead of rebuilt; `n_eval`
    /// counts generated tokens. Together they give the reuse hit rate under
    /// real load, which until now could only be inferred from throughput
    /// deltas between builds -- an inference that cannot separate "reuse is
    /// firing and the residual cost is elsewhere" from "reuse is not firing".
    pub fn graph_reuse_stats(&self) -> Option<GraphReuseStats> {
        let ctx: *mut skippy_ffi::Opaque = self.staged.as_ref()?.llama_context().cast();
        if ctx.is_null() {
            return None;
        }
        // Optional symbol: a runtime without it simply reports no stats.
        let perf_fn = skippy_ffi::llama_perf_context_optional()?;
        let perf = unsafe { perf_fn(ctx) };
        Some(GraphReuseStats {
            graphs_reused: perf.n_reused.max(0) as u64,
            tokens_evaluated: perf.n_eval.max(0) as u64,
        })
    }

    pub fn token_count(&self) -> u64 {
        self.token_count
    }

    /// Returns the position reported by the native runtime.
    pub fn native_position(&self) -> Result<u64> {
        let native_position = self.staged()?.position();
        native_position_to_u64(native_position)
    }

    /// Returns the native llama.cpp sequence used by this session.
    pub fn native_sequence_id(&self) -> Result<i32> {
        let sequence_id = self.staged()?.sequence_id();
        validate_native_sequence_id(sequence_id)
    }

    pub fn batch_size(&self) -> Result<usize> {
        let ctx: *const skippy_ffi::Opaque = self
            .staged
            .as_ref()
            .ok_or_else(|| anyhow!("skippy session has no valid batch size"))?
            .llama_context()
            .cast();
        if ctx.is_null() {
            return Err(anyhow!("skippy session has no valid batch size"));
        }
        let n_batch = unsafe { skippy_ffi::llama_n_batch(ctx) };
        if n_batch == 0 {
            return Err(anyhow!("skippy session has no valid batch size"));
        }
        usize::try_from(n_batch).context("session batch size exceeds usize")
    }

    pub(crate) fn retire_and_clear_sampler(&mut self) {
        if let Some(mut sampler) = self.sampler.take() {
            if let Some(staged) = self.staged.as_ref() {
                let ctx = staged.llama_context();
                let seq_id = staged.sequence_id();
                if !ctx.is_null() && seq_id >= 0 {
                    let _ = unsafe { sampler.retire_from_context(ctx, seq_id) };
                }
            }
        }
        self.sampler_metadata_json = None;
        self.sampler_policy = None;
        self.chat_sampler_configured = false;
    }

    fn try_attach_sampler_to_context(&mut self) {
        let (Some(staged), Some(sampler)) = (self.staged.as_ref(), self.sampler.as_mut()) else {
            return;
        };
        let ctx = staged.llama_context();
        let seq_id = staged.sequence_id();
        if !ctx.is_null() && seq_id >= 0 {
            let _ = unsafe { sampler.attach_to_context(ctx, seq_id) };
        }
    }

    fn retire_sampler_before_reconfigure(&mut self) -> bool {
        let Some(sampler) = self.sampler.as_mut() else {
            return false;
        };
        let was_verifying = sampler.metadata().backend_verifying;
        if let Some(staged) = self.staged.as_ref() {
            let ctx = staged.llama_context();
            let seq_id = staged.sequence_id();
            if !ctx.is_null() && seq_id >= 0 {
                let _ = unsafe { sampler.retire_from_context(ctx, seq_id) };
            }
        }
        was_verifying
    }

    pub(crate) fn sync_native_session_position(&mut self, token_count: u64) -> Result<()> {
        let n_past = i32::try_from(token_count).context("session position exceeds i32")?;
        let Some(staged) = self.staged.as_mut() else {
            return Ok(());
        };
        staged.set_position(n_past).map_err(stage_error)
    }

    pub(crate) fn token_is_eog(&self, token: i32) -> Result<bool> {
        self.model
            .as_ref()
            .ok_or_else(|| anyhow!("session has no native stage model"))?
            .token_is_eog(token)
    }

    pub(crate) fn settle_verify_before_decode(&mut self) -> Result<()> {
        let Some(staged) = self.staged.as_mut() else {
            return Ok(());
        };
        staged
            .settle_verify_before_decode(&mut self.verify_host, &self.state)
            .map_err(state_error)
    }

    pub(crate) fn prepare_sampler_for_step(
        &mut self,
        sampling: Option<&SamplingConfig>,
    ) -> Result<bool> {
        let Some(cfg) = sampling else {
            return Ok(self.chat_sampler_configured && self.sampler.is_some());
        };
        let policy = cfg.to_sampling_policy()?;
        let allow_backend_attach = cfg.enabled;
        if self.sampler.is_some() {
            if self.sampler_policy.as_ref() == Some(&policy) {
                if allow_backend_attach {
                    self.try_attach_sampler_to_context();
                }
                return Ok(true);
            }
            let reused = self
                .sampler
                .as_mut()
                .expect("sampler present")
                .try_reuse(&policy, self.chat_sampler_configured, self.token_count)
                .map_err(chat_sampler_error)?;
            if reused {
                self.sampler_policy = Some(policy);
                if allow_backend_attach {
                    self.try_attach_sampler_to_context();
                }
                return Ok(true);
            }
            let chat_metadata = if self.chat_sampler_configured {
                self.sampler_metadata_json
                    .as_deref()
                    .map(parse_chat_sampling_metadata)
                    .transpose()?
                    .flatten()
            } else {
                None
            };
            let sampler_cfg = skippy::ChatSamplerConfig {
                policy: policy.clone(),
                chat_metadata,
                configure_reasoning: true,
            };
            let was_verifying = self.retire_sampler_before_reconfigure();
            let sampler = self.sampler.as_mut().expect("sampler present");
            unsafe { sampler.reconfigure(self.model_raw.cast(), &sampler_cfg) }
                .map_err(chat_sampler_error)?;
            sampler.reset(self.token_count);
            if was_verifying {
                sampler.mark_verifying();
            }
            self.sampler_policy = Some(policy);
            if allow_backend_attach {
                self.try_attach_sampler_to_context();
            }
            return Ok(true);
        }
        let sampler_cfg = skippy::ChatSamplerConfig {
            policy: policy.clone(),
            chat_metadata: None,
            configure_reasoning: true,
        };
        let mut sampler =
            unsafe { skippy::ChatSampler::create(self.model_raw.cast(), &sampler_cfg) }
                .map_err(chat_sampler_error)?;
        sampler.reset(self.token_count);
        self.sampler = Some(sampler);
        self.sampler_policy = Some(policy);
        if allow_backend_attach {
            self.try_attach_sampler_to_context();
        }
        Ok(true)
    }

    pub(crate) fn ensure_sampler_for_step(
        &mut self,
        sampling: Option<&SamplingConfig>,
    ) -> Result<()> {
        if self.prepare_sampler_for_step(sampling)? {
            return Ok(());
        }
        let default_cfg = SamplingConfig::default();
        self.prepare_sampler_for_step(Some(&default_cfg))?;
        Ok(())
    }

    pub(crate) fn populate_frame_mtp_embeddings(
        &mut self,
        input_desc: Option<&skippy::ActivationFrameDescriptor>,
        input_payload: &[u8],
        token_count: usize,
    ) {
        self.mtp_embd_scratch.clear();
        let Some(desc) = input_desc else {
            return;
        };
        let Some(bytes) = skippy::find_mtp_input_embedding_slice(desc, input_payload, token_count)
        else {
            return;
        };
        self.mtp_embd_scratch.reserve(bytes.len() / 4);
        self.mtp_embd_scratch.extend(
            bytes
                .as_chunks::<4>()
                .0
                .iter()
                .copied()
                .map(f32::from_ne_bytes),
        );
    }

    pub(crate) fn companion_mtp_context_for_step(
        &self,
        ctx: *mut std::ffi::c_void,
    ) -> *mut std::ffi::c_void {
        if !self.terminal_stage || ctx.is_null() {
            return ptr::null_mut();
        }
        unsafe { skippy::companion_mtp_context(ctx) }
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn sync_and_propose_mtp_after_step(
        &mut self,
        ctx: *mut std::ffi::c_void,
        mtp_ctx: *mut std::ffi::c_void,
        seq_id: i32,
        tokens: &[skippy::Token],
        frame_input_embeddings: &[f32],
        prev_token_count: u64,
        new_token_count: u64,
        target_row_offset: usize,
        predicted_token: Option<skippy::Token>,
        max_draft_tokens: usize,
    ) -> Result<Option<NativeMtpDraft>> {
        if mtp_ctx.is_null() || !self.terminal_stage {
            return Ok(None);
        }
        let handles = skippy::MtpTargetHandles {
            target_ctx: ctx,
            mtp_ctx,
            sequence_id: seq_id,
            is_terminal_stage: self.terminal_stage,
        };
        let token_start = i32::try_from(prev_token_count).context("MTP token_start exceeds i32")?;
        let sync_tokens = if frame_input_embeddings.is_empty() {
            tokens
        } else {
            &[][..]
        };
        let sync_input = skippy::MtpSyncInput {
            token_ids: sync_tokens,
            input_embeddings: frame_input_embeddings,
            token_count: tokens.len(),
            token_start,
            target_row_offset,
        };
        unsafe {
            self.verify_host
                .sync_mtp_target_inputs(handles, &sync_input)
        }
        .map_err(mtp_error)?;
        let bounded_draft = max_draft_tokens.min(NativeMtpDraft::MAX_TOKENS);
        if bounded_draft == 0 {
            return Ok(None);
        }
        let Some(predicted_token) = predicted_token else {
            return Ok(None);
        };
        let session_pos = i32::try_from(new_token_count).context("MTP session_pos exceeds i32")?;
        let proposal = unsafe {
            self.verify_host.propose_mtp_next_draft(
                handles,
                skippy::MtpProposeRequest {
                    predicted_token,
                    max_draft_tokens: bounded_draft,
                    session_pos,
                },
            )
        }
        .map_err(mtp_error)?;
        Ok(NativeMtpDraft::from_proposal(&proposal))
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn sync_step_mtp_with_frame(
        &mut self,
        ctx: *mut std::ffi::c_void,
        mtp_ctx: *mut std::ffi::c_void,
        seq_id: i32,
        token_ids: &[i32],
        input_desc: Option<&skippy::ActivationFrameDescriptor>,
        input_payload: &[u8],
        prev_token_count: u64,
        new_token_count: u64,
        target_row_offset: usize,
        predicted_token: Option<skippy::Token>,
        max_draft_tokens: usize,
    ) -> Result<Option<NativeMtpDraft>> {
        if mtp_ctx.is_null() || !self.terminal_stage || token_ids.is_empty() {
            return Ok(None);
        }
        self.populate_frame_mtp_embeddings(input_desc, input_payload, token_ids.len());
        let mut embds = std::mem::take(&mut self.mtp_embd_scratch);
        let sync_res = self.sync_and_propose_mtp_after_step(
            ctx,
            mtp_ctx,
            seq_id,
            skippy::Token::from_i32_slice(token_ids),
            &embds,
            prev_token_count,
            new_token_count,
            target_row_offset,
            predicted_token,
            max_draft_tokens,
        );
        embds.clear();
        self.mtp_embd_scratch = embds;
        sync_res
    }

    pub(crate) fn sync_mtp_after_batch_frame(
        &mut self,
        tokens: &[i32],
        input: Option<&crate::ActivationFrame>,
        prev_token_count: u64,
        new_token_count: u64,
        target_row_offset: usize,
    ) -> Result<()> {
        if self.staged.is_none() || tokens.is_empty() {
            return Ok(());
        }
        let ctx = self.llama_context_ptr()?;
        let mtp_ctx = self.companion_mtp_context_for_step(ctx.cast());
        if mtp_ctx.is_null() {
            return Ok(());
        }
        let seq_id = self.native_sequence_id()?;
        let input_desc = input
            .map(|frame| {
                frame.validate_payload_len()?;
                frame.desc.to_skippy()
            })
            .transpose()?;
        let input_payload = input.map_or(&[][..], |frame| frame.payload.as_slice());
        self.sync_step_mtp_with_frame(
            ctx.cast(),
            mtp_ctx,
            seq_id,
            tokens,
            input_desc.as_ref(),
            input_payload,
            prev_token_count,
            new_token_count,
            target_row_offset,
            None,
            0,
        )?;
        Ok(())
    }

    pub(crate) fn clear_mtp_for_replaced_prefix(&mut self, token_count: u64) {
        let Ok((ctx, seq_id)) = self.borrowed_llama_context() else {
            return;
        };
        let mtp_ctx = self.companion_mtp_context_for_step(ctx.cast());
        if mtp_ctx.is_null() {
            return;
        }
        let session_pos = i32::try_from(token_count).unwrap_or(i32::MAX);
        let handles = skippy::MtpTargetHandles {
            target_ctx: ctx.cast(),
            mtp_ctx,
            sequence_id: seq_id,
            is_terminal_stage: self.terminal_stage,
        };
        let _ = unsafe { self.verify_host.clear_mtp_state(handles, session_pos) };
    }

    pub fn reset(&mut self) -> Result<()> {
        // Only a detached test session has no native state; there is nothing
        // to reset, and its owner discards the lane instead.
        if self.staged.is_none() {
            return Err(anyhow!("session has no native state to reset"));
        }
        self.retire_and_clear_sampler();
        self.staged_mut()?.reset().map_err(stage_error)?;
        self.token_count = 0;
        self.signal_history.clear();
        if let Some(prefix_tokens) = self.borrowed_prefix_tokens {
            self.token_history.truncate(prefix_tokens);
        } else {
            self.token_history.clear();
        }
        self.state.reset();
        self.verify_host.reset();
        self.dflash_after_replace();
        Ok(())
    }

    /// Prepare a fresh full-model session for a non-chat workload, detaching any
    /// retained chat sampler so multi-row pooled or encoder batches can run cleanly.
    fn prepare_non_chat_workload(
        &mut self,
    ) -> Result<(*const skippy_ffi::Opaque, *mut skippy_ffi::Opaque, i32)> {
        if self.staged.is_none() {
            return Err(anyhow!("an active session is required"));
        }
        if !self.full_model_only {
            return Err(anyhow!("non-chat workloads currently require a full model"));
        }
        self.reset()?;
        let ctx = self.llama_context_ptr()?;
        let seq_id = self.native_sequence_id()?;
        Ok((self.model_raw, ctx, seq_id))
    }

    fn set_non_chat_position(&mut self, token_count: usize) -> Result<()> {
        let n_past = i32::try_from(token_count).context("token count exceeds i32")?;
        self.staged_mut()?
            .set_position(n_past)
            .map_err(stage_error)?;
        self.token_count = u64::try_from(token_count).context("token count exceeds u64")?;
        self.clear_histories();
        self.sync_state_position(self.token_count);
        Ok(())
    }

    /// Produce one native pooled vector with a positive, caller-verified dimension.
    pub fn embed(&mut self, token_ids: &[i32], dimensions: usize) -> Result<Vec<f32>> {
        if dimensions == 0 {
            return Err(anyhow!("embedding dimensions must be greater than zero"));
        }
        let (model, ctx, seq_id) = self.prepare_non_chat_workload()?;
        let output = unsafe {
            skippy::borrowed_session_embed(model.cast(), ctx.cast(), seq_id, token_ids, dimensions)
        }
        .map_err(|error| anyhow!("{error}"))?;
        let actual_dimensions = output.len();
        if actual_dimensions != dimensions {
            return Err(anyhow!(
                "native embedding dimensions changed from {dimensions} to {actual_dimensions}"
            ));
        }
        self.set_non_chat_position(token_ids.len())?;
        Ok(output)
    }

    fn lane_count(&self) -> u32 {
        self.model
            .as_ref()
            .map_or(1, |model| model.lane_count().max(1))
    }

    /// Report how many inputs and tokens one packed embedding decode admits.
    pub fn embed_batch_limits(&self) -> Result<(usize, usize)> {
        if self.staged.is_none() {
            return Err(anyhow!("an active session is required"));
        }
        if !self.full_model_only {
            return Err(anyhow!("non-chat workloads currently require a full model"));
        }
        let ctx = self.llama_context_ptr()?;
        let (max_inputs, max_tokens) = unsafe {
            skippy::borrowed_session_embed_batch_capacity(
                self.model_raw.cast(),
                ctx.cast(),
                self.lane_count(),
            )
        }
        .map_err(|error| anyhow!("{error}"))?;
        if max_inputs == 0 || max_tokens == 0 {
            return Err(anyhow!("skippy session admits no packed embedding inputs"));
        }
        Ok((max_inputs, max_tokens))
    }

    /// Produce one native pooled vector per input in a single packed decode.
    ///
    /// The batch must satisfy [`StageSession::embed_batch_limits`]; the serving
    /// layer splits a request that does not.
    pub fn embed_batch(&mut self, inputs: &[&[i32]], dimensions: usize) -> Result<Vec<Vec<f32>>> {
        if dimensions == 0 {
            return Err(anyhow!("embedding dimensions must be greater than zero"));
        }
        if inputs.is_empty() {
            return Err(anyhow!("at least one embedding input is required"));
        }
        let mut total_tokens = 0usize;
        for (index, input) in inputs.iter().enumerate() {
            if input.is_empty() {
                return Err(anyhow!("embedding input {index} has no tokens"));
            }
            total_tokens = total_tokens
                .checked_add(input.len())
                .context("packed embedding token count overflow")?;
        }
        let (model, ctx, seq_id) = self.prepare_non_chat_workload()?;
        let lane_count = self.lane_count();
        let outputs = unsafe {
            skippy::borrowed_session_embed_batch(
                model.cast(),
                ctx.cast(),
                seq_id,
                lane_count,
                inputs,
                dimensions,
            )
        }
        .map_err(|error| anyhow!("{error}"))?;
        if outputs.len() != inputs.len() {
            return Err(anyhow!(
                "native packed decode returned {} vectors for {} inputs",
                outputs.len(),
                inputs.len()
            ));
        }
        if let Some(row) = outputs.iter().find(|row| row.len() != dimensions) {
            return Err(anyhow!(
                "native embedding dimensions changed from {dimensions} to {}",
                row.len()
            ));
        }
        self.set_non_chat_position(total_tokens)?;
        Ok(outputs)
    }

    /// Score a query/document pair and return the native template's consumed tokens.
    pub fn rerank(&mut self, query: &str, document: &str) -> Result<(f32, usize)> {
        anyhow::ensure!(
            !query.contains('\0'),
            "rerank query contains an interior NUL byte"
        );
        anyhow::ensure!(
            !document.contains('\0'),
            "rerank document contains an interior NUL byte"
        );
        let (model, ctx, seq_id) = self.prepare_non_chat_workload()?;
        let reranked = unsafe {
            skippy::borrowed_session_rerank(model.cast(), ctx.cast(), seq_id, query, document)
        }
        .map_err(|error| anyhow!("{error}"))?;
        self.set_non_chat_position(reranked.token_count)?;
        Ok((reranked.score, reranked.token_count))
    }

    /// Encode source tokens and reset decoder position, returning its first input token.
    pub fn encode_prompt(&mut self, token_ids: &[i32]) -> Result<i32> {
        let (model, ctx, _) = self.prepare_non_chat_workload()?;
        let decoder_start_token = self.with_external_decode(|_session| {
            unsafe { skippy::borrowed_session_encode_prompt(model.cast(), ctx.cast(), token_ids) }
                .map_err(|error| anyhow!("{error}"))
        })?;
        self.token_count = 0;
        self.clear_histories();
        Ok(decoder_start_token)
    }

    pub fn configure_chat_sampling(
        &mut self,
        metadata_json: &str,
        prompt_token_count: u64,
        sampling: Option<&SamplingConfig>,
    ) -> Result<()> {
        if self.staged.is_none() {
            return Err(anyhow!("an active session is required"));
        }
        let policy = match sampling {
            Some(cfg) => cfg.to_sampling_policy()?,
            None => SamplingConfig::default().to_sampling_policy()?,
        };
        let budget_tokens = sampling.map(|_| policy.reasoning_budget_tokens);
        let metadata_json = chat_sampling_metadata_for_native(metadata_json, budget_tokens);
        let chat_metadata = parse_chat_sampling_metadata(metadata_json.as_ref())?;
        if self.model_raw.is_null() {
            return Err(anyhow!("session has no native model"));
        }
        let mut reused = false;
        if chat_metadata.is_none() {
            if let Some(sampler) = self.sampler.as_mut() {
                reused = sampler
                    .try_reuse(&policy, false, prompt_token_count)
                    .map_err(chat_sampler_error)?;
            }
        }
        if !reused {
            let sampler_cfg = skippy::ChatSamplerConfig {
                policy: policy.clone(),
                chat_metadata,
                configure_reasoning: sampling.is_some(),
            };
            if self.sampler.is_some() {
                let was_verifying = self.retire_sampler_before_reconfigure();
                let sampler = self.sampler.as_mut().expect("sampler present");
                unsafe { sampler.reconfigure(self.model_raw.cast(), &sampler_cfg) }
                    .map_err(chat_sampler_error)?;
                sampler.reset(prompt_token_count);
                if was_verifying {
                    sampler.mark_verifying();
                }
            } else {
                let mut sampler =
                    unsafe { skippy::ChatSampler::create(self.model_raw.cast(), &sampler_cfg) }
                        .map_err(chat_sampler_error)?;
                sampler.reset(prompt_token_count);
                self.sampler = Some(sampler);
            }
        }
        self.sampler_metadata_json = Some(metadata_json.into_owned());
        self.sampler_policy = Some(policy);
        self.chat_sampler_configured = true;
        self.try_attach_sampler_to_context();
        Ok(())
    }

    /// Retires the exact recovery checkpoint for a fully accepted verify window.
    pub fn retire_verify_checkpoint(&mut self, token_start: u64, token_count: u64) -> Result<()> {
        let staged = self
            .staged
            .as_mut()
            .ok_or_else(|| anyhow!("an active session is required"))?;
        staged
            .retire_verify_checkpoint(&mut self.verify_host, token_start, token_count)
            .map_err(state_error)
    }

    /// How this session's verify windows were held for rollback since it was
    /// created or last reset.
    pub fn verify_rollback_counts(&self) -> Result<VerifyRollbackCounts> {
        let counts = self
            .staged()?
            .verify_rollback_counts(&self.verify_host)
            .map_err(state_error)?;
        Ok(VerifyRollbackCounts {
            in_place: counts.in_place,
            checkpointed: counts.checkpointed,
        })
    }

    pub fn trim_session(&mut self, token_count: u64) -> Result<()> {
        let target = i32::try_from(token_count).context("session token count exceeds i32")?;
        let staged = self
            .staged
            .as_mut()
            .ok_or_else(|| anyhow!("an active session is required"))?;
        staged
            .trim(
                &mut self.verify_host,
                &mut self.state,
                self.sampler.as_mut(),
                target,
            )
            .map_err(state_error)?;
        self.token_count = token_count;
        self.truncate_histories(token_count);
        self.dflash_after_rewind();
        Ok(())
    }

    pub fn set_position(&mut self, token_count: u64) -> Result<()> {
        let n_past = i32::try_from(token_count).context("session position exceeds i32")?;
        self.staged_mut()?
            .set_position(n_past)
            .map_err(stage_error)?;
        self.token_count = token_count;
        self.truncate_histories(token_count);
        self.sync_state_position(token_count);
        self.clear_mtp_for_replaced_prefix(token_count);
        self.dflash_after_rewind();
        Ok(())
    }

    pub(crate) fn resident_prefix_model(&self) -> Result<&crate::native::StageModelInner> {
        self.model
            .as_deref()
            .ok_or_else(|| anyhow!("an active staged model is required"))
    }

    /// Host bytes owned by one native prefix, excluding shared attention cells.
    pub fn resident_prefix_bytes(&mut self, cache_seq_id: i32) -> Result<u64> {
        let (ctx, _) = self.borrowed_llama_context()?;
        let model = self.resident_prefix_model()?;
        let cache = model.lock_resident_prefixes()?;
        crate::native_timing::timed("ResidentPrefixCache::resident_prefix_bytes", || unsafe {
            cache.resident_prefix_bytes(ctx.cast(), cache_seq_id)
        })
        .map_err(anyhow::Error::from)
    }

    pub fn save_prefix(
        &mut self,
        cache_seq_id: i32,
        token_count: u64,
    ) -> Result<crate::ResidentSaveOutcome> {
        let (ctx, src_seq_id) = self.borrowed_llama_context()?;
        let session_pos_u64 = self.native_position()?;
        let session_pos = i32::try_from(session_pos_u64).context("session position exceeds i32")?;
        let token_len = usize::try_from(token_count).context("prefix token count exceeds usize")?;
        let prefix_tokens = self.token_history.get(..token_len).ok_or_else(|| {
            anyhow!("resident save requires an available exact checkpoint boundary")
        })?;
        let model = self.resident_prefix_model()?;
        let mut cache = model.lock_resident_prefixes()?;
        crate::native_timing::timed("ResidentPrefixCache::save_prefix", || unsafe {
            cache.save_resident_prefix(
                ctx.cast(),
                &self.verify_host,
                src_seq_id,
                cache_seq_id,
                session_pos,
                prefix_tokens,
            )
        })
        .map_err(anyhow::Error::from)
    }

    pub fn restore_prefix(&mut self, cache_seq_id: i32, token_ids: &[i32]) -> Result<()> {
        let (ctx, dst_seq_id) = self.borrowed_llama_context()?;
        let n_past =
            i32::try_from(token_ids.len()).context("resident prefix token count exceeds i32")?;
        let restored = {
            let model = self.resident_prefix_model()?;
            let mut cache = model.lock_resident_prefixes()?;
            crate::native_timing::timed("ResidentPrefixCache::restore_prefix", || unsafe {
                cache.restore_prefix(ctx.cast(), dst_seq_id, cache_seq_id, token_ids)
            })
        };
        let reset_on_error = |session: &mut Self| {
            session.retire_and_clear_sampler();
            if let Some(staged) = session.staged.as_mut() {
                let _ = staged.reset();
            }
            session.token_count = 0;
            session.clear_histories();
            session.state.reset();
            session.verify_host.reset();
            session.dflash_after_replace();
        };
        if let Err(error) = restored {
            // Copy/clear failures after wiping the destination lane require a reset.
            if error.kind == skippy::StateErrorKind::RuntimeError && self.staged.is_some() {
                reset_on_error(self);
            }
            return Err(error.into());
        }
        if let Err(err) = self
            .staged_mut()
            .and_then(|staged| staged.set_position(n_past).map_err(stage_error))
        {
            reset_on_error(self);
            return Err(err);
        }
        if !token_ids.is_empty() {
            let skippy_tokens = skippy::Token::from_i32_slice(token_ids);
            if let Err(err) = self.staged_mut().and_then(|staged| {
                staged
                    .restore_token_history(skippy_tokens)
                    .map_err(stage_error)
            }) {
                reset_on_error(self);
                return Err(err);
            }
        }
        self.token_count = u64::try_from(token_ids.len()).context("token count exceeds u64")?;
        self.token_history.clear();
        self.token_history.extend_from_slice(token_ids);
        self.signal_history.clear();
        let _ = self.state.restore_prefix(token_ids);
        self.clear_mtp_for_replaced_prefix(self.token_count);
        self.dflash_after_replace();
        Ok(())
    }

    pub fn drop_sequence(&mut self, seq_id: i32) -> Result<crate::ResidentDropOutcome> {
        let (ctx, _) = self.borrowed_llama_context()?;
        let model = self.resident_prefix_model()?;
        let mut cache = model.lock_resident_prefixes()?;
        crate::native_timing::timed("ResidentPrefixCache::drop_sequence", || unsafe {
            cache.drop_sequence(ctx.cast(), seq_id)
        })
        .map_err(anyhow::Error::from)
    }

    pub fn drop_sequences(&mut self, seq_ids: &[i32]) -> Result<crate::ResidentDropOutcome> {
        let (ctx, _) = self.borrowed_llama_context()?;
        let model = self.resident_prefix_model()?;
        let mut cache = model.lock_resident_prefixes()?;
        crate::native_timing::timed("ResidentPrefixCache::drop_sequences", || unsafe {
            cache.drop_sequences(ctx.cast(), seq_ids)
        })
        .map_err(anyhow::Error::from)
    }

    pub(crate) fn borrowed_llama_context(&mut self) -> Result<(*mut std::ffi::c_void, i32)> {
        let staged = self.staged()?;
        let ctx = staged.llama_context();
        if ctx.is_null() {
            anyhow::bail!("skippy session has no active native llama_context");
        }
        let seq_id = validate_native_sequence_id(staged.sequence_id())?;
        Ok((ctx, seq_id))
    }

    pub fn memory_used_cells(&mut self) -> Result<u64> {
        let (ctx, _) = self.borrowed_llama_context()?;
        let used_cells =
            crate::native_timing::timed("llama_memory_used_attention_cells", || unsafe {
                skippy::borrowed_context_memory_used_attention_cells(ctx.cast())
            })?;
        Ok(used_cells)
    }

    pub fn prefill_chunk(&mut self, token_ids: &[i32]) -> Result<()> {
        if self.staged.is_none() {
            return Err(anyhow!("an active session is required"));
        }
        self.settle_verify_before_decode()?;
        let model_inner = self
            .model
            .clone()
            .ok_or_else(|| anyhow!("session has no native stage model"))?;
        let ctx = self.llama_context_ptr()?;
        let seq_id = self.native_sequence_id()?;
        let role = model_inner.stage_execution_role();
        let skippy_tokens = skippy::Token::from_i32_slice(token_ids);
        let prev_token_count = self.token_count;
        let mtp_ctx = self.companion_mtp_context_for_step(ctx.cast());
        let exec_ctx = skippy::SingleStepExecutionContext {
            model: self.model_raw.cast(),
            ctx: ctx.cast(),
            sequence_id: seq_id,
            role,
            contract: None,
            profile: skippy::ExecutionProfileSelection::default(),
            resident_tensor_names: &[],
            realized_parameters: &[],
        };
        let mut req = skippy::SingleStepExecutionRequest {
            kind: skippy::SingleStepKind::Prefill,
            tokens: skippy_tokens,
            positions: &[],
            request_logits: false,
            want_predicted_token: false,
            requested_mtp_draft_tokens: 0,
            top_logprobs: None,
            record_signal: false,
            activation_input: None,
            activation_output: None,
            sampler: None,
        };
        let result = {
            if self.scratch.is_none() {
                self.scratch = Some(skippy::NativeBatchScratch::new().map_err(execution_error)?);
            }
            let scratch = self.scratch.as_mut().expect("scratch populated above");
            unsafe { skippy::execute_single_step(&exec_ctx, &mut req, &mut self.state, scratch) }
        };
        result.map_err(execution_error)?;
        let new_token_count = prev_token_count
            .checked_add(u64::try_from(token_ids.len()).context("token count exceeds u64")?)
            .context("session token count overflow")?;
        self.token_count = new_token_count;
        self.token_history.extend_from_slice(token_ids);
        self.sync_native_session_position(new_token_count)?;
        self.sync_and_propose_mtp_after_step(
            ctx.cast(),
            mtp_ctx,
            seq_id,
            skippy_tokens,
            &[],
            prev_token_count,
            new_token_count,
            0,
            None,
            0,
        )?;
        self.dflash_after_prefill(DecodedRows::trailing(0, token_ids.len()));
        Ok(())
    }

    pub fn prefill_chunked(&mut self, token_ids: &[i32]) -> Result<()> {
        if token_ids.is_empty() {
            return Ok(());
        }
        let batch_size = self.batch_size()?.max(1);
        for chunk in token_ids.chunks(batch_size) {
            self.prefill_chunk(chunk)?;
        }
        Ok(())
    }

    pub fn decode_step(&mut self, token_id: i32) -> Result<i32> {
        self.decode_step_sampled(token_id, None)
    }

    pub fn decode_step_sampled(
        &mut self,
        token_id: i32,
        sampling: Option<&SamplingConfig>,
    ) -> Result<i32> {
        let (predicted, _) = self.decode_step_sampled_mtp(token_id, sampling, 0)?;
        Ok(predicted)
    }

    pub fn decode_step_sampled_mtp(
        &mut self,
        token_id: i32,
        sampling: Option<&SamplingConfig>,
        max_draft_tokens: usize,
    ) -> Result<(i32, Option<NativeMtpDraft>)> {
        if self.staged.is_none() {
            return Err(anyhow!("an active session is required"));
        }
        self.settle_verify_before_decode()?;
        let model_inner = self
            .model
            .clone()
            .ok_or_else(|| anyhow!("session has no native stage model"))?;
        let ctx = self.llama_context_ptr()?;
        let seq_id = self.native_sequence_id()?;
        let role = model_inner.stage_execution_role();
        if self.terminal_stage {
            self.ensure_sampler_for_step(sampling)?;
        }
        let use_sampler = self.terminal_stage;
        let skippy_tokens = [skippy::Token(token_id)];
        let prev_token_count = self.token_count;
        let bounded_draft = max_draft_tokens.min(NativeMtpDraft::MAX_TOKENS);
        let mtp_ctx = self.companion_mtp_context_for_step(ctx.cast());
        let exec_ctx = skippy::SingleStepExecutionContext {
            model: self.model_raw.cast(),
            ctx: ctx.cast(),
            sequence_id: seq_id,
            role,
            contract: None,
            profile: skippy::ExecutionProfileSelection::default(),
            resident_tensor_names: &[],
            realized_parameters: &[],
        };
        let mut req = skippy::SingleStepExecutionRequest {
            kind: skippy::SingleStepKind::Decode,
            tokens: &skippy_tokens,
            positions: &[],
            request_logits: self.terminal_stage,
            want_predicted_token: self.terminal_stage,
            requested_mtp_draft_tokens: bounded_draft,
            top_logprobs: sampling.and_then(|s| s.top_logprobs),
            record_signal: false,
            activation_input: None,
            activation_output: None,
            sampler: if use_sampler {
                self.sampler.as_mut()
            } else {
                None
            },
        };
        let result = {
            if self.scratch.is_none() {
                self.scratch = Some(skippy::NativeBatchScratch::new().map_err(execution_error)?);
            }
            let scratch = self.scratch.as_mut().expect("scratch populated above");
            unsafe { skippy::execute_single_step(&exec_ctx, &mut req, &mut self.state, scratch) }
        };
        let result = result.map_err(execution_error)?;
        let predicted_token = result.predicted_token().unwrap_or(skippy::Token(0));
        let new_token_count = prev_token_count
            .checked_add(1)
            .context("session token count overflow")?;
        self.token_count = new_token_count;
        self.token_history.push(token_id);
        self.sync_native_session_position(new_token_count)?;
        let mtp_draft = self.sync_and_propose_mtp_after_step(
            ctx.cast(),
            mtp_ctx,
            seq_id,
            &skippy_tokens,
            &[],
            prev_token_count,
            new_token_count,
            0,
            Some(predicted_token),
            bounded_draft,
        )?;
        self.dflash_after_decode(DecodedRows::trailing(0, 1));
        Ok((predicted_token.0, mtp_draft))
    }

    pub fn decode_batch_sampled(requests: &mut [DecodeBatchRequest<'_>]) -> Result<Vec<i32>> {
        if requests.is_empty() {
            return Ok(Vec::new());
        }
        for request in requests.iter_mut() {
            if !request.session.is_active() {
                return Err(anyhow!("an active session is required"));
            }
            request.session.settle_verify_before_decode()?;
            request.session.ensure_sampler_for_step(request.sampling)?;
        }
        let first_model = requests[0]
            .session
            .model
            .clone()
            .ok_or_else(|| anyhow!("session has no native stage model"))?;
        let first_ctx = requests[0].session.llama_context_ptr()?;
        let first_model_ptr = requests[0].session.model_raw;
        let expected_context_id = first_ctx as usize as u64;
        let expected_stage_model_id = first_model_ptr as usize as u64;
        let target = skippy::LegacyBatchExecutionTarget {
            model: first_model_ptr.cast(),
            ctx: first_ctx.cast(),
            role: first_model.stage_execution_role(),
            expected_context_id,
            expected_stage_model_id,
            sample_threads: first_model.sample_threads(),
        };
        let mut seq_ids = Vec::with_capacity(requests.len());
        let mut session_ids = Vec::with_capacity(requests.len());
        let mut context_ids = Vec::with_capacity(requests.len());
        let mut model_ids = Vec::with_capacity(requests.len());
        for request in requests.iter() {
            seq_ids.push(request.session.native_sequence_id()?);
            session_ids.push(request.session.session_handle_id());
            let lane_ctx = request.session.llama_context_ptr()?;
            context_ids.push(lane_ctx as usize as u64);
            model_ids.push(request.session.model_raw as usize as u64);
        }
        let mut scratch = match requests[0].session.scratch.take() {
            Some(scratch) => scratch,
            None => skippy::NativeBatchScratch::new().map_err(execution_error)?,
        };
        let mut lanes = Vec::with_capacity(requests.len());
        for (idx, request) in requests.iter_mut().enumerate() {
            let sampler = request
                .session
                .sampler
                .as_mut()
                .ok_or_else(|| anyhow!("session sampler missing for decode batch"))?;
            lanes.push(skippy::NativeBatchLane {
                session_handle_id: session_ids[idx],
                context_id: context_ids[idx],
                stage_model_id: model_ids[idx],
                sequence_id: seq_ids[idx],
                token_id: skippy::Token(request.token_id),
                top_logprobs: request.sampling.and_then(|s| s.top_logprobs),
                record_signal: false,
                session_state: &mut request.session.state,
                sampler,
            });
        }
        let exec_res =
            unsafe { skippy::execute_legacy_decode_batch(&target, &mut lanes, &mut scratch) };
        drop(lanes);
        requests[0].session.scratch = Some(scratch);
        let results = exec_res.map_err(execution_error)?;
        let mut predicted_tokens = Vec::with_capacity(results.len());
        for (row, (request, lane_res)) in requests.iter_mut().zip(results).enumerate() {
            let prev_count = request.session.token_count;
            let new_count = prev_count
                .checked_add(1)
                .context("session token count overflow")?;
            request.session.token_count = new_count;
            request.session.token_history.push(request.token_id);
            request.session.sync_native_session_position(new_count)?;
            request.session.sync_mtp_after_batch_frame(
                &[request.token_id],
                None,
                prev_count,
                new_count,
                row,
            )?;
            request
                .session
                .dflash_after_decode(DecodedRows::trailing(row, 1));
            predicted_tokens.push(lane_res.predicted_token.0);
        }
        Ok(predicted_tokens)
    }

    pub fn last_token_signal(&mut self) -> Result<TokenSignal> {
        if !self.is_active() {
            return Err(anyhow!("session and out_signal are required"));
        }
        let ctx = self.llama_context_ptr()?;
        let position =
            usize::try_from(self.native_position()?).context("session position exceeds usize")?;
        if self.signal_history.len() < position
            && !self.model_raw.is_null()
            && !ctx.is_null()
            && let Ok(signal) = unsafe {
                skippy::compute_context_token_signal(self.model_raw.cast(), ctx.cast(), -1)
            }
        {
            self.signal_history.push(signal);
        }
        self.signal_history
            .last()
            .copied()
            .map(TokenSignal::from)
            .ok_or_else(|| anyhow!("no token signal is available"))
    }

    /// Moves out the log-probabilities recorded for every token sampled with a
    /// config that set `top_logprobs`, oldest first.
    pub fn take_token_logprobs(&mut self) -> Result<Vec<TokenLogprobs>> {
        let raw = self
            .state
            .take_token_logprobs(usize::MAX)
            .map_err(|error| anyhow!("{error}"))?;
        Ok(raw.into_iter().map(TokenLogprobs::from).collect())
    }

    pub fn signal_window(&mut self, window_tokens: u32) -> Result<GenerationSignalWindow> {
        if !self.is_active() {
            return Err(anyhow!("session and out_window are required"));
        }
        skippy::summarize_signal_window(&self.signal_history, &self.token_history, window_tokens)
            .map(GenerationSignalWindow::from)
            .map_err(|err| anyhow!("{err}"))
    }

    /// Verifies a speculative window and advances the session.
    ///
    /// Call [`Self::retire_verify_checkpoint`] when the complete window is accepted,
    /// or [`Self::trim_session`] when any suffix is rejected.
    pub fn verify_tokens(&mut self, token_ids: &[i32]) -> Result<Vec<i32>> {
        if token_ids.is_empty() {
            return Ok(Vec::new());
        }
        let skippy_tokens = skippy::Token::from_i32_slice(token_ids);
        let staged = self
            .staged
            .as_mut()
            .ok_or_else(|| anyhow!("an active session is required"))?;
        let predicted = staged
            .verify_tokens(&mut self.verify_host, &mut self.state, skippy_tokens)
            .map_err(state_error)?;
        self.token_count = self
            .token_count
            .checked_add(u64::try_from(token_ids.len()).context("token count exceeds u64")?)
            .context("session token count overflow")?;
        self.token_history.extend_from_slice(token_ids);
        self.dflash_after_decode(DecodedRows::trailing(0, token_ids.len()));
        Ok(predicted.into_iter().map(|token| token.0).collect())
    }

    pub fn verify_tokens_sampled(
        &mut self,
        token_ids: &[i32],
        sampling: Option<&SamplingConfig>,
    ) -> Result<Vec<i32>> {
        self.verify_tokens_sampled_without_mtp(token_ids, sampling)
    }

    /// Runs batched verification and trims the speculative suffix.
    pub fn verify_tokens_rewound(&mut self, token_ids: &[i32]) -> Result<Vec<i32>> {
        if token_ids.is_empty() {
            return Ok(Vec::new());
        }
        let token_count = self.token_count;
        match self.verify_tokens(token_ids) {
            Ok(predicted) => {
                self.trim_session(token_count)?;
                Ok(predicted)
            }
            Err(error) => {
                let _ = self.trim_session(token_count);
                Err(error)
            }
        }
    }
}

impl Drop for StageSession {
    fn drop(&mut self) {
        self.retire_and_clear_sampler();
        self.staged.take();
    }
}

#[cfg(test)]
mod tests {
    use super::{native_position_to_u64, validate_native_sequence_id};

    #[test]
    fn native_position_conversion_accepts_non_negative_positions() {
        assert_eq!(native_position_to_u64(0).unwrap(), 0);
        assert_eq!(native_position_to_u64(i32::MAX).unwrap(), i32::MAX as u64);
    }

    #[test]
    fn native_position_conversion_rejects_negative_positions() {
        assert!(native_position_to_u64(-1).is_err());
        assert!(native_position_to_u64(i32::MIN).is_err());
    }

    #[test]
    fn native_sequence_id_validation_rejects_negative_sentinels() {
        assert_eq!(validate_native_sequence_id(0).unwrap(), 0);
        assert_eq!(validate_native_sequence_id(i32::MAX).unwrap(), i32::MAX);
        assert!(validate_native_sequence_id(-1).is_err());
        assert!(validate_native_sequence_id(i32::MIN).is_err());
    }
}

/// Verify windows a session held for rollback, by how they were held. A
/// window counts once its storage is final, so both counts only grow.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct VerifyRollbackCounts {
    /// Rolled back in place through the recurrent rollback snapshots,
    /// counted when the window is retired or trimmed.
    pub in_place: u64,
    /// Held in a host checkpoint, including windows first held in place that
    /// another decode then landed on.
    pub checkpointed: u64,
}

#[cfg(test)]
mod graph_reuse_stats_tests {
    use super::GraphReuseStats;

    #[test]
    fn reuse_rate_is_none_without_evaluations() {
        assert_eq!(GraphReuseStats::default().reuse_rate(), None);
        assert_eq!(
            GraphReuseStats {
                graphs_reused: 5,
                tokens_evaluated: 0
            }
            .reuse_rate(),
            None
        );
    }

    #[test]
    fn reuse_rate_is_reused_over_evaluated() {
        let stats = GraphReuseStats {
            graphs_reused: 37,
            tokens_evaluated: 100,
        };
        assert_eq!(stats.reuse_rate(), Some(0.37));
    }

    #[test]
    fn full_reuse_reports_one() {
        let stats = GraphReuseStats {
            graphs_reused: 64,
            tokens_evaluated: 64,
        };
        assert_eq!(stats.reuse_rate(), Some(1.0));
    }
}
