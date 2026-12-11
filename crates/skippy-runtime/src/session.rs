use crate::native_timing::native_call;
use std::ffi::CString;
use std::ptr;
use std::sync::Arc;

use anyhow::{Context, Result, anyhow};
use skippy_ffi::{
    NativeMtpDraft as RawNativeMtpDraft, SamplingConfig as RawSamplingConfig, Session as RawSession,
};

use crate::chat_sampling_metadata::chat_sampling_metadata_for_native;
use crate::dflash::DecodedRows;
use crate::error::ensure_ok;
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
    pub(crate) raw: *mut RawSession,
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

// The experimental C ABI owns synchronization internally for model/session use.
// Rust stage-server access is additionally serialized behind a Mutex.
unsafe impl Send for StageSession {}

impl StageSession {
    pub(crate) fn record_decoded_tokens(&mut self, token_ids: &[i32]) {
        self.token_history.extend_from_slice(token_ids);
        let _ = self.state.record_decoded_tokens(token_ids);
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
        let ctx: *mut skippy_ffi::Opaque =
            unsafe { skippy_ffi::skippy_session_llama_context(self.raw) }.cast();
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
        let mut error = ptr::null_mut();
        // SAFETY: the session is owned by self and the token slice remains valid
        // for the call; native code copies the tokens and checks its position.
        let status = unsafe {
            native_call!(skippy_session_restore_token_history(
                self.raw,
                token_ids.as_ptr(),
                token_ids.len(),
                &mut error,
            ))
        };
        ensure_ok(status, error)?;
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
        if self.raw.is_null() {
            return None;
        }
        let ctx: *mut skippy_ffi::Opaque =
            unsafe { skippy_ffi::skippy_session_llama_context(self.raw) }.cast();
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
        let native_position = unsafe { skippy_ffi::skippy_session_position(self.raw) };
        native_position_to_u64(native_position)
    }

    /// Returns the native llama.cpp sequence used by this session.
    pub fn native_sequence_id(&self) -> Result<i32> {
        let sequence_id = unsafe { skippy_ffi::skippy_session_sequence_id(self.raw) };
        validate_native_sequence_id(sequence_id)
    }

    pub fn batch_size(&self) -> Result<usize> {
        if self.raw.is_null() {
            return Err(anyhow!("skippy session has no valid batch size"));
        }
        let ctx: *const skippy_ffi::Opaque =
            unsafe { skippy_ffi::skippy_session_llama_context(self.raw) }.cast();
        if ctx.is_null() {
            return Err(anyhow!("skippy session has no valid batch size"));
        }
        let n_batch = unsafe { skippy_ffi::llama_n_batch(ctx) };
        if n_batch == 0 {
            return Err(anyhow!("skippy session has no valid batch size"));
        }
        usize::try_from(n_batch).context("session batch size exceeds usize")
    }

    pub fn reset(&mut self) -> Result<()> {
        // Only a detached test session has no native state; there is nothing
        // to reset, and its owner discards the lane instead.
        if self.raw.is_null() {
            return Err(anyhow!("session has no native state to reset"));
        }
        let mut error = ptr::null_mut();
        let status = unsafe { native_call!(skippy_session_reset(self.raw, &mut error)) };
        ensure_ok(status, error)?;
        self.token_count = 0;
        self.signal_history.clear();
        if let Some(prefix_tokens) = self.borrowed_prefix_tokens {
            self.token_history.truncate(prefix_tokens);
        } else {
            self.token_history.clear();
        }
        self.state.reset();
        self.dflash_after_replace();
        Ok(())
    }

    /// Prepare a fresh full-model session for a non-chat workload, detaching any
    /// retained chat sampler so multi-row pooled or encoder batches can run cleanly.
    fn prepare_non_chat_workload(
        &mut self,
    ) -> Result<(*const skippy_ffi::Opaque, *mut skippy_ffi::Opaque, i32)> {
        if self.raw.is_null() {
            return Err(anyhow!("an active session is required"));
        }
        if !self.full_model_only {
            return Err(anyhow!("non-chat workloads currently require a full model"));
        }
        self.reset()?;
        let mut error = ptr::null_mut();
        let status = unsafe {
            native_call!(skippy_session_configure_chat_sampling(
                self.raw,
                ptr::null(),
                c"".as_ptr(),
                0,
                &mut error,
            ))
        };
        ensure_ok(status, error)?;
        let ctx: *mut skippy_ffi::Opaque =
            unsafe { skippy_ffi::skippy_session_llama_context(self.raw) }.cast();
        let seq_id = self.native_sequence_id()?;
        Ok((self.model_raw, ctx, seq_id))
    }

    fn set_non_chat_position(&mut self, token_count: usize) -> Result<()> {
        let n_past = i32::try_from(token_count).context("token count exceeds i32")?;
        let mut error = ptr::null_mut();
        let status =
            unsafe { native_call!(skippy_session_set_position(self.raw, n_past, &mut error)) };
        ensure_ok(status, error)?;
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
        struct ExternalDecodeGuard(*mut RawSession);
        impl Drop for ExternalDecodeGuard {
            fn drop(&mut self) {
                let mut error = ptr::null_mut();
                unsafe {
                    let _ = native_call!(skippy_session_end_external_decode(self.0, &mut error));
                }
                if !error.is_null() {
                    unsafe { skippy_ffi::skippy_error_free(error) };
                }
            }
        }
        let mut error = ptr::null_mut();
        let status =
            unsafe { native_call!(skippy_session_begin_external_decode(self.raw, &mut error)) };
        ensure_ok(status, error)?;
        let guard = ExternalDecodeGuard(self.raw);
        let decoder_start_token =
            unsafe { skippy::borrowed_session_encode_prompt(model.cast(), ctx.cast(), token_ids) }
                .map_err(|error| anyhow!("{error}"))?;
        drop(guard);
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
        let raw_sampling = sampling.map(SamplingConfig::as_raw).transpose()?;
        let budget_tokens = raw_sampling
            .as_ref()
            .map(|sampling| sampling.reasoning_budget_tokens);
        let metadata_json = chat_sampling_metadata_for_native(metadata_json, budget_tokens);
        let metadata_json = CString::new(metadata_json.as_ref())
            .context("chat sampling metadata contains an interior NUL byte")?;
        let sampling_ptr = raw_sampling
            .as_ref()
            .map_or(ptr::null(), |sampling| sampling as *const RawSamplingConfig);
        let mut error = ptr::null_mut();
        let status = unsafe {
            native_call!(skippy_session_configure_chat_sampling(
                self.raw,
                sampling_ptr,
                metadata_json.as_ptr(),
                prompt_token_count,
                &mut error,
            ))
        };
        ensure_ok(status, error)
    }

    /// Retires the exact recovery checkpoint for a fully accepted verify window.
    pub fn retire_verify_checkpoint(&mut self, token_start: u64, token_count: u64) -> Result<()> {
        let mut error = ptr::null_mut();
        let status = unsafe {
            native_call!(skippy_retire_verify_checkpoint(
                self.raw,
                token_start,
                token_count,
                &mut error,
            ))
        };
        ensure_ok(status, error)
    }

    /// How this session's verify windows were held for rollback since it was
    /// created or last reset.
    pub fn verify_rollback_counts(&self) -> Result<VerifyRollbackCounts> {
        let mut counts = VerifyRollbackCounts::default();
        let mut error = ptr::null_mut();
        let status = unsafe {
            skippy_ffi::skippy_session_verify_rollback_counts(
                self.raw,
                &mut counts.in_place,
                &mut counts.checkpointed,
                &mut error,
            )
        };
        ensure_ok(status, error)?;
        Ok(counts)
    }

    pub fn trim_session(&mut self, token_count: u64) -> Result<()> {
        let previous_token_count = self.token_count;
        let mut error = ptr::null_mut();
        let status =
            unsafe { native_call!(skippy_trim_session(self.raw, token_count, &mut error)) };
        ensure_ok(status, error)?;
        self.token_count = token_count;
        self.truncate_histories(token_count);
        if let Ok(target) = i32::try_from(token_count) {
            if let Ok(previous) = i32::try_from(previous_token_count)
                && self.state.position() < previous
            {
                let _ = self.state.set_position(previous);
            }
            if self.state.trim(target).is_err() {
                let _ = self.state.set_position(target);
                if token_count < previous_token_count {
                    let _ = self.state.take_token_logprobs(usize::MAX);
                }
            }
        }
        self.dflash_after_rewind();
        Ok(())
    }

    pub fn set_position(&mut self, token_count: u64) -> Result<()> {
        let n_past = i32::try_from(token_count).context("session position exceeds i32")?;
        let mut error = ptr::null_mut();
        let status =
            unsafe { native_call!(skippy_session_set_position(self.raw, n_past, &mut error)) };
        ensure_ok(status, error)?;
        self.token_count = token_count;
        self.truncate_histories(token_count);
        self.sync_state_position(token_count);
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

    pub fn save_prefix(&mut self, cache_seq_id: i32, token_count: u64) -> Result<()> {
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
            cache.save_prefix(
                ctx.cast(),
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
            let _ = unsafe { skippy_ffi::skippy_session_reset(session.raw, ptr::null_mut()) };
            session.token_count = 0;
            session.clear_histories();
            session.state.reset();
            session.dflash_after_replace();
        };
        if let Err(error) = restored {
            // Copy/clear failures after wiping the destination lane require a reset.
            if error.kind == skippy::StateErrorKind::RuntimeError && !self.raw.is_null() {
                reset_on_error(self);
            }
            return Err(error.into());
        }
        let mut error = ptr::null_mut();
        let pos_status =
            unsafe { skippy_ffi::skippy_session_set_position(self.raw, n_past, &mut error) };
        if let Err(err) = ensure_ok(pos_status, error) {
            reset_on_error(self);
            return Err(err);
        }
        if !token_ids.is_empty() {
            let mut hist_error = ptr::null_mut();
            let hist_status = unsafe {
                skippy_ffi::skippy_session_restore_token_history(
                    self.raw,
                    token_ids.as_ptr(),
                    token_ids.len(),
                    &mut hist_error,
                )
            };
            if let Err(err) = ensure_ok(hist_status, hist_error) {
                reset_on_error(self);
                return Err(err);
            }
        }
        self.token_count = u64::try_from(token_ids.len()).context("token count exceeds u64")?;
        self.token_history.clear();
        self.token_history.extend_from_slice(token_ids);
        self.signal_history.clear();
        let _ = self.state.restore_prefix(token_ids);
        self.dflash_after_replace();
        Ok(())
    }

    pub fn drop_sequence(&mut self, seq_id: i32) -> Result<()> {
        let (ctx, _) = self.borrowed_llama_context()?;
        let model = self.resident_prefix_model()?;
        let mut cache = model.lock_resident_prefixes()?;
        crate::native_timing::timed("ResidentPrefixCache::drop_sequence", || unsafe {
            cache.drop_sequence(ctx.cast(), seq_id)
        })
        .map_err(anyhow::Error::from)
    }

    pub(crate) fn borrowed_llama_context(&mut self) -> Result<(*mut std::ffi::c_void, i32)> {
        if self.raw.is_null() {
            anyhow::bail!("an active session is required");
        }
        let ctx = unsafe { skippy_ffi::skippy_session_llama_context(self.raw) };
        if ctx.is_null() {
            anyhow::bail!("skippy session has no active native llama_context");
        }
        let seq_id = validate_native_sequence_id(unsafe {
            skippy_ffi::skippy_session_sequence_id(self.raw)
        })?;
        Ok((ctx.cast(), seq_id))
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
        let mut output_bytes = 0usize;
        let mut error = ptr::null_mut();
        let status = unsafe {
            native_call!(skippy_prefill_chunk(
                self.raw,
                token_ids.as_ptr(),
                token_ids.len(),
                ptr::null(),
                0,
                ptr::null_mut(),
                0,
                &mut output_bytes,
                &mut error,
            ))
        };
        ensure_ok(status, error)?;
        self.token_count = self
            .token_count
            .checked_add(u64::try_from(token_ids.len()).context("token count exceeds u64")?)
            .context("session token count overflow")?;
        self.record_decoded_tokens(token_ids);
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
        let mut output_bytes = 0usize;
        let mut predicted_token = 0_i32;
        let mut error = ptr::null_mut();
        let raw_sampling = sampling.map(SamplingConfig::as_raw).transpose()?;
        let sampling_ptr = raw_sampling
            .as_ref()
            .map_or(ptr::null(), |sampling| sampling as *const RawSamplingConfig);
        let status = unsafe {
            native_call!(skippy_decode_step_sampled(
                self.raw,
                token_id,
                sampling_ptr,
                ptr::null(),
                0,
                ptr::null_mut(),
                0,
                &mut output_bytes,
                &mut predicted_token,
                &mut error,
            ))
        };
        ensure_ok(status, error)?;
        self.token_count = self
            .token_count
            .checked_add(1)
            .context("session token count overflow")?;
        self.record_decoded_tokens(&[token_id]);
        self.record_sampled_logprobs(predicted_token, -1, sampling);
        self.dflash_after_decode(DecodedRows::trailing(0, 1));
        Ok(predicted_token)
    }

    pub fn decode_step_sampled_mtp(
        &mut self,
        token_id: i32,
        sampling: Option<&SamplingConfig>,
        max_draft_tokens: usize,
    ) -> Result<(i32, Option<NativeMtpDraft>)> {
        if skippy_ffi::skippy_decode_step_sampled_mtp_fn().is_none() {
            let (predicted, draft, _) =
                self.decode_step_frame_sampled_mtp(token_id, sampling, None, 0, max_draft_tokens)?;
            return Ok((predicted, draft));
        }

        let mut predicted_token = 0_i32;
        let mut mtp_draft = RawNativeMtpDraft::default();
        let mut error = ptr::null_mut();
        let raw_sampling = sampling.map(SamplingConfig::as_raw).transpose()?;
        let sampling_ptr = raw_sampling
            .as_ref()
            .map_or(ptr::null(), |sampling| sampling as *const RawSamplingConfig);
        let status = unsafe {
            native_call!(skippy_decode_step_sampled_mtp(
                self.raw,
                token_id,
                sampling_ptr,
                &mut predicted_token,
                max_draft_tokens.min(skippy_ffi::NATIVE_MTP_MAX_DRAFT_TOKENS),
                &mut mtp_draft,
                &mut error,
            ))
        };
        ensure_ok(status, error)?;
        self.token_count = self
            .token_count
            .checked_add(1)
            .context("session token count overflow")?;
        self.record_decoded_tokens(&[token_id]);
        self.record_sampled_logprobs(predicted_token, -1, sampling);
        self.dflash_after_decode(DecodedRows::trailing(0, 1));
        Ok((predicted_token, NativeMtpDraft::from_raw(mtp_draft)))
    }

    pub fn decode_batch_sampled(requests: &mut [DecodeBatchRequest<'_>]) -> Result<Vec<i32>> {
        if requests.is_empty() {
            return Ok(Vec::new());
        }

        let sessions = requests
            .iter_mut()
            .map(|request| request.session.raw)
            .collect::<Vec<_>>();
        let token_ids = requests
            .iter()
            .map(|request| request.token_id)
            .collect::<Vec<_>>();
        let raw_sampling = requests
            .iter()
            .map(|request| request.sampling.map(SamplingConfig::as_raw).transpose())
            .collect::<Result<Vec<_>>>()?;
        let sampling = raw_sampling
            .iter()
            .map(|sampling| {
                sampling
                    .as_ref()
                    .map_or(ptr::null(), |sampling| sampling as *const RawSamplingConfig)
            })
            .collect::<Vec<_>>();
        let mut predicted_tokens = vec![0_i32; requests.len()];
        let mut error = ptr::null_mut();
        let status = unsafe {
            native_call!(skippy_decode_batch_sampled(
                sessions.as_ptr(),
                token_ids.as_ptr(),
                sampling.as_ptr(),
                requests.len(),
                predicted_tokens.as_mut_ptr(),
                predicted_tokens.len(),
                &mut error,
            ))
        };
        ensure_ok(status, error)?;
        for (row, request) in requests.iter_mut().enumerate() {
            request.session.token_count = request
                .session
                .token_count
                .checked_add(1)
                .context("session token count overflow")?;
            request.session.record_decoded_tokens(&[request.token_id]);
            let logits_index = i32::try_from(row).context("decode batch row exceeds i32")?;
            request.session.record_sampled_logprobs(
                predicted_tokens[row],
                logits_index,
                request.sampling,
            );
            request
                .session
                .dflash_after_decode(DecodedRows::trailing(row, 1));
        }
        Ok(predicted_tokens)
    }

    pub fn last_token_signal(&mut self) -> Result<TokenSignal> {
        if self.raw.is_null() {
            return Err(anyhow!("session and out_signal are required"));
        }
        let ctx: *mut skippy_ffi::Opaque =
            unsafe { skippy_ffi::skippy_session_llama_context(self.raw) }.cast();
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
        if self.raw.is_null() {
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
        let mut predicted = vec![0_i32; token_ids.len()];
        let mut output_count = 0usize;
        let mut error = ptr::null_mut();
        let status = unsafe {
            native_call!(skippy_verify_tokens(
                self.raw,
                token_ids.as_ptr(),
                token_ids.len(),
                predicted.as_mut_ptr(),
                predicted.len(),
                &mut output_count,
                &mut error,
            ))
        };
        ensure_ok(status, error)?;
        self.token_count = self
            .token_count
            .checked_add(u64::try_from(token_ids.len()).context("token count exceeds u64")?)
            .context("session token count overflow")?;
        self.record_decoded_tokens(token_ids);
        self.dflash_after_decode(DecodedRows::trailing(0, token_ids.len()));
        predicted.truncate(output_count);
        Ok(predicted)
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
        if !self.raw.is_null() {
            unsafe {
                let _ = native_call!(skippy_session_free(self.raw, ptr::null_mut()));
            }
        }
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
