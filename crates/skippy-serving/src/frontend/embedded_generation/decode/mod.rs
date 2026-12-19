//! Drive stage-zero decode after the prefill boundary.

use std::{borrow::Cow, net::TcpStream, sync::MutexGuard};

use super::*;
use crate::frontend::local_generation::AdaptiveBlocks;

mod native;
mod pipeline;
mod serial;

pub(super) struct EmbeddedDecodeInput<'a, 'request> {
    pub(super) request: &'a EmbeddedStageZeroGeneration<'request>,
    pub(super) downstream: &'a mut TcpStream,
    pub(super) session_key: &'a str,
    pub(super) wire_sampling: &'a Option<WireSamplingConfig>,
    pub(super) prefill_token_count: usize,
    pub(super) prefill_chain_cache_restored: bool,
    pub(super) fused_first_decode: &'a mut Option<EmbeddedFusedFirstDecode>,
    pub(super) direct_prediction_return_opened: bool,
    pub(super) lifecycle_cancelled: &'a mut bool,
    pub(super) cache_stats: &'a mut GenerationCacheStats,
}

pub(super) fn run_embedded_decode(
    backend: &StageOpenAiBackend,
    input: EmbeddedDecodeInput<'_, '_>,
    on_token: &mut impl FnMut(i32) -> InferenceResult<TokenControl>,
) -> InferenceResult<()> {
    let EmbeddedDecodeInput {
        request,
        downstream,
        session_key,
        wire_sampling,
        prefill_token_count,
        prefill_chain_cache_restored,
        fused_first_decode,
        direct_prediction_return_opened,
        lifecycle_cancelled,
        cache_stats,
    } = input;
    let decode_timer = PhaseTimer::start();
    let mut metrics = DecodeMetrics {
        batch_size_max: 1,
        ..DecodeMetrics::default()
    };
    let mut tokens = DecodeTokens {
        current: *request
            .prompt_token_ids
            .last()
            .expect("checked non-empty prompt"),
        context: request.prompt_token_ids.to_vec(),
        decoded: 0,
        exact_replay: Vec::new(),
    };
    let mut message = ReusableDecodeMessage::new(ReusableDecodeMessageArgs {
        request_id: request.ids.request_id,
        session_id: request.ids.session_id,
        prompt_token_count: request.prompt_token_ids.len(),
        base_pos_start: prefill_token_count,
        sampling: wire_sampling.clone(),
        sideband_capacity: skippy_protocol::binary::MAX_STAGE_SIDEBAND_VALUES,
        native_mtp_draft_tokens: request.native_mtp_draft_tokens(),
        request_class: request.ids.request_class(),
    })?;
    message.set_split_dflash(request.split_dflash());
    let mut native_mtp = NativeMtpVerifier::default();
    let effective_speculative =
        speculation_after_prefix_restore(request.speculative, prefill_chain_cache_restored);
    if request.speculative.ngram.is_some() && effective_speculative.ngram.is_none() {
        let mut attrs = backend.openai_attrs(request.ids);
        attrs.insert(
            "llama_stage.spec.bypass_reason".to_string(),
            json!("distributed_prefix_restored"),
        );
        backend
            .telemetry
            .emit("stage.openai_speculation_bypass", attrs);
    }
    let native_mtp_options = NativeMtpDecodeOptions::from_config(effective_speculative.as_ref());

    let ngram_sidecar = NgramSidecarController::new(native_mtp_options.ngram_max_proposal_tokens);
    let fused_reached_stop =
        fused_decode::apply_fused_first_decode(fused_decode::FusedFirstDecodeContext {
            backend,
            request,
            fused_first_decode,
            native_mtp: &mut native_mtp,
            current: &mut tokens.current,
            decoded_tokens: &mut tokens.decoded,
            exact_replay_tokens: &mut tokens.exact_replay,
            context_tokens: &mut tokens.context,
            decode_stage0_compute_ms: &mut metrics.stage0_compute_ms,
            decode_runtime_lock_wait_ms: &mut metrics.runtime_lock_wait_ms,
            decode_runtime_lock_wait_max_ms: &mut metrics.runtime_lock_wait_max_ms,
            decode_runtime_lock_hold_ms: &mut metrics.runtime_lock_hold_ms,
            decode_runtime_lock_hold_max_ms: &mut metrics.runtime_lock_hold_max_ms,
            decode_runtime_lock_acquires: &mut metrics.runtime_lock_acquires,
            decode_forward_activation_encode_ms: &mut metrics.forward_activation_encode_ms,
            decode_output_activation_bytes: &mut metrics.output_activation_bytes,
            decode_forward_activation_bytes: &mut metrics.forward_activation_bytes,
            decode_forward_write_ms: &mut metrics.forward_write_ms,
            decode_downstream_wait_ms: &mut metrics.downstream_wait_ms,
            on_token,
        })?;

    let draft = DraftDecode::new(backend, request, effective_speculative, &tokens.context)?;
    let pipeline = VerifyPipeline::new(
        request,
        draft.speculative.as_ref(),
        native_mtp_options,
        draft.runner.is_some(),
        direct_prediction_return_opened,
    )?;
    // A split DFlash target sizes each block from the measured window and
    // serial-step costs. A chosen length can wait for the reply's next draft.
    let split_dflash_blocks = request.split_dflash_draft.and_then(|path| {
        AdaptiveBlocks::for_split(
            path,
            std::sync::Arc::clone(&backend.speculative_block_policy),
            backend.iteration_scheduler.adaptive_block_mode(),
        )
    });
    let native = NativeDecode {
        verifier: native_mtp,
        options: native_mtp_options,
        counters: NativeMtpDecodeCounters::default(),
        reject_cooldown_remaining: 0,
        suppress_cooldown_drafts_remaining: 0,
        ngram_sidecar,
        adaptive_window: AdaptiveVerifyWindow::new(native_mtp_options),
        proposal_buffer: None,
        split_dflash_blocks,
        split_dflash_owed_drafts: None,
    };
    let mut decode = DecodeLoop {
        backend,
        request,
        downstream,
        session_key,
        wire_sampling,
        prefill_token_count,
        message,
        tokens,
        metrics,
        native,
        draft,
        pipeline,
    };
    decode.run(fused_reached_stop, lifecycle_cancelled, on_token)?;
    decode.finish(cache_stats, decode_timer)
}

struct DecodeLoop<'a, 'request> {
    backend: &'a StageOpenAiBackend,
    request: &'a EmbeddedStageZeroGeneration<'request>,
    downstream: &'a mut TcpStream,
    session_key: &'a str,
    wire_sampling: &'a Option<WireSamplingConfig>,
    prefill_token_count: usize,
    message: ReusableDecodeMessage,
    tokens: DecodeTokens,
    metrics: DecodeMetrics,
    native: NativeDecode,
    // Drop outstanding verification and its writer before releasing the draft lock.
    pipeline: VerifyPipeline,
    draft: DraftDecode<'a>,
}

struct DecodeTokens {
    current: i32,
    decoded: usize,
    context: Vec<i32>,
    exact_replay: Vec<i32>,
}

#[derive(Default)]
struct DecodeMetrics {
    stage0_compute_ms: f64,
    runtime_lock_wait_ms: f64,
    runtime_lock_wait_max_ms: f64,
    runtime_lock_hold_ms: f64,
    runtime_lock_hold_max_ms: f64,
    runtime_lock_acquires: usize,
    batch_size_max: usize,
    batch_wait_ms: f64,
    forward_write_ms: f64,
    forward_activation_encode_ms: f64,
    output_activation_bytes: usize,
    forward_activation_bytes: usize,
    downstream_wait_ms: f64,
}

impl DecodeMetrics {
    fn observe_verify(&mut self, stats: &EmbeddedExecutionStats) {
        self.stage0_compute_ms += stats.stage0_compute_ms;
        self.runtime_lock_wait_ms += stats.runtime_lock_wait_ms;
        self.runtime_lock_wait_max_ms = self
            .runtime_lock_wait_max_ms
            .max(stats.runtime_lock_wait_ms);
        self.runtime_lock_hold_ms += stats.runtime_lock_hold_ms;
        self.runtime_lock_hold_max_ms = self
            .runtime_lock_hold_max_ms
            .max(stats.runtime_lock_hold_ms);
        self.runtime_lock_acquires += 1;
        self.forward_activation_encode_ms += stats.activation_encode_ms;
        self.output_activation_bytes = self
            .output_activation_bytes
            .saturating_add(stats.output_activation_bytes);
        self.forward_activation_bytes = self
            .forward_activation_bytes
            .saturating_add(stats.forward_activation_bytes);
        self.forward_write_ms += stats.forward_write_ms;
        self.downstream_wait_ms += stats.downstream_wait_ms;
    }
}

fn observe_primary_verify(
    speculative_stats: &mut InferenceSpeculativeStats,
    verify: &EmbeddedStageExecution,
    proposal_count: usize,
    verified_tokens: usize,
) {
    speculative_stats.windows += 1;
    speculative_stats.draft_tokens += proposal_count;
    speculative_stats.primary_verify_requests += 1;
    speculative_stats.primary_verify_tokens += verified_tokens;
    speculative_stats.primary_verify_elapsed_ms += verify.elapsed_ms;
    speculative_stats.primary_verify_stage0_compute_ms += verify.stats.stage0_compute_ms;
    speculative_stats.primary_verify_runtime_lock_wait_ms += verify.stats.runtime_lock_wait_ms;
    speculative_stats.primary_verify_runtime_lock_hold_ms += verify.stats.runtime_lock_hold_ms;
    speculative_stats.primary_verify_activation_encode_ms += verify.stats.activation_encode_ms;
    speculative_stats.primary_verify_forward_write_ms += verify.stats.forward_write_ms;
    speculative_stats.primary_verify_downstream_wait_ms += verify.stats.downstream_wait_ms;
    speculative_stats.primary_verify_output_activation_bytes = speculative_stats
        .primary_verify_output_activation_bytes
        .saturating_add(verify.stats.output_activation_bytes);
    speculative_stats.primary_verify_forward_activation_bytes = speculative_stats
        .primary_verify_forward_activation_bytes
        .saturating_add(verify.stats.forward_activation_bytes);
}

struct NativeDecode {
    verifier: NativeMtpVerifier,
    options: NativeMtpDecodeOptions,
    counters: NativeMtpDecodeCounters,
    reject_cooldown_remaining: usize,
    suppress_cooldown_drafts_remaining: usize,
    ngram_sidecar: NgramSidecarController,
    adaptive_window: AdaptiveVerifyWindow,
    proposal_buffer: Option<BufferedCompositeProposal>,
    split_dflash_blocks: Option<AdaptiveBlocks>,
    split_dflash_owed_drafts: Option<std::num::NonZeroUsize>,
}

struct DraftDecode<'a> {
    runner: Option<MutexGuard<'a, DraftRunner>>,
    ngram_proposer: Option<HistoryNgramProposer>,
    adaptive_window: usize,
    max_window: usize,
    stats: InferenceSpeculativeStats,
    speculative: Cow<'a, SpeculativeDecodeConfig>,
}

impl<'a> DraftDecode<'a> {
    fn new(
        backend: &StageOpenAiBackend,
        request: &'a EmbeddedStageZeroGeneration<'_>,
        effective_speculative: Cow<'a, SpeculativeDecodeConfig>,
        context_tokens: &[i32],
    ) -> InferenceResult<Self> {
        let cached_ngram_proposer =
            HistoryNgramProposer::from_config(effective_speculative.as_ref())?;
        let max_speculative_window = request.speculative_window.max(1);
        let adaptive_window = if request.adaptive_speculative_window {
            max_speculative_window.min(4)
        } else {
            max_speculative_window
        };
        let mut speculative_stats = InferenceSpeculativeStats {
            adaptive_window_start: adaptive_window,
            adaptive_window_final: adaptive_window,
            adaptive_window_max: max_speculative_window,
            adaptive_window_min: if request.draft.is_some() || effective_speculative.ngram.is_some()
            {
                adaptive_window
            } else {
                0
            },
            adaptive_window_max_seen: adaptive_window,
            adaptive_window_enabled: request.adaptive_speculative_window,
            ..InferenceSpeculativeStats::default()
        };
        let draft_guard = match request.draft.as_ref() {
            Some(draft) if request.speculative_window > 0 => {
                let draft_reset_timer = PhaseTimer::start();
                let mut draft = draft
                    .lock()
                    .map_err(|_| InferenceError::backend("draft model lock poisoned"))?;
                draft
                    .reset_to_context(context_tokens)
                    .map_err(openai_backend_error)?;
                speculative_stats.draft_reset_ms += draft_reset_timer.elapsed_ms();
                let mut attrs = backend.openai_attrs(request.ids);
                attrs.insert(
                    "llama_stage.draft_model_path".to_string(),
                    json!(draft.path.display().to_string()),
                );
                attrs.insert(
                    "llama_stage.speculative_window".to_string(),
                    json!(draft.window),
                );
                attrs.insert(
                    "llama_stage.adaptive_speculative_window".to_string(),
                    json!(request.adaptive_speculative_window),
                );
                backend.emit_openai_phase("stage.openai_draft_reset", draft_reset_timer, attrs);
                Some(draft)
            }
            _ => None,
        };
        Ok(Self {
            speculative: effective_speculative,
            ngram_proposer: cached_ngram_proposer,
            adaptive_window,
            max_window: max_speculative_window,
            stats: speculative_stats,
            runner: draft_guard,
        })
    }
}

struct VerifyPipeline {
    proposal: Option<CompositeProposalPipeline>,
    windows: VecDeque<PipelinedCompositeWindow>,
    forwarder: Option<AsyncForwarder>,
    scheduler: VerifyWindowScheduler,
    boundary_prediction: Option<i32>,
    epoch: u64,
    enabled: bool,
    single_window_enabled: bool,
    ngram_fallback_enabled: bool,
}

impl VerifyPipeline {
    fn new(
        request: &EmbeddedStageZeroGeneration<'_>,
        speculative: &SpeculativeDecodeConfig,
        native_mtp_options: NativeMtpDecodeOptions,
        has_draft: bool,
        direct_prediction_return_opened: bool,
    ) -> InferenceResult<Self> {
        let mut verify_window_scheduler =
            VerifyWindowScheduler::new(if speculative.verify_window.runahead_max_tokens > 0 {
                VerifyWindowPipelineConfig::with_runahead(
                    speculative.verify_window.runahead_max_tokens,
                )
            } else {
                VerifyWindowPipelineConfig::new(speculative.verify_window.pipeline_depth)
            });
        // Draft fallback keeps the draft model resident purely as a
        // proposal source for the pipelined path when the N-gram proposer
        // misses; the classic serial draft loop stays disabled. Pipelined
        // paths only — at depth 1 the classic draft loop is strictly
        // better.
        let ngram_fallback_draft_enabled = speculative.ngram_fallback_draft
            && speculative.ngram.is_some()
            && has_draft
            && verify_window_scheduler.depth() > 1;
        let draft_blocks_pipeline = has_draft && !ngram_fallback_draft_enabled;
        let composite_sidecar_enabled = native_mtp_options.ngram_hybrid && !draft_blocks_pipeline;
        // A standalone N-gram plan (no native MTP, no draft model) can drive
        // the same verify-window pipeline; the single-window native-MTP path
        // stays composite-only, so standalone drafting still falls back to the
        // serial block at depth 1.
        let standalone_ngram_pipelining =
            !request.native_mtp_enabled && speculative.ngram.is_some() && !draft_blocks_pipeline;
        let native_mtp_verify_windows_enabled =
            (request.native_mtp_enabled || composite_sidecar_enabled) && !draft_blocks_pipeline;
        let pipelined_decode_enabled = (composite_sidecar_enabled || standalone_ngram_pipelining)
            && verify_window_scheduler.depth() > 1;
        if let Some(direct_return_path) = direct_prediction_return_path(
            native_mtp_verify_windows_enabled || pipelined_decode_enabled,
            request.prediction_return.is_some(),
            direct_prediction_return_opened,
        )? {
            // The final stage first consumes the upstream-opened sink, then
            // falls back to opening the v11 direct-return stream back to the
            // registered stage-0 receiver. A transient failure opening the
            // preferred sink must not fail an otherwise healthy request.
            verify_window_scheduler.mark_direct_prediction_return(matches!(
                direct_return_path,
                DirectPredictionReturnPath::UpstreamOpened
            ));
        }
        Ok(Self {
            scheduler: verify_window_scheduler,
            forwarder: None,
            windows: VecDeque::new(),
            proposal: None,
            boundary_prediction: None,
            epoch: 0,
            enabled: pipelined_decode_enabled,
            single_window_enabled: native_mtp_verify_windows_enabled,
            ngram_fallback_enabled: ngram_fallback_draft_enabled,
        })
    }
}

impl DecodeLoop<'_, '_> {
    fn run(
        &mut self,
        fused_reached_stop: bool,
        lifecycle_cancelled: &mut bool,
        on_token: &mut impl FnMut(i32) -> InferenceResult<TokenControl>,
    ) -> InferenceResult<()> {
        while self.tokens.decoded < self.request.max_tokens as usize {
            let decode_step = saturating_u32(self.tokens.decoded);
            if fused_reached_stop {
                break;
            }
            if self
                .request
                .cancellation
                .is_some_and(skippy_inference_api::CancellationToken::is_cancelled)
            {
                *lifecycle_cancelled = true;
                break;
            }
            let token_timer = PhaseTimer::start();
            let remaining = (self.request.max_tokens as usize).saturating_sub(self.tokens.decoded);
            let split_dflash_drafts = self.native.next_split_dflash_drafts(remaining);
            let pipeline_seed = self.maybe_seed_pipeline(remaining)?;
            if self.single_verify_allowed(remaining, pipeline_seed.is_some()) {
                match self.verify_mtp_window(split_dflash_drafts, decode_step, on_token)? {
                    NativeMtpVerifyWindowControl::ReachedStop => break,
                    NativeMtpVerifyWindowControl::Continue => continue,
                    NativeMtpVerifyWindowControl::NoProposal => {}
                }
            }
            if self.pipeline.enabled {
                self.start_pipeline(pipeline_seed)?;
                self.queue_pipeline_windows(remaining)?;
                if let Some(window) = self.pipeline.windows.pop_front() {
                    if matches!(
                        self.complete_pipeline_window(window, token_timer, on_token)?,
                        TokenControl::Stop
                    ) {
                        break;
                    }
                    continue;
                }
            }
            if (self.draft.runner.is_some() && !self.pipeline.ngram_fallback_enabled)
                || (self.draft.speculative.ngram.is_some() && !self.pipeline.enabled)
            {
                let remaining =
                    (self.request.max_tokens as usize).saturating_sub(self.tokens.decoded);
                if remaining == 0 {
                    break;
                }
                let proposal = self.propose_classic_draft(remaining)?;
                if !proposal.tokens.is_empty() {
                    if self.verify_classic_draft(proposal, decode_step, token_timer, on_token)?
                        == TokenControl::Stop
                    {
                        break;
                    }
                    continue;
                }
            }
            if self.decode_serial_token(decode_step, token_timer, on_token)? == TokenControl::Stop {
                break;
            }
        }
        Ok(())
    }

    fn finish(
        mut self,
        cache_stats: &mut GenerationCacheStats,
        decode_timer: PhaseTimer,
    ) -> InferenceResult<()> {
        self.drain_pipeline()?;
        if let Some(pipeline) = self.pipeline.proposal.take() {
            self.native
                .counters
                .observe_hybrid_proposal(pipeline.proposal(), pipeline.accepted_tokens());
            self.native.verifier.clear_pending_draft();
        }
        if let Some(proposer) = self.draft.ngram_proposer.as_ref() {
            self.native
                .counters
                .observe_history_ngram_proposer(proposer.stats());
        }
        let native_mtp_stats = self.native.verifier.stats();
        let stage0_rollbacks = if self.request.split_dflash() {
            let key = self.session_key.to_owned();
            self.backend
                .iteration_scheduler
                .execute_runtime("verify-rollback-counts", move |runtime| {
                    Ok(runtime.verify_rollback_counts(&key))
                })
                .ok()
                .flatten()
        } else {
            None
        };
        self.backend.record_embedded_decode_summary(
            self.request,
            cache_stats,
            decode_timer,
            EmbeddedDecodeSummary {
                decoded_tokens: self.tokens.decoded,
                stage0_compute_ms: self.metrics.stage0_compute_ms,
                runtime_lock_wait_ms: self.metrics.runtime_lock_wait_ms,
                runtime_lock_wait_max_ms: self.metrics.runtime_lock_wait_max_ms,
                runtime_lock_hold_ms: self.metrics.runtime_lock_hold_ms,
                runtime_lock_hold_max_ms: self.metrics.runtime_lock_hold_max_ms,
                runtime_lock_acquires: self.metrics.runtime_lock_acquires,
                decode_batch_size_max: self.metrics.batch_size_max,
                decode_batch_wait_ms: self.metrics.batch_wait_ms,
                forward_write_ms: self.metrics.forward_write_ms,
                activation_encode_ms: self.metrics.forward_activation_encode_ms,
                output_activation_bytes: self.metrics.output_activation_bytes,
                forward_activation_bytes: self.metrics.forward_activation_bytes,
                downstream_wait_ms: self.metrics.downstream_wait_ms,
                speculative_stats: &{
                    let mut stats = self.draft.stats.clone();
                    stats.split_dflash_health = self
                        .request
                        .split_dflash()
                        .then(|| self.request.split_dflash_health.counts(stage0_rollbacks));
                    stats
                },
                native_mtp_stats,
                native_mtp_counters: self.native.counters,
                native_mtp_options: self.native.options,
                verify_window_scheduler: &self.pipeline.scheduler,
            },
        );
        Ok(())
    }
}
