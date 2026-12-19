use std::net::TcpStream;

use skippy_inference_api::{InferenceError, InferenceResult};
use skippy_protocol::binary::{StageNativeMtpDraft, WireReplyKind};

use super::{NativeMtpVerification, NativeMtpVerifyWindowDecision};
use crate::frontend::embedded_execution::{VerifyRetirement, receive_embedded_stage_reply};
use crate::frontend::generation::{EmbeddedStageExecution, InferenceGenerationIds};

use super::super::{
    AdaptiveVerifyWindow, BufferedCompositeProposal, CompositeProposalProvider,
    EmbeddedStageZeroGeneration, HistoryNgramProposer, NativeMtpDecodeCounters,
    NativeMtpDecodeOptions, NativeMtpDraft, NativeMtpDraftOrigin, NativeMtpVerifier,
    NgramSidecarController, PendingNativeMtpDraft, PhaseTimer, StageOpenAiBackend, TokenControl,
    VerifyWindowMessageArgs, VerifyWindowScheduler, WireSamplingConfig,
    classify_native_mtp_verify_window, embedded_verify_window_message, ms_to_us,
    token_is_eog_with_runtime, verify_checkpoint_no_longer_needed,
};

/// Control signal returned after processing a batched native MTP verify step.
pub(in crate::frontend) enum NativeMtpVerifyWindowControl {
    /// The on_token callback returned Stop — outer loop should break.
    ReachedStop,
    /// Continue the outer decode loop normally.
    Continue,
    /// No native-MTP or N-gram candidate was available for this position.
    NoProposal,
}

impl StageOpenAiBackend {
    #[allow(clippy::too_many_arguments)]
    pub(in crate::frontend) fn execute_native_mtp_verify_window(
        &self,
        request: &EmbeddedStageZeroGeneration<'_>,
        downstream: &mut TcpStream,
        session_key: &str,
        request_id: u64,
        session_id: u64,
        prefill_token_count: usize,
        wire_sampling: &Option<WireSamplingConfig>,
        native_mtp_options: &NativeMtpDecodeOptions,
        verify_window_scheduler: &mut VerifyWindowScheduler,
        pending_native_mtp_draft: Option<PendingNativeMtpDraft>,
        proposal_buffer: &mut Option<BufferedCompositeProposal>,
        cached_ngram_proposer: &mut Option<HistoryNgramProposer>,
        adaptive_verify_window: &mut AdaptiveVerifyWindow,
        current: &mut i32,
        decode_step: u32,
        // Mutable decode loop state
        decoded_tokens: &mut usize,
        context_tokens: &mut Vec<i32>,
        exact_replay_tokens: &mut Vec<i32>,
        native_mtp: &mut NativeMtpVerifier,
        native_mtp_counters: &mut NativeMtpDecodeCounters,
        native_mtp_reject_cooldown_remaining: &mut usize,
        native_mtp_suppress_cooldown_drafts_remaining: &mut usize,
        ngram_sidecar_controller: &mut NgramSidecarController,
        // Mutable decode accumulators
        decode_stage0_compute_ms: &mut f64,
        decode_runtime_lock_wait_ms: &mut f64,
        decode_runtime_lock_wait_max_ms: &mut f64,
        decode_runtime_lock_hold_ms: &mut f64,
        decode_runtime_lock_hold_max_ms: &mut f64,
        decode_runtime_lock_acquires: &mut usize,
        decode_forward_activation_encode_ms: &mut f64,
        decode_output_activation_bytes: &mut usize,
        decode_forward_activation_bytes: &mut usize,
        decode_forward_write_ms: &mut f64,
        decode_downstream_wait_ms: &mut f64,
        // Token emission callback
        on_token: &mut impl FnMut(i32) -> InferenceResult<TokenControl>,
    ) -> InferenceResult<NativeMtpVerifyWindowControl> {
        let verify_window_timer = self.telemetry.is_debug_enabled().then(PhaseTimer::start);
        let Some(VerifyProposal {
            native_mtp_draft_origin,
            native_mtp_draft_tokens,
            remaining_native_mtp_tokens,
            proposal_tokens,
            draft_position_offset,
        }) = prepare_verify_proposal(
            VerifyProposalInputs {
                native_mtp_options,
                pending_native_mtp_draft: pending_native_mtp_draft.as_ref(),
                native_mtp_remaining: (request.max_tokens as usize).saturating_sub(*decoded_tokens),
                context_tokens,
                ngram_sidecar_controller,
                adaptive_verify_window,
            },
            proposal_buffer,
            cached_ngram_proposer,
        )?
        else {
            return Ok(NativeMtpVerifyWindowControl::NoProposal);
        };
        let verify_inputs = native_mtp_verify_window_inputs(*current, &proposal_tokens);
        let window = verify_window_scheduler.open(
            prefill_token_count + *decoded_tokens,
            *decoded_tokens,
            verify_inputs.len(),
        )?;
        let mut message = embedded_verify_window_message(VerifyWindowMessageArgs {
            window_id: window.id,
            request_id,
            session_id,
            prompt_token_count: request.prompt_token_ids.len(),
            pos_start: prefill_token_count + *decoded_tokens,
            decode_step: *decoded_tokens,
            tokens: &verify_inputs,
            sampling: wire_sampling.clone(),
            native_mtp_draft_tokens: request.native_mtp_draft_tokens(),
            request_class: request.ids.request_class(),
        })?;
        message.state.set_split_dflash(request.split_dflash());
        message
            .state
            .set_split_dflash_early_verdict(request.split_dflash() && early_verdict_enabled());
        let mut verify = self.execute_embedded_stage_message(
            request,
            downstream,
            session_key,
            &message,
            &verify_inputs,
            WireReplyKind::PredictedTokens,
        )?;
        native_mtp_counters.observe_verify_window_downstream_compute(
            verify.reply.stats.verify_window_compute_us
                - crate::frontend::util::ms_to_us(verify.stats.stage0_compute_ms),
        );
        let completed = verify_window_scheduler.complete_next(verify.reply.window.window_id)?;
        if completed != window {
            return Err(InferenceError::backend(
                "verify window scheduler lost FIFO state",
            ));
        }
        let native_mtp_verify_decision = classify_native_mtp_verify_window(
            &proposal_tokens,
            &verify.reply.predicted_tokens,
            *decoded_tokens,
            request.max_tokens as usize,
            |token| token_is_eog_with_runtime(&self.runtime, token),
        )?;
        let target_token = verify.reply.predicted_tokens[0];
        native_mtp_counters.observe_draft_positions(
            draft_position_offset,
            proposal_tokens.len(),
            native_mtp_verify_decision.accepted_proposal_tokens,
        );
        let native_mtp_decision = observe_verified_draft(
            native_mtp,
            native_mtp_counters,
            &native_mtp_draft_tokens,
            native_mtp_draft_origin,
            &verify,
        );
        let commit_token_count = native_mtp_verify_decision.commit_count;
        let consumed_positions = verify_inputs.len();
        let VerifyCommit {
            committed_positions,
            reached_stop,
            token_error,
        } = commit_verified_tokens(
            &verify.reply.predicted_tokens,
            commit_token_count,
            request.max_tokens as usize,
            VerifyCommitState {
                current,
                decoded_tokens,
                context_tokens,
                exact_replay_tokens,
            },
            on_token,
        );
        let fully_accepted_window = !native_mtp_verify_decision.rejected
            && native_mtp_verify_decision.accepted_proposal_tokens == proposal_tokens.len()
            && committed_positions == consumed_positions
            && !reached_stop;
        let checkpoint_no_longer_needed =
            verify_checkpoint_no_longer_needed(committed_positions, consumed_positions);
        let retired = if checkpoint_no_longer_needed && token_error.is_none() {
            self.retire_verify_window(
                request,
                downstream,
                None,
                session_key,
                VerifyRetirement {
                    request_id,
                    session_id,
                    token_start: window.base_position,
                    token_count: verify_inputs.len(),
                },
            )
        } else {
            Ok(())
        };
        receive_successor_draft(
            request,
            downstream,
            &mut verify,
            native_mtp_counters,
            token_error.is_some(),
            reached_stop || *decoded_tokens >= request.max_tokens as usize,
        )?;
        if let Some(error) = token_error {
            return Err(error);
        }
        retired?;
        let adoption = adopt_verified_proposal(
            request,
            &verify,
            VerifyAdoptionInputs {
                native_mtp_options,
                native_mtp_verify_decision,
                proposal_tokens: &proposal_tokens,
                remaining_native_mtp_tokens,
                fully_accepted_window,
                committed_positions,
                reached_stop,
                can_decode_next: *decoded_tokens < request.max_tokens as usize,
            },
            VerifyAdoptionState {
                proposal_buffer,
                adaptive_verify_window,
                native_mtp,
                native_mtp_counters,
                native_mtp_reject_cooldown_remaining,
                native_mtp_suppress_cooldown_drafts_remaining,
                ngram_sidecar_controller,
            },
        );
        *decode_stage0_compute_ms += verify.stats.stage0_compute_ms;
        *decode_runtime_lock_wait_ms += verify.stats.runtime_lock_wait_ms;
        *decode_runtime_lock_wait_max_ms =
            decode_runtime_lock_wait_max_ms.max(verify.stats.runtime_lock_wait_ms);
        *decode_runtime_lock_hold_ms += verify.stats.runtime_lock_hold_ms;
        *decode_runtime_lock_hold_max_ms =
            decode_runtime_lock_hold_max_ms.max(verify.stats.runtime_lock_hold_ms);
        *decode_runtime_lock_acquires += 1;
        *decode_forward_activation_encode_ms += verify.stats.activation_encode_ms;
        *decode_output_activation_bytes =
            decode_output_activation_bytes.saturating_add(verify.stats.output_activation_bytes);
        *decode_forward_activation_bytes =
            decode_forward_activation_bytes.saturating_add(verify.stats.forward_activation_bytes);
        *decode_forward_write_ms += verify.stats.forward_write_ms;
        *decode_downstream_wait_ms += verify.stats.downstream_wait_ms;

        if let Some(timer) = verify_window_timer {
            self.emit_native_mtp_verify_window(
                request.ids,
                timer,
                VerifyWindowObservation {
                    decode_step,
                    verify: &verify,
                    native_mtp_decision,
                    native_mtp_draft_tokens: &native_mtp_draft_tokens,
                    native_mtp_draft_origin,
                    target_token,
                    accepted_proposal_tokens: native_mtp_verify_decision.accepted_proposal_tokens,
                    proposal_width: proposal_tokens.len(),
                    next_width: adaptive_verify_window.current_tokens(),
                    adoption: &adoption,
                    consumed_positions,
                    committed_positions,
                    reject_cooldown_tokens: native_mtp_options.reject_cooldown_tokens,
                    reject_cooldown_remaining: *native_mtp_reject_cooldown_remaining,
                },
            );
        }

        if reached_stop {
            return Ok(NativeMtpVerifyWindowControl::ReachedStop);
        }
        Ok(NativeMtpVerifyWindowControl::Continue)
    }

    fn emit_native_mtp_verify_window(
        &self,
        ids: &InferenceGenerationIds,
        timer: PhaseTimer,
        observation: VerifyWindowObservation<'_>,
    ) {
        let VerifyWindowObservation {
            decode_step,
            verify,
            native_mtp_decision,
            native_mtp_draft_tokens,
            native_mtp_draft_origin,
            target_token,
            accepted_proposal_tokens,
            proposal_width,
            next_width,
            adoption,
            consumed_positions,
            committed_positions,
            reject_cooldown_tokens,
            reject_cooldown_remaining,
        } = observation;
        let VerifyAdoption {
            verify_next_mtp_draft,
            verify_next_mtp_draft_available,
            verify_next_mtp_draft_adopted,
            dependent_target_rejected,
            window_adjusted,
        } = adoption;
        let mut token_attrs = self.openai_attrs(ids);
        token_attrs.insert(
            "llama_stage.decode_step".to_string(),
            serde_json::json!(decode_step),
        );
        token_attrs.insert(
            "llama_stage.message_kind".to_string(),
            serde_json::json!("VerifyWindow"),
        );
        token_attrs.insert(
            "llama_stage.native_mtp.verify_window_batch".to_string(),
            serde_json::json!(true),
        );
        token_attrs.insert(
            "llama_stage.native_mtp.verification".to_string(),
            serde_json::json!(native_mtp_decision.map_or("ngram", |decision| decision.label())),
        );
        token_attrs.insert(
            "llama_stage.native_mtp.verify_elapsed_ms".to_string(),
            serde_json::json!(verify.elapsed_ms),
        );
        token_attrs.insert(
            "llama_stage.native_mtp.draft_tokens".to_string(),
            serde_json::json!(native_mtp_draft_tokens),
        );
        token_attrs.insert(
            "llama_stage.native_mtp.pending_origin".to_string(),
            serde_json::json!(native_mtp_draft_origin.map_or("ngram", NativeMtpDraftOrigin::label)),
        );
        token_attrs.insert(
            "llama_stage.native_mtp.target_token".to_string(),
            serde_json::json!(target_token),
        );
        token_attrs.insert(
            "llama_stage.native_mtp.accepted_count".to_string(),
            serde_json::json!(accepted_proposal_tokens),
        );
        token_attrs.insert(
            "llama_stage.native_mtp.hybrid_proposal_len".to_string(),
            serde_json::json!(proposal_width),
        );
        token_attrs.insert(
            "llama_stage.native_mtp.verify_window_width".to_string(),
            serde_json::json!(proposal_width),
        );
        token_attrs.insert(
            "llama_stage.native_mtp.verify_window_next_width".to_string(),
            serde_json::json!(next_width),
        );
        token_attrs.insert(
            "llama_stage.native_mtp.verify_window_adjusted".to_string(),
            serde_json::json!(window_adjusted),
        );
        token_attrs.insert(
            "llama_stage.native_mtp.verify_next_draft_available".to_string(),
            serde_json::json!(verify_next_mtp_draft_available),
        );
        token_attrs.insert(
            "llama_stage.native_mtp.verify_next_draft_adopted".to_string(),
            serde_json::json!(verify_next_mtp_draft_adopted),
        );
        if let Some(next_draft) = verify_next_mtp_draft.as_ref() {
            token_attrs.insert(
                "llama_stage.native_mtp.verify_next_draft_tokens".to_string(),
                serde_json::json!(next_draft.tokens),
            );
            token_attrs.insert(
                "llama_stage.native_mtp.verify_next_draft_compute_us".to_string(),
                serde_json::json!(next_draft.proposal_compute_us),
            );
        }
        token_attrs.insert(
            "llama_stage.native_mtp.consumed_positions".to_string(),
            serde_json::json!(consumed_positions),
        );
        token_attrs.insert(
            "llama_stage.native_mtp.committed_positions".to_string(),
            serde_json::json!(committed_positions),
        );
        token_attrs.insert(
            "llama_stage.native_mtp.dependent_target_rejected".to_string(),
            serde_json::json!(dependent_target_rejected),
        );
        token_attrs.insert(
            "llama_stage.native_mtp.reject_cooldown_tokens".to_string(),
            serde_json::json!(reject_cooldown_tokens),
        );
        token_attrs.insert(
            "llama_stage.native_mtp.reject_cooldown_remaining".to_string(),
            serde_json::json!(reject_cooldown_remaining),
        );
        token_attrs.insert(
            "llama_stage.stage0_compute_ms".to_string(),
            serde_json::json!(verify.stats.stage0_compute_ms),
        );
        token_attrs.insert(
            "llama_stage.runtime_lock_wait_ms".to_string(),
            serde_json::json!(verify.stats.runtime_lock_wait_ms),
        );
        token_attrs.insert(
            "llama_stage.runtime_lock_hold_ms".to_string(),
            serde_json::json!(verify.stats.runtime_lock_hold_ms),
        );
        token_attrs.insert(
            "llama_stage.activation_encode_ms".to_string(),
            serde_json::json!(verify.stats.activation_encode_ms),
        );
        token_attrs.insert(
            "llama_stage.forward_write_ms".to_string(),
            serde_json::json!(verify.stats.forward_write_ms),
        );
        token_attrs.insert(
            "llama_stage.downstream_wait_ms".to_string(),
            serde_json::json!(verify.stats.downstream_wait_ms),
        );
        token_attrs.insert(
            "llama_stage.output_activation_bytes".to_string(),
            serde_json::json!(verify.stats.output_activation_bytes),
        );
        token_attrs.insert(
            "llama_stage.forward_activation_bytes".to_string(),
            serde_json::json!(verify.stats.forward_activation_bytes),
        );
        self.emit_openai_phase("stage.openai_native_mtp_verify", timer, token_attrs);
    }
}

fn observe_verified_draft(
    native_mtp: &mut NativeMtpVerifier,
    counters: &mut NativeMtpDecodeCounters,
    draft_tokens: &[i32],
    draft_origin: Option<NativeMtpDraftOrigin>,
    verify: &EmbeddedStageExecution,
) -> Option<NativeMtpVerification> {
    (!draft_tokens.is_empty()).then(|| {
        let span = native_mtp.observe_taken_draft_span(
            draft_tokens,
            &verify.reply.predicted_tokens,
            ms_to_us(verify.elapsed_ms),
        );
        let verified_draft_count = span.accepted_count + usize::from(span.rejected);
        for index in 0..verified_draft_count {
            counters.observe_verify_window_verification(
                draft_origin.expect("native MTP draft has origin"),
                index < span.accepted_count,
            );
        }
        span.first_decision
    })
}

struct VerifyProposal {
    native_mtp_draft_origin: Option<NativeMtpDraftOrigin>,
    native_mtp_draft_tokens: Vec<i32>,
    remaining_native_mtp_tokens: usize,
    proposal_tokens: Vec<i32>,
    draft_position_offset: usize,
}

struct VerifyProposalInputs<'a> {
    native_mtp_options: &'a NativeMtpDecodeOptions,
    pending_native_mtp_draft: Option<&'a PendingNativeMtpDraft>,
    native_mtp_remaining: usize,
    context_tokens: &'a [i32],
    ngram_sidecar_controller: &'a NgramSidecarController,
    adaptive_verify_window: &'a AdaptiveVerifyWindow,
}

fn prepare_verify_proposal(
    inputs: VerifyProposalInputs<'_>,
    proposal_buffer: &mut Option<BufferedCompositeProposal>,
    cached_ngram_proposer: &mut Option<HistoryNgramProposer>,
) -> InferenceResult<Option<VerifyProposal>> {
    let VerifyProposalInputs {
        native_mtp_options,
        pending_native_mtp_draft,
        native_mtp_remaining,
        context_tokens,
        ngram_sidecar_controller,
        adaptive_verify_window,
    } = inputs;
    let native_mtp_draft_origin = pending_native_mtp_draft.map(|draft| draft.origin);
    let native_mtp_draft_tokens = pending_native_mtp_draft
        .map(|draft| {
            draft
                .tokens
                .iter()
                .copied()
                .take(native_mtp_options.max_draft_tokens)
                .take(native_mtp_remaining.saturating_sub(1))
                .collect::<Vec<_>>()
        })
        .unwrap_or_default();
    if proposal_buffer.is_none() {
        let native_mtp_tokens =
            if native_mtp_draft_tokens.len() >= native_mtp_options.min_draft_tokens {
                native_mtp_draft_tokens.as_slice()
            } else {
                &[]
            };
        let proposal = CompositeProposalProvider::from_options(*native_mtp_options)
            .propose_with_ngram_extension(
                native_mtp_tokens,
                context_tokens,
                native_mtp_remaining.saturating_sub(1),
                ngram_sidecar_controller.extension_limit(
                    native_mtp_tokens,
                    native_mtp_remaining.saturating_sub(native_mtp_tokens.len() + 1),
                ),
                cached_ngram_proposer.as_mut(),
            )?;
        if proposal.tokens().is_empty() {
            return Ok(None);
        }
        *proposal_buffer = Some(BufferedCompositeProposal::new(proposal));
    }
    let requested_verify_width = proposal_buffer
        .as_ref()
        .map(|buffer| adaptive_verify_window.width(buffer.remaining_len()))
        .unwrap_or_default();
    let remaining_native_mtp_tokens = proposal_buffer
        .as_ref()
        .map(BufferedCompositeProposal::remaining_native_mtp_tokens)
        .unwrap_or_default();
    let verify_width = ngram_sidecar_controller.verify_width(requested_verify_width);
    let (proposal_tokens, draft_position_offset) = {
        let buffer = proposal_buffer
            .as_ref()
            .expect("proposal buffer initialized");
        (buffer.verify_tokens(verify_width), buffer.accepted_tokens())
    };
    if proposal_tokens.is_empty() {
        return Ok(None);
    }
    Ok(Some(VerifyProposal {
        native_mtp_draft_origin,
        native_mtp_draft_tokens,
        remaining_native_mtp_tokens,
        proposal_tokens,
        draft_position_offset,
    }))
}

struct VerifyCommitState<'a> {
    current: &'a mut i32,
    decoded_tokens: &'a mut usize,
    context_tokens: &'a mut Vec<i32>,
    exact_replay_tokens: &'a mut Vec<i32>,
}

struct VerifyCommit {
    committed_positions: usize,
    reached_stop: bool,
    token_error: Option<InferenceError>,
}

fn commit_verified_tokens(
    predicted: &[i32],
    commit_token_count: usize,
    max_tokens: usize,
    state: VerifyCommitState<'_>,
    on_token: &mut impl FnMut(i32) -> InferenceResult<TokenControl>,
) -> VerifyCommit {
    let VerifyCommitState {
        current,
        decoded_tokens,
        context_tokens,
        exact_replay_tokens,
    } = state;
    let mut committed_positions = 0usize;
    let mut reached_stop = false;
    // With an early verdict the final stage is drafting the next block
    // now. Its draft reply is read below, after this window's tokens are
    // committed and streamed, unless the generation ends here; then the
    // lane settles the owed reply before anything else uses it.
    let mut token_error = None;
    for token in predicted.iter().copied().take(commit_token_count) {
        *current = token;
        *decoded_tokens += 1;
        committed_positions += 1;
        exact_replay_tokens.push(*current);
        context_tokens.push(*current);
        match on_token(*current) {
            Ok(TokenControl::Stop) => {
                reached_stop = true;
                break;
            }
            Ok(_) => {}
            Err(error) => {
                token_error = Some(error);
                break;
            }
        }
        if *decoded_tokens >= max_tokens {
            break;
        }
    }
    VerifyCommit {
        committed_positions,
        reached_stop,
        token_error,
    }
}

fn receive_successor_draft(
    request: &EmbeddedStageZeroGeneration<'_>,
    downstream: &mut TcpStream,
    verify: &mut EmbeddedStageExecution,
    counters: &mut NativeMtpDecodeCounters,
    callback_failed: bool,
    finished: bool,
) -> InferenceResult<()> {
    if verify.reply.window.draft_follows {
        match early_verdict_draft(callback_failed, finished) {
            // A callback error fails the generation, which replaces this
            // lane rather than returning it, so the owed draft never meets
            // a later message, and the callback's error is the one
            // reported.
            EarlyVerdictDraft::Abandon => {}
            // A finished answer has no use for the next block's draft, so
            // its completion does not wait for it: the lane is settled
            // (draft drained, then stopped) off the response path.
            EarlyVerdictDraft::OweToLane => request.split_dflash_health.owe_draft_reply(),
            EarlyVerdictDraft::Await => {
                let draft_wait = PhaseTimer::start();
                let draft_reply = receive_embedded_stage_reply(
                    downstream,
                    request.prediction_return.as_ref(),
                    WireReplyKind::PredictedTokens,
                    request.cancellation,
                )?;
                counters.observe_early_verdict_draft_wait(draft_wait.elapsed_ms());
                request.observe_reply_stats(&draft_reply.stats);
                verify.reply.native_mtp_draft = draft_reply.native_mtp_draft;
            }
        }
    }
    Ok(())
}

struct VerifyAdoptionState<'a> {
    proposal_buffer: &'a mut Option<BufferedCompositeProposal>,
    adaptive_verify_window: &'a mut AdaptiveVerifyWindow,
    native_mtp: &'a mut NativeMtpVerifier,
    native_mtp_counters: &'a mut NativeMtpDecodeCounters,
    native_mtp_reject_cooldown_remaining: &'a mut usize,
    native_mtp_suppress_cooldown_drafts_remaining: &'a mut usize,
    ngram_sidecar_controller: &'a mut NgramSidecarController,
}

struct VerifyAdoptionInputs<'a> {
    native_mtp_options: &'a NativeMtpDecodeOptions,
    native_mtp_verify_decision: NativeMtpVerifyWindowDecision,
    proposal_tokens: &'a [i32],
    remaining_native_mtp_tokens: usize,
    fully_accepted_window: bool,
    committed_positions: usize,
    reached_stop: bool,
    can_decode_next: bool,
}

struct VerifyAdoption {
    verify_next_mtp_draft: Option<NativeMtpDraft>,
    verify_next_mtp_draft_available: bool,
    verify_next_mtp_draft_adopted: bool,
    dependent_target_rejected: bool,
    window_adjusted: bool,
}

fn adopt_verified_proposal(
    request: &EmbeddedStageZeroGeneration<'_>,
    verify: &EmbeddedStageExecution,
    inputs: VerifyAdoptionInputs<'_>,
    state: VerifyAdoptionState<'_>,
) -> VerifyAdoption {
    let VerifyAdoptionInputs {
        native_mtp_options,
        native_mtp_verify_decision,
        proposal_tokens,
        remaining_native_mtp_tokens,
        fully_accepted_window,
        committed_positions,
        reached_stop,
        can_decode_next,
    } = inputs;
    let VerifyAdoptionState {
        proposal_buffer,
        adaptive_verify_window,
        native_mtp,
        native_mtp_counters,
        native_mtp_reject_cooldown_remaining,
        native_mtp_suppress_cooldown_drafts_remaining,
        ngram_sidecar_controller,
    } = state;
    let verify_next_draft_follows_correction = verify
        .reply
        .native_mtp_draft
        .as_ref()
        .is_some_and(|draft| draft.follows_correction);
    let verify_next_mtp_draft = next_native_mtp_draft(
        request.native_mtp_enabled,
        verify.reply.native_mtp_draft.clone(),
    );
    let decision_rejected_native_mtp_prefix = proposal_buffer.as_ref().is_some_and(|buffer| {
        buffer.native_mtp_prefix_rejected_after(native_mtp_verify_decision.accepted_proposal_tokens)
    });
    let dependent_target_is_native = remaining_native_mtp_tokens > proposal_tokens.len();
    let (buffer_exhausted, accepted_proposal_tokens, dependent_target_rejected) = {
        let buffer = proposal_buffer.as_mut().expect("proposal buffer retained");
        let dependent_target_rejected = if fully_accepted_window {
            buffer.accept_window(
                proposal_tokens,
                verify
                    .reply
                    .predicted_tokens
                    .get(proposal_tokens.len())
                    .copied(),
            )
        } else {
            buffer.reject_window(native_mtp_verify_decision.accepted_proposal_tokens);
            false
        };
        let accepted_proposal_tokens = buffer.accepted_tokens();
        let buffer_exhausted = buffer.is_empty();
        (
            buffer_exhausted,
            accepted_proposal_tokens,
            dependent_target_rejected,
        )
    };
    let native_mtp_prefix_rejected = decision_rejected_native_mtp_prefix
        || (dependent_target_rejected && dependent_target_is_native);
    let previous_verify_width = adaptive_verify_window.current_tokens();
    let window_adjusted = adaptive_verify_window.observe(fully_accepted_window);
    native_mtp_counters.observe_adaptive_verify_window(
        proposal_tokens.len(),
        previous_verify_width,
        adaptive_verify_window.current_tokens(),
    );
    if native_mtp_prefix_rejected && native_mtp_options.reject_cooldown_tokens > 0 {
        *native_mtp_reject_cooldown_remaining = native_mtp_options.reject_cooldown_tokens;
        *native_mtp_suppress_cooldown_drafts_remaining =
            native_mtp_options.suppress_cooldown_draft_limit;
        native_mtp.clear_pending_draft();
    }
    let verify_next_mtp_draft_available = verify_next_mtp_draft.is_some();
    let verify_next_mtp_draft_adopted = verify_next_mtp_draft_available
        && can_decode_next
        && verify_next_draft_adoptable(VerifyNextDraft {
            buffer_exhausted,
            fully_accepted_window,
            native_mtp_prefix_rejected,
            follows_correction: verify_next_draft_follows_correction,
            window_rejected: native_mtp_verify_decision.rejected,
            committed_positions,
            commit_count: native_mtp_verify_decision.commit_count,
            reached_stop,
            cooldown_armed: *native_mtp_reject_cooldown_remaining > 0,
        });
    native_mtp_counters.observe_verify_next_draft(
        verify_next_mtp_draft_available,
        verify_next_mtp_draft_adopted,
    );
    if verify_next_mtp_draft_adopted {
        native_mtp.observe_next_draft(
            verify_next_mtp_draft.clone(),
            NativeMtpDraftOrigin::VerifyNext,
        );
    }
    if buffer_exhausted {
        let buffer = proposal_buffer
            .take()
            .expect("empty proposal buffer retained");
        if ngram_sidecar_controller
            .observe_tail_outcome(buffer.proposal(), accepted_proposal_tokens)
        {
            native_mtp_counters.observe_ngram_tail_rejection();
        }
        native_mtp_counters.observe_hybrid_proposal(buffer.proposal(), buffer.accepted_tokens());
    }
    VerifyAdoption {
        verify_next_mtp_draft,
        verify_next_mtp_draft_available,
        verify_next_mtp_draft_adopted,
        dependent_target_rejected,
        window_adjusted,
    }
}

struct VerifyWindowObservation<'a> {
    decode_step: u32,
    verify: &'a EmbeddedStageExecution,
    native_mtp_decision: Option<NativeMtpVerification>,
    native_mtp_draft_tokens: &'a [i32],
    native_mtp_draft_origin: Option<NativeMtpDraftOrigin>,
    target_token: i32,
    accepted_proposal_tokens: usize,
    proposal_width: usize,
    next_width: usize,
    adoption: &'a VerifyAdoption,
    consumed_positions: usize,
    committed_positions: usize,
    reject_cooldown_tokens: usize,
    reject_cooldown_remaining: usize,
}

/// Whether stage 0 asks a split DFlash final stage for an early verdict.
/// On unless `SKIPPY_DFLASH_EARLY_VERDICT=0`.
fn early_verdict_enabled() -> bool {
    early_verdict_enabled_from(std::env::var("SKIPPY_DFLASH_EARLY_VERDICT").ok().as_deref())
}

fn early_verdict_enabled_from(value: Option<&str>) -> bool {
    !matches!(value.map(str::trim), Some("0" | "false" | "off" | "no"))
}

/// What a verify reply's draft can be checked against before it becomes the
/// next proposal.
#[derive(Clone, Copy)]
struct VerifyNextDraft {
    buffer_exhausted: bool,
    fully_accepted_window: bool,
    native_mtp_prefix_rejected: bool,
    follows_correction: bool,
    window_rejected: bool,
    committed_positions: usize,
    commit_count: usize,
    reached_stop: bool,
    cooldown_armed: bool,
}

/// A draft from a fully accepted window continues after its last prediction.
/// A draft that follows a rejected window's correction is valid once exactly
/// the accepted prefix and the correction were committed.
fn verify_next_draft_adoptable(draft: VerifyNextDraft) -> bool {
    let after_full_accept = draft.fully_accepted_window && !draft.native_mtp_prefix_rejected;
    let after_correction = draft.follows_correction
        && draft.window_rejected
        && draft.committed_positions == draft.commit_count
        && !draft.reached_stop
        && !draft.cooldown_armed;
    draft.buffer_exhausted && (after_full_accept || after_correction)
}

fn native_mtp_verify_window_inputs(current: i32, proposals: &[i32]) -> Vec<i32> {
    let mut tokens = Vec::with_capacity(proposals.len().saturating_add(1));
    tokens.push(current);
    tokens.extend_from_slice(proposals);
    tokens
}

fn next_native_mtp_draft(
    native_mtp_enabled: bool,
    stage_draft: Option<StageNativeMtpDraft>,
) -> Option<NativeMtpDraft> {
    native_mtp_enabled
        .then(|| stage_draft.map(NativeMtpDraft::from_stage_draft))
        .flatten()
}

/// What stage 0 does with the draft reply that follows an early verdict.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum EarlyVerdictDraft {
    /// The generation fails here and its lane is replaced; nothing reads it.
    Abandon,
    /// The generation is complete; the lane drains it after the response.
    OweToLane,
    /// Decoding continues with it.
    Await,
}

fn early_verdict_draft(callback_failed: bool, finished: bool) -> EarlyVerdictDraft {
    if callback_failed {
        EarlyVerdictDraft::Abandon
    } else if finished {
        EarlyVerdictDraft::OweToLane
    } else {
        EarlyVerdictDraft::Await
    }
}

#[cfg(test)]
mod tests {
    use super::{
        EarlyVerdictDraft, VerifyNextDraft, early_verdict_draft, native_mtp_verify_window_inputs,
        next_native_mtp_draft, verify_next_draft_adoptable,
    };

    fn rejected_window() -> VerifyNextDraft {
        VerifyNextDraft {
            buffer_exhausted: true,
            fully_accepted_window: false,
            native_mtp_prefix_rejected: true,
            follows_correction: true,
            window_rejected: true,
            committed_positions: 2,
            commit_count: 2,
            reached_stop: false,
            cooldown_armed: false,
        }
    }

    #[test]
    fn early_verdicts_are_on_unless_turned_off() {
        assert!(super::early_verdict_enabled_from(None));
        assert!(super::early_verdict_enabled_from(Some("1")));
        for off in ["0", "false", "off", " no "] {
            assert!(!super::early_verdict_enabled_from(Some(off)), "{off}");
        }
    }

    #[test]
    fn drafts_after_a_committed_correction_are_adopted() {
        assert!(verify_next_draft_adoptable(rejected_window()));
    }

    #[test]
    fn drafts_from_rejected_windows_need_the_correction_anchor() {
        let legacy = VerifyNextDraft {
            follows_correction: false,
            ..rejected_window()
        };
        assert!(!verify_next_draft_adoptable(legacy));
        let truncated = VerifyNextDraft {
            committed_positions: 1,
            ..rejected_window()
        };
        assert!(!verify_next_draft_adoptable(truncated));
        let stopped = VerifyNextDraft {
            reached_stop: true,
            ..rejected_window()
        };
        assert!(!verify_next_draft_adoptable(stopped));
        let cooling_down = VerifyNextDraft {
            cooldown_armed: true,
            ..rejected_window()
        };
        assert!(!verify_next_draft_adoptable(cooling_down));
        let buffered = VerifyNextDraft {
            buffer_exhausted: false,
            ..rejected_window()
        };
        assert!(!verify_next_draft_adoptable(buffered));
    }

    #[test]
    fn drafts_after_full_acceptance_are_adopted() {
        let accepted = VerifyNextDraft {
            fully_accepted_window: true,
            native_mtp_prefix_rejected: false,
            follows_correction: false,
            window_rejected: false,
            committed_positions: 4,
            commit_count: 4,
            ..rejected_window()
        };
        assert!(verify_next_draft_adoptable(accepted));
    }
    use skippy_protocol::binary::StageNativeMtpDraft;

    #[test]
    fn verify_window_inputs_include_every_native_mtp_proposal() {
        assert_eq!(native_mtp_verify_window_inputs(10, &[11, 12]), [10, 11, 12]);
    }

    #[test]
    fn pure_ngram_verify_does_not_capture_a_native_mtp_draft() {
        assert_eq!(
            next_native_mtp_draft(
                false,
                Some(StageNativeMtpDraft {
                    token_ids: vec![11],
                    proposal_compute_us: 12,
                    follows_correction: false,
                }),
            ),
            None
        );
    }

    #[test]
    fn native_mtp_verify_captures_the_next_native_draft() {
        let draft = next_native_mtp_draft(
            true,
            Some(StageNativeMtpDraft {
                token_ids: vec![11],
                proposal_compute_us: 12,
                follows_correction: false,
            }),
        )
        .expect("native MTP draft should be retained");

        assert_eq!(draft.tokens, vec![11]);
        assert_eq!(draft.proposal_compute_us, 12);
    }

    #[test]
    fn a_finished_or_failed_generation_never_waits_for_the_next_draft() {
        assert_eq!(early_verdict_draft(false, false), EarlyVerdictDraft::Await);
        assert_eq!(
            early_verdict_draft(false, true),
            EarlyVerdictDraft::OweToLane
        );
        // The callback's error wins, finished or not.
        assert_eq!(early_verdict_draft(true, false), EarlyVerdictDraft::Abandon);
        assert_eq!(early_verdict_draft(true, true), EarlyVerdictDraft::Abandon);
    }
}
