//! Serial target steps and classic serial draft verification.

use super::*;
use skippy_protocol::binary::StageReply;

pub(super) struct ClassicProposal {
    pub(super) tokens: Vec<i32>,
    source: &'static str,
    limit: usize,
    elapsed_ms: f64,
}

struct SerialObservation {
    stage0_compute_ms: f64,
    runtime_lock_wait_ms: f64,
    runtime_lock_hold_ms: f64,
    batch_size: usize,
    batch_wait_ms: f64,
    output_activation_bytes: usize,
    forward_activation_bytes: usize,
    activation_encode_ms: f64,
    forward_write_ms: f64,
    downstream_wait_ms: f64,
}

struct SerialReply {
    reply: StageReply,
    observation: SerialObservation,
    uses_context_sideband: bool,
}

impl DraftDecode<'_> {
    fn propose_classic(
        &mut self,
        current: i32,
        context_tokens: &[i32],
        remaining: usize,
        ngram_max: usize,
    ) -> InferenceResult<ClassicProposal> {
        let mut proposal_source = "none";
        let proposal_limit = remaining.min(self.adaptive_window);
        let propose_timer = PhaseTimer::start();
        let mut draft_tokens = Vec::new();
        if let Some(draft) = self.runner.as_deref_mut() {
            let proposal_limit = proposal_limit.min(draft.window);
            draft_tokens = draft
                .propose(current, proposal_limit)
                .map_err(openai_backend_error)?;
            if !draft_tokens.is_empty() {
                proposal_source = "draft-model";
            }
        }
        if draft_tokens.is_empty() && self.speculative.ngram.is_some() {
            let proposal = propose_configured_ngram_tokens(
                self.speculative.as_ref(),
                &mut self.ngram_proposer,
                context_tokens,
                proposal_limit.min(ngram_max),
            )?;
            draft_tokens = proposal.tokens;
            if !draft_tokens.is_empty() {
                proposal_source = proposal.source;
            }
        }
        let draft_propose_ms = propose_timer.elapsed_ms();
        self.stats.draft_propose_ms += draft_propose_ms;
        Ok(ClassicProposal {
            tokens: draft_tokens,
            source: proposal_source,
            limit: proposal_limit,
            elapsed_ms: draft_propose_ms,
        })
    }
}

impl DecodeLoop<'_, '_> {
    pub(super) fn propose_classic_draft(
        &mut self,
        remaining: usize,
    ) -> InferenceResult<ClassicProposal> {
        self.draft.propose_classic(
            self.tokens.current,
            &self.tokens.context,
            remaining,
            self.request.ngram_max,
        )
    }

    pub(super) fn verify_classic_draft(
        &mut self,
        mut proposal: ClassicProposal,
        decode_step: u32,
        token_timer: PhaseTimer,
        on_token: &mut impl FnMut(i32) -> InferenceResult<TokenControl>,
    ) -> InferenceResult<TokenControl> {
        let split_len = speculative_policy::draft_split_len(
            proposal.tokens.len(),
            self.draft.speculative.draft_split_probability,
            self.tokens.decoded,
        );
        proposal.tokens.truncate(split_len);
        let draft_tokens = &proposal.tokens;
        let verify_inputs = verify_inputs_for_proposals(self.tokens.current, draft_tokens);
        let mut message = embedded_verify_window_message(VerifyWindowMessageArgs {
            window_id: i32::try_from(self.tokens.decoded)
                .map_err(|_| InferenceError::backend("decode step exceeds i32"))?,
            request_id: self.request.ids.request_id,
            session_id: self.request.ids.session_id,
            prompt_token_count: self.request.prompt_token_ids.len(),
            pos_start: self.prefill_token_count + self.tokens.decoded,
            decode_step: self.tokens.decoded,
            tokens: &verify_inputs,
            sampling: self.wire_sampling.clone(),
            native_mtp_draft_tokens: self.request.native_mtp_draft_tokens(),
            request_class: self.request.ids.request_class(),
        })?;
        message.state.set_split_dflash(self.request.split_dflash());
        let verify = self.backend.execute_embedded_stage_message(
            self.request,
            self.downstream,
            self.session_key,
            &message,
            &verify_inputs,
            WireReplyKind::PredictedTokens,
        )?;
        observe_primary_verify(
            &mut self.draft.stats,
            &verify,
            draft_tokens.len(),
            verify_inputs.len(),
        );
        self.metrics.observe_verify(&verify.stats);
        let decision = classify_verify_window_with_threshold(
            draft_tokens,
            &verify.reply.predicted_tokens,
            self.tokens.decoded,
            self.request.max_tokens as usize,
            self.draft.speculative.draft_acceptance_threshold,
            |token| {
                self.backend.iteration_scheduler.execute_runtime(
                    "embedded-token-eog",
                    move |runtime| {
                        runtime
                            .model
                            .token_is_eog(token)
                            .map_err(openai_backend_error)
                    },
                )
            },
        )?;
        let checkpoint_no_longer_needed =
            verify_checkpoint_no_longer_needed(decision.commit_count, verify_inputs.len());
        if checkpoint_no_longer_needed {
            self.backend.retire_verify_window(
                self.request,
                self.downstream,
                None,
                self.session_key,
                VerifyRetirement {
                    request_id: self.request.ids.request_id,
                    session_id: self.request.ids.session_id,
                    token_start: self.prefill_token_count + self.tokens.decoded,
                    token_count: verify_inputs.len(),
                },
            )?;
        }
        self.draft.stats.observe_verify_decision(
            decision,
            &mut self.draft.adaptive_window,
            self.request.adaptive_speculative_window,
            self.draft.max_window,
        );
        let commit_tokens = verify.reply.predicted_tokens[..decision.commit_count].to_vec();
        let mut reached_stop = false;
        for token in commit_tokens {
            self.tokens.current = token;
            self.tokens.decoded += 1;
            self.tokens.context.push(self.tokens.current);
            if on_token(self.tokens.current)? == TokenControl::Stop {
                reached_stop = true;
            }
            if reached_stop || self.tokens.decoded >= self.request.max_tokens as usize {
                break;
            }
        }
        self.draft.stats.adaptive_window_final = self.draft.adaptive_window;
        if proposal.source == "draft-model" && (decision.rejected() || reached_stop) {
            let draft_reset_timer = PhaseTimer::start();
            if let Some(draft) = self.draft.runner.as_deref_mut() {
                draft
                    .reset_to_context(&self.tokens.context)
                    .map_err(openai_backend_error)?;
                self.draft.stats.draft_reset_ms += draft_reset_timer.elapsed_ms();
            }
        }
        self.emit_classic_verify(&proposal, decision, &verify.stats, decode_step, token_timer);
        Ok(if reached_stop {
            TokenControl::Stop
        } else {
            TokenControl::Continue
        })
    }

    fn emit_classic_verify(
        &self,
        proposal: &ClassicProposal,
        decision: VerifyWindowDecision,
        stats: &EmbeddedExecutionStats,
        decode_step: u32,
        token_timer: PhaseTimer,
    ) {
        let mut token_attrs = self.backend.openai_attrs(self.request.ids);
        token_attrs.insert("llama_stage.decode_step".to_string(), json!(decode_step));
        token_attrs.insert(
            "llama_stage.message_kind".to_string(),
            json!("VerifyWindow"),
        );
        token_attrs.insert(
            "llama_stage.spec.windows".to_string(),
            json!(self.draft.stats.windows),
        );
        token_attrs.insert(
            "llama_stage.spec.proposed".to_string(),
            json!(proposal.tokens.len()),
        );
        token_attrs.insert(
            "llama_stage.spec.accepted".to_string(),
            json!(decision.accepted_before_reject),
        );
        token_attrs.insert(
            "llama_stage.spec.rejected".to_string(),
            json!(decision.rejected()),
        );
        token_attrs.insert(
            "llama_stage.spec.draft_propose_ms".to_string(),
            json!(proposal.elapsed_ms),
        );
        token_attrs.insert(
            "llama_stage.spec.proposal_source".to_string(),
            json!(proposal.source),
        );
        token_attrs.insert(
            "llama_stage.spec.proposal_limit".to_string(),
            json!(proposal.limit),
        );
        token_attrs.insert(
            "llama_stage.stage0_compute_ms".to_string(),
            json!(stats.stage0_compute_ms),
        );
        token_attrs.insert(
            "llama_stage.runtime_lock_wait_ms".to_string(),
            json!(stats.runtime_lock_wait_ms),
        );
        token_attrs.insert(
            "llama_stage.runtime_lock_hold_ms".to_string(),
            json!(stats.runtime_lock_hold_ms),
        );
        token_attrs.insert(
            "llama_stage.activation_encode_ms".to_string(),
            json!(stats.activation_encode_ms),
        );
        token_attrs.insert(
            "llama_stage.forward_write_ms".to_string(),
            json!(stats.forward_write_ms),
        );
        token_attrs.insert(
            "llama_stage.downstream_wait_ms".to_string(),
            json!(stats.downstream_wait_ms),
        );
        token_attrs.insert(
            "llama_stage.output_activation_bytes".to_string(),
            json!(stats.output_activation_bytes),
        );
        token_attrs.insert(
            "llama_stage.forward_activation_bytes".to_string(),
            json!(stats.forward_activation_bytes),
        );
        self.backend.emit_openai_phase(
            "stage.openai_decode_verify_window",
            token_timer,
            token_attrs,
        );
    }

    pub(super) fn decode_serial_token(
        &mut self,
        decode_step: u32,
        token_timer: PhaseTimer,
        on_token: &mut impl FnMut(i32) -> InferenceResult<TokenControl>,
    ) -> InferenceResult<TokenControl> {
        let SerialReply {
            reply,
            observation,
            uses_context_sideband,
        } = self.forward_serial_token(decode_step)?;
        self.record_serial_checkpoint(decode_step, uses_context_sideband, reply.predicted)?;
        let (native_mtp_decision, suppress_cooldown_draft) =
            self.observe_serial_prediction(&reply, observation.downstream_wait_ms);
        self.tokens.decoded += 1;
        self.tokens.exact_replay.push(self.tokens.current);
        self.tokens.context.push(self.tokens.current);
        self.emit_serial_progress(
            decode_step,
            &observation,
            native_mtp_decision,
            suppress_cooldown_draft,
            token_timer,
        );
        on_token(self.tokens.current)
    }

    fn forward_serial_token(&mut self, decode_step: u32) -> InferenceResult<SerialReply> {
        let uses_context_sideband = decode_uses_context_sideband(
            &self.tokens.context,
            self.tokens.current,
            skippy_protocol::binary::MAX_STAGE_SIDEBAND_VALUES,
        );
        let decode_step_index = usize::try_from(decode_step)
            .map_err(|_| InferenceError::backend("decode step exceeds usize"))?;
        let message = if uses_context_sideband {
            self.message.update_with_tokens(
                decode_step_index,
                self.tokens.current,
                &self.tokens.context,
            )?
        } else {
            self.message
                .update(decode_step_index, self.tokens.current)?
        };
        // While a split DFlash target decodes serially, its final
        // stage need not draft blocks nobody will verify.
        let undrafted_message;
        let message = if self
            .native
            .split_dflash_blocks
            .as_ref()
            .is_some_and(|blocks| blocks.drafting_paused())
        {
            let mut undrafted = message.clone();
            undrafted.state.set_native_mtp_draft_tokens(0);
            undrafted_message = undrafted;
            &undrafted_message
        } else {
            message
        };
        let stage0_timer = PhaseTimer::start();
        let step = self.request.execution.reserve(StageWork::Decode(1))?;
        let batch_outcome = step.run_batched(|reservation| {
            self.backend.iteration_scheduler.execute_frame_iteration(
                self.session_key,
                u64::try_from(message.pos_start).map_err(|_| {
                    InferenceError::backend("negative authoritative decode position")
                })?,
                &[self.tokens.current],
                &[],
                self.request
                    .sampling
                    .enabled
                    .then_some(self.request.sampling),
                None,
                true,
                reservation,
            )
        })?;
        if let Some(align) = batch_outcome.session_alignment {
            let mut attrs = self.backend.openai_attrs(self.request.ids);
            attrs.insert(
                "llama_stage.session_auto_align_before_tokens".to_string(),
                json!(align.before_token_count),
            );
            attrs.insert(
                "llama_stage.session_auto_align_after_tokens".to_string(),
                json!(align.after_token_count),
            );
            self.backend
                .telemetry
                .emit_debug("stage.openai_session_auto_align", attrs);
        }
        let token_runtime_lock_wait_ms = batch_outcome.runtime_lock_wait_ms;
        let token_runtime_lock_hold_ms = batch_outcome.runtime_lock_hold_ms;
        self.metrics.runtime_lock_wait_ms += token_runtime_lock_wait_ms;
        self.metrics.runtime_lock_wait_max_ms = self
            .metrics
            .runtime_lock_wait_max_ms
            .max(token_runtime_lock_wait_ms);
        self.metrics.runtime_lock_hold_ms += token_runtime_lock_hold_ms;
        self.metrics.runtime_lock_hold_max_ms = self
            .metrics
            .runtime_lock_hold_max_ms
            .max(token_runtime_lock_hold_ms);
        self.metrics.runtime_lock_acquires += 1;
        self.metrics.batch_size_max = self.metrics.batch_size_max.max(batch_outcome.batch_size);
        self.metrics.batch_wait_ms += batch_outcome.batch_wait_ms;
        let output = batch_outcome.output;
        let stage0_compute_ms = stage0_timer.elapsed_ms();
        self.metrics.stage0_compute_ms += stage0_compute_ms;
        let forwarded = forwarded_stage_message_view_timed(
            self.request.config,
            message,
            &output,
            self.request.activation_width,
        )
        .map_err(openai_backend_error)?;
        self.metrics.forward_activation_encode_ms += forwarded.activation_encode_ms;
        self.metrics.output_activation_bytes = self
            .metrics
            .output_activation_bytes
            .saturating_add(output.payload.len());
        self.metrics.forward_activation_bytes = self
            .metrics
            .forward_activation_bytes
            .saturating_add(forwarded.activation.len());
        self.request
            .record_forwarded_features(false, forwarded.dflash_feature_bytes);
        let write_timer = PhaseTimer::start();
        crate::frontend::backend::write_downstream_or_emit_forward_error(
            &self.backend.telemetry,
            self.request.config,
            self.request.ids,
            write_timer.start_unix_nanos,
            || {
                write_stage_message_view_conditioned(
                    &mut *self.downstream,
                    &forwarded.as_write_view(),
                    self.request.downstream_wire_condition,
                )
            },
        )
        .map_err(openai_io_error)?;
        let forward_write_ms = write_timer.elapsed_ms();
        self.metrics.forward_write_ms += forward_write_ms;
        let wait_timer = PhaseTimer::start();
        let reply = crate::frontend::embedded_execution::receive_embedded_stage_reply(
            self.downstream,
            self.request.prediction_return.as_ref(),
            WireReplyKind::PredictedToken,
            self.request.cancellation,
        )?;
        self.request.observe_reply_stats(&reply.stats);
        let downstream_wait_ms = wait_timer.elapsed_ms();
        self.metrics.downstream_wait_ms += downstream_wait_ms;
        Ok(SerialReply {
            reply,
            observation: SerialObservation {
                stage0_compute_ms,
                runtime_lock_wait_ms: token_runtime_lock_wait_ms,
                runtime_lock_hold_ms: token_runtime_lock_hold_ms,
                batch_size: batch_outcome.batch_size,
                batch_wait_ms: batch_outcome.batch_wait_ms,
                output_activation_bytes: output.payload.len(),
                forward_activation_bytes: forwarded.activation.len(),
                activation_encode_ms: forwarded.activation_encode_ms,
                forward_write_ms,
                downstream_wait_ms,
            },
            uses_context_sideband,
        })
    }

    fn record_serial_checkpoint(
        &self,
        decode_step: u32,
        uses_context_sideband: bool,
        predicted: i32,
    ) -> InferenceResult<()> {
        let records_replay_checkpoint = uses_context_sideband && self.tokens.context.len() > 1;
        let records_full_prompt_checkpoint = decode_step == 0
            && uses_context_sideband
            && self.tokens.context.len() == self.request.prompt_token_ids.len();
        if records_replay_checkpoint
            && crate::frontend::prefix_cache::request_allows_exact_replay(self.request)
        {
            self.backend.record_embedded_stage0_replay_checkpoint(
                crate::frontend::prefix_cache::EmbeddedReplayCheckpointRecord {
                    session_id: self.session_key,
                    ids: self.request.ids,
                    prompt_token_ids: self.request.prompt_token_ids,
                    checkpoint_token_ids: &self.tokens.context,
                    predicted_tokens: &self.tokens.exact_replay,
                    predicted,
                    sampling: self.request.sampling,
                    chat_sampling_metadata: self.request.chat_sampling_metadata,
                },
            )?;
        } else if records_full_prompt_checkpoint {
            self.backend
                .record_embedded_stage0_full_prompt_first_token(
                    self.session_key,
                    self.request.ids,
                    self.request.prompt_token_ids,
                    predicted,
                    self.request.sampling,
                    self.request.chat_sampling_metadata,
                )?;
        }
        Ok(())
    }

    fn observe_serial_prediction(
        &mut self,
        reply: &StageReply,
        downstream_wait_ms: f64,
    ) -> (NativeMtpVerification, bool) {
        self.tokens.current = reply.predicted;
        let suppress_cooldown_draft_broad = self.native.options.suppress_cooldown_drafts
            && self.native.reject_cooldown_remaining > 0;
        let suppress_cooldown_draft_limited = self.native.reject_cooldown_remaining > 0
            && self.native.suppress_cooldown_drafts_remaining > 0;
        let suppress_cooldown_draft =
            suppress_cooldown_draft_broad || suppress_cooldown_draft_limited;
        let native_mtp_draft = if suppress_cooldown_draft {
            None
        } else {
            reply
                .native_mtp_draft
                .clone()
                .map(NativeMtpDraft::from_stage_draft)
        };
        if suppress_cooldown_draft {
            self.native.verifier.clear_pending_draft();
            self.native.counters.observe_suppressed_cooldown_draft();
            self.native.suppress_cooldown_drafts_remaining = self
                .native
                .suppress_cooldown_drafts_remaining
                .saturating_sub(1);
        }
        let native_mtp_decision = self.native.verifier.observe_target_token(
            self.tokens.current,
            ms_to_us(downstream_wait_ms),
            native_mtp_draft,
            if self.native.counters.verify_window_verification_count() == 0 {
                NativeMtpDraftOrigin::InitialSerial
            } else {
                NativeMtpDraftOrigin::SerialAfterGap
            },
        );
        self.native.reject_cooldown_remaining =
            self.native.reject_cooldown_remaining.saturating_sub(1);
        (native_mtp_decision, suppress_cooldown_draft)
    }

    fn emit_serial_progress(
        &self,
        decode_step: u32,
        observation: &SerialObservation,
        native_mtp_decision: NativeMtpVerification,
        suppress_cooldown_draft: bool,
        token_timer: PhaseTimer,
    ) {
        if self.backend.telemetry.is_debug_enabled() {
            let mut token_attrs = self.backend.openai_attrs(self.request.ids);
            token_attrs.insert("llama_stage.decode_step".to_string(), json!(decode_step));
            token_attrs.insert(
                "llama_stage.decode_token_phase".to_string(),
                json!(decode_token_phase(decode_step)),
            );
            token_attrs.insert(
                "llama_stage.stage0_compute_ms".to_string(),
                json!(observation.stage0_compute_ms),
            );
            token_attrs.insert(
                "llama_stage.runtime_lock_wait_ms".to_string(),
                json!(observation.runtime_lock_wait_ms),
            );
            token_attrs.insert(
                "llama_stage.runtime_lock_hold_ms".to_string(),
                json!(observation.runtime_lock_hold_ms),
            );
            token_attrs.insert(
                "llama_stage.decode_batch_size".to_string(),
                json!(observation.batch_size),
            );
            token_attrs.insert(
                "llama_stage.decode_batch_wait_ms".to_string(),
                json!(observation.batch_wait_ms),
            );
            token_attrs.insert(
                "llama_stage.output_activation_bytes".to_string(),
                json!(observation.output_activation_bytes),
            );
            token_attrs.insert(
                "llama_stage.forward_activation_bytes".to_string(),
                json!(observation.forward_activation_bytes),
            );
            token_attrs.insert(
                "llama_stage.activation_encode_ms".to_string(),
                json!(observation.activation_encode_ms),
            );
            token_attrs.insert(
                "llama_stage.forward_write_ms".to_string(),
                json!(observation.forward_write_ms),
            );
            token_attrs.insert(
                "llama_stage.downstream_wait_ms".to_string(),
                json!(observation.downstream_wait_ms),
            );
            token_attrs.insert(
                "llama_stage.predicted_token".to_string(),
                json!(self.tokens.current),
            );
            token_attrs.insert("llama_stage.message_kind".to_string(), json!("DecodeEmbd"));
            token_attrs.insert(
                "llama_stage.native_mtp.verification".to_string(),
                json!(native_mtp_decision.label()),
            );
            token_attrs.insert(
                "llama_stage.native_mtp.suppress_cooldown_drafts".to_string(),
                json!(self.native.options.suppress_cooldown_drafts),
            );
            token_attrs.insert(
                "llama_stage.native_mtp.suppress_cooldown_draft_limit".to_string(),
                json!(self.native.options.suppress_cooldown_draft_limit),
            );
            token_attrs.insert(
                "llama_stage.native_mtp.cooldown_draft_suppressed".to_string(),
                json!(suppress_cooldown_draft),
            );
            self.backend
                .emit_openai_phase("stage.openai_decode_token", token_timer, token_attrs);
        }
    }
}
