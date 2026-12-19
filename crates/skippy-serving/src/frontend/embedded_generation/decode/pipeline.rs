//! Seed, dispatch and retire optimistic verify windows on the shared stream.

use super::*;

type PipelineSeed = (NativeMtpHybridProposal, Option<NativeMtpDraftOrigin>);

struct RetiredWindow {
    window: VerifyWindow,
    input_token_count: usize,
    proposal_tokens: Vec<i32>,
    native_mtp_token_count: usize,
    planned_advance_tokens: usize,
}

impl DraftDecode<'_> {
    fn refill_pipeline(
        &mut self,
        pipeline: &mut CompositeProposalPipeline,
        context_tokens: &[i32],
        sidecar: &NgramSidecarController,
        options: NativeMtpDecodeOptions,
        remaining: usize,
        fallback_enabled: bool,
    ) -> InferenceResult<usize> {
        let available_refill_tokens = options
            .ngram_max_proposal_tokens
            .min(remaining.saturating_sub(pipeline.optimistic_suffix().len()));
        let refill_budget = sidecar.refill_limit(available_refill_tokens);
        let mut appended = refill_pipeline_ngram_candidates(
            pipeline,
            context_tokens,
            &mut self.ngram_proposer,
            refill_budget,
        )?;
        if appended == 0
            && !pipeline.has_remaining_candidates()
            && fallback_enabled
            && refill_budget >= 2
            && self
                .runner
                .as_deref()
                .is_some_and(|draft| draft.window >= 2)
        {
            let fallback_timer = PhaseTimer::start();
            let draft = self
                .runner
                .as_deref_mut()
                .expect("fallback requires a draft guard");
            let mut sequence = context_tokens.to_vec();
            sequence.extend_from_slice(pipeline.optimistic_suffix());
            if let Some(&last) = sequence.last() {
                draft
                    .sync_to_context(&sequence)
                    .map_err(openai_backend_error)?;
                let budget = draft_fallback_budget(
                    options.ngram_max_proposal_tokens,
                    draft.window,
                    refill_budget,
                )
                .expect("fallback guards require a two-token budget");
                let draft_tokens = draft.propose(last, budget).map_err(openai_backend_error)?;
                self.stats.fallback_draft_proposals += 1;
                self.stats.fallback_draft_tokens += draft_tokens.len();
                self.stats.fallback_draft_ms += fallback_timer.elapsed_ms();
                appended = pipeline.append_ngram_candidates(&draft_tokens);
            }
        }
        Ok(appended)
    }
}

impl DecodeLoop<'_, '_> {
    pub(super) fn maybe_seed_pipeline(
        &mut self,
        native_mtp_remaining: usize,
    ) -> InferenceResult<Option<PipelineSeed>> {
        if !self.pipeline.enabled
            || self.pipeline.proposal.is_some()
            || !can_seed_pipeline(&self.pipeline.windows)
        {
            return Ok(None);
        }
        let pending = (self.request.native_mtp_enabled
            && self.native.reject_cooldown_remaining == 0)
            .then(|| self.native.verifier.take_pending_draft())
            .flatten();
        let native_mtp_origin = pending.as_ref().map(|draft| draft.origin);
        let native_mtp_tokens = pending
            .as_ref()
            .map(|draft| {
                draft
                    .tokens
                    .iter()
                    .copied()
                    .take(self.native.options.max_draft_tokens)
                    .take(native_mtp_remaining.saturating_sub(1))
                    .collect::<Vec<_>>()
            })
            .unwrap_or_default();
        let native_mtp_tokens = if native_mtp_tokens.len() >= self.native.options.min_draft_tokens {
            native_mtp_tokens.as_slice()
        } else {
            &[]
        };
        let proposal = CompositeProposalProvider::from_options(self.native.options)
            .propose_with_ngram_extension(
                native_mtp_tokens,
                &self.tokens.context,
                native_mtp_remaining,
                self.native.ngram_sidecar.extension_limit(
                    native_mtp_tokens,
                    native_mtp_remaining.saturating_sub(native_mtp_tokens.len()),
                ),
                self.draft.ngram_proposer.as_mut(),
            )?;
        let proposal = self.pipeline_seed_fallback(proposal, native_mtp_remaining)?;
        if proposal.supports_positional_pipeline(self.pipeline.scheduler.depth())
            && self.native.ngram_sidecar.permit_pipeline_start()
            && self.pipeline.scheduler.supports_pipelining(
                proposal
                    .tokens()
                    .len()
                    .min(self.native.options.verify_window_max_tokens.max(1)),
            )
        {
            return Ok(Some((
                proposal,
                if native_mtp_tokens.is_empty() {
                    None
                } else {
                    native_mtp_origin
                },
            )));
        } else if let Some(pending) = pending {
            self.native.verifier.restore_pending_draft(pending);
        }
        Ok(None)
    }

    fn pipeline_seed_fallback(
        &mut self,
        proposal: NativeMtpHybridProposal,
        native_mtp_remaining: usize,
    ) -> InferenceResult<NativeMtpHybridProposal> {
        if proposal.tokens().len() < 2
            && self.pipeline.ngram_fallback_enabled
            && self.pipeline.enabled
            // A fallback proposal is only worth its draft decode
            // when at least two tokens still fit the remaining
            // window; below that, fall through to the serial path
            // rather than overshoot the budget by a token.
            && native_mtp_remaining >= 2
            && self.draft.runner.as_deref().is_some_and(|draft| draft.window >= 2)
        {
            let fallback_timer = PhaseTimer::start();
            let draft = self
                .draft
                .runner
                .as_deref_mut()
                .expect("fallback requires a draft guard");
            // Propose from the token sync_to_context left
            // unmaterialized rather than from `current`. The two
            // agree today, but only by an invariant maintained
            // across the whole decode loop; depending on it here
            // would make a slip silent KV corruption instead of
            // an error.
            debug_assert_eq!(self.tokens.context.last(), Some(&self.tokens.current));
            let Some(&propose_from) = self.tokens.context.last() else {
                return Err(openai_backend_error(anyhow::anyhow!(
                    "draft fallback requires a non-empty context"
                )));
            };
            draft
                .sync_to_context(&self.tokens.context)
                .map_err(openai_backend_error)?;
            // The floor must not lift the budget back over the
            // remaining window, so it is applied before the cap.
            let budget = draft_fallback_budget(
                self.native.options.ngram_max_proposal_tokens,
                draft.window,
                native_mtp_remaining,
            )
            .expect("fallback guards require a two-token budget");
            let draft_tokens = draft
                .propose(propose_from, budget)
                .map_err(openai_backend_error)?;
            self.draft.stats.fallback_draft_proposals += 1;
            self.draft.stats.fallback_draft_tokens += draft_tokens.len();
            self.draft.stats.fallback_draft_ms += fallback_timer.elapsed_ms();
            Ok(NativeMtpHybridProposal::from_parts(draft_tokens, 0, true))
        } else {
            Ok(proposal)
        }
    }

    pub(super) fn start_pipeline(&mut self, seed: Option<PipelineSeed>) -> InferenceResult<()> {
        if let Some((proposal, origin)) = seed {
            if self.pipeline.forwarder.is_none() {
                self.pipeline.forwarder = Some(
                    AsyncForwarder::new(
                        &*self.downstream,
                        self.request.config.downstream.clone(),
                        self.backend.telemetry.clone(),
                        self.pipeline.scheduler.depth(),
                    )
                    .map_err(openai_backend_error)?,
                );
            }
            self.pipeline.epoch =
                self.pipeline.epoch.checked_add(1).ok_or_else(|| {
                    InferenceError::backend("verify window pipeline epoch overflow")
                })?;
            self.pipeline.boundary_prediction = None;
            self.pipeline.proposal = Some(CompositeProposalPipeline::new(proposal, origin));
        }
        Ok(())
    }

    pub(super) fn queue_pipeline_windows(&mut self, remaining: usize) -> InferenceResult<()> {
        let Some(pipeline) = self.pipeline.proposal.as_mut() else {
            return Ok(());
        };
        let pipeline_in_flight_limit = self.pipeline.scheduler.depth();
        let chunk_width = speculative_policy::pipeline_chunk_width(
            self.native.options.verify_window_max_tokens,
            self.draft.speculative.draft_split_probability,
            self.tokens
                .decoded
                .saturating_add(usize::try_from(self.pipeline.epoch).unwrap_or(usize::MAX)),
        );
        while self.pipeline.scheduler.has_capacity()
            && self.pipeline.scheduler.in_flight_len() < pipeline_in_flight_limit
            && self.tokens.decoded + queued_active_tokens(&self.pipeline.windows)
                < self.request.max_tokens as usize
            // A window may need one budget token for its
            // epoch-start boundary on top of the proposals,
            // so wait for a retirement rather than plan a
            // chunk the budget cannot fit.
            && (self.pipeline.scheduler.in_flight_len() == 0
                || self.pipeline.scheduler.admissible_window_tokens() > 1)
        {
            if pipeline.candidate_len() < chunk_width {
                let appended = self.draft.refill_pipeline(
                    pipeline,
                    &self.tokens.context,
                    &self.native.ngram_sidecar,
                    self.native.options,
                    remaining,
                    self.pipeline.ngram_fallback_enabled,
                )?;
                self.pipeline.scheduler.record_horizon_refill(appended);
            }
            if !pipeline.has_remaining_candidates() {
                break;
            }
            let budget_chunk_width = chunk_width
                .min(
                    self.pipeline
                        .scheduler
                        .admissible_window_tokens()
                        .saturating_sub(1),
                )
                .max(1);
            let Some(planned) = pipeline.next_chunk(budget_chunk_width) else {
                break;
            };
            let proposal_tokens = planned.proposal_tokens().to_vec();
            let native_mtp_token_count = planned.native_mtp_token_count();
            let starts_epoch = planned.starts_epoch();
            let offset = queued_active_tokens(&self.pipeline.windows);
            let layout = pipelined_window_layout(
                self.prefill_token_count,
                self.tokens.decoded,
                offset,
                starts_epoch,
                self.tokens.current,
                &proposal_tokens,
            );
            let window = self.pipeline.scheduler.open(
                layout.pos_start,
                layout.decode_step,
                layout.input_tokens.len(),
            )?;
            let input_tokens = layout.input_tokens;
            let mut message = embedded_verify_window_message(VerifyWindowMessageArgs {
                window_id: window.id,
                request_id: self.request.ids.request_id,
                session_id: self.request.ids.session_id,
                prompt_token_count: self.request.prompt_token_ids.len(),
                pos_start: window.base_position,
                decode_step: window.decode_step,
                tokens: &input_tokens,
                sampling: self.wire_sampling.clone(),
                native_mtp_draft_tokens: self.request.native_mtp_draft_tokens(),
                request_class: self.request.ids.request_class(),
            })?;
            message.state.set_split_dflash(self.request.split_dflash());
            let dispatched = self.backend.dispatch_embedded_stage_message(
                self.request,
                self.downstream,
                self.session_key,
                &message,
                &input_tokens,
                self.pipeline.forwarder.as_mut(),
            )?;
            self.pipeline.windows.push_back(PipelinedCompositeWindow {
                epoch: self.pipeline.epoch,
                stale: false,
                starts_epoch,
                window,
                input_tokens,
                proposal_tokens,
                native_mtp_token_count,
                planned_advance_tokens: planned.advance_tokens(),
                dispatched,
            });
        }
        Ok(())
    }

    pub(super) fn complete_pipeline_window(
        &mut self,
        window: PipelinedCompositeWindow,
        token_timer: PhaseTimer,
        on_token: &mut impl FnMut(i32) -> InferenceResult<TokenControl>,
    ) -> InferenceResult<TokenControl> {
        let starts_epoch = window.starts_epoch;
        let proposal_count = window.proposal_tokens.len();
        let completion_timer = PhaseTimer::start();
        let verify = self.backend.complete_dispatched_stage_message_direct(
            self.request,
            self.downstream,
            window.dispatched,
            WireReplyKind::PredictedTokens,
        )?;
        let completed = self
            .pipeline
            .scheduler
            .complete_next(verify.reply.window.window_id)?;
        if completed != window.window {
            return Err(InferenceError::backend(
                "verify window scheduler lost FIFO state",
            ));
        }
        if window.stale {
            self.pipeline.scheduler.record_stale_execution(
                completion_timer.elapsed_ms(),
                verify.stats.stage0_compute_ms,
                verify.stats.forward_write_ms,
                verify.stats.downstream_wait_ms,
                verify.elapsed_ms,
            );
            self.metrics.observe_verify(&verify.stats);
            return Ok(TokenControl::Continue);
        }
        if window.epoch != self.pipeline.epoch || self.pipeline.proposal.is_none() {
            return Err(InferenceError::backend(
                "active verify window has no matching proposal epoch",
            ));
        }
        let target_predictions = compose_target_predictions(
            starts_epoch,
            proposal_count,
            self.pipeline.boundary_prediction,
            &verify.reply.predicted_tokens,
        )?;
        let retired = RetiredWindow {
            window: window.window,
            input_token_count: window.input_tokens.len(),
            proposal_tokens: window.proposal_tokens,
            native_mtp_token_count: window.native_mtp_token_count,
            planned_advance_tokens: window.planned_advance_tokens,
        };
        self.apply_pipeline_predictions(retired, verify, target_predictions, token_timer, on_token)
    }

    fn apply_pipeline_predictions(
        &mut self,
        window: RetiredWindow,
        verify: EmbeddedStageExecution,
        target_predictions: Vec<i32>,
        token_timer: PhaseTimer,
        on_token: &mut impl FnMut(i32) -> InferenceResult<TokenControl>,
    ) -> InferenceResult<TokenControl> {
        let native_mtp_verify_decision = classify_native_mtp_verify_window(
            &window.proposal_tokens,
            &target_predictions,
            self.tokens.decoded,
            self.request.max_tokens as usize,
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
        let acceptance = speculative_policy::pipeline_acceptance_policy(
            native_mtp_verify_decision.accepted_proposal_tokens,
            window.proposal_tokens.len(),
            native_mtp_verify_decision.rejected,
            self.draft.speculative.draft_acceptance_threshold,
        );
        if window.native_mtp_token_count > 0 {
            let pipeline = self.pipeline.proposal.as_ref().expect("pipeline retained");
            let span = self.native.verifier.observe_taken_draft_span(
                &window.proposal_tokens[..window.native_mtp_token_count],
                &target_predictions,
                ms_to_us(verify.elapsed_ms),
            );
            for index in 0..span.accepted_count + usize::from(span.rejected) {
                self.native.counters.observe_verify_window_verification(
                    pipeline.origin().expect("native MTP candidate has origin"),
                    index < span.accepted_count,
                );
            }
        }
        observe_primary_verify(
            &mut self.draft.stats,
            &verify,
            window.proposal_tokens.len(),
            window.input_token_count,
        );
        self.metrics.observe_verify(&verify.stats);
        self.observe_pipeline_acceptance(&window, &verify, acceptance);
        let pipeline_continues = acceptance.fully_accepted;
        let reached_stop = self.commit_pipeline_predictions(
            &window,
            &target_predictions,
            native_mtp_verify_decision,
            acceptance,
            on_token,
        )?;
        self.advance_pipeline_epoch(
            &window,
            &target_predictions,
            pipeline_continues,
            reached_stop,
            native_mtp_verify_decision.rejected,
        )?;
        if reached_stop {
            return Ok(TokenControl::Stop);
        }
        self.retain_pipeline_next_draft(pipeline_continues);
        self.emit_pipeline_progress(window.window.id, pipeline_continues, token_timer);
        Ok(TokenControl::Continue)
    }

    fn observe_pipeline_acceptance(
        &mut self,
        window: &RetiredWindow,
        verify: &EmbeddedStageExecution,
        acceptance: speculative_policy::PipelineAcceptancePolicy,
    ) {
        let fully_accepted_window = acceptance.fully_accepted;
        let accepted_candidate_tokens = acceptance.accepted_candidate_tokens;
        if fully_accepted_window {
            self.draft.stats.accepted_tokens += accepted_candidate_tokens;
            self.draft.stats.full_accept_windows += 1;
            let pipeline = self.pipeline.proposal.as_mut().expect("pipeline retained");
            pipeline.set_next_draft(
                self.request.native_mtp_enabled,
                verify
                    .reply
                    .native_mtp_draft
                    .clone()
                    .map(NativeMtpDraft::from_stage_draft),
            );
        } else {
            self.draft.stats.rejected_tokens += window
                .proposal_tokens
                .len()
                .saturating_sub(accepted_candidate_tokens)
                .max(1);
            self.draft.stats.rejected_windows += 1;
            if accepted_candidate_tokens + 1 < window.proposal_tokens.len() {
                self.draft.stats.early_reject_windows += 1;
            }
            self.draft.stats.first_reject_position_sum += accepted_candidate_tokens + 1;
        }
        self.pipeline
            .proposal
            .as_mut()
            .expect("pipeline retained")
            .observe_accepted(accepted_candidate_tokens);
    }

    fn commit_pipeline_predictions(
        &mut self,
        window: &RetiredWindow,
        target_predictions: &[i32],
        native_mtp_verify_decision: NativeMtpVerifyWindowDecision,
        acceptance: speculative_policy::PipelineAcceptancePolicy,
        on_token: &mut impl FnMut(i32) -> InferenceResult<TokenControl>,
    ) -> InferenceResult<bool> {
        let fully_accepted_window = acceptance.fully_accepted;
        let later_active_window = self
            .pipeline
            .windows
            .iter()
            .any(|queued| queued.epoch == self.pipeline.epoch && !queued.stale);
        let undispatched_candidates = self
            .pipeline
            .proposal
            .as_ref()
            .is_some_and(CompositeProposalPipeline::has_remaining_candidates);
        let commit_count = speculative_policy::pipeline_commit_count(
            window.planned_advance_tokens,
            native_mtp_verify_decision.commit_count,
            acceptance.threshold_met,
            fully_accepted_window,
            later_active_window || undispatched_candidates,
        );
        if verify_checkpoint_no_longer_needed(commit_count, window.input_token_count) {
            self.backend.retire_verify_window(
                self.request,
                self.downstream,
                self.pipeline.forwarder.as_mut(),
                self.session_key,
                VerifyRetirement {
                    request_id: self.request.ids.request_id,
                    session_id: self.request.ids.session_id,
                    token_start: window.window.base_position,
                    token_count: window.input_token_count,
                },
            )?;
        }
        let mut reached_stop = false;
        for token in target_predictions.iter().copied().take(commit_count) {
            self.tokens.current = token;
            self.tokens.decoded += 1;
            self.tokens.exact_replay.push(self.tokens.current);
            self.tokens.context.push(self.tokens.current);
            if on_token(self.tokens.current)? == TokenControl::Stop
                || self.tokens.decoded >= self.request.max_tokens as usize
            {
                reached_stop = true;
                break;
            }
        }
        Ok(reached_stop)
    }

    fn advance_pipeline_epoch(
        &mut self,
        window: &RetiredWindow,
        target_predictions: &[i32],
        pipeline_continues: bool,
        reached_stop: bool,
        rejected: bool,
    ) -> InferenceResult<()> {
        if !pipeline_continues || reached_stop {
            self.pipeline.boundary_prediction = None;
            let stale_count = mark_epoch_stale(&mut self.pipeline.windows, self.pipeline.epoch);
            self.pipeline.scheduler.mark_recovery_epoch(stale_count);
            if self.pipeline.scheduler.is_runahead()
                && let Some((min_id, max_id)) =
                    stale_window_id_range(&self.pipeline.windows, self.pipeline.epoch)
            {
                self.backend.discard_stale_windows(
                    self.request,
                    self.downstream,
                    self.pipeline.forwarder.as_mut(),
                    StaleWindowDiscard {
                        request_id: self.request.ids.request_id,
                        session_id: self.request.ids.session_id,
                        min_window_id: min_id,
                        max_window_id: max_id,
                    },
                )?;
            }
            let pipeline = self.pipeline.proposal.take().expect("pipeline retained");
            if self
                .native
                .ngram_sidecar
                .observe_tail_outcome(pipeline.proposal(), pipeline.accepted_tokens())
            {
                self.native.counters.observe_ngram_tail_rejection();
            }
            self.native
                .counters
                .observe_hybrid_proposal(pipeline.proposal(), pipeline.accepted_tokens());
            self.native.verifier.clear_pending_draft();
            if rejected
                && pipeline
                    .proposal()
                    .native_mtp_prefix_rejected(pipeline.accepted_tokens())
                && self.native.options.reject_cooldown_tokens > 0
            {
                self.native.reject_cooldown_remaining = self.native.options.reject_cooldown_tokens;
                self.native.suppress_cooldown_drafts_remaining =
                    self.native.options.suppress_cooldown_draft_limit;
            }
        } else {
            self.pipeline.boundary_prediction = target_predictions
                .get(window.proposal_tokens.len())
                .copied();
        }
        Ok(())
    }

    fn retain_pipeline_next_draft(&mut self, pipeline_continues: bool) {
        if pipeline_continues
            && can_seed_pipeline(&self.pipeline.windows)
            && self
                .pipeline
                .proposal
                .as_ref()
                .is_some_and(|pipeline| !pipeline.has_remaining_candidates())
        {
            let mut pipeline = self.pipeline.proposal.take().expect("pipeline retained");
            let next_draft_available = pipeline.next_draft().is_some();
            self.native
                .ngram_sidecar
                .observe_tail_outcome(pipeline.proposal(), pipeline.accepted_tokens());
            self.native
                .counters
                .observe_hybrid_proposal(pipeline.proposal(), pipeline.accepted_tokens());
            self.native
                .counters
                .observe_verify_next_draft(next_draft_available, next_draft_available);
            if let Some(next_draft) = pipeline.take_next_draft() {
                self.native
                    .verifier
                    .observe_next_draft(Some(next_draft), NativeMtpDraftOrigin::VerifyNext);
            }
        }
    }

    fn emit_pipeline_progress(
        &self,
        window_id: i32,
        pipeline_continues: bool,
        token_timer: PhaseTimer,
    ) {
        if self.backend.telemetry.is_debug_enabled() {
            let mut attrs = self.backend.openai_attrs(self.request.ids);
            attrs.insert(
                "llama_stage.message_kind".to_string(),
                json!("VerifyWindow"),
            );
            attrs.insert(
                "llama_stage.spec.proposal_source".to_string(),
                json!("composite_mtp_ngram"),
            );
            attrs.insert("llama_stage.verify_window_id".to_string(), json!(window_id));
            attrs.insert(
                "llama_stage.verify_window.accepted".to_string(),
                json!(pipeline_continues),
            );
            attrs.insert(
                "llama_stage.verify_window.in_flight_after".to_string(),
                json!(self.pipeline.scheduler.in_flight_len()),
            );
            attrs.insert(
                "llama_stage.verify_window.stale_discarded".to_string(),
                json!(self.pipeline.scheduler.stale_discard_count()),
            );
            self.backend
                .emit_openai_phase("stage.openai_decode_verify_window", token_timer, attrs);
        }
    }

    pub(super) fn drain_pipeline(&mut self) -> InferenceResult<()> {
        if !self.pipeline.windows.is_empty() {
            let stale_count = mark_epoch_stale(&mut self.pipeline.windows, self.pipeline.epoch);
            self.pipeline.scheduler.mark_stale(stale_count);
            if self.pipeline.scheduler.is_runahead()
                && let Some((min_id, max_id)) =
                    stale_window_id_range(&self.pipeline.windows, self.pipeline.epoch)
            {
                self.backend.discard_stale_windows(
                    self.request,
                    self.downstream,
                    self.pipeline.forwarder.as_mut(),
                    StaleWindowDiscard {
                        request_id: self.request.ids.request_id,
                        session_id: self.request.ids.session_id,
                        min_window_id: min_id,
                        max_window_id: max_id,
                    },
                )?;
                // Teardown discard: the request is ending and the lane
                // goes back for reuse, so the discard must be fully on
                // the wire before anything else writes to this socket.
                // The mid-generation discard above deliberately does not
                // wait, because everything behind it is queued on the
                // same forwarder and stays ordered.
                if let Some(forwarder) = self.pipeline.forwarder.as_mut() {
                    forwarder.flush().map_err(openai_backend_error)?;
                }
            }
            while let Some(stale) = self.pipeline.windows.pop_front() {
                let stale_drain_timer = PhaseTimer::start();
                let stale_reply = self.backend.complete_dispatched_stage_message_direct(
                    self.request,
                    self.downstream,
                    stale.dispatched,
                    WireReplyKind::PredictedTokens,
                )?;
                self.pipeline
                    .scheduler
                    .complete_next(stale_reply.reply.window.window_id)?;
                self.pipeline.scheduler.record_stale_execution(
                    stale_drain_timer.elapsed_ms(),
                    stale_reply.stats.stage0_compute_ms,
                    stale_reply.stats.forward_write_ms,
                    stale_reply.stats.downstream_wait_ms,
                    stale_reply.elapsed_ms,
                );
                self.metrics.observe_verify(&stale_reply.stats);
            }
        }
        Ok(())
    }
}
