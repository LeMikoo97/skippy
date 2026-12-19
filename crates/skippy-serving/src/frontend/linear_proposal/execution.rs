use std::num::NonZeroUsize;
use std::time::Instant;

use skippy_inference_api::{InferenceError, InferenceResult};
use skippy_runtime::{NextOffPrimaryPrepare, PiggybackedOffPrimaryDraft, SamplingConfig};

use crate::frontend::iteration_scheduler::shared_verification::{
    ResolvedPendingProjection, SpeculativeSessionChannel, VerifyBatchShare,
};
use crate::frontend::iteration_scheduler::{ConsumedWaveLease, OffPrimaryWaveLease};
use crate::frontend::{
    LinearProposalDisposition, NativeMtpVerifyWindowDecision, StageOpenAiBackend, TokenControl,
    classify_native_mtp_verify_window, openai_backend_error,
};

use super::{LinearProposalReceipt, QueriedLinearProposal};

/// Internal per-window verify/commit payload produced under `&mut RuntimeState`.
pub(crate) struct LinearProposalVerifyValue {
    verify_inputs_len: usize,
    predictions: Vec<i32>,
    decision: NativeMtpVerifyWindowDecision,
    position_after_verification: u64,
    folded_canonical: Option<u64>,
    is_dense: bool,
    verify_share_us: u64,
    head_project_us: u64,
    own_finish_us: u64,
    overlap_waves: Option<NonZeroUsize>,
    piggybacked_off_primary: Option<(PiggybackedOffPrimaryDraft, OffPrimaryWaveLease)>,
}

/// A verified, committed, and repaired linear proposal span.
pub(crate) struct LinearProposalExecution {
    pub(crate) decision: NativeMtpVerifyWindowDecision,
    pub(crate) predictions: Vec<i32>,
    pub(crate) committed_tokens: Vec<i32>,
    pub(crate) reached_stop: bool,
    pub(crate) position_after_verification: u64,
    pub(crate) canonical_position: u64,
    pub(crate) verification_elapsed_us: u64,
    pub(crate) repair_elapsed_us: u64,
    pub(crate) runtime_lock_wait_us: u64,
    pub(crate) runtime_lock_hold_us: u64,
    pub(crate) verify_share_us: u64,
    pub(crate) head_project_us: u64,
    pub(crate) coalesce_wait_us: u64,
    pub(crate) finish_repair_us: u64,
    pub(crate) overlap_waves: Option<NonZeroUsize>,
    pub(crate) piggybacked_off_primary: Option<(PiggybackedOffPrimaryDraft, OffPrimaryWaveLease)>,
    pub(crate) runtime_lock_acquires: usize,
}

/// Verifier and callback stop contract for a speculative verify window.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct VerifyStopContract {
    pub(crate) stop_on_eog: bool,
    pub(crate) can_stop_on_non_eog: bool,
}

impl VerifyStopContract {
    #[cfg(test)]
    pub(crate) const fn conservative_for(sampling: &SamplingConfig) -> Self {
        Self {
            stop_on_eog: !sampling.ignore_eos,
            can_stop_on_non_eog: true,
        }
    }

    pub(crate) const fn stops_on_eog(self) -> bool {
        self.stop_on_eog
    }

    pub(crate) const fn allows_folded_recurrent_trim(self) -> bool {
        !self.can_stop_on_non_eog
    }
}

#[derive(Clone, Copy)]
pub(crate) struct LinearProposalExecutionParams<'a> {
    pub(crate) request_id: u64,
    pub(crate) request_session_id: u64,
    pub(crate) session_id: &'a str,
    pub(crate) current: i32,
    pub(crate) base_position: u64,
    pub(crate) generated_len: usize,
    pub(crate) max_new_tokens: usize,
    pub(crate) sampling: &'a SamplingConfig,
    pub(crate) chat_sampling_metadata: Option<&'a str>,
    pub(crate) prompt_token_count: usize,
    pub(crate) stop_contract: VerifyStopContract,
}

#[derive(Default)]
struct LinearProposalRepairTiming {
    elapsed_us: u64,
    runtime_lock_wait_us: u64,
    runtime_lock_hold_us: u64,
    runtime_lock_acquires: usize,
}

struct FinishLinearProposalContext {
    session_id: String,
    base_position: u64,
    generated_len: usize,
    max_new_tokens: usize,
    sampling: SamplingConfig,
    chat_sampling_metadata: Option<String>,
    prompt_token_count: usize,
    stop_contract: VerifyStopContract,
    next_prepare: NextOffPrimaryPrepare,
}

struct LinearProposalDispatch {
    session_id: String,
    sampling: Option<SamplingConfig>,
    base_position: u64,
    input: VerificationInput,
}

struct LinearProposalPostRepair<'a> {
    params: &'a LinearProposalExecutionParams<'a>,
    verify_inputs_len: usize,
    predictions_len: usize,
    position_after_verification: u64,
    canonical_position: u64,
    folded_canonical: Option<u64>,
    is_dense: bool,
}

fn fold_or_trim_verified_session(
    ctx: &FinishLinearProposalContext,
    runtime: &mut crate::runtime_state::RuntimeState,
    verify_inputs_len: usize,
    predictions_len: usize,
    position_after_verification: u64,
    expected_canonical: u64,
) -> InferenceResult<u64> {
    let sampler_history_position = ctx
        .base_position
        .saturating_add(u64::try_from(predictions_len).unwrap_or(u64::MAX));
    if expected_canonical >= position_after_verification {
        runtime
            .retire_verify_checkpoint(&ctx.session_id, ctx.base_position, verify_inputs_len as u64)
            .map_err(openai_backend_error)?;
        return Ok(expected_canonical);
    }
    if let Err(error) = runtime.trim_session(&ctx.session_id, expected_canonical) {
        let _ = runtime.drop_session_timed(&ctx.session_id);
        return Err(InferenceError::backend(format!(
            "linear proposal repair failed and the session was retired: {error:#}"
        )));
    }
    if let Some(metadata) = ctx
        .chat_sampling_metadata
        .as_deref()
        .filter(|_| trim_resets_sampler(expected_canonical, sampler_history_position))
    {
        runtime
            .configure_chat_sampling(
                &ctx.session_id,
                metadata,
                u64::try_from(ctx.prompt_token_count).unwrap_or(u64::MAX),
                ctx.sampling.enabled.then_some(&ctx.sampling),
            )
            .map_err(openai_backend_error)?;
    }
    let repaired_position = runtime
        .session_token_count(&ctx.session_id)
        .ok_or_else(|| InferenceError::backend("repaired linear proposal session disappeared"))?;
    if repaired_position != expected_canonical {
        let _ = runtime.drop_session_timed(&ctx.session_id);
        return Err(InferenceError::backend(format!(
            "linear proposal repair position mismatch: observed {repaired_position}, expected {expected_canonical}"
        )));
    }
    Ok(expected_canonical)
}

fn finish_linear_proposal_verification(
    ctx: &FinishLinearProposalContext,
    runtime: &mut crate::runtime_state::RuntimeState,
    proposal_tokens: Vec<i32>,
    predictions: Vec<i32>,
    share: VerifyBatchShare,
    wave_lease: Option<ConsumedWaveLease>,
) -> InferenceResult<LinearProposalVerifyValue> {
    let finish_started = Instant::now();
    let verify_inputs_len = proposal_tokens.len().saturating_add(1);
    let decision = classify_native_mtp_verify_window(
        &proposal_tokens,
        &predictions,
        ctx.generated_len,
        ctx.max_new_tokens,
        |token| {
            if !ctx.stop_contract.stops_on_eog() {
                return Ok(false);
            }
            runtime
                .model
                .token_is_eog(token)
                .map_err(openai_backend_error)
        },
    )?;
    let position_after_verification = runtime
        .session_token_count(&ctx.session_id)
        .ok_or_else(|| InferenceError::backend("linear proposal session disappeared"))?;
    let expected_position_after_verification = ctx
        .base_position
        .checked_add(
            u64::try_from(verify_inputs_len)
                .map_err(|_| InferenceError::backend("verification row count exceeds u64"))?,
        )
        .ok_or_else(|| InferenceError::backend("linear proposal position overflow"))?;
    let expected_canonical = ctx
        .base_position
        .checked_add(
            u64::try_from(decision.commit_count)
                .map_err(|_| InferenceError::backend("committed token count exceeds u64"))?,
        )
        .ok_or_else(|| InferenceError::backend("linear proposal canonical position overflow"))?;
    let is_dense = runtime
        .model
        .capability()
        .is_none_or(|cap| cap.state_kind == skippy_runtime::ModelStateKind::Dense);
    let can_fold = position_after_verification == expected_position_after_verification
        && (is_dense || ctx.stop_contract.allows_folded_recurrent_trim());
    let folded_canonical = if can_fold {
        Some(fold_or_trim_verified_session(
            ctx,
            runtime,
            verify_inputs_len,
            predictions.len(),
            position_after_verification,
            expected_canonical,
        )?)
    } else {
        None
    };
    let remaining_after = ctx
        .max_new_tokens
        .saturating_sub(ctx.generated_len.saturating_add(decision.commit_count));
    let next_draft_limit = match ctx.next_prepare {
        NextOffPrimaryPrepare::Skip => 0,
        NextOffPrimaryPrepare::Prepare { max_drafts } => {
            max_drafts.get().min(remaining_after.saturating_sub(1))
        }
    };
    let last_committed_is_eog = ctx.stop_contract.stops_on_eog()
        && decision.commit_count > 0
        && predictions
            .get(decision.commit_count - 1)
            .copied()
            .is_some_and(|token| runtime.model.token_is_eog(token).unwrap_or(false));
    let piggybacked_off_primary = if can_fold
        && ctx.stop_contract.allows_folded_recurrent_trim()
        && !last_committed_is_eog
        && next_draft_limit > 0
        && decision.commit_count > 0
        && let Some(lease) = wave_lease
        && let Some(&next_anchor) = predictions.get(decision.commit_count - 1)
    {
        match runtime.dflash_prepare_off_primary_propose_at(
            &ctx.session_id,
            next_anchor,
            expected_canonical,
            next_draft_limit,
        ) {
            Ok(Some(job)) => Some((
                PiggybackedOffPrimaryDraft {
                    anchor: next_anchor,
                    anchor_position: expected_canonical,
                    job,
                },
                lease.into_next_wave(),
            )),
            Ok(None) | Err(_) => None,
        }
    } else {
        None
    };
    let own_finish_us = elapsed_us(finish_started);
    Ok(LinearProposalVerifyValue {
        verify_inputs_len,
        predictions,
        decision,
        position_after_verification,
        folded_canonical,
        is_dense,
        verify_share_us: millis_to_micros(share.verify_share_ms),
        head_project_us: millis_to_micros(share.head_project_share_ms),
        own_finish_us,
        overlap_waves: share.overlap_waves,
        piggybacked_off_primary,
    })
}

enum VerificationInput {
    Ready {
        proposal_tokens: Vec<i32>,
        verify_inputs: Vec<i32>,
    },
    Pending(crate::frontend::iteration_scheduler::shared_verification::PendingDraftProjection),
}

struct LinearProposalRepairParams<'a> {
    session_id: &'a str,
    checkpoint_start: u64,
    checkpoint_count: usize,
    canonical_position: u64,
    position_after_verification: u64,
    /// Position the sampler's accepted history reached in verification: one
    /// row per returned prediction, since sampled verification stops at the
    /// first rejected row.
    sampler_history_position: u64,
    sampling: &'a SamplingConfig,
    chat_sampling_metadata: Option<&'a str>,
    prompt_token_count: usize,
}

impl StageOpenAiBackend {
    pub(crate) fn execute_local_linear_proposal(
        &self,
        params: LinearProposalExecutionParams<'_>,
        queried: QueriedLinearProposal,
        cancellation: Option<&skippy_inference_api::CancellationToken>,
        on_token: &mut (impl FnMut(i32) -> InferenceResult<TokenControl> + ?Sized),
    ) -> InferenceResult<Option<LinearProposalReceipt>> {
        ensure_request_active(cancellation)?;
        let proposal_token_count = queried.proposal.token_ids.len();
        let mut verify_inputs = Vec::with_capacity(proposal_token_count.saturating_add(1));
        verify_inputs.push(params.current);
        verify_inputs.extend_from_slice(&queried.proposal.token_ids);

        let Some(execution) = self.execute_local_linear_proposal_inner(
            params,
            &queried.proposal.token_ids,
            &verify_inputs,
            None,
            cancellation,
            on_token,
        )?
        else {
            return Ok(None);
        };
        let accepted_proposal_tokens = execution
            .decision
            .accepted_proposal_tokens
            .min(execution.committed_tokens.len());
        let disposition = linear_proposal_disposition(
            execution.decision,
            proposal_token_count,
            execution.committed_tokens.len(),
            execution.reached_stop,
        );
        if execution.committed_tokens.is_empty() {
            return Err(InferenceError::backend(
                "linear proposal committed no target token",
            ));
        }
        let correction_or_boundary_token = (disposition != LinearProposalDisposition::Stopped)
            .then(|| {
                execution
                    .committed_tokens
                    .last()
                    .copied()
                    .expect("checked non-empty committed tokens")
            });
        let generated_token_count = params
            .generated_len
            .checked_add(execution.committed_tokens.len())
            .ok_or_else(|| {
                InferenceError::backend("linear proposal generated-token count overflow")
            })?;
        let total_elapsed_us = elapsed_us(queried.operation_started);
        Ok(Some(LinearProposalReceipt {
            request_id: params.request_id,
            session_id: params.request_session_id,
            decision_id: queried.proposal.decision_id,
            disposition,
            proposal_token_count,
            verification_rows: verify_inputs.len(),
            accepted_proposal_tokens,
            generated_token_count,
            canonical_prediction_count: execution.committed_tokens.len(),
            committed_tokens: execution.committed_tokens.into_boxed_slice(),
            verification_row_predictions: execution.predictions.into_boxed_slice(),
            correction_or_boundary_token,
            base_position: params.base_position,
            position_after_verification: execution.position_after_verification,
            canonical_position: execution.canonical_position,
            trimmed_rows: usize::try_from(
                execution
                    .position_after_verification
                    .saturating_sub(execution.canonical_position),
            )
            .map_err(|_| InferenceError::backend("trimmed row count exceeds usize"))?,
            proposal_elapsed_us: queried.proposal_elapsed_us,
            verification_elapsed_us: execution.verification_elapsed_us,
            repair_elapsed_us: execution.repair_elapsed_us,
            total_elapsed_us,
            runtime_lock_wait_us: execution.runtime_lock_wait_us,
            runtime_lock_hold_us: execution.runtime_lock_hold_us,
            runtime_lock_acquires: execution.runtime_lock_acquires,
        }))
    }

    /// Verifies `[current] + proposal_tokens` in one target forward, emits the
    /// committed prefix, and trims or retires the speculative suffix. `None`
    /// means the session was not at `base_position` and nothing ran.
    pub(crate) fn execute_local_linear_proposal_inner(
        &self,
        params: LinearProposalExecutionParams<'_>,
        proposal_tokens: &[i32],
        verify_inputs: &[i32],
        verify_channel: Option<&SpeculativeSessionChannel<LinearProposalVerifyValue>>,
        cancellation: Option<&skippy_inference_api::CancellationToken>,
        on_token: &mut (impl FnMut(i32) -> InferenceResult<TokenControl> + ?Sized),
    ) -> InferenceResult<Option<LinearProposalExecution>> {
        self.execute_local_linear_proposal_with_input(
            params,
            VerificationInput::Ready {
                proposal_tokens: proposal_tokens.to_vec(),
                verify_inputs: verify_inputs.to_vec(),
            },
            NextOffPrimaryPrepare::Skip,
            verify_channel,
            cancellation,
            on_token,
        )
    }

    /// Commits a pending off-primary draft body (batch-projecting hidden states
    /// with any peer lanes in the same verify wave), verifies `[anchor] + draft`,
    /// emits the committed prefix, and trims or retires the speculative suffix.
    pub(crate) fn execute_local_linear_proposal_pending(
        &self,
        params: LinearProposalExecutionParams<'_>,
        pending: crate::frontend::iteration_scheduler::shared_verification::PendingDraftProjection,
        next_prepare: NextOffPrimaryPrepare,
        verify_channel: Option<&SpeculativeSessionChannel<LinearProposalVerifyValue>>,
        cancellation: Option<&skippy_inference_api::CancellationToken>,
        on_token: &mut (impl FnMut(i32) -> InferenceResult<TokenControl> + ?Sized),
    ) -> InferenceResult<Option<LinearProposalExecution>> {
        self.execute_local_linear_proposal_with_input(
            params,
            VerificationInput::Pending(pending),
            next_prepare,
            verify_channel,
            cancellation,
            on_token,
        )
    }

    fn execute_local_linear_proposal_with_input(
        &self,
        params: LinearProposalExecutionParams<'_>,
        input: VerificationInput,
        next_prepare: NextOffPrimaryPrepare,
        verify_channel: Option<&SpeculativeSessionChannel<LinearProposalVerifyValue>>,
        cancellation: Option<&skippy_inference_api::CancellationToken>,
        on_token: &mut (impl FnMut(i32) -> InferenceResult<TokenControl> + ?Sized),
    ) -> InferenceResult<Option<LinearProposalExecution>> {
        ensure_request_active(cancellation)?;
        let verify_timer = Instant::now();
        let session_id = params.session_id.to_string();
        let sampling = params.sampling.enabled.then_some(params.sampling.clone());
        let base_position = params.base_position;
        let finish_ctx = FinishLinearProposalContext {
            session_id: session_id.clone(),
            base_position,
            generated_len: params.generated_len,
            max_new_tokens: params.max_new_tokens,
            sampling: params.sampling.clone(),
            chat_sampling_metadata: params.chat_sampling_metadata.map(str::to_string),
            prompt_token_count: params.prompt_token_count,
            stop_contract: params.stop_contract,
            next_prepare,
        };
        let finish = move |runtime: &mut crate::runtime_state::RuntimeState,
                           proposal_tokens: Vec<i32>,
                           predictions: Vec<i32>,
                           share: VerifyBatchShare,
                           wave_lease: Option<ConsumedWaveLease>| {
            finish_linear_proposal_verification(
                &finish_ctx,
                runtime,
                proposal_tokens,
                predictions,
                share,
                wave_lease,
            )
        };
        let verification = self.dispatch_linear_proposal_verification(
            LinearProposalDispatch {
                session_id,
                sampling,
                base_position,
                input,
            },
            verify_channel,
            cancellation,
            finish,
        )?;
        let coalesce_wait_us = millis_to_micros(verification.queue_wait_ms);
        let verification_lock_wait_us = millis_to_micros(verification.runtime_lock_wait_ms);
        let verification_lock_hold_us = millis_to_micros(verification.runtime_lock_hold_ms);
        let Some(LinearProposalVerifyValue {
            verify_inputs_len,
            predictions,
            decision,
            position_after_verification,
            folded_canonical,
            is_dense,
            verify_share_us,
            head_project_us,
            own_finish_us,
            overlap_waves,
            mut piggybacked_off_primary,
        }) = verification.value
        else {
            return Ok(None);
        };
        let expected_position_after_verification = params
            .base_position
            .checked_add(
                u64::try_from(verify_inputs_len)
                    .map_err(|_| InferenceError::backend("verification row count exceeds u64"))?,
            )
            .ok_or_else(|| InferenceError::backend("linear proposal position overflow"))?;
        if position_after_verification != expected_position_after_verification {
            return Err(InferenceError::backend(format!(
                "linear proposal verification position mismatch: observed {position_after_verification}, expected {expected_position_after_verification}"
            )));
        }
        let verification_elapsed_us = elapsed_us(verify_timer);

        let mut committed_tokens = Vec::with_capacity(decision.commit_count);
        let mut reached_stop = false;
        let mut callback_error = None;
        for token in predictions.iter().copied().take(decision.commit_count) {
            if cancellation.is_some_and(skippy_inference_api::CancellationToken::is_cancelled) {
                callback_error = Some(InferenceError::backend("request cancelled"));
                break;
            }
            committed_tokens.push(token);
            match on_token(token) {
                Ok(TokenControl::Continue) => {}
                Ok(TokenControl::Stop) => {
                    reached_stop = true;
                    break;
                }
                Err(error) => {
                    callback_error = Some(error);
                    break;
                }
            }
        }
        let canonical_position = params
            .base_position
            .checked_add(
                u64::try_from(committed_tokens.len())
                    .map_err(|_| InferenceError::backend("committed token count exceeds u64"))?,
            )
            .ok_or_else(|| {
                InferenceError::backend("linear proposal canonical position overflow")
            })?;
        let repair = finish_linear_proposal_after_repair(callback_error, || {
            self.repair_after_linear_proposal(LinearProposalPostRepair {
                params: &params,
                verify_inputs_len,
                predictions_len: predictions.len(),
                position_after_verification,
                canonical_position,
                folded_canonical,
                is_dense,
            })
        })?;

        if committed_tokens.is_empty() {
            return Err(InferenceError::backend(
                "linear proposal classifier committed no target prediction",
            ));
        }

        if reached_stop || folded_canonical != Some(canonical_position) {
            piggybacked_off_primary = None;
        }
        let runtime_lock_hold_us =
            verification_lock_hold_us.saturating_add(repair.runtime_lock_hold_us);
        let finish_repair_us = own_finish_us.saturating_add(repair.runtime_lock_hold_us);
        Ok(Some(LinearProposalExecution {
            decision,
            predictions,
            committed_tokens,
            reached_stop,
            position_after_verification,
            canonical_position,
            verification_elapsed_us,
            repair_elapsed_us: repair.elapsed_us,
            runtime_lock_wait_us: verification_lock_wait_us
                .saturating_add(repair.runtime_lock_wait_us),
            runtime_lock_hold_us,
            verify_share_us,
            head_project_us,
            coalesce_wait_us,
            finish_repair_us,
            overlap_waves,
            piggybacked_off_primary,
            runtime_lock_acquires: 1usize.saturating_add(repair.runtime_lock_acquires),
        }))
    }

    fn dispatch_linear_proposal_verification<F>(
        &self,
        dispatch: LinearProposalDispatch,
        verify_channel: Option<&SpeculativeSessionChannel<LinearProposalVerifyValue>>,
        cancellation: Option<&skippy_inference_api::CancellationToken>,
        finish: F,
    ) -> InferenceResult<
        crate::frontend::iteration_scheduler::SchedulerRuntimeOutcome<
            Option<LinearProposalVerifyValue>,
        >,
    >
    where
        F: FnOnce(
                &mut crate::runtime_state::RuntimeState,
                Vec<i32>,
                Vec<i32>,
                VerifyBatchShare,
                Option<ConsumedWaveLease>,
            ) -> InferenceResult<LinearProposalVerifyValue>
            + Send
            + 'static,
    {
        let LinearProposalDispatch {
            session_id,
            sampling,
            base_position,
            input,
        } = dispatch;
        if self.iteration_scheduler.shared_verify_policy().is_enabled() {
            let (token_ids, pending_projection) = match input {
                VerificationInput::Ready { verify_inputs, .. } => (verify_inputs, None),
                VerificationInput::Pending(pending) => (Vec::new(), Some(pending)),
            };
            let request = crate::runtime_state::RuntimeVerificationRequest {
                session_id,
                token_ids,
                sampling,
                base_position,
            };
            if let Some(channel) = verify_channel {
                self.iteration_scheduler
                    .execute_verification_with_projection_on_channel_timed(
                        channel,
                        request,
                        pending_projection,
                        cancellation,
                        finish,
                    )
            } else {
                self.iteration_scheduler
                    .execute_verification_with_projection_timed(
                        request,
                        pending_projection,
                        cancellation,
                        finish,
                    )
            }
        } else {
            self.iteration_scheduler.execute_runtime_timed(
                "linear-proposal-verify",
                move |runtime| {
                    let observed_position =
                        runtime.session_token_count(&session_id).ok_or_else(|| {
                            InferenceError::backend("linear proposal session is not active")
                        })?;
                    if observed_position != base_position {
                        if let VerificationInput::Pending(pending) = input {
                            runtime.dflash_abort_off_primary_draft(&session_id, pending.draft);
                        }
                        return Ok(None);
                    }
                    let (proposal_tokens, verify_inputs, head_project_ms, wave_lease) = match input {
                        VerificationInput::Ready {
                            proposal_tokens,
                            verify_inputs,
                        } => (proposal_tokens, verify_inputs, 0.0, None),
                        VerificationInput::Pending(mut pending) => {
                            let wave_lease = pending.wave_lease.take();
                            let Some(ResolvedPendingProjection {
                                proposal_tokens,
                                verify_inputs,
                                head_project_ms,
                            }) = crate::frontend::iteration_scheduler::shared_verification::resolve_single_pending_projection(
                                runtime,
                                &session_id,
                                pending,
                            )?
                            else {
                                return Ok(None);
                            };
                            (proposal_tokens, verify_inputs, head_project_ms, wave_lease)
                        }
                    };
                    let verify_started = Instant::now();
                    let predictions = runtime
                        .verify_tokens_sampled(&session_id, &verify_inputs, sampling.as_ref())
                        .map_err(openai_backend_error)?;
                    let verify_share_ms = verify_started.elapsed().as_secs_f64() * 1000.0;
                    finish(
                        runtime,
                        proposal_tokens,
                        predictions,
                        VerifyBatchShare {
                            verify_share_ms,
                            head_project_share_ms: head_project_ms,
                            overlap_waves: None,
                        },
                        wave_lease,
                    )
                    .map(Some)
                },
            )
        }
    }

    fn repair_after_linear_proposal(
        &self,
        repair: LinearProposalPostRepair<'_>,
    ) -> InferenceResult<LinearProposalRepairTiming> {
        if repair.folded_canonical == Some(repair.canonical_position) {
            return Ok(LinearProposalRepairTiming::default());
        }
        if repair.folded_canonical.is_some() && !repair.is_dense {
            let drop_session_id = repair.params.session_id.to_string();
            let retire_timer = Instant::now();
            let outcome = self.iteration_scheduler.execute_lane_runtime_timed(
                drop_session_id.clone(),
                "linear-proposal-cancel-retire",
                move |runtime| {
                    let _ = runtime.drop_session_timed(&drop_session_id);
                    Ok(())
                },
            )?;
            return Ok(LinearProposalRepairTiming {
                elapsed_us: elapsed_us(retire_timer),
                runtime_lock_wait_us: millis_to_micros(outcome.runtime_lock_wait_ms),
                runtime_lock_hold_us: millis_to_micros(outcome.runtime_lock_hold_ms),
                runtime_lock_acquires: 1,
            });
        }
        self.trim_branch_suffix_or_retire(LinearProposalRepairParams {
            session_id: repair.params.session_id,
            checkpoint_start: repair.params.base_position,
            checkpoint_count: repair.verify_inputs_len,
            canonical_position: repair.canonical_position,
            position_after_verification: repair.position_after_verification,
            sampler_history_position: repair
                .params
                .base_position
                .saturating_add(u64::try_from(repair.predictions_len).unwrap_or(u64::MAX)),
            sampling: repair.params.sampling,
            chat_sampling_metadata: repair.params.chat_sampling_metadata,
            prompt_token_count: repair.params.prompt_token_count,
        })
    }

    fn trim_branch_suffix_or_retire(
        &self,
        params: LinearProposalRepairParams<'_>,
    ) -> InferenceResult<LinearProposalRepairTiming> {
        let LinearProposalRepairParams {
            session_id,
            checkpoint_start,
            checkpoint_count,
            canonical_position,
            position_after_verification,
            sampler_history_position,
            sampling,
            chat_sampling_metadata,
            prompt_token_count,
        } = params;
        let session_id = session_id.to_string();
        let sampling = sampling.clone();
        let chat_sampling_metadata = chat_sampling_metadata.map(str::to_string);
        if canonical_position >= position_after_verification {
            let retire_timer = Instant::now();
            let outcome = self.iteration_scheduler.execute_lane_runtime_timed(
                session_id.clone(),
                "linear-proposal-retire",
                move |runtime| {
                    runtime
                        .retire_verify_checkpoint(
                            &session_id,
                            checkpoint_start,
                            checkpoint_count as u64,
                        )
                        .map_err(openai_backend_error)
                },
            )?;
            let elapsed_us = elapsed_us(retire_timer);
            return Ok(LinearProposalRepairTiming {
                elapsed_us,
                runtime_lock_wait_us: millis_to_micros(outcome.runtime_lock_wait_ms),
                runtime_lock_hold_us: millis_to_micros(outcome.runtime_lock_hold_ms),
                runtime_lock_acquires: 1,
            });
        }

        let repair_timer = Instant::now();
        let outcome = self.iteration_scheduler.execute_lane_runtime_timed(
            session_id.clone(),
            "linear-proposal-repair",
            move |runtime| {
                if let Err(error) = runtime.trim_session(&session_id, canonical_position) {
                    let _ = runtime.drop_session_timed(&session_id);
                    return Err(InferenceError::backend(format!(
                        "linear proposal repair failed and the session was retired: {error:#}"
                    )));
                }
                if let Some(metadata) = chat_sampling_metadata
                    .as_deref()
                    .filter(|_| trim_resets_sampler(canonical_position, sampler_history_position))
                {
                    runtime
                        .configure_chat_sampling(
                            &session_id,
                            metadata,
                            u64::try_from(prompt_token_count).unwrap_or(u64::MAX),
                            sampling.enabled.then_some(&sampling),
                        )
                        .map_err(openai_backend_error)?;
                }
                let repaired_position =
                    runtime.session_token_count(&session_id).ok_or_else(|| {
                        InferenceError::backend("repaired linear proposal session disappeared")
                    })?;
                if repaired_position != canonical_position {
                    let _ = runtime.drop_session_timed(&session_id);
                    return Err(InferenceError::backend(format!(
                        "linear proposal repair position mismatch: observed {repaired_position}, expected {canonical_position}"
                    )));
                }
                Ok(())
            },
        )?;
        let repair_elapsed_us = elapsed_us(repair_timer);
        Ok(LinearProposalRepairTiming {
            elapsed_us: repair_elapsed_us,
            runtime_lock_wait_us: millis_to_micros(outcome.runtime_lock_wait_ms),
            runtime_lock_hold_us: millis_to_micros(outcome.runtime_lock_hold_ms),
            runtime_lock_acquires: 1,
        })
    }
}

fn ensure_request_active(
    cancellation: Option<&skippy_inference_api::CancellationToken>,
) -> InferenceResult<()> {
    if cancellation.is_some_and(skippy_inference_api::CancellationToken::is_cancelled) {
        Err(InferenceError::backend("request cancelled"))
    } else {
        Ok(())
    }
}

pub(crate) fn elapsed_us(started: Instant) -> u64 {
    u64::try_from(started.elapsed().as_micros()).unwrap_or(u64::MAX)
}

fn millis_to_micros(value: f64) -> u64 {
    if value.is_finite() && value > 0.0 {
        (value * 1_000.0).round() as u64
    } else {
        0
    }
}

fn linear_proposal_disposition(
    decision: NativeMtpVerifyWindowDecision,
    proposal_token_count: usize,
    committed_token_count: usize,
    reached_stop: bool,
) -> LinearProposalDisposition {
    if reached_stop
        || (!decision.rejected
            && (decision.accepted_proposal_tokens != proposal_token_count
                || committed_token_count != proposal_token_count.saturating_add(1)))
    {
        LinearProposalDisposition::Stopped
    } else if decision.rejected {
        LinearProposalDisposition::FirstMismatch
    } else {
        LinearProposalDisposition::FullAccept
    }
}

/// Whether trimming to `canonical_position` drops rows the sampler already
/// accepted, which clears the session's chat sampler so it must be configured
/// again. After a rejected window the sampler stopped at the rejected row, so
/// its state (grammar, penalties and RNG) carries on unchanged; configuring it
/// again would restart a seeded request's RNG and repeat its draws.
fn trim_resets_sampler(canonical_position: u64, sampler_history_position: u64) -> bool {
    canonical_position < sampler_history_position
}

fn finish_linear_proposal_after_repair<T>(
    callback_error: Option<InferenceError>,
    repair: impl FnOnce() -> InferenceResult<T>,
) -> InferenceResult<T> {
    let repaired = repair()?;
    callback_error.map_or(Ok(repaired), Err)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::Cell;

    fn decision(proposal: &[i32], predictions: &[i32]) -> NativeMtpVerifyWindowDecision {
        classify_native_mtp_verify_window(proposal, predictions, 0, 64, |_| Ok(false)).unwrap()
    }

    #[test]
    fn a_rejected_window_keeps_the_sampler_and_an_early_stop_resets_it() {
        // Base 10, window [current, 11, 12]: the target rejected 12, so
        // verification sampled two rows and the session commits two tokens.
        let base = 10;
        let mismatch = decision(&[11, 12], &[11, 99]);
        assert!(mismatch.rejected);
        assert!(!trim_resets_sampler(base + 2, base + 2));
        // Several rejected windows in a row never reset it.
        for window in 0..4 {
            let start = base + window * 2;
            assert!(!trim_resets_sampler(start + 2, start + 2));
        }
        // A stop after the first committed token trims below the rows the
        // sampler accepted, so the sampler is configured again.
        assert!(trim_resets_sampler(base + 1, base + 2));
    }

    #[test]
    fn disposition_distinguishes_full_mismatch_and_early_stop() {
        let full = decision(&[11, 12], &[11, 12, 13]);
        assert_eq!(
            linear_proposal_disposition(full, 2, 3, false),
            LinearProposalDisposition::FullAccept
        );

        let mismatch = decision(&[11, 12], &[11, 99, 13]);
        assert_eq!(
            linear_proposal_disposition(mismatch, 2, 2, false),
            LinearProposalDisposition::FirstMismatch
        );

        assert_eq!(
            linear_proposal_disposition(full, 2, 1, true),
            LinearProposalDisposition::Stopped
        );
        assert_eq!(
            linear_proposal_disposition(full, 2, 1, false),
            LinearProposalDisposition::Stopped
        );
    }

    #[test]
    fn callback_error_is_returned_only_after_repair_runs() {
        let repair_ran = Cell::new(false);
        let result = finish_linear_proposal_after_repair(
            Some(InferenceError::backend("synthetic callback failure")),
            || {
                repair_ran.set(true);
                Ok(())
            },
        );

        assert!(repair_ran.get());
        assert!(
            result
                .unwrap_err()
                .to_string()
                .contains("synthetic callback failure")
        );
    }

    #[test]
    fn cancellation_error_is_returned_only_after_repair_runs() {
        let repair_ran = Cell::new(false);
        let result = finish_linear_proposal_after_repair(
            Some(InferenceError::backend("request cancelled")),
            || {
                repair_ran.set(true);
                Ok(())
            },
        );

        assert!(repair_ran.get());
        assert!(
            result
                .unwrap_err()
                .to_string()
                .contains("request cancelled")
        );
    }

    #[test]
    fn folded_canonical_skips_second_lock_acquire_unless_early_stop_trims_shorter() {
        let base = 10u64;
        let expected_canonical = base + 3;
        let folded_canonical = Some(expected_canonical);
        let repair_called = Cell::new(false);
        let timing = finish_linear_proposal_after_repair(None, || {
            if folded_canonical == Some(expected_canonical) {
                Ok(LinearProposalRepairTiming::default())
            } else {
                repair_called.set(true);
                Ok(LinearProposalRepairTiming {
                    runtime_lock_acquires: 1,
                    ..LinearProposalRepairTiming::default()
                })
            }
        })
        .unwrap();
        assert!(!repair_called.get());
        assert_eq!(timing.runtime_lock_acquires, 0);

        let early_stop_canonical = base + 1;
        let fallback = finish_linear_proposal_after_repair(None, || {
            if folded_canonical == Some(early_stop_canonical) {
                Ok(LinearProposalRepairTiming::default())
            } else {
                repair_called.set(true);
                Ok(LinearProposalRepairTiming {
                    runtime_lock_acquires: 1,
                    ..LinearProposalRepairTiming::default()
                })
            }
        })
        .unwrap();
        assert!(repair_called.get());
        assert_eq!(fallback.runtime_lock_acquires, 1);
    }
}
