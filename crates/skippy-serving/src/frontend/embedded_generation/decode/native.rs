//! Single speculative verification and adaptive sizing for split DFlash.

use super::*;

impl NativeDecode {
    pub(super) fn next_split_dflash_drafts(
        &mut self,
        remaining: usize,
    ) -> Option<skippy_scheduler::BlockChoice> {
        self.split_dflash_blocks.as_mut().map(|blocks| {
            blocks.finish_serial_step();
            self.split_dflash_owed_drafts
                .take()
                .map(skippy_scheduler::BlockChoice::Draft)
                .unwrap_or_else(|| {
                    blocks.next_drafts(
                        self.options
                            .max_draft_tokens
                            .min(remaining.saturating_sub(1)),
                    )
                })
        })
    }
}

impl DecodeLoop<'_, '_> {
    pub(super) fn single_verify_allowed(&self, remaining: usize, has_seed: bool) -> bool {
        self.pipeline.single_window_enabled
            && (!self.pipeline.enabled
                || (self.pipeline.proposal.is_none()
                    && !has_seed
                    && self.pipeline.windows.is_empty()))
            && self.native.reject_cooldown_remaining == 0
            && remaining >= 2
    }

    pub(super) fn verify_mtp_window(
        &mut self,
        split_dflash_drafts: Option<skippy_scheduler::BlockChoice>,
        decode_step: u32,
        on_token: &mut impl FnMut(i32) -> InferenceResult<TokenControl>,
    ) -> InferenceResult<NativeMtpVerifyWindowControl> {
        let effective_native_mtp_options = self.native.options;
        let mut pending_native_mtp_draft = (self.request.native_mtp_enabled
            && self.native.proposal_buffer.is_none())
        .then(|| self.native.verifier.take_pending_draft())
        .flatten();
        let mut split_dflash_window = None;
        match (split_dflash_drafts, pending_native_mtp_draft.as_mut()) {
            (Some(skippy_scheduler::BlockChoice::SerialDecode), _) => {
                pending_native_mtp_draft = None
            }
            (Some(skippy_scheduler::BlockChoice::Draft(drafts)), None) => {
                self.native.split_dflash_owed_drafts = Some(drafts)
            }
            (choice, Some(pending)) if self.request.split_dflash_draft.is_some() => {
                if let Some(skippy_scheduler::BlockChoice::Draft(drafts)) = choice {
                    pending.tokens.truncate(drafts.get());
                }
                split_dflash_window = Some((
                    pending.tokens.len(),
                    self.tokens.decoded,
                    std::time::Instant::now(),
                    [
                        self.metrics.stage0_compute_ms,
                        self.metrics.forward_write_ms,
                        self.metrics.downstream_wait_ms,
                    ],
                ));
            }
            _ => {}
        }
        let window_control = self.backend.execute_native_mtp_verify_window(
            self.request,
            self.downstream,
            self.session_key,
            self.request.ids.request_id,
            self.request.ids.session_id,
            self.prefill_token_count,
            self.wire_sampling,
            &effective_native_mtp_options,
            &mut self.pipeline.scheduler,
            pending_native_mtp_draft,
            &mut self.native.proposal_buffer,
            &mut self.draft.ngram_proposer,
            &mut self.native.adaptive_window,
            &mut self.tokens.current,
            decode_step,
            &mut self.tokens.decoded,
            &mut self.tokens.context,
            &mut self.tokens.exact_replay,
            &mut self.native.verifier,
            &mut self.native.counters,
            &mut self.native.reject_cooldown_remaining,
            &mut self.native.suppress_cooldown_drafts_remaining,
            &mut self.native.ngram_sidecar,
            &mut self.metrics.stage0_compute_ms,
            &mut self.metrics.runtime_lock_wait_ms,
            &mut self.metrics.runtime_lock_wait_max_ms,
            &mut self.metrics.runtime_lock_hold_ms,
            &mut self.metrics.runtime_lock_hold_max_ms,
            &mut self.metrics.runtime_lock_acquires,
            &mut self.metrics.forward_activation_encode_ms,
            &mut self.metrics.output_activation_bytes,
            &mut self.metrics.forward_activation_bytes,
            &mut self.metrics.forward_write_ms,
            &mut self.metrics.downstream_wait_ms,
            on_token,
        )?;
        if let Some((drafts, decoded_before, started, before)) = split_dflash_window
            && !matches!(window_control, NativeMtpVerifyWindowControl::NoProposal)
        {
            // A window commits its accepted drafts plus the
            // target's own token.
            let accepted = self
                .tokens
                .decoded
                .saturating_sub(decoded_before)
                .saturating_sub(1)
                .min(drafts);
            let elapsed_ms = started.elapsed().as_secs_f64() * 1_000.0;
            if let Some(blocks) = self.native.split_dflash_blocks.as_mut()
                && let Some(drafts_nz) = std::num::NonZeroUsize::new(drafts)
                && let Ok(outcome) = skippy_scheduler::DraftOutcome::new(drafts_nz, accepted)
            {
                blocks.record(
                    outcome,
                    elapsed_ms * 1_000.0,
                    // The final stage drafts inside the window's reply.
                    0.0,
                );
            }
            // Per-window costs for the response timings: stage 0's
            // verify, its write, and the wait for the rest of the
            // split (hops, later stages' verify, the next draft).
            let stats = &mut self.draft.stats;
            stats.windows += 1;
            stats.draft_tokens += drafts;
            stats.accepted_tokens += accepted;
            stats.rejected_tokens += drafts - accepted;
            stats.primary_verify_requests += 1;
            stats.primary_verify_tokens += drafts + 1;
            stats.primary_verify_elapsed_ms += elapsed_ms;
            stats.primary_verify_stage0_compute_ms += self.metrics.stage0_compute_ms - before[0];
            stats.primary_verify_forward_write_ms += self.metrics.forward_write_ms - before[1];
            stats.primary_verify_downstream_wait_ms += self.metrics.downstream_wait_ms - before[2];
        }
        Ok(window_control)
    }
}
