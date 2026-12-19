use std::collections::VecDeque;
mod decode;
mod fused_decode;
mod lifecycle;
mod prefill_phase;
mod prefix_restore;
mod speculative_policy;

use super::*;

fn exact_checkpoint_writes_through_l3(
    selected_boundary: Option<usize>,
    shared_boundary: Option<usize>,
) -> bool {
    selected_boundary
        .zip(shared_boundary)
        .is_some_and(|(selected, shared)| selected == shared)
}
use crate::binary_transport::{
    AsyncForwarder, BinaryStageExecutionOptions, forwarded_stage_message_view_timed,
    run_binary_stage_message, write_stage_message_conditioned,
    write_stage_message_view_conditioned,
};
use crate::frontend::embedded_execution::{StaleWindowDiscard, VerifyRetirement};
use crate::frontend::inference_receipts::SampledTokens;
use crate::frontend::request::wire_sampling_config;
use crate::frontend::speculative::{
    InferenceSpeculativeStats, classify_verify_window_with_threshold,
    propose_configured_ngram_tokens, verify_checkpoint_no_longer_needed,
    verify_inputs_for_proposals,
};
use crate::frontend::util::{ms_to_us, openai_backend_error, openai_io_error, saturating_u32};
use crate::frontend::wire_messages::{
    ReusableDecodeMessage, ReusableDecodeMessageArgs, VerifyWindowMessageArgs,
    embedded_verify_window_message,
};
use crate::frontend::{
    NativeMtpDecodeCounters, NativeMtpDecodeOptions, NativeMtpDraft, NativeMtpDraftOrigin,
    NativeMtpVerifier,
    generation::{
        EmbeddedStageZeroGeneration, GenerationCacheStats, PhaseTimer, StageOpenAiBackend,
        TokenControl, decode_token_phase,
    },
};
use crate::stage_session::StageWork;
use crate::telemetry::now_unix_nanos;
use lifecycle::{
    DirectPredictionReturnPath, EmbeddedDecodeSummary, PipelinedCompositeWindow,
    begin_generation_lifecycle, can_seed_pipeline, compose_target_predictions,
    decode_uses_context_sideband, direct_prediction_return_path, finish_generation_lifecycle,
    lifecycle_on_token, mark_epoch_stale, open_upstream_prediction_return, pipelined_window_layout,
    queued_active_tokens, refill_pipeline_ngram_candidates, speculation_after_prefix_restore,
    stale_window_id_range,
};
use serde_json::json;
use skippy_inference_api::{InferenceError, InferenceResult};
use skippy_protocol::binary::{StageReplyStats, WireReplyKind, recv_reply};

fn draft_fallback_budget(
    proposal_limit: usize,
    draft_window: usize,
    remaining_tokens: usize,
) -> Option<usize> {
    let budget = proposal_limit
        .max(2)
        .min(draft_window)
        .min(remaining_tokens);
    (budget >= 2).then_some(budget)
}

impl StageOpenAiBackend {
    pub(super) fn generate_embedded_stage_zero_tokens(
        &self,
        request: EmbeddedStageZeroGeneration<'_>,
        on_token: impl FnMut(i32) -> InferenceResult<TokenControl>,
    ) -> InferenceResult<GenerationCacheStats> {
        if request.config.downstream.is_none() {
            return self.generate_embedded_request_locally(request, on_token);
        }
        let inference_receipt_tokens = SampledTokens::default();
        let on_token = inference_receipt_tokens.observing(on_token);

        let wire_sampling = wire_sampling_config(request.sampling);
        let session_key = request.ids.session_id.to_string();
        let lane_pool = request.lane_pool.as_ref().ok_or_else(|| {
            InferenceError::backend("embedded stage 0 has no downstream lane pool")
        })?;
        let mut lane = lane_pool.checkout(request.ids)?;
        let direct_prediction_return_opened = open_upstream_prediction_return(&request);
        let mut cache_stats = GenerationCacheStats::default();
        let mut lifecycle = begin_generation_lifecycle(self, &request);
        let mut lifecycle_cancelled = false;

        let result = (|| {
            let mut on_token = lifecycle_on_token(&mut lifecycle, &request, on_token);
            let downstream = &mut lane.stream;
            let Some(prefill_phase::CompletedPrefill {
                token_count: prefill_token_count,
                chain_cache_restored: prefill_chain_cache_restored,
                mut fused_first_decode,
            }) = (prefill_phase::EmbeddedPrefill {
                backend: self,
                request: &request,
                session_key: &session_key,
                lane_pool,
                wire_sampling: &wire_sampling,
            })
            .run(downstream, &mut cache_stats, &mut lifecycle_cancelled)?
            else {
                return Ok(());
            };

            decode::run_embedded_decode(
                self,
                decode::EmbeddedDecodeInput {
                    request: &request,
                    downstream,
                    session_key: &session_key,
                    wire_sampling: &wire_sampling,
                    prefill_token_count,
                    prefill_chain_cache_restored,
                    fused_first_decode: &mut fused_first_decode,
                    direct_prediction_return_opened,
                    lifecycle_cancelled: &mut lifecycle_cancelled,
                    cache_stats: &mut cache_stats,
                },
                &mut on_token,
            )
        })();

        finish_generation_lifecycle(lifecycle, lifecycle_cancelled, result.is_ok());
        if result.is_ok() {
            cache_stats.receipt =
                self.finish_split_receipt_turn(&request, &session_key, &inference_receipt_tokens);
        }
        self.finish_embedded_generation_session(&request, lane_pool, lane, &result, &session_key)?;
        result?;
        Ok(cache_stats)
    }
}
#[cfg(test)]
mod tests {
    use super::{draft_fallback_budget, exact_checkpoint_writes_through_l3};

    #[test]
    fn draft_fallback_budget_never_exceeds_the_draft_window() {
        assert_eq!(draft_fallback_budget(8, 1, 8), None);
        assert_eq!(draft_fallback_budget(8, 2, 8), Some(2));
        assert_eq!(draft_fallback_budget(1, 4, 8), Some(2));
        assert_eq!(draft_fallback_budget(8, 4, 3), Some(3));
    }

    #[test]
    fn only_the_shared_exact_checkpoint_writes_through_l3() {
        assert!(exact_checkpoint_writes_through_l3(Some(768), Some(768)));
        assert!(!exact_checkpoint_writes_through_l3(Some(936), Some(768)));
        assert!(!exact_checkpoint_writes_through_l3(None, Some(768)));
    }
}
