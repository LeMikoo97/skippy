use std::collections::VecDeque;
use std::sync::Arc;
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
    AsyncForwarder, BinaryStageExecutionOptions, forwarded_stage_message_timed,
    run_binary_stage_message, write_stage_message_conditioned,
};
use crate::frontend::embedded_execution::{StaleWindowDiscard, VerifyRetirement};
use crate::frontend::generation::{PersistentStageLane, PersistentStageLanePool};
use crate::frontend::generation_receipt::{GenerationLifecycleState, is_cancelled_error};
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
use skippy_protocol::binary::{StageReplyStats, WireReplyKind};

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

        self.settle_embedded_generation(
            &request,
            lane_pool,
            lane,
            lifecycle,
            lifecycle_cancelled,
            &session_key,
            &inference_receipt_tokens,
            &mut cache_stats,
            result,
        )?;
        Ok(cache_stats)
    }

    #[allow(clippy::too_many_arguments)]
    fn settle_embedded_generation(
        &self,
        request: &EmbeddedStageZeroGeneration<'_>,
        lane_pool: &Arc<PersistentStageLanePool>,
        lane: PersistentStageLane,
        lifecycle: GenerationLifecycleState,
        lifecycle_cancelled: bool,
        session_key: &str,
        inference_receipt_tokens: &SampledTokens,
        cache_stats: &mut GenerationCacheStats,
        result: InferenceResult<()>,
    ) -> InferenceResult<()> {
        let pre_stop_cancelled = lifecycle_cancelled || is_cancelled_error(&result);
        if result.is_ok() && !pre_stop_cancelled {
            cache_stats.receipt =
                self.finish_split_receipt_turn(request, session_key, inference_receipt_tokens);
        }
        let stop_result = self.finish_embedded_generation_session(
            request,
            lane_pool,
            lane,
            &result,
            pre_stop_cancelled,
            session_key,
        );
        let final_result = result.and(stop_result);
        let cancelled = pre_stop_cancelled || is_cancelled_error(&final_result);
        finish_generation_lifecycle(lifecycle, cancelled, final_result.is_ok() || cancelled);
        final_result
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

    #[derive(Default)]
    struct RecordingLifecycleIngress {
        observations: std::sync::Mutex<
            Vec<crate::frontend::generation_receipt::GenerationLifecycleObservation>,
        >,
    }

    impl crate::frontend::generation_receipt::GenerationLifecycleIngress for RecordingLifecycleIngress {
        fn try_submit(
            &self,
            observation: crate::frontend::generation_receipt::GenerationLifecycleObservation,
        ) -> anyhow::Result<()> {
            self.observations.lock().unwrap().push(observation);
            Ok(())
        }
    }

    fn silent_downstream_test_backend(
        config: &skippy_protocol::StageConfig,
        lane_pool: std::sync::Arc<crate::frontend::generation::PersistentStageLanePool>,
        ingress: std::sync::Arc<RecordingLifecycleIngress>,
        telemetry: crate::telemetry::Telemetry,
        runtime: std::sync::Arc<std::sync::Mutex<crate::runtime_state::RuntimeState>>,
        iteration_scheduler: crate::frontend::iteration_scheduler::IterationScheduler,
    ) -> crate::frontend::generation::StageOpenAiBackend {
        use crate::binary_transport::WireCondition;
        use crate::frontend::generation::{
            GenerationConcurrencyController, GenerationServiceEstimator, InferenceBackendMode,
            StageOpenAiBackend,
        };
        use crate::frontend::generation_receipt::GenerationLifecycleConfig;
        use crate::frontend::prefill::PrefillChunkPolicy;
        use crate::frontend::speculative::SpeculativeDecodeConfig;
        use crate::frontend::tests::GenerationTokenBudget;
        use crate::frontend::{EmbeddedOpenAiRequestDefaults, LoadedModel};
        use std::collections::BTreeMap;
        use std::sync::atomic::AtomicUsize;
        use std::sync::{Arc, Mutex};
        use std::time::Duration;

        let runtime_lane_admission = runtime.lock().unwrap().lane_admission();
        let model = LoadedModel::from_runtime(&runtime);
        StageOpenAiBackend {
            runtime_lane_admission,
            speculation_governor: None,
            runahead_governor: None,
            runtime,
            model,
            workload: Default::default(),
            telemetry,
            config: config.clone(),
            model_id: "embedded-cancel-lifecycle".to_string(),
            default_max_tokens: 16,
            request_defaults: EmbeddedOpenAiRequestDefaults::default().into(),
            thinking: None,
            ctx_size: 2048,
            mode: InferenceBackendMode::EmbeddedStageZero {
                stage_coordinator: None,
                config: config.clone(),
                prefill_chunk_policy: PrefillChunkPolicy::Fixed { chunk_size: 64 },
                activation_width: 0,
                downstream_wire_condition: WireCondition::new(0.0, None).unwrap(),
                prefill_reply_credit_limit: 0,
                lane_pool: Some(lane_pool),
                prediction_returns: None,
            },
            draft: None,
            speculative_window: 0,
            adaptive_speculative_window: false,
            ngram_max: 0,
            speculative: SpeculativeDecodeConfig::default(),
            generation_limit: Arc::new(GenerationConcurrencyController::fixed(1)),
            generation_queue_depth: Arc::new(AtomicUsize::new(0)),
            generation_queue_limit: 1,
            generation_admission_timeout: Duration::from_secs(5),
            generation_service_estimator: Arc::new(GenerationServiceEstimator::new(1)),
            generation_session_locks: Arc::new(Mutex::new(BTreeMap::new())),
            generation_token_budget: Arc::new(GenerationTokenBudget::new(2048)),
            hook_policy: None,
            generation_receipt: None,
            generation_lifecycle: Some(GenerationLifecycleConfig::from_ingress(ingress)),
            linear_proposal_ingress: None,
            kv: None,
            iteration_scheduler,
            decision_calibration: None,
        }
    }

    #[test]
    fn stage_reply_wait_cancellation_emits_finished_cancelled_and_retires_lane() {
        use crate::binary_transport::WireCondition;
        use crate::frontend::embedded_execution::receive_embedded_stage_reply_one_of;
        use crate::frontend::generation::{
            EmbeddedStageZeroGeneration, GenerationCacheStats, InferenceCacheHints,
            InferenceGenerationIds, PersistentStageLanePool, SplitDFlashHealth,
        };
        use crate::frontend::generation_receipt::{
            GenerationLifecycleObservation, GenerationTermination,
        };
        use crate::frontend::inference_receipts::SampledTokens;
        use crate::frontend::iteration_scheduler::IterationScheduler;
        use crate::frontend::prefill::PrefillChunkPolicy;
        use crate::frontend::speculative::SpeculativeDecodeConfig;
        use crate::frontend::stage_execution::StageExecution;
        use crate::runtime_state::RuntimeState;
        use crate::telemetry::{Telemetry, TelemetryLevel};
        use skippy_inference_api::{CancellationToken, InferenceError, InferenceErrorKind};
        use skippy_protocol::binary::{WireReplyKind, send_ready};
        use skippy_protocol::{PeerConfig, StageConfig};
        use skippy_runtime::SamplingConfig;
        use std::io::Read;
        use std::net::TcpListener;
        use std::sync::{Arc, Mutex, mpsc};
        use std::time::Duration;

        let listener = TcpListener::bind("127.0.0.1:0").expect("bind mock downstream");
        let config = StageConfig {
            stage_id: "stage-0".to_string(),
            stage_index: 0,
            bind_addr: "127.0.0.1:0".to_string(),
            downstream: Some(PeerConfig {
                persistent_lane_marker: true,
                stage_id: "stage-1".to_string(),
                stage_index: 1,
                endpoint: listener.local_addr().unwrap().to_string(),
            }),
            ..StageConfig::default()
        };

        let telemetry = Telemetry::new(None, 1, config.clone(), TelemetryLevel::Off);
        let runtime = Arc::new(Mutex::new(RuntimeState::new_modelless_for_test(1)));
        let iteration_scheduler =
            IterationScheduler::new(runtime.clone(), &config, 1, true, None, telemetry.clone())
                .expect("create iteration scheduler");

        let (replacement_tx, replacement_rx) = mpsc::sync_channel(1);
        let server = std::thread::spawn(move || {
            let (mut first, _) = listener.accept().expect("accept initial lane");
            first
                .set_read_timeout(Some(Duration::from_secs(10)))
                .expect("set read timeout");
            send_ready(&mut first).expect("send ready on initial lane");
            let mut marker = [0u8; 4];
            first.read_exact(&mut marker).expect("read lane marker");
            assert_eq!(&marker, b"SPLN");

            let mut unexpected = [0u8; 16];
            let bytes_read = first
                .read(&mut unexpected)
                .expect("initial lane must close on cancelled stage reply");
            assert_eq!(bytes_read, 0);

            let (mut replacement, _) = listener.accept().expect("accept replacement lane");
            replacement
                .set_read_timeout(Some(Duration::from_secs(10)))
                .expect("set replacement read timeout");
            send_ready(&mut replacement).expect("send ready on replacement lane");
            replacement
                .read_exact(&mut marker)
                .expect("read replacement lane marker");
            assert_eq!(&marker, b"SPLN");
            replacement_tx.send(()).expect("signal replacement ready");
            replacement
        });

        let lane_pool = PersistentStageLanePool::new(&config, 1, 2, telemetry.clone())
            .expect("create lane pool")
            .expect("lane pool configured");
        let ingress = Arc::new(RecordingLifecycleIngress::default());
        let backend = silent_downstream_test_backend(
            &config,
            lane_pool.clone(),
            ingress.clone(),
            telemetry,
            runtime,
            iteration_scheduler,
        );

        let ids = InferenceGenerationIds::new_with_trust(
            InferenceCacheHints::default(),
            None,
            false,
            None,
        );
        let session_key = ids.session_id.to_string();
        let execution = StageExecution::default();
        let prefill_chunk_policy = PrefillChunkPolicy::Fixed { chunk_size: 64 };
        let speculative = SpeculativeDecodeConfig::default();
        let sampling = SamplingConfig::default();
        let prompt_tokens = [101, 102];
        let cancellation = CancellationToken::new();
        let request = EmbeddedStageZeroGeneration {
            execution: &execution,
            config: &config,
            prefill_chunk_policy: &prefill_chunk_policy,
            activation_width: 0,
            downstream_wire_condition: WireCondition::new(0.0, None).unwrap(),
            prefill_reply_credit_limit: 0,
            lane_pool: Some(lane_pool.clone()),
            prediction_return: None,
            draft: None,
            speculative_window: 0,
            adaptive_speculative_window: false,
            ngram_max: 0,
            speculative: &speculative,
            native_mtp_enabled: false,
            split_dflash_draft: None,
            split_dflash_context_window: None,
            split_dflash_downstream_bytes_per_token: 0,
            split_dflash_health: SplitDFlashHealth::default(),
            prompt_token_ids: &prompt_tokens,
            recurrent_cache_prefix_token_ids: None,
            max_tokens: 4,
            sampling: &sampling,
            chat_sampling_metadata: None,
            hook_request: None,
            hook_runtime: None,
            cancellation: Some(&cancellation),
            ids: &ids,
        };

        let mut lane = lane_pool.checkout(&ids).expect("checkout lane");
        let retired_lane_id = lane.id;
        let mut lifecycle = super::lifecycle::begin_generation_lifecycle(&backend, &request);
        lifecycle.commit(42, Duration::from_millis(5));
        let canceller = {
            let cancellation = cancellation.clone();
            std::thread::spawn(move || {
                std::thread::sleep(Duration::from_millis(50));
                cancellation.cancel();
            })
        };
        let wait_result = receive_embedded_stage_reply_one_of(
            &mut lane.stream,
            None,
            &[WireReplyKind::PredictedToken],
            request.cancellation,
        )
        .map(|_| ());
        canceller.join().expect("canceller thread");

        let mut cache_stats = GenerationCacheStats::default();
        let settled = backend.settle_embedded_generation(
            &request,
            &lane_pool,
            lane,
            lifecycle,
            false,
            &session_key,
            &SampledTokens::default(),
            &mut cache_stats,
            wait_result,
        );
        assert_eq!(settled.unwrap_err().kind(), InferenceErrorKind::Cancelled);

        let observations = ingress.observations.lock().unwrap().clone();
        assert!(
            !observations
                .iter()
                .any(|obs| matches!(obs, GenerationLifecycleObservation::Aborted(_))),
            "cancelled wait must not emit Aborted: {observations:?}"
        );
        match observations.last() {
            Some(GenerationLifecycleObservation::Finished(completion)) => {
                assert_eq!(completion.termination, GenerationTermination::Cancelled);
                assert_eq!(completion.generated_token_count, 1);
            }
            other => panic!("expected Finished(Cancelled), got {other:?}"),
        }

        replacement_rx
            .recv_timeout(Duration::from_secs(5))
            .expect("background lane replacement never connected");
        let replacement = lane_pool.checkout(&ids).expect("replacement lane checkout");
        assert_ne!(replacement.id, retired_lane_id);

        ingress.observations.lock().unwrap().clear();
        let failure_lifecycle = super::lifecycle::begin_generation_lifecycle(&backend, &request);
        let failure = backend.settle_embedded_generation(
            &request,
            &lane_pool,
            replacement,
            failure_lifecycle,
            false,
            &session_key,
            &SampledTokens::default(),
            &mut cache_stats,
            Err(InferenceError::backend("downstream failed")),
        );
        assert_ne!(failure.unwrap_err().kind(), InferenceErrorKind::Cancelled);
        assert!(matches!(
            ingress.observations.lock().unwrap().last(),
            Some(GenerationLifecycleObservation::Aborted(_))
        ));

        let _peer = server.join().expect("mock downstream server");
    }

    #[test]
    fn poll_cancelled_and_stop_ack_failed_split_sessions_retire_and_replace_lanes() {
        use crate::binary_transport::WireCondition;
        use crate::frontend::generation::{
            EmbeddedStageZeroGeneration, GenerationCacheStats, InferenceCacheHints,
            InferenceGenerationIds, PersistentStageLanePool, SplitDFlashHealth,
        };
        use crate::frontend::generation_receipt::{
            GenerationLifecycleObservation, GenerationTermination,
        };
        use crate::frontend::inference_receipts::SampledTokens;
        use crate::frontend::iteration_scheduler::IterationScheduler;
        use crate::frontend::prefill::PrefillChunkPolicy;
        use crate::frontend::speculative::SpeculativeDecodeConfig;
        use crate::frontend::stage_execution::StageExecution;
        use crate::runtime_state::RuntimeState;
        use crate::telemetry::{Telemetry, TelemetryLevel};
        use skippy_inference_api::CancellationToken;
        use skippy_protocol::binary::{WireMessageKind, read_stage_message, send_ready};
        use skippy_protocol::{PeerConfig, StageConfig};
        use skippy_runtime::SamplingConfig;
        use std::io::Read;
        use std::net::TcpListener;
        use std::sync::{Arc, Mutex, mpsc};
        use std::time::Duration;

        let listener = TcpListener::bind("127.0.0.1:0").expect("bind mock downstream");
        let config = StageConfig {
            stage_id: "stage-0".to_string(),
            stage_index: 0,
            bind_addr: "127.0.0.1:0".to_string(),
            downstream: Some(PeerConfig {
                persistent_lane_marker: true,
                stage_id: "stage-1".to_string(),
                stage_index: 1,
                endpoint: listener.local_addr().unwrap().to_string(),
            }),
            ..StageConfig::default()
        };

        let telemetry = Telemetry::new(None, 1, config.clone(), TelemetryLevel::Off);
        let runtime = Arc::new(Mutex::new(RuntimeState::new_modelless_for_test(1)));
        let iteration_scheduler =
            IterationScheduler::new(runtime.clone(), &config, 1, true, None, telemetry.clone())
                .expect("create iteration scheduler");

        let (replacement_tx, replacement_rx) = mpsc::sync_channel(2);
        let server = std::thread::spawn(move || {
            let accept_lane = || {
                let (mut stream, _) = listener.accept().expect("accept lane");
                stream
                    .set_read_timeout(Some(Duration::from_secs(10)))
                    .expect("set read timeout");
                send_ready(&mut stream).expect("send ready");
                let mut marker = [0u8; 4];
                stream.read_exact(&mut marker).expect("read lane marker");
                assert_eq!(&marker, b"SPLN");
                stream
            };

            let mut first = accept_lane();
            let mut unexpected = [0u8; 16];
            assert_eq!(
                first
                    .read(&mut unexpected)
                    .expect("poll-cancelled lane must close without Stop"),
                0
            );

            let mut second = accept_lane();
            replacement_tx.send(()).expect("signal second lane ready");
            let stop =
                read_stage_message(&mut second, 0).expect("receive Stop on Ok(()) completion");
            assert_eq!(stop.kind, WireMessageKind::Stop);
            drop(second);

            let third = accept_lane();
            replacement_tx.send(()).expect("signal third lane ready");
            third
        });

        let lane_pool = PersistentStageLanePool::new(&config, 1, 2, telemetry.clone())
            .expect("create lane pool")
            .expect("lane pool configured");
        let ingress = Arc::new(RecordingLifecycleIngress::default());
        let backend = silent_downstream_test_backend(
            &config,
            lane_pool.clone(),
            ingress.clone(),
            telemetry,
            runtime,
            iteration_scheduler,
        );

        let ids = InferenceGenerationIds::new_with_trust(
            InferenceCacheHints::default(),
            None,
            false,
            None,
        );
        let session_key = ids.session_id.to_string();
        let execution = StageExecution::default();
        let prefill_chunk_policy = PrefillChunkPolicy::Fixed { chunk_size: 64 };
        let speculative = SpeculativeDecodeConfig::default();
        let sampling = SamplingConfig::default();
        let prompt_tokens = [101, 102];
        let cancellation = CancellationToken::new();
        let request = EmbeddedStageZeroGeneration {
            execution: &execution,
            config: &config,
            prefill_chunk_policy: &prefill_chunk_policy,
            activation_width: 0,
            downstream_wire_condition: WireCondition::new(0.0, None).unwrap(),
            prefill_reply_credit_limit: 0,
            lane_pool: Some(lane_pool.clone()),
            prediction_return: None,
            draft: None,
            speculative_window: 0,
            adaptive_speculative_window: false,
            ngram_max: 0,
            speculative: &speculative,
            native_mtp_enabled: false,
            split_dflash_draft: None,
            split_dflash_context_window: None,
            split_dflash_downstream_bytes_per_token: 0,
            split_dflash_health: SplitDFlashHealth::default(),
            prompt_token_ids: &prompt_tokens,
            recurrent_cache_prefix_token_ids: None,
            max_tokens: 4,
            sampling: &sampling,
            chat_sampling_metadata: None,
            hook_request: None,
            hook_runtime: None,
            cancellation: Some(&cancellation),
            ids: &ids,
        };

        let first_lane = lane_pool.checkout(&ids).expect("checkout first lane");
        let first_lane_id = first_lane.id;
        let poll_cancel_lifecycle =
            super::lifecycle::begin_generation_lifecycle(&backend, &request);
        let mut cache_stats = GenerationCacheStats::default();
        backend
            .settle_embedded_generation(
                &request,
                &lane_pool,
                first_lane,
                poll_cancel_lifecycle,
                true,
                &session_key,
                &SampledTokens::default(),
                &mut cache_stats,
                Ok(()),
            )
            .expect("poll-cancelled Ok(()) settles cleanly");
        match ingress.observations.lock().unwrap().last() {
            Some(GenerationLifecycleObservation::Finished(completion)) => {
                assert_eq!(completion.termination, GenerationTermination::Cancelled);
            }
            other => panic!("expected Finished(Cancelled), got {other:?}"),
        }

        replacement_rx
            .recv_timeout(Duration::from_secs(5))
            .expect("replacement after poll-cancel");
        let second_lane = lane_pool.checkout(&ids).expect("checkout second lane");
        let second_lane_id = second_lane.id;
        assert_ne!(second_lane_id, first_lane_id);

        ingress.observations.lock().unwrap().clear();
        let stop_fail_lifecycle = super::lifecycle::begin_generation_lifecycle(&backend, &request);
        let stop_fail = backend.settle_embedded_generation(
            &request,
            &lane_pool,
            second_lane,
            stop_fail_lifecycle,
            false,
            &session_key,
            &SampledTokens::default(),
            &mut cache_stats,
            Ok(()),
        );
        assert!(stop_fail.is_err(), "failed Stop/ACK must fail request");
        assert!(matches!(
            ingress.observations.lock().unwrap().last(),
            Some(GenerationLifecycleObservation::Aborted(_))
        ));

        replacement_rx
            .recv_timeout(Duration::from_secs(5))
            .expect("background replacement after Stop/ACK failure");
        let third_lane = lane_pool.checkout(&ids).expect("checkout third lane");
        assert_ne!(third_lane.id, second_lane_id);
        drop(third_lane);
        let _peer = server.join().expect("mock downstream server");
    }
}
