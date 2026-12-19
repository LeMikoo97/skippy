//! Local multimodal prefill, streamed decode, and receipt finalization.

use super::*;
use crate::runtime_state::RuntimeSessionStats;
use skippy_inference_api::CancellationToken;
use skippy_runtime::{GenerationSignalWindow, MediaPrefill, TokenSignal};

struct LocalMediaSample {
    token: i32,
    token_signal: Option<TokenSignal>,
    signal_window: Option<GenerationSignalWindow>,
}

struct LocalMediaDecode<'a> {
    ids: &'a InferenceGenerationIds,
    session_id: &'a str,
    sampling: &'a SamplingConfig,
    cancellation: Option<&'a CancellationToken>,
    hook_request: Option<GenerationRequest>,
    hook_runtime: Option<tokio::runtime::Handle>,
    max_tokens: u32,
    signal_window_tokens: u32,
}

#[derive(Default)]
struct LocalDecodeMetrics {
    runtime_lock_wait_ms: f64,
    runtime_lock_wait_max_ms: f64,
    runtime_lock_hold_ms: f64,
    runtime_lock_hold_max_ms: f64,
    runtime_lock_acquires: usize,
    runtime_sessions_before: Option<RuntimeSessionStats>,
    runtime_sessions_after: Option<RuntimeSessionStats>,
}

impl StageOpenAiBackend {
    #[allow(clippy::too_many_arguments)]
    pub(in crate::frontend) fn generate_multimodal_text(
        &self,
        prompt: PreparedGenerationPrompt,
        max_tokens: GenerationTokenLimit,
        stop: Option<&skippy_inference_api::StopSequence>,
        sampling: SamplingConfig,
        hook_request: Option<GenerationRequest>,
        hook_runtime: Option<tokio::runtime::Handle>,
        cancellation: Option<&skippy_inference_api::CancellationToken>,
        ids: InferenceGenerationIds,
        on_text_chunk: impl FnMut(&str) -> InferenceResult<()>,
    ) -> InferenceResult<GeneratedText> {
        match self.mode.clone() {
            InferenceBackendMode::EmbeddedStageZero {
                stage_coordinator: Some(_),
                ..
            } => {
                // Projected positions are only known after native media prefill.
                // Without an upfront bound, the first iteration cannot be admitted.
                return Err(InferenceError::unsupported(
                    "stage authorization requires a text-only prompt",
                ));
            }
            InferenceBackendMode::EmbeddedStageZero {
                config,
                activation_width,
                downstream_wire_condition,
                lane_pool,
                prediction_returns,
                ..
            } if config.downstream.is_some() => {
                let lane_pool = lane_pool.ok_or_else(|| {
                    InferenceError::backend("embedded stage 0 has no downstream lane pool")
                })?;
                let prediction_return = prediction_returns
                    .as_ref()
                    .map(|hub| hub.register(ids.request_id, ids.session_id))
                    .transpose()
                    .map_err(openai_backend_error)?;
                let emulation_active = emulation_generation_active(hook_request.as_ref(), &prompt);
                return self.generate_split_multimodal_text(
                    SplitMultimodalGeneration {
                        prompt,
                        max_tokens,
                        stop,
                        sampling,
                        cancellation,
                        ids,
                        config,
                        activation_width,
                        downstream_wire_condition,
                        lane_pool,
                        prediction_return,
                        emulation_active,
                    },
                    on_text_chunk,
                );
            }
            _ => {}
        }

        match &self.mode {
            InferenceBackendMode::LocalRuntime => {}
            InferenceBackendMode::EmbeddedStageZero { config, .. }
                if config.downstream.is_none() => {}
            InferenceBackendMode::EmbeddedStageZero { .. } => {
                return Err(InferenceError::unsupported(
                    "multimodal requests require an embedded stage-0 runtime",
                ));
            }
        }

        // Media embeddings do not have token IDs. The receipt binds the exact
        // target-tokenized rendered prompt text that selects their positions.
        let receipt_prompt_token_ids = self
            .generation_receipt
            .as_ref()
            .map(|_| self.tokenize(&prompt.text))
            .transpose()?
            .map(Arc::<[i32]>::from);
        let lifecycle_prompt_token_ids = self
            .generation_lifecycle
            .as_ref()
            .map(|_| self.tokenize(&prompt.text))
            .transpose()?
            .unwrap_or_default();
        let mut lifecycle = GenerationLifecycleState::new(
            self.generation_lifecycle.as_ref(),
            ids.request_id,
            ids.session_id,
            ids.agent_session_id.clone(),
            ids.frontend_request_id,
            &lifecycle_prompt_token_ids,
        );
        let stop_value_storage =
            generation_stop_values(stop, prompt.chat_parse_metadata.as_deref());
        let stop_values = stop_value_storage
            .iter()
            .map(String::as_str)
            .collect::<Vec<_>>();
        let emulation_active = emulation_generation_active(hook_request.as_ref(), &prompt);
        let session_id = ids.session_label.clone();
        let signal_window_tokens = self.generation_signal_window_tokens();
        let mut prefill_token_count = 0usize;
        let mut receipt = MultimodalReceipt::default();
        let mut receipt_started = false;
        let mut collector =
            TextGenerationCollector::new(self.model_reader(), stop_values, on_text_chunk)?
                .with_reported_stops(reported_stop_count(stop))
                .with_emulation_stop(emulation_active)
                .with_ignore_eos(sampling.ignore_eos);
        let (result, mut session_cleanup) = LocalSessionCleanupGuard::run(
            || self.cleanup_local_generation_session(&session_id, &ids),
            || {
                let (prefill, token_signal, signal_window) = self.prefill_local_media(
                    &prompt,
                    &session_id,
                    &sampling,
                    &ids,
                    signal_window_tokens,
                )?;
                prefill_token_count = prefill.token_count;
                let max_tokens = max_tokens.resolve(prefill.position as usize, self.ctx_size)?;
                receipt.observation = self.generation_receipt.as_ref().map(|config| {
                    config.observation(
                        usize::try_from(max_tokens)
                            .expect("supported targets represent u32 token budgets as usize"),
                    )
                });

                self.evict_local_media_headroom(&session_id)?;

                if let (Some(config), Some(prompt_token_ids)) = (
                    self.generation_receipt.as_ref(),
                    receipt_prompt_token_ids.as_ref(),
                ) {
                    config.begin(GenerationStart {
                        request_id: ids.request_id,
                        session_id: ids.session_id,
                        agent_session_id: ids.agent_session_id.clone(),
                        prompt_token_ids: Arc::clone(prompt_token_ids),
                        frontend_request_id: ids.frontend_request_id,
                    });
                    receipt_started = true;
                }

                self.decode_local_media(
                    LocalMediaDecode {
                        ids: &ids,
                        session_id: &session_id,
                        sampling: &sampling,
                        cancellation,
                        hook_request,
                        hook_runtime,
                        max_tokens,
                        signal_window_tokens,
                    },
                    LocalMediaSample {
                        token: prefill.first_token,
                        token_signal,
                        signal_window,
                    },
                    &mut collector,
                    &mut lifecycle,
                    &mut receipt,
                )
            },
        );
        let cancelled = receipt.cancelled || is_cancelled_error(&result);
        let completed = result.is_ok() || cancelled;
        if cancelled {
            lifecycle.mark_cancelled();
        }
        complete_generation_before_cleanup(
            result,
            || {
                let receipt_result = if receipt_started {
                    self.finalize_generation_receipt(
                        LocalGenerationReceiptFinalization {
                            session_label: &session_id,
                            request_id: ids.request_id,
                            session_id: ids.session_id,
                            agent_session_id: ids.agent_session_id.as_deref(),
                            prompt_token_ids: receipt_prompt_token_ids.unwrap_or_default(),
                            observation: receipt.observation,
                            cancelled,
                            model_generation_elapsed: receipt
                                .model_generation_elapsed
                                .or_else(|| cancelled.then_some(std::time::Duration::ZERO)),
                            frontend_request_id: ids.frontend_request_id,
                        },
                        completed,
                    )
                } else {
                    Ok(())
                };
                lifecycle.finish(completed);
                receipt_result
            },
            || session_cleanup.cleanup(),
        )?;
        collector.finish(prefill_token_count, GenerationCacheStats::default())
    }

    fn prefill_local_media(
        &self,
        prompt: &PreparedGenerationPrompt,
        session_id: &str,
        sampling: &SamplingConfig,
        ids: &InferenceGenerationIds,
        signal_window_tokens: u32,
    ) -> InferenceResult<(
        MediaPrefill,
        Option<TokenSignal>,
        Option<GenerationSignalWindow>,
    )> {
        let prefill_timer = PhaseTimer::start();
        let scheduler_session_id = session_id.to_owned();
        let scheduler_prompt = prompt.clone();
        let scheduler_sampling = sampling.clone();
        let outcome = self.iteration_scheduler.execute_runtime_timed(
            "openai-media-prefill",
            move |runtime| {
                if !runtime.has_media_projector() {
                    return Err(InferenceError::invalid_request(
                        "multimodal request requires a configured projector",
                    ));
                }
                let runtime_sessions_before = runtime.session_stats();
                let prefill = runtime
                    .prefill_media(
                        &scheduler_session_id,
                        &scheduler_prompt.text,
                        &scheduler_prompt.media,
                        scheduler_sampling.enabled.then_some(&scheduler_sampling),
                    )
                    .map_err(openai_media_error)?;
                let token_signal = runtime.last_token_signal(&scheduler_session_id).ok();
                let signal_window = runtime
                    .signal_window(&scheduler_session_id, signal_window_tokens)
                    .ok();
                let runtime_sessions_after = runtime.session_stats();
                Ok((
                    prefill,
                    token_signal,
                    signal_window,
                    runtime_sessions_before,
                    runtime_sessions_after,
                ))
            },
        )?;
        let lock_wait_ms = outcome.runtime_lock_wait_ms;
        let runtime_lock_hold_ms = outcome.runtime_lock_hold_ms;
        let (prefill, token_signal, signal_window, runtime_sessions_before, runtime_sessions_after) =
            outcome.value;
        let mut attrs = self.openai_attrs(ids);
        attrs.insert(
            "llama_stage.prefill_token_count".to_string(),
            json!(prefill.token_count),
        );
        attrs.insert(
            "llama_stage.prefill_position".to_string(),
            json!(prefill.position),
        );
        attrs.insert(
            "llama_stage.media_item_count".to_string(),
            json!(prompt.media.len()),
        );
        attrs.insert(
            "llama_stage.runtime_lock_wait_ms".to_string(),
            json!(lock_wait_ms),
        );
        attrs.insert(
            "llama_stage.runtime_lock_hold_ms".to_string(),
            json!(runtime_lock_hold_ms),
        );
        attrs.insert("llama_stage.runtime_lock_acquires".to_string(), json!(1));
        Self::insert_runtime_session_stats(
            &mut attrs,
            "llama_stage.runtime_sessions_before",
            &runtime_sessions_before,
        );
        Self::insert_runtime_session_stats(
            &mut attrs,
            "llama_stage.runtime_sessions_after",
            &runtime_sessions_after,
        );
        self.emit_openai_phase("stage.openai_media_prefill", prefill_timer, attrs);
        Ok((prefill, token_signal, signal_window))
    }

    fn evict_local_media_headroom(&self, session_id: &str) -> InferenceResult<()> {
        // Proactive eviction: free one native decode batch worth of resident
        // prefix KV cells for grammar-triggered retries during the coming
        // decode loop.
        let mut proactive_eviction_status = "disabled";
        let mut proactive_eviction_error_kind_attr = None;
        let mut proactive_eviction_target_tokens = 0_u64;
        let mut proactive_evicted_entries = 0_usize;
        let mut proactive_evicted_tokens = 0_u64;
        let mut proactive_eviction_error = None;
        if let Some(kv) = self.kv.as_ref() {
            let scheduler_kv = Arc::clone(kv);
            let scheduler_session_id = session_id.to_owned();
            match self.iteration_scheduler.execute_runtime(
                "openai-proactive-eviction",
                move |runtime| {
                    scheduler_kv
                        .evict_resident_prefix_for_decode_batch(runtime, &scheduler_session_id)
                        .map_err(|error| {
                            skippy_inference_api::InferenceError::backend(error.to_string())
                        })
                },
            ) {
                Ok(eviction) => {
                    proactive_eviction_status = if eviction.evicted_entries > 0 {
                        "evicted"
                    } else {
                        "noop"
                    };
                    proactive_eviction_target_tokens = eviction.target_tokens;
                    proactive_evicted_entries = eviction.evicted_entries;
                    proactive_evicted_tokens = eviction.evicted_tokens;
                }
                Err(error) => {
                    proactive_eviction_status = "error";
                    proactive_eviction_error_kind_attr = Some("scheduler_runtime_error");
                    proactive_eviction_error = Some(
                        anyhow!(error.to_string())
                            .context("evict resident-prefix KV before multimodal OpenAI decode"),
                    );
                }
            }
        }
        self.telemetry.emit(
            "stage.openai_kv_record_decision",
            proactive_eviction_attrs(
                proactive_eviction_status,
                proactive_eviction_error_kind_attr,
                proactive_eviction_target_tokens,
                proactive_evicted_entries,
                proactive_evicted_tokens,
            ),
        );
        if let Some(error) = proactive_eviction_error {
            return Err(openai_backend_error(error));
        }

        Ok(())
    }

    fn decode_local_media<F: FnMut(&str) -> InferenceResult<()>>(
        &self,
        mut execution: LocalMediaDecode<'_>,
        sample: LocalMediaSample,
        collector: &mut TextGenerationCollector<'_, F>,
        lifecycle: &mut GenerationLifecycleState,
        receipt: &mut MultimodalReceipt,
    ) -> InferenceResult<()> {
        let mut hook_request = execution.hook_request.take();
        let decode_timer = PhaseTimer::start();
        let ids = execution.ids;
        // Batches canonical tokens to the progress cadence instead
        // of submitting one observation per decoded token. Holds the
        // receipt config for its whole life so an early `?` return
        // out of this loop still flushes.
        let mut commit_batcher = GenerationCommitBatcher::new(
            self.generation_receipt.as_ref(),
            ids.request_id,
            ids.session_id,
        );
        let mut decoded_tokens = 0usize;
        let LocalMediaSample {
            token: mut current,
            mut token_signal,
            mut signal_window,
        } = sample;
        let mut metrics = LocalDecodeMetrics::default();
        let mut post_prefill_hook_checked = false;
        let mut last_mid_generation_hook_at = None;

        let decode_result = (|| -> InferenceResult<()> {
            while decoded_tokens < execution.max_tokens as usize {
                if execution
                    .cancellation
                    .is_some_and(skippy_inference_api::CancellationToken::is_cancelled)
                {
                    receipt.cancelled = true;
                    break;
                }
                if let Some(injected_current) = self.maybe_run_generation_hooks(
                    execution.session_id,
                    &mut hook_request,
                    execution.hook_runtime.as_ref(),
                    decoded_tokens,
                    &mut post_prefill_hook_checked,
                    &mut last_mid_generation_hook_at,
                    token_signal.take(),
                    signal_window.take(),
                )? {
                    current = injected_current;
                    continue;
                }
                if let Some(observation) = receipt.observation.as_mut() {
                    observation.record_token(current, ids.request_started_at.elapsed());
                }
                commit_batcher.commit(current, ids.request_started_at.elapsed());
                lifecycle.commit(current, ids.request_started_at.elapsed());
                self.generation_limit.record_output_token();
                if collector.push_token(current)? == TokenControl::Stop {
                    if let Some(observation) = receipt.observation.as_mut() {
                        observation.mark_callback_stop();
                    }
                    lifecycle.mark_callback_stop();
                    decoded_tokens += 1;
                    break;
                }
                decoded_tokens += 1;
                if decoded_tokens >= execution.max_tokens as usize {
                    break;
                }

                let next = self.decode_local_media_step(
                    &execution,
                    current,
                    decoded_tokens,
                    &mut metrics,
                )?;
                current = next.token;
                token_signal = next.token_signal;
                signal_window = next.signal_window;
            }
            Ok(())
        })();
        // Before any terminal, so the final partial batch publishes
        // ahead of `finished`/`abort` rather than being rejected as
        // settled behind it.
        commit_batcher.flush();
        receipt.model_generation_elapsed = Some(decode_timer.start_instant.elapsed());
        decode_result?;
        let mut attrs = self.openai_attrs(ids);
        attrs.insert(
            "llama_stage.decode_token_count".to_string(),
            json!(decoded_tokens),
        );
        attrs.insert(
            "llama_stage.runtime_lock_wait_ms".to_string(),
            json!(metrics.runtime_lock_wait_ms),
        );
        attrs.insert(
            "llama_stage.runtime_lock_wait_max_ms".to_string(),
            json!(metrics.runtime_lock_wait_max_ms),
        );
        attrs.insert(
            "llama_stage.runtime_lock_hold_ms".to_string(),
            json!(metrics.runtime_lock_hold_ms),
        );
        attrs.insert(
            "llama_stage.runtime_lock_hold_max_ms".to_string(),
            json!(metrics.runtime_lock_hold_max_ms),
        );
        attrs.insert(
            "llama_stage.runtime_lock_acquires".to_string(),
            json!(metrics.runtime_lock_acquires),
        );
        if let Some(stats) = metrics.runtime_sessions_before.as_ref() {
            Self::insert_runtime_session_stats(
                &mut attrs,
                "llama_stage.runtime_sessions_before",
                stats,
            );
        }
        if let Some(stats) = metrics.runtime_sessions_after.as_ref() {
            Self::insert_runtime_session_stats(
                &mut attrs,
                "llama_stage.runtime_sessions_after",
                stats,
            );
        }
        self.emit_openai_summary("stage.openai_decode", decode_timer, attrs);
        Ok(())
    }

    fn decode_local_media_step(
        &self,
        execution: &LocalMediaDecode<'_>,
        current: i32,
        decode_step: usize,
        metrics: &mut LocalDecodeMetrics,
    ) -> InferenceResult<LocalMediaSample> {
        let signal_window_tokens = execution.signal_window_tokens;
        let token_timer = PhaseTimer::start();
        let token_runtime_lock_wait_ms;
        let token_runtime_lock_hold_ms;
        let token_signal_next;
        let signal_window_next;
        let predicted = {
            let scheduler_session_id = execution.session_id.to_owned();
            let scheduler_sampling = execution.sampling.clone();
            let outcome = self.iteration_scheduler.execute_runtime_timed(
                "openai-media-decode",
                move |runtime| {
                    let sessions_before = runtime.session_stats();
                    let predicted = runtime
                        .decode_sampled(
                            &scheduler_session_id,
                            current,
                            scheduler_sampling.enabled.then_some(&scheduler_sampling),
                        )
                        .map_err(openai_backend_error)?;
                    let token_signal = runtime.last_token_signal(&scheduler_session_id).ok();
                    let signal_window = runtime
                        .signal_window(&scheduler_session_id, signal_window_tokens)
                        .ok();
                    let sessions_after = runtime.session_stats();
                    Ok((
                        predicted,
                        token_signal,
                        signal_window,
                        sessions_before,
                        sessions_after,
                    ))
                },
            )?;
            token_runtime_lock_wait_ms = outcome.runtime_lock_wait_ms;
            metrics.runtime_lock_wait_ms += token_runtime_lock_wait_ms;
            metrics.runtime_lock_wait_max_ms = metrics
                .runtime_lock_wait_max_ms
                .max(token_runtime_lock_wait_ms);
            metrics.runtime_lock_acquires += 1;
            token_runtime_lock_hold_ms = outcome.runtime_lock_hold_ms;
            metrics.runtime_lock_hold_ms += token_runtime_lock_hold_ms;
            metrics.runtime_lock_hold_max_ms = metrics
                .runtime_lock_hold_max_ms
                .max(token_runtime_lock_hold_ms);
            let (predicted, next_signal, next_window, sessions_before, sessions_after) =
                outcome.value;
            metrics
                .runtime_sessions_before
                .get_or_insert(sessions_before);
            metrics.runtime_sessions_after = Some(sessions_after);
            token_signal_next = next_signal;
            signal_window_next = next_window;
            predicted
        };
        let mut token_attrs = self.openai_attrs(execution.ids);
        token_attrs.insert("llama_stage.decode_step".to_string(), json!(decode_step));
        token_attrs.insert(
            "llama_stage.stage0_compute_ms".to_string(),
            json!(token_timer.elapsed_ms()),
        );
        token_attrs.insert(
            "llama_stage.runtime_lock_wait_ms".to_string(),
            json!(token_runtime_lock_wait_ms),
        );
        token_attrs.insert(
            "llama_stage.runtime_lock_hold_ms".to_string(),
            json!(token_runtime_lock_hold_ms),
        );
        token_attrs.insert("llama_stage.predicted_token".to_string(), json!(predicted));
        token_attrs.insert("llama_stage.message_kind".to_string(), json!("DecodeToken"));
        self.emit_openai_phase("stage.openai_decode_token", token_timer, token_attrs);
        Ok(LocalMediaSample {
            token: predicted,
            token_signal: token_signal_next,
            signal_window: signal_window_next,
        })
    }
}
