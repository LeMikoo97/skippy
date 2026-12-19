use std::time::Duration;

use serde_json::json;
use skippy_inference_api::InferenceResult;

use crate::frontend::generation::{
    GenerationCacheStats, LocalGeneration, PhaseTimer, StageOpenAiBackend, TokenControl,
    decode_token_phase,
};
use crate::frontend::iteration_scheduler::DirectDecodeStreamRequest;
use crate::frontend::iteration_scheduler::iteration_work::{IterationWork, StepRequestMeta};
use crate::frontend::{NativeMtpDraft, NativeMtpDraftOrigin};

use super::token_generation::{DecodeState, decode_native_mtp};

fn apply_capture_mode_update(
    runtime: &mut crate::runtime_state::RuntimeState,
    sid: &str,
    update: super::dflash_decode::CaptureModeUpdate,
) {
    let mode = match &update {
        super::dflash_decode::CaptureModeUpdate::Active => {
            skippy_runtime::DFlashCaptureMode::Active
        }
        super::dflash_decode::CaptureModeUpdate::Suspend(session) => match session.pause_token() {
            Some(token) => skippy_runtime::DFlashCaptureMode::SuspendedClearDraftKv(token),
            None => skippy_runtime::DFlashCaptureMode::Active,
        },
    };
    runtime.dflash_set_capture_mode(sid, mode);
}

fn compose_before_decode(
    before_headroom: Option<crate::frontend::iteration_scheduler::DirectBeforeExecute>,
    capture_mode: Option<(super::dflash_decode::CaptureModeUpdate, String)>,
) -> Option<crate::frontend::iteration_scheduler::DirectBeforeExecute> {
    match (before_headroom, capture_mode) {
        (None, None) => None,
        (Some(headroom), None) => Some(headroom),
        (None, Some((update, sid))) => Some(Box::new(move |runtime| {
            apply_capture_mode_update(runtime, &sid, update);
            Ok(())
        })),
        (Some(headroom), Some((update, sid))) => Some(Box::new(move |runtime| {
            headroom(runtime)?;
            apply_capture_mode_update(runtime, &sid, update);
            Ok(())
        })),
    }
}

struct ScheduledDecode {
    predicted: i32,
    native_mtp_draft: Option<NativeMtpDraft>,
    token_batch_size: usize,
    token_batch_wait_ms: f64,
    token_runtime_lock_wait_ms: f64,
    token_runtime_lock_hold_ms: f64,
}

impl StageOpenAiBackend {
    pub(in crate::frontend) fn generation_signal_window_tokens(&self) -> u32 {
        match &self.mode {
            crate::frontend::InferenceBackendMode::EmbeddedStageZero { config, .. } => {
                config.generation_signal_window.unwrap_or(16)
            }
            crate::frontend::InferenceBackendMode::LocalRuntime => {
                self.config.generation_signal_window.unwrap_or(16)
            }
        }
    }

    pub(super) fn decode_one_token(
        &self,
        request: &LocalGeneration<'_>,
        session_id: &str,
        state: &mut DecodeState,
        emit_token: &mut impl FnMut(i32) -> InferenceResult<TokenControl>,
    ) -> InferenceResult<TokenControl> {
        let decode_step = state.decoded_tokens;
        let token_timer = PhaseTimer::start();
        let decoding = state
            .emit_token_debug
            .then(|| self.enter_openai_phase(&token_timer))
            .flatten();
        let decode_call_timer = PhaseTimer::start();
        let ScheduledDecode {
            predicted,
            mut native_mtp_draft,
            token_batch_size,
            token_batch_wait_ms,
            token_runtime_lock_wait_ms,
            token_runtime_lock_hold_ms,
        } = self.schedule_single_decode(request, session_id, state)?;
        state.current = predicted;
        if let Some(dflash) = state.dflash.as_mut() {
            dflash.finish_serial_compute(
                self.generation_limit.generation_load(),
                token_batch_size,
                token_runtime_lock_hold_ms * 1000.0 / token_batch_size.max(1) as f64,
            );
        }
        if native_mtp_draft
            .as_ref()
            .is_some_and(|draft: &NativeMtpDraft| {
                draft.tokens.len() < state.native_mtp_options.min_draft_tokens
            })
        {
            native_mtp_draft = None;
        }
        let is_first_draft = state.decoded_tokens == 0;
        let draft_origin = if is_first_draft {
            NativeMtpDraftOrigin::InitialSerial
        } else {
            NativeMtpDraftOrigin::SerialAfterGap
        };
        let native_mtp_decision = request.native_mtp_enabled.then(|| {
            state
                .native_mtp
                .observe_target_token(state.current, 0, native_mtp_draft, draft_origin)
        });
        state.runtime_lock_wait_ms += token_runtime_lock_wait_ms;
        state.runtime_lock_wait_max_ms = state
            .runtime_lock_wait_max_ms
            .max(token_runtime_lock_wait_ms);
        state.runtime_lock_hold_ms += token_runtime_lock_hold_ms;
        state.runtime_lock_hold_max_ms = state
            .runtime_lock_hold_max_ms
            .max(token_runtime_lock_hold_ms);
        state.runtime_lock_acquires += 1;
        let token_decode_ms = if state.emit_token_debug {
            decode_call_timer.elapsed_ms()
        } else {
            0.0
        };
        let (token_signal, signal_window, token_signal_ms) = if state.generation_hooks_active {
            let signal_timer = PhaseTimer::start();
            let scheduler_session_id = session_id.to_string();
            let signal_window_tokens = self.generation_signal_window_tokens();
            let (sessions_before, token_signal, signal_window, sessions_after) = self
                .iteration_scheduler
                .execute_runtime("generation-hook-signals", move |runtime| {
                    let sessions_before = runtime.session_stats();
                    let token_signal = runtime.last_token_signal(&scheduler_session_id).ok();
                    let signal_window = runtime
                        .signal_window(&scheduler_session_id, signal_window_tokens)
                        .ok();
                    let sessions_after = runtime.session_stats();
                    Ok((sessions_before, token_signal, signal_window, sessions_after))
                })?;
            state.runtime_sessions_before.get_or_insert(sessions_before);
            state.runtime_sessions_after = Some(sessions_after);
            (token_signal, signal_window, signal_timer.elapsed_ms())
        } else {
            (None, None, 0.0)
        };
        let injected_current = if state.generation_hooks_active {
            self.maybe_run_generation_hooks(
                session_id,
                &mut state.hook_request,
                state.hook_runtime.as_ref(),
                state.decoded_tokens,
                &mut state.post_prefill_hook_checked,
                &mut state.last_mid_generation_hook_at,
                token_signal,
                signal_window,
            )?
        } else {
            None
        };
        if let Some(injected_current) = injected_current {
            state.current = injected_current;
            return Ok(TokenControl::Continue);
        }
        state.decoded_tokens += 1;
        state.generated_token_ids.push(state.current);
        if let Some(committed_token_ids) = state.linear_context_tokens.as_mut() {
            committed_token_ids.push(state.current);
        }
        drop(decoding);
        if state.emit_token_debug {
            let mut token_attrs = self.openai_attrs(request.ids);
            token_attrs.insert("llama_stage.decode_step".to_string(), json!(decode_step));
            token_attrs.insert(
                "llama_stage.decode_token_phase".to_string(),
                json!(decode_token_phase(
                    u32::try_from(decode_step).unwrap_or(u32::MAX)
                )),
            );
            token_attrs.insert(
                "llama_stage.stage0_compute_ms".to_string(),
                json!(token_timer.elapsed_ms()),
            );
            token_attrs.insert(
                "llama_stage.decode_call_ms".to_string(),
                json!(token_decode_ms),
            );
            token_attrs.insert(
                "llama_stage.decode_batch_size".to_string(),
                json!(token_batch_size),
            );
            token_attrs.insert(
                "llama_stage.decode_batch_wait_ms".to_string(),
                json!(token_batch_wait_ms),
            );
            token_attrs.insert("llama_stage.signal_ms".to_string(), json!(token_signal_ms));
            token_attrs.insert(
                "llama_stage.runtime_lock_wait_ms".to_string(),
                json!(token_runtime_lock_wait_ms),
            );
            token_attrs.insert(
                "llama_stage.runtime_lock_hold_ms".to_string(),
                json!(token_runtime_lock_hold_ms),
            );
            token_attrs.insert(
                "llama_stage.predicted_token".to_string(),
                json!(state.current),
            );
            if let Some(native_mtp_decision) = native_mtp_decision {
                token_attrs.insert(
                    "llama_stage.native_mtp.verification".to_string(),
                    json!(native_mtp_decision.label()),
                );
            }
            token_attrs.insert("llama_stage.message_kind".to_string(), json!("DecodeToken"));
            self.emit_openai_phase("stage.openai_decode_token", token_timer, token_attrs);
        }
        emit_token(state.current)
    }

    pub(super) fn decode_token_stream(
        &self,
        request: &LocalGeneration<'_>,
        session_id: &str,
        state: &mut DecodeState,
        receipt_cancelled: &mut bool,
        emit_token: &mut impl FnMut(i32) -> InferenceResult<TokenControl>,
    ) -> InferenceResult<()> {
        debug_assert!(state.dflash.is_none());
        let max_steps = (request.max_tokens as usize).saturating_sub(state.decoded_tokens);
        if max_steps == 0 {
            return Ok(());
        }
        let before_decode = self.take_pending_decode_headroom(session_id, state);
        let step_meta = StepRequestMeta {
            produced_tokens: u32::try_from(state.decoded_tokens).unwrap_or(u32::MAX),
            context_tokens: request
                .prompt_token_ids
                .len()
                .saturating_add(state.decoded_tokens),
            output_bound: std::num::NonZeroU32::new(request.max_tokens),
            ..StepRequestMeta::default()
        };
        let result = self.iteration_scheduler.execute_decode_stream(
            DirectDecodeStreamRequest {
                session_id,
                initial_token: state.current,
                max_steps,
                sampling: request.sampling.enabled.then_some(request.sampling),
                ignore_eos: request.sampling.ignore_eos,
                step_meta,
                cancellation: request.cancellation,
                before_execute: before_decode,
            },
            |outcome| {
                let decode_step = state.decoded_tokens;
                let token_timer = PhaseTimer::start();
                let decoding = state
                    .emit_token_debug
                    .then(|| self.enter_openai_phase(&token_timer))
                    .flatten();
                state.current = outcome.predicted;
                state.runtime_lock_wait_ms += outcome.runtime_lock_wait_ms;
                state.runtime_lock_wait_max_ms = state
                    .runtime_lock_wait_max_ms
                    .max(outcome.runtime_lock_wait_ms);
                state.runtime_lock_hold_ms += outcome.runtime_lock_hold_ms;
                state.runtime_lock_hold_max_ms = state
                    .runtime_lock_hold_max_ms
                    .max(outcome.runtime_lock_hold_ms);
                state.runtime_lock_acquires += 1;
                state.decoded_tokens += 1;
                state.generated_token_ids.push(state.current);
                drop(decoding);
                if state.emit_token_debug {
                    let mut token_attrs = self.openai_attrs(request.ids);
                    token_attrs.insert("llama_stage.decode_step".to_string(), json!(decode_step));
                    token_attrs.insert(
                        "llama_stage.decode_token_phase".to_string(),
                        json!(decode_token_phase(
                            u32::try_from(decode_step).unwrap_or(u32::MAX)
                        )),
                    );
                    token_attrs.insert(
                        "llama_stage.decode_call_ms".to_string(),
                        json!(outcome.elapsed_ms),
                    );
                    token_attrs.insert(
                        "llama_stage.decode_batch_size".to_string(),
                        json!(outcome.batch_size),
                    );
                    token_attrs.insert(
                        "llama_stage.decode_batch_wait_ms".to_string(),
                        json!(outcome.batch_wait_ms),
                    );
                    token_attrs.insert("llama_stage.signal_ms".to_string(), json!(0.0));
                    token_attrs.insert(
                        "llama_stage.runtime_lock_wait_ms".to_string(),
                        json!(outcome.runtime_lock_wait_ms),
                    );
                    token_attrs.insert(
                        "llama_stage.runtime_lock_hold_ms".to_string(),
                        json!(outcome.runtime_lock_hold_ms),
                    );
                    token_attrs.insert(
                        "llama_stage.predicted_token".to_string(),
                        json!(state.current),
                    );
                    token_attrs
                        .insert("llama_stage.message_kind".to_string(), json!("DecodeToken"));
                    self.emit_openai_phase("stage.openai_decode_token", token_timer, token_attrs);
                }
                let control = emit_token(state.current)?;
                if control == TokenControl::Stop {
                    state.stopped = true;
                }
                Ok(control)
            },
        );
        match result {
            Ok(undelivered) => {
                super::token_generation::include_undelivered_samples(
                    &mut state.decoded_tokens,
                    &mut state.generated_token_ids,
                    &undelivered,
                );
                Ok(())
            }
            Err(error) => {
                if request
                    .cancellation
                    .is_some_and(skippy_inference_api::CancellationToken::is_cancelled)
                {
                    *receipt_cancelled = true;
                }
                Err(error)
            }
        }
    }

    fn schedule_single_decode(
        &self,
        request: &LocalGeneration<'_>,
        session_id: &str,
        state: &mut DecodeState,
    ) -> InferenceResult<ScheduledDecode> {
        let before_headroom = self.take_pending_decode_headroom(session_id, state);
        let capture_mode = state
            .dflash
            .as_mut()
            .and_then(super::dflash_decode::DFlashDecodeState::take_capture_mode_update)
            .map(|mode| (mode, session_id.to_string()));
        let before_decode = compose_before_decode(before_headroom, capture_mode);
        let scheduled = if request.native_mtp_enabled {
            let session_id = session_id.to_string();
            let sampling = request.sampling.enabled.then_some(request.sampling.clone());
            let max_draft_tokens = state.native_mtp_options.max_draft_tokens;
            let current = state.current;
            let outcome = self.iteration_scheduler.execute_global_mutation_timed(
                "native-mtp-decode",
                move |runtime| {
                    if let Some(before_decode) = before_decode {
                        before_decode(runtime)?;
                    }
                    decode_native_mtp(
                        runtime.runtime_mut(),
                        &session_id,
                        current,
                        sampling.as_ref(),
                        max_draft_tokens,
                    )
                },
            )?;
            let (predicted, draft) = outcome.value;
            let native_mtp_draft = draft;
            let token_batch_size = 1;
            let token_batch_wait_ms = outcome.queue_wait_ms;
            let token_runtime_lock_wait_ms = outcome.runtime_lock_wait_ms;
            let token_runtime_lock_hold_ms = outcome.runtime_lock_hold_ms;
            ScheduledDecode {
                predicted,
                native_mtp_draft,
                token_batch_size,
                token_batch_wait_ms,
                token_runtime_lock_wait_ms,
                token_runtime_lock_hold_ms,
            }
        } else {
            let channel = state
                .direct_iteration_channel
                .get_or_insert_with(|| self.iteration_scheduler.direct_iteration_channel());
            let step_meta = StepRequestMeta {
                produced_tokens: u32::try_from(state.decoded_tokens).unwrap_or(u32::MAX),
                context_tokens: request
                    .prompt_token_ids
                    .len()
                    .saturating_add(state.decoded_tokens),
                output_bound: request.token_limit().decode_bound(),
                ..StepRequestMeta::default()
            };
            let outcome = self
                .iteration_scheduler
                .execute_iteration_with_meta_and_before_execute(
                    channel,
                    session_id,
                    &[state.current],
                    &[],
                    request.sampling.enabled.then_some(request.sampling),
                    true,
                    IterationWork::Generation,
                    step_meta,
                    None,
                    request.cancellation,
                    before_decode,
                )?;
            ScheduledDecode {
                predicted: outcome.predicted,
                native_mtp_draft: None,
                token_batch_size: outcome.batch_size,
                token_batch_wait_ms: outcome.batch_wait_ms,
                token_runtime_lock_wait_ms: outcome.runtime_lock_wait_ms,
                token_runtime_lock_hold_ms: outcome.runtime_lock_hold_ms,
            }
        };
        Ok(scheduled)
    }

    pub(super) fn emit_decode_summary(
        &self,
        request: &LocalGeneration<'_>,
        state: &mut DecodeState,
        cache_stats: &mut GenerationCacheStats,
        decode_timer: PhaseTimer,
    ) -> InferenceResult<Duration> {
        let mut attrs = self.openai_attrs(request.ids);
        attrs.insert(
            "llama_stage.decode_token_count".to_string(),
            json!(state.decoded_tokens),
        );
        attrs.insert(
            "llama_stage.runtime_lock_wait_ms".to_string(),
            json!(state.runtime_lock_wait_ms),
        );
        attrs.insert(
            "llama_stage.runtime_lock_wait_max_ms".to_string(),
            json!(state.runtime_lock_wait_max_ms),
        );
        attrs.insert(
            "llama_stage.runtime_lock_hold_ms".to_string(),
            json!(state.runtime_lock_hold_ms),
        );
        attrs.insert(
            "llama_stage.runtime_lock_hold_max_ms".to_string(),
            json!(state.runtime_lock_hold_max_ms),
        );
        attrs.insert(
            "llama_stage.runtime_lock_acquires".to_string(),
            json!(state.runtime_lock_acquires),
        );
        if let Some(stats) = state.runtime_sessions_before.as_ref() {
            Self::insert_runtime_session_stats(
                &mut attrs,
                "llama_stage.runtime_sessions_before",
                stats,
            );
        }
        if let Some(stats) = state.runtime_sessions_after.as_ref() {
            Self::insert_runtime_session_stats(
                &mut attrs,
                "llama_stage.runtime_sessions_after",
                stats,
            );
        }
        request.speculative.insert_telemetry_attrs(&mut attrs);
        let native_mtp_stats = state.native_mtp.stats();
        cache_stats.native_mtp_stats = native_mtp_stats;
        let model_generation_elapsed = decode_timer.start_instant.elapsed();
        cache_stats.predicted_ms = model_generation_elapsed.as_secs_f64() * 1_000.0;
        native_mtp_stats.insert_attrs(&mut attrs);
        if let Some(dflash) = state.dflash.as_ref() {
            dflash.stats.insert_attrs(&mut attrs);
            if dflash.stats.windows > 0 {
                cache_stats.speculative_stats = Some(dflash.stats.clone());
            }
        }
        self.emit_openai_summary("stage.openai_decode", decode_timer, attrs);
        Ok(model_generation_elapsed)
    }
}
