//! Use the same chunk and sampling boundaries for cold and cache-aware prefill.
use super::resident_prefill::PromptPrefill;
use crate::frontend::generation::{
    GenerationCacheStats, LocalGeneration, PhaseTimer, StageOpenAiBackend,
};
use crate::frontend::util::{openai_backend_error, saturating_u32};
use serde_json::json;
use skippy_inference_api::InferenceResult;

impl StageOpenAiBackend {
    pub(super) fn prefill_uncached_prompt(
        &self,
        request: &LocalGeneration<'_>,
        session_id: &str,
        cache_stats: &mut GenerationCacheStats,
    ) -> InferenceResult<Option<i32>> {
        let prefill_timer = PhaseTimer::start();
        let _prefill = self.enter_openai_phase(&prefill_timer);
        let emit_debug = self.telemetry.is_debug_enabled();
        let scheduler_session_id = session_id.to_string();
        let (session_batch_size, runtime_sessions_before) = self
            .iteration_scheduler
            .execute_runtime("feature-prefill-admission", move |runtime| {
                runtime
                    .ensure_session_active(&scheduler_session_id)
                    .map_err(openai_backend_error)?;
                let batch_size = runtime
                    .admit_session_batch_size(&scheduler_session_id)
                    .map_err(openai_backend_error)?;
                Ok((batch_size, emit_debug.then(|| runtime.session_stats())))
            })?;
        let prefill_deadline = self.prefill_deadline(request.prompt_token_ids.len());
        let prompt = PromptPrefill::begin(
            session_id,
            request.prompt_token_ids.len(),
            std::num::NonZeroU32::new(request.max_tokens),
            0,
            prefill_deadline,
            request.cancellation,
            self.iteration_scheduler.prefilling(),
        )
        .with_session_batch_size(session_batch_size);
        let outcome = self.prefill_suffix(
            &prompt,
            0,
            None,
            request.prompt_token_ids,
            request.sampling.enabled.then_some(request.sampling),
            true,
        )?;
        let prompt_prefill_sample = outcome.predicted;
        cache_stats.suffix_prefill_tokens = saturating_u32(request.prompt_token_ids.len());
        cache_stats.prompt_ms = prefill_timer.elapsed_ms();
        if let Some(runtime_sessions_before) = runtime_sessions_before {
            let runtime_sessions_after = self
                .iteration_scheduler
                .execute_runtime("feature-prefill-stats-after", |runtime| {
                    Ok(runtime.session_stats())
                })?;
            let mut attrs = self.openai_attrs(request.ids);
            attrs.insert(
                "llama_stage.prefill_token_count".to_string(),
                json!(request.prompt_token_ids.len()),
            );
            attrs.insert(
                "llama_stage.prefill_chunk_count".to_string(),
                json!(outcome.chunk_count),
            );
            attrs.insert(
                "skippy.scheduler.prefill_batch_size_max".to_string(),
                json!(outcome.max_batch_size),
            );
            attrs.insert("skippy.kv.restored_prefill".to_string(), json!(false));
            attrs.insert("skippy.kv.restored_prefill_tokens".to_string(), json!(0));
            attrs.insert(
                "skippy.kv.prefill_suffix_tokens".to_string(),
                json!(request.prompt_token_ids.len()),
            );
            attrs.insert("skippy.kv.recorded_pages".to_string(), json!(0));
            attrs.insert(
                "llama_stage.runtime_lock_wait_ms".to_string(),
                json!(outcome.runtime_lock_wait_ms),
            );
            attrs.insert(
                "llama_stage.runtime_lock_hold_ms".to_string(),
                json!(outcome.runtime_lock_hold_ms),
            );
            attrs.insert(
                "llama_stage.runtime_lock_acquires".to_string(),
                json!(outcome.chunk_count),
            );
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
            self.emit_openai_phase("stage.openai_prefill", prefill_timer, attrs);
        }
        Ok(prompt_prefill_sample)
    }
}
