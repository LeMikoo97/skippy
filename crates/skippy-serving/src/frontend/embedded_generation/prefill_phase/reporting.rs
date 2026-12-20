use std::collections::BTreeMap;

use super::*;
use crate::frontend::generation::{ActivationWireStats, attrs_insert_prefill_chunk_policy};

impl EmbeddedPrefill<'_, '_> {
    pub(super) fn report_prefill(
        &self,
        prefill_token_count: usize,
        prefill_timer: PhaseTimer,
        metrics: &EmbeddedPrefillMetrics,
        cache_stats: &mut GenerationCacheStats,
    ) {
        let request = self.request;
        let lane_pool = self.lane_pool;
        let mut prefill_attrs = self.backend.openai_attrs(request.ids);
        prefill_attrs.insert(
            "llama_stage.prefill_token_count".to_string(),
            json!(prefill_token_count),
        );
        prefill_attrs.insert(
            "llama_stage.prefill_chunk_count".to_string(),
            json!(metrics.chunks),
        );
        prefill_attrs.insert(
            "llama_stage.prefill_frame_count".to_string(),
            json!(metrics.frames),
        );
        attrs_insert_prefill_chunk_policy(
            &mut prefill_attrs,
            request.prefill_chunk_policy,
            metrics.min_chunk_size,
            metrics.max_chunk_size,
        );
        prefill_attrs.insert(
            "llama_stage.stage0_compute_ms".to_string(),
            json!(metrics.stage0_compute_ms),
        );
        prefill_attrs.insert(
            "llama_stage.runtime_lock_wait_ms".to_string(),
            json!(metrics.runtime_lock_wait_ms),
        );
        prefill_attrs.insert(
            "llama_stage.runtime_lock_wait_max_ms".to_string(),
            json!(metrics.runtime_lock_wait_max_ms),
        );
        prefill_attrs.insert(
            "llama_stage.runtime_lock_hold_ms".to_string(),
            json!(metrics.runtime_lock_hold_ms),
        );
        prefill_attrs.insert(
            "llama_stage.runtime_lock_hold_max_ms".to_string(),
            json!(metrics.runtime_lock_hold_max_ms),
        );
        prefill_attrs.insert(
            "llama_stage.runtime_lock_acquires".to_string(),
            json!(metrics.runtime_lock_acquires),
        );
        if let Some(stats) = metrics.runtime_sessions_before.as_ref() {
            StageOpenAiBackend::insert_runtime_session_stats(
                &mut prefill_attrs,
                "llama_stage.runtime_sessions_before",
                stats,
            );
        }
        if let Some(stats) = metrics.runtime_sessions_after.as_ref() {
            StageOpenAiBackend::insert_runtime_session_stats(
                &mut prefill_attrs,
                "llama_stage.runtime_sessions_after",
                stats,
            );
        }
        prefill_attrs.insert(
            "llama_stage.forward_write_ms".to_string(),
            json!(metrics.forward_write_ms),
        );
        prefill_attrs.insert(
            "llama_stage.output_activation_bytes".to_string(),
            json!(metrics.output_activation_bytes),
        );
        prefill_attrs.insert(
            "llama_stage.forward_activation_bytes".to_string(),
            json!(metrics.forward_activation_bytes),
        );
        prefill_attrs.insert(
            "llama_stage.downstream_wait_ms".to_string(),
            json!(metrics.downstream_wait_ms),
        );
        prefill_attrs.insert(
            "llama_stage.prefill_edge_write_us_max".to_string(),
            json!(metrics.chain_cache_stats.prefill_edge_write_us_max),
        );
        prefill_attrs.insert(
            "llama_stage.prefill_edge_wait_us_max".to_string(),
            json!(metrics.chain_cache_stats.prefill_edge_wait_us_max),
        );
        prefill_attrs.insert(
            "llama_stage.prefill_edge_total_us_max".to_string(),
            json!(metrics.chain_cache_stats.prefill_edge_total_us_max),
        );
        prefill_attrs.insert(
            "llama_stage.prefill_edge_stage_index".to_string(),
            json!(metrics.chain_cache_stats.prefill_edge_stage_index),
        );
        prefill_attrs.insert(
            "llama_stage.prefill_edge_observation_count".to_string(),
            json!(metrics.chain_cache_stats.prefill_edge_observation_count),
        );
        prefill_attrs.insert(
            "llama_stage.prefill_compute_us_at_slowest_rate".to_string(),
            json!(metrics.chain_cache_stats.prefill_compute_us_at_slowest_rate),
        );
        prefill_attrs.insert(
            "llama_stage.prefill_compute_stage_index".to_string(),
            json!(metrics.chain_cache_stats.prefill_compute_stage_index),
        );
        prefill_attrs.insert(
            "llama_stage.prefill_compute_observation_count".to_string(),
            json!(metrics.chain_cache_stats.prefill_compute_observation_count),
        );
        if let Some(estimate) = lane_pool.prefill_transport_estimate() {
            prefill_attrs.insert(
                "llama_stage.prefill_bottleneck_compute_ms".to_string(),
                json!(estimate.slowest_compute_ms),
            );
            prefill_attrs.insert(
                "llama_stage.prefill_bottleneck_compute_ms_per_token".to_string(),
                json!(estimate.slowest_compute_ms_per_token),
            );
            prefill_attrs.insert(
                "llama_stage.prefill_bottleneck_stage_index".to_string(),
                json!(estimate.bottleneck_stage_index),
            );
            prefill_attrs.insert(
                "llama_stage.prefill_bottleneck_token_count".to_string(),
                json!(estimate.bottleneck_token_count),
            );
        }
        self.insert_prefill_cache_attrs(&mut prefill_attrs, metrics, prefill_token_count);
        cache_stats.prompt_ms = prefill_timer.elapsed_ms();
        cache_stats.activation_wire = Some(ActivationWireStats {
            codec: request
                .config
                .activation_codec_policy
                .identity(request.config.activation_codec),
            prefill_bytes: metrics.forward_activation_bytes,
            decode_bytes: 0,
            dflash_features: None,
        });
        cache_stats.split_prefix_cache = Some(prefix_restore::split_prefix_cache_stats(
            cache_stats.cached_prompt_tokens,
            &metrics.chain_cache_stats,
            metrics.chain_restored_tokens,
            metrics.forward_activation_bytes,
            prefill_token_count,
            request.activation_width,
        ));
        self.backend
            .emit_openai_phase("stage.openai_prefill", prefill_timer, prefill_attrs);
    }

    fn insert_prefill_cache_attrs(
        &self,
        prefill_attrs: &mut BTreeMap<String, serde_json::Value>,
        metrics: &EmbeddedPrefillMetrics,
        prefill_token_count: usize,
    ) {
        let request = self.request;
        prefill_attrs.insert(
            "skippy.prefill_credit_limit".to_string(),
            json!(request.prefill_reply_credit_limit),
        );
        prefill_attrs.insert(
            "skippy.prefill_pending_replies_max".to_string(),
            json!(metrics.reply_credits.pending_max),
        );
        prefill_attrs.insert(
            "skippy.prefill_pending_replies_after".to_string(),
            json!(metrics.reply_credits.pending),
        );
        prefill_attrs.insert(
            "skippy.prefill_credit_wait_count".to_string(),
            json!(metrics.reply_credits.credit_waits),
        );
        prefill_attrs.insert(
            "skippy.prefill_deferred_replies_drained".to_string(),
            json!(metrics.reply_credits.deferred_drained),
        );
        prefill_attrs.insert(
            "skippy.kv.stage0_cache_hits".to_string(),
            json!(metrics.stage0_cache_hits),
        );
        prefill_attrs.insert(
            "skippy.kv.stage0_cache_misses".to_string(),
            json!(metrics.stage0_cache_misses),
        );
        prefill_attrs.insert(
            "skippy.kv.stage0_cache_errors".to_string(),
            json!(metrics.stage0_cache_errors),
        );
        prefill_attrs.insert(
            "skippy.kv.stage0_full_recorded".to_string(),
            json!(metrics.stage0_full_recorded),
        );
        prefill_attrs.insert(
            "skippy.kv.chain_cache_restored".to_string(),
            json!(metrics.chain_cache_restored),
        );
        prefill_attrs.insert(
            "skippy.kv.matched_prefix_tokens".to_string(),
            json!(metrics.chain_restored_tokens),
        );
        prefill_attrs.insert(
            "skippy.kv.suffix_prefill_tokens".to_string(),
            json!(prefill_token_count.saturating_sub(metrics.chain_restored_tokens)),
        );
        prefill_attrs.insert(
            "skippy.kv.chain_cache_hits".to_string(),
            json!(metrics.chain_cache_stats.kv_lookup_hits),
        );
        prefill_attrs.insert(
            "skippy.kv.chain_cache_misses".to_string(),
            json!(metrics.chain_cache_stats.kv_lookup_misses),
        );
        prefill_attrs.insert(
            "skippy.kv.chain_cache_errors".to_string(),
            json!(metrics.chain_cache_stats.kv_lookup_errors),
        );
        prefill_attrs.insert(
            "skippy.kv.chain_cache_hit_stage_mask".to_string(),
            json!(metrics.chain_cache_stats.kv_hit_stage_mask),
        );
        crate::frontend::prefix_cache::insert_chain_prefix_cache_savings_attrs(
            prefill_attrs,
            crate::frontend::prefix_cache::chain_prefix_cache_savings(
                &metrics.chain_cache_stats,
                metrics.chain_restored_tokens,
                request.activation_width,
            ),
        );
    }
}
