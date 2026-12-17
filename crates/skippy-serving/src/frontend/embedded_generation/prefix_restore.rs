use super::*;
use crate::frontend::generation::EmbeddedFusedFirstDecode;
use std::net::TcpStream;
use std::sync::Arc;
use std::time::Instant;

pub(super) struct EmbeddedPrefixRestore {
    pub(super) allowed: bool,
    pub(super) chain_cache_restored: bool,
    pub(super) chain_restored_tokens: usize,
    pub(super) chain_cache_stats: StageReplyStats,
    pub(super) fused_first_decode: Option<EmbeddedFusedFirstDecode>,
}

impl StageOpenAiBackend {
    #[allow(clippy::too_many_arguments)]
    pub(super) fn restore_embedded_prefix(
        &self,
        request: &EmbeddedStageZeroGeneration<'_>,
        session_key: &str,
        downstream: &mut TcpStream,
        prefill_tokens: &[i32],
        wire_sampling: Option<WireSamplingConfig>,
        cache_stats: &mut GenerationCacheStats,
    ) -> InferenceResult<EmbeddedPrefixRestore> {
        // A native MTP head keeps sidecar state that a restore cannot rebuild,
        // so native MTP prefills in full. A split DFlash draft also rides the
        // native MTP flag, but its final stage drafts again from the rows
        // decoded after the restore point, so it can take a restored prefix.
        let allowed = prefix_restore_allowed(request);
        let started = Instant::now();
        let mut chain_cache_restored = false;
        let mut chain_restored_tokens = 0usize;
        let mut chain_cache_stats = StageReplyStats::default();
        let mut fused_first_decode = None;

        if !allowed && self.kv.is_some() {
            let mut attrs = self.openai_attrs(request.ids);
            attrs.insert(
                "skippy.kv.decision".to_string(),
                json!("bypass_native_mtp_sidecar"),
            );
            attrs.insert(
                "skippy.kv.prompt_token_count".to_string(),
                json!(prefill_tokens.len()),
            );
            self.telemetry
                .emit("stage.openai_kv_lookup_decision", attrs);
        }

        // The replay, first-token and fused restore paths decode without the
        // split DFlash flag, so a split DFlash request takes the chain prefix
        // restore below and decodes as usual.
        if allowed && request.max_tokens > 0 && request.draft.is_none() && !request.split_dflash() {
            let current = *request
                .prompt_token_ids
                .last()
                .expect("checked non-empty prompt");
            if let Some(cached) =
                self.try_restore_embedded_split_exact_replay(request, session_key, downstream)?
            {
                chain_cache_restored = true;
                chain_restored_tokens = request
                    .prompt_token_ids
                    .len()
                    .saturating_add(cached.predicted_tokens.len().saturating_sub(1));
                chain_cache_stats = cached.reply_stats;
                cache_stats.cached_prompt_tokens = saturating_u32(request.prompt_token_ids.len());
                cache_stats.matched_prefix_tokens = saturating_u32(request.prompt_token_ids.len());
                cache_stats.suffix_prefill_tokens = 0;
                cache_stats.status = "hit";
                cache_stats.hit_kind = Some("chain_exact_replay");
                fused_first_decode = Some(cached);
            } else if let Some(cached) = self.try_restore_embedded_split_full_prompt_first_token(
                request,
                session_key,
                downstream,
            )? {
                chain_cache_restored = true;
                chain_restored_tokens = request.prompt_token_ids.len();
                chain_cache_stats = cached.reply_stats;
                cache_stats.cached_prompt_tokens = saturating_u32(request.prompt_token_ids.len());
                cache_stats.matched_prefix_tokens = saturating_u32(request.prompt_token_ids.len());
                cache_stats.suffix_prefill_tokens = 0;
                cache_stats.status = "hit";
                cache_stats.hit_kind = Some("chain_full_prompt_first_token");
                fused_first_decode = Some(cached);
            } else if let Some(fused) = self.try_restore_embedded_split_prefill_and_decode(
                request,
                session_key,
                downstream,
                prefill_tokens,
                current,
                wire_sampling,
            )? {
                chain_cache_restored = true;
                chain_restored_tokens = prefill_tokens.len();
                chain_cache_stats = fused.reply_stats;
                cache_stats.cached_prompt_tokens = saturating_u32(prefill_tokens.len());
                cache_stats.matched_prefix_tokens = saturating_u32(prefill_tokens.len());
                cache_stats.suffix_prefill_tokens = 0;
                cache_stats.status = "hit";
                cache_stats.hit_kind = Some("chain_fused_exact_prefix");
                fused_first_decode = Some(fused);
            }
        }

        if !chain_cache_restored
            && allowed
            && let Some(restore) = self.try_restore_embedded_split_prefill(
                request,
                session_key,
                downstream,
                chain_restore_tokens(
                    self.kv.as_ref(),
                    request.config.downstream.is_some(),
                    prefill_tokens,
                ),
            )?
        {
            chain_restored_tokens = restore.restored_tokens;
            chain_cache_restored = chain_restored_tokens >= prefill_tokens.len();
            chain_cache_stats = restore.stats;
            cache_stats.cached_prompt_tokens = saturating_u32(chain_restored_tokens);
            cache_stats.matched_prefix_tokens = saturating_u32(chain_restored_tokens);
            cache_stats.suffix_prefill_tokens =
                saturating_u32(prefill_tokens.len().saturating_sub(chain_restored_tokens));
            cache_stats.status = "hit";
            cache_stats.hit_kind = Some("chain_prefix");
        }

        if cache_stats.cached_prompt_tokens > 0 {
            cache_stats.restore_ms = started.elapsed().as_secs_f64() * 1_000.0;
        }

        Ok(EmbeddedPrefixRestore {
            allowed,
            chain_cache_restored,
            chain_restored_tokens,
            chain_cache_stats,
            fused_first_decode,
        })
    }
}

/// The longest prefix a split chain restore may ask every stage to reopen.
///
/// A downstream stage persists only the canonical shared checkpoint of the
/// prompt — one stride below its near-tail grid page — so it can never reopen
/// past that boundary. Stage 0 may hold a longer local entry (the full prompt
/// boundary), and reopening there makes every downstream stage answer
/// `try_restore_short`; the both-stages rule then drops the whole restore and
/// the request re-prefills from zero. Clamp the restore target to the shared
/// checkpoint so every stage reopens the same prefix, exactly as the durable
/// lookup path does.
fn chain_restore_tokens<'a>(
    kv: Option<&Arc<crate::kv_integration::KvStageIntegration>>,
    has_downstream: bool,
    prefill_tokens: &'a [i32],
) -> &'a [i32] {
    let Some(kv) = kv else {
        return prefill_tokens;
    };
    if !has_downstream {
        return prefill_tokens;
    }
    let checkpoint = kv.durable_exact_lookup_token_ids(prefill_tokens);
    &prefill_tokens[..checkpoint.len().min(prefill_tokens.len())]
}

/// Whether a split generation may restore a cached prompt prefix.
pub(super) fn prefix_restore_allowed(request: &EmbeddedStageZeroGeneration<'_>) -> bool {
    restore_allowed(request.native_mtp_enabled, request.split_dflash())
}

fn restore_allowed(native_mtp_enabled: bool, split_dflash: bool) -> bool {
    !native_mtp_enabled || split_dflash
}

/// What a split's prompt-prefix restore saved stage 0, for the response
/// timings: tokens restored on every stage, how many stages hit, and the
/// activation bytes stage 0 still forwarded for the suffix it prefilled.
pub(super) fn split_prefix_cache_stats(
    cached_prompt_tokens: u32,
    chain_stats: &StageReplyStats,
    chain_restored_tokens: usize,
    forwarded_bytes: usize,
    prefill_token_count: usize,
    activation_width: i32,
) -> SplitPrefixCacheStats {
    SplitPrefixCacheStats::new(
        usize::try_from(cached_prompt_tokens).unwrap_or(usize::MAX),
        crate::frontend::prefix_cache::chain_prefix_cache_savings(
            chain_stats,
            chain_restored_tokens,
            activation_width,
        )
        .hit_stage_count,
        forwarded_bytes,
        prefill_token_count.saturating_sub(chain_restored_tokens),
        activation_width,
    )
}

#[cfg(test)]
mod tests {
    use super::chain_restore_tokens;
    use super::restore_allowed;
    use skippy_protocol::{CheckpointAlign, StageConfig, StageKvCacheConfig};
    use std::sync::Arc;

    fn recurrent_kv(
        align: Option<CheckpointAlign>,
    ) -> Arc<crate::kv_integration::KvStageIntegration> {
        let cache: StageKvCacheConfig = serde_json::from_str(
            r#"{"mode": "lookup-record", "max_entries": 8, "min_tokens": 64,
                "shared_prefix_stride_tokens": 128}"#,
        )
        .expect("kv cache config");
        let mut config = StageConfig {
            model_id: "tiiuae/Falcon-H1-0.5B-Instruct-GGUF:Q4_K_M".to_string(),
            ctx_size: 8192,
            load_mode: skippy_protocol::LoadMode::RuntimeSlice,
            kv_cache: Some(cache),
            ..StageConfig::default()
        };
        config.batch.checkpoint_align = align;
        Arc::new(
            crate::kv_integration::KvStageIntegration::from_test_state(
                &config,
                skippy_runtime::ModelStateKind::Recurrent,
            )
            .expect("test cache integration")
            .expect("cache enabled"),
        )
    }

    #[test]
    fn a_split_chain_restore_stops_at_the_shared_checkpoint() {
        let tokens = (0..47_503).collect::<Vec<_>>();
        let stride_kv = recurrent_kv(Some(CheckpointAlign::Stride));
        assert_eq!(
            chain_restore_tokens(Some(&stride_kv), true, &tokens),
            &tokens[..47_360]
        );
        let microbatch_kv = recurrent_kv(Some(CheckpointAlign::Microbatch));
        assert_eq!(
            chain_restore_tokens(Some(&microbatch_kv), true, &tokens),
            &tokens[..47_104]
        );
    }

    #[test]
    fn a_single_stage_restore_keeps_the_whole_prefix() {
        let kv = recurrent_kv(None);
        let tokens = (0..47_503).collect::<Vec<_>>();
        assert_eq!(
            chain_restore_tokens(Some(&kv), false, &tokens).len(),
            tokens.len()
        );
    }

    #[test]
    fn a_prompt_below_the_checkpoint_floor_is_restored_whole() {
        let kv = recurrent_kv(None);
        let tokens = (0..48).collect::<Vec<_>>();
        assert_eq!(
            chain_restore_tokens(Some(&kv), true, &tokens).len(),
            tokens.len()
        );
    }

    #[test]
    fn split_dflash_restores_a_prefix_and_native_mtp_does_not() {
        assert!(restore_allowed(false, false));
        assert!(
            restore_allowed(true, true),
            "split DFlash rides the MTP flag"
        );
        assert!(!restore_allowed(true, false), "native MTP sidecar state");
    }
}
