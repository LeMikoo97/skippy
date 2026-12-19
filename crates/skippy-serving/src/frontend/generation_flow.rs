mod encoder_decoder;
mod multimodal_local;
mod multimodal_split;
mod text_generation;

use crate::binary_transport::forwarded_stage_message_view_timed;
use crate::binary_transport::write_stage_message_conditioned;
use crate::binary_transport::write_stage_message_view_conditioned;
use crate::frontend::GenerationStart;
use crate::frontend::generation::GeneratedText;
use crate::frontend::generation::GenerationCacheStats;
use crate::frontend::generation::GenerationTokenLimit;
use crate::frontend::generation::InferenceBackendMode;
use crate::frontend::generation::InferenceGenerationIds;
use crate::frontend::generation::PhaseTimer;
use crate::frontend::generation::PreparedGenerationPrompt;
use crate::frontend::generation::SplitMultimodalGeneration;
use crate::frontend::generation::StageOpenAiBackend;
use crate::frontend::generation::TextGenerationCollector;
use crate::frontend::generation::TokenControl;
use crate::frontend::generation::emulation_generation_active;
use crate::frontend::generation_commit_batcher::GenerationCommitBatcher;
use crate::frontend::generation_receipt::GenerationLifecycleState;
use crate::frontend::generation_receipt::complete_generation_before_cleanup;
use crate::frontend::local_generation::LocalGenerationReceiptFinalization;
use crate::frontend::request::wire_sampling_config;
use crate::frontend::util::openai_backend_error;
use crate::frontend::util::openai_io_error;
use crate::frontend::util::openai_media_error;
use crate::frontend::util::{generation_stop_values, reported_stop_count};
use crate::frontend::wire_messages::MultimodalPrefillArgs;
use crate::frontend::wire_messages::ReusableDecodeMessage;
use crate::frontend::wire_messages::ReusableDecodeMessageArgs;
use crate::frontend::wire_messages::generation_config_message;
use crate::frontend::wire_messages::multimodal_prefill_message;
use crate::frontend::wire_messages::stop_message;
use crate::kv_integration::proactive_eviction_attrs;
use crate::runtime_state::panic_recovery::lock_runtime;
use anyhow::anyhow;
use serde_json::json;
use skippy_inference_api::InferenceError;
use skippy_inference_api::InferenceResult;
use skippy_inference_api::generation::GenerationRequest;
use skippy_protocol::binary::WireReplyKind;
use skippy_protocol::binary::recv_reply;
use skippy_protocol::binary::write_stage_message;
use skippy_runtime::SamplingConfig;
use std::sync::Arc;

#[derive(Default)]
struct MultimodalReceipt {
    observation: Option<crate::frontend::generation_receipt::GenerationReceiptObservation>,
    cancelled: bool,
    model_generation_elapsed: Option<std::time::Duration>,
}

struct LocalSessionCleanupGuard<F: FnOnce()> {
    cleanup: Option<F>,
}

impl<F: FnOnce()> LocalSessionCleanupGuard<F> {
    fn new(cleanup: F) -> Self {
        Self {
            cleanup: Some(cleanup),
        }
    }

    fn cleanup(&mut self) {
        if let Some(cleanup) = self.cleanup.take() {
            cleanup();
        }
    }

    fn run<T, E>(cleanup: F, operation: impl FnOnce() -> Result<T, E>) -> (Result<T, E>, Self) {
        let guard = Self::new(cleanup);
        let result = operation();
        (result, guard)
    }
}

impl<F: FnOnce()> Drop for LocalSessionCleanupGuard<F> {
    fn drop(&mut self) {
        self.cleanup();
    }
}

/// Emit graph reuse counters every N decode steps.
const GRAPH_REUSE_LOG_STRIDE: usize = 256;

impl StageOpenAiBackend {
    /// Fold a finished request into the speculation gate, and log a verdict.
    ///
    /// Called after the summary so a flip is attributable to the request that
    /// caused it. Every request is folded in; the gate only decides once a
    /// window has closed.
    fn record_speculation_outcome(&self, output: &GeneratedText, speculated: bool) {
        self.record_runahead_outcome(output, speculated);
        let Some(governor) = self.speculation_governor.as_ref() else {
            return;
        };
        let (proposed, accepted) = output.speculative_stats.as_ref().map_or((0, 0), |stats| {
            (stats.draft_tokens as u64, stats.accepted_tokens as u64)
        });
        // This request's own decode rate, not a window rate over wall clock.
        // Below saturation a window rate is the offered load: it would not move
        // when the setting changed, so a losing configuration would survive
        // every trial by looking unchanged.
        if output.predicted_ms <= 0.0 || output.completion_tokens == 0 {
            return;
        }
        let decode_rate = f64::from(output.completion_tokens) * 1000.0 / output.predicted_ms;
        let Some(decision) = governor.record(super::speculation_gate::RequestOutcome {
            decode_tokens_per_second: decode_rate,
            proposed_tokens: proposed,
            accepted_tokens: accepted,
            speculated,
        }) else {
            return;
        };
        let mut attrs = std::collections::BTreeMap::new();
        attrs.insert(
            "llama_stage.spec.gate_decision".to_string(),
            serde_json::json!(format!("{decision:?}")),
        );
        attrs.insert(
            "llama_stage.spec.gate_speculating".to_string(),
            serde_json::json!(governor.allows_speculation()),
        );
        self.telemetry.emit("stage.openai_speculation_gate", attrs);
    }

    /// Fold a finished request into the run-ahead budget search.
    ///
    /// Only requests that actually speculated, while the speculation gate was
    /// holding rather than trialling, can be attributed to a budget — see
    /// `runahead_search`'s module docs on why the two controllers must not
    /// read each other's windows.
    fn record_runahead_outcome(&self, output: &GeneratedText, speculated: bool) {
        let Some(governor) = self.runahead_governor.as_ref() else {
            return;
        };
        if output.predicted_ms <= 0.0 || output.completion_tokens == 0 {
            return;
        }
        // A gate that is mid-trial has just flipped speculation for this
        // request, so its rate carries the gate's effect and not the budget's.
        // With no gate at all there is nothing to be mid-trial.
        let gate_quiescent = self
            .speculation_governor
            .as_ref()
            .is_none_or(|gate| !gate.is_trialling());
        let decode_rate = f64::from(output.completion_tokens) * 1000.0 / output.predicted_ms;
        let Some(decision) = governor.record(super::runahead_search::RequestOutcome {
            decode_tokens_per_second: decode_rate,
            speculated,
            gate_quiescent,
        }) else {
            return;
        };
        let mut attrs = std::collections::BTreeMap::new();
        attrs.insert(
            "llama_stage.spec.runahead_decision".to_string(),
            serde_json::json!(format!("{decision:?}")),
        );
        self.telemetry.emit("stage.openai_runahead_search", attrs);
    }

    /// Whether the gate currently allows speculation. `true` when ungoverned.
    fn gate_allows_speculation(&self) -> bool {
        self.speculation_governor
            .as_ref()
            .is_none_or(|governor| governor.allows_speculation())
    }

    /// The resolved speculation plan, with the gate's verdict applied.
    ///
    /// Disabling means clearing `ngram`, `extension`, `dflash`, and the
    /// native-MTP enable, the same shape `speculation_after_prefix_restore` uses for its
    /// own conditional bypass. Borrowed when nothing is gated off, so the
    /// common path allocates nothing.
    fn gated_speculative(&self) -> std::borrow::Cow<'_, crate::frontend::SpeculativeDecodeConfig> {
        let Some(governor) = self.speculation_governor.as_ref() else {
            return std::borrow::Cow::Borrowed(&self.speculative);
        };
        if governor.allows_speculation() {
            return std::borrow::Cow::Borrowed(&self.speculative);
        }
        let mut stood_down = self.speculative.clone();
        stood_down.ngram = None;
        stood_down.extension = None;
        stood_down.native_mtp.enabled = false;
        stood_down.dflash = None;
        std::borrow::Cow::Owned(stood_down)
    }
}

#[cfg(test)]
mod tests {
    use super::{LocalSessionCleanupGuard, text_generation::resident_capacity_target_tokens};
    use std::cell::Cell;

    #[test]
    fn resident_capacity_target_excludes_outer_decode_headroom() {
        let prompt_tokens = 31_101;
        let outer_reserved_tokens = prompt_tokens + 512;

        assert_eq!(resident_capacity_target_tokens(prompt_tokens), 31_101);
        assert_ne!(
            resident_capacity_target_tokens(prompt_tokens),
            u64::try_from(outer_reserved_tokens).unwrap()
        );
    }

    #[test]
    fn post_admission_multimodal_failure_releases_session() {
        let session_active = Cell::new(false);

        let (generation, cleanup) = LocalSessionCleanupGuard::run(
            || session_active.set(false),
            || {
                session_active.set(true);
                Err::<(), _>("injected media prefill failure")
            },
        );
        drop(cleanup);

        assert_eq!(generation, Err("injected media prefill failure"));
        assert!(!session_active.get(), "failed prefill leaked its session");
    }
}
