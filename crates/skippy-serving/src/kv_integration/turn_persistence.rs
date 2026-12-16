//! Turn-end persistence. Under `turn_persistence = "turn-end"` the prefix a
//! finished turn leaves resident is offered for capture at once, ahead of the
//! idle capture, so the next turn of the same conversation can restore from
//! disk even when the resident entry is evicted first. The decision is pure;
//! the offer around it reads the runtime's size estimate and the disk tier's
//! longest durable record of the same tokens. Under `off`, no prefix is ever
//! captured, which [`KvStageIntegration::offer_prefix_capture`] enforces for
//! every offer site.

use std::num::NonZeroU64;

use skippy_protocol::{StageKvCacheConfig, StageKvTurnPersistence};

use super::lifecycle::{KvLifecycleEvent, TurnPersistSkipReason};
use super::{KvStageIntegration, PrefillKvIdentity, ResidentPrefixRecord};
use crate::runtime_state::RuntimeState;
use std::sync::Arc;

/// The size limits one turn-end capture must fit.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct TurnPersistLimits {
    /// Shortest prefix, in tokens, that is captured at the end of a turn.
    pub(crate) min_tokens: u64,
    /// Largest estimated capture, in bytes, that is captured at the end of a
    /// turn. A larger prefix is left to the idle capture, which has no
    /// per-prefix budget.
    pub(crate) budget_bytes: u64,
}

impl TurnPersistLimits {
    /// The byte budget when `turn_persist_budget_bytes` is unset.
    pub(crate) const DEFAULT_BUDGET_BYTES: u64 = 1024 * 1024 * 1024;

    /// An unset minimum is the prefix cache minimum; an unset budget is
    /// [`Self::DEFAULT_BUDGET_BYTES`].
    pub(crate) fn resolve(config: &StageKvCacheConfig) -> Self {
        Self {
            min_tokens: config
                .turn_persist_min_tokens
                .map_or(config.min_tokens, NonZeroU64::get),
            budget_bytes: config
                .turn_persist_budget_bytes
                .map_or(Self::DEFAULT_BUDGET_BYTES, NonZeroU64::get),
        }
    }
}

/// What happens to the resident prefix of one finished turn.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum TurnEndPersistDecision {
    /// Offer the prefix for capture now, ahead of idle work.
    Offer,
    /// The disk tier already holds every token of the prefix.
    AlreadyDurable,
    /// The prefix is shorter than the turn-end minimum.
    BelowMinTokens,
    /// The estimated capture is larger than the turn-end budget.
    OverBudget,
    /// Turn-end persistence is not enabled.
    Disabled,
}

impl TurnEndPersistDecision {
    /// Why the prefix is not captured, which is `None` only for `Offer`.
    pub(crate) fn skip_reason(self) -> Option<TurnPersistSkipReason> {
        match self {
            Self::Offer => None,
            Self::AlreadyDurable => Some(TurnPersistSkipReason::AlreadyDurable),
            Self::BelowMinTokens => Some(TurnPersistSkipReason::BelowMinTokens),
            Self::OverBudget => Some(TurnPersistSkipReason::OverBudget),
            Self::Disabled => Some(TurnPersistSkipReason::Disabled),
        }
    }
}

/// Decide whether the prefix of a finished turn is captured at once.
///
/// `durable_len` is the token count of the longest durable record that is a
/// prefix of the same tokens; `None` when there is none, and also when the
/// disk tier could not be read, in which case the offer stands and the
/// capture's own ancestor check stops it if the prefix is already durable.
/// The cheap gates run first so a prefix that is too short or too large never
/// pays for the disk probe.
pub(crate) fn turn_end_persist_decision(
    persistence: StageKvTurnPersistence,
    token_count: u64,
    est_bytes: u64,
    durable_len: Option<u64>,
    limits: TurnPersistLimits,
) -> TurnEndPersistDecision {
    if persistence != StageKvTurnPersistence::TurnEnd {
        return TurnEndPersistDecision::Disabled;
    }
    if token_count < limits.min_tokens {
        return TurnEndPersistDecision::BelowMinTokens;
    }
    if est_bytes > limits.budget_bytes {
        return TurnEndPersistDecision::OverBudget;
    }
    if durable_len.is_some_and(|len| len >= token_count) {
        return TurnEndPersistDecision::AlreadyDurable;
    }
    TurnEndPersistDecision::Offer
}

impl KvStageIntegration {
    /// Whether this stage captures the prefix of a finished turn at once.
    pub(crate) fn captures_at_turn_end(&self) -> bool {
        self.turn_persistence == StageKvTurnPersistence::TurnEnd
    }

    /// Offer the resident prefix `record` of one finished turn for capture
    /// ahead of idle work, and report whether it was offered. Nothing happens
    /// unless turn-end persistence is on and the disk tier is attached.
    pub(crate) fn offer_turn_end_capture(
        self: &Arc<Self>,
        runtime: &mut RuntimeState,
        session_id: &str,
        identity: &PrefillKvIdentity,
        record: &ResidentPrefixRecord,
    ) -> bool {
        let Some(l3) = self.l3.as_ref().filter(|_| self.captures_at_turn_end()) else {
            return false;
        };
        // The resident entry ends at the capture boundary, which can be
        // shorter than the checkpoint tokens it was recorded from.
        let mut prefix = identity.clone();
        prefix.token_ids.truncate(record.token_count);
        prefix.identity.token_count = record.token_count as u64;
        let token_count = record.token_count as u64;
        let Some(est_bytes) =
            self.turn_capture_bytes(runtime, session_id, record.seq_id, record.token_count)
        else {
            tracing::debug!(
                token_count,
                "finished turn has no resident size; left to idle capture"
            );
            return false;
        };
        let durable_len = match l3.locate_longest(&prefix.namespace, &prefix.token_ids, 1) {
            Ok(location) => location.map(|location| location.token_count),
            Err(error) => {
                tracing::debug!(%error, token_count, "durable lookup for a finished turn failed; offering the capture");
                None
            }
        };
        self.offer_turn_end_capture_decided(
            runtime,
            session_id,
            &prefix,
            token_count,
            est_bytes,
            durable_len,
        )
    }

    /// Apply [`turn_end_persist_decision`] to one finished turn's prefix,
    /// emit its event, and offer the capture when the decision is `Offer`.
    /// Separate from [`Self::offer_turn_end_capture`] so every decision is
    /// reachable without a runtime or a disk tier.
    pub(crate) fn offer_turn_end_capture_decided(
        self: &Arc<Self>,
        runtime: &mut RuntimeState,
        session_id: &str,
        prefix: &PrefillKvIdentity,
        token_count: u64,
        est_bytes: u64,
        durable_len: Option<u64>,
    ) -> bool {
        let decision = turn_end_persist_decision(
            self.turn_persistence,
            token_count,
            est_bytes,
            durable_len,
            self.turn_persist_limits,
        );
        let Some(reason) = decision.skip_reason() else {
            tracing::debug!(
                token_count,
                bytes = est_bytes,
                "turn-end prefix capture offered"
            );
            self.notify_kv_lifecycle(KvLifecycleEvent::TurnPersistOffered {
                token_count,
                bytes: est_bytes,
            });
            self.offer_prefix_capture(runtime, session_id, prefix.clone(), true);
            return true;
        };
        tracing::debug!(
            token_count,
            bytes = est_bytes,
            reason = reason.as_str(),
            "turn-end prefix capture skipped"
        );
        self.notify_kv_lifecycle(KvLifecycleEvent::TurnPersistSkipped { reason });
        false
    }

    /// Upper bound on the bytes a capture of the first `token_count` tokens
    /// of resident sequence `seq_id` holds: its attention page and recurrent
    /// checkpoint, sized as `prepare_prefix_capture` sizes them. This is the
    /// whole prefix, not the delta a chained record adds over a durable
    /// ancestor, so the budget is conservative. `None` when the runtime
    /// cannot size either part.
    fn turn_capture_bytes(
        &self,
        runtime: &mut RuntimeState,
        session_id: &str,
        seq_id: i32,
        token_count: usize,
    ) -> Option<u64> {
        let capabilities = self.loaded_memory_cache?;
        let attention_bytes = if capabilities.resident_attention {
            runtime
                .resident_kv_page_desc(session_id, seq_id, 0..token_count as u64)
                .ok()?
                .payload_bytes
        } else {
            0
        };
        let recurrent_bytes = if capabilities.resident_checkpoint {
            u64::try_from(
                runtime
                    .resident_recurrent_state_bytes(session_id, seq_id)
                    .ok()?,
            )
            .ok()?
        } else {
            0
        };
        attention_bytes.checked_add(recurrent_bytes)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const LIMITS: TurnPersistLimits = TurnPersistLimits {
        min_tokens: 8,
        budget_bytes: 1_000,
    };

    #[test]
    fn limits_fall_back_to_the_cache_minimum_and_the_default_budget() {
        let mut config = StageKvCacheConfig {
            mode: skippy_protocol::StageKvCacheMode::LookupRecord,
            max_entries: 8,
            max_bytes: 0,
            l2_max_bytes: 0,
            l1_checkpoint_max_bytes: None,
            exact_max_bytes: None,
            codec: skippy_protocol::StageKvCacheCodec::Native,
            min_tokens: 32,
            shared_prefix_stride_tokens: 128,
            shared_prefix_record_limit: 2,
            prefill_admission: Default::default(),
            retention: Default::default(),
            delta_capture: true,
            turn_persistence: StageKvTurnPersistence::Idle,
            turn_persist_min_tokens: None,
            turn_persist_budget_bytes: None,
        };
        assert_eq!(
            TurnPersistLimits::resolve(&config),
            TurnPersistLimits {
                min_tokens: 32,
                budget_bytes: TurnPersistLimits::DEFAULT_BUDGET_BYTES,
            }
        );
        config.turn_persist_min_tokens = NonZeroU64::new(4);
        config.turn_persist_budget_bytes = NonZeroU64::new(4096);
        assert_eq!(
            TurnPersistLimits::resolve(&config),
            TurnPersistLimits {
                min_tokens: 4,
                budget_bytes: 4096,
            }
        );
    }

    #[test]
    fn decision_offers_only_when_every_gate_passes() {
        let decision = |persistence, token_count, est_bytes, durable_len| {
            turn_end_persist_decision(persistence, token_count, est_bytes, durable_len, LIMITS)
        };
        use StageKvTurnPersistence::{Idle, Off, TurnEnd};
        assert_eq!(
            decision(TurnEnd, 8, 1_000, None),
            TurnEndPersistDecision::Offer
        );
        // A shorter durable ancestor leaves the new tokens to capture.
        assert_eq!(
            decision(TurnEnd, 20, 500, Some(12)),
            TurnEndPersistDecision::Offer
        );
        // A failed probe offers too; the capture's own ancestor check stops it.
        assert_eq!(
            decision(TurnEnd, 20, 500, None),
            TurnEndPersistDecision::Offer
        );
        assert_eq!(
            decision(TurnEnd, 20, 500, Some(20)),
            TurnEndPersistDecision::AlreadyDurable
        );
        assert_eq!(
            decision(TurnEnd, 20, 500, Some(24)),
            TurnEndPersistDecision::AlreadyDurable
        );
        assert_eq!(
            decision(TurnEnd, 7, 500, None),
            TurnEndPersistDecision::BelowMinTokens
        );
        assert_eq!(
            decision(TurnEnd, 20, 1_001, None),
            TurnEndPersistDecision::OverBudget
        );
        assert_eq!(
            decision(Idle, 20, 500, None),
            TurnEndPersistDecision::Disabled
        );
        assert_eq!(
            decision(Off, 20, 500, None),
            TurnEndPersistDecision::Disabled
        );
    }

    #[test]
    fn the_cheap_gates_run_before_the_durable_check() {
        // Too short and already durable: the short gate answers first.
        assert_eq!(
            turn_end_persist_decision(StageKvTurnPersistence::TurnEnd, 4, 10, Some(4), LIMITS),
            TurnEndPersistDecision::BelowMinTokens
        );
        // Over budget and already durable: the budget gate answers first.
        assert_eq!(
            turn_end_persist_decision(StageKvTurnPersistence::TurnEnd, 20, 5_000, Some(20), LIMITS),
            TurnEndPersistDecision::OverBudget
        );
    }

    #[test]
    fn every_decision_but_offer_names_its_skip_reason() {
        assert_eq!(TurnEndPersistDecision::Offer.skip_reason(), None);
        assert_eq!(
            TurnEndPersistDecision::AlreadyDurable.skip_reason(),
            Some(TurnPersistSkipReason::AlreadyDurable)
        );
        assert_eq!(
            TurnEndPersistDecision::BelowMinTokens.skip_reason(),
            Some(TurnPersistSkipReason::BelowMinTokens)
        );
        assert_eq!(
            TurnEndPersistDecision::OverBudget.skip_reason(),
            Some(TurnPersistSkipReason::OverBudget)
        );
        assert_eq!(
            TurnEndPersistDecision::Disabled.skip_reason(),
            Some(TurnPersistSkipReason::Disabled)
        );
        assert_eq!(
            TurnPersistSkipReason::AlreadyDurable.as_str(),
            "already_durable"
        );
        assert_eq!(
            TurnPersistSkipReason::BelowMinTokens.as_str(),
            "below_min_tokens"
        );
        assert_eq!(TurnPersistSkipReason::OverBudget.as_str(), "over_budget");
        assert_eq!(TurnPersistSkipReason::Disabled.as_str(), "disabled");
    }
}
