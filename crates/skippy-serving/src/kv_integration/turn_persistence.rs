//! Turn-end persistence. Under `turn_persistence = "turn-end"` the prefix a
//! finished turn leaves resident is offered to the step policy as a
//! `TurnEnd` capture at once, so the next turn of the same conversation can
//! restore from disk even when the resident entry is evicted first. The
//! offer reads nothing from disk: whether a durable record already covers
//! the prefix, and whether the capture extends a shorter ancestor as a
//! delta, is what the capture's own ancestor probe finds, off the runtime
//! lock. Under `off` no capture is offered on any path, which
//! [`KvStageIntegration::offer_prefix_capture`] and the shutdown flush
//! enforce.

use skippy_protocol::TurnPersistenceTrigger;
use skippy_scheduler::step_plan::CacheCaptureUrgency;
use std::sync::Arc;

use super::lifecycle::{KvLifecycleEvent, TurnPersistSkipReason};
use super::{KvStageIntegration, PrefillKvIdentity, ResidentPrefixRecord};
use crate::runtime_state::RuntimeState;

/// What happens to the resident prefix of one finished turn.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum TurnEndPersistDecision {
    /// Offer the prefix to the step policy now, ahead of idle work.
    Offer,
    /// The prefix is shorter than the record policy's minimum token count:
    /// no record of it is restored.
    BelowMinTokens,
}

impl TurnEndPersistDecision {
    /// Why the prefix is not captured, which is `None` only for `Offer`.
    pub(crate) fn skip_reason(self) -> Option<TurnPersistSkipReason> {
        match self {
            Self::Offer => None,
            Self::BelowMinTokens => Some(TurnPersistSkipReason::BelowMinTokens),
        }
    }
}

/// Decide whether the prefix of a finished turn is offered at once. Only its
/// length and the record policy's minimum take part: the step policy prices
/// each copy step against the requests still generating, and the durable
/// tier is not read under the runtime lock.
pub(crate) fn turn_end_persist_decision(
    token_count: u64,
    min_tokens: u64,
) -> TurnEndPersistDecision {
    if token_count < min_tokens {
        TurnEndPersistDecision::BelowMinTokens
    } else {
        TurnEndPersistDecision::Offer
    }
}

impl KvStageIntegration {
    /// Whether the prefix a finished turn leaves is offered for capture at
    /// once.
    pub(crate) fn captures_at_turn_end(&self) -> bool {
        self.turn_persistence == TurnPersistenceTrigger::TurnEnd
    }

    /// Report a finished turn skipped at turn end because its checkpoint was
    /// shorter than the record policy's minimum token count.
    pub(crate) fn record_turn_end_below_min_tokens(&self, token_count: u64) {
        if !self.captures_at_turn_end() || self.l3.is_none() {
            return;
        }
        tracing::debug!(
            token_count,
            reason = TurnPersistSkipReason::BelowMinTokens.as_str(),
            "turn-end prefix capture skipped"
        );
        self.notify_kv_lifecycle(KvLifecycleEvent::TurnPersistSkipped {
            reason: TurnPersistSkipReason::BelowMinTokens,
        });
    }

    /// Offer the resident prefix `record` of one finished turn to the step
    /// policy as a turn-end capture, and report whether it was offered.
    /// Nothing happens unless turn-end persistence is on and the disk tier
    /// is attached.
    pub(crate) fn offer_turn_end_capture(
        self: &Arc<Self>,
        runtime: &mut RuntimeState,
        session_id: &str,
        identity: &PrefillKvIdentity,
        record: &ResidentPrefixRecord,
    ) -> bool {
        if !self.captures_at_turn_end() || self.l3.is_none() {
            return false;
        }
        let token_count = record.token_count as u64;
        let decision = turn_end_persist_decision(token_count, self.checkpoint_policy.min_tokens);
        if let Some(reason) = decision.skip_reason() {
            tracing::debug!(
                token_count,
                reason = reason.as_str(),
                "turn-end prefix capture skipped"
            );
            self.notify_kv_lifecycle(KvLifecycleEvent::TurnPersistSkipped { reason });
            return false;
        }
        self.offer_recorded_turn_end_capture(runtime, session_id, identity, record, token_count)
    }

    fn offer_recorded_turn_end_capture(
        self: &Arc<Self>,
        runtime: &mut RuntimeState,
        session_id: &str,
        identity: &PrefillKvIdentity,
        record: &ResidentPrefixRecord,
        token_count: u64,
    ) -> bool {
        // The resident entry ends at the capture boundary, which can be
        // shorter than the checkpoint tokens it was recorded from.
        let mut prefix = identity.clone();
        prefix.token_ids.truncate(record.token_count);
        prefix.identity.token_count = token_count;
        if !self.offer_prefix_capture(runtime, session_id, prefix, CacheCaptureUrgency::TurnEnd) {
            tracing::debug!(token_count, "turn-end prefix capture queue full or closed");
            return false;
        }
        tracing::debug!(token_count, "turn-end prefix capture offered");
        self.notify_kv_lifecycle(KvLifecycleEvent::TurnPersistOffered { token_count });
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_prefix_at_or_above_the_record_minimum_is_offered() {
        assert_eq!(
            turn_end_persist_decision(32, 32),
            TurnEndPersistDecision::Offer
        );
        assert_eq!(
            turn_end_persist_decision(33, 32),
            TurnEndPersistDecision::Offer
        );
        assert_eq!(
            turn_end_persist_decision(31, 32),
            TurnEndPersistDecision::BelowMinTokens
        );
    }

    #[test]
    fn only_an_offer_has_no_skip_reason() {
        assert_eq!(TurnEndPersistDecision::Offer.skip_reason(), None);
        assert_eq!(
            TurnEndPersistDecision::BelowMinTokens.skip_reason(),
            Some(TurnPersistSkipReason::BelowMinTokens)
        );
        assert_eq!(
            TurnPersistSkipReason::BelowMinTokens.as_str(),
            "below_min_tokens"
        );
    }
}
