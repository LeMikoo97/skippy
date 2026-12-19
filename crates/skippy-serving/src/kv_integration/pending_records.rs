//! Exact-state records between capture and L1 publication.
//!
//! A captured recurrent or full state reaches the radix only after the record
//! worker has stored it, which takes seconds for a payload of hundreds of
//! MiB. A request that arrives in that window, such as the next call of an
//! agent's tool loop right after the previous response, would otherwise
//! restore a shorter checkpoint and prefill the difference again. Records are
//! registered here when they are queued and settled when the worker finishes
//! with them, published or not, so such a lookup can wait for the record on
//! its own token path instead.

use std::sync::{Condvar, Mutex, PoisonError};
use std::time::{Duration, Instant};

use skippy_protocol::PendingRecordWait;

use super::{KvStageIntegration, PrefillKvIdentity};
use crate::telemetry::log_events::{self, KvPendingRecordWait, KvRecordSettled};

/// Environment override for `kv_cache.pending_record_wait`.
pub const PENDING_RECORD_WAIT_ENV: &str = "SKIPPY_KV_PENDING_RECORD_WAIT";

/// The longest a waiting lookup sleeps before it checks its cancellation.
const WAIT_SLICE: Duration = Duration::from_millis(50);

/// The configured policy, unless the environment names a valid one.
pub(crate) fn resolve_pending_record_wait(
    env_value: Option<&str>,
    configured: PendingRecordWait,
) -> PendingRecordWait {
    env_value
        .and_then(|value| {
            serde_json::from_value(serde_json::Value::String(value.trim().to_ascii_lowercase()))
                .ok()
        })
        .unwrap_or(configured)
}

/// The stage's pending-record wait: the `SKIPPY_KV_PENDING_RECORD_WAIT`
/// override, else the configured one.
pub(crate) fn stage_pending_record_wait(configured: PendingRecordWait) -> PendingRecordWait {
    resolve_pending_record_wait(
        std::env::var(PENDING_RECORD_WAIT_ENV).ok().as_deref(),
        configured,
    )
}

#[derive(Debug)]
struct PendingRecord {
    page_id: String,
    namespace: String,
    token_ids: Vec<i32>,
    queued_at: Instant,
}

/// Records queued for the worker and not yet settled.
#[derive(Debug, Default)]
pub(crate) struct PendingRecords {
    records: Mutex<Vec<PendingRecord>>,
    settled: Condvar,
}

/// What a lookup waited for, for its telemetry.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct PendingRecordWaitOutcome {
    /// Length of the longest pending record on the path when the wait began.
    pub(crate) pending_tokens: usize,
    pub(crate) waited: Duration,
    /// Whether every longer record on the path settled before the deadline.
    pub(crate) settled: bool,
}

impl PendingRecords {
    /// Register a record before it is handed to the worker, so the worker
    /// cannot settle it first.
    pub(crate) fn register(&self, page_id: &str, namespace: &str, token_ids: &[i32]) {
        self.lock().push(PendingRecord {
            page_id: page_id.to_string(),
            namespace: namespace.to_string(),
            token_ids: token_ids.to_vec(),
            queued_at: Instant::now(),
        });
    }

    /// Settle the record for `page_id`, published or dropped, and wake every
    /// waiting lookup. Returns how long it was pending.
    pub(crate) fn settle(&self, page_id: &str) -> Option<Duration> {
        let queued_at = {
            let mut records = self.lock();
            let index = records
                .iter()
                .position(|record| record.page_id == page_id)?;
            records.swap_remove(index).queued_at
        };
        self.settled.notify_all();
        Some(queued_at.elapsed())
    }

    /// Settle the record for `page_id` once the worker is done with it, and
    /// report how long it waited to be `published` or dropped.
    pub(crate) fn settle_record(&self, page_id: &str, tokens: usize, published: bool) {
        if let Some(pending) = self.settle(page_id) {
            log_events::record(&KvRecordSettled {
                tokens: u64::try_from(tokens).unwrap_or(u64::MAX),
                pending_ms: pending.as_secs_f64() * 1_000.0,
                published,
            });
        }
    }

    /// The longest pending record whose tokens are a prefix of `tokens` and
    /// longer than `published_tokens`.
    #[cfg(test)]
    pub(crate) fn longest_on_path(
        &self,
        namespace: &str,
        tokens: &[i32],
        published_tokens: usize,
    ) -> Option<usize> {
        longest_on_path(&self.lock(), namespace, tokens, published_tokens)
    }

    /// Wait until no pending record on `tokens`' path is longer than
    /// `published_tokens`, for at most `budget(saved_tokens)`, where
    /// `saved_tokens` is what the longest such record would save. Returns
    /// `None` without waiting when there is nothing to wait for or no
    /// budget. `cancelled` is checked between slices.
    pub(crate) fn wait_for_path(
        &self,
        namespace: &str,
        tokens: &[i32],
        published_tokens: usize,
        budget: impl FnOnce(usize) -> Option<Duration>,
        cancelled: impl Fn() -> bool,
    ) -> Option<PendingRecordWaitOutcome> {
        let started = Instant::now();
        let mut records = self.lock();
        let pending_tokens = longest_on_path(&records, namespace, tokens, published_tokens)?;
        let budget =
            budget(pending_tokens - published_tokens).filter(|budget| !budget.is_zero())?;
        let deadline = started + budget;
        let settled = loop {
            if longest_on_path(&records, namespace, tokens, published_tokens).is_none() {
                break true;
            }
            let now = Instant::now();
            if now >= deadline || cancelled() {
                break false;
            }
            let slice = (deadline - now).min(WAIT_SLICE);
            records = self
                .settled
                .wait_timeout(records, slice)
                .unwrap_or_else(PoisonError::into_inner)
                .0;
        };
        Some(PendingRecordWaitOutcome {
            pending_tokens,
            waited: started.elapsed(),
            settled,
        })
    }

    fn lock(&self) -> std::sync::MutexGuard<'_, Vec<PendingRecord>> {
        self.records.lock().unwrap_or_else(PoisonError::into_inner)
    }
}

impl KvStageIntegration {
    /// Before a lookup: wait for a captured exact-state record on
    /// `identity`'s token path that is longer than the longest published one,
    /// for at most `budget(saved_tokens)`. The record worker publishes such a
    /// record seconds after its capture; restoring it then beats prefilling
    /// the tokens it covers. Returns what was waited for, if anything.
    pub(crate) fn wait_for_pending_exact_record(
        &self,
        identity: &PrefillKvIdentity,
        budget: impl FnOnce(usize) -> Option<Duration>,
        cancelled: impl Fn() -> bool,
    ) -> Option<PendingRecordWaitOutcome> {
        if self.pending_record_wait == PendingRecordWait::Off
            || !self.should_lookup()
            || self.exact_state_payload().is_none()
        {
            return None;
        }
        let published_tokens = self
            .radix
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .peek_recurrent(&identity.namespace, &identity.token_ids)
            .map_or(0, |hit| hit.matched_tokens);
        let outcome = self.pending_records.wait_for_path(
            &identity.namespace,
            &identity.token_ids,
            published_tokens,
            budget,
            cancelled,
        )?;
        log_events::record(&KvPendingRecordWait {
            published_tokens: u64::try_from(published_tokens).unwrap_or(u64::MAX),
            pending_tokens: u64::try_from(outcome.pending_tokens).unwrap_or(u64::MAX),
            waited_ms: outcome.waited.as_secs_f64() * 1_000.0,
            settled: outcome.settled,
        });
        Some(outcome)
    }
}

fn longest_on_path(
    records: &[PendingRecord],
    namespace: &str,
    tokens: &[i32],
    published_tokens: usize,
) -> Option<usize> {
    records
        .iter()
        .filter(|record| {
            record.namespace == namespace
                && record.token_ids.len() > published_tokens
                && tokens.starts_with(&record.token_ids)
        })
        .map(|record| record.token_ids.len())
        .max()
}

#[cfg(test)]
#[path = "pending_records/tests.rs"]
mod tests;
