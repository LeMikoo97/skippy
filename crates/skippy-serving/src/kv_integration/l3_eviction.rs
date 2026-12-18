//! The disk tier's eviction ranker: the scheduler's recomputation-value
//! policy applied to L3 records.
//!
//! `skippy-cache` takes the ranker it evicts through and keeps LRU as its
//! default; it cannot depend on the scheduler, so the policy that carries one
//! to the other lives here, beside the code that opens the disk tier.

use std::collections::HashMap;

use skippy_cache::{L3EvictionCandidate, L3EvictionRanker};
use skippy_scheduler::{EvictableCacheEntry, rank_eviction_candidates};

/// Ranks L3 records for eviction with the policy the resident prefix pool
/// uses, so both tiers give up first the state cheapest to recompute per
/// byte it holds.
///
/// A record's units are the bytes it holds and its recompute cost the tokens
/// it stands for; its last use is the store's recency rank, zero being least
/// recently used. Every record on disk has the same retention priority: the
/// tier holds finished requests' state, and nothing kept there outranks
/// anything else kept there.
#[derive(Debug, Default, Clone, Copy)]
pub struct SchedulerL3EvictionRanker;

impl L3EvictionRanker for SchedulerL3EvictionRanker {
    fn rank_victims(&self, candidates: &mut [L3EvictionCandidate]) {
        let mut entries: Vec<EvictableCacheEntry> = candidates
            .iter()
            .map(|candidate| EvictableCacheEntry {
                id: candidate.payload_digest.clone(),
                units: candidate.payload_bytes,
                recompute_cost: candidate.token_count,
                last_used: candidate.recency_rank,
                retention_priority: 0,
            })
            .collect();
        rank_eviction_candidates(&mut entries);
        // The ranked order comes back to the candidates by their digests.
        let position: HashMap<&str, usize> = entries
            .iter()
            .enumerate()
            .map(|(index, entry)| (entry.id.as_str(), index))
            .collect();
        candidates.sort_by_key(|candidate| {
            position
                .get(candidate.payload_digest.as_str())
                .copied()
                .unwrap_or(usize::MAX)
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use skippy_cache::HandoffSegmentStore;

    fn candidate(
        digest: &str,
        payload_bytes: u64,
        token_count: u64,
        recency_rank: u64,
    ) -> L3EvictionCandidate {
        L3EvictionCandidate {
            payload_digest: digest.to_owned(),
            model_identity: "test-model".to_owned(),
            payload_bytes,
            token_count,
            recency_rank,
            chain_depth: 0,
        }
    }

    fn digests(candidates: &[L3EvictionCandidate]) -> Vec<&str> {
        candidates
            .iter()
            .map(|candidate| candidate.payload_digest.as_str())
            .collect()
    }

    #[test]
    fn gives_up_the_state_cheapest_to_recompute_per_byte_before_the_least_recently_used() {
        // Both records hold a kilobyte: the newer one stands for fewer
        // tokens, so it is cheaper to recompute per byte and goes first.
        let mut candidates = [
            candidate("older-denser", 1_000, 100, 0),
            candidate("newer-sparser", 1_000, 10, 2),
        ];
        SchedulerL3EvictionRanker.rank_victims(&mut candidates);
        assert_eq!(digests(&candidates), ["newer-sparser", "older-denser"]);
    }

    #[test]
    fn equal_value_falls_back_to_recency_then_digest() {
        let mut candidates = [
            candidate("c", 1_000, 10, 2),
            candidate("a", 2_000, 20, 1),
            candidate("b", 1_000, 10, 1),
        ];
        SchedulerL3EvictionRanker.rank_victims(&mut candidates);
        // Same density: `c` was used most recently, and `a` ties with `b`
        // on last use but stands for more tokens.
        assert_eq!(digests(&candidates), ["b", "a", "c"]);
    }

    #[test]
    fn a_record_without_bytes_still_ranks() {
        let mut candidates = [
            candidate("empty", 0, 5, 0),
            candidate("full", 4_096, 400, 1),
        ];
        SchedulerL3EvictionRanker.rank_victims(&mut candidates);
        // An empty record is priced against one unit, so it is the denser
        // one and goes last.
        assert_eq!(digests(&candidates), ["full", "empty"]);
    }

    #[test]
    fn the_store_evicts_in_the_rankers_order_when_it_is_injected() {
        let root = std::env::temp_dir().join(format!(
            "skippy-serving-l3-ranker-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        let _ = std::fs::remove_dir_all(&root);
        let store = HandoffSegmentStore::open(&root, 0)
            .expect("open store")
            .with_eviction_ranker(std::sync::Arc::new(SchedulerL3EvictionRanker));

        // The oldest record is the denser one: LRU would take it first.
        let commit = |fill: u8, tokens: u64| {
            let payload = vec![fill; 4096];
            let stored = store.put_segment(&payload).expect("put segment");
            let mut manifest =
                skippy_cache::HandoffManifest::new("blake3:test".to_string(), "full-state".into());
            manifest.token_count = tokens;
            manifest.segments.push(skippy_cache::HandoffSegmentRef {
                index: 0,
                offset: 0,
                bytes: payload.len() as u64,
                digest: stored.digest.clone(),
                codec_identity: Some(skippy_cache::SegmentCodecIdentity::raw(payload.len() as u64)),
                meta_json: None,
            });
            manifest.total_bytes = payload.len() as u64;
            manifest.payload_digest = skippy_cache::segment_digest(&payload);
            store.commit(&manifest).expect("commit");
        };
        commit(1, 400);
        std::thread::sleep(std::time::Duration::from_millis(20));
        commit(2, 40);
        let usage = store.managed_usage_bytes().expect("usage");
        store
            .enforce_budget_to(usage - 4_096)
            .expect("enforce budget");
        let remaining = store.list_manifests().expect("list manifests");
        assert_eq!(
            remaining.len(),
            1,
            "one record should have paid for the target: {remaining:?}"
        );
        assert!(
            remaining.contains(&skippy_cache::segment_digest(&[1u8; 4096])),
            "the denser record should have survived: {remaining:?}"
        );
        let _ = std::fs::remove_dir_all(&root);
    }
}
