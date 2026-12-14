use super::*;

impl KvStageIntegration {
    pub fn record_resident_prefix(
        &self,
        runtime: &mut RuntimeState,
        session_id: &str,
        identity: &PrefillKvIdentity,
        token_ids: &[i32],
    ) -> Result<Option<ResidentPrefixRecord>> {
        self.record_resident_prefix_outcome(runtime, session_id, identity, token_ids)
            .map(ResidentRecordOutcome::into_record)
    }

    pub(crate) fn record_resident_prefix_for_idle_capture(
        self: &Arc<Self>,
        runtime: &mut RuntimeState,
        session_id: &str,
        identity: &PrefillKvIdentity,
        token_ids: &[i32],
    ) -> Result<Option<ResidentPrefixRecord>> {
        self.record_resident_prefix_with_capture(runtime, session_id, identity, token_ids, false)
    }

    pub(crate) fn record_resident_prefix_with_capture(
        self: &Arc<Self>,
        runtime: &mut RuntimeState,
        session_id: &str,
        identity: &PrefillKvIdentity,
        token_ids: &[i32],
        prefer_full_prompt: bool,
    ) -> Result<Option<ResidentPrefixRecord>> {
        let record = self.record_resident_prefix(runtime, session_id, identity, token_ids)?;
        if let Some(record) = &record
            && self.l3.is_some()
        {
            let mut identity = identity.clone();
            identity.token_ids.truncate(record.token_count);
            identity.identity.token_count = record.token_count as u64;
            let preferred = prefer_full_prompt && record.token_count == token_ids.len();
            self.offer_prefix_capture(runtime, session_id, identity, preferred);
        }
        Ok(record)
    }

    pub fn record_resident_prefix_outcome(
        &self,
        runtime: &mut RuntimeState,
        session_id: &str,
        identity: &PrefillKvIdentity,
        token_ids: &[i32],
    ) -> Result<ResidentRecordOutcome> {
        self.record_resident_prefix_outcome_with_kind(
            runtime,
            session_id,
            identity,
            token_ids,
            ResidentCheckpointKind::Prompt,
        )
    }

    /// Record a resident prefix tagged with `checkpoint_kind`, saying why when none is kept.
    pub(crate) fn record_resident_prefix_outcome_with_kind(
        &self,
        runtime: &mut RuntimeState,
        session_id: &str,
        identity: &PrefillKvIdentity,
        token_ids: &[i32],
        checkpoint_kind: ResidentCheckpointKind,
    ) -> Result<ResidentRecordOutcome> {
        let (token_count, layers) =
            match self.resident_capture_boundary(runtime, session_id, identity, token_ids)? {
                Ok(boundary) => boundary,
                Err(skip) => return Ok(ResidentRecordOutcome::Skipped(skip)),
            };
        let tokens = &identity.token_ids[..token_count];
        let mut radix = self
            .radix
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let mut sequences = lock_resident_sequences(&self.resident_sequences);
        if let Some(existing) = radix.resident_exact(&identity.namespace, tokens) {
            return Ok(ResidentRecordOutcome::Recorded(resident_record(
                existing.value,
                false,
                radix.stats(),
                (0, 0),
            )));
        }
        let mut evicted = (0_usize, 0_u64);
        // Attention cells are shared; recurrent state is copied. Evict against
        // the measured checkpoint size and reserve host headroom before that
        // copy, rather than relying on a post-allocation size check.
        let checkpoint_bytes = if self.resident_requires_checkpoint() {
            runtime.recurrent_state_size(session_id)?
        } else {
            0
        };
        if checkpoint_bytes > self.resident_checkpoint_max_bytes {
            return Ok(ResidentRecordOutcome::Skipped(
                ResidentRecordSkip::OverCheckpointBudget {
                    bytes: checkpoint_bytes,
                    budget_bytes: self.resident_checkpoint_max_bytes,
                },
            ));
        }
        let retention = identity.retention_priority();
        if !make_record_room(
            self.resident_config,
            &mut radix,
            &mut sequences,
            checkpoint_bytes,
            retention,
            &mut evicted,
            |victim| {
                self.release_native_prefix(runtime, session_id, victim)
                    .map(|_| ())
            },
        )? {
            return Ok(ResidentRecordOutcome::Skipped(ResidentRecordSkip::NoRoom {
                bytes: checkpoint_bytes,
            }));
        }
        let _host_reservation = if self.resident_requires_checkpoint() {
            let Some(reservation) = self.reserve_snapshot_host_memory(
                runtime,
                session_id,
                StagePrefixCachePayload::ResidentKv,
                token_count as u64,
                None,
            ) else {
                return Ok(ResidentRecordOutcome::Skipped(ResidentRecordSkip::NoRoom {
                    bytes: checkpoint_bytes,
                }));
            };
            reservation
        } else {
            None
        };
        let seq_id = match sequences.allocate() {
            Ok(sequence) => sequence,
            Err(error) => {
                let removed = evict_one_resident(
                    &mut radix,
                    &mut sequences,
                    retention,
                    EvictionUnitBasis::EntrySlots,
                    |victim| {
                        self.release_native_prefix(runtime, session_id, victim)
                            .map(|_| ())
                    },
                )?;
                let Some(removed) = removed else {
                    // The evictable sequences hold higher tiers' prefixes: keep them.
                    if radix
                        .resident_eviction_candidates()
                        .iter()
                        .any(|candidate| candidate.value.retention_priority > retention)
                    {
                        return Ok(ResidentRecordOutcome::Skipped(ResidentRecordSkip::NoRoom {
                            bytes: checkpoint_bytes,
                        }));
                    }
                    return Err(error);
                };
                evicted.0 += 1;
                evicted.1 = evicted.1.saturating_add(removed.value.token_count);
                sequences.allocate()?
            }
        };
        let saved = match runtime.save_resident_prefix(session_id, seq_id, token_count as u64) {
            Ok(saved) => saved,
            Err(error) => {
                if let Err(release_error) = sequences.release(seq_id) {
                    sequences.force_quarantine(seq_id);
                    return Err(error).context(format!(
                        "quarantined resident sequence {seq_id} after release failed: {release_error:#}"
                    ));
                }
                return Err(error);
            }
        };
        let entry = RadixResidentEntry {
            page_id: identity.page_id.clone(),
            seq_id,
            token_count: token_count as u64,
            recompute_cost: (token_count as u64).saturating_mul(u64::from(layers)),
            retention_priority: identity.retention_priority(),
            checkpoint_kind,
        };
        let candidate = skippy_cache::RadixEvictionCandidate {
            namespace: identity.namespace.clone(),
            tokens: tokens.to_vec(),
            logical_bytes: 0,
            last_used: 0,
            ancestor_resident_tokens: 0,
            value: entry.clone(),
        };
        let bytes = saved.resident_bytes;
        let skip = if bytes > self.resident_checkpoint_max_bytes {
            Ok(Some(ResidentRecordSkip::OverCheckpointBudget {
                bytes,
                budget_bytes: self.resident_checkpoint_max_bytes,
            }))
        } else {
            make_record_room(
                self.resident_config,
                &mut radix,
                &mut sequences,
                bytes,
                retention,
                &mut evicted,
                |victim| {
                    self.release_native_prefix(runtime, session_id, victim)
                        .map(|_| ())
                },
            )
            .map(|made| (!made).then_some(ResidentRecordSkip::NoRoom { bytes }))
        };
        if let Some(skip) = skip.transpose() {
            self.release_unpublished_prefix(runtime, session_id, &mut sequences, &candidate)?;
            return skip.map(ResidentRecordOutcome::Skipped);
        }
        let inserted = insert_saved_resident(
            &mut radix,
            &mut sequences,
            identity.namespace.clone(),
            tokens,
            bytes,
            entry.clone(),
            |seq| {
                runtime
                    .drop_resident_prefix_sequence(session_id, seq)
                    .map(|_| ())
            },
        )?;
        let entry = if inserted {
            entry
        } else {
            radix
                .resident_exact(&identity.namespace, tokens)
                .context("occupied resident radix entry disappeared after rejected insert")?
                .value
        };
        #[cfg(test)]
        if inserted {
            crate::frontend::capture_trace::log_stored_identity(&identity.namespace, tokens);
        }
        self.verify_resident_ownership(radix.stats().resident_entries, sequences.stats().0)?;
        Ok(ResidentRecordOutcome::Recorded(resident_record(
            entry,
            inserted,
            radix.stats(),
            evicted,
        )))
    }

    fn resident_capture_boundary(
        &self,
        runtime: &mut RuntimeState,
        session_id: &str,
        identity: &PrefillKvIdentity,
        token_ids: &[i32],
    ) -> Result<std::result::Result<(usize, u32), ResidentRecordSkip>> {
        if !self.should_record() || self.payload != StagePrefixCachePayload::ResidentKv {
            return Ok(Err(ResidentRecordSkip::RecordingOff));
        }
        let requested = usize::try_from(identity.identity.token_count)
            .unwrap_or(usize::MAX)
            .min(token_ids.len());
        let layers = identity
            .identity
            .layer_end
            .saturating_sub(identity.identity.layer_start)
            .max(1);
        let checkpoint = self.resident_requires_checkpoint();
        let count = if checkpoint {
            let session_tokens = runtime.canonical_session_position(session_id)?;
            if session_tokens != requested as u64 {
                return Ok(Err(ResidentRecordSkip::PositionMismatch { session_tokens }));
            }
            requested
        } else {
            recordable_token_count(self.resident_config, requested)
        };
        if count == 0 || (count as u64) < self.checkpoint_policy.min_tokens {
            return Ok(Err(ResidentRecordSkip::BelowMinTokens {
                min_tokens: self.checkpoint_policy.min_tokens,
            }));
        }
        anyhow::ensure!(
            identity.token_ids.get(..count) == token_ids.get(..count),
            "resident prefix identity does not match the session token path"
        );
        Ok(Ok((count, layers)))
    }
}

fn resident_record(
    entry: RadixResidentEntry,
    stored: bool,
    stats: skippy_cache::UnifiedRadixCacheStats,
    evicted: (usize, u64),
) -> ResidentPrefixRecord {
    ResidentPrefixRecord {
        page_id: entry.page_id,
        token_count: entry.token_count as usize,
        seq_id: entry.seq_id,
        stored,
        evicted_entries: evicted.0,
        evicted_tokens: evicted.1,
        entries: stats.resident_entries,
        resident_tokens: stats.resident_tokens,
    }
}

impl KvStageIntegration {
    fn release_unpublished_prefix(
        &self,
        runtime: &mut RuntimeState,
        session: &str,
        sequences: &mut ResidentSequencePool,
        candidate: &skippy_cache::RadixEvictionCandidate<RadixResidentEntry>,
    ) -> Result<()> {
        if let Err(error) = self.release_native_prefix(runtime, session, candidate) {
            sequences.quarantine(candidate.value.seq_id)?;
            return Err(error);
        }
        sequences.release(candidate.value.seq_id)
    }
}

fn make_record_room(
    config: skippy_cache::ResidentCacheConfig,
    radix: &mut skippy_cache::UnifiedRadixCache<RadixResidentEntry, super::super::RadixExactEntry>,
    sequences: &mut ResidentSequencePool,
    bytes: u64,
    incoming_retention: u64,
    evicted: &mut (usize, u64),
    mut drop_native: impl FnMut(&skippy_cache::RadixEvictionCandidate<RadixResidentEntry>) -> Result<()>,
) -> Result<bool> {
    while resident_index_over_capacity(config, radix.stats(), bytes) {
        let stats = radix.stats();
        let basis = if config.max_bytes > 0
            && stats.resident_logical_bytes.saturating_add(bytes) > config.max_bytes
        {
            EvictionUnitBasis::CheckpointBytes
        } else {
            EvictionUnitBasis::EntrySlots
        };
        let Some(removed) = evict_one_resident(
            radix,
            sequences,
            incoming_retention,
            basis,
            &mut drop_native,
        )?
        else {
            return Ok(false);
        };
        evicted.0 = evicted.0.saturating_add(1);
        evicted.1 = evicted.1.saturating_add(removed.value.token_count);
    }
    Ok(true)
}

/// Dense KV can retain a shorter alias; recurrent checkpoints cannot be sliced.
fn recordable_token_count(config: skippy_cache::ResidentCacheConfig, requested: usize) -> usize {
    if config.max_resident_tokens > 0 {
        requested.min(usize::try_from(config.max_resident_tokens).unwrap_or(usize::MAX))
    } else {
        requested
    }
}

pub(super) fn resident_index_over_capacity(
    config: skippy_cache::ResidentCacheConfig,
    stats: skippy_cache::UnifiedRadixCacheStats,
    new_entry_bytes: u64,
) -> bool {
    stats.resident_entries.saturating_add(1) > config.max_entries
        || (config.max_bytes > 0
            && stats.resident_logical_bytes.saturating_add(new_entry_bytes) > config.max_bytes)
}

#[cfg(test)]
mod resident_record_cap_tests {
    use super::*;

    fn config(max_resident_tokens: u64, max_bytes: u64) -> skippy_cache::ResidentCacheConfig {
        skippy_cache::ResidentCacheConfig {
            max_entries: 64,
            max_bytes,
            min_tokens: 1,
            reserved_seq_count: 8,
            max_resident_tokens,
        }
    }

    #[test]
    fn prompt_above_the_cell_cap_records_the_cap_instead_of_nothing() {
        // mesh-llm#1358: n_ctx 28_672 -> cap 25_088. A 25_989-token prompt used
        // to be dropped entirely; it must be recorded at the cap.
        let ctx: u64 = 28_672;
        let cap = ctx - ctx / 8;
        assert_eq!(cap, 25_088);
        assert_eq!(recordable_token_count(config(cap, 0), 25_989), 25_088);
        assert_eq!(recordable_token_count(config(cap, 0), 24_000), 24_000);
    }

    #[test]
    fn unset_caps_keep_the_requested_prefix() {
        assert_eq!(recordable_token_count(config(0, 0), 40_000), 40_000);
    }

    #[test]
    fn host_budget_does_not_truncate_dense_token_identity() {
        // Host allocations are charged after capture; shared attention cells
        // are controlled by measured native pool occupancy.
        assert_eq!(recordable_token_count(config(0, 1), 40_000), 40_000);
    }

    #[test]
    fn clamped_entry_is_found_by_a_longer_request() {
        // Restore is a longest-prefix match, so an entry recorded at the cap
        // still serves a longer prompt: the identical re-send reuses the cap
        // and prefills only the remainder.
        let stored: Vec<i32> = (0..100).collect();
        let mut radix: skippy_cache::UnifiedRadixCache<
            RadixResidentEntry,
            crate::kv_integration::RadixExactEntry,
        > = skippy_cache::UnifiedRadixCache::new();
        let mut sequences = ResidentSequencePool::new(4);
        let seq_id = sequences.allocate().unwrap();
        radix
            .insert_resident(
                "stage",
                &stored,
                100,
                RadixResidentEntry {
                    page_id: "page".to_string(),
                    seq_id,
                    token_count: 100,
                    recompute_cost: 100,
                    retention_priority: 0,
                    checkpoint_kind: ResidentCheckpointKind::Prompt,
                },
            )
            .unwrap();
        let longer: Vec<i32> = (0..140).collect();
        let hit = radix
            .peek_resident("stage", &longer)
            .expect("clamped prefix must still match a longer request");
        assert_eq!(hit.matched_tokens, 100);
    }
}

#[cfg(test)]
mod checkpoint_budget_tests {
    use super::*;

    /// A cache holding one resident entry per `(tokens, retention)` pair.
    fn tiered_cache(
        entries: &[(&[i32], u64)],
    ) -> (
        skippy_cache::UnifiedRadixCache<RadixResidentEntry, crate::kv_integration::RadixExactEntry>,
        ResidentSequencePool,
    ) {
        let mut radix = skippy_cache::UnifiedRadixCache::new();
        let mut sequences = ResidentSequencePool::new(4);
        for (tokens, retention) in entries {
            let seq = sequences.allocate().unwrap();
            radix
                .insert_resident(
                    "model",
                    tokens,
                    10,
                    RadixResidentEntry {
                        page_id: seq.to_string(),
                        seq_id: seq,
                        token_count: tokens.len() as u64,
                        recompute_cost: 1,
                        retention_priority: *retention,
                        checkpoint_kind: ResidentCheckpointKind::Prompt,
                    },
                )
                .unwrap();
        }
        (radix, sequences)
    }

    #[test]
    fn a_record_evicts_only_entries_at_or_below_its_tier() {
        let config = skippy_cache::ResidentCacheConfig {
            max_entries: 2,
            max_bytes: 0,
            min_tokens: 1,
            reserved_seq_count: 4,
            max_resident_tokens: 0,
        };
        let (mut radix, mut sequences) = tiered_cache(&[(&[1], 2), (&[2], 2)]);
        assert!(
            !make_record_room(
                config,
                &mut radix,
                &mut sequences,
                0,
                0,
                &mut (0, 0),
                |_| { panic!("a lower tier's record must not evict a higher tier's prefix") }
            )
            .unwrap()
        );
        assert_eq!(radix.stats().resident_entries, 2);

        let mut dropped = Vec::new();
        assert!(
            make_record_room(
                config,
                &mut radix,
                &mut sequences,
                0,
                2,
                &mut (0, 0),
                |victim| {
                    dropped.push(victim.value.retention_priority);
                    Ok(())
                }
            )
            .unwrap()
        );
        assert_eq!(dropped, [2]);

        let (mut radix, mut sequences) = tiered_cache(&[(&[1], 2), (&[2], 0)]);
        let mut dropped = Vec::new();
        assert!(
            make_record_room(
                config,
                &mut radix,
                &mut sequences,
                0,
                0,
                &mut (0, 0),
                |victim| {
                    dropped.push(victim.tokens.clone());
                    Ok(())
                }
            )
            .unwrap()
        );
        assert_eq!(dropped, [vec![2]]);
    }

    #[test]
    fn native_host_bytes_evict_unpinned_owner_without_summing_shared_kv() {
        let mut radix = skippy_cache::UnifiedRadixCache::new();
        let mut sequences = ResidentSequencePool::new(4);
        let first = sequences.allocate().unwrap();
        let second = sequences.allocate().unwrap();
        for (tokens, seq, bytes) in [(&[1, 2][..], first, 60), (&[1, 2, 3][..], second, 40)] {
            radix
                .insert_resident(
                    "model",
                    tokens,
                    bytes,
                    RadixResidentEntry {
                        page_id: seq.to_string(),
                        seq_id: seq,
                        token_count: tokens.len() as u64,
                        recompute_cost: 1,
                        retention_priority: 0,
                        checkpoint_kind: ResidentCheckpointKind::Prompt,
                    },
                )
                .unwrap();
        }
        let pin = radix.acquire_resident_checkpoint("model", &[1, 2]).unwrap();
        let config = skippy_cache::ResidentCacheConfig {
            max_entries: 8,
            max_bytes: 100,
            min_tokens: 1,
            reserved_seq_count: 4,
            max_resident_tokens: 2,
        };
        let mut dropped = Vec::new();
        let mut evicted = (0, 0);
        assert!(
            make_record_room(
                config,
                &mut radix,
                &mut sequences,
                30,
                0,
                &mut evicted,
                |seq| {
                    dropped.push(seq.value.seq_id);
                    Ok(())
                }
            )
            .unwrap()
        );
        assert_eq!(dropped, [second]);
        assert_eq!(radix.stats().resident_logical_bytes, 60);
        assert!(radix.resident_exact("model", &[1, 2]).is_some());
        assert!(radix.release_resident("model", &pin.stored_tokens));
    }

    #[test]
    fn pinned_checkpoint_owners_cannot_be_discarded_to_satisfy_ram_budget() {
        let mut radix = skippy_cache::UnifiedRadixCache::new();
        let mut sequences = ResidentSequencePool::new(4);
        let seq = sequences.allocate().unwrap();
        radix
            .insert_resident(
                "model",
                &[1, 2],
                90,
                RadixResidentEntry {
                    page_id: "owner".into(),
                    seq_id: seq,
                    token_count: 2,
                    recompute_cost: 1,
                    retention_priority: 0,
                    checkpoint_kind: ResidentCheckpointKind::Prompt,
                },
            )
            .unwrap();
        radix
            .acquire_resident_checkpoint("model", &[1, 2, 3])
            .unwrap();
        let config = skippy_cache::ResidentCacheConfig {
            max_entries: 8,
            max_bytes: 100,
            min_tokens: 1,
            reserved_seq_count: 4,
            max_resident_tokens: 0,
        };
        assert!(
            !make_record_room(
                config,
                &mut radix,
                &mut sequences,
                30,
                0,
                &mut (0, 0),
                |_| panic!("pinned checkpoint must not be dropped")
            )
            .unwrap()
        );
        assert_eq!(radix.stats().resident_entries, 1);
        assert_eq!(sequences.stats().0, 1);
    }

    #[test]
    fn post_decode_leaves_evict_before_prompt_checkpoints_under_cap() {
        const PROMPT_COUNT: usize = 18;
        const PROMPT_TOKENS: usize = 517;
        const POST_DECODE_TOKENS: usize = 651;
        const QUERY_TOKENS: usize = 523;
        const STATE_BYTES: u64 = 1024 * 1024;
        const LAYERS: u64 = 32;

        let caps = [
            skippy_cache::ResidentCacheConfig {
                max_entries: PROMPT_COUNT + 1,
                max_bytes: 0,
                min_tokens: 1,
                reserved_seq_count: 64,
                max_resident_tokens: 0,
            },
            skippy_cache::ResidentCacheConfig {
                max_entries: 64,
                max_bytes: (PROMPT_COUNT as u64 + 1) * STATE_BYTES,
                min_tokens: 1,
                reserved_seq_count: 64,
                max_resident_tokens: 0,
            },
        ];

        for cap in caps {
            let mut radix = skippy_cache::UnifiedRadixCache::new();
            let mut sequences = ResidentSequencePool::new(64);
            let mut evicted = (0usize, 0u64);
            let mut prompts = Vec::with_capacity(PROMPT_COUNT);

            for idx in 0..PROMPT_COUNT {
                let mut prompt = vec![100_000 + idx as i32; PROMPT_TOKENS];
                prompt[0] = 1;
                let mut post_decode = prompt.clone();
                post_decode.resize(POST_DECODE_TOKENS, 200_000 + idx as i32);

                assert!(
                    make_record_room(
                        cap,
                        &mut radix,
                        &mut sequences,
                        STATE_BYTES,
                        0,
                        &mut evicted,
                        |_| Ok(())
                    )
                    .unwrap()
                );
                let prompt_seq = sequences.allocate().unwrap();
                radix
                    .insert_resident(
                        "model",
                        &prompt,
                        STATE_BYTES,
                        RadixResidentEntry {
                            page_id: format!("prompt-{idx}"),
                            seq_id: prompt_seq,
                            token_count: PROMPT_TOKENS as u64,
                            recompute_cost: PROMPT_TOKENS as u64 * LAYERS,
                            retention_priority: 0,
                            checkpoint_kind: ResidentCheckpointKind::Prompt,
                        },
                    )
                    .unwrap();

                assert!(
                    make_record_room(
                        cap,
                        &mut radix,
                        &mut sequences,
                        STATE_BYTES,
                        0,
                        &mut evicted,
                        |_| Ok(())
                    )
                    .unwrap()
                );
                let decode_seq = sequences.allocate().unwrap();
                radix
                    .insert_resident(
                        "model",
                        &post_decode,
                        STATE_BYTES,
                        RadixResidentEntry {
                            page_id: format!("post-decode-{idx}"),
                            seq_id: decode_seq,
                            token_count: POST_DECODE_TOKENS as u64,
                            recompute_cost: POST_DECODE_TOKENS as u64 * LAYERS,
                            retention_priority: 0,
                            checkpoint_kind: ResidentCheckpointKind::PostDecode,
                        },
                    )
                    .unwrap();

                prompts.push((prompt, post_decode));
            }

            let last_evicted = evict_one_resident(
                &mut radix,
                &mut sequences,
                u64::MAX,
                if cap.max_bytes > 0 {
                    EvictionUnitBasis::CheckpointBytes
                } else {
                    EvictionUnitBasis::EntrySlots
                },
                |_| Ok(()),
            )
            .unwrap()
            .expect("final post-decode leaf should be evicted");
            assert_eq!(last_evicted.tokens.len(), POST_DECODE_TOKENS);
            assert_eq!(radix.stats().resident_entries, PROMPT_COUNT);

            for (idx, (prompt, post_decode)) in prompts.iter().enumerate() {
                assert!(
                    radix.resident_exact("model", post_decode).is_none(),
                    "post-decode leaf {idx} should have been evicted"
                );
                assert!(
                    radix.resident_exact("model", prompt).is_some(),
                    "prompt checkpoint {idx} should remain resident"
                );
                let mut query = prompt.clone();
                query.resize(QUERY_TOKENS, 300_000 + idx as i32);
                let hit = radix
                    .acquire_resident_checkpoint("model", &query)
                    .expect("523-token query must hit 517-token prompt checkpoint");
                assert_eq!(hit.matched_tokens, PROMPT_TOKENS);
                assert_eq!(hit.stored_tokens.len(), PROMPT_TOKENS);
                assert!(radix.release_resident("model", &hit.stored_tokens));
            }
        }
    }

    #[test]
    fn checkpoint_bytes_evict_cold_long_entries_before_fresh_short_prompt_prefixes() {
        const STATE_BYTES: u64 = 64 * 1024 * 1024;
        const LAYERS: u64 = 32;
        let cap = skippy_cache::ResidentCacheConfig {
            max_entries: 64,
            max_bytes: 2 * STATE_BYTES,
            min_tokens: 1,
            reserved_seq_count: 16,
            max_resident_tokens: 0,
        };
        let mut radix = skippy_cache::UnifiedRadixCache::new();
        let mut sequences = ResidentSequencePool::new(16);

        let cold_long: Vec<i32> = (10_000..12_000).collect();
        let s1 = sequences.allocate().unwrap();
        radix
            .insert_resident(
                "model",
                &cold_long,
                STATE_BYTES,
                RadixResidentEntry {
                    page_id: "cold-long".into(),
                    seq_id: s1,
                    token_count: cold_long.len() as u64,
                    recompute_cost: cold_long.len() as u64 * LAYERS,
                    retention_priority: 0,
                    checkpoint_kind: ResidentCheckpointKind::Prompt,
                },
            )
            .unwrap();

        let fresh_short: Vec<i32> = (20_000..20_300).collect();
        let s2 = sequences.allocate().unwrap();
        radix
            .insert_resident(
                "model",
                &fresh_short,
                STATE_BYTES,
                RadixResidentEntry {
                    page_id: "fresh-short".into(),
                    seq_id: s2,
                    token_count: fresh_short.len() as u64,
                    recompute_cost: fresh_short.len() as u64 * LAYERS,
                    retention_priority: 0,
                    checkpoint_kind: ResidentCheckpointKind::Prompt,
                },
            )
            .unwrap();

        let mut evicted = (0, 0);
        assert!(
            make_record_room(
                cap,
                &mut radix,
                &mut sequences,
                STATE_BYTES,
                0,
                &mut evicted,
                |_| Ok(()),
            )
            .unwrap()
        );
        assert_eq!(evicted.0, 1);
        assert!(radix.resident_exact("model", &cold_long).is_none());
        assert!(radix.resident_exact("model", &fresh_short).is_some());
    }

    #[test]
    fn checkpoint_bytes_linear_chain_evicts_oldest_ancestor_instead_of_fresh_tip() {
        const STATE_BYTES: u64 = 64 * 1024 * 1024;
        const LAYERS: u64 = 32;
        let cap = skippy_cache::ResidentCacheConfig {
            max_entries: 64,
            max_bytes: 2 * STATE_BYTES,
            min_tokens: 1,
            reserved_seq_count: 16,
            max_resident_tokens: 0,
        };
        let mut radix = skippy_cache::UnifiedRadixCache::new();
        let mut sequences = ResidentSequencePool::new(16);

        let turn1: Vec<i32> = (1..=300).collect();
        let s1 = sequences.allocate().unwrap();
        radix
            .insert_resident(
                "model",
                &turn1,
                STATE_BYTES,
                RadixResidentEntry {
                    page_id: "turn1".into(),
                    seq_id: s1,
                    token_count: turn1.len() as u64,
                    recompute_cost: turn1.len() as u64 * LAYERS,
                    retention_priority: 0,
                    checkpoint_kind: ResidentCheckpointKind::Prompt,
                },
            )
            .unwrap();

        let turn2: Vec<i32> = (1..=600).collect();
        let s2 = sequences.allocate().unwrap();
        radix
            .insert_resident(
                "model",
                &turn2,
                STATE_BYTES,
                RadixResidentEntry {
                    page_id: "turn2".into(),
                    seq_id: s2,
                    token_count: turn2.len() as u64,
                    recompute_cost: turn2.len() as u64 * LAYERS,
                    retention_priority: 0,
                    checkpoint_kind: ResidentCheckpointKind::Prompt,
                },
            )
            .unwrap();

        let mut evicted = (0, 0);
        assert!(
            make_record_room(
                cap,
                &mut radix,
                &mut sequences,
                STATE_BYTES,
                0,
                &mut evicted,
                |_| Ok(()),
            )
            .unwrap()
        );
        assert_eq!(evicted.0, 1);
        assert!(radix.resident_exact("model", &turn1).is_none());
        assert!(radix.resident_exact("model", &turn2).is_some());
    }

    #[test]
    fn post_decode_evicts_before_prompt_even_when_newer_and_longer() {
        const STATE_BYTES: u64 = 64 * 1024 * 1024;
        const LAYERS: u64 = 32;
        let cap = skippy_cache::ResidentCacheConfig {
            max_entries: 64,
            max_bytes: 2 * STATE_BYTES,
            min_tokens: 1,
            reserved_seq_count: 16,
            max_resident_tokens: 0,
        };
        let mut radix = skippy_cache::UnifiedRadixCache::new();
        let mut sequences = ResidentSequencePool::new(16);

        let prompt: Vec<i32> = (1..=300).collect();
        let s1 = sequences.allocate().unwrap();
        radix
            .insert_resident(
                "model",
                &prompt,
                STATE_BYTES,
                RadixResidentEntry {
                    page_id: "old-short-prompt".into(),
                    seq_id: s1,
                    token_count: prompt.len() as u64,
                    recompute_cost: prompt.len() as u64 * LAYERS,
                    retention_priority: 0,
                    checkpoint_kind: ResidentCheckpointKind::Prompt,
                },
            )
            .unwrap();

        let post_decode: Vec<i32> = (1..=2000).collect();
        let s2 = sequences.allocate().unwrap();
        radix
            .insert_resident(
                "model",
                &post_decode,
                STATE_BYTES,
                RadixResidentEntry {
                    page_id: "fresh-long-post-decode".into(),
                    seq_id: s2,
                    token_count: post_decode.len() as u64,
                    recompute_cost: post_decode.len() as u64 * LAYERS,
                    retention_priority: 0,
                    checkpoint_kind: ResidentCheckpointKind::PostDecode,
                },
            )
            .unwrap();

        let mut evicted = (0, 0);
        assert!(
            make_record_room(
                cap,
                &mut radix,
                &mut sequences,
                STATE_BYTES,
                0,
                &mut evicted,
                |_| Ok(()),
            )
            .unwrap()
        );
        assert_eq!(evicted.0, 1);
        assert!(radix.resident_exact("model", &post_decode).is_none());
        assert!(radix.resident_exact("model", &prompt).is_some());
    }
}
