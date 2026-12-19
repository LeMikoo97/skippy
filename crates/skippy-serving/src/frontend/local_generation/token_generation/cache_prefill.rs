//! Checkpoint-aware prefill yields native iterations between exact boundaries.
use super::*;
use crate::frontend::iteration_scheduler::iteration_work::{CheckpointTarget, prefix_key_of};
use crate::frontend::local_generation::resident_prefill::PromptPrefill;

pub(super) fn deferred_suffix_prefill_enabled(
    scheduling: Option<CacheSchedulingPolicy>,
    _max_tokens: u32,
) -> bool {
    scheduling.is_some_and(CacheSchedulingPolicy::cooperative)
}

fn deferred_suffix_split(
    restored_prefill_tokens: usize,
    prompt_token_count: usize,
    checkpoint_token_count: Option<usize>,
) -> (usize, Option<usize>) {
    let suffix_start = restored_prefill_tokens.min(prompt_token_count);
    let checkpoint = checkpoint_token_count
        .filter(|&boundary| boundary > suffix_start && boundary < prompt_token_count);
    (suffix_start, checkpoint)
}

/// Whether a repeat of this prompt has a checkpoint to resume from: the
/// chat boundary (restored or just exported), a restored lookup prefix, or
/// the exported prompt end. A lookup stops one token short of the sampled
/// tail, so the full-prompt state could never match it; exporting one is
/// then redundant.
fn prompt_end_covered(
    recurrent_cache_prefix_token_ids: Option<&[i32]>,
    prefill_tokens: &[i32],
    restored_prefill_tokens: usize,
    exported_chat_prefix: bool,
    exported_prompt_end: bool,
) -> bool {
    if exported_chat_prefix || exported_prompt_end {
        return true;
    }
    restored_prefill_tokens >= prefill_tokens.len()
        || recurrent_cache_prefix_token_ids.is_some_and(|checkpoint_tokens| {
            !checkpoint_tokens.is_empty()
                && checkpoint_tokens.len() <= prefill_tokens.len()
                && prefill_tokens.starts_with(checkpoint_tokens)
                && restored_prefill_tokens >= checkpoint_tokens.len()
        })
}

/// The boundaries a deferred prefill checkpoints, in prompt order.
///
/// Recurrent state resumes only at a checkpoint that is a whole prefix of the
/// request, so each kind serves requests the others cannot: the chat boundary
/// the next turn of the same conversation, the system boundary any request
/// with the same system messages, the shared grid a request sharing an
/// earlier part without message boundaries, and the prompt end an identical
/// repeat. Every distinct one is kept. A boundary the cache would not
/// record, being shorter than `min_tokens`, is not worth splitting the
/// prefill for. Candidates earlier in the list name a boundary they share.
///
/// The prompt end is the last token a lookup names, one short of the sampled
/// tail; the full-prompt state after it could never match a repeat's lookup.
/// It is kept only where the chat boundary does not already serve repeats.
fn deferred_checkpoint_boundaries(
    candidates: [(Option<usize>, DeferredCheckpointKind); 3],
    prompt_end: usize,
    restored_prefill_tokens: usize,
    prompt_token_count: usize,
    min_tokens: u64,
) -> Vec<(usize, DeferredCheckpointKind)> {
    let recordable = |boundary: usize| {
        boundary > restored_prefill_tokens
            && boundary < prompt_token_count
            && u64::try_from(boundary).unwrap_or(u64::MAX) >= min_tokens
    };
    let [(chat, _), ..] = candidates;
    let mut boundaries: Vec<_> = candidates
        .into_iter()
        .filter_map(|(boundary, kind)| {
            boundary
                .filter(|&boundary| recordable(boundary))
                .map(|boundary| (boundary, kind))
        })
        .collect();
    let chat_serves_repeats =
        chat.is_some_and(|chat| chat <= restored_prefill_tokens || recordable(chat));
    if !chat_serves_repeats && recordable(prompt_end) {
        boundaries.push((prompt_end, DeferredCheckpointKind::PromptEnd));
    }
    boundaries.sort_by_key(|&(boundary, _)| boundary);
    boundaries.dedup_by_key(|&mut (boundary, _)| boundary);
    boundaries
}

/// The boundary a deferred prefill exports its recurrent state at.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum DeferredCheckpointKind {
    /// The message history before the assistant turn.
    ChatPrefix,
    /// The system messages, up to where the first user's text begins.
    SystemPrefix,
    /// The stride grid's boundary before the prompt's tail.
    SharedGrid,
    /// The last token a lookup of this prompt names; a repeat resumes here.
    PromptEnd,
}

impl DeferredCheckpointKind {
    fn as_str(self) -> &'static str {
        match self {
            Self::ChatPrefix => "chat_prefix",
            Self::SystemPrefix => "system_prefix",
            Self::SharedGrid => "shared_grid",
            Self::PromptEnd => "prompt_end",
        }
    }

    fn decision_prefix(self) -> &'static str {
        match self {
            Self::ChatPrefix => "chat_prefix_checkpoint",
            Self::SystemPrefix => "system_prefix_checkpoint",
            Self::SharedGrid => "shared_prefill_checkpoint",
            Self::PromptEnd => "prompt_end_checkpoint",
        }
    }

    /// Boundaries shared between requests are durable checkpoints; the
    /// prompt end is durable only where it is the shared checkpoint itself.
    fn writes_through_l3(self, kv: Option<&KvStageIntegration>, boundary: usize) -> bool {
        match self {
            Self::PromptEnd => kv.is_some_and(|kv| kv.full_exact_state_writes_through_l3(boundary)),
            Self::ChatPrefix | Self::SystemPrefix | Self::SharedGrid => true,
        }
    }
}

pub(super) struct KvPrefillOutcome {
    pub(super) prompt_prefill_sample: Option<i32>,
    pub(super) decode_headroom_pending: bool,
}

struct PrefillRuntimeMetrics {
    runtime_lock_wait_ms: f64,
    runtime_lock_hold_ms: f64,
    runtime_lock_acquires: usize,
    prefill_chunk_count: usize,
    scheduler_batch_size_max: usize,
}

struct ScheduledKvPrefill {
    outcome: KvRestoreOutcome,
    prefill_deadline: PrefillDeadline,
    metrics: PrefillRuntimeMetrics,
}

impl StageOpenAiBackend {
    pub(super) fn restore_or_record_kv(
        &self,
        request: &LocalGeneration<'_>,
        session_id: &str,
        cache_stats: &mut GenerationCacheStats,
    ) -> InferenceResult<KvPrefillOutcome> {
        let prefill_timer = PhaseTimer::start();
        let prefilling = self.enter_openai_phase(&prefill_timer);
        let prefill_tokens =
            Arc::<[i32]>::from(&request.prompt_token_ids[..request.prompt_token_ids.len() - 1]);
        let ScheduledKvPrefill {
            mut outcome,
            prefill_deadline,
            mut metrics,
        } = self.schedule_kv_prefill(request, session_id, &prefill_tokens, cache_stats)?;
        let decode_headroom_pending = if outcome.capacity.admitted
            && deferred_suffix_prefill_enabled(
                self.kv.as_ref().map(|kv| kv.scheduling_policy()),
                request.max_tokens,
            ) {
            self.advance_deferred_kv_prefill(
                request,
                session_id,
                &prefill_tokens,
                prefill_deadline,
                &mut outcome,
                &mut metrics,
            )?
        } else {
            false
        };
        let KvRestoreOutcome {
            restored_prefill_tokens,
            prompt_prefill_sample,
            ..
        } = &outcome;
        if prompt_prefill_sample.is_some() {
            cache_stats.suffix_prefill_tokens = saturating_u32(
                request
                    .prompt_token_ids
                    .len()
                    .saturating_sub(*restored_prefill_tokens),
            );
        }
        cache_stats.prompt_ms = prefill_timer.elapsed_ms();
        if self.telemetry.is_debug_enabled() {
            let attrs = self.kv_prefill_attrs(
                request.ids,
                request.prompt_token_ids.len(),
                &outcome,
                &metrics,
            );
            drop(prefilling);
            self.emit_openai_phase("stage.openai_prefill", prefill_timer, attrs);
        }
        let KvRestoreOutcome {
            capacity,
            record,
            prompt_prefill_sample,
            ..
        } = outcome;
        self.telemetry.emit(
            "stage.openai_kv_record_decision",
            proactive_eviction_attrs(
                record.proactive_eviction_status,
                record.proactive_eviction_error_kind,
                record.proactive_eviction_target_tokens,
                record.proactive_evicted_entries,
                record.proactive_evicted_tokens,
            ),
        );
        let mut capacity_attrs = self.openai_attrs(request.ids);
        insert_resident_capacity_attrs(&mut capacity_attrs, &capacity);
        self.telemetry
            .emit("stage.openai_kv_capacity_decision", capacity_attrs);
        if !capacity.admitted {
            return Err(resident_capacity_admission_error(&capacity));
        }
        if let Some(error) = record.proactive_eviction_error {
            return Err(openai_backend_error(error));
        }
        Ok(KvPrefillOutcome {
            prompt_prefill_sample,
            decode_headroom_pending,
        })
    }

    fn schedule_kv_prefill(
        &self,
        request: &LocalGeneration<'_>,
        session_id: &str,
        prefill_tokens: &Arc<[i32]>,
        cache_stats: &mut GenerationCacheStats,
    ) -> InferenceResult<ScheduledKvPrefill> {
        let recurrent_cache_prefix_token_ids = request
            .recurrent_cache_prefix_token_ids
            .map(<[i32]>::to_vec);
        let max_tokens = request.max_tokens;
        let identity_timer = PhaseTimer::start();
        let (lookup_identities, refresh_cache_affinity) = match self.kv.as_ref() {
            Some(kv) => {
                let base = self.local_kv_message_base(session_id, request.ids);
                let identities = Arc::<[PrefillKvIdentity]>::from(kv.lookup_identities(
                    &self.config,
                    &base,
                    0,
                    prefill_tokens.as_ref(),
                ));
                let kv = kv.clone();
                let config = self.config.clone();
                let refresh_identities = Arc::clone(&identities);
                (
                    identities,
                    Box::new(move || kv.peek_cache_affinity(&config, &refresh_identities))
                        as Box<dyn Fn() -> skippy_scheduler::CacheAffinity + Send>,
                )
            }
            None => (
                Arc::<[PrefillKvIdentity]>::from([]),
                Box::new(skippy_scheduler::CacheAffinity::default)
                    as Box<dyn Fn() -> skippy_scheduler::CacheAffinity + Send>,
            ),
        };
        let kv_identity_ms = identity_timer.elapsed_ms();
        let cache_scheduling = self
            .kv
            .as_ref()
            .map_or(CacheSchedulingPolicy::Serialized, |kv| {
                kv.scheduling_policy()
            });
        let scheduler_backend = self.clone();
        let scheduler_session_id = session_id.to_string();
        let scheduler_ids = request.ids.clone();
        let scheduler_prefill_tokens = Arc::clone(prefill_tokens);
        let mut scheduler_cache_stats = std::mem::take(cache_stats);
        let prefill_deadline = self.prefill_deadline(request.prompt_token_ids.len());
        // Disk metadata probes must not occupy the iteration worker or runtime.
        // Keep the original deadline: time spent here still consumes its budget.
        if request
            .cancellation
            .is_some_and(skippy_inference_api::CancellationToken::is_cancelled)
        {
            return Err(InferenceError::backend("request cancelled"));
        }
        if let Some(kv) = self.kv.as_ref() {
            self.wait_for_pending_exact_records(
                kv,
                lookup_identities.as_ref(),
                request,
                prefill_deadline.overall(),
            );
        }
        let prepared_restore = self
            .kv
            .as_ref()
            .map(|kv| kv.prepare_exact_state_restore(lookup_identities.as_ref(), false));
        let outcome = self.iteration_scheduler.execute_cache_aware_runtime_timed(
            "feature-kv-restore-prefill-record",
            crate::frontend::iteration_scheduler::cache_runtime::CacheAwareRuntimeRequest {
                operation_id: request.ids.request_id_string(),
                deadline: prefill_deadline.overall(),
                cancellation: request.cancellation,
                prompt_tokens: Arc::clone(prefill_tokens),
                priority: request.ids.request_tier().priority(),
                scheduling: cache_scheduling,
                refresh_affinity: refresh_cache_affinity,
            },
            move |runtime, cache_operation| {
                let outcome = scheduler_backend.restore_or_record_kv_on_runtime(
                    runtime,
                    cache_operation,
                    &scheduler_ids,
                    &scheduler_session_id,
                    scheduler_prefill_tokens.as_ref(),
                    prepared_restore.as_ref(),
                    kv_identity_ms,
                    recurrent_cache_prefix_token_ids.as_deref(),
                    max_tokens,
                    &mut scheduler_cache_stats,
                )?;
                Ok((outcome, scheduler_cache_stats))
            },
        )?;
        let metrics = PrefillRuntimeMetrics {
            runtime_lock_wait_ms: outcome.runtime_lock_wait_ms,
            runtime_lock_hold_ms: outcome.runtime_lock_hold_ms,
            runtime_lock_acquires: 1,
            prefill_chunk_count: 1,
            scheduler_batch_size_max: 1,
        };
        let (outcome, updated_cache_stats) = outcome.value;
        *cache_stats = updated_cache_stats;
        Ok(ScheduledKvPrefill {
            outcome,
            prefill_deadline,
            metrics,
        })
    }

    /// Wait, outside the runtime, for a captured exact-state record on the
    /// prompt's own path that the record worker has not yet published, for
    /// at most the estimated prefill of the tokens it would save and never
    /// past `deadline`, the request's prefill deadline. The next request of
    /// a conversation can arrive right after the previous response, before
    /// that response's prompt-end checkpoint is published.
    fn wait_for_pending_exact_records(
        &self,
        kv: &crate::kv_integration::KvStageIntegration,
        identities: &[PrefillKvIdentity],
        request: &LocalGeneration<'_>,
        deadline: std::time::Instant,
    ) {
        let Some(identity) = identities
            .iter()
            .max_by_key(|identity| identity.token_ids.len())
        else {
            return;
        };
        // A wait must fit inside the request's own budget: time spent here
        // consumes the prefill deadline, so the wait ends by that deadline
        // even when the estimate alone would allow longer.
        let remaining = deadline.saturating_duration_since(std::time::Instant::now());
        let outcome = kv.wait_for_pending_exact_record(
            identity,
            |saved_tokens| {
                self.generation_service_estimator
                    .estimated_prefill_ms(saved_tokens)
                    .map(|ms| std::time::Duration::from_secs_f64(ms / 1_000.0))
                    .map(|wait| wait.min(remaining))
            },
            || {
                request
                    .cancellation
                    .is_some_and(skippy_inference_api::CancellationToken::is_cancelled)
            },
        );
        if let Some(outcome) = outcome
            && self.telemetry.is_debug_enabled()
        {
            let mut attrs = self.openai_attrs(request.ids);
            attrs.insert(
                "skippy.kv.decision".to_string(),
                json!("pending_record_wait"),
            );
            attrs.insert(
                "skippy.kv.pending_tokens".to_string(),
                json!(outcome.pending_tokens),
            );
            attrs.insert(
                "skippy.kv.waited_ms".to_string(),
                json!(outcome.waited.as_secs_f64() * 1_000.0),
            );
            attrs.insert("skippy.kv.result".to_string(), json!(outcome.end.result()));
            self.telemetry
                .emit_debug("stage.openai_kv_lookup_decision", attrs);
        }
    }

    /// Queue the prompt-end exact-state recording and decode-batch headroom
    fn advance_deferred_kv_prefill(
        &self,
        request: &LocalGeneration<'_>,
        session_id: &str,
        prefill_tokens: &Arc<[i32]>,
        prefill_deadline: PrefillDeadline,
        outcome: &mut KvRestoreOutcome,
        metrics: &mut PrefillRuntimeMetrics,
    ) -> InferenceResult<bool> {
        let max_tokens = request.max_tokens;
        let restored_prefill = outcome.restored_prefill;
        let restored_prefill_tokens = outcome.restored_prefill_tokens;
        let mut prompt = PromptPrefill::begin(
            session_id,
            request.prompt_token_ids.len(),
            std::num::NonZeroU32::new(max_tokens),
            restored_prefill_tokens,
            prefill_deadline,
            request.cancellation,
            self.iteration_scheduler.prefilling(),
        );
        let exact_state = self
            .kv
            .as_ref()
            .is_some_and(|kv| kv.retains_recurrent_checkpoints());
        let checkpoints = if exact_state {
            self.deferred_exact_checkpoints(
                request,
                session_id,
                prefill_tokens,
                restored_prefill_tokens,
            )
        } else {
            Vec::new()
        };
        let (mut suffix_start, _) = deferred_suffix_split(
            restored_prefill_tokens,
            request.prompt_token_ids.len(),
            None,
        );
        let mut checkpoint_chunks = 0usize;
        let mut exported_chat_prefix = false;
        let mut exported_prompt_end = false;
        for (checkpoint, kind) in checkpoints {
            let Some(boundary) = deferred_suffix_split(
                suffix_start,
                request.prompt_token_ids.len(),
                usize::try_from(checkpoint.identity.token_count).ok(),
            )
            .1
            else {
                continue;
            };
            let target = CheckpointTarget {
                boundary,
                key: prefix_key_of(&checkpoint.page_id),
            };
            let checkpoint_prefill = self.prefill_suffix(
                &prompt,
                suffix_start,
                Some(target),
                &request.prompt_token_ids[suffix_start..boundary],
                None,
                false,
            )?;
            prompt.note_captured_prefix(target.key, boundary);
            checkpoint_chunks = checkpoint_chunks.saturating_add(checkpoint_prefill.chunk_count);
            metrics.scheduler_batch_size_max = metrics
                .scheduler_batch_size_max
                .max(checkpoint_prefill.max_batch_size);
            metrics.runtime_lock_wait_ms += checkpoint_prefill.runtime_lock_wait_ms;
            metrics.runtime_lock_hold_ms += checkpoint_prefill.runtime_lock_hold_ms;
            metrics.runtime_lock_acquires = metrics
                .runtime_lock_acquires
                .saturating_add(checkpoint_prefill.chunk_count);

            if self.enqueue_exact_state_record_at_tokens(
                session_id,
                request.ids,
                request.prompt_token_ids[..boundary].to_vec(),
                ExactStateCheckpoint {
                    decision_prefix: kind.decision_prefix(),
                    write_through_l3: kind.writes_through_l3(self.kv.as_deref(), boundary),
                    kv_export: ExactStateKvExport::Now,
                    turn_end: false,
                },
            ) {
                outcome.record.resident_enqueued_checkpoints = outcome
                    .record
                    .resident_enqueued_checkpoints
                    .saturating_add(1);
                exported_chat_prefix |= kind == DeferredCheckpointKind::ChatPrefix;
                exported_prompt_end |= boundary == prefill_tokens.len();
            }
            suffix_start = boundary;
        }

        let suffix_outcome = self.prefill_suffix(
            &prompt,
            suffix_start,
            None,
            &request.prompt_token_ids[suffix_start..],
            request.sampling.enabled.then_some(request.sampling),
            max_tokens > 0,
        )?;
        outcome.prompt_prefill_sample = if max_tokens > 0 {
            Some(suffix_outcome.predicted.ok_or_else(|| {
                InferenceError::backend("deferred suffix prefill was not sampled")
            })?)
        } else {
            None
        };
        metrics.prefill_chunk_count = checkpoint_chunks.saturating_add(suffix_outcome.chunk_count);
        metrics.scheduler_batch_size_max = metrics
            .scheduler_batch_size_max
            .max(suffix_outcome.max_batch_size);
        metrics.runtime_lock_wait_ms += suffix_outcome.runtime_lock_wait_ms;
        metrics.runtime_lock_hold_ms += suffix_outcome.runtime_lock_hold_ms;
        metrics.runtime_lock_acquires = metrics
            .runtime_lock_acquires
            .saturating_add(suffix_outcome.chunk_count);

        if exact_state {
            // The final chunk samples the prompt's next token but leaves
            // the native session at the full-prompt boundary. Exporting
            // that state is useful for growing prompts, but is strictly
            // best-effort after the preferred shared checkpoint above.
            // Keep off-checkpoint states resident so every stage reopens
            // from the same durable boundary after a restart.
            //
            // A recurrent prompt records its states here rather than in
            // `record_and_evict_kv`, so it also frees its decode batch
            // here, in the same queued operation as its prompt-end state.
            // Waiting for the eviction would hold back the token this
            // prefill has already sampled. Queuing it as a command of its
            // own fills the scheduler's command queue when several
            // prompts finish prefill together, and their first decode
            // steps are then rejected. If the command queue is already
            // full here, checkpoint capture stays optional and the
            // eviction is carried onto the first decode operation instead
            // so decode never starts without freeing headroom.
            if prompt_end_covered(
                request.recurrent_cache_prefix_token_ids,
                prefill_tokens.as_ref(),
                restored_prefill_tokens,
                exported_chat_prefix,
                exported_prompt_end,
            ) {
                return Ok(self.enqueue_decode_headroom(session_id, &mut outcome.record));
            }
            return Ok(self.enqueue_final_exact_state_and_headroom(
                session_id,
                request.ids,
                request.prompt_token_ids.to_vec(),
                &mut outcome.record,
            ));
        } else {
            let record_prefill_tokens = Arc::clone(prefill_tokens);
            let scheduler_backend = self.clone();
            let scheduler_session_id = session_id.to_string();
            let scheduler_ids = request.ids.clone();
            let emit_debug = self.telemetry.is_debug_enabled();
            let record_outcome = self.iteration_scheduler.execute_runtime_timed_bounded(
                "feature-kv-record",
                request.ids.request_id_string(),
                prefill_deadline.record(),
                request.cancellation,
                move |runtime| {
                    let record = scheduler_backend.record_and_evict_kv(
                        runtime,
                        &scheduler_session_id,
                        &scheduler_ids,
                        record_prefill_tokens.as_ref(),
                        restored_prefill,
                        restored_prefill_tokens < record_prefill_tokens.len(),
                    );
                    Ok((record, emit_debug.then(|| runtime.session_stats())))
                },
            )?;
            metrics.runtime_lock_wait_ms += record_outcome.runtime_lock_wait_ms;
            metrics.runtime_lock_hold_ms += record_outcome.runtime_lock_hold_ms;
            metrics.runtime_lock_acquires = metrics.runtime_lock_acquires.saturating_add(1);
            (outcome.record, outcome.runtime_sessions_after) = record_outcome.value;
        }
        Ok(false)
    }

    fn kv_prefill_attrs(
        &self,
        ids: &InferenceGenerationIds,
        prompt_tokens: usize,
        outcome: &KvRestoreOutcome,
        metrics: &PrefillRuntimeMetrics,
    ) -> std::collections::BTreeMap<String, serde_json::Value> {
        let prompt_tail_tokens = usize::from(outcome.prompt_prefill_sample.is_some());
        let mut attrs = self.openai_attrs(ids);
        attrs.insert(
            "llama_stage.prefill_token_count".to_string(),
            json!(
                prompt_tokens
                    .saturating_sub(1)
                    .saturating_add(prompt_tail_tokens)
            ),
        );
        attrs.insert(
            "llama_stage.prefill_chunk_count".to_string(),
            json!(metrics.prefill_chunk_count),
        );
        attrs.insert(
            "skippy.scheduler.prefill_batch_size_max".to_string(),
            json!(metrics.scheduler_batch_size_max),
        );
        attrs.insert(
            "skippy.kv.restored_prefill".to_string(),
            json!(outcome.restored_prefill),
        );
        attrs.insert(
            "skippy.kv.restored_prefill_tokens".to_string(),
            json!(outcome.restored_prefill_tokens),
        );
        attrs.insert(
            "skippy.kv.prefill_suffix_tokens".to_string(),
            json!(
                prompt_tokens
                    .saturating_sub(1)
                    .saturating_sub(outcome.restored_prefill_tokens)
                    .saturating_add(prompt_tail_tokens)
            ),
        );
        attrs.insert(
            "skippy.kv.recorded_pages".to_string(),
            json!(outcome.record.resident_recorded_pages),
        );
        attrs.insert(
            "skippy.kv.enqueued_checkpoint_pages".to_string(),
            json!(outcome.record.resident_enqueued_checkpoints),
        );
        insert_resident_capacity_attrs(&mut attrs, &outcome.capacity);
        attrs.insert(
            "llama_stage.runtime_lock_wait_ms".to_string(),
            json!(metrics.runtime_lock_wait_ms),
        );
        attrs.insert(
            "llama_stage.runtime_lock_hold_ms".to_string(),
            json!(metrics.runtime_lock_hold_ms),
        );
        attrs.insert(
            "llama_stage.runtime_lock_acquires".to_string(),
            json!(metrics.runtime_lock_acquires),
        );
        Self::insert_runtime_session_stats(
            &mut attrs,
            "llama_stage.runtime_sessions_before",
            outcome
                .runtime_sessions_before
                .as_ref()
                .expect("debug session snapshot collected"),
        );
        Self::insert_runtime_session_stats(
            &mut attrs,
            "llama_stage.runtime_sessions_after",
            outcome
                .runtime_sessions_after
                .as_ref()
                .expect("debug session snapshot collected"),
        );
        attrs
    }

    /// Queue the full-prompt exact-state recording and decode-batch headroom
    /// eviction together as one detached scheduler operation. Returns `true`
    /// when resident decode-batch headroom could not be queued and must run
    /// with the session's first decode operation instead.
    pub(in crate::frontend::local_generation) fn enqueue_final_exact_state_and_headroom(
        &self,
        session_id: &str,
        ids: &InferenceGenerationIds,
        prompt_tokens: Vec<i32>,
        record: &mut KvRecordResult,
    ) -> bool {
        let headroom = self
            .kv
            .as_ref()
            .filter(|kv| kv.records_resident_prefixes())
            .map(|kv| self.decode_headroom_operation(Arc::clone(kv), session_id));
        let frees_decode_batch = headroom.is_some();
        let token_count = prompt_tokens.len();
        let record_state = self.exact_state_record_operation(
            session_id,
            ids,
            prompt_tokens,
            ExactStateCheckpoint {
                decision_prefix: "final_prefill_state",
                write_through_l3: self
                    .kv
                    .as_ref()
                    .is_some_and(|kv| kv.full_exact_state_writes_through_l3(token_count)),
                kv_export: ExactStateKvExport::Now,
                turn_end: false,
            },
        );
        let queued = self.enqueue_exact_state_operation(
            ids,
            "final_prefill_state",
            token_count as u64,
            move |runtime| {
                record_state(runtime);
                if let Some(free_decode_batch) = headroom {
                    let _ = free_decode_batch(runtime);
                }
            },
        );
        if queued {
            record.resident_enqueued_checkpoints =
                record.resident_enqueued_checkpoints.saturating_add(1);
        }
        if frees_decode_batch {
            record.proactive_eviction_status = if queued {
                "enqueued"
            } else {
                "deferred_to_decode"
            };
        }
        frees_decode_batch && !queued
    }

    /// Queue resident decode-batch headroom eviction alone when the prompt's
    /// chat-prefix checkpoint already covers the reusable history. Returns
    /// `true` when eviction could not be queued and must run with the first
    /// decode operation.
    pub(in crate::frontend::local_generation) fn enqueue_decode_headroom(
        &self,
        session_id: &str,
        record: &mut KvRecordResult,
    ) -> bool {
        let Some(headroom) = self
            .kv
            .as_ref()
            .filter(|kv| kv.records_resident_prefixes())
            .map(|kv| self.decode_headroom_operation(Arc::clone(kv), session_id))
        else {
            return false;
        };
        let queued = self
            .iteration_scheduler
            .execute_runtime_detached("feature-decode-headroom", move |runtime| {
                let _ = headroom(runtime);
            })
            .is_ok();
        record.proactive_eviction_status = if queued {
            "enqueued"
        } else {
            "deferred_to_decode"
        };
        !queued
    }

    /// The recurrent checkpoints a deferred prefill exports, in prompt order.
    fn deferred_exact_checkpoints(
        &self,
        request: &LocalGeneration<'_>,
        session_id: &str,
        prefill_tokens: &[i32],
        restored_prefill_tokens: usize,
    ) -> Vec<(PrefillKvIdentity, DeferredCheckpointKind)> {
        let Some(kv) = self
            .kv
            .as_ref()
            .filter(|kv| kv.retains_recurrent_checkpoints())
        else {
            return Vec::new();
        };
        let base = self.local_kv_message_base(session_id, request.ids);
        let mut shared_checkpoint =
            kv.exact_shared_checkpoint_identity(&self.config, &base, 0, prefill_tokens);
        let mut chat_checkpoint = request
            .recurrent_cache_prefix_token_ids
            .filter(|checkpoint_tokens| {
                !checkpoint_tokens.is_empty()
                    && checkpoint_tokens.len() <= prefill_tokens.len()
                    && prefill_tokens.starts_with(checkpoint_tokens)
            })
            .map(|checkpoint_tokens| {
                kv.prefill_identity(&self.config, &base, 0, checkpoint_tokens)
            });
        let mut system_checkpoint = request
            .shared_system_prefix_tokens
            .and_then(|tokens| prefill_tokens.get(..tokens))
            .map(|checkpoint_tokens| {
                kv.prefill_identity(&self.config, &base, 0, checkpoint_tokens)
            });
        let boundary_of = |checkpoint: &Option<PrefillKvIdentity>| {
            checkpoint
                .as_ref()
                .and_then(|identity| usize::try_from(identity.identity.token_count).ok())
        };
        let shared_boundary = boundary_of(&shared_checkpoint);
        let chat_boundary = boundary_of(&chat_checkpoint);
        let system_boundary = boundary_of(&system_checkpoint);
        let prompt_tokens = prefill_tokens.len().saturating_add(1);
        let boundaries = deferred_checkpoint_boundaries(
            [
                (chat_boundary, DeferredCheckpointKind::ChatPrefix),
                (system_boundary, DeferredCheckpointKind::SystemPrefix),
                (shared_boundary, DeferredCheckpointKind::SharedGrid),
            ],
            prefill_tokens.len(),
            restored_prefill_tokens,
            prompt_tokens,
            kv.checkpoint_policy.min_tokens,
        );
        if self.telemetry.is_debug_enabled() {
            let mut attrs = self.openai_attrs(request.ids);
            attrs.insert(
                "skippy.kv.decision".to_string(),
                json!("checkpoint_boundary"),
            );
            attrs.insert("skippy.kv.prompt_tokens".to_string(), json!(prompt_tokens));
            attrs.insert(
                "skippy.kv.restored_prefill_tokens".to_string(),
                json!(restored_prefill_tokens),
            );
            attrs.insert(
                "skippy.kv.chat_checkpoint_tokens".to_string(),
                json!(chat_boundary),
            );
            attrs.insert(
                "skippy.kv.shared_checkpoint_tokens".to_string(),
                json!(shared_boundary),
            );
            attrs.insert(
                "skippy.kv.system_checkpoint_tokens".to_string(),
                json!(system_boundary),
            );
            let kinds: Vec<_> = boundaries.iter().map(|&(_, kind)| kind.as_str()).collect();
            attrs.insert("skippy.kv.checkpoint_kinds".to_string(), json!(kinds));
            self.telemetry
                .emit_debug("stage.openai_kv_record_decision", attrs);
        }
        boundaries
            .into_iter()
            .filter_map(|(_, kind)| {
                match kind {
                    DeferredCheckpointKind::ChatPrefix => chat_checkpoint.take(),
                    DeferredCheckpointKind::SystemPrefix => system_checkpoint.take(),
                    DeferredCheckpointKind::SharedGrid => shared_checkpoint.take(),
                    DeferredCheckpointKind::PromptEnd => {
                        Some(kv.prefill_identity(&self.config, &base, 0, prefill_tokens))
                    }
                }
                .map(|identity| (identity, kind))
            })
            .collect()
    }

    #[allow(clippy::too_many_arguments)]
    fn restore_or_record_kv_on_runtime(
        &self,
        runtime: &mut RuntimeState,
        cache_operation: &CacheRuntimeContext,
        ids: &InferenceGenerationIds,
        session_id: &str,
        prefill_tokens: &[i32],
        prepared_restore: Option<&crate::kv_integration::PreparedExactStateRestore>,
        kv_identity_ms: f64,
        recurrent_cache_prefix_token_ids: Option<&[i32]>,
        max_tokens: u32,
        cache_stats: &mut GenerationCacheStats,
    ) -> InferenceResult<KvRestoreOutcome> {
        ensure_cache_operation_active(runtime, session_id, cache_operation)?;
        let emit_debug = self.telemetry.is_debug_enabled();
        let runtime_sessions_before = emit_debug.then(|| runtime.session_stats());
        let (restored_prefill, restored_prefill_tokens, protected_resident_seq_id) =
            if let Some(kv) = self.kv.as_ref() {
                cache_stats.status = "miss";
                self.lookup_and_restore_kv(
                    kv,
                    runtime,
                    session_id,
                    ids,
                    prefill_tokens,
                    prepared_restore.ok_or_else(|| {
                        InferenceError::backend("missing prepared exact-state lookup")
                    })?,
                    kv_identity_ms,
                    cache_stats,
                )
            } else {
                (false, 0, None)
            };
        ensure_cache_operation_active(runtime, session_id, cache_operation)?;
        let capacity = if let Some(kv) = self.kv.as_ref() {
            let request_tokens = if kv.payload == StagePrefixCachePayload::ResidentKv {
                prefill_tokens
                    .len()
                    .saturating_sub(restored_prefill_tokens)
                    .saturating_add(usize::from(max_tokens > 0)) as u64
            } else {
                prefill_tokens.len() as u64
            };
            kv.admit_resident_capacity(
                runtime,
                session_id,
                request_tokens,
                // Prefill reserves its actual suffix and final prompt token.
                // Decode admission owns any later batch watermark; reserving
                // it here would reject prompts that fit the context exactly.
                0,
                0,
                protected_resident_seq_id,
            )
            .map_err(openai_backend_error)?
        } else {
            crate::kv_integration::ResidentCapacityDecision {
                admitted: true,
                ..crate::kv_integration::ResidentCapacityDecision::default()
            }
        };
        ensure_cache_operation_active(runtime, session_id, cache_operation)?;
        if !capacity.admitted {
            return Ok(KvRestoreOutcome {
                runtime_sessions_before,
                runtime_sessions_after: emit_debug.then(|| runtime.session_stats()),
                restored_prefill: false,
                restored_prefill_tokens: 0,
                capacity,
                record: KvRecordResult::default(),
                prompt_prefill_sample: None,
            });
        }
        let deferred_suffix_prefill = deferred_suffix_prefill_enabled(
            self.kv.as_ref().map(|kv| kv.scheduling_policy()),
            max_tokens,
        );
        if deferred_suffix_prefill {
            runtime
                .ensure_session_active(session_id)
                .map_err(openai_backend_error)?;
            cache_stats.matched_prefix_tokens = saturating_u32(restored_prefill_tokens);
            cache_stats.suffix_prefill_tokens =
                saturating_u32(prefill_tokens.len().saturating_sub(restored_prefill_tokens));
            return Ok(KvRestoreOutcome {
                runtime_sessions_before,
                runtime_sessions_after: emit_debug.then(|| runtime.session_stats()),
                restored_prefill,
                restored_prefill_tokens,
                capacity,
                record: KvRecordResult::default(),
                prompt_prefill_sample: None,
            });
        }
        let prompt_prefill_sample = None;
        let mut decoded_prefill_suffix = false;
        let cache_prefill_chunk_tokens = usize::try_from(self.config.n_ubatch.unwrap_or(256))
            .unwrap_or(2_048)
            .clamp(1, 2_048);
        if restored_prefill_tokens < prefill_tokens.len() {
            decoded_prefill_suffix = true;
            if let Some(checkpoint_tokens) =
                recurrent_cache_prefix_token_ids.filter(|checkpoint_tokens| {
                    !checkpoint_tokens.is_empty()
                        && checkpoint_tokens.len() <= prefill_tokens.len()
                        && prefill_tokens.starts_with(checkpoint_tokens)
                        && restored_prefill_tokens < checkpoint_tokens.len()
                })
            {
                prefill_cache_chunks(
                    runtime,
                    session_id,
                    &checkpoint_tokens[restored_prefill_tokens..],
                    cache_prefill_chunk_tokens,
                    cache_operation,
                )?;
                ensure_cache_operation_active(runtime, session_id, cache_operation)?;
                // This branch is the max_tokens=0 prefill-only fallback. The
                // chat-prefix state must be exported before this same runtime
                // operation advances through the remaining suffix. A detached
                // command cannot run until this operation releases the scheduler,
                // by which point the canonical-position guard would reject the
                // earlier checkpoint. Generation requests use the split, detached
                // FIFO checkpoint path in `restore_or_record_kv` instead.
                let _ = self.record_exact_state_at_tokens(
                    runtime,
                    session_id,
                    ids,
                    checkpoint_tokens,
                    ExactStateCheckpoint {
                        decision_prefix: "chat_prefix_checkpoint",
                        write_through_l3: true,
                        kv_export: ExactStateKvExport::Now,
                        turn_end: false,
                    },
                );
                prefill_cache_chunks(
                    runtime,
                    session_id,
                    &prefill_tokens[checkpoint_tokens.len()..],
                    cache_prefill_chunk_tokens,
                    cache_operation,
                )?;
            } else if let Some(kv) = self.kv.as_ref().filter(|kv| kv.payload_is_exact_state()) {
                // Recurrent and full-state payloads cannot reconstruct a shorter
                // shared prefix from the state at the end of the request. Stop
                // at the near-tail grid boundary while prefilling and snapshot
                // native state there; the final exact state is recorded by
                // `record_and_evict_kv` below. One checkpoint bounds both the
                // extra prefill split and the very large recurrent-state export.
                let base = self.local_kv_message_base(session_id, ids);
                let checkpoint =
                    kv.exact_shared_checkpoint_identity(&self.config, &base, 0, prefill_tokens);
                if let Some(identity) = checkpoint.filter(|identity| {
                    identity.identity.token_count as usize > restored_prefill_tokens
                }) {
                    let boundary = identity.identity.token_count as usize;
                    prefill_cache_chunks(
                        runtime,
                        session_id,
                        &prefill_tokens[restored_prefill_tokens..boundary],
                        cache_prefill_chunk_tokens,
                        cache_operation,
                    )?;
                    ensure_cache_operation_active(runtime, session_id, cache_operation)?;
                    let cold_prefill_cost = self
                        .generation_service_estimator
                        .estimated_prefill_ms(boundary);
                    let l3_cost = kv.l3_benefit_cost(cold_prefill_cost);
                    kv.record_exact_state_with_cost(
                        runtime,
                        session_id,
                        &identity,
                        crate::kv_integration::CaptureAdmission::BestEffort,
                        l3_cost,
                    )
                    .map_err(openai_backend_error)?;
                    prefill_cache_chunks(
                        runtime,
                        session_id,
                        &prefill_tokens[boundary..],
                        cache_prefill_chunk_tokens,
                        cache_operation,
                    )?;
                } else {
                    prefill_cache_chunks(
                        runtime,
                        session_id,
                        &prefill_tokens[restored_prefill_tokens..],
                        cache_prefill_chunk_tokens,
                        cache_operation,
                    )?;
                }
            } else {
                prefill_cache_chunks(
                    runtime,
                    session_id,
                    &prefill_tokens[restored_prefill_tokens..],
                    cache_prefill_chunk_tokens,
                    cache_operation,
                )?;
            }
        }
        ensure_cache_operation_active(runtime, session_id, cache_operation)?;
        cache_stats.matched_prefix_tokens = saturating_u32(restored_prefill_tokens);
        cache_stats.suffix_prefill_tokens =
            saturating_u32(prefill_tokens.len().saturating_sub(restored_prefill_tokens));
        let record = self.record_and_evict_kv(
            runtime,
            session_id,
            ids,
            prefill_tokens,
            restored_prefill,
            decoded_prefill_suffix,
        );
        let runtime_sessions_after = emit_debug.then(|| runtime.session_stats());
        Ok(KvRestoreOutcome {
            runtime_sessions_before,
            runtime_sessions_after,
            restored_prefill,
            restored_prefill_tokens,
            capacity,
            record,
            prompt_prefill_sample,
        })
    }
}

#[cfg(test)]
#[test]
fn resident_kv_suffix_prefill_stays_inside_the_cache_operation() {
    assert!(!deferred_suffix_prefill_enabled(
        Some(CacheSchedulingPolicy::Serialized),
        1,
    ));
}

#[cfg(test)]
#[test]
fn recurrent_suffix_prefill_includes_prefill_only_requests() {
    assert!(deferred_suffix_prefill_enabled(
        Some(CacheSchedulingPolicy::Cooperative),
        1,
    ));
    assert!(deferred_suffix_prefill_enabled(
        Some(CacheSchedulingPolicy::Cooperative),
        0,
    ));
    assert!(!deferred_suffix_prefill_enabled(None, 1));
}

#[cfg(test)]
#[test]
fn deferred_suffix_split_respects_restore_and_prompt_boundaries() {
    assert_eq!(deferred_suffix_split(0, 10, Some(4)), (0, Some(4)));
    assert_eq!(deferred_suffix_split(4, 10, Some(4)), (4, None));
    assert_eq!(deferred_suffix_split(8, 10, Some(4)), (8, None));
    assert_eq!(deferred_suffix_split(4, 10, Some(10)), (4, None));
    assert_eq!(deferred_suffix_split(99, 10, Some(4)), (10, None));
}

#[cfg(test)]
#[test]
fn deferred_checkpoints_keep_every_distinct_boundary_in_prompt_order() {
    use DeferredCheckpointKind::{ChatPrefix, PromptEnd, SharedGrid, SystemPrefix};
    let prompt = 10;
    let prompt_end = 9;
    for (chat, system, shared, restored, expected) in [
        // The next turn needs the chat boundary, a new conversation with the
        // same system messages the system boundary, and others the grid.
        (
            Some(8),
            Some(3),
            Some(4),
            0,
            vec![(3, SystemPrefix), (4, SharedGrid), (8, ChatPrefix)],
        ),
        (
            Some(6),
            None,
            Some(8),
            0,
            vec![(6, ChatPrefix), (8, SharedGrid)],
        ),
        // A shared boundary is exported once, named by the earlier candidate.
        (Some(6), None, Some(6), 0, vec![(6, ChatPrefix)]),
        (Some(9), None, None, 0, vec![(9, ChatPrefix)]),
        (
            Some(8),
            Some(4),
            Some(4),
            0,
            vec![(4, SystemPrefix), (8, ChatPrefix)],
        ),
        // Without a chat boundary serving repeats, an identical repeat
        // resumes from the last token its lookup names.
        (
            None,
            None,
            Some(8),
            0,
            vec![(8, SharedGrid), (9, PromptEnd)],
        ),
        (None, None, None, 0, vec![(9, PromptEnd)]),
        (None, Some(9), None, 0, vec![(9, SystemPrefix)]),
        (Some(6), None, None, 0, vec![(6, ChatPrefix)]),
        // Restored, at the prompt end, or beyond it: not exported.
        (Some(4), Some(3), Some(8), 4, vec![(8, SharedGrid)]),
        (Some(6), None, Some(4), 4, vec![(6, ChatPrefix)]),
        (
            Some(10),
            None,
            Some(8),
            0,
            vec![(8, SharedGrid), (9, PromptEnd)],
        ),
        (
            Some(99),
            None,
            Some(8),
            0,
            vec![(8, SharedGrid), (9, PromptEnd)],
        ),
        (Some(10), None, Some(4), 4, vec![(9, PromptEnd)]),
        (None, None, None, 9, vec![]),
    ] {
        assert_eq!(
            deferred_checkpoint_boundaries(
                [
                    (chat, ChatPrefix),
                    (system, SystemPrefix),
                    (shared, SharedGrid)
                ],
                prompt_end,
                restored,
                prompt,
                0,
            ),
            expected,
            "chat {chat:?} system {system:?} shared {shared:?} restored {restored}"
        );
    }
}

#[cfg(test)]
#[test]
fn deferred_checkpoints_skip_boundaries_the_cache_would_not_record() {
    use DeferredCheckpointKind::{ChatPrefix, PromptEnd, SharedGrid, SystemPrefix};
    for (chat, system, shared, expected) in [
        (
            (Some(300), ChatPrefix),
            (Some(40), SystemPrefix),
            (Some(256), SharedGrid),
            vec![(256, SharedGrid), (300, ChatPrefix)],
        ),
        (
            (None, ChatPrefix),
            (Some(40), SystemPrefix),
            (Some(256), SharedGrid),
            vec![(256, SharedGrid), (399, PromptEnd)],
        ),
    ] {
        assert_eq!(
            deferred_checkpoint_boundaries([chat, system, shared], 399, 0, 400, 256),
            expected,
            "{chat:?} {system:?} {shared:?}"
        );
    }
    assert_eq!(
        deferred_checkpoint_boundaries(
            [(None, ChatPrefix), (None, SystemPrefix), (None, SharedGrid)],
            199,
            0,
            200,
            256,
        ),
        vec![]
    );
}

#[cfg(test)]
#[test]
fn deferred_exact_prefill_satisfies_the_recurrent_checkpoint_gate() {
    assert!(initial_recurrent_checkpoint_attempted(true, Some(42)));
    assert!(!initial_recurrent_checkpoint_attempted(true, None));
    assert!(initial_recurrent_checkpoint_attempted(false, None));
}

#[cfg(test)]
#[test]
fn prompt_end_covered_by_export_or_restore() {
    let prefill = [1, 2, 3, 4, 5, 6];
    let chat = [1, 2, 3, 4];
    for (candidate, restored, exported_chat, exported_prompt_end, expected) in [
        (Some(chat.as_slice()), 0, true, false, true),
        (Some(chat.as_slice()), 4, false, false, true),
        (Some(chat.as_slice()), 6, false, false, true),
        (Some(chat.as_slice()), 2, false, false, false),
        (Some([1, 2, 9, 4].as_slice()), 4, false, false, false),
        (None, 4, false, false, false),
        (None, 0, false, true, true),
        (None, prefill.len(), false, false, true),
    ] {
        assert_eq!(
            prompt_end_covered(
                candidate,
                &prefill,
                restored,
                exported_chat,
                exported_prompt_end
            ),
            expected,
            "candidate {candidate:?} restored {restored} exported_chat {exported_chat} \
             exported_prompt_end {exported_prompt_end}"
        );
    }
}
