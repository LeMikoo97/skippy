use super::*;
use crate::kv_integration::SessionEndCapture;
use crate::kv_integration::{ResidentPrefixRecord, ResidentRecordOutcome, ResidentRecordSkip};
use skippy_scheduler::step_plan::CacheCaptureUrgency;

/// Owns one unit of the test-only outstanding-capture counter for a single
/// detached capture task. Construction increments the counter, so the unit is
/// accounted for from before the task is submitted; dropping the guard — on
/// completion, skip, error, panic, or when a rejected/never-run operation is
/// dropped by the scheduler — releases it exactly once.
#[cfg(test)]
pub(crate) struct CaptureTaskOutstandingGuard(std::sync::Arc<std::sync::atomic::AtomicUsize>);

#[cfg(test)]
impl CaptureTaskOutstandingGuard {
    pub(crate) fn new(counter: std::sync::Arc<std::sync::atomic::AtomicUsize>) -> Self {
        counter.fetch_add(1, std::sync::atomic::Ordering::AcqRel);
        Self(counter)
    }
}

#[cfg(test)]
impl Drop for CaptureTaskOutstandingGuard {
    fn drop(&mut self) {
        self.0.fetch_sub(1, std::sync::atomic::Ordering::AcqRel);
    }
}

/// How one checkpoint at a known token boundary is recorded: the decision
/// that asked for it, whether it writes through to the disk tier, when its
/// KV rows are copied, and whether it is the last state of a turn that
/// completed normally, whose resident prefix may then be offered for capture
/// at once.
#[derive(Clone, Copy)]
pub(in crate::frontend) struct ExactStateCheckpoint {
    pub(in crate::frontend) decision_prefix: &'static str,
    pub(in crate::frontend) write_through_l3: bool,
    pub(in crate::frontend) kv_export: ExactStateKvExport,
    pub(in crate::frontend) turn_end: bool,
}

/// Result of trying to record a resident checkpoint for one token boundary.
enum ResidentCheckpointOutcome {
    Recorded(ResidentPrefixRecord),
    Skipped(ResidentRecordSkip),
    Unavailable,
}

impl StageOpenAiBackend {
    /// Record the state a request has reached. `turn_end` is set only by the
    /// caller that reaches this after the turn completed normally: a turn
    /// cut short by its client's cancellation still records its state, but
    /// nothing is captured for it at once, since no next turn of that
    /// conversation is owed.
    pub(super) fn record_post_decode_exact_state(
        &self,
        request: &LocalGeneration<'_>,
        session_id: &str,
        state: &DecodeState,
        turn_end: bool,
    ) -> bool {
        #[cfg(test)]
        {
            super::capture_trace::POST_DECODE_ENTERED
                .fetch_add(1, std::sync::atomic::Ordering::AcqRel);
        }
        let Some(kv) = self.kv.as_ref() else {
            return false;
        };
        if !kv.payload_is_exact_state() && !kv.records_resident_prefixes() {
            return false;
        }
        let Some(checkpoint_tokens) =
            post_decode_checkpoint_tokens(request.prompt_token_ids, &state.generated_token_ids)
        else {
            return false;
        };
        #[cfg(test)]
        {
            super::capture_trace::POST_DECODE_GATES_PASSED
                .fetch_add(1, std::sync::atomic::Ordering::AcqRel);
        }
        let write_through_l3 = kv.full_exact_state_writes_through_l3(checkpoint_tokens.len());
        let scheduled = self.enqueue_exact_state_record_at_tokens(
            session_id,
            request.ids,
            checkpoint_tokens,
            ExactStateCheckpoint {
                decision_prefix: "post_decode_checkpoint",
                write_through_l3,
                kv_export: ExactStateKvExport::Now,
                turn_end,
            },
        );
        #[cfg(test)]
        if !scheduled {
            super::capture_trace::POST_DECODE_SCHEDULER_REJECTED
                .fetch_add(1, std::sync::atomic::Ordering::AcqRel);
        }
        scheduled
    }

    pub(in crate::frontend) fn enqueue_exact_state_record_at_tokens(
        &self,
        session_id: &str,
        ids: &InferenceGenerationIds,
        checkpoint_tokens: Vec<i32>,
        checkpoint: ExactStateCheckpoint,
    ) -> bool {
        let checkpoint_token_count = checkpoint_tokens.len() as u64;
        let record =
            self.exact_state_record_operation(session_id, ids, checkpoint_tokens, checkpoint);
        self.enqueue_exact_state_operation(
            ids,
            checkpoint.decision_prefix,
            checkpoint_token_count,
            move |runtime| record(runtime.runtime_mut()),
        )
    }

    /// The runtime work that records a recurrent state at `checkpoint_tokens`,
    /// for a caller that queues it together with work of its own.
    pub(super) fn exact_state_record_operation(
        &self,
        session_id: &str,
        ids: &InferenceGenerationIds,
        checkpoint_tokens: Vec<i32>,
        checkpoint: ExactStateCheckpoint,
    ) -> impl FnOnce(&mut RuntimeState) + Send + 'static {
        let ExactStateCheckpoint {
            decision_prefix,
            write_through_l3,
            kv_export,
            turn_end,
        } = checkpoint;
        let scheduler_backend = self.clone();
        let scheduler_session_id = session_id.to_string();
        let scheduler_ids = ids.clone();
        // Test-only completion boundary: the guard is constructed BEFORE
        // submission (construction increments the outstanding counter), then
        // moved into the detached task and held for its full execution. Every
        // terminal path — the task running to completion, being skipped, or
        // the accepted operation being dropped unexecuted on scheduler
        // rejection or shutdown — releases the same owned guard exactly once,
        // so no manual error-path accounting exists to get wrong.
        #[cfg(test)]
        let capture_outstanding_guard = self.kv.as_ref().map(|kv| {
            CaptureTaskOutstandingGuard::new(std::sync::Arc::clone(
                &kv.exact_state_captures_outstanding,
            ))
        });
        move |runtime| {
            #[cfg(test)]
            let _capture_outstanding_guard = capture_outstanding_guard;
            #[cfg(test)]
            if decision_prefix == "post_decode_checkpoint" {
                super::capture_trace::POST_DECODE_TASK_EXECUTED
                    .fetch_add(1, std::sync::atomic::Ordering::AcqRel);
            }
            scheduler_backend.record_exact_state_at_tokens(
                runtime,
                &scheduler_session_id,
                &scheduler_ids,
                &checkpoint_tokens,
                ExactStateCheckpoint {
                    decision_prefix,
                    write_through_l3,
                    kv_export,
                    turn_end,
                },
            );
        }
    }

    /// Queue a recording built by [`Self::exact_state_record_operation`]
    /// without waiting for it. Returns false, and reports why, when the
    /// scheduler rejects it.
    pub(super) fn enqueue_exact_state_operation(
        &self,
        ids: &InferenceGenerationIds,
        decision_prefix: &'static str,
        checkpoint_token_count: u64,
        operation: impl FnOnce(&mut crate::frontend::iteration_scheduler::GlobalRuntimeMutation<'_>)
        + Send
        + 'static,
    ) -> bool {
        let enqueue = self
            .iteration_scheduler
            .execute_global_mutation_detached("feature-exact-state-checkpoint", operation);
        if let Err(error) = enqueue {
            #[cfg(test)]
            super::capture_trace::log_capture_decision(
                decision_prefix,
                "scheduler_rejected",
                checkpoint_token_count,
                None,
                None,
            );
            let mut attrs = self.openai_attrs(ids);
            attrs.insert(
                "skippy.kv.decision".to_string(),
                json!(format!("{decision_prefix}_scheduler_error")),
            );
            attrs.insert(
                "skippy.kv.checkpoint_token_count".to_string(),
                json!(checkpoint_token_count),
            );
            attrs.insert("skippy.kv.error".to_string(), json!(error.to_string()));
            self.telemetry
                .emit("stage.openai_kv_record_decision", attrs);
            return false;
        }
        true
    }

    /// Record a recurrent state only when the native session is at the exact
    /// token boundary named by `checkpoint_tokens`.
    ///
    /// The caller must hold the runtime lock. This check is intentionally
    /// canonical-position based: token text or a caller-supplied count cannot
    /// authorize exporting a state at a different native position.
    #[allow(clippy::too_many_arguments)]
    pub(in crate::frontend) fn record_exact_state_at_tokens(
        &self,
        runtime: &mut RuntimeState,
        session_id: &str,
        ids: &InferenceGenerationIds,
        checkpoint_tokens: &[i32],
        checkpoint: ExactStateCheckpoint,
    ) -> bool {
        let ExactStateCheckpoint {
            decision_prefix,
            write_through_l3,
            kv_export,
            ..
        } = checkpoint;
        let Some(kv) = self.kv.as_ref() else {
            return false;
        };
        if !kv.payload_is_exact_state() && !kv.records_resident_prefixes() {
            return false;
        }
        let Ok(checkpoint_token_count) = u64::try_from(checkpoint_tokens.len()) else {
            return false;
        };
        if !self.checkpoint_position_matches(
            runtime,
            session_id,
            ids,
            checkpoint_token_count,
            decision_prefix,
        ) {
            return false;
        }
        let base = self.local_kv_message_base(session_id, ids);
        let identity = kv.prefill_identity(&self.config, &base, 0, checkpoint_tokens);
        if kv.records_resident_prefixes() {
            let outcome = self.record_resident_checkpoint(
                runtime,
                session_id,
                ids,
                &identity,
                checkpoint_tokens,
                decision_prefix,
            );
            let recorded = matches!(outcome, ResidentCheckpointOutcome::Recorded(_));
            #[cfg(test)]
            trace_resident_checkpoint(
                decision_prefix,
                checkpoint_token_count,
                &identity.namespace,
                recorded,
            );
            match outcome {
                ResidentCheckpointOutcome::Recorded(record) => {
                    offer_resident_checkpoint(
                        kv, runtime, session_id, identity, &record, checkpoint,
                    );
                }
                ResidentCheckpointOutcome::Skipped(ResidentRecordSkip::BelowMinTokens {
                    ..
                }) if checkpoint.turn_end => {
                    kv.record_turn_end_below_min_tokens(checkpoint_token_count);
                }
                ResidentCheckpointOutcome::Skipped(_) | ResidentCheckpointOutcome::Unavailable => {}
            }
            return recorded;
        }
        #[cfg(test)]
        let decision_namespace = identity.namespace.clone();
        let admission = if decision_prefix == "post_decode_checkpoint" {
            crate::kv_integration::CaptureAdmission::Continuation
        } else {
            crate::kv_integration::CaptureAdmission::BestEffort
        };
        let cold_prefill_cost = self
            .generation_service_estimator
            .estimated_prefill_ms(checkpoint_tokens.len());
        let l3_cost = kv.l3_benefit_cost(cold_prefill_cost);
        if kv_export == ExactStateKvExport::AtSessionEnd {
            let pending = kv.record_exact_state_at_session_end(
                runtime,
                session_id,
                &identity,
                admission,
                l3_cost,
                write_through_l3,
            );
            let mut attrs = self.openai_attrs(ids);
            let decision = match &pending {
                Ok(SessionEndCapture::Deferred) => "deferred_to_session_end",
                Ok(SessionEndCapture::Recorded(record)) => {
                    attrs.insert(
                        "skippy.exact_cache.recorded_page_id".to_string(),
                        json!(record.page_id),
                    );
                    attrs.insert("skippy.exact_cache.queued".to_string(), json!(true));
                    attrs.insert(
                        "skippy.exact_cache.recorded_tokens".to_string(),
                        json!(record.token_count),
                    );
                    "recorded"
                }
                Ok(SessionEndCapture::Skipped) => "record_none",
                Err(error) => {
                    attrs.insert("skippy.kv.error".to_string(), json!(error.to_string()));
                    "error"
                }
            };
            attrs.insert(
                "skippy.kv.decision".to_string(),
                json!(format!("{decision_prefix}_{decision}")),
            );
            self.telemetry
                .emit("stage.openai_kv_record_decision", attrs);
            return matches!(
                pending,
                Ok(SessionEndCapture::Deferred | SessionEndCapture::Recorded(_))
            );
        }
        match kv.record_exact_state_with_cost_and_durability(
            runtime,
            session_id,
            &identity,
            admission,
            l3_cost,
            write_through_l3,
        ) {
            Ok(Some(record)) => {
                let mut attrs = self.openai_attrs(ids);
                attrs.insert(
                    "skippy.kv.decision".to_string(),
                    json!(format!("{decision_prefix}_recorded")),
                );
                attrs.insert(
                    "skippy.exact_cache.recorded_page_id".to_string(),
                    json!(record.page_id),
                );
                attrs.insert(
                    "skippy.exact_cache.payload_kind".to_string(),
                    json!(record.payload_kind.to_string()),
                );
                attrs.insert(
                    "skippy.exact_cache.recorded_tokens".to_string(),
                    json!(record.token_count),
                );
                attrs.insert("skippy.exact_cache.queued".to_string(), json!(true));
                self.telemetry
                    .emit("stage.openai_kv_record_decision", attrs);
                #[cfg(test)]
                {
                    if decision_prefix == "post_decode_checkpoint" {
                        super::capture_trace::POST_DECODE_RECORDED
                            .fetch_add(1, std::sync::atomic::Ordering::AcqRel);
                    }
                    super::capture_trace::log_capture_decision(
                        decision_prefix,
                        "recorded_enqueued",
                        checkpoint_token_count,
                        Some(checkpoint_token_count),
                        Some(&decision_namespace),
                    );
                }
                true
            }
            Ok(None) => {
                #[cfg(test)]
                {
                    if decision_prefix == "post_decode_checkpoint" {
                        super::capture_trace::POST_DECODE_RECORD_NONE
                            .fetch_add(1, std::sync::atomic::Ordering::AcqRel);
                    }
                    super::capture_trace::log_capture_decision(
                        decision_prefix,
                        "record_none",
                        checkpoint_token_count,
                        Some(checkpoint_token_count),
                        Some(&decision_namespace),
                    );
                }
                false
            }
            Err(error) => {
                #[cfg(test)]
                {
                    if decision_prefix == "post_decode_checkpoint" {
                        super::capture_trace::POST_DECODE_RECORD_ERROR
                            .fetch_add(1, std::sync::atomic::Ordering::AcqRel);
                    }
                    super::capture_trace::log_capture_decision(
                        decision_prefix,
                        "record_error",
                        checkpoint_token_count,
                        Some(checkpoint_token_count),
                        Some(&decision_namespace),
                    );
                }
                let mut attrs = self.openai_attrs(ids);
                attrs.insert(
                    "skippy.kv.decision".to_string(),
                    json!(format!("{decision_prefix}_error")),
                );
                attrs.insert("skippy.kv.error".to_string(), json!(error.to_string()));
                self.telemetry
                    .emit("stage.openai_kv_record_decision", attrs);
                false
            }
        }
    }

    fn checkpoint_position_matches(
        &self,
        runtime: &RuntimeState,
        session_id: &str,
        ids: &InferenceGenerationIds,
        checkpoint_token_count: u64,
        decision_prefix: &str,
    ) -> bool {
        let runtime_token_count = match runtime.canonical_session_position(session_id) {
            Ok(position) => position,
            Err(error) => {
                #[cfg(test)]
                {
                    if decision_prefix == "post_decode_checkpoint" {
                        super::capture_trace::POST_DECODE_SKIPPED_POSITION_ERROR
                            .fetch_add(1, std::sync::atomic::Ordering::AcqRel);
                    }
                    super::capture_trace::log_capture_decision(
                        decision_prefix,
                        "position_error",
                        checkpoint_token_count,
                        None,
                        None,
                    );
                }
                let mut attrs = self.openai_attrs(ids);
                attrs.insert(
                    "skippy.kv.decision".to_string(),
                    json!(format!("{decision_prefix}_skipped")),
                );
                attrs.insert("skippy.kv.error".to_string(), json!(error.to_string()));
                self.telemetry
                    .emit("stage.openai_kv_record_decision", attrs);
                return false;
            }
        };
        if runtime_token_count != checkpoint_token_count {
            #[cfg(test)]
            {
                if decision_prefix == "post_decode_checkpoint" {
                    super::capture_trace::POST_DECODE_SKIPPED_POSITION_MISMATCH
                        .fetch_add(1, std::sync::atomic::Ordering::AcqRel);
                    super::capture_trace::LAST_RUNTIME_POSITION.store(
                        runtime_token_count as i64,
                        std::sync::atomic::Ordering::Release,
                    );
                    super::capture_trace::LAST_CHECKPOINT_COUNT.store(
                        checkpoint_token_count as i64,
                        std::sync::atomic::Ordering::Release,
                    );
                }
                super::capture_trace::log_capture_decision(
                    decision_prefix,
                    "position_mismatch",
                    checkpoint_token_count,
                    Some(runtime_token_count),
                    None,
                );
            }
            let mut attrs = self.openai_attrs(ids);
            attrs.insert(
                "skippy.kv.decision".to_string(),
                json!(format!("{decision_prefix}_skipped")),
            );
            attrs.insert(
                "skippy.kv.checkpoint_token_count".to_string(),
                json!(checkpoint_token_count),
            );
            attrs.insert(
                "skippy.kv.runtime_token_count".to_string(),
                json!(runtime_token_count),
            );
            self.telemetry
                .emit("stage.openai_kv_record_decision", attrs);
            return false;
        }

        true
    }

    /// Keep a resident checkpoint, returning whether it was recorded or skipped.
    fn record_resident_checkpoint(
        &self,
        runtime: &mut RuntimeState,
        session_id: &str,
        ids: &InferenceGenerationIds,
        identity: &PrefillKvIdentity,
        checkpoint_tokens: &[i32],
        decision_prefix: &str,
    ) -> ResidentCheckpointOutcome {
        let Some(kv) = self.kv.as_ref() else {
            return ResidentCheckpointOutcome::Unavailable;
        };
        let outcome =
            kv.record_resident_prefix_outcome(runtime, session_id, identity, checkpoint_tokens);
        let mut attrs = self.openai_attrs(ids);
        attrs.insert(
            "skippy.kv.checkpoint_token_count".to_string(),
            json!(checkpoint_tokens.len()),
        );
        let decision = match &outcome {
            Ok(ResidentRecordOutcome::Recorded(record)) => {
                insert_resident_record_attrs(&mut attrs, record);
                if record.stored {
                    "recorded"
                } else {
                    "already_cached"
                }
            }
            Ok(ResidentRecordOutcome::Skipped(skip)) => {
                insert_resident_skip_attrs(&mut attrs, *skip);
                "skipped"
            }
            Err(error) => {
                attrs.insert(
                    "skippy.kv.error_class".to_string(),
                    json!(crate::kv_integration::telemetry_error_class(error)),
                );
                "error"
            }
        };
        attrs.insert(
            "skippy.kv.decision".to_string(),
            json!(format!("{decision_prefix}_{decision}")),
        );
        self.telemetry
            .emit("stage.openai_kv_record_decision", attrs);
        match outcome {
            Ok(ResidentRecordOutcome::Recorded(record)) => {
                ResidentCheckpointOutcome::Recorded(record)
            }
            Ok(ResidentRecordOutcome::Skipped(skip)) => ResidentCheckpointOutcome::Skipped(skip),
            Err(_) => ResidentCheckpointOutcome::Unavailable,
        }
    }
}

#[cfg(test)]
fn trace_resident_checkpoint(
    decision_prefix: &str,
    checkpoint_token_count: u64,
    namespace: &str,
    recorded: bool,
) {
    if recorded && decision_prefix == "post_decode_checkpoint" {
        super::capture_trace::POST_DECODE_RECORDED
            .fetch_add(1, std::sync::atomic::Ordering::AcqRel);
    }
    super::capture_trace::log_capture_decision(
        decision_prefix,
        if recorded {
            "native_prefix_recorded"
        } else {
            "native_prefix_skipped"
        },
        checkpoint_token_count,
        Some(checkpoint_token_count),
        Some(namespace),
    );
}

fn write_through_l3_offer(
    mut identity: PrefillKvIdentity,
    record: &ResidentPrefixRecord,
    decision_prefix: &str,
    captures_at_turn_end: bool,
) -> (PrefillKvIdentity, CacheCaptureUrgency) {
    identity.token_ids.truncate(record.token_count);
    identity.identity.token_count = record.token_count as u64;
    let urgency = if decision_prefix == "chat_prefix_checkpoint" && captures_at_turn_end {
        CacheCaptureUrgency::TurnEnd
    } else {
        CacheCaptureUrgency::Background
    };
    (identity, urgency)
}

fn offer_resident_checkpoint(
    kv: &std::sync::Arc<crate::kv_integration::KvStageIntegration>,
    runtime: &mut RuntimeState,
    session_id: &str,
    identity: PrefillKvIdentity,
    record: &ResidentPrefixRecord,
    checkpoint: ExactStateCheckpoint,
) {
    if kv.l3.is_none() {
        return;
    }
    // The prefix a finished turn leaves is offered as the step
    // policy's turn-end work. The offer reads nothing from disk:
    // the capture's own ancestor probe finds what the disk tier
    // already holds of it.
    if checkpoint.turn_end && kv.captures_at_turn_end() {
        let _ = kv.offer_turn_end_capture(runtime, session_id, &identity, record);
    } else if checkpoint.write_through_l3 {
        // A shared grid boundary is also a fallback. It can be
        // offered before this request's exact chat prompt arrives.
        let (prefix, urgency) = write_through_l3_offer(
            identity,
            record,
            checkpoint.decision_prefix,
            kv.captures_at_turn_end(),
        );
        kv.offer_prefix_capture(runtime, session_id, prefix, urgency);
    }
}

fn insert_resident_record_attrs(
    attrs: &mut BTreeMap<String, serde_json::Value>,
    record: &ResidentPrefixRecord,
) {
    attrs.insert(
        "skippy.kv.resident_entries".to_string(),
        json!(record.entries),
    );
    attrs.insert(
        "skippy.kv.resident_tokens".to_string(),
        json!(record.resident_tokens),
    );
    attrs.insert(
        "skippy.kv.evicted_entries".to_string(),
        json!(record.evicted_entries),
    );
    attrs.insert(
        "skippy.kv.evicted_tokens".to_string(),
        json!(record.evicted_tokens),
    );
}

fn insert_resident_skip_attrs(
    attrs: &mut BTreeMap<String, serde_json::Value>,
    skip: ResidentRecordSkip,
) {
    attrs.insert("skippy.kv.skip_reason".to_string(), json!(skip.reason()));
    match skip {
        ResidentRecordSkip::RecordingOff => {}
        ResidentRecordSkip::PositionMismatch { session_tokens } => {
            attrs.insert(
                "skippy.kv.runtime_token_count".to_string(),
                json!(session_tokens),
            );
        }
        ResidentRecordSkip::BelowMinTokens { min_tokens } => {
            attrs.insert("skippy.kv.min_tokens".to_string(), json!(min_tokens));
        }
        ResidentRecordSkip::OverCheckpointBudget {
            bytes,
            budget_bytes,
        } => {
            attrs.insert("skippy.kv.checkpoint_bytes".to_string(), json!(bytes));
            attrs.insert(
                "skippy.kv.checkpoint_budget_bytes".to_string(),
                json!(budget_bytes),
            );
        }
        ResidentRecordSkip::NoRoom { bytes } => {
            attrs.insert("skippy.kv.checkpoint_bytes".to_string(), json!(bytes));
        }
    }
}

#[cfg(test)]
mod capture_guard_tests {
    use super::CaptureTaskOutstandingGuard;
    use std::sync::{
        Arc,
        atomic::{AtomicUsize, Ordering},
    };

    #[test]
    fn capture_guard_counts_construction_and_drop() {
        let counter = Arc::new(AtomicUsize::new(0));
        {
            let _guard = CaptureTaskOutstandingGuard::new(Arc::clone(&counter));
            assert_eq!(
                counter.load(Ordering::Acquire),
                1,
                "construction increments"
            );
        }
        assert_eq!(counter.load(Ordering::Acquire), 0, "drop releases");
    }

    #[test]
    fn capture_guard_releases_on_panic() {
        let counter = Arc::new(AtomicUsize::new(0));
        let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let _guard = CaptureTaskOutstandingGuard::new(Arc::clone(&counter));
            assert_eq!(counter.load(Ordering::Acquire), 1);
            panic!("capture task panicked");
        }));
        assert!(result.is_err(), "panic should propagate past the guard");
        assert_eq!(
            counter.load(Ordering::Acquire),
            0,
            "guard releases during unwind"
        );
    }

    #[test]
    fn write_through_l3_offer_truncates_to_record_boundary_and_gates_urgency() {
        use super::write_through_l3_offer;
        use crate::kv_integration::{PrefillKvIdentity, ResidentPrefixRecord};
        use crate::kv_proto::PageIdentity;
        use skippy_scheduler::step_plan::CacheCaptureUrgency;

        let make_identity = || PrefillKvIdentity {
            namespace: "ns".to_owned(),
            page_id: "page-5".to_owned(),
            token_ids: vec![10, 20, 30, 40, 50],
            identity: PageIdentity {
                token_count: 5,
                ..PageIdentity::default()
            },
        };
        let record = ResidentPrefixRecord {
            page_id: "p".to_owned(),
            token_count: 3,
            seq_id: 1,
            stored: true,
            evicted_entries: 0,
            evicted_tokens: 0,
            entries: 1,
            resident_tokens: 3,
        };

        let (prefix, idle_urgency) =
            write_through_l3_offer(make_identity(), &record, "chat_prefix_checkpoint", false);
        assert_eq!(prefix.token_ids, [10, 20, 30]);
        assert_eq!(prefix.identity.token_count, 3);
        assert_eq!(idle_urgency, CacheCaptureUrgency::Background);

        let (prefix, turn_end_urgency) =
            write_through_l3_offer(make_identity(), &record, "chat_prefix_checkpoint", true);
        assert_eq!(prefix.token_ids, [10, 20, 30]);
        assert_eq!(prefix.identity.token_count, 3);
        assert_eq!(turn_end_urgency, CacheCaptureUrgency::TurnEnd);

        let (_, grid_urgency) =
            write_through_l3_offer(make_identity(), &record, "post_decode_checkpoint", true);
        assert_eq!(grid_urgency, CacheCaptureUrgency::Background);
    }
}
