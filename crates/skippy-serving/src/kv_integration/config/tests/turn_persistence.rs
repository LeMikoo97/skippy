//! Turn-end persistence without a model runtime: the `off` trigger on every
//! capture offer and on the shutdown flush, and what the end of a finished
//! turn reports under each trigger.
use super::*;
use crate::kv_integration::{
    PrefillKvIdentity, ResidentPrefixRecord, ShutdownFlush, TurnPersistSkipReason,
};
use crate::runtime_state::RuntimeState;
use skippy_protocol::{CachePersistencePolicy, MessageBase, TurnPersistenceTrigger};
use skippy_scheduler::step_plan::CacheCaptureUrgency;
use std::sync::Mutex as StdMutex;
use std::time::{Duration, Instant};

const SESSION: &str = "turn-end-session";

#[derive(Default)]
struct RecordingKvObserver {
    events: StdMutex<Vec<KvLifecycleEvent>>,
}

impl KvLifecycleObserver for RecordingKvObserver {
    fn observe(&self, event: KvLifecycleEvent) {
        self.events.lock().unwrap().push(event);
    }
}

impl RecordingKvObserver {
    /// The turn-end events the stage reports: its own startup events are
    /// not part of any decision under test.
    fn turn_events(&self) -> Vec<KvLifecycleEvent> {
        self.events
            .lock()
            .unwrap()
            .iter()
            .filter(|event| {
                matches!(
                    event,
                    KvLifecycleEvent::TurnPersistOffered { .. }
                        | KvLifecycleEvent::TurnPersistSkipped { .. }
                )
            })
            .copied()
            .collect()
    }
}

fn turn_persistence_config(
    model_id: &str,
    trigger: TurnPersistenceTrigger,
    min_tokens: u64,
) -> StageConfig {
    let mut config = enabled_auto_config(model_id);
    let cache = config.kv_cache.as_mut().expect("prefix cache configured");
    cache.min_tokens = min_tokens;
    cache.persistence = Some(CachePersistencePolicy {
        turn_persistence: trigger,
        ..Default::default()
    });
    config
}

/// A stage with a disk tier under `root`, built from `config`, with
/// `observer` attached.
fn stage_with_disk(
    root: &std::path::Path,
    config: &StageConfig,
    observer: Arc<dyn KvLifecycleObserver>,
) -> Arc<KvStageIntegration> {
    let manager =
        L3CacheManager::acquire(root.join("cache"), StoreLimits::new(64 << 20, 0)).unwrap();
    stage(config, Some(manager), observer)
}

/// A stage under `config` with `observer` attached, and the disk tier
/// `manager` when there is one.
fn stage(
    config: &StageConfig,
    manager: Option<L3CacheManager>,
    observer: Arc<dyn KvLifecycleObserver>,
) -> Arc<KvStageIntegration> {
    Arc::new(
        KvStageIntegration::from_loaded_model_with_l3_manager(
            config,
            Some(ModelStateKind::Dense),
            Some(skippy_runtime::MemoryCacheCapabilities {
                resident: true,
                resident_attention: true,
                resident_checkpoint: false,
                kv_recurrent: true,
                full_state: true,
            }),
            manager,
            Some(observer),
        )
        .unwrap()
        .expect("an admitted model identity enables the cache"),
    )
}

fn message_base(model_id: &str) -> MessageBase {
    MessageBase {
        schema_version: skippy_protocol::SCHEMA_VERSION,
        run_id: model_id.to_string(),
        request_id: "turn-end-request".to_string(),
        session_id: SESSION.to_string(),
        stage_id: "stage-0".to_string(),
        stage_index: 0,
        topology_id: model_id.to_string(),
        model_id: Some(model_id.to_string()),
        tokenizer_id: None,
        chat_template_id: None,
        seq: None,
    }
}

fn prefix(kv: &KvStageIntegration, config: &StageConfig, token_ids: &[i32]) -> PrefillKvIdentity {
    let mut prefix = kv.prefill_identity(config, &message_base(&config.model_id), 0, token_ids);
    prefix.identity.token_count = token_ids.len() as u64;
    prefix
}

/// The record the resident cache kept of `prefix`, ending at `token_count`
/// tokens.
fn resident_record(prefix: &PrefillKvIdentity, token_count: usize) -> ResidentPrefixRecord {
    ResidentPrefixRecord {
        page_id: prefix.page_id.clone(),
        token_count,
        seq_id: 0,
        stored: true,
        evicted_entries: 0,
        evicted_tokens: 0,
        entries: 1,
        resident_tokens: token_count as u64,
    }
}

/// A runtime whose lane a session still holds, as while a conversation is
/// open between two turns.
fn active_runtime() -> RuntimeState {
    let mut runtime = RuntimeState::new_modelless_for_test(1);
    runtime.insert_detached_lane_for_test(SESSION);
    runtime
}

#[test]
fn off_refuses_every_capture_offer_while_idle_only_keeps_them() {
    let root = tempfile::tempdir().unwrap();
    for trigger in [
        TurnPersistenceTrigger::IdleOnly,
        TurnPersistenceTrigger::Off,
        TurnPersistenceTrigger::TurnEnd,
    ] {
        let observer = Arc::new(RecordingKvObserver::default());
        let config = turn_persistence_config("off-gate", trigger, 1);
        let kv = stage_with_disk(
            &root.path().join(format!("{trigger:?}")),
            &config,
            observer.clone(),
        );
        assert_eq!(kv.turn_persistence, trigger);
        let identity = prefix(&kv, &config, &[1, 2, 3]);
        let enabled = trigger != TurnPersistenceTrigger::Off;
        for urgency in [
            CacheCaptureUrgency::Background,
            CacheCaptureUrgency::TurnEnd,
        ] {
            let mut runtime = active_runtime();
            kv.offer_prefix_capture(&mut runtime, SESSION, identity.clone(), urgency);
            assert_eq!(
                runtime.has_prefix_capture(),
                enabled,
                "{urgency:?} capture under {trigger:?}"
            );
        }
        assert!(
            observer.turn_events().is_empty(),
            "an idle or refused offer reports no turn-end event"
        );
    }
}

#[test]
fn a_finished_turn_is_offered_as_turn_end_work_and_reported() {
    let root = tempfile::tempdir().unwrap();
    let observer = Arc::new(RecordingKvObserver::default());
    let config = turn_persistence_config("turn-end-offer", TurnPersistenceTrigger::TurnEnd, 1);
    let kv = stage_with_disk(root.path(), &config, observer.clone());
    let prefix = prefix(&kv, &config, &[1, 2, 3, 4, 5]);
    let record = resident_record(&prefix, 3);
    let mut runtime = active_runtime();
    assert!(!runtime.has_prefix_capture_work());

    assert!(kv.offer_turn_end_capture(&mut runtime, SESSION, &prefix, &record));
    // Turn-end work runs while a session still holds the lane: the next
    // turn of this conversation may arrive before the runtime goes idle.
    assert!(runtime.has_prefix_capture_work());
    // The offer covers what the resident entry holds, which can end before
    // the tokens the checkpoint was recorded from.
    assert_eq!(
        observer.turn_events(),
        [KvLifecycleEvent::TurnPersistOffered { token_count: 3 }]
    );
}

#[test]
fn a_turn_below_the_record_minimum_is_skipped_and_reported() {
    let root = tempfile::tempdir().unwrap();
    let observer = Arc::new(RecordingKvObserver::default());
    let config = turn_persistence_config("turn-end-skip", TurnPersistenceTrigger::TurnEnd, 4);
    let kv = stage_with_disk(root.path(), &config, observer.clone());
    let prefix = prefix(&kv, &config, &[1, 2, 3]);
    let record = resident_record(&prefix, 3);
    let mut runtime = active_runtime();

    assert!(!kv.offer_turn_end_capture(&mut runtime, SESSION, &prefix, &record));
    assert!(!runtime.has_prefix_capture());
    assert_eq!(
        observer.turn_events(),
        [KvLifecycleEvent::TurnPersistSkipped {
            reason: TurnPersistSkipReason::BelowMinTokens,
        }]
    );
}

#[test]
fn a_finished_turn_is_offered_only_under_the_turn_end_trigger() {
    let root = tempfile::tempdir().unwrap();
    for trigger in [
        TurnPersistenceTrigger::IdleOnly,
        TurnPersistenceTrigger::Off,
    ] {
        let observer = Arc::new(RecordingKvObserver::default());
        let config = turn_persistence_config("turn-end-disabled", trigger, 1);
        let kv = stage_with_disk(
            &root.path().join(format!("{trigger:?}")),
            &config,
            observer.clone(),
        );
        let prefix = prefix(&kv, &config, &[1, 2, 3]);
        let record = resident_record(&prefix, 3);
        let mut runtime = active_runtime();

        assert!(!kv.offer_turn_end_capture(&mut runtime, SESSION, &prefix, &record));
        assert!(!runtime.has_prefix_capture());
        assert!(
            observer.turn_events().is_empty(),
            "a trigger that never captures at turn end reports nothing per turn"
        );
    }
}

#[test]
fn a_finished_turn_is_not_offered_without_a_disk_tier() {
    let observer = Arc::new(RecordingKvObserver::default());
    let config = turn_persistence_config("turn-end-no-disk", TurnPersistenceTrigger::TurnEnd, 1);
    let kv = stage(&config, None, observer.clone());
    assert!(kv.l3.is_none());
    let prefix = prefix(&kv, &config, &[1, 2, 3]);
    let record = resident_record(&prefix, 3);
    let mut runtime = active_runtime();

    assert!(!kv.offer_turn_end_capture(&mut runtime, SESSION, &prefix, &record));
    assert!(!runtime.has_prefix_capture());
    assert!(observer.turn_events().is_empty());
}

#[test]
fn the_trigger_is_the_persistence_policy_or_its_default() {
    let root = tempfile::tempdir().unwrap();
    let observer = Arc::new(RecordingKvObserver::default());
    let config = turn_persistence_config("turn-end-policy", TurnPersistenceTrigger::TurnEnd, 1);
    let kv = stage_with_disk(root.path(), &config, observer.clone());
    assert_eq!(kv.turn_persistence, TurnPersistenceTrigger::TurnEnd);
    assert!(kv.captures_at_turn_end());

    // A stage without a persistence policy keeps the trigger's default.
    let config = enabled_auto_config("turn-end-default");
    let kv = stage_with_disk(root.path(), &config, observer);
    assert_eq!(kv.turn_persistence, TurnPersistenceTrigger::IdleOnly);
    assert!(!kv.captures_at_turn_end());
}

#[test]
fn off_also_leaves_the_shutdown_flush_unplanned() {
    let root = tempfile::tempdir().unwrap();
    for trigger in [
        TurnPersistenceTrigger::IdleOnly,
        TurnPersistenceTrigger::TurnEnd,
        TurnPersistenceTrigger::Off,
    ] {
        let config = turn_persistence_config("off-flush", trigger, 1);
        let kv = stage_with_disk(
            &root.path().join(format!("{trigger:?}")),
            &config,
            Arc::new(RecordingKvObserver::default()),
        );
        let mut runtime = active_runtime();
        let started = Instant::now();
        let flush = ShutdownFlush::plan(
            kv.clone(),
            &mut runtime,
            started,
            started + Duration::from_secs(1),
        );
        assert_eq!(
            flush.is_disabled(),
            trigger == TurnPersistenceTrigger::Off,
            "shutdown flush under {trigger:?}"
        );
    }
}
