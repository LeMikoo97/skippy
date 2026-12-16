//! Turn-end persistence decisions and events, without a model runtime: the
//! stage's `off` gate on every capture offer, and the lifecycle events each
//! decision of a finished turn reports.
use super::*;
use crate::kv_integration::{PrefillKvIdentity, TurnPersistSkipReason};
use crate::runtime_state::RuntimeState;
use skippy_protocol::{MessageBase, StageKvTurnPersistence};
use std::sync::Mutex as StdMutex;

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
    /// The events the stage reports once it is built: its own startup
    /// events are not part of any decision under test.
    fn events(&self) -> Vec<KvLifecycleEvent> {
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
    persistence: StageKvTurnPersistence,
    min_tokens: Option<u64>,
    budget_bytes: Option<u64>,
) -> StageConfig {
    let mut config = enabled_auto_config(model_id);
    let cache = config.kv_cache.as_mut().expect("prefix cache configured");
    cache.turn_persistence = persistence;
    cache.turn_persist_min_tokens = min_tokens.and_then(NonZeroU64::new);
    cache.turn_persist_budget_bytes = budget_bytes.and_then(NonZeroU64::new);
    config
}

/// A stage with a disk tier under `root`, the given turn persistence, and
/// `observer` attached.
fn stage_with_disk(
    root: &std::path::Path,
    config: &StageConfig,
    observer: Arc<dyn KvLifecycleObserver>,
) -> Arc<KvStageIntegration> {
    let disk = root.join("cache");
    let manager = L3CacheManager::acquire(&disk, StoreLimits::new(64 * 1024 * 1024, 0)).unwrap();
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
            Some(manager),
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

fn skipped(events: &[KvLifecycleEvent]) -> Vec<TurnPersistSkipReason> {
    events
        .iter()
        .filter_map(|event| match event {
            KvLifecycleEvent::TurnPersistSkipped { reason } => Some(*reason),
            _ => None,
        })
        .collect()
}

#[test]
fn off_refuses_every_capture_offer_while_idle_keeps_them() {
    let root = tempfile::tempdir().unwrap();
    for persistence in [
        StageKvTurnPersistence::Idle,
        StageKvTurnPersistence::Off,
        StageKvTurnPersistence::TurnEnd,
    ] {
        let observer = Arc::new(RecordingKvObserver::default());
        let config = turn_persistence_config("idle-off-gate", persistence, None, None);
        let kv = stage_with_disk(root.path(), &config, observer.clone());
        let identity = prefix(&kv, &config, &[1, 2, 3]);
        let enabled = persistence != StageKvTurnPersistence::Off;
        for preferred in [true, false] {
            let mut runtime = RuntimeState::new_modelless_for_test(1);
            kv.offer_prefix_capture(&mut runtime, SESSION, identity.clone(), preferred);
            assert_eq!(
                runtime.has_prefix_capture_work(),
                enabled,
                "preferred = {preferred} under {persistence:?}"
            );
        }
        assert!(
            observer.events().is_empty(),
            "an idle or refused offer reports no turn-end event"
        );
    }
}

#[test]
fn turn_end_limits_come_from_the_stage_config() {
    let root = tempfile::tempdir().unwrap();
    let config = turn_persistence_config(
        "turn-end-limits",
        StageKvTurnPersistence::TurnEnd,
        None,
        None,
    );
    let kv = stage_with_disk(
        root.path(),
        &config,
        Arc::new(RecordingKvObserver::default()),
    );
    assert_eq!(config.kv_cache.as_ref().unwrap().min_tokens, 1);
    assert_eq!(
        kv.turn_persist_limits,
        TurnPersistLimits {
            min_tokens: 1,
            budget_bytes: TurnPersistLimits::DEFAULT_BUDGET_BYTES,
        }
    );
    let config = turn_persistence_config(
        "turn-end-limits-explicit",
        StageKvTurnPersistence::TurnEnd,
        Some(16),
        Some(4096),
    );
    let kv = stage_with_disk(
        root.path(),
        &config,
        Arc::new(RecordingKvObserver::default()),
    );
    assert_eq!(
        kv.turn_persist_limits,
        TurnPersistLimits {
            min_tokens: 16,
            budget_bytes: 4096,
        }
    );
}

#[test]
fn an_offered_turn_queues_a_preferred_capture_and_reports_it() {
    let root = tempfile::tempdir().unwrap();
    let observer = Arc::new(RecordingKvObserver::default());
    let config = turn_persistence_config(
        "turn-end-offer",
        StageKvTurnPersistence::TurnEnd,
        None,
        None,
    );
    let kv = stage_with_disk(root.path(), &config, observer.clone());
    let prefix = prefix(&kv, &config, &[1, 2, 3]);
    let mut runtime = RuntimeState::new_modelless_for_test(1);
    assert!(!runtime.has_prefix_capture_work());
    assert!(kv.offer_turn_end_capture_decided(&mut runtime, SESSION, &prefix, 3, 700, None));
    assert_eq!(
        observer.events(),
        [KvLifecycleEvent::TurnPersistOffered {
            token_count: 3,
            bytes: 700,
        }]
    );
    // Preferred: it runs even while other requests hold the runtime.
    assert!(runtime.has_prefix_capture_work());
    // A shorter durable ancestor still leaves the new tokens to capture.
    assert!(kv.offer_turn_end_capture_decided(&mut runtime, SESSION, &prefix, 3, 700, Some(2)));
    assert_eq!(observer.events().len(), 2);
}

#[test]
fn a_skipped_turn_reports_why_and_queues_nothing() {
    let root = tempfile::tempdir().unwrap();
    let observer = Arc::new(RecordingKvObserver::default());
    let config = turn_persistence_config(
        "turn-end-skip",
        StageKvTurnPersistence::TurnEnd,
        Some(4),
        Some(1_000),
    );
    let kv = stage_with_disk(root.path(), &config, observer.clone());
    let prefix = prefix(&kv, &config, &[1, 2, 3]);
    let mut runtime = RuntimeState::new_modelless_for_test(1);
    assert!(!kv.offer_turn_end_capture_decided(&mut runtime, SESSION, &prefix, 3, 100, None));
    assert!(!kv.offer_turn_end_capture_decided(&mut runtime, SESSION, &prefix, 8, 1_001, None));
    assert!(!kv.offer_turn_end_capture_decided(&mut runtime, SESSION, &prefix, 8, 100, Some(8)));
    assert!(!runtime.has_prefix_capture_work());
    assert_eq!(
        skipped(&observer.events()),
        [
            TurnPersistSkipReason::BelowMinTokens,
            TurnPersistSkipReason::OverBudget,
            TurnPersistSkipReason::AlreadyDurable,
        ]
    );
}

#[test]
fn a_turn_is_not_captured_at_once_unless_turn_end_is_enabled() {
    let root = tempfile::tempdir().unwrap();
    for persistence in [StageKvTurnPersistence::Idle, StageKvTurnPersistence::Off] {
        let observer = Arc::new(RecordingKvObserver::default());
        let config = turn_persistence_config("turn-end-disabled", persistence, None, None);
        let kv = stage_with_disk(root.path(), &config, observer.clone());
        let prefix = prefix(&kv, &config, &[1, 2, 3]);
        let mut runtime = RuntimeState::new_modelless_for_test(1);
        assert!(!kv.offer_turn_end_capture_decided(&mut runtime, SESSION, &prefix, 3, 100, None));
        assert!(!runtime.has_prefix_capture_work());
        assert_eq!(
            skipped(&observer.events()),
            [TurnPersistSkipReason::Disabled]
        );
    }
}

#[test]
fn a_turn_without_a_resident_size_is_left_to_idle_capture_silently() {
    let root = tempfile::tempdir().unwrap();
    let observer = Arc::new(RecordingKvObserver::default());
    let config = turn_persistence_config(
        "turn-end-unsized",
        StageKvTurnPersistence::TurnEnd,
        None,
        None,
    );
    let kv = stage_with_disk(root.path(), &config, observer.clone());
    let identity = prefix(&kv, &config, &[1, 2, 3]);
    let record = crate::kv_integration::ResidentPrefixRecord {
        page_id: identity.page_id.clone(),
        token_count: 3,
        seq_id: 0,
        stored: true,
        evicted_entries: 0,
        evicted_tokens: 0,
        entries: 1,
        resident_tokens: 3,
    };
    // A model-less runtime has no session to size, so the offer ends before
    // any decision is made or reported.
    let mut runtime = RuntimeState::new_modelless_for_test(1);
    assert!(!kv.offer_turn_end_capture(&mut runtime, SESSION, &identity, &record));
    assert!(!runtime.has_prefix_capture_work());
    assert!(observer.events().is_empty());
}
