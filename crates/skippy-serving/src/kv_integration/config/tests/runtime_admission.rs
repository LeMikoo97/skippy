//! Loaded memory, cache policy, and durable-tier admission remain independent.
use super::*;
use skippy_protocol::StageDevice;

#[test]
fn absent_weight_identity_disables_disk_without_disabling_native_cache() {
    let root = tempfile::tempdir().unwrap();
    let manager = L3CacheManager::acquire(root.path(), StoreLimits::new(1_000_000, 0)).unwrap();
    let mut config = enabled_auto_config("mutable-model-id");
    config.source_model_sha256 = None;
    config.manifest_sha256 = None;
    config.package_ref = Some("mutable/package".into());
    let kv = KvStageIntegration::from_loaded_model_with_l3_manager(
        &config,
        Some(ModelStateKind::Dense),
        Some(skippy_runtime::MemoryCacheCapabilities {
            resident: true,
            resident_attention: true,
            resident_checkpoint: false,
            kv_recurrent: true,
            full_state: true,
        }),
        Some(manager),
        None,
    )
    .unwrap()
    .unwrap();
    assert_eq!(kv.payload, StagePrefixCachePayload::ResidentKv);
    assert!(kv.l3.is_none());
    assert!(kv.l2.is_none());
    assert!(kv.durable_payload.is_none());
}

#[test]
fn l3_admission_takes_the_record_format_from_the_persistence_policy() {
    let root = tempfile::tempdir().unwrap();
    let manager = L3CacheManager::acquire(root.path(), StoreLimits::new(1_000_000, 0)).unwrap();
    let mut config = enabled_auto_config("persistence-policy");
    let admit = |config: &StageConfig| {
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
            Some(manager.clone()),
            None,
        )
    };
    let stage = admit(&config).unwrap().unwrap();
    assert!(stage.l3.is_some());
    assert_eq!(
        stage.record_format,
        skippy_protocol::L3RecordFormat::default(),
        "a stage without a policy writes the default record format"
    );

    config.kv_cache.as_mut().unwrap().persistence = Some(skippy_protocol::CachePersistencePolicy {
        record_format: skippy_protocol::L3RecordFormat::FullSnapshot,
        ..Default::default()
    });
    let stage = admit(&config)
        .expect("L3 admission refused an enforced persistence policy")
        .expect("L3 admission disabled the disk tier under an enforced policy");
    assert_eq!(
        stage.record_format,
        skippy_protocol::L3RecordFormat::FullSnapshot,
        "the stage writes the format the policy names"
    );

    let budget = skippy_protocol::ModelDiskBudget {
        budget_bytes: std::num::NonZeroU64::new(4_096).unwrap(),
        low_water: skippy_protocol::LowWaterPercent::DEFAULT,
    };
    config.kv_cache.as_mut().unwrap().persistence = Some(skippy_protocol::CachePersistencePolicy {
        model_disk_budget: Some(budget),
        ..Default::default()
    });
    let stage = admit(&config)
        .expect("L3 admission refused a policy with a per-model disk budget")
        .expect("L3 admission disabled the disk tier under a per-model disk budget");
    assert!(stage.l3.is_some());
    assert_eq!(
        manager.model_limits(&numerical_model_identity_for_stage(&config)),
        Some(skippy_cache::ModelLimits::from(budget)),
        "stage admission must register persistence.model_disk_budget on the L3 manager"
    );
}

#[test]
fn persistence_model_disk_budget_applies_on_injected_and_dir_l3_managers() {
    let memory = skippy_runtime::MemoryCacheCapabilities {
        resident: true,
        resident_attention: true,
        resident_checkpoint: false,
        kv_recurrent: true,
        full_state: true,
    };
    let budget = skippy_protocol::ModelDiskBudget {
        budget_bytes: std::num::NonZeroU64::new(8_192).unwrap(),
        low_water: skippy_protocol::LowWaterPercent::new(60).unwrap(),
    };
    let expected = skippy_cache::ModelLimits {
        budget_bytes: Some(budget.budget_bytes),
        low_water_percent: std::num::NonZeroU8::new(60),
    };

    let mut config = enabled_auto_config("model-budget-injected");
    config.kv_cache.as_mut().unwrap().persistence = Some(skippy_protocol::CachePersistencePolicy {
        model_disk_budget: Some(budget),
        ..Default::default()
    });
    let model_identity = numerical_model_identity_for_stage(&config);

    let root = tempfile::tempdir().unwrap();
    let manager = L3CacheManager::acquire(root.path(), StoreLimits::new(1_000_000, 0)).unwrap();
    let stage = KvStageIntegration::from_loaded_model_with_l3_manager(
        &config,
        Some(ModelStateKind::Dense),
        Some(memory),
        Some(manager.clone()),
        None,
    )
    .unwrap()
    .unwrap();
    assert!(stage.l3.is_some());
    assert_eq!(manager.model_limits(&model_identity), Some(expected));

    // A stage without model_disk_budget must not clear limits already registered on the manager.
    let mut unbudgeted = config.clone();
    unbudgeted.kv_cache.as_mut().unwrap().persistence = None;
    let stage_without_budget = KvStageIntegration::from_loaded_model_with_l3_manager(
        &unbudgeted,
        Some(ModelStateKind::Dense),
        Some(memory),
        Some(manager.clone()),
        None,
    )
    .unwrap()
    .unwrap();
    assert!(stage_without_budget.l3.is_some());
    assert_eq!(manager.model_limits(&model_identity), Some(expected));

    // The SKIPPY_L3_DIR acquisition path applies persistence.model_disk_budget identically.
    let env_root = tempfile::tempdir().unwrap();
    let env_root_str = env_root.path().display().to_string();
    let env_stage = KvStageIntegration::from_loaded_model_with_l3(
        &config,
        Some(ModelStateKind::Dense),
        Some(memory),
        || l3_manager_for_dir(&config, &env_root_str, Some(1_000_000)),
        None,
    )
    .unwrap()
    .unwrap();
    let tier = env_stage
        .l3
        .as_ref()
        .expect("SKIPPY_L3_DIR path enables L3");
    assert_eq!(tier.store().model_limits(&model_identity), Some(expected));
}

#[test]
fn admitted_model_identity_enables_disk_without_reopening_model_files() {
    let root = tempfile::tempdir().unwrap();
    let manager = L3CacheManager::acquire(root.path(), StoreLimits::new(1_000_000, 0)).unwrap();
    let mut config = enabled_auto_config("admitted-model");
    config.source_model_sha256 = Some("ab".repeat(32));
    config.manifest_sha256 = Some("cd".repeat(32));
    config.model_path = Some(root.path().join("unavailable.gguf").display().to_string());
    let kv = KvStageIntegration::from_loaded_model_with_l3_manager(
        &config,
        Some(ModelStateKind::Dense),
        Some(skippy_runtime::MemoryCacheCapabilities {
            resident: true,
            resident_attention: true,
            resident_checkpoint: false,
            kv_recurrent: true,
            full_state: true,
        }),
        Some(manager),
        None,
    )
    .unwrap()
    .unwrap();
    assert!(kv.records_resident_prefixes());
    let tier = kv.l3.as_ref().expect("admitted model identity enables L3");
    assert_eq!(
        tier.model_identity(),
        numerical_model_identity_for_stage(&config)
    );
    assert_eq!(
        tier.state_identity(),
        exact_state_identity_for_stage(&config, "kv-recurrent")
    );
    assert_eq!(
        kv.durable_payload,
        Some(StagePrefixCachePayload::KvRecurrent)
    );
}

#[test]
fn admitted_weight_identity_separates_disk_and_prefix_keys() {
    let root = tempfile::tempdir().unwrap();
    let disk = root.path().join("cache");
    let manager = L3CacheManager::acquire(&disk, StoreLimits::new(1_000_000, 0)).unwrap();
    let mut config = enabled_auto_config("same-model-name");
    config.source_model_sha256 = Some("ab".repeat(32));
    config.manifest_sha256 = Some("cd".repeat(32));
    let create = |config: &StageConfig| {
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
            Some(manager.clone()),
            None,
        )
        .unwrap()
        .unwrap()
    };
    let first = create(&config);
    let same = create(&config);
    assert_eq!(
        first.l3.as_ref().unwrap().state_identity(),
        same.l3.as_ref().unwrap().state_identity()
    );
    let changed_config = StageConfig {
        source_model_sha256: Some("ef".repeat(32)),
        ..config.clone()
    };
    let changed = create(&changed_config);
    let first_l3 = first.l3.as_ref().unwrap();
    let changed_l3 = changed.l3.as_ref().unwrap();
    assert_ne!(
        first_l3.model_identity(),
        changed_l3.model_identity(),
        "different admitted weights have different model identities"
    );
    assert_ne!(first_l3.state_identity(), changed_l3.state_identity());
    let base = skippy_protocol::MessageBase {
        schema_version: skippy_protocol::SCHEMA_VERSION,
        run_id: "run".into(),
        request_id: "request".into(),
        session_id: "session".into(),
        stage_id: "stage-0".into(),
        stage_index: 0,
        topology_id: "topology".into(),
        model_id: Some(config.model_id.clone()),
        tokenizer_id: None,
        chat_template_id: None,
        seq: None,
    };
    let old_prefix = first.prefill_identity(&config, &base, 0, &[1, 2, 3]);
    let changed_prefix = changed.prefill_identity(&changed_config, &base, 0, &[1, 2, 3]);
    assert_ne!(old_prefix.namespace, changed_prefix.namespace);
    assert_ne!(old_prefix.page_id, changed_prefix.page_id);
    assert_ne!(
        old_prefix.identity.prefix_hash,
        changed_prefix.identity.prefix_hash
    );
}

#[test]
fn either_cache_kill_switch_disables_the_cache() {
    assert!(!cache_disabled_by_env(None, None));
    assert!(!cache_disabled_by_env(Some("on"), None));
    assert!(cache_disabled_by_env(Some("off"), None));
    assert!(cache_disabled_by_env(None, Some("off")));
    assert!(cache_disabled_by_env(Some("on"), Some("off")));
    assert!(cache_disabled_by_env(Some("off"), Some("on")));
}

#[test]
fn injected_manager_is_shared_across_placement_equivalent_stages() {
    let root = std::env::temp_dir()
        .join("skippy-server-l3-manager-tests")
        .join(format!("shared-stages-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&root);
    let manager = L3CacheManager::acquire(&root, StoreLimits::new(1_000_000, 0)).unwrap();
    let first = enabled_auto_config("future/model");
    let second = StageConfig {
        stage_id: "replica-stage".to_string(),
        stage_index: 7,
        topology_id: "other-topology".to_string(),
        run_id: "other-run".to_string(),
        ..first.clone()
    };

    let first = KvStageIntegration::from_loaded_model_with_l3_manager(
        &first,
        Some(ModelStateKind::Dense),
        Some(skippy_runtime::MemoryCacheCapabilities {
            resident_attention: false,
            resident_checkpoint: false,
            resident: false,
            kv_recurrent: true,
            full_state: true,
        }),
        Some(manager.clone()),
        None,
    )
    .unwrap()
    .unwrap();
    let second = KvStageIntegration::from_loaded_model_with_l3_manager(
        &second,
        Some(ModelStateKind::Dense),
        Some(skippy_runtime::MemoryCacheCapabilities {
            resident_attention: false,
            resident_checkpoint: false,
            resident: false,
            kv_recurrent: true,
            full_state: true,
        }),
        Some(manager),
        None,
    )
    .unwrap()
    .unwrap();
    let first_l3 = first.l3.as_ref().unwrap();
    let second_l3 = second.l3.as_ref().unwrap();

    assert!(first_l3.manager().shares_root_with(second_l3.manager()));
    assert_eq!(first_l3.state_identity(), second_l3.state_identity());
    assert_eq!(first_l3.model_identity(), second_l3.model_identity());
    assert!(Arc::ptr_eq(&first.inflight_fills, &second.inflight_fills));
    assert!(Arc::ptr_eq(
        &first.inflight_records,
        &second.inflight_records
    ));
    assert!(first.try_begin_record("shared-page"));
    assert!(
        !second.try_begin_record("shared-page"),
        "placement replicas performed duplicate record work"
    );
    first.finish_record("shared-page");
    assert!(second.try_begin_record("shared-page"));
    second.finish_record("shared-page");
}

#[test]
fn native_resident_cache_does_not_materialize_a_duplicate_disk_payload() {
    let root = std::env::temp_dir()
        .join("skippy-server-l3-manager-tests")
        .join(format!("dense-export-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&root);
    let manager = L3CacheManager::acquire(&root, StoreLimits::new(1_000_000, 0)).unwrap();
    let config = enabled_auto_config("future/model");

    let kv = KvStageIntegration::from_loaded_model_with_l3_manager(
        &config,
        Some(ModelStateKind::Dense),
        Some(skippy_runtime::MemoryCacheCapabilities {
            resident_attention: true,
            resident_checkpoint: false,
            resident: true,
            kv_recurrent: true,
            full_state: true,
        }),
        Some(manager),
        None,
    )
    .unwrap()
    .expect("dense disk cache should remain enabled");

    assert_eq!(kv.payload, StagePrefixCachePayload::ResidentKv);
    assert_eq!(
        kv.durable_payload,
        Some(StagePrefixCachePayload::KvRecurrent)
    );
    assert_eq!(
        kv.exact_state_payload(),
        Some(StagePrefixCachePayload::KvRecurrent)
    );
    assert!(!kv.payload_is_exact_state());
    assert!(kv.l3.is_some());

    let mut invalid = kv;
    invalid.payload = StagePrefixCachePayload::Disabled;
    invalid.durable_payload = Some(StagePrefixCachePayload::ResidentKv);
    assert_eq!(invalid.exact_state_payload(), None);
}

#[test]
fn cache_ram_budget_enables_stage_l2_with_disk_authority() {
    let mut config = enabled_auto_config("future/model");
    config
        .kv_cache
        .as_mut()
        .expect("enabled cache config")
        .l2_max_bytes = 64 * 1024 * 1024;
    let root = tempfile::tempdir().unwrap();
    let manager = L3CacheManager::acquire(root.path(), StoreLimits::new(1 << 30, 0)).unwrap();

    let kv = KvStageIntegration::from_loaded_model_with_l3_manager(
        &config,
        Some(ModelStateKind::Dense),
        Some(skippy_runtime::MemoryCacheCapabilities {
            resident_attention: false,
            resident_checkpoint: false,
            resident: false,
            kv_recurrent: true,
            full_state: true,
        }),
        Some(manager),
        None,
    )
    .unwrap()
    .expect("prefix cache should remain enabled");

    let (l2, l3) = kv.tier_snapshots();
    let l2 = l2.expect("configured L2 snapshot");
    let l3 = l3.expect("configured L3 snapshot");
    assert_eq!(l2.used_bytes, Some(0));
    assert_eq!(l2.budget_bytes, 64 << 20);
    assert_eq!((l2.hits, l2.misses, l2.bytes_read), (0, 0, None));
    assert_eq!(l3.budget_bytes, 1 << 30);
    assert_eq!(
        (l3.hits, l3.misses, l3.bytes_read, l3.bytes_written),
        (0, 0, Some(0), Some(0))
    );
    let attrs = kv.attrs().into_iter().collect::<BTreeMap<_, _>>();
    assert_eq!(attrs["skippy.kv.l2.enabled"], serde_json::json!(true));
    assert_eq!(
        attrs["skippy.kv.l2.budget_bytes"],
        serde_json::json!(64 * 1024 * 1024u64)
    );
}

#[test]
fn native_checkpoint_ram_budget_works_without_disk() {
    let mut config = enabled_auto_config("future/model");
    config
        .kv_cache
        .as_mut()
        .expect("enabled cache config")
        .l1_checkpoint_max_bytes = std::num::NonZeroU64::new(64 * 1024 * 1024);

    let kv = KvStageIntegration::from_loaded_model_with_l3_manager(
        &config,
        Some(ModelStateKind::Hybrid),
        Some(skippy_runtime::MemoryCacheCapabilities {
            resident_checkpoint: true,
            resident_attention: true,
            resident: true,
            kv_recurrent: true,
            full_state: true,
        }),
        None,
        None,
    )
    .unwrap()
    .expect("L1 prefix cache should remain enabled");

    assert_eq!(kv.resident_checkpoint_max_bytes, 64 * 1024 * 1024);
    assert!(kv.resident_requires_checkpoint());
    assert!(!kv.payload_is_exact_state());
    assert!(kv.l2.is_none());
    assert!(kv.l3.is_none());
}

#[test]
fn only_a_resident_prefix_tier_reserves_checkpoint_buffers() {
    let mut config = enabled_auto_config("future/model");
    config
        .kv_cache
        .as_mut()
        .expect("enabled cache config")
        .l1_checkpoint_max_bytes = std::num::NonZeroU64::new(64 * 1024 * 1024);
    let reservation = |resident| {
        let root = tempfile::tempdir().unwrap();
        let manager = L3CacheManager::acquire(root.path(), StoreLimits::new(1 << 30, 0)).unwrap();
        KvStageIntegration::from_loaded_model_with_l3_manager(
            &config,
            Some(ModelStateKind::Hybrid),
            Some(skippy_runtime::MemoryCacheCapabilities {
                resident_checkpoint: resident,
                resident_attention: resident,
                resident,
                kv_recurrent: true,
                full_state: true,
            }),
            Some(manager),
            None,
        )
        .unwrap()
        .expect("prefix cache should remain enabled")
        .resident_checkpoint_reservation()
    };

    assert_eq!(reservation(true), Some(64 * 1024 * 1024));
    assert_eq!(reservation(false), None);
}

#[test]
fn exact_state_catalog_owns_the_checkpoint_budget_only_without_a_resident_tier() {
    let mib = |mib: u64| mib * 1024 * 1024;
    let limits = |soft_bytes, hard_bytes, hard_is_explicit| ExactStateByteLimits {
        soft_bytes,
        hard_bytes,
        hard_is_explicit,
    };
    for (resident, max_bytes, exact_max_bytes, expected) in [
        // Eight times 1 MiB sits under the 64 MiB budget: the floor lifts it.
        (false, mib(1), None, limits(mib(1), mib(64), false)),
        // An unbounded stage budget stays unbounded.
        (false, 0, None, limits(0, 0, false)),
        // The native resident tier owns the budget; the catalog gets none.
        (true, mib(1), None, limits(mib(1), mib(8), false)),
        (false, mib(1), Some(0), limits(mib(1), 0, true)),
        (false, mib(1), Some(mib(32)), limits(mib(1), mib(32), true)),
    ] {
        let mut config = enabled_auto_config("future/model");
        let cache = config.kv_cache.as_mut().expect("enabled cache config");
        cache.l1_checkpoint_max_bytes = std::num::NonZeroU64::new(mib(64));
        cache.max_bytes = max_bytes;
        cache.exact_max_bytes = exact_max_bytes;
        let kv = KvStageIntegration::from_loaded_model(
            &config,
            Some(ModelStateKind::Hybrid),
            Some(skippy_runtime::MemoryCacheCapabilities {
                resident_attention: resident,
                resident_checkpoint: resident,
                resident,
                kv_recurrent: true,
                full_state: true,
            }),
            None,
        )
        .unwrap()
        .expect("prefix cache should remain enabled");
        assert_eq!(
            kv.exact_byte_limits, expected,
            "resident={resident} max_bytes={max_bytes} exact_max_bytes={exact_max_bytes:?}"
        );
    }
}

#[test]
fn parses_cache_mode_aliases() {
    assert_eq!(
        parse_cache_mode("lookup_record"),
        Some(StageKvCacheMode::LookupRecord)
    );
    assert_eq!(
        parse_cache_mode("exact"),
        Some(StageKvCacheMode::LookupRecord)
    );
    assert_eq!(parse_cache_mode("off"), Some(StageKvCacheMode::Disabled));
}

#[test]
fn cachegen_selector_enables_only_qualified_metal_layouts() {
    let mut config = test_config("future/model");
    config.selected_device = Some(StageDevice {
        backend_device: "MTL0".to_string(),
        stable_id: None,
        index: Some(0),
        vram_bytes: None,
    });
    config.cache_type_k = "f32".to_string();
    config.cache_type_v = "f16".to_string();
    assert!(cachegen_serving_enabled(
        &config,
        StageKvCacheCodec::CacheGen
    ));

    config.cache_type_k = "f16".to_string();
    assert!(!cachegen_serving_enabled(
        &config,
        StageKvCacheCodec::CacheGen
    ));
    config.cache_type_k = "f32".to_string();
    config.selected_device.as_mut().unwrap().backend_device = "CUDA0".to_string();
    assert!(!cachegen_serving_enabled(
        &config,
        StageKvCacheCodec::CacheGen
    ));
    config.selected_device = None;
    assert!(!cachegen_serving_enabled(
        &config,
        StageKvCacheCodec::CacheGen
    ));
    assert!(!cachegen_serving_enabled(
        &config,
        StageKvCacheCodec::Native
    ));
}
