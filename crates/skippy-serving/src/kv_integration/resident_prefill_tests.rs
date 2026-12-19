use super::*;
use anyhow::{Context, Result};
use skippy_protocol::{MessageBase, StageConfig, StageKvCacheConfig, StageKvCacheMode};
use skippy_runtime::{MemoryCacheCapabilities, ModelStateKind};

fn config(capacity: u32) -> StageConfig {
    StageConfig {
        ctx_size: capacity,
        lane_count: 1,
        layer_end: 2,
        n_batch: Some(512),
        n_ubatch: Some(64),
        n_gpu_layers: 0,
        kv_cache: Some(StageKvCacheConfig {
            mode: StageKvCacheMode::LookupRecord,
            max_entries: 32,
            max_bytes: 0,
            l2_max_bytes: 0,
            l1_checkpoint_max_bytes: None,
            min_tokens: 1,
            shared_prefix_stride_tokens: 32,
            shared_prefix_record_limit: 32,
            exact_max_bytes: None,
            codec: skippy_protocol::StageKvCacheCodec::Native,
            prefill_admission: Default::default(),
            retention: Default::default(),
            persistence: None,
        }),
        ..StageConfig::default()
    }
}

fn integration(config: &StageConfig) -> Result<KvStageIntegration> {
    KvStageIntegration::from_loaded_model(
        config,
        Some(ModelStateKind::Dense),
        Some(MemoryCacheCapabilities {
            resident: true,
            resident_checkpoint: false,
            resident_attention: true,
            kv_recurrent: true,
            full_state: true,
        }),
        None,
    )?
    .context("resident KV integration required")
}

#[test]
fn prefill_keeps_a_healthy_resident_cache() -> Result<()> {
    let config = config(512);
    let kv = integration(&config)?;
    let seq_id = lock_resident_sequences(&kv.resident_sequences).allocate()?;
    kv.radix.lock().unwrap().insert_resident(
        "stage",
        &[1; 64],
        64,
        RadixResidentEntry {
            page_id: "prefix".into(),
            seq_id,
            token_count: 64,
            recompute_cost: 64,
            retention_priority: skippy_inference_api::InferenceRequestTier::Local.priority(),
        },
    )?;
    let mut runtime =
        crate::runtime_state::RuntimeState::new_modelless_with_capacity_for_test(1, 512);
    let result = kv.evict_resident_prefix_for_prefill(
        &mut crate::frontend::iteration_scheduler::GlobalRuntimeMutation::for_test(&mut runtime),
        "request",
        128,
    )?;
    assert_eq!(result.evicted_entries, 0);
    assert_eq!(kv.radix.lock().unwrap().stats().resident_entries, 1);
    Ok(())
}

#[test]
fn prefill_can_fill_the_pool_without_a_decode_batch_reserve() -> Result<()> {
    let kv = integration(&config(512))?;
    let mut runtime =
        crate::runtime_state::RuntimeState::new_modelless_with_capacity_for_test(1, 512);
    let result = kv.evict_resident_prefix_for_prefill(
        &mut crate::frontend::iteration_scheduler::GlobalRuntimeMutation::for_test(&mut runtime),
        "request",
        512,
    )?;
    assert_eq!(result.evicted_entries, 0);
    Ok(())
}

#[test]
fn prefill_rejects_demand_that_cannot_fit_the_pool() -> Result<()> {
    let kv = integration(&config(512))?;
    let mut runtime =
        crate::runtime_state::RuntimeState::new_modelless_with_capacity_for_test(1, 512);
    let error = kv
        .evict_resident_prefix_for_prefill(
            &mut crate::frontend::iteration_scheduler::GlobalRuntimeMutation::for_test(
                &mut runtime,
            ),
            "request",
            513,
        )
        .unwrap_err();
    assert!(
        error
            .to_string()
            .contains("insufficient physical KV capacity")
    );
    Ok(())
}

#[test]
#[ignore = "requires SKIPPY_RESIDENT_PREFILL_MODEL pointing to the two-layer native Qwen3 dense fixture"]
fn shared_checkpoint_aliases_release_physical_capacity_before_prefill() -> Result<()> {
    let mut config = config(512);
    config.model_path = Some(std::env::var("SKIPPY_RESIDENT_PREFILL_MODEL").context(
        "set SKIPPY_RESIDENT_PREFILL_MODEL to the two-layer native Qwen3 dense fixture",
    )?);
    let runtime = crate::runtime_state::load_runtime(&config)?.context("native model required")?;
    let mut runtime = runtime.lock().unwrap();
    let kv = integration(&config)?;
    let base = MessageBase {
        schema_version: 1,
        run_id: "capacity".into(),
        request_id: "warm".into(),
        session_id: "warm".into(),
        stage_id: config.stage_id.clone(),
        stage_index: 0,
        topology_id: config.topology_id.clone(),
        model_id: None,
        tokenizer_id: None,
        chat_template_id: None,
        seq: None,
    };
    let tokens = vec![7; 256];
    runtime.prefill("warm", &tokens)?;
    for length in (32..=256).step_by(32) {
        let identity = kv.prefill_identity(&config, &base, 0, &tokens[..length]);
        kv.record_resident_prefix(&mut runtime, "warm", &identity, &tokens[..length])?
            .context("checkpoint must be stored")?;
    }
    runtime.drop_session_timed("warm")?;
    runtime.ensure_session_active("fresh")?;
    assert_eq!(runtime.memory_used_cells("fresh")?, 256);
    // Logical checkpoint depths can be evicted without releasing the cells
    // still referenced by the longest checkpoint.
    kv.evict_resident_prefix_for_tokens(
        &mut crate::frontend::iteration_scheduler::GlobalRuntimeMutation::for_test(&mut runtime),
        "fresh",
        384,
    )?;
    assert!(runtime.memory_used_cells("fresh")? + 384 > 512);
    kv.evict_resident_prefix_for_prefill(
        &mut crate::frontend::iteration_scheduler::GlobalRuntimeMutation::for_test(&mut runtime),
        "fresh",
        384,
    )?;
    assert!(runtime.memory_used_cells("fresh")? + 384 <= 512);
    runtime.prefill("fresh", &vec![8; 384])?;
    runtime.drop_session_timed("fresh")?;
    Ok(())
}

/// A stage whose KV page leaves out cell tiers beside the attention cells, an
/// indexer key cache say, keeps its prefixes resident in VRAM and offloads
/// them to the durable tier as whole state; a restored one decodes on.
#[test]
#[ignore = "requires SKIPPY_RESIDENT_OFFLOAD_MODEL pointing to the two-layer native Qwen4Exp fixture"]
fn an_evicted_prefix_without_a_complete_page_is_durable_as_whole_state() -> Result<()> {
    skippy_runtime::test_support::require_native_runtime();
    let mut config = config(512);
    // the request holds one lane; the whole-state export borrows another
    config.lane_count = 2;
    // the durable tier opens only for a stage admitted with a content identity
    config.source_model_sha256 = Some("0".repeat(64));
    config.model_path =
        Some(std::env::var("SKIPPY_RESIDENT_OFFLOAD_MODEL").context(
            "set SKIPPY_RESIDENT_OFFLOAD_MODEL to the two-layer native Qwen4Exp fixture",
        )?);
    let l3_root =
        std::env::temp_dir().join(format!("skippy-resident-offload-{}", std::process::id()));
    let manager = skippy_cache::L3CacheManager::acquire(
        &l3_root,
        skippy_cache::StoreLimits::new(1 << 30, 0),
    )?;
    let runtime = crate::runtime_state::load_runtime(&config)?.context("native model required")?;
    let kv = KvStageIntegration::from_loaded_model_with_l3_manager(
        &config,
        crate::runtime_state::loaded_model_state_kind(Some(&runtime)),
        crate::runtime_state::loaded_memory_cache_capabilities(Some(&runtime)),
        Some(manager),
        None,
    )?
    .context("a durable tier must open")?;
    assert_eq!(kv.payload, StagePrefixCachePayload::ResidentKv);
    assert_eq!(kv.durable_payload, Some(StagePrefixCachePayload::FullState));
    let mut runtime = runtime.lock().unwrap();
    let base = MessageBase {
        schema_version: 1,
        run_id: "offload".into(),
        request_id: "warm".into(),
        session_id: "warm".into(),
        stage_id: config.stage_id.clone(),
        stage_index: 0,
        topology_id: config.topology_id.clone(),
        model_id: None,
        tokenizer_id: None,
        chat_template_id: None,
        seq: None,
    };
    let tokens: Vec<i32> = (1..=64).collect();
    runtime.prefill("warm", &tokens)?;
    let identity = kv.prefill_identity(&config, &base, 0, &tokens);
    kv.record_resident_prefix(&mut runtime, "warm", &identity, &tokens)?
        .context("checkpoint must be stored")?;
    let continuation = runtime.decode("warm", 65)?;
    runtime.drop_session_timed("warm")?;

    assert!(kv.capture_resident_prefix_for_l3(&mut runtime, &identity)?);
    runtime.ensure_session_active("fresh")?;
    let evicted = kv.evict_resident_prefix_for_tokens(
        &mut crate::frontend::iteration_scheduler::GlobalRuntimeMutation::for_test(&mut runtime),
        "fresh",
        u64::MAX,
    )?;
    assert_eq!(evicted.evicted_entries, 1);
    let l3 = kv.l3.as_ref().context("durable tier")?;
    let location = {
        let started = std::time::Instant::now();
        loop {
            if let Some(location) = l3.locate_longest(&identity.namespace, &tokens, 1)? {
                break location;
            }
            assert!(
                started.elapsed() < std::time::Duration::from_secs(30),
                "the offloaded prefix never reached the durable tier"
            );
            std::thread::sleep(std::time::Duration::from_millis(10));
        }
    };
    let fill = l3.load(&location)?;
    assert_eq!(
        fill.payload.kind(),
        skippy_cache::ExactStatePayloadKind::FullState
    );
    assert!(fill.kv_desc_json.is_none());

    runtime.ensure_session_active("cold")?;
    let restored = kv
        .restore_exact_state(&mut runtime, "cold", &[identity])?
        .context("restored from the durable tier")?;
    assert_eq!(restored.token_count, tokens.len());
    assert_eq!(runtime.decode("cold", 65)?, continuation);
    drop(runtime);
    let _ = std::fs::remove_dir_all(&l3_root);
    Ok(())
}

#[test]
#[ignore = "requires SKIPPY_RESIDENT_OFFLOAD_MODEL pointing to the two-layer native Qwen4Exp fixture"]
fn resident_l3_full_state_offload_succeeds_when_all_lanes_are_busy() -> Result<()> {
    skippy_runtime::test_support::require_native_runtime();
    let mut config = config(512);
    config.lane_count = 4;
    config.source_model_sha256 = Some("0".repeat(64));
    config.model_path =
        Some(std::env::var("SKIPPY_RESIDENT_OFFLOAD_MODEL").context(
            "set SKIPPY_RESIDENT_OFFLOAD_MODEL to the two-layer native Qwen4Exp fixture",
        )?);
    let l3_root = std::env::temp_dir().join(format!(
        "skippy-resident-offload-busy-{}",
        std::process::id()
    ));
    let manager = skippy_cache::L3CacheManager::acquire(
        &l3_root,
        skippy_cache::StoreLimits::new(1 << 30, 0),
    )?;
    let runtime = crate::runtime_state::load_runtime(&config)?.context("native model required")?;
    let kv = KvStageIntegration::from_loaded_model_with_l3_manager(
        &config,
        crate::runtime_state::loaded_model_state_kind(Some(&runtime)),
        crate::runtime_state::loaded_memory_cache_capabilities(Some(&runtime)),
        Some(manager),
        None,
    )?
    .context("a durable tier must open")?;
    assert_eq!(kv.durable_payload, Some(StagePrefixCachePayload::FullState));
    let mut runtime = runtime.lock().unwrap();
    let base = MessageBase {
        schema_version: 1,
        run_id: "offload-busy".into(),
        request_id: "warm".into(),
        session_id: "warm".into(),
        stage_id: config.stage_id.clone(),
        stage_index: 0,
        topology_id: config.topology_id.clone(),
        model_id: None,
        tokenizer_id: None,
        chat_template_id: None,
        seq: None,
    };
    let tokens: Vec<i32> = (1..=64).collect();
    runtime.prefill("warm", &tokens)?;
    let identity = kv.prefill_identity(&config, &base, 0, &tokens);
    kv.record_resident_prefix(&mut runtime, "warm", &identity, &tokens)?
        .context("checkpoint must be stored")?;
    let continuation = runtime.decode("warm", 65)?;
    runtime.drop_session_timed("warm")?;

    // Occupy all 4/4 active lanes before capturing and spilling FullState to L3.
    for lane in ["busy-0", "busy-1", "busy-2", "busy-3"] {
        runtime.ensure_session_active(lane)?;
        runtime.decode(lane, 9)?;
    }
    assert!(kv.capture_resident_prefix_for_l3(&mut runtime, &identity)?);
    let evicted = kv.evict_resident_prefix_for_tokens(
        &mut crate::frontend::iteration_scheduler::GlobalRuntimeMutation::for_test(&mut runtime),
        "busy-0",
        u64::MAX,
    )?;
    assert_eq!(evicted.evicted_entries, 1);
    let l3 = kv.l3.as_ref().context("durable tier")?;
    let location = {
        let started = std::time::Instant::now();
        loop {
            if let Some(location) = l3.locate_longest(&identity.namespace, &tokens, 1)? {
                break location;
            }
            assert!(
                started.elapsed() < std::time::Duration::from_secs(30),
                "the offloaded prefix never reached the durable tier while all 4/4 lanes were busy"
            );
            std::thread::sleep(std::time::Duration::from_millis(10));
        }
    };
    let fill = l3.load(&location)?;
    assert_eq!(
        fill.payload.kind(),
        skippy_cache::ExactStatePayloadKind::FullState
    );

    runtime.drop_session_timed("busy-0")?;
    runtime.ensure_session_active("cold")?;
    let restored = kv
        .restore_exact_state(&mut runtime, "cold", &[identity])?
        .context("restored from the durable tier")?;
    assert_eq!(restored.token_count, tokens.len());
    assert_eq!(runtime.decode("cold", 65)?, continuation);
    drop(runtime);
    let _ = std::fs::remove_dir_all(&l3_root);
    Ok(())
}
