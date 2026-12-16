//! A fresh runtime must restore cold-evicted native state from committed L3.
use super::*;
use sha2::{Digest, Sha256};
use skippy_cache::{L3CacheManager, StoreLimits};
use skippy_protocol::MessageBase;
use std::fmt::Write as _;
use std::{path::Path, time::Instant};

fn backend_with_disk(root: &Path, disk_bytes: u64) -> Result<StageOpenAiBackend> {
    backend_with_delta_capture(root, disk_bytes, true)
}

fn backend_with_delta_capture(
    root: &Path,
    disk_bytes: u64,
    delta_capture: bool,
) -> Result<StageOpenAiBackend> {
    let (mut backend, _) = recurrent_test_backend(
        "native-durable-prefix",
        "native-durable-prefix",
        512,
        64,
        8,
        512,
    )?;
    backend
        .config
        .kv_cache
        .as_mut()
        .expect("prefix cache configured")
        .delta_capture = delta_capture;
    let manager = L3CacheManager::acquire(root, StoreLimits::new(disk_bytes, 0))?;
    backend.kv = KvStageIntegration::from_runtime_with_l3_manager(
        &backend.config,
        &backend.runtime,
        Some(manager),
        None,
    )?
    .map(Arc::new);
    Ok(backend)
}

fn identity(
    backend: &StageOpenAiBackend,
    tokens: &[i32],
) -> crate::kv_integration::PrefillKvIdentity {
    let config = &backend.config;
    let base = MessageBase {
        schema_version: 1,
        run_id: config.run_id.clone(),
        request_id: "durable-request".into(),
        session_id: "source".into(),
        stage_id: config.stage_id.clone(),
        stage_index: config.stage_index,
        topology_id: config.topology_id.clone(),
        model_id: Some(config.model_id.clone()),
        tokenizer_id: None,
        chat_template_id: None,
        seq: None,
    };
    backend
        .kv
        .as_ref()
        .expect("native KV enabled")
        .prefill_identity(config, &base, 0, tokens)
}

#[test]
#[ignore = "requires SKIPPY_RECURRENT_CACHE_TEST_MODEL and _LAYERS; run explicitly with --ignored"]
fn native_cold_prefix_survives_runtime_restart() -> Result<()> {
    let root = tempfile::tempdir()?;
    let expected = capture_and_commit(root.path())?;
    require_restored_prefix(root.path(), &expected)
}

#[test]
#[ignore = "requires SKIPPY_RECURRENT_CACHE_TEST_MODEL and _LAYERS; run explicitly with --ignored"]
fn longer_durable_checkpoint_restores_despite_a_short_native_prefix() -> Result<()> {
    let root = tempfile::tempdir()?;
    let case = checkpoint_preference_case(root.path())?;
    let CheckpointPreferenceCase {
        backend,
        tokens,
        attention,
        recurrent,
        ..
    } = case;
    let kv = backend.kv.as_ref().unwrap();
    let long = identity(&backend, &tokens);
    let mut rt = backend.runtime.lock().unwrap();
    let location = kv
        .l3
        .as_ref()
        .unwrap()
        .locate_longest(&long.namespace, &tokens, 64)?
        .unwrap();
    assert_eq!(location.token_count, 64);
    let located_desc: skippy_runtime::RuntimeKvPageDesc =
        serde_json::from_str(location.kv_desc_json.as_deref().unwrap())?;
    located_desc.validate_payload(location.kv_bytes as usize)?;
    let candidates = [identity(&backend, &tokens[..16]), long];
    let restored = kv
        .restore_exact_state(&mut rt, "target", &candidates)?
        .unwrap_or_else(|| {
            panic!("a short RAM hit must not hide the longer L3 checkpoint: {location:?}")
        });
    assert_eq!(restored.source, "l3");
    assert_eq!(restored.token_count, tokens.len());
    assert_eq!(
        rt.export_kv_page("target", 0, tokens.len() as u64)?.payload,
        attention
    );
    assert_eq!(rt.export_recurrent_state("target")?, recurrent);
    Ok(())
}

struct CheckpointPreferenceCase {
    backend: StageOpenAiBackend,
    tokens: Vec<i32>,
    attention: Vec<u8>,
    recurrent: Vec<u8>,
    descriptor: skippy_runtime::RuntimeKvPageDesc,
}

#[test]
#[ignore = "requires SKIPPY_RECURRENT_CACHE_TEST_MODEL and _LAYERS; run explicitly with --ignored"]
fn failed_long_l3_import_rolls_back_then_reuses_the_short_native_owner() -> Result<()> {
    let root = tempfile::tempdir()?;
    let case = checkpoint_preference_case(root.path())?;
    let backend = case.backend;
    let kv = backend.kv.as_ref().unwrap();
    let long = identity(&backend, &case.tokens);
    // Correct attention metadata and bytes force the failure into recurrent import.
    kv.l3.as_ref().unwrap().spill(
        &long.namespace,
        &case.tokens,
        &skippy_cache::ExactStatePayload::kv_recurrent(case.attention, vec![0]),
        Some(serde_json::to_string(&case.descriptor)?),
        None,
    )?;
    {
        let mut rt = backend.runtime.lock().unwrap();
        assert!(
            kv.restore_exact_state(
                &mut rt,
                "bad-import-probe",
                &[identity(&backend, &case.tokens[..16]), long.clone()]
            )
            .is_err(),
            "fixture must reach a native import error, not an early metadata miss"
        );
        assert_eq!(rt.session_token_count("bad-import-probe"), Some(0));
        assert_eq!(rt.canonical_session_position("bad-import-probe")?, 0);
        rt.drop_session_timed("bad-import-probe")?;
        assert!(
            rt.canonical_session_position("bad-import-probe").is_err(),
            "an absent or discarded lane must not satisfy the clean retry gate"
        );
    }
    let mut prompt = case.tokens;
    prompt.push(11);
    let ids = InferenceGenerationIds::new_with_trust(
        InferenceCacheHints::default(),
        Some("l3-failure-fallback"),
        true,
        None,
    );
    let sampling = SamplingConfig {
        enabled: false,
        ..Default::default()
    };
    let stats = backend.generate_local_tokens(
        LocalGeneration {
            prompt_token_ids: &prompt,
            recurrent_cache_prefix_token_ids: None,
            shared_system_prefix_tokens: None,
            max_tokens: 1,
            sampling: &sampling,
            chat_sampling_metadata: None,
            speculative: &SpeculativeDecodeConfig::default(),
            native_mtp_enabled: false,
            hook_request: None,
            hook_runtime: None,
            cancellation: None,
            ids: &ids,
        },
        |_| Ok(TokenControl::Continue),
    )?;
    assert_eq!(
        stats.cached_prompt_tokens, 32,
        "a failed longer durable restore must not discard the resident fallback"
    );
    assert_eq!(kv.radix.lock().unwrap().stats().resident_pinned_tokens, 0);
    Ok(())
}

fn checkpoint_preference_case(root: &Path) -> Result<CheckpointPreferenceCase> {
    let backend = backend_with_disk(root, 1 << 30)?;
    let kv = backend.kv.as_ref().unwrap();
    let tokens = [1, 2, 3, 4, 5, 6, 7, 8].repeat(8);
    let long = identity(&backend, &tokens);
    let (attention, recurrent, descriptor) = {
        let mut rt = backend.runtime.lock().unwrap();
        rt.prefill("long-source", &tokens[..16])?;
        let shorter = rt.export_kv_page("long-source", 0, 16)?;
        let shorter_recurrent = rt.export_recurrent_state("long-source")?;
        kv.l3.as_ref().unwrap().spill(
            &long.namespace,
            &tokens[..16],
            &skippy_cache::ExactStatePayload::kv_recurrent(shorter.payload, shorter_recurrent),
            Some(serde_json::to_string(&shorter.desc)?),
            None,
        )?;
        rt.prefill("long-source", &tokens[16..])?;
        let page = rt.export_kv_page("long-source", 0, tokens.len() as u64)?;
        let attention = page.payload;
        let descriptor = page.desc;
        let recurrent = rt.export_recurrent_state("long-source")?;
        kv.record_resident_prefix(&mut rt, "long-source", &long, &tokens)?
            .unwrap();
        rt.drop_session_timed("long-source")?;
        assert!(kv.capture_resident_prefix_for_l3(&mut rt, &long)?);
        rt.ensure_session_active("eviction")?;
        assert_eq!(
            kv.evict_resident_prefix_for_tokens(&mut rt, "eviction", u64::MAX)?
                .evicted_entries,
            1
        );
        rt.drop_session_timed("eviction")?;
        (attention, recurrent, descriptor)
    };
    let l3 = kv.l3.as_ref().unwrap();
    let deadline = Instant::now() + Duration::from_secs(30);
    while !l3
        .locate_longest(&long.namespace, &tokens, 64)?
        .is_some_and(|location| location.token_count == tokens.len() as u64)
    {
        anyhow::ensure!(
            Instant::now() < deadline,
            "long checkpoint was not committed"
        );
        thread::sleep(Duration::from_millis(2));
    }
    let short = identity(&backend, &tokens[..32]);
    let mut rt = backend.runtime.lock().unwrap();
    rt.prefill("short-source", &tokens[..32])?;
    kv.record_resident_prefix(&mut rt, "short-source", &short, &tokens[..32])?
        .unwrap();
    rt.drop_session_timed("short-source")?;
    assert_eq!(kv.probe_resident_prefix(&long).unwrap().token_count, 32);
    drop(rt);
    Ok(CheckpointPreferenceCase {
        backend,
        tokens,
        attention,
        recurrent,
        descriptor,
    })
}

#[derive(serde::Deserialize, serde::Serialize)]
#[serde(deny_unknown_fields)]
struct PrefixReference {
    seed_process_id: u32,
    attention_sha256: String,
    recurrent_sha256: String,
    predictions: Vec<i32>,
}

fn digest(bytes: &[u8]) -> String {
    let mut text = String::with_capacity(64);
    for byte in Sha256::digest(bytes) {
        write!(&mut text, "{byte:02x}").unwrap();
    }
    text
}

fn capture_and_commit(root: &Path) -> Result<PrefixReference> {
    let tokens = [1, 2, 3, 4, 5, 6, 7, 8].repeat(8);
    let inputs = [11, 12, 13, 14];
    let reference = {
        let backend = backend_with_disk(root, 1 << 30)?;
        let kv = backend.kv.as_ref().expect("disk cache enabled");
        let stored = identity(&backend, &tokens);
        let (attention, recurrent, output) = {
            let mut runtime = backend.runtime.lock().unwrap();
            runtime.prefill("source", &tokens)?;
            let attention = runtime
                .export_kv_page("source", 0, tokens.len() as u64)?
                .payload;
            let recurrent = runtime.export_recurrent_state("source")?;
            assert!(!attention.is_empty());
            assert!(!recurrent.is_empty());
            let record = kv
                .record_resident_prefix_for_idle_capture(&mut runtime, "source", &stored, &tokens)?
                .expect("native checkpoint captured");
            assert!(record.stored);
            assert!(kv.probe_resident_prefix(&stored).is_some());
            assert!(
                kv.l3
                    .as_ref()
                    .unwrap()
                    .locate_longest(&stored.namespace, &tokens, 1)?
                    .is_none(),
                "recording a resident prefix must not eagerly export it to L3"
            );
            let output = inputs
                .iter()
                .map(|&token| runtime.decode("source", token))
                .collect::<Result<Vec<_>>>()?;
            (attention, recurrent, output)
        };
        backend
            .iteration_scheduler
            .execute_runtime("finish-source", |runtime| {
                runtime
                    .drop_session_timed("source")
                    .map_err(crate::frontend::util::openai_backend_error)
            })?;
        let l3 = kv.l3.as_ref().expect("persistent tier enabled");
        let deadline = Instant::now() + Duration::from_secs(30);
        loop {
            if let Some(location) = l3.locate_longest(&stored.namespace, &tokens, 1)? {
                assert_eq!(location.token_count, tokens.len() as u64);
                break;
            }
            anyhow::ensure!(
                Instant::now() < deadline,
                "cold offload did not commit to L3"
            );
            thread::sleep(Duration::from_millis(2));
        }
        {
            let mut runtime = backend.runtime.lock().unwrap();
            runtime.ensure_session_active("eviction")?;
            let evicted =
                kv.evict_resident_prefix_for_tokens(&mut runtime, "eviction", u64::MAX)?;
            assert_eq!(evicted.evicted_entries, 1);
            assert_eq!(runtime.memory_used_cells("eviction")?, 0);
        }
        PrefixReference {
            seed_process_id: std::process::id(),
            attention_sha256: digest(&attention),
            recurrent_sha256: digest(&recurrent),
            predictions: output,
        }
    }; // Drop the model, runtime, cache and joined writer before reopening L3.
    Ok(reference)
}

struct ExtensionCapture {
    attention_sha256: String,
    recurrent_sha256: String,
    predictions: Vec<i32>,
    /// Whether the longer record chains onto its durable ancestor.
    chained: bool,
    /// Segment bytes the longer record contributed: every segment of a
    /// whole record, the new segments of a chained one.
    written_bytes: u64,
    /// Pack bytes the store grew by for the longer record.
    grown_bytes: u64,
}

fn pack_bytes(root: &Path) -> u64 {
    let Ok(entries) = std::fs::read_dir(root) else {
        return 0;
    };
    entries
        .flatten()
        .map(|entry| {
            let path = entry.path();
            if path.is_dir() {
                pack_bytes(&path)
            } else if path.extension().is_some_and(|ext| ext == "pack") {
                entry.metadata().map_or(0, |meta| meta.len())
            } else {
                0
            }
        })
        .sum()
}

/// Records `ancestor` tokens as a whole record, then all of `tokens` through
/// the idle capture, and restores the longer prefix into a fresh session.
fn capture_extension(
    root: &Path,
    delta_capture: bool,
    ancestor: usize,
    tokens: &[i32],
) -> Result<ExtensionCapture> {
    let backend = backend_with_delta_capture(root, 1 << 30, delta_capture)?;
    let kv = backend.kv.as_ref().expect("disk cache enabled");
    let l3 = kv.l3.as_ref().expect("persistent tier enabled");
    let inputs = [11, 12, 13, 14];
    let wait_for = |tokens: &[i32]| -> Result<()> {
        let deadline = Instant::now() + Duration::from_secs(30);
        loop {
            if let Some(location) =
                l3.locate_longest(&identity(&backend, tokens).namespace, tokens, 1)?
                && location.token_count == tokens.len() as u64
            {
                return Ok(());
            }
            anyhow::ensure!(Instant::now() < deadline, "offload did not commit to L3");
            thread::sleep(Duration::from_millis(2));
        }
    };
    let record = |runtime: &mut RuntimeState, session: &str, tokens: &[i32]| -> Result<()> {
        let stored = identity(&backend, tokens);
        let record = kv
            .record_resident_prefix_for_idle_capture(runtime, session, &stored, tokens)?
            .expect("native checkpoint captured");
        assert!(record.stored);
        Ok(())
    };
    {
        let mut runtime = backend.runtime.lock().unwrap();
        runtime.prefill("source", &tokens[..ancestor])?;
        record(&mut runtime, "source", &tokens[..ancestor])?;
    }
    backend
        .iteration_scheduler
        .execute_runtime("finish-source", |runtime| {
            runtime
                .drop_session_timed("source")
                .map_err(crate::frontend::util::openai_backend_error)
        })?;
    wait_for(&tokens[..ancestor])?;

    let before = pack_bytes(root);
    let (attention, recurrent, output) = {
        let mut runtime = backend.runtime.lock().unwrap();
        runtime.prefill("longer", tokens)?;
        let attention = runtime
            .export_kv_page("longer", 0, tokens.len() as u64)?
            .payload;
        let recurrent = runtime.export_recurrent_state("longer")?;
        record(&mut runtime, "longer", tokens)?;
        let output = inputs
            .iter()
            .map(|&token| runtime.decode("longer", token))
            .collect::<Result<Vec<_>>>()?;
        (attention, recurrent, output)
    };
    backend
        .iteration_scheduler
        .execute_runtime("finish-longer", |runtime| {
            runtime
                .drop_session_timed("longer")
                .map_err(crate::frontend::util::openai_backend_error)
        })?;
    wait_for(tokens)?;
    let grown_bytes = pack_bytes(root) - before;
    let longer = l3
        .locate_longest(&identity(&backend, tokens).namespace, tokens, 1)?
        .filter(|location| location.token_count == tokens.len() as u64)
        .expect("the longer prefix is durable");
    let manifest = l3.store().load_manifest(&longer.manifest_key)?;
    let contributed = manifest.chain.as_ref().map_or_else(
        || (0..manifest.segments.len()).collect::<Vec<_>>(),
        |chain| {
            chain
                .new_segments
                .iter()
                .map(|&index| index as usize)
                .collect()
        },
    );
    let written_bytes = contributed
        .iter()
        .map(|&index| manifest.segments[index].bytes)
        .sum::<u64>();

    {
        let mut runtime = backend.runtime.lock().unwrap();
        runtime.ensure_session_active("eviction")?;
        // The ancestor's record and the longer prefix's are both resident.
        assert_eq!(
            kv.evict_resident_prefix_for_tokens(&mut runtime, "eviction", u64::MAX)?
                .evicted_entries,
            2
        );
        // The fixture has one lane; the restored session takes it.
        runtime.drop_session_timed("eviction")?;
    }
    let mut runtime = backend.runtime.lock().unwrap();
    let restored = kv
        .restore_exact_state(&mut runtime, "restored", &[identity(&backend, tokens)])?
        .expect("fresh runtime must restore from persistent cache");
    assert_eq!(restored.source, "l3");
    assert_eq!(restored.token_count, tokens.len());
    let restored_attention = runtime
        .export_kv_page("restored", 0, tokens.len() as u64)?
        .payload;
    let restored_recurrent = runtime.export_recurrent_state("restored")?;
    assert_eq!(
        digest(&restored_attention),
        digest(&attention),
        "attention bytes changed after L3 restore"
    );
    assert_eq!(
        digest(&restored_recurrent),
        digest(&recurrent),
        "recurrent bytes changed after L3 restore"
    );
    let actual = inputs
        .iter()
        .map(|&token| runtime.decode("restored", token))
        .collect::<Result<Vec<_>>>()?;
    assert_eq!(
        actual, output,
        "fixed-input continuation changed after L3 restore"
    );
    Ok(ExtensionCapture {
        attention_sha256: digest(&attention),
        recurrent_sha256: digest(&recurrent),
        predictions: output,
        chained: manifest.chain.is_some(),
        written_bytes,
        grown_bytes,
    })
}

#[test]
#[ignore = "requires SKIPPY_RECURRENT_CACHE_TEST_MODEL and _LAYERS; run explicitly with --ignored"]
fn delta_capture_restores_the_bytes_of_a_whole_capture() -> Result<()> {
    // The ancestor is cut off a window boundary, so the delta re-exports the
    // rows of its closing partial window as well as the new tokens.
    let tokens = [1, 2, 3, 4, 5, 6, 7, 8].repeat(24);
    let ancestor = 150;
    let whole_root = tempfile::tempdir()?;
    let whole = capture_extension(whole_root.path(), false, ancestor, &tokens)?;
    let delta_root = tempfile::tempdir()?;
    let delta = capture_extension(delta_root.path(), true, ancestor, &tokens)?;
    eprintln!(
        "prefix of {} tokens beyond a {}-token ancestor: whole capture contributed {} segment bytes and grew the store by {} pack bytes, chained = {}; delta capture contributed {} segment bytes and grew the store by {} pack bytes, chained = {}",
        tokens.len(),
        ancestor,
        whole.written_bytes,
        whole.grown_bytes,
        whole.chained,
        delta.written_bytes,
        delta.grown_bytes,
        delta.chained,
    );
    assert!(
        !whole.chained,
        "with the delta capture off the record is whole"
    );
    assert!(
        delta.chained,
        "with the delta capture on the record chains onto its ancestor"
    );
    assert!(
        delta.written_bytes < whole.written_bytes,
        "a delta capture must contribute fewer segment bytes than a whole capture"
    );
    assert_eq!(delta.attention_sha256, whole.attention_sha256);
    assert_eq!(delta.recurrent_sha256, whole.recurrent_sha256);
    assert_eq!(delta.predictions, whole.predictions);
    Ok(())
}

fn require_restored_prefix(root: &Path, expected: &PrefixReference) -> Result<()> {
    let tokens = [1, 2, 3, 4, 5, 6, 7, 8].repeat(8);
    let inputs = [11, 12, 13, 14];
    let backend = backend_with_disk(root, 1 << 30)?;
    let stored = identity(&backend, &tokens);
    let kv = backend
        .kv
        .as_ref()
        .expect("disk cache enabled after restart");
    let mut runtime = backend.runtime.lock().unwrap();
    let restored = kv
        .restore_exact_state(&mut runtime, "restarted", &[stored])?
        .expect("fresh runtime must restore from persistent cache");
    assert_eq!(restored.source, "l3");
    assert_eq!(restored.token_count, tokens.len());
    assert_eq!(
        runtime.canonical_session_position("restarted")?,
        tokens.len() as u64
    );
    assert_eq!(
        digest(
            &runtime
                .export_kv_page("restarted", 0, tokens.len() as u64)?
                .payload
        ),
        expected.attention_sha256,
        "attention bytes changed after L3 restore"
    );
    assert_eq!(
        digest(&runtime.export_recurrent_state("restarted")?),
        expected.recurrent_sha256,
        "recurrent bytes changed after L3 restore"
    );
    let actual = inputs
        .iter()
        .map(|&token| runtime.decode("restarted", token))
        .collect::<Result<Vec<_>>>()?;
    assert_eq!(
        actual, expected.predictions,
        "fixed-input continuation changed after L3 restore"
    );
    Ok(())
}

/// Invoked twice by the typed validator, which owns separate child processes.
#[test]
#[ignore = "requires the validator's private phase/root and pinned model environment"]
fn native_cold_prefix_process_stage() -> Result<()> {
    let root = std::path::PathBuf::from(
        std::env::var_os("SKIPPY_L3_TEST_ROOT")
            .ok_or_else(|| anyhow::anyhow!("SKIPPY_L3_TEST_ROOT is required"))?,
    );
    anyhow::ensure!(
        root.is_absolute() && root.is_dir(),
        "private L3 test root must exist"
    );
    let l3 = root.join("l3");
    let reference = root.join("reference.json");
    match std::env::var("SKIPPY_L3_TEST_PHASE")?.as_str() {
        "seed" => {
            anyhow::ensure!(
                !l3.exists() && !reference.exists(),
                "seed requires fresh L3 evidence"
            );
            let captured = capture_and_commit(&l3)?;
            std::fs::write(reference, serde_json::to_vec(&captured)?)?;
        }
        "restore" => {
            anyhow::ensure!(l3.is_dir(), "persisted L3 directory missing");
            anyhow::ensure!(
                std::fs::metadata(&reference)?.len() <= 4096,
                "L3 reference exceeds bound"
            );
            let expected: PrefixReference = serde_json::from_slice(&std::fs::read(reference)?)?;
            anyhow::ensure!(
                expected.seed_process_id != std::process::id(),
                "L3 restore requires a fresh process"
            );
            anyhow::ensure!(
                expected.predictions.len() == 4,
                "L3 reference lacks continuation predictions"
            );
            require_restored_prefix(&l3, &expected)?;
            std::fs::write(
                root.join("restart-receipt.json"),
                serde_json::to_vec(&serde_json::json!({
                    "status":"passed", "source":"l3", "seed_process_id":expected.seed_process_id,
                    "restore_process_id":std::process::id(), "state_integrity":"sha256_exact",
                    "fixed_input_predictions":expected.predictions
                }))?,
            )?;
        }
        _ => bail!("L3 process phase must be seed or restore"),
    }
    Ok(())
}

#[test]
#[ignore = "requires SKIPPY_RECURRENT_CACHE_TEST_MODEL and _LAYERS; run explicitly with --ignored"]
fn native_cold_offload_refusal_keeps_inference_usable() -> Result<()> {
    let root = tempfile::tempdir()?;
    let tokens = [1, 2, 3, 4, 5, 6, 7, 8].repeat(8);
    let inputs = [11, 12, 13, 14];
    let stored = {
        // One byte cannot admit either attention or recurrent checkpoint data.
        let backend = backend_with_disk(root.path(), 1)?;
        let kv = backend.kv.as_ref().expect("refusing disk tier enabled");
        let stored = identity(&backend, &tokens);
        let mut runtime = backend.runtime.lock().unwrap();
        runtime.prefill("source", &tokens)?;
        assert!(
            kv.record_resident_prefix(&mut runtime, "source", &stored, &tokens)?
                .is_some()
        );
        let expected = inputs
            .iter()
            .map(|&token| runtime.decode("source", token))
            .collect::<Result<Vec<_>>>()?;
        runtime.drop_session_timed("source")?;
        assert!(kv.capture_resident_prefix_for_l3(&mut runtime, &stored)?);
        runtime.ensure_session_active("reuse")?;
        assert!(!kv.capture_resident_prefix_for_l3(&mut runtime, &stored)?);
        assert_eq!(
            kv.evict_resident_prefix_for_tokens(&mut runtime, "reuse", u64::MAX)?
                .evicted_entries,
            1
        );
        assert_eq!(
            runtime.memory_used_cells("reuse")?,
            0,
            "refused offload must not pin attention cells"
        );
        runtime.prefill("reuse", &tokens)?;
        let actual = inputs
            .iter()
            .map(|&token| runtime.decode("reuse", token))
            .collect::<Result<Vec<_>>>()?;
        assert_eq!(
            actual, expected,
            "cold recomputation changed after refused offload"
        );
        stored
    }; // Join the writer, including the refused write, before checking persistence.
    let backend = backend_with_disk(root.path(), 1)?;
    let kv = backend.kv.as_ref().expect("persistent tier enabled");
    assert!(
        kv.l3
            .as_ref()
            .unwrap()
            .locate_longest(&stored.namespace, &tokens, 1)?
            .is_none()
    );
    Ok(())
}

#[derive(Default)]
struct RecordingTurnObserver {
    events: std::sync::Mutex<Vec<crate::kv_integration::KvLifecycleEvent>>,
}

impl crate::kv_integration::KvLifecycleObserver for RecordingTurnObserver {
    fn observe(&self, event: crate::kv_integration::KvLifecycleEvent) {
        self.events.lock().unwrap().push(event);
    }
}

impl RecordingTurnObserver {
    /// The turn-end offers and skips the stage reported, without its startup
    /// events.
    fn turn_events(&self) -> Vec<crate::kv_integration::KvLifecycleEvent> {
        self.events
            .lock()
            .unwrap()
            .iter()
            .filter(|event| {
                matches!(
                    event,
                    crate::kv_integration::KvLifecycleEvent::TurnPersistOffered { .. }
                        | crate::kv_integration::KvLifecycleEvent::TurnPersistSkipped { .. }
                )
            })
            .copied()
            .collect()
    }
}

fn backend_with_turn_persistence(
    root: &Path,
    disk_bytes: u64,
    persistence: skippy_protocol::StageKvTurnPersistence,
    observer: Arc<dyn crate::kv_integration::KvLifecycleObserver>,
) -> Result<StageOpenAiBackend> {
    let (mut backend, _) = recurrent_test_backend(
        "native-durable-prefix",
        "native-durable-prefix",
        512,
        64,
        8,
        512,
    )?;
    backend
        .config
        .kv_cache
        .as_mut()
        .expect("prefix cache configured")
        .turn_persistence = persistence;
    let manager = L3CacheManager::acquire(root, StoreLimits::new(disk_bytes, 0))?;
    backend.kv = KvStageIntegration::from_runtime_with_l3_manager(
        &backend.config,
        &backend.runtime,
        Some(manager),
        None,
    )?
    .map(|kv| Arc::new(kv.with_kv_lifecycle_observer(observer)));
    Ok(backend)
}

/// One assistant turn: `max_tokens` greedy tokens for `prompt` in a session
/// of its own, returning the generated tokens and the prompt tokens the
/// cache restored rather than prefilled.
fn generate_turn(
    backend: &StageOpenAiBackend,
    prompt: &[i32],
    session: &str,
    max_tokens: u32,
) -> Result<(Vec<i32>, u32)> {
    let ids = InferenceGenerationIds::new_with_trust(
        InferenceCacheHints::default(),
        Some(session),
        true,
        None,
    );
    let sampling = SamplingConfig {
        enabled: false,
        ..Default::default()
    };
    let mut generated = Vec::new();
    let stats = backend.generate_local_tokens(
        LocalGeneration {
            prompt_token_ids: prompt,
            recurrent_cache_prefix_token_ids: None,
            shared_system_prefix_tokens: None,
            max_tokens,
            sampling: &sampling,
            chat_sampling_metadata: None,
            speculative: &SpeculativeDecodeConfig::default(),
            native_mtp_enabled: false,
            hook_request: None,
            hook_runtime: None,
            cancellation: None,
            ids: &ids,
        },
        |token| {
            generated.push(token);
            Ok(TokenControl::Continue)
        },
    )?;
    Ok((generated, stats.cached_prompt_tokens))
}

/// The prefix a finished turn leaves resident and offers to the disk tier:
/// the prompt and every generated token but the last, which the post-decode
/// checkpoint does not include.
fn post_turn_prefix(prompt: &[i32], generated: &[i32]) -> Vec<i32> {
    let mut prefix = prompt.to_vec();
    prefix.extend_from_slice(&generated[..generated.len().saturating_sub(1)]);
    prefix
}

/// Wait for the turn-end capture to commit `tokens` to the disk tier, and
/// report the pack bytes it wrote since `before` and whether the record is
/// chained onto a shorter durable ancestor.
fn wait_for_turn_record(
    backend: &StageOpenAiBackend,
    root: &Path,
    l3: &skippy_cache::L3Tier,
    tokens: &[i32],
    before: u64,
) -> Result<(u64, bool)> {
    let deadline = Instant::now() + Duration::from_secs(30);
    loop {
        if let Some(location) =
            l3.locate_longest(&identity(backend, tokens).namespace, tokens, 1)?
            && location.token_count == tokens.len() as u64
        {
            let chained = l3
                .store()
                .load_manifest(&location.manifest_key)?
                .chain
                .is_some();
            return Ok((pack_bytes(root).saturating_sub(before), chained));
        }
        assert!(
            Instant::now() < deadline,
            "turn-end capture of {} tokens did not commit within 30 s",
            tokens.len()
        );
        thread::sleep(Duration::from_millis(20));
    }
}

#[test]
#[ignore = "requires SKIPPY_RECURRENT_CACHE_TEST_MODEL and _LAYERS; run explicitly with --ignored"]
fn turn_end_capture_makes_a_finished_turn_durable_and_restorable_after_restart() -> Result<()> {
    let root = tempfile::tempdir()?;
    let observer = Arc::new(RecordingTurnObserver::default());
    let backend = backend_with_turn_persistence(
        root.path(),
        1 << 30,
        skippy_protocol::StageKvTurnPersistence::TurnEnd,
        observer.clone(),
    )?;
    let prompt = [1, 2, 3, 4, 5, 6, 7, 8].repeat(24);
    let empty = pack_bytes(root.path());
    assert_eq!(empty, 0, "a fresh disk tier holds no record");
    let (generated, cached) = generate_turn(&backend, &prompt, "turn-1", 8)?;
    assert!(
        generated.len() > 1,
        "a turn needs more than one token to end"
    );
    assert_eq!(cached, 0, "a first turn prefills its whole prompt");
    let finished = post_turn_prefix(&prompt, &generated);
    let kv = backend.kv.as_ref().expect("disk cache enabled");
    let l3 = kv.l3.as_ref().expect("persistent tier enabled");
    // The capture is preferred, so it runs while the request's session is
    // still active rather than waiting for an idle runtime.
    let (written, chained) = wait_for_turn_record(&backend, root.path(), l3, &finished, empty)?;
    let events = observer.turn_events();
    assert_eq!(
        events,
        [
            crate::kv_integration::KvLifecycleEvent::TurnPersistOffered {
                token_count: finished.len() as u64,
                bytes: offered_bytes(&events),
            }
        ],
        "one finished turn reports exactly one offer"
    );
    eprintln!(
        "turn-end capture after one turn: {} prompt tokens + {} generated -> {} durable tokens; estimated {} bytes, wrote {} pack bytes, chained = {chained}",
        prompt.len(),
        generated.len(),
        finished.len(),
        offered_bytes(&events),
        written
    );
    assert!(written > 0, "the finished turn must reach the disk tier");

    // A fresh runtime on the same disk tier restores the finished turn.
    drop(backend);
    let backend = backend_with_turn_persistence(
        root.path(),
        1 << 30,
        skippy_protocol::StageKvTurnPersistence::TurnEnd,
        Arc::new(RecordingTurnObserver::default()),
    )?;
    let mut next_prompt = finished.clone();
    next_prompt.extend_from_slice(&[21, 22, 23, 24]);
    let (next_generated, cached) = generate_turn(&backend, &next_prompt, "turn-2", 4)?;
    assert!(
        cached as usize >= finished.len(),
        "restart restored {cached} prompt tokens; the finished turn of {} tokens must come from the disk tier",
        finished.len()
    );
    eprintln!(
        "after restart: {cached} of {} prompt tokens restored without prefill; {} new tokens generated",
        next_prompt.len(),
        next_generated.len()
    );
    Ok(())
}

fn offered_bytes(events: &[crate::kv_integration::KvLifecycleEvent]) -> u64 {
    match events.first() {
        Some(crate::kv_integration::KvLifecycleEvent::TurnPersistOffered { bytes, .. }) => *bytes,
        _ => 0,
    }
}

#[test]
#[ignore = "requires SKIPPY_RECURRENT_CACHE_TEST_MODEL and _LAYERS; run explicitly with --ignored"]
fn turn_end_capture_writes_only_the_new_tokens_of_the_next_turn() -> Result<()> {
    let root = tempfile::tempdir()?;
    let observer = Arc::new(RecordingTurnObserver::default());
    let backend = backend_with_turn_persistence(
        root.path(),
        1 << 30,
        skippy_protocol::StageKvTurnPersistence::TurnEnd,
        observer.clone(),
    )?;
    let prompt = [1, 2, 3, 4, 5, 6, 7, 8].repeat(24);
    let kv = backend.kv.as_ref().expect("disk cache enabled").clone();
    let l3 = kv.l3.as_ref().expect("persistent tier enabled").clone();

    let (first_generated, _) = generate_turn(&backend, &prompt, "turn-1", 8)?;
    let first = post_turn_prefix(&prompt, &first_generated);
    let (first_written, first_chained) =
        wait_for_turn_record(&backend, root.path(), &l3, &first, 0)?;
    assert_eq!(observer.turn_events().len(), 1);

    // The next turn of the same conversation extends the finished prefix.
    let mut second_prompt = first.clone();
    second_prompt.extend_from_slice(&[21, 22, 23, 24]);
    let (second_generated, cached) = generate_turn(&backend, &second_prompt, "turn-2", 8)?;
    assert_eq!(
        cached as usize,
        first.len(),
        "the second turn restores the finished first turn from the resident cache"
    );
    let second = post_turn_prefix(&second_prompt, &second_generated);
    let (second_written, second_chained) =
        wait_for_turn_record(&backend, root.path(), &l3, &second, first_written)?;
    let events = observer.turn_events();
    assert_eq!(events.len(), 2, "each finished turn reports one offer");
    eprintln!(
        "turn-end captures: first turn {} tokens wrote {} pack bytes (chained = {first_chained}); second turn {} tokens beyond a {}-token durable prefix wrote {} pack bytes (chained = {second_chained})",
        first.len(),
        first_written,
        second.len(),
        first.len(),
        second_written
    );
    assert!(
        second_written > 0,
        "the second finished turn must reach the disk tier"
    );
    assert!(
        second_chained,
        "the second turn's record chains onto the first turn's record"
    );
    assert!(
        second_written < first_written,
        "a chained capture of {} new tokens must write less than the first whole capture of {} tokens",
        second.len() - first.len(),
        first.len()
    );
    Ok(())
}
