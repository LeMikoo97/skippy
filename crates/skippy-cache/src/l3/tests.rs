//! Tests for the L3 segment store.
//!
//! Split out of `l3.rs` to keep that file under the 2,000-line limit the
//! coding guidelines set.

use super::*;

fn store(root: &Path, budget: u64) -> HandoffSegmentStore {
    HandoffSegmentStore::open(root, budget).expect("open store")
}

/// Builds a manifest and returns the write-side holds alongside it: a
/// caller that puts segments and commits later must keep them alive, or an
/// eviction in between collects the segments it is about to reference.
/// This is the contract `L3Tier::spill` follows in production.
fn manifest_for<'store>(
    store: &'store HandoffSegmentStore,
    payload: &[u8],
    segment_bytes: usize,
) -> (HandoffManifest, Vec<StoredSegment<'store>>) {
    let mut manifest = HandoffManifest::new("blake3:test".to_string(), "full-state".into());
    let mut held = Vec::new();
    for (index, chunk) in payload.chunks(segment_bytes).enumerate() {
        let stored = store.put_segment(chunk).expect("put segment");
        manifest.segments.push(HandoffSegmentRef {
            index: index as u32,
            offset: (index * segment_bytes) as u64,
            bytes: chunk.len() as u64,
            digest: stored.digest.clone(),
            codec_identity: Some(SegmentCodecIdentity::raw(chunk.len() as u64)),
            meta_json: None,
        });
        held.push(stored);
    }
    manifest.total_bytes = payload.len() as u64;
    manifest.payload_digest = segment_digest(payload);
    (manifest, held)
}

/// Put a payload's segments and commit the manifest that binds them,
/// releasing the write-side holds afterwards. The shape production uses:
/// hold across the commit, then let eviction have them.
fn commit_payload(
    store: &HandoffSegmentStore,
    payload: &[u8],
    segment_bytes: usize,
) -> HandoffManifest {
    let (manifest, held) = manifest_for(store, payload, segment_bytes);
    store.commit(&manifest).expect("commit");
    drop(held);
    manifest
}

fn commit_packed_payload(
    store: &HandoffSegmentStore,
    payload: &[u8],
    segment_bytes: usize,
) -> HandoffManifest {
    let chunks = payload.chunks(segment_bytes).collect::<Vec<_>>();
    let held = store
        .try_put_segments(&chunks)
        .expect("packed put")
        .expect("packed put admitted");
    let mut manifest = HandoffManifest::new("blake3:test".to_string(), "full-state".into());
    let mut offset = 0u64;
    for (index, stored) in held.iter().enumerate() {
        let bytes = chunks[index].len() as u64;
        manifest.segments.push(HandoffSegmentRef {
            index: index as u32,
            offset,
            bytes,
            digest: stored.digest.clone(),
            codec_identity: Some(SegmentCodecIdentity::raw(bytes)),
            meta_json: None,
        });
        offset += bytes;
    }
    manifest.total_bytes = payload.len() as u64;
    manifest.payload_digest = segment_digest(payload);
    store.commit(&manifest).expect("packed commit");
    drop(held);
    manifest
}

fn temp_root(name: &str) -> PathBuf {
    let root = std::env::temp_dir()
        .join("skippy-l3-tests")
        .join(format!("{name}-{}", std::process::id()));
    let _ = fs::remove_dir_all(&root);
    root
}

#[test]
fn roundtrip_assembles_identical_payload() {
    let root = temp_root("roundtrip");
    let store = store(&root, 0);
    let payload: Vec<u8> = (0..100_000u32).map(|value| value as u8).collect();
    let manifest = commit_payload(&store, &payload, 4096);
    let loaded = store
        .load_manifest(&manifest.payload_digest)
        .expect("load manifest");
    assert_eq!(store.assemble(&loaded).expect("assemble"), payload);
}

#[test]
fn packed_roundtrip_uses_one_physical_file_and_survives_reopen() {
    let root = temp_root("packed-roundtrip");
    let payload: Vec<u8> = (0..100_000u32).map(|value| value as u8).collect();
    let manifest = {
        let store = store(&root, 0);
        let manifest = commit_packed_payload(&store, &payload, 4096);
        assert_eq!(fs::read_dir(root.join(PACK_DIR)).unwrap().count(), 1);
        assert_eq!(fs::read_dir(root.join(SEGMENT_DIR)).unwrap().count(), 0);
        let manifest_json = fs::read_to_string(store.manifest_path(&manifest.payload_digest))
            .expect("read portable manifest");
        assert!(!manifest_json.contains("pack_digest"));
        assert_eq!(store.assemble(&manifest).expect("assemble"), payload);
        manifest
    };

    // Direct callers receive a fully reconciled store, including the packed
    // location map needed to read manifests from the previous process.
    let reopened = store(&root, 0);
    let loaded = reopened
        .load_manifest(&manifest.payload_digest)
        .expect("load packed manifest after restart");
    assert_eq!(reopened.assemble(&loaded).expect("assemble"), payload);
}

#[test]
fn corrupt_pack_is_quarantined_and_never_served() {
    let root = temp_root("packed-corruption");
    let store = store(&root, 0);
    let payload: Vec<u8> = (0..32_000u32).map(|value| value as u8).collect();
    let manifest = commit_packed_payload(&store, &payload, 4096);
    let pack = fs::read_dir(root.join(PACK_DIR))
        .unwrap()
        .next()
        .unwrap()
        .unwrap()
        .path();
    let mut bytes = fs::read(&pack).unwrap();
    bytes[0] ^= 0xff;
    fs::write(&pack, bytes).unwrap();

    assert!(store.assemble(&manifest).is_err());
    assert!(!pack.exists());
    assert!(root.join(QUARANTINE_DIR).exists());
}

#[test]
fn uncommitted_pack_is_collected_after_holds_release() {
    let root = temp_root("packed-orphan");
    let store = store(&root, 0);
    let payload = (0..16_000)
        .map(|index| (index / 1024) as u8)
        .collect::<Vec<_>>();
    let chunks = payload.chunks(1024).collect::<Vec<_>>();
    let held = store
        .try_put_segments(&chunks)
        .unwrap()
        .expect("packed put admitted");
    assert_eq!(store.collect_unreferenced_segments().unwrap(), 0);
    drop(held);
    assert_eq!(
        store.collect_unreferenced_segments().unwrap(),
        payload.len() as u64
    );
}

#[test]
fn cached_usage_never_diverges_from_a_full_scan() {
    // The incremental total exists to keep `reserve` off an O(files) scan
    // per segment put. It is only safe while it agrees with the disk, so
    // check it after every kind of mutation the store performs.
    let root = temp_root("usage-drift");
    let store = store(&root, 0);
    let reserved = || store.reserved_inflight.load(Ordering::Acquire);
    let scanned =
        |store: &HandoffSegmentStore| store.rescan_usage_bytes().expect("rescan") + reserved();

    let assert_agrees = |store: &HandoffSegmentStore, stage: &str| {
        let cached = store.managed_usage_bytes().expect("cached usage");
        let truth = scanned(store);
        assert_eq!(cached, truth, "cached usage diverged after {stage}");
    };

    assert_agrees(&store, "open");

    // Segment puts: the one path that adjusts the total incrementally.
    let payload: Vec<u8> = (0..50_000u32).map(|value| value as u8).collect();
    let manifest = commit_payload(&store, &payload, 4096);
    assert_agrees(&store, "put and commit");

    // A prefix link is a new file under the index tree.
    store
        .link_prefix("namespace", 2, "prefix-key", &manifest.payload_digest)
        .expect("link prefix");
    assert_agrees(&store, "link_prefix");

    // A hit touches metadata only.
    let _ = store.manifest_for_prefix("namespace", 2, "prefix-key");
    assert_agrees(&store, "prefix hit");

    // Bulk removal.
    store.clear().expect("clear");
    assert_agrees(&store, "clear");

    let _ = fs::remove_dir_all(&root);
}

#[test]
fn puts_are_idempotent_and_deduplicated() {
    let root = temp_root("idempotent");
    let store = store(&root, 0);
    let first = store.put_segment(b"same bytes").expect("first put");
    let first_digest = first.digest.clone();
    let second = store.put_segment(b"same bytes").expect("second put");
    let second_digest = second.digest.clone();
    assert_eq!(first_digest, second_digest);
    assert!(first.put.new);
    assert!(!second.put.new);
    assert_eq!(store.segment_footprint_bytes().expect("footprint"), 10);
    drop(first);
    assert_eq!(
        store.collect_unreferenced_segments().unwrap(),
        0,
        "one writer released a segment still held by another writer"
    );
    drop(second);
    assert_eq!(store.collect_unreferenced_segments().unwrap(), 10);
}

#[test]
fn commit_rejects_missing_segments_and_bad_tiling() {
    let root = temp_root("completeness");
    let store = store(&root, 0);
    let payload = vec![7u8; 10_000];
    let (mut manifest, _held) = manifest_for(&store, &payload, 4096);

    let mut missing = manifest.clone();
    missing.segments[1].digest = segment_digest(b"never stored");
    assert!(store.commit(&missing).is_err());

    manifest.segments[2].offset += 1;
    assert!(store.commit(&manifest).is_err());
}

#[test]
fn corrupted_segment_fails_verification_on_read() {
    let root = temp_root("corruption");
    let store = store(&root, 0);
    let payload = vec![42u8; 8192];
    let manifest = commit_payload(&store, &payload, 4096);

    let victim = store.segment_path(&manifest.segments[0].digest);
    let mut bytes = fs::read(&victim).expect("read segment file");
    bytes[0] ^= 0xFF;
    fs::write(&victim, bytes).expect("corrupt segment file");

    assert!(store.assemble(&manifest).is_err());
}

#[test]
fn budget_evicts_the_least_recently_used_manifest() {
    let root = temp_root("budget");
    // Budget fits one payload but not two.
    let store = store(&root, 12_000);
    let old_payload = vec![1u8; 8_000];
    let new_payload = vec![2u8; 8_000];
    let old_manifest = commit_payload(&store, &old_payload, 4096);
    // Ensure a later mtime for the second manifest.
    std::thread::sleep(std::time::Duration::from_millis(20));
    let new_manifest = commit_payload(&store, &new_payload, 4096);

    let manifests = store.list_manifests().expect("list");
    assert!(
        !manifests.contains(&old_manifest.payload_digest),
        "the older entry survived eviction: {manifests:?}"
    );
    assert_eq!(manifests, vec![new_manifest.payload_digest.clone()]);
    assert!(store.assemble(&new_manifest).is_ok());
    assert!(store.segment_footprint_bytes().expect("footprint") <= 12_000);
}

#[test]
fn eviction_follows_last_use_not_last_write() {
    let root = temp_root("lru-by-use");
    // Fits two payloads plus bookkeeping, not three.
    let store = store(&root, 20_000);
    let first = commit_payload(&store, &vec![1u8; 8_000], 4096);
    std::thread::sleep(std::time::Duration::from_millis(20));
    let second = commit_payload(&store, &vec![2u8; 8_000], 4096);

    // The older entry is the one being read, so it is the one that should
    // survive. Under least-recently-written it would be evicted first.
    std::thread::sleep(std::time::Duration::from_millis(20));
    store.touch_manifest(&first.payload_digest);

    std::thread::sleep(std::time::Duration::from_millis(20));
    // A third entry the budget cannot hold: something must go.
    commit_payload(&store, &vec![3u8; 8_000], 4096);

    let manifests = store.list_manifests().expect("list");
    assert!(
        manifests.contains(&first.payload_digest),
        "the recently used entry was evicted: {manifests:?}"
    );
    assert!(
        !manifests.contains(&second.payload_digest),
        "the least recently used entry survived: {manifests:?}"
    );
}

#[test]
fn a_segment_larger_than_the_budget_is_refused() {
    let root = temp_root("oversize-segment");
    let store = store(&root, 4_000);
    let refusal = store
        .try_put_segment(&vec![7u8; 16_000])
        .expect("put")
        .expect_err("a segment larger than the whole budget was stored");
    assert_eq!(refusal, WriteRefusal::SkippedOversize);
    assert_eq!(refusal.reason(), "skipped_oversize");
    assert_eq!(store.segment_footprint_bytes().expect("footprint"), 0);
}

#[test]
fn an_entry_larger_than_a_shrunken_budget_is_refused_at_commit() {
    // A live budget update can make an in-flight entry larger than the cap:
    // it was admissible when its segments were written and is not any more.
    let root = temp_root("oversize-commit");
    let store = store(&root, 0);
    let (manifest, held) = manifest_for(&store, &vec![7u8; 16_000], 4_000);
    store
        .update_limits(StoreLimits::new(8_000, 0))
        .expect("shrink limits");
    let error = store
        .commit(&manifest)
        .expect_err("an entry larger than the budget was committed");
    drop(held);
    assert!(
        format!("{error:#}").contains("skipped_oversize"),
        "refusal did not carry the reason code: {error:#}"
    );
    assert!(
        store.list_manifests().expect("list").is_empty(),
        "the refused entry was left loadable"
    );
}

#[test]
fn managed_usage_counts_more_than_segments() {
    let root = temp_root("usage");
    let store = store(&root, 0);
    let manifest = commit_payload(&store, &vec![5u8; 4096], 4096);
    store.commit(&manifest).expect("commit");
    store
        .link_prefix("namespace", 128, "prefix", &manifest.payload_digest)
        .expect("link prefix");

    let segments = store.segment_footprint_bytes().expect("footprint");
    let managed = store.managed_usage_bytes().expect("usage");
    assert!(
        managed > segments,
        "managed usage {managed} ignored manifests and index files (segments {segments})"
    );
}

#[test]
fn prefix_links_obey_the_hard_budget_before_creating_the_index_tree() {
    let root = temp_root("prefix-budget");
    let store = store(&root, 0);
    let manifest = commit_payload(&store, &vec![5u8; 4096], 4096);
    let pin = store.pin(&manifest.payload_digest);
    let used = store.managed_usage_bytes().expect("usage before link");
    store
        .update_limits(StoreLimits::new(used, 0))
        .expect("set exact hard cap");

    let error = store
        .link_prefix("namespace", 128, "prefix", &manifest.payload_digest)
        .expect_err("prefix link exceeded the hard budget");
    assert!(
        format!("{error:#}").contains("insufficient_space"),
        "unexpected refusal: {error:#}"
    );
    assert!(
        !store.namespace_dir("namespace").exists(),
        "a refused prefix link created index directories"
    );
    assert_eq!(store.managed_usage_bytes().expect("usage after link"), used);
    drop(pin);
}

#[test]
fn atomic_publish_removes_temporary_file_after_rename_failure() {
    let root = temp_root("atomic-cleanup");
    fs::create_dir_all(&root).expect("create root");
    let destination = root.join("destination");
    fs::create_dir(&destination).expect("create blocking directory");

    write_atomically(&destination, b"partial bytes")
        .expect_err("publishing a file over a directory succeeded");

    let leftovers: Vec<_> = fs::read_dir(&root)
        .expect("read root")
        .filter_map(Result::ok)
        .filter(|entry| entry.file_name().to_string_lossy().starts_with(".tmp-"))
        .collect();
    assert!(
        leftovers.is_empty(),
        "temporary files survived: {leftovers:?}"
    );
}

#[test]
fn a_pinned_manifest_outranks_a_new_write() {
    // Under pressure the store refuses the incoming write rather than
    // pulling state out from under an operation still using it. The new
    // entry is a miss; the pinned one stays loadable.
    let root = temp_root("pinned");
    let store = store(&root, 12_000);
    let pinned = commit_payload(&store, &vec![1u8; 8_000], 4096);
    store.commit(&pinned).expect("commit pinned");
    let guard = store.pin(&pinned.payload_digest);

    std::thread::sleep(std::time::Duration::from_millis(20));
    let refusal = store
        .try_put_segment(&vec![2u8; 8_000])
        .expect("put")
        .expect_err("the pinned entry was evicted to admit a new write");
    assert_eq!(refusal, WriteRefusal::InsufficientSpace);

    let manifests = store.list_manifests().expect("list");
    assert!(
        manifests.contains(&pinned.payload_digest),
        "a pinned manifest was evicted: {manifests:?}"
    );

    // Once nothing is using it, the same write is admitted.
    drop(guard);
    store
        .try_put_segment(&vec![2u8; 8_000])
        .expect("put")
        .expect("the write stayed refused after the pin was released");
}

#[test]
fn the_free_space_reserve_refuses_writes() {
    let root = temp_root("reserve");
    // A reserve no filesystem can satisfy, rather than one derived from
    // live free space: another test freeing a few MiB mid-run must not
    // decide whether this one passes.
    let store = HandoffSegmentStore::open_with_limits(&root, StoreLimits::new(0, u64::MAX))
        .expect("open store");
    let refusal = store
        .try_put_segment(b"bytes that do not fit the reserve")
        .expect("put")
        .expect_err("write was admitted below the reserve");
    assert_eq!(refusal, WriteRefusal::ReadOnlyLowSpace);
    assert_eq!(refusal.reason(), "read_only_low_space");
}

#[test]
fn reservations_are_released_after_the_write() {
    let root = temp_root("reservation");
    let store = store(&root, 1_000_000);
    store.put_segment(b"some bytes").expect("put");
    assert_eq!(
        store.usage().expect("usage").reserved_inflight_bytes,
        0,
        "a completed write left capacity reserved"
    );
}

#[test]
fn clear_removes_every_unpinned_entry() {
    let root = temp_root("clear");
    let store = store(&root, 0);
    let linked = commit_payload(&store, &vec![1u8; 4096], 4096);
    store
        .link_prefix("namespace", 128, "prefix", &linked.payload_digest)
        .unwrap();
    commit_payload(&store, &vec![2u8; 4096], 4096);

    let freed = store.clear().expect("clear");
    assert!(freed > 0, "clear freed nothing");
    assert!(store.list_manifests().expect("list").is_empty());
    assert_eq!(store.segment_footprint_bytes().expect("footprint"), 0);
    assert!(
        store
            .recorded_prefix_lengths("namespace")
            .unwrap()
            .is_empty(),
        "clear left a dangling prefix link"
    );
}

#[test]
fn prune_frees_down_to_the_target() {
    let root = temp_root("prune");
    let store = store(&root, 0);
    for fill in 1u8..=3 {
        let manifest = commit_payload(&store, &vec![fill; 8_000], 4096);
        store.commit(&manifest).expect("commit");
        std::thread::sleep(std::time::Duration::from_millis(20));
    }
    let before = store.managed_usage_bytes().expect("usage");
    store.prune_to(before / 2).expect("prune");
    let after = store.managed_usage_bytes().expect("usage");
    assert!(after < before, "prune freed nothing ({before} -> {after})");
}

#[test]
fn live_limit_update_changes_the_pair_and_prunes_inactive_entries() {
    let root = temp_root("live-limits");
    let store = store(&root, 1_000_000);
    for fill in 1u8..=3 {
        let manifest = commit_payload(&store, &vec![fill; 8_000], 4096);
        store.commit(&manifest).expect("commit");
    }
    let before = store.managed_usage_bytes().expect("usage");
    let next = StoreLimits::new(before / 2, 4096);
    let previous = store.update_limits(next).expect("update limits");
    assert_eq!(previous, StoreLimits::new(1_000_000, 0));
    assert_eq!(store.limits(), next);
    assert!(
        store.managed_usage_bytes().expect("usage after") <= next.budget_bytes,
        "live shrink did not prune to the new cap"
    );
}

#[test]
fn a_corrupt_segment_is_quarantined_not_left_in_place() {
    let root = temp_root("quarantine");
    let store = store(&root, 0);
    let digest = store.put_segment(b"segment bytes").expect("put").digest;
    fs::write(
        root.join("segments").join(format!("{digest}.seg")),
        b"tampered",
    )
    .expect("tamper with the segment");

    let error = store
        .read_segment(&digest)
        .expect_err("a tampered segment was served");
    assert!(
        format!("{error:#}").contains("quarantined"),
        "corrupt segment was not quarantined: {error:#}"
    );
    assert!(
        !store.has_segment(&digest),
        "the corrupt segment is still in the managed tree"
    );
    assert!(
        root.join("quarantine").exists(),
        "nothing was moved to quarantine"
    );
}

/// Not a pass/fail assertion: a stopwatch on the cost that smaller windows
/// buy. Eviction parses every manifest to build its reference map, and a
/// 64-row window turns a 19K-token entry into ~9.5k segment refs. Run with
/// `cargo test -p skippy-cache --lib eviction_cost -- --ignored --nocapture`.
#[test]
#[ignore = "measurement, not a check; takes tens of seconds"]
fn eviction_cost_at_realistic_segment_counts() {
    const SEGMENTS_PER_MANIFEST: usize = 9_504; // 16 layers x 2 x ceil(19000/64)
    const MANIFESTS: usize = 20;
    let root = temp_root("eviction-cost");
    let store = store(&root, 0);

    // One physical segment shared by every ref: this measures manifest
    // parsing and reference mapping, not filesystem write throughput.
    let bytes = vec![7u8; 65_536];
    let digest = store.put_segment(&bytes).expect("put").digest;
    let build = std::time::Instant::now();
    for manifest_index in 0..MANIFESTS {
        let mut manifest = HandoffManifest::new("blake3:cost".to_string(), "full-state".into());
        for index in 0..SEGMENTS_PER_MANIFEST {
            manifest.segments.push(HandoffSegmentRef {
                index: index as u32,
                offset: (index * bytes.len()) as u64,
                bytes: bytes.len() as u64,
                digest: digest.clone(),
                codec_identity: Some(SegmentCodecIdentity::raw(bytes.len() as u64)),
                meta_json: Some(format!("k:{}:0:{}", index % 32, index / 32)),
            });
        }
        manifest.total_bytes = (SEGMENTS_PER_MANIFEST * bytes.len()) as u64;
        manifest.payload_digest = format!("blake3:manifest-{manifest_index}");
        store.commit(&manifest).expect("commit");
    }
    let build_ms = build.elapsed().as_millis();

    let manifest_bytes = directory_bytes(&root.join(MANIFEST_DIR)).expect("manifest bytes");
    let usage = store.managed_usage_bytes().expect("usage");
    let evict = std::time::Instant::now();
    store.enforce_budget_to(usage / 2).expect("enforce");
    let evict_ms = evict.elapsed().as_millis();

    println!(
        "eviction cost: {MANIFESTS} manifests x {SEGMENTS_PER_MANIFEST} refs, \
         manifest bytes {manifest_bytes} ({} KiB each), build {build_ms} ms, \
         enforce_budget {evict_ms} ms",
        manifest_bytes / MANIFESTS as u64 / 1024
    );
    let _ = fs::remove_dir_all(&root);
}

#[test]
fn eviction_leaves_headroom_so_a_full_cache_is_not_repriced_per_commit() {
    let root = temp_root("low-water");
    let store = store(&root, 40_000);
    let mut eviction_triggered = false;
    for fill in 1u8..=16 {
        let manifest = commit_payload(&store, &vec![fill; 8_000], 4096);
        store.commit(&manifest).expect("commit");
        if store.usage().unwrap().evicted_manifests > 0 {
            eviction_triggered = true;
            break;
        }
        std::thread::sleep(std::time::Duration::from_millis(5));
    }
    assert!(eviction_triggered, "fixture never crossed the budget");
    let usage = store.managed_usage_bytes().expect("usage");
    assert!(
        usage < 40_000,
        "eviction left no headroom below the cap: {usage}"
    );
    assert_eq!(
        store.enforce_budget().expect("second pass"),
        0,
        "a store already under the cap must not pay for another pass"
    );
}

#[test]
fn unreferenced_segments_are_collected() {
    let root = temp_root("gc");
    let store = store(&root, 0);
    store.put_segment(b"orphan bytes").expect("orphan put");
    let payload = vec![9u8; 4096];
    let manifest = commit_payload(&store, &payload, 4096);

    let freed = store.collect_unreferenced_segments().expect("collect");
    assert_eq!(freed, 12);
    assert!(store.assemble(&manifest).is_ok());
}

#[test]
fn manifest_stamps_explicit_raw_codec_and_round_trips() {
    let root = temp_root("codec-raw-roundtrip");
    let store = store(&root, 0);
    let payload: Vec<u8> = (0..50_000u32).map(|value| value as u8).collect();
    let manifest = commit_payload(&store, &payload, 4096);
    assert_eq!(manifest.codec, Some(PayloadCodec::raw()));

    // The codec identity is written explicitly, not inferred at read time.
    let manifest_json = fs::read_to_string(store.manifest_path(&manifest.payload_digest))
        .expect("read manifest json");
    let value: serde_json::Value =
        serde_json::from_str(&manifest_json).expect("parse manifest json");
    assert_eq!(value["codec"]["name"], CODEC_RAW);
    assert_eq!(value["codec"]["version"], CODEC_RAW_VERSION);

    let loaded = store
        .load_manifest(&manifest.payload_digest)
        .expect("load manifest");
    assert_eq!(loaded.codec, Some(PayloadCodec::raw()));
    assert_eq!(store.assemble(&loaded).expect("assemble"), payload);
}

#[test]
fn legacy_manifest_without_codec_field_reads_and_assembles_as_raw() {
    let root = temp_root("codec-legacy-read");
    let store = store(&root, 0);
    let payload: Vec<u8> = (0..40_000u32).map(|value| value as u8).collect();
    let manifest = commit_payload(&store, &payload, 4096);

    // Rewrite the on-disk manifest as an older build wrote it: the legacy
    // format version and no codec field.
    let path = store.manifest_path(&manifest.payload_digest);
    let mut value: serde_json::Value =
        serde_json::from_slice(&fs::read(&path).expect("read manifest")).expect("parse manifest");
    {
        let object = value.as_object_mut().expect("manifest object");
        object.insert(
            "version".to_string(),
            serde_json::json!(LEGACY_MANIFEST_VERSION),
        );
        object.remove("codec");
    }
    assert!(value.get("codec").is_none(), "legacy manifest has no codec");
    fs::write(&path, serde_json::to_vec(&value).expect("serialize legacy"))
        .expect("write legacy manifest");

    let loaded = store
        .load_manifest(&manifest.payload_digest)
        .expect("load legacy manifest");
    assert_eq!(
        loaded.codec,
        Some(PayloadCodec::raw()),
        "a manifest without a codec field is the legacy raw format"
    );
    assert_eq!(store.assemble(&loaded).expect("assemble legacy"), payload);
}

#[test]
fn unknown_codec_is_refused_at_commit_and_leaves_no_manifest() {
    let root = temp_root("codec-unknown-commit");
    let store = store(&root, 0);
    let payload = vec![7u8; 8192];
    let (mut manifest, held) = manifest_for(&store, &payload, 4096);
    manifest.codec = Some(PayloadCodec {
        name: "zstd".to_string(),
        version: 1,
    });

    let error = store
        .commit(&manifest)
        .expect_err("unknown codec must not commit");
    assert!(
        error.to_string().contains("codec"),
        "commit error should name the codec: {error}"
    );
    drop(held);

    // Fallback contract: nothing unassemblable was persisted, so a later
    // restore is a clean miss rather than a broken entry.
    assert!(
        store.load_manifest(&manifest.payload_digest).is_err(),
        "no manifest should exist after a refused unknown-codec commit"
    );
}

#[test]
fn unknown_codec_is_rejected_before_assembly() {
    let root = temp_root("codec-unknown-assemble");
    let store = store(&root, 0);
    let payload = vec![3u8; 8192];
    let manifest = commit_payload(&store, &payload, 4096);
    let mut loaded = store
        .load_manifest(&manifest.payload_digest)
        .expect("load manifest");
    loaded.codec = Some(PayloadCodec {
        name: "lz4".to_string(),
        version: 1,
    });
    let error = store
        .assemble(&loaded)
        .expect_err("unknown codec must not assemble");
    assert!(
        error.to_string().contains("codec"),
        "assemble error should name the codec: {error}"
    );
}

#[test]
fn unknown_raw_codec_version_is_rejected_at_commit_and_assembly() {
    let root = temp_root("codec-unknown-version");
    let store = store(&root, 0);
    let payload = vec![5u8; 8192];

    // Writer side: a future raw version is refused, never migrated.
    let (mut manifest, held) = manifest_for(&store, &payload, 4096);
    manifest.codec = Some(PayloadCodec {
        name: CODEC_RAW.to_string(),
        version: CODEC_RAW_VERSION + 1,
    });
    assert!(
        store.commit(&manifest).is_err(),
        "a future raw codec version must not commit"
    );
    drop(held);

    // Reader side: a valid raw entry re-tagged to a future version is refused.
    let good = commit_payload(&store, &payload, 4096);
    let mut loaded = store
        .load_manifest(&good.payload_digest)
        .expect("load manifest");
    loaded.codec.as_mut().expect("codec present").version = CODEC_RAW_VERSION + 1;
    assert!(
        store.assemble(&loaded).is_err(),
        "a future raw codec version must not assemble"
    );
}

#[test]
fn codec_gate_does_not_mask_payload_corruption() {
    let root = temp_root("codec-corruption");
    let store = store(&root, 0);
    let payload = vec![1u8; 8192];
    let manifest = commit_packed_payload(&store, &payload, 4096);

    // Supported codec, but the underlying bytes are tampered: the codec check
    // passes and digest verification still catches the corruption.
    let loaded = store
        .load_manifest(&manifest.payload_digest)
        .expect("load manifest");
    assert_eq!(loaded.codec, Some(PayloadCodec::raw()));
    let pack = fs::read_dir(root.join(PACK_DIR))
        .expect("read packs")
        .next()
        .expect("one pack")
        .expect("pack entry")
        .path();
    let mut bytes = fs::read(&pack).expect("read pack");
    bytes[0] ^= 0xFF;
    fs::write(&pack, &bytes).expect("corrupt pack");

    assert!(
        store.assemble(&loaded).is_err(),
        "corruption under a supported codec must still fail"
    );
}

/// Overwrite the `codec` object of an on-disk manifest, simulating a
/// future/remote entry this build cannot decode.
fn rewrite_on_disk_codec(store: &HandoffSegmentStore, digest: &str, name: &str, version: u32) {
    let path = store.manifest_path(digest);
    let mut value: serde_json::Value =
        serde_json::from_slice(&fs::read(&path).expect("read manifest")).expect("parse manifest");
    value["codec"] = serde_json::json!({ "name": name, "version": version });
    fs::write(&path, serde_json::to_vec(&value).expect("serialize")).expect("write manifest");
}

#[test]
fn stripping_codec_from_current_version_rejects_but_legacy_v2_reads_as_raw() {
    let root = temp_root("codec-downgrade");
    let store = store(&root, 0);
    let payload = vec![2u8; 8192];
    let manifest = commit_payload(&store, &payload, 4096);
    let path = store.manifest_path(&manifest.payload_digest);
    let original: serde_json::Value =
        serde_json::from_slice(&fs::read(&path).expect("read manifest")).expect("parse manifest");
    // A chain-less record stamps the version-4 layout it is byte-for-byte.
    assert_eq!(
        original["version"],
        serde_json::json!(LEGACY_PER_SEGMENT_IDENTITY_MANIFEST_VERSION)
    );

    // The stored manifest with the codec stripped: reject, never default to
    // raw — the version-4 reader requires the codec just as v5 does.
    let mut stripped = original.clone();
    stripped.as_object_mut().expect("object").remove("codec");
    fs::write(&path, serde_json::to_vec(&stripped).expect("serialize")).expect("write stripped");
    assert!(
        store.load_manifest(&manifest.payload_digest).is_err(),
        "a current-version manifest with codec removed must be rejected"
    );

    // A genuine legacy v2 manifest without a codec still reads/assembles as raw.
    let mut legacy = original;
    {
        let object = legacy.as_object_mut().expect("object");
        object.insert(
            "version".to_string(),
            serde_json::json!(LEGACY_MANIFEST_VERSION),
        );
        object.remove("codec");
    }
    fs::write(&path, serde_json::to_vec(&legacy).expect("serialize")).expect("write legacy");
    let loaded = store
        .load_manifest(&manifest.payload_digest)
        .expect("legacy v2 load");
    assert_eq!(loaded.codec, Some(PayloadCodec::raw()));
    assert_eq!(store.assemble(&loaded).expect("assemble legacy"), payload);
}

#[test]
fn on_disk_unsupported_codec_fails_direct_load() {
    let root = temp_root("codec-load-reject");
    let store = store(&root, 0);
    let payload = vec![4u8; 8192];
    let manifest = commit_payload(&store, &payload, 4096);
    rewrite_on_disk_codec(&store, &manifest.payload_digest, "zstd", 1);
    let error = store
        .load_manifest(&manifest.payload_digest)
        .expect_err("unsupported codec must not load");
    assert!(
        error.to_string().contains("codec"),
        "load error should name the codec: {error}"
    );
}

#[test]
fn startup_reconciliation_quarantines_unsupported_codec_manifest() {
    let root = temp_root("codec-reconcile");
    let payload = vec![6u8; 8192];
    let digest = {
        let store = store(&root, 0);
        let manifest = commit_packed_payload(&store, &payload, 4096);
        rewrite_on_disk_codec(&store, &manifest.payload_digest, "future", 9);
        manifest.payload_digest
    };

    let reopened =
        HandoffSegmentStore::open_unreconciled_with_limits(&root, StoreLimits::new(0, 0))
            .expect("open unreconciled store");
    let report = reopened.reconcile_startup().expect("reconcile");
    assert_eq!(
        report.quarantined_manifests, 1,
        "an unsupported-codec manifest is not a valid committed entry"
    );
    assert!(
        reopened.load_manifest(&digest).is_err(),
        "the quarantined manifest is gone from the live set"
    );
    assert!(root.join(QUARANTINE_DIR).exists());
}

#[test]
fn future_version_raw_manifest_is_refused_at_commit_and_leaves_no_manifest() {
    let root = temp_root("codec-future-version-commit");
    let store = store(&root, 0);
    let payload = vec![8u8; 8192];
    let (mut manifest, held) = manifest_for(&store, &payload, 4096);
    // A supported (raw) codec but an unknown future version: commit must refuse
    // it, or it would persist a manifest load_manifest immediately rejects.
    manifest.version = MANIFEST_VERSION + 1;
    let error = store
        .commit(&manifest)
        .expect_err("a future manifest version must not commit");
    assert!(
        error.to_string().contains("version"),
        "commit error should name the version: {error}"
    );
    drop(held);
    assert!(
        store.load_manifest(&manifest.payload_digest).is_err(),
        "no manifest should exist after a refused future-version commit"
    );
}

#[test]
fn future_version_raw_manifest_is_refused_before_assembly() {
    let root = temp_root("codec-future-version-assemble");
    let store = store(&root, 0);
    let payload = vec![9u8; 8192];
    let manifest = commit_payload(&store, &payload, 4096);
    let mut loaded = store
        .load_manifest(&manifest.payload_digest)
        .expect("load manifest");
    loaded.version = MANIFEST_VERSION + 1;
    let error = store
        .assemble(&loaded)
        .expect_err("a future manifest version must not assemble");
    assert!(
        error.to_string().contains("version"),
        "assemble error should name the version: {error}"
    );
}

/// Rewrites the on-disk manifest as a v3 build wrote it: payload-level
/// codec identity only, no per-segment identity.
fn rewrite_on_disk_as_v3(store: &HandoffSegmentStore, digest: &str) {
    let path = store.manifest_path(digest);
    let mut value: serde_json::Value =
        serde_json::from_slice(&fs::read(&path).expect("read manifest")).expect("parse manifest");
    let object = value.as_object_mut().expect("manifest object");
    object.insert(
        "version".to_string(),
        serde_json::json!(LEGACY_PAYLOAD_CODEC_MANIFEST_VERSION),
    );
    for segment in object
        .get_mut("segments")
        .expect("segments")
        .as_array_mut()
        .expect("segment array")
    {
        segment
            .as_object_mut()
            .expect("segment object")
            .remove("codec_identity");
    }
    fs::write(&path, serde_json::to_vec(&value).expect("serialize")).expect("write v3 manifest");
}

#[test]
fn a_chain_less_manifest_stamps_per_segment_identity_and_round_trips() {
    let root = temp_root("codec-v5-roundtrip");
    let store = store(&root, 0);
    let payload: Vec<u8> = (0..50_000u32).map(|value| value as u8).collect();
    let manifest = commit_payload(&store, &payload, 4096);
    assert_eq!(
        manifest.version,
        LEGACY_PER_SEGMENT_IDENTITY_MANIFEST_VERSION
    );
    assert!(
        manifest.segments.iter().all(|segment| segment.codec_identity
            == Some(SegmentCodecIdentity::raw(segment.bytes))),
        "every segment carries its raw identity"
    );

    // The identity is written explicitly per segment, not inferred at read.
    let manifest_json = fs::read_to_string(store.manifest_path(&manifest.payload_digest))
        .expect("read manifest json");
    let value: serde_json::Value =
        serde_json::from_str(&manifest_json).expect("parse manifest json");
    for segment in value["segments"].as_array().expect("segment array") {
        assert_eq!(segment["codec_identity"]["name"], CODEC_RAW);
        assert_eq!(segment["codec_identity"]["version"], CODEC_RAW_VERSION);
        assert_eq!(segment["codec_identity"]["class"], "exact");
        assert_eq!(segment["codec_identity"]["decoded_len"], segment["bytes"]);
        assert!(
            segment["codec_identity"]
                .get("calibration_digest")
                .is_none()
        );
    }

    let loaded = store
        .load_manifest(&manifest.payload_digest)
        .expect("load manifest");
    assert_eq!(store.assemble(&loaded).expect("assemble"), payload);
}

#[test]
fn v3_manifest_reads_and_assembles_through_payload_codec() {
    let root = temp_root("codec-v3-read");
    let store = store(&root, 0);
    let payload = vec![11u8; 8192];
    let manifest = commit_payload(&store, &payload, 4096);
    rewrite_on_disk_as_v3(&store, &manifest.payload_digest);

    let loaded = store
        .load_manifest(&manifest.payload_digest)
        .expect("load v3 manifest");
    assert_eq!(
        loaded.version, LEGACY_PAYLOAD_CODEC_MANIFEST_VERSION,
        "v3 stays v3: identity is normalized per segment, not rewritten"
    );
    assert!(
        loaded
            .segments
            .iter()
            .all(|segment| segment.codec_identity.is_none()),
        "v3 segments carry no per-segment identity"
    );
    assert_eq!(store.assemble(&loaded).expect("assemble v3"), payload);
}

#[test]
fn stripping_identity_from_a_v5_segment_rejects_everywhere() {
    let root = temp_root("codec-v5-stripped");
    let store = store(&root, 0);
    let payload = vec![12u8; 8192];
    let manifest = commit_payload(&store, &payload, 4096);
    let path = store.manifest_path(&manifest.payload_digest);
    let mut original: serde_json::Value =
        serde_json::from_slice(&fs::read(&path).expect("read manifest")).expect("parse manifest");
    // The chain-less store stamps version 4 on disk; force the current
    // version here so the test exercises the v5 arm itself.
    original
        .as_object_mut()
        .expect("object")
        .insert("version".to_string(), serde_json::json!(MANIFEST_VERSION));
    assert_eq!(original["version"], MANIFEST_VERSION);

    // On-disk: a v5 manifest with one segment's identity stripped must never
    // load — it cannot fall back to the payload codec or to raw.
    let mut stripped = original.clone();
    stripped["segments"][1]
        .as_object_mut()
        .expect("segment object")
        .remove("codec_identity");
    fs::write(&path, serde_json::to_vec(&stripped).expect("serialize")).expect("write stripped");
    let error = store
        .load_manifest(&manifest.payload_digest)
        .expect_err("a stripped v5 segment identity must not load");
    assert!(
        error.to_string().contains("per-segment codec identity"),
        "load error should name the missing per-segment identity: {error}"
    );

    // In-memory: the same shape must not commit (nothing unassemblable is
    // ever persisted) and must not assemble (an unloadable entry is a miss).
    let mut memory = manifest.clone();
    memory.segments[0].codec_identity = None;
    assert!(
        store.commit(&memory).is_err(),
        "a v5 commit with a stripped segment identity must be refused"
    );
    assert!(
        store.assemble(&memory).is_err(),
        "a v5 assembly with a stripped segment identity must be refused"
    );

    // Restore the on-disk manifest and strip ALL identities: still rejected,
    // proving no aggregate fallback to the payload codec exists.
    fs::write(&path, serde_json::to_vec(&original).expect("serialize")).expect("write original");
    let mut all_stripped: serde_json::Value =
        serde_json::from_slice(&fs::read(&path).expect("read manifest")).expect("parse");
    for segment in all_stripped["segments"]
        .as_array_mut()
        .expect("segment array")
    {
        segment
            .as_object_mut()
            .expect("segment object")
            .remove("codec_identity");
    }
    fs::write(&path, serde_json::to_vec(&all_stripped).expect("serialize"))
        .expect("write all-stripped");
    assert!(
        store.load_manifest(&manifest.payload_digest).is_err(),
        "stripping every v5 segment identity must not enable a payload-codec fallback"
    );
}

#[test]
fn v5_rejects_unsupported_segment_codecs_naming_the_segment() {
    let root = temp_root("codec-v5-unsupported");
    let store = store(&root, 0);
    let payload = vec![13u8; 8192];
    let manifest = commit_payload(&store, &payload, 4096);

    // In-memory: a single lossy-coded segment makes the whole manifest
    // unassemblable here, and the refusal names the offending segment.
    let mut tampered = manifest.clone();
    tampered.segments[0].codec_identity = Some(SegmentCodecIdentity {
        name: "cachegen".to_string(),
        version: 1,
        class: CodecClass::Lossy,
        decoded_len: tampered.segments[0].bytes,
        calibration_digest: Some("blake3:calibration".to_string()),
    });
    let error = store
        .commit(&tampered)
        .expect_err("an unsupported segment codec must not commit");
    let message = error.to_string();
    assert!(
        message.contains("segment 0") && message.contains("cachegen"),
        "commit error should name the segment and codec: {message}"
    );
    drop(store);

    // On-disk: the same shape cannot load on a fresh store. Tamper only the
    // segment's identity (payload codec stays raw) so the per-segment gate,
    // not the payload gate, is what rejects it.
    let reopened = HandoffSegmentStore::open(&root, 0).expect("reopen store");
    let path = reopened.manifest_path(&manifest.payload_digest);
    let mut value: serde_json::Value =
        serde_json::from_slice(&fs::read(&path).expect("read manifest")).expect("parse manifest");
    value["segments"][0]["codec_identity"] = serde_json::json!({
        "name": "cachegen",
        "version": 1,
        "class": "lossy",
        "decoded_len": manifest.segments[0].bytes,
        "calibration_digest": "blake3:calibration",
    });
    fs::write(&path, serde_json::to_vec(&value).expect("serialize")).expect("write tampered");
    let error = reopened
        .load_manifest(&manifest.payload_digest)
        .expect_err("an on-disk unsupported segment codec must not load");
    assert!(
        error.to_string().contains("segment"),
        "load error should name the segment: {error}"
    );
}

#[test]
fn v5_rejects_unknown_native_kv_version_before_assembly() {
    let root = temp_root("codec-v5-native-future");
    let store = store(&root, 0);
    let payload = vec![15u8; 8192];
    let manifest = commit_payload(&store, &payload, 4096);
    let mut future = manifest.clone();
    future.payload_kind = "kv-recurrent".to_string();
    future.kv_bytes = future.total_bytes;
    future.kv_desc_json = Some("{\"runtime\":\"native\"}".to_string());
    for segment in &mut future.segments {
        let mut identity = SegmentCodecIdentity::native_kv_page(segment.bytes);
        identity.version = CODEC_NATIVE_KV_PAGE_VERSION + 1;
        segment.codec_identity = Some(identity);
    }

    let error = store
        .assemble(&future)
        .expect_err("a future native KV representation must not assemble");
    let message = error.to_string();
    assert!(
        message.contains(CODEC_NATIVE_KV_PAGE) && message.contains("unsupported codec"),
        "error should name the unsupported native representation: {message}"
    );
    assert!(
        store.commit(&future).is_err(),
        "a future native KV representation must not commit"
    );
}

#[test]
fn v5_native_kv_segments_must_tile_exactly_to_the_kv_boundary() {
    let root = temp_root("codec-v5-native-boundary");
    let store = store(&root, 0);
    let payload = vec![16u8; 8192];
    let manifest = commit_payload(&store, &payload, 4096);
    let mut mixed = manifest.clone();
    mixed.payload_kind = "kv-recurrent".to_string();
    mixed.kv_bytes = 4096;
    mixed.recurrent_bytes = 4096;
    mixed.kv_desc_json = Some("{\"runtime\":\"native\"}".to_string());
    mixed.segments[0].codec_identity = Some(SegmentCodecIdentity::native_kv_page(4096));
    assert_eq!(
        store.assemble(&mixed).expect("valid mixed manifest"),
        payload
    );

    let mut crossing = mixed.clone();
    crossing.kv_bytes = 5000;
    crossing.recurrent_bytes = 3192;
    let error = store
        .assemble(&crossing)
        .expect_err("a segment crossing the KV boundary must not assemble");
    assert!(error.to_string().contains("crosses the native KV boundary"));

    let mut native_auxiliary = mixed;
    native_auxiliary.segments[1].codec_identity = Some(SegmentCodecIdentity::native_kv_page(4096));
    let error = store
        .assemble(&native_auxiliary)
        .expect_err("auxiliary bytes cannot claim the native KV representation");
    assert!(error.to_string().contains("representation disagrees"));
}

#[test]
fn v5_segment_identity_length_mismatch_is_refused() {
    let root = temp_root("codec-v5-length");
    let store = store(&root, 0);
    let payload = vec![14u8; 8192];
    let manifest = commit_payload(&store, &payload, 4096);

    // An exact identity whose decoded_len disagrees with the stored bytes is
    // corruption, not a hint: refuse before any segment is read.
    let mut tampered = manifest.clone();
    let bytes = tampered.segments[0].bytes;
    tampered.segments[0].codec_identity = Some(SegmentCodecIdentity::raw(bytes + 1));
    assert!(
        store.assemble(&tampered).is_err(),
        "an exact identity with a decoded_len mismatch must not assemble"
    );
    assert!(
        store.commit(&tampered).is_err(),
        "an exact identity with a decoded_len mismatch must not commit"
    );
}

#[test]
fn gc_aborts_when_a_manifest_is_unreadable() {
    let root = temp_root("gc-corrupt-manifest");
    let store = store(&root, 0);
    let manifest = commit_payload(&store, b"referenced bytes", 4096);
    let segment = store.segment_path(&manifest.segments[0].digest);
    fs::write(store.manifest_path(&manifest.payload_digest), b"not json")
        .expect("corrupt manifest");

    assert!(store.collect_unreferenced_segments().is_err());
    assert!(
        segment.is_file(),
        "GC deleted state behind an unreadable manifest"
    );
}

#[test]
fn gc_ignores_atomic_publish_temporary_files() {
    let root = temp_root("gc-temp-file");
    let store = store(&root, 0);
    let temporary = root.join(SEGMENT_DIR).join(".tmp-test-writer");
    fs::write(&temporary, b"in flight").expect("write temporary file");

    assert_eq!(store.collect_unreferenced_segments().expect("collect"), 0);
    assert!(
        temporary.is_file(),
        "GC removed an in-flight temporary file"
    );
}

#[derive(Debug)]
struct LargestPayloadFirstRanker;

impl L3EvictionRanker for LargestPayloadFirstRanker {
    fn rank_victims(&self, candidates: &mut [L3EvictionCandidate]) {
        candidates.sort_by(|left, right| {
            right
                .payload_bytes
                .cmp(&left.payload_bytes)
                .then_with(|| left.recency_rank.cmp(&right.recency_rank))
        });
    }
}

#[test]
fn custom_eviction_ranker_overrides_lru_while_skipping_pinned_manifests() {
    let root = temp_root("custom-eviction-ranker");
    let store = store(&root, 0).with_eviction_ranker(Arc::new(LargestPayloadFirstRanker));

    // Oldest is smallest; middle is largest (pinned); newest unpinned is larger than oldest.
    let oldest_small = commit_payload(&store, &vec![1u8; 4_096], 4096);
    std::thread::sleep(std::time::Duration::from_millis(20));
    let pinned_largest = commit_payload(&store, &vec![2u8; 16_384], 4096);
    std::thread::sleep(std::time::Duration::from_millis(20));
    let newer_medium = commit_payload(&store, &vec![3u8; 8_192], 4096);

    let _pin = store.pin(&pinned_largest.payload_digest);
    let usage_before = store.managed_usage_bytes().expect("usage before");
    let freed = store
        .enforce_budget_to(usage_before.saturating_sub(4_096))
        .expect("enforce budget");
    assert!(freed > 0);

    let remaining = store.list_manifests().expect("list manifests");
    assert!(
        remaining.contains(&pinned_largest.payload_digest),
        "pinned manifest must survive regardless of ranker: {remaining:?}"
    );
    assert!(
        remaining.contains(&oldest_small.payload_digest),
        "oldest small entry should survive when ranker targets larger unpinned entry: {remaining:?}"
    );
    assert!(
        !remaining.contains(&newer_medium.payload_digest),
        "ranker should evict newer medium entry before oldest small entry: {remaining:?}"
    );
}

#[derive(Debug)]
struct CorruptingRanker {
    pinned_digest: String,
}

impl L3EvictionRanker for CorruptingRanker {
    fn rank_victims(&self, candidates: &mut [L3EvictionCandidate]) {
        for (idx, candidate) in candidates.iter_mut().enumerate() {
            candidate.payload_digest = if idx == 0 {
                self.pinned_digest.clone()
            } else {
                "nonexistent-digest".to_string()
            };
        }
    }
}

#[test]
fn faulty_eviction_ranker_falls_back_to_lru_and_preserves_pinned_manifests() {
    let root = temp_root("faulty-eviction-ranker");
    let base_store = store(&root, 0);
    let oldest = commit_payload(&base_store, &vec![11u8; 8_192], 4096);
    std::thread::sleep(std::time::Duration::from_millis(20));
    let pinned = commit_payload(&base_store, &vec![22u8; 8_192], 4096);
    std::thread::sleep(std::time::Duration::from_millis(20));
    let newest = commit_payload(&base_store, &vec![33u8; 8_192], 4096);

    let store = base_store.with_eviction_ranker(Arc::new(CorruptingRanker {
        pinned_digest: pinned.payload_digest.clone(),
    }));
    let _pin = store.pin(&pinned.payload_digest);
    let usage_before = store.managed_usage_bytes().expect("usage before");
    let target = usage_before.saturating_sub(4_096);
    let freed = store.enforce_budget_to(target).expect("enforce budget");
    assert!(freed > 0);
    assert!(
        store.managed_usage_bytes().expect("usage after") <= target,
        "LRU fallback must bring usage within target when custom ranker corrupts digests"
    );

    let remaining = store.list_manifests().expect("list manifests");
    assert!(remaining.contains(&pinned.payload_digest));
    assert!(
        !remaining.contains(&oldest.payload_digest),
        "LRU fallback should evict oldest unpinned manifest first: {remaining:?}"
    );
    assert!(remaining.contains(&newest.payload_digest));
}

/// Bytes with no short period, so equal-sized chunks never dedup.
fn pseudo_random(len: usize, seed: u64) -> Vec<u8> {
    let mut state = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15).wrapping_add(1);
    (0..len)
        .map(|_| {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (state >> 33) as u8
        })
        .collect()
}

/// Objects the store physically holds: loose segments and packs.
fn stored_objects(store: &HandoffSegmentStore) -> usize {
    ["segments", "packs"]
        .iter()
        .map(|directory| {
            fs::read_dir(store.root().join(directory))
                .map(|entries| entries.count())
                .unwrap_or(0)
        })
        .sum()
}

/// A chained child of `parent`: the parent's refs at `inherited` positions
/// copied first, then one new segment per `delta` chunk, keyed by the chain
/// digest over the new segments. Returns the write-side holds with it.
fn chained_child<'store>(
    store: &'store HandoffSegmentStore,
    parent: &HandoffManifest,
    inherited: &[usize],
    delta: &[u8],
    segment_bytes: usize,
) -> (HandoffManifest, Vec<StoredSegment<'store>>) {
    let mut child = parent.clone();
    child.segments = inherited
        .iter()
        .map(|&position| parent.segments[position].clone())
        .collect();
    let mut held = Vec::new();
    for chunk in delta.chunks(segment_bytes) {
        let stored = store.put_segment(chunk).expect("put delta segment");
        child.segments.push(HandoffSegmentRef {
            index: 0,
            offset: 0,
            bytes: chunk.len() as u64,
            digest: stored.digest.clone(),
            codec_identity: Some(SegmentCodecIdentity::raw(chunk.len() as u64)),
            meta_json: None,
        });
        held.push(stored);
    }
    let new_segments = (inherited.len()..child.segments.len())
        .map(|position| position as u32)
        .collect::<Vec<_>>();
    let mut offset = 0u64;
    for (position, segment) in child.segments.iter_mut().enumerate() {
        segment.index = position as u32;
        segment.offset = offset;
        offset += segment.bytes;
    }
    child.total_bytes = offset;
    child.token_count = 200;
    child.payload_digest = chained_payload_digest(
        &parent.payload_digest,
        child.token_count,
        child
            .segments
            .iter()
            .map(|segment| (segment.index, segment.digest.as_str())),
    )
    .expect("chain digest");
    child.chain = Some(HandoffChain {
        parent_payload_digest: parent.payload_digest.clone(),
        parent_token_count: parent.token_count,
        parent_version: parent.version,
        new_segments,
        depth: 1,
    });
    // The chain is what only the chained format defines, as the store's own
    // attach does; a chain-less parent keeps the version-4 layout it stamps.
    child.version = MANIFEST_VERSION;
    (child, held)
}

#[test]
fn manifest_version_pins_the_chained_format_and_its_predecessors() {
    assert_eq!(MANIFEST_VERSION, 5);
    assert_eq!(LEGACY_PER_SEGMENT_IDENTITY_MANIFEST_VERSION, 4);
    assert_eq!(LEGACY_PAYLOAD_CODEC_MANIFEST_VERSION, 3);
    assert_eq!(LEGACY_MANIFEST_VERSION, 2);
    assert!(
        HandoffManifest::new("blake3:state".to_string(), "full-state".to_string())
            .chain
            .is_none(),
        "a fresh manifest is keyed by its assembled bytes until it is chained"
    );
    assert_eq!(
        HandoffManifest::new("blake3:state".to_string(), "full-state".to_string()).version,
        LEGACY_PER_SEGMENT_IDENTITY_MANIFEST_VERSION,
        "a fresh manifest stamps the version-4 layout a released binary validates"
    );
}

#[test]
fn a_chain_less_record_stamps_the_version_a_rollback_validates_and_a_child_stamps_five() {
    // The released binary reads manifests through version 4 and, on open,
    // quarantines what it cannot validate and collects the segments nothing
    // references. A chain-less record is exactly the version-4 layout, so
    // stamping 4 keeps every record that carries its own bytes across a
    // rollback; only a chained child needs the chained format.
    let root = temp_root("rollback-version-stamp");
    let store = store(&root, 0);
    let payload = vec![3u8; 8192];
    let parent = commit_payload(&store, &payload, 4096);
    let path = store.manifest_path(&parent.payload_digest);
    let on_disk: serde_json::Value =
        serde_json::from_slice(&fs::read(&path).expect("read manifest")).expect("parse manifest");
    assert_eq!(
        on_disk["version"],
        serde_json::json!(LEGACY_PER_SEGMENT_IDENTITY_MANIFEST_VERSION)
    );
    let loaded = store
        .load_manifest(&parent.payload_digest)
        .expect("load the version-4 record");
    assert_eq!(store.assemble(&loaded).expect("assemble"), payload);

    // The child records the version it found on its parent and stamps the
    // chained format itself, so extending a version-4 ancestor still works.
    let (child, _held) = chained_child(&store, &loaded, &[], b"delta-bytes", 4096);
    store.commit(&child).expect("commit chained record");
    let child_on_disk: serde_json::Value = serde_json::from_slice(
        &fs::read(store.manifest_path(&child.payload_digest)).expect("read child manifest"),
    )
    .expect("parse child manifest");
    assert_eq!(
        child_on_disk["version"],
        serde_json::json!(MANIFEST_VERSION)
    );
    assert_eq!(
        child_on_disk["chain"]["parent_version"],
        serde_json::json!(LEGACY_PER_SEGMENT_IDENTITY_MANIFEST_VERSION)
    );
    let _ = fs::remove_dir_all(&root);
}

#[test]
fn a_clear_is_not_a_budget_eviction() {
    let root = temp_root("clear-eviction-counter");
    let store = store(&root, 0);
    let manifest = commit_payload(&store, &vec![5u8; 8192], 4096);
    assert_eq!(store.usage().unwrap().evicted_manifests, 0);
    // A removal the budget policy selected counts: telemetry publishes the
    // counter as entries removed to stay within budget.
    store
        .evict_manifest_keys(std::slice::from_ref(&manifest.payload_digest))
        .expect("evict");
    assert_eq!(store.usage().unwrap().evicted_manifests, 1);
    // An operator clear does not: nothing about pool pressure chose the
    // record, and counting it would read as eviction the cache never paid.
    commit_payload(&store, &vec![6u8; 8192], 4096);
    store.clear_model("blake3:test").expect("clear");
    assert_eq!(store.usage().unwrap().evicted_manifests, 1);
    let _ = fs::remove_dir_all(&root);
}

#[test]
fn chained_payload_digest_is_the_domain_parent_count_and_every_segment_ref() {
    let parent = "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef";
    let first = segment_digest(b"first");
    let second = segment_digest(b"second");
    let mut expected = blake3::Hasher::new();
    expected.update(b"skippy-l3-chain-v2");
    expected.update(blake3::Hash::from_hex(parent).unwrap().as_bytes());
    expected.update(&7u64.to_le_bytes());
    for index in 0u32..2 {
        let digest = [first.as_str(), second.as_str()][index as usize];
        expected.update(&index.to_le_bytes());
        expected.update(blake3::Hash::from_hex(digest).unwrap().as_bytes());
    }
    let expected = expected.finalize().to_hex().to_string();
    assert_eq!(
        chained_payload_digest(parent, 7, [(0, first.as_str()), (1, second.as_str())]).unwrap(),
        expected
    );
    assert_ne!(
        chained_payload_digest(parent, 7, [(0, second.as_str()), (1, first.as_str())]).unwrap(),
        expected,
        "segment order is load-bearing"
    );
    assert_ne!(
        chained_payload_digest(parent, 7, [(0, first.as_str()), (1, first.as_str())]).unwrap(),
        expected,
        "an inherited ref's digest is load-bearing"
    );
    assert_ne!(
        chained_payload_digest(parent, 8, [(0, first.as_str()), (1, second.as_str())]).unwrap(),
        expected,
        "the token count is load-bearing"
    );
    assert!(
        chained_payload_digest("not-hex", 7, [(0, first.as_str())]).is_err(),
        "a parent key must be BLAKE3 hex"
    );
}

#[test]
fn chained_record_commits_from_its_new_segments_and_assembles_the_whole_payload() {
    let root = temp_root("chain-commit");
    let store = store(&root, 0);
    let prefix = pseudo_random(8192, 1);
    let parent = commit_payload(&store, &prefix, 4096);
    let delta = pseudo_random(8192, 2);

    let before = stored_objects(&store);
    let (child, held) = chained_child(&store, &parent, &[0, 1], &delta, 4096);
    assert_eq!(child.chain.as_ref().unwrap().new_segments, vec![2, 3]);
    assert_eq!(child.chain_depth(), 1);
    store.commit(&child).expect("commit chained record");
    drop(held);
    assert_eq!(
        stored_objects(&store) - before,
        2,
        "only the delta's segments are new objects"
    );

    let loaded = store
        .load_manifest(&child.payload_digest)
        .expect("load chained record");
    assert_eq!(loaded.version, MANIFEST_VERSION);
    assert_eq!(
        loaded.chain.as_ref().unwrap().parent_payload_digest,
        parent.payload_digest
    );
    assert_eq!(
        loaded.segments[..2]
            .iter()
            .map(|segment| &segment.digest)
            .collect::<Vec<_>>(),
        parent
            .segments
            .iter()
            .map(|segment| &segment.digest)
            .collect::<Vec<_>>(),
        "the parent's refs are inherited in its order"
    );
    let assembled = store.assemble(&loaded).expect("assemble chained record");
    assert_eq!(assembled, [prefix.as_slice(), delta.as_slice()].concat());
    assert_ne!(
        loaded.payload_digest,
        segment_digest(&assembled),
        "a chained record is keyed by its chain, not by its bytes"
    );
}

#[test]
fn chained_record_fails_closed_without_its_parent() {
    let root = temp_root("chain-missing-parent");
    let store = store(&root, 0);
    let prefix = pseudo_random(8192, 1);
    let parent = commit_payload(&store, &prefix, 4096);
    let delta = pseudo_random(8192, 2);
    let (child, held) = chained_child(&store, &parent, &[0, 1], &delta, 4096);
    let evicted = store
        .evict_manifest_keys(std::slice::from_ref(&parent.payload_digest))
        .expect("evict parent");
    assert_eq!(evicted, [parent.payload_digest.as_str()]);
    let error = store
        .commit(&child)
        .expect_err("a chained record whose parent is gone must not commit");
    assert!(
        error
            .to_string()
            .contains("cannot be written without its parent"),
        "{error}"
    );
    assert!(
        store.load_manifest(&child.payload_digest).is_err(),
        "no manifest landed"
    );
    drop(held);
}

#[test]
fn chained_record_fails_closed_when_its_parent_disagrees() {
    let root = temp_root("chain-disagreeing-parent");
    let store = store(&root, 0);
    let prefix = pseudo_random(8192, 1);
    let parent = commit_payload(&store, &prefix, 4096);
    let parent_path = store.manifest_path(&parent.payload_digest);
    let parent_bytes = fs::read(&parent_path).expect("read parent");
    let delta = pseudo_random(8192, 2);
    let (child, held) = chained_child(&store, &parent, &[0, 1], &delta, 4096);

    let mut other: serde_json::Value = serde_json::from_slice(&parent_bytes).unwrap();
    other["state_identity"] = serde_json::json!("blake3:other");
    fs::write(&parent_path, serde_json::to_vec(&other).unwrap()).unwrap();
    let error = store
        .commit(&child)
        .expect_err("a parent under another state identity must not be extended");
    assert!(
        error
            .to_string()
            .contains("another model, state or payload kind"),
        "{error}"
    );
    let mut shorter = child.clone();
    shorter.chain.as_mut().unwrap().parent_token_count += 1;
    let error = store
        .commit(&shorter)
        .expect_err("a parent of another length must not be extended");
    assert!(error.to_string().contains("as 1 tokens"), "{error}");

    // A ref the chain calls inherited must be the parent's, in its order.
    // The swapped child is rekeyed to its own chain digest first, so the key
    // check passes and the parent-order check is what refuses the commit.
    fs::write(&parent_path, &parent_bytes).unwrap();
    let mut swapped = child.clone();
    swapped.segments[0].digest = child.segments[3].digest.clone();
    swapped.payload_digest = chained_payload_digest(
        &parent.payload_digest,
        swapped.token_count,
        swapped
            .segments
            .iter()
            .map(|segment| (segment.index, segment.digest.as_str())),
    )
    .expect("chain digest");
    let error = store
        .commit(&swapped)
        .expect_err("an inherited ref the parent does not hold must not commit");
    assert!(
        error.to_string().contains("does not hold in that order"),
        "{error}"
    );
    store.commit(&child).expect("commit chained record");
    drop(held);
}

#[test]
fn tampered_new_segment_fails_chain_or_digest_verification() {
    let root = temp_root("chain-tamper");
    let store = store(&root, 0);
    let prefix = pseudo_random(8192, 1);
    let parent = commit_payload(&store, &prefix, 4096);
    let delta = pseudo_random(8192, 2);
    let (child, held) = chained_child(&store, &parent, &[0, 1], &delta, 4096);
    store.commit(&child).expect("commit chained record");
    drop(held);
    let child_path = store.manifest_path(&child.payload_digest);
    let child_bytes = fs::read(&child_path).expect("read chained manifest");

    // Bytes that no longer match their ref fail the per-segment digest. A
    // failed verification quarantines the corrupt bytes, so the restore
    // writes a pristine copy back rather than re-reading the victim.
    fs::write(&child_path, &child_bytes).unwrap();
    let victim = store.segment_path(&child.segments[2].digest);
    let pristine = fs::read(&victim).expect("read new segment");
    let mut bytes = pristine.clone();
    bytes[0] ^= 0xFF;
    fs::write(&victim, bytes).expect("corrupt new segment");
    assert!(store.assemble(&child).is_err());
    fs::write(&victim, &pristine).expect("restore new segment");
    assert!(
        store.assemble(&child).is_ok(),
        "the restored record must assemble before the inherited segment is corrupted"
    );

    // An inherited ref is verified the same way, without reading the parent.
    let inherited = child.clone();
    let victim = store.segment_path(&parent.segments[0].digest);
    let mut bytes = fs::read(&victim).expect("read inherited segment");
    bytes[0] ^= 0xFF;
    fs::write(&victim, bytes).expect("corrupt inherited segment");
    assert!(store.assemble(&inherited).is_err());

    // A ref swapped for another stored segment of the same size is still a
    // present, digest-verified segment, but it no longer chains to the key.
    // These cases run last so the assemble cases above see intact bytes.
    let mut swapped: serde_json::Value = serde_json::from_slice(&child_bytes).unwrap();
    swapped["segments"][2]["digest"] = serde_json::json!(parent.segments[1].digest);
    fs::write(&child_path, serde_json::to_vec(&swapped).unwrap()).unwrap();
    let error = store
        .load_manifest(&child.payload_digest)
        .expect_err("a swapped new segment must not load");
    assert!(error.to_string().contains("chains to"), "{error}");

    // An inherited ref swapped for another stored segment breaks the key the
    // same way, before the parent is ever consulted: the key binds every ref.
    fs::write(&child_path, &child_bytes).unwrap();
    let mut swapped: serde_json::Value = serde_json::from_slice(&child_bytes).unwrap();
    swapped["segments"][0]["digest"] = serde_json::json!(child.segments[3].digest);
    fs::write(&child_path, serde_json::to_vec(&swapped).unwrap()).unwrap();
    let error = store
        .load_manifest(&child.payload_digest)
        .expect_err("a swapped inherited ref must not load");
    assert!(error.to_string().contains("chains to"), "{error}");
}

#[test]
fn evicting_either_record_keeps_the_other_loadable() {
    let root = temp_root("chain-evict");
    let store = store(&root, 0);
    let prefix = pseudo_random(8192, 1);
    let parent = commit_payload(&store, &prefix, 4096);
    let delta = pseudo_random(8192, 2);
    let (child, held) = chained_child(&store, &parent, &[0, 1], &delta, 4096);
    store.commit(&child).expect("commit chained record");
    drop(held);
    let whole = [prefix.as_slice(), delta.as_slice()].concat();

    store
        .evict_manifest_keys(std::slice::from_ref(&parent.payload_digest))
        .expect("evict parent");
    assert!(store.load_manifest(&parent.payload_digest).is_err());
    assert_eq!(
        store
            .assemble(
                &store
                    .load_manifest(&child.payload_digest)
                    .expect("child survives")
            )
            .expect("child assembles"),
        whole,
        "a chained record never needs its parent to load"
    );

    let root = temp_root("chain-evict-child");
    let store = HandoffSegmentStore::open(&root, 0).expect("open store");
    let parent = commit_payload(&store, &prefix, 4096);
    let (child, held) = chained_child(&store, &parent, &[0, 1], &delta, 4096);
    store.commit(&child).expect("commit chained record");
    drop(held);
    store
        .evict_manifest_keys(std::slice::from_ref(&child.payload_digest))
        .expect("evict child");
    assert!(store.load_manifest(&child.payload_digest).is_err());
    assert_eq!(
        store
            .assemble(
                &store
                    .load_manifest(&parent.payload_digest)
                    .expect("parent survives")
            )
            .expect("parent assembles"),
        prefix
    );
}

#[test]
fn v4_record_reads_and_assembles_and_a_chain_less_write_stamps_the_same_version() {
    let root = temp_root("codec-v4-read");
    let store = store(&root, 0);
    let payload: Vec<u8> = (0..50_000u32).map(|value| value as u8).collect();
    let (mut manifest, held) = manifest_for(&store, &payload, 4096);
    manifest.version = LEGACY_PER_SEGMENT_IDENTITY_MANIFEST_VERSION;
    store
        .commit(&manifest)
        .expect("a version-4 record stays readable");
    drop(held);
    let loaded = store
        .load_manifest(&manifest.payload_digest)
        .expect("load version-4 record");
    assert_eq!(loaded.version, 4);
    assert!(loaded.chain.is_none());
    assert_eq!(
        store.assemble(&loaded).expect("assemble version-4 record"),
        payload
    );
    // A chain-less record is the version-4 layout, so a fresh write of the
    // same bytes stamps what a released binary validates; only a chained
    // child stamps the chained format.
    let fresh = commit_payload(&store, &payload, 4096);
    assert_eq!(fresh.version, LEGACY_PER_SEGMENT_IDENTITY_MANIFEST_VERSION);
    assert!(fresh.chain.is_none());
}

#[test]
fn v4_native_kv_record_still_loads() {
    let root = temp_root("codec-v4-native-read");
    let store = store(&root, 0);
    let payload = vec![16u8; 8192];
    let (mut manifest, held) = manifest_for(&store, &payload, 4096);
    manifest.version = LEGACY_PER_SEGMENT_IDENTITY_MANIFEST_VERSION;
    manifest.payload_kind = "kv-recurrent".to_string();
    manifest.kv_bytes = 4096;
    manifest.recurrent_bytes = 4096;
    manifest.kv_desc_json = Some("{\"runtime\":\"native\"}".to_string());
    manifest.segments[0].codec_identity = Some(SegmentCodecIdentity::native_kv_page(4096));
    store
        .commit(&manifest)
        .expect("commit version-4 native KV record");
    drop(held);
    let loaded = store
        .load_manifest(&manifest.payload_digest)
        .expect("version-4 native KV record loads");
    assert!(loaded.uses_native_kv_passthrough());
    assert_eq!(store.assemble(&loaded).expect("assemble"), payload);
}

#[test]
fn v4_record_with_a_chain_or_a_stripped_identity_is_rejected() {
    let root = temp_root("codec-v4-chain");
    let store = store(&root, 0);
    let payload = vec![3u8; 4096];
    let parent = commit_payload(&store, &payload, 4096);
    let delta = vec![4u8; 4096];
    let (mut child, held) = chained_child(&store, &parent, &[0], &delta, 4096);
    child.version = LEGACY_PER_SEGMENT_IDENTITY_MANIFEST_VERSION;
    let error = store
        .commit(&child)
        .expect_err("no legacy version carries a chain");
    assert!(error.to_string().contains("carries a chain"), "{error}");
    drop(held);

    let path = store.manifest_path(&parent.payload_digest);
    let original = fs::read(&path).expect("read parent");
    let mut value: serde_json::Value = serde_json::from_slice(&original).unwrap();
    value["version"] = serde_json::json!(LEGACY_PER_SEGMENT_IDENTITY_MANIFEST_VERSION);
    value["chain"] = serde_json::json!({
        "parent_payload_digest": parent.payload_digest,
        "parent_token_count": 0,
        "parent_version": 4,
        "new_segments": [0],
        "depth": 1
    });
    fs::write(&path, serde_json::to_vec(&value).unwrap()).unwrap();
    let error = store
        .load_manifest(&parent.payload_digest)
        .expect_err("a version-4 manifest with a chain must not load");
    assert!(error.to_string().contains("carries a chain"), "{error}");

    value.as_object_mut().unwrap().remove("chain");
    value["segments"][0]
        .as_object_mut()
        .unwrap()
        .remove("codec_identity");
    fs::write(&path, serde_json::to_vec(&value).unwrap()).unwrap();
    let error = store
        .load_manifest(&parent.payload_digest)
        .expect_err("a version-4 manifest with a stripped identity must not load");
    assert!(
        error
            .to_string()
            .contains("missing per-segment codec identity"),
        "{error}"
    );
}
