use std::hint::black_box;
use std::num::{NonZeroU8, NonZeroU64, NonZeroUsize};

use serde_json::json;
use skippy_cache::{
    ExactStatePayload, HandoffChain, HandoffManifest, HandoffSegmentRef, HandoffSegmentStore,
    L3CacheManager, MANIFEST_VERSION, ModelLimits, SegmentCodecIdentity, StoreLimits,
    UnifiedRadixCache, chained_payload_digest, l3_namespace_key, l3_prefix_key, segment_digest,
};

use super::clock::{MonotonicClock, SampleRing};
use super::counters::HardwareCounterSession;
use super::metrics::{ArmReport, BenchmarkReport, DeltaSummary, ThresholdSpec};
use super::platform::{
    CacheTopology, ScopedTempDir, ThreadRole, apply_thread_placement, deterministic_bytes,
};

const MODEL_ID: &str = "l3-bench-model-v1";
const STATE_ID: &str = "l3-bench-state-v1";
const NAMESPACE: &str = "l3-tier-microbench";

pub(crate) struct L3TierScale {
    pub(crate) mode: &'static str,
    pub(crate) chain_depth: usize,
    pub(crate) segs_per_link: usize,
    pub(crate) seg_bytes: usize,
    pub(crate) evict_entries: usize,
    pub(crate) evict_churn_iters: usize,
    pub(crate) assemble_segs: usize,
    pub(crate) assemble_iters: usize,
    pub(crate) flush_small_n: usize,
    pub(crate) flush_large_n: usize,
}

impl L3TierScale {
    pub(crate) fn ci_smoke() -> Self {
        Self {
            mode: "ci-smoke",
            chain_depth: 4,
            segs_per_link: 4,
            seg_bytes: 8 * 1024,
            evict_entries: 10,
            evict_churn_iters: 12,
            assemble_segs: 8,
            assemble_iters: 8,
            flush_small_n: 8,
            flush_large_n: 24,
        }
    }

    pub(crate) fn full_hardware() -> Self {
        Self {
            mode: "full-hardware",
            chain_depth: 12,
            segs_per_link: 32,
            seg_bytes: 32 * 1024,
            evict_entries: 32,
            evict_churn_iters: 48,
            assemble_segs: 64,
            assemble_iters: 32,
            flush_small_n: 64,
            flush_large_n: 256,
        }
    }
}

/// Microbenchmark L3-1: `try_put_segments_for_model` + `try_commit_with_model_charge`
/// latency and manifest-index scaling for flat commits vs chained v5 records
/// carrying inherited `HandoffSegmentRef`s.
pub(crate) fn run_chained_commit_and_index(scale: &L3TierScale) -> BenchmarkReport {
    let topology = CacheTopology::detect();
    apply_thread_placement(ThreadRole::HotDecode);
    let clock = MonotonicClock::new();

    let flat = measure_commit_arm(&clock, "flat_unchained_commit", scale, false);
    let chained = measure_commit_arm(&clock, "chained_v5_delta_commit", scale, true);
    let delta = DeltaSummary::compare(&flat, &chained);
    let thresholds = ThresholdSpec {
        max_p99_p50_ratio: None,
        max_p99_inflation_pct: None,
        min_throughput_delta_pct: None,
        strict_enforcement: false,
    }
    .with_env_overrides();
    let violations = thresholds.evaluate(&delta);
    let passed = violations.is_empty();

    let report = BenchmarkReport {
        schema: 1,
        test: "l3_chained_commit_and_index".to_string(),
        mode: scale.mode.to_string(),
        topology,
        arms: vec![flat, chained],
        deltas: vec![delta],
        thresholds,
        violations,
        passed,
    };
    report.emit();
    report
}

fn measure_commit_arm(
    clock: &MonotonicClock,
    arm: &str,
    scale: &L3TierScale,
    chained: bool,
) -> ArmReport {
    let tempdir = ScopedTempDir::new("l3-chained-commit");
    let budget = (scale.chain_depth * scale.segs_per_link * scale.seg_bytes * 8) as u64;
    let store = HandoffSegmentStore::open_with_limits(
        tempdir.path(),
        StoreLimits::new(budget.max(4 * 1024 * 1024), 0),
    )
    .expect("open HandoffSegmentStore");

    let mut ring = SampleRing::new(NonZeroUsize::new(scale.chain_depth.max(1)).expect("non-zero"));
    let mut parent_manifest: Option<HandoffManifest> = None;
    let mut total_bytes_written = 0u64;
    let mut max_segments_in_manifest = 0usize;

    let counters = HardwareCounterSession::start();
    let wall_start = clock.now();
    for depth in 0..scale.chain_depth {
        let seg_bufs: Vec<Vec<u8>> = (0..scale.segs_per_link)
            .map(|s| {
                deterministic_bytes(
                    (depth as u64).wrapping_mul(1000) + s as u64 + 1,
                    scale.seg_bytes,
                )
            })
            .collect();
        let slices: Vec<&[u8]> = seg_bufs.iter().map(Vec::as_slice).collect();

        let t0 = clock.now();
        let (stored, mut charge) = store
            .try_put_segments_for_model(&slices, MODEL_ID)
            .expect("put segments io")
            .expect("put segments admitted");
        let manifest = build_manifest_for_link(
            parent_manifest.as_ref().filter(|_| chained),
            &stored,
            &seg_bufs,
            depth,
        );
        max_segments_in_manifest = max_segments_in_manifest.max(manifest.segments.len());
        store
            .try_commit_with_model_charge(&manifest, &mut charge)
            .expect("commit io")
            .expect("commit admitted");
        let t1 = clock.now();
        ring.record(clock.delta_ns(t0, t1));
        total_bytes_written += (scale.segs_per_link * scale.seg_bytes) as u64;
        parent_manifest = Some(manifest);
    }
    let wall_ns = clock.delta_ns(wall_start, clock.now());

    ArmReport {
        arm: arm.to_string(),
        working_set_bytes: total_bytes_written as usize,
        latency: ring.summarize(wall_ns, scale.chain_depth as u64),
        counters: counters.finish(total_bytes_written, wall_ns),
        detail: json!({
            "chain_depth": scale.chain_depth,
            "segs_per_link": scale.segs_per_link,
            "max_segments_in_manifest": max_segments_in_manifest,
            "chained": chained,
        }),
    }
}

fn build_manifest_for_link(
    parent: Option<&HandoffManifest>,
    stored: &[skippy_cache::StoredSegment<'_>],
    seg_bufs: &[Vec<u8>],
    depth: usize,
) -> HandoffManifest {
    let token_count = ((depth + 1) * 256) as u64;
    let mut segments = Vec::new();
    let mut offset = 0u64;
    let mut new_indices = Vec::with_capacity(stored.len());

    if let Some(prev) = parent {
        for seg in &prev.segments {
            segments.push(seg.clone());
            offset = offset.saturating_add(seg.bytes);
        }
    }
    for (i, seg) in stored.iter().enumerate() {
        let idx = segments.len() as u32;
        let len = seg_bufs[i].len() as u64;
        segments.push(HandoffSegmentRef {
            index: idx,
            offset,
            bytes: len,
            digest: seg.digest.clone(),
            codec_identity: Some(SegmentCodecIdentity::raw(len)),
            meta_json: None,
        });
        new_indices.push(idx);
        offset = offset.saturating_add(len);
    }

    let mut manifest = HandoffManifest::new(STATE_ID.to_string(), "full-state".to_string());
    manifest.version = MANIFEST_VERSION;
    manifest.model_identity = MODEL_ID.to_string();
    manifest.total_bytes = offset;
    manifest.token_count = token_count;
    if let Some(prev) = parent {
        let digest = chained_payload_digest(
            &prev.payload_digest,
            token_count,
            segments.iter().map(|s| (s.index, s.digest.as_str())),
        )
        .expect("chained digest");
        manifest.payload_digest = digest;
        manifest.chain = Some(HandoffChain {
            parent_payload_digest: prev.payload_digest.clone(),
            parent_token_count: prev.token_count,
            parent_version: prev.version,
            new_segments: new_indices,
            depth: prev.chain.as_ref().map_or(1, |c| c.depth.saturating_add(1)),
        });
    } else {
        let mut concat = Vec::with_capacity(offset as usize);
        for buf in seg_bufs {
            concat.extend_from_slice(buf);
        }
        manifest.payload_digest = segment_digest(&concat);
    }
    manifest.segments = segments;
    manifest
}

/// Microbenchmark L3-2: node-wide `enforce_budget_to` vs per-model `ModelLimits`
/// eviction + orphan GC latency under 85% low-water churn.
pub(crate) fn run_eviction_low_water_and_gc(scale: &L3TierScale) -> BenchmarkReport {
    let topology = CacheTopology::detect();
    apply_thread_placement(ThreadRole::HotDecode);
    let clock = MonotonicClock::new();

    let node_wide = measure_eviction_arm(&clock, "node_wide_enforce_budget_churn", scale, false);
    let per_model = measure_eviction_arm(&clock, "per_model_low_water_85pct_churn", scale, true);
    let delta = DeltaSummary::compare(&node_wide, &per_model);
    let thresholds = ThresholdSpec {
        max_p99_p50_ratio: None,
        max_p99_inflation_pct: None,
        min_throughput_delta_pct: None,
        strict_enforcement: false,
    }
    .with_env_overrides();
    let violations = thresholds.evaluate(&delta);
    let passed = violations.is_empty();

    let report = BenchmarkReport {
        schema: 1,
        test: "l3_eviction_low_water_and_gc".to_string(),
        mode: scale.mode.to_string(),
        topology,
        arms: vec![node_wide, per_model],
        deltas: vec![delta],
        thresholds,
        violations,
        passed,
    };
    report.emit();
    report
}

fn measure_eviction_arm(
    clock: &MonotonicClock,
    arm: &str,
    scale: &L3TierScale,
    per_model_limits: bool,
) -> ArmReport {
    let tempdir = ScopedTempDir::new("l3-evict-low-water");
    let entry_bytes = (scale.seg_bytes * 4).max(32 * 1024);
    let cap_bytes = (scale.evict_entries * entry_bytes) as u64;
    let store_budget = if per_model_limits {
        cap_bytes.saturating_mul(8)
    } else {
        cap_bytes
    };
    let manager = L3CacheManager::acquire(tempdir.path(), StoreLimits::new(store_budget, 0))
        .expect("acquire L3CacheManager");
    if per_model_limits {
        manager
            .update_model_limits(
                MODEL_ID,
                ModelLimits {
                    budget_bytes: NonZeroU64::new(cap_bytes),
                    low_water_percent: NonZeroU8::new(85),
                },
            )
            .expect("set per-model limits");
    }
    let tier = manager.tier_for_model(MODEL_ID.to_string(), STATE_ID.to_string(), scale.seg_bytes);

    for i in 0..scale.evict_entries {
        let payload = ExactStatePayload::full_state(deterministic_bytes(i as u64 + 1, entry_bytes));
        tier.spill(NAMESPACE, &[1, i as i32 + 1], &payload, None, None)
            .expect("prefill L3");
    }

    let mut ring =
        SampleRing::new(NonZeroUsize::new(scale.evict_churn_iters.max(1)).expect("non-zero"));
    let counters = HardwareCounterSession::start();
    let wall_start = clock.now();
    for i in 0..scale.evict_churn_iters {
        let id = scale.evict_entries + i;
        let payload =
            ExactStatePayload::full_state(deterministic_bytes(id as u64 + 10_000, entry_bytes));
        let t0 = clock.now();
        tier.spill(NAMESPACE, &[2, id as i32 + 1], &payload, None, None)
            .expect("churn spill L3");
        let t1 = clock.now();
        ring.record(clock.delta_ns(t0, t1));
    }
    let wall_ns = clock.delta_ns(wall_start, clock.now());
    let usage = tier.store().usage().expect("store usage");
    let bytes_moved = (entry_bytes as u64).saturating_mul(scale.evict_churn_iters as u64);

    ArmReport {
        arm: arm.to_string(),
        working_set_bytes: cap_bytes as usize,
        latency: ring.summarize(wall_ns, scale.evict_churn_iters as u64),
        counters: counters.finish(bytes_moved, wall_ns),
        detail: json!({
            "per_model_limits": per_model_limits,
            "entry_bytes": entry_bytes,
            "used_bytes_after": usage.used_bytes,
            "evicted_manifests": usage.evicted_manifests,
        }),
    }
}

/// Microbenchmark L3-3: `manifest_for_prefix` + `assemble` throughput over
/// single-pack contiguous restores vs multi-pack fragmented restores.
pub(crate) fn run_packed_restore_assemble(scale: &L3TierScale) -> BenchmarkReport {
    let topology = CacheTopology::detect();
    apply_thread_placement(ThreadRole::HotDecode);
    let clock = MonotonicClock::new();

    let contiguous = measure_assemble_arm(&clock, "single_pack_contiguous_assemble", scale, false);
    let fragmented = measure_assemble_arm(&clock, "multi_pack_fragmented_assemble", scale, true);
    let delta = DeltaSummary::compare(&contiguous, &fragmented);
    let thresholds = ThresholdSpec {
        max_p99_p50_ratio: None,
        max_p99_inflation_pct: None,
        min_throughput_delta_pct: None,
        strict_enforcement: false,
    }
    .with_env_overrides();
    let violations = thresholds.evaluate(&delta);
    let passed = violations.is_empty();

    let report = BenchmarkReport {
        schema: 1,
        test: "l3_packed_restore_assemble".to_string(),
        mode: scale.mode.to_string(),
        topology,
        arms: vec![contiguous, fragmented],
        deltas: vec![delta],
        thresholds,
        violations,
        passed,
    };
    report.emit();
    report
}

fn measure_assemble_arm(
    clock: &MonotonicClock,
    arm: &str,
    scale: &L3TierScale,
    fragmented: bool,
) -> ArmReport {
    let tempdir = ScopedTempDir::new("l3-packed-assemble");
    let total_bytes = scale.assemble_segs * scale.seg_bytes;
    let store = HandoffSegmentStore::open_with_limits(
        tempdir.path(),
        StoreLimits::new(
            (total_bytes as u64).saturating_mul(8).max(4 * 1024 * 1024),
            0,
        ),
    )
    .expect("open store");

    let bufs: Vec<Vec<u8>> = (0..scale.assemble_segs)
        .map(|s| deterministic_bytes(0x9000 + s as u64, scale.seg_bytes))
        .collect();
    let mut seg_refs = Vec::with_capacity(scale.assemble_segs);
    let mut offset = 0u64;

    if fragmented {
        // Put each segment in its own batch so every segment lands in a
        // separate pack file, forcing cross-pack seeks during `assemble`.
        for (i, buf) in bufs.iter().enumerate() {
            let (stored, _charge) = store
                .try_put_segments_for_model(&[buf.as_slice()], MODEL_ID)
                .expect("put io")
                .expect("put admit");
            seg_refs.push(HandoffSegmentRef {
                index: i as u32,
                offset,
                bytes: buf.len() as u64,
                digest: stored[0].digest.clone(),
                codec_identity: Some(SegmentCodecIdentity::raw(buf.len() as u64)),
                meta_json: None,
            });
            offset += buf.len() as u64;
        }
    } else {
        let slices: Vec<&[u8]> = bufs.iter().map(Vec::as_slice).collect();
        let (stored, _) = store
            .try_put_segments_for_model(&slices, MODEL_ID)
            .expect("put batch io")
            .expect("put batch admit");
        for (i, seg) in stored.iter().enumerate() {
            let len = bufs[i].len() as u64;
            seg_refs.push(HandoffSegmentRef {
                index: i as u32,
                offset,
                bytes: len,
                digest: seg.digest.clone(),
                codec_identity: Some(SegmentCodecIdentity::raw(len)),
                meta_json: None,
            });
            offset += len;
        }
    }

    let mut concat = Vec::with_capacity(total_bytes);
    for buf in &bufs {
        concat.extend_from_slice(buf);
    }
    let digest = segment_digest(&concat);
    let mut manifest = HandoffManifest::new(STATE_ID.to_string(), "full-state".to_string());
    manifest.version = MANIFEST_VERSION;
    manifest.model_identity = MODEL_ID.to_string();
    manifest.total_bytes = offset;
    manifest.payload_digest = digest;
    manifest.token_count = 2;
    manifest.segments = seg_refs;
    store.commit(&manifest).expect("commit manifest");

    let ns_key = l3_namespace_key(NAMESPACE);
    let tokens = [3i32, 42];
    let pfx_key = l3_prefix_key(NAMESPACE, &tokens);
    store
        .link_prefix(&ns_key, 2, &pfx_key, &manifest.payload_digest)
        .expect("link prefix");

    let mut ring =
        SampleRing::new(NonZeroUsize::new(scale.assemble_iters.max(1)).expect("non-zero"));
    let counters = HardwareCounterSession::start();
    let wall_start = clock.now();
    for _ in 0..scale.assemble_iters {
        let t0 = clock.now();
        let found = store
            .manifest_for_prefix(&ns_key, 2, &pfx_key)
            .expect("manifest lookup")
            .expect("manifest exists");
        let bytes = store.assemble(&found).expect("assemble payload");
        let t1 = clock.now();
        assert_eq!(bytes.len(), total_bytes);
        black_box(bytes[0]);
        ring.record(clock.delta_ns(t0, t1));
    }
    let wall_ns = clock.delta_ns(wall_start, clock.now());
    let bytes_moved = (total_bytes as u64).saturating_mul(scale.assemble_iters as u64);

    ArmReport {
        arm: arm.to_string(),
        working_set_bytes: total_bytes,
        latency: ring.summarize(wall_ns, scale.assemble_iters as u64),
        counters: counters.finish(bytes_moved, wall_ns),
        detail: json!({
            "segments": scale.assemble_segs,
            "segment_bytes": scale.seg_bytes,
            "fragmented_packs": fragmented,
        }),
    }
}

/// Microbenchmark L3-4: Shutdown-flush ranking double-probe (`locate_longest`
/// twice per resident radix entry, mirroring `ShutdownFlush::rank` +
/// `flush_delta_from`) vs single-pass probe across N resident prefixes.
pub(crate) fn run_shutdown_flush_rank_and_budget(scale: &L3TierScale) -> BenchmarkReport {
    let topology = CacheTopology::detect();
    apply_thread_placement(ThreadRole::HotDecode);
    let clock = MonotonicClock::new();

    let double_small = measure_flush_rank_arm(
        &clock,
        format!("double_probe_rank_n{}", scale.flush_small_n),
        scale.flush_small_n,
        true,
    );
    let single_small = measure_flush_rank_arm(
        &clock,
        format!("single_probe_rank_n{}", scale.flush_small_n),
        scale.flush_small_n,
        false,
    );
    let double_large = measure_flush_rank_arm(
        &clock,
        format!("double_probe_rank_n{}", scale.flush_large_n),
        scale.flush_large_n,
        true,
    );
    let single_large = measure_flush_rank_arm(
        &clock,
        format!("single_probe_rank_n{}", scale.flush_large_n),
        scale.flush_large_n,
        false,
    );

    let d1 = DeltaSummary::compare(&double_small, &single_small);
    let d2 = DeltaSummary::compare(&double_large, &single_large);
    let thresholds = ThresholdSpec {
        max_p99_p50_ratio: None,
        max_p99_inflation_pct: None,
        min_throughput_delta_pct: None,
        strict_enforcement: false,
    }
    .with_env_overrides();
    let violations = thresholds.evaluate(&d2);
    let passed = violations.is_empty();

    let report = BenchmarkReport {
        schema: 1,
        test: "l3_shutdown_flush_rank_and_budget".to_string(),
        mode: scale.mode.to_string(),
        topology,
        arms: vec![double_small, single_small, double_large, single_large],
        deltas: vec![d1, d2],
        thresholds,
        violations,
        passed,
    };
    report.emit();
    report
}

fn measure_flush_rank_arm(
    clock: &MonotonicClock,
    arm: String,
    candidate_count: usize,
    double_probe: bool,
) -> ArmReport {
    let tempdir = ScopedTempDir::new("l3-shutdown-flush-rank");
    let entry_bytes = 4096usize;
    let manager = L3CacheManager::acquire(
        tempdir.path(),
        StoreLimits::new(
            (candidate_count * entry_bytes * 8).max(4 * 1024 * 1024) as u64,
            0,
        ),
    )
    .expect("acquire manager");
    let tier = manager.tier_for_model(MODEL_ID.to_string(), STATE_ID.to_string(), entry_bytes);
    let mut radix = UnifiedRadixCache::<usize, ()>::new();
    let mut candidates = Vec::with_capacity(candidate_count);

    for i in 0..candidate_count {
        let tokens = [5i32, 100 + i as i32, 200 + i as i32];
        radix
            .insert_resident(NAMESPACE, &tokens, entry_bytes as u64, i)
            .expect("insert radix");
        if i % 2 == 0 {
            let payload =
                ExactStatePayload::full_state(deterministic_bytes(i as u64 + 1, entry_bytes));
            let _ = tier.spill(NAMESPACE, &tokens[..2], &payload, None, None);
        }
        candidates.push(tokens);
    }

    let rounds = 16usize;
    let mut ring = SampleRing::new(NonZeroUsize::new(rounds).expect("non-zero"));
    let mut probes_performed = 0u64;
    let counters = HardwareCounterSession::start();
    let wall_start = clock.now();
    for _ in 0..rounds {
        let t0 = clock.now();
        let mut ranked_bytes = 0u64;
        for tokens in &candidates {
            let durable = tier
                .locate_longest(NAMESPACE, tokens, 1)
                .expect("locate durable");
            probes_performed += 1;
            if double_probe {
                let delta_loc = tier
                    .locate_longest(NAMESPACE, tokens, 1)
                    .expect("locate delta");
                probes_performed += 1;
                if let Some(loc) = delta_loc {
                    let manifest = tier
                        .store()
                        .load_manifest(&loc.manifest_key)
                        .expect("load manifest");
                    ranked_bytes += manifest.total_bytes;
                }
            } else if let Some(loc) = durable {
                ranked_bytes += loc.kv_bytes.max(entry_bytes as u64);
            }
        }
        let t1 = clock.now();
        black_box(ranked_bytes);
        ring.record(clock.delta_ns(t0, t1));
    }
    let wall_ns = clock.delta_ns(wall_start, clock.now());

    ArmReport {
        arm,
        working_set_bytes: candidate_count * entry_bytes,
        latency: ring.summarize(wall_ns, (rounds * candidate_count) as u64),
        counters: counters.finish(0, wall_ns),
        detail: json!({
            "candidate_count": candidate_count,
            "double_probe": double_probe,
            "probes_performed": probes_performed,
            "radix_entries": radix.stats().resident_entries,
        }),
    }
}
