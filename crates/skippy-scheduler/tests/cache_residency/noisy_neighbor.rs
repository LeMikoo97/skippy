use std::borrow::Cow;
use std::hint::black_box;
use std::num::NonZeroUsize;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Barrier};

use serde_json::json;
use skippy_cache::{
    CacheBlobStore, ExactStatePayload, L2Origin, L2Tier, L3CacheManager, L3Tier, StoreLimits,
    UnifiedRadixCache, l2_cache_key, segment_digest,
};
use skippy_scheduler::{
    CacheAffinity, CacheAwareCandidate, StageCacheAffinity, order_cache_aware_candidates,
};

use super::clock::{MonotonicClock, SampleRing};
use super::counters::HardwareCounterSession;
use super::metrics::{ArmReport, BenchmarkReport, DeltaSummary, ThresholdSpec};
use super::platform::{
    CacheTopology, ScopedTempDir, ThreadRole, apply_thread_placement, deterministic_bytes,
    encode_pointer_chase_cycle,
};

const MODEL_ID: &str = "bench-model-v1";
const STATE_ID: &str = "bench-state-v1";
const NAMESPACE: &str = "noisy-neighbor-kv";
const DIRECT_SEGMENT_CAP: usize = 1024 * 1024;

pub(crate) struct NoisyNeighborParams {
    pub(crate) mode: &'static str,
    pub(crate) hot_working_set_bytes: usize,
    pub(crate) spill_working_set_bytes: usize,
    pub(crate) segment_bytes: usize,
    pub(crate) warmup_iters: usize,
    pub(crate) measured_iters: usize,
    pub(crate) neighbor_threads: usize,
    pub(crate) thresholds: ThresholdSpec,
}

impl NoisyNeighborParams {
    pub(crate) fn ci_smoke() -> Self {
        Self {
            mode: "ci-smoke",
            hot_working_set_bytes: 256 * 1024,
            spill_working_set_bytes: 512 * 1024,
            segment_bytes: 64 * 1024,
            warmup_iters: 8,
            measured_iters: 32,
            neighbor_threads: 1,
            thresholds: ThresholdSpec {
                max_p99_p50_ratio: None,
                max_p99_inflation_pct: None,
                min_throughput_delta_pct: None,
                strict_enforcement: false,
            }
            .with_env_overrides(),
        }
    }

    pub(crate) fn full_hardware(topology: &CacheTopology) -> Self {
        let hot = topology.working_set_for_pct(65);
        // Size spill to >=150% of LLC (at least 2x P-cluster L2 on Apple
        // Silicon so streaming waves thrash shared L2 + SLC simultaneously).
        let spill = topology.working_set_for_pct(150).max(hot * 2);
        // Cover all P-clusters so macOS/Linux schedulers cannot isolate the
        // hot decode thread from unpaced streaming neighbors.
        let neighbors = (topology.logical_cpus / 2).clamp(2, 8);
        let segment = choose_dividing_segment(hot, DIRECT_SEGMENT_CAP);
        Self {
            mode: "full-hardware",
            hot_working_set_bytes: hot,
            spill_working_set_bytes: spill,
            segment_bytes: segment,
            warmup_iters: 24,
            measured_iters: 160,
            neighbor_threads: neighbors,
            thresholds: ThresholdSpec {
                max_p99_p50_ratio: Some(5.0),
                max_p99_inflation_pct: Some(850.0),
                min_throughput_delta_pct: Some(-88.0),
                strict_enforcement: true,
            }
            .with_env_overrides(),
        }
    }
}

fn choose_dividing_segment(total_bytes: usize, cap: usize) -> usize {
    let mut size = cap.min(total_bytes).max(64 * 1024);
    while size > 64 * 1024 && !total_bytes.is_multiple_of(size) {
        size /= 2;
    }
    size
}

struct HotKvWorkingSet {
    _radix: UnifiedRadixCache<String, ()>,
    l2: Arc<L2Tier>,
    /// Zero-copy `L2Hit` payloads whose bytes each hold a Sattolo random
    /// cache-line pointer-chase cycle (no allocation or lock in hot loop).
    payloads: Vec<ExactStatePayload>,
    total_bytes: usize,
    cache_line_bytes: usize,
}

impl HotKvWorkingSet {
    fn build(hot_bytes: usize, segment_bytes: usize, cache_line_bytes: usize) -> Self {
        let block_bytes = segment_bytes.clamp(4096, DIRECT_SEGMENT_CAP).min(hot_bytes);
        let block_count = (hot_bytes / block_bytes).max(1);
        let total_bytes = block_count * block_bytes;
        let l2 = Arc::new(L2Tier::new((total_bytes as u64).saturating_mul(2)));
        let mut radix = UnifiedRadixCache::<String, ()>::new();
        let mut payloads = Vec::with_capacity(block_count);

        for block_idx in 0..block_count {
            let tokens = [1i32, 100 + block_idx as i32];
            let mut data = deterministic_bytes(block_idx as u64, block_bytes);
            encode_pointer_chase_cycle(&mut data, cache_line_bytes, block_idx as u64);
            let digest = segment_digest(&data);
            let payload = ExactStatePayload::full_state(data);
            let key = l2_cache_key(MODEL_ID, STATE_ID, NAMESPACE, &tokens);
            l2.admit_payload(
                key.clone(),
                tokens.len() as u64,
                &digest,
                &payload,
                None,
                L2Origin::Direct,
            )
            .expect("admit hot KV block to L2Tier");
            radix
                .insert_resident(NAMESPACE, &tokens, block_bytes as u64, key.clone())
                .expect("insert hot KV key in UnifiedRadixCache");
            let hit = l2.get(&key).expect("hot KV block must hit L2Tier");
            let rebuilt = hit.to_payload();
            if let ExactStatePayload::FullState { bytes } = &rebuilt {
                assert!(
                    matches!(bytes.as_cow().expect("borrowed hot KV"), Cow::Borrowed(_)),
                    "hot KV block must borrow contiguously without heap reconstruction"
                );
            }
            payloads.push(rebuilt);
        }

        Self {
            _radix: radix,
            l2,
            payloads,
            total_bytes,
            cache_line_bytes: cache_line_bytes.max(64),
        }
    }

    /// Follows the pre-encoded Sattolo pointer-chase cycle through every hot
    /// KV block so every cache-line load is data-dependent (unpredictable by
    /// stride prefetchers) and allocates zero heap memory.
    fn decode_pass(&self, seed: usize) -> u64 {
        let stride = self.cache_line_bytes;
        let mut acc = seed as u64;
        for (block_idx, payload) in self.payloads.iter().enumerate() {
            let ExactStatePayload::FullState { bytes } = payload else {
                continue;
            };
            let slice = bytes.as_cow().expect("borrowed hot KV segment");
            let lines = slice.len() / stride;
            if lines == 0 {
                continue;
            }
            let mut line = (seed.wrapping_add(block_idx * 17)) % lines;
            for _ in 0..lines {
                let offset = line * stride;
                let next = u64::from_le_bytes(
                    slice[offset..offset + 8]
                        .try_into()
                        .expect("8-byte chase link"),
                );
                line = (next as usize) % lines;
                acc = acc.wrapping_add(next);
            }
        }
        black_box(acc)
    }
}

pub(crate) fn run(params: NoisyNeighborParams) -> BenchmarkReport {
    let topology = CacheTopology::detect();
    apply_thread_placement(ThreadRole::HotDecode);

    let hot = HotKvWorkingSet::build(
        params.hot_working_set_bytes,
        params.segment_bytes,
        topology.cache_line_bytes,
    );
    let clock = MonotonicClock::new();

    let baseline = measure_hot_loop(&hot, &clock, &params, "isolated_hot_baseline", json!({}));

    let (concurrent, neighbor_stats) = measure_with_noisy_neighbor(&hot, &clock, &params);
    let concurrent = ArmReport {
        detail: neighbor_stats,
        ..concurrent
    };

    let delta = DeltaSummary::compare(&baseline, &concurrent);
    let violations = params.thresholds.evaluate(&delta);
    let passed = violations.is_empty();

    let report = BenchmarkReport {
        schema: 1,
        test: "noisy_neighbor_eviction".to_string(),
        mode: params.mode.to_string(),
        topology,
        arms: vec![baseline, concurrent],
        deltas: vec![delta],
        thresholds: params.thresholds,
        violations,
        passed,
    };
    report.emit();
    report
}

fn measure_hot_loop(
    hot: &HotKvWorkingSet,
    clock: &MonotonicClock,
    params: &NoisyNeighborParams,
    arm_name: &str,
    detail: serde_json::Value,
) -> ArmReport {
    for iter in 0..params.warmup_iters {
        black_box(hot.decode_pass(iter));
    }
    let capacity = NonZeroUsize::new(params.measured_iters.max(1)).expect("non-zero ring");
    let mut ring = SampleRing::new(capacity);

    let counters = HardwareCounterSession::start();
    let wall_start = clock.now();
    for iter in 0..params.measured_iters {
        let t0 = clock.now();
        let checksum = hot.decode_pass(iter.wrapping_add(params.warmup_iters));
        let t1 = clock.now();
        black_box(checksum);
        ring.record(clock.delta_ns(t0, t1));
    }
    let wall_end = clock.now();
    let wall_ns = clock.delta_ns(wall_start, wall_end);
    let bytes_moved = (hot.total_bytes as u64).saturating_mul(params.measured_iters as u64);
    let counter_snapshot = counters.finish(bytes_moved, wall_ns);
    let latency = ring.summarize(wall_ns, params.measured_iters as u64);

    let l2_stats = hot.l2.stats();
    let mut detail_obj = detail;
    if let Some(map) = detail_obj.as_object_mut() {
        map.insert("l2_entries".to_string(), json!(l2_stats.entries));
        map.insert("l2_bytes".to_string(), json!(l2_stats.bytes));
    }

    ArmReport {
        arm: arm_name.to_string(),
        working_set_bytes: hot.total_bytes,
        latency,
        counters: counter_snapshot,
        detail: detail_obj,
    }
}

struct NeighborShared {
    ready: Barrier,
    stop: AtomicBool,
    spilled_waves: AtomicU64,
    l3_spills_committed: AtomicU64,
    streamed_bytes: AtomicU64,
}

fn measure_with_noisy_neighbor(
    hot: &HotKvWorkingSet,
    clock: &MonotonicClock,
    params: &NoisyNeighborParams,
) -> (ArmReport, serde_json::Value) {
    let shared = Arc::new(NeighborShared {
        ready: Barrier::new(params.neighbor_threads + 1),
        stop: AtomicBool::new(false),
        spilled_waves: AtomicU64::new(0),
        l3_spills_committed: AtomicU64::new(0),
        streamed_bytes: AtomicU64::new(0),
    });
    let tempdir = ScopedTempDir::new("noisy-neighbor-l3");
    let spill_root = tempdir.path().to_path_buf();
    let spill_bytes = params.spill_working_set_bytes;
    let segment_bytes = params.segment_bytes;

    let mut handles = Vec::with_capacity(params.neighbor_threads);
    for worker_idx in 0..params.neighbor_threads {
        let shared = Arc::clone(&shared);
        let root = spill_root.join(format!("worker-{worker_idx}"));
        handles.push(std::thread::spawn(move || {
            apply_thread_placement(ThreadRole::BackgroundSpill(worker_idx));
            if worker_idx == 0 {
                run_l3_spill_neighbor(&root, spill_bytes, segment_bytes, &shared);
            } else {
                run_ram_streaming_neighbor(worker_idx, spill_bytes, &shared);
            }
        }));
    }

    shared.ready.wait();
    let arm = measure_hot_loop(hot, clock, params, "concurrent_unpaced_spill", json!({}));

    shared.stop.store(true, Ordering::Release);
    for handle in handles {
        handle.join().expect("noisy neighbor worker joined");
    }

    let detail = json!({
        "neighbor_threads": params.neighbor_threads,
        "spill_working_set_bytes": params.spill_working_set_bytes,
        "neighbor_spill_waves": shared.spilled_waves.load(Ordering::Acquire),
        "l3_spills_committed": shared.l3_spills_committed.load(Ordering::Acquire),
        "neighbor_bytes_streamed": shared.streamed_bytes.load(Ordering::Acquire),
    });
    (arm, detail)
}

/// Worker 0 exercises Skippy's actual scheduler + `CacheBlobStore` + `L3Tier`
/// spill and budget-eviction path concurrently with the hot decode loop.
fn run_l3_spill_neighbor(
    root: &std::path::Path,
    spill_bytes: usize,
    segment_bytes: usize,
    shared: &NeighborShared,
) {
    let chunk_bytes = segment_bytes
        .clamp(64 * 1024, DIRECT_SEGMENT_CAP)
        .min(spill_bytes);
    let chunks_per_wave = (spill_bytes / chunk_bytes).max(1);
    let budget = (spill_bytes as u64).max(4 * 1024 * 1024);
    let manager = L3CacheManager::acquire(root, StoreLimits::new(budget, 0))
        .expect("open L3CacheManager for noisy neighbor");
    let tier = manager.tier(STATE_ID.to_string(), chunk_bytes);

    let affinities: Vec<CacheAffinity> = (0..chunks_per_wave)
        .map(|i| {
            CacheAffinity::from_stage(StageCacheAffinity {
                stage_index: 0,
                matched_tokens: (i + 1) * 32,
                prefill_cost_per_token: 4,
                restore_cost: 0,
                cache_epoch: 1,
            })
        })
        .collect();
    let prompts: Vec<[i32; 2]> = (0..chunks_per_wave).map(|i| [10_000, i as i32]).collect();

    let mut blobs = CacheBlobStore::new(chunk_bytes);
    let mut wave: u64 = 0;
    let mut signalled = false;
    while !shared.stop.load(Ordering::Acquire) {
        let order = order_cache_aware_candidates(
            affinities
                .iter()
                .enumerate()
                .map(|(index, affinity)| CacheAwareCandidate {
                    index,
                    priority: 0,
                    affinity,
                    prompt_tokens: &prompts[index],
                    enqueued_turn: wave,
                    order: index as u64,
                    passed_over: 0,
                }),
            wave,
            4096,
            false,
        );
        spill_l3_wave(&tier, &mut blobs, &order, chunk_bytes, wave, shared);
        shared.spilled_waves.fetch_add(1, Ordering::Relaxed);
        wave = wave.wrapping_add(1);
        if !signalled {
            shared.ready.wait();
            signalled = true;
        }
    }
    if !signalled {
        shared.ready.wait();
    }
}

fn spill_l3_wave(
    tier: &L3Tier,
    blobs: &mut CacheBlobStore,
    order: &[usize],
    chunk_bytes: usize,
    wave: u64,
    shared: &NeighborShared,
) {
    for &idx in order {
        if shared.stop.load(Ordering::Acquire) && wave > 0 {
            break;
        }
        let raw = deterministic_bytes(
            wave.wrapping_mul(1024).wrapping_add(idx as u64),
            chunk_bytes,
        );
        let payload = ExactStatePayload::full_state(raw);
        let (deduped, _) = payload.dedupe_into(blobs);
        let tokens = [20_000 + (wave as i32), idx as i32 + 1];
        if tier.spill(NAMESPACE, &tokens, &deduped, None, None).is_ok() {
            shared.l3_spills_committed.fetch_add(1, Ordering::Relaxed);
        }
        let _ = deduped.release_from(blobs);
        shared
            .streamed_bytes
            .fetch_add(chunk_bytes as u64, Ordering::Relaxed);
    }
}

/// Sibling neighbor workers stream >100% LLC read/write copies at full memory
/// bandwidth to expose shared L2/L3/SLC eviction without disk I/O throttling.
fn run_ram_streaming_neighbor(worker_idx: usize, spill_bytes: usize, shared: &NeighborShared) {
    let mut src = deterministic_bytes(0xfeed_0000 + worker_idx as u64, spill_bytes);
    let mut dst = vec![0u8; spill_bytes];
    let mut signalled = false;
    let mut iter: u64 = 0;

    while !shared.stop.load(Ordering::Acquire) {
        dst.copy_from_slice(&src);
        src[0] = src[0].wrapping_add(1);
        black_box(dst[dst.len() - 1]);
        std::mem::swap(&mut src, &mut dst);
        shared
            .streamed_bytes
            .fetch_add((spill_bytes as u64).saturating_mul(2), Ordering::Relaxed);
        shared.spilled_waves.fetch_add(1, Ordering::Relaxed);
        iter = iter.wrapping_add(1);
        if !signalled && iter >= 2 {
            shared.ready.wait();
            signalled = true;
        }
    }
    if !signalled {
        shared.ready.wait();
    }
}
