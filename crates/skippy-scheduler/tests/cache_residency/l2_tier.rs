use std::borrow::Cow;
use std::hint::black_box;
use std::num::NonZeroUsize;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Barrier};

use serde_json::json;
use skippy_cache::{ExactStatePayload, L2Origin, L2Tier, l2_cache_key, segment_digest};

use super::clock::{MonotonicClock, SampleRing};
use super::counters::HardwareCounterSession;
use super::metrics::{ArmReport, BenchmarkReport, DeltaSummary, ThresholdSpec};
use super::platform::{CacheTopology, ThreadRole, apply_thread_placement, deterministic_bytes};

const MODEL_ID: &str = "l2-bench-model-v1";
const STATE_ID: &str = "l2-bench-state-v1";
const NAMESPACE: &str = "l2-tier-microbench";
const SEGMENT_BYTES: usize = 1024 * 1024;

pub(crate) struct L2TierScale {
    pub(crate) mode: &'static str,
    pub(crate) admit_segments: usize,
    pub(crate) admit_iters: usize,
    pub(crate) evict_resident_small: usize,
    pub(crate) evict_resident_large: usize,
    pub(crate) evict_churn_iters: usize,
    pub(crate) evict_entry_bytes: usize,
    pub(crate) hit_iters: usize,
    pub(crate) hit_multi_segments: usize,
    pub(crate) contention_readers: usize,
    pub(crate) contention_iters: usize,
    pub(crate) contention_entry_bytes: usize,
}

impl L2TierScale {
    pub(crate) fn ci_smoke() -> Self {
        Self {
            mode: "ci-smoke",
            admit_segments: 2,
            admit_iters: 6,
            evict_resident_small: 8,
            evict_resident_large: 24,
            evict_churn_iters: 12,
            evict_entry_bytes: 16 * 1024,
            hit_iters: 16,
            hit_multi_segments: 2,
            contention_readers: 2,
            contention_iters: 24,
            contention_entry_bytes: 32 * 1024,
        }
    }

    pub(crate) fn full_hardware() -> Self {
        Self {
            mode: "full-hardware",
            admit_segments: 4,
            admit_iters: 48,
            evict_resident_small: 32,
            evict_resident_large: 256,
            evict_churn_iters: 64,
            evict_entry_bytes: 64 * 1024,
            hit_iters: 160,
            hit_multi_segments: 4,
            contention_readers: 4,
            contention_iters: 200,
            contention_entry_bytes: 256 * 1024,
        }
    }
}

/// Microbenchmark L2-1: `L2Tier::admit_payload` throughput and double-hashing
/// overhead comparing 0% vs 75% shared 1 MiB segments.
pub(crate) fn run_admit_payload_prefix_sharing(scale: &L2TierScale) -> BenchmarkReport {
    let topology = CacheTopology::detect();
    apply_thread_placement(ThreadRole::HotDecode);
    let clock = MonotonicClock::new();

    let seg_bytes = if scale.mode == "ci-smoke" {
        64 * 1024
    } else {
        SEGMENT_BYTES
    };
    let payload_bytes = scale.admit_segments * seg_bytes;
    let unique = measure_admit_arm(
        &clock,
        "admit_unique_0pct_shared",
        seg_bytes,
        scale.admit_segments,
        0,
        scale.admit_iters,
    );
    let shared_segs = (scale.admit_segments * 3) / 4;
    let shared = measure_admit_arm(
        &clock,
        "admit_prefix_75pct_shared",
        seg_bytes,
        scale.admit_segments,
        shared_segs,
        scale.admit_iters,
    );
    let delta = DeltaSummary::compare(&unique, &shared);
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
        test: "l2_admit_payload_prefix_sharing".to_string(),
        mode: scale.mode.to_string(),
        topology,
        arms: vec![unique, shared],
        deltas: vec![delta],
        thresholds,
        violations,
        passed,
    };
    report.emit();
    black_box(payload_bytes);
    report
}

fn measure_admit_arm(
    clock: &MonotonicClock,
    arm: &str,
    seg_bytes: usize,
    total_segs: usize,
    shared_segs: usize,
    iters: usize,
) -> ArmReport {
    let payload_bytes = seg_bytes * total_segs;
    let budget = (payload_bytes as u64).saturating_mul((iters as u64).saturating_add(4));
    let l2 = L2Tier::new(budget);

    let shared_prefix: Vec<u8> = (0..shared_segs)
        .flat_map(|s| deterministic_bytes(0xabcd + s as u64, seg_bytes))
        .collect();

    // Pre-build payloads and digests outside the timed region so only
    // `L2Tier::admit_payload` work is measured.
    let prepared: Vec<(String, String, ExactStatePayload)> = (0..iters)
        .map(|i| {
            let mut wire = Vec::with_capacity(payload_bytes);
            wire.extend_from_slice(&shared_prefix);
            for s in shared_segs..total_segs {
                let seed = (i as u64).wrapping_mul(100) + s as u64 + 1;
                wire.extend_from_slice(&deterministic_bytes(seed, seg_bytes));
            }
            let digest = segment_digest(&wire);
            let tokens = [1i32, i as i32 + 10];
            let key = l2_cache_key(MODEL_ID, STATE_ID, NAMESPACE, &tokens);
            (key, digest, ExactStatePayload::full_state(wire))
        })
        .collect();

    let mut ring = SampleRing::new(NonZeroUsize::new(iters.max(1)).expect("non-zero"));
    let counters = HardwareCounterSession::start();
    let wall_start = clock.now();
    for (idx, (key, digest, payload)) in prepared.iter().enumerate() {
        let t0 = clock.now();
        let evictions = l2
            .admit_payload(key.clone(), 2, digest, payload, None, L2Origin::Direct)
            .expect("admit payload to L2Tier");
        let t1 = clock.now();
        black_box((idx, evictions.len()));
        ring.record(clock.delta_ns(t0, t1));
    }
    let wall_ns = clock.delta_ns(wall_start, clock.now());
    let bytes_moved = (payload_bytes as u64).saturating_mul(iters as u64);
    let stats = l2.stats();

    ArmReport {
        arm: arm.to_string(),
        working_set_bytes: payload_bytes,
        latency: ring.summarize(wall_ns, iters as u64),
        counters: counters.finish(bytes_moved, wall_ns),
        detail: json!({
            "segments_per_payload": total_segs,
            "shared_segments": shared_segs,
            "l2_bytes": stats.bytes,
            "l2_logical_bytes": stats.logical_bytes,
            "shared_bytes_admitted": stats.shared_bytes_admitted,
        }),
    }
}

/// Microbenchmark L2-2: `L2Tier::admit_payload` eviction churn scaling with
/// resident entry count (`recompute_all_charges` O(M·N·S²) under `Mutex<L2Inner>`).
pub(crate) fn run_evict_churn_under_budget(scale: &L2TierScale) -> BenchmarkReport {
    let topology = CacheTopology::detect();
    apply_thread_placement(ThreadRole::HotDecode);
    let clock = MonotonicClock::new();

    let small = measure_evict_churn_arm(
        &clock,
        format!("evict_churn_n{}", scale.evict_resident_small),
        scale.evict_resident_small,
        scale.evict_churn_iters,
        scale.evict_entry_bytes,
    );
    let large = measure_evict_churn_arm(
        &clock,
        format!("evict_churn_n{}", scale.evict_resident_large),
        scale.evict_resident_large,
        scale.evict_churn_iters,
        scale.evict_entry_bytes,
    );
    let delta = DeltaSummary::compare(&small, &large);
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
        test: "l2_evict_churn_under_budget".to_string(),
        mode: scale.mode.to_string(),
        topology,
        arms: vec![small, large],
        deltas: vec![delta],
        thresholds,
        violations,
        passed,
    };
    report.emit();
    report
}

fn measure_evict_churn_arm(
    clock: &MonotonicClock,
    arm: String,
    resident_count: usize,
    churn_iters: usize,
    entry_bytes: usize,
) -> ArmReport {
    let budget = (resident_count as u64).saturating_mul(entry_bytes as u64);
    let l2 = L2Tier::new(budget);
    for i in 0..resident_count {
        let data = deterministic_bytes(i as u64 + 1, entry_bytes);
        let digest = segment_digest(&data);
        let key = l2_cache_key(MODEL_ID, STATE_ID, NAMESPACE, &[1, i as i32]);
        l2.admit_payload(
            key,
            2,
            &digest,
            &ExactStatePayload::full_state(data),
            None,
            L2Origin::Direct,
        )
        .expect("prefill L2Tier");
    }

    let incoming: Vec<(String, String, ExactStatePayload)> = (0..churn_iters)
        .map(|i| {
            let id = resident_count + i;
            let data = deterministic_bytes(id as u64 + 10_000, entry_bytes);
            let digest = segment_digest(&data);
            let key = l2_cache_key(MODEL_ID, STATE_ID, NAMESPACE, &[2, id as i32]);
            (key, digest, ExactStatePayload::full_state(data))
        })
        .collect();

    let mut ring = SampleRing::new(NonZeroUsize::new(churn_iters.max(1)).expect("non-zero"));
    let mut total_evicted = 0u64;
    let counters = HardwareCounterSession::start();
    let wall_start = clock.now();
    for (key, digest, payload) in &incoming {
        let t0 = clock.now();
        let evicted = l2
            .admit_payload(key.clone(), 2, digest, payload, None, L2Origin::Direct)
            .expect("churn admit to L2Tier");
        let t1 = clock.now();
        total_evicted += evicted.len() as u64;
        ring.record(clock.delta_ns(t0, t1));
    }
    let wall_ns = clock.delta_ns(wall_start, clock.now());
    let bytes_moved = (entry_bytes as u64).saturating_mul(churn_iters as u64);

    ArmReport {
        arm,
        working_set_bytes: budget as usize,
        latency: ring.summarize(wall_ns, churn_iters as u64),
        counters: counters.finish(bytes_moved, wall_ns),
        detail: json!({
            "resident_entries": resident_count,
            "entry_bytes": entry_bytes,
            "total_evicted": total_evicted,
            "l2_stats_evictions": l2.stats().evictions,
        }),
    }
}

/// Microbenchmark L2-3: `L2Tier::get` -> `L2Hit::to_payload` -> `CacheBytes::as_cow`
/// comparing zero-copy `FullState` single-segment vs `KvRecurrent` forced copy.
pub(crate) fn run_hit_to_payload_and_as_cow(scale: &L2TierScale) -> BenchmarkReport {
    let topology = CacheTopology::detect();
    apply_thread_placement(ThreadRole::HotDecode);
    let clock = MonotonicClock::new();

    let single_bytes = if scale.mode == "ci-smoke" {
        64 * 1024
    } else {
        SEGMENT_BYTES
    };
    let full_1seg = measure_hit_arm(
        &clock,
        "full_state_1seg_borrow",
        single_bytes,
        1,
        false,
        scale.hit_iters,
    );
    let kv_rec_1seg = measure_hit_arm(
        &clock,
        "kv_recurrent_1seg_split",
        single_bytes,
        1,
        true,
        scale.hit_iters,
    );
    let kv_rec_multi = measure_hit_arm(
        &clock,
        format!("kv_recurrent_{}seg_multi", scale.hit_multi_segments),
        single_bytes,
        scale.hit_multi_segments,
        true,
        scale.hit_iters,
    );

    let d1 = DeltaSummary::compare(&full_1seg, &kv_rec_1seg);
    let d2 = DeltaSummary::compare(&full_1seg, &kv_rec_multi);
    let thresholds = ThresholdSpec {
        max_p99_p50_ratio: None,
        max_p99_inflation_pct: None,
        min_throughput_delta_pct: None,
        strict_enforcement: false,
    }
    .with_env_overrides();
    let violations = thresholds.evaluate(&d1);
    let passed = violations.is_empty();

    let report = BenchmarkReport {
        schema: 1,
        test: "l2_hit_to_payload_and_as_cow".to_string(),
        mode: scale.mode.to_string(),
        topology,
        arms: vec![full_1seg, kv_rec_1seg, kv_rec_multi],
        deltas: vec![d1, d2],
        thresholds,
        violations,
        passed,
    };
    report.emit();
    report
}

fn measure_hit_arm(
    clock: &MonotonicClock,
    arm: impl Into<String>,
    seg_bytes: usize,
    segments: usize,
    kv_recurrent: bool,
    iters: usize,
) -> ArmReport {
    let total_bytes = seg_bytes * segments;
    let l2 = L2Tier::new((total_bytes as u64).saturating_mul(4));
    let key = l2_cache_key(MODEL_ID, STATE_ID, NAMESPACE, &[7, segments as i32]);
    let payload = if kv_recurrent {
        let kv_len = (total_bytes * 7) / 8;
        let rec_len = total_bytes - kv_len;
        ExactStatePayload::kv_recurrent(
            deterministic_bytes(1, kv_len),
            deterministic_bytes(2, rec_len),
        )
    } else {
        ExactStatePayload::full_state(deterministic_bytes(3, total_bytes))
    };
    let wire_digest = if kv_recurrent {
        let mut wire = Vec::with_capacity(total_bytes);
        wire.extend_from_slice(payload.kv_bytes().unwrap().unwrap().as_ref());
        wire.extend_from_slice(payload.recurrent_state_bytes().unwrap().as_ref());
        segment_digest(&wire)
    } else {
        segment_digest(payload.full_state_bytes_timed().unwrap().0.as_ref())
    };
    l2.admit_payload(
        key.clone(),
        2,
        &wire_digest,
        &payload,
        None,
        L2Origin::Direct,
    )
    .expect("admit payload for hit bench");

    let mut ring = SampleRing::new(NonZeroUsize::new(iters.max(1)).expect("non-zero"));
    let mut borrowed_count = 0u64;
    let mut owned_copy_count = 0u64;
    let counters = HardwareCounterSession::start();
    let wall_start = clock.now();
    for _ in 0..iters {
        let t0 = clock.now();
        let hit = l2.get(&key).expect("L2 hit");
        let rebuilt = hit.to_payload();
        let is_borrowed = match &rebuilt {
            ExactStatePayload::FullState { bytes } => {
                let cow = bytes.as_cow().expect("full-state cow");
                let b = matches!(cow, Cow::Borrowed(_));
                black_box(cow.len());
                b
            }
            ExactStatePayload::KvRecurrent { kv, recurrent, .. } => {
                let kv_cow = kv.as_cow().expect("kv cow");
                let rec_cow = recurrent.as_cow().expect("rec cow");
                let b = matches!(kv_cow, Cow::Borrowed(_)) && matches!(rec_cow, Cow::Borrowed(_));
                black_box(kv_cow.len() + rec_cow.len());
                b
            }
            ExactStatePayload::RecurrentOnly { recurrent } => {
                matches!(recurrent.as_cow().expect("rec"), Cow::Borrowed(_))
            }
        };
        let t1 = clock.now();
        if is_borrowed {
            borrowed_count += 1;
        } else {
            owned_copy_count += 1;
        }
        ring.record(clock.delta_ns(t0, t1));
    }
    let wall_ns = clock.delta_ns(wall_start, clock.now());
    let bytes_moved = (total_bytes as u64).saturating_mul(iters as u64);

    ArmReport {
        arm: arm.into(),
        working_set_bytes: total_bytes,
        latency: ring.summarize(wall_ns, iters as u64),
        counters: counters.finish(bytes_moved, wall_ns),
        detail: json!({
            "segments": segments,
            "kv_recurrent": kv_recurrent,
            "borrowed_zero_copy_hits": borrowed_count,
            "owned_memcpy_hits": owned_copy_count,
        }),
    }
}

/// Microbenchmark L2-4: Multi-thread `L2Tier::get` tail latency isolated vs
/// under concurrent `L2Tier::admit_payload` + `L2Tier::stats` lock contention.
pub(crate) fn run_concurrent_get_vs_admit_contention(scale: &L2TierScale) -> BenchmarkReport {
    let topology = CacheTopology::detect();
    apply_thread_placement(ThreadRole::HotDecode);
    let clock = MonotonicClock::new();

    let entries = 32usize;
    let budget = (entries as u64).saturating_mul(scale.contention_entry_bytes as u64) * 2;
    let l2 = Arc::new(L2Tier::new(budget));
    let mut keys = Vec::with_capacity(entries);
    for i in 0..entries {
        let data = deterministic_bytes(i as u64 + 1, scale.contention_entry_bytes);
        let digest = segment_digest(&data);
        let key = l2_cache_key(MODEL_ID, STATE_ID, NAMESPACE, &[9, i as i32]);
        l2.admit_payload(
            key.clone(),
            2,
            &digest,
            &ExactStatePayload::full_state(data),
            None,
            L2Origin::Direct,
        )
        .expect("seed contention L2");
        keys.push(key);
    }
    let keys: Arc<[String]> = keys.into();

    let isolated = measure_get_contention(&l2, &keys, &clock, scale, false);
    let contended = measure_get_contention(&l2, &keys, &clock, scale, true);
    let delta = DeltaSummary::compare(&isolated, &contended);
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
        test: "l2_concurrent_get_vs_admit_contention".to_string(),
        mode: scale.mode.to_string(),
        topology,
        arms: vec![isolated, contended],
        deltas: vec![delta],
        thresholds,
        violations,
        passed,
    };
    report.emit();
    report
}

fn measure_get_contention(
    l2: &Arc<L2Tier>,
    keys: &Arc<[String]>,
    clock: &MonotonicClock,
    scale: &L2TierScale,
    with_writers: bool,
) -> ArmReport {
    let stop = Arc::new(AtomicBool::new(false));
    let admits_done = Arc::new(AtomicU64::new(0));
    let stats_done = Arc::new(AtomicU64::new(0));
    let writers = usize::from(with_writers) * 2;
    let ready = Arc::new(Barrier::new(scale.contention_readers + writers));

    let mut bg = Vec::new();
    for r in 1..scale.contention_readers {
        let l2 = Arc::clone(l2);
        let keys = Arc::clone(keys);
        let ready = Arc::clone(&ready);
        let stop = Arc::clone(&stop);
        bg.push(std::thread::spawn(move || {
            apply_thread_placement(ThreadRole::Worker(r));
            ready.wait();
            let mut idx = r;
            while !stop.load(Ordering::Acquire) {
                let hit = l2.get(&keys[idx % keys.len()]);
                black_box(hit.map(|h| h.token_count));
                idx = idx.wrapping_add(1);
            }
        }));
    }

    if with_writers {
        let l2_w = Arc::clone(l2);
        let ready_w = Arc::clone(&ready);
        let stop_w = Arc::clone(&stop);
        let admits_w = Arc::clone(&admits_done);
        let entry_bytes = scale.contention_entry_bytes;
        bg.push(std::thread::spawn(move || {
            apply_thread_placement(ThreadRole::BackgroundSpill(0));
            let payload_data = deterministic_bytes(0x7777, entry_bytes);
            let digest = segment_digest(&payload_data);
            let payload = ExactStatePayload::full_state(payload_data);
            ready_w.wait();
            let mut seq = 0i32;
            while !stop_w.load(Ordering::Acquire) {
                let key = l2_cache_key(MODEL_ID, STATE_ID, NAMESPACE, &[99, seq % 8]);
                let _ = l2_w.admit_payload(key, 2, &digest, &payload, None, L2Origin::FromL3);
                admits_w.fetch_add(1, Ordering::Relaxed);
                seq = seq.wrapping_add(1);
            }
        }));

        let l2_s = Arc::clone(l2);
        let ready_s = Arc::clone(&ready);
        let stop_s = Arc::clone(&stop);
        let stats_s = Arc::clone(&stats_done);
        bg.push(std::thread::spawn(move || {
            apply_thread_placement(ThreadRole::BackgroundSpill(1));
            ready_s.wait();
            while !stop_s.load(Ordering::Acquire) {
                black_box(l2_s.stats().entries);
                stats_s.fetch_add(1, Ordering::Relaxed);
            }
        }));
    }

    let mut ring = SampleRing::new(NonZeroUsize::new(scale.contention_iters.max(1)).expect("nz"));
    ready.wait();
    let counters = HardwareCounterSession::start();
    let wall_start = clock.now();
    for i in 0..scale.contention_iters {
        let t0 = clock.now();
        let hit = l2.get(&keys[i % keys.len()]);
        let t1 = clock.now();
        black_box(hit.map(|h| h.token_count));
        ring.record(clock.delta_ns(t0, t1));
    }
    let wall_ns = clock.delta_ns(wall_start, clock.now());
    stop.store(true, Ordering::Release);
    for handle in bg {
        handle.join().expect("contention thread joined");
    }

    ArmReport {
        arm: if with_writers {
            "concurrent_get_under_admit_and_stats".to_string()
        } else {
            "isolated_concurrent_get".to_string()
        },
        working_set_bytes: keys.len() * scale.contention_entry_bytes,
        latency: ring.summarize(wall_ns, scale.contention_iters as u64),
        counters: counters.finish(0, wall_ns),
        detail: json!({
            "reader_threads": scale.contention_readers,
            "concurrent_admits": admits_done.load(Ordering::Acquire),
            "concurrent_stats_polls": stats_done.load(Ordering::Acquire),
        }),
    }
}
