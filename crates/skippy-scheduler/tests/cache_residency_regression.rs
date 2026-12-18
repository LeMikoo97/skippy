//! Permanent L3/SLC cache-residency and tail-latency regression suite.
//!
//! Fast CI-safe smoke tests run by default under `just test` / `cargo test`.
//! Full hardware-scale L3/SLC microbenchmarks are gated behind `#[ignore]` so
//! shared CI runners stay flake-free while remaining one command away via
//! `just cache-residency-bench` (or `just cache-residency-bench-counters`).

#[path = "cache_residency/clock.rs"]
mod clock;
#[path = "cache_residency/counters.rs"]
mod counters;
#[path = "cache_residency/metrics.rs"]
mod metrics;
#[path = "cache_residency/noisy_neighbor.rs"]
mod noisy_neighbor;
#[path = "cache_residency/platform.rs"]
mod platform;
#[path = "cache_residency/residency_dispatch.rs"]
mod residency_dispatch;
#[path = "cache_residency/set_aliasing.rs"]
mod set_aliasing;

use std::num::NonZeroUsize;

use clock::{MonotonicClock, SampleRing};
use metrics::{DeltaSummary, ThresholdSpec};
use platform::CacheTopology;

#[test]
fn ring_buffer_records_percentiles_and_enforces_thresholds() {
    let clock = MonotonicClock::new();
    let t0 = clock.now();
    let t1 = clock.now();
    assert!(clock.delta_ns(t0, t1) < 1_000_000_000);

    let mut ring = SampleRing::new(NonZeroUsize::new(100).expect("non-zero"));
    for i in 1..=120u64 {
        ring.record(i * 10);
    }
    // Capacity is 100, so oldest 20 samples wrapped and newest 21..=120 remain.
    assert_eq!(ring.len(), 100);
    let summary = ring.summarize(1_000_000, 100);
    assert_eq!(summary.samples, 100);
    assert_eq!(summary.min_ns, 210);
    assert_eq!(summary.max_ns, 1200);
    assert_eq!(summary.p50_ns, 700);
    assert_eq!(summary.p99_ns, 1190);
    assert_eq!(summary.p999_ns, 1200);
    assert!(summary.p99_p50_ratio > 1.6 && summary.p99_p50_ratio < 1.8);

    ring.reset();
    assert_eq!(ring.len(), 0);

    let delta = DeltaSummary {
        baseline_arm: "base".into(),
        candidate_arm: "cand".into(),
        p50_inflation_pct: 10.0,
        p99_inflation_pct: 45.0,
        throughput_delta_pct: -20.0,
        p99_p50_ratio_baseline: 1.2,
        p99_p50_ratio_candidate: 4.0,
    };
    let strict = ThresholdSpec {
        max_p99_p50_ratio: Some(3.0),
        max_p99_inflation_pct: Some(30.0),
        min_throughput_delta_pct: Some(-10.0),
        strict_enforcement: true,
    };
    let violations = strict.evaluate(&delta);
    assert_eq!(violations.len(), 3);
}

#[test]
fn noisy_neighbor_eviction_ci_smoke() {
    let report = noisy_neighbor::run(noisy_neighbor::NoisyNeighborParams::ci_smoke());
    assert_eq!(report.arms.len(), 2);
    assert_eq!(report.deltas.len(), 1);
    assert!(report.arms.iter().all(|arm| arm.latency.samples == 32));
    assert!(
        report.arms[1].detail["neighbor_spill_waves"]
            .as_u64()
            .unwrap_or(0)
            >= 1
    );
}

#[test]
fn cache_set_aliasing_ci_smoke() {
    let report = set_aliasing::run(set_aliasing::SetAliasingParams::ci_smoke());
    assert_eq!(report.arms.len(), 6);
    assert_eq!(report.deltas.len(), 3);
    assert!(report.arms.iter().all(|arm| arm.latency.samples == 16));
}

#[test]
fn residency_blind_dispatch_ci_smoke() {
    let report = residency_dispatch::run(residency_dispatch::ResidencyDispatchParams::ci_smoke());
    assert_eq!(report.arms.len(), 2);
    assert_eq!(report.deltas.len(), 1);
    for arm in &report.arms {
        assert!(arm.latency.samples > 0);
        assert!(arm.detail["cold_tasks_completed"].as_u64().unwrap_or(0) >= 1);
    }
}

#[test]
#[ignore = "hardware L3/SLC microbenchmark; run via `just cache-residency-bench`"]
fn bench_noisy_neighbor_eviction() {
    let topology = CacheTopology::detect();
    let report = noisy_neighbor::run(noisy_neighbor::NoisyNeighborParams::full_hardware(
        &topology,
    ));
    assert_eq!(report.arms.len(), 2);
    assert!(
        report.arms[1].detail["neighbor_bytes_streamed"]
            .as_u64()
            .unwrap_or(0)
            >= report.topology.llc_bytes as u64,
        "noisy neighbor must stream >100% of LLC"
    );
    report.assert_thresholds();
}

#[test]
#[ignore = "hardware L3/SLC microbenchmark; run via `just cache-residency-bench`"]
fn bench_cache_set_aliasing() {
    let topology = CacheTopology::detect();
    let report = set_aliasing::run(set_aliasing::SetAliasingParams::full_hardware(&topology));
    assert_eq!(report.arms.len(), 6);
    assert_eq!(report.deltas.len(), 3);
    report.assert_thresholds();
}

#[test]
#[ignore = "hardware L3/SLC microbenchmark; run via `just cache-residency-bench`"]
fn bench_residency_blind_dispatch() {
    let topology = CacheTopology::detect();
    let report = residency_dispatch::run(
        residency_dispatch::ResidencyDispatchParams::full_hardware(&topology),
    );
    assert_eq!(report.arms.len(), 2);
    assert!(
        report.arms[1].detail["cold_tasks_completed"]
            .as_u64()
            .unwrap_or(0)
            > 0,
        "residency-aware async staging must drain cold tasks without starvation"
    );
    report.assert_thresholds();
}
