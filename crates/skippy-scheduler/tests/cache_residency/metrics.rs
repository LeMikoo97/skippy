use std::io::Write;

use serde::Serialize;

use super::counters::HardwareCounterSnapshot;
use super::platform::CacheTopology;

#[derive(Debug, Clone, Default, Serialize)]
pub(crate) struct LatencySummary {
    pub(crate) samples: usize,
    pub(crate) p50_ns: u64,
    pub(crate) p99_ns: u64,
    pub(crate) p999_ns: u64,
    pub(crate) min_ns: u64,
    pub(crate) max_ns: u64,
    pub(crate) mean_ns: f64,
    pub(crate) p99_p50_ratio: f64,
    pub(crate) throughput_ops_sec: f64,
    pub(crate) wall_ns: u64,
}

#[derive(Debug, Clone, Serialize)]
pub(crate) struct ArmReport {
    pub(crate) arm: String,
    pub(crate) working_set_bytes: usize,
    pub(crate) latency: LatencySummary,
    pub(crate) counters: HardwareCounterSnapshot,
    pub(crate) detail: serde_json::Value,
}

#[derive(Debug, Clone, Serialize)]
pub(crate) struct DeltaSummary {
    pub(crate) baseline_arm: String,
    pub(crate) candidate_arm: String,
    pub(crate) p50_inflation_pct: f64,
    pub(crate) p99_inflation_pct: f64,
    pub(crate) throughput_delta_pct: f64,
    pub(crate) p99_p50_ratio_baseline: f64,
    pub(crate) p99_p50_ratio_candidate: f64,
}

impl DeltaSummary {
    pub(crate) fn compare(baseline: &ArmReport, candidate: &ArmReport) -> Self {
        let pct = |base: f64, cand: f64| -> f64 {
            if base <= 0.0 {
                0.0
            } else {
                ((cand - base) / base) * 100.0
            }
        };
        Self {
            baseline_arm: baseline.arm.clone(),
            candidate_arm: candidate.arm.clone(),
            p50_inflation_pct: pct(
                baseline.latency.p50_ns as f64,
                candidate.latency.p50_ns as f64,
            ),
            p99_inflation_pct: pct(
                baseline.latency.p99_ns as f64,
                candidate.latency.p99_ns as f64,
            ),
            throughput_delta_pct: pct(
                baseline.latency.throughput_ops_sec,
                candidate.latency.throughput_ops_sec,
            ),
            p99_p50_ratio_baseline: baseline.latency.p99_p50_ratio,
            p99_p50_ratio_candidate: candidate.latency.p99_p50_ratio,
        }
    }
}

#[derive(Debug, Clone, Serialize)]
pub(crate) struct ThresholdSpec {
    pub(crate) max_p99_p50_ratio: Option<f64>,
    pub(crate) max_p99_inflation_pct: Option<f64>,
    pub(crate) min_throughput_delta_pct: Option<f64>,
    pub(crate) strict_enforcement: bool,
}

impl ThresholdSpec {
    pub(crate) fn with_env_overrides(mut self) -> Self {
        if let Some(value) = env_f64("SKIPPY_BENCH_MAX_P99_P50") {
            self.max_p99_p50_ratio = Some(value);
        }
        if let Some(value) = env_f64("SKIPPY_BENCH_MAX_LATENCY_INFLATION_PCT") {
            self.max_p99_inflation_pct = Some(value);
        }
        if let Some(value) = env_f64("SKIPPY_BENCH_MIN_THROUGHPUT_DELTA_PCT") {
            self.min_throughput_delta_pct = Some(value);
        }
        if let Ok(strict) = std::env::var("SKIPPY_BENCH_STRICT") {
            match strict.trim() {
                "1" | "true" => self.strict_enforcement = true,
                "0" | "false" => self.strict_enforcement = false,
                _ => {}
            }
        }
        self
    }

    pub(crate) fn evaluate(&self, delta: &DeltaSummary) -> Vec<String> {
        let mut violations = Vec::new();
        if let Some(max_ratio) = self.max_p99_p50_ratio
            && delta.p99_p50_ratio_candidate > max_ratio
        {
            violations.push(format!(
                "{}: p99/p50 ratio {:.2} exceeds threshold {:.2}",
                delta.candidate_arm, delta.p99_p50_ratio_candidate, max_ratio
            ));
        }
        if let Some(max_inflation) = self.max_p99_inflation_pct
            && delta.p99_inflation_pct > max_inflation
        {
            violations.push(format!(
                "{} vs {}: p99 latency inflation {:.1}% exceeds threshold {:.1}%",
                delta.candidate_arm, delta.baseline_arm, delta.p99_inflation_pct, max_inflation
            ));
        }
        if let Some(min_tp_delta) = self.min_throughput_delta_pct
            && delta.throughput_delta_pct < min_tp_delta
        {
            violations.push(format!(
                "{} vs {}: throughput delta {:.1}% below threshold {:.1}%",
                delta.candidate_arm, delta.baseline_arm, delta.throughput_delta_pct, min_tp_delta
            ));
        }
        violations
    }
}

#[derive(Debug, Clone, Serialize)]
pub(crate) struct BenchmarkReport {
    pub(crate) schema: u32,
    pub(crate) test: String,
    pub(crate) mode: String,
    pub(crate) topology: CacheTopology,
    pub(crate) arms: Vec<ArmReport>,
    pub(crate) deltas: Vec<DeltaSummary>,
    pub(crate) thresholds: ThresholdSpec,
    pub(crate) violations: Vec<String>,
    pub(crate) passed: bool,
}

impl BenchmarkReport {
    pub(crate) fn emit(&self) {
        let json = serde_json::to_string(self).expect("serialize cache residency report");
        println!("SKIPPY_CACHE_RESIDENCY_JSON: {json}");
        if let Ok(path) = std::env::var("SKIPPY_BENCH_JSON_OUT")
            && !path.trim().is_empty()
            && let Ok(mut file) = std::fs::OpenOptions::new()
                .create(true)
                .append(true)
                .open(path)
        {
            let _ = writeln!(file, "{json}");
        }
    }

    pub(crate) fn assert_thresholds(&self) {
        if self.thresholds.strict_enforcement {
            assert!(
                self.violations.is_empty(),
                "{} failed threshold checks:\n{}",
                self.test,
                self.violations.join("\n")
            );
        }
    }
}

fn env_f64(key: &str) -> Option<f64> {
    std::env::var(key).ok()?.trim().parse::<f64>().ok()
}
