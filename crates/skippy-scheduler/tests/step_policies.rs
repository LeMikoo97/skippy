//! The planned step policies replayed on the four workloads of the
//! scheduling design (c4-short waves, the c4-long-output first wave, the
//! 4,096-deep hit/miss mix at 4 lanes, 16 lanes at depth). The plan each
//! makes is pinned in evals/skippy-step-policy-fixtures.json; set
//! SKIPPY_STEP_FIXTURES_WRITE=1 to rewrite it after a deliberate change.

#[path = "support/steps.rs"]
mod steps;

use std::collections::BTreeMap;
use std::path::PathBuf;
use std::time::Duration;

use serde::{Deserialize, Serialize};
use skippy_scheduler::step_plan::{
    CacheIoCostTerms, FixedStepCost, PartitionParams, SetupAwarePartition, StallCap, StepCostTerms,
    StepPolicy, Ubatch,
};
use std::num::NonZeroUsize;
use steps::{StepRequest, StepSimConfig, StepSimReport, simulate_steps};

const MISS_TOKENS: usize = 4_620;
const SHARED_PREFIX: usize = 4_096;
const SHORT_PROMPT: usize = 524;
const STALL_CAP: Duration = Duration::from_millis(250);

/// Prefix families of the 4-lane pool points, in send order.
const PREFIX4: [usize; 16] = [0, 1, 2, 1, 1, 1, 2, 0, 1, 3, 0, 2, 2, 3, 1, 3];
/// Prefix families of c16-depth4096, in send order.
const PREFIX16: [usize; 32] = [
    0, 1, 2, 3, 4, 4, 5, 6, 1, 7, 8, 9, 10, 11, 3, 12, 13, 4, 8, 2, 5, 8, 14, 1, 8, 14, 3, 3, 10,
    7, 6, 15,
];

fn short(id: String, output_tokens: u32) -> StepRequest {
    StepRequest {
        id,
        restored: 0,
        prompt_tokens: SHORT_PROMPT,
        output_tokens,
    }
}

/// Requests sent round-robin across `lanes`: request i on lane i % lanes.
fn round_robin(lanes: usize, requests: Vec<StepRequest>) -> Vec<Vec<StepRequest>> {
    let mut out = vec![Vec::new(); lanes];
    requests
        .into_iter()
        .enumerate()
        .for_each(|(index, request)| out[index % lanes].push(request));
    out
}

/// A prompt of a family seen before restores the shared prefix; the first
/// of each family prefills all of it.
fn prefixed(families: &[usize]) -> Vec<StepRequest> {
    let mut seen = std::collections::BTreeSet::new();
    families
        .iter()
        .enumerate()
        .map(|(index, &family)| {
            let hit = !seen.insert(family);
            StepRequest {
                id: format!("{}{index:02}", if hit { 'h' } else { 'm' }),
                restored: if hit { SHARED_PREFIX } else { 0 },
                prompt_tokens: if hit { SHORT_PROMPT } else { MISS_TOKENS },
                output_tokens: 128,
            }
        })
        .collect()
}

fn workloads() -> Vec<(&'static str, Vec<Vec<StepRequest>>)> {
    vec![
        (
            "c4-short",
            round_robin(4, (0..16).map(|i| short(format!("s{i:02}"), 128)).collect()),
        ),
        (
            "c4-long-output",
            round_robin(4, (0..4).map(|i| short(format!("l{i}"), 512)).collect()),
        ),
        ("pool32k-c4", round_robin(4, prefixed(&PREFIX4))),
        ("c16-depth4096", round_robin(16, prefixed(&PREFIX16))),
    ]
}

fn policies() -> Vec<(&'static str, PartitionParams)> {
    vec![
        (
            "shortest_first",
            PartitionParams {
                stall_cap: StallCap::FIXED_DEFAULT,
                ..PartitionParams::shortest_first()
            },
        ),
        (
            "co_finish",
            PartitionParams {
                stall_cap: StallCap::FIXED_DEFAULT,
                ..PartitionParams::co_finish()
            },
        ),
    ]
}

fn run(params: PartitionParams, lanes: Vec<Vec<StepRequest>>) -> StepSimReport {
    let mut policy = SetupAwarePartition::new(params);
    let mut cost = FixedStepCost::GB10_QWEN35_4B;
    simulate_steps(
        &mut policy as &mut dyn StepPolicy,
        &mut cost,
        &FixedStepCost::GB10_QWEN35_4B,
        lanes,
        StepSimConfig::default(),
        20_000,
    )
    .unwrap()
}

#[derive(Debug, Serialize, Deserialize, PartialEq)]
struct Pinned {
    steps: usize,
    digest: String,
    first_steps: Vec<String>,
    max_stall_ms: f64,
    end_ms: f64,
    first_token_ms: BTreeMap<String, f64>,
}

#[derive(Debug, Serialize, Deserialize)]
struct Fixtures {
    schema_version: u32,
    cases: BTreeMap<String, Pinned>,
}

fn millis(duration: Duration) -> f64 {
    (duration.as_secs_f64() * 10_000.0).round() / 10.0
}

fn pin(report: &StepSimReport) -> Pinned {
    Pinned {
        steps: report.steps.len(),
        digest: format!("{:016x}", report.digest()),
        first_steps: report
            .steps
            .iter()
            .take(24)
            .map(|step| step.compact())
            .collect(),
        max_stall_ms: millis(report.max_stall()),
        end_ms: millis(report.end()),
        first_token_ms: report
            .requests
            .iter()
            .map(|(id, metrics)| (id.clone(), millis(metrics.first_token.unwrap_or_default())))
            .collect(),
    }
}

fn fixtures_path() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../evals/skippy-step-policy-fixtures.json")
}

#[test]
fn planned_policies_replay_their_pinned_plans() {
    let mut actual = BTreeMap::new();
    for (workload, lanes) in workloads() {
        for (name, params) in policies() {
            let report = run(params, lanes.clone());
            assert!(
                report
                    .requests
                    .values()
                    .all(|metrics| metrics.first_token.is_some() && metrics.last_token.is_some()),
                "{workload}/{name}: a request never finished"
            );
            assert!(
                report.max_stall() <= STALL_CAP,
                "{workload}/{name}: a step stalled generating requests {:?}",
                report.max_stall()
            );
            actual.insert(format!("{workload}/{name}"), pin(&report));
        }
    }
    let path = fixtures_path();
    if std::env::var_os("SKIPPY_STEP_FIXTURES_WRITE").is_some() {
        let fixtures = Fixtures {
            schema_version: 1,
            cases: actual,
        };
        std::fs::write(
            &path,
            serde_json::to_string_pretty(&fixtures).unwrap() + "\n",
        )
        .unwrap();
        return;
    }
    let pinned: Fixtures = serde_json::from_str(&std::fs::read_to_string(&path).unwrap()).unwrap();
    assert_eq!(pinned.schema_version, 1);
    assert_eq!(
        pinned.cases.keys().collect::<Vec<_>>(),
        actual.keys().collect::<Vec<_>>()
    );
    for (case, want) in &pinned.cases {
        let got = &actual[case];
        assert_eq!(got.steps, want.steps, "{case}: step count");
        assert_eq!(got.first_steps, want.first_steps, "{case}: first steps");
        assert_eq!(got.digest, want.digest, "{case}: plan sequence");
        assert!((got.max_stall_ms - want.max_stall_ms).abs() < 0.2, "{case}");
        assert!((got.end_ms - want.end_ms).abs() < 0.2, "{case}");
    }
}

/// Co-finish's barrier never strands the oldest prompt: on the hit/miss
/// mixes every miss reaches its first token within a bounded number of steps
/// of being sent.
#[test]
fn the_barrier_never_starves_a_held_miss() {
    for (workload, lanes) in workloads().into_iter().skip(2) {
        let report = run(PartitionParams::co_finish(), lanes);
        let worst = report
            .requests
            .iter()
            .filter(|(id, _)| id.starts_with('m'))
            .map(|(_, metrics)| metrics.first_token.unwrap() - metrics.sent)
            .max()
            .unwrap();
        assert!(
            worst < Duration::from_secs(30),
            "{workload}: a miss waited {worst:?}"
        );
    }
}

#[test]
fn the_simulation_is_deterministic() {
    let (_, lanes) = workloads().remove(2);
    let one = run(PartitionParams::co_finish(), lanes.clone());
    let two = run(PartitionParams::co_finish(), lanes);
    assert_eq!(one.digest(), two.digest());
}

fn sim_metrics(report: &StepSimReport) -> (f64, f64) {
    let mut ttfts: Vec<f64> = report
        .requests
        .values()
        .map(|metrics| (metrics.first_token.unwrap() - metrics.sent).as_secs_f64() * 1_000.0)
        .collect();
    ttfts.sort_by(f64::total_cmp);
    let ttft_p50 = ttfts[ttfts.len() / 2];
    let total_tokens: f64 = report
        .requests
        .values()
        .map(|metrics| f64::from(metrics.tokens))
        .sum();
    let tok_s = total_tokens / report.end().as_secs_f64();
    (ttft_p50, tok_s)
}

#[test]
fn auto_stall_cap_is_pareto_superior_on_qwen38_and_zero_loss_on_m3_ultra_and_pool16k() {
    let qwen38_trace = FixedStepCost {
        terms: StepCostTerms {
            fixed: 24.0,
            per_decode_row: 8.75,
            per_prompt_token: 1.06,
            per_prompt: 72.3,
            mixed: 37.0,
            mixed_per_decode_row: 6.0,
            mixed_per_prompt_token: 0.0,
            depth_per_decode_row: 0.0,
            depth_per_prompt_token: 0.0,
            per_ubatch: 0.0,
            per_verify_row: 0.0,
        },
        mix_gains: None,
        one_row: 1.65,
        ubatch: Ubatch::new(NonZeroUsize::new(2_048).unwrap()),
        cache_io: CacheIoCostTerms::DEFAULT,
    };
    let m3_ultra = FixedStepCost {
        terms: StepCostTerms {
            fixed: 7.8,
            per_decode_row: 0.70,
            per_prompt_token: 0.43,
            per_prompt: 5.0,
            mixed: 4.2,
            mixed_per_decode_row: 1.4,
            mixed_per_prompt_token: 0.0,
            depth_per_decode_row: 0.32,
            depth_per_prompt_token: 0.02,
            per_ubatch: 10.0,
            per_verify_row: 0.0,
        },
        mix_gains: None,
        one_row: -0.60,
        ubatch: Ubatch::DEFAULT,
        cache_io: CacheIoCostTerms::DEFAULT,
    };
    let pool16k_families = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 0, 1, 2, 3, 4];
    let c4_short = round_robin(4, (0..16).map(|i| short(format!("s{i:02}"), 128)).collect());
    let c16_depth0 = round_robin(
        16,
        (0..32).map(|i| short(format!("d{i:02}"), 128)).collect(),
    );
    let pool16k = round_robin(4, prefixed(&pool16k_families));
    let sim_cfg = StepSimConfig {
        output_bounds: true,
        ..StepSimConfig::default()
    };
    let run_cost = |stall_cap: StallCap, truth: &FixedStepCost, lanes: Vec<Vec<StepRequest>>| {
        let mut policy = SetupAwarePartition::new(PartitionParams {
            stall_cap,
            ..PartitionParams::shortest_first()
        });
        let mut cost = *truth;
        simulate_steps(
            &mut policy as &mut dyn StepPolicy,
            &mut cost,
            truth,
            lanes,
            sim_cfg,
            20_000,
        )
        .unwrap()
    };

    let qwen38_nominal = FixedStepCost {
        terms: StepCostTerms {
            fixed: 25.0,
            per_decode_row: 8.75,
            per_prompt_token: 1.15,
            per_prompt: 25.0,
            mixed: 37.0,
            mixed_per_decode_row: 6.0,
            mixed_per_prompt_token: 0.0,
            depth_per_decode_row: 0.0,
            depth_per_prompt_token: 0.0,
            per_ubatch: 0.0,
            per_verify_row: 0.0,
        },
        mix_gains: None,
        one_row: 0.65,
        ubatch: Ubatch::new(NonZeroUsize::new(2_048).unwrap()),
        cache_io: CacheIoCostTerms::DEFAULT,
    };
    for (name, lanes) in [
        ("c4-short", c4_short.clone()),
        ("c16-depth0", c16_depth0.clone()),
    ] {
        let fixed = run_cost(StallCap::FIXED_DEFAULT, &qwen38_trace, lanes.clone());
        let auto = run_cost(StallCap::DEFAULT, &qwen38_trace, lanes);
        let (fixed_ttft, fixed_tok_s) = sim_metrics(&fixed);
        let (auto_ttft, auto_tok_s) = sim_metrics(&auto);
        assert!(
            auto_ttft < fixed_ttft && auto_tok_s >= fixed_tok_s,
            "trace-{name}: auto ({auto_ttft:.1} ms, {auto_tok_s:.2} tok/s) vs fixed ({fixed_ttft:.1} ms, {fixed_tok_s:.2} tok/s)"
        );
        let fragmented = auto.steps.iter().any(|step| {
            step.chunks
                .iter()
                .any(|&(_, tokens)| tokens == 256 || tokens == 12)
        });
        assert!(!fragmented, "trace-{name}: 524-token prompts fragmented");
    }

    for (name, lanes) in [
        ("c4-short", c4_short.clone()),
        ("c16-depth0", c16_depth0),
        ("pool16k", pool16k.clone()),
    ] {
        let auto = run_cost(StallCap::DEFAULT, &qwen38_nominal, lanes);
        let sub_grid_orphans = auto
            .steps
            .iter()
            .flat_map(|step| step.chunks.iter())
            .filter(|&&(_, tokens)| tokens < 64)
            .count();
        assert_eq!(
            sub_grid_orphans, 0,
            "nominal-{name}: sub-grid orphan chunks remained"
        );
    }

    for (label, truth, lanes) in [
        ("qwen38-pool16k", &qwen38_trace, pool16k.clone()),
        ("m3-c4-short", &m3_ultra, c4_short),
        ("m3-pool16k", &m3_ultra, pool16k),
    ] {
        let fixed = run_cost(StallCap::FIXED_DEFAULT, truth, lanes.clone());
        let auto = run_cost(StallCap::DEFAULT, truth, lanes);
        let (_, fixed_tok_s) = sim_metrics(&fixed);
        let (_, auto_tok_s) = sim_metrics(&auto);
        assert!(
            auto_tok_s >= fixed_tok_s * 0.999,
            "{label}: auto {auto_tok_s:.2} < fixed {fixed_tok_s:.2}"
        );
    }
}
