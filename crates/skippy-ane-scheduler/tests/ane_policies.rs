//! Closed-loop deterministic simulator for `skippy_ane_scheduler::ane_plan` policies.

use skippy_ane_scheduler::ane_plan::{
    ActiveDispatch, AneCostModel, AneCostTerms, AneCostUnits, AneLimits, AneModelKey, AnePolicy,
    AnePriority, AneResidencyTier, AneShape, AneSlots, AneTarget, AneTransferBytes, AneView,
    AneWorkload, ContentionCap, FallbackWait, FixedAneCost, LatencyBoundedAnePolicy,
    LatencyBoundedParams, MaxWait, OnlineAneCost, WaitingDispatch, WorkBalancedAnePolicy,
};
use std::num::{NonZeroU32, NonZeroUsize};
use std::time::Duration;

#[derive(Clone, Debug)]
struct JobSpec {
    arrival: Duration,
    model: &'static str,
    workload: AneWorkload,
    priority: AnePriority,
    units: f64,
    exclusive_model: bool,
    can_fallback_cpu: bool,
    resident_warm: bool,
    cpu_duration: Duration,
}

struct RunningJob {
    id: usize,
    model: AneModelKey,
    workload: AneWorkload,
    units: AneCostUnits,
    exclusive_model: bool,
    started: Duration,
    finishes: Duration,
    shape: AneShape,
}

struct SimSummary {
    completed_ane: usize,
    completed_cpu: usize,
    makespan: Duration,
    interactive_max_wait: Duration,
    max_wait: Duration,
    max_concurrent: usize,
}

fn simulate(
    jobs: &[JobSpec],
    limits: AneLimits,
    truth: &FixedAneCost,
    policy: &mut dyn AnePolicy,
    cost: &mut dyn AneCostModel,
) -> SimSummary {
    let mut now = Duration::ZERO;
    let mut next_arrival = 0usize;
    let mut waiting: Vec<(usize, Duration, WaitingDispatch)> = Vec::new();
    let mut running: Vec<RunningJob> = Vec::new();
    let mut completed_ane = 0usize;
    let mut completed_cpu = 0usize;
    let mut interactive_max_wait = Duration::ZERO;
    let mut max_wait = Duration::ZERO;
    let mut max_concurrent = 0usize;
    let mut finish_max = Duration::ZERO;

    while next_arrival < jobs.len() || !waiting.is_empty() || !running.is_empty() {
        while next_arrival < jobs.len() && jobs[next_arrival].arrival <= now {
            let job = &jobs[next_arrival];
            waiting.push((
                next_arrival,
                job.arrival,
                WaitingDispatch {
                    order: next_arrival as u64,
                    model: AneModelKey::from_name(job.model),
                    workload: job.workload,
                    priority: job.priority,
                    units: AneCostUnits::new(job.units).unwrap(),
                    waited: Duration::ZERO,
                    exclusive_model: job.exclusive_model,
                    can_fallback_cpu: job.can_fallback_cpu,
                    resident_warm: job.resident_warm,
                    residency: AneResidencyTier::DeviceLocal,
                    transfer_bytes: AneTransferBytes::ZERO,
                },
            ));
            next_arrival += 1;
        }

        if !waiting.is_empty() {
            let active_view: Vec<ActiveDispatch> = running
                .iter()
                .map(|r| ActiveDispatch {
                    model: r.model,
                    workload: r.workload,
                    units: r.units,
                    elapsed: now.saturating_sub(r.started),
                    exclusive_model: r.exclusive_model,
                    residency: AneResidencyTier::DeviceLocal,
                    transfer_bytes: AneTransferBytes::ZERO,
                })
                .collect();
            let waiting_view: Vec<WaitingDispatch> = waiting
                .iter()
                .map(|&(_, arrived, mut item)| {
                    item.waited = now.saturating_sub(arrived);
                    item
                })
                .collect();
            let view = AneView::new(&active_view, &waiting_view, limits).unwrap();
            let decision = policy.plan(&view, cost).unwrap();

            let mut removed = vec![false; waiting.len()];
            let mut newly_started = Vec::new();
            for planned in decision.plan.dispatches() {
                removed[planned.waiting] = true;
                let (id, arrived, item) = waiting[planned.waiting];
                let waited = now.saturating_sub(arrived);
                max_wait = max_wait.max(waited);
                if item.priority == AnePriority::Interactive {
                    interactive_max_wait = interactive_max_wait.max(waited);
                }
                match planned.target {
                    AneTarget::CpuFallback => {
                        completed_cpu += 1;
                        finish_max = finish_max.max(now + jobs[id].cpu_duration);
                    }
                    AneTarget::Ane => {
                        newly_started.push((id, item));
                    }
                }
            }
            let total_conc =
                NonZeroUsize::new(running.len() + newly_started.len()).unwrap_or(NonZeroUsize::MIN);
            for (id, item) in newly_started {
                let shape = AneShape::at_concurrency(
                    item.workload,
                    item.units,
                    total_conc,
                    !item.resident_warm,
                );
                let took = truth.predict(&shape);
                running.push(RunningJob {
                    id,
                    model: item.model,
                    workload: item.workload,
                    units: item.units,
                    exclusive_model: item.exclusive_model,
                    started: now,
                    finishes: now + took,
                    shape,
                });
            }
            max_concurrent = max_concurrent.max(running.len());
            let mut idx = 0usize;
            waiting.retain(|_| {
                let keep = !removed[idx];
                idx += 1;
                keep
            });
        }

        let next_finish = running.iter().map(|r| r.finishes).min();
        let next_job = jobs.get(next_arrival).map(|j| j.arrival);
        let Some(next_time) = [next_finish, next_job].into_iter().flatten().min() else {
            break;
        };
        now = next_time.max(now);

        let mut i = 0;
        while i < running.len() {
            if running[i].finishes <= now {
                let done = running.swap_remove(i);
                let took = done.finishes.saturating_sub(done.started);
                cost.observe(&done.shape, took);
                policy.observe(&done.shape, took);
                finish_max = finish_max.max(done.finishes);
                completed_ane += 1;
                let _ = done.id;
            } else {
                i += 1;
            }
        }
    }

    SimSummary {
        completed_ane,
        completed_cpu,
        makespan: finish_max,
        interactive_max_wait,
        max_wait,
        max_concurrent,
    }
}

#[test]
fn latency_bounded_keeps_interactive_wait_low_under_mixed_multi_model_burst() {
    let truth = FixedAneCost {
        terms: AneCostTerms {
            fixed_ms: 0.6,
            per_unit_ms: 2.0,
            per_concurrent_ms: 1.5,
            concurrent_per_unit_ms: 0.8,
            cold_ms: 20.0,
            sequence_overhead_ms: 6.0,
            per_mib_ms: 0.005,
        },
    };
    let jobs = vec![
        JobSpec {
            arrival: Duration::ZERO,
            model: "depth",
            workload: AneWorkload::CoreMlGraph,
            priority: AnePriority::Background,
            units: 12.0,
            exclusive_model: true,
            can_fallback_cpu: false,
            resident_warm: true,
            cpu_duration: Duration::from_millis(80),
        },
        JobSpec {
            arrival: Duration::ZERO,
            model: "clip",
            workload: AneWorkload::CoreMlGraph,
            priority: AnePriority::Normal,
            units: 8.0,
            exclusive_model: true,
            can_fallback_cpu: false,
            resident_warm: true,
            cpu_duration: Duration::from_millis(50),
        },
        JobSpec {
            arrival: Duration::from_millis(1),
            model: "minilm",
            workload: AneWorkload::CoreMlGraph,
            priority: AnePriority::Interactive,
            units: 0.5,
            exclusive_model: true,
            can_fallback_cpu: false,
            resident_warm: true,
            cpu_duration: Duration::from_millis(4),
        },
        JobSpec {
            arrival: Duration::from_millis(1),
            model: "whisper",
            workload: AneWorkload::PackedSequence,
            priority: AnePriority::Normal,
            units: 6.0,
            exclusive_model: true,
            can_fallback_cpu: true,
            resident_warm: true,
            cpu_duration: Duration::from_millis(18),
        },
        JobSpec {
            arrival: Duration::from_millis(2),
            model: "depth",
            workload: AneWorkload::CoreMlGraph,
            priority: AnePriority::Background,
            units: 10.0,
            exclusive_model: true,
            can_fallback_cpu: false,
            resident_warm: true,
            cpu_duration: Duration::from_millis(75),
        },
    ];

    let limits = AneLimits {
        max_in_flight: AneSlots::new(NonZeroUsize::new(2).unwrap()),
        max_batch_pick: NonZeroUsize::new(2).unwrap(),
        max_per_model: NonZeroUsize::new(2).unwrap(),
    };
    let mut policy = LatencyBoundedAnePolicy::new(LatencyBoundedParams {
        contention_cap: ContentionCap::from_millis(NonZeroU32::new(15).unwrap()),
        max_wait: MaxWait::DEFAULT,
        fallback_wait: FallbackWait::IMMEDIATE,
        ..LatencyBoundedParams::default()
    });
    let mut cost = OnlineAneCost::default();
    let summary = simulate(&jobs, limits, &truth, &mut policy, &mut cost);

    assert_eq!(summary.completed_ane + summary.completed_cpu, jobs.len());
    assert!(summary.max_concurrent <= 2);
    assert!(
        summary.completed_cpu >= 1,
        "fallback-capable whisper job should shed to CPU while ANE slots are full"
    );
    assert!(
        summary.interactive_max_wait <= Duration::from_millis(25),
        "interactive MiniLM waited {:?}",
        summary.interactive_max_wait
    );
    assert!(cost.observed() >= 3);
}

#[test]
fn work_balanced_runs_non_exclusive_ocr_crops_across_all_ane_slots() {
    let truth = FixedAneCost::default();
    let jobs: Vec<JobSpec> = [1.0, 4.0, 2.0, 5.0, 3.0, 1.5]
        .into_iter()
        .map(|units| JobSpec {
            arrival: Duration::ZERO,
            model: "indra-rec",
            workload: AneWorkload::OcrLineBatch,
            priority: AnePriority::Normal,
            units,
            exclusive_model: false,
            can_fallback_cpu: false,
            resident_warm: true,
            cpu_duration: Duration::from_millis(20),
        })
        .collect();
    let limits = AneLimits {
        max_in_flight: AneSlots::new(NonZeroUsize::new(3).unwrap()),
        max_batch_pick: NonZeroUsize::new(3).unwrap(),
        max_per_model: NonZeroUsize::new(3).unwrap(),
    };
    let mut policy = WorkBalancedAnePolicy::default();
    let mut cost = OnlineAneCost::default();
    let summary = simulate(&jobs, limits, &truth, &mut policy, &mut cost);

    assert_eq!(summary.completed_ane, jobs.len());
    assert_eq!(summary.completed_cpu, 0);
    assert_eq!(summary.max_concurrent, 3);
    assert!(summary.makespan < Duration::from_millis(40));
    assert!(summary.max_wait < Duration::from_millis(25));
}
