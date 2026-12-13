use super::super::*;
use super::probe::Probe;
use std::num::{NonZeroU32, NonZeroUsize};
use std::time::Duration;

fn n(value: usize) -> NonZeroUsize {
    NonZeroUsize::new(value).unwrap()
}

fn limits() -> StepLimits {
    StepLimits {
        lanes: n(16),
        step_tokens: StepTokens::new(n(2_048)),
        grid: ChunkGrid::DEFAULT,
        min_chunk: MinChunk::DEFAULT,
        pool_room_tokens: None,
    }
}

fn generating(count: usize, context: usize) -> Vec<GeneratingRequest> {
    (0..count)
        .map(|_| GeneratingRequest {
            produced: 10,
            since_last_token: Duration::from_millis(1),
            output_bound: NonZeroU32::new(128),
            context_tokens: context,
        })
        .collect()
}

fn prompt(order: u64, remaining: usize, step: usize) -> WaitingPrompt {
    WaitingPrompt {
        order,
        remaining: n(remaining),
        done: 0,
        waited: Duration::from_millis(order),
        offer: Some(ChunkOffer::whole_or_part(n(remaining.min(step)))),
        capture: CaptureMode::Snapshot,
        output_bound: NonZeroU32::new(128),
        prefix: None,
        next_checkpoint: None,
    }
}

/// Deterministic xorshift, so property cases replay.
struct Cases(u64);

impl Cases {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }

    fn below(&mut self, bound: usize) -> usize {
        (self.next() % bound as u64) as usize
    }
}

fn random_view(cases: &mut Cases) -> (Vec<GeneratingRequest>, Vec<WaitingPrompt>) {
    let lanes = [4usize, 16][cases.below(2)];
    let g = cases.below(lanes);
    let context = [0usize, 600, 4_700][cases.below(3)];
    let gens: Vec<GeneratingRequest> = (0..g)
        .map(|_| GeneratingRequest {
            produced: cases.below(128) as u32,
            since_last_token: Duration::from_millis(cases.below(60) as u64),
            output_bound: NonZeroU32::new(128),
            context_tokens: context + cases.below(128),
        })
        .collect();
    let waiting = (0..cases.below(lanes - g + 1))
        .map(|order| {
            let remaining = [7usize, 133, 524, 4_620, 1 + cases.below(5_000)][cases.below(5)];
            let done = [0usize, 4_096, cases.below(300)][cases.below(3)];
            WaitingPrompt {
                order: order as u64,
                remaining: n(remaining),
                done,
                waited: Duration::from_millis(cases.below(6_000) as u64),
                offer: (cases.below(5) > 0)
                    .then(|| ChunkOffer::whole_or_part(n(remaining.min(2_048)))),
                capture: CaptureMode::Snapshot,
                output_bound: NonZeroU32::new(128),
                prefix: None,
                next_checkpoint: None,
            }
        })
        .collect();
    (gens, waiting)
}

fn decide(
    params: PartitionParams,
    gens: &[GeneratingRequest],
    waiting: &[WaitingPrompt],
) -> StepDecision {
    let view = StepView::new(gens, waiting, limits()).unwrap();
    SetupAwarePartition::new(params)
        .plan(&view, &FixedStepCost::GB10_QWEN35_4B)
        .unwrap()
}

#[test]
fn a_burst_with_nothing_generating_prefills_in_groups() {
    let waiting: Vec<_> = (0..4).map(|order| prompt(order, 524, 2_048)).collect();
    let decision = decide(PartitionParams::shortest_first(), &[], &waiting);
    let taken = decision.plan.chunks().len();
    assert!((2..4).contains(&taken), "took {taken}");
    assert_eq!(decision.class, StepClass::PromptOnly);
    assert!(
        decision
            .plan
            .chunks()
            .iter()
            .all(|chunk| chunk.tokens.get() == 524)
    );
}

#[test]
fn shortest_first_starts_the_hit_and_co_finish_holds_it_for_the_miss() {
    let gens = generating(3, 4_700);
    let waiting = [prompt(0, 4_620, 2_048), prompt(1, 524, 2_048)];
    let ssp = decide(PartitionParams::shortest_first(), &gens, &waiting);
    assert!(
        ssp.plan
            .chunks()
            .iter()
            .any(|chunk| chunk.prompt == 1 && chunk.tokens.get() == 524)
    );
    let cf = decide(PartitionParams::co_finish(), &gens, &waiting);
    assert!(
        cf.plan
            .chunks()
            .iter()
            .all(|chunk| !waiting[chunk.prompt].finishes_with(chunk.tokens.get())),
        "{cf:?}"
    );
}

#[test]
fn a_held_prompt_keeps_younger_ones_from_finishing_ahead_of_it() {
    // The oldest prompt's floor cannot fit under the cap; the younger ones'
    // finishing chunks wait for it.
    let gens = generating(15, 4_700);
    let waiting = [
        WaitingPrompt {
            offer: Some(ChunkOffer::whole(n(2_048))),
            ..prompt(0, 4_620, 2_048)
        },
        prompt(1, 133, 2_048),
    ];
    let cf = decide(PartitionParams::co_finish(), &gens, &waiting);
    assert_eq!(cf.class, StepClass::DecodeOnly, "{cf:?}");
    assert!(cf.plan.held().contains(&Held {
        prompt: 1,
        reason: HoldReason::Barrier
    }));
}

#[test]
fn every_plan_is_valid_and_keeps_under_the_stall_cap() {
    let cost = FixedStepCost::GB10_QWEN35_4B;
    let mut cases = Cases(0x1234_5678);
    let policies = [
        PartitionParams::shortest_first(),
        PartitionParams::co_finish(),
        PartitionParams {
            stall_cap: StallCap::from_millis(NonZeroU32::new(60).unwrap()),
            output_bound: OutputBoundHint::MaxTokens,
            ..PartitionParams::co_finish()
        },
    ];
    let mut checked = 0;
    (0..3_000).for_each(|_| {
        let (gens, waiting) = random_view(&mut cases);
        let Ok(view) = StepView::new(&gens, &waiting, limits()) else {
            return;
        };
        policies.iter().for_each(|&params| {
            let decision = SetupAwarePartition::new(params).plan(&view, &cost).unwrap();
            let plan = &decision.plan;
            let rebuilt = StepPlan::new(
                &view,
                plan.decode(),
                plan.chunks().to_vec(),
                plan.held().to_vec(),
            );
            assert_eq!(rebuilt.as_ref(), Ok(plan));
            if !gens.is_empty() && !plan.chunks().is_empty() {
                let price = MixOrSplit::price(
                    &cost,
                    gens.len(),
                    plan.prompt_tokens(),
                    plan.chunks().len(),
                    view.deepest_context(),
                );
                let stall = match plan.decode() {
                    DecodeRows::All => price.mixed.saturating_sub(price.decode_step),
                    DecodeRows::None => price.prompt_step,
                };
                if decision.predicted_stall > params.stall_cap.get() {
                    // Only the single-chunk aged-prompt liveness fallback may exceed stall_cap.
                    assert_eq!(plan.chunks().len(), 1, "{decision:?}");
                    let chosen = &waiting[plan.chunks()[0].prompt];
                    assert!(chosen.waited > params.age, "{decision:?}");
                    assert!(
                        plan.chunks()[0].tokens.get()
                            <= limits().min_chunk.get() + limits().grid.get(),
                        "{decision:?}"
                    );
                } else {
                    assert!(stall <= params.stall_cap.get());
                }
            }
            let offered = waiting
                .iter()
                .filter(|prompt| prompt.offer.is_some())
                .count();
            assert_eq!(plan.chunks().len() + plan.held().len(), offered);
            checked += 1;
        });
    });
    assert!(checked > 6_000);
}

#[test]
fn a_generating_request_that_waited_a_step_is_never_left_out() {
    let mut gens = generating(4, 0);
    gens[2].since_last_token = Duration::from_millis(200);
    let waiting = [prompt(0, 524, 2_048)];
    let decision = decide(PartitionParams::shortest_first(), &gens, &waiting);
    assert_eq!(decision.plan.decode(), DecodeRows::All);
}

/// The cost the planner minimises, written out again: every way to cut the
/// ordered prompts into consecutive groups, priced by the same group model.
fn brute_force_first_group(planner: &Probe<'_>, order: &[usize], aged: usize) -> (usize, f64) {
    let count = order.len();
    let compositions = 1usize << (count - 1);
    (0..compositions)
        .map(|mask| {
            let mut cost = 0.0;
            let mut start = 0;
            let mut first = None;
            (0..count).for_each(|end| {
                let cut_here = end == count - 1 || mask & (1 << end) != 0;
                if cut_here {
                    cost += planner.group_cost(&order[start..=end], start, count - start);
                    first.get_or_insert(end + 1);
                    start = end + 1;
                }
            });
            (first.unwrap(), cost)
        })
        .filter(|&(first, _)| first >= aged)
        .fold((0, f64::INFINITY), |best, candidate| {
            if candidate.1 < best.1 - 1e-9 {
                candidate
            } else {
                best
            }
        })
}

#[test]
fn the_partition_is_the_cheapest_over_every_grouping_of_small_cases() {
    let mut cases = Cases(0xabcdef);
    let mut compared = 0;
    (0..400).for_each(|_| {
        let (gens, waiting) = random_view(&mut cases);
        let Ok(view) = StepView::new(&gens, &waiting, limits()) else {
            return;
        };
        [
            PartitionParams::shortest_first(),
            PartitionParams::co_finish(),
        ]
        .iter()
        .for_each(|&params| {
            let probe = Probe::new(params, &view, &FixedStepCost::GB10_QWEN35_4B);
            let (order, aged) = probe.candidates();
            if order.is_empty() || order.len() > 6 {
                return;
            }
            let (first, cost) = brute_force_first_group(&probe, &order, aged);
            let (dp_first, dp_cost) = probe.first_group(&order, aged);
            assert!(
                (dp_cost - cost).abs() <= 1e-9 * cost.abs().max(1.0),
                "{dp_cost} vs {cost}"
            );
            assert_eq!(dp_first, first);
            compared += 1;
        });
    });
    assert!(compared > 100, "{compared}");
}

#[test]
fn a_held_prompt_goes_through_the_barrier_once_held_past_the_cap() {
    let gens = generating(15, 4_700);
    let view_at = |hit_waited: Duration| {
        vec![
            WaitingPrompt {
                offer: Some(ChunkOffer::whole(n(2_048))),
                ..prompt(0, 4_620, 2_048)
            },
            WaitingPrompt {
                waited: hit_waited,
                ..prompt(1, 133, 2_048)
            },
        ]
    };
    let mut policy = SetupAwarePartition::new(PartitionParams::co_finish());
    let cost = FixedStepCost::GB10_QWEN35_4B;
    let telemetry = |policy: &SetupAwarePartition, key: &str| {
        policy
            .telemetry()
            .into_iter()
            .find(|(name, _)| *name == key)
            .unwrap()
            .1
    };
    let first = view_at(Duration::from_millis(10));
    let view = StepView::new(&gens, &first, limits()).unwrap();
    let held = policy.plan(&view, &cost).unwrap();
    assert!(held.plan.chunks().is_empty(), "{held:?}");
    assert_eq!(telemetry(&policy, "holds_started"), 1.0);
    let later = view_at(Duration::from_millis(900));
    let view = StepView::new(&gens, &later, limits()).unwrap();
    assert!(policy.plan(&view, &cost).unwrap().plan.chunks().is_empty());
    assert_eq!(telemetry(&policy, "holds_started"), 1.0);
    assert!((telemetry(&policy, "hold_ms") - 890.0).abs() < 1.0);
    let overdue = view_at(Duration::from_millis(1_011));
    let view = StepView::new(&gens, &overdue, limits()).unwrap();
    let released = policy.plan(&view, &cost).unwrap();
    assert!(
        released
            .plan
            .chunks()
            .iter()
            .any(|chunk| chunk.prompt == 1 && chunk.tokens.get() == 133),
        "{released:?}"
    );
    assert_eq!(telemetry(&policy, "holds_capped"), 1.0);
    assert!(released.predicted_stall <= StallCap::DEFAULT.get());
}

#[test]
fn shortest_first_has_no_hold_cap() {
    assert_eq!(PartitionParams::shortest_first().max_hold, None);
    assert_eq!(
        PartitionParams::co_finish().max_hold,
        Some(MaxHold::DEFAULT)
    );
}

#[test]
fn past_sixteen_waiting_prompts_an_aged_one_still_goes_first() {
    let gens = generating(2, 600);
    let mut waiting: Vec<WaitingPrompt> = (0..20).map(|order| prompt(order, 133, 2_048)).collect();
    waiting.push(WaitingPrompt {
        waited: PartitionParams::AGE + Duration::from_millis(1),
        ..prompt(20, 4_620, 2_048)
    });
    let limits = StepLimits {
        lanes: n(32),
        ..limits()
    };
    let view = StepView::new(&gens, &waiting, limits).unwrap();
    [
        PartitionParams::shortest_first(),
        PartitionParams::co_finish(),
    ]
    .into_iter()
    .for_each(|params| {
        let decision = SetupAwarePartition::new(params)
            .plan(&view, &FixedStepCost::GB10_QWEN35_4B)
            .unwrap();
        assert_eq!(
            decision.plan.chunks().first().map(|chunk| chunk.prompt),
            Some(20),
            "{decision:?}"
        );
        assert!(
            decision
                .plan
                .held()
                .iter()
                .any(|held| held.reason == HoldReason::LaterGroup)
        );
    });
}

#[test]
fn slow_host_advances_aged_prompt_at_min_chunk_without_tiny_slicing() {
    // Models a ~520 tok/s (~1.9 ms/tok) prefill host (e.g. M1 Ultra at 4k depth):
    // 256 tokens (~490 ms) exceeds the 250 ms stall cap. Fresh prompts respect
    // StallCap (DecodeOnly); once aged past AGE, progress resumes at MinChunk
    // (256 tokens) rather than starving or slicing into weight-bound 64-token steps.
    let slow_cost = FixedStepCost::linear(
        StepCostTerms {
            fixed: 15.0,
            per_decode_row: 1.5,
            per_prompt_token: 1.9,
            per_prompt: 4.0,
            mixed: 0.0,
            mixed_per_decode_row: 0.0,
            mixed_per_prompt_token: 0.0,
            depth_per_decode_row: 1.0,
            depth_per_prompt_token: 0.0,
            per_ubatch: 0.0,
        },
        Ubatch::DEFAULT,
    );
    let gens = generating(1, 4_620);
    let fresh = [prompt(0, 4_620, 2_048), prompt(1, 4_620, 2_048)];
    let fresh_view = StepView::new(&gens, &fresh, limits()).unwrap();
    let fresh_decision = SetupAwarePartition::new(PartitionParams::shortest_first())
        .plan(&fresh_view, &slow_cost)
        .unwrap();
    assert_eq!(fresh_decision.class, StepClass::DecodeOnly);

    let aged = [
        WaitingPrompt {
            waited: PartitionParams::AGE + Duration::from_millis(1),
            ..prompt(0, 4_620, 2_048)
        },
        WaitingPrompt {
            waited: PartitionParams::AGE + Duration::from_millis(1),
            ..prompt(1, 4_620, 2_048)
        },
    ];
    let aged_view = StepView::new(&gens, &aged, limits()).unwrap();
    let aged_decision = SetupAwarePartition::new(PartitionParams::shortest_first())
        .plan(&aged_view, &slow_cost)
        .unwrap();
    assert_eq!(aged_decision.plan.chunks().len(), 1, "{aged_decision:?}");
    assert_eq!(
        aged_decision.plan.chunks()[0].tokens.get(),
        MinChunk::DEFAULT.get()
    );
}

#[test]
fn aged_prompt_makes_minimum_progress_when_min_chunk_exceeds_stall_cap() {
    // Even a 64-token chunk (~650 ms) exceeds the 250 ms stall cap.
    let very_slow_cost = FixedStepCost::linear(
        StepCostTerms {
            fixed: 15.0,
            per_decode_row: 2.0,
            per_prompt_token: 10.0,
            per_prompt: 4.0,
            mixed: 0.0,
            mixed_per_decode_row: 0.0,
            mixed_per_prompt_token: 0.0,
            depth_per_decode_row: 1.0,
            depth_per_prompt_token: 0.0,
            per_ubatch: 0.0,
        },
        Ubatch::DEFAULT,
    );
    let gens = generating(1, 4_620);
    let fresh = [prompt(0, 4_620, 2_048)];
    let fresh_view = StepView::new(&gens, &fresh, limits()).unwrap();
    let fresh_decision = SetupAwarePartition::new(PartitionParams::shortest_first())
        .plan(&fresh_view, &very_slow_cost)
        .unwrap();
    assert_eq!(fresh_decision.class, StepClass::DecodeOnly);

    let aged = [WaitingPrompt {
        waited: PartitionParams::AGE + Duration::from_millis(1),
        ..prompt(0, 4_620, 2_048)
    }];
    let aged_view = StepView::new(&gens, &aged, limits()).unwrap();
    let aged_decision = SetupAwarePartition::new(PartitionParams::shortest_first())
        .plan(&aged_view, &very_slow_cost)
        .unwrap();
    assert_eq!(aged_decision.plan.chunks().len(), 1, "{aged_decision:?}");
    assert_eq!(
        aged_decision.plan.chunks()[0].tokens.get(),
        MinChunk::DEFAULT.get()
    );
}

#[test]
fn aged_prompts_never_starve_across_slow_cost_models() {
    let costs = [
        FixedStepCost::GB10_QWEN35_4B,
        FixedStepCost::linear(
            StepCostTerms {
                per_prompt_token: 1.9,
                ..StepCostTerms::GB10_QWEN35_4B
            },
            Ubatch::DEFAULT,
        ),
        FixedStepCost::linear(
            StepCostTerms {
                per_prompt_token: 10.0,
                ..StepCostTerms::GB10_QWEN35_4B
            },
            Ubatch::DEFAULT,
        ),
    ];
    let policies = [
        PartitionParams::shortest_first(),
        PartitionParams::co_finish(),
    ];
    let mut cases = Cases(0x71fe_5eed_u64);
    let mut checked = 0;
    let step_limits = limits();
    (0..500).for_each(|_| {
        let (gens, mut waiting) = random_view(&mut cases);
        if gens.len() >= step_limits.lanes.get() || waiting.is_empty() {
            return;
        }
        // Make at least one offered prompt aged past PartitionParams::AGE.
        let Some(first_offered) = waiting.iter_mut().find(|p| p.offer.is_some()) else {
            return;
        };
        first_offered.waited = PartitionParams::AGE + Duration::from_millis(1);
        let Ok(view) = StepView::new(&gens, &waiting, step_limits) else {
            return;
        };
        let room = step_limits.step_tokens.get().saturating_sub(gens.len());
        let any_legal_aged = waiting.iter().any(|p| {
            p.waited > PartitionParams::AGE
                && p.offer.is_some_and(|offer| {
                    let min_tokens = step_limits.min_chunk.get().max(offer.floor());
                    let grid = step_limits.grid.get();
                    let tokens = if offer.tokens() <= min_tokens {
                        offer.tokens()
                    } else {
                        ((p.done + min_tokens).div_ceil(grid) * grid)
                            .saturating_sub(p.done)
                            .min(offer.tokens())
                    };
                    tokens <= room
                })
        });
        if !any_legal_aged {
            return;
        }
        for cost in &costs {
            for &params in &policies {
                let decision = SetupAwarePartition::new(params).plan(&view, cost).unwrap();
                assert!(
                    !decision.plan.chunks().is_empty(),
                    "aged prompt starved under {} with {:?}: {:?}",
                    SetupAwarePartition::new(params).name(),
                    cost.terms.per_prompt_token,
                    decision
                );
                let rebuilt = StepPlan::new(
                    &view,
                    decision.plan.decode(),
                    decision.plan.chunks().to_vec(),
                    decision.plan.held().to_vec(),
                );
                assert_eq!(rebuilt.as_ref(), Ok(&decision.plan));
                checked += 1;
            }
        }
    });
    assert!(checked > 1_000, "only checked {checked} cases");
}
