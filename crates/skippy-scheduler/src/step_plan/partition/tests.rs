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
        max_prompts: None,
        verify_batch: None,
    }
}

fn generating(count: usize, context: usize) -> Vec<GeneratingRequest> {
    (0..count)
        .map(|_| GeneratingRequest {
            produced: 10,
            since_last_token: Duration::from_millis(1),
            output_bound: NonZeroU32::new(128),
            context_tokens: context,
            mode: GenerationMode::Serial,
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
            mode: GenerationMode::Serial,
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
    let fixed_cf = PartitionParams {
        stall_cap: StallCap::FIXED_DEFAULT,
        ..PartitionParams::co_finish()
    };
    let cf = decide(fixed_cf, &gens, &waiting);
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
        PartitionParams {
            stall_cap: StallCap::FIXED_DEFAULT,
            ..PartitionParams::shortest_first()
        },
        PartitionParams {
            stall_cap: StallCap::FIXED_DEFAULT,
            ..PartitionParams::co_finish()
        },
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
                    // Only the single-chunk aged-prompt liveness fallback or a
                    // sub-grid tail capture may exceed stall_cap.
                    assert_eq!(plan.chunks().len(), 1, "{decision:?}");
                    let chosen = &waiting[plan.chunks()[0].prompt];
                    let tokens = plan.chunks()[0].tokens.get();
                    let grid = limits().grid.get();
                    let rem = tokens % grid;
                    let tail_captured = rem > 0
                        && tokens > grid
                        && chosen.offer.is_some_and(|offer| offer.tokens() == tokens)
                        && {
                            let base = tokens - rem;
                            let base_price = MixOrSplit::price(
                                &cost,
                                gens.len(),
                                base,
                                1,
                                view.deepest_context(),
                            );
                            let rem_price = MixOrSplit::price(
                                &cost,
                                gens.len(),
                                rem,
                                1,
                                view.deepest_context(),
                            );
                            let (base_stall, rem_stall) = match plan.decode() {
                                DecodeRows::All => (
                                    base_price.mixed.saturating_sub(base_price.decode_step),
                                    rem_price.mixed.saturating_sub(rem_price.decode_step),
                                ),
                                DecodeRows::None => (base_price.prompt_step, rem_price.prompt_step),
                            };
                            base_stall <= params.stall_cap.get()
                                && stall < base_stall.saturating_add(rem_stall)
                        };
                    assert!(chosen.waited > params.age || tail_captured, "{decision:?}");
                    if !tail_captured {
                        assert!(
                            tokens <= limits().min_chunk.get() + limits().grid.get()
                                || tokens <= Ubatch::DEFAULT.get(),
                            "{decision:?}"
                        );
                    }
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
            let probe = Probe::new(params, &view, &FixedStepCost::GB10_QWEN35_4B, 0);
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
    let fixed_cf = PartitionParams {
        stall_cap: StallCap::FIXED_DEFAULT,
        ..PartitionParams::co_finish()
    };
    let mut policy = SetupAwarePartition::new(fixed_cf);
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
    assert!(released.predicted_stall <= StallCap::FIXED_DEFAULT.get());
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
fn waited_decode_emits_decode_only_instead_of_unprofitable_mixed() {
    let high_mix_cost = FixedStepCost::linear(
        StepCostTerms {
            mixed: 40.0,
            ..StepCostTerms::GB10_QWEN35_4B
        },
        Ubatch::DEFAULT,
    );
    let waiting = [prompt(0, 524, 2_048)];

    let fresh_gens = generating(4, 600);
    let separate_view = StepView::new(&fresh_gens, &waiting, limits()).unwrap();
    let separate = SetupAwarePartition::new(PartitionParams::shortest_first())
        .plan(&separate_view, &high_mix_cost)
        .unwrap();
    assert_eq!(separate.class, StepClass::Separate);

    let mut waited_gens = fresh_gens;
    waited_gens[0].since_last_token = Duration::from_millis(50);
    let waited_view = StepView::new(&waited_gens, &waiting, limits()).unwrap();
    let decode_only = SetupAwarePartition::new(PartitionParams::shortest_first())
        .plan(&waited_view, &high_mix_cost)
        .unwrap();
    assert_eq!(decode_only.class, StepClass::DecodeOnly);
    assert!(decode_only.plan.chunks().is_empty());
    assert_eq!(
        decode_only.plan.held(),
        &[Held {
            prompt: 0,
            reason: HoldReason::StallCap,
        }]
    );
}

#[test]
fn separate_step_uses_full_lanes_and_step_tokens_when_decode_rows_are_full() {
    let high_mix_cost = FixedStepCost::linear(
        StepCostTerms {
            mixed: 40.0,
            ..StepCostTerms::GB10_QWEN35_4B
        },
        Ubatch::DEFAULT,
    );
    let gens = generating(16, 600);
    let waiting = [prompt(0, 512, 2_048), prompt(1, 512, 2_048)];
    let view = StepView::new(&gens, &waiting, limits()).unwrap();
    let decision = SetupAwarePartition::new(PartitionParams::shortest_first())
        .plan(&view, &high_mix_cost)
        .unwrap();
    assert_eq!(decision.class, StepClass::Separate);
    assert_eq!(decision.plan.decode(), DecodeRows::None);
    assert_eq!(decision.plan.chunks().len(), 2);
    assert_eq!(decision.plan.prompt_tokens(), 1_024);
    assert!(
        StepPlan::new(
            &view,
            decision.plan.decode(),
            decision.plan.chunks().to_vec(),
            decision.plan.held().to_vec(),
        )
        .is_ok()
    );
}

#[test]
fn take_avoids_stranding_sub_min_chunk_sliver_remainders() {
    let cap_512 = StepLimits {
        step_tokens: StepTokens::new(n(512)),
        ..limits()
    };
    let single = [prompt(0, 524, 524)];
    let view = StepView::new(&[], &single, cap_512).unwrap();
    let single_decision = SetupAwarePartition::new(PartitionParams::shortest_first())
        .plan(&view, &FixedStepCost::GB10_QWEN35_4B)
        .unwrap();
    assert_eq!(single_decision.plan.chunks().len(), 1);
    assert_eq!(single_decision.plan.chunks()[0].tokens.get(), 256);

    let pair = [prompt(0, 1_536, 1_536), prompt(1, 524, 524)];
    let pair_view = StepView::new(&[], &pair, limits()).unwrap();
    let pair_decision = SetupAwarePartition::new(PartitionParams::shortest_first())
        .plan(&pair_view, &FixedStepCost::GB10_QWEN35_4B)
        .unwrap();
    assert_eq!(pair_decision.plan.chunks().len(), 1);
    assert_eq!(pair_decision.plan.chunks()[0].prompt, 1);
    assert_eq!(pair_decision.plan.chunks()[0].tokens.get(), 524);

    let fit_then_sliver = [prompt(0, 1_536, 1_536), prompt(1, 524, 524)];
    let cf_view = StepView::new(&[], &fit_then_sliver, limits()).unwrap();
    let cf_decision = SetupAwarePartition::new(PartitionParams::co_finish())
        .plan(&cf_view, &FixedStepCost::GB10_QWEN35_4B)
        .unwrap();
    assert_eq!(cf_decision.plan.chunks().len(), 1);
    assert_eq!(cf_decision.plan.chunks()[0].prompt, 0);
    assert_eq!(cf_decision.plan.chunks()[0].tokens.get(), 1_536);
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
            per_verify_row: 0.0,
        },
        Ubatch::DEFAULT,
    );
    let fixed_sf = PartitionParams {
        stall_cap: StallCap::FIXED_DEFAULT,
        ..PartitionParams::shortest_first()
    };
    let gens = generating(1, 4_620);
    let fresh = [prompt(0, 4_620, 2_048), prompt(1, 4_620, 2_048)];
    let fresh_view = StepView::new(&gens, &fresh, limits()).unwrap();
    let fresh_decision = SetupAwarePartition::new(fixed_sf)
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
    let aged_decision = SetupAwarePartition::new(fixed_sf)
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
            per_verify_row: 0.0,
        },
        Ubatch::DEFAULT,
    );
    let fixed_sf = PartitionParams {
        stall_cap: StallCap::FIXED_DEFAULT,
        ..PartitionParams::shortest_first()
    };
    let gens = generating(1, 4_620);
    let fresh = [prompt(0, 4_620, 2_048)];
    let fresh_view = StepView::new(&gens, &fresh, limits()).unwrap();
    let fresh_decision = SetupAwarePartition::new(fixed_sf)
        .plan(&fresh_view, &very_slow_cost)
        .unwrap();
    assert_eq!(fresh_decision.class, StepClass::DecodeOnly);

    let aged = [WaitingPrompt {
        waited: PartitionParams::AGE + Duration::from_millis(1),
        ..prompt(0, 4_620, 2_048)
    }];
    let aged_view = StepView::new(&gens, &aged, limits()).unwrap();
    let aged_decision = SetupAwarePartition::new(fixed_sf)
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
                let mut policy = SetupAwarePartition::new(params);
                let mut decision = policy.plan(&view, cost).unwrap();
                let rested: Vec<_> = gens
                    .iter()
                    .copied()
                    .map(|request| GeneratingRequest {
                        since_last_token: Duration::ZERO,
                        ..request
                    })
                    .collect();
                let rested_view = StepView::new(&rested, &waiting, step_limits).unwrap();
                let planned_on = if decision.plan.chunks().is_empty() {
                    // The decodes that waited out a step run first; the aged
                    // prompt goes on the very next step.
                    assert_eq!(decision.class, StepClass::DecodeOnly, "{decision:?}");
                    decision = policy.plan(&rested_view, cost).unwrap();
                    &rested_view
                } else {
                    &view
                };
                assert!(
                    !decision.plan.chunks().is_empty(),
                    "aged prompt starved under {} with {:?}: {:?}",
                    SetupAwarePartition::new(params).name(),
                    cost.terms.per_prompt_token,
                    decision
                );
                let rebuilt = StepPlan::new(
                    planned_on,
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

#[test]
fn a_learning_model_is_asked_to_mix_while_warm_and_once_every_sixty_four_prompt_steps() {
    let (gens, waiting) = (generating(4, 0), [prompt(0, 524, 2_048)]);
    let view = StepView::new(&gens, &waiting, limits()).unwrap();
    // A mixed term 14.4 ms short of paying is within the re-probe's tolerance;
    // one 49.4 ms short is not.
    let near = StepCostTerms {
        mixed: 25.0,
        ..StepCostTerms::GB10_QWEN35_4B
    };
    let far = StepCostTerms {
        mixed: 60.0,
        ..StepCostTerms::GB10_QWEN35_4B
    };
    let cases = [
        (0, 0, far, true),
        (4, 0, far, false),
        (4, 64, near, true),
        (4, 63, near, false),
        (4, 64, far, false),
    ];
    cases
        .into_iter()
        .for_each(|(mixed_observed, cadence_steps, terms, expected)| {
            let mut online = OnlineStepCost::seeded(terms, Ubatch::DEFAULT);
            let mixed = StepShape {
                decode_rows: 4,
                verify_requests: 0,
                verify_rows: 0,
                prompt_tokens: 524,
                prompts: 1,
                deepest_context: 524,
            };
            (0..mixed_observed).for_each(|_| online.observe(&mixed, online.predict(&mixed)));
            let probe = Probe::new(
                PartitionParams::shortest_first(),
                &view,
                &online,
                cadence_steps,
            );
            assert_eq!(
                probe.mixing_pays(4, 524, 1),
                expected,
                "{mixed_observed} mixed steps, {cadence_steps} prompt steps, mixed term {}",
                terms.mixed
            );
        });
}

fn telemetry_value(policy: &SetupAwarePartition, key: &str) -> f64 {
    policy
        .telemetry()
        .into_iter()
        .find(|(name, _)| *name == key)
        .unwrap()
        .1
}

#[test]
fn dynamic_stall_config_validates_invariants() {
    let default = DynamicStallConfig::DEFAULT;
    assert_eq!(default.step_decode_multiple(), 6.0);
    assert_eq!(default.min_step_cap(), Duration::from_millis(250));
    assert_eq!(default.max_step_cap(), Duration::from_millis(750));
    assert!(
        DynamicStallConfig::new(6.0, Duration::from_millis(250), Duration::from_millis(750))
            .is_some()
    );

    let invalid = [
        (0.0, 250, 750),
        (-1.0, 250, 750),
        (f64::NAN, 250, 750),
        (f64::INFINITY, 250, 750),
        (6.0, 0, 750),
        (6.0, 800, 750),
    ];
    for (mult, min_ms, max_ms) in invalid {
        assert_eq!(
            DynamicStallConfig::new(
                mult,
                Duration::from_millis(min_ms),
                Duration::from_millis(max_ms),
            ),
            None,
            "{mult:?} {min_ms} {max_ms}"
        );
    }
}

#[test]
fn auto_step_cap_clamps_to_decode_multiple_and_snaps_whole_offers() {
    // 1. C_step(g) = clamp(6.0 * d(g), 250 ms, 750 ms) observed through SetupAwarePartition::plan:
    //    with per_prompt_token = 0.5 and mixed = 0, Mixed stall is 0.5 * tokens ms, so
    //    C_step = 250 / 480 / 750 ms allows 448 / 960 / 1472 grid-aligned tokens.
    let cap_cases = [
        (10.0, 250.0, 448),
        (80.0, 480.0, 960),
        (200.0, 750.0, 1_472),
    ];
    for (decode_ms, expected_cap_ms, expected_tokens) in cap_cases {
        let cost = FixedStepCost::linear(
            StepCostTerms {
                fixed: decode_ms,
                per_decode_row: 0.0,
                per_prompt_token: 0.5,
                per_prompt: 0.0,
                mixed: 0.0,
                mixed_per_decode_row: 0.0,
                mixed_per_prompt_token: 0.0,
                depth_per_decode_row: 0.0,
                depth_per_prompt_token: 0.0,
                per_ubatch: 0.0,
                per_verify_row: 0.0,
            },
            Ubatch::DEFAULT,
        );
        let gens = generating(1, 0);
        let waiting = [prompt(0, 2_048, 2_048)];
        let view = StepView::new(&gens, &waiting, limits()).unwrap();
        let mut policy = SetupAwarePartition::new(PartitionParams::shortest_first());
        let decision = policy.plan(&view, &cost).unwrap();
        assert_eq!(
            decision.plan.prompt_tokens(),
            expected_tokens,
            "decode_ms={decode_ms}"
        );
        assert_eq!(
            telemetry_value(&policy, "effective_stall_cap_ms"),
            expected_cap_ms,
            "decode_ms={decode_ms}"
        );
    }

    // 2. Whole-offer setup snap takes 524 whole when <= 2*min+grid, <= ubatch, <= 750ms, <= 0.90x ms/tok;
    //    rejects when any condition fails.
    let q38_trace = StepCostTerms {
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
    };
    let snap_cases = [
        // (terms, ubatch, gens_count, offer_tokens, expected_tokens)
        (q38_trace, 2_048, 5, 524, 524),
        // > ubatch (524 > 512)
        (q38_trace, 512, 5, 524, 256),
        // > 2*min_chunk + grid (580 > 576): rejected from unpaced snap; defers 256 sliver to pace whole 580.
        (q38_trace, 2_048, 5, 580, 0),
        // > max_step_cap (750 ms): 524 (803.7 ms) is not snapped unpaced; defers 256 sliver to pace whole 524.
        (
            StepCostTerms {
                per_prompt_token: 1.35,
                ..q38_trace
            },
            2_048,
            6,
            524,
            0,
        ),
        // ms_per_tok(524) / ms_per_tok(256) > 0.90
        (
            StepCostTerms {
                fixed: 25.0,
                per_prompt: 25.0,
                per_prompt_token: 1.15,
                ..q38_trace
            },
            2_048,
            5,
            524,
            256,
        ),
    ];
    for (terms, ubatch_tokens, gens_count, offer_tokens, expected_tokens) in snap_cases {
        let cost = FixedStepCost::linear(terms, Ubatch::new(n(ubatch_tokens)));
        let gens = generating(gens_count, 0);
        let waiting = [prompt(0, offer_tokens, offer_tokens)];
        let view = StepView::new(&gens, &waiting, limits()).unwrap();
        let decision = SetupAwarePartition::new(PartitionParams::shortest_first())
            .plan(&view, &cost)
            .unwrap();
        assert_eq!(
            decision.plan.prompt_tokens(),
            expected_tokens,
            "ubatch={ubatch_tokens} offer={offer_tokens} per_ptok={}",
            terms.per_prompt_token
        );
    }
}

#[test]
fn tail_capture_absorbs_sub_grid_tail_within_ubatch_and_respects_cofinish_barrier() {
    let q38_nominal = StepCostTerms {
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
    };

    // 1. progress_step (Separate) absorbs 268 = 256 + 12 instead of stranding 12.
    let mut aged_268 = prompt(0, 268, 268);
    aged_268.waited = PartitionParams::AGE + Duration::from_millis(1);
    let cost_2048 = FixedStepCost::linear(q38_nominal, Ubatch::new(n(2_048)));
    let gens_3 = generating(3, 600);
    let wait_aged = [aged_268];
    let view = StepView::new(&gens_3, &wait_aged, limits()).unwrap();
    let decision = SetupAwarePartition::new(PartitionParams {
        stall_cap: StallCap::FIXED_DEFAULT,
        ..PartitionParams::shortest_first()
    })
    .plan(&view, &cost_2048)
    .unwrap();
    assert_eq!(decision.class, StepClass::Separate);
    assert_eq!(decision.plan.prompt_tokens(), 268);

    // 2. capped_take_in absorbs 268 when 256 fits (245 ms <= 250 ms) and 268 barely exceeds cap
    //    (254.6 ms > 250 ms, strictly less than 245 + 49.6 ms for a separate 12-token step).
    let edge_cost = FixedStepCost::linear(
        StepCostTerms {
            fixed: 20.0,
            per_decode_row: 0.0,
            per_prompt_token: 0.8,
            per_prompt: 20.0,
            mixed: 500.0,
            mixed_per_decode_row: 0.0,
            mixed_per_prompt_token: 0.0,
            depth_per_decode_row: 0.0,
            depth_per_prompt_token: 0.0,
            per_ubatch: 0.0,
            per_verify_row: 0.0,
        },
        Ubatch::new(n(2_048)),
    );
    let gens_1 = generating(1, 0);
    let wait_268 = [prompt(0, 268, 268)];
    let view = StepView::new(&gens_1, &wait_268, limits()).unwrap();
    let decision = SetupAwarePartition::new(PartitionParams {
        stall_cap: StallCap::FIXED_DEFAULT,
        ..PartitionParams::shortest_first()
    })
    .plan(&view, &edge_cost)
    .unwrap();
    assert_eq!(decision.class, StepClass::Separate);
    assert_eq!(decision.plan.prompt_tokens(), 268);

    // 3. Rejects tail capture when rem >= grid (320 = 256 + 64), when crossing ubatch
    //    (512 -> 524 on Ubatch(512)), or when offer > room_tokens.
    let wait_320 = [prompt(0, 320, 320)];
    let view_320 = StepView::new(&gens_1, &wait_320, limits()).unwrap();
    let d_320 = SetupAwarePartition::new(PartitionParams {
        stall_cap: StallCap::FIXED_DEFAULT,
        ..PartitionParams::shortest_first()
    })
    .plan(&view_320, &edge_cost)
    .unwrap();
    assert_eq!(d_320.plan.prompt_tokens(), 256);

    let ubatch_512_cost = FixedStepCost::linear(
        StepCostTerms {
            fixed: 10.0,
            per_decode_row: 0.0,
            per_prompt_token: 0.45,
            per_prompt: 10.0,
            mixed: 500.0,
            mixed_per_decode_row: 0.0,
            mixed_per_prompt_token: 0.0,
            depth_per_decode_row: 0.0,
            depth_per_prompt_token: 0.0,
            per_ubatch: 10.0,
            per_verify_row: 0.0,
        },
        Ubatch::new(n(512)),
    );
    let wait_524 = [prompt(0, 524, 524)];
    let view_524 = StepView::new(&gens_1, &wait_524, limits()).unwrap();
    let d_524 = SetupAwarePartition::new(PartitionParams {
        stall_cap: StallCap::FIXED_DEFAULT,
        ..PartitionParams::shortest_first()
    })
    .plan(&view_524, &ubatch_512_cost)
    .unwrap();
    assert!(d_524.plan.prompt_tokens() <= 512);

    let tight_limits = StepLimits {
        step_tokens: StepTokens::new(n(256)),
        ..limits()
    };
    let view_tight = StepView::new(&gens_1, &wait_268, tight_limits).unwrap();
    let d_tight = SetupAwarePartition::new(PartitionParams {
        stall_cap: StallCap::FIXED_DEFAULT,
        ..PartitionParams::shortest_first()
    })
    .plan(&view_tight, &edge_cost)
    .unwrap();
    assert_eq!(d_tight.plan.prompt_tokens(), 256);

    // 4. CoFinish barrier: non-overdue younger prompt at 268 must NOT tail-capture ahead of older.
    let cf_wait = [prompt(0, 1_024, 1_024), prompt(1, 268, 268)];
    let cf_view = StepView::new(&gens_1, &cf_wait, limits()).unwrap();
    let d_cf = SetupAwarePartition::new(PartitionParams {
        stall_cap: StallCap::FIXED_DEFAULT,
        ..PartitionParams::co_finish()
    })
    .plan(&cf_view, &edge_cost)
    .unwrap();
    for chunk in d_cf.plan.chunks() {
        if chunk.prompt == 1 {
            assert!(
                chunk.tokens.get() < 268,
                "younger prompt finished ahead of older under CoFinish: {d_cf:?}"
            );
        }
    }
}

#[test]
fn auto_stall_cap_enforces_required_decodes_on_infeasible_min_chunk() {
    // Decode(1) = 70 ms -> C_step(1) = 420 ms; MinChunk(256) Separate stall = 488 ms
    // (between C_step(1) and max_step_cap = 750 ms) requires ceil(488 / 420) = 2 decodes.
    let slow_cost = FixedStepCost::linear(
        StepCostTerms {
            fixed: 70.0,
            per_decode_row: 0.0,
            per_prompt_token: 1.6328125,
            per_prompt: 0.0,
            mixed: 500.0,
            mixed_per_decode_row: 0.0,
            mixed_per_prompt_token: 0.0,
            depth_per_decode_row: 0.0,
            depth_per_prompt_token: 0.0,
            per_ubatch: 0.0,
            per_verify_row: 0.0,
        },
        Ubatch::new(n(2_048)),
    );
    let mut policy = SetupAwarePartition::new(PartitionParams::shortest_first());
    let gens = generating(1, 0);
    let waiting = [prompt(0, 256, 256)];
    let view = StepView::new(&gens, &waiting, limits()).unwrap();

    for step in 0..2 {
        let decision = policy.plan(&view, &slow_cost).unwrap();
        assert_eq!(
            decision.class,
            StepClass::DecodeOnly,
            "step {step} must hold until required_decodes (2) elapse"
        );
        assert_eq!(decision.plan.held().len(), 1);
    }
    let fired = policy.plan(&view, &slow_cost).unwrap();
    assert_eq!(fired.class, StepClass::Separate);
    assert!(fired.plan.prompt_tokens() >= MinChunk::DEFAULT.get());
}

#[test]
fn prefers_paced_microbatch_guards_sub_microbatch_separate_slivers() {
    let q38_trace = StepCostTerms {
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
    };
    let cost_2048 = FixedStepCost::linear(q38_trace, Ubatch::new(n(2_048)));
    let gens = generating(5, 0);

    // 1. Slow model + 4096 prompt: pred(256)=367.7 <= C_step(5)=406.5 < pred(2048)=2267.2,
    //    and ms/tok(2048) <= 0.90 * ms/tok(256); refuses Separate(256) and paces Separate(2048).
    let waiting_long = [prompt(0, 4_096, 2_048)];
    let view_long = StepView::new(&gens, &waiting_long, limits()).unwrap();
    let mut policy = SetupAwarePartition::new(PartitionParams::shortest_first());
    for step in 0..6 {
        let decision = policy.plan(&view_long, &cost_2048).unwrap();
        assert_eq!(decision.class, StepClass::DecodeOnly, "step {step}");
    }
    let fired = policy.plan(&view_long, &cost_2048).unwrap();
    assert_eq!(fired.class, StepClass::Separate);
    assert_eq!(fired.plan.prompt_tokens(), 2_048);

    // 2. Finishing Separate chunks (whole 256 offer or 517 setup_snap) are NOT deferred.
    for offer_tokens in [256, 517] {
        let waiting = [prompt(0, offer_tokens, offer_tokens)];
        let view = StepView::new(&gens, &waiting, limits()).unwrap();
        let decision = SetupAwarePartition::new(PartitionParams::shortest_first())
            .plan(&view, &cost_2048)
            .unwrap();
        assert_eq!(decision.class, StepClass::Separate, "offer={offer_tokens}");
        assert_eq!(
            decision.plan.prompt_tokens(),
            offer_tokens,
            "offer={offer_tokens}"
        );
    }

    // 3. Fast/linear slope where ms/tok(ubatch) > 0.90 * ms/tok(256) still takes Separate(256).
    let shallow_slope = FixedStepCost::linear(
        StepCostTerms {
            fixed: 25.0,
            per_decode_row: 7.4,
            per_prompt: 10.0,
            per_prompt_token: 1.25,
            mixed: 200.0,
            mixed_per_decode_row: 0.0,
            ..q38_trace
        },
        Ubatch::new(n(2_048)),
    );
    let d_shallow = SetupAwarePartition::new(PartitionParams::shortest_first())
        .plan(&view_long, &shallow_slope)
        .unwrap();
    assert_eq!(d_shallow.class, StepClass::Separate);
    assert_eq!(d_shallow.plan.prompt_tokens(), 256);

    // 4. CoFinish barrier: younger finishing prompt is held behind older 4096 prompt,
    //    and older prompt refuses Separate(256) and paces Separate(2048) instead of starving.
    let cf_wait = [prompt(0, 4_096, 2_048), prompt(1, 256, 256)];
    let cf_view = StepView::new(&gens, &cf_wait, limits()).unwrap();
    let mut cf_policy = SetupAwarePartition::new(PartitionParams::co_finish());
    for step in 0..6 {
        let decision = cf_policy.plan(&cf_view, &cost_2048).unwrap();
        assert_eq!(decision.class, StepClass::DecodeOnly, "cf step {step}");
    }
    let cf_fired = cf_policy.plan(&cf_view, &cost_2048).unwrap();
    assert_eq!(cf_fired.class, StepClass::Separate);
    assert_eq!(cf_fired.plan.chunks()[0].prompt, 0);
    assert_eq!(cf_fired.plan.prompt_tokens(), 2_048);

    // 5. Mixed steps under cap are NOT deferred by the Separate guard.
    let cheap_mix = FixedStepCost::linear(
        StepCostTerms {
            mixed: 0.0,
            mixed_per_decode_row: 0.0,
            ..q38_trace
        },
        Ubatch::new(n(2_048)),
    );
    let d_mixed = SetupAwarePartition::new(PartitionParams::shortest_first())
        .plan(&view_long, &cheap_mix)
        .unwrap();
    assert_eq!(d_mixed.class, StepClass::Mixed);
    assert_eq!(d_mixed.plan.prompt_tokens(), 256);
}

#[test]
fn progress_step_prefers_whole_microbatch_separate_over_sub_microbatch_mixed() {
    let cost = FixedStepCost::linear(
        StepCostTerms {
            fixed: 45.0,
            per_decode_row: 0.0,
            per_prompt: 33.0,
            per_prompt_token: 0.90,
            mixed: 20.0,
            mixed_per_decode_row: 2.0,
            mixed_per_prompt_token: 0.08,
            depth_per_decode_row: 0.0,
            depth_per_prompt_token: 0.0,
            per_ubatch: 15.0,
            per_verify_row: 0.0,
        },
        Ubatch::new(n(2_048)),
    );
    let gens = generating(1, 0);

    // Non-finishing 4096 prompt: mixing_pays(1, 256) is true and both 256 chunks exceed C_step(1)=270 ms,
    // so progress_step paces and fires Separate(2048) instead of Mixed(256).
    let long = [prompt(0, 4_096, 2_048)];
    let long_view = StepView::new(&gens, &long, limits()).unwrap();
    let mut policy = SetupAwarePartition::new(PartitionParams::shortest_first());
    for step in 0..8 {
        let decision = policy.plan(&long_view, &cost).unwrap();
        assert_eq!(decision.class, StepClass::DecodeOnly, "step {step}");
    }
    let fired = policy.plan(&long_view, &cost).unwrap();
    assert_eq!(fired.class, StepClass::Separate);
    assert_eq!(fired.plan.prompt_tokens(), 2_048);

    // Finishing 7-token suffix still uses Mixed immediately.
    let tail = [prompt(0, 7, 7)];
    let tail_view = StepView::new(&gens, &tail, limits()).unwrap();
    let d_tail = SetupAwarePartition::new(PartitionParams::shortest_first())
        .plan(&tail_view, &cost)
        .unwrap();
    assert_eq!(d_tail.class, StepClass::Mixed);
    assert_eq!(d_tail.plan.prompt_tokens(), 7);
}

#[test]
fn auto_stall_cap_holds_min_cap_until_online_model_observes_decode() {
    let mut online = OnlineStepCost::seeded(StepCostTerms::GB10_QWEN35_4B, Ubatch::new(n(2_048)));
    for (tokens, ms) in [(2_048, 1_852), (2_048, 1_875), (517, 634), (7, 48)] {
        online.observe(
            &StepShape::prompt_only(tokens, 1, 4_620),
            Duration::from_millis(ms),
        );
    }
    assert_eq!(online.decode_observed(), 0);
    assert!(online.terms().fixed > 50.0, "{:?}", online.terms());

    let gens = generating(1, 4_620);
    let waiting = [prompt(0, 4_620, 2_048)];
    let view = StepView::new(&gens, &waiting, limits()).unwrap();
    let mut policy = SetupAwarePartition::new(PartitionParams::shortest_first());
    policy.plan(&view, &online).unwrap();
    assert_eq!(telemetry_value(&policy, "effective_stall_cap_ms"), 250.0);

    online.observe(&StepShape::decode_only(1, 4_620), Duration::from_millis(80));
    assert_eq!(online.decode_observed(), 1);
    policy.plan(&view, &online).unwrap();
    assert!(telemetry_value(&policy, "effective_stall_cap_ms") > 250.0);
}
