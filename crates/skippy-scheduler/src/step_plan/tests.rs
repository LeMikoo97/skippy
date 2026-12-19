use super::*;
use std::num::{NonZeroU32, NonZeroU64, NonZeroUsize};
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

#[test]
fn a_view_with_nothing_to_run_is_refused() {
    let waiting = [WaitingPrompt {
        offer: None,
        ..prompt(0, 100, 2_048)
    }];
    assert_eq!(
        StepView::new(&[], &waiting, limits()).err(),
        Some(ViewError::NoWork)
    );
    let twice = [prompt(1, 100, 2_048), prompt(1, 200, 2_048)];
    assert_eq!(
        StepView::new(&[], &twice, limits()).err(),
        Some(ViewError::OrderTwice)
    );
    let past = [WaitingPrompt {
        offer: Some(ChunkOffer::whole(n(300))),
        ..prompt(0, 100, 2_048)
    }];
    assert_eq!(
        StepView::new(&[], &past, limits()).err(),
        Some(ViewError::OfferPastPrompt)
    );
}

#[test]
fn an_offer_floor_cannot_exceed_the_offer() {
    assert_eq!(ChunkOffer::at_least(n(10), n(11)), Err(OfferBelowFloor));
    assert_eq!(ChunkOffer::at_least(n(10), n(10)).unwrap().floor(), 10);
}

#[test]
fn a_plan_outside_the_view_cannot_be_built() {
    let gens = generating(2, 0);
    let waiting = [
        WaitingPrompt {
            done: 10,
            offer: Some(ChunkOffer::at_least(n(1_000), n(300)).unwrap()),
            ..prompt(0, 3_000, 1_000)
        },
        WaitingPrompt {
            offer: None,
            ..prompt(1, 500, 500)
        },
    ];
    let view = StepView::new(&gens, &waiting, limits()).unwrap();
    let chunk = |prompt, tokens| PlannedChunk {
        prompt,
        tokens: n(tokens),
    };
    let plan = |decode, chunks: Vec<PlannedChunk>| StepPlan::new(&view, decode, chunks, Vec::new());
    assert_eq!(plan(DecodeRows::None, vec![]).err(), Some(PlanError::Empty));
    assert_eq!(
        plan(DecodeRows::All, vec![chunk(5, 64)]).err(),
        Some(PlanError::NoSuchPrompt)
    );
    assert_eq!(
        plan(DecodeRows::All, vec![chunk(1, 64)]).err(),
        Some(PlanError::NothingOffered)
    );
    assert_eq!(
        plan(DecodeRows::All, vec![chunk(0, 1_001)]).err(),
        Some(PlanError::PastOffer)
    );
    assert_eq!(
        plan(DecodeRows::All, vec![chunk(0, 246)]).err(),
        Some(PlanError::BelowOfferFloor)
    );
    assert_eq!(
        plan(DecodeRows::All, vec![chunk(0, 500)]).err(),
        Some(PlanError::OffGrid)
    );
    assert_eq!(
        plan(DecodeRows::All, vec![chunk(0, 1_000), chunk(0, 1_000)]).err(),
        Some(PlanError::PromptTwice)
    );
    assert!(plan(DecodeRows::All, vec![chunk(0, 502)]).is_ok());
    assert!(plan(DecodeRows::All, vec![chunk(0, 1_000)]).is_ok());
    let held = StepPlan::new(
        &view,
        DecodeRows::All,
        vec![chunk(0, 1_000)],
        vec![Held {
            prompt: 0,
            reason: HoldReason::StallCap,
        }],
    );
    assert_eq!(held.err(), Some(PlanError::HeldAndPlanned));

    let small = StepLimits {
        min_chunk: MinChunk::new(n(512)),
        ..limits()
    };
    let view = StepView::new(&gens, &waiting, small).unwrap();
    assert_eq!(
        StepPlan::new(&view, DecodeRows::All, vec![chunk(0, 502)], Vec::new()).err(),
        Some(PlanError::BelowMinChunk)
    );
    let tight = StepLimits {
        step_tokens: StepTokens::new(n(1_001)),
        lanes: n(2),
        pool_room_tokens: Some(900),
        ..limits()
    };
    let view = StepView::new(&gens, &waiting, tight).unwrap();
    assert_eq!(
        StepPlan::new(&view, DecodeRows::All, vec![chunk(0, 1_000)], Vec::new()).err(),
        Some(PlanError::OverStepTokens)
    );
    assert_eq!(
        StepPlan::new(&view, DecodeRows::None, vec![chunk(0, 1_000)], Vec::new()).err(),
        Some(PlanError::OverPoolRoom)
    );
    assert_eq!(
        StepPlan::new(&view, DecodeRows::All, vec![chunk(0, 502)], Vec::new()).err(),
        Some(PlanError::OverLanes)
    );
}

#[test]
fn overflowing_offers_and_decode_rows_fail_with_over_step_tokens() {
    let half_plus = (usize::MAX / 2) + 100;
    let waiting = [
        WaitingPrompt {
            offer: Some(ChunkOffer::whole(n(half_plus))),
            ..prompt(0, half_plus, half_plus)
        },
        WaitingPrompt {
            offer: Some(ChunkOffer::whole(n(half_plus))),
            ..prompt(1, half_plus, half_plus)
        },
    ];
    let gens = generating(2, 0);
    let view = StepView::new(&gens, &waiting, limits()).unwrap();
    let chunks = vec![
        PlannedChunk {
            prompt: 0,
            tokens: n(half_plus),
        },
        PlannedChunk {
            prompt: 1,
            tokens: n(half_plus),
        },
    ];
    assert_eq!(
        StepPlan::new(&view, DecodeRows::None, chunks, Vec::new()).err(),
        Some(PlanError::OverStepTokens)
    );

    // Even when step_tokens is usize::MAX, two offers whose sum overflows must be rejected,
    // and decode rows + a usize::MAX offer must be rejected.
    let huge_limits = StepLimits {
        step_tokens: StepTokens::new(NonZeroUsize::MAX),
        ..limits()
    };
    let huge_waiting = [
        WaitingPrompt {
            offer: Some(ChunkOffer::whole(NonZeroUsize::MAX)),
            ..prompt(0, usize::MAX, usize::MAX)
        },
        WaitingPrompt {
            offer: Some(ChunkOffer::whole(n(1))),
            ..prompt(1, 1, 1)
        },
    ];
    let huge_view = StepView::new(&gens, &huge_waiting, huge_limits).unwrap();
    assert_eq!(
        StepPlan::new(
            &huge_view,
            DecodeRows::All,
            vec![PlannedChunk {
                prompt: 0,
                tokens: NonZeroUsize::MAX,
            }],
            Vec::new(),
        )
        .err(),
        Some(PlanError::OverStepTokens)
    );
    assert_eq!(
        StepPlan::new(
            &huge_view,
            DecodeRows::None,
            vec![
                PlannedChunk {
                    prompt: 0,
                    tokens: NonZeroUsize::MAX,
                },
                PlannedChunk {
                    prompt: 1,
                    tokens: n(1),
                },
            ],
            Vec::new(),
        )
        .err(),
        Some(PlanError::OverStepTokens)
    );
}

#[test]
fn the_fixed_table_reproduces_the_fit() {
    let cost = FixedStepCost::GB10_QWEN35_4B;
    let ms = |shape: StepShape| cost.predict(&shape).as_secs_f64() * 1_000.0;
    // sched-design §1.3: tdec(4) at depth = 18.87 ms.
    assert!((ms(StepShape::decode_only(4, 4_096)) - 18.87).abs() < 0.05);
    // c4-long-output: two 524-token prompts alone = 13.6 + 196 + 8.0 ms.
    assert!((ms(StepShape::prompt_only(1_048, 2, 0)) - 217.6).abs() < 0.5);
}

#[test]
fn the_mixing_table_has_the_measured_signs() {
    let table = MixGainTable::GB10_QWEN35_4B;
    let cases = [
        (1, 384, 0, false),
        (3, 384, 0, false),
        (15, 384, 0, false),
        (1, 8, 0, true),
        (2, 100, 0, true),
        (1, 512, 4_620, true),
        (5, 517, 4_620, true),
    ];
    cases.iter().for_each(|&(rows, chunk, depth, saves)| {
        assert_eq!(
            table.gain(rows, chunk, depth) > 0.0,
            saves,
            "{rows} rows {chunk} tokens"
        );
        let price = MixOrSplit::price(&FixedStepCost::GB10_QWEN35_4B, rows, chunk, 1, depth);
        assert_eq!(price.mixing_pays(), saves);
    });
}

#[test]
fn the_online_estimator_learns_a_backend_it_was_not_seeded_with() {
    let truth = StepCostTerms {
        fixed: 30.0,
        per_decode_row: 2.0,
        per_prompt_token: 0.4,
        per_prompt: 6.0,
        mixed: 3.0,
        mixed_per_decode_row: 0.5,
        mixed_per_prompt_token: 0.01,
        depth_per_decode_row: 1.0,
        depth_per_prompt_token: 0.01,
        per_ubatch: 13.5,
        per_verify_row: 0.0,
    };
    let truth_cost = FixedStepCost::linear(truth, Ubatch::DEFAULT);
    let mut online = OnlineStepCost::seeded(StepCostTerms::GB10_QWEN35_4B, Ubatch::DEFAULT);
    let mut cases = Cases(0x5eed);
    let shape = |cases: &mut Cases| {
        let prompts = cases.below(4);
        StepShape {
            decode_rows: cases.below(17),
            verify_requests: 0,
            verify_rows: 0,
            prompt_tokens: if prompts == 0 {
                0
            } else {
                1 + cases.below(2_048)
            },
            prompts,
            deepest_context: cases.below(9_000),
        }
    };
    (0..5_000).for_each(|_| {
        let shape = shape(&mut cases);
        if shape.decode_rows + shape.prompts > 0 {
            online.observe(&shape, truth_cost.predict(&shape));
        }
    });
    (0..200).for_each(|_| {
        let shape = shape(&mut cases);
        let want = truth_cost.predict(&shape).as_secs_f64();
        let got = online.predict(&shape).as_secs_f64();
        assert!(
            (got - want).abs() <= want * 0.01 + 1e-4,
            "{shape:?}: {got} vs {want}"
        );
    });
    assert!(online.observed() > 4_000);
}

#[test]
fn the_online_estimator_stays_finite_on_one_repeated_shape() {
    let mut online = OnlineStepCost::seeded(StepCostTerms::GB10_QWEN35_4B, Ubatch::DEFAULT);
    let shape = StepShape::decode_only(4, 4_096);
    (0..100_000).for_each(|_| online.observe(&shape, Duration::from_millis(19)));
    let ms = online.predict(&shape).as_secs_f64() * 1_000.0;
    assert!((ms - 19.0).abs() < 0.01);
    let other = online.predict(&StepShape::prompt_only(2_048, 2, 0));
    assert!(other.as_secs_f64().is_finite());
}

#[test]
fn a_microbatch_more_costs_its_fixed_part_again() {
    let terms = StepCostTerms {
        per_ubatch: 13.5,
        ..StepCostTerms::GB10_QWEN35_4B
    };
    let cost = FixedStepCost::linear(terms, Ubatch::DEFAULT);
    let ms = |tokens| {
        cost.predict(&StepShape::prompt_only(tokens, 1, 4_620))
            .as_secs_f64()
            * 1_000.0
    };
    let jump = ms(517) - ms(509);
    assert!(
        (jump - (13.5 + 8.0 * (0.187 + 0.0037 * 4_620.0 / 4_096.0))).abs() < 0.01,
        "{jump}"
    );
    assert_eq!(Ubatch::DEFAULT.count(0), 0);
    assert_eq!(Ubatch::DEFAULT.count(512), 1);
    assert_eq!(Ubatch::DEFAULT.count(513), 2);
}

#[test]
fn published_terms_are_read_whole_and_set_into_a_model() {
    let shared = SharedCostTerms::new();
    assert_eq!(shared.read(), None);
    let terms = StepCostTerms {
        fixed: 20.0,
        ..StepCostTerms::GB10_QWEN35_4B
    };
    shared.publish(&terms);
    let published = shared.read().unwrap();
    assert_eq!((published.terms, published.version), (terms, 1));
    shared.publish(&StepCostTerms::GB10_QWEN35_4B);
    assert_eq!(shared.read().unwrap().version, 2);
    let mut online = OnlineStepCost::seeded(StepCostTerms::GB10_QWEN35_4B, Ubatch::DEFAULT);
    online.set_terms(published.terms);
    let got = StepCostModel::terms(&online).unwrap();
    assert!((got.fixed - 20.0).abs() < 1e-9);
    let mut fixed = FixedStepCost::GB10_QWEN35_4B;
    fixed.set_terms(published.terms);
    assert_eq!(fixed.terms().unwrap().fixed, 20.0);
    fixed.note_host(&NoHostMetrics.sample());
    assert_eq!(NoHostMetrics.sample(), HostSample::default());
}

#[test]
fn the_online_estimator_follows_a_change_after_a_long_steady_run() {
    let mut online = OnlineStepCost::seeded(StepCostTerms::GB10_QWEN35_4B, Ubatch::DEFAULT);
    let truth = |rows: usize, per_row: f64| {
        Duration::from_secs_f64((15.0 + per_row * rows as f64) / 1_000.0)
    };
    let shape = |i: usize| match i % 50 {
        0 => StepShape::prompt_only(2_048, 4, 0),
        k => StepShape::decode_only(1 + k % 4, 600),
    };
    let took = |i: usize, per_row: f64| match i % 50 {
        0 => Duration::from_secs_f64((13.6 + 0.17 * 2_048.0 + 12.0) / 1_000.0),
        k => truth(1 + k % 4, per_row),
    };
    (1..=50_000).for_each(|i| online.observe(&shape(i), took(i, 0.9)));
    let four = StepShape::decode_only(4, 600);
    let followed = (1..=2_000).find(|&i| {
        online.observe(&shape(i), took(i, 1.5));
        (online.predict(&four).as_secs_f64() * 1_000.0 - 21.0).abs() < 0.3
    });
    assert!(followed.is_some_and(|steps| steps < 1_000), "{followed:?}");
}

#[test]
fn full_step_slow_prompts_do_not_inflate_per_ubatch_into_stall_cap() {
    let mut online = OnlineStepCost::seeded(StepCostTerms::GB10_QWEN35_4B, Ubatch::DEFAULT);
    let full_prompt = StepShape::prompt_only(2_048, 1, 4_620);
    let single_decode = StepShape::decode_only(1, 4_620);
    for _ in 0..20 {
        online.observe(&full_prompt, Duration::from_millis(3_900));
        online.observe(&single_decode, Duration::from_millis(70));
    }
    let small_chunk_ms = online
        .predict(&StepShape::prompt_only(64, 1, 4_620))
        .as_secs_f64()
        * 1_000.0;
    assert!(
        small_chunk_ms < 250.0,
        "64-token chunk prediction ({small_chunk_ms:.1} ms) should stay under 250 ms stall cap; terms={:?}",
        online.terms()
    );
}

#[test]
fn a_two_microbatch_mixed_outlier_neither_locks_mixing_out_nor_leaves_the_fit_prone() {
    let truth = FixedStepCost::linear(
        StepCostTerms {
            per_ubatch: 13.5,
            ..StepCostTerms::GB10_QWEN35_4B
        },
        Ubatch::DEFAULT,
    );
    let mut online = OnlineStepCost::seeded(StepCostTerms::GB10_QWEN35_4B, Ubatch::DEFAULT);
    let cliff = StepShape {
        decode_rows: 4,
        verify_requests: 0,
        verify_rows: 0,
        prompt_tokens: 512,
        prompts: 1,
        deepest_context: 4_620,
    };
    let single = StepShape {
        decode_rows: 4,
        verify_requests: 0,
        verify_rows: 0,
        prompt_tokens: 448,
        prompts: 1,
        deepest_context: 4_620,
    };
    let decode = StepShape::decode_only(4, 4_620);
    let separate = StepShape::prompt_only(512, 1, 4_620);
    // What one single-microbatch mixed step saves over the two steps it replaces.
    let saving = |online: &OnlineStepCost| {
        let price = MixOrSplit::price(online, 4, 448, 1, 4_620);
        (price.prompt_step + price.decode_step).saturating_sub(price.mixed)
    };
    online.observe(&cliff, truth.predict(&cliff) + Duration::from_millis(50));
    assert!(
        saving(&online) > Duration::from_millis(5),
        "{:?}",
        online.terms()
    );
    (0..200).for_each(|_| {
        online.observe(&single, truth.predict(&single));
        assert!(saving(&online) > Duration::ZERO, "{:?}", online.terms());
        online.observe(&decode, truth.predict(&decode));
    });
    assert_eq!(online.mixed_observed(), 201);
    (0..1_000).for_each(|_| online.observe(&separate, truth.predict(&separate)));
    let before = online.terms();
    assert!(before.per_ubatch >= 0.0, "{before:?}");
    online.observe(&single, truth.predict(&single) + Duration::from_millis(20));
    let after = online.terms();
    assert!(
        (after.mixed - before.mixed).abs() < 5.0,
        "one mixed step moved its terms far: {before:?} -> {after:?}"
    );
}

fn qwen38_flash_next_cost() -> FixedStepCost {
    FixedStepCost::linear(
        StepCostTerms {
            fixed: 24.0,
            per_decode_row: 7.3,
            per_prompt_token: 1.18,
            per_prompt: 17.35,
            mixed: 37.0,
            mixed_per_decode_row: 0.0,
            mixed_per_prompt_token: 0.0,
            depth_per_decode_row: 0.0,
            depth_per_prompt_token: 0.0,
            per_ubatch: 0.0,
            per_verify_row: 0.0,
        },
        Ubatch::DEFAULT,
    )
}

#[derive(Debug)]
struct PrefillStep {
    class: StepClass,
    prompt_tokens: usize,
    started: Duration,
}

/// The steps in which one 524-token prompt prefills behind three generating
/// requests, and the prompt steps the policy fired behind the stall cap.
fn prefill_steps(cost: &dyn StepCostModel, aged: bool) -> (Vec<PrefillStep>, u64) {
    let limits = StepLimits {
        lanes: n(4),
        ..limits()
    };
    let mut policy = SetupAwarePartition::new(PartitionParams::shortest_first());
    let mut now = Duration::ZERO;
    let mut last_token = Duration::ZERO;
    let (mut done, mut remaining) = (0, 524);
    let mut steps = Vec::new();
    while remaining > 0 && steps.len() < 32 {
        let gens: Vec<_> = (0..3)
            .map(|_| GeneratingRequest {
                produced: 8,
                since_last_token: now.saturating_sub(last_token),
                output_bound: NonZeroU32::new(128),
                context_tokens: 600,
                mode: GenerationMode::Serial,
            })
            .collect();
        let waiting = [WaitingPrompt {
            order: 4,
            remaining: n(remaining),
            done,
            waited: if aged {
                PartitionParams::AGE + now
            } else {
                now
            },
            offer: Some(ChunkOffer::whole_or_part(n(remaining))),
            capture: CaptureMode::Split,
            output_bound: NonZeroU32::new(128),
            prefix: None,
            next_checkpoint: None,
        }];
        let view = StepView::new(&gens, &waiting, limits).unwrap();
        let decision = policy.plan(&view, cost).unwrap();
        let decode_rows = match decision.plan.decode() {
            DecodeRows::All => gens.len(),
            DecodeRows::None => 0,
        };
        let took = cost.predict(&StepShape {
            decode_rows,
            verify_requests: 0,
            verify_rows: 0,
            prompt_tokens: decision.plan.prompt_tokens(),
            prompts: decision.plan.chunks().len(),
            deepest_context: view.deepest_context(),
        });
        if decode_rows > 0 {
            last_token = now + took;
        }
        done += decision.plan.prompt_tokens();
        remaining -= decision.plan.prompt_tokens();
        steps.push(PrefillStep {
            class: decision.class,
            prompt_tokens: decision.plan.prompt_tokens(),
            started: now,
        });
        now += took;
    }
    assert_eq!(remaining, 0, "the prompt never finished: {steps:?}");
    let cadence_steps = policy
        .telemetry()
        .into_iter()
        .find_map(|(name, value)| (name == "cadence_steps").then_some(value))
        .unwrap();
    (steps, cadence_steps as u64)
}

#[test]
fn qwen38_flash_next_paces_min_chunks_without_mixing() {
    let cost = qwen38_flash_next_cost();

    let (steps, cadence_steps) = prefill_steps(&cost, false);
    assert!(
        steps.iter().all(|step| step.class != StepClass::Mixed),
        "recurrent model with mixing_pays() == false must never emit Mixed: {steps:?}"
    );
    let first = steps
        .iter()
        .find(|step| step.prompt_tokens > 0)
        .expect("Prompt #4 ran a prefill chunk");
    assert!(
        first.started < Duration::from_millis(300),
        "Prompt #4 waited {:?} before first chunk (expected < 300 ms, not 4,000 ms)",
        first.started
    );
    let chunks: Vec<usize> = steps
        .iter()
        .map(|step| step.prompt_tokens)
        .filter(|&tokens| tokens > 0)
        .collect();
    assert!(
        chunks.len() > 1
            && chunks[..chunks.len() - 1]
                .iter()
                .all(|&tokens| tokens == MinChunk::DEFAULT.get()),
        "intermediate chunks must stay at MinChunk=256: {chunks:?}"
    );
    assert!(
        cadence_steps >= 2,
        "expected cadence_steps >= 2, got {cadence_steps}"
    );
}

#[derive(Clone)]
enum BurstLane {
    Prefill {
        id: usize,
        order: u64,
        began: Duration,
        done: usize,
        remaining: usize,
        first_chunk_at: Option<Duration>,
    },
    Decoding {
        produced: u32,
        last_token: Duration,
    },
    Done,
}

fn advance_burst_decodes(
    lanes: &mut [BurstLane],
    gen_lanes: &[usize],
    waves_left: &mut [usize; 4],
    next_id: &mut usize,
    next_order: &mut u64,
    end: Duration,
) {
    for &lane_idx in gen_lanes {
        if let BurstLane::Decoding {
            produced,
            last_token,
            ..
        } = &mut lanes[lane_idx]
        {
            *produced += 1;
            *last_token = end;
            if *produced >= 128 {
                if waves_left[lane_idx] > 0 {
                    waves_left[lane_idx] -= 1;
                    let id = *next_id;
                    *next_id += 1;
                    let order = *next_order;
                    *next_order += 1;
                    lanes[lane_idx] = BurstLane::Prefill {
                        id,
                        order,
                        began: end,
                        done: 0,
                        remaining: 524,
                        first_chunk_at: None,
                    };
                } else {
                    lanes[lane_idx] = BurstLane::Done;
                }
            }
        }
    }
}

#[test]
fn qwen38_flash_next_burst_avoids_prefill_starvation_and_d1_stranding() {
    let cost = qwen38_flash_next_cost();
    // 4-lane closed-loop 2-wave burst (8 x 524-tok prompts, 128 output tokens).
    let limits_4 = StepLimits {
        lanes: n(4),
        ..limits()
    };
    let mut sim_policy = SetupAwarePartition::new(PartitionParams::shortest_first());
    let mut waves_left = [1usize; 4];
    let mut next_id = 4usize;
    let mut next_order = 4u64;
    let mut lanes: Vec<BurstLane> = (0..4)
        .map(|i| BurstLane::Prefill {
            id: i,
            order: i as u64,
            began: Duration::ZERO,
            done: 0,
            remaining: 524,
            first_chunk_at: None,
        })
        .collect();
    let mut sim_now = Duration::ZERO;
    let mut mixed_steps = 0usize;
    let mut d1_decode_steps = 0usize;
    let mut first_token_at = [None; 8];
    let mut became_front_at: Option<Duration> = None;
    let mut prompt4_front_wait: Option<Duration> = None;

    for _ in 0..2_000 {
        if lanes.iter().all(|lane| matches!(lane, BurstLane::Done)) {
            break;
        }
        let mut gens = Vec::new();
        let mut gen_lanes = Vec::new();
        let mut waiting = Vec::new();
        let mut wait_lanes = Vec::new();
        for (lane_idx, lane) in lanes.iter().enumerate() {
            match *lane {
                BurstLane::Decoding {
                    produced,
                    last_token,
                    ..
                } => {
                    gens.push(GeneratingRequest {
                        produced,
                        since_last_token: sim_now.saturating_sub(last_token),
                        output_bound: NonZeroU32::new(128),
                        context_tokens: 524 + produced as usize,
                        mode: GenerationMode::Serial,
                    });
                    gen_lanes.push(lane_idx);
                }
                BurstLane::Prefill {
                    order,
                    began,
                    done,
                    remaining,
                    ..
                } => {
                    waiting.push(WaitingPrompt {
                        order,
                        remaining: n(remaining),
                        done,
                        waited: sim_now.saturating_sub(began),
                        offer: Some(ChunkOffer::whole_or_part(n(remaining))),
                        capture: CaptureMode::Split,
                        output_bound: NonZeroU32::new(128),
                        prefix: None,
                        next_checkpoint: None,
                    });
                    wait_lanes.push(lane_idx);
                }
                BurstLane::Done => {}
            }
        }
        if !gens.is_empty()
            && waiting.len() == 1
            && wait_lanes[0] == 3
            && let BurstLane::Prefill { id: 3, done: 0, .. } = lanes[3]
        {
            became_front_at.get_or_insert(sim_now);
        }
        let view = StepView::new(&gens, &waiting, limits_4).unwrap();
        let decision = sim_policy.plan(&view, &cost).unwrap();
        if decision.class == StepClass::Mixed {
            mixed_steps += 1;
        }
        let decode_rows = match decision.plan.decode() {
            DecodeRows::All => gens.len(),
            DecodeRows::None => 0,
        };
        if decision.class == StepClass::DecodeOnly && decode_rows == 1 {
            d1_decode_steps += 1;
        }
        let took = cost.predict(&StepShape {
            decode_rows,
            verify_requests: 0,
            verify_rows: 0,
            prompt_tokens: decision.plan.prompt_tokens(),
            prompts: decision.plan.chunks().len(),
            deepest_context: view.deepest_context(),
        });
        let end = sim_now + took;
        if decode_rows > 0 {
            advance_burst_decodes(
                &mut lanes,
                &gen_lanes,
                &mut waves_left,
                &mut next_id,
                &mut next_order,
                end,
            );
        }
        for chunk in decision.plan.chunks() {
            let lane_idx = wait_lanes[chunk.prompt];
            let taken = chunk.tokens.get();
            if let BurstLane::Prefill {
                id,
                done,
                remaining,
                first_chunk_at,
                ..
            } = &mut lanes[lane_idx]
            {
                if first_chunk_at.is_none() {
                    *first_chunk_at = Some(sim_now);
                    if *id == 3
                        && let Some(front) = became_front_at
                    {
                        prompt4_front_wait = Some(sim_now.saturating_sub(front));
                    }
                }
                if taken < *remaining {
                    assert!(
                        taken >= MinChunk::DEFAULT.get(),
                        "partial chunk {taken} fell below MinChunk"
                    );
                }
                *done += taken;
                *remaining -= taken;
                if *remaining == 0 {
                    let req_id = *id;
                    first_token_at[req_id] = Some(end);
                    lanes[lane_idx] = BurstLane::Decoding {
                        produced: 1,
                        last_token: end,
                    };
                }
            }
        }
        sim_now = end;
    }
    assert_burst_stays_responsive(
        first_token_at,
        mixed_steps,
        d1_decode_steps,
        prompt4_front_wait,
    );
}

fn assert_burst_stays_responsive(
    first_token_at: [Option<Duration>; 8],
    mixed_steps: usize,
    d1_decode_steps: usize,
    prompt4_front_wait: Option<Duration>,
) {
    assert!(
        first_token_at.iter().all(Option::is_some),
        "all 8 requests must finish: {first_token_at:?}"
    );
    assert_eq!(
        mixed_steps, 0,
        "expected zero Mixed steps on qwen38-flash-next"
    );
    assert!(
        d1_decode_steps <= 10,
        "expected no d=1 stranding wave, saw {d1_decode_steps} d=1 decode steps"
    );
    if let Some(front_wait) = prompt4_front_wait {
        assert!(
            front_wait < Duration::from_millis(600),
            "Prompt #4 waited {front_wait:?} as front prompt"
        );
    }
    let prompt4_ttft = first_token_at[3].unwrap();
    assert!(
        prompt4_ttft < Duration::from_millis(3_500),
        "Prompt #4 TTFT {prompt4_ttft:?} regressed toward 4,000 ms starvation"
    );
}

#[test]
fn shared_prefix_burst_holds_duplicate_behind_leader_and_breaks_ties_by_restored() {
    let key = PrefixKey(42);
    let waiting = [
        WaitingPrompt {
            prefix: Some(PrefixReuse {
                key,
                restorable_now: 0,
                awaitable: None,
            }),
            next_checkpoint: Some(n(4_096)),
            ..prompt(0, 4_620, 2_048)
        },
        WaitingPrompt {
            prefix: Some(PrefixReuse {
                key,
                restorable_now: 0,
                awaitable: Some(n(4_096)),
            }),
            next_checkpoint: Some(n(4_096)),
            ..prompt(1, 4_620, 2_048)
        },
    ];
    let view = StepView::new(&[], &waiting, limits()).unwrap();
    let decision = SetupAwarePartition::new(PartitionParams::shortest_first())
        .plan(&view, &FixedStepCost::GB10_QWEN35_4B)
        .unwrap();
    assert_eq!(decision.plan.chunks().len(), 1);
    assert_eq!(decision.plan.chunks()[0].prompt, 0);
    assert_eq!(decision.plan.chunks()[0].tokens.get(), 2_048);
    assert_eq!(
        decision.plan.held(),
        &[Held {
            prompt: 1,
            reason: HoldReason::LaterGroup,
        }]
    );

    // Once aged past PartitionParams::AGE, a duplicate is no longer held.
    let aged_waiting = [
        waiting[0],
        WaitingPrompt {
            waited: PartitionParams::AGE + Duration::from_millis(1),
            ..waiting[1]
        },
    ];
    let aged_view = StepView::new(&[], &aged_waiting, limits()).unwrap();
    let aged_decision = SetupAwarePartition::new(PartitionParams::shortest_first())
        .plan(&aged_view, &FixedStepCost::GB10_QWEN35_4B)
        .unwrap();
    assert_eq!(aged_decision.plan.chunks()[0].prompt, 1);

    // Equal remaining tokens tie-break in favour of higher restorable_now.
    let tie = [
        WaitingPrompt {
            prefix: Some(PrefixReuse {
                key: PrefixKey(1),
                restorable_now: 0,
                awaitable: None,
            }),
            ..prompt(0, 524, 524)
        },
        WaitingPrompt {
            prefix: Some(PrefixReuse {
                key: PrefixKey(2),
                restorable_now: 4_096,
                awaitable: None,
            }),
            ..prompt(1, 524, 524)
        },
    ];
    let cap_524 = StepLimits {
        step_tokens: StepTokens::new(n(524)),
        ..limits()
    };
    let tie_view = StepView::new(&[], &tie, cap_524).unwrap();
    let tie_decision = SetupAwarePartition::new(PartitionParams::shortest_first())
        .plan(&tie_view, &FixedStepCost::GB10_QWEN35_4B)
        .unwrap();
    assert_eq!(tie_decision.plan.chunks()[0].prompt, 1);
}

#[test]
fn separate_step_mixing_forbids_mixed_steps_and_rejects_mixed_plans() {
    let gens = generating(4, 4_620);
    let waiting = [prompt(0, 524, 2_048)];
    let separate_view = StepView::new(&gens, &waiting, limits())
        .unwrap()
        .with_mixing(StepMixing::Separate);

    assert_eq!(
        StepPlan::new(
            &separate_view,
            DecodeRows::All,
            vec![PlannedChunk {
                prompt: 0,
                tokens: n(524),
            }],
            Vec::new(),
        )
        .err(),
        Some(PlanError::MixedWhenSeparate)
    );

    // Even at 4,620 depth where GB10_QWEN35_4B mixing_pays() is true, Separate never mixes.
    let decision = SetupAwarePartition::new(PartitionParams::shortest_first())
        .plan(&separate_view, &FixedStepCost::GB10_QWEN35_4B)
        .unwrap();
    assert_eq!(decision.class, StepClass::Separate);
    assert_eq!(decision.plan.decode(), DecodeRows::None);
}

#[test]
fn overdue_prefix_held_prompt_never_errors_and_cadence_defers_to_waited_decode() {
    let fixed_cf = PartitionParams {
        stall_cap: StallCap::FIXED_DEFAULT,
        ..PartitionParams::co_finish()
    };
    let fixed_sf = PartitionParams {
        stall_cap: StallCap::FIXED_DEFAULT,
        ..PartitionParams::shortest_first()
    };
    // Regression 1: CoFinish overdue prompt with awaitable prefix must not trigger HeldAndPlanned.
    let mut cf = SetupAwarePartition::new(fixed_cf);
    let gens = generating(15, 4_700);
    let step1 = [
        WaitingPrompt {
            offer: Some(ChunkOffer::whole(n(2_048))),
            ..prompt(0, 4_620, 2_048)
        },
        WaitingPrompt {
            waited: Duration::from_millis(10),
            ..prompt(1, 133, 2_048)
        },
    ];
    let v1 = StepView::new(&gens, &step1, limits()).unwrap();
    assert!(
        cf.plan(&v1, &FixedStepCost::GB10_QWEN35_4B)
            .unwrap()
            .plan
            .chunks()
            .is_empty()
    );

    let step2 = [
        WaitingPrompt {
            waited: Duration::from_millis(1_050),
            prefix: Some(PrefixReuse {
                key: PrefixKey(7),
                restorable_now: 0,
                awaitable: Some(n(4_096)),
            }),
            ..prompt(1, 133, 2_048)
        },
        prompt(2, 524, 2_048),
    ];
    let v2 = StepView::new(&[], &step2, limits()).unwrap();
    let d2 = cf.plan(&v2, &FixedStepCost::GB10_QWEN35_4B).unwrap();
    assert!(d2.plan.chunks().iter().any(|c| c.prompt == 0));

    // Regression 2: cadence never emits Separate behind a decode that already waited a step.
    let cost = qwen38_flash_next_cost();
    let mut sp = SetupAwarePartition::new(fixed_sf);
    let fresh_gens = generating(3, 600);
    let waiting = [prompt(0, 524, 2_048)];
    let fresh_view = StepView::new(&fresh_gens, &waiting, limits()).unwrap();
    // Advance stall_cap_decodes to K = 2.
    assert_eq!(
        sp.plan(&fresh_view, &cost).unwrap().class,
        StepClass::DecodeOnly
    );
    assert_eq!(
        sp.plan(&fresh_view, &cost).unwrap().class,
        StepClass::DecodeOnly
    );
    // If decode has waited a step, serve DecodeOnly first rather than Separate.
    let mut stalled_gens = fresh_gens;
    stalled_gens[0].since_last_token = Duration::from_millis(200);
    let stalled_view = StepView::new(&stalled_gens, &waiting, limits()).unwrap();
    let d = sp.plan(&stalled_view, &cost).unwrap();
    assert_eq!(d.class, StepClass::DecodeOnly);
    assert_eq!(d.plan.decode(), DecodeRows::All);
}

#[test]
fn an_aged_prompt_over_the_stall_cap_alternates_with_the_decodes() {
    // A 256-token chunk (343 ms) is over the 250 ms cap, so no prompt step
    // mixes; each one has to let the decodes it held back run first.
    let (steps, _) = prefill_steps(&qwen38_flash_next_cost(), true);
    let classes: Vec<StepClass> = steps.iter().map(|step| step.class).collect();
    assert!(classes.contains(&StepClass::Separate), "{classes:?}");
    assert!(
        classes.iter().all(|&class| class != StepClass::Mixed),
        "{classes:?}"
    );
    assert!(
        classes
            .windows(2)
            .all(|pair| pair[0] != StepClass::Separate || pair[1] != StepClass::Separate),
        "decodes must run between prompt steps: {classes:?}"
    );
}

#[test]
fn a_separate_progress_step_takes_a_whole_microbatch_only_when_it_is_cheaper_per_token() {
    let weight_bound = FixedStepCost::linear(
        StepCostTerms {
            fixed: 80.0,
            per_prompt_token: 1.18,
            per_prompt: 20.0,
            mixed: 90.0,
            per_decode_row: 0.0,
            mixed_per_decode_row: 0.0,
            mixed_per_prompt_token: 0.0,
            depth_per_decode_row: 0.0,
            depth_per_prompt_token: 0.0,
            per_ubatch: 0.0,
            per_verify_row: 0.0,
        },
        Ubatch::DEFAULT,
    );
    let cases = [(weight_bound, 512), (qwen38_flash_next_cost(), 256)];
    cases.iter().for_each(|&(cost, expected)| {
        let waiting = [WaitingPrompt {
            waited: PartitionParams::AGE + Duration::from_millis(1),
            ..prompt(0, 4_620, 2_048)
        }];
        let gens = generating(3, 600);
        let view = StepView::new(&gens, &waiting, limits()).unwrap();
        let fixed_sf = PartitionParams {
            stall_cap: StallCap::FIXED_DEFAULT,
            ..PartitionParams::shortest_first()
        };
        let decision = SetupAwarePartition::new(fixed_sf)
            .plan(&view, &cost)
            .unwrap();
        assert_eq!(decision.class, StepClass::Separate, "{:?}", cost.terms);
        assert_eq!(
            decision.plan.chunks()[0].tokens.get(),
            expected,
            "{:?}",
            cost.terms
        );
    });
}

#[test]
fn a_mixed_step_does_not_spill_a_grid_step_into_a_second_microbatch() {
    let cases = [(13.5, 448), (0.0, 510)];
    cases.iter().for_each(|&(per_ubatch, expected)| {
        let cost = FixedStepCost::linear(
            StepCostTerms {
                per_ubatch,
                ..StepCostTerms::GB10_QWEN35_4B
            },
            Ubatch::DEFAULT,
        );
        let (gens, waiting) = (generating(4, 0), [prompt(0, 510, 2_048)]);
        let view = StepView::new(&gens, &waiting, limits()).unwrap();
        let fixed_sf = PartitionParams {
            stall_cap: StallCap::FIXED_DEFAULT,
            ..PartitionParams::shortest_first()
        };
        let decision = SetupAwarePartition::new(fixed_sf)
            .plan(&view, &cost)
            .unwrap();
        assert_eq!(decision.class, StepClass::Mixed, "{per_ubatch}");
        assert_eq!(decision.plan.prompt_tokens(), expected, "{per_ubatch}");
    });
}

#[test]
fn max_prompts_caps_the_prompt_chunks_of_a_step() {
    let waiting: Vec<_> = (0..4).map(|order| prompt(order, 133, 2_048)).collect();
    let capped = StepLimits {
        max_prompts: Some(n(2)),
        ..limits()
    };
    let view = StepView::new(&[], &waiting, capped).unwrap();
    let decision = SetupAwarePartition::new(PartitionParams::shortest_first())
        .plan(&view, &FixedStepCost::GB10_QWEN35_4B)
        .unwrap();
    let taken: Vec<usize> = decision
        .plan
        .chunks()
        .iter()
        .map(|chunk| chunk.prompt)
        .collect();
    assert_eq!(taken, [0, 1]);
    assert_eq!(decision.plan.held().len(), 2);
}

#[test]
fn a_learning_model_runs_four_mixed_steps_before_its_mixing_price_is_believed() {
    let mut online = OnlineStepCost::seeded(
        StepCostTerms {
            mixed: 40.0,
            ..StepCostTerms::GB10_QWEN35_4B
        },
        Ubatch::DEFAULT,
    );
    let (gens, waiting) = (generating(4, 0), [prompt(0, 524, 2_048)]);
    let view = StepView::new(&gens, &waiting, limits()).unwrap();
    let mut policy = SetupAwarePartition::new(PartitionParams::shortest_first());
    let class = |policy: &mut SetupAwarePartition, online: &mut OnlineStepCost| {
        policy.plan(&view, online).unwrap().class
    };
    assert_eq!(class(&mut policy, &mut online), StepClass::Mixed);
    let mixed = StepShape {
        decode_rows: 4,
        verify_requests: 0,
        verify_rows: 0,
        prompt_tokens: 524,
        prompts: 1,
        deepest_context: 524,
    };
    (0..4).for_each(|_| online.observe(&mixed, online.predict(&mixed)));
    assert_eq!(class(&mut policy, &mut online), StepClass::Separate);
}

#[test]
fn large_chunk_mixing_overhead_attributes_to_tokens_without_locking_out_small_suffixes() {
    let q38 = qwen38_flash_next_cost();
    let observe_q38 = |online: &mut OnlineStepCost, shape: StepShape| {
        online.observe(&shape, q38.predict(&shape));
    };

    let mut q38_online = OnlineStepCost::seeded(StepCostTerms::GB10_QWEN35_4B, Ubatch::DEFAULT);
    observe_q38(&mut q38_online, StepShape::prompt_only(782, 1, 782));
    observe_q38(&mut q38_online, StepShape::decode_only(3, 512));
    (0..4).for_each(|_| {
        observe_q38(
            &mut q38_online,
            StepShape {
                decode_rows: 3,
                verify_requests: 0,
                verify_rows: 0,
                prompt_tokens: 256,
                prompts: 1,
                deepest_context: 512,
            },
        );
    });
    observe_q38(&mut q38_online, StepShape::prompt_only(256, 1, 512));

    let q38_terms = q38_online.terms();
    assert!(q38_terms.fixed < 60.0, "{q38_terms:?}");
    assert!(q38_terms.per_decode_row > 0.0, "{q38_terms:?}");
    assert!(!MixOrSplit::price(&q38_online, 3, 256, 1, 512).mixing_pays());
    let q38_gens = generating(3, 512);
    let q38_waiting = [WaitingPrompt {
        waited: PartitionParams::AGE + Duration::from_millis(1),
        ..prompt(0, 524, 2_048)
    }];
    let q38_view = StepView::new(&q38_gens, &q38_waiting, limits()).unwrap();
    let q38_decision = SetupAwarePartition::new(PartitionParams::shortest_first())
        .plan(&q38_view, &q38_online)
        .unwrap();
    assert_eq!(q38_decision.class, StepClass::Separate);
    assert_eq!(q38_decision.plan.prompt_tokens(), 256);

    let mut split_online = OnlineStepCost::seeded(StepCostTerms::GB10_QWEN35_4B, Ubatch::DEFAULT);
    [
        (StepShape::decode_only(16, 512), 140),
        (StepShape::prompt_only(256, 1, 512), 350),
        (StepShape::prompt_only(7, 1, 512), 60),
    ]
    .into_iter()
    .chain((0..4).map(|_| {
        (
            StepShape {
                decode_rows: 16,
                verify_requests: 0,
                verify_rows: 0,
                prompt_tokens: 256,
                prompts: 1,
                deepest_context: 512,
            },
            515,
        )
    }))
    .for_each(|(shape, millis)| split_online.observe(&shape, Duration::from_millis(millis)));

    assert!(!MixOrSplit::price(&split_online, 16, 256, 1, 512).mixing_pays());
    assert!(MixOrSplit::price(&split_online, 16, 7, 1, 512).mixing_pays());
    let suffix_limits = StepLimits {
        lanes: n(32),
        ..limits()
    };
    let suffix_gens = generating(16, 512);
    let suffix_waiting = [prompt(0, 7, 2_048)];
    let suffix_view = StepView::new(&suffix_gens, &suffix_waiting, suffix_limits).unwrap();
    let suffix_decision = SetupAwarePartition::new(PartitionParams::shortest_first())
        .plan(&suffix_view, &split_online)
        .unwrap();
    assert_eq!(suffix_decision.class, StepClass::Mixed);
    assert_eq!(suffix_decision.plan.prompt_tokens(), 7);
}

#[test]
fn verify_window_scales_auto_stall_cap_and_reserves_step_tokens() {
    let serial_gens: Vec<_> = (0..2)
        .map(|_| GeneratingRequest {
            produced: 16,
            since_last_token: Duration::from_millis(1),
            output_bound: NonZeroU32::new(128),
            context_tokens: 4_096,
            mode: GenerationMode::Serial,
        })
        .collect();
    let verify_gens: Vec<_> = (0..2)
        .map(|_| GeneratingRequest {
            produced: 16,
            since_last_token: Duration::from_millis(1),
            output_bound: NonZeroU32::new(128),
            context_tokens: 4_096,
            mode: GenerationMode::VerifyWindow(
                VerifyWindow::new(16, CohortAlignGroup::new(1)).unwrap(),
            ),
        })
        .collect();
    let tight_limits = StepLimits {
        step_tokens: StepTokens::new(n(40)),
        verify_batch: Some(VerifyBatchCapability {
            max_lanes: n(4),
            max_tokens: n(64),
        }),
        ..limits()
    };
    // Two verify windows consume 32 tokens; a 16-token prompt chunk exceeds 40.
    let waiting = [prompt(0, 16, 16)];
    let verify_view = StepView::new(&verify_gens, &waiting, tight_limits).unwrap();
    assert_eq!(verify_view.verify_requests(), 2);
    assert_eq!(verify_view.verify_rows(), 32);
    assert_eq!(
        StepPlan::new(
            &verify_view,
            DecodeRows::All,
            vec![PlannedChunk {
                prompt: 0,
                tokens: n(16),
            }],
            Vec::new(),
        ),
        Err(PlanError::OverStepTokens)
    );

    // StallCap::Auto scales from the higher verify-window decode cost.
    let cost = FixedStepCost::GB10_QWEN35_4B;
    let serial_view = StepView::new(&serial_gens, &waiting, limits()).unwrap();
    let verify_wide_view = StepView::new(&verify_gens, &waiting, limits()).unwrap();
    let mut serial_policy = SetupAwarePartition::new(PartitionParams::shortest_first());
    let mut verify_policy = SetupAwarePartition::new(PartitionParams::shortest_first());
    let serial_decision = serial_policy.plan(&serial_view, &cost).unwrap();
    let verify_decision = verify_policy.plan(&verify_wide_view, &cost).unwrap();
    assert!(verify_decision.predicted > serial_decision.predicted);
}

#[test]
fn verify_window_rejects_under_two_tokens_and_overflow() {
    let group = CohortAlignGroup::new(7);
    assert!(VerifyWindow::new(0, group).is_none());
    assert!(VerifyWindow::new(1, group).is_none());
    let min_window = VerifyWindow::new(2, group).expect("2-token window is valid");
    assert_eq!(min_window.window_tokens().get(), 2);
    assert_eq!(min_window.draft_tokens().get(), 1);
    assert_eq!(min_window.align_group(), group);

    let from_drafts = VerifyWindow::from_draft_tokens(n(4), group).expect("4 drafts + 1 anchor");
    assert_eq!(from_drafts.window_tokens().get(), 5);
    assert_eq!(from_drafts.draft_tokens().get(), 4);
    assert!(VerifyWindow::from_draft_tokens(NonZeroUsize::MAX, group).is_none());
}

#[test]
fn online_step_cost_converges_on_verify_window_rows() {
    let truth = StepCostTerms {
        per_verify_row: 1.75,
        ..StepCostTerms::GB10_QWEN35_4B
    };
    let truth_model = FixedStepCost::linear(truth, Ubatch::DEFAULT);
    let mut online = OnlineStepCost::seeded(StepCostTerms::GB10_QWEN35_4B, Ubatch::DEFAULT);

    for step in 0..80usize {
        let shape = if step % 3 == 0 {
            StepShape::decode_only(2, 2_048)
        } else {
            let width = if step % 2 == 0 { 8 } else { 16 };
            StepShape::decode_only(0, 2_048).with_verify(2, 2 * width)
        };
        let actual = truth_model.predict(&shape);
        online.observe(&shape, actual);
    }

    let probe = StepShape::decode_only(0, 2_048).with_verify(2, 24);
    let expected_ms = truth_model.predict(&probe).as_secs_f64() * 1_000.0;
    let predicted_ms = online.predict(&probe).as_secs_f64() * 1_000.0;
    assert!(
        (predicted_ms - expected_ms).abs() < 1.5,
        "expected OnlineStepCost verify prediction {predicted_ms:.2}ms near {expected_ms:.2}ms"
    );
}

fn capture_offer(
    order: u64,
    mib: u64,
    urgency: CacheCaptureUrgency,
    kind: CacheCaptureKind,
) -> CacheCaptureOffer {
    CacheCaptureOffer {
        order,
        bytes: NonZeroU64::new(mib * 1_048_576).unwrap(),
        tokens: n(512),
        urgency,
        kind,
    }
}

#[test]
fn cache_capture_view_and_plan_validation() {
    assert_eq!(
        StepView::new_with_captures(&[], &[], &[], limits()).err(),
        Some(ViewError::NoWork)
    );
    let dup = [
        capture_offer(
            1,
            4,
            CacheCaptureUrgency::Background,
            CacheCaptureKind::Full,
        ),
        capture_offer(
            1,
            4,
            CacheCaptureUrgency::TurnEnd,
            CacheCaptureKind::Delta {
                parent_tokens: n(256),
            },
        ),
    ];
    assert_eq!(
        StepView::new_with_captures(&[], &[], &dup, limits()).err(),
        Some(ViewError::CaptureOrderTwice)
    );

    let invalid_delta = [capture_offer(
        0,
        4,
        CacheCaptureUrgency::TurnEnd,
        CacheCaptureKind::Delta {
            parent_tokens: n(512),
        },
    )];
    assert_eq!(
        StepView::new_with_captures(&[], &[], &invalid_delta, limits()).err(),
        Some(ViewError::InvalidCaptureDelta)
    );

    let captures = [
        capture_offer(
            0,
            4,
            CacheCaptureUrgency::Background,
            CacheCaptureKind::Full,
        ),
        capture_offer(
            1,
            8,
            CacheCaptureUrgency::TurnEnd,
            CacheCaptureKind::Delta {
                parent_tokens: n(256),
            },
        ),
    ];
    let view = StepView::new_with_captures(&[], &[], &captures, limits()).unwrap();
    assert_eq!(
        StepPlan::capture(&view, vec![], vec![]).err(),
        Some(PlanError::Empty)
    );
    assert_eq!(
        StepPlan::capture(&view, vec![PlannedCapture { capture: 2 }], vec![]).err(),
        Some(PlanError::NoSuchCapture)
    );
    assert_eq!(
        StepPlan::capture(
            &view,
            vec![PlannedCapture { capture: 0 }, PlannedCapture { capture: 0 }],
            vec![]
        )
        .err(),
        Some(PlanError::CaptureTwice)
    );
    assert_eq!(
        StepPlan::capture(
            &view,
            vec![PlannedCapture { capture: 0 }],
            vec![CaptureHeld {
                capture: 0,
                reason: HoldReason::StepFull,
            }]
        )
        .err(),
        Some(PlanError::CaptureHeldAndPlanned)
    );
    assert_eq!(
        StepPlan::capture(
            &view,
            vec![PlannedCapture { capture: 1 }],
            vec![
                CaptureHeld {
                    capture: 0,
                    reason: HoldReason::StepFull,
                },
                CaptureHeld {
                    capture: 0,
                    reason: HoldReason::StepFull,
                },
            ]
        )
        .err(),
        Some(PlanError::CaptureHeldTwice)
    );

    let plan = StepPlan::capture(
        &view,
        vec![PlannedCapture { capture: 1 }],
        vec![CaptureHeld {
            capture: 0,
            reason: HoldReason::StepFull,
        }],
    )
    .unwrap();
    assert_eq!(StepClass::of(&view, &plan), StepClass::CacheCapture);
    assert_eq!(StepClass::CacheCapture.as_str(), "cache_capture");
    assert_eq!(plan.captures(), &[PlannedCapture { capture: 1 }]);
    assert_eq!(
        plan.held_captures(),
        &[CaptureHeld {
            capture: 0,
            reason: HoldReason::StepFull,
        }]
    );
}

#[test]
fn setup_aware_partition_cache_capture_precedence_and_stall_cap() {
    let cost = FixedStepCost::GB10_QWEN35_4B
        .with_cache_io(CacheIoCostTerms::new(5.0, 1.0, 1.0, 0.5).unwrap());
    let params = PartitionParams {
        stall_cap: StallCap::from_millis(NonZeroU32::new(50).unwrap()),
        ..PartitionParams::shortest_first()
    };

    // Idle GPU: ranks captures by (urgency DESC, order ASC), holds the rest, and reports zero decode stall.
    let idle_captures = [
        capture_offer(
            0,
            20,
            CacheCaptureUrgency::Background,
            CacheCaptureKind::Full,
        ),
        capture_offer(2, 20, CacheCaptureUrgency::TurnEnd, CacheCaptureKind::Full),
        capture_offer(1, 20, CacheCaptureUrgency::TurnEnd, CacheCaptureKind::Full),
    ];
    let idle_view = StepView::new_with_captures(&[], &[], &idle_captures, limits()).unwrap();
    let idle_decision = SetupAwarePartition::new(params)
        .plan(&idle_view, &cost)
        .unwrap();
    assert_eq!(idle_decision.class, StepClass::CacheCapture);
    assert_eq!(idle_decision.predicted_stall, Duration::ZERO);
    assert_eq!(
        idle_decision.plan.captures(),
        &[PlannedCapture { capture: 2 }]
    );
    assert_eq!(
        idle_decision.plan.held_captures(),
        &[
            CaptureHeld {
                capture: 1,
                reason: HoldReason::StepFull,
            },
            CaptureHeld {
                capture: 0,
                reason: HoldReason::StepFull,
            },
        ]
    );

    let gens = generating(2, 128);
    let no_offer = [WaitingPrompt {
        offer: None,
        ..prompt(0, 512, 512)
    }];
    let under_cap = [capture_offer(
        0,
        20,
        CacheCaptureUrgency::Background,
        CacheCaptureKind::Full,
    )];
    let under_view = StepView::new_with_captures(&gens, &no_offer, &under_cap, limits()).unwrap();
    let under_decision = SetupAwarePartition::new(params)
        .plan(&under_view, &cost)
        .unwrap();
    assert_eq!(under_decision.class, StepClass::CacheCapture);
    assert_eq!(under_decision.predicted, Duration::from_millis(25));
    assert_eq!(under_decision.predicted_stall, Duration::from_millis(25));

    let over_cap = [capture_offer(
        0,
        100,
        CacheCaptureUrgency::TurnEnd,
        CacheCaptureKind::Full,
    )];
    let over_view = StepView::new_with_captures(&gens, &no_offer, &over_cap, limits()).unwrap();
    let over_decision = SetupAwarePartition::new(params)
        .plan(&over_view, &cost)
        .unwrap();
    assert_eq!(over_decision.class, StepClass::DecodeOnly);

    // Waiting prompt offer takes precedence over non-shutdown captures.
    let with_offer = [prompt(0, 512, 512)];
    let blocked_view =
        StepView::new_with_captures(&gens, &with_offer, &under_cap, limits()).unwrap();
    let blocked_decision = SetupAwarePartition::new(params)
        .plan(&blocked_view, &cost)
        .unwrap();
    assert_ne!(blocked_decision.class, StepClass::CacheCapture);

    // Shutdown capture preempts waiting prompts and bypasses the stall cap.
    let shutdown_captures = [
        capture_offer(0, 20, CacheCaptureUrgency::TurnEnd, CacheCaptureKind::Full),
        capture_offer(
            1,
            100,
            CacheCaptureUrgency::Shutdown,
            CacheCaptureKind::Full,
        ),
    ];
    let shutdown_view =
        StepView::new_with_captures(&gens, &with_offer, &shutdown_captures, limits()).unwrap();
    let shutdown_decision = SetupAwarePartition::new(params)
        .plan(&shutdown_view, &cost)
        .unwrap();
    assert_eq!(shutdown_decision.class, StepClass::CacheCapture);
    assert_eq!(
        shutdown_decision.plan.captures(),
        &[PlannedCapture { capture: 1 }]
    );

    // Oversized high-urgency capture does not head-of-line block a smaller fitting capture.
    let mixed_captures = [
        capture_offer(0, 100, CacheCaptureUrgency::TurnEnd, CacheCaptureKind::Full),
        capture_offer(
            1,
            20,
            CacheCaptureUrgency::Background,
            CacheCaptureKind::Full,
        ),
    ];
    let mixed_view =
        StepView::new_with_captures(&gens, &no_offer, &mixed_captures, limits()).unwrap();
    let mixed_decision = SetupAwarePartition::new(params)
        .plan(&mixed_view, &cost)
        .unwrap();
    assert_eq!(mixed_decision.class, StepClass::CacheCapture);
    assert_eq!(
        mixed_decision.plan.captures(),
        &[PlannedCapture { capture: 1 }]
    );
    assert_eq!(
        mixed_decision.plan.held_captures(),
        &[CaptureHeld {
            capture: 0,
            reason: HoldReason::StepFull,
        }]
    );

    // Consecutive non-shutdown captures alternate with decode so active decode is never starved.
    let mut alternating = SetupAwarePartition::new(params);
    let first = alternating.plan(&under_view, &cost).unwrap();
    assert_eq!(first.class, StepClass::CacheCapture);
    let second = alternating.plan(&under_view, &cost).unwrap();
    assert_eq!(second.class, StepClass::DecodeOnly);
    alternating.observe(&StepShape::decode_only(1, 4096), Duration::from_millis(12));
    let third = alternating.plan(&under_view, &cost).unwrap();
    assert_eq!(third.class, StepClass::CacheCapture);

    // Shutdown preemption still updates CoFinish hold telemetry for waiting finishable prompts.
    let mut co_finish = SetupAwarePartition::new(PartitionParams {
        stall_cap: StallCap::from_millis(NonZeroU32::new(50).unwrap()),
        ..PartitionParams::co_finish()
    });
    let _ = co_finish.plan(&shutdown_view, &cost).unwrap();
    let holds_started = co_finish
        .telemetry()
        .into_iter()
        .find(|(k, _)| *k == "holds_started")
        .map(|(_, v)| v)
        .unwrap();
    assert_eq!(holds_started, 1.0);
}

#[test]
fn cache_io_predictions_saturate_on_positive_overflow() {
    let terms = CacheIoCostTerms::new(0.0, f64::MAX, f64::MAX, 0.0).unwrap();
    for bytes in [1_048_576, 2 * 1_048_576] {
        assert_eq!(
            terms.predict_capture(&CacheCaptureShape { bytes }),
            Duration::MAX
        );
        assert_eq!(
            terms.predict_restore(&CacheRestoreShape {
                bytes,
                chain_depth: 0,
            }),
            Duration::MAX
        );
    }
}

#[test]
fn overflowed_step_predictions_do_not_favor_mixing() {
    let terms = StepCostTerms {
        per_prompt_token: f64::MAX,
        ..StepCostTerms::GB10_QWEN35_4B
    };
    let cost = FixedStepCost::linear(terms, Ubatch::DEFAULT);
    let price = MixOrSplit::price(&cost, 1, 2, 1, 0);
    assert_eq!(price.prompt_step, Duration::MAX);
    assert!(!price.mixing_pays());
}

#[test]
fn online_step_cost_learns_cache_io_and_compares_restore_against_prefill() {
    assert!(CacheIoCostTerms::new(-1.0, 1.0, 1.0, 0.5).is_none());
    assert!(CacheIoCostTerms::new(1.0, f64::NAN, 1.0, 0.5).is_none());
    assert!(CacheIoCostTerms::new(1.0, 1.0, f64::INFINITY, 0.5).is_none());

    let mut online = OnlineStepCost::seeded(StepCostTerms::GB10_QWEN35_4B, Ubatch::DEFAULT);
    let initial = online.cache_io();
    // Sub-floor payloads (including 0 and 4 KiB jitter spikes) do not poison per-MiB rates.
    online.observe_capture(&CacheCaptureShape { bytes: 0 }, Duration::from_millis(500));
    online.observe_capture(
        &CacheCaptureShape { bytes: 4_096 },
        Duration::from_millis(25),
    );
    online.observe_restore(
        &CacheRestoreShape {
            bytes: 4_096,
            chain_depth: 1,
        },
        Duration::from_millis(25),
    );
    assert_eq!(online.cache_io(), initial);

    // First >=64 KiB observation seeds capture and restore independently; subsequent EWMA converges.
    let cap_shape = CacheCaptureShape {
        bytes: 20 * 1_048_576,
    };
    let rest_shape = CacheRestoreShape {
        bytes: 10 * 1_048_576,
        chain_depth: 2,
    };
    // True capture rate: (61 - 1) / 20 = 3.0 ms/MiB. True restore rate: (12 - 1 - 2*0.5) / 10 = 1.0 ms/MiB.
    online.observe_capture(&cap_shape, Duration::from_millis(61));
    online.observe_restore(&rest_shape, Duration::from_millis(12));
    assert!((online.cache_io().capture_per_mib_ms() - 3.0).abs() < 1e-6);
    assert!((online.cache_io().restore_per_mib_ms() - 1.0).abs() < 1e-6);

    // One huge outlier is innovation-clamped rather than blowing up the learned rate.
    online.observe_capture(&cap_shape, Duration::from_secs(60));
    assert!(online.cache_io().capture_per_mib_ms() <= 13.5);
    for _ in 0..32 {
        online.observe_capture(&cap_shape, Duration::from_millis(61));
    }
    assert!((online.cache_io().capture_per_mib_ms() - 3.0).abs() < 0.05);
    assert!((online.cache_io().restore_per_mib_ms() - 1.0).abs() < 1e-6);

    let fixed = FixedStepCost::GB10_QWEN35_4B;
    let fast_restore = CacheRestoreShape {
        bytes: 8 * 1_048_576,
        chain_depth: 1,
    };
    let slow_restore = CacheRestoreShape {
        bytes: 2_048 * 1_048_576,
        chain_depth: 20,
    };
    assert!(fixed.restore_beats_prefill(&fast_restore, 512, 512));
    assert!(!fixed.restore_beats_prefill(&slow_restore, 512, 512));
    assert!(!fixed.restore_beats_prefill(&fast_restore, 0, 0));
}

#[test]
fn off_primary_cycling_gates_non_shutdown_cache_captures_by_wave_eta() {
    let cost = FixedStepCost::GB10_QWEN35_4B;
    let background = [capture_offer(
        1,
        16,
        CacheCaptureUrgency::Background,
        CacheCaptureKind::Full,
    )];
    let shutdown = [capture_offer(
        1,
        16,
        CacheCaptureUrgency::Shutdown,
        CacheCaptureKind::Full,
    )];

    let mut policy = SetupAwarePartition::new(PartitionParams::shortest_first());

    // Without an ETA budget, active off-primary waves hold background captures.
    let no_eta_view = StepView::new_with_captures(&[], &[], &background, limits())
        .unwrap()
        .with_engine(EngineFacts {
            prefix_hit_ratio: None,
            off_primary_cycling: true,
            next_verify_wave_eta: None,
        });
    assert!(policy.plan(&no_eta_view, &cost).is_err());

    // Tight ETA holds a capture that exceeds the remaining overlap gap.
    let tight_eta_view = StepView::new_with_captures(&[], &[], &background, limits())
        .unwrap()
        .with_engine(EngineFacts {
            prefix_hit_ratio: None,
            off_primary_cycling: true,
            next_verify_wave_eta: Some(Duration::from_micros(100)),
        });
    assert!(policy.plan(&tight_eta_view, &cost).is_err());

    // Generous ETA admits a capture that fits cleanly inside the gap.
    let fit_eta_view = StepView::new_with_captures(&[], &[], &background, limits())
        .unwrap()
        .with_engine(EngineFacts {
            prefix_hit_ratio: None,
            off_primary_cycling: true,
            next_verify_wave_eta: Some(Duration::from_secs(1)),
        });
    let admitted = policy.plan(&fit_eta_view, &cost).unwrap();
    assert_eq!(admitted.class, StepClass::CacheCapture);

    // Shutdown captures are always admitted even while off-primary waves cycle.
    let shutdown_view = StepView::new_with_captures(&[], &[], &shutdown, limits())
        .unwrap()
        .with_engine(EngineFacts {
            prefix_hit_ratio: None,
            off_primary_cycling: true,
            next_verify_wave_eta: None,
        });
    let shutdown_decision = policy.plan(&shutdown_view, &cost).unwrap();
    assert_eq!(shutdown_decision.class, StepClass::CacheCapture);
}

#[test]
fn plan_capture_when_held_does_not_mutate_partition_state() {
    let cost = FixedStepCost::GB10_QWEN35_4B
        .with_cache_io(CacheIoCostTerms::new(5.0, 1.0, 1.0, 0.5).unwrap());
    let mut online = OnlineStepCost::seeded(StepCostTerms::GB10_QWEN35_4B, Ubatch::DEFAULT);
    online.observe(&StepShape::decode_only(2, 128), Duration::from_millis(80));
    online.observe_capture(
        &CacheCaptureShape {
            bytes: 20 * 1_048_576,
        },
        Duration::from_millis(25),
    );

    let mut policy = SetupAwarePartition::new(PartitionParams::co_finish());
    let gens = generating(2, 128);
    let no_offer = [WaitingPrompt {
        offer: None,
        ..prompt(0, 512, 512)
    }];
    let under_cap = [capture_offer(
        0,
        20,
        CacheCaptureUrgency::Background,
        CacheCaptureKind::Full,
    )];
    let under_view = StepView::new_with_captures(&gens, &no_offer, &under_cap, limits()).unwrap();
    let with_offer = [prompt(0, 512, 512)];
    let blocked_view =
        StepView::new_with_captures(&gens, &with_offer, &under_cap, limits()).unwrap();

    // Held behind a waiting prompt does not touch effective_stall_cap or CoFinish holds.
    let initial_telemetry = policy.telemetry();
    assert!(!policy.last_step_stalled_decode());
    assert!(
        policy
            .plan_capture(&blocked_view, &online)
            .unwrap()
            .is_none(),
        "waiting prompt offer should hold background capture"
    );
    assert_eq!(policy.telemetry(), initial_telemetry);

    // Admitted capture sets last_step_stalled_decode; repeated plan_capture calls stay held
    // and leave telemetry untouched until a real decode step runs.
    let admitted = policy.plan_capture(&under_view, &cost).unwrap().unwrap();
    assert_eq!(admitted.class, StepClass::CacheCapture);
    assert!(policy.last_step_stalled_decode());
    let after_admit = policy.telemetry();
    for _ in 0..3 {
        assert!(policy.plan_capture(&under_view, &cost).unwrap().is_none());
        assert_eq!(policy.telemetry(), after_admit);
    }

    let decode_view = StepView::new(&gens, &no_offer, limits()).unwrap();
    let decode = policy.plan(&decode_view, &cost).unwrap();
    assert_eq!(decode.class, StepClass::DecodeOnly);
    assert!(policy.last_step_stalled_decode());
    assert!(policy.plan_capture(&under_view, &cost).unwrap().is_none());
    policy.observe(&StepShape::decode_only(1, 4096), Duration::from_millis(12));
    assert!(!policy.last_step_stalled_decode());
    policy.note_unshaped_capture_step();
    assert!(policy.last_step_stalled_decode());
    assert!(policy.plan_capture(&under_view, &cost).unwrap().is_none());
    let decode = policy.plan(&decode_view, &cost).unwrap();
    assert_eq!(decode.class, StepClass::DecodeOnly);
    assert!(policy.last_step_stalled_decode());
    policy.observe(&StepShape::decode_only(1, 4096), Duration::from_millis(12));
    assert!(!policy.last_step_stalled_decode());
    let after_decode = policy.plan_capture(&under_view, &cost).unwrap().unwrap();
    assert_eq!(after_decode.class, StepClass::CacheCapture);
}

#[test]
fn cache_capture_policy_enforces_precedence_stall_cap_and_alternation() {
    let mut online = OnlineStepCost::seeded(StepCostTerms::GB10_QWEN35_4B, Ubatch::DEFAULT);
    online.observe_capture(
        &CacheCaptureShape {
            bytes: 300 * 1_048_576,
        },
        Duration::from_millis(305),
    );
    let mut policy = CacheCapturePolicy::new(StallCap::DEFAULT);
    assert_eq!(policy.stall_cap(), StallCap::DEFAULT);

    // Idle capture is admitted unconditionally with zero decode stall.
    let small_offer = [capture_offer(
        0,
        20,
        CacheCaptureUrgency::Background,
        CacheCaptureKind::Full,
    )];
    let idle_view = StepView::new_with_captures(&[], &[], &small_offer, limits()).unwrap();
    let idle = policy.plan(&idle_view, &online).unwrap().unwrap();
    assert_eq!(idle.class, StepClass::CacheCapture);
    assert_eq!(idle.predicted_stall, Duration::ZERO);

    // Waiting prompt holds non-shutdown capture.
    let gens = generating(2, 128);
    let with_offer = [prompt(0, 512, 512)];
    let blocked_view =
        StepView::new_with_captures(&gens, &with_offer, &small_offer, limits()).unwrap();
    assert!(policy.plan(&blocked_view, &online).unwrap().is_none());

    // Before decode_observed() > 0, StallCap::Auto clamps at min_step_cap (250 ms), holding 305 ms.
    let no_offer = [WaitingPrompt {
        offer: None,
        ..prompt(0, 512, 512)
    }];
    let medium_offer = [capture_offer(
        1,
        300,
        CacheCaptureUrgency::TurnEnd,
        CacheCaptureKind::Full,
    )];
    let medium_view =
        StepView::new_with_captures(&gens, &no_offer, &medium_offer, limits()).unwrap();
    assert!(policy.plan(&medium_view, &online).unwrap().is_none());

    // Observing an 80 ms decode raises effective_stall_cap above 305 ms and admits the capture.
    online.observe(&StepShape::decode_only(2, 128), Duration::from_millis(80));
    let admitted = policy.plan(&medium_view, &online).unwrap().unwrap();
    assert_eq!(admitted.class, StepClass::CacheCapture);
    assert!(policy.last_step_stalled_decode());
    assert!(policy.effective_stall_cap() > Duration::from_millis(305));
    assert_ne!(policy.effective_stall_cap(), StallCap::DEFAULT.get());

    // Alternates only after note_compute_step(false), not note_compute_step(true).
    assert!(policy.plan(&medium_view, &online).unwrap().is_none());
    policy.note_compute_step(true);
    assert!(policy.plan(&medium_view, &online).unwrap().is_none());
    policy.note_compute_step(false);
    assert!(!policy.last_step_stalled_decode());
    policy.note_unshaped_capture_step();
    assert!(policy.last_step_stalled_decode());
    assert!(policy.plan(&medium_view, &online).unwrap().is_none());
    policy.note_compute_step(false);
    assert!(!policy.last_step_stalled_decode());
    assert!(policy.plan(&medium_view, &online).unwrap().is_some());

    // Shutdown bypasses waiting prompts, stall cap, and alternation.
    let shutdown_offer = [capture_offer(
        2,
        1_024,
        CacheCaptureUrgency::Shutdown,
        CacheCaptureKind::Full,
    )];
    let shutdown_view =
        StepView::new_with_captures(&gens, &with_offer, &shutdown_offer, limits()).unwrap();
    let shutdown = policy.plan(&shutdown_view, &online).unwrap().unwrap();
    assert_eq!(shutdown.class, StepClass::CacheCapture);
}

#[test]
fn auto_stall_cap_without_decode_rows_stays_at_the_minimum_once_decode_is_observed() {
    let mut online = OnlineStepCost::seeded(StepCostTerms::GB10_QWEN35_4B, Ubatch::DEFAULT);
    // A decode observation anchors the intercept; with no generating rows there is no
    // decode step to time, so that intercept must not size the cap.
    online.observe(&StepShape::decode_only(2, 128), Duration::from_millis(80));
    let mut policy = CacheCapturePolicy::new(StallCap::DEFAULT);
    let offer = [capture_offer(
        0,
        20,
        CacheCaptureUrgency::Background,
        CacheCaptureKind::Full,
    )];
    let idle_view = StepView::new_with_captures(&[], &[], &offer, limits()).unwrap();
    assert!(policy.plan(&idle_view, &online).unwrap().is_some());
    assert_eq!(
        policy.effective_stall_cap(),
        DynamicStallConfig::DEFAULT.min_step_cap()
    );

    // The same model with generating rows sizes the cap from the predicted decode step.
    let gens = generating(2, 128);
    let decode_view = StepView::new_with_captures(&gens, &[], &offer, limits()).unwrap();
    assert!(policy.plan(&decode_view, &online).unwrap().is_some());
    assert!(policy.effective_stall_cap() > DynamicStallConfig::DEFAULT.min_step_cap());
}
