use super::*;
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
    };
    let truth_cost = FixedStepCost::linear(truth, Ubatch::DEFAULT);
    let mut online = OnlineStepCost::seeded(StepCostTerms::GB10_QWEN35_4B, Ubatch::DEFAULT);
    let mut cases = Cases(0x5eed);
    let shape = |cases: &mut Cases| {
        let prompts = cases.below(4);
        StepShape {
            decode_rows: cases.below(17),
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
