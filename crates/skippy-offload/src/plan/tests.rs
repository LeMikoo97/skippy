use super::*;
use std::num::{NonZeroU32, NonZeroU64, NonZeroUsize};
use std::time::Duration;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum TestWorkload {
    Kernel,
    Sequence,
}

impl OffloadWorkload for TestWorkload {
    fn as_str(self) -> &'static str {
        match self {
            Self::Kernel => "kernel",
            Self::Sequence => "sequence",
        }
    }

    fn is_sequence(self) -> bool {
        matches!(self, Self::Sequence)
    }
}

struct TestDevice;

impl OffloadDevice for TestDevice {
    type Workload = TestWorkload;
    const NAME: &'static str = "test_device";
    const DEFAULT_COST_TERMS: OffloadCostTerms = OffloadCostTerms::GENERIC_DEFAULT;
    const DEFAULT_SLOTS: OffloadSlots = OffloadSlots::DEFAULT;
}

fn waiting(order: u64, model: &str, units: f64) -> WaitingDispatch<TestDevice> {
    WaitingDispatch {
        order,
        model: OffloadModelKey::from_name(model),
        workload: TestWorkload::Kernel,
        priority: OffloadPriority::Normal,
        units: OffloadCostUnits::new(units).unwrap(),
        waited: Duration::ZERO,
        model_concurrency: ModelConcurrency::Exclusive,
        fallback_policy: FallbackPolicy::DeviceOnly,
        program_residency: ProgramResidency::Warm,
        residency: ResidencyTier::DeviceLocal,
        transfer_bytes: TransferBytes::ZERO,
    }
}

fn active(model: &str, model_concurrency: ModelConcurrency) -> ActiveDispatch<TestDevice> {
    ActiveDispatch {
        model: OffloadModelKey::from_name(model),
        workload: TestWorkload::Kernel,
        units: OffloadCostUnits::ONE,
        elapsed: Duration::from_millis(5),
        model_concurrency,
        residency: ResidencyTier::DeviceLocal,
        transfer_bytes: TransferBytes::ZERO,
    }
}

fn limits(slots: usize, batch: usize, per_model: usize) -> OffloadLimits {
    OffloadLimits {
        max_in_flight: OffloadSlots::new(NonZeroUsize::new(slots).unwrap()),
        max_batch_pick: NonZeroUsize::new(batch).unwrap(),
        max_per_model: NonZeroUsize::new(per_model).unwrap(),
    }
}

#[test]
fn view_rejects_invalid_inputs() {
    let lim = limits(2, 2, 2);
    assert_eq!(
        OffloadView::<TestDevice>::new(&[], &[], lim).unwrap_err(),
        OffloadViewError::NoWork
    );

    let dup_orders = [waiting(1, "a", 1.0), waiting(1, "b", 1.0)];
    assert_eq!(
        OffloadView::new(&[], &dup_orders, lim).unwrap_err(),
        OffloadViewError::OrderTwice
    );

    let too_many_active = [
        active("a", ModelConcurrency::Exclusive),
        active("b", ModelConcurrency::Exclusive),
        active("c", ModelConcurrency::Exclusive),
    ];
    assert_eq!(
        OffloadView::new(&too_many_active, &[waiting(1, "d", 1.0)], lim).unwrap_err(),
        OffloadViewError::OverInFlight
    );

    let dup_exclusive = [
        active("a", ModelConcurrency::Exclusive),
        active("a", ModelConcurrency::Exclusive),
    ];
    assert_eq!(
        OffloadView::new(&dup_exclusive, &[waiting(1, "b", 1.0)], lim).unwrap_err(),
        OffloadViewError::DuplicateExclusiveActive
    );
}

#[test]
fn plan_enforces_every_invariant() {
    let mut w0 = waiting(0, "a", 1.0);
    w0.model_concurrency = ModelConcurrency::Exclusive;
    let mut w1 = waiting(1, "a", 1.0);
    w1.model_concurrency = ModelConcurrency::Exclusive;
    let mut w2 = waiting(2, "b", 1.0);
    w2.fallback_policy = FallbackPolicy::CpuFallback;
    let queue = [w0, w1, w2];
    let view = OffloadView::new(&[], &queue, limits(1, 1, 1)).unwrap();

    assert_eq!(
        OffloadPlan::new(
            &view,
            vec![PlannedDispatch {
                waiting: 0,
                target: OffloadTarget::Device
            }],
            vec![OffloadHeld {
                waiting: 1,
                reason: OffloadHoldReason::ModelBusy
            }]
        )
        .unwrap_err(),
        OffloadPlanError::UnaccountedWaiting
    );

    assert_eq!(
        OffloadPlan::new(
            &view,
            vec![PlannedDispatch {
                waiting: 0,
                target: OffloadTarget::Fallback
            }],
            vec![
                OffloadHeld {
                    waiting: 1,
                    reason: OffloadHoldReason::ModelBusy
                },
                OffloadHeld {
                    waiting: 2,
                    reason: OffloadHoldReason::SlotsFull
                },
            ]
        )
        .unwrap_err(),
        OffloadPlanError::FallbackNotAllowed
    );

    assert_eq!(
        OffloadPlan::new(
            &view,
            vec![
                PlannedDispatch {
                    waiting: 0,
                    target: OffloadTarget::Device
                },
                PlannedDispatch {
                    waiting: 2,
                    target: OffloadTarget::Device
                },
            ],
            vec![OffloadHeld {
                waiting: 1,
                reason: OffloadHoldReason::ModelBusy
            }]
        )
        .unwrap_err(),
        OffloadPlanError::OverSlots
    );

    let view2 = OffloadView::new(&[], &queue, limits(3, 3, 2)).unwrap();
    assert_eq!(
        OffloadPlan::new(
            &view2,
            vec![
                PlannedDispatch {
                    waiting: 0,
                    target: OffloadTarget::Device
                },
                PlannedDispatch {
                    waiting: 1,
                    target: OffloadTarget::Device
                },
            ],
            vec![OffloadHeld {
                waiting: 2,
                reason: OffloadHoldReason::NotChosen
            }]
        )
        .unwrap_err(),
        OffloadPlanError::ExclusiveModelConflict
    );

    assert_eq!(
        OffloadPlan::new(
            &view2,
            vec![PlannedDispatch {
                waiting: 0,
                target: OffloadTarget::Device
            }],
            vec![
                OffloadHeld {
                    waiting: 0,
                    reason: OffloadHoldReason::NotChosen
                },
                OffloadHeld {
                    waiting: 1,
                    reason: OffloadHoldReason::ModelBusy
                },
                OffloadHeld {
                    waiting: 2,
                    reason: OffloadHoldReason::NotChosen
                },
            ]
        )
        .unwrap_err(),
        OffloadPlanError::HeldAndPlanned
    );

    let valid = OffloadPlan::new(
        &view,
        vec![
            PlannedDispatch {
                waiting: 0,
                target: OffloadTarget::Device,
            },
            PlannedDispatch {
                waiting: 2,
                target: OffloadTarget::Fallback,
            },
        ],
        vec![OffloadHeld {
            waiting: 1,
            reason: OffloadHoldReason::ModelBusy,
        }],
    )
    .unwrap();
    assert_eq!(valid.device_count(), 1);
    assert_eq!(valid.fallback_count(), 1);
}

#[test]
fn latency_bounded_respects_priority_aging_contention_and_fallback() {
    let cost = FixedOffloadCost::<TestDevice>::new(OffloadCostTerms {
        fixed_ms: 1.0,
        per_unit_ms: 2.0,
        per_concurrent_ms: 5.0,
        concurrent_per_unit_ms: 4.0,
        cold_ms: 20.0,
        sequence_overhead_ms: 6.0,
        per_mib_ms: 0.0,
    });
    let mut policy = LatencyBoundedPolicy::<TestDevice>::new(LatencyBoundedParams {
        contention_cap: ContentionCap::from_millis(NonZeroU32::new(10).unwrap()),
        max_wait: MaxWait::from_millis(NonZeroU32::new(500).unwrap()),
        fallback_wait: FallbackWait::IMMEDIATE,
        ..LatencyBoundedParams::default()
    });

    let mut bg_aged = waiting(0, "depth", 4.0);
    bg_aged.priority = OffloadPriority::Background;
    bg_aged.waited = Duration::from_millis(600);

    let mut interactive = waiting(1, "embed", 1.0);
    interactive.priority = OffloadPriority::Interactive;

    let mut heavy_fallback = waiting(2, "seq", 3.0);
    heavy_fallback.workload = TestWorkload::Sequence;
    heavy_fallback.fallback_policy = FallbackPolicy::CpuFallback;

    let queue = [bg_aged, interactive, heavy_fallback];
    let view = OffloadView::new(&[], &queue, limits(3, 3, 2)).unwrap();
    let decision = policy.plan(&view, &cost).unwrap();

    assert_eq!(
        decision.plan.dispatches(),
        &[
            PlannedDispatch {
                waiting: 0,
                target: OffloadTarget::Device
            },
            PlannedDispatch {
                waiting: 1,
                target: OffloadTarget::Device
            },
            PlannedDispatch {
                waiting: 2,
                target: OffloadTarget::Fallback
            },
        ]
    );
    assert!(decision.plan.held().is_empty());
}

#[test]
fn latency_bounded_admits_two_concurrent_shared_drafts_under_p2_pool() {
    let apple_silicon_cost = FixedOffloadCost::<TestDevice>::new(OffloadCostTerms {
        fixed_ms: 0.5,
        per_unit_ms: 1.5,
        per_concurrent_ms: 0.8,
        concurrent_per_unit_ms: 0.35,
        cold_ms: 25.0,
        sequence_overhead_ms: 6.0,
        per_mib_ms: 0.005,
    });
    let mut policy = LatencyBoundedPolicy::<TestDevice>::default();
    let model = OffloadModelKey::from_name("dflash-draft");
    let pools = [ModelPoolInfo {
        model,
        capacity: NonZeroUsize::new(2).unwrap(),
        residency: ResidencyTier::DeviceLocal,
    }];
    let lim = OffloadLimits::default();

    for (units, residency) in [
        (0.5, ProgramResidency::Warm),
        (4.0, ProgramResidency::Warm),
        (16.0, ProgramResidency::Warm),
        (16.0, ProgramResidency::Cold),
    ] {
        let req = |order: u64| {
            let mut item = waiting(order, "dflash-draft", units);
            item.priority = OffloadPriority::Interactive;
            item.model_concurrency = ModelConcurrency::Shared;
            item.program_residency = residency;
            item
        };

        let queue_two = [req(0), req(1)];
        let view_two = OffloadView::new(&[], &queue_two, lim)
            .unwrap()
            .with_model_pools(&pools);
        let decision_two = policy.plan(&view_two, &apple_silicon_cost).unwrap();
        assert_eq!(decision_two.plan.device_count(), 2);
        assert!(decision_two.plan.held().is_empty());

        let active_one = [active("dflash-draft", ModelConcurrency::Shared)];
        let queue_more = [req(2), req(3)];
        let view_more = OffloadView::new(&active_one, &queue_more, lim)
            .unwrap()
            .with_model_pools(&pools);
        let decision_more = policy.plan(&view_more, &apple_silicon_cost).unwrap();
        assert_eq!(decision_more.plan.device_count(), 1);
        assert_eq!(
            decision_more.plan.held(),
            &[OffloadHeld {
                waiting: 1,
                reason: OffloadHoldReason::ModelBusy,
            }]
        );
    }
}

#[test]
fn online_cost_model_learns_and_bounds_unexcited_directions() {
    let truth = OffloadCostTerms {
        fixed_ms: 2.0,
        per_unit_ms: 4.5,
        per_concurrent_ms: 3.0,
        concurrent_per_unit_ms: 1.0,
        cold_ms: 25.0,
        sequence_overhead_ms: 6.0,
        per_mib_ms: 0.01,
    };
    let seed = TestDevice::DEFAULT_COST_TERMS;
    let mut model = OnlineOffloadCost::<TestDevice>::seeded(seed);

    for step in 0..400u64 {
        let units = OffloadCostUnits::new(1.0 + (step % 5) as f64).unwrap();
        let conc = NonZeroUsize::new(1 + (step as usize % 3)).unwrap();
        let shape =
            OffloadShape::at_concurrency(TestWorkload::Kernel, units, conc, ProgramResidency::Warm);
        let actual = FixedOffloadCost::new(truth).predict(&shape);
        model.observe(&shape, actual);
    }

    let probe = OffloadShape::at_concurrency(
        TestWorkload::Kernel,
        OffloadCostUnits::new(3.0).unwrap(),
        NonZeroUsize::new(2).unwrap(),
        ProgramResidency::Warm,
    );
    let expected = FixedOffloadCost::new(truth).predict(&probe).as_secs_f64();
    let got = model.predict(&probe).as_secs_f64();
    assert!(
        (got - expected).abs() < 0.0005,
        "expected {expected:.6}s, got {got:.6}s"
    );

    let learned = model.terms();
    assert!((learned.cold_ms - seed.cold_ms).abs() < 1e-9);
    assert!((learned.sequence_overhead_ms - seed.sequence_overhead_ms).abs() < 1e-9);
    assert!((learned.per_mib_ms - seed.per_mib_ms).abs() < 1e-9);
    assert_eq!(model.observed(), 400);
}

#[test]
fn shared_cost_terms_publish_and_version_lock_free() {
    let shared = SharedCostTerms::new();
    assert!(shared.read().is_none());

    let mut terms = OffloadCostTerms::GENERIC_DEFAULT;
    terms.fixed_ms = 1.25;
    shared.publish(&terms);
    let first = shared.read().unwrap();
    assert_eq!(first.version, 1);
    assert_eq!(first.terms, terms);

    terms.per_unit_ms = 3.75;
    shared.publish(&terms);
    let second = shared.read().unwrap();
    assert_eq!(second.version, 2);
    assert_eq!(second.terms, terms);
}

#[test]
fn shared_cost_terms_multi_writer_preserves_seqlock_parity_and_coherence() {
    use std::sync::Arc;
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::thread;

    let shared = Arc::new(SharedCostTerms::new());
    let done = Arc::new(AtomicBool::new(false));
    let mut writers = Vec::new();
    for writer_id in 1usize..=4 {
        let shared = Arc::clone(&shared);
        writers.push(thread::spawn(move || {
            for iter in 1usize..=500 {
                let tag = (writer_id * 1_000 + iter) as f64;
                let terms = OffloadCostTerms::from_array([tag; OffloadCostTerms::COUNT]);
                shared.publish(&terms);
            }
        }));
    }

    let reader_shared = Arc::clone(&shared);
    let reader_done = Arc::clone(&done);
    let reader = thread::spawn(move || {
        let mut last_version = 0u64;
        while !reader_done.load(Ordering::Acquire) {
            if let Some(published) = reader_shared.read() {
                assert!(published.version >= last_version);
                last_version = published.version;
                let arr = published.terms.as_array();
                assert!(
                    arr.iter().all(|&v| v == arr[0]),
                    "reader observed torn cost terms: {arr:?}"
                );
            }
        }
        last_version
    });

    for writer in writers {
        writer.join().unwrap();
    }
    done.store(true, Ordering::Release);
    let _ = reader.join().unwrap();
    let final_pub = shared.read().expect("seqlock sequence must end even");
    assert_eq!(final_pub.version, 4 * 500);
    let arr = final_pub.terms.as_array();
    assert!(arr.iter().all(|&v| v == arr[0]));
}

#[test]
fn assign_workers_balances_heaviest_first() {
    let costs = [
        Duration::from_millis(2),
        Duration::from_millis(9),
        Duration::from_millis(5),
        Duration::from_millis(6),
    ];
    let batches = assign_workers(&costs, NonZeroUsize::new(2).unwrap());
    let totals: Vec<Duration> = batches
        .iter()
        .map(|batch| batch.iter().map(|&idx| costs[idx]).sum())
        .collect();
    assert_eq!(
        totals,
        vec![Duration::from_millis(11), Duration::from_millis(11)]
    );
}

#[test]
fn cost_models_saturate_extreme_and_non_finite_predictions() {
    let huge_units = OffloadCostUnits::new(f64::from(f32::MAX)).unwrap();
    let huge_shape =
        OffloadShape::<TestDevice>::solo(TestWorkload::Kernel, huge_units, ProgramResidency::Warm);
    assert_eq!(
        FixedOffloadCost::<TestDevice>::default().predict(&huge_shape),
        Duration::MAX
    );
    assert_eq!(
        OnlineOffloadCost::<TestDevice>::default().predict(&huge_shape),
        Duration::MAX
    );

    let cases = [
        (f64::NAN, Duration::ZERO),
        (f64::NEG_INFINITY, Duration::ZERO),
        (-5.0, Duration::ZERO),
        (f64::INFINITY, Duration::MAX),
    ];
    for (fixed_ms, expected) in cases {
        let model = FixedOffloadCost::<TestDevice>::new(OffloadCostTerms {
            fixed_ms,
            per_unit_ms: 0.0,
            per_concurrent_ms: 0.0,
            concurrent_per_unit_ms: 0.0,
            cold_ms: 0.0,
            sequence_overhead_ms: 0.0,
            per_mib_ms: 0.0,
        });
        assert_eq!(
            model.predict(&OffloadShape::solo(
                TestWorkload::Kernel,
                OffloadCostUnits::ONE,
                ProgramResidency::Warm,
            )),
            expected
        );
    }
}

#[test]
fn anticipation_holds_long_low_priority_for_imminent_high_priority_hint() {
    let cost = FixedOffloadCost::<TestDevice>::new(OffloadCostTerms {
        fixed_ms: 1.0,
        per_unit_ms: 5.0,
        per_concurrent_ms: 1.0,
        concurrent_per_unit_ms: 0.5,
        cold_ms: 10.0,
        sequence_overhead_ms: 4.0,
        per_mib_ms: 0.01,
    });
    let mut policy = LatencyBoundedPolicy::<TestDevice>::new(LatencyBoundedParams {
        reservation_slack: ReservationSlack::from_millis(2),
        ..LatencyBoundedParams::default()
    });

    let mut depth = waiting(0, "depth", 5.0);
    depth.priority = OffloadPriority::Background;
    let dflash = OffloadModelKey::from_name("dflash");
    let upcoming = [UpcomingDispatch {
        id: HintId::new(NonZeroU64::new(1).unwrap()),
        model: dflash,
        workload: TestWorkload::Kernel,
        priority: OffloadPriority::Interactive,
        units: OffloadCostUnits::ONE,
        remaining_eta: Duration::from_millis(5),
        model_concurrency: ModelConcurrency::Exclusive,
        program_residency: ProgramResidency::Warm,
        residency: ResidencyTier::DeviceLocal,
        transfer_bytes: TransferBytes::ZERO,
    }];
    let queue = [depth];
    let view = OffloadView::new(&[], &queue, limits(1, 1, 1))
        .unwrap()
        .with_upcoming(&upcoming);
    let decision = policy.plan(&view, &cost).unwrap();

    assert!(decision.plan.dispatches().is_empty());
    assert_eq!(
        decision.plan.held(),
        &[OffloadHeld {
            waiting: 0,
            reason: OffloadHoldReason::ReservedForHigherPriority,
        }]
    );
    let held_reserved = policy
        .telemetry()
        .into_iter()
        .find_map(|(k, v)| (k == "held_reserved").then_some(v))
        .unwrap();
    assert_eq!(held_reserved, 1.0);
}

#[test]
fn anticipation_admits_short_low_priority_finishing_before_hint_eta_plus_slack() {
    let cost = FixedOffloadCost::<TestDevice>::new(OffloadCostTerms {
        fixed_ms: 1.0,
        per_unit_ms: 2.0,
        ..OffloadCostTerms::GENERIC_DEFAULT
    });
    let mut policy = LatencyBoundedPolicy::<TestDevice>::new(LatencyBoundedParams {
        reservation_slack: ReservationSlack::from_millis(2),
        ..LatencyBoundedParams::default()
    });

    let mut quick = waiting(0, "quick", 1.0);
    quick.priority = OffloadPriority::Background; // 3ms solo <= 5ms + 2ms slack
    let dflash = OffloadModelKey::from_name("dflash");
    let upcoming = [UpcomingDispatch {
        id: HintId::new(NonZeroU64::new(1).unwrap()),
        model: dflash,
        workload: TestWorkload::Kernel,
        priority: OffloadPriority::Interactive,
        units: OffloadCostUnits::ONE,
        remaining_eta: Duration::from_millis(5),
        model_concurrency: ModelConcurrency::Exclusive,
        program_residency: ProgramResidency::Warm,
        residency: ResidencyTier::DeviceLocal,
        transfer_bytes: TransferBytes::ZERO,
    }];
    let queue = [quick];
    let view = OffloadView::new(&[], &queue, limits(1, 1, 1))
        .unwrap()
        .with_upcoming(&upcoming);
    let decision = policy.plan(&view, &cost).unwrap();

    assert_eq!(
        decision.plan.dispatches(),
        &[PlannedDispatch {
            waiting: 0,
            target: OffloadTarget::Device,
        }]
    );
    assert!(decision.plan.held().is_empty());
}

#[test]
fn anticipation_respects_max_wait_starvation_aging() {
    let cost = FixedOffloadCost::<TestDevice>::default();
    let mut policy = LatencyBoundedPolicy::<TestDevice>::new(LatencyBoundedParams {
        max_wait: MaxWait::from_millis(NonZeroU32::new(100).unwrap()),
        ..LatencyBoundedParams::default()
    });

    let mut aged = waiting(0, "depth", 10.0);
    aged.priority = OffloadPriority::Background;
    aged.waited = Duration::from_millis(150);
    let dflash = OffloadModelKey::from_name("dflash");
    let upcoming = [UpcomingDispatch {
        id: HintId::new(NonZeroU64::new(1).unwrap()),
        model: dflash,
        workload: TestWorkload::Kernel,
        priority: OffloadPriority::Interactive,
        units: OffloadCostUnits::ONE,
        remaining_eta: Duration::from_millis(2),
        model_concurrency: ModelConcurrency::Exclusive,
        program_residency: ProgramResidency::Warm,
        residency: ResidencyTier::DeviceLocal,
        transfer_bytes: TransferBytes::ZERO,
    }];
    let queue = [aged];
    let view = OffloadView::new(&[], &queue, limits(1, 1, 1))
        .unwrap()
        .with_upcoming(&upcoming);
    let decision = policy.plan(&view, &cost).unwrap();

    assert_eq!(
        decision.plan.dispatches(),
        &[PlannedDispatch {
            waiting: 0,
            target: OffloadTarget::Device,
        }]
    );
}

#[test]
fn online_cost_isolates_per_model_buckets_caps_lru_and_resets_on_set_terms() {
    let mut model = OnlineOffloadCost::<TestDevice>::default();
    let slow = OffloadModelKey::from_name("depth-anything");
    let fast = OffloadModelKey::from_name("minilm");

    let slow_shape = OffloadShape::solo(
        TestWorkload::Kernel,
        OffloadCostUnits::ONE,
        ProgramResidency::Warm,
    )
    .with_model(slow);
    let fast_shape = OffloadShape::solo(
        TestWorkload::Kernel,
        OffloadCostUnits::ONE,
        ProgramResidency::Warm,
    )
    .with_model(fast);

    for _ in 0..25 {
        model.observe(&slow_shape, Duration::from_millis(120));
        model.observe(&fast_shape, Duration::from_millis(2));
    }

    let slow_pred = model.predict(&slow_shape);
    let fast_pred = model.predict(&fast_shape);
    assert!(slow_pred > Duration::from_millis(90), "got {slow_pred:?}");
    assert!(fast_pred < Duration::from_millis(10), "got {fast_pred:?}");
    assert!(model.terms_for(TestWorkload::Kernel, slow).is_some());
    assert!(model.terms_for(TestWorkload::Kernel, fast).is_some());

    for i in 0..(OnlineOffloadCost::<TestDevice>::MAX_BUCKETS + 10) {
        let key = OffloadModelKey::from_name(&format!("model-{i}"));
        let shape = OffloadShape::solo(
            TestWorkload::Kernel,
            OffloadCostUnits::ONE,
            ProgramResidency::Warm,
        )
        .with_model(key);
        model.observe(&shape, Duration::from_millis(5));
    }
    assert_eq!(
        model.bucket_count(),
        OnlineOffloadCost::<TestDevice>::MAX_BUCKETS
    );

    model.set_terms(TestDevice::DEFAULT_COST_TERMS);
    assert_eq!(model.bucket_count(), 0);
}

#[test]
fn background_pacing_holds_background_during_interactive_primary_and_allows_interactive_and_aged() {
    let cost = FixedOffloadCost::<TestDevice>::default();
    let mut policy = LatencyBoundedPolicy::<TestDevice>::new(
        LatencyBoundedParams::default()
            .with_max_wait(MaxWait::from_millis(NonZeroU32::new(200).unwrap()))
            .with_background_pacing(BackgroundPacing::InterDispatchGap(
                BackgroundGap::from_millis(NonZeroU32::new(60).unwrap()),
            )),
    );

    let mut bg = waiting(0, "depth", 4.0);
    bg.priority = OffloadPriority::Background;
    let mut interactive = waiting(1, "dflash", 1.0);
    interactive.priority = OffloadPriority::Interactive;
    let mut aged_bg = waiting(2, "depth-aged", 4.0);
    aged_bg.priority = OffloadPriority::Background;
    aged_bg.waited = Duration::from_millis(250);

    let queue = [bg, interactive, aged_bg];
    let interactive_host = HostSample {
        primary_activity: PrimaryDeviceActivity::InteractiveServing {
            active_lanes: std::num::NonZeroU16::new(1).unwrap(),
        },
        ..HostSample::default()
    };
    let view = OffloadView::new(&[], &queue, limits(4, 4, 2))
        .unwrap()
        .with_host(interactive_host)
        .with_since_last_background_complete(Some(Duration::from_millis(10)));
    let decision = policy.plan(&view, &cost).unwrap();

    assert_eq!(
        decision.plan.dispatches(),
        &[
            PlannedDispatch {
                waiting: 2,
                target: OffloadTarget::Device,
            },
            PlannedDispatch {
                waiting: 1,
                target: OffloadTarget::Device,
            },
        ]
    );
    assert_eq!(
        decision.plan.held(),
        &[OffloadHeld {
            waiting: 0,
            reason: OffloadHoldReason::BackgroundPacing,
        }]
    );
    let paced = policy
        .telemetry()
        .into_iter()
        .find_map(|(k, v)| (k == "held_background_pacing").then_some(v))
        .unwrap();
    assert_eq!(paced, 1.0);
}

#[test]
fn primary_device_deferral_matrix_and_max_wait_aging() {
    let interactive = PrimaryDeviceActivity::InteractiveServing {
        active_lanes: std::num::NonZeroU16::new(2).unwrap(),
    };
    let cases = [
        (
            PrimaryDeviceDeferral::Disabled,
            PrimaryDeviceActivity::Idle,
            false,
        ),
        (
            PrimaryDeviceDeferral::Disabled,
            PrimaryDeviceActivity::BatchCompute,
            false,
        ),
        (PrimaryDeviceDeferral::Disabled, interactive, false),
        (
            PrimaryDeviceDeferral::DeferWhileInteractive,
            PrimaryDeviceActivity::Idle,
            false,
        ),
        (
            PrimaryDeviceDeferral::DeferWhileInteractive,
            PrimaryDeviceActivity::BatchCompute,
            false,
        ),
        (
            PrimaryDeviceDeferral::DeferWhileInteractive,
            interactive,
            true,
        ),
        (
            PrimaryDeviceDeferral::DeferWhileBusy,
            PrimaryDeviceActivity::Idle,
            false,
        ),
        (
            PrimaryDeviceDeferral::DeferWhileBusy,
            PrimaryDeviceActivity::BatchCompute,
            true,
        ),
        (PrimaryDeviceDeferral::DeferWhileBusy, interactive, true),
    ];
    let cost = FixedOffloadCost::<TestDevice>::new(OffloadCostTerms::GENERIC_DEFAULT);
    let max_wait = MaxWait::from_millis(NonZeroU32::new(60).unwrap());

    for (mode, activity, expect_hold) in cases {
        let mut policy = LatencyBoundedPolicy::<TestDevice>::new(
            LatencyBoundedParams::default()
                .with_primary_device_deferral(mode)
                .with_max_wait(max_wait),
        );
        let waiting = [WaitingDispatch {
            order: 0,
            model: OffloadModelKey::from_name("head"),
            workload: TestWorkload::Kernel,
            units: OffloadCostUnits::ONE,
            priority: OffloadPriority::Interactive,
            waited: Duration::from_millis(5),
            model_concurrency: ModelConcurrency::Exclusive,
            fallback_policy: FallbackPolicy::DeviceOnly,
            program_residency: ProgramResidency::Warm,
            transfer_bytes: TransferBytes::ZERO,
            residency: ResidencyTier::UnifiedMemorySpill,
        }];
        let host = HostSample {
            primary_activity: activity,
            ..HostSample::default()
        };
        let view = OffloadView::new(&[], &waiting, limits(1, 1, 1))
            .unwrap()
            .with_host(host);
        let decision = policy.plan(&view, &cost).unwrap();
        if expect_hold {
            assert_eq!(
                decision.plan.held(),
                &[OffloadHeld {
                    waiting: 0,
                    reason: OffloadHoldReason::PrimaryDeviceBusy,
                }],
                "expected hold for ({mode:?}, {activity:?})"
            );
            let count = policy
                .telemetry()
                .into_iter()
                .find_map(|(k, v)| (k == "held_primary_device_busy").then_some(v))
                .unwrap();
            assert_eq!(count, 1.0);
        } else {
            assert_eq!(
                decision.plan.dispatches().len(),
                1,
                "expected admit for ({mode:?}, {activity:?})"
            );
        }

        // Once waited >= max_wait, starvation aging admits regardless of primary activity.
        let mut aged_waiting = waiting;
        aged_waiting[0].waited = max_wait.get();
        let aged_view = OffloadView::new(&[], &aged_waiting, limits(1, 1, 1))
            .unwrap()
            .with_host(host);
        let aged_decision = policy.plan(&aged_view, &cost).unwrap();
        assert_eq!(aged_decision.plan.dispatches().len(), 1);
    }
}

#[test]
fn online_cost_learns_transfer_bandwidth_slope_without_perturbing_zero_transfer() {
    let truth = OffloadCostTerms {
        fixed_ms: 1.5,
        per_unit_ms: 2.0,
        per_concurrent_ms: 0.8,
        concurrent_per_unit_ms: 0.4,
        cold_ms: 12.0,
        sequence_overhead_ms: 4.0,
        per_mib_ms: 0.05,
    };
    let mut model = OnlineOffloadCost::<TestDevice>::seeded(OffloadCostTerms::GENERIC_DEFAULT);
    let zero_probe = OffloadShape::solo(
        TestWorkload::Kernel,
        OffloadCostUnits::ONE,
        ProgramResidency::Warm,
    );
    let kv_model = OffloadModelKey::from_name("kv-stage");

    for step in 0..300u64 {
        let mib = 8 + (step % 16) * 8;
        let shape = OffloadShape::solo(
            TestWorkload::Kernel,
            OffloadCostUnits::ONE,
            ProgramResidency::Warm,
        )
        .with_model(kv_model)
        .with_transfer_bytes(TransferBytes::from_mib(mib));
        let actual = FixedOffloadCost::new(truth).predict(&shape);
        model.observe(&shape, actual);
    }

    let transfer_probe = OffloadShape::solo(
        TestWorkload::Kernel,
        OffloadCostUnits::ONE,
        ProgramResidency::Warm,
    )
    .with_model(kv_model)
    .with_transfer_bytes(TransferBytes::from_mib(128));
    let expected = FixedOffloadCost::new(truth)
        .predict(&transfer_probe)
        .as_secs_f64();
    let got = model.predict(&transfer_probe).as_secs_f64();
    assert!(
        (got - expected).abs() < 0.0005,
        "expected {expected:.6}s, got {got:.6}s"
    );

    let learned_slope = model
        .terms_for(TestWorkload::Kernel, kv_model)
        .unwrap()
        .per_mib_ms;
    assert!((learned_slope - 0.05).abs() < 0.005, "got {learned_slope}");

    let zero_expected = FixedOffloadCost::new(truth)
        .predict(&zero_probe)
        .as_secs_f64();
    let zero_got = model.predict(&zero_probe).as_secs_f64();
    assert!((zero_got - zero_expected).abs() < 0.001);
}

#[test]
fn shared_cost_terms_clamps_negatives_and_rejects_non_finite() {
    let shared = SharedCostTerms::new();
    let baseline = OffloadCostTerms::GENERIC_DEFAULT;
    assert!(shared.try_publish(&baseline));
    assert_eq!(shared.read().unwrap().version, 1);

    for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        let mut invalid = baseline;
        invalid.fixed_ms = bad;
        assert!(!shared.try_publish(&invalid));
        let current = shared.read().unwrap();
        assert_eq!(current.version, 1);
        assert_eq!(current.terms, baseline);
    }

    let mut negative = baseline;
    negative.per_concurrent_ms = -2.5;
    assert!(shared.try_publish(&negative));
    let published = shared.read().unwrap();
    assert_eq!(published.version, 2);
    assert_eq!(published.terms.per_concurrent_ms, 0.0);
    assert_eq!(published.terms.fixed_ms, baseline.fixed_ms);

    let key = OffloadModelKey::from_u64(0x1234_5678_9abc_def0);
    assert_eq!(key.as_u64(), 0x1234_5678_9abc_def0);
}

#[test]
fn both_policies_price_dispatches_at_final_concurrency() {
    let units = OffloadCostUnits::new(10.0).unwrap();
    let mut heavy = waiting(0, "heavy", units.get());
    heavy.priority = OffloadPriority::Interactive;
    let queue = [heavy, waiting(1, "light", 1.0)];
    let view = OffloadView::new(&[], &queue, limits(2, 2, 1)).unwrap();
    let cost = FixedOffloadCost::<TestDevice>::default();
    let concurrent = NonZeroUsize::new(2).unwrap();
    let final_cost = cost.predict(
        &OffloadShape::at_concurrency(heavy.workload, units, concurrent, ProgramResidency::Warm)
            .with_model(heavy.model),
    );
    let solo_cost = cost.predict(
        &OffloadShape::solo(heavy.workload, units, ProgramResidency::Warm).with_model(heavy.model),
    );
    let mut policies: [Box<dyn OffloadPolicy<TestDevice>>; 2] = [
        Box::new(WorkBalancedPolicy::default()),
        Box::new(LatencyBoundedPolicy::default()),
    ];
    for policy in &mut policies {
        let decision = policy.plan(&view, &cost).unwrap();
        assert_eq!(decision.plan.device_count(), 2);
        assert_eq!(decision.predicted, final_cost);
        assert_eq!(decision.predicted_contention, final_cost - solo_cost);
    }
}
