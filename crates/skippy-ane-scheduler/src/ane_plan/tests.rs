use super::*;
use std::num::{NonZeroU32, NonZeroUsize};
use std::time::Duration;

fn waiting(order: u64, model: &str, units: f64) -> WaitingDispatch {
    WaitingDispatch {
        order,
        model: AneModelKey::from_name(model),
        workload: AneWorkload::CoreMlGraph,
        priority: AnePriority::Normal,
        units: AneCostUnits::new(units).unwrap(),
        waited: Duration::ZERO,
        model_concurrency: ModelConcurrency::Exclusive,
        fallback_policy: FallbackPolicy::DeviceOnly,
        program_residency: ProgramResidency::Warm,
        residency: AneResidencyTier::DeviceLocal,
        transfer_bytes: AneTransferBytes::ZERO,
    }
}

fn active(model: &str, model_concurrency: ModelConcurrency) -> ActiveDispatch {
    ActiveDispatch {
        model: AneModelKey::from_name(model),
        workload: AneWorkload::CoreMlGraph,
        units: AneCostUnits::ONE,
        elapsed: Duration::from_millis(5),
        model_concurrency,
        residency: AneResidencyTier::DeviceLocal,
        transfer_bytes: AneTransferBytes::ZERO,
    }
}

fn limits(slots: usize, batch: usize, per_model: usize) -> AneLimits {
    AneLimits {
        max_in_flight: AneSlots::new(NonZeroUsize::new(slots).unwrap()),
        max_batch_pick: NonZeroUsize::new(batch).unwrap(),
        max_per_model: NonZeroUsize::new(per_model).unwrap(),
    }
}

#[test]
fn view_rejects_invalid_inputs() {
    let lim = limits(2, 2, 2);
    assert_eq!(
        AneView::new(&[], &[], lim).unwrap_err(),
        AneViewError::NoWork
    );

    let dup_orders = [waiting(1, "a", 1.0), waiting(1, "b", 1.0)];
    assert_eq!(
        AneView::new(&[], &dup_orders, lim).unwrap_err(),
        AneViewError::OrderTwice
    );

    let too_many_active = [
        active("a", ModelConcurrency::Exclusive),
        active("b", ModelConcurrency::Exclusive),
        active("c", ModelConcurrency::Exclusive),
    ];
    assert_eq!(
        AneView::new(&too_many_active, &[waiting(1, "d", 1.0)], lim).unwrap_err(),
        AneViewError::OverInFlight
    );

    let dup_exclusive = [
        active("a", ModelConcurrency::Exclusive),
        active("a", ModelConcurrency::Exclusive),
    ];
    assert_eq!(
        AneView::new(&dup_exclusive, &[waiting(1, "b", 1.0)], lim).unwrap_err(),
        AneViewError::DuplicateExclusiveActive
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
    let view = AneView::new(&[], &queue, limits(1, 1, 1)).unwrap();

    assert_eq!(
        AnePlan::new(
            &view,
            vec![PlannedDispatch {
                waiting: 0,
                target: AneTarget::Ane
            }],
            vec![AneHeld {
                waiting: 1,
                reason: AneHoldReason::ModelBusy
            }]
        )
        .unwrap_err(),
        AnePlanError::UnaccountedWaiting
    );

    assert_eq!(
        AnePlan::new(
            &view,
            vec![PlannedDispatch {
                waiting: 0,
                target: AneTarget::CpuFallback
            }],
            vec![
                AneHeld {
                    waiting: 1,
                    reason: AneHoldReason::ModelBusy
                },
                AneHeld {
                    waiting: 2,
                    reason: AneHoldReason::SlotsFull
                },
            ]
        )
        .unwrap_err(),
        AnePlanError::FallbackNotAllowed
    );

    assert_eq!(
        AnePlan::new(
            &view,
            vec![
                PlannedDispatch {
                    waiting: 0,
                    target: AneTarget::Ane
                },
                PlannedDispatch {
                    waiting: 2,
                    target: AneTarget::Ane
                },
            ],
            vec![AneHeld {
                waiting: 1,
                reason: AneHoldReason::ModelBusy
            }]
        )
        .unwrap_err(),
        AnePlanError::OverSlots
    );

    let view2 = AneView::new(&[], &queue, limits(3, 3, 2)).unwrap();
    assert_eq!(
        AnePlan::new(
            &view2,
            vec![
                PlannedDispatch {
                    waiting: 0,
                    target: AneTarget::Ane
                },
                PlannedDispatch {
                    waiting: 1,
                    target: AneTarget::Ane
                },
            ],
            vec![AneHeld {
                waiting: 2,
                reason: AneHoldReason::NotChosen
            }]
        )
        .unwrap_err(),
        AnePlanError::ExclusiveModelConflict
    );

    assert_eq!(
        AnePlan::new(
            &view2,
            vec![PlannedDispatch {
                waiting: 0,
                target: AneTarget::Ane
            }],
            vec![
                AneHeld {
                    waiting: 0,
                    reason: AneHoldReason::NotChosen
                },
                AneHeld {
                    waiting: 1,
                    reason: AneHoldReason::ModelBusy
                },
                AneHeld {
                    waiting: 2,
                    reason: AneHoldReason::NotChosen
                },
            ]
        )
        .unwrap_err(),
        AnePlanError::HeldAndPlanned
    );

    let valid = AnePlan::new(
        &view,
        vec![
            PlannedDispatch {
                waiting: 0,
                target: AneTarget::Ane,
            },
            PlannedDispatch {
                waiting: 2,
                target: AneTarget::CpuFallback,
            },
        ],
        vec![AneHeld {
            waiting: 1,
            reason: AneHoldReason::ModelBusy,
        }],
    )
    .unwrap();
    assert_eq!(valid.ane_count(), 1);
    assert_eq!(valid.cpu_fallback_count(), 1);
}

#[test]
fn latency_bounded_respects_priority_aging_contention_and_fallback() {
    let cost = FixedAneCost {
        terms: AneCostTerms {
            fixed_ms: 1.0,
            per_unit_ms: 2.0,
            per_concurrent_ms: 5.0,
            concurrent_per_unit_ms: 4.0,
            cold_ms: 20.0,
            sequence_overhead_ms: 6.0,
            per_mib_ms: 0.0,
        },
    };
    let mut policy = LatencyBoundedAnePolicy::new(LatencyBoundedParams {
        contention_cap: ContentionCap::from_millis(NonZeroU32::new(10).unwrap()),
        max_wait: MaxWait::from_millis(NonZeroU32::new(500).unwrap()),
        fallback_wait: FallbackWait::IMMEDIATE,
        ..LatencyBoundedParams::default()
    });

    let mut bg_aged = waiting(0, "depth", 4.0);
    bg_aged.priority = AnePriority::Background;
    bg_aged.waited = Duration::from_millis(600);

    let mut interactive = waiting(1, "minilm", 1.0);
    interactive.priority = AnePriority::Interactive;

    let mut heavy_fallback = waiting(2, "whisper", 3.0);
    heavy_fallback.workload = AneWorkload::PackedSequence;
    heavy_fallback.fallback_policy = FallbackPolicy::CpuFallback;

    let queue = [bg_aged, interactive, heavy_fallback];
    let view = AneView::new(&[], &queue, limits(3, 3, 2)).unwrap();
    let decision = policy.plan(&view, &cost).unwrap();

    // Aged background runs first; interactive (units=1, conc=2 -> delta=9ms <= 10ms)
    // fits; heavy_fallback (units=3, conc=3 -> delta=34ms > 10ms) sheds to CPU.
    assert_eq!(
        decision.plan.dispatches(),
        &[
            PlannedDispatch {
                waiting: 0,
                target: AneTarget::Ane
            },
            PlannedDispatch {
                waiting: 1,
                target: AneTarget::Ane
            },
            PlannedDispatch {
                waiting: 2,
                target: AneTarget::CpuFallback
            },
        ]
    );
    assert!(decision.plan.held().is_empty());
}

#[test]
fn online_cost_model_learns_and_bounds_unexcited_directions() {
    let truth = AneCostTerms {
        fixed_ms: 2.0,
        per_unit_ms: 4.5,
        per_concurrent_ms: 3.0,
        concurrent_per_unit_ms: 1.0,
        cold_ms: 25.0,
        sequence_overhead_ms: 6.0,
        per_mib_ms: 0.005,
    };
    let seed = AneCostTerms::APPLE_SILICON_DEFAULT;
    let mut model = OnlineAneCost::seeded(seed);

    for step in 0..400u64 {
        let units = AneCostUnits::new(1.0 + (step % 5) as f64).unwrap();
        let conc = NonZeroUsize::new(1 + (step as usize % 3)).unwrap();
        let shape = AneShape::at_concurrency(
            AneWorkload::CoreMlGraph,
            units,
            conc,
            ProgramResidency::Warm,
        );
        let actual = FixedAneCost { terms: truth }.predict(&shape);
        model.observe(&shape, actual);
    }

    let probe = AneShape::at_concurrency(
        AneWorkload::CoreMlGraph,
        AneCostUnits::new(3.0).unwrap(),
        NonZeroUsize::new(2).unwrap(),
        ProgramResidency::Warm,
    );
    let expected = FixedAneCost { terms: truth }.predict(&probe).as_secs_f64();
    let got = model.predict(&probe).as_secs_f64();
    assert!(
        (got - expected).abs() < 0.0005,
        "expected {expected:.6}s, got {got:.6}s"
    );

    let learned = model.terms();
    assert!((learned.cold_ms - seed.cold_ms).abs() < 1e-9);
    assert!((learned.sequence_overhead_ms - seed.sequence_overhead_ms).abs() < 1e-9);
    assert_eq!(model.observed(), 400);
}

#[test]
fn shared_cost_terms_publish_and_version_lock_free() {
    let shared = SharedAneCostTerms::new();
    assert!(shared.read().is_none());

    let mut terms = AneCostTerms::APPLE_SILICON_DEFAULT;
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
    let huge_units = AneCostUnits::new(f64::from(f32::MAX)).unwrap();
    let huge_shape = AneShape::solo(
        AneWorkload::OcrLineBatch,
        huge_units,
        ProgramResidency::Warm,
    );
    assert_eq!(FixedAneCost::default().predict(&huge_shape), Duration::MAX);
    assert_eq!(OnlineAneCost::default().predict(&huge_shape), Duration::MAX);

    let cases = [
        (f64::NAN, Duration::ZERO),
        (f64::NEG_INFINITY, Duration::ZERO),
        (-5.0, Duration::ZERO),
        (f64::INFINITY, Duration::MAX),
    ];
    for (fixed_ms, expected) in cases {
        let model = FixedAneCost {
            terms: AneCostTerms {
                fixed_ms,
                per_unit_ms: 0.0,
                per_concurrent_ms: 0.0,
                concurrent_per_unit_ms: 0.0,
                cold_ms: 0.0,
                sequence_overhead_ms: 0.0,
                per_mib_ms: 0.0,
            },
        };
        assert_eq!(
            model.predict(&AneShape::solo(
                AneWorkload::CoreMlGraph,
                AneCostUnits::ONE,
                ProgramResidency::Warm,
            )),
            expected
        );
    }
}

#[test]
fn both_policies_price_dispatches_at_final_concurrency() {
    let units = AneCostUnits::new(10.0).unwrap();
    let mut heavy = waiting(0, "heavy", units.get());
    heavy.priority = AnePriority::Interactive;
    let queue = [heavy, waiting(1, "light", 1.0)];
    let view = AneView::new(&[], &queue, limits(2, 2, 1)).unwrap();
    let cost = FixedAneCost::default();
    let concurrent = NonZeroUsize::new(2).unwrap();
    let final_cost = cost.predict(
        &AneShape::at_concurrency(heavy.workload, units, concurrent, ProgramResidency::Warm)
            .with_model(heavy.model),
    );
    let solo_cost = cost.predict(
        &AneShape::solo(heavy.workload, units, ProgramResidency::Warm).with_model(heavy.model),
    );
    let mut policies: [Box<dyn AnePolicy>; 2] = [
        Box::new(WorkBalancedAnePolicy::default()),
        Box::new(LatencyBoundedAnePolicy::default()),
    ];
    for policy in &mut policies {
        let decision = policy.plan(&view, &cost).unwrap();
        assert_eq!(decision.plan.ane_count(), 2);
        assert_eq!(decision.predicted, final_cost);
        assert_eq!(decision.predicted_contention, final_cost - solo_cost);
    }
}
