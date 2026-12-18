use std::num::{NonZeroU32, NonZeroU64, NonZeroUsize};

use crate::step_plan::StepCostTerms;

use super::*;

const GIB: u64 = 1024 * 1024 * 1024;
const MIB: u64 = 1024 * 1024;

fn nz32(v: u32) -> NonZeroU32 {
    NonZeroU32::new(v).unwrap()
}

fn nz64(v: u64) -> NonZeroU64 {
    NonZeroU64::new(v).unwrap()
}

fn nzus(v: usize) -> NonZeroUsize {
    NonZeroUsize::new(v).unwrap()
}

#[test]
fn measured_four_lane_override_fails_with_measured_52_gib_compute_while_two_lane_fits() {
    let observed_shape = ResourceShape {
        context_length: nz32(4_096),
        lanes: nzus(4),
    };
    let measured_52_gib_compute = 52 * GIB;
    let cost = OnlineMemoryCost::from_observation(
        observed_shape,
        ObservedBuffers {
            kv_bytes: 4 * 4_096 * 65_536,
            compute_bytes: measured_52_gib_compute,
            recurrent_bytes: 4 * 64 * MIB,
        },
        0,
    );

    let view_for_lanes = |lanes: usize| ResourceView {
        device_budget_bytes: nz64(128 * GIB),
        model_bytes: 70 * GIB,
        projector_bytes: 0,
        draft: None,
        native_context: Some(nz32(32_768)),
        context: ContextConstraint::Exact(nz32(4_096)),
        lanes: LaneConstraint::Exact(nzus(lanes)),
        stage_layers: LayerSpan::Full,
    };

    let policy = FitAutoPolicy::default();
    let err = policy.plan(&view_for_lanes(4), &cost).unwrap_err();
    match err {
        ResourcePlanError::OverBudget {
            shape,
            footprint,
            usable_post_weight_budget,
            deficit_bytes,
        } => {
            assert_eq!(shape.lanes, nzus(4));
            assert_eq!(footprint.authority, CostAuthority::Measured);
            assert_eq!(footprint.compute_bytes, measured_52_gib_compute);
            assert_eq!(
                deficit_bytes,
                footprint.post_weight_bytes() - usable_post_weight_budget
            );
            assert!(deficit_bytes > 0);
        }
        other => panic!("expected OverBudget, got {other:?}"),
    }

    let decision = policy.plan(&view_for_lanes(2), &cost).unwrap();
    assert_eq!(decision.verdict(), FitVerdict::VerifiedFit);
    assert_eq!(decision.shape().lanes, nzus(2));
    assert_eq!(decision.footprint().compute_bytes, 26 * GIB);
    assert_eq!(decision.footprint().authority, CostAuthority::Measured);
}

fn sliding_window_model() -> (ResourceView, StaticMemoryCost) {
    let window = nz32(4_096);
    let override_ctx = nz32(32_768);
    let view = ResourceView {
        device_budget_bytes: nz64(24 * GIB),
        model_bytes: 12 * GIB,
        projector_bytes: 0,
        draft: None,
        native_context: Some(nz32(131_072)),
        context: ContextConstraint::Exact(override_ctx),
        lanes: LaneConstraint::Exact(nzus(2)),
        stage_layers: LayerSpan::Full,
    };

    let static_cost = StaticMemoryCost::new(StaticMemorySpec {
        kv_bytes_per_token: 32_768,
        sliding_window_tokens: Some(window),
        sliding_kv_bytes_per_token: 65_536,
        recurrent_bytes_per_lane: 0,
        logits_compute_floor_bytes: 512 * MIB,
    });

    (view, static_cost)
}

fn two_lane_shape(context: u32) -> ResourceShape {
    ResourceShape {
        context_length: nz32(context),
        lanes: nzus(2),
    }
}

fn observed_kv(kv_bytes: u64) -> ObservedBuffers {
    ObservedBuffers {
        kv_bytes,
        compute_bytes: 768 * MIB,
        recurrent_bytes: 0,
    }
}

#[test]
fn sliding_window_override_is_unverified_under_static_and_verified_under_measured() {
    let (view, static_cost) = sliding_window_model();
    let shape = two_lane_shape(32_768);
    // Sliding-window KV is capped at min(ctx, window) * lanes rather than ctx * lanes.
    let static_footprint = static_cost.price(&view, shape);
    let expected_kv = (32_768 * 32_768 * 2) + (65_536 * 4_096 * 2);
    assert_eq!(static_footprint.kv_bytes, expected_kv);

    let policy = FitAutoPolicy::default();
    let static_decision = policy.plan(&view, &static_cost).unwrap();
    assert_eq!(static_decision.verdict(), FitVerdict::UnverifiedOverride);

    let online_cost =
        OnlineMemoryCost::from_observation(shape, observed_kv(expected_kv), 512 * MIB)
            .with_sliding_window(nz32(4_096));
    let measured_decision = policy.plan(&view, &online_cost).unwrap();
    assert_eq!(measured_decision.verdict(), FitVerdict::VerifiedFit);
}

#[test]
fn measured_sliding_window_preserves_observed_kv_at_smaller_contexts() {
    let (view, static_cost) = sliding_window_model();
    let large = two_lane_shape(32_768);
    let small = two_lane_shape(4_096);
    let observed = (32_768 * 32_768 * 2) + (65_536 * 4_096 * 2);
    let cost = OnlineMemoryCost::from_observation(large, observed_kv(observed), 512 * MIB);
    assert_eq!(cost.price(&view, small).kv_bytes, 320 * MIB);
    let cost = cost.with_sliding_window(nz32(4_096));
    let required = static_cost.price(&view, small).kv_bytes;
    assert_eq!(required, 768 * MIB);
    let priced = cost.price(&view, small);
    assert_eq!(priced.kv_bytes, observed);
    assert!(priced.kv_bytes >= required);
    assert_eq!(priced.kv_bytes_per_token, 327_680);
    assert_eq!(
        cost.price(&view, two_lane_shape(65_536)).kv_bytes,
        2 * observed
    );
    let uneven = cost.price(&view, two_lane_shape(3_000));
    assert_eq!(uneven.kv_bytes_per_token, observed.div_ceil(6_000));
}

#[test]
fn measured_sliding_window_caps_linear_observations_at_the_window() {
    let (view, static_cost) = sliding_window_model();
    let small = two_lane_shape(2_048);
    let large = two_lane_shape(32_768);
    let observed = observed_kv(static_cost.price(&view, small).kv_bytes);
    let mut cost = OnlineMemoryCost::from_observation(small, observed, 512 * MIB)
        .with_sliding_window(nz32(4_096));
    let window_bytes = static_cost.price(&view, two_lane_shape(4_096)).kv_bytes;
    assert_eq!(window_bytes, 768 * MIB);
    let priced = cost.price(&view, large);
    assert_eq!(priced.kv_bytes, window_bytes);
    assert_eq!(priced.kv_bytes_per_token, 32_768 + 65_536);

    let large_bytes = static_cost.price(&view, large).kv_bytes;
    cost.observe(large, observed_kv(large_bytes));
    assert_eq!(cost.price(&view, small).kv_bytes, large_bytes);
}

#[test]
fn auto_lane_step_down_preserves_draft_and_projector_accounting() {
    let draft = DraftMemorySpec {
        weight_bytes: 2 * GIB,
        compute_bytes: 512 * MIB,
        kv_bytes_per_token: 16_384,
        extra_recurrent_plane_bytes_per_lane: GIB,
    };
    let view = ResourceView {
        device_budget_bytes: nz64(16 * GIB),
        model_bytes: 8 * GIB,
        projector_bytes: GIB,
        draft: Some(draft),
        native_context: Some(nz32(16_384)),
        context: ContextConstraint::Auto,
        lanes: LaneConstraint::Auto { max: nzus(6) },
        stage_layers: LayerSpan::Full,
    };

    // At 6 lanes: resident = 8 + 1 + 2 + 0.5 + 6 = 17.5 GiB > 16 GiB.
    // At 4 lanes: resident = 8 + 1 + 2 + 0.5 + 4 = 15.5 GiB <= 16 GiB, post_weight_free = 0.5 GiB.
    // With 1 GiB fixed compute, 4 lanes cannot fit post_weight; stepping down to 2 lanes:
    // resident = 13.5 GiB, post_weight_free = 2.5 GiB, usable (0.88) = 2.2 GiB.
    let cost = OnlineMemoryCost::new(MeasuredMemoryTerms {
        fixed_compute_bytes: 512 * MIB,
        per_lane_compute_bytes: 256 * MIB,
        per_cell_kv_bytes: 65_536,
        per_lane_recurrent_bytes: 128 * MIB,
    });

    let policy = FitAutoPolicy::default();
    let decision = policy.plan(&view, &cost).unwrap();
    assert_eq!(decision.verdict(), FitVerdict::VerifiedFit);
    assert_eq!(decision.shape().lanes, nzus(2));
    assert_eq!(
        decision.footprint().resident_bytes,
        view.resident_bytes_for_lanes(nzus(2))
    );
    assert!(decision.footprint().post_weight_bytes() <= decision.usable_post_weight_budget_bytes());
}

#[test]
fn online_cost_does_not_multiply_fixed_compute_floor_by_lanes_and_updates_on_observe() {
    let fixed_floor = 600 * MIB;
    let mut cost = OnlineMemoryCost::from_observation(
        ResourceShape {
            context_length: nz32(2_048),
            lanes: nzus(2),
        },
        ObservedBuffers {
            kv_bytes: 2 * 2_048 * 65_536,
            compute_bytes: 1_000 * MIB,
            recurrent_bytes: 2 * 64 * MIB,
        },
        fixed_floor,
    );

    assert_eq!(cost.terms().fixed_compute_bytes, 600 * MIB);
    assert_eq!(cost.terms().per_lane_compute_bytes, 200 * MIB);

    let view = ResourceView {
        device_budget_bytes: nz64(32 * GIB),
        model_bytes: 4 * GIB,
        projector_bytes: 0,
        draft: None,
        native_context: None,
        context: ContextConstraint::Auto,
        lanes: LaneConstraint::Exact(nzus(4)),
        stage_layers: LayerSpan::Full,
    };
    let four_lane_fp = cost.price(
        &view,
        ResourceShape {
            context_length: nz32(2_048),
            lanes: nzus(4),
        },
    );
    // 600 MiB fixed + 4 * 200 MiB = 1400 MiB (never 4 * 500 MiB = 2000 MiB).
    assert_eq!(four_lane_fp.compute_bytes, 1_400 * MIB);

    cost.observe(
        ResourceShape {
            context_length: nz32(4_096),
            lanes: nzus(4),
        },
        ObservedBuffers {
            kv_bytes: 4 * 4_096 * 32_768,
            compute_bytes: 600 * MIB,
            recurrent_bytes: 4 * 32 * MIB,
        },
    );
    assert_eq!(cost.terms().fixed_compute_bytes, 600 * MIB);
    assert_eq!(cost.terms().per_lane_compute_bytes, 0);
    assert_eq!(cost.terms().per_cell_kv_bytes, 32_768);
    assert_eq!(cost.terms().per_lane_recurrent_bytes, 32 * MIB);
}

#[test]
fn decision_emits_memory_components_and_decode_latency_cap_bounds_auto_context() {
    let view = ResourceView {
        device_budget_bytes: nz64(64 * GIB),
        model_bytes: 8 * GIB,
        projector_bytes: 0,
        draft: None,
        native_context: Some(nz32(131_072)),
        context: ContextConstraint::Auto,
        lanes: LaneConstraint::Exact(nzus(4)),
        stage_layers: LayerSpan::Full,
    };
    let cost = OnlineMemoryCost::new(MeasuredMemoryTerms {
        fixed_compute_bytes: 512 * MIB,
        per_lane_compute_bytes: 128 * MIB,
        per_cell_kv_bytes: 32_768,
        per_lane_recurrent_bytes: 64 * MIB,
    });

    // At 4 lanes with GB10_QWEN35_4B: fixed (13.609) + 4 * 0.877 = 17.117 ms base,
    // depth slope = 4 * 0.438 = 1.752 ms per 4096 tokens.
    // A 25.0 ms cap leaves 7.883 ms => max depth ~4.499 * 4096 => snaps to 16_384.
    let policy = FitAutoPolicy::default().with_decode_latency_cap(Some(DecodeLatencyCap {
        max_decode_ms: 25.0,
        terms: StepCostTerms::GB10_QWEN35_4B,
    }));

    let decision = policy.plan(&view, &cost).unwrap();
    assert_eq!(decision.shape().context_length, nz32(16_384));

    let components = decision.to_memory_components();
    assert_eq!(components.len(), 2);
    assert_eq!(components[0].name, "kv-cache");
    assert_eq!(components[0].capacity_bytes, decision.footprint().kv_bytes);
    assert_eq!(components[0].bytes_per_token, 32_768);
    assert_eq!(components[1].name, "recurrent-state");
    assert_eq!(components[1].capacity_bytes, 4 * 64 * MIB);
    assert_eq!(components[1].bytes_per_sequence, 64 * MIB);
}

#[test]
fn only_unverified_overrides_can_exceed_available_post_weight_memory() {
    let shape = ResourceShape {
        context_length: nz32(1_024),
        lanes: nzus(1),
    };
    let view = ResourceView {
        device_budget_bytes: nz64(1_024 * MIB),
        model_bytes: 512 * MIB,
        projector_bytes: 0,
        draft: None,
        native_context: None,
        context: ContextConstraint::Exact(shape.context_length),
        lanes: LaneConstraint::Exact(shape.lanes),
        stage_layers: LayerSpan::Full,
    };
    let footprint = MemoryFootprint {
        resident_bytes: 512 * MIB,
        kv_bytes: 0,
        recurrent_bytes: 0,
        compute_bytes: 768 * MIB,
        kv_bytes_per_token: 0,
        authority: CostAuthority::StaticEstimate,
    };
    let decide = |verdict| ResourceDecision::new(&view, shape, footprint, 1_024 * MIB, verdict);
    assert_eq!(
        decide(FitVerdict::UnverifiedOverride).unwrap().verdict(),
        FitVerdict::UnverifiedOverride
    );
    assert_eq!(
        decide(FitVerdict::VerifiedFit),
        Err(ResourcePlanError::PostWeightBudgetExceedsAvailable {
            usable_post_weight_budget_bytes: 1_024 * MIB,
            available_bytes: 512 * MIB,
        })
    );
}

#[test]
fn validates_view_bounds_utilization_and_decision_invariants() {
    assert!(UtilizationTarget::new(0.0).is_none());
    assert!(UtilizationTarget::new(-0.1).is_none());
    assert!(UtilizationTarget::new(1.1).is_none());
    assert!(UtilizationTarget::new(f64::NAN).is_none());
    assert_eq!(UtilizationTarget::STATIC_DEFAULT.apply(1_000), 850);
    assert_eq!(UtilizationTarget::MEASURED_DEFAULT.apply(1_000), 880);
    assert_eq!(
        UtilizationTarget::new(1.0).unwrap().apply(u64::MAX),
        u64::MAX
    );

    assert!(matches!(
        ContextConstraint::bounded(nz32(4_096), nz32(1_024)),
        Err(ResourceViewError::InvalidContextBounds { .. })
    ));
    assert!(matches!(
        LayerSpan::range(8, 8, nz32(16), true),
        Err(ResourceViewError::InvalidLayerSpan { .. })
    ));
    assert!(matches!(
        LayerSpan::range(0, 17, nz32(16), true),
        Err(ResourceViewError::InvalidLayerSpan { .. })
    ));
    let span = LayerSpan::range(4, 12, nz32(16), false).unwrap();
    assert!((span.fraction() - 0.5).abs() < 1e-12);
    assert!(!span.holds_output_head());

    let view = ResourceView {
        device_budget_bytes: nz64(10 * GIB),
        model_bytes: 12 * GIB,
        projector_bytes: 0,
        draft: None,
        native_context: None,
        context: ContextConstraint::Exact(nz32(1_024)),
        lanes: LaneConstraint::Exact(nzus(1)),
        stage_layers: LayerSpan::Full,
    };
    let cost = StaticMemoryCost::new(StaticMemorySpec::default());
    assert!(matches!(
        FitAutoPolicy::default().plan(&view, &cost),
        Err(ResourcePlanError::ResidentExceedsDevice { .. })
    ));

    assert!(matches!(
        FitAutoPolicy::default().with_auto_context_bounds(nz32(4_096), nz32(1_024)),
        Err(ResourceViewError::InvalidContextBounds { .. })
    ));
}

#[test]
fn static_auto_plan_does_not_double_tax_utilization_including_at_half_utilization() {
    // Free post-weight = 2 GiB. At utilization = 0.50, usable_budget = 1 GiB.
    // Previously, StaticMemoryCost also put (1 - 0.50) * 2 GiB = 1 GiB into compute_bytes,
    // leaving 0 bytes for KV and failing every Auto context.
    let view = ResourceView {
        device_budget_bytes: nz64(10 * GIB),
        model_bytes: 8 * GIB,
        projector_bytes: 0,
        draft: None,
        native_context: Some(nz32(16_384)),
        context: ContextConstraint::Auto,
        lanes: LaneConstraint::Exact(nzus(1)),
        stage_layers: LayerSpan::Full,
    };
    let cost = StaticMemoryCost::new(StaticMemorySpec {
        kv_bytes_per_token: 65_536, // 64 KiB/tok -> 8192 tok = 512 MiB
        sliding_window_tokens: None,
        sliding_kv_bytes_per_token: 0,
        recurrent_bytes_per_lane: 0,
        logits_compute_floor_bytes: 256 * MIB,
    })
    .with_utilization(UtilizationTarget::new(0.50).unwrap());

    let decision = FitAutoPolicy::default().plan(&view, &cost).unwrap();
    assert_eq!(decision.verdict(), FitVerdict::VerifiedFit);
    assert_eq!(decision.footprint().compute_bytes, 256 * MIB);
    assert_eq!(decision.shape().context_length, nz32(8_192));
    assert!(decision.footprint().post_weight_bytes() <= decision.usable_post_weight_budget_bytes());
}

#[test]
fn bounded_context_falls_back_to_min_and_auto_clamps_tight_latency_cap() {
    // Bounded [3000, 4000] has no CONTEXT_STEPS value inside it; 4000 overflows usable budget
    // while 3000 fits.
    let bounded_view = ResourceView {
        device_budget_bytes: nz64(10 * GIB),
        model_bytes: 8 * GIB,
        projector_bytes: 0,
        draft: None,
        native_context: Some(nz32(32_768)),
        context: ContextConstraint::bounded(nz32(3_000), nz32(4_000)).unwrap(),
        lanes: LaneConstraint::Exact(nzus(1)),
        stage_layers: LayerSpan::Full,
    };
    // Free = 2 GiB, usable (0.85) = 1.7 GiB = 1740.8 MiB.
    // 512 KiB/tok: 4000 tok = 2000 MiB (over), 3000 tok = 1500 MiB (fits).
    let cost = StaticMemoryCost::new(StaticMemorySpec {
        kv_bytes_per_token: 512 * 1024,
        sliding_window_tokens: None,
        sliding_kv_bytes_per_token: 0,
        recurrent_bytes_per_lane: 0,
        logits_compute_floor_bytes: 0,
    });
    let bounded_decision = FitAutoPolicy::default().plan(&bounded_view, &cost).unwrap();
    assert_eq!(bounded_decision.shape().context_length, nz32(3_000));

    // Tight decode latency cap (< 512 tokens) clamps Auto cleanly instead of failing.
    let tight_cap = DecodeLatencyCap {
        max_decode_ms: 14.52,
        terms: StepCostTerms::GB10_QWEN35_4B,
    };
    let cap_tokens = tight_cap.max_context_for_lanes(nzus(1)).unwrap();
    assert!(cap_tokens > 0 && cap_tokens < 512);
    let auto_view = ResourceView {
        context: ContextConstraint::Auto,
        ..bounded_view
    };
    let auto_decision = FitAutoPolicy::default()
        .with_decode_latency_cap(Some(tight_cap))
        .plan(&auto_view, &cost)
        .unwrap();
    assert_eq!(auto_decision.shape().context_length.get(), cap_tokens);

    // Bounded with min > cap returns ContextBoundsUnsatisfiable.
    let unsatisfiable = FitAutoPolicy::default()
        .with_decode_latency_cap(Some(tight_cap))
        .plan(&bounded_view, &cost);
    assert!(matches!(
        unsatisfiable,
        Err(ResourcePlanError::ContextBoundsUnsatisfiable {
            max_allowed_context,
            ..
        }) if max_allowed_context == cap_tokens
    ));

    // NaN terms in DecodeLatencyCap must never return Some(u32::MAX).
    let nan_cap = DecodeLatencyCap {
        max_decode_ms: 25.0,
        terms: StepCostTerms {
            depth_per_decode_row: f64::NAN,
            ..StepCostTerms::GB10_QWEN35_4B
        },
    };
    assert_eq!(nan_cap.max_context_for_lanes(nzus(1)), None);

    // Recurrent bytes per sequence uses div_ceil so small non-multiples never truncate to 0.
    let small_view = ResourceView {
        device_budget_bytes: nz64(GIB),
        model_bytes: 0,
        projector_bytes: 0,
        draft: None,
        native_context: None,
        context: ContextConstraint::Exact(nz32(512)),
        lanes: LaneConstraint::Exact(nzus(3)),
        stage_layers: LayerSpan::Full,
    };
    let fp = MemoryFootprint {
        resident_bytes: 0,
        kv_bytes: 512 * 3 * 1_024,
        recurrent_bytes: 2,
        compute_bytes: 0,
        kv_bytes_per_token: 1_024,
        authority: CostAuthority::Measured,
    };
    let decision = ResourceDecision::new(
        &small_view,
        ResourceShape {
            context_length: nz32(512),
            lanes: nzus(3),
        },
        fp,
        512 * MIB,
        FitVerdict::VerifiedFit,
    )
    .unwrap();
    let comps = decision.to_memory_components();
    assert_eq!(comps[1].bytes_per_sequence, 1);
}
