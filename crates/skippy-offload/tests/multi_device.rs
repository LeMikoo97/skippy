//! Multi-device integration tests for `skippy-offload` verifying independent
//! cost learning, policy enforcement, error propagation, overflow clamping, and
//! async wakeups across distinct `OffloadDevice` implementations.

use std::num::{NonZeroU32, NonZeroUsize};
#[cfg(feature = "async")]
use std::sync::Arc;
use std::time::Duration;

use skippy_offload::{
    ContentionCap, FallbackPolicy, FallbackWait, FixedOffloadCost, LatencyBoundedParams,
    LatencyBoundedPolicy, MaxWait, OffloadAssignment, OffloadCostModel, OffloadCostTerms,
    OffloadCostUnits, OffloadDecision, OffloadDevice, OffloadLimits, OffloadModelKey,
    OffloadPlanError, OffloadPolicy, OffloadPriority, OffloadRequest, OffloadScheduleError,
    OffloadScheduler, OffloadSchedulerConfig, OffloadShape, OffloadSlots, OffloadView,
    OffloadWorkload, OnlineOffloadCost, ProgramResidency, WorkBalancedPolicy,
};
#[cfg(feature = "async")]
use skippy_offload::{OffloadHeld, OffloadHoldReason, OffloadPlan};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum MockNpuWorkload {
    ConvGraph,
    TransformerSeq,
}

impl OffloadWorkload for MockNpuWorkload {
    fn as_str(self) -> &'static str {
        match self {
            Self::ConvGraph => "conv_graph",
            Self::TransformerSeq => "transformer_seq",
        }
    }

    fn is_sequence(self) -> bool {
        matches!(self, Self::TransformerSeq)
    }
}

struct MockNpuDevice;

impl OffloadDevice for MockNpuDevice {
    type Workload = MockNpuWorkload;
    const NAME: &'static str = "mock_npu";
    const DEFAULT_COST_TERMS: OffloadCostTerms = OffloadCostTerms {
        fixed_ms: 0.4,
        per_unit_ms: 1.2,
        per_concurrent_ms: 0.7,
        concurrent_per_unit_ms: 0.3,
        cold_ms: 12.0,
        sequence_overhead_ms: 5.0,
        per_mib_ms: 0.01,
    };
    const DEFAULT_SLOTS: OffloadSlots = OffloadSlots::new(NonZeroUsize::new(2).unwrap());
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum MockGpuWorkload {
    ComputeKernel,
    TileBatch,
}

impl OffloadWorkload for MockGpuWorkload {
    fn as_str(self) -> &'static str {
        match self {
            Self::ComputeKernel => "compute_kernel",
            Self::TileBatch => "tile_batch",
        }
    }
}

struct MockGpuDevice;

impl OffloadDevice for MockGpuDevice {
    type Workload = MockGpuWorkload;
    const NAME: &'static str = "mock_gpu";
    const DEFAULT_COST_TERMS: OffloadCostTerms = OffloadCostTerms {
        fixed_ms: 0.2,
        per_unit_ms: 0.5,
        per_concurrent_ms: 0.1,
        concurrent_per_unit_ms: 0.05,
        cold_ms: 4.0,
        sequence_overhead_ms: 0.0,
        per_mib_ms: 0.005,
    };
    const DEFAULT_SLOTS: OffloadSlots = OffloadSlots::new(NonZeroUsize::new(4).unwrap());
}

#[test]
fn distinct_devices_use_independent_defaults_and_online_cost_learning() {
    let npu_sched = OffloadScheduler::<MockNpuDevice>::new(OffloadSchedulerConfig::default());
    let gpu_sched = OffloadScheduler::<MockGpuDevice>::new(OffloadSchedulerConfig::default());

    let npu_snap = npu_sched.snapshot();
    let gpu_snap = gpu_sched.snapshot();
    assert_eq!(npu_snap.device, "mock_npu");
    assert_eq!(npu_snap.max_in_flight, 2);
    assert_eq!(npu_snap.terms, Some(MockNpuDevice::DEFAULT_COST_TERMS));
    assert_eq!(gpu_snap.device, "mock_gpu");
    assert_eq!(gpu_snap.max_in_flight, 4);
    assert_eq!(gpu_snap.terms, Some(MockGpuDevice::DEFAULT_COST_TERMS));

    let npu_truth = OffloadCostTerms {
        fixed_ms: 3.0,
        per_unit_ms: 6.0,
        per_concurrent_ms: 2.0,
        concurrent_per_unit_ms: 0.8,
        cold_ms: 12.0,
        sequence_overhead_ms: 5.0,
        per_mib_ms: 0.01,
    };
    let gpu_truth = OffloadCostTerms {
        fixed_ms: 0.5,
        per_unit_ms: 0.8,
        per_concurrent_ms: 0.2,
        concurrent_per_unit_ms: 0.1,
        cold_ms: 4.0,
        sequence_overhead_ms: 0.0,
        per_mib_ms: 0.005,
    };

    let mut npu_online = OnlineOffloadCost::<MockNpuDevice>::default();
    let mut gpu_online = OnlineOffloadCost::<MockGpuDevice>::default();
    let npu_ref = FixedOffloadCost::<MockNpuDevice>::new(npu_truth);
    let gpu_ref = FixedOffloadCost::<MockGpuDevice>::new(gpu_truth);

    for step in 0..300usize {
        let units = OffloadCostUnits::new(1.0 + (step % 4) as f64).unwrap();
        let conc = NonZeroUsize::new(1 + (step % 2)).unwrap();

        let npu_shape = OffloadShape::at_concurrency(
            MockNpuWorkload::ConvGraph,
            units,
            conc,
            ProgramResidency::Warm,
        );
        npu_online.observe(&npu_shape, npu_ref.predict(&npu_shape));

        let gpu_shape = OffloadShape::at_concurrency(
            MockGpuWorkload::ComputeKernel,
            units,
            conc,
            ProgramResidency::Warm,
        );
        gpu_online.observe(&gpu_shape, gpu_ref.predict(&gpu_shape));
    }

    let npu_probe = OffloadShape::at_concurrency(
        MockNpuWorkload::ConvGraph,
        OffloadCostUnits::new(3.0).unwrap(),
        NonZeroUsize::new(2).unwrap(),
        ProgramResidency::Warm,
    );
    let gpu_probe = OffloadShape::at_concurrency(
        MockGpuWorkload::ComputeKernel,
        OffloadCostUnits::new(3.0).unwrap(),
        NonZeroUsize::new(2).unwrap(),
        ProgramResidency::Warm,
    );
    let npu_err = (npu_online.predict(&npu_probe).as_secs_f64()
        - npu_ref.predict(&npu_probe).as_secs_f64())
    .abs();
    let gpu_err = (gpu_online.predict(&gpu_probe).as_secs_f64()
        - gpu_ref.predict(&gpu_probe).as_secs_f64())
    .abs();
    assert!(npu_err < 0.0005, "npu prediction error {npu_err}");
    assert!(gpu_err < 0.0005, "gpu prediction error {gpu_err}");
    assert!(npu_online.predict(&npu_probe) > gpu_online.predict(&gpu_probe));
}

#[test]
fn policies_and_overflow_clamping_work_across_devices() {
    let npu = OffloadScheduler::<MockNpuDevice>::new(OffloadSchedulerConfig {
        limits: OffloadLimits {
            max_in_flight: MockNpuDevice::DEFAULT_SLOTS,
            max_batch_pick: NonZeroUsize::new(2).unwrap(),
            max_per_model: NonZeroUsize::new(1).unwrap(),
        },
        policy: Box::new(LatencyBoundedPolicy::new(LatencyBoundedParams {
            contention_cap: ContentionCap::from_millis(NonZeroU32::new(5).unwrap()),
            max_wait: MaxWait::DEFAULT,
            fallback_wait: FallbackWait::IMMEDIATE,
            ..LatencyBoundedParams::default()
        })),
        cost: Box::new(FixedOffloadCost::new(OffloadCostTerms {
            per_concurrent_ms: 8.0,
            ..MockNpuDevice::DEFAULT_COST_TERMS
        })),
        ..OffloadSchedulerConfig::default()
    });

    let first = npu
        .try_schedule_sync(OffloadRequest::new(
            OffloadModelKey::from_name("vision"),
            MockNpuWorkload::ConvGraph,
        ))
        .unwrap()
        .unwrap();
    assert!(matches!(first, OffloadAssignment::Device(_)));

    // Contention cap (5ms < 8ms) blocks concurrent NPU dispatch; fallback sheds.
    let second = npu
        .try_schedule_sync(
            OffloadRequest::new(
                OffloadModelKey::from_name("decoder"),
                MockNpuWorkload::TransformerSeq,
            )
            .with_priority(OffloadPriority::Background)
            .with_fallback_policy(FallbackPolicy::CpuFallback),
        )
        .unwrap()
        .unwrap();
    assert!(matches!(second, OffloadAssignment::Fallback));
    drop(first);

    // WorkBalancedPolicy runs across all 4 MockGpuDevice slots and clamps huge cost units.
    let gpu = OffloadScheduler::<MockGpuDevice>::new(OffloadSchedulerConfig {
        policy: Box::new(WorkBalancedPolicy::<MockGpuDevice>::default()),
        ..OffloadSchedulerConfig::default()
    });
    let (grants, batches) = gpu.plan_batches(
        OffloadModelKey::from_name("tiles"),
        MockGpuWorkload::TileBatch,
        &[f32::MAX, 2.0, 4.0, 1.0, 3.0],
        4,
        ProgramResidency::Warm,
    );
    assert_eq!(grants.len(), 3);
    assert_eq!(batches.len(), 4);
    assert_eq!(batches.iter().map(Vec::len).sum::<usize>(), 5);
    drop(grants);

    let extreme_cost = FixedOffloadCost::<MockGpuDevice>::new(OffloadCostTerms {
        fixed_ms: f64::INFINITY,
        ..MockGpuDevice::DEFAULT_COST_TERMS
    });
    let extreme_shape = OffloadShape::solo(
        MockGpuWorkload::ComputeKernel,
        OffloadCostUnits::new(f64::from(f32::MAX)).unwrap(),
        ProgramResidency::Cold,
    );
    assert_eq!(extreme_cost.predict(&extreme_shape), Duration::MAX);
}

struct FailingPolicy;

impl OffloadPolicy<MockNpuDevice> for FailingPolicy {
    fn name(&self) -> &'static str {
        "failing"
    }

    fn plan(
        &mut self,
        _view: &OffloadView<'_, MockNpuDevice>,
        _cost: &dyn OffloadCostModel<MockNpuDevice>,
    ) -> Result<OffloadDecision, OffloadPlanError> {
        Err(OffloadPlanError::UnaccountedWaiting)
    }

    fn observe(&mut self, _shape: &OffloadShape<MockNpuDevice>, _took: Duration) {}

    fn telemetry(&self) -> Vec<(&'static str, f64)> {
        Vec::new()
    }
}

#[cfg(feature = "async")]
struct HoldThenFailPolicy(bool);

#[cfg(feature = "async")]
impl OffloadPolicy<MockGpuDevice> for HoldThenFailPolicy {
    fn name(&self) -> &'static str {
        "hold_then_fail"
    }

    fn plan(
        &mut self,
        view: &OffloadView<'_, MockGpuDevice>,
        _cost: &dyn OffloadCostModel<MockGpuDevice>,
    ) -> Result<OffloadDecision, OffloadPlanError> {
        if self.0 {
            return Err(OffloadPlanError::OverSlots);
        }
        self.0 = true;
        let held = (0..view.waiting().len())
            .map(|waiting| OffloadHeld {
                waiting,
                reason: OffloadHoldReason::NotChosen,
            })
            .collect();
        let plan = OffloadPlan::new(view, Vec::new(), held)?;
        Ok(OffloadDecision {
            plan,
            predicted: Duration::ZERO,
            predicted_contention: Duration::ZERO,
        })
    }

    fn observe(&mut self, _shape: &OffloadShape<MockGpuDevice>, _took: Duration) {}

    fn telemetry(&self) -> Vec<(&'static str, f64)> {
        Vec::new()
    }
}

#[test]
fn error_propagation_clears_wait_queue() {
    let npu = OffloadScheduler::<MockNpuDevice>::new(OffloadSchedulerConfig {
        policy: Box::new(FailingPolicy),
        ..OffloadSchedulerConfig::default()
    });
    let req = OffloadRequest::new(
        OffloadModelKey::from_name("broken"),
        MockNpuWorkload::ConvGraph,
    );
    assert_eq!(
        npu.try_schedule_sync(req).err(),
        Some(OffloadScheduleError::PlanFailed(
            OffloadPlanError::UnaccountedWaiting
        ))
    );
    assert_eq!(npu.snapshot().waiting, 0);
}

#[cfg(feature = "async")]
#[tokio::test]
async fn async_waiters_wake_on_release_and_error() {
    let gpu = OffloadScheduler::<MockGpuDevice>::new(OffloadSchedulerConfig {
        limits: OffloadLimits {
            max_in_flight: OffloadSlots::new(NonZeroUsize::new(1).unwrap()),
            max_batch_pick: NonZeroUsize::new(1).unwrap(),
            max_per_model: NonZeroUsize::new(1).unwrap(),
        },
        ..OffloadSchedulerConfig::default()
    });
    let req = OffloadRequest::new(
        OffloadModelKey::from_name("kernel"),
        MockGpuWorkload::ComputeKernel,
    );
    let held = match gpu.schedule_async(req, None).await.unwrap() {
        OffloadAssignment::Device(grant) => grant,
        OffloadAssignment::Fallback => panic!("expected gpu grant"),
    };

    let gpu_wait = Arc::clone(&gpu);
    let waiter = tokio::spawn(async move { gpu_wait.schedule_async(req, None).await });
    while gpu.snapshot().waiting == 0 {
        tokio::task::yield_now().await;
    }
    drop(held);
    let granted = tokio::time::timeout(Duration::from_millis(25), waiter)
        .await
        .expect("async waiter must wake when grant drops")
        .unwrap()
        .unwrap();
    assert!(matches!(granted, OffloadAssignment::Device(_)));
    drop(granted);

    let failing_gpu = OffloadScheduler::<MockGpuDevice>::new(OffloadSchedulerConfig {
        policy: Box::new(HoldThenFailPolicy(false)),
        ..OffloadSchedulerConfig::default()
    });
    let fail_wait = Arc::clone(&failing_gpu);
    let queued = tokio::spawn(async move { fail_wait.schedule_async(req, None).await });
    while failing_gpu.snapshot().waiting == 0 {
        tokio::task::yield_now().await;
    }
    assert_eq!(
        failing_gpu.try_schedule_sync(req).err(),
        Some(OffloadScheduleError::PlanFailed(
            OffloadPlanError::OverSlots
        ))
    );
    assert_eq!(
        tokio::time::timeout(Duration::from_millis(25), queued)
            .await
            .expect("queued async waiter must fail on plan error")
            .unwrap()
            .err(),
        Some(OffloadScheduleError::PlanFailed(
            OffloadPlanError::OverSlots
        ))
    );
}
