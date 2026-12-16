//! Internal coordination boundary isolating ONNX execution from whether the
//! `ane-scheduler` feature is compiled in.

use anyhow::Result;

#[cfg(feature = "ane-scheduler")]
mod enabled {
    use std::sync::Arc;

    use anyhow::Result;
    use skippy_ane_scheduler::ane_scheduler::{
        AneAssignment, AneCostUnits, AneGrant, AneModelKey, AnePriority, AneRequest, AneScheduler,
        AneWorkload,
    };
    use skippy_model_artifact::onnx::OnnxTask;

    #[derive(Clone)]
    pub(crate) struct AneCoord(Arc<AneScheduler>);

    pub(crate) struct AneSlotLease(#[allow(dead_code)] pub(crate) AneGrant);

    #[cfg(all(feature = "coreml", target_os = "macos", target_arch = "aarch64"))]
    pub(crate) enum PackedSequenceDecision {
        Admitted(Option<AneSlotLease>),
        Fallback,
    }

    impl AneCoord {
        pub(crate) fn shared_default() -> Self {
            Self(AneScheduler::shared_default())
        }

        pub(crate) fn from_scheduler(scheduler: Arc<AneScheduler>) -> Self {
            Self(scheduler)
        }

        pub(crate) fn scheduler(&self) -> &Arc<AneScheduler> {
            &self.0
        }

        pub(crate) async fn schedule_model(
            &self,
            model_id: &str,
            task: OnnxTask,
            resident_warm: bool,
        ) -> Result<Option<AneSlotLease>> {
            let (workload, priority, units) = match task {
                OnnxTask::TextEmbedding | OnnxTask::ImageClassification => {
                    (AneWorkload::CoreMlGraph, AnePriority::Interactive, 1.0)
                }
                OnnxTask::ImageTextSimilarity => {
                    (AneWorkload::CoreMlGraph, AnePriority::Normal, 6.0)
                }
                OnnxTask::DocumentOcr => (AneWorkload::CoreMlGraph, AnePriority::Normal, 8.0),
                OnnxTask::DepthEstimation => {
                    (AneWorkload::CoreMlGraph, AnePriority::Background, 16.0)
                }
                OnnxTask::Transcription => (AneWorkload::PackedSequence, AnePriority::Normal, 5.0),
            };
            let request = AneRequest::new(AneModelKey::from_name(model_id), workload)
                .with_priority(priority)
                .with_units(AneCostUnits::new(units).unwrap_or(AneCostUnits::ONE))
                .with_exclusive_model(true)
                .with_cpu_fallback(false)
                .with_resident_warm(resident_warm);
            match self.0.schedule_async(request, None).await? {
                AneAssignment::Ane(grant) => Ok(Some(AneSlotLease(grant))),
                AneAssignment::CpuFallback => Ok(None),
            }
        }

        #[cfg(all(feature = "coreml", target_os = "macos", target_arch = "aarch64"))]
        pub(crate) fn try_schedule_packed_sequence(
            &self,
            model_key: &str,
        ) -> PackedSequenceDecision {
            let request = AneRequest::new(
                AneModelKey::from_name(model_key),
                AneWorkload::PackedSequence,
            )
            .with_priority(AnePriority::Normal)
            .with_units(AneCostUnits::new(5.0).unwrap_or(AneCostUnits::ONE))
            .with_exclusive_model(true)
            .with_cpu_fallback(true)
            .with_resident_warm(true);
            match self.0.try_schedule_sync(request) {
                Ok(Some(AneAssignment::Ane(grant))) => {
                    PackedSequenceDecision::Admitted(Some(AneSlotLease(grant)))
                }
                Ok(Some(AneAssignment::CpuFallback)) | Ok(None) | Err(_) => {
                    PackedSequenceDecision::Fallback
                }
            }
        }

        pub(crate) fn plan_ocr_batches(
            &self,
            model_key: &str,
            costs: &[f32],
            max_workers: usize,
            resident_warm: bool,
        ) -> (Vec<AneSlotLease>, Vec<Vec<usize>>) {
            let (grants, batches) = self.0.plan_batches(
                AneModelKey::from_name(model_key),
                AneWorkload::OcrLineBatch,
                costs,
                max_workers,
                resident_warm,
            );
            (grants.into_iter().map(AneSlotLease).collect(), batches)
        }
    }
}

#[cfg(not(feature = "ane-scheduler"))]
mod disabled {
    use anyhow::Result;
    use skippy_model_artifact::onnx::OnnxTask;

    #[derive(Clone, Default)]
    pub(crate) struct AneCoord;

    pub(crate) struct AneSlotLease;

    impl Drop for AneSlotLease {
        fn drop(&mut self) {}
    }

    #[cfg(all(feature = "coreml", target_os = "macos", target_arch = "aarch64"))]
    pub(crate) enum PackedSequenceDecision {
        Admitted(Option<AneSlotLease>),
        #[allow(dead_code)]
        Fallback,
    }

    impl AneCoord {
        pub(crate) fn shared_default() -> Self {
            Self
        }

        pub(crate) async fn schedule_model(
            &self,
            _model_id: &str,
            _task: OnnxTask,
            _resident_warm: bool,
        ) -> Result<Option<AneSlotLease>> {
            Ok(None)
        }

        #[cfg(all(feature = "coreml", target_os = "macos", target_arch = "aarch64"))]
        pub(crate) fn try_schedule_packed_sequence(
            &self,
            _model_key: &str,
        ) -> PackedSequenceDecision {
            PackedSequenceDecision::Admitted(None)
        }

        pub(crate) fn plan_ocr_batches(
            &self,
            _model_key: &str,
            costs: &[f32],
            max_workers: usize,
            _resident_warm: bool,
        ) -> (Vec<AneSlotLease>, Vec<Vec<usize>>) {
            (Vec::new(), lpt_partition(costs, max_workers))
        }
    }

    fn lpt_partition(costs: &[f32], max_workers: usize) -> Vec<Vec<usize>> {
        let workers = max_workers.min(costs.len()).max(1);
        let mut order: Vec<usize> = (0..costs.len()).collect();
        let sanitize = |raw: f32| if raw.is_finite() { raw.max(0.1) } else { 1.0 };
        order.sort_by(|&a, &b| {
            sanitize(costs[b])
                .total_cmp(&sanitize(costs[a]))
                .then(a.cmp(&b))
        });
        let mut batches = vec![Vec::new(); workers];
        let mut loads = vec![0.0_f64; workers];
        for index in order {
            let worker = loads
                .iter()
                .enumerate()
                .min_by(|(li, ll), (ri, rl)| ll.total_cmp(rl).then(li.cmp(ri)))
                .map_or(0, |(worker, _)| worker);
            loads[worker] += f64::from(sanitize(costs[index]));
            batches[worker].push(index);
        }
        batches
    }
}

#[cfg(all(
    feature = "ane-scheduler",
    feature = "coreml",
    target_os = "macos",
    target_arch = "aarch64"
))]
pub(crate) use enabled::PackedSequenceDecision;
#[cfg(feature = "ane-scheduler")]
pub(crate) use enabled::{AneCoord, AneSlotLease};

#[cfg(all(
    not(feature = "ane-scheduler"),
    feature = "coreml",
    target_os = "macos",
    target_arch = "aarch64"
))]
pub(crate) use disabled::PackedSequenceDecision;
#[cfg(not(feature = "ane-scheduler"))]
pub(crate) use disabled::{AneCoord, AneSlotLease};

#[allow(dead_code)]
pub(crate) fn ok_none() -> Result<Option<AneSlotLease>> {
    Ok(None)
}
