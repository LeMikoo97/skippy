//! Rust bindings for the stateful Core ML draft model.

use std::cell::RefCell;
use std::path::Path;
use std::ptr::NonNull;
#[cfg(any(test, feature = "test-support"))]
use std::sync::Arc;
#[cfg(test)]
use std::sync::atomic::AtomicUsize;
use std::sync::atomic::{AtomicU64, Ordering};

use anyhow::{Context, Result, anyhow, bail};
use block2::StackBlock;
use half::f16;
use objc2::rc::{Retained, autoreleasepool};
use objc2_core_ml::{
    MLDictionaryFeatureProvider, MLModel, MLMultiArray, MLMultiArrayDataType, MLPredictionOptions,
    MLState,
};
use objc2_foundation::{NSArray, NSNumber, NSString};

use super::super::profile::DFlashProfile;
use super::super::{BucketRows, ContextSize};
use crate::AneRunnerPoolCapacity;
use crate::coreml_common::{
    ReusableArray, build_input_provider, build_output_options, load_ane_function, provider_ref,
    validate_input_shapes,
};

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) enum FeaturesLayout {
    #[default]
    FlatChannels,
    TapPackedWidth,
}

impl FeaturesLayout {
    pub(super) fn input_shape(self, width: usize, taps: usize, total_rows: usize) -> [usize; 4] {
        match self {
            Self::FlatChannels => [1, width * taps, 1, total_rows],
            Self::TapPackedWidth => [1, width, 1, taps * total_rows],
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum OutputKind {
    Tokens,
    HiddenStates,
}

#[derive(Clone, Debug)]
pub(super) enum PredictOutput {
    Tokens(Vec<i32>),
    HiddenStates {
        rows: usize,
        width: usize,
        data: Vec<f32>,
    },
}

enum BucketOutput {
    Tokens(ReusableArray),
    HiddenStates(ReusableArray),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct BucketIndex(usize);

impl BucketIndex {
    pub(super) const fn as_usize(self) -> usize {
        self.0
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct BatchedBucketIndex(usize);

impl BatchedBucketIndex {
    pub(super) const fn as_usize(self) -> usize {
        self.0
    }
}

pub(super) struct IngestInputs<'a> {
    pub(super) features: &'a [f16],
    pub(super) write: &'a [f16],
    pub(super) ctx_cos: &'a [f16],
    pub(super) ctx_sin: &'a [f16],
    pub(super) written_slots: &'a [usize],
}

pub(super) struct ProposeInputs<'a> {
    pub(super) bucket_index: BucketIndex,
    pub(super) features: &'a [f16],
    pub(super) write: &'a [f16],
    pub(super) ctx_cos: &'a [f16],
    pub(super) ctx_sin: &'a [f16],
    pub(super) anchor: &'a [f16],
    pub(super) q_cos: &'a [f16],
    pub(super) q_sin: &'a [f16],
    pub(super) mask: &'a [f16],
    pub(super) written_slots: &'a [usize],
}

pub(super) struct BatchedProposeInputs<'a> {
    pub(super) bucket_index: BatchedBucketIndex,
    pub(super) features: &'a [f16],
    pub(super) write: &'a [f16],
    pub(super) ctx_cos: &'a [f16],
    pub(super) ctx_sin: &'a [f16],
    pub(super) anchor: &'a [f16],
    pub(super) q_cos: &'a [f16],
    pub(super) q_sin: &'a [f16],
    pub(super) mask: &'a [f16],
    pub(super) written_slots: &'a [&'a [usize]],
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct ProposeBucketSpec {
    pub function: Option<String>,
    pub batch_lanes: usize,
    pub rows: BucketRows,
}

struct ProposeBucketModel {
    batch_lanes: usize,
    rows: BucketRows,
    width: usize,
    model: Retained<MLModel>,
}

struct ProposeBucketScratch {
    input_features: ReusableArray,
    input_write: ReusableArray,
    input_ctx_cos: ReusableArray,
    input_ctx_sin: ReusableArray,
    input_anchor: ReusableArray,
    input_q_cos: ReusableArray,
    input_q_sin: ReusableArray,
    input_mask: ReusableArray,
    output: BucketOutput,
    provider: Retained<MLDictionaryFeatureProvider>,
    options: Retained<MLPredictionOptions>,
}

struct IngestScratch {
    input_features: ReusableArray,
    input_write: ReusableArray,
    input_ctx_cos: ReusableArray,
    input_ctx_sin: ReusableArray,
    _output_ack: ReusableArray,
    provider: Retained<MLDictionaryFeatureProvider>,
    options: Retained<MLPredictionOptions>,
}

struct BatchedSlotResidency {
    lane_state_id: Option<u64>,
    synced_versions: Vec<u64>,
}

impl BatchedSlotResidency {
    fn new(context: usize) -> Self {
        Self {
            lane_state_id: None,
            synced_versions: vec![0; context],
        }
    }

    fn invalidate(&mut self) {
        self.lane_state_id = None;
        self.synced_versions.fill(u64::MAX);
    }

    fn dirty_slots_for(&self, lane: &CoreMlLaneState, out: &mut Vec<usize>) {
        out.clear();
        if self.lane_state_id == Some(lane.id) {
            for (slot, (&lane_ver, &synced_ver)) in lane
                .slot_versions
                .iter()
                .zip(&self.synced_versions)
                .enumerate()
            {
                if lane_ver != synced_ver {
                    out.push(slot);
                }
            }
        } else {
            for (slot, (&lane_ver, &synced_ver)) in lane
                .slot_versions
                .iter()
                .zip(&self.synced_versions)
                .enumerate()
            {
                if lane_ver != 0 || synced_ver != 0 {
                    out.push(slot);
                }
            }
        }
    }
}

struct BatchedStateSlot {
    batch_lanes: usize,
    state: Retained<MLState>,
    residency: Vec<BatchedSlotResidency>,
}

/// Reusable pre-allocated Core ML input/output buffers and prediction options.
pub(super) struct CoreMlExecScratch {
    propose: Vec<ProposeBucketScratch>,
    batched_propose: Vec<ProposeBucketScratch>,
    batched_states: Vec<BatchedStateSlot>,
    dirty_slots_scratch: Vec<Vec<usize>>,
    state_staging: Vec<u16>,
    ingest: Option<IngestScratch>,
}

// SAFETY: `CoreMlExecScratch` exclusively owns its pre-allocated `MLMultiArray`s,
// `MLDictionaryFeatureProvider`s, and `MLPredictionOptions`, and is only mutated under
// `&mut self` after exclusive pool or slot checkout.
unsafe impl Send for CoreMlExecScratch {}

static NEXT_LANE_STATE_ID: AtomicU64 = AtomicU64::new(1);

/// Per-lane mutable Core ML recurrent state (`MLState`).
pub(super) struct CoreMlLaneState {
    id: u64,
    next_version: u64,
    slot_versions: Vec<u64>,
    #[cfg(not(any(test, feature = "test-support")))]
    state: Retained<MLState>,
    #[cfg(any(test, feature = "test-support"))]
    state: Option<Retained<MLState>>,
}

// SAFETY: Each `CoreMlLaneState` exclusively owns one `MLState` instance and is only
// read, passed to `predictionFromFeatures_usingState`, or replaced while its owning
// lane slot is exclusively checked out.
unsafe impl Send for CoreMlLaneState {}

impl CoreMlLaneState {
    fn mark_written(&mut self, written_slots: &[usize]) -> u64 {
        if written_slots.is_empty() {
            return 0;
        }
        let version = self.next_version;
        self.next_version = self.next_version.wrapping_add(1).max(1);
        for &slot in written_slots {
            if let Some(entry) = self.slot_versions.get_mut(slot) {
                *entry = version;
            }
        }
        version
    }

    #[cfg(not(any(test, feature = "test-support")))]
    fn live_state(&self) -> Result<&MLState> {
        Ok(&self.state)
    }

    #[cfg(any(test, feature = "test-support"))]
    fn live_state(&self) -> Result<&MLState> {
        self.state
            .as_deref()
            .context("mock Core ML lane state has no live MLState")
    }
}

struct StateName {
    label: String,
    ns: Retained<NSString>,
}

impl StateName {
    fn new(label: String) -> Self {
        let ns = NSString::from_str(&label);
        Self { label, ns }
    }
}

pub(super) struct LiveCoreMlModels {
    output_kind: OutputKind,
    context: usize,
    kv_heads: Vec<usize>,
    head_width: usize,
    b1_kv_names: Vec<[StateName; 2]>,
    batched_kv_names: Vec<(usize, Vec<[StateName; 2]>)>,
    buckets: Vec<ProposeBucketModel>,
    batched_buckets: Vec<ProposeBucketModel>,
    ingest: Option<Retained<MLModel>>,
    #[cfg(test)]
    last_kv_sync_in_bytes: AtomicUsize,
    #[cfg(test)]
    last_kv_sync_out_bytes: AtomicUsize,
}

#[cfg(any(test, feature = "test-support"))]
pub(super) type BatchedMockOutputs = Arc<dyn Fn(usize, usize) -> Vec<PredictOutput> + Send + Sync>;

#[cfg(any(test, feature = "test-support"))]
pub(super) struct MockCoreMlModels {
    pub output_kind: OutputKind,
    pub bucket_rows: Vec<usize>,
    pub batched_buckets: Vec<(usize, usize)>,
    pub ingest_rows: Option<usize>,
    pub canned_output: PredictOutput,
    pub on_predict: Option<Arc<dyn Fn() + Send + Sync>>,
    pub on_predict_batched: Option<Arc<dyn Fn(usize, usize) + Send + Sync>>,
    pub batched_canned_outputs: Option<BatchedMockOutputs>,
    pub on_ingest: Option<Arc<dyn Fn() + Send + Sync>>,
    pub on_new_state: Option<Arc<dyn Fn() + Send + Sync>>,
}

/// Immutable compiled Core ML draft models shared across lanes and predictions.
pub(super) enum CoreMlModels {
    Live(LiveCoreMlModels),
    #[cfg(any(test, feature = "test-support"))]
    Mock(MockCoreMlModels),
}

// SAFETY: `CoreMlModels` holds immutable compiled `Retained<MLModel>` handles after
// loading (or immutable test hooks). Core ML supports concurrent `newState()` and
// `predictionFromFeatures_usingState` across threads when paired with disjoint
// `CoreMlExecScratch` and `CoreMlLaneState` instances.
unsafe impl Send for CoreMlModels {}

// SAFETY: All fields of `CoreMlModels` are immutable after construction; shared
// callers pass independent `CoreMlExecScratch` and `CoreMlLaneState` values.
unsafe impl Sync for CoreMlModels {}

impl CoreMlModels {
    #[expect(
        clippy::too_many_arguments,
        reason = "loads compiled multifunction package and allocates runner scratches + per-lane states"
    )]
    pub(super) fn open(
        path: &Path,
        lanes: usize,
        runner_pool_capacity: AneRunnerPoolCapacity,
        context: ContextSize,
        bucket_specs: &[ProposeBucketSpec],
        ingest_rows: Option<usize>,
        output_kind: OutputKind,
        features_layout: FeaturesLayout,
        profile: &DFlashProfile,
    ) -> Result<(Self, Vec<CoreMlExecScratch>, Vec<CoreMlLaneState>)> {
        let context = context.get();
        let runner_pool_capacity = runner_pool_capacity.get();
        if lanes == 0 || bucket_specs.is_empty() {
            bail!("invalid ANE draft model dimensions");
        }
        let _ = profile
            .feature_width()
            .context("invalid DFlash feature width")?;
        let taps = profile.target_layers.len();
        let rotary_width = profile.rotary_width;
        let kv_heads: Vec<usize> = profile
            .kv_heads
            .iter()
            .copied()
            .take(profile.layers())
            .collect();
        if kv_heads.len() != profile.layers() || kv_heads.contains(&0) {
            bail!("invalid DFlash KV head configuration");
        }
        autoreleasepool(|_| {
            let mut b1_specs: Vec<ProposeBucketSpec> = bucket_specs
                .iter()
                .filter(|spec| spec.batch_lanes == 1)
                .cloned()
                .collect();
            b1_specs.sort_by_key(|spec| spec.rows);
            if b1_specs.is_empty() {
                bail!("ANE draft model defines no B=1 propose buckets");
            }

            let mut batched_specs: Vec<ProposeBucketSpec> = bucket_specs
                .iter()
                .filter(|spec| spec.batch_lanes > 1)
                .cloned()
                .collect();
            batched_specs.sort_by_key(|spec| (spec.batch_lanes, spec.rows));

            let mut buckets = Vec::with_capacity(b1_specs.len());
            for spec in &b1_specs {
                if context < spec.rows.get() {
                    bail!("invalid ANE draft bucket rows {}", spec.rows.get());
                }
                buckets.push(open_propose_bucket(
                    path,
                    spec.function.as_deref(),
                    context,
                    1,
                    spec.rows,
                    output_kind,
                    features_layout,
                    profile,
                )?);
            }

            let mut batched_buckets = Vec::with_capacity(batched_specs.len());
            for spec in &batched_specs {
                if context < spec.rows.get() {
                    bail!("invalid ANE draft batched bucket rows {}", spec.rows.get());
                }
                batched_buckets.push(open_propose_bucket(
                    path,
                    spec.function.as_deref(),
                    context,
                    spec.batch_lanes,
                    spec.rows,
                    output_kind,
                    features_layout,
                    profile,
                )?);
            }

            let ingest = match ingest_rows {
                Some(ing_rows) => Some(open_ingest_model(
                    path,
                    context,
                    ing_rows,
                    profile.width,
                    taps,
                    features_layout,
                    rotary_width,
                )?),
                None => None,
            };

            let max_batch = batched_buckets
                .iter()
                .map(|b| b.batch_lanes)
                .max()
                .unwrap_or(0);
            let max_kv_heads = kv_heads.iter().copied().max().unwrap_or(0);
            let staging_elems = if max_batch > 0 {
                max_batch
                    .checked_mul(max_kv_heads)
                    .and_then(|v| v.checked_mul(context))
                    .and_then(|v| v.checked_mul(profile.head_width))
                    .context("ANE draft batched state staging overflow")?
            } else {
                0
            };

            let mut distinct_batches: Vec<usize> =
                batched_buckets.iter().map(|b| b.batch_lanes).collect();
            distinct_batches.sort_unstable();
            distinct_batches.dedup();

            let mut scratches = Vec::with_capacity(runner_pool_capacity);
            for _ in 0..runner_pool_capacity {
                let mut propose_scratch = Vec::with_capacity(buckets.len());
                for bucket in &buckets {
                    propose_scratch.push(allocate_propose_scratch(
                        context,
                        1,
                        bucket.rows.get(),
                        output_kind,
                        features_layout,
                        profile,
                    )?);
                }
                let mut batched_propose = Vec::with_capacity(batched_buckets.len());
                for bucket in &batched_buckets {
                    batched_propose.push(allocate_propose_scratch(
                        context,
                        bucket.batch_lanes,
                        bucket.rows.get(),
                        output_kind,
                        features_layout,
                        profile,
                    )?);
                }
                let mut batched_states = Vec::with_capacity(distinct_batches.len());
                for &batch_lanes in &distinct_batches {
                    let model = &batched_buckets
                        .iter()
                        .find(|b| b.batch_lanes == batch_lanes)
                        .expect("distinct batch_lanes came from batched_buckets")
                        .model;
                    let state = unsafe { model.newState() };
                    let residency = (0..batch_lanes)
                        .map(|_| BatchedSlotResidency::new(context))
                        .collect();
                    batched_states.push(BatchedStateSlot {
                        batch_lanes,
                        state,
                        residency,
                    });
                }
                let ingest_scratch = ingest_rows
                    .map(|ing_rows| {
                        allocate_ingest_scratch(
                            context,
                            ing_rows,
                            profile.width,
                            taps,
                            features_layout,
                            rotary_width,
                        )
                    })
                    .transpose()?;
                scratches.push(CoreMlExecScratch {
                    propose: propose_scratch,
                    batched_propose,
                    batched_states,
                    dirty_slots_scratch: vec![Vec::new(); max_batch],
                    state_staging: vec![0u16; staging_elems],
                    ingest: ingest_scratch,
                });
            }

            let b1_kv_names: Vec<[StateName; 2]> = (0..kv_heads.len())
                .map(|layer_idx| {
                    [
                        StateName::new(format!("k{layer_idx}")),
                        StateName::new(format!("v{layer_idx}")),
                    ]
                })
                .collect();
            let batched_kv_names: Vec<(usize, Vec<[StateName; 2]>)> = distinct_batches
                .iter()
                .map(|&batch_lanes| {
                    let per_layer = (0..kv_heads.len())
                        .map(|layer_idx| {
                            [
                                StateName::new(format!("k{layer_idx}_b{batch_lanes}")),
                                StateName::new(format!("v{layer_idx}_b{batch_lanes}")),
                            ]
                        })
                        .collect();
                    (batch_lanes, per_layer)
                })
                .collect();

            let models = Self::Live(LiveCoreMlModels {
                output_kind,
                context,
                kv_heads,
                head_width: profile.head_width,
                b1_kv_names,
                batched_kv_names,
                buckets,
                batched_buckets,
                ingest,
                #[cfg(test)]
                last_kv_sync_in_bytes: AtomicUsize::new(0),
                #[cfg(test)]
                last_kv_sync_out_bytes: AtomicUsize::new(0),
            });
            let states = (0..lanes).map(|_| models.new_lane_state()).collect();
            Ok((models, scratches, states))
        })
    }

    #[cfg(any(test, feature = "test-support"))]
    pub(super) fn from_mock(
        mock: MockCoreMlModels,
        lanes: usize,
        runner_pool_capacity: AneRunnerPoolCapacity,
    ) -> (Self, Vec<CoreMlExecScratch>, Vec<CoreMlLaneState>) {
        let models = Self::Mock(mock);
        let states = (0..lanes).map(|_| models.new_lane_state()).collect();
        let scratches = (0..runner_pool_capacity.get())
            .map(|_| CoreMlExecScratch {
                propose: Vec::new(),
                batched_propose: Vec::new(),
                batched_states: Vec::new(),
                dirty_slots_scratch: Vec::new(),
                state_staging: Vec::new(),
                ingest: None,
            })
            .collect();
        (models, scratches, states)
    }

    pub(super) fn bucket_rows(&self) -> Vec<usize> {
        match self {
            Self::Live(live) => live.buckets.iter().map(|b| b.rows.get()).collect(),
            #[cfg(any(test, feature = "test-support"))]
            Self::Mock(mock) => mock.bucket_rows.clone(),
        }
    }

    pub(super) fn batched_bucket_specs(&self) -> Vec<(usize, usize)> {
        match self {
            Self::Live(live) => live
                .batched_buckets
                .iter()
                .map(|b| (b.batch_lanes, b.rows.get()))
                .collect(),
            #[cfg(any(test, feature = "test-support"))]
            Self::Mock(mock) => mock.batched_buckets.clone(),
        }
    }

    pub(super) fn supported_batch_lanes(&self) -> Vec<usize> {
        let mut lanes: Vec<usize> = match self {
            Self::Live(live) => live.batched_buckets.iter().map(|b| b.batch_lanes).collect(),
            #[cfg(any(test, feature = "test-support"))]
            Self::Mock(mock) => mock.batched_buckets.iter().map(|&(b, _)| b).collect(),
        };
        lanes.sort_unstable();
        lanes.dedup();
        lanes
    }

    pub(super) fn has_batched_bucket(&self, batch_lanes: usize, rows: usize) -> bool {
        match self {
            Self::Live(live) => live
                .batched_buckets
                .iter()
                .any(|b| b.batch_lanes == batch_lanes && b.rows.get() == rows),
            #[cfg(any(test, feature = "test-support"))]
            Self::Mock(mock) => mock.batched_buckets.contains(&(batch_lanes, rows)),
        }
    }

    pub(super) fn batched_bucket_index_for(
        &self,
        batch_lanes: usize,
        max_tokens: usize,
    ) -> Option<BatchedBucketIndex> {
        let idx = match self {
            Self::Live(live) => live
                .batched_buckets
                .iter()
                .position(|b| b.batch_lanes == batch_lanes && b.rows.max_proposals() >= max_tokens)
                .or_else(|| {
                    live.batched_buckets
                        .iter()
                        .rposition(|b| b.batch_lanes == batch_lanes)
                }),
            #[cfg(any(test, feature = "test-support"))]
            Self::Mock(mock) => mock
                .batched_buckets
                .iter()
                .position(|&(b, rows)| b == batch_lanes && rows.saturating_sub(1) >= max_tokens)
                .or_else(|| {
                    mock.batched_buckets
                        .iter()
                        .rposition(|&(b, _)| b == batch_lanes)
                }),
        };
        idx.map(BatchedBucketIndex)
    }

    pub(super) fn max_proposals(&self) -> usize {
        match self {
            Self::Live(live) => live
                .buckets
                .last()
                .map(|b| b.rows.max_proposals())
                .unwrap_or(0),
            #[cfg(any(test, feature = "test-support"))]
            Self::Mock(mock) => mock
                .bucket_rows
                .last()
                .map(|&rows| rows.saturating_sub(1))
                .unwrap_or(0),
        }
    }

    pub(super) fn bucket_index_for(&self, max_tokens: usize) -> BucketIndex {
        let idx = match self {
            Self::Live(live) => live
                .buckets
                .iter()
                .position(|b| b.rows.max_proposals() >= max_tokens)
                .unwrap_or_else(|| live.buckets.len() - 1),
            #[cfg(any(test, feature = "test-support"))]
            Self::Mock(mock) => mock
                .bucket_rows
                .iter()
                .position(|&rows| rows.saturating_sub(1) >= max_tokens)
                .unwrap_or_else(|| mock.bucket_rows.len() - 1),
        };
        BucketIndex(idx)
    }

    pub(super) fn is_body_only(&self) -> bool {
        let kind = match self {
            Self::Live(live) => live.output_kind,
            #[cfg(any(test, feature = "test-support"))]
            Self::Mock(mock) => mock.output_kind,
        };
        kind == OutputKind::HiddenStates
    }

    #[cfg(test)]
    pub(super) fn last_kv_sync_bytes(&self) -> (usize, usize) {
        match self {
            Self::Live(live) => (
                live.last_kv_sync_in_bytes.load(Ordering::Relaxed),
                live.last_kv_sync_out_bytes.load(Ordering::Relaxed),
            ),
            Self::Mock(_) => (0, 0),
        }
    }

    pub(super) fn new_lane_state(&self) -> CoreMlLaneState {
        let id = NEXT_LANE_STATE_ID.fetch_add(1, Ordering::Relaxed);
        match self {
            Self::Live(live) => {
                let state =
                    objc2::rc::autoreleasepool(|_| unsafe { live.buckets[0].model.newState() });
                CoreMlLaneState {
                    id,
                    next_version: 1,
                    slot_versions: vec![0; live.context],
                    #[cfg(not(any(test, feature = "test-support")))]
                    state,
                    #[cfg(any(test, feature = "test-support"))]
                    state: Some(state),
                }
            }
            #[cfg(any(test, feature = "test-support"))]
            Self::Mock(mock) => {
                if let Some(hook) = &mock.on_new_state {
                    hook();
                }
                CoreMlLaneState {
                    id,
                    next_version: 1,
                    slot_versions: Vec::new(),
                    state: None,
                }
            }
        }
    }

    pub(super) fn predict_ingest(
        &self,
        scratch: &mut CoreMlExecScratch,
        lane_state: &mut CoreMlLaneState,
        inputs: &IngestInputs<'_>,
    ) -> Result<()> {
        match self {
            Self::Live(live) => {
                let model = live
                    .ingest
                    .as_ref()
                    .context("ANE draft package does not contain an ingest function")?;
                let ingest = scratch
                    .ingest
                    .as_mut()
                    .context("ANE draft ingest scratch missing")?;
                let state = lane_state.live_state()?;
                autoreleasepool(|_| {
                    ingest.input_features.write_fp16(inputs.features)?;
                    ingest.input_write.write_fp16(inputs.write)?;
                    ingest.input_ctx_cos.write_fp16(inputs.ctx_cos)?;
                    ingest.input_ctx_sin.write_fp16(inputs.ctx_sin)?;
                    let _ = unsafe {
                        model.predictionFromFeatures_usingState_options_error(
                            provider_ref(&ingest.provider),
                            state,
                            &ingest.options,
                        )
                    }
                    .map_err(|error| {
                        anyhow!("Core ML DFlash ingest prediction failed: {error:?}")
                    })?;
                    Ok::<(), anyhow::Error>(())
                })?;
                lane_state.mark_written(inputs.written_slots);
                Ok(())
            }
            #[cfg(any(test, feature = "test-support"))]
            Self::Mock(mock) => {
                if mock.ingest_rows.is_none() {
                    bail!("ANE draft package does not contain an ingest function");
                }
                if let Some(hook) = &mock.on_ingest {
                    hook();
                }
                lane_state.mark_written(inputs.written_slots);
                Ok(())
            }
        }
    }

    pub(super) fn predict(
        &self,
        scratch: &mut CoreMlExecScratch,
        lane_state: &mut CoreMlLaneState,
        inputs: &ProposeInputs<'_>,
    ) -> Result<PredictOutput> {
        let bucket_index = inputs.bucket_index.as_usize();
        match self {
            Self::Live(live) => {
                let bucket = live
                    .buckets
                    .get(bucket_index)
                    .context("ANE draft bucket index is invalid")?;
                let bucket_scratch = scratch
                    .propose
                    .get_mut(bucket_index)
                    .context("ANE draft bucket scratch index is invalid")?;
                let state = lane_state.live_state()?;
                let out_rows = bucket.rows.max_proposals();
                let width = bucket.width;
                let predicted = autoreleasepool(|_| {
                    bucket_scratch.input_features.write_fp16(inputs.features)?;
                    bucket_scratch.input_write.write_fp16(inputs.write)?;
                    bucket_scratch.input_ctx_cos.write_fp16(inputs.ctx_cos)?;
                    bucket_scratch.input_ctx_sin.write_fp16(inputs.ctx_sin)?;
                    bucket_scratch.input_anchor.write_fp16(inputs.anchor)?;
                    bucket_scratch.input_q_cos.write_fp16(inputs.q_cos)?;
                    bucket_scratch.input_q_sin.write_fp16(inputs.q_sin)?;
                    bucket_scratch.input_mask.write_fp16(inputs.mask)?;
                    let output = unsafe {
                        bucket
                            .model
                            .predictionFromFeatures_usingState_options_error(
                                provider_ref(&bucket_scratch.provider),
                                state,
                                &bucket_scratch.options,
                            )
                    }
                    .map_err(|error| anyhow!("Core ML DFlash prediction failed: {error:?}"))?;
                    match &bucket_scratch.output {
                        BucketOutput::Tokens(backing) => Ok(PredictOutput::Tokens(
                            backing.read_int32_output(&output, "tokens", "ANE draft")?,
                        )),
                        BucketOutput::HiddenStates(backing) => read_hidden_output(
                            backing,
                            output.as_ref(),
                            out_rows,
                            width,
                            "ANE draft",
                        ),
                    }
                })?;
                lane_state.mark_written(inputs.written_slots);
                Ok(predicted)
            }
            #[cfg(any(test, feature = "test-support"))]
            Self::Mock(mock) => {
                if bucket_index >= mock.bucket_rows.len() {
                    bail!("ANE draft bucket index is invalid");
                }
                if let Some(hook) = &mock.on_predict {
                    hook();
                }
                lane_state.mark_written(inputs.written_slots);
                Ok(mock.canned_output.clone())
            }
        }
    }

    pub(super) fn predict_batched(
        &self,
        scratch: &mut CoreMlExecScratch,
        lane_states: &mut [&mut CoreMlLaneState],
        inputs: &BatchedProposeInputs<'_>,
    ) -> Result<Vec<PredictOutput>> {
        let batched_bucket_index = inputs.bucket_index.as_usize();
        let written_slots = inputs.written_slots;
        match self {
            Self::Live(live) => {
                let bucket = live
                    .batched_buckets
                    .get(batched_bucket_index)
                    .context("ANE draft batched bucket index is invalid")?;
                let bucket_scratch = scratch
                    .batched_propose
                    .get_mut(batched_bucket_index)
                    .context("ANE draft batched bucket scratch index is invalid")?;
                let batch_lanes = bucket.batch_lanes;
                if lane_states.len() != batch_lanes || written_slots.len() != batch_lanes {
                    bail!(
                        "ANE draft batched lane count {} != bucket batch_lanes {batch_lanes}",
                        lane_states.len()
                    );
                }
                let batched_slot = scratch
                    .batched_states
                    .iter_mut()
                    .find(|entry| entry.batch_lanes == batch_lanes)
                    .context("ANE draft batched MLState missing")?;
                let width = bucket.width;
                let out_rows = bucket.rows.max_proposals();
                let dirty_slots = &mut scratch.dirty_slots_scratch[..batch_lanes];
                for ((residency, lane_state), dirty) in batched_slot
                    .residency
                    .iter()
                    .zip(lane_states.iter())
                    .zip(dirty_slots.iter_mut())
                {
                    residency.dirty_slots_for(lane_state, dirty);
                }
                let sync_in_res = autoreleasepool(|_| {
                    sync_kv_states_in(
                        live,
                        lane_states,
                        &batched_slot.state,
                        batch_lanes,
                        dirty_slots,
                        &mut scratch.state_staging,
                    )
                });
                let sync_in_bytes = match sync_in_res {
                    Ok(bytes) => {
                        for (residency, lane_state) in
                            batched_slot.residency.iter_mut().zip(lane_states.iter())
                        {
                            residency.lane_state_id = Some(lane_state.id);
                            residency
                                .synced_versions
                                .copy_from_slice(&lane_state.slot_versions);
                        }
                        bytes
                    }
                    Err(err) => {
                        for residency in &mut batched_slot.residency {
                            residency.invalidate();
                        }
                        return Err(err);
                    }
                };
                #[cfg(test)]
                live.last_kv_sync_in_bytes
                    .store(sync_in_bytes, Ordering::Relaxed);
                let _ = sync_in_bytes;

                let run_res = autoreleasepool(|_| -> Result<(Vec<PredictOutput>, usize)> {
                    bucket_scratch.input_features.write_fp16(inputs.features)?;
                    bucket_scratch.input_write.write_fp16(inputs.write)?;
                    bucket_scratch.input_ctx_cos.write_fp16(inputs.ctx_cos)?;
                    bucket_scratch.input_ctx_sin.write_fp16(inputs.ctx_sin)?;
                    bucket_scratch.input_anchor.write_fp16(inputs.anchor)?;
                    bucket_scratch.input_q_cos.write_fp16(inputs.q_cos)?;
                    bucket_scratch.input_q_sin.write_fp16(inputs.q_sin)?;
                    bucket_scratch.input_mask.write_fp16(inputs.mask)?;
                    let output = unsafe {
                        bucket
                            .model
                            .predictionFromFeatures_usingState_options_error(
                                provider_ref(&bucket_scratch.provider),
                                &batched_slot.state,
                                &bucket_scratch.options,
                            )
                    }
                    .map_err(|error| {
                        anyhow!("Core ML DFlash batched prediction failed: {error:?}")
                    })?;
                    let sync_out_bytes = sync_kv_states_out(
                        live,
                        &batched_slot.state,
                        lane_states,
                        batch_lanes,
                        written_slots,
                        &mut scratch.state_staging,
                    )?;
                    let outputs = unpack_batched_outputs(
                        &bucket_scratch.output,
                        output.as_ref(),
                        batch_lanes,
                        out_rows,
                        width,
                    )?;
                    Ok((outputs, sync_out_bytes))
                });
                match run_res {
                    Ok((outputs, sync_out_bytes)) => {
                        #[cfg(test)]
                        live.last_kv_sync_out_bytes
                            .store(sync_out_bytes, Ordering::Relaxed);
                        let _ = sync_out_bytes;
                        for ((residency, lane_state), &slots) in batched_slot
                            .residency
                            .iter_mut()
                            .zip(lane_states.iter_mut())
                            .zip(written_slots)
                        {
                            if !slots.is_empty() {
                                let version = lane_state.mark_written(slots);
                                for &slot in slots {
                                    if let Some(entry) = residency.synced_versions.get_mut(slot) {
                                        *entry = version;
                                    }
                                }
                            }
                        }
                        Ok(outputs)
                    }
                    Err(err) => {
                        for residency in &mut batched_slot.residency {
                            residency.invalidate();
                        }
                        Err(err)
                    }
                }
            }
            #[cfg(any(test, feature = "test-support"))]
            Self::Mock(mock) => {
                let &(batch_lanes, rows) = mock
                    .batched_buckets
                    .get(batched_bucket_index)
                    .context("ANE draft batched bucket index is invalid")?;
                if lane_states.len() != batch_lanes || written_slots.len() != batch_lanes {
                    bail!(
                        "ANE draft batched lane count {} != mock batch_lanes {batch_lanes}",
                        lane_states.len()
                    );
                }
                if let Some(hook) = &mock.on_predict_batched {
                    hook(batch_lanes, rows);
                } else if let Some(hook) = &mock.on_predict {
                    hook();
                }
                for (lane_state, &slots) in lane_states.iter_mut().zip(written_slots) {
                    lane_state.mark_written(slots);
                }
                if let Some(factory) = &mock.batched_canned_outputs {
                    return Ok(factory(batch_lanes, rows));
                }
                Ok(vec![mock.canned_output.clone(); batch_lanes])
            }
        }
    }
}

fn read_hidden_output(
    backing: &ReusableArray,
    output: &objc2::runtime::ProtocolObject<dyn objc2_core_ml::MLFeatureProvider>,
    out_rows: usize,
    width: usize,
    label: &str,
) -> Result<PredictOutput> {
    let mut row_major = vec![0.0f32; out_rows * width];
    backing.read_fp16_planar_to_row_major_f32(
        output,
        "draft_hidden",
        out_rows,
        width,
        &mut row_major,
        label,
    )?;
    Ok(PredictOutput::HiddenStates {
        rows: out_rows,
        width,
        data: row_major,
    })
}

fn unpack_batched_outputs(
    backing: &BucketOutput,
    output: &objc2::runtime::ProtocolObject<dyn objc2_core_ml::MLFeatureProvider>,
    batch_lanes: usize,
    out_rows: usize,
    width: usize,
) -> Result<Vec<PredictOutput>> {
    match backing {
        BucketOutput::Tokens(arr) => {
            let tokens = arr.read_int32_output(output, "tokens", "ANE draft batched")?;
            Ok(tokens
                .chunks_exact(out_rows)
                .map(|chunk| PredictOutput::Tokens(chunk.to_vec()))
                .collect())
        }
        BucketOutput::HiddenStates(arr) => {
            let mut per_lane_bufs: Vec<Vec<f32>> = (0..batch_lanes)
                .map(|_| vec![0.0f32; out_rows * width])
                .collect();
            arr.read_fp16_planar_to_row_major_f32_batched(
                output,
                "draft_hidden",
                out_rows,
                width,
                &mut per_lane_bufs,
                "ANE draft batched",
            )?;
            Ok(per_lane_bufs
                .into_iter()
                .map(|data| PredictOutput::HiddenStates {
                    rows: out_rows,
                    width,
                    data,
                })
                .collect())
        }
    }
}

fn sync_kv_states_in(
    live: &LiveCoreMlModels,
    lane_states: &[&mut CoreMlLaneState],
    batched_state: &MLState,
    batch_lanes: usize,
    dirty_slots: &[Vec<usize>],
    staging: &mut [u16],
) -> Result<usize> {
    if dirty_slots.iter().all(Vec::is_empty) {
        return Ok(0);
    }
    let batched_names = live
        .batched_kv_names
        .iter()
        .find_map(|(b, names)| (*b == batch_lanes).then_some(names.as_slice()))
        .context("ANE draft batched state names missing")?;
    let mut total_bytes = 0usize;
    let mut lane_offsets = vec![(0usize, 0usize); batch_lanes];
    for (layer_idx, &kv_heads) in live.kv_heads.iter().enumerate() {
        let slot_elems = kv_heads * live.head_width;
        let mut cursor = 0usize;
        for (slot, slots) in dirty_slots.iter().enumerate() {
            let elems = slots.len() * slot_elems;
            lane_offsets[slot] = (cursor, cursor + elems);
            cursor += elems;
        }
        let buf = staging
            .get_mut(..cursor)
            .context("ANE draft batched state staging buffer too small")?;
        for (b1_name, batched_name) in live.b1_kv_names[layer_idx]
            .iter()
            .zip(&batched_names[layer_idx])
        {
            for (slot, lane_state) in lane_states.iter().enumerate() {
                let slots = &dirty_slots[slot];
                if slots.is_empty() {
                    continue;
                }
                let (start, end) = lane_offsets[slot];
                let state = lane_state.live_state()?;
                read_state_slots_fp16(
                    state,
                    b1_name,
                    &[kv_heads, live.context, live.head_width],
                    0,
                    slots,
                    &mut buf[start..end],
                )?;
            }
            write_batched_state_slots_fp16(
                batched_state,
                batched_name,
                &[batch_lanes * kv_heads, live.context, live.head_width],
                kv_heads,
                dirty_slots,
                &lane_offsets,
                buf,
            )?;
            total_bytes += cursor * std::mem::size_of::<u16>();
        }
    }
    Ok(total_bytes)
}

fn sync_kv_states_out(
    live: &LiveCoreMlModels,
    batched_state: &MLState,
    lane_states: &mut [&mut CoreMlLaneState],
    batch_lanes: usize,
    written_slots: &[&[usize]],
    staging: &mut [u16],
) -> Result<usize> {
    if written_slots.iter().all(|slots| slots.is_empty()) {
        return Ok(0);
    }
    let batched_names = live
        .batched_kv_names
        .iter()
        .find_map(|(b, names)| (*b == batch_lanes).then_some(names.as_slice()))
        .context("ANE draft batched state names missing")?;
    let mut total_bytes = 0usize;
    let mut lane_offsets = vec![(0usize, 0usize); batch_lanes];
    for (layer_idx, &kv_heads) in live.kv_heads.iter().enumerate() {
        let slot_elems = kv_heads * live.head_width;
        let mut cursor = 0usize;
        for (slot, slots) in written_slots.iter().enumerate() {
            let elems = slots.len() * slot_elems;
            lane_offsets[slot] = (cursor, cursor + elems);
            cursor += elems;
        }
        let buf = staging
            .get_mut(..cursor)
            .context("ANE draft batched state staging buffer too small")?;
        for (b1_name, batched_name) in live.b1_kv_names[layer_idx]
            .iter()
            .zip(&batched_names[layer_idx])
        {
            read_batched_state_slots_fp16(
                batched_state,
                batched_name,
                &[batch_lanes * kv_heads, live.context, live.head_width],
                kv_heads,
                written_slots,
                &lane_offsets,
                buf,
            )?;
            for (slot, lane_state) in lane_states.iter_mut().enumerate() {
                let slots = written_slots[slot];
                if slots.is_empty() {
                    continue;
                }
                let (start, end) = lane_offsets[slot];
                let state = lane_state.live_state()?;
                write_state_slots_fp16(
                    state,
                    b1_name,
                    &[kv_heads, live.context, live.head_width],
                    0,
                    slots,
                    &buf[start..end],
                )?;
            }
            total_bytes += cursor * std::mem::size_of::<u16>();
        }
    }
    Ok(total_bytes)
}

fn parse_3d_strides(strides: &NSArray<NSNumber>, name: &str) -> Result<[usize; 3]> {
    if strides.len() != 3 {
        bail!("ANE draft state {name} stride rank mismatch");
    }
    Ok([
        usize::try_from(strides.objectAtIndex(0).integerValue())?,
        usize::try_from(strides.objectAtIndex(1).integerValue())?,
        usize::try_from(strides.objectAtIndex(2).integerValue())?,
    ])
}

fn validate_3d_state_array(
    array: &MLMultiArray,
    expected_shape: &[usize; 3],
    name: &str,
) -> Result<()> {
    if unsafe { array.dataType() } != MLMultiArrayDataType::Float16 {
        bail!("ANE draft state {name} is not Float16");
    }
    let shape = unsafe { array.shape() };
    if shape.len() != 3
        || expected_shape
            .iter()
            .enumerate()
            .any(|(i, &dim)| shape.objectAtIndex(i).unsignedIntegerValue() != dim)
    {
        bail!("ANE draft state {name} shape mismatch");
    }
    Ok(())
}

fn read_state_slots_fp16(
    state: &MLState,
    name: &StateName,
    expected_shape: &[usize; 3],
    head_offset: usize,
    slots: &[usize],
    dst: &mut [u16],
) -> Result<()> {
    let label = name.label.as_str();
    let expected_count = expected_shape[0] * slots.len() * expected_shape[2];
    if dst.len() != expected_count {
        bail!("ANE draft state {label} read destination length mismatch");
    }
    let result: RefCell<Result<()>> = RefCell::new(Ok(()));
    let dst_cell = RefCell::new(dst);
    let state_block = StackBlock::new(|array_ptr: NonNull<MLMultiArray>| {
        let array = unsafe { array_ptr.as_ref() };
        let res = (|| -> Result<()> {
            validate_3d_state_array(array, expected_shape, label)?;
            let strides = parse_3d_strides(&*unsafe { array.strides() }, label)?;
            let inner_ok = RefCell::new(false);
            let inner_ok_ref = &inner_ok;
            let dst_ref = &dst_cell;
            let bytes_block =
                StackBlock::new(move |source: NonNull<std::ffi::c_void>, size: isize| {
                    let Ok(size) = usize::try_from(size) else {
                        return;
                    };
                    if size % std::mem::size_of::<u16>() != 0
                        || size > isize::MAX as usize
                        || !source.as_ptr().cast::<u16>().is_aligned()
                    {
                        return;
                    }
                    let storage = unsafe {
                        std::slice::from_raw_parts(
                            source.as_ptr().cast::<u16>(),
                            size / std::mem::size_of::<u16>(),
                        )
                    };
                    let mut out = dst_ref.borrow_mut();
                    *inner_ok_ref.borrow_mut() = copy_3d_read_slots_u16(
                        storage,
                        expected_shape,
                        &strides,
                        head_offset,
                        expected_shape[0],
                        slots,
                        &mut out,
                    );
                });
            unsafe { array.getBytesWithHandler(&bytes_block) };
            if !inner_ok.into_inner() {
                bail!("ANE draft state {label} buffer shorter than strides require");
            }
            Ok(())
        })();
        *result.borrow_mut() = res;
    });
    unsafe { state.getMultiArrayForStateNamed_handler(&name.ns, &state_block) };
    result.into_inner()
}

fn read_batched_state_slots_fp16(
    state: &MLState,
    name: &StateName,
    expected_shape: &[usize; 3],
    kv_heads: usize,
    written_slots: &[&[usize]],
    lane_offsets: &[(usize, usize)],
    dst: &mut [u16],
) -> Result<()> {
    let label = name.label.as_str();
    let result: RefCell<Result<()>> = RefCell::new(Ok(()));
    let dst_cell = RefCell::new(dst);
    let state_block = StackBlock::new(|array_ptr: NonNull<MLMultiArray>| {
        let array = unsafe { array_ptr.as_ref() };
        let res = (|| -> Result<()> {
            validate_3d_state_array(array, expected_shape, label)?;
            let strides = parse_3d_strides(&*unsafe { array.strides() }, label)?;
            let inner_ok = RefCell::new(false);
            let inner_ok_ref = &inner_ok;
            let dst_ref = &dst_cell;
            let bytes_block =
                StackBlock::new(move |source: NonNull<std::ffi::c_void>, size: isize| {
                    let Ok(size) = usize::try_from(size) else {
                        return;
                    };
                    if size % std::mem::size_of::<u16>() != 0
                        || size > isize::MAX as usize
                        || !source.as_ptr().cast::<u16>().is_aligned()
                    {
                        return;
                    }
                    let storage = unsafe {
                        std::slice::from_raw_parts(
                            source.as_ptr().cast::<u16>(),
                            size / std::mem::size_of::<u16>(),
                        )
                    };
                    let mut out = dst_ref.borrow_mut();
                    let mut all_ok = true;
                    for (slot_idx, &slots) in written_slots.iter().enumerate() {
                        if slots.is_empty() {
                            continue;
                        }
                        let (start, end) = lane_offsets[slot_idx];
                        if !copy_3d_read_slots_u16(
                            storage,
                            expected_shape,
                            &strides,
                            slot_idx * kv_heads,
                            kv_heads,
                            slots,
                            &mut out[start..end],
                        ) {
                            all_ok = false;
                            break;
                        }
                    }
                    *inner_ok_ref.borrow_mut() = all_ok;
                });
            unsafe { array.getBytesWithHandler(&bytes_block) };
            if !inner_ok.into_inner() {
                bail!("ANE draft state {label} buffer shorter than strides require");
            }
            Ok(())
        })();
        *result.borrow_mut() = res;
    });
    unsafe { state.getMultiArrayForStateNamed_handler(&name.ns, &state_block) };
    result.into_inner()
}

fn write_state_slots_fp16(
    state: &MLState,
    name: &StateName,
    expected_shape: &[usize; 3],
    head_offset: usize,
    slots: &[usize],
    src: &[u16],
) -> Result<()> {
    let label = name.label.as_str();
    let expected_count = expected_shape[0] * slots.len() * expected_shape[2];
    if src.len() != expected_count {
        bail!("ANE draft state {label} write source length mismatch");
    }
    let result: RefCell<Result<()>> = RefCell::new(Ok(()));
    let state_block = StackBlock::new(|array_ptr: NonNull<MLMultiArray>| {
        let array = unsafe { array_ptr.as_ref() };
        let res = (|| -> Result<()> {
            validate_3d_state_array(array, expected_shape, label)?;
            let inner_ok = RefCell::new(false);
            let inner_ok_ref = &inner_ok;
            let bytes_block = StackBlock::new(
                move |destination: NonNull<std::ffi::c_void>,
                      size: isize,
                      strides_ptr: NonNull<NSArray<NSNumber>>| {
                    let Ok(size) = usize::try_from(size) else {
                        return;
                    };
                    if size % std::mem::size_of::<u16>() != 0
                        || size > isize::MAX as usize
                        || !destination.as_ptr().cast::<u16>().is_aligned()
                    {
                        return;
                    }
                    let Ok(strides) = parse_3d_strides(unsafe { strides_ptr.as_ref() }, label)
                    else {
                        return;
                    };
                    let storage = unsafe {
                        std::slice::from_raw_parts_mut(
                            destination.as_ptr().cast::<u16>(),
                            size / std::mem::size_of::<u16>(),
                        )
                    };
                    *inner_ok_ref.borrow_mut() = copy_3d_write_slots_u16(
                        storage,
                        src,
                        expected_shape,
                        &strides,
                        head_offset,
                        expected_shape[0],
                        slots,
                    );
                },
            );
            unsafe { array.getMutableBytesWithHandler(&bytes_block) };
            if !inner_ok.into_inner() {
                bail!("ANE draft state {label} mutable buffer shorter than strides require");
            }
            Ok(())
        })();
        *result.borrow_mut() = res;
    });
    unsafe { state.getMultiArrayForStateNamed_handler(&name.ns, &state_block) };
    result.into_inner()
}

fn write_batched_state_slots_fp16(
    state: &MLState,
    name: &StateName,
    expected_shape: &[usize; 3],
    kv_heads: usize,
    dirty_slots: &[Vec<usize>],
    lane_offsets: &[(usize, usize)],
    src: &[u16],
) -> Result<()> {
    let label = name.label.as_str();
    let result: RefCell<Result<()>> = RefCell::new(Ok(()));
    let state_block = StackBlock::new(|array_ptr: NonNull<MLMultiArray>| {
        let array = unsafe { array_ptr.as_ref() };
        let res = (|| -> Result<()> {
            validate_3d_state_array(array, expected_shape, label)?;
            let inner_ok = RefCell::new(false);
            let inner_ok_ref = &inner_ok;
            let bytes_block = StackBlock::new(
                move |destination: NonNull<std::ffi::c_void>,
                      size: isize,
                      strides_ptr: NonNull<NSArray<NSNumber>>| {
                    let Ok(size) = usize::try_from(size) else {
                        return;
                    };
                    if size % std::mem::size_of::<u16>() != 0
                        || size > isize::MAX as usize
                        || !destination.as_ptr().cast::<u16>().is_aligned()
                    {
                        return;
                    }
                    let Ok(strides) = parse_3d_strides(unsafe { strides_ptr.as_ref() }, label)
                    else {
                        return;
                    };
                    let storage = unsafe {
                        std::slice::from_raw_parts_mut(
                            destination.as_ptr().cast::<u16>(),
                            size / std::mem::size_of::<u16>(),
                        )
                    };
                    let mut all_ok = true;
                    for (slot_idx, slots) in dirty_slots.iter().enumerate() {
                        if slots.is_empty() {
                            continue;
                        }
                        let (start, end) = lane_offsets[slot_idx];
                        if !copy_3d_write_slots_u16(
                            storage,
                            &src[start..end],
                            expected_shape,
                            &strides,
                            slot_idx * kv_heads,
                            kv_heads,
                            slots,
                        ) {
                            all_ok = false;
                            break;
                        }
                    }
                    *inner_ok_ref.borrow_mut() = all_ok;
                },
            );
            unsafe { array.getMutableBytesWithHandler(&bytes_block) };
            if !inner_ok.into_inner() {
                bail!("ANE draft state {label} mutable buffer shorter than strides require");
            }
            Ok(())
        })();
        *result.borrow_mut() = res;
    });
    unsafe { state.getMultiArrayForStateNamed_handler(&name.ns, &state_block) };
    result.into_inner()
}

fn max_3d_offset(shape: &[usize; 3], strides: &[usize; 3]) -> Option<usize> {
    if shape.contains(&0) {
        return None;
    }
    (shape[0] - 1)
        .checked_mul(strides[0])?
        .checked_add((shape[1] - 1).checked_mul(strides[1])?)?
        .checked_add((shape[2] - 1).checked_mul(strides[2])?)
}

fn copy_3d_read_slots_u16(
    storage: &[u16],
    shape: &[usize; 3],
    strides: &[usize; 3],
    head_offset: usize,
    head_count: usize,
    slots: &[usize],
    dst: &mut [u16],
) -> bool {
    let Some(max_off) = max_3d_offset(shape, strides) else {
        return false;
    };
    if max_off >= storage.len() || head_offset.saturating_add(head_count) > shape[0] {
        return false;
    }
    let d1 = shape[1];
    let d2 = shape[2];
    if dst.len() != head_count * slots.len() * d2 {
        return false;
    }
    if slots.iter().any(|&slot| slot >= d1) {
        return false;
    }
    let [s0, s1, s2] = *strides;
    if s2 == 1 {
        let mut dst_off = 0usize;
        for h in head_offset..head_offset + head_count {
            let head_base = h * s0;
            for &slot in slots {
                let src_off = head_base + slot * s1;
                dst[dst_off..dst_off + d2].copy_from_slice(&storage[src_off..src_off + d2]);
                dst_off += d2;
            }
        }
        return true;
    }
    let mut dst_off = 0usize;
    for h in head_offset..head_offset + head_count {
        let head_base = h * s0;
        for &slot in slots {
            let row_base = head_base + slot * s1;
            for i2 in 0..d2 {
                dst[dst_off + i2] = storage[row_base + i2 * s2];
            }
            dst_off += d2;
        }
    }
    true
}

fn copy_3d_write_slots_u16(
    storage: &mut [u16],
    src: &[u16],
    shape: &[usize; 3],
    strides: &[usize; 3],
    head_offset: usize,
    head_count: usize,
    slots: &[usize],
) -> bool {
    let Some(max_off) = max_3d_offset(shape, strides) else {
        return false;
    };
    if max_off >= storage.len() || head_offset.saturating_add(head_count) > shape[0] {
        return false;
    }
    let d1 = shape[1];
    let d2 = shape[2];
    if src.len() != head_count * slots.len() * d2 {
        return false;
    }
    if slots.iter().any(|&slot| slot >= d1) {
        return false;
    }
    let [s0, s1, s2] = *strides;
    if s2 == 1 {
        let mut src_off = 0usize;
        for h in head_offset..head_offset + head_count {
            let head_base = h * s0;
            for &slot in slots {
                let dst_off = head_base + slot * s1;
                storage[dst_off..dst_off + d2].copy_from_slice(&src[src_off..src_off + d2]);
                src_off += d2;
            }
        }
        return true;
    }
    let mut src_off = 0usize;
    for h in head_offset..head_offset + head_count {
        let head_base = h * s0;
        for &slot in slots {
            let row_base = head_base + slot * s1;
            for i2 in 0..d2 {
                storage[row_base + i2 * s2] = src[src_off + i2];
            }
            src_off += d2;
        }
    }
    true
}

#[expect(
    clippy::too_many_arguments,
    reason = "bucket model loading validates geometry, output kind, and feature boundary layout"
)]
fn open_propose_bucket(
    path: &Path,
    function_name: Option<&str>,
    context: usize,
    batch_lanes: usize,
    rows: BucketRows,
    output_kind: OutputKind,
    features_layout: FeaturesLayout,
    profile: &DFlashProfile,
) -> Result<ProposeBucketModel> {
    let model = load_ane_function(path, function_name, "ANE draft")?;
    validate_shape(
        &model,
        context,
        batch_lanes,
        rows.get(),
        output_kind,
        features_layout,
        profile,
    )?;
    Ok(ProposeBucketModel {
        batch_lanes,
        rows,
        width: profile.width,
        model,
    })
}

fn allocate_propose_scratch(
    context: usize,
    batch_lanes: usize,
    rows: usize,
    output_kind: OutputKind,
    features_layout: FeaturesLayout,
    profile: &DFlashProfile,
) -> Result<ProposeBucketScratch> {
    let _ = profile
        .feature_width()
        .context("invalid DFlash feature width")?;
    let taps = profile.target_layers.len();
    let anchor_width = profile.width;
    let rotary_width = profile.rotary_width;
    let total_rows = batch_lanes * rows;
    let out_rows = batch_lanes * (rows - 1);
    let features_shape = features_layout.input_shape(profile.width, taps, total_rows);
    let write_shape: Vec<usize> = if batch_lanes == 1 {
        vec![rows, context]
    } else {
        vec![batch_lanes, rows, context]
    };
    let rope_shape: Vec<usize> = if batch_lanes == 1 {
        vec![rows, rotary_width]
    } else {
        vec![batch_lanes, rows, rotary_width]
    };
    let mask_shape: Vec<usize> = if batch_lanes == 1 {
        vec![rows, context + rows]
    } else {
        vec![batch_lanes, rows, context + rows]
    };
    let input_features = ReusableArray::new_fp16(&features_shape, "features")?;
    let input_write = ReusableArray::new_fp16(&write_shape, "write")?;
    let input_ctx_cos = ReusableArray::new_fp16(&rope_shape, "ctx_cos")?;
    let input_ctx_sin = ReusableArray::new_fp16(&rope_shape, "ctx_sin")?;
    let input_anchor = ReusableArray::new_fp16(&[1, anchor_width, 1, batch_lanes], "anchor")?;
    let input_q_cos = ReusableArray::new_fp16(&rope_shape, "q_cos")?;
    let input_q_sin = ReusableArray::new_fp16(&rope_shape, "q_sin")?;
    let input_mask = ReusableArray::new_fp16(&mask_shape, "mask")?;
    let (bucket_output, options) = match output_kind {
        OutputKind::Tokens => {
            let output_tokens = ReusableArray::new_int32(&[1, 1, out_rows], "tokens")?;
            let options = build_output_options(&[("tokens", output_tokens.array())]);
            (BucketOutput::Tokens(output_tokens), options)
        }
        OutputKind::HiddenStates => {
            let output_hidden =
                ReusableArray::new_fp16(&[1, anchor_width, 1, out_rows], "draft_hidden")?;
            let options = build_output_options(&[("draft_hidden", output_hidden.array())]);
            (BucketOutput::HiddenStates(output_hidden), options)
        }
    };
    let provider = build_input_provider(
        &[
            ("features", input_features.feature_value()),
            ("write", input_write.feature_value()),
            ("ctx_cos", input_ctx_cos.feature_value()),
            ("ctx_sin", input_ctx_sin.feature_value()),
            ("anchor", input_anchor.feature_value()),
            ("q_cos", input_q_cos.feature_value()),
            ("q_sin", input_q_sin.feature_value()),
            ("mask", input_mask.feature_value()),
        ],
        "ANE draft",
    )?;

    Ok(ProposeBucketScratch {
        input_features,
        input_write,
        input_ctx_cos,
        input_ctx_sin,
        input_anchor,
        input_q_cos,
        input_q_sin,
        input_mask,
        output: bucket_output,
        provider,
        options,
    })
}

fn open_ingest_model(
    path: &Path,
    context: usize,
    ingest_rows: usize,
    width: usize,
    taps: usize,
    features_layout: FeaturesLayout,
    rotary_width: usize,
) -> Result<Retained<MLModel>> {
    if context < ingest_rows || ingest_rows == 0 {
        bail!("invalid ANE draft ingest dimensions");
    }
    let model = load_ane_function(path, Some("ingest"), "ANE draft ingest")?;
    let features_shape = features_layout.input_shape(width, taps, ingest_rows);
    validate_input_shapes(
        &model,
        &[
            ("features", &features_shape),
            ("write", &[ingest_rows, context]),
            ("ctx_cos", &[ingest_rows, rotary_width]),
            ("ctx_sin", &[ingest_rows, rotary_width]),
        ],
        "ANE draft ingest",
    )?;
    Ok(model)
}

fn allocate_ingest_scratch(
    context: usize,
    ingest_rows: usize,
    width: usize,
    taps: usize,
    features_layout: FeaturesLayout,
    rotary_width: usize,
) -> Result<IngestScratch> {
    let features_shape = features_layout.input_shape(width, taps, ingest_rows);
    let input_features = ReusableArray::new_fp16(&features_shape, "ingest features")?;
    let input_write = ReusableArray::new_fp16(&[ingest_rows, context], "ingest write")?;
    let input_ctx_cos = ReusableArray::new_fp16(&[ingest_rows, rotary_width], "ingest ctx_cos")?;
    let input_ctx_sin = ReusableArray::new_fp16(&[ingest_rows, rotary_width], "ingest ctx_sin")?;
    let output_ack = ReusableArray::new_fp16(&[1, 1, 1], "ingest ack")?;
    let provider = build_input_provider(
        &[
            ("features", input_features.feature_value()),
            ("write", input_write.feature_value()),
            ("ctx_cos", input_ctx_cos.feature_value()),
            ("ctx_sin", input_ctx_sin.feature_value()),
        ],
        "ANE draft ingest",
    )?;
    let options = build_output_options(&[("ack", output_ack.array())]);
    Ok(IngestScratch {
        input_features,
        input_write,
        input_ctx_cos,
        input_ctx_sin,
        _output_ack: output_ack,
        provider,
        options,
    })
}

fn validate_shape(
    model: &MLModel,
    context: usize,
    batch_lanes: usize,
    rows: usize,
    output_kind: OutputKind,
    features_layout: FeaturesLayout,
    profile: &DFlashProfile,
) -> Result<()> {
    let _ = profile
        .feature_width()
        .context("invalid DFlash feature width")?;
    let taps = profile.target_layers.len();
    let total_rows = batch_lanes * rows;
    let out_rows = batch_lanes * (rows - 1);
    let features_shape = features_layout.input_shape(profile.width, taps, total_rows);
    let write_shape: Vec<usize> = if batch_lanes == 1 {
        vec![rows, context]
    } else {
        vec![batch_lanes, rows, context]
    };
    let rope_shape: Vec<usize> = if batch_lanes == 1 {
        vec![rows, profile.rotary_width]
    } else {
        vec![batch_lanes, rows, profile.rotary_width]
    };
    let mask_shape: Vec<usize> = if batch_lanes == 1 {
        vec![rows, context + rows]
    } else {
        vec![batch_lanes, rows, context + rows]
    };
    validate_input_shapes(
        model,
        &[
            ("features", &features_shape),
            ("write", &write_shape),
            ("ctx_cos", &rope_shape),
            ("ctx_sin", &rope_shape),
            ("anchor", &[1, profile.width, 1, batch_lanes]),
            ("q_cos", &rope_shape),
            ("q_sin", &rope_shape),
            ("mask", &mask_shape),
        ],
        "ANE draft",
    )?;
    let (out_name, expected_dims): (&str, Vec<usize>) = match output_kind {
        OutputKind::Tokens => ("tokens", vec![1, 1, out_rows]),
        OutputKind::HiddenStates => ("draft_hidden", vec![1, profile.width, 1, out_rows]),
    };
    let description = unsafe { model.modelDescription() };
    let outputs = unsafe { description.outputDescriptionsByName() };
    let feature = outputs
        .objectForKey(&NSString::from_str(out_name))
        .with_context(|| format!("ANE draft lacks {out_name} output"))?;
    let constraint = unsafe { feature.multiArrayConstraint() }
        .with_context(|| format!("ANE draft {out_name} output is not an array"))?;
    let shape = unsafe { constraint.shape() };
    if shape.len() != expected_dims.len()
        || expected_dims
            .iter()
            .enumerate()
            .any(|(index, &size)| shape.objectAtIndex(index).unsignedIntegerValue() != size)
    {
        bail!("ANE draft {out_name} output shape does not match the session");
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::coreml_common::read_fp16_output_as_f32;
    use half::f16;

    #[test]
    fn reusable_arrays_isolate_and_reset_across_repeated_predictions() -> Result<()> {
        autoreleasepool(|_| -> Result<()> {
            let input_a = ReusableArray::new_fp16(&[1, 2, 1, 2], "a")?;
            let input_b = ReusableArray::new_fp16(&[2, 2], "b")?;
            let provider = build_input_provider(
                &[
                    ("a", input_a.feature_value()),
                    ("b", input_b.feature_value()),
                ],
                "reusable-test",
            )?;

            let first_a: Vec<u16> = [1.0f32, -2.0, 3.5, 4.0]
                .into_iter()
                .map(|v| f16::from_f32(v).to_bits())
                .collect();
            let first_b: Vec<u16> = [0.25f32, 0.5, 0.75, 1.0]
                .into_iter()
                .map(|v| f16::from_f32(v).to_bits())
                .collect();
            input_a.write_fp16_bits(&first_a)?;
            input_b.write_fp16_bits(&first_b)?;

            // Overwrite with a shorter invalid slice must fail before mutating the array.
            assert!(input_a.write_fp16_bits(&[0u16; 3]).is_err());

            let mut out = vec![0.0f32; 4];
            read_fp16_output_as_f32(
                provider_ref(&provider),
                "a",
                &[1, 2, 1, 2],
                &mut out,
                "first-read",
            )?;
            assert_eq!(out, [1.0, -2.0, 3.5, 4.0]);

            let second_a: Vec<u16> = [0.0f32, 9.0, -1.5, 0.0]
                .into_iter()
                .map(|v| f16::from_f32(v).to_bits())
                .collect();
            input_a.write_fp16_bits(&second_a)?;
            read_fp16_output_as_f32(
                provider_ref(&provider),
                "a",
                &[1, 2, 1, 2],
                &mut out,
                "second-read",
            )?;
            assert_eq!(out, [0.0, 9.0, -1.5, 0.0]);
            Ok(())
        })
    }

    #[test]
    fn batched_slot_residency_tracks_only_dirty_and_stale_slots() {
        let context = 16;
        let make_lane = |id: u64| CoreMlLaneState {
            id,
            next_version: 1,
            slot_versions: vec![0; context],
            state: None,
        };

        let mut lane_a = make_lane(10);
        let mut lane_b = make_lane(20);
        let mut residency = BatchedSlotResidency::new(context);
        let mut dirty = Vec::new();

        // Fresh empty lane against fresh residency copies nothing.
        residency.dirty_slots_for(&lane_a, &mut dirty);
        assert!(dirty.is_empty());

        // Solo ingest writes slots [2, 5]; only those slots are dirty on first batched sync.
        lane_a.mark_written(&[2, 5]);
        residency.dirty_slots_for(&lane_a, &mut dirty);
        assert_eq!(dirty, vec![2, 5]);

        // After sync-in + batched write to [6], consecutive batched step copies 0 slots in.
        residency.lane_state_id = Some(lane_a.id);
        residency
            .synced_versions
            .copy_from_slice(&lane_a.slot_versions);
        let ver = lane_a.mark_written(&[6]);
        residency.synced_versions[6] = ver;
        residency.dirty_slots_for(&lane_a, &mut dirty);
        assert!(dirty.is_empty());

        // Intervening solo ingest touches [7, 8]; only [7, 8] sync in.
        lane_a.mark_written(&[7, 8]);
        residency.dirty_slots_for(&lane_a, &mut dirty);
        assert_eq!(dirty, vec![7, 8]);
        residency
            .synced_versions
            .copy_from_slice(&lane_a.slot_versions);

        // Switching to lane_b (only slot 1 populated) syncs union of old non-zero + new non-zero.
        lane_b.mark_written(&[1]);
        residency.dirty_slots_for(&lane_b, &mut dirty);
        assert_eq!(dirty, vec![1, 2, 5, 6, 7, 8]);

        // Clearing lane_b creates a new ID with all-zero versions; syncing resets previously dirty slots.
        residency.lane_state_id = Some(lane_b.id);
        residency
            .synced_versions
            .copy_from_slice(&lane_b.slot_versions);
        let cleared_b = make_lane(30);
        residency.dirty_slots_for(&cleared_b, &mut dirty);
        assert_eq!(dirty, vec![1]);

        // Error invalidation forces all context slots to resync.
        residency.invalidate();
        residency.dirty_slots_for(&cleared_b, &mut dirty);
        assert_eq!(dirty, (0..context).collect::<Vec<_>>());
    }

    #[test]
    fn batched_slot_residency_tracks_runner0_to_runner1_to_runner0_and_clear_invalidation() {
        let context = 8;
        let new_state = || CoreMlLaneState {
            id: NEXT_LANE_STATE_ID.fetch_add(1, Ordering::Relaxed),
            next_version: 1,
            slot_versions: vec![0; context],
            state: None,
        };
        let sync_in = |res: &mut BatchedSlotResidency, lane: &CoreMlLaneState| {
            res.lane_state_id = Some(lane.id);
            res.synced_versions.copy_from_slice(&lane.slot_versions);
        };
        let batched_write =
            |res: &mut BatchedSlotResidency, lane: &mut CoreMlLaneState, slots: &[usize]| {
                let ver = lane.mark_written(slots);
                for &slot in slots {
                    res.synced_versions[slot] = ver;
                }
            };

        let mut runner0 = BatchedSlotResidency::new(context);
        let mut runner1 = BatchedSlotResidency::new(context);
        let mut lane = new_state();
        let mut dirty = Vec::new();

        // Step 1 on Runner 0: writes slots [0, 1].
        runner0.dirty_slots_for(&lane, &mut dirty);
        assert!(dirty.is_empty());
        sync_in(&mut runner0, &lane);
        batched_write(&mut runner0, &mut lane, &[0, 1]);

        // Step 2 migrates to Runner 1: must sync [0, 1] in, then overwrites slot 1 (post-truncate) and writes slot 2.
        runner1.dirty_slots_for(&lane, &mut dirty);
        assert_eq!(dirty, vec![0, 1]);
        sync_in(&mut runner1, &lane);
        batched_write(&mut runner1, &mut lane, &[1, 2]);

        // Step 3 returns to Runner 0: slot 0 is still current, slots [1, 2] must sync in (no stale KV).
        runner0.dirty_slots_for(&lane, &mut dirty);
        assert_eq!(dirty, vec![1, 2]);
        sync_in(&mut runner0, &lane);

        // Clearing the lane allocates a fresh state ID with zeroed versions; returning to Runner 0
        // must resync every previously populated slot [0, 1, 2].
        let cleared_lane = new_state();
        assert_ne!(cleared_lane.id, lane.id);
        runner0.dirty_slots_for(&cleared_lane, &mut dirty);
        assert_eq!(dirty, vec![0, 1, 2]);
    }

    #[test]
    fn copy_3d_slot_helpers_round_trip_padded_slices_without_touching_neighbors() {
        let shape = [4, 6, 3]; // 2 lanes * 2 heads, context=6, head_width=3
        let strides = [6 * 4, 4, 1]; // 1-element row padding
        let mut batched = vec![0xAAAAu16; shape[0] * strides[0]];
        let slots = [1usize, 4];
        let src: Vec<u16> = (100..100 + 2 * slots.len() * 3).map(|v| v as u16).collect();

        assert!(copy_3d_write_slots_u16(
            &mut batched,
            &src,
            &shape,
            &strides,
            2,
            2,
            &slots,
        ));
        let mut read_back = vec![0u16; src.len()];
        assert!(copy_3d_read_slots_u16(
            &batched,
            &shape,
            &strides,
            2,
            2,
            &slots,
            &mut read_back,
        ));
        assert_eq!(read_back, src);

        // Untouched lane (heads 0..2) and untouched slots (0, 2, 3, 5) remain untouched.
        for h in 0..4 {
            for s in 0..6 {
                let touched = h >= 2 && slots.contains(&s);
                for d in 0..3 {
                    let val = batched[h * strides[0] + s * strides[1] + d];
                    if !touched {
                        assert_eq!(val, 0xAAAA);
                    }
                }
            }
        }
        assert!(!copy_3d_read_slots_u16(
            &batched,
            &shape,
            &strides,
            2,
            2,
            &[6],
            &mut [0u16; 6],
        ));
    }
}
