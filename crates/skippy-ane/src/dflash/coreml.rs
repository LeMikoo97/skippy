//! Rust bindings for the stateful Core ML draft model.

use std::cell::RefCell;
use std::path::Path;
use std::ptr::NonNull;
#[cfg(any(test, feature = "test-support"))]
use std::sync::Arc;

use anyhow::{Context, Result, anyhow, bail};
use block2::StackBlock;
use objc2::rc::{Retained, autoreleasepool};
use objc2_core_ml::{
    MLDictionaryFeatureProvider, MLModel, MLMultiArray, MLMultiArrayDataType, MLPredictionOptions,
    MLState,
};
use objc2_foundation::NSString;

use super::super::profile::DFlashProfile;
use crate::coreml_common::{
    ReusableArray, build_input_provider, build_output_options, load_ane_function, provider_ref,
    validate_input_shapes,
};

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

#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct ProposeBucketSpec {
    pub function: Option<String>,
    pub batch_lanes: usize,
    pub rows: usize,
}

struct ProposeBucketModel {
    batch_lanes: usize,
    rows: usize,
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

/// Reusable pre-allocated Core ML input/output buffers and prediction options.
pub(super) struct CoreMlExecScratch {
    propose: Vec<ProposeBucketScratch>,
    batched_propose: Vec<ProposeBucketScratch>,
    batched_states: Vec<(usize, Retained<MLState>)>,
    state_staging: Vec<u16>,
    ingest: Option<IngestScratch>,
}

// SAFETY: `CoreMlExecScratch` exclusively owns its pre-allocated `MLMultiArray`s,
// `MLDictionaryFeatureProvider`s, and `MLPredictionOptions`, and is only mutated under
// `&mut self` after exclusive pool or slot checkout.
unsafe impl Send for CoreMlExecScratch {}

/// Per-lane mutable Core ML recurrent state (`MLState`).
pub(super) struct CoreMlLaneState {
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
        runner_pool_capacity: usize,
        context: usize,
        bucket_specs: &[ProposeBucketSpec],
        ingest_rows: Option<usize>,
        output_kind: OutputKind,
        profile: &DFlashProfile,
    ) -> Result<(Self, Vec<CoreMlExecScratch>, Vec<CoreMlLaneState>)> {
        if lanes == 0 || runner_pool_capacity == 0 || bucket_specs.is_empty() {
            bail!("invalid ANE draft model dimensions");
        }
        let feature_width = profile
            .feature_width()
            .context("invalid DFlash feature width")?;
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
                if context < spec.rows || spec.rows < 2 {
                    bail!("invalid ANE draft bucket rows {}", spec.rows);
                }
                buckets.push(open_propose_bucket(
                    path,
                    spec.function.as_deref(),
                    context,
                    1,
                    spec.rows,
                    output_kind,
                    profile,
                )?);
            }

            let mut batched_buckets = Vec::with_capacity(batched_specs.len());
            for spec in &batched_specs {
                if context < spec.rows || spec.rows < 2 {
                    bail!("invalid ANE draft batched bucket rows {}", spec.rows);
                }
                batched_buckets.push(open_propose_bucket(
                    path,
                    spec.function.as_deref(),
                    context,
                    spec.batch_lanes,
                    spec.rows,
                    output_kind,
                    profile,
                )?);
            }

            let ingest = match ingest_rows {
                Some(ing_rows) => Some(open_ingest_model(
                    path,
                    context,
                    ing_rows,
                    feature_width,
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
                        bucket.rows,
                        output_kind,
                        profile,
                    )?);
                }
                let mut batched_propose = Vec::with_capacity(batched_buckets.len());
                for bucket in &batched_buckets {
                    batched_propose.push(allocate_propose_scratch(
                        context,
                        bucket.batch_lanes,
                        bucket.rows,
                        output_kind,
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
                    batched_states.push((batch_lanes, state));
                }
                let ingest_scratch = ingest_rows
                    .map(|ing_rows| {
                        allocate_ingest_scratch(context, ing_rows, feature_width, rotary_width)
                    })
                    .transpose()?;
                scratches.push(CoreMlExecScratch {
                    propose: propose_scratch,
                    batched_propose,
                    batched_states,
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
            });
            let states = (0..lanes).map(|_| models.new_lane_state()).collect();
            Ok((models, scratches, states))
        })
    }

    #[cfg(any(test, feature = "test-support"))]
    pub(super) fn from_mock(
        mock: MockCoreMlModels,
        lanes: usize,
        runner_pool_capacity: usize,
    ) -> (Self, Vec<CoreMlExecScratch>, Vec<CoreMlLaneState>) {
        let models = Self::Mock(mock);
        let states = (0..lanes).map(|_| models.new_lane_state()).collect();
        let scratches = (0..runner_pool_capacity.max(1))
            .map(|_| CoreMlExecScratch {
                propose: Vec::new(),
                batched_propose: Vec::new(),
                batched_states: Vec::new(),
                state_staging: Vec::new(),
                ingest: None,
            })
            .collect();
        (models, scratches, states)
    }

    pub(super) fn bucket_rows(&self) -> Vec<usize> {
        match self {
            Self::Live(live) => live.buckets.iter().map(|b| b.rows).collect(),
            #[cfg(any(test, feature = "test-support"))]
            Self::Mock(mock) => mock.bucket_rows.clone(),
        }
    }

    pub(super) fn batched_bucket_specs(&self) -> Vec<(usize, usize)> {
        match self {
            Self::Live(live) => live
                .batched_buckets
                .iter()
                .map(|b| (b.batch_lanes, b.rows))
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
                .any(|b| b.batch_lanes == batch_lanes && b.rows == rows),
            #[cfg(any(test, feature = "test-support"))]
            Self::Mock(mock) => mock.batched_buckets.contains(&(batch_lanes, rows)),
        }
    }

    pub(super) fn batched_bucket_index_for(
        &self,
        batch_lanes: usize,
        max_tokens: usize,
    ) -> Option<usize> {
        match self {
            Self::Live(live) => live
                .batched_buckets
                .iter()
                .position(|b| {
                    b.batch_lanes == batch_lanes && b.rows.saturating_sub(1) >= max_tokens
                })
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
        }
    }

    pub(super) fn max_proposals(&self) -> usize {
        match self {
            Self::Live(live) => live
                .buckets
                .last()
                .map(|b| b.rows.saturating_sub(1))
                .unwrap_or(0),
            #[cfg(any(test, feature = "test-support"))]
            Self::Mock(mock) => mock
                .bucket_rows
                .last()
                .map(|&rows| rows.saturating_sub(1))
                .unwrap_or(0),
        }
    }

    pub(super) fn bucket_index_for(&self, max_tokens: usize) -> usize {
        match self {
            Self::Live(live) => live
                .buckets
                .iter()
                .position(|b| b.rows.saturating_sub(1) >= max_tokens)
                .unwrap_or_else(|| live.buckets.len() - 1),
            #[cfg(any(test, feature = "test-support"))]
            Self::Mock(mock) => mock
                .bucket_rows
                .iter()
                .position(|&rows| rows.saturating_sub(1) >= max_tokens)
                .unwrap_or_else(|| mock.bucket_rows.len() - 1),
        }
    }

    pub(super) fn is_body_only(&self) -> bool {
        let kind = match self {
            Self::Live(live) => live.output_kind,
            #[cfg(any(test, feature = "test-support"))]
            Self::Mock(mock) => mock.output_kind,
        };
        kind == OutputKind::HiddenStates
    }

    pub(super) fn new_lane_state(&self) -> CoreMlLaneState {
        match self {
            Self::Live(live) => {
                let state =
                    objc2::rc::autoreleasepool(|_| unsafe { live.buckets[0].model.newState() });
                CoreMlLaneState {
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
                CoreMlLaneState { state: None }
            }
        }
    }

    pub(super) fn predict_ingest(
        &self,
        scratch: &mut CoreMlExecScratch,
        lane_state: &mut CoreMlLaneState,
        features: &[u16],
        write: &[u16],
        ctx_cos: &[u16],
        ctx_sin: &[u16],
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
                    ingest.input_features.write_fp16_bits(features)?;
                    ingest.input_write.write_fp16_bits(write)?;
                    ingest.input_ctx_cos.write_fp16_bits(ctx_cos)?;
                    ingest.input_ctx_sin.write_fp16_bits(ctx_sin)?;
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
                    Ok(())
                })
            }
            #[cfg(any(test, feature = "test-support"))]
            Self::Mock(mock) => {
                if mock.ingest_rows.is_none() {
                    bail!("ANE draft package does not contain an ingest function");
                }
                if let Some(hook) = &mock.on_ingest {
                    hook();
                }
                Ok(())
            }
        }
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "Core ML's fixed model inputs form the ABI"
    )]
    pub(super) fn predict(
        &self,
        scratch: &mut CoreMlExecScratch,
        lane_state: &mut CoreMlLaneState,
        bucket_index: usize,
        features: &[u16],
        write: &[u16],
        ctx_cos: &[u16],
        ctx_sin: &[u16],
        anchor: &[u16],
        q_cos: &[u16],
        q_sin: &[u16],
        mask: &[u16],
    ) -> Result<PredictOutput> {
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
                let rows = bucket.rows;
                let width = bucket.width;
                autoreleasepool(|_| {
                    bucket_scratch.input_features.write_fp16_bits(features)?;
                    bucket_scratch.input_write.write_fp16_bits(write)?;
                    bucket_scratch.input_ctx_cos.write_fp16_bits(ctx_cos)?;
                    bucket_scratch.input_ctx_sin.write_fp16_bits(ctx_sin)?;
                    bucket_scratch.input_anchor.write_fp16_bits(anchor)?;
                    bucket_scratch.input_q_cos.write_fp16_bits(q_cos)?;
                    bucket_scratch.input_q_sin.write_fp16_bits(q_sin)?;
                    bucket_scratch.input_mask.write_fp16_bits(mask)?;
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
                            rows - 1,
                            width,
                            "ANE draft",
                        ),
                    }
                })
            }
            #[cfg(any(test, feature = "test-support"))]
            Self::Mock(mock) => {
                if bucket_index >= mock.bucket_rows.len() {
                    bail!("ANE draft bucket index is invalid");
                }
                if let Some(hook) = &mock.on_predict {
                    hook();
                }
                Ok(mock.canned_output.clone())
            }
        }
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "Core ML's fixed batched model inputs and per-lane states form the ABI"
    )]
    pub(super) fn predict_batched(
        &self,
        scratch: &mut CoreMlExecScratch,
        lane_states: &mut [&mut CoreMlLaneState],
        batched_bucket_index: usize,
        features: &[u16],
        write: &[u16],
        ctx_cos: &[u16],
        ctx_sin: &[u16],
        anchor: &[u16],
        q_cos: &[u16],
        q_sin: &[u16],
        mask: &[u16],
    ) -> Result<Vec<PredictOutput>> {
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
                if lane_states.len() != batch_lanes {
                    bail!(
                        "ANE draft batched lane count {} != bucket batch_lanes {batch_lanes}",
                        lane_states.len()
                    );
                }
                let batched_state = scratch
                    .batched_states
                    .iter()
                    .find_map(|(b, state)| (*b == batch_lanes).then_some(state))
                    .context("ANE draft batched MLState missing")?;
                let rows = bucket.rows;
                let width = bucket.width;
                let out_rows = rows - 1;
                autoreleasepool(|_| {
                    sync_kv_states_in(
                        live,
                        lane_states,
                        batched_state,
                        batch_lanes,
                        &mut scratch.state_staging,
                    )?;
                    bucket_scratch.input_features.write_fp16_bits(features)?;
                    bucket_scratch.input_write.write_fp16_bits(write)?;
                    bucket_scratch.input_ctx_cos.write_fp16_bits(ctx_cos)?;
                    bucket_scratch.input_ctx_sin.write_fp16_bits(ctx_sin)?;
                    bucket_scratch.input_anchor.write_fp16_bits(anchor)?;
                    bucket_scratch.input_q_cos.write_fp16_bits(q_cos)?;
                    bucket_scratch.input_q_sin.write_fp16_bits(q_sin)?;
                    bucket_scratch.input_mask.write_fp16_bits(mask)?;
                    let output = unsafe {
                        bucket
                            .model
                            .predictionFromFeatures_usingState_options_error(
                                provider_ref(&bucket_scratch.provider),
                                batched_state,
                                &bucket_scratch.options,
                            )
                    }
                    .map_err(|error| {
                        anyhow!("Core ML DFlash batched prediction failed: {error:?}")
                    })?;
                    sync_kv_states_out(
                        live,
                        batched_state,
                        lane_states,
                        batch_lanes,
                        &mut scratch.state_staging,
                    )?;
                    unpack_batched_outputs(
                        &bucket_scratch.output,
                        output.as_ref(),
                        batch_lanes,
                        out_rows,
                        width,
                    )
                })
            }
            #[cfg(any(test, feature = "test-support"))]
            Self::Mock(mock) => {
                let &(batch_lanes, rows) = mock
                    .batched_buckets
                    .get(batched_bucket_index)
                    .context("ANE draft batched bucket index is invalid")?;
                if lane_states.len() != batch_lanes {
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
    staging: &mut [u16],
) -> Result<()> {
    let batched_names = live
        .batched_kv_names
        .iter()
        .find_map(|(b, names)| (*b == batch_lanes).then_some(names.as_slice()))
        .context("ANE draft batched state names missing")?;
    for (layer_idx, &kv_heads) in live.kv_heads.iter().enumerate() {
        let lane_elems = kv_heads * live.context * live.head_width;
        let batched_elems = batch_lanes * lane_elems;
        let buf = staging
            .get_mut(..batched_elems)
            .context("ANE draft batched state staging buffer too small")?;
        for (b1_name, batched_name) in live.b1_kv_names[layer_idx]
            .iter()
            .zip(&batched_names[layer_idx])
        {
            for (slot, lane_state) in lane_states.iter().enumerate() {
                let state = lane_state.live_state()?;
                read_state_fp16(
                    state,
                    b1_name,
                    &[kv_heads, live.context, live.head_width],
                    &mut buf[slot * lane_elems..(slot + 1) * lane_elems],
                )?;
            }
            write_state_fp16(
                batched_state,
                batched_name,
                &[batch_lanes * kv_heads, live.context, live.head_width],
                buf,
            )?;
        }
    }
    Ok(())
}

fn sync_kv_states_out(
    live: &LiveCoreMlModels,
    batched_state: &MLState,
    lane_states: &mut [&mut CoreMlLaneState],
    batch_lanes: usize,
    staging: &mut [u16],
) -> Result<()> {
    let batched_names = live
        .batched_kv_names
        .iter()
        .find_map(|(b, names)| (*b == batch_lanes).then_some(names.as_slice()))
        .context("ANE draft batched state names missing")?;
    for (layer_idx, &kv_heads) in live.kv_heads.iter().enumerate() {
        let lane_elems = kv_heads * live.context * live.head_width;
        let batched_elems = batch_lanes * lane_elems;
        let buf = staging
            .get_mut(..batched_elems)
            .context("ANE draft batched state staging buffer too small")?;
        for (b1_name, batched_name) in live.b1_kv_names[layer_idx]
            .iter()
            .zip(&batched_names[layer_idx])
        {
            read_state_fp16(
                batched_state,
                batched_name,
                &[batch_lanes * kv_heads, live.context, live.head_width],
                buf,
            )?;
            for (slot, lane_state) in lane_states.iter_mut().enumerate() {
                let state = lane_state.live_state()?;
                write_state_fp16(
                    state,
                    b1_name,
                    &[kv_heads, live.context, live.head_width],
                    &buf[slot * lane_elems..(slot + 1) * lane_elems],
                )?;
            }
        }
    }
    Ok(())
}

fn read_3d_state_strides(
    array: &MLMultiArray,
    expected_shape: &[usize; 3],
    name: &str,
) -> Result<[usize; 3]> {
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
    let strides = unsafe { array.strides() };
    if strides.len() != 3 {
        bail!("ANE draft state {name} stride rank mismatch");
    }
    Ok([
        usize::try_from(strides.objectAtIndex(0).integerValue())?,
        usize::try_from(strides.objectAtIndex(1).integerValue())?,
        usize::try_from(strides.objectAtIndex(2).integerValue())?,
    ])
}

fn read_state_fp16(
    state: &MLState,
    name: &StateName,
    expected_shape: &[usize; 3],
    dst: &mut [u16],
) -> Result<()> {
    let label = name.label.as_str();
    let expected_count = expected_shape[0] * expected_shape[1] * expected_shape[2];
    if dst.len() != expected_count {
        bail!("ANE draft state {label} read destination length mismatch");
    }
    let result: RefCell<Result<()>> = RefCell::new(Ok(()));
    let dst_cell = RefCell::new(dst);
    let state_block = StackBlock::new(|array_ptr: NonNull<MLMultiArray>| {
        let array = unsafe { array_ptr.as_ref() };
        let res = (|| -> Result<()> {
            let strides = read_3d_state_strides(array, expected_shape, label)?;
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
                    *inner_ok_ref.borrow_mut() =
                        copy_3d_read_u16(storage, expected_shape, &strides, &mut out);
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

fn write_state_fp16(
    state: &MLState,
    name: &StateName,
    expected_shape: &[usize; 3],
    src: &[u16],
) -> Result<()> {
    let label = name.label.as_str();
    let expected_count = expected_shape[0] * expected_shape[1] * expected_shape[2];
    if src.len() != expected_count {
        bail!("ANE draft state {label} write source length mismatch");
    }
    let result: RefCell<Result<()>> = RefCell::new(Ok(()));
    let state_block = StackBlock::new(|array_ptr: NonNull<MLMultiArray>| {
        let array = unsafe { array_ptr.as_ref() };
        let res = (|| -> Result<()> {
            let strides = read_3d_state_strides(array, expected_shape, label)?;
            let inner_ok = RefCell::new(false);
            let inner_ok_ref = &inner_ok;
            let bytes_block = StackBlock::new(
                move |destination: NonNull<std::ffi::c_void>, size: isize, _| {
                    let Ok(size) = usize::try_from(size) else {
                        return;
                    };
                    if size % std::mem::size_of::<u16>() != 0
                        || size > isize::MAX as usize
                        || !destination.as_ptr().cast::<u16>().is_aligned()
                    {
                        return;
                    }
                    let storage = unsafe {
                        std::slice::from_raw_parts_mut(
                            destination.as_ptr().cast::<u16>(),
                            size / std::mem::size_of::<u16>(),
                        )
                    };
                    *inner_ok_ref.borrow_mut() =
                        copy_3d_write_u16(storage, src, expected_shape, &strides);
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

fn copy_3d_read_u16(
    storage: &[u16],
    shape: &[usize; 3],
    strides: &[usize; 3],
    dst: &mut [u16],
) -> bool {
    let Some(max_off) = max_3d_offset(shape, strides) else {
        return false;
    };
    if max_off >= storage.len() {
        return false;
    }
    let [d0, d1, d2] = *shape;
    let [s0, s1, s2] = *strides;
    if s2 == 1 && s1 == d2 && s0 == d1 * d2 {
        dst.copy_from_slice(&storage[..d0 * d1 * d2]);
        return true;
    }
    if s2 == 1 {
        for i0 in 0..d0 {
            for i1 in 0..d1 {
                let src_off = i0 * s0 + i1 * s1;
                let dst_off = (i0 * d1 + i1) * d2;
                dst[dst_off..dst_off + d2].copy_from_slice(&storage[src_off..src_off + d2]);
            }
        }
        return true;
    }
    for i0 in 0..d0 {
        for i1 in 0..d1 {
            for i2 in 0..d2 {
                dst[(i0 * d1 + i1) * d2 + i2] = storage[i0 * s0 + i1 * s1 + i2 * s2];
            }
        }
    }
    true
}

fn copy_3d_write_u16(
    storage: &mut [u16],
    src: &[u16],
    shape: &[usize; 3],
    strides: &[usize; 3],
) -> bool {
    let Some(max_off) = max_3d_offset(shape, strides) else {
        return false;
    };
    if max_off >= storage.len() {
        return false;
    }
    let [d0, d1, d2] = *shape;
    let [s0, s1, s2] = *strides;
    if s2 == 1 && s1 == d2 && s0 == d1 * d2 {
        storage[..d0 * d1 * d2].copy_from_slice(src);
        return true;
    }
    if s2 == 1 {
        for i0 in 0..d0 {
            for i1 in 0..d1 {
                let src_off = (i0 * d1 + i1) * d2;
                let dst_off = i0 * s0 + i1 * s1;
                storage[dst_off..dst_off + d2].copy_from_slice(&src[src_off..src_off + d2]);
            }
        }
        return true;
    }
    for i0 in 0..d0 {
        for i1 in 0..d1 {
            for i2 in 0..d2 {
                storage[i0 * s0 + i1 * s1 + i2 * s2] = src[(i0 * d1 + i1) * d2 + i2];
            }
        }
    }
    true
}

fn open_propose_bucket(
    path: &Path,
    function_name: Option<&str>,
    context: usize,
    batch_lanes: usize,
    rows: usize,
    output_kind: OutputKind,
    profile: &DFlashProfile,
) -> Result<ProposeBucketModel> {
    let model = load_ane_function(path, function_name, "ANE draft")?;
    validate_shape(&model, context, batch_lanes, rows, output_kind, profile)?;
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
    profile: &DFlashProfile,
) -> Result<ProposeBucketScratch> {
    let feature_width = profile
        .feature_width()
        .context("invalid DFlash feature width")?;
    let anchor_width = profile.width;
    let rotary_width = profile.rotary_width;
    let total_rows = batch_lanes * rows;
    let out_rows = batch_lanes * (rows - 1);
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
    let input_features = ReusableArray::new_fp16(&[1, feature_width, 1, total_rows], "features")?;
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
    feature_width: usize,
    rotary_width: usize,
) -> Result<Retained<MLModel>> {
    if context < ingest_rows || ingest_rows == 0 {
        bail!("invalid ANE draft ingest dimensions");
    }
    let model = load_ane_function(path, Some("ingest"), "ANE draft ingest")?;
    validate_input_shapes(
        &model,
        &[
            ("features", &[1, feature_width, 1, ingest_rows]),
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
    feature_width: usize,
    rotary_width: usize,
) -> Result<IngestScratch> {
    let input_features =
        ReusableArray::new_fp16(&[1, feature_width, 1, ingest_rows], "ingest features")?;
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
    profile: &DFlashProfile,
) -> Result<()> {
    let feature_width = profile
        .feature_width()
        .context("invalid DFlash feature width")?;
    let total_rows = batch_lanes * rows;
    let out_rows = batch_lanes * (rows - 1);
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
            ("features", &[1, feature_width, 1, total_rows]),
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
}
