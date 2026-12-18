//! Rust bindings for the stateful Core ML draft model.

use std::path::Path;
#[cfg(any(test, feature = "test-support"))]
use std::sync::Arc;

use anyhow::{Context, Result, anyhow, bail};
use objc2::rc::{Retained, autoreleasepool};
use objc2_core_ml::{MLDictionaryFeatureProvider, MLModel, MLPredictionOptions, MLState};
use objc2_foundation::NSString;

use super::super::profile::DFlashProfile;
use crate::coreml_common::{
    ReusableArray, build_input_provider, build_output_options, load_ane_function, provider_ref,
    read_fp16_output_as_f32, read_int32_output, validate_input_shapes,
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
    Tokens(#[allow(dead_code)] ReusableArray),
    HiddenStates(#[allow(dead_code)] ReusableArray),
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct ProposeBucketSpec {
    pub function: Option<String>,
    pub rows: usize,
}

struct ProposeBucketModel {
    rows: usize,
    width: usize,
    output_kind: OutputKind,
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
    _output: BucketOutput,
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

pub(super) struct LiveCoreMlModels {
    output_kind: OutputKind,
    buckets: Vec<ProposeBucketModel>,
    ingest: Option<Retained<MLModel>>,
}

#[cfg(any(test, feature = "test-support"))]
pub(super) struct MockCoreMlModels {
    pub output_kind: OutputKind,
    pub bucket_rows: Vec<usize>,
    pub ingest_rows: Option<usize>,
    pub canned_output: PredictOutput,
    pub on_predict: Option<Arc<dyn Fn() + Send + Sync>>,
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
    pub(super) fn open(
        path: &Path,
        lanes: usize,
        context: usize,
        bucket_specs: &[ProposeBucketSpec],
        ingest_rows: Option<usize>,
        output_kind: OutputKind,
        profile: &DFlashProfile,
    ) -> Result<(Self, CoreMlExecScratch, Vec<CoreMlLaneState>)> {
        if lanes == 0 || bucket_specs.is_empty() {
            bail!("invalid ANE draft model dimensions");
        }
        let feature_width = profile
            .feature_width()
            .context("invalid DFlash feature width")?;
        let rotary_width = profile.rotary_width;
        autoreleasepool(|_| {
            let mut sorted_specs = bucket_specs.to_vec();
            sorted_specs.sort_by_key(|spec| spec.rows);
            let mut buckets = Vec::with_capacity(sorted_specs.len());
            let mut propose_scratch = Vec::with_capacity(sorted_specs.len());
            for spec in &sorted_specs {
                if context < spec.rows || spec.rows < 2 {
                    bail!("invalid ANE draft bucket rows {}", spec.rows);
                }
                let (bucket_model, bucket_scratch) = open_propose_bucket(
                    path,
                    spec.function.as_deref(),
                    context,
                    spec.rows,
                    output_kind,
                    profile,
                )?;
                buckets.push(bucket_model);
                propose_scratch.push(bucket_scratch);
            }
            let (ingest, ingest_scratch) = match ingest_rows {
                Some(ing_rows) => {
                    let (model, scratch) =
                        open_ingest_function(path, context, ing_rows, feature_width, rotary_width)?;
                    (Some(model), Some(scratch))
                }
                None => (None, None),
            };
            let models = Self::Live(LiveCoreMlModels {
                output_kind,
                buckets,
                ingest,
            });
            let states = (0..lanes).map(|_| models.new_lane_state()).collect();
            let scratch = CoreMlExecScratch {
                propose: propose_scratch,
                ingest: ingest_scratch,
            };
            Ok((models, scratch, states))
        })
    }

    #[cfg(any(test, feature = "test-support"))]
    pub(super) fn from_mock(
        mock: MockCoreMlModels,
        lanes: usize,
    ) -> (Self, CoreMlExecScratch, Vec<CoreMlLaneState>) {
        let models = Self::Mock(mock);
        let states = (0..lanes).map(|_| models.new_lane_state()).collect();
        let scratch = CoreMlExecScratch {
            propose: Vec::new(),
            ingest: None,
        };
        (models, scratch, states)
    }

    pub(super) fn bucket_rows(&self) -> Vec<usize> {
        match self {
            Self::Live(live) => live.buckets.iter().map(|b| b.rows).collect(),
            #[cfg(any(test, feature = "test-support"))]
            Self::Mock(mock) => mock.bucket_rows.clone(),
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
                let state = unsafe { live.buckets[0].model.newState() };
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
                let output_kind = bucket.output_kind;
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
                    match output_kind {
                        OutputKind::Tokens => Ok(PredictOutput::Tokens(read_int32_output(
                            &output,
                            "tokens",
                            &[1, 1, rows - 1],
                            "ANE draft",
                        )?)),
                        OutputKind::HiddenStates => {
                            let out_rows = rows - 1;
                            let mut planar = vec![0.0f32; width * out_rows];
                            read_fp16_output_as_f32(
                                &output,
                                "draft_hidden",
                                &[1, width, 1, out_rows],
                                &mut planar,
                                "ANE draft",
                            )?;
                            let mut row_major = vec![0.0f32; out_rows * width];
                            for c in 0..width {
                                for r in 0..out_rows {
                                    row_major[r * width + c] = planar[c * out_rows + r];
                                }
                            }
                            Ok(PredictOutput::HiddenStates {
                                rows: out_rows,
                                width,
                                data: row_major,
                            })
                        }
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
}

fn open_propose_bucket(
    path: &Path,
    function_name: Option<&str>,
    context: usize,
    rows: usize,
    output_kind: OutputKind,
    profile: &DFlashProfile,
) -> Result<(ProposeBucketModel, ProposeBucketScratch)> {
    let model = load_ane_function(path, function_name, "ANE draft")?;
    validate_shape(&model, context, rows, output_kind, profile)?;
    let feature_width = profile
        .feature_width()
        .context("invalid DFlash feature width")?;
    let anchor_width = profile.width;
    let rotary_width = profile.rotary_width;
    let input_features = ReusableArray::new_fp16(&[1, feature_width, 1, rows], "features")?;
    let input_write = ReusableArray::new_fp16(&[rows, context], "write")?;
    let input_ctx_cos = ReusableArray::new_fp16(&[rows, rotary_width], "ctx_cos")?;
    let input_ctx_sin = ReusableArray::new_fp16(&[rows, rotary_width], "ctx_sin")?;
    let input_anchor = ReusableArray::new_fp16(&[1, anchor_width, 1, 1], "anchor")?;
    let input_q_cos = ReusableArray::new_fp16(&[rows, rotary_width], "q_cos")?;
    let input_q_sin = ReusableArray::new_fp16(&[rows, rotary_width], "q_sin")?;
    let input_mask = ReusableArray::new_fp16(&[rows, context + rows], "mask")?;
    let (bucket_output, options) = match output_kind {
        OutputKind::Tokens => {
            let output_tokens = ReusableArray::new_int32(&[1, 1, rows - 1], "tokens")?;
            let options = build_output_options(&[("tokens", output_tokens.array())]);
            (BucketOutput::Tokens(output_tokens), options)
        }
        OutputKind::HiddenStates => {
            let output_hidden =
                ReusableArray::new_fp16(&[1, anchor_width, 1, rows - 1], "draft_hidden")?;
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

    Ok((
        ProposeBucketModel {
            rows,
            width: anchor_width,
            output_kind,
            model,
        },
        ProposeBucketScratch {
            input_features,
            input_write,
            input_ctx_cos,
            input_ctx_sin,
            input_anchor,
            input_q_cos,
            input_q_sin,
            input_mask,
            _output: bucket_output,
            provider,
            options,
        },
    ))
}

fn open_ingest_function(
    path: &Path,
    context: usize,
    ingest_rows: usize,
    feature_width: usize,
    rotary_width: usize,
) -> Result<(Retained<MLModel>, IngestScratch)> {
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
    Ok((
        model,
        IngestScratch {
            input_features,
            input_write,
            input_ctx_cos,
            input_ctx_sin,
            _output_ack: output_ack,
            provider,
            options,
        },
    ))
}

fn validate_shape(
    model: &MLModel,
    context: usize,
    rows: usize,
    output_kind: OutputKind,
    profile: &DFlashProfile,
) -> Result<()> {
    let feature_width = profile
        .feature_width()
        .context("invalid DFlash feature width")?;
    validate_input_shapes(
        model,
        &[
            ("features", &[1, feature_width, 1, rows]),
            ("write", &[rows, context]),
            ("ctx_cos", &[rows, profile.rotary_width]),
            ("ctx_sin", &[rows, profile.rotary_width]),
            ("anchor", &[1, profile.width, 1, 1]),
            ("q_cos", &[rows, profile.rotary_width]),
            ("q_sin", &[rows, profile.rotary_width]),
            ("mask", &[rows, context + rows]),
        ],
        "ANE draft",
    )?;
    let (out_name, expected_dims): (&str, Vec<usize>) = match output_kind {
        OutputKind::Tokens => ("tokens", vec![1, 1, rows - 1]),
        OutputKind::HiddenStates => ("draft_hidden", vec![1, profile.width, 1, rows - 1]),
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
