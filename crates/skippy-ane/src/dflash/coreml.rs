//! Rust bindings for the stateful Core ML draft model.

use std::path::Path;

use anyhow::{Context, Result, anyhow, bail};
use objc2::rc::{Retained, autoreleasepool};
use objc2_core_ml::{MLDictionaryFeatureProvider, MLModel, MLPredictionOptions, MLState};

use super::super::profile::DFlashProfile;
use crate::coreml_common::{
    ReusableArray, build_input_provider, build_output_options, load_ane_function, provider_ref,
    read_int32_output, validate_input_shapes,
};

struct CoreMlIngest {
    model: Retained<MLModel>,
    input_features: ReusableArray,
    input_write: ReusableArray,
    input_ctx_cos: ReusableArray,
    input_ctx_sin: ReusableArray,
    _output_ack: ReusableArray,
    provider: Retained<MLDictionaryFeatureProvider>,
    options: Retained<MLPredictionOptions>,
}

/// The owning DFlash mutex serializes calls, including calls sharing an MLState.
pub(super) struct CoreMlDraft {
    model: Retained<MLModel>,
    ingest: Option<CoreMlIngest>,
    states: Vec<Retained<MLState>>,
    input_features: ReusableArray,
    input_write: ReusableArray,
    input_ctx_cos: ReusableArray,
    input_ctx_sin: ReusableArray,
    input_anchor: ReusableArray,
    input_q_cos: ReusableArray,
    input_q_sin: ReusableArray,
    input_mask: ReusableArray,
    _output_tokens: ReusableArray,
    provider: Retained<MLDictionaryFeatureProvider>,
    options: Retained<MLPredictionOptions>,
    rows: usize,
}

impl CoreMlDraft {
    pub(super) fn open(
        path: &Path,
        lanes: usize,
        context: usize,
        rows: usize,
        ingest_rows: Option<usize>,
        profile: &DFlashProfile,
    ) -> Result<Self> {
        if lanes == 0 || context < rows || rows < 2 {
            bail!("invalid ANE draft model dimensions");
        }
        autoreleasepool(|_| {
            let model = load_ane_function(path, None, "ANE draft")?;
            validate_shape(&model, context, rows, profile)?;
            let feature_width = profile
                .feature_width()
                .context("invalid DFlash feature width")?;
            let anchor_width = profile.width;
            let rotary_width = profile.rotary_width;
            let states = (0..lanes).map(|_| unsafe { model.newState() }).collect();
            let input_features = ReusableArray::new_fp16(&[1, feature_width, 1, rows], "features")?;
            let input_write = ReusableArray::new_fp16(&[rows, context], "write")?;
            let input_ctx_cos = ReusableArray::new_fp16(&[rows, rotary_width], "ctx_cos")?;
            let input_ctx_sin = ReusableArray::new_fp16(&[rows, rotary_width], "ctx_sin")?;
            let input_anchor = ReusableArray::new_fp16(&[1, anchor_width, 1, 1], "anchor")?;
            let input_q_cos = ReusableArray::new_fp16(&[rows, rotary_width], "q_cos")?;
            let input_q_sin = ReusableArray::new_fp16(&[rows, rotary_width], "q_sin")?;
            let input_mask = ReusableArray::new_fp16(&[rows, context + rows], "mask")?;
            let output_tokens = ReusableArray::new_int32(&[1, 1, rows - 1], "tokens")?;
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
            let options = build_output_options(&[("tokens", output_tokens.array())]);
            let ingest = ingest_rows
                .map(|ing_rows| {
                    open_ingest_function(path, context, ing_rows, feature_width, rotary_width)
                })
                .transpose()?;
            Ok(Self {
                model,
                ingest,
                states,
                input_features,
                input_write,
                input_ctx_cos,
                input_ctx_sin,
                input_anchor,
                input_q_cos,
                input_q_sin,
                input_mask,
                _output_tokens: output_tokens,
                provider,
                options,
                rows,
            })
        })
    }

    pub(super) fn reset(&mut self, lane: usize) -> Result<()> {
        let state = self
            .states
            .get_mut(lane)
            .context("ANE draft lane is invalid")?;
        *state = unsafe { self.model.newState() };
        Ok(())
    }

    pub(super) fn predict_ingest(
        &mut self,
        lane: usize,
        features: &[u16],
        write: &[u16],
        ctx_cos: &[u16],
        ctx_sin: &[u16],
    ) -> Result<()> {
        let state = self.states.get(lane).context("ANE draft lane is invalid")?;
        let ingest = self
            .ingest
            .as_mut()
            .context("ANE draft package does not contain an ingest function")?;
        autoreleasepool(|_| {
            ingest.input_features.write_fp16_bits(features)?;
            ingest.input_write.write_fp16_bits(write)?;
            ingest.input_ctx_cos.write_fp16_bits(ctx_cos)?;
            ingest.input_ctx_sin.write_fp16_bits(ctx_sin)?;
            let _ = unsafe {
                ingest
                    .model
                    .predictionFromFeatures_usingState_options_error(
                        provider_ref(&ingest.provider),
                        state,
                        &ingest.options,
                    )
            }
            .map_err(|error| anyhow!("Core ML DFlash ingest prediction failed: {error:?}"))?;
            Ok(())
        })
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "Core ML's fixed model inputs form the ABI"
    )]
    pub(super) fn predict(
        &mut self,
        lane: usize,
        features: &[u16],
        write: &[u16],
        ctx_cos: &[u16],
        ctx_sin: &[u16],
        anchor: &[u16],
        q_cos: &[u16],
        q_sin: &[u16],
        mask: &[u16],
    ) -> Result<Vec<i32>> {
        let state = self.states.get(lane).context("ANE draft lane is invalid")?;
        let rows = self.rows;
        autoreleasepool(|_| {
            self.input_features.write_fp16_bits(features)?;
            self.input_write.write_fp16_bits(write)?;
            self.input_ctx_cos.write_fp16_bits(ctx_cos)?;
            self.input_ctx_sin.write_fp16_bits(ctx_sin)?;
            self.input_anchor.write_fp16_bits(anchor)?;
            self.input_q_cos.write_fp16_bits(q_cos)?;
            self.input_q_sin.write_fp16_bits(q_sin)?;
            self.input_mask.write_fp16_bits(mask)?;
            let output = unsafe {
                self.model.predictionFromFeatures_usingState_options_error(
                    provider_ref(&self.provider),
                    state,
                    &self.options,
                )
            }
            .map_err(|error| anyhow!("Core ML DFlash prediction failed: {error:?}"))?;
            read_int32_output(&output, "tokens", &[1, 1, rows - 1], "ANE draft")
        })
    }
}

fn open_ingest_function(
    path: &Path,
    context: usize,
    ingest_rows: usize,
    feature_width: usize,
    rotary_width: usize,
) -> Result<CoreMlIngest> {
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
    Ok(CoreMlIngest {
        model,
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
    rows: usize,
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
    )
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
