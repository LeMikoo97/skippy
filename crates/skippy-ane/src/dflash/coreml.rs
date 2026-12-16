//! Rust bindings for the stateful Core ML draft model.

use std::path::Path;

use anyhow::{Context, Result, anyhow, bail};
use objc2::rc::{Retained, autoreleasepool};
use objc2_core_ml::{MLModel, MLState};

use super::super::profile::DFlashProfile;
use crate::coreml_common::{
    ReusableArray, build_input_provider, load_ane_model, provider_ref, read_int32_output,
    validate_input_shapes,
};

/// The owning DFlash mutex serializes calls, including calls sharing an MLState.
pub(super) struct CoreMlDraft {
    model: Retained<MLModel>,
    states: Vec<Retained<MLState>>,
    context: usize,
    rows: usize,
    feature_width: usize,
    anchor_width: usize,
    rotary_width: usize,
}

impl CoreMlDraft {
    pub(super) fn open(
        path: &Path,
        lanes: usize,
        context: usize,
        rows: usize,
        profile: &DFlashProfile,
    ) -> Result<Self> {
        if lanes == 0 || context < rows || rows < 2 {
            bail!("invalid ANE draft model dimensions");
        }
        autoreleasepool(|_| {
            let model = load_ane_model(path, "ANE draft")?;
            validate_shape(&model, context, rows, profile)?;
            let states = (0..lanes).map(|_| unsafe { model.newState() }).collect();
            Ok(Self {
                model,
                states,
                context,
                rows,
                feature_width: profile
                    .feature_width()
                    .context("invalid DFlash feature width")?,
                anchor_width: profile.width,
                rotary_width: profile.rotary_width,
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
        let context = self.context;
        let feature_width = self.feature_width;
        let anchor_width = self.anchor_width;
        let rotary_width = self.rotary_width;
        autoreleasepool(|_| {
            let inputs = [
                ("features", &[1, feature_width, 1, rows][..], features),
                ("write", &[rows, context], write),
                ("ctx_cos", &[rows, rotary_width], ctx_cos),
                ("ctx_sin", &[rows, rotary_width], ctx_sin),
                ("anchor", &[1, anchor_width, 1, 1], anchor),
                ("q_cos", &[rows, rotary_width], q_cos),
                ("q_sin", &[rows, rotary_width], q_sin),
                ("mask", &[rows, context + rows], mask),
            ];
            let arrays = inputs
                .iter()
                .map(|(name, shape, data)| {
                    let array = ReusableArray::new_fp16(shape, name)?;
                    array.write_fp16_bits(data)?;
                    Ok((*name, array))
                })
                .collect::<Result<Vec<_>>>()?;
            let refs = arrays
                .iter()
                .map(|(name, array)| (*name, array.feature_value()))
                .collect::<Vec<_>>();
            let provider = build_input_provider(&refs, "ANE draft")?;
            let output = unsafe {
                self.model
                    .predictionFromFeatures_usingState_error(provider_ref(&provider), state)
            }
            .map_err(|error| anyhow!("Core ML DFlash prediction failed: {error:?}"))?;
            read_int32_output(&output, "tokens", &[1, 1, rows - 1], "ANE draft")
        })
    }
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
