//! Core ML model loading, shape validation, and reusable buffer IO for Laya.

use std::path::Path;

use anyhow::{Context, Result, bail};
use objc2::rc::{Retained, autoreleasepool};
use objc2_core_ml::{MLDictionaryFeatureProvider, MLModel, MLPredictionOptions};
use objc2_foundation::NSString;

use crate::coreml_common::{
    ReusableArray, build_input_provider, build_output_options, load_ane_function, provider_ref,
    read_fp16_output_as_f32, validate_input_shapes,
};

use super::gguf::LayaProfile;

#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct BucketDescriptor {
    pub(super) function_name: Option<String>,
    pub(super) seq_len: usize,
}

struct LayaBucket {
    seq_len: usize,
    model: Retained<MLModel>,
    input_embeds: ReusableArray,
    input_type_emb: ReusableArray,
    input_cos: ReusableArray,
    input_sin: ReusableArray,
    input_mask: ReusableArray,
    input_mask_swa: Option<ReusableArray>,
    input_cos_swa: Option<ReusableArray>,
    input_sin_swa: Option<ReusableArray>,
    _output_hidden: ReusableArray,
    provider: Retained<MLDictionaryFeatureProvider>,
    options: Retained<MLPredictionOptions>,
}

pub(super) struct CoreMlLaya {
    buckets: Vec<LayaBucket>,
    n_embd: usize,
}

impl CoreMlLaya {
    pub(super) fn open(
        path: &Path,
        descriptors: &[BucketDescriptor],
        profile: &LayaProfile,
    ) -> Result<Self> {
        if descriptors.is_empty() {
            bail!("ANE Laya package defines no sequence buckets");
        }
        let mut sorted = descriptors.to_vec();
        sorted.sort_by_key(|b| b.seq_len);
        let mut buckets = Vec::with_capacity(sorted.len());
        for desc in &sorted {
            buckets.push(open_bucket(
                path,
                desc.function_name.as_deref(),
                desc.seq_len,
                profile,
            )?);
        }
        Ok(Self {
            buckets,
            n_embd: profile.n_embd,
        })
    }

    pub(super) fn bucket_seq_lens(&self) -> Vec<usize> {
        self.buckets.iter().map(|b| b.seq_len).collect()
    }

    pub(super) fn max_seq_len(&self) -> usize {
        self.buckets.last().map_or(0, |b| b.seq_len)
    }

    pub(super) fn bucket_index_for(&self, seq_len: usize) -> Result<usize> {
        self.buckets
            .iter()
            .position(|b| b.seq_len >= seq_len)
            .with_context(|| {
                format!(
                    "Laya sequence length {seq_len} exceeds compiled max bucket {}",
                    self.max_seq_len()
                )
            })
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn predict_bucket(
        &mut self,
        bucket_index: usize,
        embeds: &[u16],
        type_emb: &[u16],
        cos: &[u16],
        sin: &[u16],
        mask: &[u16],
        mask_swa: Option<&[u16]>,
        rope_swa: Option<(&[u16], &[u16])>,
        dst_hidden_planar: &mut [f32],
    ) -> Result<()> {
        let bucket = self
            .buckets
            .get_mut(bucket_index)
            .context("ANE Laya bucket index is invalid")?;
        let s = bucket.seq_len;
        let expected_out = self.n_embd * s;
        if dst_hidden_planar.len() != expected_out {
            bail!(
                "Laya output buffer length {} != expected {expected_out}",
                dst_hidden_planar.len()
            );
        }
        autoreleasepool(|_| {
            bucket.input_embeds.write_fp16_bits(embeds)?;
            bucket.input_type_emb.write_fp16_bits(type_emb)?;
            bucket.input_cos.write_fp16_bits(cos)?;
            bucket.input_sin.write_fp16_bits(sin)?;
            bucket.input_mask.write_fp16_bits(mask)?;
            if let Some(arr) = &bucket.input_mask_swa {
                let data = mask_swa.context("missing SWA attention mask for SWA model")?;
                arr.write_fp16_bits(data)?;
            }
            if let (Some(cos_arr), Some(sin_arr)) = (&bucket.input_cos_swa, &bucket.input_sin_swa) {
                let (c_swa, s_swa) = rope_swa.context("missing SWA RoPE tables for SWA model")?;
                cos_arr.write_fp16_bits(c_swa)?;
                sin_arr.write_fp16_bits(s_swa)?;
            }
            let output = unsafe {
                bucket.model.predictionFromFeatures_options_error(
                    provider_ref(&bucket.provider),
                    &bucket.options,
                )
            }
            .map_err(|err| anyhow::anyhow!("Core ML Laya prediction failed: {err:?}"))?;
            read_fp16_output_as_f32(
                &output,
                "hidden",
                &[1, self.n_embd, 1, s],
                dst_hidden_planar,
                "ANE Laya",
            )
        })
    }
}

fn open_bucket(
    path: &Path,
    function_name: Option<&str>,
    seq_len: usize,
    profile: &LayaProfile,
) -> Result<LayaBucket> {
    let model = load_ane_function(path, function_name, "ANE Laya")?;
    validate_bucket_shape(&model, seq_len, profile)?;

    let c = profile.n_embd;
    let d = profile.n_embd_head;
    let input_embeds = ReusableArray::new_fp16(&[1, c, 1, seq_len], "embeds")?;
    let input_type_emb = ReusableArray::new_fp16(&[1, c, 1, 1], "type_emb")?;
    let input_cos = ReusableArray::new_fp16(&[seq_len, d], "cos")?;
    let input_sin = ReusableArray::new_fp16(&[seq_len, d], "sin")?;
    let input_mask = ReusableArray::new_fp16(&[seq_len, seq_len], "mask")?;

    let input_mask_swa = if profile.uses_swa() {
        Some(ReusableArray::new_fp16(&[seq_len, seq_len], "mask_swa")?)
    } else {
        None
    };
    let (input_cos_swa, input_sin_swa) = if profile.has_distinct_swa_rope() {
        (
            Some(ReusableArray::new_fp16(&[seq_len, d], "cos_swa")?),
            Some(ReusableArray::new_fp16(&[seq_len, d], "sin_swa")?),
        )
    } else {
        (None, None)
    };

    let output_hidden = ReusableArray::new_fp16(&[1, c, 1, seq_len], "hidden")?;
    let options = build_output_options(&[("hidden", output_hidden.array())]);

    let mut entries = vec![
        ("embeds", input_embeds.feature_value()),
        ("type_emb", input_type_emb.feature_value()),
        ("cos", input_cos.feature_value()),
        ("sin", input_sin.feature_value()),
        ("mask", input_mask.feature_value()),
    ];
    if let Some(arr) = &input_mask_swa {
        entries.push(("mask_swa", arr.feature_value()));
    }
    if let (Some(cos_arr), Some(sin_arr)) = (&input_cos_swa, &input_sin_swa) {
        entries.push(("cos_swa", cos_arr.feature_value()));
        entries.push(("sin_swa", sin_arr.feature_value()));
    }
    let provider = build_input_provider(&entries, "ANE Laya")?;

    Ok(LayaBucket {
        seq_len,
        model,
        input_embeds,
        input_type_emb,
        input_cos,
        input_sin,
        input_mask,
        input_mask_swa,
        input_cos_swa,
        input_sin_swa,
        _output_hidden: output_hidden,
        provider,
        options,
    })
}

fn validate_bucket_shape(model: &MLModel, seq_len: usize, profile: &LayaProfile) -> Result<()> {
    let c = profile.n_embd;
    let d = profile.n_embd_head;
    let mut expected: Vec<(&str, Vec<usize>)> = vec![
        ("embeds", vec![1, c, 1, seq_len]),
        ("type_emb", vec![1, c, 1, 1]),
        ("cos", vec![seq_len, d]),
        ("sin", vec![seq_len, d]),
        ("mask", vec![seq_len, seq_len]),
    ];
    if profile.uses_swa() {
        expected.push(("mask_swa", vec![seq_len, seq_len]));
        if profile.has_distinct_swa_rope() {
            expected.push(("cos_swa", vec![seq_len, d]));
            expected.push(("sin_swa", vec![seq_len, d]));
        }
    }
    let expected_refs: Vec<(&str, &[usize])> =
        expected.iter().map(|(n, s)| (*n, s.as_slice())).collect();
    validate_input_shapes(model, &expected_refs, "ANE Laya")?;

    let description = unsafe { model.modelDescription() };
    let outputs = unsafe { description.outputDescriptionsByName() };
    let feature = outputs
        .objectForKey(&NSString::from_str("hidden"))
        .context("ANE Laya lacks hidden output")?;
    let constraint = unsafe { feature.multiArrayConstraint() }
        .context("ANE Laya hidden output is not an array")?;
    let shape = unsafe { constraint.shape() };
    let expected_out = [1usize, c, 1, seq_len];
    if shape.len() != expected_out.len()
        || expected_out
            .iter()
            .enumerate()
            .any(|(i, &dim)| shape.objectAtIndex(i).unsignedIntegerValue() != dim)
    {
        bail!("ANE Laya hidden output shape does not match bucket {seq_len}");
    }
    Ok(())
}
