//! Core ML weight-blob packing for Laya ModernBERT encoder and head transformer layers.

use std::path::Path;

use anyhow::Result;

use crate::WeightQuant;
use crate::mil_common::{BlobF16Ref, BlobWeightRef, BlobWeights};

use super::gguf::LayaGguf;

pub(super) struct LayaEncoderBlobLayer {
    pub(super) attn_norm: Option<BlobF16Ref>,
    pub(super) attn_qkv: BlobWeightRef,
    pub(super) attn_output: BlobWeightRef,
    pub(super) ffn_norm: BlobF16Ref,
    pub(super) ffn_up: BlobWeightRef,
    pub(super) ffn_down: BlobWeightRef,
}

pub(super) struct LayaHeadBlobLayer {
    pub(super) attn_norm_w: BlobF16Ref,
    pub(super) attn_norm_b: BlobF16Ref,
    pub(super) attn_qkv_w: BlobWeightRef,
    pub(super) attn_qkv_b: BlobF16Ref,
    pub(super) attn_output_w: BlobWeightRef,
    pub(super) attn_output_b: BlobF16Ref,
    pub(super) ffn_norm_w: BlobF16Ref,
    pub(super) ffn_norm_b: BlobF16Ref,
    pub(super) ffn_up_w: BlobWeightRef,
    pub(super) ffn_up_b: BlobF16Ref,
    pub(super) ffn_down_w: BlobWeightRef,
    pub(super) ffn_down_b: BlobF16Ref,
}

/// All Core ML constant weights written once into `weight.bin` and shared across sequence buckets.
pub(super) struct LayaBlobWeights {
    pub(super) token_embd_norm: Option<BlobF16Ref>,
    pub(super) output_norm: Option<BlobF16Ref>,
    pub(super) encoder_layers: Vec<LayaEncoderBlobLayer>,
    pub(super) head_layers: Vec<LayaHeadBlobLayer>,
}

impl LayaBlobWeights {
    pub(super) fn write_from_gguf(
        gguf: &LayaGguf,
        weight_path: &Path,
        quant: WeightQuant,
    ) -> Result<Self> {
        let p = &gguf.profile;
        let c = p.n_embd;
        let c64 = c as i64;
        let mut blob = BlobWeights::create(weight_path)?;

        let token_embd_norm = if p.has_token_embd_norm {
            let vals = gguf.tensor_f32("token_embd_norm.weight", &[c])?;
            Some(blob.write_f16_tensor("token_embd_norm.weight", &vals, &[c64])?)
        } else {
            None
        };
        let output_norm = if p.has_output_norm {
            let vals = gguf.tensor_f32("output_norm.weight", &[c])?;
            Some(blob.write_f16_tensor("output_norm.weight", &vals, &[c64])?)
        } else {
            None
        };

        let mut encoder_layers = Vec::with_capacity(p.n_layer);
        for il in 0..p.n_layer {
            let attn_norm = if il > 0 {
                let name = format!("blk.{il}.attn_norm.weight");
                let vals = gguf.tensor_f32(&name, &[c])?;
                Some(blob.write_f16_tensor(&name, &vals, &[c64])?)
            } else {
                None
            };
            let qkv_name = format!("blk.{il}.attn_qkv.weight");
            let qkv_vals = gguf.tensor_f32(&qkv_name, &[3 * c, c])?;
            let attn_qkv = blob.write_matrix(&qkv_name, 3 * c, c, &qkv_vals, quant)?;

            let out_name = format!("blk.{il}.attn_output.weight");
            let out_vals = gguf.tensor_f32(&out_name, &[c, c])?;
            let attn_output = blob.write_matrix(&out_name, c, c, &out_vals, quant)?;

            let fn_name = format!("blk.{il}.ffn_norm.weight");
            let fn_vals = gguf.tensor_f32(&fn_name, &[c])?;
            let ffn_norm = blob.write_f16_tensor(&fn_name, &fn_vals, &[c64])?;

            let up_name = format!("blk.{il}.ffn_up.weight");
            let up_vals = gguf.tensor_f32(&up_name, &[2 * p.n_ff, c])?;
            let ffn_up = blob.write_matrix(&up_name, 2 * p.n_ff, c, &up_vals, quant)?;

            let down_name = format!("blk.{il}.ffn_down.weight");
            let down_vals = gguf.tensor_f32(&down_name, &[c, p.n_ff])?;
            let ffn_down = blob.write_matrix(&down_name, c, p.n_ff, &down_vals, quant)?;

            encoder_layers.push(LayaEncoderBlobLayer {
                attn_norm,
                attn_qkv,
                attn_output,
                ffn_norm,
                ffn_up,
                ffn_down,
            });
        }

        let mut head_layers = Vec::with_capacity(p.n_head_layers);
        for il in 0..p.n_head_layers {
            let aw_name = format!("head.{il}.attn_norm.weight");
            let ab_name = format!("head.{il}.attn_norm.bias");
            let attn_norm_w =
                blob.write_f16_tensor(&aw_name, &gguf.tensor_f32(&aw_name, &[c])?, &[c64])?;
            let attn_norm_b =
                blob.write_f16_tensor(&ab_name, &gguf.tensor_f32(&ab_name, &[c])?, &[c64])?;

            let qkv_w_name = format!("head.{il}.attn_qkv.weight");
            let qkv_b_name = format!("head.{il}.attn_qkv.bias");
            let attn_qkv_w = blob.write_matrix(
                &qkv_w_name,
                3 * c,
                c,
                &gguf.tensor_f32(&qkv_w_name, &[3 * c, c])?,
                quant,
            )?;
            let attn_qkv_b = blob.write_f16_tensor(
                &qkv_b_name,
                &gguf.tensor_f32(&qkv_b_name, &[3 * c])?,
                &[1, (3 * c) as i64, 1, 1],
            )?;

            let out_w_name = format!("head.{il}.attn_output.weight");
            let out_b_name = format!("head.{il}.attn_output.bias");
            let attn_output_w = blob.write_matrix(
                &out_w_name,
                c,
                c,
                &gguf.tensor_f32(&out_w_name, &[c, c])?,
                quant,
            )?;
            let attn_output_b = blob.write_f16_tensor(
                &out_b_name,
                &gguf.tensor_f32(&out_b_name, &[c])?,
                &[1, c64, 1, 1],
            )?;

            let fw_name = format!("head.{il}.ffn_norm.weight");
            let fb_name = format!("head.{il}.ffn_norm.bias");
            let ffn_norm_w =
                blob.write_f16_tensor(&fw_name, &gguf.tensor_f32(&fw_name, &[c])?, &[c64])?;
            let ffn_norm_b =
                blob.write_f16_tensor(&fb_name, &gguf.tensor_f32(&fb_name, &[c])?, &[c64])?;

            let up_w_name = format!("head.{il}.ffn_up.weight");
            let up_b_name = format!("head.{il}.ffn_up.bias");
            let ffn_up_w = blob.write_matrix(
                &up_w_name,
                4 * c,
                c,
                &gguf.tensor_f32(&up_w_name, &[4 * c, c])?,
                quant,
            )?;
            let ffn_up_b = blob.write_f16_tensor(
                &up_b_name,
                &gguf.tensor_f32(&up_b_name, &[4 * c])?,
                &[1, (4 * c) as i64, 1, 1],
            )?;

            let down_w_name = format!("head.{il}.ffn_down.weight");
            let down_b_name = format!("head.{il}.ffn_down.bias");
            let ffn_down_w = blob.write_matrix(
                &down_w_name,
                c,
                4 * c,
                &gguf.tensor_f32(&down_w_name, &[c, 4 * c])?,
                quant,
            )?;
            let ffn_down_b = blob.write_f16_tensor(
                &down_b_name,
                &gguf.tensor_f32(&down_b_name, &[c])?,
                &[1, c64, 1, 1],
            )?;

            head_layers.push(LayaHeadBlobLayer {
                attn_norm_w,
                attn_norm_b,
                attn_qkv_w,
                attn_qkv_b,
                attn_output_w,
                attn_output_b,
                ffn_norm_w,
                ffn_norm_b,
                ffn_up_w,
                ffn_up_b,
                ffn_down_w,
                ffn_down_b,
            });
        }

        blob.finish()?;
        Ok(Self {
            token_embd_norm,
            output_norm,
            encoder_layers,
            head_layers,
        })
    }
}
