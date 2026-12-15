//! Native DiffusionGemma decision reads.

use std::ptr;

use anyhow::{Context, Result, anyhow};

use super::{StageModel, SystemOneReadSlot};
use crate::DecisionCancellation;
use crate::error::ensure_ok;
use crate::native_timing::native_call;

impl StageModel {
    /// Scores caller-declared labels at fixed positions in a DiffusionGemma
    /// answer canvas using one zero-self-conditioning diffusion read.
    pub fn system_one_read(
        &self,
        prompt_tokens: &[i32],
        canvas_tokens: &[i32],
        slots: &[SystemOneReadSlot],
    ) -> Result<Vec<Vec<f32>>> {
        self.system_one_read_cancellable(
            prompt_tokens,
            canvas_tokens,
            slots,
            crate::DecisionCancellation::default(),
        )
    }

    pub(crate) fn system_one_read_cancellable(
        &self,
        prompt_tokens: &[i32],
        canvas_tokens: &[i32],
        slots: &[SystemOneReadSlot],
        cancellation: crate::DecisionCancellation<'_>,
    ) -> Result<Vec<Vec<f32>>> {
        if skippy_ffi::try_abi_features()
            .is_none_or(|features| features & skippy_ffi::FEATURE_SYSTEM_ONE == 0)
        {
            return Err(anyhow!("native runtime does not support System One reads"));
        }

        let label_count = slots
            .iter()
            .try_fold(0usize, |count, slot| {
                count.checked_add(slot.label_token_ids.len())
            })
            .context("System One label-token count overflow")?;
        let mut labels = Vec::with_capacity(label_count);
        let mut raw_slots = Vec::with_capacity(slots.len());
        for slot in slots {
            let label_token_offset = labels.len();
            labels.extend_from_slice(&slot.label_token_ids);
            raw_slots.push(skippy_ffi::SystemOneSlot {
                canvas_position: slot.canvas_position,
                label_token_offset,
                label_token_count: slot.label_token_ids.len(),
            });
        }

        let probabilities = read_probabilities(
            self.inner.raw,
            prompt_tokens,
            canvas_tokens,
            &labels,
            &raw_slots,
            cancellation,
        )?;
        let mut offset = 0usize;
        Ok(slots
            .iter()
            .map(|slot| {
                let end = offset + slot.label_token_ids.len();
                let distribution = probabilities[offset..end].to_vec();
                offset = end;
                distribution
            })
            .collect())
    }

    /// Returns the fixed answer-canvas length encoded by a DiffusionGemma model.
    pub fn system_one_canvas_length(&self) -> Result<usize> {
        if skippy_ffi::try_abi_features()
            .is_none_or(|features| features & skippy_ffi::FEATURE_SYSTEM_ONE == 0)
        {
            return Err(anyhow!("native runtime does not support System One reads"));
        }

        let mut canvas_token_count = 0usize;
        let mut error = ptr::null_mut();
        let status = unsafe {
            native_call!(skippy_system_one_canvas_length(
                self.inner.raw,
                &mut canvas_token_count,
                &mut error,
            ))
        };
        ensure_ok(status, error)?;
        if canvas_token_count == 0 {
            return Err(anyhow!(
                "native System One canvas length must be greater than zero"
            ));
        }
        Ok(canvas_token_count)
    }
}

fn read_probabilities(
    model: *mut skippy_ffi::Model,
    prompt_tokens: &[i32],
    canvas_tokens: &[i32],
    labels: &[i32],
    slots: &[skippy_ffi::SystemOneSlot],
    cancellation: DecisionCancellation<'_>,
) -> Result<Vec<f32>> {
    let mut probabilities = vec![0.0_f32; labels.len()];
    let mut output_count = 0usize;
    let mut error = ptr::null_mut();
    let enabled = cancellation.is_enabled();
    let cancellable = skippy_ffi::skippy_system_one_read_cancellable_fn();
    // The native side reads a NULL abort callback as "never cancelled", so the
    // cancellable entry point also serves reads without a probe; the legacy
    // entry point remains for runtimes that do not export it.
    // SAFETY: the request buffers, model and cancellation probe are live
    // throughout the synchronized native call.
    let status = unsafe {
        if let Some(read) = cancellable {
            crate::native_timing::timed("skippy_system_one_read_cancellable", || {
                read(
                    model,
                    prompt_tokens.as_ptr(),
                    prompt_tokens.len(),
                    canvas_tokens.as_ptr(),
                    canvas_tokens.len(),
                    labels.as_ptr(),
                    labels.len(),
                    slots.as_ptr(),
                    slots.len(),
                    probabilities.as_mut_ptr(),
                    probabilities.len(),
                    &mut output_count,
                    if enabled {
                        Some(crate::DecisionCancellation::native_cancelled)
                    } else {
                        None
                    },
                    if enabled {
                        cancellation.native_user_data()
                    } else {
                        ptr::null_mut()
                    },
                    &mut error,
                )
            })
        } else {
            native_call!(skippy_system_one_read(
                model,
                prompt_tokens.as_ptr(),
                prompt_tokens.len(),
                canvas_tokens.as_ptr(),
                canvas_tokens.len(),
                labels.as_ptr(),
                labels.len(),
                slots.as_ptr(),
                slots.len(),
                probabilities.as_mut_ptr(),
                probabilities.len(),
                &mut output_count,
                &mut error,
            ))
        }
    };
    ensure_ok(status, error)?;
    if output_count != probabilities.len() {
        return Err(anyhow!(
            "native System One read returned {output_count} probabilities for {} labels",
            probabilities.len()
        ));
    }
    Ok(probabilities)
}
