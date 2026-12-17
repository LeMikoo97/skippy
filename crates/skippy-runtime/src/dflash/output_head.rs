//! Target-model output-head projection owned by [`StageModelInner`].

use std::num::NonZeroUsize;
use std::ptr::{self, NonNull};
use std::sync::Mutex;

use anyhow::{Context, Result, bail};
use skippy_ffi::Opaque;
use skippy_ffi::bindings::skippy::llama_context;

use crate::native::StageModelInner;

/// Projects target hidden states `[rows, hidden_width]` through the target
/// model's output head and returns the argmax token ID per row.
pub trait TargetOutputHeadProjector: Send + Sync {
    fn hidden_width(&self) -> NonZeroUsize;
    fn vocabulary_size(&self) -> NonZeroUsize;
    fn project_argmax_into(
        &self,
        hidden: &[f32],
        rows: NonZeroUsize,
        out_tokens: &mut [i32],
    ) -> Result<()>;
}

struct NativeHeadHandle {
    raw: NonNull<skippy_ffi::OutputHeadProjector>,
    free_fn: skippy_ffi::SkippyOutputHeadProjectorFreeFn,
    argmax_fn: skippy_ffi::SkippyOutputHeadProjectorArgmaxFn,
}

// SAFETY: Access to `raw` is serialized by `NativeOutputHeadProjector`'s
// `Mutex`, and `StageModelInner::drop` clears `output_head_projector` strictly
// before `skippy_model_free` releases the target model.
unsafe impl Send for NativeHeadHandle {}

impl NativeHeadHandle {
    fn try_open(target_ctx: *const llama_context) -> Result<Option<Self>> {
        let (Some(create_fn), Some(free_fn), Some(argmax_fn)) = (
            skippy_ffi::skippy_output_head_projector_create_fn(),
            skippy_ffi::skippy_output_head_projector_free_fn(),
            skippy_ffi::skippy_output_head_projector_argmax_fn(),
        ) else {
            return Ok(None);
        };
        let mut raw = ptr::null_mut();
        let mut error = ptr::null_mut();
        let status = unsafe { (create_fn)(target_ctx, &mut raw, &mut error) };
        if status == skippy_ffi::Status::Unsupported {
            crate::error::free_error(error);
            return Ok(None);
        }
        crate::error::ensure_ok(status, error)?;
        let raw =
            NonNull::new(raw).context("native runtime created a null output head projector")?;
        Ok(Some(Self {
            raw,
            free_fn,
            argmax_fn,
        }))
    }

    fn project_argmax_into(
        &mut self,
        hidden: &[f32],
        rows: NonZeroUsize,
        hidden_width: NonZeroUsize,
        out_tokens: &mut [i32],
    ) -> Result<()> {
        let mut error = ptr::null_mut();
        let status = unsafe {
            (self.argmax_fn)(
                self.raw.as_ptr(),
                hidden.as_ptr(),
                rows.get(),
                hidden_width.get(),
                out_tokens.as_mut_ptr(),
                out_tokens.len(),
                &mut error,
            )
        };
        crate::error::ensure_ok(status, error)
    }
}

impl Drop for NativeHeadHandle {
    fn drop(&mut self) {
        unsafe { (self.free_fn)(self.raw.as_ptr()) };
    }
}

pub(crate) struct NativeOutputHeadProjector {
    handle: Mutex<NativeHeadHandle>,
    hidden_width: NonZeroUsize,
    vocabulary_size: NonZeroUsize,
}

impl NativeOutputHeadProjector {
    pub(crate) fn try_open(
        target_ctx: *const llama_context,
        hidden_width: NonZeroUsize,
        vocabulary_size: NonZeroUsize,
    ) -> Result<Option<Self>> {
        let Some(handle) = NativeHeadHandle::try_open(target_ctx)? else {
            return Ok(None);
        };
        Ok(Some(Self {
            handle: Mutex::new(handle),
            hidden_width,
            vocabulary_size,
        }))
    }

    pub(crate) fn try_open_for_target_ctx(target_ctx: *mut Opaque) -> Result<Option<Self>> {
        if target_ctx.is_null() {
            bail!("target context is null");
        }
        let Some(api) = skippy_ffi::llama_draft::llama_draft_api() else {
            return Ok(None);
        };
        let target_model = unsafe { (api.get_model)(target_ctx) };
        if target_model.is_null() {
            bail!("target context has no model");
        }
        let n_embd =
            super::positive_usize(unsafe { (api.model_n_embd)(target_model) }, "target n_embd")?;
        let target_vocab = unsafe { (api.model_get_vocab)(target_model) };
        if target_vocab.is_null() {
            bail!("target model has no vocabulary");
        }
        let n_vocab = super::positive_usize(
            unsafe { (api.vocab_n_tokens)(target_vocab) },
            "target vocab",
        )?;
        let hidden_width =
            NonZeroUsize::new(n_embd).context("target hidden width must be non-zero")?;
        let vocabulary_size =
            NonZeroUsize::new(n_vocab).context("target vocabulary size must be non-zero")?;
        Self::try_open(target_ctx.cast(), hidden_width, vocabulary_size)
    }

    pub(crate) fn project_argmax_batch(
        &self,
        hidden: &[f32],
        rows: usize,
        width: usize,
    ) -> Result<Vec<i32>> {
        if width != self.hidden_width.get() {
            bail!(
                "output head width {width} != target width {}",
                self.hidden_width
            );
        }
        let Some(rows_nz) = NonZeroUsize::new(rows) else {
            if !hidden.is_empty() {
                bail!("output head hidden buffer length {} != 0", hidden.len());
            }
            return Ok(Vec::new());
        };
        let mut tokens = vec![0_i32; rows];
        self.project_argmax_into(hidden, rows_nz, &mut tokens)?;
        Ok(tokens)
    }
}

impl TargetOutputHeadProjector for NativeOutputHeadProjector {
    fn hidden_width(&self) -> NonZeroUsize {
        self.hidden_width
    }

    fn vocabulary_size(&self) -> NonZeroUsize {
        self.vocabulary_size
    }

    fn project_argmax_into(
        &self,
        hidden: &[f32],
        rows: NonZeroUsize,
        out_tokens: &mut [i32],
    ) -> Result<()> {
        let expected_hidden = rows
            .get()
            .checked_mul(self.hidden_width.get())
            .context("output head hidden buffer overflow")?;
        if hidden.len() != expected_hidden {
            bail!(
                "output head hidden buffer length {} != {}",
                hidden.len(),
                expected_hidden
            );
        }
        if out_tokens.len() < rows.get() {
            bail!(
                "output head token buffer length {} < {}",
                out_tokens.len(),
                rows
            );
        }
        let mut handle = self
            .handle
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        handle.project_argmax_into(hidden, rows, self.hidden_width, out_tokens)
    }
}

impl StageModelInner {
    pub(crate) fn ensure_output_head_projector_with_ctx(
        &self,
        target_ctx: *mut Opaque,
    ) -> Result<bool> {
        let mut guard = self
            .output_head_projector
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if guard.is_some() {
            return Ok(true);
        }
        *guard = NativeOutputHeadProjector::try_open_for_target_ctx(target_ctx)?;
        Ok(guard.is_some())
    }

    pub(crate) fn has_output_head_projector(&self) -> bool {
        self.output_head_projector
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .is_some()
    }

    pub(crate) fn project_output_head_into(
        &self,
        hidden: &[f32],
        rows: NonZeroUsize,
        width: NonZeroUsize,
        out_tokens: &mut [i32],
    ) -> Result<()> {
        let guard = self
            .output_head_projector
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let projector = guard
            .as_ref()
            .context("no native output-head projector attached for batched DFlash projection")?;
        if width != projector.hidden_width() {
            bail!(
                "output head width {width} != target width {}",
                projector.hidden_width()
            );
        }
        projector.project_argmax_into(hidden, rows, out_tokens)
    }

    pub(crate) fn project_output_head_batch(
        &self,
        hidden: &[f32],
        rows: usize,
        width: usize,
    ) -> Result<Vec<i32>> {
        let guard = self
            .output_head_projector
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let projector = guard
            .as_ref()
            .context("no native output-head projector attached for batched DFlash projection")?;
        projector.project_argmax_batch(hidden, rows, width)
    }
}
