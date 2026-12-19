//! Target-model output-head projection owned by [`StageModelInner`].

use std::fmt;
use std::num::NonZeroUsize;
use std::ptr::{self, NonNull};

use anyhow::{Context, Result, bail};
use skippy_ffi::Opaque;
use skippy_ffi::bindings::skippy::llama_context;

use crate::native::StageModelInner;

/// Validated vocabulary token identifier matching llama.cpp's `llama_token` ABI.
#[repr(transparent)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Default)]
pub struct TokenId(i32);

impl TokenId {
    pub const fn new(raw: i32) -> Self {
        Self(raw)
    }

    pub const fn as_raw(self) -> i32 {
        self.0
    }

    pub fn is_valid_for_vocab(self, vocabulary: NonZeroUsize) -> bool {
        self.0 >= 0 && (self.0 as usize) < vocabulary.get()
    }
}

impl fmt::Display for TokenId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.0.fmt(f)
    }
}

/// Borrowed row-major `[rows, width]` hidden-state matrix with checked length.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HiddenMatrixView<'a> {
    data: &'a [f32],
    rows: NonZeroUsize,
    width: NonZeroUsize,
}

impl<'a> HiddenMatrixView<'a> {
    /// Constructs a checked view, verifying `data.len() == rows * width`.
    pub fn new(data: &'a [f32], rows: NonZeroUsize, width: NonZeroUsize) -> Result<Self> {
        let expected = rows
            .get()
            .checked_mul(width.get())
            .context("hidden matrix dimensions overflow")?;
        if data.len() != expected {
            bail!(
                "hidden matrix length {} does not match {}x{}",
                data.len(),
                rows.get(),
                width.get()
            );
        }
        Ok(Self { data, rows, width })
    }

    pub(super) const fn new_unchecked(
        data: &'a [f32],
        rows: NonZeroUsize,
        width: NonZeroUsize,
    ) -> Self {
        Self { data, rows, width }
    }

    pub const fn rows(&self) -> NonZeroUsize {
        self.rows
    }

    pub const fn width(&self) -> NonZeroUsize {
        self.width
    }

    pub const fn as_slice(&self) -> &'a [f32] {
        self.data
    }
}

/// Projects target hidden states `[rows, hidden_width]` through the target
/// model's output head and returns the argmax token ID per row.
pub trait TargetOutputHeadProjector: Send + Sync {
    fn hidden_width(&self) -> NonZeroUsize;
    fn vocabulary_size(&self) -> NonZeroUsize;
    fn project_argmax_into(
        &self,
        hidden: HiddenMatrixView<'_>,
        out_tokens: &mut [TokenId],
    ) -> Result<()>;
}

struct NativeHeadHandle {
    raw: NonNull<skippy_ffi::OutputHeadProjector>,
    free_fn: skippy_ffi::SkippyOutputHeadProjectorFreeFn,
    argmax_fn: skippy_ffi::SkippyOutputHeadProjectorArgmaxFn,
}

// SAFETY: `skippy_output_head_projector_argmax` reads only immutable dimensions
// (`n_embd`, `n_vocab`) before locking `projector->mutex` around all mutable
// C++ projector state (`graph_cache`, `active_graph`, `backend`, `gallocr`,
// `host_logits`). `StageModelInner::drop` frees `output_head_projector` via
// `OnceLock::take` strictly before `skippy_model_free` releases the target
// model.
unsafe impl Send for NativeHeadHandle {}
unsafe impl Sync for NativeHeadHandle {}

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
        &self,
        hidden: HiddenMatrixView<'_>,
        out_tokens: &mut [TokenId],
    ) -> Result<()> {
        let mut error = ptr::null_mut();
        // SAFETY: `TokenId` is `#[repr(transparent)]` over `i32`.
        let status = unsafe {
            (self.argmax_fn)(
                self.raw.as_ptr(),
                hidden.as_slice().as_ptr(),
                hidden.rows().get(),
                hidden.width().get(),
                out_tokens.as_mut_ptr().cast::<i32>(),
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
    handle: NativeHeadHandle,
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
            handle,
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
        hidden: HiddenMatrixView<'_>,
    ) -> Result<Vec<TokenId>> {
        let mut tokens = vec![TokenId::new(0); hidden.rows().get()];
        self.project_argmax_into(hidden, &mut tokens)?;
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
        hidden: HiddenMatrixView<'_>,
        out_tokens: &mut [TokenId],
    ) -> Result<()> {
        if hidden.width() != self.hidden_width {
            bail!(
                "output head width {} != target width {}",
                hidden.width(),
                self.hidden_width
            );
        }
        if out_tokens.len() < hidden.rows().get() {
            bail!(
                "output head token buffer length {} < {}",
                out_tokens.len(),
                hidden.rows()
            );
        }
        self.handle.project_argmax_into(hidden, out_tokens)
    }
}

impl StageModelInner {
    pub(crate) fn ensure_output_head_projector_with_ctx(
        &self,
        target_ctx: *mut Opaque,
    ) -> Result<bool> {
        if let Some(cached) = self.output_head_projector.get() {
            return Ok(cached.is_some());
        }
        let _guard = self
            .output_head_projector_init
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if let Some(cached) = self.output_head_projector.get() {
            return Ok(cached.is_some());
        }
        let opened = NativeOutputHeadProjector::try_open_for_target_ctx(target_ctx)?;
        let supported = opened.is_some();
        let _ = self.output_head_projector.set(opened);
        Ok(supported)
    }

    pub(crate) fn has_output_head_projector(&self) -> bool {
        self.output_head_projector
            .get()
            .is_some_and(Option::is_some)
    }

    pub(crate) fn project_output_head_into(
        &self,
        hidden: HiddenMatrixView<'_>,
        out_tokens: &mut [TokenId],
    ) -> Result<()> {
        let projector = self
            .output_head_projector
            .get()
            .and_then(Option::as_ref)
            .context("no native output-head projector attached for batched DFlash projection")?;
        projector.project_argmax_into(hidden, out_tokens)
    }

    pub(crate) fn project_output_head_batch(
        &self,
        hidden: HiddenMatrixView<'_>,
    ) -> Result<Vec<TokenId>> {
        let projector = self
            .output_head_projector
            .get()
            .and_then(Option::as_ref)
            .context("no native output-head projector attached for batched DFlash projection")?;
        projector.project_argmax_batch(hidden)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{MtpSource, RuntimeConfig, StageModel};

    const TEST_EMBD: usize = 32;
    const TEST_VOCAB: usize = 64;
    const TEST_FF: usize = 64;
    const GGUF_MAGIC: u32 = 0x4655_4747;
    const GGUF_VERSION: u32 = 3;
    const GGUF_ALIGNMENT: usize = 32;
    const GGUF_TYPE_UINT32: u32 = 4;
    const GGUF_TYPE_INT32: u32 = 5;
    const GGUF_TYPE_FLOAT32: u32 = 6;
    const GGUF_TYPE_STRING: u32 = 8;
    const GGUF_TYPE_ARRAY: u32 = 9;
    const GGML_TYPE_F32: u32 = 0;

    fn push_str(buf: &mut Vec<u8>, s: &str) {
        buf.extend_from_slice(&(s.len() as u64).to_le_bytes());
        buf.extend_from_slice(s.as_bytes());
    }

    fn push_kv_str(buf: &mut Vec<u8>, key: &str, val: &str) {
        push_str(buf, key);
        buf.extend_from_slice(&GGUF_TYPE_STRING.to_le_bytes());
        push_str(buf, val);
    }

    fn push_kv_u32(buf: &mut Vec<u8>, key: &str, val: u32) {
        push_str(buf, key);
        buf.extend_from_slice(&GGUF_TYPE_UINT32.to_le_bytes());
        buf.extend_from_slice(&val.to_le_bytes());
    }

    fn push_kv_f32(buf: &mut Vec<u8>, key: &str, val: f32) {
        push_str(buf, key);
        buf.extend_from_slice(&GGUF_TYPE_FLOAT32.to_le_bytes());
        buf.extend_from_slice(&val.to_le_bytes());
    }

    fn push_kv_str_array(buf: &mut Vec<u8>, key: &str, vals: &[String]) {
        push_str(buf, key);
        buf.extend_from_slice(&GGUF_TYPE_ARRAY.to_le_bytes());
        buf.extend_from_slice(&GGUF_TYPE_STRING.to_le_bytes());
        buf.extend_from_slice(&(vals.len() as u64).to_le_bytes());
        for v in vals {
            push_str(buf, v);
        }
    }

    fn push_kv_f32_array(buf: &mut Vec<u8>, key: &str, vals: &[f32]) {
        push_str(buf, key);
        buf.extend_from_slice(&GGUF_TYPE_ARRAY.to_le_bytes());
        buf.extend_from_slice(&GGUF_TYPE_FLOAT32.to_le_bytes());
        buf.extend_from_slice(&(vals.len() as u64).to_le_bytes());
        for v in vals {
            buf.extend_from_slice(&v.to_le_bytes());
        }
    }

    fn push_kv_i32_array(buf: &mut Vec<u8>, key: &str, vals: &[i32]) {
        push_str(buf, key);
        buf.extend_from_slice(&GGUF_TYPE_ARRAY.to_le_bytes());
        buf.extend_from_slice(&GGUF_TYPE_INT32.to_le_bytes());
        buf.extend_from_slice(&(vals.len() as u64).to_le_bytes());
        for v in vals {
            buf.extend_from_slice(&v.to_le_bytes());
        }
    }

    fn align_up(len: usize, align: usize) -> usize {
        (len + align - 1) & !(align - 1)
    }

    /// Writes a minimal valid 1-layer Llama GGUF whose `output.weight` row `v`
    /// places `+4.0` at `v % 32` for `v < 32` and `-4.0` at `v % 32` for `v >= 32`.
    fn write_tiny_llama_gguf(path: &std::path::Path) -> Result<()> {
        let mut output_weight = vec![0.0_f32; TEST_EMBD * TEST_VOCAB];
        for v in 0..TEST_VOCAB {
            let dim = v % TEST_EMBD;
            output_weight[v * TEST_EMBD + dim] = if v < TEST_EMBD { 4.0 } else { -4.0 };
        }
        write_tiny_llama_gguf_with_output_weight(path, &output_weight)
    }

    fn write_tiny_llama_gguf_with_output_weight(
        path: &std::path::Path,
        output_weight: &[f32],
    ) -> Result<()> {
        assert_eq!(output_weight.len(), TEST_EMBD * TEST_VOCAB);
        let ones_embd = vec![1.0_f32; TEST_EMBD];
        let small_sq = vec![0.01_f32; TEST_EMBD * TEST_EMBD];
        let small_ff = vec![0.01_f32; TEST_EMBD * TEST_FF];
        let small_embd = vec![0.01_f32; TEST_EMBD * TEST_VOCAB];

        let tensors: Vec<(&str, Vec<u64>, &[f32])> = vec![
            (
                "token_embd.weight",
                vec![TEST_EMBD as u64, TEST_VOCAB as u64],
                &small_embd,
            ),
            ("blk.0.attn_norm.weight", vec![TEST_EMBD as u64], &ones_embd),
            (
                "blk.0.attn_q.weight",
                vec![TEST_EMBD as u64, TEST_EMBD as u64],
                &small_sq,
            ),
            (
                "blk.0.attn_k.weight",
                vec![TEST_EMBD as u64, TEST_EMBD as u64],
                &small_sq,
            ),
            (
                "blk.0.attn_v.weight",
                vec![TEST_EMBD as u64, TEST_EMBD as u64],
                &small_sq,
            ),
            (
                "blk.0.attn_output.weight",
                vec![TEST_EMBD as u64, TEST_EMBD as u64],
                &small_sq,
            ),
            ("blk.0.ffn_norm.weight", vec![TEST_EMBD as u64], &ones_embd),
            (
                "blk.0.ffn_gate.weight",
                vec![TEST_EMBD as u64, TEST_FF as u64],
                &small_ff,
            ),
            (
                "blk.0.ffn_down.weight",
                vec![TEST_FF as u64, TEST_EMBD as u64],
                &small_ff,
            ),
            (
                "blk.0.ffn_up.weight",
                vec![TEST_EMBD as u64, TEST_FF as u64],
                &small_ff,
            ),
            ("output_norm.weight", vec![TEST_EMBD as u64], &ones_embd),
            (
                "output.weight",
                vec![TEST_EMBD as u64, TEST_VOCAB as u64],
                output_weight,
            ),
        ];

        let vocab_tokens: Vec<String> = (0..TEST_VOCAB).map(|i| format!("t{i}")).collect();
        let vocab_scores = vec![0.0_f32; TEST_VOCAB];
        let vocab_types = vec![1_i32; TEST_VOCAB];

        let mut buf = Vec::new();
        buf.extend_from_slice(&GGUF_MAGIC.to_le_bytes());
        buf.extend_from_slice(&GGUF_VERSION.to_le_bytes());
        buf.extend_from_slice(&(tensors.len() as u64).to_le_bytes());
        buf.extend_from_slice(&13_u64.to_le_bytes());

        push_kv_str(&mut buf, "general.architecture", "llama");
        push_kv_str(&mut buf, "general.name", "tiny-output-head-test");
        push_kv_u32(&mut buf, "llama.context_length", 64);
        push_kv_u32(&mut buf, "llama.embedding_length", TEST_EMBD as u32);
        push_kv_u32(&mut buf, "llama.block_count", 1);
        push_kv_u32(&mut buf, "llama.feed_forward_length", TEST_FF as u32);
        push_kv_u32(&mut buf, "llama.attention.head_count", 1);
        push_kv_u32(&mut buf, "llama.attention.head_count_kv", 1);
        push_kv_f32(&mut buf, "llama.attention.layer_norm_rms_epsilon", 1e-5);
        push_kv_str(&mut buf, "tokenizer.ggml.model", "llama");
        push_kv_str_array(&mut buf, "tokenizer.ggml.tokens", &vocab_tokens);
        push_kv_f32_array(&mut buf, "tokenizer.ggml.scores", &vocab_scores);
        push_kv_i32_array(&mut buf, "tokenizer.ggml.token_type", &vocab_types);

        let mut offset = 0usize;
        for (name, dims, data) in &tensors {
            push_str(&mut buf, name);
            buf.extend_from_slice(&(dims.len() as u32).to_le_bytes());
            for &d in dims {
                buf.extend_from_slice(&d.to_le_bytes());
            }
            buf.extend_from_slice(&GGML_TYPE_F32.to_le_bytes());
            buf.extend_from_slice(&(offset as u64).to_le_bytes());
            offset = align_up(offset + std::mem::size_of_val(*data), GGUF_ALIGNMENT);
        }

        let aligned_header = align_up(buf.len(), GGUF_ALIGNMENT);
        buf.resize(aligned_header, 0);
        let data_start = buf.len();
        for (_, _, data) in &tensors {
            let start = align_up(buf.len() - data_start, GGUF_ALIGNMENT) + data_start;
            buf.resize(start, 0);
            for &v in *data {
                buf.extend_from_slice(&v.to_le_bytes());
            }
        }
        std::fs::write(path, &buf)?;
        Ok(())
    }

    fn open_tiny_model(
        path: &std::path::Path,
        device: Option<&str>,
        n_gpu_layers: i32,
    ) -> Result<StageModel> {
        let on_gpu = n_gpu_layers > 0;
        let config = RuntimeConfig {
            layer_end: 1,
            ctx_size: 256,
            lane_count: 1,
            n_gpu_layers,
            selected_backend_device: device.map(str::to_owned),
            kv_offload: Some(on_gpu),
            op_offload: Some(on_gpu),
            n_batch: Some(64),
            n_ubatch: Some(64),
            n_threads: Some(2),
            n_threads_batch: Some(2),
            mtp_source: MtpSource::Disabled,
            ..RuntimeConfig::default()
        };
        StageModel::open(path, &config)
    }

    fn make_batch(targets: &[i32]) -> Vec<f32> {
        let mut hidden = vec![0.0_f32; targets.len() * TEST_EMBD];
        for (row, &tok) in targets.iter().enumerate() {
            let tok_u = usize::try_from(tok).expect("non-negative target token");
            assert!(tok_u < TEST_VOCAB);
            let dim = tok_u % TEST_EMBD;
            hidden[row * TEST_EMBD + dim] = if tok_u < TEST_EMBD { 1.0 } else { -1.0 };
        }
        hidden
    }

    #[test]
    fn output_head_projector_argmax_and_arena_reuse_across_oscillating_rows() -> Result<()> {
        crate::test_support::require_native_runtime();
        let dir = tempfile::tempdir()?;
        let gguf = dir.path().join("tiny-llama.gguf");
        write_tiny_llama_gguf(&gguf)?;

        // Always test CPU; also test primary GPU device when available.
        let mut configs: Vec<(Option<String>, i32)> = vec![(Some("CPU".into()), 0)];
        if let Ok(devices) = crate::backend_devices()
            && let Some(gpu) = devices
                .iter()
                .find(|d| d.name != "CPU" && !d.name.is_empty())
        {
            configs.push((Some(gpu.name.clone()), 99));
        }

        // Cover 1..=36 plus chunk boundaries and oscillating >64 row batches.
        let mut row_counts: Vec<usize> = (1..=36).collect();
        row_counts.extend([4, 64, 65, 4, 128, 1, 200, 4, 64]);
        let width = NonZeroUsize::new(TEST_EMBD).unwrap();
        let mut out = vec![TokenId::new(0); 200];

        for (device, n_gpu_layers) in configs {
            let model = match open_tiny_model(&gguf, device.as_deref(), n_gpu_layers) {
                Ok(model) => model,
                Err(_) if n_gpu_layers > 0 => continue,
                Err(err) => return Err(err),
            };
            assert!(
                model.ensure_output_head_projector()?,
                "expected native output head projector (device={device:?}, n_gpu_layers={n_gpu_layers})"
            );

            for (step, &rows) in row_counts.iter().enumerate() {
                let expected: Vec<i32> = (0..rows)
                    .map(|r| ((step * 7 + r * 5) % TEST_VOCAB) as i32)
                    .collect();
                let expected_tokens: Vec<TokenId> =
                    expected.iter().copied().map(TokenId::new).collect();
                let hidden = make_batch(&expected);
                let rows_nz = NonZeroUsize::new(rows).unwrap();
                let view = HiddenMatrixView::new(&hidden, rows_nz, width)?;
                out[..rows].fill(TokenId::new(-1));
                model.dflash_project_output_head_into(view, &mut out[..rows])?;
                assert_eq!(
                    &out[..rows],
                    expected_tokens.as_slice(),
                    "argmax mismatch for device={device:?}, rows={rows}"
                );
            }
        }
        Ok(())
    }

    #[test]
    fn output_head_projector_rejects_non_finite_overflow_and_invalid_ffi_args() -> Result<()> {
        crate::test_support::require_native_runtime();
        let dir = tempfile::tempdir()?;
        let gguf = dir.path().join("tiny-llama.gguf");
        write_tiny_llama_gguf(&gguf)?;

        let model = open_tiny_model(&gguf, Some("CPU"), 0)?;
        let model_ctx_fn = skippy_ffi::skippy_model_llama_context_fn()
            .context("missing skippy_model_llama_context")?;
        assert!(!unsafe { (model_ctx_fn)(model.raw_model()) }.is_null());
        assert!(model.ensure_output_head_projector()?);
        let width = NonZeroUsize::new(TEST_EMBD).unwrap();
        let rows2 = NonZeroUsize::new(2).unwrap();
        let mut out = [TokenId::new(0); 2];

        for (bad_val, idx) in [
            (f32::NAN, 0usize),
            (f32::INFINITY, TEST_EMBD - 1),
            (f32::NEG_INFINITY, 2 * TEST_EMBD - 1),
        ] {
            let mut hidden = make_batch(&[3, 41]);
            hidden[idx] = bad_val;
            let view = HiddenMatrixView::new(&hidden, rows2, width)?;
            let err = model
                .dflash_project_output_head_into(view, &mut out)
                .expect_err("non-finite hidden input must be rejected");
            assert!(
                err.to_string().contains("non-finite"),
                "unexpected error for {bad_val}: {err:#}"
            );
        }

        // Direct FFI boundary validation (nulls, width mismatch, capacity, usize overflow).
        let create_fn = skippy_ffi::skippy_output_head_projector_create_fn()
            .context("missing skippy_output_head_projector_create")?;
        let free_fn = skippy_ffi::skippy_output_head_projector_free_fn()
            .context("missing skippy_output_head_projector_free")?;
        let argmax_fn = skippy_ffi::skippy_output_head_projector_argmax_fn()
            .context("missing skippy_output_head_projector_argmax")?;

        let mut raw_proj = ptr::null_mut();
        let mut err_ptr = ptr::null_mut();
        assert_eq!(
            unsafe { (create_fn)(ptr::null(), &mut raw_proj, &mut err_ptr) },
            skippy_ffi::Status::InvalidArgument
        );
        crate::error::free_error(err_ptr);

        let session = model.create_session()?;
        let ctx = unsafe { skippy_ffi::skippy_session_llama_context(session.raw) };
        assert!(!ctx.is_null());
        err_ptr = ptr::null_mut();
        assert_eq!(
            unsafe { (create_fn)(ctx.cast(), &mut raw_proj, &mut err_ptr) },
            skippy_ffi::Status::Ok
        );
        crate::error::free_error(err_ptr);
        assert!(!raw_proj.is_null());

        let dummy_in = [0.0_f32; TEST_EMBD];
        let mut dummy_out = [0_i32; 2];

        // Zero rows is a valid no-op.
        err_ptr = ptr::null_mut();
        assert_eq!(
            unsafe {
                (argmax_fn)(
                    raw_proj,
                    ptr::null(),
                    0,
                    TEST_EMBD,
                    ptr::null_mut(),
                    0,
                    &mut err_ptr,
                )
            },
            skippy_ffi::Status::Ok
        );
        crate::error::free_error(err_ptr);

        // Wrong hidden width, insufficient output capacity, and overflowing row_count.
        for (rows, w, cap, expect_substr) in [
            (1usize, TEST_EMBD + 1, 1usize, "hidden_width"),
            (2, TEST_EMBD, 1, "out_token_capacity"),
            (
                (usize::MAX / TEST_VOCAB) + 1,
                TEST_EMBD,
                usize::MAX,
                "overflow",
            ),
        ] {
            err_ptr = ptr::null_mut();
            let status = unsafe {
                (argmax_fn)(
                    raw_proj,
                    dummy_in.as_ptr(),
                    rows,
                    w,
                    dummy_out.as_mut_ptr(),
                    cap,
                    &mut err_ptr,
                )
            };
            assert_eq!(status, skippy_ffi::Status::InvalidArgument);
            let err = crate::error::ensure_ok(status, err_ptr).unwrap_err();
            assert!(
                err.to_string().contains(expect_substr),
                "expected {expect_substr:?} in {err:#}"
            );
        }

        // Unaligned input and output pointers must be rejected before FFI use.
        let unaligned_in = [0.0_f32; TEST_EMBD + 1];
        err_ptr = ptr::null_mut();
        let status = unsafe {
            (argmax_fn)(
                raw_proj,
                unaligned_in.as_ptr().cast::<u8>().add(1).cast::<f32>(),
                1,
                TEST_EMBD,
                dummy_out.as_mut_ptr(),
                1,
                &mut err_ptr,
            )
        };
        assert_eq!(status, skippy_ffi::Status::InvalidArgument);
        let err = crate::error::ensure_ok(status, err_ptr).unwrap_err();
        assert!(
            err.to_string().contains("aligned"),
            "unexpected error: {err:#}"
        );

        let mut unaligned_out = [0_i32; 2];
        err_ptr = ptr::null_mut();
        let status = unsafe {
            (argmax_fn)(
                raw_proj,
                dummy_in.as_ptr(),
                1,
                TEST_EMBD,
                unaligned_out.as_mut_ptr().cast::<u8>().add(1).cast::<i32>(),
                1,
                &mut err_ptr,
            )
        };
        assert_eq!(status, skippy_ffi::Status::InvalidArgument);
        let err = crate::error::ensure_ok(status, err_ptr).unwrap_err();
        assert!(
            err.to_string().contains("aligned"),
            "unexpected error: {err:#}"
        );

        unsafe { (free_fn)(raw_proj) };
        // Explicitly drop session before model to exercise teardown ordering too.
        drop(session);
        drop(model);
        Ok(())
    }

    #[test]
    fn output_head_projector_rejects_post_mul_mat_nan_and_neg_inf_on_cpu_and_metal() -> Result<()> {
        crate::test_support::require_native_runtime();
        let dir = tempfile::tempdir()?;
        let nan_gguf = dir.path().join("tiny-llama-nan.gguf");
        let neg_inf_gguf = dir.path().join("tiny-llama-neg-inf.gguf");

        let mut nan_weight = vec![0.0_f32; TEST_EMBD * TEST_VOCAB];
        nan_weight[0] = f32::NAN;
        write_tiny_llama_gguf_with_output_weight(&nan_gguf, &nan_weight)?;

        let mut neg_inf_weight = vec![0.0_f32; TEST_EMBD * TEST_VOCAB];
        for v in 0..TEST_VOCAB {
            neg_inf_weight[v * TEST_EMBD + 2] = -1e25_f32;
        }
        write_tiny_llama_gguf_with_output_weight(&neg_inf_gguf, &neg_inf_weight)?;

        let mut configs: Vec<(Option<String>, i32)> = vec![(Some("CPU".into()), 0)];
        if let Ok(devices) = crate::backend_devices()
            && let Some(gpu) = devices
                .iter()
                .find(|d| d.name != "CPU" && !d.name.is_empty())
        {
            configs.push((Some(gpu.name.clone()), 99));
        }

        let width = NonZeroUsize::new(TEST_EMBD).unwrap();
        let rows1 = NonZeroUsize::new(1).unwrap();
        let mut out = [TokenId::new(0); 1];

        let mut nan_hidden = vec![0.0_f32; TEST_EMBD];
        nan_hidden[0] = 1.0_f32;

        let mut neg_inf_hidden = vec![0.0_f32; TEST_EMBD];
        neg_inf_hidden[2] = 1e25_f32;

        for (device, n_gpu_layers) in configs {
            let nan_model = match open_tiny_model(&nan_gguf, device.as_deref(), n_gpu_layers) {
                Ok(model) => model,
                Err(_) if n_gpu_layers > 0 => continue,
                Err(err) => return Err(err),
            };
            assert!(nan_model.ensure_output_head_projector()?);
            let nan_view = HiddenMatrixView::new(&nan_hidden, rows1, width)?;
            let nan_err = nan_model
                .dflash_project_output_head_into(nan_view, &mut out)
                .expect_err("post-mul_mat NaN logit must fail");
            assert!(
                nan_err.to_string().contains("NaN logit"),
                "device={device:?}: unexpected NaN error: {nan_err:#}"
            );

            let inf_model = open_tiny_model(&neg_inf_gguf, device.as_deref(), n_gpu_layers)?;
            assert!(inf_model.ensure_output_head_projector()?);
            let inf_view = HiddenMatrixView::new(&neg_inf_hidden, rows1, width)?;
            let inf_err = inf_model
                .dflash_project_output_head_into(inf_view, &mut out)
                .expect_err("all -inf logits must fail");
            assert!(
                inf_err.to_string().contains("no finite logits"),
                "device={device:?}: unexpected -inf error: {inf_err:#}"
            );
        }
        Ok(())
    }

    #[test]
    fn hidden_matrix_view_and_token_id_validate_invariants() {
        let rows = NonZeroUsize::new(2).unwrap();
        let width = NonZeroUsize::new(3).unwrap();
        let vocab = NonZeroUsize::new(4).unwrap();
        assert!(HiddenMatrixView::new(&[0.0; 5], rows, width).is_err());
        assert!(HiddenMatrixView::new(&[0.0; 7], rows, width).is_err());
        assert!(HiddenMatrixView::new(&[], NonZeroUsize::MAX, width).is_err());
        let data = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
        let view = HiddenMatrixView::new(&data, rows, width).unwrap();
        assert_eq!(view.rows(), rows);
        assert_eq!(view.width(), width);
        assert_eq!(view.as_slice(), &data);

        assert!(!TokenId::new(-1).is_valid_for_vocab(vocab));
        assert!(TokenId::new(0).is_valid_for_vocab(vocab));
        assert!(TokenId::new(3).is_valid_for_vocab(vocab));
        assert!(!TokenId::new(4).is_valid_for_vocab(vocab));
    }
}
