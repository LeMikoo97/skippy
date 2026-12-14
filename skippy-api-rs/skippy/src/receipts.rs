//! Safe Rust wrappers over `skippy_api`'s receipt runtime and row-error ABI.

use std::ffi::{CStr, c_char, c_void};
use std::ptr::{self, NonNull};

use skippy_sys as sys;

pub use sys::receipts::{
    RECEIPT_ATTENTION_CAUSAL, RECEIPT_ATTENTION_CHUNKED, RECEIPT_ATTENTION_SLIDING, RECEIPT_MEMORY_CLEAR,
    RECEIPT_MEMORY_COMPACT, RECEIPT_MEMORY_SEQ_CP, RECEIPT_MEMORY_SEQ_KEEP, RECEIPT_MEMORY_SEQ_RM,
    RECEIPT_MEMORY_SEQ_SHIFT, RECEIPT_MEMORY_STATE_READ, RECEIPT_REPLAY_DECODE, RECEIPT_REPLAY_SEQ_RM,
    RECEIPT_STRUCT_ABI_VERSION, RECEIPT_TENSOR_EXPERT_IDS, RECEIPT_TENSOR_LOGITS, RECEIPT_TENSOR_MATMUL_INPUT,
    RECEIPT_TENSOR_MATMUL_OUTPUT, RECEIPT_TENSOR_MIXING_INPUT, RECEIPT_TENSOR_MIXING_OUTPUT,
    RECEIPT_TENSOR_MIXING_STATE, RECEIPT_TENSOR_MIXING_STATE_OUT, RECEIPT_TENSOR_MIXING_STORED,
    RECEIPT_TENSOR_RESIDUAL, RECEIPT_TENSOR_ROUTER, RECEIPT_TENSOR_SELECTION, RECEIPT_TENSOR_SELECTION_SCORES,
    ReceiptAnchor, ReceiptAttention, ReceiptGlueRequest, ReceiptGlueValue, ReceiptMemoryEvent, ReceiptMemoryFn,
    ReceiptReplayStep, ReceiptStageInput, ReceiptStateFn, ReceiptTensor, ReceiptUbatch, ReceiptUbatchFn,
};

const ERR_BUF_CAP: usize = 512;

/// Why a native receipt operation failed or rejected its arguments.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ReceiptErrorKind {
    InvalidArgument,
    Unsupported,
    RuntimeError,
    Internal,
}

impl ReceiptErrorKind {
    fn default_message(self) -> &'static str {
        match self {
            Self::InvalidArgument => "the receipt arguments were rejected",
            Self::Unsupported => "native receipt runtime is unavailable",
            Self::RuntimeError => "the native receipt operation failed",
            Self::Internal => "the native receipt bridge failed unexpectedly",
        }
    }
}

/// Typed receipt error carrying the native backend's explanation when present.
#[derive(Debug, Clone, PartialEq, Eq, Hash, thiserror::Error)]
#[error("{}", if self.message.is_empty() { self.kind.default_message() } else { self.message.as_str() })]
pub struct ReceiptError {
    pub kind: ReceiptErrorKind,
    pub message: String,
}

/// L2 distance of a stored KV row vs the computed reference and its quantize rounding floor.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ReceiptStoredRowError {
    pub stored_error: f64,
    pub rounding_error: f64,
    pub norm: f64,
}

fn err_text(err_buf: &[c_char]) -> String {
    // SAFETY: the C++ bridge always NUL-terminates `err_buf` within `err_buf.len()`.
    unsafe { CStr::from_ptr(err_buf.as_ptr()) }.to_string_lossy().into_owned()
}

fn receipt_result(status: i32, err_buf: &[c_char]) -> Result<(), ReceiptError> {
    if status == sys::receipts::LLAMA_RECEIPT_OK {
        return Ok(());
    }
    let kind = match status {
        sys::receipts::LLAMA_RECEIPT_INVALID_ARGUMENT => ReceiptErrorKind::InvalidArgument,
        sys::receipts::LLAMA_RECEIPT_UNSUPPORTED => ReceiptErrorKind::Unsupported,
        sys::receipts::LLAMA_RECEIPT_RUNTIME_ERROR => ReceiptErrorKind::RuntimeError,
        _ => ReceiptErrorKind::Internal,
    };
    Err(ReceiptError { kind, message: err_text(err_buf) })
}

fn slice_ptr<T>(values: &[T]) -> *const T {
    if values.is_empty() { ptr::null() } else { values.as_ptr() }
}

fn stage_input_ptr(stage_input: Option<&ReceiptStageInput>) -> *const ReceiptStageInput {
    stage_input.map_or(ptr::null(), ptr::from_ref)
}

/// Move-only RAII owner of a native `llama_receipt_scratch*`.
///
/// llama.cpp synchronises scratch access internally via `scratch->mutex` while
/// destruction must happen after all active callers finish.
pub struct ReceiptScratch {
    raw: NonNull<sys::receipts::SkippySysReceiptScratch>,
}

// SAFETY: `llama_receipt_scratch` synchronises replay/eval vs `release_scratch`
// internally with its own mutex; ownership is destroyed once on `Drop`.
unsafe impl Send for ReceiptScratch {}
unsafe impl Sync for ReceiptScratch {}

impl std::fmt::Debug for ReceiptScratch {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter.debug_struct("ReceiptScratch").finish_non_exhaustive()
    }
}

impl ReceiptScratch {
    /// Allocates a new native receipt scratch context.
    pub fn new() -> Result<Self, ReceiptError> {
        let mut raw: *mut sys::receipts::SkippySysReceiptScratch = ptr::null_mut();
        let mut err_buf = [0 as c_char; ERR_BUF_CAP];
        let status =
            unsafe { sys::receipts::skippy_sys_receipt_scratch_new(&mut raw, err_buf.as_mut_ptr(), err_buf.len()) };
        receipt_result(status, &err_buf)?;
        let raw = NonNull::new(raw).ok_or_else(|| ReceiptError {
            kind: ReceiptErrorKind::RuntimeError,
            message: "skippy_sys_receipt_scratch_new returned a null handle".to_owned(),
        })?;
        Ok(Self { raw })
    }

    /// Releases the internal replay context held inside this scratch while keeping
    /// the scratch handle reusable. Safe if a replay is concurrently active.
    pub fn release(&self) -> Result<(), ReceiptError> {
        release_scratch(self)
    }

    fn as_ptr(&self) -> *mut sys::receipts::SkippySysReceiptScratch {
        self.raw.as_ptr()
    }
}

impl Drop for ReceiptScratch {
    fn drop(&mut self) {
        // SAFETY: `self.raw` was created by `skippy_sys_receipt_scratch_new` and is freed once.
        unsafe { sys::receipts::skippy_sys_receipt_scratch_free(self.raw.as_ptr()) };
    }
}

/// Returns the prepared `llama.cpp` upstream commit and patch-queue digest, or `"unknown"`.
#[must_use]
pub fn receipt_runtime_source() -> String {
    let mut ptr: *const c_char = ptr::null();
    let mut len: usize = 0;
    // SAFETY: `ptr` and `len` are valid stack out-parameters; returned bytes have static lifetime.
    unsafe { sys::receipts::skippy_sys_receipt_runtime_source(&mut ptr, &mut len) };
    if ptr.is_null() || len == 0 {
        return "unknown".to_owned();
    }
    // SAFETY: C++ guarantees `ptr..ptr+len` is valid static UTF-8/ASCII metadata.
    let bytes = unsafe { std::slice::from_raw_parts(ptr.cast::<u8>(), len) };
    String::from_utf8_lossy(bytes).into_owned()
}

/// Measures L2 error between `stored` (quantized or F32 row bytes of `ggml_type`)
/// and `computed` F32 values, along with the type's rounding floor and norm.
pub fn receipt_stored_row_error(
    ggml_type: i32,
    stored: &[u8],
    computed: &[f32],
) -> Result<ReceiptStoredRowError, ReceiptError> {
    let mut stored_error = 0.0f64;
    let mut rounding_error = 0.0f64;
    let mut norm = 0.0f64;
    let mut err_buf = [0 as c_char; ERR_BUF_CAP];
    let status = unsafe {
        sys::receipts::skippy_sys_receipt_stored_row_error(
            ggml_type,
            slice_ptr(stored),
            stored.len(),
            slice_ptr(computed),
            computed.len(),
            &mut stored_error,
            &mut rounding_error,
            &mut norm,
            err_buf.as_mut_ptr(),
            err_buf.len(),
        )
    };
    receipt_result(status, &err_buf)?;
    Ok(ReceiptStoredRowError { stored_error, rounding_error, norm })
}

/// Installs or uninstalls (when both callbacks are `None`) the receipt recorder on `ctx`.
///
/// # Safety
///
/// `ctx` must be null (returning `InvalidArgument`) or point to a valid live `llama_context`.
/// If callbacks are non-null, `user_data` and the callbacks must remain valid until uninstalled.
pub unsafe fn set_recorder(
    ctx: *mut c_void,
    on_ubatch: ReceiptUbatchFn,
    on_memory: ReceiptMemoryFn,
    user_data: *mut c_void,
) -> Result<(), ReceiptError> {
    let mut err_buf = [0 as c_char; ERR_BUF_CAP];
    let status = unsafe {
        sys::receipts::skippy_sys_receipt_set_recorder(
            ctx.cast::<sys::receipts::LlamaContext>(),
            on_ubatch,
            on_memory,
            user_data,
            err_buf.as_mut_ptr(),
            err_buf.len(),
        )
    };
    receipt_result(status, &err_buf)
}

/// Installs the recurrent state observer on `ctx` and returns whether `ctx` has recurrent memory.
///
/// # Safety
///
/// `ctx` must be null or point to a valid live `llama_context`, and `user_data` must stay valid
/// while the observer is installed.
pub unsafe fn set_state_observer(
    ctx: *mut c_void,
    on_state: ReceiptStateFn,
    user_data: *mut c_void,
) -> Result<bool, ReceiptError> {
    let mut recurrent = false;
    let mut err_buf = [0 as c_char; ERR_BUF_CAP];
    let status = unsafe {
        sys::receipts::skippy_sys_receipt_set_state_observer(
            ctx.cast::<sys::receipts::LlamaContext>(),
            on_state,
            user_data,
            &mut recurrent,
            err_buf.as_mut_ptr(),
            err_buf.len(),
        )
    };
    receipt_result(status, &err_buf)?;
    Ok(recurrent)
}

/// Flushes any held-back ubatches from the installed recorder on `ctx`.
///
/// # Safety
///
/// `ctx` must be null or point to a valid live `llama_context`.
pub unsafe fn flush_recorder(ctx: *mut c_void) -> Result<(), ReceiptError> {
    let mut err_buf = [0 as c_char; ERR_BUF_CAP];
    let status = unsafe {
        sys::receipts::skippy_sys_receipt_flush_recorder(
            ctx.cast::<sys::receipts::LlamaContext>(),
            err_buf.as_mut_ptr(),
            err_buf.len(),
        )
    };
    receipt_result(status, &err_buf)
}

/// Arms recurrent-state reporting for the next ubatch of `seq` on `ctx`.
///
/// # Safety
///
/// `ctx` must be null or point to a valid live `llama_context`.
pub unsafe fn arm_state(ctx: *mut c_void, seq: i32) -> Result<(), ReceiptError> {
    let mut err_buf = [0 as c_char; ERR_BUF_CAP];
    let status = unsafe {
        sys::receipts::skippy_sys_receipt_arm_state(
            ctx.cast::<sys::receipts::LlamaContext>(),
            seq,
            err_buf.as_mut_ptr(),
            err_buf.len(),
        )
    };
    receipt_result(status, &err_buf)
}

/// Replays `steps` on `scratch` capturing full layer tensors via `on_capture`.
///
/// # Safety
///
/// `stage_ctx` must be null or point to a valid live `llama_context`, and all pointers inside
/// `steps` as well as `user_data` must remain valid for the duration of the call.
#[allow(clippy::too_many_arguments)]
pub unsafe fn replay(
    stage_ctx: *mut c_void,
    scratch: &ReceiptScratch,
    stage_input: Option<ReceiptStageInput>,
    seq: i32,
    layers: &[i32],
    steps: &[ReceiptReplayStep],
    on_capture: ReceiptUbatchFn,
    user_data: *mut c_void,
) -> Result<(), ReceiptError> {
    let mut err_buf = [0 as c_char; ERR_BUF_CAP];
    let status = unsafe {
        sys::receipts::skippy_sys_receipt_replay(
            stage_ctx.cast::<sys::receipts::LlamaContext>(),
            scratch.as_ptr(),
            stage_input_ptr(stage_input.as_ref()),
            seq,
            slice_ptr(layers),
            layers.len(),
            slice_ptr(steps),
            steps.len(),
            on_capture,
            user_data,
            err_buf.as_mut_ptr(),
            err_buf.len(),
        )
    };
    receipt_result(status, &err_buf)
}

/// Replays `steps` on `scratch` capturing only committed layer tensors via `on_capture`.
///
/// # Safety
///
/// `stage_ctx` must be null or point to a valid live `llama_context`, and all pointers inside
/// `steps` as well as `user_data` must remain valid for the duration of the call.
#[allow(clippy::too_many_arguments)]
pub unsafe fn replay_committed(
    stage_ctx: *mut c_void,
    scratch: &ReceiptScratch,
    stage_input: Option<ReceiptStageInput>,
    seq: i32,
    layers: &[i32],
    steps: &[ReceiptReplayStep],
    on_capture: ReceiptUbatchFn,
    user_data: *mut c_void,
) -> Result<(), ReceiptError> {
    let mut err_buf = [0 as c_char; ERR_BUF_CAP];
    let status = unsafe {
        sys::receipts::skippy_sys_receipt_replay_committed(
            stage_ctx.cast::<sys::receipts::LlamaContext>(),
            scratch.as_ptr(),
            stage_input_ptr(stage_input.as_ref()),
            seq,
            slice_ptr(layers),
            layers.len(),
            slice_ptr(steps),
            steps.len(),
            on_capture,
            user_data,
            err_buf.as_mut_ptr(),
            err_buf.len(),
        )
    };
    receipt_result(status, &err_buf)
}

/// Replays `steps` on `scratch` overriding anchored tensors and capturing via `on_capture`.
///
/// # Safety
///
/// `stage_ctx` must be null or point to a valid live `llama_context`, and all pointers inside
/// `steps`, `anchors`, and `user_data` must remain valid for the duration of the call.
#[allow(clippy::too_many_arguments)]
pub unsafe fn replay_anchored(
    stage_ctx: *mut c_void,
    scratch: &ReceiptScratch,
    stage_input: Option<ReceiptStageInput>,
    seq: i32,
    layers: &[i32],
    steps: &[ReceiptReplayStep],
    anchors: &[ReceiptAnchor],
    on_capture: ReceiptUbatchFn,
    user_data: *mut c_void,
) -> Result<(), ReceiptError> {
    let mut err_buf = [0 as c_char; ERR_BUF_CAP];
    let status = unsafe {
        sys::receipts::skippy_sys_receipt_replay_anchored(
            stage_ctx.cast::<sys::receipts::LlamaContext>(),
            scratch.as_ptr(),
            stage_input_ptr(stage_input.as_ref()),
            seq,
            slice_ptr(layers),
            layers.len(),
            slice_ptr(steps),
            steps.len(),
            slice_ptr(anchors),
            anchors.len(),
            on_capture,
            user_data,
            err_buf.as_mut_ptr(),
            err_buf.len(),
        )
    };
    receipt_result(status, &err_buf)
}

/// Seeds `scratch` from `stage_ctx`'s KV cells before a replay.
///
/// # Safety
///
/// `stage_ctx` must be null or point to a valid live `llama_context` that is idle.
pub unsafe fn seed_replay(
    stage_ctx: *mut c_void,
    scratch: &ReceiptScratch,
    seq: i32,
    cells: &[u32],
    pos: &[i32],
    n_cells: u32,
) -> Result<(), ReceiptError> {
    let mut err_buf = [0 as c_char; ERR_BUF_CAP];
    let status = unsafe {
        sys::receipts::skippy_sys_receipt_seed_replay(
            stage_ctx.cast::<sys::receipts::LlamaContext>(),
            scratch.as_ptr(),
            seq,
            slice_ptr(cells),
            cells.len(),
            slice_ptr(pos),
            pos.len(),
            n_cells,
            err_buf.as_mut_ptr(),
            err_buf.len(),
        )
    };
    receipt_result(status, &err_buf)
}

/// Seeds recurrent state bytes into `scratch` for `seq`.
///
/// # Safety
///
/// `stage_ctx` must be null or point to a valid live `llama_context`.
pub unsafe fn seed_state(
    stage_ctx: *mut c_void,
    scratch: &ReceiptScratch,
    seq: i32,
    bytes: &[u8],
) -> Result<(), ReceiptError> {
    let mut err_buf = [0 as c_char; ERR_BUF_CAP];
    let status = unsafe {
        sys::receipts::skippy_sys_receipt_seed_state(
            stage_ctx.cast::<sys::receipts::LlamaContext>(),
            scratch.as_ptr(),
            seq,
            slice_ptr(bytes),
            bytes.len(),
            err_buf.as_mut_ptr(),
            err_buf.len(),
        )
    };
    receipt_result(status, &err_buf)
}

/// Releases the internal context inside `scratch` while keeping the handle reusable.
pub fn release_scratch(scratch: &ReceiptScratch) -> Result<(), ReceiptError> {
    let mut err_buf = [0 as c_char; ERR_BUF_CAP];
    let status = unsafe {
        sys::receipts::skippy_sys_receipt_release_scratch(scratch.as_ptr(), err_buf.as_mut_ptr(), err_buf.len())
    };
    receipt_result(status, &err_buf)
}

/// Reads stored KV cache rows for `layer` and `cells` of `seq` via `on_rows`.
///
/// # Safety
///
/// `stage_ctx` must be null or point to a valid live `llama_context` that is idle, and
/// `user_data` must remain valid for the duration of the call.
pub unsafe fn read_rows(
    stage_ctx: *mut c_void,
    layer: i32,
    seq: i32,
    cells: &[u32],
    on_rows: ReceiptUbatchFn,
    user_data: *mut c_void,
) -> Result<(), ReceiptError> {
    let mut err_buf = [0 as c_char; ERR_BUF_CAP];
    let status = unsafe {
        sys::receipts::skippy_sys_receipt_read_rows(
            stage_ctx.cast::<sys::receipts::LlamaContext>(),
            layer,
            seq,
            slice_ptr(cells),
            cells.len(),
            on_rows,
            user_data,
            err_buf.as_mut_ptr(),
            err_buf.len(),
        )
    };
    receipt_result(status, &err_buf)
}

/// Pins KV cache `cells` in `streams` on `stage_ctx`.
///
/// # Safety
///
/// `stage_ctx` must be null or point to a valid live `llama_context`.
pub unsafe fn pin_cells(stage_ctx: *mut c_void, cells: &[u32], streams: &[i32]) -> Result<(), ReceiptError> {
    let mut err_buf = [0 as c_char; ERR_BUF_CAP];
    let status = unsafe {
        sys::receipts::skippy_sys_receipt_pin_cells(
            stage_ctx.cast::<sys::receipts::LlamaContext>(),
            slice_ptr(cells),
            cells.len(),
            slice_ptr(streams),
            streams.len(),
            err_buf.as_mut_ptr(),
            err_buf.len(),
        )
    };
    receipt_result(status, &err_buf)
}

/// Queries the number of KV cache streams on `stage_ctx`.
///
/// # Safety
///
/// `stage_ctx` must be null or point to a valid live `llama_context`.
pub unsafe fn kv_streams(stage_ctx: *mut c_void) -> Result<u32, ReceiptError> {
    let mut out_streams = 0u32;
    let mut err_buf = [0 as c_char; ERR_BUF_CAP];
    let status = unsafe {
        sys::receipts::skippy_sys_receipt_kv_streams(
            stage_ctx.cast::<sys::receipts::LlamaContext>(),
            &mut out_streams,
            err_buf.as_mut_ptr(),
            err_buf.len(),
        )
    };
    receipt_result(status, &err_buf)?;
    Ok(out_streams)
}

/// Evaluates layer glue on opened receipt values via `on_result`.
///
/// # Safety
///
/// `stage_ctx` must be null or point to a valid live `llama_context`, and all pointers inside
/// `request` and `user_data` must remain valid for the duration of the call.
pub unsafe fn eval_glue(
    stage_ctx: *mut c_void,
    scratch: &ReceiptScratch,
    stage_input: Option<ReceiptStageInput>,
    request: &ReceiptGlueRequest,
    on_result: ReceiptUbatchFn,
    user_data: *mut c_void,
) -> Result<(), ReceiptError> {
    let mut err_buf = [0 as c_char; ERR_BUF_CAP];
    let status = unsafe {
        sys::receipts::skippy_sys_receipt_eval_glue(
            stage_ctx.cast::<sys::receipts::LlamaContext>(),
            scratch.as_ptr(),
            stage_input_ptr(stage_input.as_ref()),
            ptr::from_ref(request),
            on_result,
            user_data,
            err_buf.as_mut_ptr(),
            err_buf.len(),
        )
    };
    receipt_result(status, &err_buf)
}

/// Evaluates a recurrent token-mixing region on opened receipt values via `on_result`.
///
/// # Safety
///
/// `stage_ctx` must be null or point to a valid live `llama_context`, and all pointers inside
/// `request` and `user_data` must remain valid for the duration of the call.
pub unsafe fn eval_region(
    stage_ctx: *mut c_void,
    scratch: &ReceiptScratch,
    stage_input: Option<ReceiptStageInput>,
    request: &ReceiptGlueRequest,
    on_result: ReceiptUbatchFn,
    user_data: *mut c_void,
) -> Result<(), ReceiptError> {
    let mut err_buf = [0 as c_char; ERR_BUF_CAP];
    let status = unsafe {
        sys::receipts::skippy_sys_receipt_eval_region(
            stage_ctx.cast::<sys::receipts::LlamaContext>(),
            scratch.as_ptr(),
            stage_input_ptr(stage_input.as_ref()),
            ptr::from_ref(request),
            on_result,
            user_data,
            err_buf.as_mut_ptr(),
            err_buf.len(),
        )
    };
    receipt_result(status, &err_buf)
}

/// Evaluates layer-0 residual entry values for `tokens` at `pos` via `on_result`.
///
/// # Safety
///
/// `stage_ctx` must be null or point to a valid live `llama_context`, and `user_data` must remain
/// valid for the duration of the call.
pub unsafe fn eval_entry(
    stage_ctx: *mut c_void,
    scratch: &ReceiptScratch,
    tokens: &[i32],
    pos: &[i32],
    on_result: ReceiptUbatchFn,
    user_data: *mut c_void,
) -> Result<(), ReceiptError> {
    let mut err_buf = [0 as c_char; ERR_BUF_CAP];
    let status = unsafe {
        sys::receipts::skippy_sys_receipt_eval_entry(
            stage_ctx.cast::<sys::receipts::LlamaContext>(),
            scratch.as_ptr(),
            slice_ptr(tokens),
            tokens.len(),
            slice_ptr(pos),
            pos.len(),
            on_result,
            user_data,
            err_buf.as_mut_ptr(),
            err_buf.len(),
        )
    };
    receipt_result(status, &err_buf)
}
