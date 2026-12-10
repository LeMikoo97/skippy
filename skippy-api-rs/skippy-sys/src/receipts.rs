//! Raw C-ABI receipt declarations bridging `include/llama-receipt.h` and
//! `skippy::llama::*` via `cpp/receipts_bridge.cpp`.

use std::ffi::{c_char, c_void};

pub const LLAMA_RECEIPT_OK: i32 = 0;
pub const LLAMA_RECEIPT_INVALID_ARGUMENT: i32 = 1;
pub const LLAMA_RECEIPT_UNSUPPORTED: i32 = 2;
pub const LLAMA_RECEIPT_RUNTIME_ERROR: i32 = 3;

pub const RECEIPT_TENSOR_RESIDUAL: i32 = 0;
pub const RECEIPT_TENSOR_MIXING_INPUT: i32 = 1;
pub const RECEIPT_TENSOR_MIXING_STORED: i32 = 2;
pub const RECEIPT_TENSOR_MIXING_OUTPUT: i32 = 3;
pub const RECEIPT_TENSOR_MATMUL_INPUT: i32 = 4;
pub const RECEIPT_TENSOR_MATMUL_OUTPUT: i32 = 5;
pub const RECEIPT_TENSOR_EXPERT_IDS: i32 = 6;
pub const RECEIPT_TENSOR_SELECTION: i32 = 7;
pub const RECEIPT_TENSOR_SELECTION_SCORES: i32 = 8;
pub const RECEIPT_TENSOR_LOGITS: i32 = 9;
pub const RECEIPT_TENSOR_MIXING_STATE: i32 = 10;
pub const RECEIPT_TENSOR_MIXING_STATE_OUT: i32 = 11;

pub const RECEIPT_TENSOR_ROUTER: i32 = 1;

pub const RECEIPT_ATTENTION_CAUSAL: i32 = 0;
pub const RECEIPT_ATTENTION_SLIDING: i32 = 1;
pub const RECEIPT_ATTENTION_CHUNKED: i32 = 2;

pub const RECEIPT_MEMORY_CLEAR: i32 = 0;
pub const RECEIPT_MEMORY_SEQ_RM: i32 = 1;
pub const RECEIPT_MEMORY_SEQ_CP: i32 = 2;
pub const RECEIPT_MEMORY_SEQ_KEEP: i32 = 3;
pub const RECEIPT_MEMORY_SEQ_SHIFT: i32 = 4;
pub const RECEIPT_MEMORY_STATE_READ: i32 = 5;
pub const RECEIPT_MEMORY_COMPACT: i32 = 6;

pub const RECEIPT_REPLAY_DECODE: i32 = 0;
pub const RECEIPT_REPLAY_SEQ_RM: i32 = 1;

#[repr(C)]
pub struct SkippySysReceiptScratch {
    _private: [u8; 0],
}

#[repr(C)]
pub struct LlamaContext {
    _private: [u8; 0],
}

#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ReceiptMemoryEvent {
    pub op: i32,
    pub seq: i32,
    pub seq_dst: i32,
    pub p0: i32,
    pub p1: i32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct ReceiptTensor {
    pub layer: i32,
    pub kind: i32,
    pub index: i32,
    pub ggml_type: i32,
    pub flags: i32,
    pub len: i64,
    pub row_bytes: i64,
    pub n_cols: i64,
    pub values: *const c_void,
    pub name: *const c_char,
    pub digests: *const u8,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct ReceiptAttention {
    pub layer: i32,
    pub error: *const c_char,
    pub q_input: i32,
    pub k_store: i32,
    pub v_store: i32,
    pub output: i32,
    pub n_head: i32,
    pub n_head_kv: i32,
    pub head_dim_k: i32,
    pub head_dim_v: i32,
    pub scale: f32,
    pub softcap: f32,
    pub window_kind: i32,
    pub window: i32,
    pub sinks: *const f32,
    pub output_gate: i32,
    pub output_rotation_n: i32,
    pub output_rotation: *const f32,
    pub q_rounding: i32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct ReceiptUbatch {
    pub step: i64,
    pub n_tokens: i32,
    pub token: *const i32,
    pub seq: *const i32,
    pub pos: *const i32,
    pub output: *const i8,
    pub cell: *const u32,
    pub n_kv: u32,
    pub input: *const c_void,
    pub input_row_bytes: i64,
    pub input_type: i32,
    pub n_tensors: usize,
    pub tensors: *const ReceiptTensor,
    pub error: *const c_char,
    pub n_unchecked_weights: usize,
    pub unchecked_weights: *const *const c_char,
    pub n_attention: usize,
    pub attention: *const ReceiptAttention,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct ReceiptReplayStep {
    pub kind: i32,
    pub n_tokens: i32,
    pub token: *const i32,
    pub seq: *const i32,
    pub pos: *const i32,
    pub output: *const i8,
    pub cell: *const u32,
    pub n_kv: u32,
    pub input: *const c_void,
    pub input_row_bytes: i64,
    pub input_type: i32,
    pub p0: i32,
    pub p1: i32,
    pub capture: i32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct ReceiptAnchor {
    pub step: usize,
    pub seq: i32,
    pub pos: i32,
    pub layer: i32,
    pub kind: i32,
    pub index: i32,
    pub len: i64,
    pub values: *const f32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct ReceiptGlueValue {
    pub kind: i32,
    pub index: i32,
    pub ggml_type: i32,
    pub len: i64,
    pub values: *const c_void,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct ReceiptGlueRequest {
    pub layer: i32,
    pub n_cols: i32,
    pub pos: *const i32,
    pub residual: *const f32,
    pub residual_len: i64,
    pub n_values: usize,
    pub values: *const ReceiptGlueValue,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ReceiptStageInput {
    pub ggml_type: i32,
    pub width: i64,
}

pub type ReceiptUbatchFn = Option<unsafe extern "C" fn(user_data: *mut c_void, ubatch: *const ReceiptUbatch)>;
pub type ReceiptMemoryFn = Option<unsafe extern "C" fn(user_data: *mut c_void, event: *const ReceiptMemoryEvent)>;
pub type ReceiptStateFn =
    Option<unsafe extern "C" fn(user_data: *mut c_void, seq: i32, bytes: *const c_void, n_bytes: usize)>;

unsafe extern "C" {
    pub fn skippy_sys_receipt_runtime_source(out_ptr: *mut *const c_char, out_len: *mut usize);

    pub fn skippy_sys_receipt_stored_row_error(
        ggml_type: i32,
        stored: *const u8,
        stored_len: usize,
        computed: *const f32,
        computed_len: usize,
        out_stored_error: *mut f64,
        out_rounding_error: *mut f64,
        out_norm: *mut f64,
        err_buf: *mut c_char,
        err_cap: usize,
    ) -> i32;

    pub fn skippy_sys_receipt_scratch_new(
        out_scratch: *mut *mut SkippySysReceiptScratch,
        err_buf: *mut c_char,
        err_cap: usize,
    ) -> i32;

    pub fn skippy_sys_receipt_scratch_free(scratch: *mut SkippySysReceiptScratch);

    pub fn skippy_sys_receipt_set_recorder(
        ctx: *mut LlamaContext,
        on_ubatch: ReceiptUbatchFn,
        on_memory: ReceiptMemoryFn,
        user_data: *mut c_void,
        err_buf: *mut c_char,
        err_cap: usize,
    ) -> i32;

    pub fn skippy_sys_receipt_set_state_observer(
        ctx: *mut LlamaContext,
        on_state: ReceiptStateFn,
        user_data: *mut c_void,
        out_recurrent: *mut bool,
        err_buf: *mut c_char,
        err_cap: usize,
    ) -> i32;

    pub fn skippy_sys_receipt_flush_recorder(ctx: *mut LlamaContext, err_buf: *mut c_char, err_cap: usize) -> i32;

    pub fn skippy_sys_receipt_arm_state(ctx: *mut LlamaContext, seq: i32, err_buf: *mut c_char, err_cap: usize) -> i32;

    pub fn skippy_sys_receipt_replay(
        stage_ctx: *mut LlamaContext,
        scratch: *mut SkippySysReceiptScratch,
        stage_input: *const ReceiptStageInput,
        seq: i32,
        layers: *const i32,
        n_layers: usize,
        steps: *const ReceiptReplayStep,
        n_steps: usize,
        on_capture: ReceiptUbatchFn,
        user_data: *mut c_void,
        err_buf: *mut c_char,
        err_cap: usize,
    ) -> i32;

    pub fn skippy_sys_receipt_replay_committed(
        stage_ctx: *mut LlamaContext,
        scratch: *mut SkippySysReceiptScratch,
        stage_input: *const ReceiptStageInput,
        seq: i32,
        layers: *const i32,
        n_layers: usize,
        steps: *const ReceiptReplayStep,
        n_steps: usize,
        on_capture: ReceiptUbatchFn,
        user_data: *mut c_void,
        err_buf: *mut c_char,
        err_cap: usize,
    ) -> i32;

    pub fn skippy_sys_receipt_replay_anchored(
        stage_ctx: *mut LlamaContext,
        scratch: *mut SkippySysReceiptScratch,
        stage_input: *const ReceiptStageInput,
        seq: i32,
        layers: *const i32,
        n_layers: usize,
        steps: *const ReceiptReplayStep,
        n_steps: usize,
        anchors: *const ReceiptAnchor,
        n_anchors: usize,
        on_capture: ReceiptUbatchFn,
        user_data: *mut c_void,
        err_buf: *mut c_char,
        err_cap: usize,
    ) -> i32;

    pub fn skippy_sys_receipt_seed_replay(
        stage_ctx: *mut LlamaContext,
        scratch: *mut SkippySysReceiptScratch,
        seq: i32,
        cells: *const u32,
        n_seeded_cells: usize,
        pos: *const i32,
        n_pos: usize,
        n_cells: u32,
        err_buf: *mut c_char,
        err_cap: usize,
    ) -> i32;

    pub fn skippy_sys_receipt_seed_state(
        stage_ctx: *mut LlamaContext,
        scratch: *mut SkippySysReceiptScratch,
        seq: i32,
        bytes: *const u8,
        n_bytes: usize,
        err_buf: *mut c_char,
        err_cap: usize,
    ) -> i32;

    pub fn skippy_sys_receipt_release_scratch(
        scratch: *mut SkippySysReceiptScratch,
        err_buf: *mut c_char,
        err_cap: usize,
    ) -> i32;

    pub fn skippy_sys_receipt_read_rows(
        stage_ctx: *mut LlamaContext,
        layer: i32,
        seq: i32,
        cells: *const u32,
        n_cells: usize,
        on_rows: ReceiptUbatchFn,
        user_data: *mut c_void,
        err_buf: *mut c_char,
        err_cap: usize,
    ) -> i32;

    pub fn skippy_sys_receipt_pin_cells(
        stage_ctx: *mut LlamaContext,
        cells: *const u32,
        n_cells: usize,
        streams: *const i32,
        n_streams: usize,
        err_buf: *mut c_char,
        err_cap: usize,
    ) -> i32;

    pub fn skippy_sys_receipt_kv_streams(
        stage_ctx: *mut LlamaContext,
        out_streams: *mut u32,
        err_buf: *mut c_char,
        err_cap: usize,
    ) -> i32;

    pub fn skippy_sys_receipt_eval_glue(
        stage_ctx: *mut LlamaContext,
        scratch: *mut SkippySysReceiptScratch,
        stage_input: *const ReceiptStageInput,
        request: *const ReceiptGlueRequest,
        on_result: ReceiptUbatchFn,
        user_data: *mut c_void,
        err_buf: *mut c_char,
        err_cap: usize,
    ) -> i32;

    pub fn skippy_sys_receipt_eval_region(
        stage_ctx: *mut LlamaContext,
        scratch: *mut SkippySysReceiptScratch,
        stage_input: *const ReceiptStageInput,
        request: *const ReceiptGlueRequest,
        on_result: ReceiptUbatchFn,
        user_data: *mut c_void,
        err_buf: *mut c_char,
        err_cap: usize,
    ) -> i32;

    pub fn skippy_sys_receipt_eval_entry(
        stage_ctx: *mut LlamaContext,
        scratch: *mut SkippySysReceiptScratch,
        tokens: *const i32,
        n_tokens: usize,
        pos: *const i32,
        n_pos: usize,
        on_result: ReceiptUbatchFn,
        user_data: *mut c_void,
        err_buf: *mut c_char,
        err_cap: usize,
    ) -> i32;
}
