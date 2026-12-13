//! Upstream llama.cpp context API for draft models that run beside a Skippy
//! target context.
//!
//! Some speculative drafters (for example DFlash) are ordinary upstream
//! llama.cpp models whose context borrows tensors from the target through
//! `llama_context_params::ctx_other` and consumes target hidden states captured
//! with `llama_set_embeddings_layer_inp`. Skippy's ABI does not create such
//! contexts, so the owning runtime drives them through these upstream entry
//! points directly.
//!
//! Struct layouts and function signatures are verified at compile time against
//! the generated `crate::bindings::llama` declarations so any upstream ABI
//! drift fails compilation instead of relying on unverified function-pointer
//! mirrors. All `include/llama.h` entry points keep C linkage and resolve by
//! undecorated names.

use std::ffi::c_char;

use crate::Opaque;
use crate::bindings;

pub type LlamaToken = bindings::llama::llama_token;
pub type LlamaPos = bindings::llama::llama_pos;
pub type LlamaSeqId = bindings::llama::llama_seq_id;
pub type LlamaBatch = bindings::llama::llama_batch;
pub type LlamaModelParams = bindings::llama::llama_model_params;
pub type LlamaContextParams = bindings::llama::llama_context_params;
pub type LlamaProgressCallback = bindings::llama::llama_progress_callback;
pub type GgmlSchedEvalCallback = bindings::llama::ggml_backend_sched_eval_callback;
pub type GgmlAbortCallback = bindings::llama::ggml_abort_callback;
pub type LlamaContextType = bindings::llama::llama_context_type;
pub type LlamaFlashAttnType = bindings::llama::llama_flash_attn_type;
pub type LlamaRopeType = bindings::llama::llama_rope_type;
pub type LlamaSplitMode = bindings::llama::llama_split_mode;
pub type GgmlType = bindings::llama::ggml_type;

/// `LLAMA_CONTEXT_TYPE_DEFAULT`.
pub const LLAMA_CONTEXT_TYPE_DEFAULT: LlamaContextType = LlamaContextType::Default;
/// `LLAMA_ROPE_TYPE_MROPE` (`GGML_ROPE_TYPE_MROPE`), as the raw `i32` the
/// draft model reports through `model_rope_type`.
pub const LLAMA_ROPE_TYPE_MROPE: i32 = LlamaRopeType::Mrope as i32;
/// `LLAMA_SPLIT_MODE_NONE`.
pub const LLAMA_SPLIT_MODE_NONE: LlamaSplitMode = LlamaSplitMode::None;

/// Decode a cache-type code (0 selects F32, a positive value selects that
/// ggml type ordinal) into the generated `ggml_type`.
///
/// Returns `None` for codes that are not declared `ggml_type` variants: the
/// generated enum is `#[repr(u32)]` with gaps, so an arbitrary code must
/// never be materialized unchecked. Each arm reads its discriminant from the
/// generated enum, so a header-side renumber is followed coherently and a
/// removed variant fails to compile; a newly added variant simply decodes as
/// `None` here until this table learns it, which callers propagate as an
/// error instead of undefined behavior.
pub fn ggml_type_from_cache_code(code: i32) -> Option<GgmlType> {
    use bindings::llama::ggml_type as raw;
    let value = match code {
        value if value == raw::F32 as i32 => raw::F32,
        value if value == raw::F16 as i32 => raw::F16,
        value if value == raw::Q4_0 as i32 => raw::Q4_0,
        value if value == raw::Q4_1 as i32 => raw::Q4_1,
        value if value == raw::Q5_0 as i32 => raw::Q5_0,
        value if value == raw::Q5_1 as i32 => raw::Q5_1,
        value if value == raw::Q8_0 as i32 => raw::Q8_0,
        value if value == raw::Q8_1 as i32 => raw::Q8_1,
        value if value == raw::Q2K as i32 => raw::Q2K,
        value if value == raw::Q3K as i32 => raw::Q3K,
        value if value == raw::Q4K as i32 => raw::Q4K,
        value if value == raw::Q5K as i32 => raw::Q5K,
        value if value == raw::Q6K as i32 => raw::Q6K,
        value if value == raw::Q8K as i32 => raw::Q8K,
        value if value == raw::IQ2XXS as i32 => raw::IQ2XXS,
        value if value == raw::IQ2XS as i32 => raw::IQ2XS,
        value if value == raw::IQ3XXS as i32 => raw::IQ3XXS,
        value if value == raw::IQ1S as i32 => raw::IQ1S,
        value if value == raw::IQ4NL as i32 => raw::IQ4NL,
        value if value == raw::IQ3S as i32 => raw::IQ3S,
        value if value == raw::IQ2S as i32 => raw::IQ2S,
        value if value == raw::IQ4XS as i32 => raw::IQ4XS,
        value if value == raw::I8 as i32 => raw::I8,
        value if value == raw::I16 as i32 => raw::I16,
        value if value == raw::I32 as i32 => raw::I32,
        value if value == raw::I64 as i32 => raw::I64,
        value if value == raw::F64 as i32 => raw::F64,
        value if value == raw::IQ1M as i32 => raw::IQ1M,
        value if value == raw::Bf16 as i32 => raw::Bf16,
        value if value == raw::TQ1_0 as i32 => raw::TQ1_0,
        value if value == raw::TQ2_0 as i32 => raw::TQ2_0,
        value if value == raw::Mxfp4 as i32 => raw::Mxfp4,
        value if value == raw::Nvfp4 as i32 => raw::Nvfp4,
        value if value == raw::Q1_0 as i32 => raw::Q1_0,
        value if value == raw::Q2_0 as i32 => raw::Q2_0,
        value if value == raw::F8E4M3 as i32 => raw::F8E4M3,
        _ => return None,
    };
    Some(value)
}

macro_rules! for_each_llama_draft_entry {
    ($callback:ident) => {
        $callback! {
            model_default_params => llama_model_default_params() -> LlamaModelParams;
            context_default_params => llama_context_default_params() -> LlamaContextParams;
            model_load_from_file => llama_model_load_from_file(path: *const c_char, params: LlamaModelParams) -> *mut Opaque;
            model_free => llama_model_free(model: *mut Opaque);
            init_from_model => llama_init_from_model(model: *mut Opaque, params: LlamaContextParams) -> *mut Opaque;
            free => llama_free(ctx: *mut Opaque);
            decode => llama_decode(ctx: *mut Opaque, batch: LlamaBatch) -> i32;
            get_model => llama_get_model(ctx: *const Opaque) -> *const Opaque;
            get_memory => llama_get_memory(ctx: *const Opaque) -> *mut Opaque;
            memory_seq_rm => llama_memory_seq_rm(mem: *mut Opaque, seq_id: LlamaSeqId, p0: LlamaPos, p1: LlamaPos) -> bool;
            get_logits_ith => llama_get_logits_ith(ctx: *mut Opaque, i: i32) -> *mut f32;
            n_ctx => llama_n_ctx(ctx: *const Opaque) -> u32;
            n_batch => llama_n_batch(ctx: *const Opaque) -> u32;
            n_ubatch => llama_n_ubatch(ctx: *const Opaque) -> u32;
            model_n_embd => llama_model_n_embd(model: *const Opaque) -> i32;
            model_n_layer => llama_model_n_layer(model: *const Opaque) -> i32;
            model_rope_type => llama_model_rope_type(model: *const Opaque) -> i32;
            model_get_vocab => llama_model_get_vocab(model: *const Opaque) -> *const Opaque;
            vocab_n_tokens => llama_vocab_n_tokens(vocab: *const Opaque) -> i32;
            vocab_mask => llama_vocab_mask(vocab: *const Opaque) -> LlamaToken;
            set_causal_attn => llama_set_causal_attn(ctx: *mut Opaque, causal_attn: bool);
            set_embeddings_nextn => llama_set_embeddings_nextn(ctx: *mut Opaque, value: bool, masked: bool);
            get_embeddings_nextn => llama_get_embeddings_nextn(ctx: *mut Opaque) -> *mut f32;
            set_embeddings_layer_inp => llama_set_embeddings_layer_inp(ctx: *mut Opaque, lid: u32, value: bool);
            get_embeddings_layer_inp => llama_get_embeddings_layer_inp(ctx: *mut Opaque, lid: u32) -> *mut f32;
            /// Whether the target graph publishes layer `lid`'s input when captured.
            layer_inp_published => llama_layer_inp_published(ctx: *mut Opaque, lid: u32) -> bool;
            model_target_layer_ids => llama_model_target_layer_ids(model: *const Opaque) -> *const i32;
            model_target_layer_ids_n => llama_model_target_layer_ids_n(model: *const Opaque) -> u32;
            model_dflash_selector_top_k => llama_model_dflash_selector_top_k(model: *const Opaque) -> i32;
            backend_dev_by_name => ggml_backend_dev_by_name(name: *const c_char) -> *mut Opaque;
        }
    };
}

#[cfg(feature = "dynamic-runtime")]
pub(crate) use for_each_llama_draft_entry;

macro_rules! define_llama_draft_api {
    ($(
        $(#[$meta:meta])*
        $field:ident => $native:ident($($arg:ident: $arg_ty:ty),* $(,)?) $(-> $ret:ty)?;
    )+) => {
        /// Upstream llama.cpp entry points for an external draft context.
        ///
        /// Every pointer argument and return value is an upstream llama.cpp object
        /// owned by the loaded native runtime (`llama_model`, `llama_context`,
        /// `llama_vocab`, `llama_memory_t`, or `ggml_backend_dev_t`).
        #[derive(Clone, Copy)]
        pub struct LlamaDraftApi {
            $(
                $(#[$meta])*
                pub $field: unsafe extern "C" fn($($arg: $arg_ty),*) $(-> $ret)?,
            )+
        }

        const _: () = {
            #[allow(dead_code)]
            fn _verify_draft_api_signatures<const CHECK: usize>() {
                $(
                    $crate::abi_sig::verify_native_fn_ty!(
                        unsafe extern "C" fn($($arg_ty),*) $(-> $ret)?,
                        $crate::bindings::llama::$native,
                        $(($arg_ty))*
                    );
                )+
            }
        };

        /// Returns the statically linked draft-context API.
        #[cfg(not(feature = "dynamic-runtime"))]
        pub fn llama_draft_api() -> Option<&'static LlamaDraftApi> {
            use crate::static_bindings as raw;
            static API: LlamaDraftApi = LlamaDraftApi {
                $(
                    $field: raw::$native,
                )+
            };
            Some(&API)
        }
    };
}

for_each_llama_draft_entry!(define_llama_draft_api);

/// Returns the draft-context API, or `None` when the loaded runtime does not
/// export every entry point (for example a runtime built before DFlash).
#[cfg(feature = "dynamic-runtime")]
pub fn llama_draft_api() -> Option<&'static LlamaDraftApi> {
    crate::dynamic::llama_draft_api()
}

#[cfg(all(test, target_pointer_width = "64"))]
mod tests {
    use std::mem::{offset_of, size_of};

    use super::{LlamaBatch, LlamaContextParams, LlamaModelParams};

    // Sizes and offsets measured from the pinned `include/llama.h` with a C
    // compiler on a 64-bit target.
    #[test]
    fn mirrors_match_the_pinned_upstream_layouts() {
        assert_eq!(size_of::<LlamaBatch>(), 56);

        assert_eq!(size_of::<LlamaModelParams>(), 80);
        assert_eq!(offset_of!(LlamaModelParams, tensor_split), 40);
        assert_eq!(offset_of!(LlamaModelParams, kv_overrides), 64);
        assert_eq!(offset_of!(LlamaModelParams, load_mtp), 77);

        assert_eq!(size_of::<LlamaContextParams>(), 176);
        assert_eq!(offset_of!(LlamaContextParams, flash_attn_type), 52);
        assert_eq!(offset_of!(LlamaContextParams, cb_eval), 88);
        assert_eq!(offset_of!(LlamaContextParams, type_k), 104);
        assert_eq!(offset_of!(LlamaContextParams, moe_cache_size), 112);
        assert_eq!(offset_of!(LlamaContextParams, moe_cache_cpu_share), 120);
        assert_eq!(offset_of!(LlamaContextParams, abort_callback), 128);
        assert_eq!(offset_of!(LlamaContextParams, embeddings), 144);
        assert_eq!(offset_of!(LlamaContextParams, samplers), 152);
        assert_eq!(offset_of!(LlamaContextParams, ctx_other), 168);
    }
}
