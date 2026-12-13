use libloading::Library;
use std::{
    ffi::{c_char, c_int, c_void},
    sync::OnceLock,
};

use crate::llama_draft::{
    LlamaBatch, LlamaContextParams, LlamaDraftApi, LlamaModelParams, LlamaPos, LlamaSeqId,
    LlamaToken,
};
use crate::{
    ABI_VERSION_MAJOR, ABI_VERSION_MINOR, ABI_VERSION_PATCH, AbiVersion, LlamaLogCallback,
    LlamaModelQuantizeParams, LlamaPerfContextFn, MtmdBitmap, MtmdContext, MtmdContextParams,
    MtmdDecoderPos, MtmdGenAudioInfo, MtmdHelperBitmapWrapper, MtmdHelperDecodeBudget,
    MtmdHelperGenAudio, MtmdHelperGenAudioInput, MtmdHelperInitOpt, MtmdHelperVideo,
    MtmdInputChunkType, MtmdInputChunks, MtmdInputText, NativeRuntimeLoadError, Opaque,
    runtime_abi_supported,
};

static SYMBOLS: OnceLock<Symbols> = OnceLock::new();

pub fn native_runtime_loaded() -> bool {
    SYMBOLS.get().is_some()
}

/// Load a native runtime library and resolve the Skippy ABI symbols from it.
///
/// # Safety
///
/// The caller must ensure the library is a Skippy native runtime built for
/// the running Skippy version and Skippy ABI. Loading an arbitrary library
/// can bind incompatible C symbols and cause undefined behavior in later FFI
/// calls.
pub unsafe fn load_native_runtime_library(
    path: impl AsRef<std::path::Path>,
) -> Result<(), NativeRuntimeLoadError> {
    let symbols = unsafe { Symbols::load_paths(&[path.as_ref()]) }?;
    SYMBOLS
        .set(symbols)
        .map_err(|_| NativeRuntimeLoadError::AlreadyLoaded)
}

/// Load native runtime libraries and resolve Skippy ABI symbols from them.
///
/// Libraries are loaded in the provided order and symbols are resolved by
/// searching from the last library backwards, so dependencies should appear
/// before the primary `libllama`/`llama.dll` entry.
///
/// # Safety
///
/// The caller must ensure every library belongs to the same Skippy native
/// runtime artifact for the running Skippy version and Skippy ABI. Loading
/// arbitrary libraries can bind incompatible C symbols and cause undefined
/// behavior in later FFI calls.
pub unsafe fn load_native_runtime_libraries<I, P>(paths: I) -> Result<(), NativeRuntimeLoadError>
where
    I: IntoIterator<Item = P>,
    P: AsRef<std::path::Path>,
{
    let collected = paths
        .into_iter()
        .map(|path| path.as_ref().to_path_buf())
        .collect::<Vec<_>>();
    let symbols = unsafe { Symbols::load_paths(&collected) }?;
    SYMBOLS
        .set(symbols)
        .map_err(|_| NativeRuntimeLoadError::AlreadyLoaded)
}

fn symbols() -> &'static Symbols {
    SYMBOLS
        .get()
        .expect("Skippy native runtime library has not been loaded")
}

fn lookup_from_libraries<Sym>(libraries: &[Library], name: &[u8]) -> Option<Sym>
where
    Sym: Copy + 'static,
{
    for library in libraries.iter().rev() {
        if let Ok(symbol) = unsafe { library.get::<Sym>(name) } {
            return Some(*symbol);
        }
    }
    None
}

macro_rules! load_checked_symbol {
    ($libraries:expr, $ns:ident :: $name:ident ($($arg_ty:ty),* $(,)?) $(-> $ret:ty)?) => {{
        const _: () = {
            #[allow(dead_code)]
            fn _verify_sig<const CHECK: usize>() {
                $crate::abi_sig::verify_native_fn_ty!(
                    unsafe extern "C" fn($($arg_ty),*) $(-> $ret)?,
                    $crate::bindings::$ns::$name,
                    $(($arg_ty))*
                );
            }
        };
        lookup_from_libraries::<unsafe extern "C" fn($($arg_ty),*) $(-> $ret)?>(
            $libraries,
            concat!(stringify!($name), "\0").as_bytes(),
        )
    }};
}

fn check_runtime_abi(libraries: &[Library]) -> Result<(), NativeRuntimeLoadError> {
    let abi_version =
        load_checked_symbol!(libraries, skippy::llama_skippy_abi_version() -> AbiVersion)
            .map(|symbol| unsafe { symbol() });
    let Some(version) = abi_version else {
        return Err(NativeRuntimeLoadError::Load(
            "native runtime symbol not found: llama_skippy_abi_version".to_string(),
        ));
    };
    if !runtime_abi_supported(version) {
        return Err(NativeRuntimeLoadError::Load(format!(
            "native runtime ABI {}.{}.{} is not compatible with required ABI {}.{}.{}",
            version.major,
            version.minor,
            version.patch,
            ABI_VERSION_MAJOR,
            ABI_VERSION_MINOR,
            ABI_VERSION_PATCH,
        )));
    }
    let abi_fingerprint =
        load_checked_symbol!(libraries, skippy::llama_skippy_abi_fingerprint() -> u64)
            .map(|symbol| unsafe { symbol() });
    let Some(fingerprint) = abi_fingerprint else {
        return Err(NativeRuntimeLoadError::Load(
            "native runtime symbol not found: llama_skippy_abi_fingerprint".to_string(),
        ));
    };
    if fingerprint == 0 {
        return Err(NativeRuntimeLoadError::Load(
            "native runtime ABI fingerprint is zero".to_string(),
        ));
    }
    if crate::EXPECTED_ABI_FINGERPRINT != 0 && fingerprint != crate::EXPECTED_ABI_FINGERPRINT {
        return Err(NativeRuntimeLoadError::Load(format!(
            "native runtime ABI fingerprint 0x{fingerprint:016x} does not match expected 0x{:016x}",
            crate::EXPECTED_ABI_FINGERPRINT,
        )));
    }
    Ok(())
}

macro_rules! dynamic_symbols {
    ($($ns:ident :: $name:ident($($arg:ident: $arg_ty:ty),* $(,)?) $(-> $ret:ty)?;)+) => {
        #[allow(non_snake_case)]
        struct Symbols {
            _libraries: Vec<Library>,
            $($name: unsafe extern "C" fn($($arg_ty),*) $(-> $ret)?,)+
        }

        impl Symbols {
            unsafe fn load_paths<P>(paths: &[P]) -> Result<Self, NativeRuntimeLoadError>
            where
                P: AsRef<std::path::Path>,
            {
                if paths.is_empty() {
                    return Err(NativeRuntimeLoadError::Load(
                        "native runtime did not provide any libraries".to_string(),
                    ));
                }
                let mut libraries = Vec::with_capacity(paths.len());
                for path in paths {
                    libraries.push(
                        unsafe { crate::dynamic_library::load(path.as_ref()) }
                            .map_err(|err| NativeRuntimeLoadError::Load(err.to_string()))?,
                    );
                }
                check_runtime_abi(&libraries)?;
                $(
                    let $name = load_checked_symbol!(&libraries, $ns::$name($($arg_ty),*) $(-> $ret)?)
                        .ok_or_else(|| {
                            NativeRuntimeLoadError::Load(format!(
                                "native runtime symbol not found: {}",
                                stringify!($name),
                            ))
                        })?;
                )+
                Ok(Self {
                    _libraries: libraries,
                    $($name,)+
                })
            }
        }

        $(
            #[allow(clippy::missing_safety_doc, clippy::too_many_arguments)]
            pub unsafe fn $name($($arg: $arg_ty),*) $(-> $ret)? {
                unsafe { (symbols().$name)($($arg),*) }
            }
        )+
    };
}

dynamic_symbols! {
    llama::llama_get_embeddings_ith(ctx: *mut Opaque, index: i32) -> *mut f32;
    llama::llama_n_batch(ctx: *const Opaque) -> u32;
    llama::llama_set_embeddings(ctx: *mut Opaque, embeddings: bool);
    llama::llama_model_get_vocab(model: *const Opaque) -> *const Opaque;
    llama::llama_vocab_n_tokens(vocab: *const Opaque) -> i32;
    llama::llama_log_set(log_callback: LlamaLogCallback, user_data: *mut c_void);
    llama::ggml_log_set(log_callback: LlamaLogCallback, user_data: *mut c_void);
    llama::llama_model_quantize_default_params() -> LlamaModelQuantizeParams;
    llama::llama_model_quantize(fname_inp: *const c_char, fname_out: *const c_char, params: *const LlamaModelQuantizeParams) -> u32;
    skippy::llama_skippy_abi_version() -> AbiVersion;
    skippy::llama_skippy_abi_fingerprint() -> u64;
    mtmd::mtmd_default_marker() -> *const c_char;
    mtmd::mtmd_helper_log_set(log_callback: LlamaLogCallback, user_data: *mut c_void);
    mtmd::mtmd_context_params_default() -> MtmdContextParams;
    mtmd::mtmd_gen_audio_get_info(ctx: *const MtmdContext) -> MtmdGenAudioInfo;
    mtmd::mtmd_helper_gen_audio_init(lctx: *mut Opaque, mctx: *mut MtmdContext) -> *mut MtmdHelperGenAudio;
    mtmd::mtmd_helper_gen_audio_inp_default() -> MtmdHelperGenAudioInput;
    mtmd::mtmd_helper_gen_audio_free(ctx: *mut MtmdHelperGenAudio);
    mtmd::mtmd_helper_gen_audio_reset(ctx: *mut MtmdHelperGenAudio);
    mtmd::mtmd_helper_gen_audio_set_input(ctx: *mut MtmdHelperGenAudio, input: *const MtmdHelperGenAudioInput) -> i32;
    mtmd::mtmd_helper_gen_audio_step_prompt(ctx: *mut MtmdHelperGenAudio, n_batch: i32) -> i32;
    mtmd::mtmd_helper_gen_audio_step_gen(ctx: *mut MtmdHelperGenAudio, sampled: i32, h_state_in: *const f32, h_state_out: *mut *const f32, out_stop: *mut bool) -> i32;
    mtmd::mtmd_helper_gen_audio_get_output(ctx: *mut MtmdHelperGenAudio, out_sample_rate: *mut i32, out_data: *mut *const c_char, out_data_len: *mut usize, out_n_samples: *mut i64) -> i32;
    mtmd::mtmd_init_from_file(mmproj_fname: *const c_char, text_model: *const Opaque, ctx_params: MtmdContextParams) -> *mut MtmdContext;
    mtmd::mtmd_free(ctx: *mut MtmdContext);
    mtmd::mtmd_helper_init_opt_default() -> MtmdHelperInitOpt;
    mtmd::mtmd_helper_bitmap_init_from_buf(ctx: *const MtmdContext, buf: *const u8, len: usize, placeholder: bool, opt: MtmdHelperInitOpt) -> MtmdHelperBitmapWrapper;
    mtmd::mtmd_helper_video_free(video: *mut MtmdHelperVideo);
    mtmd::mtmd_bitmap_free(bitmap: *mut MtmdBitmap);
    mtmd::mtmd_bitmap_get_n_bytes(bitmap: *const MtmdBitmap) -> usize;
    mtmd::mtmd_input_chunks_init() -> *mut MtmdInputChunks;
    mtmd::mtmd_input_chunks_free(chunks: *mut MtmdInputChunks);
    mtmd::mtmd_tokenize(ctx: *const MtmdContext, output: *mut MtmdInputChunks, text: *const MtmdInputText, bitmaps: *const *const MtmdBitmap, n_bitmaps: usize) -> c_int;
    mtmd::mtmd_helper_get_n_tokens(chunks: *const MtmdInputChunks) -> usize;
    mtmd::mtmd_helper_get_n_pos(chunks: *const MtmdInputChunks) -> i32;
    mtmd::mtmd_input_chunks_size(chunks: *const MtmdInputChunks) -> usize;
    mtmd::mtmd_input_chunks_get(chunks: *const MtmdInputChunks, index: usize) -> *const Opaque;
    mtmd::mtmd_decode_use_mrope(ctx: *const MtmdContext) -> bool;
    mtmd::mtmd_input_chunk_get_type(chunk: *const Opaque) -> MtmdInputChunkType;
    mtmd::mtmd_input_chunk_get_n_tokens(chunk: *const Opaque) -> usize;
    mtmd::mtmd_input_chunk_get_tokens_text(chunk: *const Opaque, out_count: *mut usize) -> *const i32;
    mtmd::mtmd_input_chunk_get_tokens_image(chunk: *const Opaque) -> *const Opaque;
    mtmd::mtmd_helper_image_get_decoder_pos(image: *const Opaque, pos_0: i32, out_pos: *mut MtmdDecoderPos);
    mtmd::mtmd_helper_eval_chunks(ctx: *mut MtmdContext, lctx: *mut Opaque, chunks: *const MtmdInputChunks, n_past: i32, seq_id: i32, n_batch: i32, logits_last: bool, new_n_past: *mut i32) -> c_int;
    mtmd::mtmd_helper_eval_chunk_single(ctx: *mut MtmdContext, lctx: *mut Opaque, chunk: *const Opaque, n_past: i32, seq_id: i32, n_batch: i32, logits_last: bool, new_n_past: *mut i32) -> c_int;
    mtmd::mtmd_helper_eval_chunk_single_with_callback(ctx: *mut MtmdContext, lctx: *mut Opaque, chunk: *const Opaque, n_past: i32, seq_id: i32, n_batch: i32, logits_last: bool, new_n_past: *mut i32, callback: Option<unsafe extern "C" fn(i32, *mut c_void) -> c_int>, user_data: *mut c_void) -> c_int;
    mtmd::mtmd_helper_get_decode_budget(mmproj_fname: *const c_char, ctx_params: MtmdContextParams) -> MtmdHelperDecodeBudget;
}

// -----------------------------------------------------------------------
// Optional symbols — not required for library load.
// Older runtimes may lack these and callers must check availability first.
// -----------------------------------------------------------------------

impl Symbols {
    fn lookup_optional<Sym>(&self, name: &[u8]) -> Option<Sym>
    where
        Sym: Copy + 'static,
    {
        lookup_from_libraries(&self._libraries, name)
    }

    /// Whether `name` resolves in any loaded library, without binding a
    /// typed function pointer. Used for capability probing where the caller
    /// only needs to know a symbol exists, not call it directly.
    fn symbol_exists(&self, name: &[u8]) -> bool {
        !self.lookup_address(name).is_null()
    }

    /// The address `name` (NUL-terminated) resolves to in the loaded
    /// libraries, searched last-to-first like every typed lookup at load. Null
    /// when none of them exports it.
    fn lookup_address(&self, name: &[u8]) -> *const c_void {
        self._libraries
            .iter()
            .rev()
            .find_map(|library| unsafe { library.get::<*const c_void>(name) }.ok())
            .map_or(std::ptr::null(), |symbol| *symbol)
    }
}

/// Reports whether `name` (a NUL-terminated symbol name) resolves in the
/// loaded native runtime libraries. Used by capability probing to confirm a
/// family's required symbols before trusting its advertised feature bit.
///
/// # Panics
///
/// Panics if no native runtime library has been loaded yet (same contract as
/// every other function in this module).
pub fn symbol_present(name: &[u8]) -> bool {
    symbols().symbol_exists(name)
}

/// Resolves `name_with_nul` in the loaded native runtime libraries, searching
/// from the last library backwards as every typed lookup does at load, and
/// returns the address. Null when no runtime is loaded or none of the
/// libraries exports the name; `symbol_present` is the boolean form.
///
/// The address is untyped: a caller that stores it behind a function pointer
/// of its own choosing owns the signature check. `skippy-sys` binds the
/// `llama_*`/`ggml_*` stubs of its `skippy_llama` from here, and those were
/// compiled against the llama.cpp headers the runtime was built from.
pub fn lookup_loaded_symbol(name_with_nul: &[u8]) -> *const c_void {
    SYMBOLS.get().map_or(std::ptr::null(), |symbols| {
        symbols.lookup_address(name_with_nul)
    })
}

/// Graph reuse counters. Optional: a runtime that predates this symbol must
/// still load, since the counters are telemetry and never a correctness input.
pub fn llama_perf_context_optional() -> Option<LlamaPerfContextFn> {
    const _: () = {
        #[allow(dead_code)]
        fn _verify_sig<const CHECK: usize>() {
            crate::abi_sig::verify_native_fn_ty!(
                LlamaPerfContextFn,
                crate::bindings::llama::llama_perf_context,
                (*const Opaque)
            );
        }
    };
    static CACHE: OnceLock<Option<LlamaPerfContextFn>> = OnceLock::new();
    *CACHE.get_or_init(|| symbols().lookup_optional::<LlamaPerfContextFn>(b"llama_perf_context\0"))
}

macro_rules! optional_checked_fns {
    ($(
        $getter:ident => $ns:ident :: $name:ident ($($arg_ty:ty),* $(,)?) $(-> $ret:ty)?;
    )+) => {
        $(
            pub(crate) fn $getter() -> Option<unsafe extern "C" fn($($arg_ty),*) $(-> $ret)?> {
                static CACHE: OnceLock<Option<unsafe extern "C" fn($($arg_ty),*) $(-> $ret)?>> =
                    OnceLock::new();
                *CACHE.get_or_init(|| {
                    load_checked_symbol!(&symbols()._libraries, $ns::$name($($arg_ty),*) $(-> $ret)?)
                })
            }
        )+
    };
}

pub(crate) fn llama_model_n_embd_fn() -> Option<crate::LlamaModelNEmbdFn> {
    static CACHE: OnceLock<Option<crate::LlamaModelNEmbdFn>> = OnceLock::new();
    *CACHE.get_or_init(|| {
        symbols().lookup_optional::<crate::LlamaModelNEmbdFn>(b"llama_model_n_embd\0")
    })
}

type LlamaAdapterInitFn =
    unsafe extern "C" fn(model: *const Opaque, path: *const c_char) -> *mut Opaque;
type LlamaAdapterFreeFn = unsafe extern "C" fn(adapter: *mut Opaque);
type LlamaSetAdaptersFn = unsafe extern "C" fn(
    ctx: *mut Opaque,
    adapters: *mut *mut Opaque,
    adapter_count: usize,
    scales: *mut f32,
) -> c_int;

/// Returns the complete llama.cpp LoRA API only when all required symbols are
/// exported. Older compatible runtimes remain loadable; BigHead reports a
/// clear error if an adapter is requested from one of them.
pub(crate) fn llama_lora_adapter_api_optional()
-> Option<(LlamaAdapterInitFn, LlamaAdapterFreeFn, LlamaSetAdaptersFn)> {
    static CACHE: OnceLock<Option<(LlamaAdapterInitFn, LlamaAdapterFreeFn, LlamaSetAdaptersFn)>> =
        OnceLock::new();
    *CACHE.get_or_init(|| {
        let symbols = symbols();
        Some((
            symbols.lookup_optional(b"llama_adapter_lora_init\0")?,
            symbols.lookup_optional(b"llama_adapter_lora_free\0")?,
            symbols.lookup_optional(b"llama_set_adapters_lora\0")?,
        ))
    })
}

optional_checked_fns! {
    llama_model_is_recurrent_fn => llama::llama_model_is_recurrent(*const Opaque) -> bool;
    llama_model_is_hybrid_fn => llama::llama_model_is_hybrid(*const Opaque) -> bool;
    llama_model_is_diffusion_fn => llama::llama_model_is_diffusion(*const Opaque) -> bool;
    llama_model_meta_val_str_fn => llama::llama_model_meta_val_str(*const Opaque, *const c_char, *mut c_char, usize) -> c_int;
}

macro_rules! load_llama_draft_api {
    ($(
        $(#[$meta:meta])*
        $field:ident => $native:ident($($arg:ident: $arg_ty:ty),* $(,)?) $(-> $ret:ty)?;
    )+) => {
        /// Upstream draft-context entry points. Optional as a set: a runtime that does
        /// not export every one of them cannot host an external draft context.
        pub(crate) fn llama_draft_api() -> Option<&'static LlamaDraftApi> {
            static CACHE: OnceLock<Option<LlamaDraftApi>> = OnceLock::new();
            CACHE
                .get_or_init(|| {
                    let symbols = symbols();
                    Some(LlamaDraftApi {
                        $(
                            $field: symbols.lookup_optional::<unsafe extern "C" fn($($arg_ty),*) $(-> $ret)?>(
                                concat!(stringify!($native), "\0").as_bytes(),
                            )?,
                        )+
                    })
                })
                .as_ref()
        }
    };
}

crate::llama_draft::for_each_llama_draft_entry!(load_llama_draft_api);
