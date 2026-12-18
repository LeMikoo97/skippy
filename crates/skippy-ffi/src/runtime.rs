use std::{
    ffi::{CStr, CString, c_char},
    ptr::NonNull,
};

#[cfg(feature = "dynamic-runtime")]
use crate::dynamic;
#[cfg(not(feature = "dynamic-runtime"))]
use crate::static_bindings;

use crate::{Error, Model, Opaque, RuntimeConfig, SkippyRuntimeEventReporterV1, Status};
#[cfg(not(feature = "dynamic-runtime"))]
use crate::{
    LlamaPerfContextData, LlamaPerfContextFn, SkippyDecodeStepSampledMtpFn,
    SkippyModelAttachMtpDraftModelFn, SkippyModelLlamaContextFn, SkippyOutputHeadProjectorArgmaxFn,
    SkippyOutputHeadProjectorCreateFn, SkippyOutputHeadProjectorFreeFn,
    SkippySessionExportResidentFullStateFn, SkippySetGpuCommandTimingCallbackFn,
    SkippySetNativeSpanCallbackFn, SkippySetTraceTagFn, SkippyVerifyBatchSampledFn,
};

#[cfg(not(feature = "dynamic-runtime"))]
/// Mark the statically linked native runtime as already available.
pub fn native_runtime_loaded() -> bool {
    true
}

#[cfg(not(feature = "dynamic-runtime"))]
/// No-op for statically linked builds.
///
/// # Safety
///
/// Static builds resolve the native ABI at process link/load time, so this
/// function does not dereference the supplied path or mutate loader state.
pub unsafe fn load_native_runtime_library(
    _path: impl AsRef<std::path::Path>,
) -> Result<(), NativeRuntimeLoadError> {
    Ok(())
}

#[cfg(not(feature = "dynamic-runtime"))]
/// No-op for statically linked builds.
///
/// # Safety
///
/// Static builds resolve the native ABI at process link/load time, so this
/// function does not dereference the supplied paths or mutate loader state.
pub unsafe fn load_native_runtime_libraries<I, P>(_paths: I) -> Result<(), NativeRuntimeLoadError>
where
    I: IntoIterator<Item = P>,
    P: AsRef<std::path::Path>,
{
    Ok(())
}

#[derive(Debug)]
pub enum NativeRuntimeLoadError {
    Load(String),
    AlreadyLoaded,
}

/// Signature of llama.cpp's `llama_model_n_embd`.
pub type LlamaModelNEmbdFn = unsafe extern "C" fn(model: *const Opaque) -> i32;

/// `llama_model_n_embd` for the runtime in use, or `None` when an older
/// compatible runtime does not export it.
pub fn llama_model_n_embd_fn() -> Option<LlamaModelNEmbdFn> {
    #[cfg(feature = "dynamic-runtime")]
    {
        dynamic::llama_model_n_embd_fn()
    }
    #[cfg(not(feature = "dynamic-runtime"))]
    {
        Some(static_bindings::llama_model_n_embd)
    }
}

/// A llama.cpp LoRA adapter loaded for one model. The adapter must be applied
/// only to contexts created from that model and must outlive every context
/// using it.
pub struct LlamaLoraAdapter {
    raw: NonNull<Opaque>,
    free: unsafe extern "C" fn(*mut Opaque),
    set: unsafe extern "C" fn(*mut Opaque, *mut *mut Opaque, usize, *mut f32) -> i32,
}

impl LlamaLoraAdapter {
    /// Loads a GGUF LoRA adapter for `model`.
    ///
    /// # Safety
    ///
    /// `model` must be a live llama.cpp model from the currently loaded runtime.
    pub unsafe fn load(model: *const Opaque, path: &CStr) -> Result<Self, String> {
        if model.is_null() {
            return Err("cannot load a LoRA adapter for a null model".into());
        }
        #[cfg(feature = "dynamic-runtime")]
        let (init, free, set) = dynamic::llama_lora_adapter_api_optional().ok_or_else(|| {
            "loaded llama.cpp runtime does not export the LoRA adapter API".to_string()
        })?;
        #[cfg(not(feature = "dynamic-runtime"))]
        let (init, free, set) = (
            static_bindings::llama_adapter_lora_init,
            static_bindings::llama_adapter_lora_free,
            static_bindings::llama_set_adapters_lora,
        );

        // SAFETY: the caller guarantees the model belongs to this runtime;
        // `path` is NUL-terminated and remains valid for the duration of init.
        let raw = NonNull::new(unsafe { init(model, path.as_ptr()) }).ok_or_else(|| {
            format!(
                "llama.cpp could not load LoRA adapter {}",
                path.to_string_lossy()
            )
        })?;
        Ok(Self { raw, free, set })
    }

    /// Applies this adapter to one llama.cpp context at the requested scale.
    ///
    /// # Errors
    ///
    /// Returns an error when llama.cpp rejects the adapter for this context.
    ///
    /// # Safety
    ///
    /// `context` must be a live llama.cpp context created from the model used
    /// to load this adapter, and must not be concurrently mutated.
    pub unsafe fn apply(&self, context: *mut Opaque, scale: f32) -> Result<(), String> {
        if context.is_null() {
            return Err("cannot apply a LoRA adapter to a null context".into());
        }
        if !scale.is_finite() {
            return Err("LoRA adapter scale must be finite".into());
        }
        let mut adapter = self.raw.as_ptr();
        let mut scale = scale;
        // SAFETY: the caller guarantees context/model identity and exclusive
        // context access; the adapter remains owned by `self`.
        let status = unsafe { (self.set)(context, &mut adapter, 1, &mut scale) };
        if status != 0 {
            return Err(format!(
                "llama.cpp rejected the LoRA adapter (status {status})"
            ));
        }
        Ok(())
    }

    /// Removes every LoRA adapter from one llama.cpp context.
    ///
    /// # Safety
    ///
    /// `context` must be a live llama.cpp context created from the model used
    /// to load this adapter, and must not be concurrently mutated.
    pub unsafe fn clear(&self, context: *mut Opaque) -> Result<(), String> {
        if context.is_null() {
            return Err("cannot clear LoRA adapters from a null context".into());
        }
        // SAFETY: an empty list is how llama.cpp clears a context's adapters;
        // it reads no adapter or scale entry when `n_adapters` is zero.
        let status = unsafe { (self.set)(context, std::ptr::null_mut(), 0, std::ptr::null_mut()) };
        if status != 0 {
            return Err(format!(
                "llama.cpp did not clear the LoRA adapter (status {status})"
            ));
        }
        Ok(())
    }
}

impl Drop for LlamaLoraAdapter {
    fn drop(&mut self) {
        // SAFETY: `raw` is the unique adapter handle returned by init and is
        // freed once, before its owning model is released by StageModelInner.
        unsafe { (self.free)(self.raw.as_ptr()) };
    }
}

impl std::fmt::Display for NativeRuntimeLoadError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Load(message) => write!(f, "{message}"),
            Self::AlreadyLoaded => write!(f, "native runtime library is already loaded"),
        }
    }
}

impl std::error::Error for NativeRuntimeLoadError {}

#[cfg(feature = "dynamic-runtime")]
/// Returns the skippy ABI feature bitmask.
/// Requires the native runtime to be loaded first (checked by caller).
pub fn skippy_abi_features() -> u64 {
    try_abi_features().expect("skippy_abi_features not available in loaded runtime")
}

/// Returns the Skippy ABI feature bitmask when the loaded dynamic runtime
/// exports feature probing.
#[cfg(feature = "dynamic-runtime")]
pub fn try_abi_features() -> Option<u64> {
    dynamic::skippy_abi_features_optional().map(|features| unsafe { features() })
}

/// Returns the active Skippy ABI feature bitmask through a safe Rust wrapper.
#[cfg(feature = "dynamic-runtime")]
pub fn abi_features() -> u64 {
    skippy_abi_features()
}

/// A Clef read with an optional cooperative native abort callback.
pub type ClefReadCancellableFn = unsafe extern "C" fn(
    model: *mut crate::ClefModel,
    request_json: *const c_char,
    request_len: usize,
    out_scores: *mut f32,
    capacity: usize,
    out_score_count: *mut usize,
    abort_callback: crate::bindings::skippy::skippy_clef_abort_callback,
    abort_user_data: *mut std::ffi::c_void,
    out_error: *mut *mut Error,
) -> Status;

/// Returns the cancellable Clef entry point when present in the runtime.
pub fn skippy_clef_read_cancellable_fn() -> Option<ClefReadCancellableFn> {
    #[cfg(feature = "dynamic-runtime")]
    {
        dynamic::skippy_clef_read_cancellable_fn()
    }
    #[cfg(not(feature = "dynamic-runtime"))]
    {
        Some(static_bindings::skippy_clef_read_cancellable)
    }
}

/// A DiffusionGemma read with an optional cooperative native abort callback.
pub type SystemOneReadCancellableFn = unsafe extern "C" fn(
    model: *mut Model,
    prompt_tokens: *const i32,
    prompt_token_count: usize,
    canvas_tokens: *const i32,
    canvas_token_count: usize,
    label_token_ids: *const i32,
    label_token_count: usize,
    slots: *const crate::SystemOneSlot,
    slot_count: usize,
    out_probabilities: *mut f32,
    output_capacity: usize,
    out_output_count: *mut usize,
    abort_callback: crate::bindings::skippy::skippy_system_one_abort_callback,
    abort_user_data: *mut std::ffi::c_void,
    out_error: *mut *mut Error,
) -> Status;

/// Returns the cancellable DiffusionGemma entry point when present.
pub fn skippy_system_one_read_cancellable_fn() -> Option<SystemOneReadCancellableFn> {
    #[cfg(feature = "dynamic-runtime")]
    {
        dynamic::skippy_system_one_read_cancellable_fn()
    }
    #[cfg(not(feature = "dynamic-runtime"))]
    {
        Some(static_bindings::skippy_system_one_read_cancellable)
    }
}

/// Reports whether the loaded model uses recurrent state when the native
/// runtime exposes the corresponding llama.cpp capability probe.
///
/// `None` is the fail-closed result for an older compatible runtime that does
/// not export this optional upstream symbol.
///
/// # Safety
///
/// `model` must be a valid llama.cpp model pointer owned by the loaded runtime.
pub unsafe fn llama_model_is_recurrent(model: *const Opaque) -> Option<bool> {
    #[cfg(feature = "dynamic-runtime")]
    {
        dynamic::llama_model_is_recurrent_fn().map(|probe| unsafe { probe(model) })
    }
    #[cfg(not(feature = "dynamic-runtime"))]
    {
        Some(unsafe { static_bindings::llama_model_is_recurrent(model.cast()) })
    }
}

/// Reports whether the loaded model uses hybrid state when the native runtime
/// exposes the corresponding llama.cpp capability probe.
///
/// `None` is the fail-closed result for an older compatible runtime that does
/// not export this optional upstream symbol.
///
/// # Safety
///
/// `model` must be a valid llama.cpp model pointer owned by the loaded runtime.
pub unsafe fn llama_model_is_hybrid(model: *const Opaque) -> Option<bool> {
    #[cfg(feature = "dynamic-runtime")]
    {
        dynamic::llama_model_is_hybrid_fn().map(|probe| unsafe { probe(model) })
    }
    #[cfg(not(feature = "dynamic-runtime"))]
    {
        Some(unsafe { static_bindings::llama_model_is_hybrid(model.cast()) })
    }
}

/// Reads a string-valued GGUF metadata entry from the loaded model when the
/// native runtime exposes the corresponding upstream accessor.
///
/// Returns `None` for an older compatible runtime that does not export this
/// optional upstream symbol or for a missing key, matching the upstream
/// `llama_model_meta_val_str` contract of returning -1 and writing `'\0'`.
///
/// # Safety
///
/// `model` must be a valid llama.cpp model pointer owned by the loaded runtime.
pub unsafe fn llama_model_meta_val_str(model: *const Opaque, key: &str) -> Option<String> {
    let key = CString::new(key).ok()?;
    // Upstream truncates at buf_size and always NUL-terminates, so a truncated
    // read reports the required length; retry once with that exact size.
    let mut buf = vec![0u8; 128];
    loop {
        #[cfg(feature = "dynamic-runtime")]
        let written = {
            let probe = dynamic::llama_model_meta_val_str_fn()?;
            unsafe {
                probe(
                    model,
                    key.as_ptr(),
                    buf.as_mut_ptr().cast::<c_char>(),
                    buf.len(),
                )
            }
        };
        #[cfg(not(feature = "dynamic-runtime"))]
        let written = unsafe {
            static_bindings::llama_model_meta_val_str(
                model.cast(),
                key.as_ptr(),
                buf.as_mut_ptr().cast::<c_char>(),
                buf.len(),
            )
        };
        if written < 0 {
            return None;
        }
        let written = usize::try_from(written).expect("upstream returns a non-negative length");
        if written < buf.len() {
            break;
        }
        buf.resize(written + 1, 0);
    }
    let end = buf.iter().position(|&byte| byte == 0).unwrap_or(buf.len());
    Some(String::from_utf8_lossy(&buf[..end]).into_owned())
}

/// Reports whether the loaded model is diffusion-based when the native runtime
/// exposes the corresponding llama.cpp capability probe.
///
/// `None` is the fail-closed result for an older compatible runtime that does
/// not export this optional upstream symbol.
///
/// # Safety
///
/// `model` must be a valid llama.cpp model pointer owned by the loaded runtime.
pub unsafe fn llama_model_is_diffusion(model: *const Opaque) -> Option<bool> {
    #[cfg(feature = "dynamic-runtime")]
    {
        dynamic::llama_model_is_diffusion_fn().map(|probe| unsafe { probe(model) })
    }
    #[cfg(not(feature = "dynamic-runtime"))]
    {
        Some(unsafe { static_bindings::llama_model_is_diffusion(model.cast()) })
    }
}

/// Returns the statically linked Skippy ABI feature bitmask.
#[cfg(not(feature = "dynamic-runtime"))]
pub fn try_abi_features() -> Option<u64> {
    // SAFETY: the statically linked ABI exposes this nullary query with no
    // caller-owned pointers or lifetime requirements.
    Some(unsafe { static_bindings::skippy_abi_features() })
}

/// Returns the statically linked Skippy ABI feature bitmask.
#[cfg(not(feature = "dynamic-runtime"))]
pub fn abi_features() -> u64 {
    // SAFETY: the statically linked ABI exposes this nullary query with no
    // caller-owned pointers or lifetime requirements.
    unsafe { static_bindings::skippy_abi_features() }
}

#[cfg(not(feature = "dynamic-runtime"))]
pub fn skippy_model_attach_mtp_draft_model_fn() -> Option<SkippyModelAttachMtpDraftModelFn> {
    Some(static_bindings::skippy_model_attach_mtp_draft_model)
}

#[cfg(not(feature = "dynamic-runtime"))]
pub fn skippy_decode_step_sampled_mtp_fn() -> Option<SkippyDecodeStepSampledMtpFn> {
    Some(static_bindings::skippy_decode_step_sampled_mtp)
}

#[cfg(not(feature = "dynamic-runtime"))]
pub fn skippy_session_export_resident_full_state_fn()
-> Option<SkippySessionExportResidentFullStateFn> {
    Some(static_bindings::skippy_session_export_resident_full_state)
}

#[cfg(not(feature = "dynamic-runtime"))]
pub fn skippy_verify_batch_sampled_fn() -> Option<SkippyVerifyBatchSampledFn> {
    Some(static_bindings::skippy_verify_batch_sampled)
}

#[cfg(not(feature = "dynamic-runtime"))]
pub fn skippy_model_llama_context_fn() -> Option<SkippyModelLlamaContextFn> {
    Some(static_bindings::skippy_model_llama_context)
}

#[cfg(not(feature = "dynamic-runtime"))]
pub fn skippy_output_head_projector_create_fn() -> Option<SkippyOutputHeadProjectorCreateFn> {
    Some(static_bindings::skippy_output_head_projector_create)
}

#[cfg(not(feature = "dynamic-runtime"))]
pub fn skippy_output_head_projector_free_fn() -> Option<SkippyOutputHeadProjectorFreeFn> {
    Some(static_bindings::skippy_output_head_projector_free)
}

#[cfg(not(feature = "dynamic-runtime"))]
pub fn skippy_output_head_projector_argmax_fn() -> Option<SkippyOutputHeadProjectorArgmaxFn> {
    Some(static_bindings::skippy_output_head_projector_argmax)
}

pub(crate) type SkippyModelOpenWithEventsFn = unsafe extern "C" fn(
    path: *const c_char,
    config: *const RuntimeConfig,
    reporter: *const SkippyRuntimeEventReporterV1,
    out_model: *mut *mut Model,
    out_error: *mut *mut Error,
) -> Status;

pub(crate) type SkippyModelOpenFromPartsWithEventsFn = unsafe extern "C" fn(
    paths: *const *const c_char,
    path_count: usize,
    config: *const RuntimeConfig,
    reporter: *const SkippyRuntimeEventReporterV1,
    out_model: *mut *mut Model,
    out_error: *mut *mut Error,
) -> Status;

// Static archives use the pinned ABI and may be linked without exporting
// their symbols. Reference the functions directly so the linker retains them.
#[cfg(not(feature = "dynamic-runtime"))]
pub fn skippy_model_open_with_events_fn() -> Option<SkippyModelOpenWithEventsFn> {
    Some(static_bindings::skippy_model_open_with_events)
}

#[cfg(not(feature = "dynamic-runtime"))]
pub fn skippy_model_open_from_parts_with_events_fn() -> Option<SkippyModelOpenFromPartsWithEventsFn>
{
    Some(static_bindings::skippy_model_open_from_parts_with_events)
}

pub(crate) type SkippySetRuntimeEventReporterFn =
    unsafe extern "C" fn(reporter: *const SkippyRuntimeEventReporterV1) -> Status;
pub(crate) type SkippyClearRuntimeEventReporterFn = unsafe extern "C" fn();

#[cfg(not(feature = "dynamic-runtime"))]
pub fn skippy_set_runtime_event_reporter_fn() -> Option<SkippySetRuntimeEventReporterFn> {
    Some(static_bindings::skippy_set_runtime_event_reporter)
}

#[cfg(not(feature = "dynamic-runtime"))]
pub fn skippy_clear_runtime_event_reporter_fn() -> Option<SkippyClearRuntimeEventReporterFn> {
    Some(static_bindings::skippy_clear_runtime_event_reporter)
}

#[cfg(not(feature = "dynamic-runtime"))]
pub fn skippy_set_native_span_callback_fn() -> Option<SkippySetNativeSpanCallbackFn> {
    Some(static_bindings::skippy_set_native_span_callback)
}

#[cfg(not(feature = "dynamic-runtime"))]
pub fn skippy_set_gpu_command_timing_callback_fn() -> Option<SkippySetGpuCommandTimingCallbackFn> {
    Some(static_bindings::skippy_set_gpu_command_timing_callback)
}

#[cfg(not(feature = "dynamic-runtime"))]
pub fn skippy_set_trace_tag_fn() -> Option<SkippySetTraceTagFn> {
    Some(static_bindings::skippy_set_trace_tag)
}

/// Graph reuse counters for a statically linked native runtime.
///
/// There is nothing to probe here: a static runtime either exports the symbol
/// at link time or the build fails, so the counters are always available.
#[cfg(not(feature = "dynamic-runtime"))]
pub fn llama_perf_context_optional() -> Option<LlamaPerfContextFn> {
    // The generated declaration names `*const llama_context`; the facade
    // keeps the historical `*mut Opaque` signature, so adapt at the boundary.
    unsafe extern "C" fn perf_context_shim(ctx: *mut Opaque) -> LlamaPerfContextData {
        unsafe { static_bindings::llama_perf_context(ctx.cast()) }
    }
    Some(perf_context_shim)
}
