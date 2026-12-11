use std::ffi::{CString, c_char};

#[cfg(feature = "dynamic-runtime")]
use crate::dynamic;
#[cfg(not(feature = "dynamic-runtime"))]
use crate::static_bindings;

use crate::Opaque;
#[cfg(not(feature = "dynamic-runtime"))]
use crate::{LlamaPerfContextData, LlamaPerfContextFn};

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

impl std::fmt::Display for NativeRuntimeLoadError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Load(message) => write!(f, "{message}"),
            Self::AlreadyLoaded => write!(f, "native runtime library is already loaded"),
        }
    }
}

impl std::error::Error for NativeRuntimeLoadError {}

/// Probes native ABI capabilities exposed by the loaded runtime via
/// `llama_*` symbols. Returns `None` in dynamic mode before a runtime is loaded.
pub fn try_abi_features() -> Option<u64> {
    #[cfg(feature = "dynamic-runtime")]
    if !dynamic::native_runtime_loaded() {
        return None;
    }
    let mut mask = crate::FEATURE_STAGE_PLAN
        | crate::FEATURE_BACKEND_DEVICES
        | crate::FEATURE_NATIVE_MTP_N1
        | crate::FEATURE_NGRAM_CACHE_DRAFT
        | crate::FEATURE_MTP_MULTIMODAL
        | crate::FEATURE_ITERATION_BATCH
        | crate::FEATURE_ACTIVATION_BOUNDARY
        | crate::FEATURE_CACHEGEN_KV_PAGE;
    if crate::native_symbol::LLAMA_SET_RUNTIME_EVENT_CALLBACK.present()
        && crate::native_symbol::LLAMA_CLEAR_RUNTIME_EVENT_CALLBACK.present()
    {
        mask |= crate::FEATURE_RUNTIME_EVENTS | crate::FEATURE_RUNTIME_EVENT_REPORTER;
    }
    if crate::native_symbol::LLAMA_EMIT_RUNTIME_EVENT_V1.present() {
        mask |= crate::FEATURE_MODEL_LOAD_EVENTS_V2
            | crate::FEATURE_KV_EVENTS
            | crate::FEATURE_DEVICE_EVENTS
            | crate::FEATURE_DIAGNOSTIC_EVENTS
            | crate::FEATURE_UNLOAD_EVENTS;
    }
    Some(mask)
}

/// Returns the active native ABI capability bitmask.
pub fn abi_features() -> u64 {
    try_abi_features().expect("native runtime library must be loaded before probing abi_features")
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
