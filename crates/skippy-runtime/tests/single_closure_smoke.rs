//! One process, one llama.cpp closure, two consumers: skippy-ffi, the staged
//! ABI the runtime drives, and skippy_api (`skippy`, the embedding, rerank and
//! encoder facade) both call into it, and neither brings a second copy.
//!
//! A static build (`--no-default-features`) links skippy-ffi's closure plus
//! skippy-sys's `shared-stage-closure`: skippy_llama compiles against the same
//! llama.cpp headers and links no archive of its own. A dynamic build
//! (`--features dynamic-native-runtime`) links skippy-sys's `dynamic-loader`
//! stubs instead, and `skippy_runtime::load_native_runtime_libraries` binds
//! them to the bundle it loads. Without `SKIPPY_NATIVE_RUNTIME_BUNDLE_DIR`
//! that variant prints `BLOCKED` and exits 0, having touched no native symbol;
//! it is never skipped silently.

#[cfg(feature = "dynamic-native-runtime")]
#[path = "../src/test_support/libraries.rs"]
mod libraries;

#[test]
fn one_process_hosts_skippy_ffi_and_skippy_api() {
    #[cfg(feature = "dynamic-native-runtime")]
    if !load_bundle_or_report_blocked() {
        return;
    }

    // skippy-ffi's view of the ggml backend registry: the closure's devices
    // and its own ABI, reached through the staged entry points.
    let before = device_identities();
    assert!(
        !before.is_empty(),
        "the closure registered no backend device"
    );
    assert!(
        skippy_ffi::try_abi_features().is_some(),
        "skippy_abi_features through skippy-ffi"
    );

    // skippy_api's backend through the same closure. Nothing here needs a
    // model: the probe and the failed load are real calls into skippy_llama,
    // which is where every llama_* and skippy_* entry point it references
    // resolves, from the closure or from the bound stubs.
    let runtime = skippy::Runtime::new().expect("skippy_api runtime over the closure");
    assert_eq!(
        runtime.model_family("/nonexistent/single-closure-smoke.gguf"),
        skippy::ModelFamily::Unknown
    );
    let failure = runtime
        .load_model("/nonexistent/single-closure-smoke.gguf")
        .err()
        .expect("a model that does not exist fails to load");
    assert!(
        matches!(failure, skippy::RuntimeError::LoadFailed { .. }),
        "a missing model is a load failure, got {failure}"
    );
    assert!(
        runtime
            .plan_stages("/nonexistent/single-closure-smoke.gguf", 2)
            .is_err(),
        "a plan over a missing model is rejected"
    );

    // skippy_api just initialised the same llama.cpp skippy-ffi enumerates:
    // the registry it sees is the one skippy-ffi saw, with nothing added.
    assert_eq!(
        before,
        device_identities(),
        "the device registry changed under skippy_api"
    );
}

/// Device names and types, not the whole record: free memory legitimately
/// moves between two reads of the same device.
fn device_identities() -> Vec<(String, skippy_runtime::BackendDeviceType)> {
    skippy_runtime::backend_devices()
        .expect("backend devices through skippy-ffi")
        .into_iter()
        .map(|device| (device.name, device.device_type))
        .collect()
}

/// Loads and binds the bundle `SKIPPY_NATIVE_RUNTIME_BUNDLE_DIR` names. False,
/// after printing the `BLOCKED` line, when the variable is unset: the caller
/// must then stop before its first native call.
#[cfg(feature = "dynamic-native-runtime")]
fn load_bundle_or_report_blocked() -> bool {
    use std::path::PathBuf;

    let Some(bundle) = std::env::var_os("SKIPPY_NATIVE_RUNTIME_BUNDLE_DIR").map(PathBuf::from)
    else {
        println!("BLOCKED: SKIPPY_NATIVE_RUNTIME_BUNDLE_DIR unset, no native symbol was touched");
        return false;
    };
    let libraries = libraries::discover_libraries(&bundle);
    assert!(
        !libraries.is_empty(),
        "no runtime libraries under {}",
        bundle.display()
    );
    // SAFETY: every library comes from the one bundle the variable names, so
    // they belong to the same runtime artifact, and the loader checks its ABI.
    unsafe { skippy_runtime::load_native_runtime_libraries(&libraries) }
        .expect("load the bundle, then bind skippy_api's llama.cpp entry points to it");
    assert!(
        skippy_runtime::native_runtime_loaded(),
        "skippy-ffi reports the bundle loaded"
    );
    true
}
