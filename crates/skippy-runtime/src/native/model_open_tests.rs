use super::{RuntimeConfig, StageModel};
use anyhow::{Context, Result, ensure};
use std::sync::atomic::{AtomicUsize, Ordering};

static UNLOADS: AtomicUsize = AtomicUsize::new(0);

unsafe extern "C" fn observe_unload(
    _: *mut std::ffi::c_void,
    event: *const skippy::RuntimeEventV1,
) {
    // SAFETY: the native reporter lends the record until its callback returns.
    if let Some(event) = unsafe { event.as_ref() }
        && event.kind == skippy::RUNTIME_EVENT_KIND_UNLOAD_COMPLETED
        && event.model_id != 0
    {
        UNLOADS.fetch_add(1, Ordering::Relaxed);
    }
}

struct Reporter;

impl Drop for Reporter {
    fn drop(&mut self) {
        // SAFETY: clearing waits for callbacks before the test ends.
        skippy::clear_runtime_event_callback();
    }
}

#[test]
#[ignore = "requires SKIPPY_CORRECTNESS_MODEL and a native runtime"]
fn rejected_projector_unloads_the_opened_model() -> Result<()> {
    crate::test_support::require_native_runtime();
    let path = std::env::var_os("SKIPPY_CORRECTNESS_MODEL")
        .context("SKIPPY_CORRECTNESS_MODEL is required")?;
    let layers = crate::ModelInfo::open(&path)?
        .tensors()?
        .iter()
        .filter_map(|tensor| tensor.layer_index)
        .max()
        .context("fixture has no layers")?
        + 1;
    ensure!(
        skippy::runtime_events_supported(),
        "native runtime events unavailable"
    );
    // SAFETY: `observe_unload` is async-safe, read-only, and cleared before unload checks finish.
    unsafe { skippy::set_runtime_event_callback(Some(observe_unload), std::ptr::null_mut()) };
    let _reporter = Reporter;
    UNLOADS.store(0, Ordering::Relaxed);
    let config = RuntimeConfig {
        layer_end: layers,
        ctx_size: 128,
        lane_count: 1,
        selected_backend_device: Some("CPU".into()),
        // Reject after native model allocation, before loading a projector.
        projector_path: Some("invalid\0projector.gguf".into()),
        ..RuntimeConfig::default()
    };
    let error = StageModel::open(path, &config)
        .err()
        .context("invalid projector unexpectedly loaded")?;
    ensure!(error.to_string().contains("interior NUL"), "{error:#}");
    ensure!(
        UNLOADS.load(Ordering::Relaxed) == 1,
        "projector refusal did not unload its native model"
    );
    Ok(())
}
