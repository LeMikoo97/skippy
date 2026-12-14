//! Where time goes inside native calls.
//!
//! Two native streams report what a timed call did: [`spans`] names the
//! phases of host work (llama graph build, encode, synchronize, sampling,
//! Metal library and pipeline compilation) on the thread that did it, and
//! [`gpu_commands`] reports each command buffer once the GPU has finished it.
//! Both carry the trace tag the calling thread set, and timed native calls
//! set the id their observer hands out (see [`crate::native_timing`]), so a
//! consumer can place everything a call caused under it.
//!
//! The underlying [`skippy::TraceCollector`] captures records into bounded
//! lock-free rings inside `skippy_api`; consumers drain them on their own
//! thread. Installation is deferred to the first timed native call after
//! [`request_native_tracing`], when the runtime library is certainly loaded,
//! and is itself observed as a native call: enabling reaches every backend,
//! and initialising Metal compiles its kernel libraries there.

use std::cell::Cell;
use std::collections::HashSet;
use std::sync::atomic::{AtomicU8, Ordering};
use std::sync::{Mutex, OnceLock, PoisonError};

pub mod gpu_commands;
pub mod spans;

const UNREQUESTED: u8 = 0;
const REQUESTED: u8 = 1;
const INSTALLING: u8 = 2;
const ACTIVE: u8 = 3;
const UNAVAILABLE: u8 = 4;

static STATE: AtomicU8 = AtomicU8::new(UNREQUESTED);
static COLLECTOR: OnceLock<skippy::TraceCollector> = OnceLock::new();

thread_local! {
    /// The tag this thread last set, so a call nested in another (a native
    /// callback into Rust that calls back down) can restore its caller's.
    static TAG: Cell<u64> = const { Cell::new(0) };
}

/// Ask for native spans and GPU command timing. Nothing is installed until
/// the next timed native call; with no call observer, never.
pub fn request_native_tracing() {
    let _ = STATE.compare_exchange(UNREQUESTED, REQUESTED, Ordering::AcqRel, Ordering::Acquire);
}

/// Whether the runtime is reporting native spans.
pub fn native_tracing_active() -> bool {
    STATE.load(Ordering::Acquire) == ACTIVE
}

pub(super) fn collector() -> Option<&'static skippy::TraceCollector> {
    COLLECTOR.get()
}

/// Install the native collector if tracing was requested and nobody has yet.
/// One caller installs; calls racing it on other threads run untagged.
pub(crate) fn ensure_installed() {
    if STATE
        .compare_exchange(REQUESTED, INSTALLING, Ordering::AcqRel, Ordering::Acquire)
        .is_ok()
    {
        let state = if install() { ACTIVE } else { UNAVAILABLE };
        STATE.store(state, Ordering::Release);
    }
}

/// Tag native spans and GPU work this thread causes from now on, returning
/// the tag it replaces; 0 stops tagging. The native tag is untouched unless
/// tracing is active.
pub(crate) fn swap_tag(tag: u64) -> u64 {
    let previous = TAG.with(|current| current.replace(tag));
    if STATE.load(Ordering::Acquire) == ACTIVE
        && let Some(collector) = COLLECTOR.get()
    {
        let trace_tag = skippy::TraceTag::new(tag).unwrap_or_else(|_| skippy::TraceTag::none());
        let _ = collector.set_trace_tag(trace_tag);
    }
    previous
}

fn install() -> bool {
    let Ok(mut collector) = skippy::TraceCollector::new() else {
        return false;
    };
    let ok = crate::native_timing::timed_with_id("skippy_enable_backend_tracing", |id| {
        // Kernel libraries compiled while enabling land under this call.
        if let Ok(tag) = skippy::TraceTag::new(id) {
            let _ = collector.set_trace_tag(tag);
        }
        let enabled = collector.enable_backend_tracing().is_ok();
        let _ = collector.clear_trace_tag();
        enabled
    });
    if ok {
        let _ = COLLECTOR.set(collector);
    }
    ok
}

fn known_static_str(text: &str) -> Option<&'static str> {
    Some(match text {
        "MTL" => "MTL",
        "CPU" => "CPU",
        "BLAS" => "BLAS",
        "CUDA" => "CUDA",
        "ROCm" => "ROCm",
        "MUSA" => "MUSA",
        "nodes" => "nodes",
        "bytes" => "bytes",
        "tokens" => "tokens",
        "cells" => "cells",
        "requests" => "requests",
        "layers" => "layers",
        "llama.decode" => "llama.decode",
        "llama.encode" => "llama.encode",
        "llama.graph_build" => "llama.graph_build",
        "llama.graph_compute" => "llama.graph_compute",
        "llama.sched_reserve" => "llama.sched_reserve",
        "llama.sample" => "llama.sample",
        "skippy.sample" => "skippy.sample",
        "skippy.batch_prepare" => "skippy.batch_prepare",
        "skippy.batch_outputs" => "skippy.batch_outputs",
        "mtl.pipeline_compile" => "mtl.pipeline_compile",
        "mtl.library_compile" => "mtl.library_compile",
        "mtl.buffer_alloc" => "mtl.buffer_alloc",
        "cuda.buffer_alloc" => "cuda.buffer_alloc",
        "rocm.buffer_alloc" => "rocm.buffer_alloc",
        "musa.buffer_alloc" => "musa.buffer_alloc",
        "ggml.buffer_alloc" => "ggml.buffer_alloc",
        "ggml.buffer_usage" => "ggml.buffer_usage",
        "ggml.buffer_free" => "ggml.buffer_free",
        _ => return None,
    })
}

/// Promote a bounded string returned by the trace collector to `'static`
/// without unbounded allocation; `fallback` when empty or the table is full.
pub(super) fn intern_static_str(text: &str, fallback: &'static str) -> &'static str {
    if text.is_empty() {
        return fallback;
    }
    if let Some(known) = known_static_str(text) {
        return known;
    }
    static INTERNED: OnceLock<Mutex<HashSet<&'static str>>> = OnceLock::new();
    const MAX_INTERNED: usize = 512;
    let cache = INTERNED.get_or_init(|| Mutex::new(HashSet::new()));
    let mut guard = cache.lock().unwrap_or_else(PoisonError::into_inner);
    if let Some(&existing) = guard.get(text) {
        return existing;
    }
    if guard.len() >= MAX_INTERNED {
        return fallback;
    }
    let leaked: &'static str = Box::leak(text.to_owned().into_boxed_str());
    guard.insert(leaked);
    leaked
}

pub(super) fn unix_nanos(value: i64) -> u64 {
    u64::try_from(value).unwrap_or(0)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tagging_without_a_request_never_touches_the_runtime() {
        // No library is loaded in unit tests; reaching the FFI would panic.
        if STATE.load(Ordering::Acquire) == UNREQUESTED {
            assert_eq!(swap_tag(7), 0);
            ensure_installed();
        }
        assert!(!native_tracing_active());
    }

    #[test]
    fn a_nested_call_restores_its_callers_tag() {
        let outer = swap_tag(11);
        assert_eq!(swap_tag(12), 11);
        assert_eq!(swap_tag(11), 12);
        assert_eq!(swap_tag(outer), 11);
    }

    #[test]
    fn static_strings_fall_back_when_missing_and_intern_custom_names() {
        assert_eq!(intern_static_str("", "gpu"), "gpu");
        assert_eq!(intern_static_str("MTL", "gpu"), "MTL");
        let custom = intern_static_str("custom.test.span", "native");
        assert_eq!(custom, "custom.test.span");
        assert!(std::ptr::eq(
            custom,
            intern_static_str("custom.test.span", "native")
        ));
    }
}
