//! Typed FFI handles, indices, and execution policy for DFlash drafts.

use std::ptr::NonNull;

use skippy_ffi::Opaque;
use skippy_ffi::llama_draft::{LlamaDraftDeviceApi, LlamaDraftSamplingApi};

/// Non-null pointer to an upstream target `llama_context`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct TargetContextPtr(NonNull<Opaque>);

impl TargetContextPtr {
    pub(crate) fn new(raw: *mut Opaque) -> Option<Self> {
        NonNull::new(raw).map(Self)
    }

    pub(crate) const fn as_ptr(self) -> *mut Opaque {
        self.0.as_ptr()
    }
}

/// Non-null pointer to an upstream draft `llama_context`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct DraftContextPtr(NonNull<Opaque>);

impl DraftContextPtr {
    pub(crate) const fn from_non_null(raw: NonNull<Opaque>) -> Self {
        Self(raw)
    }

    #[cfg(test)]
    pub(crate) fn new(raw: *mut Opaque) -> Option<Self> {
        NonNull::new(raw).map(Self)
    }

    pub(crate) const fn as_ptr(self) -> *mut Opaque {
        self.0.as_ptr()
    }
}

/// Owned upstream `llama_batch_ext` freed on drop.
pub(crate) struct BatchExtPtr {
    raw: NonNull<Opaque>,
    api: LlamaDraftDeviceApi,
}

impl BatchExtPtr {
    pub(crate) unsafe fn init(api: LlamaDraftDeviceApi, draft: DraftContextPtr) -> Option<Self> {
        let raw = NonNull::new(unsafe { (api.batch_init)(draft.as_ptr()) })?;
        Some(Self { raw, api })
    }

    pub(crate) const fn as_ptr(&self) -> *mut Opaque {
        self.raw.as_ptr()
    }
}

impl Drop for BatchExtPtr {
    fn drop(&mut self) {
        unsafe { (self.api.batch_free)(self.raw.as_ptr()) };
    }
}

/// Owned upstream `llama_sampler` chain freed on drop.
pub(crate) struct SamplerPtr {
    raw: NonNull<Opaque>,
    api: LlamaDraftSamplingApi,
}

impl SamplerPtr {
    pub(crate) unsafe fn from_raw(api: LlamaDraftSamplingApi, raw: *mut Opaque) -> Option<Self> {
        let raw = NonNull::new(raw)?;
        Some(Self { raw, api })
    }

    pub(crate) const fn as_ptr(&self) -> *mut Opaque {
        self.raw.as_ptr()
    }
}

impl Drop for SamplerPtr {
    fn drop(&mut self) {
        unsafe { (self.api.free)(self.raw.as_ptr()) };
    }
}

/// Draft sequence lane identifier (`>= 0`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub(crate) struct SeqId(i32);

impl SeqId {
    pub(crate) fn new(raw: i32) -> Option<Self> {
        (raw >= 0).then_some(Self(raw))
    }

    pub(crate) const fn get(self) -> i32 {
        self.0
    }
}

/// Non-negative row offset in a target or draft batch.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub(crate) struct RowIndex(i32);

impl RowIndex {
    pub(crate) fn from_usize(index: usize) -> Option<Self> {
        i32::try_from(index).ok().map(Self)
    }

    pub(crate) const fn get(self) -> i32 {
        self.0
    }
}

/// Vocabulary token identifier.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) struct TokenId(i32);

impl TokenId {
    pub(crate) const fn new(raw: i32) -> Self {
        Self(raw)
    }

    pub(crate) const fn get(self) -> i32 {
        self.0
    }
}

/// Whether DFlash consumes target layer inputs directly from the device capture buffer.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum FeatureCaptureMode {
    /// Enable whenever the native runtime and target stage support device rows.
    #[default]
    Auto,
    /// Force host-copied feature injection.
    Disabled,
}

/// Whether DFlash samples draft tokens on the backend instead of reading host logits.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum ReadoutMode {
    /// Enable whenever the native runtime exports backend samplers and the draft is not DFlash2.
    #[default]
    Auto,
    /// Force host logits argmax readout.
    Disabled,
}

/// Execution fast-path policy parsed once at draft attachment time.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct DFlashExecutionPolicy {
    pub device_features: FeatureCaptureMode,
    pub backend_readout: ReadoutMode,
}

impl DFlashExecutionPolicy {
    /// Parses optional opt-out environment overrides once at attachment time.
    ///
    /// Fast paths are enabled by default (`Auto`) whenever capability probes
    /// pass; setting `SKIPPY_DFLASH_DEVICE_FEATURES=0` or
    /// `SKIPPY_DFLASH_GPU_READOUT=0` explicitly disables the corresponding path.
    pub fn from_env() -> Self {
        Self::from_overrides(
            std::env::var("SKIPPY_DFLASH_DEVICE_FEATURES")
                .ok()
                .as_deref(),
            std::env::var("SKIPPY_DFLASH_GPU_READOUT").ok().as_deref(),
        )
    }

    pub(crate) fn from_overrides(
        device_features: Option<&str>,
        backend_readout: Option<&str>,
    ) -> Self {
        let disabled = |value: Option<&str>| {
            matches!(value.map(str::trim), Some("0" | "false" | "FALSE" | "off"))
        };
        Self {
            device_features: if disabled(device_features) {
                FeatureCaptureMode::Disabled
            } else {
                FeatureCaptureMode::Auto
            },
            backend_readout: if disabled(backend_readout) {
                ReadoutMode::Disabled
            } else {
                ReadoutMode::Auto
            },
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn execution_policy_enables_fast_paths_by_default_and_honours_opt_out() {
        assert_eq!(
            DFlashExecutionPolicy::from_overrides(None, None),
            DFlashExecutionPolicy {
                device_features: FeatureCaptureMode::Auto,
                backend_readout: ReadoutMode::Auto,
            }
        );
        assert_eq!(
            DFlashExecutionPolicy::from_overrides(Some("1"), Some("1")),
            DFlashExecutionPolicy::default()
        );
        assert_eq!(
            DFlashExecutionPolicy::from_overrides(Some("0"), Some("false")),
            DFlashExecutionPolicy {
                device_features: FeatureCaptureMode::Disabled,
                backend_readout: ReadoutMode::Disabled,
            }
        );
    }
}
