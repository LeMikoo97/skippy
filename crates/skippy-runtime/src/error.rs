use std::ffi::CStr;

use anyhow::Result;
use skippy_ffi::Error as RawError;

use crate::Status;

pub(crate) fn format_skippy_error(status: Status, message: &str) -> String {
    if message.is_empty() {
        format!("{:?}: native runtime returned no error detail", status)
    } else {
        format!("{:?}: {}", status, message)
    }
}

/// A failed native call, keeping its `Status` so callers can classify the
/// failure without parsing the rendered message.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct NativeError {
    pub status: Status,
    pub message: String,
}

impl std::fmt::Display for NativeError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&format_skippy_error(self.status, &self.message))
    }
}

impl std::error::Error for NativeError {}

impl NativeError {
    /// Finds the native failure anywhere in an error chain, including where it
    /// was attached as context, as `with_last_native_error` does.
    pub fn find(error: &anyhow::Error) -> Option<&NativeError> {
        error.downcast_ref::<NativeError>().or_else(|| {
            error
                .chain()
                .find_map(|cause| cause.downcast_ref::<NativeError>())
        })
    }
}

pub(crate) fn ensure_ok(status: Status, error: *mut RawError) -> Result<()> {
    if status == Status::Ok {
        free_error(error);
        Ok(())
    } else {
        let message = error_message(error);
        free_error(error);
        Err(anyhow::Error::new(NativeError { status, message }))
    }
}

fn error_message(error: *mut RawError) -> String {
    if error.is_null() {
        return String::new();
    }

    let message = unsafe { (*error).message };
    if message.is_null() {
        String::new()
    } else {
        unsafe { CStr::from_ptr(message) }
            .to_string_lossy()
            .into_owned()
    }
}

pub(crate) fn free_error(error: *mut RawError) {
    if !error.is_null() {
        unsafe {
            skippy_ffi::skippy_error_free(error);
        }
    }
}

pub(crate) fn runtime_native_error(status: Status, message: impl Into<String>) -> anyhow::Error {
    anyhow::Error::new(NativeError {
        status,
        message: message.into(),
    })
}

pub(crate) fn chat_sampler_error(err: skippy::ChatSamplerError) -> anyhow::Error {
    let status = match err.kind {
        skippy::ChatSamplerErrorKind::InvalidArgument => Status::InvalidArgument,
        skippy::ChatSamplerErrorKind::Unsupported => Status::Unsupported,
        skippy::ChatSamplerErrorKind::OutOfMemory
        | skippy::ChatSamplerErrorKind::InitFailed
        | skippy::ChatSamplerErrorKind::BackendAttachFailed
        | skippy::ChatSamplerErrorKind::SamplingFailed
        | skippy::ChatSamplerErrorKind::Exhausted
        | skippy::ChatSamplerErrorKind::Internal => Status::RuntimeError,
    };
    runtime_native_error(status, err.to_string())
}

pub(crate) fn execution_error(err: skippy::ExecutionError) -> anyhow::Error {
    let status = match err.kind {
        skippy::ExecutionErrorKind::InvalidArgument
        | skippy::ExecutionErrorKind::ContractValidationFailed
        | skippy::ExecutionErrorKind::PlanRejected
        | skippy::ExecutionErrorKind::FrameValidationFailed => Status::InvalidArgument,
        skippy::ExecutionErrorKind::Unsupported => Status::Unsupported,
        skippy::ExecutionErrorKind::OutOfMemory
        | skippy::ExecutionErrorKind::ResetRequired
        | skippy::ExecutionErrorKind::BatchCapacityExceeded
        | skippy::ExecutionErrorKind::DecodeFailed
        | skippy::ExecutionErrorKind::SamplingFailed
        | skippy::ExecutionErrorKind::ReadoutFailed
        | skippy::ExecutionErrorKind::LogprobsFailed
        | skippy::ExecutionErrorKind::SignalFailed
        | skippy::ExecutionErrorKind::ExportCopyFailed
        | skippy::ExecutionErrorKind::Internal => Status::RuntimeError,
    };
    runtime_native_error(status, err.to_string())
}

pub(crate) fn state_error(err: skippy::StateError) -> anyhow::Error {
    let status = match err.kind {
        skippy::StateErrorKind::InvalidArgument => Status::InvalidArgument,
        skippy::StateErrorKind::Unsupported => Status::Unsupported,
        skippy::StateErrorKind::BufferTooSmall => Status::BufferTooSmall,
        skippy::StateErrorKind::OutOfMemory
        | skippy::StateErrorKind::RuntimeError
        | skippy::StateErrorKind::Internal => Status::RuntimeError,
    };
    runtime_native_error(status, err.to_string())
}

pub(crate) fn mtp_error(err: skippy::MtpError) -> anyhow::Error {
    let status = match err.kind {
        skippy::MtpErrorKind::InvalidArgument | skippy::MtpErrorKind::HiddenWidthMismatch => {
            Status::InvalidArgument
        }
        skippy::MtpErrorKind::Unsupported => Status::Unsupported,
        skippy::MtpErrorKind::OutOfMemory
        | skippy::MtpErrorKind::HiddenStateUnavailable
        | skippy::MtpErrorKind::DecodeFailed
        | skippy::MtpErrorKind::SamplingFailed
        | skippy::MtpErrorKind::Internal => Status::RuntimeError,
    };
    runtime_native_error(status, err.to_string())
}
