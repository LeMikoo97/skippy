//! Export cache-owned prefixes only at explicit cold/offload boundaries.
use crate::error::{ensure_ok, free_error};
use crate::native_timing::native_call;
use crate::{KvPageComponentRole, RuntimeKvPage, RuntimeKvPageDesc, Status, session::StageSession};
use anyhow::{Result, ensure};
use std::{ops::Range, ptr};

/// Whether the loaded native runtime exports zero-lane-borrow resident full-state export.
pub fn supports_resident_full_state_export() -> bool {
    skippy_ffi::skippy_session_export_resident_full_state_fn().is_some()
}

impl StageSession {
    pub fn resident_kv_page_desc(
        &mut self,
        sequence: i32,
        layers: (i32, i32),
        tokens: u64,
    ) -> Result<RuntimeKvPageDesc> {
        self.resident_kv_range_desc(sequence, layers, 0..tokens)
    }

    pub fn resident_kv_range_desc(
        &mut self,
        sequence: i32,
        layers: (i32, i32),
        tokens: Range<u64>,
    ) -> Result<RuntimeKvPageDesc> {
        let count = tokens
            .end
            .checked_sub(tokens.start)
            .ok_or_else(|| anyhow::anyhow!("resident KV token range is reversed"))?;
        let mut desc = skippy_ffi::KvPageDesc::default();
        let mut bytes = 0;
        let mut error = ptr::null_mut();
        // SAFETY: The live session and all output pointers remain valid for the call.
        let status = unsafe {
            native_call!(skippy_session_export_resident_kv_page(
                self.raw,
                sequence,
                layers.0,
                layers.1,
                tokens.start,
                count,
                &mut desc,
                ptr::null_mut(),
                0,
                &mut bytes,
                &mut error,
            ))
        };
        check_export_size(status, error)?;
        ensure!(
            desc.payload_bytes == bytes as u64,
            "resident KV export size mismatch"
        );
        Ok(desc.into())
    }

    pub fn export_resident_kv_page(
        &mut self,
        sequence: i32,
        layers: (i32, i32),
        tokens: u64,
        bytes: usize,
    ) -> Result<RuntimeKvPage> {
        self.export_resident_kv_range(sequence, layers, 0..tokens, bytes)
    }

    pub fn export_resident_kv_range(
        &mut self,
        sequence: i32,
        layers: (i32, i32),
        tokens: Range<u64>,
        bytes: usize,
    ) -> Result<RuntimeKvPage> {
        self.export_resident_attention_range(sequence, layers, tokens, bytes, None)
    }

    /// Export a saved token range either from the whole native page or from
    /// one explicitly selected sliding-window component.
    pub fn export_resident_attention_range(
        &mut self,
        sequence: i32,
        layers: (i32, i32),
        tokens: Range<u64>,
        bytes: usize,
        component: Option<KvPageComponentRole>,
    ) -> Result<RuntimeKvPage> {
        let count = tokens
            .end
            .checked_sub(tokens.start)
            .ok_or_else(|| anyhow::anyhow!("resident KV token range is reversed"))?;
        let mut desc = skippy_ffi::KvPageDesc::default();
        let mut payload = vec![0; bytes];
        let mut written = 0;
        let mut error = ptr::null_mut();
        // SAFETY: The session is live and the output allocation has the advertised capacity.
        let status = unsafe {
            match component {
                None => native_call!(skippy_session_export_resident_kv_page(
                    self.raw,
                    sequence,
                    layers.0,
                    layers.1,
                    tokens.start,
                    count,
                    &mut desc,
                    payload.as_mut_ptr().cast(),
                    payload.len(),
                    &mut written,
                    &mut error,
                )),
                Some(role) => native_call!(skippy_session_export_resident_kv_component(
                    self.raw,
                    sequence,
                    role,
                    layers.0,
                    layers.1,
                    tokens.start,
                    count,
                    &mut desc,
                    payload.as_mut_ptr().cast(),
                    payload.len(),
                    &mut written,
                    &mut error,
                )),
            }
        };
        ensure_ok(status, error)?;
        ensure!(
            written <= payload.len(),
            "resident KV export exceeded reserved bytes"
        );
        payload.truncate(written);
        Ok(RuntimeKvPage {
            desc: desc.into(),
            payload,
        })
    }

    pub fn resident_recurrent_state_bytes(&mut self, sequence: i32) -> Result<usize> {
        let mut bytes = 0;
        let mut error = ptr::null_mut();
        // SAFETY: The live session and byte-count/error outputs are valid.
        let status = unsafe {
            native_call!(skippy_session_export_resident_recurrent_state(
                self.raw,
                sequence,
                ptr::null_mut(),
                0,
                &mut bytes,
                &mut error,
            ))
        };
        check_export_size(status, error)?;
        Ok(bytes)
    }

    pub fn copy_resident_recurrent_range(
        &mut self,
        sequence: i32,
        offset: usize,
        output: &mut [u8],
    ) -> Result<()> {
        let mut error = ptr::null_mut();
        // SAFETY: The session is live and the mutable slice is writable for its entire length.
        let status = unsafe {
            native_call!(skippy_session_copy_resident_recurrent_range(
                self.raw,
                sequence,
                offset,
                output.as_mut_ptr().cast(),
                output.len(),
                &mut error,
            ))
        };
        ensure_ok(status, error)
    }

    pub fn export_resident_recurrent_state(
        &mut self,
        sequence: i32,
        bytes: usize,
    ) -> Result<Vec<u8>> {
        let mut payload = vec![0; bytes];
        let mut written = 0;
        let mut error = ptr::null_mut();
        // SAFETY: The session is live and output storage matches the reserved capacity.
        let status = unsafe {
            native_call!(skippy_session_export_resident_recurrent_state(
                self.raw,
                sequence,
                payload.as_mut_ptr().cast(),
                payload.len(),
                &mut written,
                &mut error,
            ))
        };
        ensure_ok(status, error)?;
        ensure!(
            written <= payload.len(),
            "resident recurrent export exceeded reserved bytes"
        );
        payload.truncate(written);
        Ok(payload)
    }

    pub fn resident_full_state_bytes(
        &mut self,
        sequence: i32,
        tokens: &[i32],
        layers: (i32, i32),
    ) -> Result<usize> {
        let mut bytes = 0;
        let mut error = ptr::null_mut();
        // SAFETY: The live session, token slice, and byte-count/error outputs remain valid.
        let status = unsafe {
            native_call!(skippy_session_export_resident_full_state(
                self.raw,
                sequence,
                tokens.as_ptr(),
                tokens.len(),
                layers.0,
                layers.1,
                ptr::null_mut(),
                0,
                &mut bytes,
                &mut error,
            ))
        };
        check_export_size(status, error)?;
        Ok(bytes)
    }

    pub fn export_resident_full_state(
        &mut self,
        sequence: i32,
        tokens: &[i32],
        layers: (i32, i32),
        bytes: usize,
    ) -> Result<Vec<u8>> {
        let mut payload = vec![0; bytes];
        let mut written = 0;
        let mut error = ptr::null_mut();
        // SAFETY: The session is live, token slice is readable, and output storage matches the reserved capacity.
        let status = unsafe {
            native_call!(skippy_session_export_resident_full_state(
                self.raw,
                sequence,
                tokens.as_ptr(),
                tokens.len(),
                layers.0,
                layers.1,
                payload.as_mut_ptr().cast(),
                payload.len(),
                &mut written,
                &mut error,
            ))
        };
        ensure_ok(status, error)?;
        ensure!(
            written <= payload.len(),
            "resident full-state export exceeded reserved bytes"
        );
        payload.truncate(written);
        Ok(payload)
    }
}

fn check_export_size(status: Status, error: *mut skippy_ffi::Error) -> Result<()> {
    if status == Status::BufferTooSmall || status == Status::Ok {
        free_error(error);
        Ok(())
    } else {
        ensure_ok(status, error)
    }
}
