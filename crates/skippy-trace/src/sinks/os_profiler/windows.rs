//! Windows ETW trace sink via `advapi32` `EventRegister` / `EventWriteString`.

use std::ffi::c_void;

use super::{OsProfilerBackend, OsProfilerConfig};
use crate::{
    context::{Frame, SpanEvent},
    sink::{OpenSpan, SpanRecord, SpanStart},
};

pub(super) const BACKEND: OsProfilerBackend = OsProfilerBackend::WindowsEtw;

const TRACE_LEVEL_INFORMATION: u8 = 4;
const STACK_UTF16_CAP: usize = 256;

// Typed Skippy trace ETW provider GUID (`{736b6970-7079-5472-6163-650000000001}`).
const SKIPPY_ETW_PROVIDER: Guid = Guid {
    data1: 0x736b_6970,
    data2: 0x7079,
    data3: 0x5472,
    data4: [0x61, 0x63, 0x65, 0x00, 0x00, 0x00, 0x00, 0x01],
};

#[allow(dead_code)]
#[repr(C)]
struct Guid {
    data1: u32,
    data2: u16,
    data3: u16,
    data4: [u8; 8],
}

#[link(name = "advapi32")]
unsafe extern "system" {
    fn EventRegister(
        provider_id: *const Guid,
        enable_callback: *const c_void,
        callback_context: *mut c_void,
        reg_handle: *mut u64,
    ) -> u32;

    fn EventProviderEnabled(reg_handle: u64, level: u8, keyword: u64) -> u8;

    fn EventWriteString(reg_handle: u64, level: u8, keyword: u64, string: *const u16) -> u32;

    fn EventUnregister(reg_handle: u64) -> u32;
}

struct EtwHandle(u64);

impl Drop for EtwHandle {
    fn drop(&mut self) {
        if self.0 != 0 {
            // SAFETY: `self.0` was registered via `EventRegister`.
            unsafe {
                EventUnregister(self.0);
            }
        }
    }
}

struct OpenEtwSpan {
    span_id: u64,
}

pub(super) struct PlatformProfiler {
    handle: Option<EtwHandle>,
}

impl PlatformProfiler {
    pub(super) fn new(_config: &OsProfilerConfig) -> Self {
        let mut raw_handle = 0_u64;
        // SAFETY: `SKIPPY_ETW_PROVIDER` is a static `Guid` and `raw_handle` is a valid out-pointer.
        let status = unsafe {
            EventRegister(
                &raw const SKIPPY_ETW_PROVIDER,
                std::ptr::null(),
                std::ptr::null_mut(),
                &mut raw_handle,
            )
        };
        let handle = (status == 0 && raw_handle != 0).then_some(EtwHandle(raw_handle));
        Self { handle }
    }

    pub(super) fn is_active(&self) -> bool {
        self.handle.is_some()
    }

    pub(super) fn begin_span(&self, span: &SpanStart) -> OpenSpan {
        let Some(handle) = self.enabled_handle() else {
            return OpenSpan::NONE;
        };
        let span_id = span.context.span_id.to_nonzero_u64().get();
        write_etw_label(handle, 'B', span_id, &span.name);
        OpenSpan::keep(OpenEtwSpan { span_id })
    }

    pub(super) fn end_span(&self, open: OpenSpan, span: &SpanRecord) {
        let Some(open) = open.take::<OpenEtwSpan>() else {
            return;
        };
        if let Some(handle) = self.enabled_handle() {
            write_etw_label(handle, 'E', open.span_id, &span.name);
        }
    }

    pub(super) fn discard_span(&self, open: OpenSpan) {
        let Some(open) = open.take::<OpenEtwSpan>() else {
            return;
        };
        if let Some(handle) = self.enabled_handle() {
            write_etw_label(handle, 'E', open.span_id, "");
        }
    }

    pub(super) fn record_span(&self, span: &SpanRecord) {
        if let Some(handle) = self.enabled_handle() {
            let span_id = span.context.span_id.to_nonzero_u64().get();
            write_etw_label(handle, 'I', span_id, &span.name);
        }
    }

    pub(super) fn record_event(&self, event: &SpanEvent, frame: &Frame) {
        if let Some(handle) = self.enabled_handle() {
            let span_id = frame.context().span_id.to_nonzero_u64().get();
            write_etw_label(handle, 'I', span_id, &event.name);
        }
    }

    fn enabled_handle(&self) -> Option<u64> {
        let handle = self.handle.as_ref()?.0;
        // SAFETY: `handle` is an active ETW registration handle from `EventRegister`.
        let enabled = unsafe { EventProviderEnabled(handle, TRACE_LEVEL_INFORMATION, 0) };
        (enabled != 0).then_some(handle)
    }
}

fn write_etw_label(handle: u64, phase: char, span_id: u64, name: &str) {
    let mut stack = [0_u16; STACK_UTF16_CAP];
    if encode_utf16_into_stack(&mut stack, phase, span_id, name).is_some() {
        // SAFETY: `handle` is an active ETW registration handle and `stack` is NUL-terminated.
        unsafe {
            EventWriteString(handle, TRACE_LEVEL_INFORMATION, 0, stack.as_ptr());
        }
        return;
    }
    let wide = encode_utf16_heap(phase, span_id, name);
    // SAFETY: `handle` is an active ETW registration handle and `wide` is NUL-terminated.
    unsafe {
        EventWriteString(handle, TRACE_LEVEL_INFORMATION, 0, wide.as_ptr());
    }
}

fn encode_utf16_into_stack(
    buf: &mut [u16],
    phase: char,
    span_id: u64,
    name: &str,
) -> Option<usize> {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut pos = 0;
    let push = |buf: &mut [u16], pos: &mut usize, unit: u16| -> bool {
        if *pos + 1 >= buf.len() {
            return false;
        }
        buf[*pos] = unit;
        *pos += 1;
        true
    };

    let mut phase_units = [0_u16; 2];
    for &unit in phase.encode_utf16(&mut phase_units) {
        if !push(buf, &mut pos, unit) {
            return None;
        }
    }
    if !push(buf, &mut pos, u16::from(b':')) {
        return None;
    }
    for shift in (0..16).rev() {
        let nibble = ((span_id >> (shift * 4)) & 0xf) as usize;
        if !push(buf, &mut pos, u16::from(HEX[nibble])) {
            return None;
        }
    }
    if !name.is_empty() {
        if !push(buf, &mut pos, u16::from(b':')) {
            return None;
        }
        for unit in name.encode_utf16() {
            let safe = if unit == 0 { u16::from(b'?') } else { unit };
            if !push(buf, &mut pos, safe) {
                return None;
            }
        }
    }
    buf[pos] = 0;
    Some(pos)
}

fn encode_utf16_heap(phase: char, span_id: u64, name: &str) -> Vec<u16> {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut wide = Vec::with_capacity(20 + name.len());
    let mut phase_units = [0_u16; 2];
    wide.extend_from_slice(phase.encode_utf16(&mut phase_units));
    wide.push(u16::from(b':'));
    for shift in (0..16).rev() {
        let nibble = ((span_id >> (shift * 4)) & 0xf) as usize;
        wide.push(u16::from(HEX[nibble]));
    }
    if !name.is_empty() {
        wide.push(u16::from(b':'));
        wide.extend(
            name.encode_utf16()
                .map(|c| if c == 0 { u16::from(b'?') } else { c }),
        );
    }
    wide.push(0);
    wide
}
