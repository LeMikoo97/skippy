//! Darwin `os_signpost` sink for Instruments / `xctrace`.

use std::{
    ffi::{CString, c_char, c_void},
    mem::size_of,
};

use super::{OsProfilerBackend, OsProfilerConfig};
use crate::{
    context::{Frame, SpanEvent},
    sink::{OpenSpan, SpanRecord, SpanStart},
    w3c::SpanId,
};

pub(super) const BACKEND: OsProfilerBackend = OsProfilerBackend::MacosSignpost;

const STACK_CSTR_CAP: usize = 256;

// Apple's libsystem_trace resolves name and format strings by offset from
// `__dso_handle` inside `__TEXT,__oslogstring,cstring_literals`.
#[unsafe(link_section = "__TEXT,__oslogstring,cstring_literals")]
static SIGNPOST_SPAN_NAME: [u8; 12] = *b"skippy.span\0";
#[unsafe(link_section = "__TEXT,__oslogstring,cstring_literals")]
static SIGNPOST_EVENT_NAME: [u8; 13] = *b"skippy.event\0";
#[unsafe(link_section = "__TEXT,__oslogstring,cstring_literals")]
static SIGNPOST_FMT_PUBLIC_STR: [u8; 11] = *b"%{public}s\0";

unsafe extern "C" {
    static __dso_handle: u8;

    fn os_release(object: *mut c_void);

    fn _os_signpost_emit_with_name_impl(
        dso: *mut c_void,
        log: libc::os_log_t,
        type_: libc::os_signpost_type_t,
        spid: libc::os_signpost_id_t,
        name: *const c_char,
        format: *const c_char,
        buf: *mut u8,
        size: u32,
    );
}

#[repr(C, align(16))]
struct SignpostStrBuf([u8; 4 + size_of::<*const c_char>()]);

struct LogHandle(libc::os_log_t);

// SAFETY: Apple documents `os_log_t` as thread-safe and sendable across threads.
unsafe impl Send for LogHandle {}
// SAFETY: Concurrent `os_signpost_*` emissions on a shared `os_log_t` are thread-safe.
unsafe impl Sync for LogHandle {}

impl Drop for LogHandle {
    fn drop(&mut self) {
        if !self.0.is_null() {
            // SAFETY: `self.0` was returned retained by `os_log_create`.
            unsafe { os_release(self.0.cast()) };
        }
    }
}

struct OpenSignpost {
    spid: libc::os_signpost_id_t,
}

pub(super) struct PlatformProfiler {
    log: LogHandle,
}

impl PlatformProfiler {
    pub(super) fn new(config: &OsProfilerConfig) -> Self {
        let subsystem = to_c_string(&config.subsystem);
        let category = to_c_string(&config.category);
        // SAFETY: Both pointers are valid NUL-terminated C strings.
        let handle = unsafe { libc::os_log_create(subsystem.as_ptr(), category.as_ptr()) };
        Self {
            log: LogHandle(handle),
        }
    }

    pub(super) fn is_active(&self) -> bool {
        !self.log.0.is_null()
    }

    pub(super) fn begin_span(&self, span: &SpanStart) -> OpenSpan {
        if !self.signposts_enabled() {
            return OpenSpan::NONE;
        }
        let Some(spid) = self.signpost_id(span.context.span_id) else {
            return OpenSpan::NONE;
        };
        self.emit(
            libc::OS_SIGNPOST_INTERVAL_BEGIN,
            spid,
            &SIGNPOST_SPAN_NAME,
            &span.name,
        );
        OpenSpan::keep(OpenSignpost { spid })
    }

    pub(super) fn end_span(&self, open: OpenSpan, span: &SpanRecord) {
        self.close_signpost(open, &span.name);
    }

    pub(super) fn discard_span(&self, open: OpenSpan) {
        self.close_signpost(open, "");
    }

    pub(super) fn record_span(&self, span: &SpanRecord) {
        if !self.signposts_enabled() {
            return;
        }
        if let Some(spid) = self.signpost_id(span.context.span_id) {
            self.emit(
                libc::OS_SIGNPOST_EVENT,
                spid,
                &SIGNPOST_SPAN_NAME,
                &span.name,
            );
        }
    }

    pub(super) fn record_event(&self, event: &SpanEvent, frame: &Frame) {
        if !self.signposts_enabled() {
            return;
        }
        if let Some(spid) = self.signpost_id(frame.context().span_id) {
            self.emit(
                libc::OS_SIGNPOST_EVENT,
                spid,
                &SIGNPOST_EVENT_NAME,
                &event.name,
            );
        }
    }

    fn close_signpost(&self, open: OpenSpan, label: &str) {
        let Some(open) = open.take::<OpenSignpost>() else {
            return;
        };
        if self.signposts_enabled() {
            self.emit(
                libc::OS_SIGNPOST_INTERVAL_END,
                open.spid,
                &SIGNPOST_SPAN_NAME,
                label,
            );
        }
    }

    fn signposts_enabled(&self) -> bool {
        // SAFETY: `self.log.0` is non-null before `os_signpost_enabled` is called.
        !self.log.0.is_null() && unsafe { libc::os_signpost_enabled(self.log.0) }
    }

    fn signpost_id(&self, span_id: SpanId) -> Option<libc::os_signpost_id_t> {
        let ptr = span_id.to_nonzero_u64().get() as usize as *const c_void;
        // SAFETY: `self.log.0` is valid and `ptr` is only hashed as an identifier.
        let id = unsafe { libc::os_signpost_id_make_with_pointer(self.log.0, ptr) };
        (id != 0 && id != u64::MAX).then_some(id)
    }

    fn emit(
        &self,
        kind: libc::os_signpost_type_t,
        spid: libc::os_signpost_id_t,
        static_name: &[u8],
        label: &str,
    ) {
        let bytes = label.as_bytes();
        if bytes.len() < STACK_CSTR_CAP {
            let mut stack = [0_u8; STACK_CSTR_CAP];
            for (dst, &src) in stack.iter_mut().zip(bytes) {
                *dst = if src == 0 { b'?' } else { src };
            }
            stack[bytes.len()] = 0;
            // SAFETY: `stack` is NUL-terminated and outlives `emit_cstr`.
            unsafe {
                self.emit_cstr(kind, spid, static_name, stack.as_ptr().cast());
            }
            return;
        }
        let owned = to_c_string(label);
        // SAFETY: `owned` is NUL-terminated and outlives `emit_cstr`.
        unsafe {
            self.emit_cstr(kind, spid, static_name, owned.as_ptr());
        }
    }

    /// # Safety
    /// `label` must point to a valid NUL-terminated C string for the duration of the call.
    unsafe fn emit_cstr(
        &self,
        kind: libc::os_signpost_type_t,
        spid: libc::os_signpost_id_t,
        static_name: &[u8],
        label: *const c_char,
    ) {
        let mut buf = encode_public_string(label);
        // SAFETY: `__dso_handle` belongs to this Mach-O image, `static_name` and
        // `SIGNPOST_FMT_PUBLIC_STR` live in `__oslogstring`, and `buf` encodes a
        // single `%{public}s` pointer valid for the duration of the call.
        unsafe {
            _os_signpost_emit_with_name_impl(
                (&raw const __dso_handle).cast_mut().cast(),
                self.log.0,
                kind,
                spid,
                static_name.as_ptr().cast(),
                SIGNPOST_FMT_PUBLIC_STR.as_ptr().cast(),
                buf.0.as_mut_ptr(),
                buf.0.len() as u32,
            );
        }
    }
}

fn encode_public_string(label: *const c_char) -> SignpostStrBuf {
    let mut raw = [0_u8; 4 + size_of::<*const c_char>()];
    // os_log format wire header: 0x02 = non-scalar arg present, 0x01 = 1 arg,
    // 0x22 = public C string descriptor, followed by pointer byte width.
    raw[0] = 0x02;
    raw[1] = 0x01;
    raw[2] = 0x22;
    raw[3] = size_of::<*const c_char>() as u8;
    raw[4..].copy_from_slice(&(label as usize).to_ne_bytes());
    SignpostStrBuf(raw)
}

fn to_c_string(text: &str) -> CString {
    CString::new(text).unwrap_or_else(|_| {
        let sanitized: Vec<u8> = text
            .bytes()
            .map(|b| if b == 0 { b'?' } else { b })
            .collect();
        CString::new(sanitized).unwrap_or_default()
    })
}
