//! Linux tracefs `trace_marker` sink using Perfetto/atrace async interval
//! markers (`S|<pid>|<name>|<span_id>` / `F|<pid>|<name>|<span_id>` /
//! `I|<pid>|<name>`) so async spans migrating across OS threads remain valid.

use std::{
    fs::{File, OpenOptions},
    io::Write,
    os::fd::AsRawFd,
};

use super::{OsProfilerBackend, OsProfilerConfig};
use crate::{
    context::{Frame, SpanEvent},
    sink::{OpenSpan, SpanRecord, SpanStart},
};

pub(super) const BACKEND: OsProfilerBackend = OsProfilerBackend::LinuxFtrace;

const TRACE_MARKER_PATHS: [&str; 2] = [
    "/sys/kernel/tracing/trace_marker",
    "/sys/kernel/debug/tracing/trace_marker",
];
const MARKER_BUF_CAP: usize = 256;

struct OpenFtraceSpan {
    span_id: u64,
}

pub(super) struct PlatformProfiler {
    marker: Option<File>,
    pid: u32,
}

impl PlatformProfiler {
    pub(super) fn new(_config: &OsProfilerConfig) -> Self {
        let marker = TRACE_MARKER_PATHS
            .iter()
            .find_map(|path| OpenOptions::new().write(true).open(path).ok());
        Self {
            marker,
            pid: std::process::id(),
        }
    }

    pub(super) fn is_active(&self) -> bool {
        self.marker.is_some()
    }

    pub(super) fn begin_span(&self, span: &SpanStart) -> OpenSpan {
        if self.marker.is_none() {
            return OpenSpan::NONE;
        }
        let span_id = span.context.span_id.to_nonzero_u64().get();
        self.write_marker('S', &span.name, Some(span_id));
        OpenSpan::keep(OpenFtraceSpan { span_id })
    }

    pub(super) fn end_span(&self, open: OpenSpan, span: &SpanRecord) {
        if self.marker.is_none() {
            return;
        }
        if let Some(open) = open.take::<OpenFtraceSpan>() {
            self.write_marker('F', &span.name, Some(open.span_id));
        }
    }

    pub(super) fn discard_span(&self, open: OpenSpan) {
        if self.marker.is_none() {
            return;
        }
        if let Some(open) = open.take::<OpenFtraceSpan>() {
            self.write_marker('F', "", Some(open.span_id));
        }
    }

    pub(super) fn record_span(&self, span: &SpanRecord) {
        if self.marker.is_some() {
            self.write_marker('I', &span.name, None);
        }
    }

    pub(super) fn record_event(&self, event: &SpanEvent, _frame: &Frame) {
        if self.marker.is_some() {
            self.write_marker('I', &event.name, None);
        }
    }

    fn write_marker(&self, phase: char, name: &str, span_id: Option<u64>) {
        let Some(file) = self.marker.as_ref() else {
            return;
        };
        let mut buf = [0_u8; MARKER_BUF_CAP];
        let len = format_marker_line(phase, self.pid, name, span_id, &mut buf);
        // SAFETY: `file` is open for writing and `buf[..len]` is valid for the
        // single atomic `write` syscall required by tracefs `trace_marker`.
        unsafe {
            let _ = libc::write(file.as_raw_fd(), buf.as_ptr().cast(), len);
        }
    }
}

fn format_marker_line(
    phase: char,
    pid: u32,
    name: &str,
    span_id: Option<u64>,
    buf: &mut [u8],
) -> usize {
    let mut header_cursor = std::io::Cursor::new(&mut *buf);
    let _ = write!(header_cursor, "{phase}|{pid}|");
    let header_len = header_cursor.position() as usize;

    let mut suffix_buf = [0_u8; 32];
    let suffix_len = {
        let mut suffix_cursor = std::io::Cursor::new(&mut suffix_buf[..]);
        if let Some(id) = span_id {
            let _ = writeln!(suffix_cursor, "|{id}");
        } else {
            let _ = writeln!(suffix_cursor);
        }
        suffix_cursor.position() as usize
    };

    let name_limit = buf.len().saturating_sub(suffix_len);
    let mut written = header_len;
    for ch in name.chars() {
        let sanitised = match ch {
            '|' | '\n' | '\r' | '\0' => ' ',
            other => other,
        };
        let mut encoded = [0_u8; 4];
        let bytes = sanitised.encode_utf8(&mut encoded).as_bytes();
        if written + bytes.len() > name_limit {
            break;
        }
        buf[written..written + bytes.len()].copy_from_slice(bytes);
        written += bytes.len();
    }

    let copy_len = suffix_len.min(buf.len().saturating_sub(written));
    buf[written..written + copy_len].copy_from_slice(&suffix_buf[..copy_len]);
    written + copy_len
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn format_marker_line_sanitises_delimiters_and_preserves_utf8_boundaries() {
        let mut buf = [0_u8; MARKER_BUF_CAP];
        let len = format_marker_line('S', 42, "a|b\nc\rd\0e", Some(99), &mut buf);
        assert_eq!(
            std::str::from_utf8(&buf[..len]).unwrap(),
            "S|42|a b c d e|99\n"
        );

        let len = format_marker_line('I', 42, "evt|1", None, &mut buf);
        assert_eq!(std::str::from_utf8(&buf[..len]).unwrap(), "I|42|evt 1\n");

        let long_utf8 = "é".repeat(200);
        let len = format_marker_line('F', 42, &long_utf8, Some(12345), &mut buf);
        let formatted = std::str::from_utf8(&buf[..len]).expect("valid utf-8 boundary truncation");
        assert!(formatted.starts_with("F|42|"));
        assert!(formatted.ends_with("|12345\n"));
        assert!(len <= MARKER_BUF_CAP);
    }
}
