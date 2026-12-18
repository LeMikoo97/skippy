//! Fallback no-op OS profiler sink for unsupported targets.

use super::{OsProfilerBackend, OsProfilerConfig};
use crate::{
    context::{Frame, SpanEvent},
    sink::{OpenSpan, SpanRecord, SpanStart},
};

pub(super) const BACKEND: OsProfilerBackend = OsProfilerBackend::Noop;

pub(super) struct PlatformProfiler;

impl PlatformProfiler {
    pub(super) fn new(_config: &OsProfilerConfig) -> Self {
        Self
    }

    pub(super) fn is_active(&self) -> bool {
        false
    }

    pub(super) fn begin_span(&self, _span: &SpanStart) -> OpenSpan {
        OpenSpan::NONE
    }

    pub(super) fn end_span(&self, _open: OpenSpan, _span: &SpanRecord) {}

    pub(super) fn discard_span(&self, _open: OpenSpan) {}

    pub(super) fn record_span(&self, _span: &SpanRecord) {}

    pub(super) fn record_event(&self, _event: &SpanEvent, _frame: &Frame) {}
}
