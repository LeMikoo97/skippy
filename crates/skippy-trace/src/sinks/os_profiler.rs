//! Cross-platform OS-native profiler sink (`os_signpost` on macOS,
//! tracefs `trace_marker` on Linux, ETW on Windows, no-op elsewhere).

use std::{env, time::Duration};

use serde::{Deserialize, Serialize};

use crate::{
    context::{Frame, SpanEvent},
    sink::{OpenSpan, SpanRecord, SpanStart, TraceSink},
};

#[cfg(target_os = "macos")]
mod macos;
#[cfg(target_os = "macos")]
use macos as platform;

#[cfg(target_os = "linux")]
mod linux;
#[cfg(target_os = "linux")]
use linux as platform;

#[cfg(target_os = "windows")]
mod windows;
#[cfg(target_os = "windows")]
use windows as platform;

#[cfg(not(any(target_os = "macos", target_os = "linux", target_os = "windows")))]
mod noop;
#[cfg(not(any(target_os = "macos", target_os = "linux", target_os = "windows")))]
use noop as platform;

const ENV: &str = "SKIPPY_TRACE_OS_PROFILER";
const DEFAULT_SUBSYSTEM: &str = "com.skippy.trace";
const DEFAULT_CATEGORY: &str = "PointsOfInterest";

#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum OsProfilerBackend {
    MacosSignpost,
    LinuxFtrace,
    WindowsEtw,
    Noop,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct OsProfilerConfig {
    pub subsystem: String,
    pub category: String,
}

impl Default for OsProfilerConfig {
    fn default() -> Self {
        Self {
            subsystem: DEFAULT_SUBSYSTEM.to_string(),
            category: DEFAULT_CATEGORY.to_string(),
        }
    }
}

impl OsProfilerConfig {
    pub fn from_env() -> Option<Self> {
        Self::from_env_value(env::var(ENV).ok().as_deref())
    }

    pub fn from_env_value(value: Option<&str>) -> Option<Self> {
        let enabled = value.is_some_and(|raw| {
            !matches!(
                raw.trim().to_ascii_lowercase().as_str(),
                "" | "0" | "false" | "no" | "off"
            )
        });
        enabled.then(Self::default)
    }
}

/// TraceSink forwarding span intervals and events to the OS-native profiler.
pub struct OsProfilerSink {
    inner: platform::PlatformProfiler,
}

impl OsProfilerSink {
    pub fn new(config: OsProfilerConfig) -> Self {
        Self {
            inner: platform::PlatformProfiler::new(&config),
        }
    }

    pub fn from_env() -> Option<Self> {
        OsProfilerConfig::from_env().map(Self::new)
    }

    pub fn backend(&self) -> OsProfilerBackend {
        platform::BACKEND
    }

    pub fn is_active(&self) -> bool {
        self.inner.is_active()
    }
}

impl TraceSink for OsProfilerSink {
    fn create_span_with(&self, span: &SpanStart) -> OpenSpan {
        self.inner.begin_span(span)
    }

    fn end_span(&self, open: OpenSpan, span: &SpanRecord) {
        self.inner.end_span(open, span);
    }

    fn discard_span(&self, open: OpenSpan) {
        self.inner.discard_span(open);
    }

    fn record_span(&self, span: &SpanRecord) {
        self.inner.record_span(span);
    }

    fn record_event(&self, event: &SpanEvent, frame: &Frame) {
        self.inner.record_event(event, frame);
    }

    fn folds_events_into_spans(&self) -> bool {
        false
    }

    fn flush(&self, _: Duration) {}
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use super::*;
    use crate::{
        sink::{SpanLevel, TelemetryLevel},
        span::ActiveSpan,
        tracer::{ResourceConfig, TelemetryCounters, Tracer},
    };

    #[test]
    fn env_config_parses_truthy_and_falsy_values() {
        assert_eq!(OsProfilerConfig::from_env_value(None), None);
        assert_eq!(OsProfilerConfig::from_env_value(Some("")), None);
        assert_eq!(OsProfilerConfig::from_env_value(Some("0")), None);
        assert_eq!(OsProfilerConfig::from_env_value(Some("false")), None);
        assert_eq!(
            OsProfilerConfig::from_env_value(Some("1")),
            Some(OsProfilerConfig::default())
        );
    }

    #[test]
    fn os_profiler_sink_emits_spans_and_events_through_tracer() {
        let sink = Arc::new(OsProfilerSink::new(OsProfilerConfig::default()));
        #[cfg(target_os = "macos")]
        assert_eq!(sink.backend(), OsProfilerBackend::MacosSignpost);
        #[cfg(target_os = "linux")]
        assert_eq!(sink.backend(), OsProfilerBackend::LinuxFtrace);
        #[cfg(target_os = "windows")]
        assert_eq!(sink.backend(), OsProfilerBackend::WindowsEtw);
        #[cfg(not(any(target_os = "macos", target_os = "linux", target_os = "windows")))]
        assert_eq!(sink.backend(), OsProfilerBackend::Noop);

        let tracer = Tracer::new(
            vec![sink],
            Arc::new(TelemetryCounters::default()),
            ResourceConfig::default(),
            TelemetryLevel::Debug,
        );
        let span = ActiveSpan::start(Some(&tracer), "os_profiler.test_span", SpanLevel::Summary);
        {
            let _entered = span.enter();
            tracer.emit("os_profiler.test_event", Default::default());
        }
        span.end();
        let long_name = "x".repeat(300);
        let long_span = ActiveSpan::start(Some(&tracer), long_name, SpanLevel::Summary);
        long_span.end();
        let discarded =
            ActiveSpan::start(Some(&tracer), "os_profiler.discarded", SpanLevel::Summary);
        discarded.discard();
    }
}
