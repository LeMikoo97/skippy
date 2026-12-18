//! Backend-agnostic distributed tracing primitives, W3C Trace Context
//! propagation, strongly-typed OpenTelemetry GenAI spans, and pluggable sinks.

pub mod context;
pub mod genai;
pub mod pmu;
pub mod sink;
pub mod sinks;
pub mod span;
pub mod system_counters;
pub mod tracer;
pub mod w3c;

pub use context::{
    Entered, Frame, SequenceBinding, SpanEvent, bind_sequence, context_for_tag, current_context,
    current_frame, current_frame_or_root, process, propagate, register_tag_trace, sequence_context,
};
#[cfg(feature = "tokio")]
pub use context::{TaskEntered, in_task};
pub use genai::{
    AgentId, AgentName, AttrValue, CallRole, ConversationId, ErrorType, FinishReason,
    GenAiChatOutcome, GenAiChatSpec, GenAiEmbeddingsSpec, GenAiExecuteToolSpec,
    GenAiInvokeAgentSpec, GenAiOperation, GenAiPayload, GenAiRerankSpec, GenAiTextCompletionSpec,
    GenAiUsage, GpuBackend, ModelName, NonEmptyString, ProviderName, SpanPayload, ToolCallId,
    ToolName, ToolType, TypedStringError, semconv,
};
pub use pmu::{PmuBackend, PmuSession, PmuSnapshot};
pub use sink::{
    LanePolicy, LevelFilterSink, OpenSpan, SpanKind, SpanLevel, SpanRecord, SpanStart, SpanStatus,
    TelemetryLevel, TraceSink,
};
#[cfg(feature = "otlp-grpc")]
pub use sinks::OtlpGrpcSink;
#[cfg(feature = "tracy")]
pub use sinks::TracySink;
#[cfg(feature = "otlp-http")]
pub use sinks::{LangSmithConfig, LangSmithError, LangSmithSink, OtlpHttpConfig, OtlpHttpSink};
pub use sinks::{OsProfilerBackend, OsProfilerConfig, OsProfilerSink, StderrSink, StderrTraceSink};
#[cfg(feature = "otlp-file")]
pub use sinks::{OtlpFileSink, OtlpFileTraceSink};
pub use span::ActiveSpan;
pub use system_counters::{ThreadResourceDelta, ThreadResourceSnapshot};
pub use tracer::{
    ResourceConfig, TelemetryCounters, TelemetryStats, Tracer, now_unix_nanos,
    operator_resource_attributes, parse_resource_attributes,
};
pub use w3c::{SpanContext, SpanId, TraceContextError, TraceFlags, TraceId, TraceState};
