//! Built-in trace sinks (OTLP HTTP/gRPC/JSONL, LangSmith, OS profiler, stderr, Tracy).

#[cfg(feature = "otlp-http")]
pub mod langsmith;
pub mod os_profiler;
#[cfg(feature = "otlp-proto")]
pub mod otlp_encoding;
#[cfg(feature = "otlp-file")]
pub mod otlp_file;
#[cfg(feature = "otlp-grpc")]
pub mod otlp_grpc;
#[cfg(feature = "otlp-http")]
pub mod otlp_http;
pub mod stderr;
#[cfg(feature = "tracy")]
pub mod tracy;

#[cfg(feature = "otlp-http")]
pub use langsmith::{LangSmithConfig, LangSmithError, LangSmithSink};
pub use os_profiler::{OsProfilerBackend, OsProfilerConfig, OsProfilerSink};
#[cfg(feature = "otlp-file")]
pub use otlp_file::{OtlpFileSink, OtlpFileTraceSink};
#[cfg(feature = "otlp-grpc")]
pub use otlp_grpc::OtlpGrpcSink;
#[cfg(feature = "otlp-http")]
pub use otlp_http::{OtlpHttpConfig, OtlpHttpSink};
pub use stderr::{StderrSink, StderrTraceSink};
#[cfg(feature = "tracy")]
pub use tracy::TracySink;

#[cfg(any(feature = "otlp-http", feature = "otlp-grpc"))]
pub(crate) fn without_starving_runtime(wait: impl FnOnce()) {
    match tokio::runtime::Handle::try_current().map(|handle| handle.runtime_flavor()) {
        Ok(tokio::runtime::RuntimeFlavor::MultiThread) => tokio::task::block_in_place(wait),
        Ok(_) => {}
        Err(_) => wait(),
    }
}
