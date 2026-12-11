#include "skippy-sys/cpp/bridge.h"

#include "logprobs.h"
#include "signals.h"
#include "skippy-sys/src/lib.rs.h"
#include "skippy/narrow.h"

#include <algorithm>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <iterator>
#include <memory>
#include <new>
#include <span>
#include <type_traits>
#include <utility>
#include <vector>

namespace skippy::ffi {

template <typename Status> struct boundary_status;
template <> struct boundary_status<RuntimeStatus> {
    static constexpr auto allocation = RuntimeStatus::AllocationFailed;
    static constexpr auto internal = RuntimeStatus::InternalError;
};
template <> struct boundary_status<WorkloadStatus> {
    static constexpr auto allocation = WorkloadStatus::AllocationFailed;
    static constexpr auto internal = WorkloadStatus::InternalError;
};
// A family probe has no failure status to spell: any failure, allocation
// included, reads as the unknown family.
template <> struct boundary_status<ModelFamily> {
    static constexpr auto allocation = ModelFamily::Unknown;
    static constexpr auto internal = ModelFamily::Unknown;
};
// Out of memory is a code, never text: both arms leave `error` empty.
template <> struct boundary_status<AsrStatus> {
    static constexpr auto allocation = AsrStatus::RuntimeError;
    static constexpr auto internal = AsrStatus::RuntimeError;
};
template <> struct boundary_status<ClefStatus> {
    static constexpr auto allocation = ClefStatus::AllocationFailed;
    static constexpr auto internal = ClefStatus::InternalError;
};
template <> struct boundary_status<NgramStatus> {
    static constexpr auto allocation = NgramStatus::AllocationFailed;
    static constexpr auto internal = NgramStatus::InternalError;
};
template <> struct boundary_status<DeviceStatus> {
    static constexpr auto allocation = DeviceStatus::AllocationFailed;
    static constexpr auto internal = DeviceStatus::InternalError;
};
template <> struct boundary_status<LogprobStatus> {
    static constexpr auto allocation = LogprobStatus::AllocationFailed;
    static constexpr auto internal = LogprobStatus::InternalError;
};
template <> struct boundary_status<SignalStatus> {
    static constexpr auto allocation = SignalStatus::AllocationFailed;
    static constexpr auto internal = SignalStatus::InternalError;
};
template <> struct boundary_status<VocabStatus> {
    static constexpr auto allocation = VocabStatus::RuntimeError;
    static constexpr auto internal = VocabStatus::InternalError;
};
template <> struct boundary_status<PackageStatus> {
    static constexpr auto allocation = PackageStatus::InternalError;
    static constexpr auto internal = PackageStatus::InternalError;
};
template <> struct boundary_status<LayaStatus> {
    static constexpr auto allocation = LayaStatus::AllocationFailed;
    static constexpr auto internal = LayaStatus::InternalError;
};
template <> struct boundary_status<SystemOneStatus> {
    static constexpr auto allocation = SystemOneStatus::AllocationFailed;
    static constexpr auto internal = SystemOneStatus::InternalError;
};
template <> struct boundary_status<BorrowedWorkloadStatus> {
    static constexpr auto allocation = BorrowedWorkloadStatus::AllocationFailed;
    static constexpr auto internal = BorrowedWorkloadStatus::InternalError;
};
template <> struct boundary_status<TracingStatus> {
    static constexpr auto allocation = TracingStatus::OutOfMemory;
    static constexpr auto internal = TracingStatus::Internal;
};
template <> struct boundary_status<SessionStateStatus> {
    static constexpr auto allocation = SessionStateStatus::OutOfMemory;
    static constexpr auto internal = SessionStateStatus::InternalError;
};
template <> struct boundary_status<StateStatus> {
    static constexpr auto allocation = StateStatus::OutOfMemory;
    static constexpr auto internal = StateStatus::InternalError;
};

namespace {

enum class StagePlanBatchStatus : std::int32_t {
    Ok = 0,
    Unsupported = 1,
    Rejected = 2,
    BackendFailed = 3,
    AllocationFailed = 4,
    InternalError = 5,
};

} // namespace

template <> struct boundary_status<std::int32_t> {
    static constexpr std::int32_t allocation =
        std::to_underlying(StagePlanBatchStatus::AllocationFailed);
    static constexpr std::int32_t internal =
        std::to_underlying(StagePlanBatchStatus::InternalError);
};

namespace {

template <typename Result> struct status_of {
    using type = decltype(Result::status);
};
template <typename Result>
    requires std::is_enum_v<Result>
struct status_of<Result> {
    using type = Result;
};

template <typename Result>
constexpr Result failed_with(typename status_of<Result>::type status) noexcept {
    if constexpr (std::is_enum_v<Result>) {
        return status;
    } else {
        Result result{};
        result.status = status;
        return result;
    }
}

// Last line of defence: nothing below may unwind into Rust.
template <typename Result, std::invocable Body>
    requires std::same_as<std::invoke_result_t<Body>, Result>
Result guarded(Body&& body) noexcept {
    using Boundary = boundary_status<typename status_of<Result>::type>;
    try {
        return std::forward<Body>(body)();
    } catch (const std::bad_alloc&) {
        return failed_with<Result>(Boundary::allocation);
    } catch (...) {
        return failed_with<Result>(Boundary::internal);
    }
}

// A Rust &[i32] is layout-compatible with Token; `scratch` is written only on
// standard libraries without start_lifetime_as.
std::span<const Token> as_tokens(rust::Slice<const std::int32_t> tokens,
                                 std::vector<Token>& scratch) {
    return detail::tokens_from_native(std::span<const std::int32_t>{tokens.data(), tokens.size()},
                                      scratch);
}

constexpr NgramStatus to_status(skippy::NgramError error) noexcept {
    switch (error) {
    case skippy::NgramError::InvalidWindow: return NgramStatus::InvalidWindow;
    case skippy::NgramError::HistoryOverflow: return NgramStatus::HistoryOverflow;
    }
    return NgramStatus::InternalError;
}

constexpr const char* describe_ngram_error(skippy::NgramError error) noexcept {
    switch (error) {
    case skippy::NgramError::InvalidWindow:
        return "invalid n-gram window: must satisfy 1 <= min <= max <= 4";
    case skippy::NgramError::HistoryOverflow: return "n-gram history exceeds INT32_MAX tokens";
    }
    return "unknown n-gram error";
}

inline rust::String error_text(skippy::NgramError error) noexcept {
    return rust::String::lossy(describe_ngram_error(error));
}

template <typename Result> Result ngram_failed(skippy::NgramError error) noexcept {
    Result result{};
    result.status = to_status(error);
    result.error = error_text(error);
    return result;
}

constexpr LogprobStatus to_status(skippy::LogprobError error) noexcept {
    switch (error) {
    case skippy::LogprobError::EmptyLogits: return LogprobStatus::EmptyLogits;
    case skippy::LogprobError::TokenOutOfRange: return LogprobStatus::TokenOutOfRange;
    case skippy::LogprobError::TopCountTooLarge: return LogprobStatus::TopCountTooLarge;
    case skippy::LogprobError::NonFiniteLogits: return LogprobStatus::NonFiniteLogits;
    }
    return LogprobStatus::InternalError;
}

constexpr const char* describe_logprob_error(skippy::LogprobError error) noexcept {
    switch (error) {
    case skippy::LogprobError::EmptyLogits: return "logits row is empty";
    case skippy::LogprobError::TokenOutOfRange: return "sampled token is out of range";
    case skippy::LogprobError::TopCountTooLarge:
        return "requested top_logprobs exceeds maximum (20)";
    case skippy::LogprobError::NonFiniteLogits:
        return "logits row contains NaN, +infinity, or only masked entries";
    }
    return "unknown logprob failure";
}

inline rust::String error_text(skippy::LogprobError error) noexcept {
    return rust::String::lossy(describe_logprob_error(error));
}

inline TokenLogprobsResult logprobs_failed(skippy::LogprobError error,
                                           std::int32_t sampled_token) noexcept {
    return TokenLogprobsResult{.status = to_status(error),
                               .token = sampled_token,
                               .logprob = 0.0F,
                               .top = {},
                               .error = error_text(error)};
}

TokenLogprobsResult to_ffi_logprobs(const skippy::TokenLogprobs& computed) {
    TokenLogprobsResult result{};
    result.status = LogprobStatus::Ok;
    result.token = std::to_underlying(computed.token);
    result.logprob = computed.logprob;
    const auto top = computed.top_entries();
    result.top.reserve(top.size());
    std::ranges::for_each(top, [&](const skippy::TokenLogprob& entry) {
        result.top.push_back(TokenLogprobEntry{
            .token = std::to_underlying(entry.token),
            .logprob = entry.logprob,
        });
    });
    return result;
}

constexpr SignalStatus to_status(skippy::SignalError error) noexcept {
    switch (error) {
    case skippy::SignalError::EmptyLogits: return SignalStatus::EmptyLogits;
    case skippy::SignalError::NonFiniteLogits: return SignalStatus::NonFiniteLogits;
    case skippy::SignalError::ZeroWindowSize: return SignalStatus::ZeroWindowSize;
    case skippy::SignalError::EmptyHistory: return SignalStatus::EmptyHistory;
    }
    return SignalStatus::InternalError;
}

constexpr const char* describe_signal_error(skippy::SignalError error) noexcept {
    switch (error) {
    case skippy::SignalError::EmptyLogits: return "logits row is empty";
    case skippy::SignalError::NonFiniteLogits:
        return "logits row contains NaN, +infinity, or only masked entries";
    case skippy::SignalError::ZeroWindowSize: return "signal window size must be greater than zero";
    case skippy::SignalError::EmptyHistory: return "token signal history is empty";
    }
    return "unknown signal failure";
}

inline rust::String error_text(skippy::SignalError error) noexcept {
    return rust::String::lossy(describe_signal_error(error));
}

constexpr TokenSignalRecord to_ffi(const skippy::TokenSignal& signal) noexcept {
    return TokenSignalRecord{
        .entropy = signal.entropy,
        .top_logprob = signal.top_logprob,
        .second_logprob = signal.second_logprob,
        .margin = signal.margin,
        .top_token = std::to_underlying(signal.top_token),
        .second_token = std::to_underlying(signal.second_token),
    };
}

constexpr skippy::TokenSignal from_ffi(const TokenSignalRecord& record) noexcept {
    return skippy::TokenSignal{
        .entropy = record.entropy,
        .top_logprob = record.top_logprob,
        .second_logprob = record.second_logprob,
        .margin = record.margin,
        .top_token = skippy::Token{record.top_token},
        .second_token = skippy::Token{record.second_token},
    };
}

constexpr GenerationSignalWindowRecord
to_ffi(const skippy::GenerationSignalWindow& window) noexcept {
    return GenerationSignalWindowRecord{
        .token_count = window.token_count,
        .mean_entropy = window.mean_entropy,
        .max_entropy = window.max_entropy,
        .mean_margin = window.mean_margin,
        .min_margin = window.min_margin,
        .high_entropy_count = window.high_entropy_count,
        .repetition_count = window.repetition_count,
    };
}

} // namespace

// NOLINTBEGIN(bugprone-easily-swappable-parameters): cxx bridge signature fixed by skippy-sys/src/lib.rs
TokenLogprobsResult compute_token_logprobs(rust::Slice<const float> logits,
                                           std::int32_t sampled_token,
                                           std::uint32_t top_logprobs) noexcept {
    // NOLINTEND(bugprone-easily-swappable-parameters)
    return guarded<TokenLogprobsResult>([&] {
        const auto wanted = skippy::TopLogprobCount::make(top_logprobs);
        if (!wanted) return logprobs_failed(wanted.error(), sampled_token);
        const auto computed =
            skippy::compute_token_logprobs(std::span<const float>{logits.data(), logits.size()},
                                           skippy::Token{sampled_token}, *wanted);
        if (!computed) return logprobs_failed(computed.error(), sampled_token);
        return to_ffi_logprobs(*computed);
    });
}

TokenSignalResult compute_token_signal(rust::Slice<const float> logits) noexcept {
    return guarded<TokenSignalResult>([&] {
        const auto computed =
            skippy::compute_token_signal(std::span<const float>{logits.data(), logits.size()});
        if (!computed) {
            return TokenSignalResult{.status = to_status(computed.error()),
                                     .signal = {},
                                     .error = error_text(computed.error())};
        }
        return TokenSignalResult{
            .status = SignalStatus::Ok,
            .signal = to_ffi(*computed),
            .error = {},
        };
    });
}

SignalWindowResult summarize_signal_window(rust::Slice<const TokenSignalRecord> signals,
                                           rust::Slice<const std::int32_t> recent_tokens,
                                           std::uint32_t window_tokens) noexcept {
    return guarded<SignalWindowResult>([&] {
        const auto window = skippy::SignalWindowSize::make(window_tokens);
        if (!window) {
            return SignalWindowResult{.status = to_status(window.error()),
                                      .window = {},
                                      .error = error_text(window.error())};
        }
        if (signals.empty()) {
            return SignalWindowResult{.status = to_status(skippy::SignalError::EmptyHistory),
                                      .window = {},
                                      .error = error_text(skippy::SignalError::EmptyHistory)};
        }
        const auto tail_records =
            std::span<const TokenSignalRecord>{signals.data(), signals.size()}.last(
                std::min<std::size_t>(window_tokens, signals.size()));
        std::vector<skippy::TokenSignal> native_signals;
        native_signals.reserve(tail_records.size());
        std::ranges::transform(tail_records, std::back_inserter(native_signals),
                               [](const TokenSignalRecord& record) { return from_ffi(record); });
        std::vector<Token> token_scratch;
        const auto summary = skippy::summarize_signal_window(
            native_signals, as_tokens(recent_tokens, token_scratch), *window);
        if (!summary) {
            return SignalWindowResult{.status = to_status(summary.error()),
                                      .window = {},
                                      .error = error_text(summary.error())};
        }
        return SignalWindowResult{
            .status = SignalStatus::Ok,
            .window = to_ffi(*summary),
            .error = {},
        };
    });
}

static_assert(to_status(skippy::SignalError::EmptyLogits) == SignalStatus::EmptyLogits);
static_assert(to_status(skippy::SignalError::NonFiniteLogits) == SignalStatus::NonFiniteLogits);
static_assert(to_status(skippy::SignalError::ZeroWindowSize) == SignalStatus::ZeroWindowSize);
static_assert(to_status(skippy::SignalError::EmptyHistory) == SignalStatus::EmptyHistory);

// NOLINTNEXTLINE(bugprone-easily-swappable-parameters): cxx bridge signature fixed by skippy-sys/src/lib.rs
NgramCacheResult ngram_cache_create(std::uint16_t min_len, std::uint16_t max_len) noexcept {
    return guarded<NgramCacheResult>([&] {
        const auto window = skippy::NgramWindow::make(min_len, max_len);
        if (!window) return ngram_failed<NgramCacheResult>(window.error());
        return NgramCacheResult{
            .status = NgramStatus::Ok,
            .cache = std::make_unique<NgramCacheHandle>(skippy::NgramCache{*window}),
            .error = {},
        };
    });
}

NgramOpResult NgramCacheHandle::reset(rust::Slice<const std::int32_t> tokens) noexcept {
    return guarded<NgramOpResult>([&] {
        const auto result = cache_.reset(as_tokens(tokens, token_scratch_));
        if (!result) return ngram_failed<NgramOpResult>(result.error());
        return NgramOpResult{.status = NgramStatus::Ok, .error = {}};
    });
}

NgramOpResult NgramCacheHandle::append(rust::Slice<const std::int32_t> tokens) noexcept {
    return guarded<NgramOpResult>([&] {
        const auto result = cache_.append(as_tokens(tokens, token_scratch_));
        if (!result) return ngram_failed<NgramOpResult>(result.error());
        return NgramOpResult{.status = NgramStatus::Ok, .error = {}};
    });
}

NgramDraftResult NgramCacheHandle::draft_after(rust::Slice<const std::int32_t> prefix,
                                               std::uint16_t max_draft) const noexcept {
    return guarded<NgramDraftResult>([&] {
        NgramDraftResult result{};
        result.status = NgramStatus::Ok;
        if (max_draft == 0) return result;
        std::vector<Token> prefix_scratch;
        const auto drafted = cache_.draft_after(as_tokens(prefix, prefix_scratch), max_draft);
        result.tokens.reserve(drafted.size());
        std::ranges::for_each(
            drafted, [&](Token token) { result.tokens.push_back(std::to_underlying(token)); });
        return result;
    });
}

static_assert(skippy::kNgramMin == 1);
static_assert(skippy::kNgramMax == 4);
static_assert(to_status(skippy::NgramError::InvalidWindow) == NgramStatus::InvalidWindow);
static_assert(to_status(skippy::NgramError::HistoryOverflow) == NgramStatus::HistoryOverflow);

// --- Tracing ---

namespace {

inline rust::String lossy_trace_view(std::string_view text) noexcept {
    return text.empty() ? rust::String{} : rust::String::lossy(text.data(), text.size());
}

[[nodiscard]] skippy::SpanText to_span_text(const rust::String& text) noexcept {
    return skippy::SpanText::from_bytes(std::string_view{text.data(), text.size()});
}

constexpr GpuOpClass to_ffi_op_class(skippy::GpuOpClass op_class) noexcept {
    switch (op_class) {
    case skippy::GpuOpClass::Other: return GpuOpClass::Other;
    case skippy::GpuOpClass::Attention: return GpuOpClass::Attention;
    case skippy::GpuOpClass::Matmul: return GpuOpClass::Matmul;
    case skippy::GpuOpClass::Recurrent: return GpuOpClass::Recurrent;
    case skippy::GpuOpClass::KvWrite: return GpuOpClass::KvWrite;
    case skippy::GpuOpClass::Mixed: return GpuOpClass::Mixed;
    }
    return GpuOpClass::Mixed;
}

constexpr skippy::GpuOpClass from_ffi_op_class(GpuOpClass op_class) noexcept {
    switch (op_class) {
    case GpuOpClass::Other: return skippy::GpuOpClass::Other;
    case GpuOpClass::Attention: return skippy::GpuOpClass::Attention;
    case GpuOpClass::Matmul: return skippy::GpuOpClass::Matmul;
    case GpuOpClass::Recurrent: return skippy::GpuOpClass::Recurrent;
    case GpuOpClass::KvWrite: return skippy::GpuOpClass::KvWrite;
    case GpuOpClass::Mixed: return skippy::GpuOpClass::Mixed;
    }
    return skippy::GpuOpClass::Mixed;
}

NativeSpanRecord to_ffi_span(const skippy::NativeSpanRecord& rec) noexcept {
    return NativeSpanRecord{
        .abi_version = rec.abi_version,
        .id = rec.id.raw(),
        .parent = rec.parent,
        .name = lossy_trace_view(rec.name.as_view()),
        .detail = lossy_trace_view(rec.detail.as_view()),
        .start_unix_ns = rec.timestamps.start_unix_ns,
        .end_unix_ns = rec.timestamps.end_unix_ns,
        .value_name = lossy_trace_view(rec.value_name.as_view()),
        .value = rec.value,
        .name_truncated = rec.name.truncated(),
        .detail_truncated = rec.detail.truncated(),
        .value_name_truncated = rec.value_name.truncated(),
    };
}

GpuCommandTimingRecord to_ffi_timing(const skippy::GpuCommandTimingRecord& rec) noexcept {
    return GpuCommandTimingRecord{
        .abi_version = rec.abi_version,
        .tag = rec.tag.raw(),
        .backend_name = lossy_trace_view(rec.backend_name.as_view()),
        .context_id = rec.context_id,
        .compute_index = rec.compute_index,
        .command_index = rec.command_index,
        .command_count = rec.command_count,
        .node_count = rec.node_count,
        .status = rec.status,
        .encode_start_unix_ns = rec.timestamps.encode_start_unix_ns,
        .encode_end_unix_ns = rec.timestamps.encode_end_unix_ns,
        .execute_start_unix_ns = rec.timestamps.execute_start_unix_ns,
        .execute_end_unix_ns = rec.timestamps.execute_end_unix_ns,
        .op_class = to_ffi_op_class(rec.op_class),
        .layer = rec.layer,
        .split_by_class = rec.split_by_class,
        .attention_kv_cells = rec.attention_kv_cells,
        .attention_queries = rec.attention_queries,
        .attention_row_list_nodes = rec.attention_row_list_nodes,
        .attention_flash_nodes = rec.attention_flash_nodes,
        .attention_nodes = rec.attention_nodes,
        .matmul_nodes = rec.matmul_nodes,
        .recurrent_nodes = rec.recurrent_nodes,
        .kv_write_nodes = rec.kv_write_nodes,
        .other_nodes = rec.other_nodes,
        .attention_bytes = rec.attention_bytes,
        .matmul_bytes = rec.matmul_bytes,
        .recurrent_bytes = rec.recurrent_bytes,
        .kv_write_bytes = rec.kv_write_bytes,
        .other_bytes = rec.other_bytes,
        .recurrent_states = rec.recurrent_states,
        .recurrent_states_carried = rec.recurrent_states_carried,
    };
}

} // namespace

TraceCollectorResult create_trace_collector() noexcept {
    return guarded<TraceCollectorResult>([] {
        return TraceCollectorResult{
            .status = TracingStatus::Ok,
            .collector = std::make_unique<TraceCollectorHandle>(),
            .error = {},
        };
    });
}

// NOLINTNEXTLINE(skippy-bridge-barrier): lock-free atomic fetch_add; cannot throw
std::uint64_t TraceCollectorHandle::next_span_id() const noexcept {
    return collector_ref().next_span_id().raw();
}

TraceRecordResult TraceCollectorHandle::record_span(const NativeSpanRecord& record) const noexcept {
    return guarded<TraceRecordResult>([&] {
        const auto span_id = record.id == 0
                                 ? std::optional<skippy::SpanId>{collector_ref().next_span_id()}
                                 : skippy::SpanId::parse(record.id);
        if (!span_id) {
            return TraceRecordResult{
                .status = TracingStatus::InvalidTag,
                .recorded = false,
                .error = rust::String::lossy("invalid native span id: bit 63 must be set"),
            };
        }
        const bool recorded = collector_ref().record_span(skippy::NativeSpanRecord{
            .abi_version =
                record.abi_version == 0 ? skippy::kNativeSpanAbiVersion : record.abi_version,
            .id = *span_id,
            .parent = record.parent,
            .name = to_span_text(record.name),
            .detail = to_span_text(record.detail),
            .timestamps =
                {
                    .start_unix_ns = record.start_unix_ns,
                    .end_unix_ns = record.end_unix_ns,
                },
            .value_name = to_span_text(record.value_name),
            .value = record.value,
        });
        return TraceRecordResult{.status = TracingStatus::Ok, .recorded = recorded, .error = {}};
    });
}

TraceRecordResult
TraceCollectorHandle::record_gpu_timing(const GpuCommandTimingRecord& record) const noexcept {
    return guarded<TraceRecordResult>([&] {
        const auto tag = skippy::TraceTag::make(record.tag);
        if (!tag) {
            return TraceRecordResult{
                .status = TracingStatus::InvalidTag,
                .recorded = false,
                .error = rust::String::lossy(
                    "invalid trace tag: bit 63 is reserved for native span IDs"),
            };
        }
        const bool recorded = collector_ref().record_gpu_timing(skippy::GpuCommandTimingRecord{
            .abi_version =
                record.abi_version == 0 ? skippy::kGpuCommandTimingAbiVersion : record.abi_version,
            .tag = *tag,
            .backend_name = to_span_text(record.backend_name),
            .context_id = record.context_id,
            .compute_index = record.compute_index,
            .command_index = record.command_index,
            .command_count = record.command_count,
            .node_count = record.node_count,
            .status = record.status,
            .timestamps =
                {
                    .encode_start_unix_ns = record.encode_start_unix_ns,
                    .encode_end_unix_ns = record.encode_end_unix_ns,
                    .execute_start_unix_ns = record.execute_start_unix_ns,
                    .execute_end_unix_ns = record.execute_end_unix_ns,
                },
            .op_class = from_ffi_op_class(record.op_class),
            .layer = record.layer,
            .split_by_class = record.split_by_class,
            .attention_kv_cells = record.attention_kv_cells,
            .attention_queries = record.attention_queries,
            .attention_row_list_nodes = record.attention_row_list_nodes,
            .attention_flash_nodes = record.attention_flash_nodes,
            .attention_nodes = record.attention_nodes,
            .matmul_nodes = record.matmul_nodes,
            .recurrent_nodes = record.recurrent_nodes,
            .kv_write_nodes = record.kv_write_nodes,
            .other_nodes = record.other_nodes,
            .attention_bytes = record.attention_bytes,
            .matmul_bytes = record.matmul_bytes,
            .recurrent_bytes = record.recurrent_bytes,
            .kv_write_bytes = record.kv_write_bytes,
            .other_bytes = record.other_bytes,
            .recurrent_states = record.recurrent_states,
            .recurrent_states_carried = record.recurrent_states_carried,
        });
        return TraceRecordResult{.status = TracingStatus::Ok, .recorded = recorded, .error = {}};
    });
}

TraceSpansResult TraceCollectorHandle::drain_spans(std::size_t max_records) const noexcept {
    return guarded<TraceSpansResult>([&] {
        const auto drained = collector_ref().drain_spans(max_records);
        TraceSpansResult result{};
        result.status = TracingStatus::Ok;
        result.dropped = collector_ref().dropped_spans();
        result.spans.reserve(drained.size());
        std::ranges::transform(drained, std::back_inserter(result.spans), to_ffi_span);
        return result;
    });
}

GpuTimingsResult TraceCollectorHandle::drain_gpu_timings(std::size_t max_records) const noexcept {
    return guarded<GpuTimingsResult>([&] {
        const auto drained = collector_ref().drain_gpu_timings(max_records);
        GpuTimingsResult result{};
        result.status = TracingStatus::Ok;
        result.dropped = collector_ref().dropped_gpu_timings();
        result.timings.reserve(drained.size());
        std::ranges::transform(drained, std::back_inserter(result.timings), to_ffi_timing);
        return result;
    });
}

// NOLINTNEXTLINE(skippy-bridge-barrier): lock-free atomic load; cannot throw
std::uint64_t TraceCollectorHandle::dropped_spans() const noexcept {
    return collector_ref().dropped_spans();
}

// NOLINTNEXTLINE(skippy-bridge-barrier): lock-free atomic load; cannot throw
std::uint64_t TraceCollectorHandle::dropped_gpu_timings() const noexcept {
    return collector_ref().dropped_gpu_timings();
}

// --- Context Logprobs & SessionState ---

namespace {

constexpr SessionStateStatus to_status(skippy::SessionStateError error) noexcept {
    switch (error) {
    case skippy::SessionStateError::NegativePosition: return SessionStateStatus::NegativePosition;
    case skippy::SessionStateError::PositionOverflow: return SessionStateStatus::PositionOverflow;
    case skippy::SessionStateError::PositionExceedsHistory:
        return SessionStateStatus::PositionExceedsHistory;
    case skippy::SessionStateError::HistoryLengthMismatch:
        return SessionStateStatus::HistoryLengthMismatch;
    case skippy::SessionStateError::ResetRequired: return SessionStateStatus::ResetRequired;
    }
    return SessionStateStatus::InternalError;
}

static_assert(to_status(skippy::SessionStateError::NegativePosition) ==
              SessionStateStatus::NegativePosition);
static_assert(to_status(skippy::SessionStateError::PositionOverflow) ==
              SessionStateStatus::PositionOverflow);
static_assert(to_status(skippy::SessionStateError::PositionExceedsHistory) ==
              SessionStateStatus::PositionExceedsHistory);
static_assert(to_status(skippy::SessionStateError::HistoryLengthMismatch) ==
              SessionStateStatus::HistoryLengthMismatch);
static_assert(to_status(skippy::SessionStateError::ResetRequired) ==
              SessionStateStatus::ResetRequired);

constexpr const char* describe_session_state_error(skippy::SessionStateError error) noexcept {
    switch (error) {
    case skippy::SessionStateError::NegativePosition:
        return "session position must be non-negative";
    case skippy::SessionStateError::PositionOverflow: return "session position exceeds INT32_MAX";
    case skippy::SessionStateError::PositionExceedsHistory:
        return "trim target position exceeds current session position";
    case skippy::SessionStateError::HistoryLengthMismatch:
        return "restored token history length does not match session position";
    case skippy::SessionStateError::ResetRequired:
        return "session requires reset before recording additional decoded tokens";
    }
    return "unknown session state error";
}

template <typename Result>
Result session_state_failed(SessionStateStatus status, const char* message) noexcept {
    Result result{};
    result.status = status;
    result.error = rust::String::lossy(message);
    return result;
}

template <typename Result> Result session_state_failed(skippy::SessionStateError error) noexcept {
    return session_state_failed<Result>(to_status(error), describe_session_state_error(error));
}

SessionTokenLogprobsRecord to_ffi_session_logprobs(const skippy::TokenLogprobs& entry) {
    SessionTokenLogprobsRecord record{};
    record.token = std::to_underlying(entry.token);
    record.logprob = entry.logprob;
    const auto top = entry.top_entries();
    record.top.reserve(top.size());
    std::ranges::for_each(top, [&](const skippy::TokenLogprob& item) {
        record.top.push_back(TokenLogprobEntry{
            .token = std::to_underlying(item.token),
            .logprob = item.logprob,
        });
    });
    return record;
}

} // namespace

SessionStateCreateResult new_session_state() noexcept {
    return guarded<SessionStateCreateResult>([] {
        return SessionStateCreateResult{
            .status = SessionStateStatus::Ok,
            .state = std::make_unique<SessionStateHandle>(),
            .error = {},
        };
    });
}

SessionStateCreateResult session_state_from_borrowed_prefix(std::int32_t prefix_tokens) noexcept {
    return guarded<SessionStateCreateResult>([&] {
        const auto pos = skippy::SessionPosition::make(prefix_tokens);
        if (!pos) return session_state_failed<SessionStateCreateResult>(pos.error());
        return SessionStateCreateResult{
            .status = SessionStateStatus::Ok,
            .state = std::make_unique<SessionStateHandle>(
                skippy::SessionState::from_borrowed_prefix(*pos)),
            .error = {},
        };
    });
}

// NOLINTNEXTLINE(skippy-bridge-barrier): nothrow scalar getter; cannot throw
std::int32_t SessionStateHandle::position() const noexcept { return state_.position().value(); }

// NOLINTNEXTLINE(skippy-bridge-barrier): nothrow boolean getter; cannot throw
bool SessionStateHandle::has_borrowed_prefix() const noexcept {
    return state_.borrowed_prefix_tokens().has_value();
}

// NOLINTNEXTLINE(skippy-bridge-barrier): nothrow scalar getter; cannot throw
std::int32_t SessionStateHandle::borrowed_prefix_tokens() const noexcept {
    const auto prefix = state_.borrowed_prefix_tokens();
    return prefix ? prefix->value() : 0;
}

// NOLINTNEXTLINE(skippy-bridge-barrier): nothrow boolean getter; cannot throw
bool SessionStateHandle::reset_required() const noexcept { return state_.reset_required(); }

// NOLINTNEXTLINE(skippy-bridge-barrier): nothrow POD counter getter; cannot throw
SessionVerifyRollbackCounts SessionStateHandle::verify_rollbacks() const noexcept {
    const auto counts = state_.verify_rollbacks();
    return SessionVerifyRollbackCounts{
        .in_place = counts.in_place,
        .checkpointed = counts.checkpointed,
    };
}

SessionTokenHistoryResult SessionStateHandle::token_history() const noexcept {
    return guarded<SessionTokenHistoryResult>([&] {
        const auto history = state_.token_history();
        SessionTokenHistoryResult result{};
        result.status = SessionStateStatus::Ok;
        result.tokens.reserve(history.size());
        std::ranges::for_each(
            history, [&](Token token) { result.tokens.push_back(std::to_underlying(token)); });
        return result;
    });
}

SessionSignalsResult SessionStateHandle::signal_history() const noexcept {
    return guarded<SessionSignalsResult>([&] {
        const auto signals = state_.signal_history();
        SessionSignalsResult result{};
        result.status = SessionStateStatus::Ok;
        result.signals.reserve(signals.size());
        std::ranges::for_each(signals, [&](const skippy::TokenSignal& signal) {
            result.signals.push_back(to_ffi(signal));
        });
        return result;
    });
}

// NOLINTNEXTLINE(skippy-bridge-barrier): nothrow size getter; cannot throw
std::size_t SessionStateHandle::pending_logprobs_count() const noexcept {
    return state_.pending_logprobs().size();
}

SessionStateOpResult
SessionStateHandle::record_decoded_tokens(rust::Slice<const std::int32_t> tokens) noexcept {
    return guarded<SessionStateOpResult>([&] {
        const auto res = state_.record_decoded_tokens(as_tokens(tokens, token_scratch_));
        if (!res) return session_state_failed<SessionStateOpResult>(res.error());
        return SessionStateOpResult{.status = SessionStateStatus::Ok, .error = {}};
    });
}

SessionStateOpResult SessionStateHandle::record_token_signal(TokenSignalRecord signal) noexcept {
    return guarded<SessionStateOpResult>([&] {
        state_.record_token_signal(from_ffi(signal));
        return SessionStateOpResult{.status = SessionStateStatus::Ok, .error = {}};
    });
}

// NOLINTBEGIN(bugprone-easily-swappable-parameters): cxx bridge signature fixed by skippy-sys/src/lib.rs
SessionStateOpResult
SessionStateHandle::record_token_logprobs(std::int32_t sampled_token, float logprob,
                                          rust::Slice<const TokenLogprobEntry> top) noexcept {
    // NOLINTEND(bugprone-easily-swappable-parameters)
    return guarded<SessionStateOpResult>([&] {
        const auto narrowed = skippy::narrow<std::uint32_t>(top.size());
        if (!narrowed) {
            return session_state_failed<SessionStateOpResult>(SessionStateStatus::TopCountTooLarge,
                                                              "requested top_logprobs exceeds "
                                                              "maximum (20)");
        }
        const auto count = skippy::TopLogprobCount::make(*narrowed);
        if (!count) {
            return session_state_failed<SessionStateOpResult>(SessionStateStatus::TopCountTooLarge,
                                                              "requested top_logprobs exceeds "
                                                              "maximum (20)");
        }
        skippy::TokenLogprobs entry{};
        entry.token = skippy::Token{sampled_token};
        entry.logprob = logprob;
        entry.top_count = *narrowed;
        std::ranges::transform(top, entry.top.begin(), [](const TokenLogprobEntry& item) {
            return skippy::TokenLogprob{
                .token = skippy::Token{item.token},
                .logprob = item.logprob,
            };
        });
        state_.record_token_logprobs(entry);
        return SessionStateOpResult{.status = SessionStateStatus::Ok, .error = {}};
    });
}

SessionLogprobsBatchResult SessionStateHandle::take_token_logprobs(std::size_t max_count) noexcept {
    return guarded<SessionLogprobsBatchResult>([&] {
        const auto taken = state_.take_token_logprobs(max_count);
        SessionLogprobsBatchResult result{};
        result.status = SessionStateStatus::Ok;
        result.entries.reserve(taken.size());
        std::ranges::transform(
            taken, std::back_inserter(result.entries),
            [](const skippy::TokenLogprobs& entry) { return to_ffi_session_logprobs(entry); });
        return result;
    });
}

// NOLINTNEXTLINE(skippy-bridge-barrier): delegates to noexcept counter increment; cannot throw
void SessionStateHandle::record_verify_in_place() noexcept { state_.record_verify_in_place(); }

// NOLINTNEXTLINE(skippy-bridge-barrier): delegates to noexcept counter increment; cannot throw
void SessionStateHandle::record_verify_checkpointed() noexcept {
    state_.record_verify_checkpointed();
}

// NOLINTNEXTLINE(skippy-bridge-barrier): delegates to noexcept flag setter; cannot throw
void SessionStateHandle::mark_reset_required() noexcept { state_.mark_reset_required(); }

SessionStateOpResult SessionStateHandle::trim(std::int32_t target) noexcept {
    return guarded<SessionStateOpResult>([&] {
        const auto pos = skippy::SessionPosition::make(target);
        if (!pos) return session_state_failed<SessionStateOpResult>(pos.error());
        const auto trimmed = state_.trim(*pos);
        if (!trimmed) return session_state_failed<SessionStateOpResult>(trimmed.error());
        return SessionStateOpResult{.status = SessionStateStatus::Ok, .error = {}};
    });
}

SessionStateOpResult SessionStateHandle::set_position(std::int32_t target) noexcept {
    return guarded<SessionStateOpResult>([&] {
        const auto pos = skippy::SessionPosition::make(target);
        if (!pos) return session_state_failed<SessionStateOpResult>(pos.error());
        state_.set_position(*pos);
        return SessionStateOpResult{.status = SessionStateStatus::Ok, .error = {}};
    });
}

SessionStateOpResult
SessionStateHandle::restore_prefix(rust::Slice<const std::int32_t> prefix_tokens) noexcept {
    return guarded<SessionStateOpResult>([&] {
        const auto res = state_.restore_prefix(as_tokens(prefix_tokens, token_scratch_));
        if (!res) return session_state_failed<SessionStateOpResult>(res.error());
        return SessionStateOpResult{.status = SessionStateStatus::Ok, .error = {}};
    });
}

SessionStateOpResult
SessionStateHandle::restore_token_history(rust::Slice<const std::int32_t> tokens) noexcept {
    return guarded<SessionStateOpResult>([&] {
        const auto res = state_.restore_token_history(as_tokens(tokens, token_scratch_));
        if (!res) return session_state_failed<SessionStateOpResult>(res.error());
        return SessionStateOpResult{.status = SessionStateStatus::Ok, .error = {}};
    });
}

// NOLINTNEXTLINE(skippy-bridge-barrier): delegates to noexcept reset; cannot throw
void SessionStateHandle::reset() noexcept { state_.reset(); }

// NOLINTNEXTLINE(skippy-bridge-barrier): delegates to noexcept state clear; cannot throw
void SessionStateHandle::clear_for_non_chat_workload() noexcept {
    state_.clear_for_non_chat_workload();
}

} // namespace skippy::ffi

#if defined(SKIPPY_SYS_CORE_ONLY)

// skippy-sys built without a llama.cpp checkout (build.rs: `dynamic-loader` with
// no prepared headers). skippy_core is linked and the Bridge exists, so the Rust
// facade constructs; every workload answers with a typed failure carrying
// kCoreOnly instead of a link error or a null dereference.

namespace skippy::ffi {

namespace {

constexpr const char* kCoreOnly = "skippy-sys was built without llama.cpp headers "
                                  "(SKIPPY_SYS_CORE_ONLY): the llama backend is unavailable";

} // namespace

struct Bridge::Impl {};

Bridge::Bridge() : impl_(std::make_unique<Impl>()) {}
Bridge::~Bridge() = default;

std::unique_ptr<Bridge> new_bridge() noexcept {
    try {
        return std::make_unique<Bridge>();
    } catch (...) {
        return nullptr;
    }
}

ModelResult Bridge::load_model(rust::Str /*path*/) noexcept {
    return {.status = RuntimeStatus::LoadFailed,
            .model = nullptr,
            .error = rust::String::lossy(kCoreOnly)};
}

PlanStagesResult Bridge::plan_stages(rust::Str /*path*/,
                                     std::uint32_t /*stage_count*/) const noexcept {
    return {.ok = false, .error = rust::String::lossy(kCoreOnly), .stages = {}};
}

StagedModelResult Bridge::load_staged_model(rust::Str /*path*/, std::uint32_t /*stages*/,
                                            std::uint32_t /*index*/) noexcept {
    return {.ok = false, .error = rust::String::lossy(kCoreOnly), .model = nullptr};
}

StagedModelResult Bridge::load_staged_model_host_experts(rust::Str /*path*/,
                                                         std::uint32_t /*stages*/,
                                                         std::uint32_t /*index*/,
                                                         std::int32_t /*host_start*/,
                                                         std::int32_t /*host_end*/) noexcept {
    return {.ok = false, .error = rust::String::lossy(kCoreOnly), .model = nullptr};
}

StagedModelResult Bridge::load_staged_model_verify_rollback(rust::Str /*path*/,
                                                            std::uint32_t /*stages*/,
                                                            std::uint32_t /*index*/,
                                                            std::uint32_t /*rollback*/) noexcept {
    return {.ok = false, .error = rust::String::lossy(kCoreOnly), .model = nullptr};
}

StagedSessionResult Bridge::create_staged_session(const StagedModel& /*model*/) noexcept {
    return {.ok = false, .error = rust::String::lossy(kCoreOnly), .session = nullptr};
}

StagedEmbedResult Bridge::staged_embed(StagedSession& /*session*/,
                                       rust::Slice<const std::int32_t> /*tokens*/,
                                       rust::Slice<float> /*output*/) noexcept {
    return {.ok = false, .error = rust::String::lossy(kCoreOnly), .dimensions = 0};
}

ReadoutResult Bridge::staged_readout(StagedSession& /*session*/,
                                     rust::Slice<const std::int32_t> /*tokens*/,
                                     rust::Slice<const std::int32_t> /*selected*/) noexcept {
    return {.ok = false, .error = rust::String::lossy(kCoreOnly), .status = 0, .scores = {}};
}

std::int32_t Bridge::staged_batch_width(const StagedSession& /*session*/) const noexcept {
    return 0;
}

ChainResult Bridge::open_chain(rust::Str /*path*/,
                               rust::Slice<const std::int32_t> /*ranges*/) noexcept {
    return {.ok = false,
            .error = rust::String::lossy(kCoreOnly),
            .chain = std::make_unique<StageChainHandle>()};
}

ChainRunResult Bridge::run_chain(StageChainHandle& /*chain*/,
                                 rust::Slice<const std::int32_t> /*tokens*/) noexcept {
    return {.ok = false, .error = rust::String::lossy(kCoreOnly), .has_frame = false, .frame = {}};
}

ModelFamily Bridge::model_family(rust::Str /*path*/) const noexcept { return ModelFamily::Unknown; }

ChainValidation Bridge::validate_chain(rust::Str /*path*/,
                                       std::uint32_t /*stage_count*/) const noexcept {
    return {.ok = false, .error = rust::String::lossy(kCoreOnly)};
}

RuntimeStatus Bridge::unload_model(Model& /*model*/) noexcept {
    return RuntimeStatus::InvalidModel;
}

SessionResult Bridge::create_session(const Model& /*model*/, SessionConfig /*config*/) noexcept {
    return {.status = RuntimeStatus::InvalidModel, .session = nullptr};
}

RuntimeStatus Bridge::release_session(Session& /*session*/) noexcept {
    return RuntimeStatus::InvalidSession;
}

WorkloadResult Bridge::workload(const Session& /*session*/) const noexcept {
    return {.status = RuntimeStatus::InvalidSession, .info = {}};
}

WorkloadStatus Bridge::tokenize(const Session& /*session*/, rust::Str /*text*/,
                                rust::Vec<std::int32_t>& /*tokens*/) noexcept {
    return WorkloadStatus::UnsupportedWorkload;
}

EmbedResult Bridge::embed(const Session& /*session*/, rust::Slice<const std::int32_t> /*tokens*/,
                          rust::Slice<float> /*output*/) noexcept {
    return {.status = WorkloadStatus::UnsupportedWorkload,
            .dimensions = 0,
            .error = rust::String::lossy(kCoreOnly)};
}

EmbedResult Bridge::embed_batch(const Session& /*session*/,
                                rust::Slice<const std::int32_t> /*tokens*/,
                                rust::Slice<const std::uint32_t> /*lengths*/,
                                rust::Slice<float> /*output*/) noexcept {
    return {.status = WorkloadStatus::UnsupportedWorkload,
            .dimensions = 0,
            .error = rust::String::lossy(kCoreOnly)};
}

RerankResult Bridge::rerank(const Session& /*session*/, rust::Str /*query*/,
                            rust::Str /*document*/) noexcept {
    return {.status = WorkloadStatus::UnsupportedWorkload,
            .score = 0.0F,
            .token_count = 0,
            .error = rust::String::lossy(kCoreOnly)};
}

RerankBatchResult Bridge::rerank_batch(const Session& /*session*/, rust::Str /*query*/,
                                       rust::Slice<const rust::Str> /*documents*/,
                                       rust::Slice<float> /*scores*/) noexcept {
    return {.status = WorkloadStatus::UnsupportedWorkload, .error = rust::String::lossy(kCoreOnly)};
}

EncodeResult Bridge::encode(const Session& /*session*/,
                            rust::Slice<const std::int32_t> /*tokens*/) noexcept {
    return {.status = WorkloadStatus::UnsupportedWorkload,
            .decoder_start = -1,
            .error = rust::String::lossy(kCoreOnly)};
}

// Speech recognition needs no Bridge, and has as little here: no model can
// be opened, so asr_model_info has nothing to read and answers with zeros.
bool asr_supported() noexcept { return false; }

AsrDecodeResult asr_decode_audio(rust::Slice<const std::uint8_t> /*bytes*/) noexcept {
    return {
        .status = AsrStatus::Unsupported, .samples = {}, .error = rust::String::lossy(kCoreOnly)};
}

AsrModelResult asr_model_open(rust::Str /*path*/, rust::Str /*device*/) noexcept {
    return {.status = AsrStatus::Unsupported,
            .model = nullptr,
            .error = rust::String::lossy(kCoreOnly)};
}

AsrModelInfo asr_model_info(const AsrModel& /*model*/) noexcept { return {}; }

AsrTranscribeResult AsrModel::transcribe(rust::Slice<const float> /*samples*/,
                                         const AsrTranscribeOptions& /*options*/,
                                         AsrAbort& /*abort*/) const noexcept {
    return {.status = AsrStatus::Unsupported,
            .segments = {},
            .language = "",
            .duration_seconds = 0.0,
            .error = rust::String::lossy(kCoreOnly)};
}

ClefModelResult clef_model_open(rust::Str /*path*/, std::uint32_t /*context_tokens*/,
                                std::int32_t /*threads*/, std::int32_t /*gpu_layers*/) noexcept {
    return guarded<ClefModelResult>([] {
        return ClefModelResult{
            .status = ClefStatus::Unsupported,
            .model = nullptr,
            .info = {},
            .error = rust::String::lossy(kCoreOnly),
        };
    });
}

ClefPlanResult ClefModel::plan(rust::Str /*request_json*/) const noexcept {
    return guarded<ClefPlanResult>([] {
        return ClefPlanResult{
            .status = ClefStatus::Unsupported,
            .tokens = {},
            .orders = {},
            .option_count = 0,
            .error = rust::String::lossy(kCoreOnly),
        };
    });
}

ClefReadResult ClefModel::read(rust::Str /*request_json*/) noexcept {
    return guarded<ClefReadResult>([] {
        return ClefReadResult{
            .status = ClefStatus::Unsupported,
            .scores = {},
            .error = rust::String::lossy(kCoreOnly),
        };
    });
}

// Nothing to bind: this build puts no llama.cpp entry point behind a pointer.
extern "C" bool skippy_sys_bind_dynamic_symbols(const void* (* /*lookup*/)(const char*,
                                                                           const void*),
                                                const void* /*ctx*/) noexcept {
    return true;
}

extern "C" bool skippy_sys_dynamic_whisper_available() noexcept { return false; }
extern "C" bool skippy_sys_dynamic_laya_available() noexcept { return false; }
extern "C" bool skippy_sys_dynamic_diffusion_available() noexcept { return false; }
extern "C" bool skippy_sys_dynamic_causal_attn_available() noexcept { return false; }

bool laya_supported() noexcept { return false; }

LayaModelResult laya_model_open(rust::Str /*path*/, std::int32_t /*n_threads*/,
                                rust::Str /*device*/) noexcept {
    return guarded<LayaModelResult>([] {
        return LayaModelResult{
            .status = LayaStatus::Unsupported,
            .model = nullptr,
            .info = {},
            .error = rust::String::lossy(kCoreOnly),
        };
    });
}

LayaMemoryResult LayaModel::memory() noexcept {
    return guarded<LayaMemoryResult>([] {
        return LayaMemoryResult{
            .status = LayaStatus::Unsupported,
            .memory = {},
            .error = rust::String::lossy(kCoreOnly),
        };
    });
}

LayaTokenizeResult LayaModel::tokenize(rust::Str /*text*/) const noexcept {
    return guarded<LayaTokenizeResult>([] {
        return LayaTokenizeResult{
            .status = LayaStatus::Unsupported,
            .tokens = {},
            .error = rust::String::lossy(kCoreOnly),
        };
    });
}

LayaReadResult LayaModel::read(rust::Slice<const std::int32_t> /*tokens*/,
                               rust::Slice<const std::int32_t> /*marker_positions*/,
                               rust::Slice<const LayaSequence> /*sequences*/) noexcept {
    return guarded<LayaReadResult>([] {
        return LayaReadResult{
            .status = LayaStatus::Unsupported,
            .logits = {},
            .act_logits = {},
            .error = rust::String::lossy(kCoreOnly),
        };
    });
}

BackendDevicesResult backend_devices() noexcept {
    return guarded<BackendDevicesResult>([] {
        return BackendDevicesResult{
            .status = DeviceStatus::Unsupported,
            .devices = {},
            .error = rust::String::lossy("built without llama backend"),
        };
    });
}

VocabTokenizeResult vocab_tokenize_bounded(const BorrowedLlamaModel* /*model*/, rust::Str /*text*/,
                                           bool /*add_special*/,
                                           std::size_t /*max_tokens*/) noexcept {
    return guarded<VocabTokenizeResult>([] {
        return VocabTokenizeResult{
            .status = VocabStatus::Unsupported,
            .exceeded_limit = false,
            .tokens = {},
            .error = rust::String::lossy(kCoreOnly),
        };
    });
}

VocabDetokenizeResult vocab_detokenize_bytes(const BorrowedLlamaModel* /*model*/,
                                             rust::Slice<const std::int32_t> /*tokens*/) noexcept {
    return guarded<VocabDetokenizeResult>([] {
        return VocabDetokenizeResult{
            .status = VocabStatus::Unsupported,
            .bytes = {},
            .error = rust::String::lossy(kCoreOnly),
        };
    });
}

VocabBoolResult vocab_token_is_eog(const BorrowedLlamaModel* /*model*/,
                                   std::int32_t /*token*/) noexcept {
    return guarded<VocabBoolResult>([] {
        return VocabBoolResult{
            .status = VocabStatus::Unsupported,
            .value = false,
            .error = rust::String::lossy(kCoreOnly),
        };
    });
}

TokenSignalResult compute_context_token_signal(const BorrowedLlamaModel* /*model*/,
                                               BorrowedLlamaContext* /*ctx*/,
                                               std::int32_t /*logits_index*/) noexcept {
    return guarded<TokenSignalResult>([] {
        return TokenSignalResult{
            .status = SignalStatus::Unsupported,
            .signal = {},
            .error = rust::String::lossy(kCoreOnly),
        };
    });
}

ModelPackageOpenResult model_package_open(rust::Str /*path*/) noexcept {
    return guarded<ModelPackageOpenResult>([] {
        return ModelPackageOpenResult{
            .status = PackageStatus::Unsupported,
            .info = nullptr,
            .error = rust::String::lossy(kCoreOnly),
        };
    });
}

// NOLINTNEXTLINE(skippy-bridge-barrier): nothrow size getter; nothing can throw
std::size_t ModelPackageInfo::tensor_count() const noexcept { return 0; }

ModelPackageTensorResult ModelPackageInfo::tensor_at(std::size_t /*index*/) const noexcept {
    return guarded<ModelPackageTensorResult>([] {
        return ModelPackageTensorResult{
            .status = PackageStatus::Unsupported,
            .tensor = {},
            .error = rust::String::lossy(kCoreOnly),
        };
    });
}

PackageWriteResult write_gguf_metadata_from_parts(rust::Slice<const rust::Str> /*input_paths*/,
                                                  rust::Str /*output_path*/) noexcept {
    return guarded<PackageWriteResult>([] {
        return PackageWriteResult{
            .status = PackageStatus::Unsupported,
            .error = rust::String::lossy(kCoreOnly),
        };
    });
}

PackageWriteResult write_gguf_from_parts(rust::Slice<const rust::Str> /*input_paths*/,
                                         rust::Str /*output_path*/,
                                         bool /*consume_inputs*/) noexcept {
    return guarded<PackageWriteResult>([] {
        return PackageWriteResult{
            .status = PackageStatus::Unsupported,
            .error = rust::String::lossy(kCoreOnly),
        };
    });
}

// NOLINTNEXTLINE(skippy-bridge-barrier): constant false in SKIPPY_SYS_CORE_ONLY
bool system_one_supported() noexcept { return false; }

SystemOneCanvasLengthResult system_one_canvas_length(const BorrowedLlamaModel* /*model*/) noexcept {
    return guarded<SystemOneCanvasLengthResult>([] {
        return SystemOneCanvasLengthResult{
            .status = SystemOneStatus::Unsupported,
            .canvas_length = 0,
            .error = rust::String::lossy(kCoreOnly),
        };
    });
}

SystemOneReadResult system_one_read(BorrowedLlamaModel* /*model*/, BorrowedLlamaContext* /*ctx*/,
                                    std::int32_t /*seq_id*/,
                                    rust::Slice<const std::int32_t> /*prompt_tokens*/,
                                    rust::Slice<const std::int32_t> /*canvas_tokens*/,
                                    rust::Slice<const std::int32_t> /*label_token_ids*/,
                                    rust::Slice<const SystemOneSlot> /*slots*/) noexcept {
    return guarded<SystemOneReadResult>([] {
        return SystemOneReadResult{
            .status = SystemOneStatus::Unsupported,
            .probabilities = {},
            .error = rust::String::lossy(kCoreOnly),
        };
    });
}

// NOLINTNEXTLINE(skippy-bridge-barrier): constant false in SKIPPY_SYS_CORE_ONLY
bool model_supports_causal_readout(const BorrowedLlamaModel* /*model*/) noexcept { return false; }

BorrowedWorkloadInfoResult
borrowed_model_workload_info(const BorrowedLlamaModel* /*model*/,
                             const BorrowedLlamaContext* /*ctx*/) noexcept {
    return guarded<BorrowedWorkloadInfoResult>([] {
        return BorrowedWorkloadInfoResult{
            .status = BorrowedWorkloadStatus::Unsupported,
            .info =
                WorkloadInfo{
                    .kind = WorkloadKind::CausalGeneration,
                    .pooling = NativePooling::Unspecified,
                    .embedding_pooling = NativePooling::Unspecified,
                    .output_dimensions = 0,
                    .classifier_outputs = 0,
                    .has_encoder = false,
                    .has_decoder = false,
                },
            .error = rust::String::lossy(kCoreOnly),
        };
    });
}

BorrowedEmbedResult borrowed_session_embed(const BorrowedLlamaModel* /*model*/,
                                           BorrowedLlamaContext* /*ctx*/, std::int32_t /*seq_id*/,
                                           rust::Slice<const std::int32_t> /*tokens*/,
                                           std::size_t /*dimensions*/) noexcept {
    return guarded<BorrowedEmbedResult>([] {
        return BorrowedEmbedResult{
            .status = BorrowedWorkloadStatus::Unsupported,
            .dimensions = 0,
            .values = {},
            .error = rust::String::lossy(kCoreOnly),
        };
    });
}

// NOLINTNEXTLINE(bugprone-easily-swappable-parameters): cxx bridge signature fixed by skippy-sys/src/lib.rs
BorrowedRerankResult borrowed_session_rerank(const BorrowedLlamaModel* /*model*/,
                                             BorrowedLlamaContext* /*ctx*/, std::int32_t /*seq_id*/,
                                             rust::Str /*query*/, rust::Str /*document*/) noexcept {
    return guarded<BorrowedRerankResult>([] {
        return BorrowedRerankResult{
            .status = BorrowedWorkloadStatus::Unsupported,
            .score = 0.0F,
            .token_count = 0,
            .error = rust::String::lossy(kCoreOnly),
        };
    });
}

BorrowedEncodeResult
borrowed_session_encode_prompt(const BorrowedLlamaModel* /*model*/, BorrowedLlamaContext* /*ctx*/,
                               rust::Slice<const std::int32_t> /*tokens*/) noexcept {
    return guarded<BorrowedEncodeResult>([] {
        return BorrowedEncodeResult{
            .status = BorrowedWorkloadStatus::Unsupported,
            .decoder_start = -1,
            .error = rust::String::lossy(kCoreOnly),
        };
    });
}

StagePlanBatchResult plan_gguf_stages(const StagePlannerConfigInput& /*config*/,
                                      rust::Slice<const StageLayerRange> /*ranges*/,
                                      bool /*validate_chain*/) noexcept {
    return guarded<StagePlanBatchResult>([] {
        return StagePlanBatchResult{
            .ok = false,
            .status = std::to_underlying(StagePlanBatchStatus::Unsupported),
            .error_message =
                rust::String::lossy("stage planning requires the native llama backend"),
            .plans = {},
        };
    });
}

// --- Tracing ---

TraceOpResult TraceCollectorHandle::enable_backend_tracing() noexcept {
    return guarded<TraceOpResult>([] {
        return TraceOpResult{
            .status = TracingStatus::Unsupported,
            .error = rust::String::lossy(kCoreOnly),
        };
    });
}

TraceOpResult TraceCollectorHandle::disable_backend_tracing() noexcept {
    return guarded<TraceOpResult>(
        [] { return TraceOpResult{.status = TracingStatus::Ok, .error = {}}; });
}

// NOLINTNEXTLINE(skippy-bridge-barrier): constant false in SKIPPY_SYS_CORE_ONLY; cannot throw
bool TraceCollectorHandle::backend_tracing_enabled() const noexcept { return false; }

TraceOpResult TraceCollectorHandle::set_trace_tag(std::uint64_t tag) const noexcept {
    return guarded<TraceOpResult>([&] {
        const auto parsed = skippy::TraceTag::make(tag);
        if (!parsed) {
            return TraceOpResult{
                .status = TracingStatus::InvalidTag,
                .error = rust::String::lossy(
                    "invalid trace tag: bit 63 is reserved for native span IDs"),
            };
        }
        skippy::swap_thread_trace_tag(*parsed);
        return TraceOpResult{.status = TracingStatus::Ok, .error = {}};
    });
}

// --- Context Logprobs & SessionState ---

// NOLINTBEGIN(bugprone-easily-swappable-parameters): cxx bridge signature fixed by skippy-sys/src/lib.rs
TokenLogprobsResult compute_context_token_logprobs(const BorrowedLlamaModel* /*model*/,
                                                   BorrowedLlamaContext* /*ctx*/,
                                                   std::int32_t /*logits_index*/,
                                                   std::int32_t sampled_token,
                                                   std::uint32_t /*top_logprobs*/) noexcept {
    // NOLINTEND(bugprone-easily-swappable-parameters)
    return guarded<TokenLogprobsResult>([&] {
        return TokenLogprobsResult{
            .status = LogprobStatus::Unsupported,
            .token = sampled_token,
            .logprob = 0.0F,
            .top = {},
            .error = rust::String::lossy(kCoreOnly),
        };
    });
}

// --- Context Memory Queries, State & KV Pages ---

template <typename Result> Result state_core_only() noexcept {
    Result result{};
    result.status = StateStatus::Unsupported;
    result.error = rust::String::lossy(kCoreOnly);
    return result;
}

BorrowedMemoryCapabilitiesResult
borrowed_context_memory_cache_capabilities(const BorrowedLlamaContext* /*ctx*/) noexcept {
    return guarded<BorrowedMemoryCapabilitiesResult>(
        [] { return state_core_only<BorrowedMemoryCapabilitiesResult>(); });
}

BorrowedKvPoolCellsResult
borrowed_context_kv_pool_cells(const BorrowedLlamaContext* /*ctx*/) noexcept {
    return guarded<BorrowedKvPoolCellsResult>(
        [] { return state_core_only<BorrowedKvPoolCellsResult>(); });
}

BorrowedCheckpointPartsResult
borrowed_context_checkpoint_parts(const BorrowedLlamaContext* /*ctx*/) noexcept {
    return guarded<BorrowedCheckpointPartsResult>(
        [] { return state_core_only<BorrowedCheckpointPartsResult>(); });
}

BorrowedUsedCellsResult
borrowed_context_memory_used_attention_cells(const BorrowedLlamaContext* /*ctx*/) noexcept {
    return guarded<BorrowedUsedCellsResult>(
        [] { return state_core_only<BorrowedUsedCellsResult>(); });
}

BorrowedStateBytesResult borrowed_context_state_size(BorrowedLlamaContext* /*ctx*/,
                                                     std::int32_t /*seq_id*/,
                                                     BorrowedStateRange /*range*/,
                                                     bool /*full_state*/) noexcept {
    return guarded<BorrowedStateBytesResult>(
        [] { return state_core_only<BorrowedStateBytesResult>(); });
}

BorrowedStateBytesResult
borrowed_context_export_state_into(BorrowedLlamaContext* /*ctx*/, std::int32_t /*seq_id*/,
                                   BorrowedStateRange /*range*/, bool /*full_state*/,
                                   rust::Slice<std::uint8_t> /*output*/) noexcept {
    return guarded<BorrowedStateBytesResult>(
        [] { return state_core_only<BorrowedStateBytesResult>(); });
}

BorrowedStateImportResult
borrowed_context_import_state(BorrowedLlamaContext* /*ctx*/, std::int32_t /*seq_id*/,
                              BorrowedStateRange /*range*/, bool /*full_state*/,
                              rust::Slice<const std::uint8_t> /*payload*/) noexcept {
    return guarded<BorrowedStateImportResult>(
        [] { return state_core_only<BorrowedStateImportResult>(); });
}

BorrowedStateBytesResult borrowed_context_recurrent_state_size(BorrowedLlamaContext* /*ctx*/,
                                                               std::int32_t /*seq_id*/) noexcept {
    return guarded<BorrowedStateBytesResult>(
        [] { return state_core_only<BorrowedStateBytesResult>(); });
}

BorrowedStateBytesResult
borrowed_context_export_recurrent_state_into(BorrowedLlamaContext* /*ctx*/, std::int32_t /*seq_id*/,
                                             rust::Slice<std::uint8_t> /*output*/) noexcept {
    return guarded<BorrowedStateBytesResult>(
        [] { return state_core_only<BorrowedStateBytesResult>(); });
}

BorrowedStateOpResult
borrowed_context_import_recurrent_state(BorrowedLlamaContext* /*ctx*/, std::int32_t /*seq_id*/,
                                        rust::Slice<const std::uint8_t> /*payload*/) noexcept {
    return guarded<BorrowedStateOpResult>([] { return state_core_only<BorrowedStateOpResult>(); });
}

BorrowedKvPageLayoutResult borrowed_context_kv_page_layout(BorrowedLlamaContext* /*ctx*/,
                                                           std::int32_t /*seq_id*/,
                                                           BorrowedKvPageQuery /*query*/) noexcept {
    return guarded<BorrowedKvPageLayoutResult>(
        [] { return state_core_only<BorrowedKvPageLayoutResult>(); });
}

BorrowedKvPageExportResult
borrowed_context_export_kv_page_into(BorrowedLlamaContext* /*ctx*/, std::int32_t /*seq_id*/,
                                     BorrowedKvPageQuery /*query*/,
                                     rust::Slice<std::uint8_t> /*output*/) noexcept {
    return guarded<BorrowedKvPageExportResult>(
        [] { return state_core_only<BorrowedKvPageExportResult>(); });
}

BorrowedStateOpResult
borrowed_context_import_kv_page(BorrowedLlamaContext* /*ctx*/, BorrowedKvImportTarget /*target*/,
                                const BorrowedKvPageDesc& /*desc*/,
                                rust::Slice<const std::uint8_t> /*payload*/) noexcept {
    return guarded<BorrowedStateOpResult>([] { return state_core_only<BorrowedStateOpResult>(); });
}

BorrowedStateOpResult borrowed_context_import_cachegen_kv_page(
    BorrowedLlamaContext* /*ctx*/, BorrowedKvImportTarget /*target*/,
    const BorrowedKvPageDesc& /*desc*/,
    rust::Slice<const BorrowedCacheGenRecordV1> /*records*/) noexcept {
    return guarded<BorrowedStateOpResult>([] { return state_core_only<BorrowedStateOpResult>(); });
}

BorrowedStateOpResult borrowed_context_import_checkpoint(
    BorrowedLlamaContext* /*ctx*/, BorrowedCheckpointImportTarget /*target*/,
    const BorrowedKvPageDesc& /*page*/, rust::Slice<const std::uint8_t> /*page_payload*/,
    rust::Slice<const std::uint8_t> /*recurrent_state*/) noexcept {
    return guarded<BorrowedStateOpResult>([] { return state_core_only<BorrowedStateOpResult>(); });
}

ResidentPrefixCacheResult new_resident_prefix_cache(const BorrowedLlamaContext* /*ctx*/,
                                                    std::uint32_t /*lane_count*/) noexcept {
    return guarded<ResidentPrefixCacheResult>(
        [] { return state_core_only<ResidentPrefixCacheResult>(); });
}

// NOLINTNEXTLINE(skippy-bridge-barrier): constant 0 in SKIPPY_SYS_CORE_ONLY; cannot throw
std::size_t ResidentPrefixCacheHandle::entry_count() const noexcept { return 0; }

BorrowedResidentBytesResult
ResidentPrefixCacheHandle::reserve_checkpoints(std::uint64_t /*max_bytes*/) noexcept {
    return guarded<BorrowedResidentBytesResult>(
        [] { return state_core_only<BorrowedResidentBytesResult>(); });
}

BorrowedStateOpResult
ResidentPrefixCacheHandle::save_prefix(BorrowedLlamaContext* /*ctx*/,
                                       BorrowedResidentSaveSpec /*spec*/,
                                       rust::Slice<const std::int32_t> /*prefix_tokens*/) noexcept {
    return guarded<BorrowedStateOpResult>([] { return state_core_only<BorrowedStateOpResult>(); });
}

BorrowedStateOpResult
ResidentPrefixCacheHandle::restore_prefix(BorrowedLlamaContext* /*ctx*/,
                                          BorrowedResidentRestoreSpec /*spec*/,
                                          rust::Slice<const std::int32_t> /*tokens*/) noexcept {
    return guarded<BorrowedStateOpResult>([] { return state_core_only<BorrowedStateOpResult>(); });
}

BorrowedStateOpResult
ResidentPrefixCacheHandle::drop_sequence(BorrowedLlamaContext* /*ctx*/,
                                         std::int32_t /*cache_seq_id*/) noexcept {
    return guarded<BorrowedStateOpResult>([] { return state_core_only<BorrowedStateOpResult>(); });
}

BorrowedResidentBytesResult
ResidentPrefixCacheHandle::resident_prefix_bytes(const BorrowedLlamaContext* /*ctx*/,
                                                 std::int32_t /*cache_seq_id*/) const noexcept {
    return guarded<BorrowedResidentBytesResult>(
        [] { return state_core_only<BorrowedResidentBytesResult>(); });
}

BorrowedKvPageLayoutResult
ResidentPrefixCacheHandle::export_resident_kv_page_layout(BorrowedLlamaContext* /*ctx*/,
                                                          std::int32_t /*cache_seq_id*/,
                                                          BorrowedKvPageQuery /*query*/) noexcept {
    return guarded<BorrowedKvPageLayoutResult>(
        [] { return state_core_only<BorrowedKvPageLayoutResult>(); });
}

BorrowedKvPageExportResult ResidentPrefixCacheHandle::export_resident_kv_page_into(
    BorrowedLlamaContext* /*ctx*/, std::int32_t /*cache_seq_id*/, BorrowedKvPageQuery /*query*/,
    rust::Slice<std::uint8_t> /*output*/) noexcept {
    return guarded<BorrowedKvPageExportResult>(
        [] { return state_core_only<BorrowedKvPageExportResult>(); });
}

BorrowedStateBytesResult ResidentPrefixCacheHandle::resident_recurrent_state_size(
    const BorrowedLlamaContext* /*ctx*/, std::int32_t /*cache_seq_id*/) const noexcept {
    return guarded<BorrowedStateBytesResult>(
        [] { return state_core_only<BorrowedStateBytesResult>(); });
}

BorrowedStateBytesResult ResidentPrefixCacheHandle::export_resident_recurrent_state_into(
    BorrowedLlamaContext* /*ctx*/, std::int32_t /*cache_seq_id*/,
    rust::Slice<std::uint8_t> /*output*/) noexcept {
    return guarded<BorrowedStateBytesResult>(
        [] { return state_core_only<BorrowedStateBytesResult>(); });
}
} // namespace skippy::ffi

#else // !SKIPPY_SYS_CORE_ONLY

#include "llama/stage_chain.h"

#include "asr.h"
#include "embed.h"
#include "encode.h"
#include "family.h"
#include "llama/asr.h"
#include "llama/backend.h"
#include "llama/causal_readout.h"
#include "llama/model_inventory.h"
#include "llama/stage_planner.h"
#include "llama/system_one.h"
#include "llama/vocab.h"
#include "llama/workloads.h"
#include "rerank.h"
#include "selected_log_probs.h"
#include "types.h"
#include "workload.h"
#include "workload_error.h"

#include <algorithm>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <expected>
#include <filesystem>
#include <iterator>
#include <new>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>
#include <vector>

namespace skippy::ffi {
namespace {

constexpr RuntimeStatus to_status(RuntimeError error) noexcept {
    switch (error) {
    case RuntimeError::InvalidModel: return RuntimeStatus::InvalidModel;
    case RuntimeError::InvalidSession: return RuntimeStatus::InvalidSession;
    case RuntimeError::ModelInUse: return RuntimeStatus::ModelInUse;
    case RuntimeError::AllocationFailed: return RuntimeStatus::AllocationFailed;
    case RuntimeError::LoadFailed: return RuntimeStatus::LoadFailed;
    case RuntimeError::SessionCreationFailed: return RuntimeStatus::SessionCreationFailed;
    case RuntimeError::UnsupportedConfiguration: return RuntimeStatus::UnsupportedConfiguration;
    case RuntimeError::CapacityExceeded: return RuntimeStatus::CapacityExceeded;
    case RuntimeError::InvalidBackendResult: return RuntimeStatus::InvalidBackendResult;
    }
    return RuntimeStatus::InternalError;
}

constexpr WorkloadStatus to_status(const WorkloadFailure& failure) noexcept {
    const WorkloadError error = failure.code;
    switch (error) {
    case WorkloadError::InvalidSession: return WorkloadStatus::InvalidSession;
    case WorkloadError::UnsupportedWorkload: return WorkloadStatus::UnsupportedWorkload;
    case WorkloadError::UnsupportedClassifierCount:
        return WorkloadStatus::UnsupportedClassifierCount;
    case WorkloadError::EmptyInput: return WorkloadStatus::EmptyInput;
    case WorkloadError::TooManyTokens: return WorkloadStatus::TooManyTokens;
    case WorkloadError::TooManySequences: return WorkloadStatus::TooManySequences;
    case WorkloadError::TokenizationFailed: return WorkloadStatus::TokenizationFailed;
    case WorkloadError::NoEmbeddingDimensions: return WorkloadStatus::NoEmbeddingDimensions;
    case WorkloadError::OutputTooSmall: return WorkloadStatus::OutputTooSmall;
    case WorkloadError::AllocationFailed: return WorkloadStatus::AllocationFailed;
    case WorkloadError::DecodeFailed: return WorkloadStatus::DecodeFailed;
    case WorkloadError::EncodeFailed: return WorkloadStatus::EncodeFailed;
    case WorkloadError::NoDecoderStartToken: return WorkloadStatus::NoDecoderStartToken;
    case WorkloadError::NoOutput: return WorkloadStatus::NoOutput;
    case WorkloadError::DimensionMismatch: return WorkloadStatus::DimensionMismatch;
    }
    return WorkloadStatus::InternalError;
}

/// The backend's own failure text, crossing the boundary lossily: native
/// failure text is arbitrary bytes, and an empty message is an empty string.
inline rust::String error_text(const WorkloadFailure& failure) noexcept {
    return rust::String::lossy(failure.message);
}

/// The one spelling of a failed workload result at the boundary: the status
/// and the backend's text travel together, so no call site can keep the code
/// and drop the reason (embed_batch once returned a DecodeFailed with none).
template <typename Result> Result workload_failed(const WorkloadFailure& failure) noexcept {
    Result result{};
    result.status = to_status(failure);
    result.error = error_text(failure);
    return result;
}

constexpr AsrStatus to_status(skippy::AsrErrorKind kind) noexcept {
    switch (kind) {
    case skippy::AsrErrorKind::Unsupported: return AsrStatus::Unsupported;
    case skippy::AsrErrorKind::InvalidArgument: return AsrStatus::InvalidArgument;
    case skippy::AsrErrorKind::ModelError: return AsrStatus::ModelError;
    case skippy::AsrErrorKind::Cancelled: return AsrStatus::Cancelled;
    case skippy::AsrErrorKind::RuntimeError: return AsrStatus::RuntimeError;
    }
    return AsrStatus::RuntimeError;
}

/// An ASR failure carries its reason in the value; it crosses lossily, as
/// every native text does.
inline rust::String error_text(const skippy::AsrError& error) noexcept {
    return rust::String::lossy(error.message);
}

/// The one spelling of a failed ASR result: the status and the reason travel
/// together, as `workload_failed` does for the workload surface.
template <typename Result> Result asr_failed(const skippy::AsrError& error) noexcept {
    Result result{};
    result.status = to_status(error.kind);
    result.error = error_text(error);
    return result;
}

constexpr AsrModelInfo to_info(const skippy::AsrModelInfo& info) noexcept {
    return AsrModelInfo{.multilingual = info.multilingual,
                        .vocab_size = info.vocab_size,
                        .audio_layer_count = info.audio_layer_count,
                        .text_layer_count = info.text_layer_count,
                        .mel_count = info.mel_count,
                        .weights_bytes = info.weights_bytes,
                        .on_accelerator = info.on_accelerator};
}

#if defined(SKIPPY_SYS_DYNAMIC_LOADER)
// Defined in cpp/dynamic_stubs.cpp: whether the bound runtime exported every
// whisper entry point skippy_llama calls. False before a bind, and after a
// bind that found any of them missing.
extern "C" bool skippy_sys_dynamic_whisper_available() noexcept;

// Why an ASR call is refused while none of whisper.cpp is bound.
constexpr const char* kWhisperUnbound =
    "the loaded native runtime does not export whisper.cpp; load a Skippy native "
    "runtime built with speech recognition (skippy_ffi::load_native_runtime_libraries)";

/// The refusal of an ASR call that must not reach an unbound whisper entry
/// point: Unsupported with the reason above, in the shape every ASR failure
/// takes.
template <typename Result> Result whisper_unbound() noexcept {
    return asr_failed<Result>(
        skippy::AsrError{.kind = skippy::AsrErrorKind::Unsupported, .message = kWhisperUnbound});
}

/// Whether an ASR call may reach whisper.cpp.
bool whisper_bound() noexcept { return skippy_sys_dynamic_whisper_available(); }

extern "C" bool skippy_sys_dynamic_laya_available() noexcept;

constexpr const char* kLayaUnbound =
    "the loaded native runtime does not export Laya decision reads "
    "(skippy_ffi::load_native_runtime_libraries)";

bool laya_bound() noexcept { return skippy_sys_dynamic_laya_available(); }

extern "C" bool skippy_sys_dynamic_diffusion_available() noexcept;
extern "C" bool skippy_sys_dynamic_causal_attn_available() noexcept;

constexpr const char* kDiffusionUnbound =
    "the loaded native runtime does not export DiffusionGemma system-one reads "
    "(skippy_ffi::load_native_runtime_libraries)";

bool diffusion_bound() noexcept { return skippy_sys_dynamic_diffusion_available(); }
bool causal_attn_bound() noexcept { return skippy_sys_dynamic_causal_attn_available(); }
#endif

// The staged and plan surface reports failure in-band - ok=false plus a
// message - so guarded<Result> cannot shape it. lossy never throws: it
// crosses into Rust's from_utf8_lossy, so a message with arbitrary bytes
// from a hostile file survives instead of vanishing into a dropped catch.
template <typename Result> Result in_band_failed(const std::string& message) noexcept {
    Result result{};
    result.ok = false;
    result.error = rust::String::lossy(message);
    return result;
}
// The (where, what) spelling keeps the concatenation inside its own catch:
// a caller in a catch arm of a noexcept function must not allocate inline.
template <typename Result> Result in_band_failed(const char* where, const char* what) noexcept {
    try {
        return in_band_failed<Result>(std::string(where) + ": " + what);
    } catch (...) {
        Result bare{};
        bare.ok = false;
        return bare;
    }
}

// The out-of-memory arm must not allocate: in_band_failed's lossy conversion
// builds a rust::String, and under bad_alloc that second allocation is a
// terminate waiting inside noexcept - the run_pass trap. The flag alone is
// the contract here, so the message stays empty.
template <typename Result> Result in_band_oom() noexcept {
    Result result{};
    result.ok = false;
    return result;
}

// The in-band mirror of guarded<>: the result reports failure through
// ok=false plus a message, so the catch arms write that message instead of
// a status. Every catch ladder on the staged and chain surface collapses
// into one call; the prefix names the entry point that failed.
template <typename Result, std::invocable Body>
    requires std::same_as<std::invoke_result_t<Body>, Result>
Result guarded_message(const char* where, Body&& body) noexcept {
    try {
        return std::forward<Body>(body)();
    } catch (const std::bad_alloc&) {
        return in_band_oom<Result>();
    } catch (const std::exception& failure) {
        try {
            return in_band_failed<Result>(where, failure.what());
        } catch (...) {
            return in_band_oom<Result>();
        }
    } catch (...) {
        try {
            return in_band_failed<Result>(where, "unknown failure");
        } catch (...) {
            return in_band_oom<Result>();
        }
    }
}

constexpr NativePooling to_native(skippy::NativePooling pooling) noexcept {
    return static_cast<NativePooling>(std::to_underlying(pooling));
}

/// The callback whisper.cpp polls between decoder steps. Its user data is the
/// caller's poll itself, handed back unread except for this one cast.
bool asr_abort_trampoline(void* user_data) noexcept {
    return static_cast<const AsrAbort*>(user_data)->asr_abort_poll();
}

constexpr NativePooling to_native(std::optional<Pooling> pooling) noexcept {
    return pooling ? static_cast<NativePooling>(std::to_underlying(*pooling))
                   : NativePooling::Unspecified;
}

constexpr WorkloadInfo to_info(const skippy::WorkloadInfo& info) noexcept {
    return WorkloadInfo{
        .kind = static_cast<WorkloadKind>(std::to_underlying(info.kind)),
        .pooling = to_native(info.pooling),
        .embedding_pooling = to_native(info.embedding_pooling),
        .output_dimensions = info.output_dimensions,
        .classifier_outputs = info.classifier_outputs,
        .has_encoder = info.has_encoder,
        .has_decoder = info.has_decoder,
    };
}

std::string_view as_view(rust::Str text) noexcept { return {text.data(), text.size()}; }

// Moves a freshly minted handle onto the heap for Rust. If that allocation
// fails the handle has not been moved from yet, so the resource is given back.
ModelResult to_result(llama::LlamaRuntime& runtime,
                      std::expected<Model, skippy::LoadFailure> loaded) noexcept {
    if (!loaded) {
        // The loader's reason travels in the failure value; it crosses here,
        // not through state on the runtime.
        return {.status = to_status(loaded.error().code),
                .model = nullptr,
                .error = rust::String::lossy(loaded.error().message)};
    }
    std::unique_ptr<Model> model{new (std::nothrow) Model(std::move(*loaded))};
    if (!model) {
        if (!runtime.unload_model(*loaded)) { /* best-effort cleanup on OOM */
        }
        return {.status = RuntimeStatus::AllocationFailed, .model = nullptr, .error = {}};
    }
    return {.status = RuntimeStatus::Ok, .model = std::move(model), .error = {}};
}

SessionResult to_result(llama::LlamaRuntime& runtime,
                        std::expected<Session, RuntimeError> created) noexcept {
    if (!created) return {.status = to_status(created.error()), .session = nullptr};
    std::unique_ptr<Session> session{new (std::nothrow) Session(std::move(*created))};
    if (!session) {
        if (!runtime.release_session(*created)) { /* best-effort cleanup on OOM */
        }
        return {.status = RuntimeStatus::AllocationFailed, .session = nullptr};
    }
    return {.status = RuntimeStatus::Ok, .session = std::move(session)};
}

template <typename Status>
/// The runtime reports "did it fail, and why" as an unexpected error value.
Status to_plain_status(std::expected<void, RuntimeError> result) noexcept {
    return result.has_value() ? Status::Ok : to_status(result.error());
}

} // namespace

struct Bridge::Impl {
    llama::LlamaRuntime runtime{std::in_place};
    std::vector<Token> token_scratch;
    // Per-call scratch, cleared and rebuilt from the caller's slices on every
    // call and read only inside it: one embed_batch's group split, one
    // rerank_batch's document views.
    std::vector<std::span<const Token>> group_scratch;
    std::vector<std::string_view> document_scratch;
};

Bridge::Bridge() : impl_(std::make_unique<Impl>()) {}
Bridge::~Bridge() = default;

std::unique_ptr<Bridge> new_bridge() noexcept {
    try {
        return std::make_unique<Bridge>();
    } catch (...) {
        return nullptr;
    }
}

namespace {

rust::String hex_of(std::string_view value) {
    static constexpr std::string_view kHex = "0123456789abcdef";
    std::string out;
    out.reserve(value.size() * 2);
    for (const char byte : value) {
        const auto raw = std::bit_cast<unsigned char>(byte);
        out.push_back(kHex[(static_cast<unsigned>(raw) >> 4U) & 0xFU]);
        out.push_back(kHex[raw & 0xFU]);
    }
    return rust::String::lossy(out);
}

/// Splits [0, layers) into `stage_count` contiguous ranges. Both inputs are
/// bounded before any reserve: a caller-supplied stage count past the
/// model's layer count is a typed rejection, not a giant allocation or a
/// pile of zero-width stages (never allocate blind — AGENTS.md).
} // namespace

PlanStagesResult Bridge::plan_stages(rust::Str path, std::uint32_t stage_count) const noexcept {
    return guarded_message<PlanStagesResult>("plan_stages", [&]() -> PlanStagesResult {
        PlanStagesResult result{};
        const auto fail = [](const std::string& message) {
            return in_band_failed<PlanStagesResult>(message);
        };
        if (stage_count == 0) return fail("a plan needs at least one stage");

        const std::string model_path(path);
        auto inventory = skippy::probe::read_inventory(model_path);
        if (!inventory) return fail(inventory.error());
        const auto layers = skippy::probe::layer_count_from(*inventory);
        const auto ranges = split_layers(layers, stage_count);
        if (!ranges) return fail(ranges.error());

        auto lease =
            skippy::llama::plan_model_stages(impl_->runtime.backend(), model_path, *ranges);
        if (!lease) return fail(lease.error().message);
        // The lease pins the plans these configs borrow from; it lives as long as
        // the loop below and the strings are copied into StagePlanInfo anyway.
        result.stages.reserve(lease->configs().size());

        for (const skippy::StageLoadConfig& config : lease->configs()) {
            StagePlanInfo info{};
            info.stage_index = config.stage_index;
            info.profile_id_hex = hex_of(config.profile_id);
            info.graph_identity_hex = hex_of(config.graph_identity);
            info.profile_identity_hex = hex_of(config.profile_identity);
            info.slice_identity_hex = hex_of(config.slice_identity);
            info.source_snapshot_hex = hex_of(config.source_snapshot);
            info.graph_configuration_hex = hex_of(config.graph_configuration);
            info.backend_hex = hex_of(config.backend);
            info.frontier_values = config.frontier_values;
            info.state_effects = config.state_effects;
            info.written_state_effects = config.written_state_effects;
            info.recurrent_state = config.recurrent_state;
            info.layer_start = config.layers.start;
            info.layer_end = config.layers.end;
            info.execution_contract_hex = hex_of(config.execution_contract);
            info.resident_identity_hex.reserve(config.resident_identities.size());
            for (const std::string_view identity : config.resident_identities) {
                info.resident_identity_hex.push_back(hex_of(identity));
            }
            info.import_binding_hex.reserve(config.activation_import_bindings.size());
            info.import_identity_hex.reserve(config.activation_import_identities.size());
            for (const std::string_view value : config.activation_import_identities) {
                info.import_identity_hex.push_back(hex_of(value));
            }
            for (const std::string_view value : config.activation_import_bindings) {
                info.import_binding_hex.push_back(hex_of(value));
            }
            info.export_binding_hex.reserve(config.activation_export_bindings.size());
            info.export_identity_hex.reserve(config.activation_export_identities.size());
            for (const std::string_view value : config.activation_export_identities) {
                info.export_identity_hex.push_back(hex_of(value));
            }
            for (const std::string_view value : config.activation_export_bindings) {
                info.export_binding_hex.push_back(hex_of(value));
            }
            info.request_identity_hex.reserve(config.request_input_identities.size());
            for (const std::string_view value : config.request_input_identities) {
                info.request_identity_hex.push_back(hex_of(value));
            }
            info.request_binding_hex.reserve(config.request_input_bindings.size());
            for (const std::string_view value : config.request_input_bindings) {
                info.request_binding_hex.push_back(hex_of(value));
            }
            result.stages.push_back(std::move(info));
        }
        result.ok = true;
        return result;
    });
}

namespace {

/// The generated enum mirrors the facade's values; this fails to build if not.
constexpr ModelFamily to_ffi(skippy::ModelFamily family) noexcept {
    static_assert(static_cast<unsigned>(skippy::ModelFamily::Bert) ==
                  static_cast<unsigned>(ModelFamily::Bert));
    return static_cast<ModelFamily>(static_cast<unsigned>(family));
}

} // namespace

// NOLINTNEXTLINE(bugprone-easily-swappable-parameters): cxx bridge signature fixed by skippy-sys/src/lib.rs
StagedModelResult Bridge::load_staged_model(rust::Str path, std::uint32_t stages,
                                            std::uint32_t index) noexcept {
    return guarded_message<StagedModelResult>("load_staged_model", [&]() -> StagedModelResult {
        StagedModelResult result{};
        result.ok = false;

        const std::string model_path(path);
        auto inventory = skippy::probe::cached_inventory(model_path);
        if (!inventory) {
            result.error = rust::String::lossy(inventory.error());
            return result;
        }
        const auto layers = skippy::probe::layer_count_from(*inventory);
        const auto ranges = split_layers(layers, stages);
        if (!ranges) {
            result.error = rust::String::lossy(ranges.error());
            return result;
        }
        if (index >= ranges->size()) {
            result.error = rust::String::lossy("stage index is out of range");
            return result;
        }

        auto lease =
            skippy::llama::plan_model_stages(impl_->runtime.backend(), model_path, *ranges);
        if (!lease) {
            result.error = rust::String::lossy(lease.error().message);
            return result;
        }
        // A plain lane is a configless native load: it states the native
        // default rather than letting the facade pick. A caller whose
        // session never verifies drafts passes VerifyRollback::None through
        // the named lane instead.
        auto spec =
            skippy::llama::own(lease->configs()[index], skippy::VerifyRollback::native_default());
        auto model = skippy::llama::StagedModel::open(model_path, spec);
        if (!model) {
            result.error = rust::String::lossy(model.error().message);
            return result;
        }
        result.ok = true;
        result.model = std::make_unique<StagedModel>(std::move(*model));
        return result;
    });
}

// NOLINTNEXTLINE(bugprone-easily-swappable-parameters): cxx bridge signature fixed by skippy-sys/src/lib.rs
StagedModelResult Bridge::load_staged_model_host_experts(rust::Str path, std::uint32_t stages,
                                                         std::uint32_t index,
                                                         std::int32_t host_start,
                                                         std::int32_t host_end) noexcept {
    return guarded_message<StagedModelResult>(
        "load_staged_model_host_experts", [&]() -> StagedModelResult {
            StagedModelResult result{};
            result.ok = false;

            const std::string model_path(path);
            auto inventory = skippy::probe::cached_inventory(model_path);
            if (!inventory) {
                result.error = rust::String::lossy(inventory.error());
                return result;
            }
            const auto layers = skippy::probe::layer_count_from(*inventory);
            const auto ranges = split_layers(layers, stages);
            if (!ranges) {
                result.error = rust::String::lossy(ranges.error());
                return result;
            }
            if (index >= ranges->size()) {
                result.error = rust::String::lossy("stage index is out of range");
                return result;
            }

            auto lease =
                skippy::llama::plan_model_stages(impl_->runtime.backend(), model_path, *ranges);
            if (!lease) {
                result.error = rust::String::lossy(lease.error().message);
                return result;
            }
            auto spec = skippy::llama::own(lease->configs()[index],
                                           skippy::VerifyRollback::native_default());
            spec.host_experts = skippy::LayerRange{host_start, host_end};
            auto model = skippy::llama::StagedModel::open(model_path, spec);
            if (!model) {
                result.error = rust::String::lossy(model.error().message);
                return result;
            }
            result.ok = true;
            result.model = std::make_unique<StagedModel>(std::move(*model));
            return result;
        });
}

// NOLINTNEXTLINE(bugprone-easily-swappable-parameters): cxx bridge signature fixed by skippy-sys/src/lib.rs
StagedModelResult Bridge::load_staged_model_verify_rollback(rust::Str path, std::uint32_t stages,
                                                            std::uint32_t index,
                                                            std::uint32_t rollback) noexcept {
    return guarded_message<StagedModelResult>(
        "load_staged_model_verify_rollback", [&]() -> StagedModelResult {
            StagedModelResult result{};
            result.ok = false;

            const std::string model_path(path);
            auto inventory = skippy::probe::cached_inventory(model_path);
            if (!inventory) {
                result.error = rust::String::lossy(inventory.error());
                return result;
            }
            const auto layers = skippy::probe::layer_count_from(*inventory);
            const auto ranges = split_layers(layers, stages);
            if (!ranges) {
                result.error = rust::String::lossy(ranges.error());
                return result;
            }
            if (index >= ranges->size()) {
                result.error = rust::String::lossy("stage index is out of range");
                return result;
            }

            auto lease =
                skippy::llama::plan_model_stages(impl_->runtime.backend(), model_path, *ranges);
            if (!lease) {
                result.error = rust::String::lossy(lease.error().message);
                return result;
            }
            // 0 is the safe enum's None, not a depth: map it to none() so a
            // non-drafting session opens with n_rs_seq == 0 and verify falls
            // back to checkpoint restore.
            auto verify_rollback = rollback == 0 ? skippy::VerifyRollback::none()
                                                 : skippy::VerifyRollback::in_place(rollback);
            if (!verify_rollback) {
                result.error = rust::String::lossy(verify_rollback.error());
                return result;
            }
            auto spec = skippy::llama::own(lease->configs()[index], *verify_rollback);
            auto model = skippy::llama::StagedModel::open(model_path, spec);
            if (!model) {
                result.error = rust::String::lossy(model.error().message);
                return result;
            }
            result.ok = true;
            result.model = std::make_unique<StagedModel>(std::move(*model));
            return result;
        });
}

StagedSessionResult Bridge::create_staged_session(const StagedModel& model) noexcept {
    return guarded_message<StagedSessionResult>(
        "create_staged_session", [&]() -> StagedSessionResult {
            StagedSessionResult result{};
            result.ok = false;
            auto session = model.get().create_session();
            if (!session) {
                result.error = rust::String::lossy(session.error().message);
                return result;
            }
            result.ok = true;
            result.session = std::make_unique<StagedSession>(std::move(*session));
            return result;
        });
}

StagedEmbedResult Bridge::staged_embed(StagedSession& session,
                                       rust::Slice<const std::int32_t> tokens,
                                       rust::Slice<float> output) noexcept {
    return guarded_message<StagedEmbedResult>("staged_embed", [&]() -> StagedEmbedResult {
        StagedEmbedResult result{};
        result.ok = false;

        auto produced =
            session.get().embed(std::span<const llama_token>{tokens.data(), tokens.size()}, output);
        if (!produced) {
            result.error = rust::String::lossy(produced.error().message);
            return result;
        }
        result.ok = true;
        result.dimensions = *produced;
        return result;
    });
}

ReadoutResult Bridge::staged_readout(StagedSession& session, rust::Slice<const std::int32_t> tokens,
                                     rust::Slice<const std::int32_t> selected) noexcept {
    return guarded_message<ReadoutResult>("staged_readout", [&]() -> ReadoutResult {
        ReadoutResult result{};
        result.ok = false;

        // Scoped enums: convert the int32 wire values once, at this boundary.
        std::vector<skippy::Token> fed;
        fed.reserve(tokens.size());
        for (const std::int32_t token : tokens)
            fed.push_back(static_cast<skippy::Token>(token));
        std::vector<skippy::Token> ids;
        ids.reserve(selected.size());
        for (const std::int32_t token : selected)
            ids.push_back(static_cast<skippy::Token>(token));

        float scores[skippy::detail::max_selected_tokens];
        // The span's extent is the buffer's real one: an oversized selection
        // is rejected by the facade's bound instead of a span that lies about
        // its length steering the write past the stack buffer.
        const auto read = skippy::llama::read_selected_log_probs(session.get(), fed, ids,
                                                                 std::span<float>(scores));
        if (!read) {
            result.status = read.error().status;
            result.error = rust::String::lossy(read.error().message);
            return result;
        }
        result.scores.reserve(ids.size());
        for (std::size_t index = 0; index < ids.size(); ++index) {
            result.scores.push_back(scores[index]);
        }
        result.ok = true;
        return result;
    });
}

// NOLINTNEXTLINE(skippy-bridge-barrier): nothrow C-ABI getter; nothing can throw across it
std::int32_t Bridge::staged_batch_width(const StagedSession& session) const noexcept {
    return skippy::narrow<std::int32_t>(session.get().batch_width()).value_or(0);
}

ModelFamily Bridge::model_family(rust::Str path) const noexcept {
    // Any failure - including bad_alloc copying the path - reads as unknown.
    return guarded<ModelFamily>([&]() -> ModelFamily {
        const std::string model_path(path);
        auto architecture = skippy::probe::model_architecture(model_path);
        if (!architecture) return ModelFamily::Unknown;
        return to_ffi(skippy::family_of(*architecture));
    });
}

ChainValidation Bridge::validate_chain(rust::Str path, std::uint32_t stage_count) const noexcept {
    return guarded_message<ChainValidation>("validate_chain", [&]() -> ChainValidation {
        ChainValidation result{};
        result.ok = false;

        const std::string model_path(path);
        auto inventory = skippy::probe::cached_inventory(model_path);
        if (!inventory) {
            result.error = rust::String::lossy(inventory.error());
            return result;
        }
        const auto layers = skippy::probe::layer_count_from(*inventory);
        const auto ranges = split_layers(layers, stage_count);
        if (!ranges) {
            result.error = rust::String::lossy(ranges.error());
            return result;
        }

        auto plans = skippy::llama::plan_model_plans(impl_->runtime.backend(), model_path, *ranges);
        if (!plans) {
            result.error = rust::String::lossy(plans.error().message);
            return result;
        }
        if (const auto failure = skippy::validate_chain(*plans); !failure) {
            result.error = rust::String::lossy("plan chain rejected: " +
                                               std::string(skippy::describe(failure.error())));
            return result;
        }
        result.ok = true;
        return result;
    });
}

ModelResult Bridge::load_model(rust::Str path) noexcept {
    return guarded<ModelResult>([&] {
        return to_result(impl_->runtime, impl_->runtime.load_model(
                                             ModelConfig{.path = std::string(as_view(path))}));
    });
}

RuntimeStatus Bridge::unload_model(Model& model) noexcept {
    return guarded<RuntimeStatus>(
        [&] { return to_plain_status<RuntimeStatus>(impl_->runtime.unload_model(model)); });
}

SessionResult Bridge::create_session(const Model& model, SessionConfig config) noexcept {
    return guarded<SessionResult>([&] {
        return to_result(impl_->runtime,
                         impl_->runtime.create_session(
                             model, skippy::SessionConfig{.dedicated_context = true,
                                                          .max_tokens = config.max_tokens,
                                                          .sequences = config.sequences}));
    });
}

RuntimeStatus Bridge::release_session(Session& session) noexcept {
    return guarded<RuntimeStatus>(
        [&] { return to_plain_status<RuntimeStatus>(impl_->runtime.release_session(session)); });
}

WorkloadResult Bridge::workload(const Session& session) const noexcept {
    return guarded<WorkloadResult>([&] {
        const auto info = impl_->runtime.with_session(
            session, [](const llama::LlamaSession& native) { return to_info(native.workload()); });
        if (!info) return WorkloadResult{.status = to_status(info.error()), .info = {}};
        return WorkloadResult{.status = RuntimeStatus::Ok, .info = *info};
    });
}

WorkloadStatus Bridge::tokenize(const Session& session, rust::Str text,
                                rust::Vec<std::int32_t>& tokens) noexcept {
    return guarded<WorkloadStatus>([&] {
        const auto tokenized = impl_->runtime.with_session(
            session, [&](llama::LlamaSession& native) { return native.tokenize(as_view(text)); });
        if (!tokenized) return WorkloadStatus::InvalidSession;
        if (!*tokenized) return to_status(tokenized->error());

        tokens.clear();
        tokens.reserve((*tokenized)->size());
        std::ranges::for_each(**tokenized,
                              [&](Token token) { tokens.push_back(std::to_underlying(token)); });
        return WorkloadStatus::Ok;
    });
}

EmbedResult Bridge::embed(const Session& session, rust::Slice<const std::int32_t> tokens,
                          rust::Slice<float> output) noexcept {
    return guarded<EmbedResult>([&] {
        const auto result = skippy::embed(
            impl_->runtime, session, as_tokens(tokens, impl_->token_scratch),
            EmbeddingOutput<F32Format>{.values = {output.data(), output.size()}, .metadata = {}});
        if (result)
            return EmbedResult{
                .status = WorkloadStatus::Ok, .dimensions = result->dimensions, .error = {}};

        auto failed = workload_failed<EmbedResult>(result.error());
        if (result.error().code == WorkloadError::OutputTooSmall) {
            failed.dimensions = impl_->runtime
                                    .with_session(session,
                                                  [](const llama::LlamaSession& native) {
                                                      return native.embedding_dimensions();
                                                  })
                                    .value_or(0);
        }
        return failed;
    });
}

EmbedResult Bridge::embed_batch(const Session& session, rust::Slice<const std::int32_t> tokens,
                                rust::Slice<const std::uint32_t> lengths,
                                rust::Slice<float> output) noexcept {
    return guarded<EmbedResult>([&] {
        const auto flat = as_tokens(tokens, impl_->token_scratch);

        // Split the flattened buffer into the per-group views embed_batch takes.
        auto& groups = impl_->group_scratch;
        groups.clear();
        groups.reserve(lengths.size());
        std::size_t at = 0;
        for (const std::uint32_t length : lengths) {
            // `at` never exceeds flat.size(), so the difference is exact, while
            // `at + length` could wrap on a buffer near usize's limit.
            if (length > flat.size() - at)
                return EmbedResult{
                    .status = WorkloadStatus::EmptyInput, .dimensions = 0, .error = {}};
            groups.emplace_back(flat.subspan(at, length));
            at += length;
        }
        if (at != flat.size())
            return EmbedResult{.status = WorkloadStatus::EmptyInput, .dimensions = 0, .error = {}};

        const auto result = skippy::embed_batch(
            impl_->runtime, session, groups,
            EmbeddingOutput<F32Format>{.values = {output.data(), output.size()}, .metadata = {}});
        if (result)
            return EmbedResult{
                .status = WorkloadStatus::Ok, .dimensions = result->dimensions, .error = {}};

        auto failed = workload_failed<EmbedResult>(result.error());
        if (result.error().code == WorkloadError::OutputTooSmall) {
            failed.dimensions = impl_->runtime
                                    .with_session(session,
                                                  [](const llama::LlamaSession& native) {
                                                      return native.embedding_dimensions();
                                                  })
                                    .value_or(0);
        }
        return failed;
    });
}

RerankResult Bridge::rerank(const Session& session, rust::Str query, rust::Str document) noexcept {
    return guarded<RerankResult>([&] {
        const auto result =
            skippy::rerank(impl_->runtime, session, as_view(query), as_view(document));
        if (!result) return workload_failed<RerankResult>(result.error());
        return RerankResult{.status = WorkloadStatus::Ok,
                            .score = result->score,
                            .token_count = result->token_count,
                            .error = {}};
    });
}

RerankBatchResult Bridge::rerank_batch(const Session& session, rust::Str query,
                                       rust::Slice<const rust::Str> documents,
                                       rust::Slice<float> scores) noexcept {
    return guarded<RerankBatchResult>([&] {
        // The document views borrow the caller's slices, so the scratch is
        // emptied before it is rebuilt and again once the call is done.
        auto& views = impl_->document_scratch;
        views.clear();
        views.reserve(documents.size());
        for (const rust::Str document : documents) {
            views.emplace_back(document.data(), document.size());
        }
        const auto result = skippy::rerank_batch(
            impl_->runtime, session, std::string_view{query.data(), query.size()}, views,
            std::span<float>{scores.data(), scores.size()});
        views.clear();
        return result ? RerankBatchResult{.status = WorkloadStatus::Ok, .error = {}}
                      : workload_failed<RerankBatchResult>(result.error());
    });
}

EncodeResult Bridge::encode(const Session& session,
                            rust::Slice<const std::int32_t> tokens) noexcept {
    return guarded<EncodeResult>([&] {
        const auto result =
            skippy::encode_prompt(impl_->runtime, session, as_tokens(tokens, impl_->token_scratch));
        if (!result) {
            auto failed = workload_failed<EncodeResult>(result.error());
            failed.decoder_start = -1;
            return failed;
        }
        return EncodeResult{.status = WorkloadStatus::Ok,
                            .decoder_start = std::to_underlying(*result),
                            .error = {}};
    });
}

// Compile-time tests: the boundary enums stay value-compatible with the core.
static_assert(std::to_underlying(WorkloadKind::CausalGeneration) ==
              std::to_underlying(skippy::WorkloadKind::CausalGeneration));
static_assert(std::to_underlying(WorkloadKind::Embedding) ==
              std::to_underlying(skippy::WorkloadKind::Embedding));
static_assert(std::to_underlying(WorkloadKind::Rerank) ==
              std::to_underlying(skippy::WorkloadKind::Rerank));
static_assert(std::to_underlying(WorkloadKind::EncoderDecoder) ==
              std::to_underlying(skippy::WorkloadKind::EncoderDecoder));

static_assert(std::to_underlying(NativePooling::Unspecified) ==
              std::to_underlying(skippy::NativePooling::Unspecified));
static_assert(std::to_underlying(NativePooling::None) ==
              std::to_underlying(skippy::NativePooling::None));
static_assert(std::to_underlying(NativePooling::Mean) ==
              std::to_underlying(skippy::NativePooling::Mean));
static_assert(std::to_underlying(NativePooling::Cls) ==
              std::to_underlying(skippy::NativePooling::Cls));
static_assert(std::to_underlying(NativePooling::Last) ==
              std::to_underlying(skippy::NativePooling::Last));
static_assert(std::to_underlying(NativePooling::Rank) ==
              std::to_underlying(skippy::NativePooling::Rank));
static_assert(std::to_underlying(NativePooling::None) == std::to_underlying(Pooling::None));
static_assert(std::to_underlying(NativePooling::Last) == std::to_underlying(Pooling::Last));

static_assert(to_status(RuntimeError::ModelInUse) == RuntimeStatus::ModelInUse);
static_assert(to_status(WorkloadFailure::code_only(WorkloadError::OutputTooSmall)) ==
              WorkloadStatus::OutputTooSmall);
static_assert(to_native(std::optional<Pooling>{}) == NativePooling::Unspecified);
static_assert(to_native(std::optional<Pooling>{Pooling::Mean}) == NativePooling::Mean);
// The struct-path failed_with pin used EmbedResult; its error: String is not
// constexpr-constructible, so the pin lives with the enum path below and the
// struct path is pinned by the runtime suite (guarded<T> arms).
static_assert(failed_with<RuntimeStatus>(RuntimeStatus::InternalError) ==
              RuntimeStatus::InternalError);

static_assert(sizeof(Token) == sizeof(std::int32_t));
// The Rust crate spells the sample bounds as its own numbers; a change on one
// side that is not mirrored fails here or there.
static_assert(skippy::kAsrSampleRate == 16000);
static_assert(skippy::kAsrMaxSamples == 28'800'000);
static_assert(to_status(skippy::AsrErrorKind::Cancelled) == AsrStatus::Cancelled);
// A Rust &[i32] of token ids is already llama's token buffer, so the staged
// and chain paths hand it over as a span and never copy it.
static_assert(std::is_same_v<llama_token, std::int32_t>);

namespace {

/// Collects the terminal frame straight into the Rust-owned result, so no
/// second copy of the frame exists on the C++ side.
struct FrameSink {
    rust::Vec<std::uint8_t>& frame;
    std::optional<std::string> consume(skippy::FrameBytes source) {
        frame.reserve(frame.size() + source.size());
        for (const std::byte byte : source) {
            frame.push_back(std::to_underlying(byte));
        }
        return std::nullopt;
    }
};

} // namespace

ChainResult Bridge::open_chain(rust::Str path, rust::Slice<const std::int32_t> ranges) noexcept {
    return guarded_message<ChainResult>("open_chain", [&]() -> ChainResult {
        ChainResult result{};
        result.ok = false;
        result.chain = std::make_unique<StageChainHandle>();

        if (ranges.size() % 2 != 0) {
            result.error = rust::String::lossy("ranges must be start/end pairs");
            return result;
        }
        std::vector<skippy::LayerRange> layers;
        layers.reserve(ranges.size() / 2);
        for (std::size_t index = 0; index + 1 < ranges.size(); index += 2) {
            layers.push_back(skippy::LayerRange{ranges[index], ranges[index + 1]});
        }
        auto chain = skippy::llama::StageChain::open(std::string(path), layers);
        if (!chain) {
            result.error = rust::String::lossy(chain.error().message);
            return result;
        }
        result.chain = std::make_unique<StageChainHandle>(std::move(*chain));
        result.ok = true;
        return result;
    });
}

ChainRunResult Bridge::run_chain(StageChainHandle& chain,
                                 rust::Slice<const std::int32_t> tokens) noexcept {
    return guarded_message<ChainRunResult>("run_chain", [&]() -> ChainRunResult {
        ChainRunResult result{};
        result.ok = false;
        result.has_frame = false;

        FrameSink sink{result.frame};
        if (auto failure = chain.get().prefill(
                std::span<const llama_token>{tokens.data(), tokens.size()}, sink);
            !failure) {
            result.error = rust::String::lossy(failure.error().message);
            return result;
        }
        result.has_frame = !result.frame.empty();
        result.ok = true;
        return result;
    });
}

bool asr_supported() noexcept {
    bool supported = skippy::llama::asr_supported();
#if defined(SKIPPY_SYS_DYNAMIC_LOADER)
    // whisper.cpp is bound with the rest of the runtime, and a runtime built
    // without it binds none of it: no ASR call may reach it then.
    supported = supported && whisper_bound();
#endif
    return supported;
}

AsrDecodeResult asr_decode_audio(rust::Slice<const std::uint8_t> bytes) noexcept {
    return guarded<AsrDecodeResult>([&] {
#if defined(SKIPPY_SYS_DYNAMIC_LOADER)
        // The decoders are miniaudio and need no whisper entry point, but the
        // surface keeps one answer: asr_supported() is false, so this is too.
        if (!whisper_bound()) return whisper_unbound<AsrDecodeResult>();
#endif
        const auto decoded =
            skippy::llama::decode_audio(std::span<const std::uint8_t>{bytes.data(), bytes.size()});
        if (!decoded) return asr_failed<AsrDecodeResult>(decoded.error());
        AsrDecodeResult result{};
        result.status = AsrStatus::Ok;
        result.samples.reserve(decoded->size());
        std::ranges::for_each(*decoded, [&](float sample) { result.samples.push_back(sample); });
        return result;
    });
}

AsrModelResult asr_model_open(rust::Str path, rust::Str device) noexcept {
    return guarded<AsrModelResult>([&] {
#if defined(SKIPPY_SYS_DYNAMIC_LOADER)
        // Checked first: an unbound stub aborts at its first call, and opening
        // a model makes several.
        if (!whisper_bound()) return whisper_unbound<AsrModelResult>();
#endif
        auto model = skippy::llama::AsrModel::open(as_view(path), as_view(device));
        if (!model) return asr_failed<AsrModelResult>(model.error());
        AsrModelResult result{};
        result.status = AsrStatus::Ok;
        result.model = std::make_unique<AsrModel>(std::move(*model));
        return result;
    });
}

AsrModelInfo asr_model_info(const AsrModel& model) noexcept { return to_info(model.get().info()); }

AsrTranscribeResult AsrModel::transcribe(rust::Slice<const float> samples,
                                         const AsrTranscribeOptions& options,
                                         AsrAbort& abort) const noexcept {
    return guarded<AsrTranscribeResult>([&] {
        const skippy::TranscribeOptions native{
            .language = std::string(as_view(options.language)),
            .translate = options.translate,
            .prompt = std::string(as_view(options.prompt)),
            .temperature = options.temperature,
            .n_threads = options.n_threads,
        };
        auto transcribed = model_.transcribe(std::span<const float>{samples.data(), samples.size()},
                                             native, asr_abort_trampoline, &abort);
        if (!transcribed) return asr_failed<AsrTranscribeResult>(transcribed.error());
        AsrTranscribeResult result{};
        result.status = AsrStatus::Ok;
        result.language = rust::String::lossy(transcribed->language);
        result.duration_seconds = transcribed->duration_seconds;
        result.segments.reserve(transcribed->segments.size());
        for (const skippy::TranscriptSegment& segment : transcribed->segments) {
            result.segments.push_back(TranscriptSegment{
                .start_ms = segment.start_ms,
                .end_ms = segment.end_ms,
                .text = rust::String::lossy(segment.text),
                .no_speech_prob = segment.no_speech_prob,
            });
        }
        return result;
    });
}

namespace {

constexpr BackendDeviceType to_ffi(skippy::llama::BackendDeviceType type) noexcept {
    switch (type) {
    case skippy::llama::BackendDeviceType::Cpu: return BackendDeviceType::Cpu;
    case skippy::llama::BackendDeviceType::Gpu: return BackendDeviceType::Gpu;
    case skippy::llama::BackendDeviceType::IntegratedGpu: return BackendDeviceType::IntegratedGpu;
    case skippy::llama::BackendDeviceType::Accelerator: return BackendDeviceType::Accelerator;
    case skippy::llama::BackendDeviceType::Meta: return BackendDeviceType::Meta;
    }
    return BackendDeviceType::Accelerator;
}

static_assert(std::to_underlying(BackendDeviceType::Cpu) ==
              std::to_underlying(skippy::llama::BackendDeviceType::Cpu));
static_assert(std::to_underlying(BackendDeviceType::Gpu) ==
              std::to_underlying(skippy::llama::BackendDeviceType::Gpu));
static_assert(std::to_underlying(BackendDeviceType::IntegratedGpu) ==
              std::to_underlying(skippy::llama::BackendDeviceType::IntegratedGpu));
static_assert(std::to_underlying(BackendDeviceType::Accelerator) ==
              std::to_underlying(skippy::llama::BackendDeviceType::Accelerator));
static_assert(std::to_underlying(BackendDeviceType::Meta) ==
              std::to_underlying(skippy::llama::BackendDeviceType::Meta));

} // namespace

BackendDevicesResult backend_devices() noexcept {
    return guarded<BackendDevicesResult>([] {
        const auto native = skippy::llama::backend_devices();
        BackendDevicesResult result{};
        result.status = DeviceStatus::Ok;
        result.devices.reserve(native.size());
        std::ranges::for_each(native, [&](const skippy::llama::BackendDeviceInfo& info) {
            result.devices.push_back(BackendDeviceInfo{
                .name = rust::String::lossy(info.name),
                .has_description = info.description.has_value(),
                .description =
                    info.description ? rust::String::lossy(*info.description) : rust::String{},
                .has_device_id = info.device_id.has_value(),
                .device_id = info.device_id ? rust::String::lossy(*info.device_id) : rust::String{},
                .memory_free = info.memory_free,
                .memory_total = info.memory_total,
                .device_type = to_ffi(info.device_type),
                .caps = info.caps,
            });
        });
        return result;
    });
}

namespace {

constexpr ClefStatus to_status(skippy::ClefErrorCode code) noexcept {
    switch (code) {
    case skippy::ClefErrorCode::InvalidArgument: return ClefStatus::InvalidArgument;
    case skippy::ClefErrorCode::ModelError: return ClefStatus::ModelError;
    case skippy::ClefErrorCode::ContextOverflow: return ClefStatus::ContextOverflow;
    case skippy::ClefErrorCode::RuntimeError: return ClefStatus::RuntimeError;
    }
    return ClefStatus::RuntimeError;
}

constexpr ClefOrder to_ffi(skippy::ClefOrder order) noexcept {
    switch (order) {
    case skippy::ClefOrder::None: return ClefOrder::None;
    case skippy::ClefOrder::QuestionNoul: return ClefOrder::QuestionNoul;
    case skippy::ClefOrder::QuestionChoice: return ClefOrder::QuestionChoice;
    case skippy::ClefOrder::QuestionScore: return ClefOrder::QuestionScore;
    case skippy::ClefOrder::Option: return ClefOrder::Option;
    }
    return ClefOrder::None;
}

static_assert(std::to_underlying(ClefOrder::None) == std::to_underlying(skippy::ClefOrder::None));
static_assert(std::to_underlying(ClefOrder::QuestionNoul) ==
              std::to_underlying(skippy::ClefOrder::QuestionNoul));
static_assert(std::to_underlying(ClefOrder::QuestionChoice) ==
              std::to_underlying(skippy::ClefOrder::QuestionChoice));
static_assert(std::to_underlying(ClefOrder::QuestionScore) ==
              std::to_underlying(skippy::ClefOrder::QuestionScore));
static_assert(std::to_underlying(ClefOrder::Option) ==
              std::to_underlying(skippy::ClefOrder::Option));

template <typename Result> Result clef_failed(const skippy::ClefFailure& failure) {
    Result result{};
    result.status = to_status(failure.code);
    result.error = rust::String::lossy(failure.detail);
    return result;
}

ClefModelInfo to_info(const skippy::ClefModelInfo& info) {
    ClefModelInfo out{};
    out.context_tokens = info.context_tokens;
    out.embedding_size = info.embedding_size;
    out.layer_count = info.layer_count;
    out.vocab_size = info.vocab_size;
    out.parameter_count = info.parameter_count;
    out.model_bytes = info.model_bytes;
    out.decision_type = rust::String::lossy(info.decision_type);
    out.decision_metadata.reserve(info.decision_metadata.size());
    std::ranges::for_each(info.decision_metadata, [&](const skippy::ClefMetadataEntry& entry) {
        out.decision_metadata.push_back(ClefMetadataEntry{
            .key = rust::String::lossy(entry.key),
            .value = rust::String::lossy(entry.value),
        });
    });
    return out;
}

} // namespace

ClefModelResult clef_model_open(rust::Str path, std::uint32_t context_tokens, std::int32_t threads,
                                std::int32_t gpu_layers) noexcept {
    return guarded<ClefModelResult>([&] {
        const skippy::llama::ClefOpenOptions options{
            .context_tokens = context_tokens,
            .threads = threads,
            .gpu_layers = gpu_layers,
        };
        auto opened = skippy::llama::ClefModel::open(as_view(path), options);
        if (!opened) return clef_failed<ClefModelResult>(opened.error());
        ClefModelResult result{};
        result.status = ClefStatus::Ok;
        result.info = to_info(opened->info());
        result.model = std::make_unique<ClefModel>(std::move(*opened));
        return result;
    });
}

ClefPlanResult ClefModel::plan(rust::Str request_json) const noexcept {
    return guarded<ClefPlanResult>([&] {
        auto planned = model_.plan(as_view(request_json));
        if (!planned) return clef_failed<ClefPlanResult>(planned.error());
        ClefPlanResult result{};
        result.status = ClefStatus::Ok;
        result.option_count = planned->option_count;
        result.tokens.reserve(planned->tokens.size());
        std::ranges::for_each(planned->tokens, [&](Token token) {
            result.tokens.push_back(std::to_underlying(token));
        });
        result.orders.reserve(planned->orders.size());
        std::ranges::for_each(planned->orders, [&](skippy::ClefOrder order) {
            result.orders.push_back(to_ffi(order));
        });
        return result;
    });
}

ClefReadResult ClefModel::read(rust::Str request_json) noexcept {
    return guarded<ClefReadResult>([&] {
        auto scores = model_.read(as_view(request_json));
        if (!scores) return clef_failed<ClefReadResult>(scores.error());
        ClefReadResult result{};
        result.status = ClefStatus::Ok;
        result.scores.reserve(scores->size());
        std::ranges::for_each(*scores, [&](float score) { result.scores.push_back(score); });
        return result;
    });
}

namespace {

constexpr VocabStatus to_status(skippy::VocabErrorCode code) noexcept {
    switch (code) {
    case skippy::VocabErrorCode::InvalidArgument: return VocabStatus::InvalidArgument;
    case skippy::VocabErrorCode::RuntimeError: return VocabStatus::RuntimeError;
    case skippy::VocabErrorCode::Unsupported: return VocabStatus::Unsupported;
    }
    return VocabStatus::InternalError;
}

template <typename Result> Result vocab_failed(const skippy::VocabFailure& failure) {
    Result result{};
    result.status = to_status(failure.code);
    result.error = rust::String::lossy(failure.message);
    return result;
}

static_assert(std::is_same_v<BorrowedLlamaModel, ::llama_model>);
static_assert(std::is_same_v<BorrowedLlamaContext, ::llama_context>);
static_assert(to_status(skippy::VocabErrorCode::InvalidArgument) == VocabStatus::InvalidArgument);
static_assert(to_status(skippy::VocabErrorCode::RuntimeError) == VocabStatus::RuntimeError);
static_assert(to_status(skippy::VocabErrorCode::Unsupported) == VocabStatus::Unsupported);

constexpr PackageStatus to_status(skippy::PackageErrorCode code) noexcept {
    switch (code) {
    case skippy::PackageErrorCode::InvalidArgument: return PackageStatus::InvalidArgument;
    case skippy::PackageErrorCode::ModelError: return PackageStatus::ModelError;
    case skippy::PackageErrorCode::IoError: return PackageStatus::IoError;
    case skippy::PackageErrorCode::InternalError: return PackageStatus::InternalError;
    case skippy::PackageErrorCode::Unsupported: return PackageStatus::Unsupported;
    }
    return PackageStatus::InternalError;
}

constexpr PackageTensorRole to_ffi(skippy::PackageTensorRole role) noexcept {
    switch (role) {
    case skippy::PackageTensorRole::Unknown: return PackageTensorRole::Unknown;
    case skippy::PackageTensorRole::Metadata: return PackageTensorRole::Metadata;
    case skippy::PackageTensorRole::Embedding: return PackageTensorRole::Embedding;
    case skippy::PackageTensorRole::Layer: return PackageTensorRole::Layer;
    case skippy::PackageTensorRole::FinalNorm: return PackageTensorRole::FinalNorm;
    case skippy::PackageTensorRole::Output: return PackageTensorRole::Output;
    }
    return PackageTensorRole::Unknown;
}

static_assert(std::to_underlying(PackageTensorRole::Unknown) ==
              std::to_underlying(skippy::PackageTensorRole::Unknown));
static_assert(std::to_underlying(PackageTensorRole::Metadata) ==
              std::to_underlying(skippy::PackageTensorRole::Metadata));
static_assert(std::to_underlying(PackageTensorRole::Embedding) ==
              std::to_underlying(skippy::PackageTensorRole::Embedding));
static_assert(std::to_underlying(PackageTensorRole::Layer) ==
              std::to_underlying(skippy::PackageTensorRole::Layer));
static_assert(std::to_underlying(PackageTensorRole::FinalNorm) ==
              std::to_underlying(skippy::PackageTensorRole::FinalNorm));
static_assert(std::to_underlying(PackageTensorRole::Output) ==
              std::to_underlying(skippy::PackageTensorRole::Output));

template <typename Result> Result package_failed(const skippy::PackageFailure& failure) noexcept {
    Result result{};
    result.status = to_status(failure.code);
    result.error = rust::String::lossy(failure.message);
    return result;
}

char8_t to_char8(char ch) { return std::bit_cast<char8_t>(ch); }

std::filesystem::path path_from_utf8(rust::Str utf8) {
    std::u8string u8;
    u8.reserve(utf8.size());
    std::ranges::transform(std::span<const char>{utf8.data(), utf8.size()}, std::back_inserter(u8),
                           to_char8);
    return std::filesystem::path{u8};
}

std::vector<std::filesystem::path> paths_from_utf8(rust::Slice<const rust::Str> inputs) {
    std::vector<std::filesystem::path> paths;
    paths.reserve(inputs.size());
    std::ranges::transform(std::span<const rust::Str>{inputs.data(), inputs.size()},
                           std::back_inserter(paths),
                           [](rust::Str path) { return path_from_utf8(path); });
    return paths;
}

} // namespace

VocabTokenizeResult vocab_tokenize_bounded(const BorrowedLlamaModel* model, rust::Str text,
                                           bool add_special, std::size_t max_tokens) noexcept {
    return guarded<VocabTokenizeResult>([&] {
        const auto tokenized =
            skippy::llama::vocab_tokenize_bounded(model, as_view(text), add_special, max_tokens);
        if (!tokenized) return vocab_failed<VocabTokenizeResult>(tokenized.error());
        if (!*tokenized) {
            return VocabTokenizeResult{
                .status = VocabStatus::Ok,
                .exceeded_limit = true,
                .tokens = {},
                .error = {},
            };
        }
        VocabTokenizeResult result{};
        result.status = VocabStatus::Ok;
        result.exceeded_limit = false;
        result.tokens.reserve((*tokenized)->size());
        std::ranges::for_each(
            **tokenized, [&](Token token) { result.tokens.push_back(std::to_underlying(token)); });
        return result;
    });
}

VocabDetokenizeResult vocab_detokenize_bytes(const BorrowedLlamaModel* model,
                                             rust::Slice<const std::int32_t> tokens) noexcept {
    return guarded<VocabDetokenizeResult>([&] {
        std::vector<Token> scratch;
        const auto decoded =
            skippy::llama::vocab_detokenize_bytes(model, as_tokens(tokens, scratch));
        if (!decoded) return vocab_failed<VocabDetokenizeResult>(decoded.error());
        VocabDetokenizeResult result{};
        result.status = VocabStatus::Ok;
        result.bytes.reserve(decoded->size());
        std::ranges::for_each(*decoded, [&](std::uint8_t byte) { result.bytes.push_back(byte); });
        return result;
    });
}

VocabBoolResult vocab_token_is_eog(const BorrowedLlamaModel* model, std::int32_t token) noexcept {
    return guarded<VocabBoolResult>([&] {
        const auto is_eog = skippy::llama::vocab_token_is_eog(model, Token{token});
        if (!is_eog) return vocab_failed<VocabBoolResult>(is_eog.error());
        return VocabBoolResult{
            .status = VocabStatus::Ok,
            .value = *is_eog,
            .error = {},
        };
    });
}

TokenSignalResult compute_context_token_signal(const BorrowedLlamaModel* model,
                                               BorrowedLlamaContext* ctx,
                                               std::int32_t logits_index) noexcept {
    return guarded<TokenSignalResult>([&] {
        const auto computed = skippy::llama::compute_context_token_signal(model, ctx, logits_index);
        if (!computed) {
            return TokenSignalResult{.status = to_status(computed.error()),
                                     .signal = {},
                                     .error = error_text(computed.error())};
        }
        return TokenSignalResult{
            .status = SignalStatus::Ok,
            .signal = to_ffi(*computed),
            .error = {},
        };
    });
}

ModelPackageOpenResult model_package_open(rust::Str path) noexcept {
    return guarded<ModelPackageOpenResult>([&] {
        auto opened = skippy::llama::ModelPackageInfo::open(path_from_utf8(path));
        if (!opened) return package_failed<ModelPackageOpenResult>(opened.error());
        return ModelPackageOpenResult{
            .status = PackageStatus::Ok,
            .info = std::make_unique<ModelPackageInfo>(std::move(*opened)),
            .error = {},
        };
    });
}

// NOLINTNEXTLINE(skippy-bridge-barrier): nothrow size getter; nothing can throw
std::size_t ModelPackageInfo::tensor_count() const noexcept { return info_.tensor_count(); }

ModelPackageTensorResult ModelPackageInfo::tensor_at(std::size_t index) const noexcept {
    return guarded<ModelPackageTensorResult>([&] {
        const auto tensor = info_.tensor_at(index);
        if (!tensor) return package_failed<ModelPackageTensorResult>(tensor.error());
        return ModelPackageTensorResult{
            .status = PackageStatus::Ok,
            .tensor =
                PackageTensorInfo{
                    .name = rust::String::lossy(tensor->name),
                    .has_layer_index = tensor->layer_index.has_value(),
                    .layer_index = tensor->layer_index.value_or(0),
                    .role = to_ffi(tensor->role),
                    .ggml_type = tensor->ggml_type,
                    .byte_size = tensor->byte_size,
                    .element_count = tensor->element_count,
                },
            .error = {},
        };
    });
}

PackageWriteResult write_gguf_metadata_from_parts(rust::Slice<const rust::Str> input_paths,
                                                  rust::Str output_path) noexcept {
    return guarded<PackageWriteResult>([&] {
        const auto inputs = paths_from_utf8(input_paths);
        const auto output = path_from_utf8(output_path);
        const auto result = skippy::llama::write_gguf_metadata_from_parts(inputs, output);
        if (!result) return package_failed<PackageWriteResult>(result.error());
        return PackageWriteResult{.status = PackageStatus::Ok, .error = {}};
    });
}

PackageWriteResult write_gguf_from_parts(rust::Slice<const rust::Str> input_paths,
                                         rust::Str output_path, bool consume_inputs) noexcept {
    return guarded<PackageWriteResult>([&] {
        const auto inputs = paths_from_utf8(input_paths);
        const auto output = path_from_utf8(output_path);
        const auto result = skippy::llama::write_gguf_from_parts(inputs, output, consume_inputs);
        if (!result) return package_failed<PackageWriteResult>(result.error());
        return PackageWriteResult{.status = PackageStatus::Ok, .error = {}};
    });
}

namespace {

constexpr LayaStatus to_status(skippy::LayaErrorCode code) noexcept {
    switch (code) {
    case skippy::LayaErrorCode::InvalidArgument: return LayaStatus::InvalidArgument;
    case skippy::LayaErrorCode::ModelError: return LayaStatus::ModelError;
    case skippy::LayaErrorCode::RuntimeError: return LayaStatus::RuntimeError;
    case skippy::LayaErrorCode::Unsupported: return LayaStatus::Unsupported;
    }
    return LayaStatus::InternalError;
}

constexpr skippy::LayaQuestionType from_ffi(LayaQuestionType qtype) noexcept {
    switch (qtype) {
    case LayaQuestionType::Choice: return skippy::LayaQuestionType::Choice;
    case LayaQuestionType::Score: return skippy::LayaQuestionType::Score;
    case LayaQuestionType::Noul: return skippy::LayaQuestionType::Noul;
    }
    return skippy::LayaQuestionType::Choice;
}

static_assert(std::to_underlying(LayaQuestionType::Choice) ==
              std::to_underlying(skippy::LayaQuestionType::Choice));
static_assert(std::to_underlying(LayaQuestionType::Score) ==
              std::to_underlying(skippy::LayaQuestionType::Score));
static_assert(std::to_underlying(LayaQuestionType::Noul) ==
              std::to_underlying(skippy::LayaQuestionType::Noul));

template <typename Result> Result laya_failed(const skippy::LayaFailure& failure) noexcept {
    Result result{};
    result.status = to_status(failure.code);
    result.error = rust::String::lossy(failure.message);
    return result;
}

LayaModelInfo to_info(const skippy::LayaModelInfo& info) noexcept {
    LayaModelInfo out{};
    out.max_len = info.budget.max_len();
    out.head_max_len = info.budget.head_max_len();
    out.max_markers = info.max_markers;
    out.action_classes = info.budget.action_classes();
    out.cls_token_id = std::to_underlying(info.cls_token_id);
    out.sep_token_id = std::to_underlying(info.sep_token_id);
    out.mask_token_id = std::to_underlying(info.mask_token_id);
    out.embedding_size = info.embedding_size;
    out.layer_count = info.layer_count;
    out.parameter_count = info.parameter_count;
    std::ranges::copy(info.temperature, out.temperature.begin());
    return out;
}

} // namespace

// NOLINTNEXTLINE(skippy-bridge-barrier): returns dynamic availability flag or constant true; cannot throw
bool laya_supported() noexcept {
#if defined(SKIPPY_SYS_DYNAMIC_LOADER)
    return laya_bound();
#else
    return true;
#endif
}

LayaModelResult laya_model_open(rust::Str path, std::int32_t n_threads, rust::Str device) noexcept {
    return guarded<LayaModelResult>([&] {
#if defined(SKIPPY_SYS_DYNAMIC_LOADER)
        if (!laya_bound()) {
            return laya_failed<LayaModelResult>(skippy::LayaFailure{
                .code = skippy::LayaErrorCode::Unsupported,
                .message = kLayaUnbound,
            });
        }
#endif
        auto opened =
            skippy::llama::LayaModel::open(path_from_utf8(path), n_threads, as_view(device));
        if (!opened) return laya_failed<LayaModelResult>(opened.error());
        LayaModelResult result{};
        result.status = LayaStatus::Ok;
        result.info = to_info(opened->info());
        result.model = std::make_unique<LayaModel>(std::move(*opened));
        return result;
    });
}

LayaMemoryResult LayaModel::memory() noexcept {
    return guarded<LayaMemoryResult>([&] {
        const auto measured = model_.memory();
        if (!measured) return laya_failed<LayaMemoryResult>(measured.error());
        return LayaMemoryResult{
            .status = LayaStatus::Ok,
            .memory =
                LayaMemoryInfo{
                    .weights_bytes = measured->weights_bytes,
                    .compute_bytes = measured->compute_bytes,
                    .host_scratch_bytes = measured->host_scratch_bytes,
                    .on_accelerator = measured->on_accelerator,
                },
            .error = {},
        };
    });
}

LayaTokenizeResult LayaModel::tokenize(rust::Str text) const noexcept {
    return guarded<LayaTokenizeResult>([&] {
        const auto tokenized = model_.tokenize(as_view(text));
        if (!tokenized) return laya_failed<LayaTokenizeResult>(tokenized.error());
        LayaTokenizeResult result{};
        result.status = LayaStatus::Ok;
        result.tokens.reserve(tokenized->size());
        std::ranges::copy(*tokenized, std::back_inserter(result.tokens));
        return result;
    });
}

LayaReadResult LayaModel::read(rust::Slice<const std::int32_t> tokens,
                               rust::Slice<const std::int32_t> marker_positions,
                               rust::Slice<const LayaSequence> sequences) noexcept {
    return guarded<LayaReadResult>([&] {
        std::vector<skippy::LayaSequenceSpec> specs;
        specs.reserve(sequences.size());
        std::ranges::transform(sequences, std::back_inserter(specs), [](const LayaSequence& seq) {
            return skippy::LayaSequenceSpec{
                .token_offset = seq.token_offset,
                .token_count = seq.token_count,
                .qtype = from_ffi(seq.qtype),
                .marker_offset = seq.marker_offset,
                .marker_count = seq.marker_count,
            };
        });
        auto read_out = model_.read(
            std::span<const std::int32_t>{tokens.data(), tokens.size()},
            std::span<const std::int32_t>{marker_positions.data(), marker_positions.size()}, specs);
        if (!read_out) return laya_failed<LayaReadResult>(read_out.error());
        LayaReadResult result{};
        result.status = LayaStatus::Ok;
        result.logits.reserve(read_out->logits.size());
        std::ranges::copy(read_out->logits, std::back_inserter(result.logits));
        result.act_logits.reserve(read_out->act_logits.size());
        std::ranges::copy(read_out->act_logits, std::back_inserter(result.act_logits));
        return result;
    });
}

namespace {

constexpr SystemOneStatus to_status(skippy::SystemOneErrorCode code) noexcept {
    switch (code) {
    case skippy::SystemOneErrorCode::InvalidArgument: return SystemOneStatus::InvalidArgument;
    case skippy::SystemOneErrorCode::Unsupported: return SystemOneStatus::Unsupported;
    case skippy::SystemOneErrorCode::ModelError: return SystemOneStatus::ModelError;
    case skippy::SystemOneErrorCode::RuntimeError: return SystemOneStatus::RuntimeError;
    case skippy::SystemOneErrorCode::BufferTooSmall: return SystemOneStatus::BufferTooSmall;
    }
    return SystemOneStatus::InternalError;
}

template <typename Result>
Result system_one_failed(const skippy::SystemOneFailure& failure) noexcept {
    Result result{};
    result.status = to_status(failure.code);
    result.error = rust::String::lossy(failure.message);
    return result;
}

} // namespace

// NOLINTNEXTLINE(skippy-bridge-barrier): returns dynamic availability flag or constant true; cannot throw
bool system_one_supported() noexcept {
#if defined(SKIPPY_SYS_DYNAMIC_LOADER)
    return diffusion_bound();
#else
    return true;
#endif
}

SystemOneCanvasLengthResult system_one_canvas_length(const BorrowedLlamaModel* model) noexcept {
    return guarded<SystemOneCanvasLengthResult>([&] {
#if defined(SKIPPY_SYS_DYNAMIC_LOADER)
        if (!diffusion_bound()) {
            return system_one_failed<SystemOneCanvasLengthResult>(skippy::SystemOneFailure{
                .code = skippy::SystemOneErrorCode::Unsupported,
                .message = kDiffusionUnbound,
            });
        }
#endif
        const auto len = skippy::llama::system_one_canvas_length(model);
        if (!len) return system_one_failed<SystemOneCanvasLengthResult>(len.error());
        return SystemOneCanvasLengthResult{
            .status = SystemOneStatus::Ok,
            .canvas_length = *len,
            .error = {},
        };
    });
}

SystemOneReadResult system_one_read(BorrowedLlamaModel* model, BorrowedLlamaContext* ctx,
                                    std::int32_t seq_id,
                                    rust::Slice<const std::int32_t> prompt_tokens,
                                    rust::Slice<const std::int32_t> canvas_tokens,
                                    rust::Slice<const std::int32_t> label_token_ids,
                                    rust::Slice<const SystemOneSlot> slots) noexcept {
    return guarded<SystemOneReadResult>([&] {
#if defined(SKIPPY_SYS_DYNAMIC_LOADER)
        if (!diffusion_bound()) {
            return system_one_failed<SystemOneReadResult>(skippy::SystemOneFailure{
                .code = skippy::SystemOneErrorCode::Unsupported,
                .message = kDiffusionUnbound,
            });
        }
#endif
        std::vector<Token> prompt_scratch;
        std::vector<Token> canvas_scratch;
        std::vector<Token> label_scratch;
        std::vector<skippy::SystemOneSlot> native_slots;
        native_slots.reserve(slots.size());
        std::ranges::transform(slots, std::back_inserter(native_slots),
                               [](const SystemOneSlot& slot) {
                                   return skippy::SystemOneSlot{
                                       .canvas_position = slot.canvas_position,
                                       .label_token_offset = slot.label_token_offset,
                                       .label_token_count = slot.label_token_count,
                                   };
                               });
        const auto probs = skippy::llama::system_one_read(
            model, ctx, seq_id, as_tokens(prompt_tokens, prompt_scratch),
            as_tokens(canvas_tokens, canvas_scratch), as_tokens(label_token_ids, label_scratch),
            native_slots);
        if (!probs) return system_one_failed<SystemOneReadResult>(probs.error());
        SystemOneReadResult result{};
        result.status = SystemOneStatus::Ok;
        result.probabilities.reserve(probs->size());
        std::ranges::copy(*probs, std::back_inserter(result.probabilities));
        return result;
    });
}

// NOLINTNEXTLINE(skippy-bridge-barrier): pure nothrow capability check on borrowed llama_model pointer
bool model_supports_causal_readout(const BorrowedLlamaModel* model) noexcept {
#if defined(SKIPPY_SYS_DYNAMIC_LOADER)
    if (!causal_attn_bound()) return false;
#endif
    return skippy::llama::supports_causal_readout(model);
}

namespace {

constexpr BorrowedWorkloadStatus to_status(skippy::llama::BorrowedWorkloadErrorCode code) noexcept {
    switch (code) {
    case skippy::llama::BorrowedWorkloadErrorCode::InvalidArgument:
        return BorrowedWorkloadStatus::InvalidArgument;
    case skippy::llama::BorrowedWorkloadErrorCode::Unsupported:
        return BorrowedWorkloadStatus::Unsupported;
    case skippy::llama::BorrowedWorkloadErrorCode::ModelError:
        return BorrowedWorkloadStatus::ModelError;
    case skippy::llama::BorrowedWorkloadErrorCode::RuntimeError:
        return BorrowedWorkloadStatus::RuntimeError;
    case skippy::llama::BorrowedWorkloadErrorCode::BufferTooSmall:
        return BorrowedWorkloadStatus::BufferTooSmall;
    }
    return BorrowedWorkloadStatus::InternalError;
}

static_assert(to_status(skippy::llama::BorrowedWorkloadErrorCode::InvalidArgument) ==
              BorrowedWorkloadStatus::InvalidArgument);
static_assert(to_status(skippy::llama::BorrowedWorkloadErrorCode::Unsupported) ==
              BorrowedWorkloadStatus::Unsupported);
static_assert(to_status(skippy::llama::BorrowedWorkloadErrorCode::ModelError) ==
              BorrowedWorkloadStatus::ModelError);
static_assert(to_status(skippy::llama::BorrowedWorkloadErrorCode::RuntimeError) ==
              BorrowedWorkloadStatus::RuntimeError);
static_assert(to_status(skippy::llama::BorrowedWorkloadErrorCode::BufferTooSmall) ==
              BorrowedWorkloadStatus::BufferTooSmall);

template <typename Result>
Result borrowed_workload_failed(const skippy::llama::BorrowedWorkloadFailure& failure) noexcept {
    Result result{};
    result.status = to_status(failure.code);
    result.error = rust::String::lossy(failure.message);
    return result;
}

} // namespace

BorrowedWorkloadInfoResult borrowed_model_workload_info(const BorrowedLlamaModel* model,
                                                        const BorrowedLlamaContext* ctx) noexcept {
    return guarded<BorrowedWorkloadInfoResult>([&] {
        const auto info = skippy::llama::borrowed_model_workload_info(model, ctx);
        if (!info) return borrowed_workload_failed<BorrowedWorkloadInfoResult>(info.error());
        return BorrowedWorkloadInfoResult{
            .status = BorrowedWorkloadStatus::Ok,
            .info = to_info(*info),
            .error = {},
        };
    });
}

BorrowedEmbedResult borrowed_session_embed(const BorrowedLlamaModel* model,
                                           BorrowedLlamaContext* ctx, std::int32_t seq_id,
                                           rust::Slice<const std::int32_t> tokens,
                                           std::size_t dimensions) noexcept {
    return guarded<BorrowedEmbedResult>([&] {
        const auto info = skippy::llama::borrowed_model_workload_info(model, ctx);
        if (!info) return borrowed_workload_failed<BorrowedEmbedResult>(info.error());
        if (info->kind != skippy::WorkloadKind::Embedding) {
            return borrowed_workload_failed<BorrowedEmbedResult>(
                skippy::llama::BorrowedWorkloadFailure{
                    .code = skippy::llama::BorrowedWorkloadErrorCode::Unsupported,
                    .message = "model does not implement the requested workload",
                });
        }
        if (tokens.empty()) {
            return borrowed_workload_failed<BorrowedEmbedResult>(
                skippy::llama::BorrowedWorkloadFailure{
                    .code = skippy::llama::BorrowedWorkloadErrorCode::InvalidArgument,
                    .message = "at least one token is required",
                });
        }
        if (info->output_dimensions == 0) {
            return borrowed_workload_failed<BorrowedEmbedResult>(
                skippy::llama::BorrowedWorkloadFailure{
                    .code = skippy::llama::BorrowedWorkloadErrorCode::ModelError,
                    .message = "model has no embedding output dimensions",
                });
        }
        if (dimensions < info->output_dimensions) {
            BorrowedEmbedResult small = borrowed_workload_failed<BorrowedEmbedResult>(
                skippy::llama::BorrowedWorkloadFailure{
                    .code = skippy::llama::BorrowedWorkloadErrorCode::BufferTooSmall,
                    .message = "embedding output buffer is too small",
                });
            small.dimensions = info->output_dimensions;
            return small;
        }

        std::vector<Token> scratch;
        std::vector<float> output(info->output_dimensions);
        const auto written = skippy::llama::borrowed_session_embed(
            model, ctx, seq_id, as_tokens(tokens, scratch), output);
        if (!written) return borrowed_workload_failed<BorrowedEmbedResult>(written.error());

        BorrowedEmbedResult result{};
        result.status = BorrowedWorkloadStatus::Ok;
        result.dimensions = *written;
        result.values.reserve(*written);
        std::ranges::copy(std::span<const float>{output}.first(*written),
                          std::back_inserter(result.values));
        return result;
    });
}

// NOLINTNEXTLINE(bugprone-easily-swappable-parameters): cxx bridge signature fixed by skippy-sys/src/lib.rs
BorrowedRerankResult borrowed_session_rerank(const BorrowedLlamaModel* model,
                                             BorrowedLlamaContext* ctx, std::int32_t seq_id,
                                             rust::Str query, rust::Str document) noexcept {
    return guarded<BorrowedRerankResult>([&] {
        const auto reranked = skippy::llama::borrowed_session_rerank(
            model, ctx, seq_id, as_view(query), as_view(document));
        if (!reranked) return borrowed_workload_failed<BorrowedRerankResult>(reranked.error());
        return BorrowedRerankResult{
            .status = BorrowedWorkloadStatus::Ok,
            .score = reranked->score,
            .token_count = reranked->token_count,
            .error = {},
        };
    });
}

BorrowedEncodeResult
borrowed_session_encode_prompt(const BorrowedLlamaModel* model, BorrowedLlamaContext* ctx,
                               rust::Slice<const std::int32_t> tokens) noexcept {
    return guarded<BorrowedEncodeResult>([&] {
        std::vector<Token> scratch;
        const auto start =
            skippy::llama::borrowed_session_encode_prompt(model, ctx, as_tokens(tokens, scratch));
        if (!start) {
            auto failed = borrowed_workload_failed<BorrowedEncodeResult>(start.error());
            failed.decoder_start = -1;
            return failed;
        }
        return BorrowedEncodeResult{
            .status = BorrowedWorkloadStatus::Ok,
            .decoder_start = std::to_underlying(*start),
            .error = {},
        };
    });
}

namespace {

constexpr StagePlanBatchStatus to_stage_plan_status(skippy::PlanError error) noexcept {
    switch (error) {
    case skippy::PlanError::BackendFailed: return StagePlanBatchStatus::BackendFailed;
    case skippy::PlanError::EmptyChain:
    case skippy::PlanError::InvalidRange:
    case skippy::PlanError::IncompletePartition:
    case skippy::PlanError::LayerCountMismatch:
    case skippy::PlanError::PackageMismatch:
    case skippy::PlanError::ProfileCountMismatch:
    case skippy::PlanError::ProfileIdentityMismatch:
    case skippy::PlanError::ActivationFrontierMismatch:
    case skippy::PlanError::Rejected: return StagePlanBatchStatus::Rejected;
    }
    return StagePlanBatchStatus::BackendFailed;
}

inline rust::String lossy_view(std::string_view text) noexcept {
    return text.empty() ? rust::String{} : rust::String::lossy(text.data(), text.size());
}

StagePlanBatchResult stage_plan_failed(skippy::PlanError error, std::string_view message) noexcept {
    return StagePlanBatchResult{
        .ok = false,
        .status = std::to_underlying(to_stage_plan_status(error)),
        .error_message = lossy_view(message),
        .plans = {},
    };
}

StagePlanBatchResult stage_plan_failed(const skippy::PlanFailure& failure) noexcept {
    const std::string_view message = failure.message.empty() ? skippy::describe(failure.code)
                                                             : std::string_view{failure.message};
    return stage_plan_failed(failure.code, message);
}

constexpr bool has_nul(std::string_view text) noexcept {
    return text.find('\0') != std::string_view::npos;
}

std::expected<skippy::StagePlannerInputs, skippy::PlanFailure>
to_planner_inputs(const StagePlannerConfigInput& config) {
    const auto reject = [](std::string message) -> std::unexpected<skippy::PlanFailure> {
        return std::unexpected(skippy::PlanFailure{
            .code = skippy::PlanError::Rejected,
            .message = std::move(message),
        });
    };

    const std::string_view package_view{config.package_id.data(), config.package_id.size()};
    const std::string_view graph_config_view{config.graph_configuration_id.data(),
                                             config.graph_configuration_id.size()};
    const std::string_view backend_view{config.backend_id.data(), config.backend_id.size()};
    if (has_nul(package_view) || has_nul(graph_config_view) || has_nul(backend_view)) {
        return reject("stage planner configuration contains an interior NUL byte");
    }

    skippy::StagePlannerInputs inputs;
    inputs.package = skippy::PackageId{std::string(package_view)};
    inputs.graph_configuration = skippy::GraphConfigurationId{std::string(graph_config_view)};
    inputs.backend = skippy::BackendId{std::string(backend_view)};

    inputs.shard_paths.reserve(config.shard_paths.size());
    for (const rust::String& path : config.shard_paths) {
        const std::string_view view{path.data(), path.size()};
        if (has_nul(view)) return reject("stage planner shard path contains an interior NUL byte");
        inputs.shard_paths.emplace_back(view);
    }

    inputs.tensors.reserve(config.tensors.size());
    for (const StagePlannerTensorInput& tensor : config.tensors) {
        const std::string_view id_view{tensor.tensor_id.data(), tensor.tensor_id.size()};
        const std::string_view name_view{tensor.native_name.data(), tensor.native_name.size()};
        if (has_nul(id_view) || has_nul(name_view)) {
            return reject("stage planner tensor identifier contains an interior NUL byte");
        }
        if (tensor.dimensions.empty() || tensor.dimensions.size() > 4) {
            return reject("stage planner tensor rank must be between 1 and 4");
        }
        if (std::ranges::any_of(tensor.dimensions, [](std::int64_t dim) { return dim <= 0; })) {
            return reject("stage planner tensor dimensions must be positive");
        }
        skippy::PackageTensor entry{};
        entry.id = skippy::TensorId{std::string(id_view)};
        entry.native_name = std::string(name_view);
        entry.ggml_type = tensor.ggml_type;
        entry.dimension_count =
            static_cast<std::uint32_t>(tensor.dimensions.size()); // bounded by: checked <= 4 above
        std::ranges::copy(tensor.dimensions, entry.dimensions.begin());
        entry.split_no = tensor.split_no;
        entry.data_offset = tensor.data_offset;
        entry.stored_length = tensor.stored_length;
        inputs.tensors.push_back(std::move(entry));
    }

    inputs.profiles.reserve(config.profiles.size());
    for (const StagePlannerProfileInput& profile : config.profiles) {
        const std::string_view id_view{profile.profile_id.data(), profile.profile_id.size()};
        if (has_nul(id_view)) {
            return reject("stage planner profile identifier contains an interior NUL byte");
        }
        inputs.profiles.push_back(skippy::ProfileSpec{
            .id = skippy::ProfileId{std::string(id_view)},
            .tokens = profile.n_tokens,
            .sequences = profile.n_sequences,
            .outputs = profile.n_outputs,
            .recurrent_rollback_sequences = profile.n_recurrent_rollback_sequences,
        });
    }

    return inputs;
}

constexpr StageStateKind to_stage_state_kind(skippy::StateKind kind) noexcept {
    switch (kind) {
    case skippy::StateKind::KvKey: return StageStateKind::KvKey;
    case skippy::StateKind::KvValue: return StageStateKind::KvValue;
    case skippy::StateKind::RecurrentConvolution: return StageStateKind::RecurrentConv;
    case skippy::StateKind::RecurrentSsm: return StageStateKind::RecurrentSsm;
    case skippy::StateKind::DerivedPersistent: return StageStateKind::DerivedPersistent;
    }
}

constexpr StageStateAccess to_stage_state_access(skippy::StateAccess access) noexcept {
    switch (access) {
    case skippy::StateAccess::Write: return StageStateAccess::Write;
    case skippy::StateAccess::Read: return StageStateAccess::Read;
    }
}

constexpr StageStateResidency to_stage_state_residency(skippy::StateResidency residency) noexcept {
    switch (residency) {
    case skippy::StateResidency::PerStage: return StageStateResidency::PerStage;
    case skippy::StateResidency::LayerLocal: return StageStateResidency::LayerLocal;
    }
}

std::expected<RealizedStagePlanRecord, skippy::PlanFailure>
to_ffi_plan(const skippy::StagePlan& plan, const skippy::llama::StagePlanHandle& handle) {
    RealizedStagePlanRecord record{};
    record.package_id = lossy_view(plan.package.view());
    record.plan_id = lossy_view(plan.id.view());
    record.layer_start = plan.range.start;
    record.layer_end = plan.range.end;
    record.layer_count = plan.layer_count;
    record.execution_contract = rust::String::lossy(plan.execution_contract);

    record.resident_tensor_names.reserve(plan.resident_identities.size());
    std::ranges::transform(
        plan.resident_identities, std::back_inserter(record.resident_tensor_names),
        [&](const skippy::TensorSlice& slice) { return lossy_view(plan.view(slice.slice)); });

    record.profiles.reserve(plan.profiles.size());
    std::size_t profile_index = 0;
    for (const skippy::PlanProfile& profile : plan.profiles) {
        StageProfileFrontier frontier{};
        frontier.profile_id = lossy_view(profile.id.view());
        frontier.graph_identity = lossy_view(profile.graph_identity.view());
        frontier.profile_identity = lossy_view(profile.profile_identity.view());
        frontier.slice_identity = lossy_view(profile.slice_identity.view());
        frontier.source_snapshot_identity = lossy_view(profile.source_snapshot.view());
        frontier.graph_configuration_id = lossy_view(profile.graph_configuration.view());
        frontier.backend_id = lossy_view(profile.backend.view());
        frontier.n_tokens = profile.tokens;
        frontier.n_sequences = profile.sequences;
        frontier.n_outputs = profile.outputs;
        frontier.n_recurrent_rollback_sequences = profile.recurrent_rollback_sequences;

        const auto imports = plan.activation_imports_of(profile);
        frontier.activation_imports.reserve(imports.size());
        std::ranges::transform(imports, std::back_inserter(frontier.activation_imports),
                               [&](const skippy::FrontierValue& value) {
                                   return StageValueBinding{
                                       .identity = lossy_view(plan.view(value.identity.slice)),
                                       .binding = lossy_view(plan.view(value.binding.slice)),
                                   };
                               });

        const auto exports = plan.activation_exports_of(profile);
        frontier.activation_exports.reserve(exports.size());
        std::ranges::transform(exports, std::back_inserter(frontier.activation_exports),
                               [&](const skippy::FrontierValue& value) {
                                   return StageValueBinding{
                                       .identity = lossy_view(plan.view(value.identity.slice)),
                                       .binding = lossy_view(plan.view(value.binding.slice)),
                                   };
                               });

        const auto requests = plan.request_inputs_of(profile);
        frontier.request_inputs.reserve(requests.size());
        std::ranges::transform(requests, std::back_inserter(frontier.request_inputs),
                               [&](const skippy::FrontierValue& value) {
                                   return StageValueBinding{
                                       .identity = lossy_view(plan.view(value.identity.slice)),
                                       .binding = lossy_view(plan.view(value.binding.slice)),
                                   };
                               });

        auto state_effects = handle.state_effects_with_identities(profile_index);
        if (!state_effects) return std::unexpected(state_effects.error());
        frontier.state_effects.reserve(state_effects->size());
        std::ranges::transform(*state_effects, std::back_inserter(frontier.state_effects),
                               [&](const skippy::llama::StageStateEffectRecord& effect) {
                                   return StageStateEffectRecord{
                                       .identity = rust::String::lossy(effect.identity),
                                       .kind = to_stage_state_kind(effect.kind),
                                       .access = to_stage_state_access(effect.access),
                                       .residency = to_stage_state_residency(effect.residency),
                                       .layer = effect.layer,
                                       .write_ordinal = effect.write_ordinal,
                                   };
                               });

        record.profiles.push_back(std::move(frontier));
        ++profile_index;
    }
    return record;
}

} // namespace

StagePlanBatchResult plan_gguf_stages(const StagePlannerConfigInput& config,
                                      rust::Slice<const StageLayerRange> ranges,
                                      bool validate_chain) noexcept {
    return guarded<StagePlanBatchResult>([&]() -> StagePlanBatchResult {
        auto inputs = to_planner_inputs(config);
        if (!inputs) return stage_plan_failed(inputs.error());

        if (const auto valid = skippy::validate_inputs(*inputs); !valid) {
            return stage_plan_failed(valid.error());
        }
        if (ranges.empty()) {
            return stage_plan_failed(skippy::PlanError::EmptyChain, "stage plan ranges are empty");
        }

        auto planner = skippy::llama::StagePlanner::create(*inputs);
        if (!planner) return stage_plan_failed(planner.error());

        std::vector<skippy::llama::StagePlanHandle> handles;
        handles.reserve(ranges.size());
        for (const StageLayerRange& range : ranges) {
            auto realized =
                planner->realize(skippy::LayerRange{.start = range.start, .end = range.end});
            if (!realized) return stage_plan_failed(realized.error());
            handles.push_back(std::move(*realized));
        }

        if (validate_chain) {
            if (const auto chain_ok = skippy::llama::validate_chain(handles); !chain_ok) {
                return stage_plan_failed(chain_ok.error());
            }
        }

        StagePlanBatchResult result{};
        result.ok = true;
        result.status = std::to_underlying(StagePlanBatchStatus::Ok);
        result.plans.reserve(handles.size());
        for (const skippy::llama::StagePlanHandle& handle : handles) {
            auto plan = handle.materialize();
            if (!plan) return stage_plan_failed(plan.error());
            auto ffi_plan = to_ffi_plan(*plan, handle);
            if (!ffi_plan) return stage_plan_failed(ffi_plan.error());
            result.plans.push_back(std::move(*ffi_plan));
        }
        return result;
    });
}

// --- Tracing ---

namespace {

constexpr TracingStatus to_ffi_tracing_status(skippy::TracingStatus status) noexcept {
    switch (status) {
    case skippy::TracingStatus::Ok: return TracingStatus::Ok;
    case skippy::TracingStatus::InvalidTag: return TracingStatus::InvalidTag;
    case skippy::TracingStatus::Unsupported: return TracingStatus::Unsupported;
    case skippy::TracingStatus::OutOfMemory: return TracingStatus::OutOfMemory;
    case skippy::TracingStatus::Internal: return TracingStatus::Internal;
    }
    return TracingStatus::Internal;
}

} // namespace

TraceOpResult TraceCollectorHandle::enable_backend_tracing() noexcept {
    return guarded<TraceOpResult>([&] {
        const auto status = host_.enable();
        return TraceOpResult{.status = to_ffi_tracing_status(status), .error = {}};
    });
}

TraceOpResult TraceCollectorHandle::disable_backend_tracing() noexcept {
    return guarded<TraceOpResult>([&] {
        host_.disable();
        return TraceOpResult{.status = TracingStatus::Ok, .error = {}};
    });
}

// NOLINTNEXTLINE(skippy-bridge-barrier): lock-free atomic load; cannot throw
bool TraceCollectorHandle::backend_tracing_enabled() const noexcept { return host_.enabled(); }

TraceOpResult TraceCollectorHandle::set_trace_tag(std::uint64_t tag) const noexcept {
    return guarded<TraceOpResult>([&] {
        const auto parsed = skippy::TraceTag::make(tag);
        if (!parsed) {
            return TraceOpResult{
                .status = TracingStatus::InvalidTag,
                .error = rust::String::lossy(
                    "invalid trace tag: bit 63 is reserved for native span IDs"),
            };
        }
        host_.set_trace_tag(*parsed);
        return TraceOpResult{.status = TracingStatus::Ok, .error = {}};
    });
}

static_assert(std::to_underlying(GpuOpClass::Other) ==
              std::to_underlying(skippy::GpuOpClass::Other));
static_assert(std::to_underlying(GpuOpClass::Attention) ==
              std::to_underlying(skippy::GpuOpClass::Attention));
static_assert(std::to_underlying(GpuOpClass::Matmul) ==
              std::to_underlying(skippy::GpuOpClass::Matmul));
static_assert(std::to_underlying(GpuOpClass::Recurrent) ==
              std::to_underlying(skippy::GpuOpClass::Recurrent));
static_assert(std::to_underlying(GpuOpClass::KvWrite) ==
              std::to_underlying(skippy::GpuOpClass::KvWrite));
static_assert(std::to_underlying(GpuOpClass::Mixed) ==
              std::to_underlying(skippy::GpuOpClass::Mixed));
static_assert(std::to_underlying(TracingStatus::Ok) ==
              std::to_underlying(skippy::TracingStatus::Ok));
static_assert(std::to_underlying(TracingStatus::InvalidTag) ==
              std::to_underlying(skippy::TracingStatus::InvalidTag));
static_assert(std::to_underlying(TracingStatus::Unsupported) ==
              std::to_underlying(skippy::TracingStatus::Unsupported));
static_assert(std::to_underlying(TracingStatus::OutOfMemory) ==
              std::to_underlying(skippy::TracingStatus::OutOfMemory));
static_assert(std::to_underlying(TracingStatus::Internal) ==
              std::to_underlying(skippy::TracingStatus::Internal));

// --- Context Logprobs & SessionState ---

// NOLINTBEGIN(bugprone-easily-swappable-parameters): cxx bridge signature fixed by skippy-sys/src/lib.rs
TokenLogprobsResult compute_context_token_logprobs(const BorrowedLlamaModel* model,
                                                   BorrowedLlamaContext* ctx,
                                                   std::int32_t logits_index,
                                                   std::int32_t sampled_token,
                                                   std::uint32_t top_logprobs) noexcept {
    // NOLINTEND(bugprone-easily-swappable-parameters)
    return guarded<TokenLogprobsResult>([&] {
        const auto wanted = skippy::TopLogprobCount::make(top_logprobs);
        if (!wanted) return logprobs_failed(wanted.error(), sampled_token);
        const auto computed = skippy::llama::compute_context_token_logprobs(
            model, ctx, logits_index, skippy::Token{sampled_token}, *wanted);
        if (!computed) return logprobs_failed(computed.error(), sampled_token);
        return to_ffi_logprobs(*computed);
    });
}

// --- Context Memory Queries, State & KV Pages ---

namespace {

constexpr StateStatus to_status(skippy::llama::StateErrorCode code) noexcept {
    switch (code) {
    case skippy::llama::StateErrorCode::InvalidArgument: return StateStatus::InvalidArgument;
    case skippy::llama::StateErrorCode::Unsupported: return StateStatus::Unsupported;
    case skippy::llama::StateErrorCode::BufferTooSmall: return StateStatus::BufferTooSmall;
    case skippy::llama::StateErrorCode::RuntimeError: return StateStatus::RuntimeError;
    case skippy::llama::StateErrorCode::OutOfMemory: return StateStatus::OutOfMemory;
    }
    return StateStatus::InternalError;
}

template <typename Result>
Result state_failed(const skippy::llama::StateFailure& failure) noexcept {
    Result result{};
    result.status = to_status(failure.code);
    result.error = failure.message.empty() ? rust::String{} : rust::String::lossy(failure.message);
    return result;
}

template <typename Result>
Result state_failed(skippy::llama::StateErrorCode code, std::string_view message) noexcept {
    Result result{};
    result.status = to_status(code);
    result.error =
        message.empty() ? rust::String{} : rust::String::lossy(message.data(), message.size());
    return result;
}

constexpr MemoryCacheCapabilitiesRecord
to_ffi_capabilities(skippy::MemoryCacheCapabilities caps) noexcept {
    return MemoryCacheCapabilitiesRecord{
        .raw_bits = caps.raw_bits(),
        .resident = caps.has(skippy::MemoryCacheCapabilityBit::Resident),
        .kv_recurrent = caps.has(skippy::MemoryCacheCapabilityBit::KvRecurrent),
        .full_state = caps.has(skippy::MemoryCacheCapabilityBit::FullState),
        .resident_checkpoint = caps.has(skippy::MemoryCacheCapabilityBit::ResidentCheckpoint),
        .resident_attention = caps.has(skippy::MemoryCacheCapabilityBit::ResidentAttention),
    };
}

constexpr CheckpointPartsRecord to_ffi_parts(skippy::CheckpointPartMask parts) noexcept {
    return CheckpointPartsRecord{
        .raw_bits = parts.raw_bits(),
        .kv_page = parts.needs_kv_page(),
        .recurrent = parts.needs_recurrent(),
    };
}

constexpr skippy::llama::StateRangeSpec to_state_range(BorrowedStateRange range) noexcept {
    return skippy::llama::StateRangeSpec{
        .layer_start = range.layer_start,
        .layer_end = range.layer_end,
    };
}

constexpr skippy::llama::KvPageQuerySpec to_kv_query(BorrowedKvPageQuery query) noexcept {
    return skippy::llama::KvPageQuerySpec{
        .layers =
            skippy::llama::StateRangeSpec{
                .layer_start = query.layer_start,
                .layer_end = query.layer_end,
            },
        .token_start = query.token_start,
        .token_count = query.token_count,
    };
}

constexpr BorrowedKvPageComponentDesc
to_ffi_component(const llama_kv_page_component_desc& src) noexcept {
    return BorrowedKvPageComponentDesc{
        .version = src.version,
        .role = src.role,
        .token_start = src.token_start,
        .token_count = src.token_count,
        .layer_count = src.layer_count,
        .k_type = src.k_type,
        .v_type = src.v_type,
        .k_row_bytes = src.k_row_bytes,
        .v_row_bytes = src.v_row_bytes,
        .v_element_bytes = src.v_element_bytes,
        .k_idx_row_bytes = src.k_idx_row_bytes,
        .payload_offset = src.payload_offset,
        .payload_bytes = src.payload_bytes,
        .flags = src.flags,
    };
}

constexpr llama_kv_page_component_desc
from_ffi_component(const BorrowedKvPageComponentDesc& src) noexcept {
    return llama_kv_page_component_desc{
        .version = src.version,
        .role = src.role,
        .token_start = src.token_start,
        .token_count = src.token_count,
        .layer_count = src.layer_count,
        .k_type = src.k_type,
        .v_type = src.v_type,
        .k_row_bytes = src.k_row_bytes,
        .v_row_bytes = src.v_row_bytes,
        .v_element_bytes = src.v_element_bytes,
        .k_idx_row_bytes = src.k_idx_row_bytes,
        .payload_offset = src.payload_offset,
        .payload_bytes = src.payload_bytes,
        .flags = src.flags,
    };
}

constexpr BorrowedKvPageDesc to_ffi_kv_page_desc(const llama_kv_page_desc& src) noexcept {
    return BorrowedKvPageDesc{
        .version = src.version,
        .layer_start = src.layer_start,
        .layer_end = src.layer_end,
        .token_start = src.token_start,
        .token_count = src.token_count,
        .layer_count = src.layer_count,
        .k_type = src.k_type,
        .v_type = src.v_type,
        .k_row_bytes = src.k_row_bytes,
        .v_row_bytes = src.v_row_bytes,
        .v_element_bytes = src.v_element_bytes,
        .k_idx_row_bytes = src.k_idx_row_bytes,
        .payload_bytes = src.payload_bytes,
        .flags = src.flags,
        .codec = src.codec,
        .component_count = src.component_count,
        .components =
            {
                to_ffi_component(src.components[0]),
                to_ffi_component(src.components[1]),
            },
    };
}

constexpr llama_kv_page_desc from_ffi_kv_page_desc(const BorrowedKvPageDesc& src) noexcept {
    return llama_kv_page_desc{
        .version = src.version,
        .layer_start = src.layer_start,
        .layer_end = src.layer_end,
        .token_start = src.token_start,
        .token_count = src.token_count,
        .layer_count = src.layer_count,
        .k_type = src.k_type,
        .v_type = src.v_type,
        .k_row_bytes = src.k_row_bytes,
        .v_row_bytes = src.v_row_bytes,
        .v_element_bytes = src.v_element_bytes,
        .k_idx_row_bytes = src.k_idx_row_bytes,
        .payload_bytes = src.payload_bytes,
        .flags = src.flags,
        .codec = src.codec,
        .component_count = src.component_count,
        .components =
            {
                from_ffi_component(src.components[0]),
                from_ffi_component(src.components[1]),
            },
    };
}

std::span<const std::byte> as_const_bytes(rust::Slice<const std::uint8_t> bytes) noexcept {
    return bytes.empty() ? std::span<const std::byte>{}
                         : std::as_bytes(std::span<const std::uint8_t>{bytes.data(), bytes.size()});
}

std::span<std::byte> as_writable_bytes(rust::Slice<std::uint8_t> bytes) noexcept {
    return bytes.empty()
               ? std::span<std::byte>{}
               : std::as_writable_bytes(std::span<std::uint8_t>{bytes.data(), bytes.size()});
}

constexpr llama_cachegen_record_v1
from_ffi_cachegen_record(const BorrowedCacheGenRecordV1& src) noexcept {
    return llama_cachegen_record_v1{
        .abi_version = src.abi_version,
        .kind = src.kind,
        .element_bytes = src.element_bytes,
        .reserved0 = src.reserved0,
        .output_offset = src.output_offset,
        .decoded_bytes = src.decoded_bytes,
        .token_count = src.token_count,
        .token_start = src.token_start,
        .total_tokens = src.total_tokens,
        .payload = src.payload,
        .payload_bytes = src.payload_bytes,
    };
}

} // namespace

BorrowedMemoryCapabilitiesResult
borrowed_context_memory_cache_capabilities(const BorrowedLlamaContext* ctx) noexcept {
    return guarded<BorrowedMemoryCapabilitiesResult>([&] {
        const auto caps = skippy::llama::context_memory_cache_capabilities(ctx);
        if (!caps) return state_failed<BorrowedMemoryCapabilitiesResult>(caps.error());
        return BorrowedMemoryCapabilitiesResult{
            .status = StateStatus::Ok,
            .capabilities = to_ffi_capabilities(*caps),
            .error = {},
        };
    });
}

BorrowedKvPoolCellsResult borrowed_context_kv_pool_cells(const BorrowedLlamaContext* ctx) noexcept {
    return guarded<BorrowedKvPoolCellsResult>([&] {
        return BorrowedKvPoolCellsResult{
            .status = StateStatus::Ok,
            .cells = skippy::llama::context_kv_pool_cells(ctx),
            .error = {},
        };
    });
}

BorrowedCheckpointPartsResult
borrowed_context_checkpoint_parts(const BorrowedLlamaContext* ctx) noexcept {
    return guarded<BorrowedCheckpointPartsResult>([&] {
        const auto parts = skippy::llama::context_checkpoint_parts(ctx);
        if (!parts) return state_failed<BorrowedCheckpointPartsResult>(parts.error());
        return BorrowedCheckpointPartsResult{
            .status = StateStatus::Ok,
            .parts = to_ffi_parts(*parts),
            .error = {},
        };
    });
}

BorrowedUsedCellsResult
borrowed_context_memory_used_attention_cells(const BorrowedLlamaContext* ctx) noexcept {
    return guarded<BorrowedUsedCellsResult>([&] {
        const auto used = skippy::llama::context_memory_used_attention_cells(ctx);
        if (!used) return state_failed<BorrowedUsedCellsResult>(used.error());
        return BorrowedUsedCellsResult{
            .status = StateStatus::Ok,
            .cells = *used,
            .error = {},
        };
    });
}

BorrowedStateBytesResult borrowed_context_state_size(BorrowedLlamaContext* ctx, std::int32_t seq_id,
                                                     BorrowedStateRange range,
                                                     bool full_state) noexcept {
    return guarded<BorrowedStateBytesResult>([&] {
        const auto bytes = skippy::llama::borrowed_state_size(ctx, skippy::SequenceId{seq_id},
                                                              to_state_range(range), full_state);
        if (!bytes) return state_failed<BorrowedStateBytesResult>(bytes.error());
        return BorrowedStateBytesResult{
            .status = StateStatus::Ok,
            .bytes = *bytes,
            .error = {},
        };
    });
}

BorrowedStateBytesResult
borrowed_context_export_state_into(BorrowedLlamaContext* ctx, std::int32_t seq_id,
                                   BorrowedStateRange range, bool full_state,
                                   rust::Slice<std::uint8_t> output) noexcept {
    return guarded<BorrowedStateBytesResult>([&] {
        const auto written = skippy::llama::borrowed_export_state_into(
            ctx, skippy::SequenceId{seq_id}, to_state_range(range), full_state,
            as_writable_bytes(output));
        if (!written) return state_failed<BorrowedStateBytesResult>(written.error());
        return BorrowedStateBytesResult{
            .status = StateStatus::Ok,
            .bytes = *written,
            .error = {},
        };
    });
}

BorrowedStateImportResult
borrowed_context_import_state(BorrowedLlamaContext* ctx, std::int32_t seq_id,
                              BorrowedStateRange range, bool full_state,
                              rust::Slice<const std::uint8_t> payload) noexcept {
    return guarded<BorrowedStateImportResult>([&] {
        const auto imported_pos = skippy::llama::borrowed_import_state(
            ctx, skippy::SequenceId{seq_id}, to_state_range(range), as_const_bytes(payload),
            full_state);
        if (!imported_pos) return state_failed<BorrowedStateImportResult>(imported_pos.error());
        return BorrowedStateImportResult{
            .status = StateStatus::Ok,
            .position = *imported_pos,
            .error = {},
        };
    });
}

BorrowedStateBytesResult borrowed_context_recurrent_state_size(BorrowedLlamaContext* ctx,
                                                               std::int32_t seq_id) noexcept {
    return guarded<BorrowedStateBytesResult>([&] {
        const auto bytes =
            skippy::llama::borrowed_recurrent_state_size(ctx, skippy::SequenceId{seq_id});
        if (!bytes) return state_failed<BorrowedStateBytesResult>(bytes.error());
        return BorrowedStateBytesResult{
            .status = StateStatus::Ok,
            .bytes = *bytes,
            .error = {},
        };
    });
}

BorrowedStateBytesResult
borrowed_context_export_recurrent_state_into(BorrowedLlamaContext* ctx, std::int32_t seq_id,
                                             rust::Slice<std::uint8_t> output) noexcept {
    return guarded<BorrowedStateBytesResult>([&] {
        const auto written = skippy::llama::borrowed_export_recurrent_state_into(
            ctx, skippy::SequenceId{seq_id}, as_writable_bytes(output));
        if (!written) return state_failed<BorrowedStateBytesResult>(written.error());
        return BorrowedStateBytesResult{
            .status = StateStatus::Ok,
            .bytes = *written,
            .error = {},
        };
    });
}

BorrowedStateOpResult
borrowed_context_import_recurrent_state(BorrowedLlamaContext* ctx, std::int32_t seq_id,
                                        rust::Slice<const std::uint8_t> payload) noexcept {
    return guarded<BorrowedStateOpResult>([&] {
        const auto imported = skippy::llama::borrowed_import_recurrent_state(
            ctx, skippy::SequenceId{seq_id}, as_const_bytes(payload));
        if (!imported) return state_failed<BorrowedStateOpResult>(imported.error());
        return BorrowedStateOpResult{.status = StateStatus::Ok, .error = {}};
    });
}

BorrowedKvPageLayoutResult borrowed_context_kv_page_layout(BorrowedLlamaContext* ctx,
                                                           std::int32_t seq_id,
                                                           BorrowedKvPageQuery query) noexcept {
    return guarded<BorrowedKvPageLayoutResult>([&] {
        const auto desc = skippy::llama::borrowed_kv_page_layout(ctx, skippy::SequenceId{seq_id},
                                                                 to_kv_query(query));
        if (!desc) return state_failed<BorrowedKvPageLayoutResult>(desc.error());
        return BorrowedKvPageLayoutResult{
            .status = StateStatus::Ok,
            .desc = to_ffi_kv_page_desc(*desc),
            .error = {},
        };
    });
}

BorrowedKvPageExportResult
borrowed_context_export_kv_page_into(BorrowedLlamaContext* ctx, std::int32_t seq_id,
                                     BorrowedKvPageQuery query,
                                     rust::Slice<std::uint8_t> output) noexcept {
    return guarded<BorrowedKvPageExportResult>([&] {
        llama_kv_page_desc native_desc{};
        const auto written = skippy::llama::borrowed_export_kv_page_into(
            ctx, skippy::SequenceId{seq_id}, to_kv_query(query), native_desc,
            as_writable_bytes(output));
        if (!written) return state_failed<BorrowedKvPageExportResult>(written.error());
        return BorrowedKvPageExportResult{
            .status = StateStatus::Ok,
            .desc = to_ffi_kv_page_desc(native_desc),
            .bytes = *written,
            .error = {},
        };
    });
}

BorrowedStateOpResult
borrowed_context_import_kv_page(BorrowedLlamaContext* ctx, BorrowedKvImportTarget target,
                                const BorrowedKvPageDesc& desc,
                                rust::Slice<const std::uint8_t> payload) noexcept {
    return guarded<BorrowedStateOpResult>([&] {
        const auto pos = skippy::SessionPosition::make(target.session_position);
        if (!pos) {
            return state_failed<BorrowedStateOpResult>(
                skippy::llama::StateErrorCode::InvalidArgument,
                "session position must be non-negative");
        }
        const llama_kv_page_desc native_desc = from_ffi_kv_page_desc(desc);
        const auto imported = skippy::llama::borrowed_import_kv_page(
            ctx, skippy::SequenceId{target.seq_id}, *pos, native_desc, as_const_bytes(payload));
        if (!imported) return state_failed<BorrowedStateOpResult>(imported.error());
        return BorrowedStateOpResult{.status = StateStatus::Ok, .error = {}};
    });
}

BorrowedStateOpResult borrowed_context_import_cachegen_kv_page(
    BorrowedLlamaContext* ctx, BorrowedKvImportTarget target, const BorrowedKvPageDesc& desc,
    rust::Slice<const BorrowedCacheGenRecordV1> records) noexcept {
    return guarded<BorrowedStateOpResult>([&] {
        static_assert(sizeof(BorrowedCacheGenRecordV1) == sizeof(llama_cachegen_record_v1));
        static_assert(alignof(BorrowedCacheGenRecordV1) == alignof(llama_cachegen_record_v1));
        const auto pos = skippy::SessionPosition::make(target.session_position);
        if (!pos) {
            return state_failed<BorrowedStateOpResult>(
                skippy::llama::StateErrorCode::InvalidArgument,
                "session position must be non-negative");
        }
        const llama_kv_page_desc native_desc = from_ffi_kv_page_desc(desc);
        std::vector<llama_cachegen_record_v1> native_records;
        native_records.reserve(records.size());
        std::ranges::transform(records, std::back_inserter(native_records),
                               from_ffi_cachegen_record);
        const auto imported = skippy::llama::borrowed_import_cachegen_kv_page(
            ctx, skippy::SequenceId{target.seq_id}, *pos, native_desc, native_records);
        if (!imported) return state_failed<BorrowedStateOpResult>(imported.error());
        return BorrowedStateOpResult{.status = StateStatus::Ok, .error = {}};
    });
}

BorrowedStateOpResult
borrowed_context_import_checkpoint(BorrowedLlamaContext* ctx, BorrowedCheckpointImportTarget target,
                                   const BorrowedKvPageDesc& page,
                                   rust::Slice<const std::uint8_t> page_payload,
                                   rust::Slice<const std::uint8_t> recurrent_state) noexcept {
    return guarded<BorrowedStateOpResult>([&] {
        const auto pos = skippy::SessionPosition::make(target.session_position);
        if (!pos) {
            return state_failed<BorrowedStateOpResult>(
                skippy::llama::StateErrorCode::InvalidArgument,
                "session position must be non-negative");
        }
        const std::optional<llama_kv_page_desc> native_page =
            target.has_page ? std::optional<llama_kv_page_desc>{from_ffi_kv_page_desc(page)}
                            : std::nullopt;
        const skippy::llama::BorrowedCheckpointImportSpec spec{
            .page = native_page.has_value() ? &(*native_page) : nullptr,
            .page_payload = as_const_bytes(page_payload),
            .recurrent_state = as_const_bytes(recurrent_state),
            .token_count = target.token_count,
        };
        const auto imported = skippy::llama::borrowed_import_checkpoint(
            ctx, skippy::SequenceId{target.seq_id}, *pos, spec);
        if (!imported) return state_failed<BorrowedStateOpResult>(imported.error());
        return BorrowedStateOpResult{.status = StateStatus::Ok, .error = {}};
    });
}

ResidentPrefixCacheResult new_resident_prefix_cache(const BorrowedLlamaContext* ctx,
                                                    std::uint32_t lane_count) noexcept {
    return guarded<ResidentPrefixCacheResult>([&] {
        auto created = skippy::llama::ResidentPrefixCache::create(ctx, lane_count);
        if (!created) return state_failed<ResidentPrefixCacheResult>(created.error());
        return ResidentPrefixCacheResult{
            .status = StateStatus::Ok,
            .cache = std::make_unique<ResidentPrefixCacheHandle>(std::move(*created)),
            .error = {},
        };
    });
}

// NOLINTNEXTLINE(skippy-bridge-barrier): noexcept trivial getter; cannot throw
std::size_t ResidentPrefixCacheHandle::entry_count() const noexcept { return cache_.entry_count(); }

BorrowedResidentBytesResult
ResidentPrefixCacheHandle::reserve_checkpoints(std::uint64_t max_bytes) noexcept {
    return guarded<BorrowedResidentBytesResult>([&] {
        const auto reserved = cache_.reserve_checkpoints(max_bytes);
        if (!reserved) return state_failed<BorrowedResidentBytesResult>(reserved.error());
        return BorrowedResidentBytesResult{
            .status = StateStatus::Ok,
            .bytes = *reserved,
            .error = {},
        };
    });
}

BorrowedStateOpResult
ResidentPrefixCacheHandle::save_prefix(BorrowedLlamaContext* ctx, BorrowedResidentSaveSpec spec,
                                       rust::Slice<const std::int32_t> prefix_tokens) noexcept {
    return guarded<BorrowedStateOpResult>([&] {
        const auto pos = skippy::SessionPosition::make(spec.session_position);
        if (!pos) {
            return state_failed<BorrowedStateOpResult>(
                skippy::llama::StateErrorCode::InvalidArgument,
                "session position must be non-negative");
        }
        const std::span<const Token> tokens = prefix_tokens.empty()
                                                  ? std::span<const Token>{}
                                                  : as_tokens(prefix_tokens, token_scratch_);
        const auto saved = cache_.save_prefix(ctx, skippy::SequenceId{spec.src_seq_id},
                                              spec.cache_seq_id, *pos, tokens);
        if (!saved) return state_failed<BorrowedStateOpResult>(saved.error());
        return BorrowedStateOpResult{.status = StateStatus::Ok, .error = {}};
    });
}

BorrowedStateOpResult
ResidentPrefixCacheHandle::restore_prefix(BorrowedLlamaContext* ctx,
                                          BorrowedResidentRestoreSpec spec,
                                          rust::Slice<const std::int32_t> tokens) noexcept {
    return guarded<BorrowedStateOpResult>([&] {
        const std::span<const Token> prefix_tokens =
            tokens.empty() ? std::span<const Token>{} : as_tokens(tokens, token_scratch_);
        const auto restored = cache_.restore_prefix(ctx, skippy::SequenceId{spec.dst_seq_id},
                                                    spec.cache_seq_id, prefix_tokens);
        if (!restored) return state_failed<BorrowedStateOpResult>(restored.error());
        return BorrowedStateOpResult{.status = StateStatus::Ok, .error = {}};
    });
}

BorrowedStateOpResult ResidentPrefixCacheHandle::drop_sequence(BorrowedLlamaContext* ctx,
                                                               std::int32_t cache_seq_id) noexcept {
    return guarded<BorrowedStateOpResult>([&] {
        const auto dropped = cache_.drop_sequence(ctx, cache_seq_id);
        if (!dropped) return state_failed<BorrowedStateOpResult>(dropped.error());
        return BorrowedStateOpResult{.status = StateStatus::Ok, .error = {}};
    });
}

BorrowedResidentBytesResult
ResidentPrefixCacheHandle::resident_prefix_bytes(const BorrowedLlamaContext* ctx,
                                                 std::int32_t cache_seq_id) const noexcept {
    return guarded<BorrowedResidentBytesResult>([&] {
        const auto bytes = cache_.resident_prefix_bytes(ctx, cache_seq_id);
        if (!bytes) return state_failed<BorrowedResidentBytesResult>(bytes.error());
        return BorrowedResidentBytesResult{
            .status = StateStatus::Ok,
            .bytes = *bytes,
            .error = {},
        };
    });
}

BorrowedKvPageLayoutResult ResidentPrefixCacheHandle::export_resident_kv_page_layout(
    BorrowedLlamaContext* ctx, std::int32_t cache_seq_id, BorrowedKvPageQuery query) noexcept {
    return guarded<BorrowedKvPageLayoutResult>([&] {
        const auto desc =
            cache_.export_resident_kv_page_layout(ctx, cache_seq_id, to_kv_query(query));
        if (!desc) return state_failed<BorrowedKvPageLayoutResult>(desc.error());
        return BorrowedKvPageLayoutResult{
            .status = StateStatus::Ok,
            .desc = to_ffi_kv_page_desc(*desc),
            .error = {},
        };
    });
}

BorrowedKvPageExportResult ResidentPrefixCacheHandle::export_resident_kv_page_into(
    BorrowedLlamaContext* ctx, std::int32_t cache_seq_id, BorrowedKvPageQuery query,
    rust::Slice<std::uint8_t> output) noexcept {
    return guarded<BorrowedKvPageExportResult>([&] {
        llama_kv_page_desc native_desc{};
        const auto written = cache_.export_resident_kv_page_into(
            ctx, cache_seq_id, to_kv_query(query), native_desc, as_writable_bytes(output));
        if (!written) return state_failed<BorrowedKvPageExportResult>(written.error());
        return BorrowedKvPageExportResult{
            .status = StateStatus::Ok,
            .desc = to_ffi_kv_page_desc(native_desc),
            .bytes = *written,
            .error = {},
        };
    });
}

BorrowedStateBytesResult
ResidentPrefixCacheHandle::resident_recurrent_state_size(const BorrowedLlamaContext* ctx,
                                                         std::int32_t cache_seq_id) const noexcept {
    return guarded<BorrowedStateBytesResult>([&] {
        const auto bytes = cache_.resident_recurrent_state_size(ctx, cache_seq_id);
        if (!bytes) return state_failed<BorrowedStateBytesResult>(bytes.error());
        return BorrowedStateBytesResult{
            .status = StateStatus::Ok,
            .bytes = *bytes,
            .error = {},
        };
    });
}

BorrowedStateBytesResult ResidentPrefixCacheHandle::export_resident_recurrent_state_into(
    BorrowedLlamaContext* ctx, std::int32_t cache_seq_id,
    rust::Slice<std::uint8_t> output) noexcept {
    return guarded<BorrowedStateBytesResult>([&] {
        const auto written = cache_.export_resident_recurrent_state_into(ctx, cache_seq_id,
                                                                         as_writable_bytes(output));
        if (!written) return state_failed<BorrowedStateBytesResult>(written.error());
        return BorrowedStateBytesResult{
            .status = StateStatus::Ok,
            .bytes = *written,
            .error = {},
        };
    });
}
} // namespace skippy::ffi

#endif // SKIPPY_SYS_CORE_ONLY
