#include "tracing.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <ranges>
#include <string_view>
#include <utility>
#include <vector>

namespace skippy {
namespace {

// NOLINTNEXTLINE(skippy-no-process-wide-state): thread-local active span stack, per-thread only
thread_local std::uint64_t t_current_span = 0;
// NOLINTNEXTLINE(skippy-no-process-wide-state): thread-local caller trace tag, per-thread only
thread_local std::uint64_t t_trace_tag = 0;

template <typename Record, std::size_t Capacity>
std::vector<Record> drain_ring(detail::BoundedMpmcRing<Record, Capacity>& ring,
                               std::size_t max_records) {
    if (max_records == 0) return {};
    const std::size_t limit = std::min(max_records, Capacity);
    Record first{};
    if (!ring.try_dequeue(first)) return {};

    std::vector<Record> out;
    out.reserve(std::min(limit, std::max<std::size_t>(16, ring.approximate_size() + 1)));
    out.push_back(first);
    for ([[maybe_unused]] const std::size_t idx : std::views::iota(std::size_t{1}, limit)) {
        Record next{};
        if (!ring.try_dequeue(next)) break;
        out.push_back(next);
    }
    return out;
}

} // namespace

SpanId TraceCollector::next_span_id() noexcept {
    const std::uint64_t seq = next_span_seq_.fetch_add(1, std::memory_order_relaxed) + 1;
    return SpanId::from_sequence(seq);
}

bool TraceCollector::record_span(const NativeSpanRecord& record) noexcept {
    if (span_ring_.try_enqueue(record)) return true;
    dropped_spans_.fetch_add(1, std::memory_order_relaxed);
    return false;
}

bool TraceCollector::record_gpu_timing(const GpuCommandTimingRecord& record) noexcept {
    if (gpu_timing_ring_.try_enqueue(record)) return true;
    dropped_gpu_timings_.fetch_add(1, std::memory_order_relaxed);
    return false;
}

std::vector<NativeSpanRecord> TraceCollector::drain_spans(std::size_t max_records) {
    return drain_ring(span_ring_, max_records);
}

std::vector<GpuCommandTimingRecord> TraceCollector::drain_gpu_timings(std::size_t max_records) {
    return drain_ring(gpu_timing_ring_, max_records);
}

std::int64_t unix_now_ns() noexcept {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(
               std::chrono::system_clock::now().time_since_epoch())
        .count();
}

TraceTag swap_thread_trace_tag(TraceTag tag) noexcept {
    const std::uint64_t previous = std::exchange(t_trace_tag, tag.raw());
    return TraceTag::make(previous).value_or(TraceTag::none());
}

TraceTag current_thread_trace_tag() noexcept {
    return TraceTag::make(t_trace_tag).value_or(TraceTag::none());
}

std::uint64_t current_thread_span_raw() noexcept { return t_current_span; }

std::uint64_t current_trace_parent() noexcept {
    return t_current_span != 0 ? t_current_span : t_trace_tag;
}

ThreadTraceScope::ThreadTraceScope(TraceCollector& collector, std::string_view name) noexcept
    : ThreadTraceScope(collector,
                       TraceScopeArgs{.name = name, .detail = {}, .value_name = {}, .value = 0}) {}

ThreadTraceScope::ThreadTraceScope(TraceCollector& collector, TraceScopeArgs args) noexcept
    : collector_(collector), id_(collector.next_span_id()), previous_(t_current_span),
      parent_(current_trace_parent()), name_(SpanText::from_bytes(args.name)),
      detail_(SpanText::from_bytes(args.detail)),
      value_name_(SpanText::from_bytes(args.value_name)), value_(args.value),
      start_unix_ns_(unix_now_ns()) {
    t_current_span = id_.raw();
}

ThreadTraceScope::~ThreadTraceScope() { end(); }

void ThreadTraceScope::set_detail(std::string_view detail) noexcept {
    detail_ = SpanText::from_bytes(detail);
}

void ThreadTraceScope::set_value(std::string_view value_name, std::int64_t value) noexcept {
    value_name_ = SpanText::from_bytes(value_name);
    value_ = value;
}

void ThreadTraceScope::end() noexcept {
    if (!active_) return;
    active_ = false;
    const std::int64_t end_unix_ns = unix_now_ns();
    t_current_span = previous_;
    collector_.record_span(NativeSpanRecord{
        .abi_version = kNativeSpanAbiVersion,
        .id = id_,
        .parent = parent_,
        .name = name_,
        .detail = detail_,
        .timestamps = {.start_unix_ns = start_unix_ns_, .end_unix_ns = end_unix_ns},
        .value_name = value_name_,
        .value = value_,
    });
}

} // namespace skippy
