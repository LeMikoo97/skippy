#include "tracing.h"

#include <gtest/gtest.h>

#include <array>
#include <atomic>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <ranges>
#include <string>
#include <string_view>
#include <thread>
#include <type_traits>
#include <unordered_set>
#include <utility>
#include <vector>

namespace {

using skippy::GpuCommandTimingRecord;
using skippy::GpuOpClass;
using skippy::kGpuCommandTimingAbiVersion;
using skippy::kGpuTimingRingCapacity;
using skippy::kMaxSpanTextBytes;
using skippy::kNativeSpanAbiVersion;
using skippy::kNativeSpanIdBit;
using skippy::kSpanRingCapacity;
using skippy::NativeSpanRecord;
using skippy::SpanId;
using skippy::SpanText;
using skippy::ThreadTraceScope;
using skippy::TraceCollector;
using skippy::TraceScopeArgs;
using skippy::TraceTag;
using skippy::TracingStatus;

// Type contract pins (TYPE-RULES.md §3.4).
static_assert(!std::is_default_constructible_v<SpanId>);
static_assert(!std::is_constructible_v<SpanId, std::uint64_t>);
static_assert(std::is_trivially_copyable_v<SpanId>);

static_assert(!std::is_default_constructible_v<TraceTag>);
static_assert(!std::is_constructible_v<TraceTag, std::uint64_t>);
static_assert(std::is_trivially_copyable_v<TraceTag>);

static_assert(!std::is_constructible_v<SpanText, std::string_view>);
static_assert(std::is_trivially_copyable_v<SpanText>);

static_assert(std::is_trivially_copyable_v<NativeSpanRecord>);
static_assert(std::is_trivially_copyable_v<GpuCommandTimingRecord>);

static_assert(!std::is_copy_constructible_v<TraceCollector>);
static_assert(!std::is_copy_assignable_v<TraceCollector>);
static_assert(!std::is_move_constructible_v<TraceCollector>);
static_assert(!std::is_move_assignable_v<TraceCollector>);
static_assert(std::is_nothrow_destructible_v<TraceCollector>);

static_assert(!std::is_copy_constructible_v<ThreadTraceScope>);
static_assert(!std::is_move_constructible_v<ThreadTraceScope>);

template <typename T>
concept AsViewOfLvalue = requires(const T& text) { text.as_view(); };
template <typename T>
concept AsViewOfTemporary = requires(T text) { std::move(text).as_view(); };
static_assert(AsViewOfLvalue<SpanText>);
static_assert(!AsViewOfTemporary<SpanText>);

TEST(TracingTypes, SpanIdSetsBitAndRejectsInvalidRawValues) {
    const SpanId zero_seq = SpanId::from_sequence(0);
    EXPECT_NE(zero_seq.raw(), 0U);
    EXPECT_NE(zero_seq.raw() & kNativeSpanIdBit, 0U);
    EXPECT_NE(zero_seq.raw(), kNativeSpanIdBit);
    EXPECT_EQ(SpanId::parse(zero_seq.raw()), zero_seq);

    const SpanId seq42 = SpanId::from_sequence(42);
    EXPECT_EQ(seq42.raw(), kNativeSpanIdBit | 42U);
    EXPECT_EQ(SpanId::parse(seq42.raw()), seq42);

    EXPECT_EQ(SpanId::parse(0), std::nullopt);
    EXPECT_EQ(SpanId::parse(1), std::nullopt);
    EXPECT_EQ(SpanId::parse(kNativeSpanIdBit), std::nullopt);
}

TEST(TracingTypes, TraceTagRejectsHighBitReservedForSpanIds) {
    EXPECT_TRUE(TraceTag::none().is_none());
    EXPECT_EQ(TraceTag::none().raw(), 0U);
    EXPECT_EQ(TraceTag::make(0), TraceTag::none());

    const auto valid = TraceTag::make(0x1234'5678ULL);
    ASSERT_TRUE(valid.has_value());
    EXPECT_EQ(valid->raw(), 0x1234'5678ULL);
    EXPECT_FALSE(valid->is_none());

    EXPECT_EQ(TraceTag::make(kNativeSpanIdBit), std::nullopt);
    EXPECT_EQ(TraceTag::make(kNativeSpanIdBit | 99ULL), std::nullopt);
}

TEST(TracingTypes, SpanTextEnforcesInlineCapacityAndTruncationFlag) {
    const SpanText empty = SpanText::empty();
    EXPECT_TRUE(empty.is_empty());
    EXPECT_FALSE(empty.truncated());
    EXPECT_EQ(empty.as_view(), "");

    const std::string exact(kMaxSpanTextBytes, 'a');
    const SpanText exact_text = SpanText::from_bytes(exact);
    EXPECT_FALSE(exact_text.truncated());
    EXPECT_EQ(exact_text.size(), kMaxSpanTextBytes);
    EXPECT_EQ(exact_text.as_view(), exact);

    const std::string over(kMaxSpanTextBytes + 17, 'b');
    const SpanText over_text = SpanText::from_bytes(over);
    EXPECT_TRUE(over_text.truncated());
    EXPECT_EQ(over_text.size(), kMaxSpanTextBytes);
    EXPECT_EQ(over_text.as_view(), std::string_view(over).substr(0, kMaxSpanTextBytes));
}

TEST(TracingTypes, GpuOpClassRoundTripsEveryKnownClassAndRejectsUnknown) {
    struct Case {
        GpuOpClass op_class;
        std::string_view name;
    };
    const std::array<Case, 6> cases{{
        {GpuOpClass::Other, "other"},
        {GpuOpClass::Attention, "attention"},
        {GpuOpClass::Matmul, "matmul"},
        {GpuOpClass::Recurrent, "recurrent"},
        {GpuOpClass::KvWrite, "kv_write"},
        {GpuOpClass::Mixed, "mixed"},
    }};
    for (const auto& entry : cases) {
        EXPECT_EQ(skippy::gpu_op_class_name(entry.op_class), entry.name);
        EXPECT_EQ(skippy::parse_gpu_op_class(entry.name), entry.op_class);
    }
    EXPECT_EQ(skippy::parse_gpu_op_class(""), std::nullopt);
    EXPECT_EQ(skippy::parse_gpu_op_class("unknown"), std::nullopt);
    EXPECT_EQ(skippy::parse_gpu_op_class("Attention"), std::nullopt);
}

TEST(TraceCollector, SpanRingHandlesOverflowAndPartialDrain) {
    TraceCollector collector;
    EXPECT_TRUE(collector.drain_spans().empty());

    for (const std::size_t idx : std::views::iota(std::size_t{0}, kSpanRingCapacity)) {
        const bool ok = collector.record_span(NativeSpanRecord{
            .abi_version = kNativeSpanAbiVersion,
            .id = collector.next_span_id(),
            .parent = 100,
            .name = SpanText::from_bytes("span.test"),
            .value = static_cast<std::int64_t>(idx), // bounded by: idx < 8192
        });
        ASSERT_TRUE(ok);
    }
    EXPECT_EQ(collector.dropped_spans(), 0U);

    EXPECT_FALSE(collector.record_span(NativeSpanRecord{
        .id = collector.next_span_id(),
        .name = SpanText::from_bytes("span.overflow"),
    }));
    EXPECT_EQ(collector.dropped_spans(), 1U);

    const auto batch = collector.drain_spans(10);
    ASSERT_EQ(batch.size(), 10U);
    EXPECT_EQ(batch.front().value, 0);
    EXPECT_EQ(batch.back().value, 9);

    for (const std::size_t idx : std::views::iota(std::size_t{0}, std::size_t{10})) {
        EXPECT_TRUE(collector.record_span(NativeSpanRecord{
            .id = collector.next_span_id(),
            .name = SpanText::from_bytes("span.refill"),
            .value = static_cast<std::int64_t>(kSpanRingCapacity + idx), // bounded by: < 8202
        }));
    }
    const auto rest = collector.drain_spans(kSpanRingCapacity);
    EXPECT_EQ(rest.size(), kSpanRingCapacity);
    EXPECT_EQ(rest.front().value, 10);
    EXPECT_EQ(rest.back().value, static_cast<std::int64_t>(kSpanRingCapacity + 9));
    EXPECT_TRUE(collector.drain_spans().empty());
}

TEST(TraceCollector, GpuTimingRingHandlesOverflowAndPartialDrain) {
    TraceCollector collector;
    EXPECT_TRUE(collector.drain_gpu_timings().empty());

    const auto tag = TraceTag::make(77).value_or(TraceTag::none());
    for (const std::size_t idx : std::views::iota(std::size_t{0}, kGpuTimingRingCapacity)) {
        const bool ok = collector.record_gpu_timing(GpuCommandTimingRecord{
            .abi_version = kGpuCommandTimingAbiVersion,
            .tag = tag,
            .backend_name = SpanText::from_bytes("MTL"),
            .command_index = static_cast<std::uint32_t>(idx), // bounded by: idx < 4096
            .op_class = GpuOpClass::Attention,
        });
        ASSERT_TRUE(ok);
    }
    EXPECT_EQ(collector.dropped_gpu_timings(), 0U);
    EXPECT_FALSE(collector.record_gpu_timing(GpuCommandTimingRecord{}));
    EXPECT_EQ(collector.dropped_gpu_timings(), 1U);

    const auto first = collector.drain_gpu_timings(5);
    ASSERT_EQ(first.size(), 5U);
    EXPECT_EQ(first.front().tag, tag);
    EXPECT_EQ(first.front().backend_name.as_view(), "MTL");
    EXPECT_EQ(first.front().op_class, GpuOpClass::Attention);
    EXPECT_EQ(first.back().command_index, 4U);

    const auto remaining = collector.drain_gpu_timings(kGpuTimingRingCapacity);
    EXPECT_EQ(remaining.size(), kGpuTimingRingCapacity - 5U);
    EXPECT_TRUE(collector.drain_gpu_timings().empty());
}

TEST(TraceCollector, ThreadTraceScopeNestsParentsAndRestoresTag) {
    TraceCollector collector;
    const TraceTag prev =
        skippy::swap_thread_trace_tag(TraceTag::make(555).value_or(TraceTag::none()));
    EXPECT_EQ(skippy::current_thread_trace_tag().raw(), 555U);
    EXPECT_EQ(skippy::current_trace_parent(), 555U);

    {
        ThreadTraceScope outer{collector, TraceScopeArgs{
                                              .name = "outer",
                                              .detail = "root-detail",
                                              .value_name = "items",
                                              .value = 3,
                                          }};
        const std::uint64_t outer_id = skippy::current_thread_span_raw();
        EXPECT_NE(outer_id & kNativeSpanIdBit, 0U);
        EXPECT_EQ(skippy::current_trace_parent(), outer_id);

        {
            ThreadTraceScope inner{collector, "inner"};
            inner.set_detail("inner-detail");
            inner.set_value("bytes", 64);
            EXPECT_NE(skippy::current_thread_span_raw(), outer_id);
        }
        EXPECT_EQ(skippy::current_thread_span_raw(), outer_id);
    }

    EXPECT_EQ(skippy::current_thread_span_raw(), 0U);
    EXPECT_EQ(skippy::current_trace_parent(), 555U);
    skippy::swap_thread_trace_tag(prev);

    const auto spans = collector.drain_spans();
    ASSERT_EQ(spans.size(), 2U);
    EXPECT_EQ(spans[0].name.as_view(), "inner");
    EXPECT_EQ(spans[0].detail.as_view(), "inner-detail");
    EXPECT_EQ(spans[0].value_name.as_view(), "bytes");
    EXPECT_EQ(spans[0].value, 64);
    EXPECT_EQ(spans[0].parent, spans[1].id.raw());

    EXPECT_EQ(spans[1].name.as_view(), "outer");
    EXPECT_EQ(spans[1].detail.as_view(), "root-detail");
    EXPECT_EQ(spans[1].value_name.as_view(), "items");
    EXPECT_EQ(spans[1].value, 3);
    EXPECT_EQ(spans[1].parent, 555U);
}

TEST(TraceCollector, ConcurrentProducersAndConsumersPreserveAllRecordsLockFree) {
    TraceCollector collector;
    constexpr std::size_t kProducers = 4;
    constexpr std::size_t kConsumers = 2;
    constexpr std::size_t kSpansPerProducer = 2500;
    constexpr std::size_t kTimingsPerProducer = 1200;

    std::atomic<bool> producers_done{false};
    std::atomic<std::size_t> total_spans_drained{0};
    std::atomic<std::size_t> total_timings_drained{0};
    std::array<std::vector<std::uint64_t>, kConsumers> seen_ids;

    std::vector<std::thread> consumers;
    consumers.reserve(kConsumers);
    for (const std::size_t cid : std::views::iota(std::size_t{0}, kConsumers)) {
        consumers.emplace_back([&, cid] {
            // NOLINTNEXTLINE(skippy-no-raw-loops): lock-free consumer drain until producers finish
            while (!producers_done.load(std::memory_order_acquire)) {
                for (const auto& span : collector.drain_spans(64)) {
                    EXPECT_TRUE(SpanId::parse(span.id.raw()).has_value());
                    EXPECT_EQ(span.name.as_view(), "worker.span");
                    seen_ids[cid].push_back(span.id.raw());
                    total_spans_drained.fetch_add(1, std::memory_order_relaxed);
                }
                for (const auto& timing : collector.drain_gpu_timings(64)) {
                    EXPECT_EQ(timing.backend_name.as_view(), "MTL");
                    total_timings_drained.fetch_add(1, std::memory_order_relaxed);
                }
                std::this_thread::yield();
            }
            for (const auto& span : collector.drain_spans(kSpanRingCapacity)) {
                seen_ids[cid].push_back(span.id.raw());
                total_spans_drained.fetch_add(1, std::memory_order_relaxed);
            }
            const auto tail_timings = collector.drain_gpu_timings(kGpuTimingRingCapacity);
            total_timings_drained.fetch_add(tail_timings.size(), std::memory_order_relaxed);
        });
    }

    std::vector<std::thread> producers;
    producers.reserve(kProducers);
    for (const std::size_t pid : std::views::iota(std::size_t{0}, kProducers)) {
        producers.emplace_back([&, pid] {
            const auto tag = TraceTag::make(pid + 1).value_or(TraceTag::none());
            for (const std::size_t i : std::views::iota(std::size_t{0}, kSpansPerProducer)) {
                const SpanId id = collector.next_span_id();
                collector.record_span(NativeSpanRecord{
                    .id = id,
                    .parent = tag.raw(),
                    .name = SpanText::from_bytes("worker.span"),
                    .value = static_cast<std::int64_t>(i), // bounded by: i < 2500
                });
                if (i < kTimingsPerProducer) {
                    collector.record_gpu_timing(GpuCommandTimingRecord{
                        .tag = tag,
                        .backend_name = SpanText::from_bytes("MTL"),
                        .command_index = static_cast<std::uint32_t>(i), // bounded by: i < 1200
                        .op_class = GpuOpClass::Matmul,
                    });
                }
            }
        });
    }

    for (auto& producer : producers)
        producer.join();
    producers_done.store(true, std::memory_order_release);
    for (auto& consumer : consumers)
        consumer.join();

    // Drain anything left after consumers exited.
    const auto leftover_spans = collector.drain_spans(kSpanRingCapacity);
    const auto leftover_timings = collector.drain_gpu_timings(kGpuTimingRingCapacity);
    const std::size_t spans_seen = total_spans_drained.load() + leftover_spans.size();
    const std::size_t timings_seen = total_timings_drained.load() + leftover_timings.size();

    EXPECT_EQ(spans_seen + collector.dropped_spans(), kProducers * kSpansPerProducer);
    EXPECT_EQ(timings_seen + collector.dropped_gpu_timings(), kProducers * kTimingsPerProducer);

    std::unordered_set<std::uint64_t> unique_ids;
    unique_ids.reserve(spans_seen);
    for (const auto& ids : seen_ids) {
        for (const std::uint64_t id : ids)
            unique_ids.insert(id);
    }
    for (const auto& span : leftover_spans)
        unique_ids.insert(span.id.raw());
    EXPECT_EQ(unique_ids.size(), spans_seen);
}

} // namespace
