#pragma once

// Pure C++23 trace collection: strongly-typed span IDs, caller tags, bounded
// span text, lock-free bounded rings for native spans and GPU command timings,
// and thread-local scope/tag tracking.
//
// Ownership:
//   TraceCollector    is a copy-deleted, move-deleted owner holding lock-free
//                     bounded rings (heap-allocated fixed arrays so the handle
//                     stays small and stack-safe); borrows nothing.
//   ThreadTraceScope  scoped RAII guard over the calling thread's active span.
//   SpanText::as_view borrows the SpanText (`&`-qualified, `&&` deleted).
//
// Threading:
//   TraceCollector is a copy-deleted, move-deleted owner holding lock-free
//   bounded rings; *thread-safe; lock-free record capture* (safe for concurrent
//   producers and consumers across threads; `Send + Sync` in Rust).
//
// Nothing here depends on llama.cpp.

#include "skippy/poison.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <ranges>
#include <string_view>
#include <type_traits>
#include <vector>

namespace skippy {

inline constexpr std::uint64_t kNativeSpanIdBit = std::uint64_t{1} << 63U;
inline constexpr std::uint32_t kNativeSpanAbiVersion = 1;
inline constexpr std::uint32_t kGpuCommandTimingAbiVersion = 1;
inline constexpr std::size_t kMaxSpanTextBytes = 128;
inline constexpr std::size_t kSpanRingCapacity = 8192;
inline constexpr std::size_t kGpuTimingRingCapacity = 4096;

enum class GpuOpClass : std::uint8_t {
    Other = 0,
    Attention = 1,
    Matmul = 2,
    Recurrent = 3,
    KvWrite = 4,
    Mixed = 5,
};

[[nodiscard]] constexpr std::optional<GpuOpClass>
parse_gpu_op_class(std::string_view name) noexcept {
    if (name == "other") return GpuOpClass::Other;
    if (name == "attention") return GpuOpClass::Attention;
    if (name == "matmul") return GpuOpClass::Matmul;
    if (name == "recurrent") return GpuOpClass::Recurrent;
    if (name == "kv_write") return GpuOpClass::KvWrite;
    if (name == "mixed") return GpuOpClass::Mixed;
    return std::nullopt;
}

[[nodiscard]] constexpr std::string_view gpu_op_class_name(GpuOpClass op_class) noexcept {
    switch (op_class) {
    case GpuOpClass::Other: return "other";
    case GpuOpClass::Attention: return "attention";
    case GpuOpClass::Matmul: return "matmul";
    case GpuOpClass::Recurrent: return "recurrent";
    case GpuOpClass::KvWrite: return "kv_write";
    case GpuOpClass::Mixed: return "mixed";
    }
    return "mixed";
}

enum class TracingStatus : std::uint8_t {
    Ok = 0,
    InvalidTag = 1,
    Unsupported = 2,
    OutOfMemory = 3,
    Internal = 4,
};

/// Process-unique, nonzero native span identifier with `kNativeSpanIdBit` set.
class SpanId {
public:
    [[nodiscard]] static constexpr SpanId from_sequence(std::uint64_t seq) noexcept {
        const std::uint64_t low = seq & ~kNativeSpanIdBit;
        return SpanId{(low != 0 ? low : std::uint64_t{1}) | kNativeSpanIdBit};
    }

    [[nodiscard]] static constexpr std::optional<SpanId> parse(std::uint64_t raw) noexcept {
        if ((raw & kNativeSpanIdBit) == 0 || raw == kNativeSpanIdBit) return std::nullopt;
        return SpanId{raw};
    }

    [[nodiscard]] constexpr std::uint64_t raw() const noexcept { return raw_; }

    [[nodiscard]] friend constexpr bool operator==(SpanId, SpanId) noexcept = default;

private:
    explicit constexpr SpanId(std::uint64_t raw) noexcept : raw_(raw) {}
    std::uint64_t raw_;
};

static_assert(!std::is_default_constructible_v<SpanId>);
static_assert(!std::is_constructible_v<SpanId, std::uint64_t>);
static_assert(std::is_trivially_copyable_v<SpanId>);

/// Caller-supplied trace correlation tag; top bit (`kNativeSpanIdBit`) is always clear.
class TraceTag {
public:
    [[nodiscard]] static constexpr TraceTag none() noexcept { return TraceTag{0}; }

    [[nodiscard]] static constexpr std::optional<TraceTag> make(std::uint64_t raw) noexcept {
        if ((raw & kNativeSpanIdBit) != 0) return std::nullopt;
        return TraceTag{raw};
    }

    [[nodiscard]] constexpr std::uint64_t raw() const noexcept { return raw_; }
    [[nodiscard]] constexpr bool is_none() const noexcept { return raw_ == 0; }

    [[nodiscard]] friend constexpr bool operator==(TraceTag, TraceTag) noexcept = default;

private:
    explicit constexpr TraceTag(std::uint64_t raw) noexcept : raw_(raw) {}
    std::uint64_t raw_;
};

static_assert(!std::is_default_constructible_v<TraceTag>);
static_assert(!std::is_constructible_v<TraceTag, std::uint64_t>);
static_assert(std::is_trivially_copyable_v<TraceTag>);

/// Fixed-capacity inline UTF-8/byte span text safe for lock-free ring transport.
class SpanText {
public:
    [[nodiscard]] static constexpr SpanText empty() noexcept { return SpanText{}; }

    [[nodiscard]] static constexpr SpanText from_bytes(std::string_view text) noexcept {
        SpanText out{};
        const std::size_t copied = std::min(text.size(), kMaxSpanTextBytes);
        if (copied > 0) std::copy_n(text.begin(), copied, out.bytes_.begin());
        out.len_ = static_cast<std::uint16_t>(copied); // bounded by: copied <= kMaxSpanTextBytes
        out.truncated_ = text.size() > kMaxSpanTextBytes;
        return out;
    }

    /// View into `bytes_`.
    [[nodiscard]] constexpr std::string_view as_view() const& noexcept {
        return std::string_view{bytes_.data(), std::min<std::size_t>(len_, bytes_.size())};
    }
    [[nodiscard]] std::string_view
    as_view() const&& SKIPPY_DELETE("SpanText::as_view borrows the SpanText; name the owner first");

    [[nodiscard]] constexpr std::size_t size() const noexcept {
        return std::min<std::size_t>(len_, bytes_.size());
    }
    [[nodiscard]] constexpr bool is_empty() const noexcept { return len_ == 0; }
    [[nodiscard]] constexpr bool truncated() const noexcept { return truncated_; }

private:
    constexpr SpanText() noexcept = default;

    std::array<char, kMaxSpanTextBytes> bytes_{};
    std::uint16_t len_{0};
    bool truncated_{false};
};

static_assert(!std::is_constructible_v<SpanText, std::string_view>);
static_assert(std::is_trivially_copyable_v<SpanText>);

struct SpanTimestamps {
    std::int64_t start_unix_ns = 0;
    std::int64_t end_unix_ns = 0;
};

struct GpuCommandTimingTimestamps {
    std::int64_t encode_start_unix_ns = 0;
    std::int64_t encode_end_unix_ns = 0;
    std::int64_t execute_start_unix_ns = 0;
    std::int64_t execute_end_unix_ns = 0;
};

struct NativeSpanRecord {
    std::uint32_t abi_version = kNativeSpanAbiVersion;
    SpanId id = SpanId::from_sequence(1);
    std::uint64_t parent = 0;
    SpanText name = SpanText::empty();
    SpanText detail = SpanText::empty();
    SpanTimestamps timestamps{};
    SpanText value_name = SpanText::empty();
    std::int64_t value = 0;
};

static_assert(std::is_trivially_copyable_v<NativeSpanRecord>);

struct GpuCommandTimingRecord {
    std::uint32_t abi_version = kGpuCommandTimingAbiVersion;
    TraceTag tag = TraceTag::none();
    SpanText backend_name = SpanText::empty();
    std::uint32_t context_id = 0;
    std::uint32_t compute_index = 0;
    std::uint32_t command_index = 0;
    std::uint32_t command_count = 0;
    std::uint32_t node_count = 0;
    std::int32_t status = 0;
    GpuCommandTimingTimestamps timestamps{};
    GpuOpClass op_class = GpuOpClass::Other;
    std::int32_t layer = -1;
    bool split_by_class = false;
    std::uint32_t attention_kv_cells = 0;
    std::uint32_t attention_queries = 0;
    std::uint32_t attention_row_list_nodes = 0;
    std::uint32_t attention_flash_nodes = 0;
    std::uint32_t attention_nodes = 0;
    std::uint32_t matmul_nodes = 0;
    std::uint32_t recurrent_nodes = 0;
    std::uint32_t kv_write_nodes = 0;
    std::uint32_t other_nodes = 0;
    std::uint64_t attention_bytes = 0;
    std::uint64_t matmul_bytes = 0;
    std::uint64_t recurrent_bytes = 0;
    std::uint64_t kv_write_bytes = 0;
    std::uint64_t other_bytes = 0;
    std::uint32_t recurrent_states = 0;
    std::uint32_t recurrent_states_carried = 0;
};

static_assert(std::is_trivially_copyable_v<GpuCommandTimingRecord>);

namespace detail {

/// Lock-free Vyukov bounded MPMC ring buffer over trivially copyable records.
template <typename T, std::size_t Capacity>
    requires(std::has_single_bit(Capacity) && std::is_trivially_copyable_v<T>)
class BoundedMpmcRing {
public:
    BoundedMpmcRing() : cells_(std::make_unique<std::array<Cell, Capacity>>()) {
        for (const std::size_t idx : std::views::iota(std::size_t{0}, Capacity)) {
            (*cells_)[idx].sequence.store(idx, std::memory_order_relaxed);
        }
    }

    BoundedMpmcRing(const BoundedMpmcRing&) = delete;
    BoundedMpmcRing& operator=(const BoundedMpmcRing&) = delete;
    BoundedMpmcRing(BoundedMpmcRing&&) = delete;
    BoundedMpmcRing& operator=(BoundedMpmcRing&&) = delete;
    ~BoundedMpmcRing() = default;

    [[nodiscard]] bool try_enqueue(const T& item) noexcept {
        constexpr std::size_t kHalfRange = std::size_t{1} << ((sizeof(std::size_t) * 8U) - 1U);
        std::size_t pos = enqueue_pos_.load(std::memory_order_relaxed);
        // NOLINTNEXTLINE(skippy-no-raw-loops): lock-free Vyukov MPMC CAS retry loop
        for (;;) {
            Cell& cell = (*cells_)[pos & kMask];
            const std::size_t seq = cell.sequence.load(std::memory_order_acquire);
            if (seq == pos) {
                if (enqueue_pos_.compare_exchange_weak(pos, pos + 1, std::memory_order_relaxed)) {
                    cell.data = item;
                    cell.sequence.store(pos + 1, std::memory_order_release);
                    return true;
                }
            } else if ((seq - pos) >= kHalfRange) {
                return false;
            } else {
                pos = enqueue_pos_.load(std::memory_order_relaxed);
            }
        }
    }

    [[nodiscard]] bool try_dequeue(T& out) noexcept {
        constexpr std::size_t kHalfRange = std::size_t{1} << ((sizeof(std::size_t) * 8U) - 1U);
        std::size_t pos = dequeue_pos_.load(std::memory_order_relaxed);
        // NOLINTNEXTLINE(skippy-no-raw-loops): lock-free Vyukov MPMC CAS retry loop
        for (;;) {
            Cell& cell = (*cells_)[pos & kMask];
            const std::size_t seq = cell.sequence.load(std::memory_order_acquire);
            const std::size_t target = pos + 1;
            if (seq == target) {
                if (dequeue_pos_.compare_exchange_weak(pos, pos + 1, std::memory_order_relaxed)) {
                    out = cell.data;
                    cell.sequence.store(pos + Capacity, std::memory_order_release);
                    return true;
                }
            } else if ((seq - target) >= kHalfRange) {
                return false;
            } else {
                pos = dequeue_pos_.load(std::memory_order_relaxed);
            }
        }
    }

    [[nodiscard]] std::size_t approximate_size() const noexcept {
        const std::size_t enq = enqueue_pos_.load(std::memory_order_relaxed);
        const std::size_t deq = dequeue_pos_.load(std::memory_order_relaxed);
        const std::size_t diff = enq - deq;
        return diff <= Capacity ? diff : Capacity;
    }

private:
    static constexpr std::size_t kMask = Capacity - 1;

    struct alignas(64) Cell {
        std::atomic<std::size_t> sequence{0};
        T data{};
    };

    std::unique_ptr<std::array<Cell, Capacity>> cells_;
    alignas(64) std::atomic<std::size_t> enqueue_pos_{0};
    alignas(64) std::atomic<std::size_t> dequeue_pos_{0};
};

} // namespace detail

/// Lock-free bounded collector for native spans and GPU command timings.
/// Copy-deleted and move-deleted; *thread-safe; lock-free record capture*.
class TraceCollector {
public:
    TraceCollector() = default;
    ~TraceCollector() = default;

    TraceCollector(const TraceCollector&) = delete;
    TraceCollector& operator=(const TraceCollector&) = delete;
    TraceCollector(TraceCollector&&) = delete;
    TraceCollector& operator=(TraceCollector&&) = delete;

    [[nodiscard]] SpanId next_span_id() noexcept;
    bool record_span(const NativeSpanRecord& record) noexcept;
    bool record_gpu_timing(const GpuCommandTimingRecord& record) noexcept;

    [[nodiscard]] std::vector<NativeSpanRecord>
    drain_spans(std::size_t max_records = kSpanRingCapacity);
    [[nodiscard]] std::vector<GpuCommandTimingRecord>
    drain_gpu_timings(std::size_t max_records = kGpuTimingRingCapacity);

    [[nodiscard]] std::uint64_t dropped_spans() const noexcept {
        return dropped_spans_.load(std::memory_order_relaxed);
    }
    [[nodiscard]] std::uint64_t dropped_gpu_timings() const noexcept {
        return dropped_gpu_timings_.load(std::memory_order_relaxed);
    }

private:
    detail::BoundedMpmcRing<NativeSpanRecord, kSpanRingCapacity> span_ring_;
    detail::BoundedMpmcRing<GpuCommandTimingRecord, kGpuTimingRingCapacity> gpu_timing_ring_;
    std::atomic<std::uint64_t> next_span_seq_{0};
    std::atomic<std::uint64_t> dropped_spans_{0};
    std::atomic<std::uint64_t> dropped_gpu_timings_{0};
};

static_assert(!std::is_copy_constructible_v<TraceCollector>);
static_assert(!std::is_copy_assignable_v<TraceCollector>);
static_assert(!std::is_move_constructible_v<TraceCollector>);
static_assert(!std::is_move_assignable_v<TraceCollector>);
static_assert(std::is_nothrow_destructible_v<TraceCollector>);

[[nodiscard]] std::int64_t unix_now_ns() noexcept;

/// Sets the calling thread's trace tag and returns the previous tag.
TraceTag swap_thread_trace_tag(TraceTag tag) noexcept;
[[nodiscard]] TraceTag current_thread_trace_tag() noexcept;
/// Returns the active span id on this thread if one is open, else `0`.
[[nodiscard]] std::uint64_t current_thread_span_raw() noexcept;
/// Returns the active span id when one is open on this thread, else the thread's trace tag.
[[nodiscard]] std::uint64_t current_trace_parent() noexcept;

struct TraceScopeArgs {
    std::string_view name;
    std::string_view detail;
    std::string_view value_name;
    std::int64_t value = 0;
};

/// Scoped RAII guard pushing a thread-local span onto `collector` on exit.
class ThreadTraceScope {
public:
    ThreadTraceScope(TraceCollector& collector, std::string_view name) noexcept;
    ThreadTraceScope(TraceCollector& collector, TraceScopeArgs args) noexcept;
    ~ThreadTraceScope();

    ThreadTraceScope(const ThreadTraceScope&) = delete;
    ThreadTraceScope& operator=(const ThreadTraceScope&) = delete;
    ThreadTraceScope(ThreadTraceScope&&) = delete;
    ThreadTraceScope& operator=(ThreadTraceScope&&) = delete;

    void set_detail(std::string_view detail) noexcept;
    void set_value(std::string_view value_name, std::int64_t value) noexcept;
    void end() noexcept;

private:
    TraceCollector& collector_;
    SpanId id_;
    std::uint64_t previous_ = 0;
    std::uint64_t parent_ = 0;
    SpanText name_ = SpanText::empty();
    SpanText detail_ = SpanText::empty();
    SpanText value_name_ = SpanText::empty();
    std::int64_t value_ = 0;
    std::int64_t start_unix_ns_ = 0;
    bool active_ = true;
};

} // namespace skippy
