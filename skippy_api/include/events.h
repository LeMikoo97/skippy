#pragma once

// Pure C++23 runtime event bus: bounded lock-free MPMC ring buffer and
// lock-free reporter dispatch with synchronous quiescence on replace/clear.
//
// Ownership, top down:
//   EventDetail            a value: inline bounded UTF-8/byte detail (up to
//                          `kMaxEventDetailBytes`); `as_view()` borrows `this`
//   EventIds / EventProgress / EventNumericSummaries / EventDispatchSpec /
//   RuntimeEventRecord     trivially copyable values
//   RuntimeEventReporter   a value: validated non-null callback pointer plus
//                          opaque non-owning caller `user_data` context
//   RuntimeEventBus        copy-deleted, move-deleted owner of the bounded
//                          Vyukov MPMC ring and active reporter slot;
//                          ~RuntimeEventBus() quiesces any active reporter
//
// Threading: `RuntimeEventBus` is *not thread-affine; serialise calls*
// (TYPE-RULES.md §3.2) for lifecycle transitions (`set_reporter()`,
// `clear_reporter()`, and destruction). Its lock-free data-plane methods
// (`dispatch()`, `enqueue()`, `try_pop()`, `drain()`, `dropped_count()`, and
// `has_reporter()`) are `const` and safe for concurrent callers through a
// shared `const RuntimeEventBus&` (including concurrently with an
// owner-serialised lifecycle transition). Each non-re-entrant lifecycle
// transition waits on `in_flight_` until every active callback using the
// previous reporter has returned; a re-entrant `clear_reporter()` disables
// future admission immediately and returns `DeferredReentrant`, leaving full
// quiescence to the owner's outer `clear_reporter()` or `~RuntimeEventBus()`
// before freeing `user_data`.
//
// Zero mutexes, zero condition variables, zero dependency on llama.cpp.

#include "skippy/poison.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <optional>
#include <span>
#include <string_view>
#include <type_traits>
#include <utility>
#include <vector>

namespace skippy {

inline constexpr std::uint32_t kRuntimeEventAbiVersion = 1;
inline constexpr std::size_t kMaxEventDetailBytes = 256;
inline constexpr std::size_t kEventRingCapacity = 1024;

static_assert(kEventRingCapacity > 0 && (kEventRingCapacity & (kEventRingCapacity - 1)) == 0,
              "kEventRingCapacity must be a non-zero power of two");

enum class EventCategory : std::uint32_t {
    ModelOpen = 1,
    Backend = 2,
    Session = 3,
    Kv = 4,
    Warning = 5,
    Device = 6,
    Diagnostic = 7,
    Unload = 8,
};

enum class EventKind : std::uint32_t {
    ModelOpenStarted = 1,
    ModelOpenProgress = 2,
    BackendDeviceSelected = 3,
    ModelOpenFinished = 4,
    ModelOpenFailedHandled = 5,

    ModelLoadPhaseChanged = 100,
    ModelLoadMemoryAllocated = 101,
    ModelLoadTensorsOffloaded = 102,
    ModelLoadTokenizerReady = 103,
    ModelLoadAuxComponentReady = 104,

    KvInitialized = 200,
    KvPressureCrossed = 201,
    KvPressureCleared = 202,
    KvContextApproachingCapacity = 203,
    KvContextCapacityExhausted = 204,

    DeviceBackendInitialized = 300,
    DeviceReady = 301,
    DeviceDegraded = 302,
    DeviceUnavailable = 303,
    DeviceRecovered = 304,
    DeviceLost = 305,
    DeviceResourceAllocated = 306,
    DeviceOutOfMemory = 307,
    DeviceFallbackActivated = 308,

    DiagnosticWarningRaised = 400,
    DiagnosticWarningCleared = 401,
    DiagnosticRecoverableFailure = 402,
    DiagnosticFatalFailure = 403,
    DiagnosticInvariantViolation = 404,

    UnloadStarted = 500,
    UnloadCompleted = 501,
    UnloadFailed = 502,
    UnloadForced = 503,
    UnloadSessionDraining = 504,
};

enum class EventEmitterKind : std::uint32_t {
    Unknown = 0,
    OpenThread = 1,
    WorkerThread = 2,
};

enum class EventProgressUnit : std::uint32_t {
    None = 0,
    Bytes = 1,
    Items = 2,
    Tensors = 3,
    Steps = 4,
};

enum class EventFailureCode : std::uint32_t {
    None = 0,
    InvalidArgument = 1,
    IoError = 2,
    ModelError = 3,
    RuntimeError = 4,
    BackendError = 5,
    Cancelled = 6,
    InternalError = 7,
};

enum class EventBusError : std::uint8_t {
    InvalidReporter,
    ReentrancyForbidden,
};

enum class EnqueueError : std::uint8_t {
    RingFull,
};

enum class ReporterClearOutcome : std::uint8_t {
    Quiesced,
    DeferredReentrant,
};

[[nodiscard]] constexpr std::optional<EventCategory>
parse_event_category(std::uint32_t raw) noexcept {
    switch (raw) {
    case std::to_underlying(EventCategory::ModelOpen): return EventCategory::ModelOpen;
    case std::to_underlying(EventCategory::Backend): return EventCategory::Backend;
    case std::to_underlying(EventCategory::Session): return EventCategory::Session;
    case std::to_underlying(EventCategory::Kv): return EventCategory::Kv;
    case std::to_underlying(EventCategory::Warning): return EventCategory::Warning;
    case std::to_underlying(EventCategory::Device): return EventCategory::Device;
    case std::to_underlying(EventCategory::Diagnostic): return EventCategory::Diagnostic;
    case std::to_underlying(EventCategory::Unload): return EventCategory::Unload;
    default: return std::nullopt;
    }
}

[[nodiscard]] constexpr std::optional<EventKind> parse_event_kind(std::uint32_t raw) noexcept {
    switch (raw) {
    case std::to_underlying(EventKind::ModelOpenStarted): return EventKind::ModelOpenStarted;
    case std::to_underlying(EventKind::ModelOpenProgress): return EventKind::ModelOpenProgress;
    case std::to_underlying(EventKind::BackendDeviceSelected):
        return EventKind::BackendDeviceSelected;
    case std::to_underlying(EventKind::ModelOpenFinished): return EventKind::ModelOpenFinished;
    case std::to_underlying(EventKind::ModelOpenFailedHandled):
        return EventKind::ModelOpenFailedHandled;

    case std::to_underlying(EventKind::ModelLoadPhaseChanged):
        return EventKind::ModelLoadPhaseChanged;
    case std::to_underlying(EventKind::ModelLoadMemoryAllocated):
        return EventKind::ModelLoadMemoryAllocated;
    case std::to_underlying(EventKind::ModelLoadTensorsOffloaded):
        return EventKind::ModelLoadTensorsOffloaded;
    case std::to_underlying(EventKind::ModelLoadTokenizerReady):
        return EventKind::ModelLoadTokenizerReady;
    case std::to_underlying(EventKind::ModelLoadAuxComponentReady):
        return EventKind::ModelLoadAuxComponentReady;

    case std::to_underlying(EventKind::KvInitialized): return EventKind::KvInitialized;
    case std::to_underlying(EventKind::KvPressureCrossed): return EventKind::KvPressureCrossed;
    case std::to_underlying(EventKind::KvPressureCleared): return EventKind::KvPressureCleared;
    case std::to_underlying(EventKind::KvContextApproachingCapacity):
        return EventKind::KvContextApproachingCapacity;
    case std::to_underlying(EventKind::KvContextCapacityExhausted):
        return EventKind::KvContextCapacityExhausted;

    case std::to_underlying(EventKind::DeviceBackendInitialized):
        return EventKind::DeviceBackendInitialized;
    case std::to_underlying(EventKind::DeviceReady): return EventKind::DeviceReady;
    case std::to_underlying(EventKind::DeviceDegraded): return EventKind::DeviceDegraded;
    case std::to_underlying(EventKind::DeviceUnavailable): return EventKind::DeviceUnavailable;
    case std::to_underlying(EventKind::DeviceRecovered): return EventKind::DeviceRecovered;
    case std::to_underlying(EventKind::DeviceLost): return EventKind::DeviceLost;
    case std::to_underlying(EventKind::DeviceResourceAllocated):
        return EventKind::DeviceResourceAllocated;
    case std::to_underlying(EventKind::DeviceOutOfMemory): return EventKind::DeviceOutOfMemory;
    case std::to_underlying(EventKind::DeviceFallbackActivated):
        return EventKind::DeviceFallbackActivated;

    case std::to_underlying(EventKind::DiagnosticWarningRaised):
        return EventKind::DiagnosticWarningRaised;
    case std::to_underlying(EventKind::DiagnosticWarningCleared):
        return EventKind::DiagnosticWarningCleared;
    case std::to_underlying(EventKind::DiagnosticRecoverableFailure):
        return EventKind::DiagnosticRecoverableFailure;
    case std::to_underlying(EventKind::DiagnosticFatalFailure):
        return EventKind::DiagnosticFatalFailure;
    case std::to_underlying(EventKind::DiagnosticInvariantViolation):
        return EventKind::DiagnosticInvariantViolation;

    case std::to_underlying(EventKind::UnloadStarted): return EventKind::UnloadStarted;
    case std::to_underlying(EventKind::UnloadCompleted): return EventKind::UnloadCompleted;
    case std::to_underlying(EventKind::UnloadFailed): return EventKind::UnloadFailed;
    case std::to_underlying(EventKind::UnloadForced): return EventKind::UnloadForced;
    case std::to_underlying(EventKind::UnloadSessionDraining):
        return EventKind::UnloadSessionDraining;
    default: return std::nullopt;
    }
}

[[nodiscard]] constexpr std::optional<EventEmitterKind>
parse_event_emitter_kind(std::uint32_t raw) noexcept {
    switch (raw) {
    case std::to_underlying(EventEmitterKind::Unknown): return EventEmitterKind::Unknown;
    case std::to_underlying(EventEmitterKind::OpenThread): return EventEmitterKind::OpenThread;
    case std::to_underlying(EventEmitterKind::WorkerThread): return EventEmitterKind::WorkerThread;
    default: return std::nullopt;
    }
}

[[nodiscard]] constexpr std::optional<EventProgressUnit>
parse_event_progress_unit(std::uint32_t raw) noexcept {
    switch (raw) {
    case std::to_underlying(EventProgressUnit::None): return EventProgressUnit::None;
    case std::to_underlying(EventProgressUnit::Bytes): return EventProgressUnit::Bytes;
    case std::to_underlying(EventProgressUnit::Items): return EventProgressUnit::Items;
    case std::to_underlying(EventProgressUnit::Tensors): return EventProgressUnit::Tensors;
    case std::to_underlying(EventProgressUnit::Steps): return EventProgressUnit::Steps;
    default: return std::nullopt;
    }
}

[[nodiscard]] constexpr std::optional<EventFailureCode>
parse_event_failure_code(std::uint32_t raw) noexcept {
    switch (raw) {
    case std::to_underlying(EventFailureCode::None): return EventFailureCode::None;
    case std::to_underlying(EventFailureCode::InvalidArgument):
        return EventFailureCode::InvalidArgument;
    case std::to_underlying(EventFailureCode::IoError): return EventFailureCode::IoError;
    case std::to_underlying(EventFailureCode::ModelError): return EventFailureCode::ModelError;
    case std::to_underlying(EventFailureCode::RuntimeError): return EventFailureCode::RuntimeError;
    case std::to_underlying(EventFailureCode::BackendError): return EventFailureCode::BackendError;
    case std::to_underlying(EventFailureCode::Cancelled): return EventFailureCode::Cancelled;
    case std::to_underlying(EventFailureCode::InternalError):
        return EventFailureCode::InternalError;
    default: return std::nullopt;
    }
}

/// Inline fixed-capacity detail buffer attached to runtime event records.
/// Copies at most `kMaxEventDetailBytes` bytes and records truncation explicitly.
class EventDetail {
public:
    [[nodiscard]] static constexpr EventDetail empty() noexcept { return EventDetail{}; }

    [[nodiscard]] static constexpr EventDetail from_bytes(std::string_view bytes) noexcept {
        EventDetail detail{};
        const std::size_t copied = std::min(bytes.size(), kMaxEventDetailBytes);
        std::ranges::copy(std::span<const char>{bytes}.first(copied), detail.bytes_.begin());
        detail.len_ = static_cast<std::uint16_t>(copied); // bounded by: copied <= 256
        detail.truncated_ = bytes.size() > kMaxEventDetailBytes;
        return detail;
    }

    /// View into `bytes_`.
    [[nodiscard]] constexpr std::string_view as_view() const& noexcept {
        return std::string_view{bytes_.data(), size()};
    }
    [[nodiscard]] std::string_view as_view() const&& SKIPPY_DELETE(
        "a temporary cannot hand out the event detail it borrows; name the detail first");

    [[nodiscard]] constexpr bool truncated() const noexcept { return truncated_; }

    [[nodiscard]] constexpr std::size_t size() const noexcept {
        return std::min<std::size_t>(len_, kMaxEventDetailBytes);
    }

    friend constexpr bool operator==(const EventDetail& lhs, const EventDetail& rhs) noexcept {
        return lhs.truncated_ == rhs.truncated_ && lhs.as_view() == rhs.as_view();
    }

private:
    constexpr EventDetail() noexcept = default;

    std::array<char, kMaxEventDetailBytes> bytes_{};
    std::uint16_t len_{0};
    bool truncated_{false};
};

static_assert(!std::is_default_constructible_v<EventDetail>);
static_assert(!std::is_constructible_v<EventDetail, std::string_view>);
static_assert(std::is_trivially_copyable_v<EventDetail>);

struct EventIds {
    std::uint64_t model_id = 0;
    std::uint64_t stage_id = 0;
    std::uint64_t session_id = 0;

    friend constexpr bool operator==(const EventIds&, const EventIds&) = default;
};
static_assert(std::is_trivially_copyable_v<EventIds>);

struct EventProgress {
    std::uint64_t current = 0;
    std::uint64_t total = 0;
    EventProgressUnit unit = EventProgressUnit::None;

    friend constexpr bool operator==(const EventProgress&, const EventProgress&) = default;
};
static_assert(std::is_trivially_copyable_v<EventProgress>);

struct EventNumericSummaries {
    std::uint64_t s0 = 0;
    std::uint64_t s1 = 0;
    std::uint64_t s2 = 0;
    std::uint64_t s3 = 0;

    friend constexpr bool operator==(const EventNumericSummaries&,
                                     const EventNumericSummaries&) = default;
};
static_assert(std::is_trivially_copyable_v<EventNumericSummaries>);

struct EventDispatchSpec {
    EventCategory category;
    EventKind kind;
    EventEmitterKind emitter = EventEmitterKind::WorkerThread;
    EventIds ids{};
    EventProgress progress{};
    EventFailureCode failure_code = EventFailureCode::None;
    std::int32_t status = 0;
    EventDetail detail{EventDetail::empty()};
    EventNumericSummaries summaries{};
};
static_assert(std::is_trivially_copyable_v<EventDispatchSpec>);

struct RuntimeEventRecord {
    std::uint32_t abi_version = kRuntimeEventAbiVersion;
    EventCategory category = EventCategory::ModelOpen;
    EventKind kind = EventKind::ModelOpenStarted;
    EventEmitterKind emitter = EventEmitterKind::WorkerThread;
    std::uint64_t sequence = 0;
    std::uint64_t timestamp_mono_ns = 0;
    EventIds ids{};
    EventProgress progress{};
    EventFailureCode failure_code = EventFailureCode::None;
    std::int32_t status = 0;
    EventDetail detail{EventDetail::empty()};
    EventNumericSummaries summaries{};

    friend constexpr bool operator==(const RuntimeEventRecord&,
                                     const RuntimeEventRecord&) = default;
};
static_assert(std::is_trivially_copyable_v<RuntimeEventRecord>);

/// Validated callback + opaque non-owning caller context for `RuntimeEventBus`.
class RuntimeEventReporter {
public:
    // NOLINTBEGIN(skippy-no-raw-pointer): opaque non-owning caller context pointer for C-style CallbackFn
    using CallbackFn = void (*)(const RuntimeEventRecord&, void*) noexcept;

    [[nodiscard]] static std::expected<RuntimeEventReporter, EventBusError>
    make(CallbackFn callback, void* user_data) noexcept;

    [[nodiscard]] constexpr CallbackFn callback() const noexcept { return callback_; }

    [[nodiscard]] constexpr void* user_data() const noexcept { return user_data_; }

private:
    constexpr RuntimeEventReporter(CallbackFn callback, void* user_data) noexcept
        : callback_(callback), user_data_(user_data) {}

    CallbackFn callback_;
    void* user_data_;
    // NOLINTEND(skippy-no-raw-pointer)
};

static_assert(!std::is_default_constructible_v<RuntimeEventReporter>);
static_assert(
    !std::is_constructible_v<RuntimeEventReporter, RuntimeEventReporter::CallbackFn, void*>);
static_assert(std::is_trivially_copyable_v<RuntimeEventReporter>);

/// Lock-free data-plane runtime event bus with owner-serialised reporter
/// quiescence and a bounded Vyukov MPMC ring fallback/capture buffer.
class RuntimeEventBus {
public:
    RuntimeEventBus() noexcept;
    ~RuntimeEventBus() noexcept;

    RuntimeEventBus(const RuntimeEventBus&) = delete;
    RuntimeEventBus& operator=(const RuntimeEventBus&) = delete;
    RuntimeEventBus(RuntimeEventBus&&) = delete;
    RuntimeEventBus& operator=(RuntimeEventBus&&) = delete;

    /// Installs or replaces the active reporter, waiting until every in-flight
    /// callback using the previous reporter has returned (caller serialises
    /// against concurrent lifecycle calls). Returns `ReentrancyForbidden` if
    /// called from within an active callback on this bus.
    [[nodiscard]] std::expected<void, EventBusError>
    set_reporter(RuntimeEventReporter reporter) noexcept;

    /// Disables callback admission and waits until every in-flight callback has
    /// returned (caller serialises against concurrent lifecycle calls),
    /// returning `Quiesced` once `user_data` is safe to free. When called
    /// re-entrantly from within an active callback on this bus, disables future
    /// admission immediately without blocking and returns `DeferredReentrant`;
    /// the owner must still complete an outer `clear_reporter()` (returning
    /// `Quiesced`) or destroy the bus before freeing `user_data`.
    [[nodiscard]] ReporterClearOutcome clear_reporter() noexcept;

    [[nodiscard]] bool has_reporter() const noexcept;

    /// Dispatches `spec` to the active reporter if admitted, otherwise pushes
    /// the built record into the bounded lock-free MPMC ring.
    void dispatch(const EventDispatchSpec& spec) const noexcept;

    /// Pushes a built record for `spec` directly into the bounded MPMC ring,
    /// returning `EnqueueError::RingFull` (and incrementing `dropped_count()`) if
    /// the ring is full.
    [[nodiscard]] std::expected<void, EnqueueError>
    enqueue(const EventDispatchSpec& spec) const noexcept;

    [[nodiscard]] std::optional<RuntimeEventRecord> try_pop() const noexcept;
    [[nodiscard]] std::size_t drain(std::span<RuntimeEventRecord> out) const noexcept;
    [[nodiscard]] std::vector<RuntimeEventRecord> drain(std::size_t max_count) const;

    [[nodiscard]] std::uint64_t dropped_count() const noexcept;

    [[nodiscard]] static constexpr std::size_t ring_capacity() noexcept {
        return kEventRingCapacity;
    }

private:
    struct alignas(64) RingSlot {
        RingSlot() noexcept = default;
        std::atomic<std::size_t> seq{0};
        RuntimeEventRecord record;
    };

    [[nodiscard]] RuntimeEventRecord make_record(const EventDispatchSpec& spec) const noexcept;
    [[nodiscard]] std::expected<void, EnqueueError>
    try_enqueue_ring(const RuntimeEventRecord& record) const noexcept;
    void quiesce() noexcept;

    alignas(64) mutable std::array<RingSlot, kEventRingCapacity> slots_;
    alignas(64) mutable std::atomic<std::size_t> enqueue_pos_{0};
    alignas(64) mutable std::atomic<std::size_t> dequeue_pos_{0};
    alignas(64) mutable std::atomic<std::uint64_t> dropped_{0};
    alignas(64) mutable std::atomic<std::uint64_t> next_sequence_{1};

    alignas(64) std::atomic<bool> admitting_{false};
    mutable std::atomic<std::size_t> in_flight_{0};
    RuntimeEventReporter::CallbackFn callback_ = nullptr;
    // NOLINTNEXTLINE(skippy-no-raw-pointer): opaque caller context pointer guarded by admitting_/in_flight_ quiescence
    void* user_data_ = nullptr;
};

static_assert(!std::is_copy_constructible_v<RuntimeEventBus>);
static_assert(!std::is_copy_assignable_v<RuntimeEventBus>);
static_assert(!std::is_move_constructible_v<RuntimeEventBus>);
static_assert(!std::is_move_assignable_v<RuntimeEventBus>);
static_assert(std::is_nothrow_destructible_v<RuntimeEventBus>);

} // namespace skippy
