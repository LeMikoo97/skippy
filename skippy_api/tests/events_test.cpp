#include "events.h"

#include <gtest/gtest.h>

#include <array>
#include <atomic>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <numeric>
#include <ranges>
#include <string>
#include <string_view>
#include <thread>
#include <type_traits>
#include <utility>
#include <vector>

namespace {

using skippy::EnqueueError;
using skippy::EventBusError;
using skippy::EventCategory;
using skippy::EventDetail;
using skippy::EventDispatchSpec;
using skippy::EventEmitterKind;
using skippy::EventFailureCode;
using skippy::EventIds;
using skippy::EventKind;
using skippy::EventNumericSummaries;
using skippy::EventProgress;
using skippy::EventProgressUnit;
using skippy::kEventRingCapacity;
using skippy::kMaxEventDetailBytes;
using skippy::kRuntimeEventAbiVersion;
using skippy::parse_event_category;
using skippy::parse_event_emitter_kind;
using skippy::parse_event_failure_code;
using skippy::parse_event_kind;
using skippy::parse_event_progress_unit;
using skippy::ReporterClearOutcome;
using skippy::RuntimeEventBus;
using skippy::RuntimeEventRecord;
using skippy::RuntimeEventReporter;

template <typename T>
concept AsViewOfLvalue = requires(const T& detail) { detail.as_view(); };
template <typename T>
concept AsViewOfTemporary = requires(T detail) { std::move(detail).as_view(); };

static_assert(!std::is_default_constructible_v<EventDetail>);
static_assert(!std::is_constructible_v<EventDetail, std::string_view>);
static_assert(std::is_trivially_copyable_v<EventDetail>);
static_assert(AsViewOfLvalue<EventDetail>);
static_assert(!AsViewOfTemporary<EventDetail>);
static_assert(
    std::same_as<decltype(std::declval<const EventDetail&>().as_view()), std::string_view>);

static_assert(!std::is_default_constructible_v<RuntimeEventReporter>);
static_assert(
    !std::is_constructible_v<RuntimeEventReporter, RuntimeEventReporter::CallbackFn, void*>);
static_assert(std::is_trivially_copyable_v<RuntimeEventReporter>);

static_assert(std::is_trivially_copyable_v<EventIds>);
static_assert(std::is_trivially_copyable_v<EventProgress>);
static_assert(std::is_trivially_copyable_v<EventNumericSummaries>);
static_assert(std::is_trivially_copyable_v<EventDispatchSpec>);
static_assert(std::is_trivially_copyable_v<RuntimeEventRecord>);

static_assert(!std::is_copy_constructible_v<RuntimeEventBus>);
static_assert(!std::is_copy_assignable_v<RuntimeEventBus>);
static_assert(!std::is_move_constructible_v<RuntimeEventBus>);
static_assert(!std::is_move_assignable_v<RuntimeEventBus>);
static_assert(std::is_nothrow_destructible_v<RuntimeEventBus>);

template <typename T>
concept ConstDataPlaneBus =
    requires(const T& bus, const EventDispatchSpec& spec, std::span<RuntimeEventRecord> out) {
        bus.dispatch(spec);
        bus.enqueue(spec);
        bus.try_pop();
        bus.drain(out);
        bus.drain(std::size_t{4});
    };
template <typename T>
concept ConstLifecycleSetReporter =
    requires(const T& bus, RuntimeEventReporter rep) { bus.set_reporter(rep); };
template <typename T>
concept ConstLifecycleClearReporter = requires(const T& bus) { bus.clear_reporter(); };

static_assert(ConstDataPlaneBus<RuntimeEventBus>);
static_assert(!ConstLifecycleSetReporter<RuntimeEventBus>);
static_assert(!ConstLifecycleClearReporter<RuntimeEventBus>);

constexpr EventDetail kCompileTimeDetail = EventDetail::from_bytes("hello");
static_assert(kCompileTimeDetail.as_view() == "hello");

TEST(EventsParseTest, ParsesAllValidEnumValuesAndRejectsUnknownIntegers) {
    constexpr std::array kCategories{
        EventCategory::ModelOpen,  EventCategory::Backend, EventCategory::Session,
        EventCategory::Kv,         EventCategory::Warning, EventCategory::Device,
        EventCategory::Diagnostic, EventCategory::Unload,
    };
    for (const EventCategory category : kCategories) {
        EXPECT_EQ(parse_event_category(std::to_underlying(category)), category);
    }
    for (const std::uint32_t bad : {0U, 9U, 100U, std::numeric_limits<std::uint32_t>::max()}) {
        EXPECT_EQ(parse_event_category(bad), std::nullopt);
    }

    constexpr std::array kKinds{
        EventKind::ModelOpenStarted,
        EventKind::ModelOpenProgress,
        EventKind::BackendDeviceSelected,
        EventKind::ModelOpenFinished,
        EventKind::ModelOpenFailedHandled,
        EventKind::ModelLoadPhaseChanged,
        EventKind::ModelLoadMemoryAllocated,
        EventKind::ModelLoadTensorsOffloaded,
        EventKind::ModelLoadTokenizerReady,
        EventKind::ModelLoadAuxComponentReady,
        EventKind::KvInitialized,
        EventKind::KvPressureCrossed,
        EventKind::KvPressureCleared,
        EventKind::KvContextApproachingCapacity,
        EventKind::KvContextCapacityExhausted,
        EventKind::DeviceBackendInitialized,
        EventKind::DeviceReady,
        EventKind::DeviceDegraded,
        EventKind::DeviceUnavailable,
        EventKind::DeviceRecovered,
        EventKind::DeviceLost,
        EventKind::DeviceResourceAllocated,
        EventKind::DeviceOutOfMemory,
        EventKind::DeviceFallbackActivated,
        EventKind::DiagnosticWarningRaised,
        EventKind::DiagnosticWarningCleared,
        EventKind::DiagnosticRecoverableFailure,
        EventKind::DiagnosticFatalFailure,
        EventKind::DiagnosticInvariantViolation,
        EventKind::UnloadStarted,
        EventKind::UnloadCompleted,
        EventKind::UnloadFailed,
        EventKind::UnloadForced,
        EventKind::UnloadSessionDraining,
    };
    for (const EventKind kind : kKinds) {
        EXPECT_EQ(parse_event_kind(std::to_underlying(kind)), kind);
    }
    for (const std::uint32_t bad : {0U, 6U, 99U, 105U, 199U, 205U, 299U, 309U, 399U, 405U, 499U,
                                    505U, std::numeric_limits<std::uint32_t>::max()}) {
        EXPECT_EQ(parse_event_kind(bad), std::nullopt);
    }

    constexpr std::array kEmitters{
        EventEmitterKind::Unknown,
        EventEmitterKind::OpenThread,
        EventEmitterKind::WorkerThread,
    };
    for (const EventEmitterKind emitter : kEmitters) {
        EXPECT_EQ(parse_event_emitter_kind(std::to_underlying(emitter)), emitter);
    }
    for (const std::uint32_t bad : {3U, 99U, std::numeric_limits<std::uint32_t>::max()}) {
        EXPECT_EQ(parse_event_emitter_kind(bad), std::nullopt);
    }

    constexpr std::array kUnits{
        EventProgressUnit::None,    EventProgressUnit::Bytes, EventProgressUnit::Items,
        EventProgressUnit::Tensors, EventProgressUnit::Steps,
    };
    for (const EventProgressUnit unit : kUnits) {
        EXPECT_EQ(parse_event_progress_unit(std::to_underlying(unit)), unit);
    }
    for (const std::uint32_t bad : {5U, 99U, std::numeric_limits<std::uint32_t>::max()}) {
        EXPECT_EQ(parse_event_progress_unit(bad), std::nullopt);
    }

    constexpr std::array kFailures{
        EventFailureCode::None,         EventFailureCode::InvalidArgument,
        EventFailureCode::IoError,      EventFailureCode::ModelError,
        EventFailureCode::RuntimeError, EventFailureCode::BackendError,
        EventFailureCode::Cancelled,    EventFailureCode::InternalError,
    };
    for (const EventFailureCode failure : kFailures) {
        EXPECT_EQ(parse_event_failure_code(std::to_underlying(failure)), failure);
    }
    for (const std::uint32_t bad : {8U, 99U, std::numeric_limits<std::uint32_t>::max()}) {
        EXPECT_EQ(parse_event_failure_code(bad), std::nullopt);
    }
}

TEST(EventDetailTest, EnforcesBoundAndTracksTruncation) {
    const EventDetail empty = EventDetail::empty();
    EXPECT_EQ(empty.size(), 0U);
    EXPECT_FALSE(empty.truncated());
    EXPECT_TRUE(empty.as_view().empty());

    const std::string embedded("ab\0cd", 5);
    const EventDetail short_detail = EventDetail::from_bytes(embedded);
    EXPECT_EQ(short_detail.size(), 5U);
    EXPECT_FALSE(short_detail.truncated());
    EXPECT_EQ(short_detail.as_view(), std::string_view(embedded));

    const std::string exact(kMaxEventDetailBytes, 'x');
    const EventDetail exact_detail = EventDetail::from_bytes(exact);
    EXPECT_EQ(exact_detail.size(), kMaxEventDetailBytes);
    EXPECT_FALSE(exact_detail.truncated());
    EXPECT_EQ(exact_detail.as_view(), exact);

    const std::string over_one = exact + "Z";
    const EventDetail over_one_detail = EventDetail::from_bytes(over_one);
    EXPECT_EQ(over_one_detail.size(), kMaxEventDetailBytes);
    EXPECT_TRUE(over_one_detail.truncated());
    EXPECT_EQ(over_one_detail.as_view(), exact);

    const std::string large(1024, 'y');
    const EventDetail large_detail = EventDetail::from_bytes(large);
    EXPECT_EQ(large_detail.size(), kMaxEventDetailBytes);
    EXPECT_TRUE(large_detail.truncated());
    EXPECT_EQ(large_detail.as_view(), std::string_view(large).substr(0, kMaxEventDetailBytes));
}

TEST(RuntimeEventReporterTest, RejectsNullCallbackAndPreservesValidReporter) {
    int dummy = 42;
    const auto null_only = RuntimeEventReporter::make(nullptr, nullptr);
    ASSERT_FALSE(null_only.has_value());
    EXPECT_EQ(null_only.error(), EventBusError::InvalidReporter);

    const auto null_with_ctx = RuntimeEventReporter::make(nullptr, &dummy);
    ASSERT_FALSE(null_with_ctx.has_value());
    EXPECT_EQ(null_with_ctx.error(), EventBusError::InvalidReporter);

    const auto cb = [](const RuntimeEventRecord&, void*) noexcept {};
    const auto valid_null_ctx = RuntimeEventReporter::make(cb, nullptr);
    ASSERT_TRUE(valid_null_ctx.has_value());
    EXPECT_EQ(valid_null_ctx->callback(), cb);
    EXPECT_EQ(valid_null_ctx->user_data(), nullptr);

    const auto valid_with_ctx = RuntimeEventReporter::make(cb, &dummy);
    ASSERT_TRUE(valid_with_ctx.has_value());
    EXPECT_EQ(valid_with_ctx->callback(), cb);
    EXPECT_EQ(valid_with_ctx->user_data(), &dummy);
}

TEST(RuntimeEventBusRingTest, PreservesFifoOrderingFieldsAndBoundedDrain) {
    auto bus = std::make_unique<RuntimeEventBus>();
    EXPECT_EQ(bus->ring_capacity(), kEventRingCapacity);
    EXPECT_FALSE(bus->has_reporter());
    EXPECT_EQ(bus->try_pop(), std::nullopt);

    for (const std::size_t idx : std::views::iota(std::size_t{0}, std::size_t{5})) {
        bus->dispatch(EventDispatchSpec{
            .category = EventCategory::Kv,
            .kind = EventKind::KvPressureCrossed,
            .emitter = EventEmitterKind::OpenThread,
            .ids = {.model_id = 10 + idx, .stage_id = 20 + idx, .session_id = 30 + idx},
            .progress = {.current = idx, .total = 5, .unit = EventProgressUnit::Steps},
            .failure_code = EventFailureCode::IoError,
            .status = static_cast<std::int32_t>(idx) - 2,
            .detail = EventDetail::from_bytes("msg-" + std::to_string(idx)),
            .summaries = {.s0 = idx * 10, .s1 = idx * 20, .s2 = idx * 30, .s3 = idx * 40},
        });
    }
    EXPECT_EQ(bus->dropped_count(), 0U);

    std::array<RuntimeEventRecord, 2> head{};
    EXPECT_EQ(bus->drain(head), 2U);
    EXPECT_EQ(head[0].abi_version, kRuntimeEventAbiVersion);
    EXPECT_EQ(head[0].category, EventCategory::Kv);
    EXPECT_EQ(head[0].kind, EventKind::KvPressureCrossed);
    EXPECT_EQ(head[0].emitter, EventEmitterKind::OpenThread);
    EXPECT_EQ(head[0].sequence, 1U);
    EXPECT_GT(head[0].timestamp_mono_ns, 0U);
    EXPECT_EQ(head[0].ids.session_id, 30U);
    EXPECT_EQ(head[0].detail.as_view(), "msg-0");
    EXPECT_EQ(head[0].status, -2);
    EXPECT_EQ(head[0].summaries.s3, 0U);

    EXPECT_EQ(head[1].sequence, 2U);
    EXPECT_EQ(head[1].ids.model_id, 11U);
    EXPECT_EQ(head[1].progress.current, 1U);
    EXPECT_EQ(head[1].progress.unit, EventProgressUnit::Steps);
    EXPECT_EQ(head[1].failure_code, EventFailureCode::IoError);
    EXPECT_EQ(head[1].detail.as_view(), "msg-1");
    EXPECT_EQ(head[1].summaries.s1, 20U);

    const std::vector<RuntimeEventRecord> mid = bus->drain(2);
    ASSERT_EQ(mid.size(), 2U);
    EXPECT_EQ(mid[0].sequence, 3U);
    EXPECT_EQ(mid[0].detail.as_view(), "msg-2");
    EXPECT_EQ(mid[1].sequence, 4U);
    EXPECT_EQ(mid[1].detail.as_view(), "msg-3");

    const std::optional<RuntimeEventRecord> tail = bus->try_pop();
    ASSERT_TRUE(tail.has_value());
    EXPECT_EQ(tail->sequence, 5U);
    EXPECT_EQ(tail->detail.as_view(), "msg-4");

    EXPECT_EQ(bus->try_pop(), std::nullopt);
    EXPECT_EQ(bus->drain(head), 0U);
    EXPECT_TRUE(bus->drain(10).empty());
}

TEST(RuntimeEventBusRingTest, CountsDropsOnOverflowAndHandlesMultipleWraparounds) {
    auto bus = std::make_unique<RuntimeEventBus>();

    for (const std::size_t idx : std::views::iota(std::size_t{0}, kEventRingCapacity)) {
        ASSERT_TRUE(bus->enqueue(EventDispatchSpec{
                                     .category = EventCategory::Device,
                                     .kind = EventKind::DeviceReady,
                                     .summaries = {.s0 = idx},
                                 })
                        .has_value());
    }
    EXPECT_EQ(bus->dropped_count(), 0U);

    const auto overflow = bus->enqueue(EventDispatchSpec{
        .category = EventCategory::Device,
        .kind = EventKind::DeviceLost,
    });
    ASSERT_FALSE(overflow.has_value());
    EXPECT_EQ(overflow.error(), EnqueueError::RingFull);
    bus->dispatch(EventDispatchSpec{
        .category = EventCategory::Device,
        .kind = EventKind::DeviceOutOfMemory,
    });
    EXPECT_EQ(bus->dropped_count(), 2U);

    const std::vector<RuntimeEventRecord> first_full = bus->drain(kEventRingCapacity + 64U);
    ASSERT_EQ(first_full.size(), kEventRingCapacity);
    for (const std::size_t idx : std::views::iota(std::size_t{0}, kEventRingCapacity)) {
        EXPECT_EQ(first_full[idx].summaries.s0, idx);
        EXPECT_EQ(first_full[idx].sequence, idx + 1U);
    }

    // Exercise 5 full wraparounds through the ring.
    std::uint64_t next_expected_id = 10'000U;
    for ([[maybe_unused]] const std::size_t round :
         std::views::iota(std::size_t{0}, std::size_t{10})) {
        constexpr std::size_t kBatch = 512;
        for (const std::size_t step : std::views::iota(std::size_t{0}, kBatch)) {
            ASSERT_TRUE(bus->enqueue(EventDispatchSpec{
                                         .category = EventCategory::Unload,
                                         .kind = EventKind::UnloadCompleted,
                                         .ids = {.model_id = next_expected_id + step},
                                     })
                            .has_value());
        }
        const std::vector<RuntimeEventRecord> batch = bus->drain(kBatch);
        ASSERT_EQ(batch.size(), kBatch);
        for (const std::size_t step : std::views::iota(std::size_t{0}, kBatch)) {
            EXPECT_EQ(batch[step].ids.model_id, next_expected_id + step);
        }
        next_expected_id += kBatch;
    }
    EXPECT_EQ(bus->dropped_count(), 2U);
    EXPECT_EQ(bus->try_pop(), std::nullopt);
}

TEST(RuntimeEventBusReporterTest, InstallsReplacesClearsAndEnforcesReentrancyRules) {
    struct SimpleCapture {
        std::atomic<int> count{0};
        std::uint64_t last_sequence = 0;
        EventKind last_kind = EventKind::ModelOpenStarted;
    };

    auto bus = std::make_unique<RuntimeEventBus>();
    EXPECT_EQ(bus->clear_reporter(), ReporterClearOutcome::Quiesced);
    EXPECT_FALSE(bus->has_reporter());

    SimpleCapture first{};
    const auto rep1 = RuntimeEventReporter::make(
        [](const RuntimeEventRecord& record, void* user_data) noexcept {
            auto* cap = static_cast<SimpleCapture*>(user_data);
            cap->last_sequence = record.sequence;
            cap->last_kind = record.kind;
            cap->count.fetch_add(1, std::memory_order_relaxed);
        },
        &first);
    ASSERT_TRUE(rep1.has_value());
    ASSERT_TRUE(bus->set_reporter(*rep1).has_value());
    EXPECT_TRUE(bus->has_reporter());

    bus->dispatch(EventDispatchSpec{
        .category = EventCategory::Diagnostic,
        .kind = EventKind::DiagnosticWarningRaised,
    });
    EXPECT_EQ(first.count.load(), 1);
    EXPECT_EQ(first.last_sequence, 1U);
    EXPECT_EQ(first.last_kind, EventKind::DiagnosticWarningRaised);
    EXPECT_EQ(bus->try_pop(), std::nullopt);
    EXPECT_EQ(bus->dropped_count(), 0U);

    // Re-entrant set_reporter (both direct and indirect across another bus) returns
    // ReentrancyForbidden; re-entrant clear_reporter disables admission immediately without
    // deadlocking; and a separate bus can still install a reporter.
    struct ReentrantState {
        RuntimeEventBus* bus = nullptr;
        RuntimeEventBus* other_bus = nullptr;
        std::atomic<int> invocations{0};
        std::atomic<bool> set_rejected{false};
        std::atomic<bool> indirect_rejected{false};
        std::atomic<bool> other_bus_ok{false};
        std::atomic<bool> reentrant_clear_deferred{false};
    };
    RuntimeEventBus other_bus;
    ReentrantState reentrant{.bus = bus.get(), .other_bus = &other_bus};
    const auto reentrant_rep = RuntimeEventReporter::make(
        [](const RuntimeEventRecord&, void* user_data) noexcept {
            auto* state = static_cast<ReentrantState*>(user_data);
            state->invocations.fetch_add(1, std::memory_order_relaxed);

            const auto nested = RuntimeEventReporter::make(
                [](const RuntimeEventRecord&, void*) noexcept {}, nullptr);
            if (nested.has_value()) {
                const auto set_res = state->bus->set_reporter(*nested);
                state->set_rejected.store(!set_res.has_value() &&
                                              set_res.error() == EventBusError::ReentrancyForbidden,
                                          std::memory_order_relaxed);

                const auto indirect_rep = RuntimeEventReporter::make(
                    [](const RuntimeEventRecord&, void* inner_user_data) noexcept {
                        auto* inner_state = static_cast<ReentrantState*>(inner_user_data);
                        const auto dummy_rep = RuntimeEventReporter::make(
                            [](const RuntimeEventRecord&, void*) noexcept {}, nullptr);
                        if (dummy_rep.has_value()) {
                            const auto res = inner_state->bus->set_reporter(*dummy_rep);
                            inner_state->indirect_rejected.store(
                                !res.has_value() &&
                                    res.error() == EventBusError::ReentrancyForbidden,
                                std::memory_order_relaxed);
                        }
                    },
                    state);
                if (indirect_rep.has_value()) {
                    const auto other_res = state->other_bus->set_reporter(*indirect_rep);
                    state->other_bus_ok.store(other_res.has_value(), std::memory_order_relaxed);
                    state->other_bus->dispatch(EventDispatchSpec{
                        .category = EventCategory::Session,
                        .kind = EventKind::KvInitialized,
                    });
                    const auto other_clear = state->other_bus->clear_reporter();
                    state->other_bus_ok.store(other_res.has_value() &&
                                                  other_clear == ReporterClearOutcome::Quiesced,
                                              std::memory_order_relaxed);
                }
            }

            const auto clear_outcome = state->bus->clear_reporter();
            state->reentrant_clear_deferred.store(clear_outcome ==
                                                      ReporterClearOutcome::DeferredReentrant,
                                                  std::memory_order_relaxed);
        },
        &reentrant);
    ASSERT_TRUE(reentrant_rep.has_value());
    ASSERT_TRUE(bus->set_reporter(*reentrant_rep).has_value());

    bus->dispatch(EventDispatchSpec{
        .category = EventCategory::ModelOpen,
        .kind = EventKind::ModelOpenStarted,
    });
    EXPECT_EQ(reentrant.invocations.load(), 1);
    EXPECT_TRUE(reentrant.set_rejected.load());
    EXPECT_TRUE(reentrant.other_bus_ok.load());
    EXPECT_TRUE(reentrant.indirect_rejected.load());
    EXPECT_TRUE(reentrant.reentrant_clear_deferred.load());
    EXPECT_FALSE(bus->has_reporter());
    EXPECT_EQ(bus->clear_reporter(), ReporterClearOutcome::Quiesced);

    // Subsequent dispatch after re-entrant clear goes to ring, not callback.
    bus->dispatch(EventDispatchSpec{
        .category = EventCategory::ModelOpen,
        .kind = EventKind::ModelOpenFinished,
    });
    EXPECT_EQ(reentrant.invocations.load(), 1);
    const auto fallback = bus->try_pop();
    ASSERT_TRUE(fallback.has_value());
    EXPECT_EQ(fallback->kind, EventKind::ModelOpenFinished);
}

TEST(RuntimeEventBusReporterTest, ReplacementAndClearWaitForInFlightCallbackBeforeReturning) {
    struct BlockingState {
        std::atomic<bool> entered{false};
        std::atomic<bool> release{false};
        std::atomic<int> old_calls{0};
        std::atomic<int> new_calls{0};
    };

    auto bus = std::make_unique<RuntimeEventBus>();
    BlockingState state{};

    const auto old_rep = RuntimeEventReporter::make(
        [](const RuntimeEventRecord&, void* user_data) noexcept {
            auto* st = static_cast<BlockingState*>(user_data);
            st->old_calls.fetch_add(1, std::memory_order_relaxed);
            st->entered.store(true, std::memory_order_release);
            while (!st->release.load(std::memory_order_acquire)) {
                std::this_thread::yield();
            }
        },
        &state);
    const auto new_rep = RuntimeEventReporter::make(
        [](const RuntimeEventRecord&, void* user_data) noexcept {
            auto* st = static_cast<BlockingState*>(user_data);
            st->new_calls.fetch_add(1, std::memory_order_relaxed);
        },
        &state);
    ASSERT_TRUE(old_rep.has_value());
    ASSERT_TRUE(new_rep.has_value());
    ASSERT_TRUE(bus->set_reporter(*old_rep).has_value());

    std::thread emitter([&] {
        bus->dispatch(EventDispatchSpec{
            .category = EventCategory::Backend,
            .kind = EventKind::BackendDeviceSelected,
        });
    });

    while (!state.entered.load(std::memory_order_acquire)) {
        std::this_thread::yield();
    }

    std::atomic<bool> replace_started{false};
    std::atomic<bool> replace_finished{false};
    std::thread replacer([&] {
        replace_started.store(true, std::memory_order_release);
        EXPECT_TRUE(bus->set_reporter(*new_rep).has_value());
        replace_finished.store(true, std::memory_order_release);
    });

    while (!replace_started.load(std::memory_order_acquire)) {
        std::this_thread::yield();
    }
    // Give replacer a moment to block inside quiesce(), then verify it has not returned.
    for ([[maybe_unused]] const int spin : std::views::iota(0, 200)) {
        std::this_thread::yield();
    }
    EXPECT_FALSE(replace_finished.load(std::memory_order_acquire));

    state.release.store(true, std::memory_order_release);
    emitter.join();
    replacer.join();

    EXPECT_TRUE(replace_finished.load(std::memory_order_acquire));
    bus->dispatch(EventDispatchSpec{
        .category = EventCategory::Backend,
        .kind = EventKind::BackendDeviceSelected,
    });
    EXPECT_EQ(state.old_calls.load(), 1);
    EXPECT_EQ(state.new_calls.load(), 1);

    // Also verify clear_reporter() blocks until an in-flight callback exits.
    state.entered.store(false, std::memory_order_release);
    state.release.store(false, std::memory_order_release);
    ASSERT_TRUE(bus->set_reporter(*old_rep).has_value());

    std::thread emitter2([&] {
        bus->dispatch(EventDispatchSpec{
            .category = EventCategory::Backend,
            .kind = EventKind::BackendDeviceSelected,
        });
    });
    while (!state.entered.load(std::memory_order_acquire)) {
        std::this_thread::yield();
    }

    std::atomic<bool> clear_started{false};
    std::atomic<bool> clear_finished{false};
    std::thread clearer([&] {
        clear_started.store(true, std::memory_order_release);
        EXPECT_EQ(bus->clear_reporter(), ReporterClearOutcome::Quiesced);
        clear_finished.store(true, std::memory_order_release);
    });
    while (!clear_started.load(std::memory_order_acquire)) {
        std::this_thread::yield();
    }
    for ([[maybe_unused]] const int spin : std::views::iota(0, 200)) {
        std::this_thread::yield();
    }
    EXPECT_FALSE(clear_finished.load(std::memory_order_acquire));

    state.release.store(true, std::memory_order_release);
    emitter2.join();
    clearer.join();
    EXPECT_TRUE(clear_finished.load(std::memory_order_acquire));
    EXPECT_FALSE(bus->has_reporter());
    EXPECT_EQ(state.old_calls.load(), 2);
}

TEST(RuntimeEventBusStressTest,
     ConcurrentDispatchLifecycleChurnAndRingDrainAreQuiescentAndRaceFree) {
    struct EphemeralReporterState {
        std::atomic<std::uint64_t> delivered{0};
        std::atomic<bool> cleared{false};
        std::atomic<bool> violated_after_clear{false};
    };

    auto bus = std::make_unique<RuntimeEventBus>();
    constexpr std::size_t kWriters = 4;
    constexpr std::size_t kEventsPerWriter = 1500;
    std::atomic<bool> stop_churn{false};
    std::atomic<std::uint64_t> total_callback_delivered{0};
    std::atomic<bool> any_post_clear_violation{false};
    std::vector<RuntimeEventRecord> drained;

    std::thread lifecycle_and_drain([&] {
        while (!stop_churn.load(std::memory_order_acquire)) {
            auto state = std::make_unique<EphemeralReporterState>();
            const auto rep = RuntimeEventReporter::make(
                [](const RuntimeEventRecord& record, void* user_data) noexcept {
                    auto* st = static_cast<EphemeralReporterState*>(user_data);
                    if (st->cleared.load(std::memory_order_acquire)) {
                        st->violated_after_clear.store(true, std::memory_order_relaxed);
                    }
                    // Exercise reading payload fields concurrently across threads.
                    if (record.abi_version == kRuntimeEventAbiVersion &&
                        !record.detail.as_view().empty()) {
                        st->delivered.fetch_add(1, std::memory_order_relaxed);
                    }
                },
                state.get());
            ASSERT_TRUE(rep.has_value());
            ASSERT_TRUE(bus->set_reporter(*rep).has_value());
            std::this_thread::yield();

            EXPECT_EQ(bus->clear_reporter(), ReporterClearOutcome::Quiesced);
            state->cleared.store(true, std::memory_order_release);

            // Drain whatever writers queued while no reporter was active.
            std::vector<RuntimeEventRecord> batch = bus->drain(256);
            drained.insert(drained.end(), batch.begin(), batch.end());

            if (state->violated_after_clear.load(std::memory_order_acquire)) {
                any_post_clear_violation.store(true, std::memory_order_relaxed);
            }
            total_callback_delivered.fetch_add(state->delivered.load(std::memory_order_relaxed),
                                               std::memory_order_relaxed);
            // Deleting `state` immediately after `clear_reporter()` exercises ASan UAF safety.
            state.reset();
        }
    });

    std::vector<std::thread> writers;
    writers.reserve(kWriters);
    for (const std::size_t writer_id : std::views::iota(std::size_t{0}, kWriters)) {
        writers.emplace_back([&, writer_id] {
            for (const std::size_t step : std::views::iota(std::size_t{0}, kEventsPerWriter)) {
                bus->dispatch(EventDispatchSpec{
                    .category = EventCategory::ModelOpen,
                    .kind = EventKind::ModelOpenProgress,
                    .emitter = EventEmitterKind::WorkerThread,
                    .ids = {.model_id = writer_id, .session_id = step},
                    .progress = {.current = step,
                                 .total = kEventsPerWriter,
                                 .unit = EventProgressUnit::Items},
                    .detail = EventDetail::from_bytes("writer-event"),
                });
            }
        });
    }

    for (std::thread& writer : writers) {
        writer.join();
    }
    stop_churn.store(true, std::memory_order_release);
    lifecycle_and_drain.join();

    // Drain any final records left after lifecycle thread exited.
    std::vector<RuntimeEventRecord> tail = bus->drain(kEventRingCapacity * 2U);
    drained.insert(drained.end(), tail.begin(), tail.end());

    EXPECT_FALSE(any_post_clear_violation.load());
    EXPECT_FALSE(bus->has_reporter());
    EXPECT_EQ(bus->try_pop(), std::nullopt);

    const std::uint64_t total_dispatched = kWriters * kEventsPerWriter;
    EXPECT_EQ(total_callback_delivered.load() + drained.size() + bus->dropped_count(),
              total_dispatched);
}

TEST(RuntimeEventBusReporterTest, ReentrantClearDisablesAdmissionAndOuterClearCompletesQuiescence) {
    struct ConcurrentState {
        RuntimeEventBus* bus = nullptr;
        std::atomic<bool> peer_entered{false};
        std::atomic<bool> release_peer{false};
        std::atomic<bool> reentrant_deferred{false};
    };

    auto bus = std::make_unique<RuntimeEventBus>();
    const RuntimeEventBus& const_bus = *bus;
    ConcurrentState state{.bus = bus.get()};

    const auto rep = RuntimeEventReporter::make(
        [](const RuntimeEventRecord& record, void* user_data) noexcept {
            auto* st = static_cast<ConcurrentState*>(user_data);
            if (record.ids.session_id == 1U) {
                st->peer_entered.store(true, std::memory_order_release);
                while (!st->release_peer.load(std::memory_order_acquire)) {
                    std::this_thread::yield();
                }
            } else {
                const auto outcome = st->bus->clear_reporter();
                st->reentrant_deferred.store(outcome == ReporterClearOutcome::DeferredReentrant,
                                             std::memory_order_release);
            }
        },
        &state);
    ASSERT_TRUE(rep.has_value());
    ASSERT_TRUE(bus->set_reporter(*rep).has_value());

    std::thread peer([&] {
        const_bus.dispatch(EventDispatchSpec{
            .category = EventCategory::Session,
            .kind = EventKind::KvInitialized,
            .ids = {.session_id = 1U},
        });
    });
    while (!state.peer_entered.load(std::memory_order_acquire)) {
        std::this_thread::yield();
    }

    // Re-entrant clear returns DeferredReentrant immediately while `peer` is still in flight.
    const_bus.dispatch(EventDispatchSpec{
        .category = EventCategory::Session,
        .kind = EventKind::KvInitialized,
        .ids = {.session_id = 2U},
    });
    EXPECT_TRUE(state.reentrant_deferred.load(std::memory_order_acquire));
    EXPECT_FALSE(const_bus.has_reporter());

    // Subsequent const dispatch falls back to the ring because admission is disabled.
    const_bus.dispatch(EventDispatchSpec{
        .category = EventCategory::Session,
        .kind = EventKind::KvPressureCleared,
        .ids = {.session_id = 3U},
    });
    const auto queued = const_bus.try_pop();
    ASSERT_TRUE(queued.has_value());
    EXPECT_EQ(queued->ids.session_id, 3U);

    // Outer clear_reporter() must still wait for `peer` before returning Quiesced.
    std::atomic<bool> outer_started{false};
    std::atomic<bool> outer_finished{false};
    std::thread outer_clearer([&] {
        outer_started.store(true, std::memory_order_release);
        EXPECT_EQ(bus->clear_reporter(), ReporterClearOutcome::Quiesced);
        outer_finished.store(true, std::memory_order_release);
    });
    while (!outer_started.load(std::memory_order_acquire)) {
        std::this_thread::yield();
    }
    for ([[maybe_unused]] const int spin : std::views::iota(0, 200)) {
        std::this_thread::yield();
    }
    EXPECT_FALSE(outer_finished.load(std::memory_order_acquire));

    state.release_peer.store(true, std::memory_order_release);
    peer.join();
    outer_clearer.join();
    EXPECT_TRUE(outer_finished.load(std::memory_order_acquire));
}

} // namespace
