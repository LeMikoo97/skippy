#include "llama/events_bridge.h"

#include <gtest/gtest.h>

#include <array>
#include <atomic>
#include <cstdint>
#include <string_view>
#include <utility>
#include <vector>

namespace {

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
using skippy::llama::clear_runtime_event_callback;
using skippy::llama::emit_runtime_event_v1;
using skippy::llama::RuntimeEventHost;
using skippy::llama::set_runtime_event_callback;
using skippy::llama::to_event_dispatch_spec;
using skippy::llama::to_llama_runtime_event_v1;

struct CallbackState {
    std::atomic<int> calls{0};
    void* last_user_data = nullptr;
    uint32_t last_kind = 0;
    uint64_t last_sequence = 0;
    uint64_t last_timestamp = 0;
    uint32_t last_struct_size = 0;
};

void observe_callback(void* user_data, const llama_runtime_event_v1* event) {
    if (user_data == nullptr || event == nullptr) return;
    auto* const state = static_cast<CallbackState*>(user_data);
    state->last_user_data = user_data;
    state->last_kind = event->kind;
    state->last_sequence = event->sequence;
    state->last_timestamp = event->timestamp_mono_ns;
    state->last_struct_size = event->struct_size;
    state->calls.fetch_add(1, std::memory_order_relaxed);
}

TEST(EventsBridgeTest, InstallsEmitsAllFamiliesAndClearsCallbackWithUserDataFirstOrder) {
    CallbackState state;
    set_runtime_event_callback(observe_callback, &state);

    constexpr std::array<std::pair<EventCategory, EventKind>, 5> kFamilyCases{{
        {EventCategory::Backend, EventKind::ModelLoadPhaseChanged},
        {EventCategory::Kv, EventKind::KvInitialized},
        {EventCategory::Device, EventKind::DeviceReady},
        {EventCategory::Diagnostic, EventKind::DiagnosticWarningRaised},
        {EventCategory::Unload, EventKind::UnloadCompleted},
    }};

    for (const auto& [category, kind] : kFamilyCases) {
        const EventDispatchSpec spec{
            .category = category,
            .kind = kind,
            .emitter = EventEmitterKind::WorkerThread,
            .ids = EventIds{.model_id = 11, .stage_id = 2, .session_id = 3},
            .progress = EventProgress{.current = 1, .total = 2, .unit = EventProgressUnit::Items},
            .failure_code = EventFailureCode::None,
            .status = 0,
            .detail = EventDetail::from_bytes("bridge-detail"),
            .summaries = EventNumericSummaries{.s0 = 7, .s1 = 8, .s2 = 9, .s3 = 10},
        };
        const llama_runtime_event_v1 raw = to_llama_runtime_event_v1(spec);
        emit_runtime_event_v1(raw);
        EXPECT_EQ(state.last_user_data, &state);
        EXPECT_EQ(state.last_kind, std::to_underlying(kind));
        EXPECT_GT(state.last_sequence, 0U);
        EXPECT_GT(state.last_timestamp, 0U);
        EXPECT_EQ(state.last_struct_size, sizeof(llama_runtime_event_v1));
    }
    EXPECT_EQ(state.calls.load(std::memory_order_relaxed), 5);

    clear_runtime_event_callback();
    const EventDispatchSpec after_clear{
        .category = EventCategory::Unload,
        .kind = EventKind::UnloadStarted,
    };
    emit_runtime_event_v1(to_llama_runtime_event_v1(after_clear));
    EXPECT_EQ(state.calls.load(std::memory_order_relaxed), 5);
}

TEST(EventsBridgeTest, RuntimeEventHostCapturesNativeEventsIntoBus) {
    RuntimeEventHost host;
    EXPECT_FALSE(host.enabled());
    host.enable();
    EXPECT_TRUE(host.enabled());

    const EventDispatchSpec spec{
        .category = EventCategory::Kv,
        .kind = EventKind::KvPressureCrossed,
        .emitter = EventEmitterKind::WorkerThread,
        .ids = EventIds{.model_id = 42, .stage_id = 1, .session_id = 99},
        .progress = EventProgress{.current = 80, .total = 100, .unit = EventProgressUnit::Items},
        .failure_code = EventFailureCode::None,
        .status = 0,
        .detail = EventDetail::from_bytes("kv-high"),
        .summaries = EventNumericSummaries{.s0 = 1, .s1 = 2, .s2 = 3, .s3 = 4},
    };
    emit_runtime_event_v1(to_llama_runtime_event_v1(spec));

    const auto drained = host.bus().drain(16);
    ASSERT_EQ(drained.size(), 1U);
    EXPECT_EQ(drained[0].category, EventCategory::Kv);
    EXPECT_EQ(drained[0].kind, EventKind::KvPressureCrossed);
    EXPECT_EQ(drained[0].ids.model_id, 42U);
    EXPECT_EQ(drained[0].ids.session_id, 99U);
    EXPECT_EQ(drained[0].detail.as_view(), "kv-high");
    EXPECT_EQ(drained[0].summaries.s3, 4U);

    host.disable();
    EXPECT_FALSE(host.enabled());
    emit_runtime_event_v1(to_llama_runtime_event_v1(spec));
    EXPECT_TRUE(host.bus().drain(16).empty());
}

TEST(EventsBridgeTest, RejectsUnknownOrMalformedNativeEvents) {
    llama_runtime_event_v1 malformed{};
    malformed.abi_version = 2;
    malformed.struct_size = sizeof(malformed);
    malformed.category = LLAMA_RUNTIME_EVENT_CATEGORY_KV;
    malformed.kind = LLAMA_RUNTIME_EVENT_KIND_KV_INITIALIZED;
    EXPECT_EQ(to_event_dispatch_spec(malformed), std::nullopt);

    malformed.abi_version = LLAMA_RUNTIME_EVENT_V1_ABI_VERSION;
    malformed.struct_size = 8;
    EXPECT_EQ(to_event_dispatch_spec(malformed), std::nullopt);

    malformed.struct_size = sizeof(malformed);
    malformed.kind = 999999;
    EXPECT_EQ(to_event_dispatch_spec(malformed), std::nullopt);
}

} // namespace
