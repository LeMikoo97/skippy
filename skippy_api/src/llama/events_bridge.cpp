#include "llama/events_bridge.h"

#include "llama.h"

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <string_view>
#include <utility>

namespace skippy::llama {
namespace {

constexpr std::size_t kBaseEventLayoutBytes = offsetof(llama_runtime_event_v1, numeric_summary_0);

static_assert(LLAMA_RUNTIME_EVENT_V1_ABI_VERSION == kRuntimeEventAbiVersion);
static_assert(LLAMA_RUNTIME_EVENT_CATEGORY_MODEL_OPEN ==
              std::to_underlying(EventCategory::ModelOpen));
static_assert(LLAMA_RUNTIME_EVENT_CATEGORY_UNLOAD == std::to_underlying(EventCategory::Unload));
static_assert(LLAMA_RUNTIME_EVENT_KIND_MODEL_OPEN_STARTED ==
              std::to_underlying(EventKind::ModelOpenStarted));
static_assert(LLAMA_RUNTIME_EVENT_KIND_MODEL_LOAD_PHASE_CHANGED ==
              std::to_underlying(EventKind::ModelLoadPhaseChanged));
static_assert(LLAMA_RUNTIME_EVENT_KIND_KV_INITIALIZED ==
              std::to_underlying(EventKind::KvInitialized));
static_assert(LLAMA_RUNTIME_EVENT_KIND_DEVICE_BACKEND_INITIALIZED ==
              std::to_underlying(EventKind::DeviceBackendInitialized));
static_assert(LLAMA_RUNTIME_EVENT_KIND_DIAGNOSTIC_WARNING_RAISED ==
              std::to_underlying(EventKind::DiagnosticWarningRaised));
static_assert(LLAMA_RUNTIME_EVENT_KIND_UNLOAD_STARTED ==
              std::to_underlying(EventKind::UnloadStarted));

[[nodiscard]] EventDetail detail_from_event(const llama_runtime_event_v1& event) noexcept {
    if (event.detail_ptr == nullptr || event.detail_len == 0) {
        return EventDetail::empty();
    }
    const std::size_t bounded =
        event.detail_len > kMaxEventDetailBytes
            ? kMaxEventDetailBytes
            : static_cast<std::size_t>(
                  event.detail_len); // bounded by: clamped to kMaxEventDetailBytes
    return EventDetail::from_bytes(std::string_view{event.detail_ptr, bounded});
}

} // namespace

std::optional<EventDispatchSpec>
to_event_dispatch_spec(const llama_runtime_event_v1& event) noexcept {
    if (event.abi_version != LLAMA_RUNTIME_EVENT_V1_ABI_VERSION ||
        event.struct_size < kBaseEventLayoutBytes) {
        return std::nullopt;
    }
    const auto category = parse_event_category(event.category);
    const auto kind = parse_event_kind(event.kind);
    const auto emitter = parse_event_emitter_kind(event.emitter);
    const auto progress_unit = parse_event_progress_unit(event.progress_unit);
    const auto failure_code = parse_event_failure_code(event.failure_code);
    if (!category || !kind || !emitter || !progress_unit || !failure_code) {
        return std::nullopt;
    }
    const bool has_summaries = event.struct_size >= sizeof(llama_runtime_event_v1);
    const EventNumericSummaries summaries =
        has_summaries ? EventNumericSummaries{
                            .s0 = event.numeric_summary_0,
                            .s1 = event.numeric_summary_1,
                            .s2 = event.numeric_summary_2,
                            .s3 = event.numeric_summary_3,
                        }
                      : EventNumericSummaries{};
    return EventDispatchSpec{
        .category = *category,
        .kind = *kind,
        .emitter = *emitter,
        .ids =
            EventIds{
                .model_id = event.model_id,
                .stage_id = event.stage_id,
                .session_id = event.session_id,
            },
        .progress =
            EventProgress{
                .current = event.progress_current,
                .total = event.progress_total,
                .unit = *progress_unit,
            },
        .failure_code = *failure_code,
        .status = event.status,
        .detail = detail_from_event(event),
        .summaries = summaries,
    };
}

llama_runtime_event_v1 to_llama_runtime_event_v1(const EventDispatchSpec& spec) noexcept {
    const std::string_view detail = spec.detail.as_view();
    return llama_runtime_event_v1{
        .abi_version = LLAMA_RUNTIME_EVENT_V1_ABI_VERSION,
        .struct_size = static_cast<std::uint32_t>(sizeof(llama_runtime_event_v1)),
        .category = std::to_underlying(spec.category),
        .kind = std::to_underlying(spec.kind),
        .emitter = std::to_underlying(spec.emitter),
        .reserved0 = 0,
        .sequence = 0,
        .timestamp_mono_ns = 0,
        .model_id = spec.ids.model_id,
        .stage_id = spec.ids.stage_id,
        .session_id = spec.ids.session_id,
        .progress_current = spec.progress.current,
        .progress_total = spec.progress.total,
        .progress_unit = std::to_underlying(spec.progress.unit),
        .failure_code = std::to_underlying(spec.failure_code),
        .status = spec.status,
        .reserved1 = 0,
        .detail_ptr = detail.empty() ? nullptr : detail.data(),
        .detail_len = detail.size(),
        .numeric_summary_0 = spec.summaries.s0,
        .numeric_summary_1 = spec.summaries.s1,
        .numeric_summary_2 = spec.summaries.s2,
        .numeric_summary_3 = spec.summaries.s3,
    };
}

// NOLINTBEGIN(skippy-no-raw-pointer): llama_runtime_event_cb C ABI passthrough
void set_runtime_event_callback(llama_runtime_event_cb cb, void* user_data) noexcept {
    llama_set_runtime_event_callback(cb, user_data);
}

void clear_runtime_event_callback() noexcept { llama_clear_runtime_event_callback(); }
// NOLINTEND(skippy-no-raw-pointer)

void emit_runtime_event_v1(const llama_runtime_event_v1& event) noexcept {
    llama_emit_runtime_event_v1(&event);
}

RuntimeEventHost::~RuntimeEventHost() noexcept { disable(); }

void RuntimeEventHost::enable() noexcept {
    if (enabled_.exchange(true, std::memory_order_acq_rel)) return;
    llama_set_runtime_event_callback(forward_runtime_event, this);
}

void RuntimeEventHost::disable() noexcept {
    if (!enabled_.exchange(false, std::memory_order_acq_rel)) return;
    llama_clear_runtime_event_callback();
}

// NOLINTBEGIN(skippy-no-raw-pointer): llama_runtime_event_cb C ABI callback trampoline
void RuntimeEventHost::forward_runtime_event(void* user_data,
                                             const llama_runtime_event_v1* event) noexcept {
    if (user_data == nullptr || event == nullptr) return;
    auto* const host = static_cast<RuntimeEventHost*>(user_data);
    if (!host->enabled_.load(std::memory_order_acquire)) return;
    const auto spec = to_event_dispatch_spec(*event);
    if (!spec.has_value()) return;
    host->bus_.dispatch(*spec);
}
// NOLINTEND(skippy-no-raw-pointer)

} // namespace skippy::llama
