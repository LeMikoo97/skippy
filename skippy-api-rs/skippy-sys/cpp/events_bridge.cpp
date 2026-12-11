#include <atomic>
#include <cstddef>
#include <cstdint>

#ifndef SKIPPY_SYS_CORE_ONLY
#include "llama.h"
#include "llama/events_bridge.h"
#endif

extern "C" {

typedef struct SkippySysRuntimeEventV1 {
    std::uint32_t abi_version;
    std::uint32_t struct_size;
    std::uint32_t category;
    std::uint32_t kind;
    std::uint32_t emitter;
    std::uint32_t reserved0;
    std::uint64_t sequence;
    std::uint64_t timestamp_mono_ns;
    std::uint64_t model_id;
    std::uint64_t stage_id;
    std::uint64_t session_id;
    std::uint64_t progress_current;
    std::uint64_t progress_total;
    std::uint32_t progress_unit;
    std::uint32_t failure_code;
    std::int32_t status;
    std::uint32_t reserved1;
    const char* detail_ptr;
    std::uint64_t detail_len;
    std::uint64_t numeric_summary_0;
    std::uint64_t numeric_summary_1;
    std::uint64_t numeric_summary_2;
    std::uint64_t numeric_summary_3;
} SkippySysRuntimeEventV1;

// NOLINTBEGIN(skippy-no-raw-pointer): C FFI callback and opaque user_data contract with Rust
typedef void (*SkippySysRuntimeEventCallback)(void* user_data,
                                              const SkippySysRuntimeEventV1* event);
// NOLINTEND(skippy-no-raw-pointer)

} // extern "C"

#ifdef SKIPPY_SYS_CORE_ONLY

extern "C" bool skippy_sys_runtime_events_supported() noexcept { return false; }

// NOLINTBEGIN(skippy-no-raw-pointer): C FFI callback ABI signature
extern "C" void skippy_sys_set_runtime_event_callback(SkippySysRuntimeEventCallback /*cb*/,
                                                      void* /*user_data*/) noexcept {}

extern "C" void skippy_sys_clear_runtime_event_callback() noexcept {}

extern "C" void
skippy_sys_emit_runtime_event_v1(const SkippySysRuntimeEventV1* /*event*/) noexcept {}
// NOLINTEND(skippy-no-raw-pointer)

#else // !SKIPPY_SYS_CORE_ONLY

#ifdef SKIPPY_SYS_DYNAMIC_LOADER
extern "C" bool skippy_sys_dynamic_runtime_events_available() noexcept;
#endif

namespace {

static_assert(sizeof(SkippySysRuntimeEventV1) == sizeof(llama_runtime_event_v1));
static_assert(alignof(SkippySysRuntimeEventV1) == alignof(llama_runtime_event_v1));
static_assert(offsetof(SkippySysRuntimeEventV1, abi_version) ==
              offsetof(llama_runtime_event_v1, abi_version));
static_assert(offsetof(SkippySysRuntimeEventV1, struct_size) ==
              offsetof(llama_runtime_event_v1, struct_size));
static_assert(offsetof(SkippySysRuntimeEventV1, category) ==
              offsetof(llama_runtime_event_v1, category));
static_assert(offsetof(SkippySysRuntimeEventV1, kind) == offsetof(llama_runtime_event_v1, kind));
static_assert(offsetof(SkippySysRuntimeEventV1, emitter) ==
              offsetof(llama_runtime_event_v1, emitter));
static_assert(offsetof(SkippySysRuntimeEventV1, reserved0) ==
              offsetof(llama_runtime_event_v1, reserved0));
static_assert(offsetof(SkippySysRuntimeEventV1, sequence) ==
              offsetof(llama_runtime_event_v1, sequence));
static_assert(offsetof(SkippySysRuntimeEventV1, timestamp_mono_ns) ==
              offsetof(llama_runtime_event_v1, timestamp_mono_ns));
static_assert(offsetof(SkippySysRuntimeEventV1, model_id) ==
              offsetof(llama_runtime_event_v1, model_id));
static_assert(offsetof(SkippySysRuntimeEventV1, stage_id) ==
              offsetof(llama_runtime_event_v1, stage_id));
static_assert(offsetof(SkippySysRuntimeEventV1, session_id) ==
              offsetof(llama_runtime_event_v1, session_id));
static_assert(offsetof(SkippySysRuntimeEventV1, progress_current) ==
              offsetof(llama_runtime_event_v1, progress_current));
static_assert(offsetof(SkippySysRuntimeEventV1, progress_total) ==
              offsetof(llama_runtime_event_v1, progress_total));
static_assert(offsetof(SkippySysRuntimeEventV1, progress_unit) ==
              offsetof(llama_runtime_event_v1, progress_unit));
static_assert(offsetof(SkippySysRuntimeEventV1, failure_code) ==
              offsetof(llama_runtime_event_v1, failure_code));
static_assert(offsetof(SkippySysRuntimeEventV1, status) ==
              offsetof(llama_runtime_event_v1, status));
static_assert(offsetof(SkippySysRuntimeEventV1, reserved1) ==
              offsetof(llama_runtime_event_v1, reserved1));
static_assert(offsetof(SkippySysRuntimeEventV1, detail_ptr) ==
              offsetof(llama_runtime_event_v1, detail_ptr));
static_assert(offsetof(SkippySysRuntimeEventV1, detail_len) ==
              offsetof(llama_runtime_event_v1, detail_len));
static_assert(offsetof(SkippySysRuntimeEventV1, numeric_summary_0) ==
              offsetof(llama_runtime_event_v1, numeric_summary_0));
static_assert(offsetof(SkippySysRuntimeEventV1, numeric_summary_1) ==
              offsetof(llama_runtime_event_v1, numeric_summary_1));
static_assert(offsetof(SkippySysRuntimeEventV1, numeric_summary_2) ==
              offsetof(llama_runtime_event_v1, numeric_summary_2));
static_assert(offsetof(SkippySysRuntimeEventV1, numeric_summary_3) ==
              offsetof(llama_runtime_event_v1, numeric_summary_3));

std::atomic_flag g_mutation_lock = ATOMIC_FLAG_INIT;
std::atomic<SkippySysRuntimeEventCallback> g_callback{nullptr};
std::atomic<void*> g_user_data{nullptr}; // NOLINT(skippy-no-raw-pointer): C FFI opaque user_data

struct MutationGuard {
    MutationGuard() noexcept {
        while (g_mutation_lock.test_and_set(std::memory_order_acquire)) {
            g_mutation_lock.wait(true, std::memory_order_relaxed);
        }
    }

    ~MutationGuard() noexcept {
        g_mutation_lock.clear(std::memory_order_release);
        g_mutation_lock.notify_one();
    }

    MutationGuard(const MutationGuard&) = delete;
    MutationGuard& operator=(const MutationGuard&) = delete;
    MutationGuard(MutationGuard&&) = delete;
    MutationGuard& operator=(MutationGuard&&) = delete;
};

[[nodiscard]] bool runtime_events_ready() noexcept {
#ifdef SKIPPY_SYS_DYNAMIC_LOADER
    return skippy_sys_dynamic_runtime_events_available();
#else
    return true;
#endif
}

[[nodiscard]] SkippySysRuntimeEventV1
to_sys_runtime_event(const llama_runtime_event_v1& event) noexcept {
    return SkippySysRuntimeEventV1{
        .abi_version = event.abi_version,
        .struct_size = event.struct_size,
        .category = event.category,
        .kind = event.kind,
        .emitter = event.emitter,
        .reserved0 = event.reserved0,
        .sequence = event.sequence,
        .timestamp_mono_ns = event.timestamp_mono_ns,
        .model_id = event.model_id,
        .stage_id = event.stage_id,
        .session_id = event.session_id,
        .progress_current = event.progress_current,
        .progress_total = event.progress_total,
        .progress_unit = event.progress_unit,
        .failure_code = event.failure_code,
        .status = event.status,
        .reserved1 = event.reserved1,
        .detail_ptr = event.detail_ptr,
        .detail_len = event.detail_len,
        .numeric_summary_0 = event.numeric_summary_0,
        .numeric_summary_1 = event.numeric_summary_1,
        .numeric_summary_2 = event.numeric_summary_2,
        .numeric_summary_3 = event.numeric_summary_3,
    };
}

[[nodiscard]] llama_runtime_event_v1
to_llama_runtime_event(const SkippySysRuntimeEventV1& event) noexcept {
    return llama_runtime_event_v1{
        .abi_version = event.abi_version,
        .struct_size = event.struct_size,
        .category = event.category,
        .kind = event.kind,
        .emitter = event.emitter,
        .reserved0 = event.reserved0,
        .sequence = event.sequence,
        .timestamp_mono_ns = event.timestamp_mono_ns,
        .model_id = event.model_id,
        .stage_id = event.stage_id,
        .session_id = event.session_id,
        .progress_current = event.progress_current,
        .progress_total = event.progress_total,
        .progress_unit = event.progress_unit,
        .failure_code = event.failure_code,
        .status = event.status,
        .reserved1 = event.reserved1,
        .detail_ptr = event.detail_ptr,
        .detail_len = event.detail_len,
        .numeric_summary_0 = event.numeric_summary_0,
        .numeric_summary_1 = event.numeric_summary_1,
        .numeric_summary_2 = event.numeric_summary_2,
        .numeric_summary_3 = event.numeric_summary_3,
    };
}

// Lock-free callback trampoline: never touches `g_mutation_lock`.
// NOLINTBEGIN(skippy-no-raw-pointer): llama_runtime_event_cb C ABI signature
void forward_runtime_event(void* /*unused*/, const llama_runtime_event_v1* event) noexcept {
    if (event == nullptr) {
        return;
    }
    const auto cb = g_callback.load(std::memory_order_acquire);
    if (cb == nullptr) {
        return;
    }
    void* const user_data = g_user_data.load(std::memory_order_acquire);
    const SkippySysRuntimeEventV1 translated = to_sys_runtime_event(*event);
    cb(user_data, &translated);
}
// NOLINTEND(skippy-no-raw-pointer)

} // namespace

extern "C" bool skippy_sys_runtime_events_supported() noexcept { return runtime_events_ready(); }

// NOLINTBEGIN(skippy-no-raw-pointer): C FFI callback registration ABI
extern "C" void skippy_sys_clear_runtime_event_callback() noexcept {
    if (!runtime_events_ready()) {
        return;
    }
    const MutationGuard guard;
    skippy::llama::clear_runtime_event_callback();
    g_callback.store(nullptr, std::memory_order_release);
    g_user_data.store(nullptr, std::memory_order_release);
}

extern "C" void skippy_sys_set_runtime_event_callback(SkippySysRuntimeEventCallback cb,
                                                      void* user_data) noexcept {
    if (!runtime_events_ready()) {
        return;
    }
    if (cb == nullptr) {
        skippy_sys_clear_runtime_event_callback();
        return;
    }
    const MutationGuard guard;
    // Quiesce in-flight callbacks before replacing (cb, user_data).
    skippy::llama::clear_runtime_event_callback();
    g_user_data.store(user_data, std::memory_order_release);
    g_callback.store(cb, std::memory_order_release);
    skippy::llama::set_runtime_event_callback(forward_runtime_event, nullptr);
}

extern "C" void skippy_sys_emit_runtime_event_v1(const SkippySysRuntimeEventV1* event) noexcept {
    if (!runtime_events_ready() || event == nullptr) {
        return;
    }
    const llama_runtime_event_v1 native = to_llama_runtime_event(*event);
    skippy::llama::emit_runtime_event_v1(native);
}
// NOLINTEND(skippy-no-raw-pointer)

#endif // SKIPPY_SYS_CORE_ONLY
