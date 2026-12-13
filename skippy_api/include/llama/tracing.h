#pragma once

// Native ggml backend tracing host: bridges ggml's backend trace spans,
// buffer allocation/free events, and GPU command timing callbacks into a
// lock-free `skippy::TraceCollector`.
//
// Ownership:
//   BackendTracingHost  copy-deleted, move-deleted owner holding a
//                       `skippy::TraceCollector` and per-backend slot entries.
//                       `enable()` registers `this` and slot pointers as ggml
//                       callback `user_data`; `disable()` and the destructor
//                       unregister callbacks and drain in-flight invocations
//                       before destroying owned members.
//
// Threading:
//   `BackendTracingHost` is a copy-deleted, move-deleted owner; *thread-safe;
//   lock-free record capture* (native callbacks fire concurrently on host and
//   backend completion threads and push lock-free into the owned collector).

#include "../tracing.h"
#include "ggml-backend.h"
#include "llama.h"
#include "skippy/poison.h"

#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <type_traits>

namespace skippy::llama {

inline constexpr std::size_t kMaxTracingBackends = 8;

/// Instance-owned native backend tracing host wiring ggml callbacks into `TraceCollector`.
/// Copy-deleted and move-deleted; *thread-safe; lock-free record capture*.
class BackendTracingHost {
public:
    BackendTracingHost() = default;
    ~BackendTracingHost();

    BackendTracingHost(const BackendTracingHost&) = delete;
    BackendTracingHost& operator=(const BackendTracingHost&) = delete;
    BackendTracingHost(BackendTracingHost&&) = delete;
    BackendTracingHost& operator=(BackendTracingHost&&) = delete;

    /// Installs span, buffer-event, and GPU command-timing callbacks on all
    /// registered ggml backends. Idempotent when already enabled.
    [[nodiscard]] TracingStatus enable() noexcept;

    /// Unregisters all installed callbacks and waits for any in-flight callback
    /// invocation to finish before returning.
    void disable() noexcept;

    [[nodiscard]] bool enabled() const noexcept { return enabled_.load(std::memory_order_acquire); }

    [[nodiscard]] std::size_t timing_backend_count() const noexcept {
        return timing_backend_count_.load(std::memory_order_acquire);
    }

    /// Updates the calling thread's trace tag and forwards it to all backend
    /// tag setters discovered during `enable()`.
    void set_trace_tag(TraceTag tag) const noexcept;

    [[nodiscard]] TraceCollector& collector() & noexcept { return collector_; }
    [[nodiscard]] const TraceCollector& collector() const& noexcept { return collector_; }
    TraceCollector& collector() &&
        SKIPPY_DELETE("BackendTracingHost::collector borrows the host; name the owner first");
    const TraceCollector& collector() const&& SKIPPY_DELETE(
        "BackendTracingHost::collector borrows the host; name the owner first");

private:
    struct BackendSlot {
        // NOLINTNEXTLINE(skippy-no-raw-pointer): non-owning back-pointer; slot is owned inline by BackendTracingHost
        std::atomic<BackendTracingHost*> host{nullptr};
        SpanText backend_name = SpanText::empty();
        std::atomic<ggml_backend_set_command_timing_tag_t> set_tag{nullptr};
        std::atomic<ggml_backend_set_trace_span_callback_t> set_span_cb{nullptr};
        std::atomic<ggml_backend_set_command_timing_callback_t> set_timing_cb{nullptr};
    };

    class CallbackGuard;

    // NOLINTBEGIN(skippy-no-raw-pointer): ggml and llama C ABI callback signatures require pointer parameters
    static void forward_llama_span(const llama_trace_span* span, void* user_data) noexcept;
    static void forward_backend_span(const ggml_backend_trace_span* span, void* user_data) noexcept;
    static void forward_buffer_event(const ggml_backend_buffer_event* event,
                                     void* user_data) noexcept;
    static void forward_command_timing(const ggml_backend_command_timing* timing,
                                       void* user_data) noexcept;
    // NOLINTEND(skippy-no-raw-pointer)

    void on_llama_span(const llama_trace_span& span) noexcept;
    void on_backend_span(const ggml_backend_trace_span& span) noexcept;
    void on_buffer_event(const ggml_backend_buffer_event& event) noexcept;
    void on_command_timing(const ggml_backend_command_timing& timing,
                           SpanText backend_name) noexcept;

    // `collector_` and `backend_slots_` are declared before `enabled_` /
    // `active_callbacks_`; ~BackendTracingHost calls `disable()` first so all
    // callbacks stop before any member tears down.
    TraceCollector collector_;
    std::array<BackendSlot, kMaxTracingBackends> backend_slots_{};
    std::atomic<std::int64_t> span_install_unix_ns_{0};
    std::atomic<std::size_t> timing_backend_count_{0};
    std::atomic<std::uint64_t> active_callbacks_{0};
    std::atomic<bool> enabled_{false};
};

static_assert(!std::is_copy_constructible_v<BackendTracingHost>);
static_assert(!std::is_copy_assignable_v<BackendTracingHost>);
static_assert(!std::is_move_constructible_v<BackendTracingHost>);
static_assert(!std::is_move_assignable_v<BackendTracingHost>);
static_assert(std::is_nothrow_destructible_v<BackendTracingHost>);

} // namespace skippy::llama
