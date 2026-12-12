#pragma once

// Native llama.cpp runtime-event bridge: wraps `llama_set_runtime_event_callback`,
// `llama_clear_runtime_event_callback`, and `llama_emit_runtime_event_v1` with
// lock-free atomic dispatch and integrates with `skippy::RuntimeEventBus`.
//
// Ownership:
//   RuntimeEventHost    copy-deleted, move-deleted owner holding a
//                       `skippy::RuntimeEventBus`. `enable()` registers
//                       `this` as `llama_set_runtime_event_callback` `user_data`;
//                       `disable()` and the destructor call
//                       `llama_clear_runtime_event_callback()`, which quiesces
//                       all in-flight callbacks before destroying members.
//   to_llama_runtime_event_v1(spec)
//                       the returned `llama_runtime_event_v1::detail_ptr`
//                       borrows `spec.detail` for the lifetime of `spec`.
//
// Threading:
//   `RuntimeEventHost` is a copy-deleted, move-deleted owner; *thread-safe;
//   lock-free callback dispatch* (`forward_runtime_event` never blocks, locks,
//   or allocates; callbacks run on native loader/worker threads and dispatch
//   directly into the owned `RuntimeEventBus`).

#include "../events.h"
#include "llama.h"
#include "skippy/poison.h"

#include <atomic>
#include <cstdint>
#include <optional>
#include <type_traits>

namespace skippy::llama {

/// Converts a raw native `llama_runtime_event_v1` into an `EventDispatchSpec`,
/// returning `std::nullopt` if any domain enum discriminant is outside the known
/// `skippy::events` domain or `struct_size` is smaller than the base layout.
[[nodiscard]] std::optional<EventDispatchSpec>
to_event_dispatch_spec(const llama_runtime_event_v1& event) noexcept;

/// Converts `spec` into a `llama_runtime_event_v1` whose `detail_ptr` borrows
/// `spec.detail` (valid while `spec` remains alive and unmoved).
[[nodiscard]] llama_runtime_event_v1
to_llama_runtime_event_v1(const EventDispatchSpec& spec) noexcept;

// NOLINTBEGIN(skippy-no-raw-pointer): llama_runtime_event_cb C ABI requires callback and opaque user_data pointers
void set_runtime_event_callback(llama_runtime_event_cb cb, void* user_data) noexcept;
void clear_runtime_event_callback() noexcept;
// NOLINTEND(skippy-no-raw-pointer)

void emit_runtime_event_v1(const llama_runtime_event_v1& event) noexcept;

/// Lock-free native runtime-event host bridging `llama.h` runtime-event hooks
/// into `skippy::RuntimeEventBus`.
class RuntimeEventHost {
public:
    RuntimeEventHost() noexcept = default;
    ~RuntimeEventHost() noexcept;

    RuntimeEventHost(const RuntimeEventHost&) = delete;
    RuntimeEventHost& operator=(const RuntimeEventHost&) = delete;
    RuntimeEventHost(RuntimeEventHost&&) = delete;
    RuntimeEventHost& operator=(RuntimeEventHost&&) = delete;

    /// Registers this host as the active `llama_runtime_event_cb`. Idempotent
    /// when already enabled.
    void enable() noexcept;

    /// Unregisters the native callback and waits (via `llama_clear_runtime_event_callback`)
    /// until all in-flight invocations have returned.
    void disable() noexcept;

    [[nodiscard]] bool enabled() const noexcept { return enabled_.load(std::memory_order_acquire); }

    /// View into `bus_`.
    [[nodiscard]] RuntimeEventBus& bus() & noexcept { return bus_; }
    [[nodiscard]] const RuntimeEventBus& bus() const& noexcept { return bus_; }
    RuntimeEventBus& bus() &&
        SKIPPY_DELETE("RuntimeEventHost::bus borrows the host; name the owner first");
    const RuntimeEventBus&
    bus() const&& SKIPPY_DELETE("RuntimeEventHost::bus borrows the host; name the owner first");

private:
    static void forward_runtime_event(
        void* user_data, // NOLINT(skippy-no-raw-pointer): llama_runtime_event_cb C ABI signature
        const llama_runtime_event_v1*
            event // NOLINT(skippy-no-raw-pointer): llama_runtime_event_cb C ABI signature
        ) noexcept;

    // `bus_` is declared before `enabled_` so ~RuntimeEventHost() disables the
    // native callback and quiesces in-flight calls before `bus_` tears down.
    RuntimeEventBus bus_;
    std::atomic<bool> enabled_{false};
};

static_assert(!std::is_copy_constructible_v<RuntimeEventHost>);
static_assert(!std::is_copy_assignable_v<RuntimeEventHost>);
static_assert(!std::is_move_constructible_v<RuntimeEventHost>);
static_assert(!std::is_move_assignable_v<RuntimeEventHost>);
static_assert(std::is_nothrow_destructible_v<RuntimeEventHost>);

} // namespace skippy::llama
