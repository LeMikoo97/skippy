#include "events.h"

#include <algorithm>
#include <atomic>
#include <bit>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <optional>
#include <ranges>
#include <span>
#include <vector>

namespace skippy {
namespace {

constexpr std::size_t kRingMask = kEventRingCapacity - 1;
static_assert(sizeof(std::size_t) == sizeof(std::ptrdiff_t));

struct CallbackFrame {
    // NOLINTNEXTLINE(skippy-no-raw-pointer): non-owning bus address used solely as an identity tag for re-entrancy detection
    const RuntimeEventBus* bus = nullptr;
    // NOLINTNEXTLINE(skippy-no-raw-pointer): stack-pinned link to enclosing callback frame on this thread
    CallbackFrame* prev = nullptr;
};

// NOLINTBEGIN(skippy-no-process-wide-state,skippy-no-raw-pointer): per-thread callback stack head for same-bus re-entrancy detection
thread_local CallbackFrame* t_active_callbacks = nullptr;
// NOLINTEND(skippy-no-process-wide-state,skippy-no-raw-pointer)

[[nodiscard]] bool in_active_callback(const RuntimeEventBus& bus) noexcept {
    // NOLINTNEXTLINE(skippy-no-raw-pointer): cursor over stack-pinned thread-local frames
    const CallbackFrame* frame = t_active_callbacks;
    // NOLINTNEXTLINE(skippy-no-raw-loops): walks intrusive stack-pinned thread-local frame list
    while (frame != nullptr) {
        if (frame->bus == &bus) return true;
        frame = frame->prev;
    }
    return false;
}

class CallbackDepthGuard {
public:
    explicit CallbackDepthGuard(const RuntimeEventBus& bus) noexcept
        : frame_{.bus = &bus, .prev = t_active_callbacks} {
        t_active_callbacks = &frame_;
    }

    ~CallbackDepthGuard() noexcept { t_active_callbacks = frame_.prev; }

    CallbackDepthGuard(const CallbackDepthGuard&) = delete;
    CallbackDepthGuard& operator=(const CallbackDepthGuard&) = delete;
    CallbackDepthGuard(CallbackDepthGuard&&) = delete;
    CallbackDepthGuard& operator=(CallbackDepthGuard&&) = delete;

private:
    CallbackFrame frame_;
};

class LifecycleGuard {
public:
    explicit LifecycleGuard(std::atomic_flag& flag) noexcept : flag_{flag} {
        // NOLINTNEXTLINE(skippy-no-raw-loops): atomic flag wait-acquire loop for reporter lifecycle serialization
        while (flag_.test_and_set(std::memory_order_acquire)) {
            flag_.wait(true, std::memory_order_relaxed);
        }
    }

    ~LifecycleGuard() noexcept {
        flag_.clear(std::memory_order_release);
        flag_.notify_one();
    }

    LifecycleGuard(const LifecycleGuard&) = delete;
    LifecycleGuard& operator=(const LifecycleGuard&) = delete;
    LifecycleGuard(LifecycleGuard&&) = delete;
    LifecycleGuard& operator=(LifecycleGuard&&) = delete;

private:
    std::atomic_flag& flag_;
};

class InFlightGuard {
public:
    explicit InFlightGuard(std::atomic<std::size_t>& in_flight) noexcept : in_flight_{in_flight} {}

    ~InFlightGuard() noexcept {
        if (in_flight_.fetch_sub(1, std::memory_order_seq_cst) == 1U) {
            in_flight_.notify_all();
        }
    }

    InFlightGuard(const InFlightGuard&) = delete;
    InFlightGuard& operator=(const InFlightGuard&) = delete;
    InFlightGuard(InFlightGuard&&) = delete;
    InFlightGuard& operator=(InFlightGuard&&) = delete;

private:
    std::atomic<std::size_t>& in_flight_;
};

[[nodiscard]] std::uint64_t now_mono_ns() noexcept {
    const auto elapsed = std::chrono::steady_clock::now().time_since_epoch();
    const auto ns = std::chrono::duration_cast<std::chrono::nanoseconds>(elapsed).count();
    if (ns <= 0) return 0;
    return static_cast<std::uint64_t>(ns); // bounded by: ns > 0 checked above
}

} // namespace

// NOLINTBEGIN(skippy-no-raw-pointer): opaque caller context pointer forwarded to CallbackFn
std::expected<RuntimeEventReporter, EventBusError>
RuntimeEventReporter::make(CallbackFn callback, void* user_data) noexcept {
    if (callback == nullptr) {
        return std::unexpected(EventBusError::InvalidReporter);
    }
    return RuntimeEventReporter{callback, user_data};
}
// NOLINTEND(skippy-no-raw-pointer)

RuntimeEventBus::RuntimeEventBus() noexcept {
    RuntimeEventBus& self = *this;
    std::ranges::for_each(std::views::iota(std::size_t{0}, kEventRingCapacity),
                          [&self](std::size_t index) noexcept {
                              self.slots_[index].seq.store(index, std::memory_order_relaxed);
                          });
}

RuntimeEventBus::~RuntimeEventBus() noexcept { clear_reporter(); }

void RuntimeEventBus::quiesce() noexcept {
    admitting_.store(false, std::memory_order_seq_cst);
    // NOLINTNEXTLINE(skippy-no-raw-loops): atomic wait loop for in-flight callback quiescence
    for (std::size_t active = in_flight_.load(std::memory_order_seq_cst); active != 0U;
         active = in_flight_.load(std::memory_order_seq_cst)) {
        in_flight_.wait(active, std::memory_order_seq_cst);
    }
}

std::expected<void, EventBusError>
RuntimeEventBus::set_reporter(RuntimeEventReporter reporter) noexcept {
    if (in_active_callback(*this)) {
        return std::unexpected(EventBusError::ReentrancyForbidden);
    }
    const LifecycleGuard guard{lifecycle_lock_};
    quiesce();
    callback_ = reporter.callback();
    user_data_ = reporter.user_data();
    admitting_.store(true, std::memory_order_seq_cst);
    return {};
}

void RuntimeEventBus::clear_reporter() noexcept {
    if (in_active_callback(*this)) {
        admitting_.store(false, std::memory_order_seq_cst);
        return;
    }
    const LifecycleGuard guard{lifecycle_lock_};
    quiesce();
    callback_ = nullptr;
    user_data_ = nullptr;
}

bool RuntimeEventBus::has_reporter() const noexcept {
    return admitting_.load(std::memory_order_acquire);
}

RuntimeEventRecord RuntimeEventBus::make_record(const EventDispatchSpec& spec) noexcept {
    return RuntimeEventRecord{
        .abi_version = kRuntimeEventAbiVersion,
        .category = spec.category,
        .kind = spec.kind,
        .emitter = spec.emitter,
        .sequence = next_sequence_.fetch_add(1, std::memory_order_relaxed),
        .timestamp_mono_ns = now_mono_ns(),
        .ids = spec.ids,
        .progress = spec.progress,
        .failure_code = spec.failure_code,
        .status = spec.status,
        .detail = spec.detail,
        .summaries = spec.summaries,
    };
}

bool RuntimeEventBus::try_enqueue_ring(const RuntimeEventRecord& record) noexcept {
    std::size_t pos = enqueue_pos_.load(std::memory_order_relaxed);
    // NOLINTNEXTLINE(skippy-no-raw-loops): Vyukov bounded MPMC ring enqueue CAS retry loop
    for (;;) {
        RingSlot& slot = slots_[pos & kRingMask];
        const std::size_t seq = slot.seq.load(std::memory_order_acquire);
        const auto diff = std::bit_cast<std::ptrdiff_t>(seq - pos);
        if (diff == 0) {
            if (enqueue_pos_.compare_exchange_weak(pos, pos + 1U, std::memory_order_relaxed)) {
                slot.record = record;
                slot.seq.store(pos + 1U, std::memory_order_release);
                return true;
            }
        } else if (diff < 0) {
            return false;
        } else {
            pos = enqueue_pos_.load(std::memory_order_relaxed);
        }
    }
}

void RuntimeEventBus::dispatch(const EventDispatchSpec& spec) noexcept {
    const RuntimeEventRecord record = make_record(spec);
    if (admitting_.load(std::memory_order_acquire)) {
        in_flight_.fetch_add(1, std::memory_order_seq_cst);
        const InFlightGuard flight_guard{in_flight_};
        if (admitting_.load(std::memory_order_seq_cst)) {
            const RuntimeEventReporter::CallbackFn callback = callback_;
            // NOLINTNEXTLINE(skippy-no-raw-pointer): opaque caller context pointer forwarded to CallbackFn
            void* const user_data = user_data_;
            if (callback != nullptr) {
                const CallbackDepthGuard depth_guard{*this};
                callback(record, user_data);
                return;
            }
        }
    }
    if (!try_enqueue_ring(record)) {
        dropped_.fetch_add(1, std::memory_order_relaxed);
    }
}

bool RuntimeEventBus::enqueue(const EventDispatchSpec& spec) noexcept {
    const RuntimeEventRecord record = make_record(spec);
    if (!try_enqueue_ring(record)) {
        dropped_.fetch_add(1, std::memory_order_relaxed);
        return false;
    }
    return true;
}

std::optional<RuntimeEventRecord> RuntimeEventBus::try_pop() noexcept {
    std::size_t pos = dequeue_pos_.load(std::memory_order_relaxed);
    // NOLINTNEXTLINE(skippy-no-raw-loops): Vyukov bounded MPMC ring dequeue CAS retry loop
    for (;;) {
        RingSlot& slot = slots_[pos & kRingMask];
        const std::size_t seq = slot.seq.load(std::memory_order_acquire);
        const auto diff = std::bit_cast<std::ptrdiff_t>(seq - (pos + 1U));
        if (diff == 0) {
            if (dequeue_pos_.compare_exchange_weak(pos, pos + 1U, std::memory_order_relaxed)) {
                const RuntimeEventRecord out = slot.record;
                slot.seq.store(pos + kEventRingCapacity, std::memory_order_release);
                return out;
            }
        } else if (diff < 0) {
            return std::nullopt;
        } else {
            pos = dequeue_pos_.load(std::memory_order_relaxed);
        }
    }
}

std::size_t RuntimeEventBus::drain(std::span<RuntimeEventRecord> out) noexcept {
    std::size_t count = 0;
    RuntimeEventBus& self = *this;
    (void)std::ranges::all_of(out, [&self, &count](RuntimeEventRecord& slot) noexcept {
        const auto item = self.try_pop();
        if (!item.has_value()) return false;
        slot = *item;
        ++count;
        return true;
    });
    return count;
}

std::vector<RuntimeEventRecord> RuntimeEventBus::drain(std::size_t max_count) {
    std::vector<RuntimeEventRecord> result;
    result.reserve(std::min(max_count, kEventRingCapacity));
    RuntimeEventBus& self = *this;
    (void)std::ranges::all_of(std::views::iota(std::size_t{0}, max_count),
                              [&self, &result](std::size_t) {
                                  const auto item = self.try_pop();
                                  if (!item.has_value()) return false;
                                  result.push_back(*item);
                                  return true;
                              });
    return result;
}

std::uint64_t RuntimeEventBus::dropped_count() const noexcept {
    return dropped_.load(std::memory_order_relaxed);
}

} // namespace skippy
