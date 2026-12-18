#pragma once

// How the requests of a wave are sampled. `sample_threads` selects the
// executor; a new strategy is a new implementation and a new case in
// `with_sample_executor`.
//
// Ownership: stateless (`InlineSampleExecutor`) or carries only the caller's
// thread-cap value (`PooledSampleExecutor`); dispatches into `TaskPool::shared()`.
// Threading: `InlineSampleExecutor` runs on the calling thread;
// `PooledSampleExecutor` is thread-safe (`TaskPool::shared()` serialises runs).
//
// No dependency on any native library.

#include "task_pool.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <ranges>
#include <string_view>
#include <utility>

namespace skippy {

class SampleExecutor {
public:
    virtual ~SampleExecutor() = default;

    /// Names the executor on the wave's trace span.
    [[nodiscard]] virtual std::string_view name() const noexcept = 0;
    /// Runs `task` for every index below `count` and returns once all have run.
    virtual void run(std::size_t count, const TaskPool::TaskFn& task) const = 0;
};

/// The calling thread samples every request in turn.
class InlineSampleExecutor final : public SampleExecutor {
public:
    [[nodiscard]] std::string_view name() const noexcept override { return "inline"; }
    void run(std::size_t count, const TaskPool::TaskFn& task) const override {
        std::ranges::for_each(std::views::iota(std::size_t{0}, count),
                              [&](std::size_t index) { task(index, false); });
    }
};

/// The calling thread and helpers from the shared pool, `threads` at most;
/// `0` is as many as the wave and the hardware allow.
class PooledSampleExecutor final : public SampleExecutor {
public:
    explicit PooledSampleExecutor(std::uint32_t threads) noexcept : threads_{threads} {}

    [[nodiscard]] std::string_view name() const noexcept override { return "pool"; }
    void run(std::size_t count, const TaskPool::TaskFn& task) const override {
        const std::size_t max_helpers =
            threads_ == 0 ? std::numeric_limits<std::size_t>::max() : threads_ - 1U;
        TaskPool::shared().run(count, task, max_helpers);
    }

private:
    std::uint32_t threads_;
};

/// Calls `use(executor)` with the executor `sample_threads` selects: `0` the
/// pool at its widest, `1` the calling thread alone, `N` the pool with `N`
/// threads at most.
template <typename Use>
decltype(auto) with_sample_executor(std::uint32_t sample_threads, Use&& use) {
    if (sample_threads == 1) {
        const InlineSampleExecutor executor;
        return std::forward<Use>(use)(executor);
    }
    const PooledSampleExecutor executor{sample_threads};
    return std::forward<Use>(use)(executor);
}

} // namespace skippy
