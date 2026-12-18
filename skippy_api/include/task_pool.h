#pragma once

// Helper threads that outlive a call. A decode step samples one token for
// every request of a wave; starting and joining a thread per request per step
// costs more than the sampling it spreads, and has no bound.
//
// Ownership, top down:
//   TaskPool   owns helper `std::thread`s up to `ceiling_`; joined in ~TaskPool().
//   task_      non-owning `std::optional<std::reference_wrapper<const TaskFn>>`
//              borrowed only while `state_` is active and `working_` is drained
//              before teardown.
// Threading: thread-safe; concurrent `run()` callers take turns via `turn_`, and
// `helpers()` reads an atomic count.
//
// Lock-free synchronization: pure C++23 atomics (`std::atomic<std::uint64_t>::wait()` /
// `notify_all()`, `std::atomic_flag` turn lock with `wait()` / `notify_one()`).
// Zero mutexes or condition variables.
//
// No dependency on any native library.

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <functional>
#include <optional>
#include <thread>
#include <vector>

namespace skippy {

class TaskPool {
public:
    /// `on_helper`: the task runs on a pool thread, not the thread that called `run()`.
    using TaskFn = std::function<void(std::size_t index, bool on_helper)>;

    /// `ceiling`: the most helper threads the pool ever starts.
    explicit TaskPool(std::size_t ceiling) noexcept;
    ~TaskPool();

    TaskPool(const TaskPool&) = delete;
    TaskPool& operator=(const TaskPool&) = delete;
    TaskPool(TaskPool&&) = delete;
    TaskPool& operator=(TaskPool&&) = delete;

    /// The pool every caller shares. Its ceiling is one helper per spare
    /// hardware thread (`max(1, hardware_concurrency) - 1`).
    static TaskPool& shared();

    [[nodiscard]] std::size_t ceiling() const noexcept { return ceiling_; }
    /// Helper threads started so far.
    [[nodiscard]] std::size_t helpers() const noexcept {
        return helper_count_.load(std::memory_order_acquire);
    }

    /// Runs `task` for every index below `count` and returns once all have run,
    /// on the calling thread and at most `max_helpers` helpers. Helpers start
    /// the first time a run can use them: a run of `n` tasks uses `n - 1` at
    /// most. Rethrows the first exception a task threw. Calls from different
    /// threads take turns.
    void run(std::size_t count, const TaskFn& task, std::size_t max_helpers);

private:
    void serve(std::size_t ordinal);
    void spawn_helpers(std::size_t wanted);
    void work_loop(const TaskFn& fn, std::size_t count, bool on_helper) noexcept;
    void execute_one(const TaskFn& fn, std::size_t index, bool on_helper) noexcept;

    const std::size_t ceiling_;
    std::atomic_flag turn_;
    // Bits: 0 = active, 63 = stopping, 1..62 = monotonic run sequence.
    std::atomic<std::uint64_t> state_{0};
    std::atomic<std::size_t> working_{0};
    std::atomic<std::size_t> next_{0};
    std::atomic<std::size_t> pending_{0};
    std::atomic<std::size_t> allowed_{0};
    std::atomic<std::size_t> helper_count_{0};
    std::optional<std::reference_wrapper<const TaskFn>> task_;
    std::size_t count_ = 0;
    std::uint64_t run_seq_ = 0;
    std::atomic_flag exception_claimed_;
    std::exception_ptr failure_;
    // Grown only under `turn_`; joined in ~TaskPool().
    std::vector<std::thread> threads_;
};

} // namespace skippy
