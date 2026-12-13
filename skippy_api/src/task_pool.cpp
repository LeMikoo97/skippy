#include "task_pool.h"

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <functional>
#include <ranges>
#include <system_error>
#include <thread>
#include <utility>

namespace skippy {
namespace {

constexpr std::uint64_t kActiveBit = std::uint64_t{1};
constexpr std::uint64_t kStoppingBit = std::uint64_t{1} << 63U;
constexpr std::uint64_t kRunSeqMask = (std::uint64_t{1} << 62U) - 1U;

class TurnGuard {
public:
    explicit TurnGuard(std::atomic_flag& flag) noexcept : flag_{flag} {
        // NOLINTNEXTLINE(skippy-no-raw-loops): atomic flag wait-acquire loop for run() turn serialization
        while (flag_.test_and_set(std::memory_order_acquire)) {
            flag_.wait(true, std::memory_order_relaxed);
        }
    }

    ~TurnGuard() {
        flag_.clear(std::memory_order_release);
        flag_.notify_one();
    }

    TurnGuard(const TurnGuard&) = delete;
    TurnGuard& operator=(const TurnGuard&) = delete;
    TurnGuard(TurnGuard&&) = delete;
    TurnGuard& operator=(TurnGuard&&) = delete;

private:
    std::atomic_flag& flag_;
};

} // namespace

TaskPool::TaskPool(std::size_t ceiling) noexcept : ceiling_{ceiling} {}

TaskPool::~TaskPool() {
    state_.fetch_or(kStoppingBit, std::memory_order_seq_cst);
    state_.notify_all();
    std::ranges::for_each(threads_, [](std::thread& thread) { thread.join(); });
}

TaskPool& TaskPool::shared() {
    // NOLINTNEXTLINE(skippy-no-process-wide-state): process-wide shared sampling pool matching skippy_task_pool::shared()
    static TaskPool pool{
        static_cast<std::size_t>(std::max(1U, std::thread::hardware_concurrency())) - 1U};
    return pool;
}

void TaskPool::spawn_helpers(std::size_t wanted) {
    const std::size_t current = threads_.size();
    if (wanted <= current) return;
    TaskPool& self = *this;
    // NOLINTBEGIN(bugprone-empty-catch): helpers that started plus caller still run all tasks
    try {
        std::ranges::for_each(std::views::iota(current, wanted), [&self](std::size_t ordinal) {
            self.threads_.emplace_back([&self, ordinal] { self.serve(ordinal); });
        });
    } catch (const std::system_error&) {
    }
    // NOLINTEND(bugprone-empty-catch)
    helper_count_.store(threads_.size(), std::memory_order_release);
}

void TaskPool::execute_one(const TaskFn& fn, std::size_t index, bool on_helper) noexcept {
    std::exception_ptr thrown;
    try {
        fn(index, on_helper);
    } catch (...) {
        thrown = std::current_exception();
    }
    if (thrown && !exception_claimed_.test_and_set(std::memory_order_acq_rel)) {
        failure_ = std::move(thrown);
    }
    if (pending_.fetch_sub(1, std::memory_order_acq_rel) == 1) {
        pending_.notify_all();
    }
}

void TaskPool::work_loop(const TaskFn& fn, std::size_t count, bool on_helper) noexcept {
    // NOLINTNEXTLINE(skippy-no-raw-loops): lock-free task-claim loop via atomic fetch_add
    for (;;) {
        if (next_.load(std::memory_order_relaxed) >= count) break;
        const std::size_t index = next_.fetch_add(1, std::memory_order_relaxed);
        if (index >= count) break;
        execute_one(fn, index, on_helper);
    }
}

void TaskPool::run(std::size_t count, const TaskFn& task, std::size_t max_helpers) {
    if (count == 0) return;

    const TurnGuard guard{turn_};
    const std::size_t wanted = std::min({max_helpers, ceiling_, count - 1});
    spawn_helpers(wanted);

    if (wanted == 0 || threads_.empty()) {
        std::exception_ptr first_error;
        std::ranges::for_each(std::views::iota(std::size_t{0}, count), [&](std::size_t index) {
            try {
                task(index, false);
            } catch (...) {
                if (!first_error) first_error = std::current_exception();
            }
        });
        if (first_error) std::rethrow_exception(first_error);
        return;
    }

    task_.emplace(std::cref(task));
    count_ = count;
    next_.store(0, std::memory_order_relaxed);
    pending_.store(count, std::memory_order_relaxed);
    allowed_.store(wanted, std::memory_order_relaxed);
    exception_claimed_.clear(std::memory_order_relaxed);
    failure_ = nullptr;

    run_seq_ = (run_seq_ + 1U) & kRunSeqMask;
    if (run_seq_ == 0U) run_seq_ = 1U;
    state_.store((run_seq_ << 1U) | kActiveBit, std::memory_order_seq_cst);
    state_.notify_all();

    work_loop(task, count, false);

    // NOLINTNEXTLINE(skippy-no-raw-loops): atomic wait loop until all tasks in this run finish
    for (std::size_t rem = pending_.load(std::memory_order_acquire); rem != 0;
         rem = pending_.load(std::memory_order_acquire)) {
        pending_.wait(rem, std::memory_order_acquire);
    }

    // Leave the active state and wait for every helper mid-handshake to exit
    // before tearing down `task_` (`0041` helper-only-active-run invariant).
    state_.store(run_seq_ << 1U, std::memory_order_seq_cst);
    // NOLINTNEXTLINE(skippy-no-raw-loops): atomic wait loop for helper quiescence before teardown
    for (std::size_t active = working_.load(std::memory_order_seq_cst); active != 0;
         active = working_.load(std::memory_order_seq_cst)) {
        working_.wait(active, std::memory_order_seq_cst);
    }

    task_.reset();
    std::exception_ptr error = std::exchange(failure_, nullptr);
    if (error) std::rethrow_exception(error);
}

void TaskPool::serve(std::size_t ordinal) {
    std::uint64_t last_seen_run = 0;
    // NOLINTNEXTLINE(skippy-no-raw-loops): helper event loop sleeping on atomic state_
    for (;;) {
        const std::uint64_t s = state_.load(std::memory_order_acquire);
        if ((s & kStoppingBit) != 0U) return;

        const std::uint64_t run_seq = (s & ~kStoppingBit) >> 1U;
        const bool active = (s & kActiveBit) != 0U;
        if (!active || run_seq == last_seen_run ||
            ordinal >= allowed_.load(std::memory_order_relaxed)) {
            state_.wait(s, std::memory_order_acquire);
            continue;
        }

        working_.fetch_add(1, std::memory_order_seq_cst);
        if (state_.load(std::memory_order_seq_cst) != s) {
            if (working_.fetch_sub(1, std::memory_order_seq_cst) == 1) {
                working_.notify_all();
            }
            continue;
        }

        if (ordinal < allowed_.load(std::memory_order_relaxed)) {
            last_seen_run = run_seq;
            if (task_.has_value()) {
                work_loop(task_->get(), count_, true);
            }
        }

        if (working_.fetch_sub(1, std::memory_order_seq_cst) == 1) {
            working_.notify_all();
        }
    }
}

} // namespace skippy
