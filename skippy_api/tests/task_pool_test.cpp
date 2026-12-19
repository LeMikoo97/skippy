#include "sample_executor.h"
#include "task_pool.h"

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <ranges>
#include <stdexcept>
#include <string>
#include <thread>
#include <type_traits>
#include <vector>

namespace {

static_assert(!std::is_copy_constructible_v<skippy::TaskPool>);
static_assert(!std::is_copy_assignable_v<skippy::TaskPool>);
static_assert(!std::is_move_constructible_v<skippy::TaskPool>);
static_assert(!std::is_move_assignable_v<skippy::TaskPool>);
static_assert(std::is_nothrow_destructible_v<skippy::TaskPool>);

// Lock-free set of seen thread IDs, avoiding std::mutex in tests as well.
class ThreadRegistry {
public:
    void record_current() noexcept {
        const std::size_t tag = std::hash<std::thread::id>{}(std::this_thread::get_id()) | 1U;
        for (std::atomic<std::size_t>& slot : slots_) {
            std::size_t expected = 0;
            if (slot.load(std::memory_order_acquire) == tag) return;
            if (slot.compare_exchange_strong(expected, tag, std::memory_order_acq_rel)) return;
            if (expected == tag) return;
        }
    }

    [[nodiscard]] std::size_t count() const noexcept {
        return static_cast<std::size_t>(
            std::ranges::count_if(slots_, [](const std::atomic<std::size_t>& slot) {
                return slot.load(std::memory_order_acquire) != 0U;
            }));
    }

    [[nodiscard]] bool contains_current() const noexcept {
        const std::size_t tag = std::hash<std::thread::id>{}(std::this_thread::get_id()) | 1U;
        return std::ranges::any_of(slots_, [tag](const std::atomic<std::size_t>& slot) {
            return slot.load(std::memory_order_acquire) == tag;
        });
    }

private:
    std::array<std::atomic<std::size_t>, 64> slots_{};
};

TEST(TaskPoolTest, EveryIndexRunsOnce) {
    skippy::TaskPool pool{3};
    for (int round = 0; round < 200; ++round) {
        std::vector<std::atomic<int>> hits(17);
        pool.run(hits.size(), [&](std::size_t index, bool) { ++hits[index]; }, 3);
        EXPECT_TRUE(
            std::ranges::all_of(hits, [](const std::atomic<int>& hit) { return hit == 1; }));
    }
}

TEST(TaskPoolTest, ThreadsAreBoundedAndReused) {
    skippy::TaskPool pool{3};
    ThreadRegistry seen;
    std::atomic<int> running{0};
    std::atomic<int> most{0};
    std::atomic<int> on_helpers{0};

    for (int round = 0; round < 300; ++round) {
        pool.run(
            16,
            [&](std::size_t, bool on_helper) {
                const int now = ++running;
                int before = most.load(std::memory_order_relaxed);
                while (now > before && !most.compare_exchange_weak(before, now)) {
                }
                if (on_helper) ++on_helpers;
                seen.record_current();
                std::this_thread::yield();
                --running;
            },
            3);
    }

    EXPECT_EQ(pool.helpers(), 3U);
    EXPECT_LE(seen.count(), pool.helpers() + 1U);
    EXPECT_LE(most.load(), static_cast<int>(pool.helpers()) + 1);
    EXPECT_GT(on_helpers.load(), 0);
    EXPECT_TRUE(seen.contains_current());
}

TEST(TaskPoolTest, PoolWithoutHelpersRunsOnCaller) {
    skippy::TaskPool pool{0};
    int sum = 0;
    pool.run(
        10,
        [&](std::size_t index, bool on_helper) {
            EXPECT_FALSE(on_helper);
            sum += static_cast<int>(index);
        },
        8);
    EXPECT_EQ(sum, 45);
    EXPECT_EQ(pool.helpers(), 0U);
    pool.run(0, [&](std::size_t, bool) { ADD_FAILURE() << "count == 0 must not run tasks"; }, 8);
}

TEST(TaskPoolTest, ExceptionReachesCallerAndPoolKeepsWorking) {
    skippy::TaskPool pool{2};
    std::atomic<int> ran{0};
    bool caught = false;
    try {
        pool.run(
            8,
            [&](std::size_t index, bool) {
                ++ran;
                if (index == 3) throw std::runtime_error("task 3");
            },
            2);
    } catch (const std::runtime_error& error) {
        caught = std::string(error.what()) == "task 3";
    }
    EXPECT_TRUE(caught);
    EXPECT_EQ(ran.load(), 8);

    // Inline path (max_helpers == 0) also runs every task and rethrows the first exception.
    std::atomic<int> inline_ran{0};
    bool caught_inline = false;
    try {
        pool.run(
            5,
            [&](std::size_t index, bool on_helper) {
                EXPECT_FALSE(on_helper);
                ++inline_ran;
                if (index == 1) throw std::runtime_error("first");
                if (index == 4) throw std::runtime_error("second");
            },
            0);
    } catch (const std::runtime_error& error) {
        caught_inline = std::string(error.what()) == "first";
    }
    EXPECT_TRUE(caught_inline);
    EXPECT_EQ(inline_ran.load(), 5);

    std::atomic<int> again{0};
    pool.run(8, [&](std::size_t, bool) { ++again; }, 2);
    EXPECT_EQ(again.load(), 8);
}

TEST(TaskPoolTest, CallersOnDifferentThreadsTakeTurns) {
    skippy::TaskPool pool{2};
    std::atomic<int> total{0};
    std::vector<std::thread> callers;
    callers.reserve(4);
    for (int c = 0; c < 4; ++c) {
        callers.emplace_back([&] {
            for (int r = 0; r < 100; ++r) {
                pool.run(5, [&](std::size_t, bool) { ++total; }, 2);
            }
        });
    }
    std::ranges::for_each(callers, [](std::thread& caller) { caller.join(); });
    EXPECT_EQ(total.load(), 4 * 100 * 5);
}

TEST(TaskPoolTest, PoolGrowsToDemandAndHonoursEachRunsLimit) {
    skippy::TaskPool pool{6};
    EXPECT_EQ(pool.helpers(), 0U);
    pool.run(1, [](std::size_t, bool) {}, 6);
    EXPECT_EQ(pool.helpers(), 0U);
    pool.run(3, [](std::size_t, bool) {}, 6);
    EXPECT_EQ(pool.helpers(), 2U);
    pool.run(64, [](std::size_t, bool) {}, 100);
    EXPECT_EQ(pool.helpers(), 6U);

    std::atomic<int> running{0};
    std::atomic<int> most{0};
    for (int round = 0; round < 200; ++round) {
        pool.run(
            32,
            [&](std::size_t, bool) {
                const int now = ++running;
                int before = most.load(std::memory_order_relaxed);
                while (now > before && !most.compare_exchange_weak(before, now)) {
                }
                std::this_thread::yield();
                --running;
            },
            1);
    }
    EXPECT_LE(most.load(), 2);

    for (int round = 0; round < 200; ++round) {
        pool.run(32, [&](std::size_t, bool on_helper) { EXPECT_FALSE(on_helper); }, 0);
    }
}

TEST(TaskPoolTest, HelperWokenForWiderRunRespectsNextRunsLimit) {
    skippy::TaskPool pool{6};
    std::atomic<int> on_helpers_now{0};
    std::atomic<int> most_on_helpers{0};
    for (int round = 0; round < 2000; ++round) {
        pool.run(7, [](std::size_t, bool) {}, 6);
        pool.run(
            16,
            [&](std::size_t, bool on_helper) {
                if (!on_helper) return;
                const int now = ++on_helpers_now;
                int before = most_on_helpers.load(std::memory_order_relaxed);
                while (now > before && !most_on_helpers.compare_exchange_weak(before, now)) {
                }
                std::this_thread::yield();
                --on_helpers_now;
            },
            1);
    }
    EXPECT_LE(most_on_helpers.load(), 1);
}

TEST(TaskPoolTest, SampleThreadsSelectExecutor) {
    const auto name_of = [](std::uint32_t sample_threads) {
        return std::string(skippy::with_sample_executor(
            sample_threads,
            [](const skippy::SampleExecutor& executor) { return executor.name(); }));
    };
    EXPECT_EQ(name_of(0), "pool");
    EXPECT_EQ(name_of(1), "inline");
    EXPECT_EQ(name_of(4), "pool");

    std::vector<std::atomic<int>> hits(9);
    skippy::InlineSampleExecutor().run(hits.size(), [&](std::size_t index, bool on_helper) {
        EXPECT_FALSE(on_helper);
        ++hits[index];
    });
    skippy::PooledSampleExecutor(3).run(hits.size(),
                                        [&](std::size_t index, bool) { ++hits[index]; });
    skippy::PooledSampleExecutor(0).run(hits.size(),
                                        [&](std::size_t index, bool) { ++hits[index]; });
    EXPECT_TRUE(std::ranges::all_of(hits, [](const std::atomic<int>& hit) { return hit == 3; }));
    EXPECT_LE(skippy::TaskPool::shared().helpers(), skippy::TaskPool::shared().ceiling());
}

} // namespace
