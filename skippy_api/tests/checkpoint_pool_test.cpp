#include "checkpoint_pool.h"

#include "types.h"

#include <gmock/gmock.h>
#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <initializer_list>
#include <iterator>
#include <limits>
#include <memory>
#include <optional>
#include <ranges>
#include <span>
#include <thread>
#include <type_traits>
#include <utility>
#include <vector>

namespace {

using skippy::CacheSeqId;
using skippy::CheckpointBuffer;
using skippy::CheckpointByteCount;
using skippy::CheckpointPartBit;
using skippy::CheckpointPartMask;
using skippy::CheckpointPool;
using skippy::CheckpointPoolError;
using skippy::LaneBound;
using skippy::MemoryCacheCapabilities;
using skippy::MemoryCacheCapabilityBit;
using skippy::PinnedAllocator;
using skippy::PinnedFactorySpec;
using skippy::PoolReserveSpec;
using skippy::ResidentCellBudget;
using skippy::ResidentPrefixEntry;
using skippy::ResidentPrefixTable;
using skippy::Token;
using ::testing::ElementsAre;
using ::testing::IsEmpty;

// ---- T12 value type & owner static_assert contracts ------------------------

static_assert(!std::is_default_constructible_v<LaneBound>);
static_assert(!std::is_constructible_v<LaneBound, std::uint32_t>);
static_assert(std::is_trivially_copyable_v<LaneBound>);

static_assert(!std::is_default_constructible_v<CacheSeqId>);
static_assert(!std::is_constructible_v<CacheSeqId, std::int32_t>);
static_assert(!std::is_constructible_v<CacheSeqId, std::int32_t, LaneBound>);
static_assert(std::is_trivially_copyable_v<CacheSeqId>);

static_assert(!std::is_default_constructible_v<CheckpointByteCount>);
static_assert(!std::is_constructible_v<CheckpointByteCount, std::uint64_t>);
static_assert(std::is_trivially_copyable_v<CheckpointByteCount>);

static_assert(std::is_trivially_copyable_v<PoolReserveSpec>);
static_assert(std::is_trivially_copyable_v<ResidentCellBudget>);

static_assert(!std::is_default_constructible_v<MemoryCacheCapabilities>);
static_assert(!std::is_constructible_v<MemoryCacheCapabilities, std::uint32_t>);
static_assert(std::is_trivially_copyable_v<MemoryCacheCapabilities>);

static_assert(!std::is_default_constructible_v<CheckpointPartMask>);
static_assert(!std::is_constructible_v<CheckpointPartMask, std::uint32_t>);
static_assert(std::is_trivially_copyable_v<CheckpointPartMask>);

static_assert(!std::is_copy_constructible_v<CheckpointBuffer>);
static_assert(!std::is_copy_assignable_v<CheckpointBuffer>);
static_assert(std::is_nothrow_move_constructible_v<CheckpointBuffer>);
static_assert(std::is_nothrow_move_assignable_v<CheckpointBuffer>);
static_assert(std::is_nothrow_destructible_v<CheckpointBuffer>);

static_assert(!std::is_copy_constructible_v<CheckpointPool>);
static_assert(!std::is_copy_assignable_v<CheckpointPool>);
static_assert(std::is_nothrow_move_constructible_v<CheckpointPool>);
static_assert(std::is_nothrow_move_assignable_v<CheckpointPool>);
static_assert(std::is_nothrow_destructible_v<CheckpointPool>);

static_assert(!std::is_copy_constructible_v<ResidentPrefixEntry>);
static_assert(!std::is_copy_assignable_v<ResidentPrefixEntry>);
static_assert(std::is_nothrow_move_constructible_v<ResidentPrefixEntry>);
static_assert(std::is_nothrow_move_assignable_v<ResidentPrefixEntry>);
static_assert(std::is_nothrow_destructible_v<ResidentPrefixEntry>);

static_assert(!std::is_copy_constructible_v<ResidentPrefixTable>);
static_assert(!std::is_copy_assignable_v<ResidentPrefixTable>);
static_assert(std::is_nothrow_move_constructible_v<ResidentPrefixTable>);
static_assert(std::is_nothrow_move_assignable_v<ResidentPrefixTable>);
static_assert(std::is_nothrow_destructible_v<ResidentPrefixTable>);

// ---- Borrow-from-temporary deletion pins -----------------------------------

template <typename T>
concept BytesOfLvalue = requires(T& buf, const T& cbuf) {
    buf.bytes();
    cbuf.bytes();
};
template <typename T>
concept BytesOfTemporary = requires(T buf) { std::move(buf).bytes(); };
template <typename T>
concept BytesOfConstTemporary = requires(const T buf) { std::move(buf).bytes(); };

static_assert(BytesOfLvalue<CheckpointBuffer>);
static_assert(!BytesOfTemporary<CheckpointBuffer>);
static_assert(!BytesOfConstTemporary<CheckpointBuffer>);

template <typename T>
concept TableViewsOfLvalue = requires(T& table, const T& ctable, CacheSeqId seq) {
    ctable.tokens_of(seq);
    ctable.checkpoint_bytes_of(seq);
    table.pool();
    ctable.pool();
    ctable.cell_budget();
};
template <typename T>
concept TokensOfTemporary =
    requires(const T table, CacheSeqId seq) { std::move(table).tokens_of(seq); };
template <typename T>
concept CheckpointBytesOfTemporary =
    requires(const T table, CacheSeqId seq) { std::move(table).checkpoint_bytes_of(seq); };
template <typename T>
concept PoolOfTemporary = requires(T table) { std::move(table).pool(); };
template <typename T>
concept CellBudgetOfTemporary = requires(const T table) { std::move(table).cell_budget(); };

static_assert(TableViewsOfLvalue<ResidentPrefixTable>);
static_assert(!TokensOfTemporary<ResidentPrefixTable>);
static_assert(!CheckpointBytesOfTemporary<ResidentPrefixTable>);
static_assert(!PoolOfTemporary<ResidentPrefixTable>);
static_assert(!CellBudgetOfTemporary<ResidentPrefixTable>);

// ---- Helpers ---------------------------------------------------------------

LaneBound lanes(std::uint32_t count) {
    const auto res = LaneBound::make(count);
    if (!res) std::abort();
    return *res;
}

CacheSeqId cache_seq(std::int32_t seq_id, std::uint32_t lane_count = 1) {
    const auto res = CacheSeqId::make(seq_id, lanes(lane_count));
    if (!res) std::abort();
    return *res;
}

std::vector<Token> make_tokens(std::initializer_list<std::int32_t> ids) {
    std::vector<Token> out;
    out.reserve(ids.size());
    std::ranges::transform(ids, std::back_inserter(out), [](std::int32_t id) { return Token{id}; });
    return out;
}

bool all_zero(const CheckpointBuffer& buffer) {
    return std::ranges::all_of(buffer.bytes(), [](std::byte byte) { return byte == std::byte{0}; });
}

std::uintptr_t address_of(const CheckpointBuffer& buffer) {
    return reinterpret_cast<std::uintptr_t>(buffer.bytes().data());
}

class VectorBacking final : public CheckpointBuffer::Backing {
public:
    explicit VectorBacking(std::size_t bytes) : storage_(bytes, std::byte{0x5A}) {}

    [[nodiscard]] std::span<std::byte> bytes() noexcept override { return storage_; }

private:
    std::vector<std::byte> storage_;
};

class ScriptedPinnedAllocator final : public PinnedAllocator {
public:
    explicit ScriptedPinnedAllocator(std::size_t backing_bytes, bool allow_alloc = true)
        : backing_bytes_(backing_bytes), allow_alloc_(allow_alloc) {}

    [[nodiscard]] std::unique_ptr<CheckpointBuffer::Backing>
    allocate(std::size_t /*bytes*/) override {
        if (!allow_alloc_) return nullptr;
        return std::make_unique<VectorBacking>(backing_bytes_);
    }

private:
    std::size_t backing_bytes_;
    bool allow_alloc_;
};

std::unique_ptr<CheckpointBuffer::Backing> factory_create_backing(std::size_t bytes,
                                                                  std::uintptr_t context) {
    if (context == 0U) return nullptr;
    return std::make_unique<VectorBacking>(bytes + context);
}

// ---- Table-driven T12 validation tests -------------------------------------

TEST(CheckpointPoolTypes, LaneBoundBoundsTable) {
    struct Case {
        std::uint32_t input;
        bool valid;
    };
    constexpr std::array<Case, 7> kCases{{
        {0U, false},
        {1U, true},
        {2U, true},
        {64U, true},
        {128U, true},
        {129U, false},
        {std::numeric_limits<std::uint32_t>::max(), false},
    }};
    std::ranges::for_each(kCases, [](const Case& c) {
        const auto res = LaneBound::make(c.input);
        EXPECT_EQ(res.has_value(), c.valid) << "lanes=" << c.input;
        if (c.valid) {
            ASSERT_TRUE(res.has_value());
            EXPECT_EQ(res->count(), c.input);
        } else {
            ASSERT_FALSE(res.has_value());
            EXPECT_EQ(res.error(), CheckpointPoolError::InvalidLaneCount);
        }
    });
}

TEST(CheckpointPoolTypes, CacheSeqIdBoundsAndOrderingTable) {
    struct Case {
        std::uint32_t lanes_count;
        std::int32_t seq_id;
        bool valid;
    };
    constexpr std::array<Case, 16> kCases{{
        {1U, -1, false},
        {1U, 0, false},
        {1U, 1, false},
        {1U, 2, true},
        {1U, 255, true},
        {1U, 256, false},
        {4U, 7, false},
        {4U, 8, true},
        {4U, 255, true},
        {4U, 256, false},
        {127U, 253, false},
        {127U, 254, true},
        {127U, 255, true},
        {127U, 256, false},
        {128U, 255, false},
        {128U, 256, false},
    }};
    std::ranges::for_each(kCases, [](const Case& c) {
        const auto res = CacheSeqId::make(c.seq_id, lanes(c.lanes_count));
        EXPECT_EQ(res.has_value(), c.valid) << "lanes=" << c.lanes_count << " seq_id=" << c.seq_id;
        if (c.valid) {
            ASSERT_TRUE(res.has_value());
            EXPECT_EQ(res->raw(), c.seq_id);
            EXPECT_EQ(res->index(), static_cast<std::size_t>(c.seq_id));
        } else {
            ASSERT_FALSE(res.has_value());
            EXPECT_EQ(res.error(), CheckpointPoolError::InvalidCacheSequence);
        }
    });

    const CacheSeqId low = cache_seq(4, 1);
    const CacheSeqId high = cache_seq(12, 1);
    EXPECT_LT(low, high);
    EXPECT_EQ(low, cache_seq(4, 1));
    EXPECT_NE(low, high);
}

TEST(CheckpointPoolTypes, MemoryCacheCapabilitiesTable) {
    struct Case {
        std::uint32_t bits;
        bool valid;
        bool supports_resident;
    };
    constexpr std::array<Case, 9> kCases{{
        {0U, true, false},
        {std::to_underlying(MemoryCacheCapabilityBit::Resident), true, true},
        {std::to_underlying(MemoryCacheCapabilityBit::KvRecurrent), true, false},
        {std::to_underlying(MemoryCacheCapabilityBit::FullState), true, false},
        {std::to_underlying(MemoryCacheCapabilityBit::ResidentCheckpoint), true, false},
        {std::to_underlying(MemoryCacheCapabilityBit::ResidentAttention), true, false},
        {MemoryCacheCapabilities::kValidMask, true, true},
        {1U << 5U, false, false},
        {0x8000'0000U, false, false},
    }};
    std::ranges::for_each(kCases, [](const Case& c) {
        const auto res = MemoryCacheCapabilities::from_bits(c.bits);
        EXPECT_EQ(res.has_value(), c.valid) << "bits=" << c.bits;
        if (c.valid) {
            ASSERT_TRUE(res.has_value());
            EXPECT_EQ(res->raw_bits(), c.bits);
            EXPECT_EQ(res->supports_resident(), c.supports_resident);
        } else {
            ASSERT_FALSE(res.has_value());
            EXPECT_EQ(res.error(), CheckpointPoolError::UnsupportedMemory);
        }
    });
    EXPECT_EQ(MemoryCacheCapabilities::none().raw_bits(), 0U);
    EXPECT_FALSE(MemoryCacheCapabilities::none().supports_resident());
}

TEST(CheckpointPoolTypes, CheckpointPartMaskTable) {
    struct Case {
        std::uint32_t bits;
        bool valid;
        bool needs_kv;
        bool needs_recurrent;
    };
    constexpr std::array<Case, 6> kCases{{
        {0U, true, false, false},
        {std::to_underlying(CheckpointPartBit::KvPage), true, true, false},
        {std::to_underlying(CheckpointPartBit::Recurrent), true, false, true},
        {CheckpointPartMask::kValidMask, true, true, true},
        {1U << 2U, false, false, false},
        {0xFFU, false, false, false},
    }};
    std::ranges::for_each(kCases, [](const Case& c) {
        const auto res = CheckpointPartMask::from_bits(c.bits);
        EXPECT_EQ(res.has_value(), c.valid) << "bits=" << c.bits;
        if (c.valid) {
            ASSERT_TRUE(res.has_value());
            EXPECT_EQ(res->raw_bits(), c.bits);
            EXPECT_EQ(res->needs_kv_page(), c.needs_kv);
            EXPECT_EQ(res->needs_recurrent(), c.needs_recurrent);
        } else {
            ASSERT_FALSE(res.has_value());
            EXPECT_EQ(res.error(), CheckpointPoolError::UnsupportedMemory);
        }
    });
    EXPECT_EQ(CheckpointPartMask::full_state_only().raw_bits(), 0U);
}

TEST(CheckpointPoolTypes, CheckpointByteCountFactories) {
    EXPECT_EQ(CheckpointByteCount::zero().bytes(), 0ULL);
    EXPECT_EQ(CheckpointByteCount::from_size(4096U).as_size(), 4096U);
    const auto made = CheckpointByteCount::make(std::uint64_t{1} << 40U);
    ASSERT_TRUE(made.has_value());
    EXPECT_EQ(made->bytes(), std::uint64_t{1} << 40U);
    EXPECT_LT(CheckpointByteCount::zero(), *made);
}

// ---- CheckpointBuffer tests ------------------------------------------------

TEST(CheckpointBuffer, AllocationBackingErrorsAndMovedFromState) {
    const auto empty = CheckpointBuffer::allocate_heap(0);
    ASSERT_TRUE(empty.has_value());
    EXPECT_EQ(empty->size(), 0U);
    EXPECT_TRUE(empty->bytes().empty());
    EXPECT_FALSE(empty->pinned());

    const auto too_big = CheckpointBuffer::allocate_heap(
        static_cast<std::size_t>(std::numeric_limits<std::ptrdiff_t>::max()) + 1U);
    ASSERT_FALSE(too_big.has_value());
    EXPECT_EQ(too_big.error(), CheckpointPoolError::InvalidBufferSize);

    const auto null_backing = CheckpointBuffer::from_backing(64, nullptr);
    ASSERT_FALSE(null_backing.has_value());
    EXPECT_EQ(null_backing.error(), CheckpointPoolError::AllocationFailed);

    const auto small_backing =
        CheckpointBuffer::from_backing(64, std::make_unique<VectorBacking>(32));
    ASSERT_FALSE(small_backing.has_value());
    EXPECT_EQ(small_backing.error(), CheckpointPoolError::InvalidBufferSize);

    auto valid_backing = CheckpointBuffer::from_backing(64, std::make_unique<VectorBacking>(128));
    ASSERT_TRUE(valid_backing.has_value());
    EXPECT_EQ(valid_backing->size(), 64U);
    EXPECT_EQ(valid_backing->bytes().size(), 64U);
    EXPECT_TRUE(valid_backing->pinned());

    CheckpointBuffer moved_ctor{std::move(*valid_backing)};
    EXPECT_EQ(valid_backing->size(), 0U);
    EXPECT_TRUE(valid_backing->bytes().empty());
    EXPECT_FALSE(valid_backing->pinned());
    EXPECT_EQ(moved_ctor.size(), 64U);
    EXPECT_EQ(moved_ctor.bytes().size(), 64U);
    EXPECT_TRUE(moved_ctor.pinned());

    auto dest = CheckpointBuffer::allocate_heap(8);
    ASSERT_TRUE(dest.has_value());
    *dest = std::move(moved_ctor);
    EXPECT_EQ(moved_ctor.size(), 0U);
    EXPECT_TRUE(moved_ctor.bytes().empty());
    EXPECT_EQ(dest->size(), 64U);
    EXPECT_TRUE(dest->pinned());
}

// ---- CheckpointPool tests --------------------------------------------------

TEST(CheckpointPool, TakeGiveBackReserveClampBudgetAndLateAllocations) {
    constexpr std::size_t kSize = 1U << 12U;
    CheckpointPool pool{kSize};
    EXPECT_EQ(pool.buffer_size(), kSize);
    EXPECT_EQ(pool.free_count(), 0U);
    EXPECT_EQ(pool.allocations_after_reserve(), 0U);
    EXPECT_FALSE(pool.reserved());

    auto first = pool.take();
    ASSERT_TRUE(first.has_value());
    EXPECT_EQ(first->size(), kSize);
    EXPECT_FALSE(first->pinned());
    const std::uintptr_t first_addr = address_of(*first);

    ASSERT_TRUE(pool.give_back(std::move(*first)).has_value());
    EXPECT_EQ(pool.free_count(), 1U);

    auto reused = pool.take();
    ASSERT_TRUE(reused.has_value());
    EXPECT_EQ(address_of(*reused), first_addr);
    EXPECT_EQ(pool.free_count(), 0U);

    auto wrong_size = CheckpointBuffer::allocate_heap(kSize + 1U);
    ASSERT_TRUE(wrong_size.has_value());
    const auto bad_give = pool.give_back(std::move(*wrong_size));
    ASSERT_FALSE(bad_give.has_value());
    EXPECT_EQ(bad_give.error(), CheckpointPoolError::InvalidBufferSize);

    ASSERT_TRUE(pool.reserve(PoolReserveSpec{.limit = 3, .warm = 2}).has_value());
    EXPECT_TRUE(pool.reserved());
    EXPECT_EQ(pool.free_count(), 2U);
    auto warm = pool.take();
    ASSERT_TRUE(warm.has_value());
    EXPECT_EQ(warm->size(), kSize);
    EXPECT_TRUE(all_zero(*warm));

    ASSERT_TRUE(pool.give_back(std::move(*warm)).has_value());
    ASSERT_TRUE(pool.give_back(std::move(*reused)).has_value());
    auto extra = CheckpointBuffer::allocate_heap(kSize);
    ASSERT_TRUE(extra.has_value());
    ASSERT_TRUE(pool.give_back(std::move(*extra)).has_value());
    EXPECT_EQ(pool.free_count(), 3U);

    // Excess buffer beyond capacity is dropped cleanly without error.
    auto overflow = CheckpointBuffer::allocate_heap(kSize);
    ASSERT_TRUE(overflow.has_value());
    ASSERT_TRUE(pool.give_back(std::move(*overflow)).has_value());
    EXPECT_EQ(pool.free_count(), 3U);

    ASSERT_TRUE(pool.reserve(PoolReserveSpec{.limit = 1, .warm = 4}).has_value());
    EXPECT_EQ(pool.free_count(), 1U);
    ASSERT_TRUE(pool.reserve(PoolReserveSpec{.limit = 0, .warm = 2}).has_value());
    EXPECT_EQ(pool.free_count(), 0U);

    CheckpointPool counted{kSize};
    ASSERT_TRUE(counted.reserve(PoolReserveSpec{.limit = 1, .warm = 1}).has_value());
    auto from_pool = counted.take();
    ASSERT_TRUE(from_pool.has_value());
    EXPECT_EQ(counted.allocations_after_reserve(), 0U);
    auto late = counted.take();
    ASSERT_TRUE(late.has_value());
    EXPECT_EQ(counted.allocations_after_reserve(), 1U);
    counted.set_reserved(false);
    auto uncounted = counted.take();
    ASSERT_TRUE(uncounted.has_value());
    EXPECT_EQ(counted.allocations_after_reserve(), 1U);

    CheckpointPool budgeted{kSize};
    const auto res3 =
        budgeted.reserve_budget(CheckpointByteCount::from_size(3U * kSize + kSize / 2U));
    ASSERT_TRUE(res3.has_value());
    EXPECT_EQ(res3->as_size(), 3U * kSize);
    EXPECT_EQ(budgeted.free_count(), 3U);

    const auto res2 = budgeted.reserve_budget(CheckpointByteCount::from_size(2U * kSize));
    ASSERT_TRUE(res2.has_value());
    EXPECT_EQ(res2->as_size(), 2U * kSize);
    EXPECT_EQ(budgeted.free_count(), 2U);

    const auto res0 = budgeted.reserve_budget(CheckpointByteCount::from_size(kSize - 1U));
    ASSERT_TRUE(res0.has_value());
    EXPECT_EQ(res0->as_size(), 0U);
    EXPECT_EQ(budgeted.free_count(), 0U);

    CheckpointPool zero_sized{};
    const auto large_budget = CheckpointByteCount::make(std::uint64_t{1} << 40U);
    ASSERT_TRUE(large_budget.has_value());
    const auto zero_res = zero_sized.reserve_budget(*large_budget);
    ASSERT_TRUE(zero_res.has_value());
    EXPECT_EQ(zero_res->bytes(), 0ULL);
    EXPECT_EQ(zero_sized.free_count(), 0U);
}

TEST(CheckpointPool, ReserveClampsToAll256Slots) {
    constexpr std::size_t kSize = 16;
    CheckpointPool pool{kSize};
    ASSERT_TRUE(pool.reserve(PoolReserveSpec{.limit = CheckpointPool::kMaxSlots + 1U,
                                             .warm = CheckpointPool::kMaxSlots + 1U})
                    .has_value());
    EXPECT_EQ(pool.free_count(), CheckpointPool::kMaxSlots);

    std::vector<CheckpointBuffer> held;
    held.reserve(CheckpointPool::kMaxSlots);
    std::ranges::generate_n(std::back_inserter(held), CheckpointPool::kMaxSlots, [&pool] {
        auto buf = pool.take();
        if (!buf) std::abort();
        return std::move(*buf);
    });
    EXPECT_EQ(pool.free_count(), 0U);
    EXPECT_EQ(pool.allocations_after_reserve(), 0U);
    EXPECT_TRUE(std::ranges::all_of(held, all_zero));

    std::vector<std::uintptr_t> addresses;
    addresses.reserve(held.size());
    std::ranges::transform(held, std::back_inserter(addresses),
                           [](const CheckpointBuffer& b) { return address_of(b); });
    std::ranges::sort(addresses);
    EXPECT_EQ(std::ranges::adjacent_find(addresses), addresses.end());

    std::ranges::for_each(held, [&pool](CheckpointBuffer& buf) {
        ASSERT_TRUE(pool.give_back(std::move(buf)).has_value());
    });
    EXPECT_EQ(pool.free_count(), CheckpointPool::kMaxSlots);

    auto extra = CheckpointBuffer::allocate_heap(kSize);
    ASSERT_TRUE(extra.has_value());
    ASSERT_TRUE(pool.give_back(std::move(*extra)).has_value());
    EXPECT_EQ(pool.free_count(), CheckpointPool::kMaxSlots);
}

TEST(CheckpointPool, PinnedAllocatorAndFactoryWithHeapFallback) {
    constexpr std::size_t kSize = 64;

    CheckpointPool pinned_pool{kSize, std::make_unique<ScriptedPinnedAllocator>(kSize, true)};
    EXPECT_TRUE(pinned_pool.has_pinned_allocator());
    auto pinned_buf = pinned_pool.take();
    ASSERT_TRUE(pinned_buf.has_value());
    EXPECT_TRUE(pinned_buf->pinned());
    EXPECT_EQ(pinned_buf->size(), kSize);

    // Undersized backing falls back to pageable heap memory.
    CheckpointPool undersized_pool{kSize,
                                   std::make_unique<ScriptedPinnedAllocator>(kSize - 1U, true)};
    auto fallback_buf = undersized_pool.take();
    ASSERT_TRUE(fallback_buf.has_value());
    EXPECT_FALSE(fallback_buf->pinned());
    EXPECT_EQ(fallback_buf->size(), kSize);

    CheckpointPool factory_pool{
        kSize, PinnedFactorySpec{.create = &factory_create_backing, .context = 16U}};
    auto factory_buf = factory_pool.take();
    ASSERT_TRUE(factory_buf.has_value());
    EXPECT_TRUE(factory_buf->pinned());
    EXPECT_EQ(factory_buf->size(), kSize);

    CheckpointPool null_factory_pool{
        kSize, PinnedFactorySpec{.create = &factory_create_backing, .context = 0U}};
    auto heap_buf = null_factory_pool.take();
    ASSERT_TRUE(heap_buf.has_value());
    EXPECT_FALSE(heap_buf->pinned());

    CheckpointPool moved_pool{std::move(pinned_pool)};
    EXPECT_EQ(pinned_pool.buffer_size(), 0U);
    EXPECT_EQ(pinned_pool.free_count(), 0U);
    EXPECT_EQ(pinned_pool.allocations_after_reserve(), 0U);
    EXPECT_FALSE(pinned_pool.reserved());
    pinned_pool.set_reserved(true);
    EXPECT_FALSE(pinned_pool.reserved());
}

void run_concurrent_take_give_back(std::size_t buffers, std::size_t held_per_thread) {
    constexpr std::size_t kBufSize = 64;
    constexpr std::size_t kThreads = 8;
    constexpr std::size_t kRounds = 1500;

    CheckpointPool pool{kBufSize};
    ASSERT_TRUE(pool.reserve(PoolReserveSpec{.limit = buffers, .warm = buffers}).has_value());
    ASSERT_EQ(pool.free_count(), buffers);

    std::vector<std::thread> threads;
    threads.reserve(kThreads);
    std::ranges::for_each(
        std::views::iota(std::uint64_t{1}, std::uint64_t{kThreads + 1U}), [&](std::uint64_t stamp) {
            threads.emplace_back([&, stamp] {
                std::ranges::for_each(std::views::iota(std::size_t{0}, kRounds), [&](std::size_t) {
                    std::vector<CheckpointBuffer> mine;
                    mine.reserve(held_per_thread);
                    std::ranges::generate_n(std::back_inserter(mine), held_per_thread, [&pool] {
                        auto taken = pool.take();
                        if (!taken) std::abort();
                        return std::move(*taken);
                    });
                    std::ranges::for_each(mine, [&](CheckpointBuffer& buf) {
                        ASSERT_EQ(buf.size(), kBufSize);
                        std::memcpy(buf.bytes().data(), &stamp, sizeof(stamp));
                    });
                    std::this_thread::yield();
                    std::ranges::for_each(mine, [&](CheckpointBuffer& buf) {
                        std::uint64_t seen = 0;
                        std::memcpy(&seen, buf.bytes().data(), sizeof(seen));
                        ASSERT_EQ(seen, stamp);
                        ASSERT_TRUE(pool.give_back(std::move(buf)).has_value());
                    });
                });
            });
        });

    std::ranges::for_each(threads, [](std::thread& t) { t.join(); });
    ASSERT_EQ(pool.free_count(), buffers);

    std::vector<CheckpointBuffer> held;
    held.reserve(buffers);
    std::ranges::generate_n(std::back_inserter(held), buffers, [&pool] {
        auto taken = pool.take();
        if (!taken) std::abort();
        return std::move(*taken);
    });
    EXPECT_EQ(pool.free_count(), 0U);

    std::vector<std::uintptr_t> addresses;
    addresses.reserve(held.size());
    std::ranges::transform(held, std::back_inserter(addresses),
                           [](const CheckpointBuffer& b) { return address_of(b); });
    std::ranges::sort(addresses);
    EXPECT_EQ(std::ranges::adjacent_find(addresses), addresses.end());
}

TEST(CheckpointPool, ConcurrentTakeAndGiveBackStress) {
    run_concurrent_take_give_back(4, 1);
    run_concurrent_take_give_back(96, 16);
}

// ---- ResidentCellBudget & ResidentPrefixTable tests --------------------------

TEST(ResidentCellBudget, TakeAndGiveEnforceCapacity) {
    ResidentCellBudget budget{2};
    EXPECT_EQ(budget.capacity(), 2U);
    EXPECT_EQ(budget.held(), 0U);
    EXPECT_EQ(budget.available(), 2U);

    EXPECT_TRUE(budget.try_take());
    EXPECT_TRUE(budget.try_take());
    EXPECT_FALSE(budget.try_take());
    EXPECT_EQ(budget.held(), 2U);
    EXPECT_EQ(budget.available(), 0U);

    ASSERT_TRUE(budget.give().has_value());
    ASSERT_TRUE(budget.give().has_value());
    EXPECT_EQ(budget.held(), 0U);

    const auto underflow = budget.give();
    ASSERT_FALSE(underflow.has_value());
    EXPECT_EQ(underflow.error(), CheckpointPoolError::ExhaustedResidentCells);
}

TEST(ResidentPrefixTable, SaveIdempotencyConflictMatchesBytesAndDrop) {
    constexpr std::size_t kBufSize = 256;
    CheckpointPool pool{kBufSize};
    ASSERT_TRUE(pool.reserve(PoolReserveSpec{.limit = 4, .warm = 4}).has_value());
    ResidentPrefixTable table{std::move(pool), ResidentCellBudget{1}};

    const CacheSeqId attn_seq = cache_seq(2, 1);
    const CacheSeqId buf_seq = cache_seq(3, 1);
    const CacheSeqId cell_seq = cache_seq(4, 1);
    const CacheSeqId extra_seq = cache_seq(5, 1);

    const auto attn_tokens = make_tokens({10, 20, 30});
    const auto empty_tokens = std::vector<Token>{};
    const auto bad_boundary = table.save_attention_only(attn_seq, empty_tokens);
    ASSERT_FALSE(bad_boundary.has_value());
    EXPECT_EQ(bad_boundary.error(), CheckpointPoolError::SequenceBoundaryMismatch);

    ASSERT_TRUE(table.save_attention_only(attn_seq, attn_tokens).has_value());
    EXPECT_TRUE(table.has(attn_seq));
    EXPECT_EQ(table.size(), 1U);
    EXPECT_TRUE(table.matches_tokens(attn_seq, attn_tokens));
    EXPECT_TRUE(table.matches_tokens(attn_seq, make_tokens({10, 20})));
    EXPECT_FALSE(table.matches_tokens(attn_seq, make_tokens({10, 99})));
    EXPECT_FALSE(table.matches_tokens(attn_seq, empty_tokens));
    EXPECT_FALSE(table.matches_tokens(extra_seq, attn_tokens));

    // Idempotent save with matching tokens succeeds.
    ASSERT_TRUE(table.save_attention_only(attn_seq, attn_tokens).has_value());
    // Conflicting tokens for the same sequence is rejected.
    const auto conflict_attn = table.save_attention_only(attn_seq, make_tokens({10, 20, 31}));
    ASSERT_FALSE(conflict_attn.has_value());
    EXPECT_EQ(conflict_attn.error(), CheckpointPoolError::SequenceConflict);

    // Wrong buffer size is rejected before entering table.
    auto wrong_buf = CheckpointBuffer::allocate_heap(kBufSize / 2U);
    ASSERT_TRUE(wrong_buf.has_value());
    const auto bad_buf =
        table.save_with_buffer(buf_seq, make_tokens({1, 2}), std::move(*wrong_buf));
    ASSERT_FALSE(bad_buf.has_value());
    EXPECT_EQ(bad_buf.error(), CheckpointPoolError::InvalidBufferSize);

    // Pooled buffer save, idempotent recycle, conflict recycle, and exact boundary match.
    const std::size_t free_before = table.pool().free_count();
    auto buf1 = table.pool().take();
    ASSERT_TRUE(buf1.has_value());
    std::ranges::fill(buf1->bytes(), std::byte{0x42});
    EXPECT_EQ(table.pool().free_count(), free_before - 1U);

    const auto buf_tokens = make_tokens({41, 42, 43});
    ASSERT_TRUE(table.save_with_buffer(buf_seq, buf_tokens, std::move(*buf1)).has_value());
    EXPECT_EQ(table.pool().free_count(), free_before - 1U);
    EXPECT_TRUE(table.matches_tokens(buf_seq, buf_tokens));
    EXPECT_FALSE(table.matches_tokens(buf_seq, make_tokens({41, 42})));

    const auto buf_view = table.checkpoint_bytes_of(buf_seq);
    ASSERT_TRUE(buf_view.has_value());
    EXPECT_EQ(buf_view->size(), kBufSize);
    EXPECT_TRUE(std::ranges::all_of(*buf_view, [](std::byte b) { return b == std::byte{0x42}; }));

    auto dup_buf = table.pool().take();
    ASSERT_TRUE(dup_buf.has_value());
    ASSERT_TRUE(table.save_with_buffer(buf_seq, buf_tokens, std::move(*dup_buf)).has_value());
    EXPECT_EQ(table.pool().free_count(), free_before - 1U);

    auto conflict_buf = table.pool().take();
    ASSERT_TRUE(conflict_buf.has_value());
    const auto buf_conflict =
        table.save_with_buffer(buf_seq, make_tokens({41, 42, 99}), std::move(*conflict_buf));
    ASSERT_FALSE(buf_conflict.has_value());
    EXPECT_EQ(buf_conflict.error(), CheckpointPoolError::SequenceConflict);
    EXPECT_EQ(table.pool().free_count(), free_before - 1U);

    // Resident cell budget save, idempotency, conflict, and exhaustion.
    const auto cell_tokens = make_tokens({7, 8});
    const CheckpointByteCount cell_bytes = CheckpointByteCount::from_size(kBufSize);
    ASSERT_TRUE(table.save_with_cell(cell_seq, cell_tokens, cell_bytes).has_value());
    EXPECT_EQ(table.cell_budget().held(), 1U);
    EXPECT_EQ(table.resident_cell_of(cell_seq), cell_bytes);
    EXPECT_FALSE(table.matches_tokens(cell_seq, make_tokens({7})));
    EXPECT_TRUE(table.matches_tokens(cell_seq, cell_tokens));

    ASSERT_TRUE(table.save_with_cell(cell_seq, cell_tokens, cell_bytes).has_value());
    EXPECT_EQ(table.cell_budget().held(), 1U);

    const auto cell_conflict = table.save_with_cell(cell_seq, make_tokens({7, 9}), cell_bytes);
    ASSERT_FALSE(cell_conflict.has_value());
    EXPECT_EQ(cell_conflict.error(), CheckpointPoolError::SequenceConflict);
    EXPECT_EQ(table.cell_budget().held(), 1U);

    const auto cell_exhausted = table.save_with_cell(extra_seq, make_tokens({100}), cell_bytes);
    ASSERT_FALSE(cell_exhausted.has_value());
    EXPECT_EQ(cell_exhausted.error(), CheckpointPoolError::ExhaustedResidentCells);

    // resident_bytes accounting: recurrent bytes + token vector capacity * sizeof(Token).
    const auto attn_bytes = table.resident_bytes(attn_seq);
    ASSERT_TRUE(attn_bytes.has_value());
    EXPECT_GE(attn_bytes->bytes(), attn_tokens.size() * sizeof(Token));

    const auto buf_res_bytes = table.resident_bytes(buf_seq);
    ASSERT_TRUE(buf_res_bytes.has_value());
    EXPECT_GE(buf_res_bytes->bytes(), kBufSize + buf_tokens.size() * sizeof(Token));

    const auto cell_res_bytes = table.resident_bytes(cell_seq);
    ASSERT_TRUE(cell_res_bytes.has_value());
    EXPECT_GE(cell_res_bytes->bytes(), kBufSize + cell_tokens.size() * sizeof(Token));

    const auto missing_bytes = table.resident_bytes(extra_seq);
    ASSERT_FALSE(missing_bytes.has_value());
    EXPECT_EQ(missing_bytes.error(), CheckpointPoolError::SequenceNotFound);

    // drop recycles host buffer to pool and returns cell to budget.
    ASSERT_TRUE(table.drop(buf_seq).has_value());
    EXPECT_EQ(table.pool().free_count(), free_before);
    EXPECT_FALSE(table.has(buf_seq));

    ASSERT_TRUE(table.drop(cell_seq).has_value());
    EXPECT_EQ(table.cell_budget().held(), 0U);
    EXPECT_FALSE(table.has(cell_seq));

    ASSERT_TRUE(table.drop(attn_seq).has_value());
    EXPECT_TRUE(table.empty());

    const auto drop_missing = table.drop(attn_seq);
    ASSERT_FALSE(drop_missing.has_value());
    EXPECT_EQ(drop_missing.error(), CheckpointPoolError::SequenceNotFound);
}

TEST(ResidentPrefixTable, AttentionOnlyEntryUpgradesToBufferOrCellOnMatchingTokens) {
    constexpr std::size_t kBufSize = 128;
    CheckpointPool pool{kBufSize};
    ASSERT_TRUE(pool.reserve(PoolReserveSpec{.limit = 2, .warm = 2}).has_value());
    ResidentPrefixTable table{std::move(pool), ResidentCellBudget{1}};

    const CacheSeqId buf_seq = cache_seq(2, 1);
    const CacheSeqId cell_seq = cache_seq(3, 1);
    const auto buf_tokens = make_tokens({10, 20, 30});
    const auto cell_tokens = make_tokens({40, 50});
    const CheckpointByteCount cell_bytes = CheckpointByteCount::from_size(kBufSize);

    // Upgrade attention-only entry with matching tokens to pooled buffer.
    ASSERT_TRUE(table.save_attention_only(buf_seq, buf_tokens).has_value());
    EXPECT_FALSE(table.checkpoint_bytes_of(buf_seq).has_value());
    EXPECT_TRUE(table.matches_tokens(buf_seq, make_tokens({10, 20})));

    auto upgrade_buf = table.pool().take();
    ASSERT_TRUE(upgrade_buf.has_value());
    std::ranges::fill(upgrade_buf->bytes(), std::byte{0x3C});
    EXPECT_EQ(table.pool().free_count(), 1U);

    ASSERT_TRUE(table.save_with_buffer(buf_seq, buf_tokens, std::move(*upgrade_buf)).has_value());
    EXPECT_EQ(table.pool().free_count(), 1U);
    const auto stored_view = table.checkpoint_bytes_of(buf_seq);
    ASSERT_TRUE(stored_view.has_value());
    EXPECT_EQ(stored_view->size(), kBufSize);
    EXPECT_TRUE(
        std::ranges::all_of(*stored_view, [](std::byte b) { return b == std::byte{0x3C}; }));
    EXPECT_TRUE(table.matches_tokens(buf_seq, buf_tokens));
    EXPECT_FALSE(table.matches_tokens(buf_seq, make_tokens({10, 20})));

    // Cross-mode save (cell on buffer-backed entry) is rejected without taking budget.
    const auto cross_cell = table.save_with_cell(buf_seq, buf_tokens, cell_bytes);
    ASSERT_FALSE(cross_cell.has_value());
    EXPECT_EQ(cross_cell.error(), CheckpointPoolError::SequenceConflict);
    EXPECT_EQ(table.cell_budget().held(), 0U);

    // Exhausted cell budget leaves attention-only entry unchanged on attempted upgrade.
    ASSERT_TRUE(table.save_attention_only(cell_seq, cell_tokens).has_value());
    const CacheSeqId holder_seq = cache_seq(4, 1);
    ASSERT_TRUE(table.save_with_cell(holder_seq, make_tokens({99}), cell_bytes).has_value());
    EXPECT_EQ(table.cell_budget().held(), 1U);

    const auto exhausted_upgrade = table.save_with_cell(cell_seq, cell_tokens, cell_bytes);
    ASSERT_FALSE(exhausted_upgrade.has_value());
    EXPECT_EQ(exhausted_upgrade.error(), CheckpointPoolError::ExhaustedResidentCells);
    EXPECT_FALSE(table.resident_cell_of(cell_seq).has_value());
    EXPECT_TRUE(table.matches_tokens(cell_seq, make_tokens({40})));

    // Release budget and upgrade attention-only entry to shared resident cell.
    ASSERT_TRUE(table.drop(holder_seq).has_value());
    EXPECT_EQ(table.cell_budget().held(), 0U);
    ASSERT_TRUE(table.save_with_cell(cell_seq, cell_tokens, cell_bytes).has_value());
    EXPECT_EQ(table.cell_budget().held(), 1U);
    EXPECT_EQ(table.resident_cell_of(cell_seq), cell_bytes);
    EXPECT_FALSE(table.matches_tokens(cell_seq, make_tokens({40})));
    EXPECT_TRUE(table.matches_tokens(cell_seq, cell_tokens));

    // Cross-mode save (buffer on cell-backed entry) recycles buffer and rejects conflict.
    auto cross_buf = table.pool().take();
    ASSERT_TRUE(cross_buf.has_value());
    const auto cross_buf_res = table.save_with_buffer(cell_seq, cell_tokens, std::move(*cross_buf));
    ASSERT_FALSE(cross_buf_res.has_value());
    EXPECT_EQ(cross_buf_res.error(), CheckpointPoolError::SequenceConflict);
    EXPECT_EQ(table.pool().free_count(), 1U);

    // Dropping upgraded entries returns both buffer and cell budget.
    ASSERT_TRUE(table.drop(buf_seq).has_value());
    EXPECT_EQ(table.pool().free_count(), 2U);
    ASSERT_TRUE(table.drop(cell_seq).has_value());
    EXPECT_EQ(table.cell_budget().held(), 0U);
}

TEST(ResidentPrefixTable, TokenViewBorrowStressUnderAsan) {
    ResidentPrefixTable table{CheckpointPool{64}, ResidentCellBudget{0}};
    const CacheSeqId pinned_seq = cache_seq(2, 1);
    const auto expected_tokens = make_tokens({11, 22, 33, 44, 55});

    auto buf = table.pool().take();
    ASSERT_TRUE(buf.has_value());
    std::ranges::fill(buf->bytes(), std::byte{0x7E});
    ASSERT_TRUE(table.save_with_buffer(pinned_seq, expected_tokens, std::move(*buf)).has_value());

    const auto initial_view = table.tokens_of(pinned_seq);
    const auto initial_buf = table.checkpoint_bytes_of(pinned_seq);
    ASSERT_TRUE(initial_view.has_value());
    ASSERT_TRUE(initial_buf.has_value());

    // Insert and drop many sibling map entries; std::map node stability and
    // moving the table must keep the early entry's owned vector & buffer readable.
    std::ranges::for_each(
        std::views::iota(std::int32_t{3}, std::int32_t{80}), [&](std::int32_t seq) {
            const CacheSeqId id = cache_seq(seq, 1);
            ASSERT_TRUE(table.save_attention_only(id, make_tokens({seq, seq + 1})).has_value());
        });
    std::ranges::for_each(
        std::views::iota(std::int32_t{3}, std::int32_t{40}),
        [&](std::int32_t seq) { ASSERT_TRUE(table.drop(cache_seq(seq, 1)).has_value()); });

    EXPECT_THAT(*initial_view, ElementsAre(Token{11}, Token{22}, Token{33}, Token{44}, Token{55}));
    EXPECT_TRUE(
        std::ranges::all_of(*initial_buf, [](std::byte b) { return b == std::byte{0x7E}; }));

    ResidentPrefixTable moved_table{std::move(table)};
    EXPECT_TRUE(table.empty());
    const auto moved_view = moved_table.tokens_of(pinned_seq);
    ASSERT_TRUE(moved_view.has_value());
    EXPECT_THAT(*moved_view, ElementsAre(Token{11}, Token{22}, Token{33}, Token{44}, Token{55}));
}

} // namespace
