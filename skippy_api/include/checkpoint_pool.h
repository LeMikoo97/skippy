#pragma once

// Pure C++23 checkpoint buffer pool, resident cell budget, and resident prefix table.
//
// Ownership:
//   CheckpointPoolError, MemoryCacheCapabilityBit, CheckpointPartBit
//                             closed value enums
//   LaneBound, CacheSeqId, CheckpointByteCount, PoolReserveSpec,
//   MemoryCacheCapabilities, CheckpointPartMask, ResidentCellBudget
//                             values; bounded types proven by make()/from_bits()
//   CheckpointBuffer          move-only RAII owner of either heap bytes or a
//                             custom `Backing`; `bytes()` returns a view into
//                             owned storage (`&`-qualified, `&&` deleted)
//   CheckpointPool            move-only owner of a 256-slot buffer table and
//                             optional `PinnedAllocator`; borrows nothing
//   ResidentPrefixEntry       move-only owner of cached prefix `tokens` and
//                             `recurrent` state (empty, `CheckpointBuffer`, or
//                             shared `CheckpointByteCount` cell)
//   ResidentPrefixTable       move-only owner of `CheckpointPool`,
//                             `ResidentCellBudget`, and `CacheSeqId` entries;
//                             `tokens_of()`, `checkpoint_bytes_of()`, `pool()`,
//                             and `cell_budget()` return borrows into owned
//                             storage (`&`-qualified, `&&` deleted), valid until
//                             the next mutating call
//
// Threading:
//   CheckpointBuffer          *not thread-affine; serialise calls*
//   CheckpointPool            `take()`, `give_back()`, `free_count()`, and
//                             `allocations_after_reserve()` are lock-free and
//                             wait-free across concurrent threads; caller
//                             serialises `reserve()`, `reserve_budget()`,
//                             `set_reserved()`, and moves against all other calls
//   ResidentPrefixTable       *not thread-affine; serialise calls*: it may move
//                             to another thread, and its owner serialises every
//                             call on it (zero `std::mutex`)
//
// Nothing here depends on llama.cpp.

#include "skippy/narrow.h"
#include "skippy/poison.h"
#include "types.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <bitset>
#include <compare>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <limits>
#include <map>
#include <memory>
#include <optional>
#include <span>
#include <type_traits>
#include <utility>
#include <variant>
#include <vector>

namespace skippy {

/// Why a checkpoint pool, cache identity, or resident prefix table operation was refused.
enum class CheckpointPoolError : std::uint8_t {
    InvalidByteCount,
    InvalidBufferSize,
    InvalidLaneCount,
    InvalidCacheSequence,
    ExhaustedResidentCells,
    SequenceNotFound,
    SequenceConflict,
    SequenceBoundaryMismatch,
    UnsupportedMemory,
    AllocationFailed,
};

/// Complete cache representations supported by a model's memory adapters.
enum class MemoryCacheCapabilityBit : std::uint8_t {
    Resident = 1U << 0U,
    KvRecurrent = 1U << 1U,
    FullState = 1U << 2U,
    ResidentCheckpoint = 1U << 3U,
    ResidentAttention = 1U << 4U,
};

/// Parts carried by a stage checkpoint.
enum class CheckpointPartBit : std::uint8_t {
    KvPage = 1U << 0U,
    Recurrent = 1U << 1U,
};

/// Validated execution lane count in `[1, 128]`.
class LaneBound {
public:
    static constexpr std::uint32_t kMin = 1;
    static constexpr std::uint32_t kMax = 128;

    [[nodiscard]] static constexpr std::expected<LaneBound, CheckpointPoolError>
    make(std::uint32_t lanes) noexcept {
        if (lanes < kMin || lanes > kMax) {
            return std::unexpected(CheckpointPoolError::InvalidLaneCount);
        }
        return LaneBound{lanes};
    }

    [[nodiscard]] constexpr std::uint32_t value() const noexcept { return lanes_; }
    [[nodiscard]] constexpr std::uint32_t count() const noexcept { return lanes_; }

    friend constexpr bool operator==(LaneBound, LaneBound) noexcept = default;
    friend constexpr auto operator<=>(LaneBound, LaneBound) noexcept = default;

private:
    explicit constexpr LaneBound(std::uint32_t lanes) noexcept : lanes_{lanes} {}
    std::uint32_t lanes_;
};

static_assert(!std::is_default_constructible_v<LaneBound>);
static_assert(!std::is_constructible_v<LaneBound, std::uint32_t>);
static_assert(std::is_trivially_copyable_v<LaneBound>);

/// Resident cache sequence identifier outside `[0, lane_count * 2)` and below `256`.
class CacheSeqId {
public:
    static constexpr std::int32_t kMaxSeq = 256;

    [[nodiscard]] static constexpr std::expected<CacheSeqId, CheckpointPoolError>
    make(std::int32_t seq_id, LaneBound lane_count) noexcept {
        const std::uint32_t min_seq = lane_count.count() * 2U;
        if (std::cmp_less(seq_id, min_seq) || seq_id >= kMaxSeq) {
            return std::unexpected(CheckpointPoolError::InvalidCacheSequence);
        }
        return CacheSeqId{seq_id};
    }

    [[nodiscard]] constexpr std::int32_t value() const noexcept { return seq_id_; }
    [[nodiscard]] constexpr std::int32_t raw() const noexcept { return seq_id_; }

    [[nodiscard]] constexpr std::size_t index() const noexcept {
        return static_cast<std::size_t>(seq_id_); // bounded by: seq_id_ in [2, 255]
    }

    friend constexpr bool operator==(CacheSeqId, CacheSeqId) noexcept = default;
    friend constexpr auto operator<=>(CacheSeqId, CacheSeqId) noexcept = default;

private:
    explicit constexpr CacheSeqId(std::int32_t seq_id) noexcept : seq_id_{seq_id} {}
    std::int32_t seq_id_;
};

static_assert(!std::is_default_constructible_v<CacheSeqId>);
static_assert(!std::is_constructible_v<CacheSeqId, std::int32_t>);
static_assert(!std::is_constructible_v<CacheSeqId, std::int32_t, LaneBound>);
static_assert(std::is_trivially_copyable_v<CacheSeqId>);

/// Typed byte count for checkpoint pools, budgets, and resident accounting.
class CheckpointByteCount {
public:
    [[nodiscard]] static constexpr std::expected<CheckpointByteCount, CheckpointPoolError>
    make(std::uint64_t bytes) noexcept {
        if (!narrow<std::size_t>(bytes)) {
            return std::unexpected(CheckpointPoolError::InvalidByteCount);
        }
        return CheckpointByteCount{bytes};
    }

    [[nodiscard]] static constexpr CheckpointByteCount zero() noexcept {
        return CheckpointByteCount{0};
    }

    [[nodiscard]] static constexpr CheckpointByteCount from_size(std::size_t bytes) noexcept {
        return CheckpointByteCount{static_cast<std::uint64_t>(bytes)};
    }

    [[nodiscard]] constexpr std::uint64_t value() const noexcept { return bytes_; }
    [[nodiscard]] constexpr std::uint64_t bytes() const noexcept { return bytes_; }

    [[nodiscard]] constexpr std::size_t as_size() const noexcept {
        return static_cast<std::size_t>(bytes_); // bounded by: make() and from_size() check size_t
    }

    friend constexpr bool operator==(CheckpointByteCount, CheckpointByteCount) noexcept = default;
    friend constexpr auto operator<=>(CheckpointByteCount, CheckpointByteCount) noexcept = default;

private:
    explicit constexpr CheckpointByteCount(std::uint64_t bytes) noexcept : bytes_{bytes} {}
    std::uint64_t bytes_;
};

static_assert(!std::is_default_constructible_v<CheckpointByteCount>);
static_assert(!std::is_constructible_v<CheckpointByteCount, std::uint64_t>);
static_assert(std::is_trivially_copyable_v<CheckpointByteCount>);

/// Named pool reservation parameters (`limit` capacity and `warm` pre-allocated count).
struct PoolReserveSpec {
    std::size_t limit = 0;
    std::size_t warm = 0;

    friend constexpr bool operator==(const PoolReserveSpec&,
                                     const PoolReserveSpec&) noexcept = default;
};

static_assert(std::is_trivially_copyable_v<PoolReserveSpec>);

/// Validated bitmask of `MemoryCacheCapabilityBit` flags.
class MemoryCacheCapabilities {
public:
    static constexpr std::uint32_t kValidMask =
        static_cast<std::uint32_t>(std::to_underlying(MemoryCacheCapabilityBit::Resident)) |
        static_cast<std::uint32_t>(std::to_underlying(MemoryCacheCapabilityBit::KvRecurrent)) |
        static_cast<std::uint32_t>(std::to_underlying(MemoryCacheCapabilityBit::FullState)) |
        static_cast<std::uint32_t>(
            std::to_underlying(MemoryCacheCapabilityBit::ResidentCheckpoint)) |
        static_cast<std::uint32_t>(std::to_underlying(MemoryCacheCapabilityBit::ResidentAttention));

    [[nodiscard]] static constexpr std::expected<MemoryCacheCapabilities, CheckpointPoolError>
    from_bits(std::uint32_t bits) noexcept {
        if ((bits & ~kValidMask) != 0U) {
            return std::unexpected(CheckpointPoolError::UnsupportedMemory);
        }
        return MemoryCacheCapabilities{bits};
    }

    [[nodiscard]] static constexpr MemoryCacheCapabilities none() noexcept {
        return MemoryCacheCapabilities{0};
    }

    [[nodiscard]] constexpr bool has(MemoryCacheCapabilityBit bit) const noexcept {
        return (bits_ & static_cast<std::uint32_t>(std::to_underlying(bit))) != 0U;
    }

    [[nodiscard]] constexpr bool supports_resident() const noexcept {
        return has(MemoryCacheCapabilityBit::Resident);
    }

    [[nodiscard]] constexpr std::uint32_t raw_bits() const noexcept { return bits_; }

    friend constexpr bool operator==(MemoryCacheCapabilities,
                                     MemoryCacheCapabilities) noexcept = default;

private:
    explicit constexpr MemoryCacheCapabilities(std::uint32_t bits) noexcept : bits_{bits} {}
    std::uint32_t bits_;
};

static_assert(!std::is_default_constructible_v<MemoryCacheCapabilities>);
static_assert(!std::is_constructible_v<MemoryCacheCapabilities, std::uint32_t>);
static_assert(std::is_trivially_copyable_v<MemoryCacheCapabilities>);

/// Validated bitmask of `CheckpointPartBit` flags.
class CheckpointPartMask {
public:
    static constexpr std::uint32_t kValidMask =
        static_cast<std::uint32_t>(std::to_underlying(CheckpointPartBit::KvPage)) |
        static_cast<std::uint32_t>(std::to_underlying(CheckpointPartBit::Recurrent));

    [[nodiscard]] static constexpr std::expected<CheckpointPartMask, CheckpointPoolError>
    from_bits(std::uint32_t bits) noexcept {
        if ((bits & ~kValidMask) != 0U) {
            return std::unexpected(CheckpointPoolError::UnsupportedMemory);
        }
        return CheckpointPartMask{bits};
    }

    [[nodiscard]] static constexpr CheckpointPartMask full_state_only() noexcept {
        return CheckpointPartMask{0};
    }

    [[nodiscard]] constexpr bool has(CheckpointPartBit bit) const noexcept {
        return (bits_ & static_cast<std::uint32_t>(std::to_underlying(bit))) != 0U;
    }

    [[nodiscard]] constexpr bool needs_kv_page() const noexcept {
        return has(CheckpointPartBit::KvPage);
    }

    [[nodiscard]] constexpr bool needs_recurrent() const noexcept {
        return has(CheckpointPartBit::Recurrent);
    }

    [[nodiscard]] constexpr std::uint32_t raw_bits() const noexcept { return bits_; }

    friend constexpr bool operator==(CheckpointPartMask, CheckpointPartMask) noexcept = default;

private:
    explicit constexpr CheckpointPartMask(std::uint32_t bits) noexcept : bits_{bits} {}
    std::uint32_t bits_;
};

static_assert(!std::is_default_constructible_v<CheckpointPartMask>);
static_assert(!std::is_constructible_v<CheckpointPartMask, std::uint32_t>);
static_assert(std::is_trivially_copyable_v<CheckpointPartMask>);

/// Move-only RAII buffer holding host bytes for one recurrent checkpoint.
class CheckpointBuffer {
public:
#if defined(__cpp_lib_smart_ptr_for_overwrite) && __cpp_lib_smart_ptr_for_overwrite >= 202002L
    static constexpr bool uses_new_fallback = false;
#else
    static constexpr bool uses_new_fallback = true;
#endif

    /// Polymorphic owner for page-locked or externally managed backing memory.
    struct Backing {
        virtual ~Backing() noexcept = default;
        [[nodiscard]] virtual std::span<std::byte> bytes() noexcept = 0;
    };

    CheckpointBuffer(const CheckpointBuffer&) = delete;
    CheckpointBuffer& operator=(const CheckpointBuffer&) = delete;
    CheckpointBuffer(CheckpointBuffer&& other) noexcept;
    CheckpointBuffer& operator=(CheckpointBuffer&& other) noexcept;
    ~CheckpointBuffer() = default;

    /// Allocates uninitialized pageable heap storage of `size` bytes.
    [[nodiscard]] static std::expected<CheckpointBuffer, CheckpointPoolError>
    allocate_heap(std::size_t size) noexcept;

    /// Adopts a custom backing holding at least `size` bytes.
    [[nodiscard]] static std::expected<CheckpointBuffer, CheckpointPoolError>
    from_backing(std::size_t size, std::unique_ptr<Backing> backing) noexcept;

    /// Mutable view into owned storage.
    [[nodiscard]] std::span<std::byte> bytes() & noexcept;
    [[nodiscard]] std::span<std::byte> bytes() &&
        SKIPPY_DELETE(
            "a temporary CheckpointBuffer cannot hand out bytes it borrows; name the buffer first");

    /// Read-only view into owned storage.
    [[nodiscard]] std::span<const std::byte> bytes() const& noexcept;
    [[nodiscard]] std::span<const std::byte> bytes() const&& SKIPPY_DELETE(
        "a temporary CheckpointBuffer cannot hand out bytes it borrows; name the buffer first");

    [[nodiscard]] std::size_t size() const noexcept { return size_; }
    [[nodiscard]] bool pinned() const noexcept {
        return std::holds_alternative<std::unique_ptr<Backing>>(owner_);
    }

private:
    // NOLINTNEXTLINE(modernize-avoid-c-arrays): uninitialized runtime-sized byte buffer
    using HeapStorage = std::unique_ptr<std::byte[]>;
    using Storage = std::variant<HeapStorage, std::unique_ptr<Backing>>;

    CheckpointBuffer(std::size_t size, Storage owner) noexcept
        : owner_(std::move(owner)), size_(size) {}

    Storage owner_;
    std::size_t size_ = 0;
};

static_assert(!std::is_copy_constructible_v<CheckpointBuffer>);
static_assert(!std::is_copy_assignable_v<CheckpointBuffer>);
static_assert(std::is_nothrow_move_constructible_v<CheckpointBuffer>);
static_assert(std::is_nothrow_move_assignable_v<CheckpointBuffer>);
static_assert(std::is_nothrow_destructible_v<CheckpointBuffer>);

/// Optional allocator interface for page-locked checkpoint buffer backings.
class PinnedAllocator {
public:
    PinnedAllocator() = default;
    PinnedAllocator(const PinnedAllocator&) = delete;
    PinnedAllocator& operator=(const PinnedAllocator&) = delete;
    virtual ~PinnedAllocator() noexcept = default;

    /// Returns a backing of at least `bytes`, or nullptr to fall back to pageable heap.
    [[nodiscard]] virtual std::unique_ptr<CheckpointBuffer::Backing>
    allocate(std::size_t bytes) = 0;
};

using PinnedFactory = std::unique_ptr<CheckpointBuffer::Backing> (*)(std::size_t bytes,
                                                                     std::uintptr_t context);

struct PinnedFactorySpec {
    PinnedFactory create = nullptr;
    std::uintptr_t context = 0;
};

namespace detail {

template <std::size_t... Index>
constexpr std::array<std::size_t, sizeof...(Index)>
make_index_array(std::index_sequence<Index...> /*seq*/) noexcept {
    return {{Index...}};
}

} // namespace detail

/// Lock-free, wait-free 256-slot pool of uniform-size `CheckpointBuffer`s.
/// `take()` and `give_back()` are wait-free across threads; `reserve()`,
/// `reserve_budget()`, `set_reserved()`, and moves must be serialised by the caller.
class CheckpointPool {
public:
    static constexpr std::size_t kMaxSlots = 256;

    explicit CheckpointPool(std::size_t buffer_size = 0,
                            std::unique_ptr<PinnedAllocator> pinned = nullptr);
    CheckpointPool(std::size_t buffer_size, PinnedFactorySpec pinned_factory);

    CheckpointPool(const CheckpointPool&) = delete;
    CheckpointPool& operator=(const CheckpointPool&) = delete;
    CheckpointPool(CheckpointPool&& other) noexcept;
    CheckpointPool& operator=(CheckpointPool&& other) noexcept;
    ~CheckpointPool() = default;

    [[nodiscard]] std::size_t buffer_size() const noexcept { return buffer_bytes_; }
    [[nodiscard]] std::size_t free_count() const noexcept;
    [[nodiscard]] std::size_t allocations_after_reserve() const noexcept;
    [[nodiscard]] bool reserved() const noexcept;
    [[nodiscard]] bool has_pinned_allocator() const noexcept {
        return pinned_allocator_ != nullptr;
    }

    void set_reserved(bool reserved) noexcept;

    [[nodiscard]] std::expected<CheckpointBuffer, CheckpointPoolError> take();
    [[nodiscard]] std::expected<void, CheckpointPoolError>
    give_back(CheckpointBuffer buffer) noexcept;
    [[nodiscard]] std::expected<void, CheckpointPoolError> reserve(PoolReserveSpec spec);
    [[nodiscard]] std::expected<CheckpointByteCount, CheckpointPoolError>
    reserve_budget(CheckpointByteCount max_bytes);

private:
    static constexpr std::size_t kWordBits = 64;
    static constexpr std::size_t kWordCount = kMaxSlots / kWordBits;
    static_assert(kMaxSlots % kWordBits == 0);
    static_assert(std::atomic<std::uint64_t>::is_always_lock_free);

    static constexpr auto kBitIndices =
        detail::make_index_array(std::make_index_sequence<kWordBits>{});
    static constexpr auto kWordIndices =
        detail::make_index_array(std::make_index_sequence<kWordCount>{});

    class SlotClaim {
    public:
        SlotClaim(SlotClaim&&) noexcept = default;
        SlotClaim& operator=(SlotClaim&&) noexcept = default;
        SlotClaim(const SlotClaim&) = delete;
        SlotClaim& operator=(const SlotClaim&) = delete;

        [[nodiscard]] std::size_t slot() const noexcept { return slot_; }

    private:
        friend class CheckpointPool;
        friend class SlotMask;
        explicit SlotClaim(std::size_t slot) noexcept : slot_(slot) {}
        std::size_t slot_;
    };

    class SlotMask {
    public:
        [[nodiscard]] std::optional<SlotClaim> claim() noexcept;
        void publish(SlotClaim claim) noexcept;
        [[nodiscard]] std::size_t count() const noexcept;
        void assign_first(std::size_t n) noexcept;

    private:
        std::array<std::atomic<std::uint64_t>, kWordCount> words_{};
    };

    struct SlotTable {
        SlotTable() noexcept { vacant.assign_first(kMaxSlots); }

        [[nodiscard]] std::optional<CheckpointBuffer>& at(const SlotClaim& claim) noexcept {
            return buffers[claim.slot()];
        }

        SlotMask filled;
        SlotMask vacant;
        std::atomic<bool> reserved{false};
        std::atomic<std::size_t> late_allocations{0};
        std::array<std::optional<CheckpointBuffer>, kMaxSlots> buffers{};
    };

    [[nodiscard]] std::expected<CheckpointBuffer, CheckpointPoolError> allocate_buffer();

    std::size_t buffer_bytes_ = 0;
    std::unique_ptr<PinnedAllocator> pinned_allocator_;
    std::unique_ptr<SlotTable> slots_;
};

static_assert(!std::is_copy_constructible_v<CheckpointPool>);
static_assert(!std::is_copy_assignable_v<CheckpointPool>);
static_assert(std::is_nothrow_move_constructible_v<CheckpointPool>);
static_assert(std::is_nothrow_move_assignable_v<CheckpointPool>);
static_assert(std::is_nothrow_destructible_v<CheckpointPool>);

/// Tracks resident recurrent cell reservations up to `capacity`.
class ResidentCellBudget {
public:
    ResidentCellBudget() noexcept = default;
    explicit ResidentCellBudget(std::uint32_t capacity) noexcept : capacity_{capacity} {}

    [[nodiscard]] bool try_take() noexcept {
        if (held_ >= capacity_) return false;
        ++held_;
        return true;
    }

    [[nodiscard]] std::expected<void, CheckpointPoolError> give() noexcept {
        if (held_ == 0U) return std::unexpected(CheckpointPoolError::ExhaustedResidentCells);
        --held_;
        return {};
    }

    [[nodiscard]] std::uint32_t capacity() const noexcept { return capacity_; }
    [[nodiscard]] std::uint32_t held() const noexcept { return held_; }
    [[nodiscard]] std::uint32_t available() const noexcept {
        return capacity_ - std::min(held_, capacity_);
    }

private:
    std::uint32_t capacity_ = 0;
    std::uint32_t held_ = 0;
};

static_assert(std::is_trivially_copyable_v<ResidentCellBudget>);

/// Recurrent payload attached to a resident prefix: none, pooled host buffer, or shared cell size.
using ResidentCellBytes = std::variant<std::monostate, CheckpointBuffer, CheckpointByteCount>;

/// One retained resident prefix entry keyed by `CacheSeqId`.
struct ResidentPrefixEntry {
    std::vector<Token> tokens;
    ResidentCellBytes recurrent;
};

static_assert(!std::is_copy_constructible_v<ResidentPrefixEntry>);
static_assert(!std::is_copy_assignable_v<ResidentPrefixEntry>);
static_assert(std::is_nothrow_move_constructible_v<ResidentPrefixEntry>);
static_assert(std::is_nothrow_move_assignable_v<ResidentPrefixEntry>);
static_assert(std::is_nothrow_destructible_v<ResidentPrefixEntry>);

/// Move-only owner of retained resident prefix entries, checkpoint buffer pool,
/// and resident cell budget. `*not thread-affine; serialise calls*` (zero `std::mutex`).
class ResidentPrefixTable {
public:
    ResidentPrefixTable() = default;
    explicit ResidentPrefixTable(CheckpointPool pool,
                                 ResidentCellBudget cell_budget = ResidentCellBudget{}) noexcept
        : pool_(std::move(pool)), cell_budget_(cell_budget) {}

    ResidentPrefixTable(const ResidentPrefixTable&) = delete;
    ResidentPrefixTable& operator=(const ResidentPrefixTable&) = delete;
    ResidentPrefixTable(ResidentPrefixTable&& other) noexcept;
    ResidentPrefixTable& operator=(ResidentPrefixTable&& other) noexcept;
    ~ResidentPrefixTable() = default;

    /// Saves an attention-only prefix; idempotent when `tokens` matches an existing entry.
    [[nodiscard]] std::expected<void, CheckpointPoolError>
    save_attention_only(CacheSeqId seq_id, std::span<const Token> tokens);

    /// Saves a prefix backed by `buffer`, upgrading an attention-only entry with
    /// matching tokens or recycling `buffer` on recurrent match or conflict.
    [[nodiscard]] std::expected<void, CheckpointPoolError>
    save_with_buffer(CacheSeqId seq_id, std::span<const Token> tokens, CheckpointBuffer buffer);

    /// Saves a prefix sharing a resident cell of `cell_bytes`, upgrading an
    /// attention-only entry with matching tokens and claiming from `cell_budget_`.
    [[nodiscard]] std::expected<void, CheckpointPoolError>
    save_with_cell(CacheSeqId seq_id, std::span<const Token> tokens,
                   CheckpointByteCount cell_bytes);

    [[nodiscard]] bool has(CacheSeqId seq_id) const noexcept;
    [[nodiscard]] bool matches_tokens(CacheSeqId seq_id,
                                      std::span<const Token> tokens) const noexcept;

    /// View into the cached token prefix for `seq_id`, if present.
    [[nodiscard]] std::optional<std::span<const Token>>
    tokens_of(CacheSeqId seq_id) const& noexcept;
    [[nodiscard]] std::optional<std::span<const Token>> tokens_of(CacheSeqId) const&& SKIPPY_DELETE(
        "a temporary ResidentPrefixTable cannot hand out token spans it borrows; name the table "
        "first");

    /// View into the cached host checkpoint buffer for `seq_id`, if held as `CheckpointBuffer`.
    [[nodiscard]] std::optional<std::span<const std::byte>>
    checkpoint_bytes_of(CacheSeqId seq_id) const& noexcept;
    [[nodiscard]] std::optional<std::span<const std::byte>> checkpoint_bytes_of(
        CacheSeqId) const&& SKIPPY_DELETE("a temporary ResidentPrefixTable cannot hand out buffer "
                                          "spans it borrows; name the table "
                                          "first");

    /// Shared cell byte count for `seq_id`, if held as a resident cell.
    [[nodiscard]] std::optional<CheckpointByteCount>
    resident_cell_of(CacheSeqId seq_id) const noexcept;

    /// Total cached bytes for `seq_id` (recurrent payload/cell plus token identity capacity).
    [[nodiscard]] std::expected<CheckpointByteCount, CheckpointPoolError>
    resident_bytes(CacheSeqId seq_id) const noexcept;

    /// Drops `seq_id`, returning any host buffer to `pool_` or releasing any resident cell.
    [[nodiscard]] std::expected<void, CheckpointPoolError> drop(CacheSeqId seq_id) noexcept;

    [[nodiscard]] std::size_t size() const noexcept { return entries_.size(); }
    [[nodiscard]] bool empty() const noexcept { return entries_.empty(); }

    /// Borrow of the owned checkpoint buffer pool.
    [[nodiscard]] CheckpointPool& pool() & noexcept { return pool_; }
    [[nodiscard]] CheckpointPool& pool() &&
        SKIPPY_DELETE("a temporary ResidentPrefixTable cannot hand out a reference to its pool");
    [[nodiscard]] const CheckpointPool& pool() const& noexcept { return pool_; }
    [[nodiscard]] const CheckpointPool& pool() const&& SKIPPY_DELETE(
        "a temporary ResidentPrefixTable cannot hand out a reference to its pool");

    /// Borrow of the owned resident cell budget.
    [[nodiscard]] const ResidentCellBudget& cell_budget() const& noexcept { return cell_budget_; }
    [[nodiscard]] const ResidentCellBudget& cell_budget() const&& SKIPPY_DELETE(
        "a temporary ResidentPrefixTable cannot hand out a reference to its cell budget");

private:
    // Declared before `entries_` so pooled buffers and cell accounting outlive table nodes.
    CheckpointPool pool_;
    ResidentCellBudget cell_budget_;
    std::map<CacheSeqId, ResidentPrefixEntry> entries_;
};

static_assert(!std::is_copy_constructible_v<ResidentPrefixTable>);
static_assert(!std::is_copy_assignable_v<ResidentPrefixTable>);
static_assert(std::is_nothrow_move_constructible_v<ResidentPrefixTable>);
static_assert(std::is_nothrow_move_assignable_v<ResidentPrefixTable>);
static_assert(std::is_nothrow_destructible_v<ResidentPrefixTable>);

} // namespace skippy
