#include "checkpoint_pool.h"

#include "skippy/narrow.h"

#include <algorithm>
#include <atomic>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <limits>
#include <memory>
#include <new>
#include <optional>
#include <ranges>
#include <span>
#include <utility>
#include <variant>
#include <vector>

namespace skippy {
namespace {

constexpr std::size_t kMaxAllocationBytes =
    static_cast<std::size_t>(std::numeric_limits<std::ptrdiff_t>::max());

[[nodiscard]] bool valid_prefix_tokens(std::span<const Token> tokens) noexcept {
    constexpr auto kMaxTokens = static_cast<std::size_t>(std::numeric_limits<std::int32_t>::max());
    return !tokens.empty() && tokens.size() <= kMaxTokens;
}

class FactoryPinnedAllocator final : public PinnedAllocator {
public:
    explicit FactoryPinnedAllocator(PinnedFactorySpec spec) noexcept : spec_(spec) {}

    [[nodiscard]] std::unique_ptr<CheckpointBuffer::Backing> allocate(std::size_t bytes) override {
        if (spec_.create == nullptr) return nullptr;
        return spec_.create(bytes, spec_.context);
    }

private:
    PinnedFactorySpec spec_;
};

} // namespace

CheckpointBuffer::CheckpointBuffer(CheckpointBuffer&& other) noexcept
    : owner_(std::exchange(other.owner_, HeapStorage{})),
      size_(std::exchange(other.size_, std::size_t{0})) {}

CheckpointBuffer& CheckpointBuffer::operator=(CheckpointBuffer&& other) noexcept {
    if (this == &other) return *this;
    owner_ = std::exchange(other.owner_, HeapStorage{});
    size_ = std::exchange(other.size_, std::size_t{0});
    return *this;
}

std::expected<CheckpointBuffer, CheckpointPoolError>
CheckpointBuffer::allocate_heap(std::size_t size) noexcept {
    if (size > kMaxAllocationBytes) {
        return std::unexpected(CheckpointPoolError::InvalidBufferSize);
    }
    if (size == 0) {
        return CheckpointBuffer{0, HeapStorage{}};
    }
    try {
#if defined(__cpp_lib_smart_ptr_for_overwrite) && __cpp_lib_smart_ptr_for_overwrite >= 202002L
        // NOLINTNEXTLINE(modernize-avoid-c-arrays): uninitialized runtime-sized buffer
        auto bytes = std::make_unique_for_overwrite<std::byte[]>(size);
#else
        // NOLINTNEXTLINE(modernize-avoid-c-arrays): uninitialized runtime-sized buffer
        HeapStorage bytes(new std::byte[size]);
#endif
        return CheckpointBuffer{size, std::move(bytes)};
    } catch (const std::bad_alloc&) {
        return std::unexpected(CheckpointPoolError::AllocationFailed);
    }
}

std::expected<CheckpointBuffer, CheckpointPoolError>
CheckpointBuffer::from_backing(std::size_t size, std::unique_ptr<Backing> backing) noexcept {
    if (backing == nullptr) {
        return std::unexpected(CheckpointPoolError::AllocationFailed);
    }
    if (size > kMaxAllocationBytes || backing->bytes().size() < size) {
        return std::unexpected(CheckpointPoolError::InvalidBufferSize);
    }
    return CheckpointBuffer{size, std::move(backing)};
}

std::span<std::byte> CheckpointBuffer::bytes() & noexcept {
    if (size_ == 0) return {};
    if (std::holds_alternative<HeapStorage>(owner_)) {
        const HeapStorage& storage = *std::get_if<HeapStorage>(&owner_);
        if (storage == nullptr) return {};
        return std::span<std::byte>{storage.get(), size_};
    }
    if (std::holds_alternative<std::unique_ptr<Backing>>(owner_)) {
        const std::unique_ptr<Backing>& storage = *std::get_if<std::unique_ptr<Backing>>(&owner_);
        if (storage == nullptr) return {};
        const std::span<std::byte> backing_bytes = storage->bytes();
        return backing_bytes.first(std::min(size_, backing_bytes.size()));
    }
    return {};
}

std::span<const std::byte> CheckpointBuffer::bytes() const& noexcept {
    if (size_ == 0) return {};
    if (std::holds_alternative<HeapStorage>(owner_)) {
        const HeapStorage& storage = *std::get_if<HeapStorage>(&owner_);
        if (storage == nullptr) return {};
        return std::span<const std::byte>{storage.get(), size_};
    }
    if (std::holds_alternative<std::unique_ptr<Backing>>(owner_)) {
        const std::unique_ptr<Backing>& storage = *std::get_if<std::unique_ptr<Backing>>(&owner_);
        if (storage == nullptr) return {};
        const std::span<std::byte> backing_bytes = storage->bytes();
        return backing_bytes.first(std::min(size_, backing_bytes.size()));
    }
    return {};
}

std::optional<CheckpointPool::SlotClaim> CheckpointPool::SlotMask::claim() noexcept {
    std::optional<SlotClaim> claimed;
    auto& words = words_;
    if (!std::ranges::any_of(kWordIndices, [&words, &claimed](std::size_t w) noexcept {
            std::atomic<std::uint64_t>& word = words[w];
            const std::uint64_t seen = word.load(std::memory_order_relaxed);
            if (seen == 0U) return false;
            return std::ranges::any_of(kBitIndices, [&](std::size_t b) noexcept {
                const std::uint64_t bit = std::uint64_t{1} << b;
                if ((seen & bit) == 0U ||
                    (word.fetch_and(~bit, std::memory_order_acquire) & bit) == 0U) {
                    return false;
                }
                claimed.emplace(SlotClaim{(w * kWordBits) + b});
                return true;
            });
        })) {
        return std::nullopt;
    }
    return claimed;
}

void CheckpointPool::SlotMask::publish(SlotClaim claim) noexcept {
    words_[claim.slot() / kWordBits].fetch_or(std::uint64_t{1} << (claim.slot() % kWordBits),
                                              std::memory_order_release);
}

std::size_t CheckpointPool::SlotMask::count() const noexcept {
    return std::ranges::fold_left(
        words_, std::size_t{0}, [](std::size_t total, const std::atomic<std::uint64_t>& word) {
            const int pop = std::popcount(word.load(std::memory_order_acquire));
            return total + static_cast<std::size_t>(pop); // bounded by: std::popcount in [0, 64]
        });
}

void CheckpointPool::SlotMask::assign_first(std::size_t n) noexcept {
    auto& words = words_;
    std::ranges::for_each(kWordIndices, [&words, n](std::size_t w) noexcept {
        const std::size_t first = w * kWordBits;
        const std::size_t set = n > first ? std::min(n - first, kWordBits) : 0U;
        const std::uint64_t mask =
            set == kWordBits ? ~std::uint64_t{0} : (std::uint64_t{1} << set) - 1U;
        words[w].store(mask, std::memory_order_release);
    });
}

CheckpointPool::CheckpointPool(std::size_t buffer_size, std::unique_ptr<PinnedAllocator> pinned)
    : buffer_bytes_(buffer_size), pinned_allocator_(std::move(pinned)),
      slots_(std::make_unique<SlotTable>()) {}

CheckpointPool::CheckpointPool(std::size_t buffer_size, PinnedFactorySpec pinned_factory)
    : CheckpointPool(buffer_size, pinned_factory.create != nullptr
                                      ? std::make_unique<FactoryPinnedAllocator>(pinned_factory)
                                      : nullptr) {}

CheckpointPool::CheckpointPool(CheckpointPool&& other) noexcept
    : buffer_bytes_(std::exchange(other.buffer_bytes_, std::size_t{0})),
      pinned_allocator_(std::exchange(other.pinned_allocator_, nullptr)),
      slots_(std::exchange(other.slots_, nullptr)) {}

CheckpointPool& CheckpointPool::operator=(CheckpointPool&& other) noexcept {
    if (this == &other) return *this;
    buffer_bytes_ = std::exchange(other.buffer_bytes_, std::size_t{0});
    pinned_allocator_ = std::exchange(other.pinned_allocator_, nullptr);
    slots_ = std::exchange(other.slots_, nullptr);
    return *this;
}

std::size_t CheckpointPool::free_count() const noexcept {
    return slots_ != nullptr ? slots_->filled.count() : std::size_t{0};
}

std::size_t CheckpointPool::allocations_after_reserve() const noexcept {
    return slots_ != nullptr ? slots_->late_allocations.load(std::memory_order_relaxed)
                             : std::size_t{0};
}

bool CheckpointPool::reserved() const noexcept {
    return slots_ != nullptr && slots_->reserved.load(std::memory_order_acquire);
}

void CheckpointPool::set_reserved(bool reserved) noexcept {
    if (slots_ != nullptr) {
        slots_->reserved.store(reserved, std::memory_order_release);
    }
}

std::expected<CheckpointBuffer, CheckpointPoolError> CheckpointPool::allocate_buffer() {
    if (buffer_bytes_ > kMaxAllocationBytes) {
        return std::unexpected(CheckpointPoolError::InvalidBufferSize);
    }
    if (pinned_allocator_ != nullptr) {
        std::unique_ptr<CheckpointBuffer::Backing> backing;
        // NOLINTBEGIN(bugprone-empty-catch): pinned failure falls back to pageable heap
        try {
            backing = pinned_allocator_->allocate(buffer_bytes_);
        } catch (const std::bad_alloc&) {
        }
        // NOLINTEND(bugprone-empty-catch)
        if (backing != nullptr && backing->bytes().size() >= buffer_bytes_) {
            return CheckpointBuffer::from_backing(buffer_bytes_, std::move(backing));
        }
    }
    return CheckpointBuffer::allocate_heap(buffer_bytes_);
}

std::expected<CheckpointBuffer, CheckpointPoolError> CheckpointPool::take() {
    if (slots_ == nullptr) {
        return allocate_buffer();
    }
    if (auto claim = slots_->filled.claim()) {
        auto& held = slots_->at(*claim);
        if (held.has_value()) {
            CheckpointBuffer buffer = std::move(*held);
            held.reset();
            slots_->vacant.publish(std::move(*claim));
            return buffer;
        }
        slots_->vacant.publish(std::move(*claim));
    }
    auto allocated = allocate_buffer();
    if (!allocated) return std::unexpected(allocated.error());
    if (slots_->reserved.load(std::memory_order_acquire)) {
        slots_->late_allocations.fetch_add(1, std::memory_order_relaxed);
    }
    return allocated;
}

std::expected<void, CheckpointPoolError>
CheckpointPool::give_back(CheckpointBuffer buffer) noexcept {
    if (buffer.size() != buffer_bytes_) {
        return std::unexpected(CheckpointPoolError::InvalidBufferSize);
    }
    if (slots_ == nullptr) {
        return {};
    }
    if (auto claim = slots_->vacant.claim()) {
        slots_->at(*claim).emplace(std::move(buffer));
        slots_->filled.publish(std::move(*claim));
    }
    return {};
}

std::expected<void, CheckpointPoolError> CheckpointPool::reserve(PoolReserveSpec spec) {
    if (buffer_bytes_ > kMaxAllocationBytes) {
        return std::unexpected(CheckpointPoolError::InvalidBufferSize);
    }
    if (slots_ == nullptr) {
        try {
            slots_ = std::make_unique<SlotTable>();
        } catch (const std::bad_alloc&) {
            return std::unexpected(CheckpointPoolError::AllocationFailed);
        }
    }

    const std::size_t capacity = std::min(spec.limit, kMaxSlots);
    const std::size_t wanted = std::min(spec.warm, capacity);
    const std::size_t existing = free_count();

    std::vector<CheckpointBuffer> buffers;
    try {
        buffers.reserve(std::max(existing, wanted));
    } catch (const std::bad_alloc&) {
        return std::unexpected(CheckpointPoolError::AllocationFailed);
    }

    SlotTable& slots = *slots_;
    std::ranges::for_each(std::views::iota(std::size_t{0}, existing),
                          [&slots, &buffers](std::size_t) {
                              if (auto claim = slots.filled.claim()) {
                                  auto& held = slots.at(*claim);
                                  if (held.has_value()) {
                                      buffers.push_back(std::move(*held));
                                      held.reset();
                                  }
                                  slots.vacant.publish(std::move(*claim));
                              }
                          });

    CheckpointPool& self = *this;
    const std::size_t needed_warm = wanted > buffers.size() ? wanted - buffers.size() : 0U;
    std::expected<void, CheckpointPoolError> alloc_result{};
    std::ranges::for_each(std::views::iota(std::size_t{0}, needed_warm), [&](std::size_t) {
        if (!alloc_result) return;
        auto buffer = self.allocate_buffer();
        if (!buffer) {
            alloc_result = std::unexpected(buffer.error());
            return;
        }
        std::ranges::fill(buffer->bytes(), std::byte{0});
        buffers.push_back(std::move(*buffer));
    });

    if (!alloc_result) {
        std::ranges::for_each(buffers, [&self](CheckpointBuffer& buf) {
            if (const auto res = self.give_back(std::move(buf)); !res) {
                // Restore failure leaves excess buffers dropped cleanly.
            }
        });
        return std::unexpected(alloc_result.error());
    }

    slots_->vacant.assign_first(capacity);
    std::ranges::for_each(buffers, [&self](CheckpointBuffer& buf) {
        if (const auto res = self.give_back(std::move(buf)); !res) {
            // Pool capacity is clamped; excess buffers drop cleanly.
        }
    });
    slots_->reserved.store(true, std::memory_order_release);
    return {};
}

std::expected<CheckpointByteCount, CheckpointPoolError>
CheckpointPool::reserve_budget(CheckpointByteCount max_bytes) {
    if (buffer_bytes_ == 0) {
        return CheckpointByteCount::zero();
    }
    const std::uint64_t fits_u64 = max_bytes.bytes() / static_cast<std::uint64_t>(buffer_bytes_);
    const std::size_t fits = static_cast<std::size_t>(std::min<std::uint64_t>(
        fits_u64, std::numeric_limits<std::size_t>::max())); // bounded by: std::min with SIZE_MAX
    const auto reserved_res = reserve(PoolReserveSpec{.limit = fits, .warm = fits});
    if (!reserved_res) return std::unexpected(reserved_res.error());
    return CheckpointByteCount::from_size(free_count() * buffer_bytes_);
}

ResidentPrefixTable::ResidentPrefixTable(ResidentPrefixTable&& other) noexcept
    : pool_(std::move(other.pool_)),
      cell_budget_(std::exchange(other.cell_budget_, ResidentCellBudget{})),
      entries_(std::move(other.entries_)) {}

ResidentPrefixTable& ResidentPrefixTable::operator=(ResidentPrefixTable&& other) noexcept {
    if (this == &other) return *this;
    pool_ = std::move(other.pool_);
    cell_budget_ = std::exchange(other.cell_budget_, ResidentCellBudget{});
    entries_ = std::move(other.entries_);
    return *this;
}

std::expected<void, CheckpointPoolError>
ResidentPrefixTable::save_attention_only(CacheSeqId seq_id, std::span<const Token> tokens) {
    if (!valid_prefix_tokens(tokens)) {
        return std::unexpected(CheckpointPoolError::SequenceBoundaryMismatch);
    }
    if (const auto existing = entries_.find(seq_id); existing != entries_.end()) {
        if (std::ranges::equal(existing->second.tokens, tokens) &&
            std::holds_alternative<std::monostate>(existing->second.recurrent)) {
            return {};
        }
        return std::unexpected(CheckpointPoolError::SequenceConflict);
    }
    try {
        std::vector<Token> copied_tokens(tokens.begin(), tokens.end());
        auto [it, inserted] = entries_.try_emplace(seq_id);
        if (!inserted) return std::unexpected(CheckpointPoolError::SequenceConflict);
        it->second.tokens = std::move(copied_tokens);
        return {};
    } catch (const std::bad_alloc&) {
        return std::unexpected(CheckpointPoolError::AllocationFailed);
    }
}

std::expected<void, CheckpointPoolError>
ResidentPrefixTable::save_with_buffer(CacheSeqId seq_id, std::span<const Token> tokens,
                                      CheckpointBuffer buffer) {
    if (!valid_prefix_tokens(tokens)) {
        return std::unexpected(CheckpointPoolError::SequenceBoundaryMismatch);
    }
    if (buffer.size() != pool_.buffer_size()) {
        return std::unexpected(CheckpointPoolError::InvalidBufferSize);
    }
    if (const auto existing = entries_.find(seq_id); existing != entries_.end()) {
        if (std::ranges::equal(existing->second.tokens, tokens)) {
            if (std::holds_alternative<std::monostate>(existing->second.recurrent)) {
                existing->second.recurrent = std::move(buffer);
                return {};
            }
            if (std::holds_alternative<CheckpointBuffer>(existing->second.recurrent)) {
                if (const auto recycled = pool_.give_back(std::move(buffer)); !recycled) {
                    return std::unexpected(recycled.error());
                }
                return {};
            }
        }
        if (const auto recycled = pool_.give_back(std::move(buffer)); !recycled) {
            return std::unexpected(recycled.error());
        }
        return std::unexpected(CheckpointPoolError::SequenceConflict);
    }
    try {
        std::vector<Token> copied_tokens(tokens.begin(), tokens.end());
        auto [it, inserted] = entries_.try_emplace(seq_id);
        if (!inserted) {
            if (const auto recycled = pool_.give_back(std::move(buffer)); !recycled) {
                return std::unexpected(recycled.error());
            }
            return std::unexpected(CheckpointPoolError::SequenceConflict);
        }
        it->second.tokens = std::move(copied_tokens);
        it->second.recurrent = std::move(buffer);
        return {};
    } catch (const std::bad_alloc&) {
        if (const auto recycled = pool_.give_back(std::move(buffer)); !recycled) {
            return std::unexpected(CheckpointPoolError::AllocationFailed);
        }
        return std::unexpected(CheckpointPoolError::AllocationFailed);
    }
}

std::expected<void, CheckpointPoolError>
ResidentPrefixTable::save_with_cell(CacheSeqId seq_id, std::span<const Token> tokens,
                                    CheckpointByteCount cell_bytes) {
    if (!valid_prefix_tokens(tokens)) {
        return std::unexpected(CheckpointPoolError::SequenceBoundaryMismatch);
    }
    if (const auto existing = entries_.find(seq_id); existing != entries_.end()) {
        if (std::ranges::equal(existing->second.tokens, tokens)) {
            if (std::holds_alternative<std::monostate>(existing->second.recurrent)) {
                if (!cell_budget_.try_take()) {
                    return std::unexpected(CheckpointPoolError::ExhaustedResidentCells);
                }
                existing->second.recurrent = cell_bytes;
                return {};
            }
            if (std::holds_alternative<CheckpointByteCount>(existing->second.recurrent) &&
                *std::get_if<CheckpointByteCount>(&existing->second.recurrent) == cell_bytes) {
                return {};
            }
        }
        return std::unexpected(CheckpointPoolError::SequenceConflict);
    }
    if (!cell_budget_.try_take()) {
        return std::unexpected(CheckpointPoolError::ExhaustedResidentCells);
    }
    try {
        std::vector<Token> copied_tokens(tokens.begin(), tokens.end());
        auto [it, inserted] = entries_.try_emplace(seq_id);
        if (!inserted) {
            if (const auto returned = cell_budget_.give(); !returned) {
                return std::unexpected(returned.error());
            }
            return std::unexpected(CheckpointPoolError::SequenceConflict);
        }
        it->second.tokens = std::move(copied_tokens);
        it->second.recurrent = cell_bytes;
        return {};
    } catch (const std::bad_alloc&) {
        if (const auto returned = cell_budget_.give(); !returned) {
            return std::unexpected(CheckpointPoolError::AllocationFailed);
        }
        return std::unexpected(CheckpointPoolError::AllocationFailed);
    }
}

bool ResidentPrefixTable::has(CacheSeqId seq_id) const noexcept {
    return entries_.contains(seq_id);
}

bool ResidentPrefixTable::matches_tokens(CacheSeqId seq_id,
                                         std::span<const Token> tokens) const noexcept {
    if (tokens.empty()) return false;
    const auto found = entries_.find(seq_id);
    if (found == entries_.end()) return false;
    const ResidentPrefixEntry& entry = found->second;
    const bool has_recurrent = !std::holds_alternative<std::monostate>(entry.recurrent);
    if (has_recurrent) {
        return std::ranges::equal(entry.tokens, tokens);
    }
    if (tokens.size() > entry.tokens.size()) return false;
    return std::ranges::equal(tokens, std::span<const Token>{entry.tokens}.first(tokens.size()));
}

std::optional<std::span<const Token>>
ResidentPrefixTable::tokens_of(CacheSeqId seq_id) const& noexcept {
    const auto found = entries_.find(seq_id);
    if (found == entries_.end()) return std::nullopt;
    return std::span<const Token>{found->second.tokens};
}

std::optional<std::span<const std::byte>>
ResidentPrefixTable::checkpoint_bytes_of(CacheSeqId seq_id) const& noexcept {
    const auto found = entries_.find(seq_id);
    if (found == entries_.end()) return std::nullopt;
    if (!std::holds_alternative<CheckpointBuffer>(found->second.recurrent)) return std::nullopt;
    return std::get_if<CheckpointBuffer>(&found->second.recurrent)->bytes();
}

std::optional<CheckpointByteCount>
ResidentPrefixTable::resident_cell_of(CacheSeqId seq_id) const noexcept {
    const auto found = entries_.find(seq_id);
    if (found == entries_.end()) return std::nullopt;
    if (!std::holds_alternative<CheckpointByteCount>(found->second.recurrent)) return std::nullopt;
    return *std::get_if<CheckpointByteCount>(&found->second.recurrent);
}

std::expected<CheckpointByteCount, CheckpointPoolError>
ResidentPrefixTable::resident_bytes(CacheSeqId seq_id) const noexcept {
    const auto found = entries_.find(seq_id);
    if (found == entries_.end()) {
        return std::unexpected(CheckpointPoolError::SequenceNotFound);
    }
    std::uint64_t recurrent_bytes = 0;
    if (std::holds_alternative<CheckpointBuffer>(found->second.recurrent)) {
        recurrent_bytes = static_cast<std::uint64_t>(
            std::get_if<CheckpointBuffer>(&found->second.recurrent)->size());
    } else if (std::holds_alternative<CheckpointByteCount>(found->second.recurrent)) {
        recurrent_bytes = std::get_if<CheckpointByteCount>(&found->second.recurrent)->bytes();
    }
    const auto token_cap = narrow<std::uint64_t>(found->second.tokens.capacity());
    if (!token_cap) return std::unexpected(CheckpointPoolError::InvalidByteCount);
    const auto token_bytes =
        checked_mul<std::uint64_t>(*token_cap, static_cast<std::uint64_t>(sizeof(Token)));
    if (!token_bytes) return std::unexpected(CheckpointPoolError::InvalidByteCount);
    const auto total = checked_add<std::uint64_t>(recurrent_bytes, *token_bytes);
    if (!total) return std::unexpected(CheckpointPoolError::InvalidByteCount);
    return CheckpointByteCount::make(*total);
}

std::expected<void, CheckpointPoolError> ResidentPrefixTable::drop(CacheSeqId seq_id) noexcept {
    const auto found = entries_.find(seq_id);
    if (found == entries_.end()) {
        return std::unexpected(CheckpointPoolError::SequenceNotFound);
    }
    std::expected<void, CheckpointPoolError> release_status{};
    if (std::holds_alternative<CheckpointBuffer>(found->second.recurrent)) {
        release_status =
            pool_.give_back(std::move(*std::get_if<CheckpointBuffer>(&found->second.recurrent)));
    } else if (std::holds_alternative<CheckpointByteCount>(found->second.recurrent)) {
        release_status = cell_budget_.give();
    }
    entries_.erase(found);
    return release_status;
}

} // namespace skippy
