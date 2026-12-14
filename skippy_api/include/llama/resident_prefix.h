#pragma once

// Native resident prefix-cache and pinned-buffer wrappers over `llama-state.h` and
// `checkpoint_pool.h`, plus shared state failure and pinned-buffer RAII types.
//
// Ownership:
//   StateErrorCode         a value
//   StateFailure           a value owning its diagnostic `message`
//   GgmlPinnedBuffer       move-only RAII owner of `ggml_backend_buffer_t`, freed via
//                          `ggml_backend_buffer_free()`; `bytes()` returns a view into
//                          owned storage while the buffer remains alive and unmoved
//   ResidentCacheSeqId     a value: validated sequence ID in `[0, 256)`
//   ResidentPrefixLength   a value: validated prefix length in `[0, INT32_MAX]`
//   StateRangeSpec         a value
//   KvPageQuerySpec        a value
//   KvPageExport           a value owning exported payload bytes
//   ResidentCellSharing    a value
//   ResidentSaveOutcome    trivially copyable value
//   ResidentDropOutcome    trivially copyable value
//   ResidentPrefixCache    move-only owner of `CheckpointPool`, `ResidentCellBudget`,
//                          and `ResidentPrefixTable` (`include/checkpoint_pool.h`),
//                          borrowing no `llama_context*` between calls; callers must
//                          drop the cache before freeing the parent `llama_context*`
//                          when CUDA page-locked host buffers are used
//   All free functions and `ResidentPrefixCache` methods borrow `llama_context*`,
//   `StagedModel`, `StagedSession`, and spans for the duration of the call only.
//
// Threading:
//   `GgmlPinnedBuffer` and `ResidentPrefixCache` are *not thread-affine; serialise
//   calls*: each may move across threads, and its owner must serialise mutating calls
//   against reads/destruction (zero `std::mutex`).

#include "checkpoint_pool.h"
#include "ggml-backend.h"
#include "kv_page.h"
#include "llama-state.h"
#include "llama/staged.h"
#include "session_state.h"
#include "skippy/poison.h"
#include "types.h"

#include <compare>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <limits>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

namespace skippy::llama {

/// Why a native state, KV-page, resident-prefix, or verify-window operation failed.
enum class StateErrorCode : std::uint8_t {
    InvalidArgument,
    Unsupported,
    BufferTooSmall,
    RuntimeError,
    OutOfMemory,
};

/// Native state boundary failure with a categorised error code and explanation.
struct StateFailure {
    StateErrorCode code = StateErrorCode::InvalidArgument;
    std::string message;
};

static_assert(std::is_nothrow_move_constructible_v<StateFailure>);

/// Move-only RAII owner of a `ggml_backend_buffer_t` pinned host allocation.
class GgmlPinnedBuffer {
public:
    GgmlPinnedBuffer() noexcept = default;
    ~GgmlPinnedBuffer() noexcept { reset(); }

    GgmlPinnedBuffer(const GgmlPinnedBuffer&) = delete;
    GgmlPinnedBuffer& operator=(const GgmlPinnedBuffer&) = delete;

    GgmlPinnedBuffer(GgmlPinnedBuffer&& other) noexcept
        : buffer_(std::exchange(other.buffer_, nullptr)), size_(std::exchange(other.size_, 0)) {}

    GgmlPinnedBuffer& operator=(GgmlPinnedBuffer&& other) noexcept {
        if (this != &other) {
            reset();
            buffer_ = std::exchange(other.buffer_, nullptr);
            size_ = std::exchange(other.size_, 0);
        }
        return *this;
    }

    // NOLINTBEGIN(skippy-no-raw-pointer): borrowed non-owning ggml backend buffer type handle
    /// Allocates `size` bytes only if `pinned` yields a non-null buffer of exact type
    /// `pinned`, capacity at least `size`, and non-null base pointer.
    [[nodiscard]] static std::optional<GgmlPinnedBuffer>
    allocate_if_exact(ggml_backend_buffer_type_t pinned, std::size_t size) noexcept;
    // NOLINTEND(skippy-no-raw-pointer)

    [[nodiscard]] std::span<std::byte> bytes() & noexcept;
    [[nodiscard]] std::span<const std::byte> bytes() const& noexcept;
    [[nodiscard]] std::span<std::byte> bytes() &&
        SKIPPY_DELETE(
            "a temporary cannot hand out a view over its pinned buffer; name the buffer first");
    [[nodiscard]] std::span<const std::byte> bytes() const&& SKIPPY_DELETE(
        "a temporary cannot hand out a view over its pinned buffer; name the buffer first");

    [[nodiscard]] std::size_t size() const noexcept { return size_; }
    [[nodiscard]] explicit operator bool() const noexcept { return buffer_ != nullptr; }

    void reset() noexcept;

private:
    // NOLINTNEXTLINE(skippy-no-raw-pointer): adopts ownership of a newly allocated ggml_backend_buffer_t
    GgmlPinnedBuffer(ggml_backend_buffer_t buffer, std::size_t size) noexcept
        : buffer_(buffer), size_(size) {}

    // NOLINTNEXTLINE(skippy-no-raw-pointer): owning cell freed via ggml_backend_buffer_free
    ggml_backend_buffer_t buffer_ = nullptr;
    std::size_t size_ = 0;
};

static_assert(!std::is_copy_constructible_v<GgmlPinnedBuffer>);
static_assert(!std::is_copy_assignable_v<GgmlPinnedBuffer>);
static_assert(std::is_nothrow_move_constructible_v<GgmlPinnedBuffer>);
static_assert(std::is_nothrow_move_assignable_v<GgmlPinnedBuffer>);
static_assert(std::is_nothrow_destructible_v<GgmlPinnedBuffer>);

/// Validated resident-cache sequence slot in `[0, 256)`.
class ResidentCacheSeqId {
public:
    static constexpr std::int32_t kMaxCount = 256;

    [[nodiscard]] static constexpr std::expected<ResidentCacheSeqId, StateErrorCode>
    make(std::int32_t id) noexcept {
        if (id < 0 || id >= kMaxCount) {
            return std::unexpected(StateErrorCode::InvalidArgument);
        }
        return ResidentCacheSeqId{id};
    }

    [[nodiscard]] constexpr std::int32_t get() const noexcept { return id_; }

    friend constexpr bool operator==(ResidentCacheSeqId, ResidentCacheSeqId) = default;
    friend constexpr auto operator<=>(ResidentCacheSeqId, ResidentCacheSeqId) = default;

private:
    explicit constexpr ResidentCacheSeqId(std::int32_t id) noexcept : id_{id} {}
    std::int32_t id_;
};

static_assert(!std::is_default_constructible_v<ResidentCacheSeqId>);
static_assert(!std::is_constructible_v<ResidentCacheSeqId, std::int32_t>);
static_assert(std::is_trivially_copyable_v<ResidentCacheSeqId>);

/// Validated resident-prefix token count in `[0, INT32_MAX]`.
class ResidentPrefixLength {
public:
    [[nodiscard]] static constexpr std::expected<ResidentPrefixLength, StateErrorCode>
    make(std::size_t length) noexcept {
        if (length > static_cast<std::size_t>(std::numeric_limits<std::int32_t>::max())) {
            return std::unexpected(StateErrorCode::InvalidArgument);
        }
        return ResidentPrefixLength{length};
    }

    [[nodiscard]] constexpr std::size_t as_size() const noexcept { return length_; }
    [[nodiscard]] constexpr std::uint64_t as_u64() const noexcept {
        return static_cast<std::uint64_t>(length_);
    }

    friend constexpr bool operator==(ResidentPrefixLength, ResidentPrefixLength) = default;
    friend constexpr auto operator<=>(ResidentPrefixLength, ResidentPrefixLength) = default;

private:
    explicit constexpr ResidentPrefixLength(std::size_t length) noexcept : length_{length} {}
    std::size_t length_;
};

static_assert(!std::is_default_constructible_v<ResidentPrefixLength>);
static_assert(!std::is_constructible_v<ResidentPrefixLength, std::size_t>);
static_assert(!std::is_constructible_v<ResidentPrefixLength, std::uint64_t>);
static_assert(std::is_trivially_copyable_v<ResidentPrefixLength>);

/// Layer span `[layer_start, layer_end)` for state and KV-page operations.
struct StateRangeSpec {
    std::int32_t layer_start = 0;
    std::int32_t layer_end = 0;
};

/// Layer and token window for KV-page export queries.
struct KvPageQuerySpec {
    StateRangeSpec layers{};
    std::uint64_t token_start = 0;
    std::uint64_t token_count = 0;
};

/// Owned KV-page descriptor and payload bytes returned by two-phase export.
struct KvPageExport {
    llama_kv_page_desc desc{};
    std::vector<std::byte> payload;
};

/// Native resident KV-page export payload returned by two-phase export.
using ResidentKvPageExport = KvPageExport;

/// Whether `ResidentPrefixCache::save_prefix` may COW-share a recurrent device cell.
enum class ResidentCellSharing : std::uint8_t {
    /// Share a whole recurrent cell when the context and budget allow it.
    Allow = 0,
    /// Force a host checkpoint copy (for example while an unsettled in-place verify window is
    /// active).
    HostCopyOnly = 1,
};

/// Outcome returned when saving a resident prefix into `ResidentPrefixCache`.
struct ResidentSaveOutcome {
    std::uint64_t resident_bytes = 0;
    bool uses_resident_cell = false;

    friend constexpr bool operator==(ResidentSaveOutcome, ResidentSaveOutcome) = default;
};

static_assert(std::is_trivially_copyable_v<ResidentSaveOutcome>);

/// Outcome returned after dropping one or more resident prefix sequences.
struct ResidentDropOutcome {
    std::uint64_t used_attention_cells = 0;
    bool attention_cells_known = false;

    friend constexpr bool operator==(ResidentDropOutcome, ResidentDropOutcome) = default;
};

static_assert(std::is_trivially_copyable_v<ResidentDropOutcome>);

/// Move-only host resident prefix cache owning `CheckpointPool`, `ResidentCellBudget`,
/// and `ResidentPrefixTable` over borrowed `llama_context*` handles (`llama-state.h`).
/// `*not thread-affine; serialise calls*` (zero `std::mutex`).
class ResidentPrefixCache {
public:
    ResidentPrefixCache(const ResidentPrefixCache&) = delete;
    ResidentPrefixCache& operator=(const ResidentPrefixCache&) = delete;
    ResidentPrefixCache(ResidentPrefixCache&&) noexcept = default;
    ResidentPrefixCache& operator=(ResidentPrefixCache&&) noexcept = default;
    ~ResidentPrefixCache() noexcept = default;

    // NOLINTBEGIN(skippy-no-raw-pointer): borrowed non-owning llama_context handle
    [[nodiscard]] static std::expected<ResidentPrefixCache, StateFailure>
    create(const llama_context* ctx, std::uint32_t lane_count) noexcept;
    // NOLINTEND(skippy-no-raw-pointer)

    [[nodiscard]] LaneBound lane_count() const noexcept { return lane_count_; }
    [[nodiscard]] std::size_t checkpoint_buffer_size() const noexcept {
        return table_.pool().buffer_size();
    }
    [[nodiscard]] std::uint32_t resident_cell_capacity() const noexcept {
        return table_.cell_budget().capacity();
    }
    [[nodiscard]] std::uint32_t resident_cells_available() const noexcept {
        return table_.cell_budget().available();
    }
    [[nodiscard]] std::size_t entry_count() const noexcept { return table_.size(); }

    [[nodiscard]] std::expected<std::uint64_t, StateFailure>
    reserve_checkpoints(std::uint64_t max_bytes) noexcept;

    // NOLINTBEGIN(skippy-no-raw-pointer): borrowed non-owning llama_context handle
    [[nodiscard]] std::expected<ResidentSaveOutcome, StateFailure>
    save_prefix(llama_context* ctx, SequenceId src_seq_id, std::int32_t cache_seq_id,
                SessionPosition session_pos, std::span<const Token> prefix_tokens,
                ResidentCellSharing sharing) noexcept;

    [[nodiscard]] bool uses_resident_cell(std::int32_t cache_seq_id) const noexcept;

    [[nodiscard]] std::expected<void, StateFailure>
    restore_prefix(llama_context* ctx, SequenceId dst_seq_id, std::int32_t cache_seq_id,
                   std::span<const Token> tokens) noexcept;

    [[nodiscard]] std::expected<ResidentDropOutcome, StateFailure>
    drop_sequence(llama_context* ctx, std::int32_t cache_seq_id) noexcept;

    [[nodiscard]] std::expected<ResidentDropOutcome, StateFailure>
    drop_sequences(llama_context* ctx, std::span<const std::int32_t> cache_seq_ids) noexcept;

    [[nodiscard]] std::expected<std::uint64_t, StateFailure>
    resident_prefix_bytes(const llama_context* ctx, std::int32_t cache_seq_id) const noexcept;

    [[nodiscard]] std::expected<llama_kv_page_desc, StateFailure>
    export_resident_kv_page_layout(llama_context* ctx, std::int32_t cache_seq_id,
                                   const KvPageQuerySpec& query) noexcept;

    [[nodiscard]] std::expected<std::size_t, StateFailure>
    export_resident_kv_page_into(llama_context* ctx, std::int32_t cache_seq_id,
                                 const KvPageQuerySpec& query, llama_kv_page_desc& out_desc,
                                 std::span<std::byte> output) noexcept;

    [[nodiscard]] std::expected<std::size_t, StateFailure>
    export_resident_kv_page_component_into(llama_context* ctx, std::int32_t cache_seq_id,
                                           KvPageComponentRole role, const KvPageQuerySpec& query,
                                           llama_kv_page_desc& out_desc,
                                           std::span<std::byte> output) noexcept;

    [[nodiscard]] std::expected<std::size_t, StateFailure>
    resident_recurrent_state_size(const llama_context* ctx,
                                  std::int32_t cache_seq_id) const noexcept;

    [[nodiscard]] std::expected<std::size_t, StateFailure>
    export_resident_recurrent_state_into(llama_context* ctx, std::int32_t cache_seq_id,
                                         std::span<std::byte> output) noexcept;

    [[nodiscard]] std::expected<void, StateFailure>
    copy_resident_recurrent_range(llama_context* ctx, std::int32_t cache_seq_id, std::size_t offset,
                                  std::span<std::byte> output) noexcept;
    // NOLINTEND(skippy-no-raw-pointer)

private:
    ResidentPrefixCache(LaneBound lane_count, ResidentPrefixTable table) noexcept
        : lane_count_(lane_count), table_(std::move(table)) {}

    LaneBound lane_count_;
    ResidentPrefixTable table_;
};

static_assert(!std::is_copy_constructible_v<ResidentPrefixCache>);
static_assert(!std::is_copy_assignable_v<ResidentPrefixCache>);
static_assert(std::is_nothrow_move_constructible_v<ResidentPrefixCache>);
static_assert(std::is_nothrow_move_assignable_v<ResidentPrefixCache>);
static_assert(std::is_nothrow_destructible_v<ResidentPrefixCache>);

// NOLINTBEGIN(skippy-no-raw-pointer): borrowed non-owning llama_context handle
[[nodiscard]] std::expected<MemoryCacheCapabilities, StateFailure>
context_memory_cache_capabilities(const llama_context* ctx) noexcept;
[[nodiscard]] std::uint32_t context_kv_pool_cells(const llama_context* ctx) noexcept;
[[nodiscard]] std::expected<CheckpointPartMask, StateFailure>
context_checkpoint_parts(const llama_context* ctx) noexcept;
[[nodiscard]] std::expected<std::uint64_t, StateFailure>
context_memory_used_attention_cells(const llama_context* ctx) noexcept;
// NOLINTEND(skippy-no-raw-pointer)

[[nodiscard]] std::uint32_t memory_cache_capabilities(const StagedModel& model) noexcept;
[[nodiscard]] std::uint32_t kv_pool_cells(const StagedModel& model) noexcept;
[[nodiscard]] std::uint32_t checkpoint_parts(const StagedModel& model) noexcept;

[[nodiscard]] std::expected<std::uint64_t, StateFailure>
memory_used_cells(StagedSession& session) noexcept;

} // namespace skippy::llama
