#pragma once

// Native resident prefix-cache wrappers over `skippy/state.h` and `skippy/runtime.h`,
// plus shared state failure and pinned-buffer RAII types.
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
//   ResidentPrefixSession  move-only RAII owner of `skippy_session*` via
//                          `StagedSessionDeleter`, borrowing the parent `StagedModel`
//   All free functions borrow `StagedModel`, `StagedSession`, `ResidentPrefixSession`,
//   and spans for the duration of the call only.
//
// Threading:
//   `GgmlPinnedBuffer` and `ResidentPrefixSession` are *not thread-affine; serialise
//   calls*: each may move across threads, and its owner must serialise mutating calls
//   against reads/destruction. `create_session_from_resident_prefix()` takes
//   `const StagedModel&` (matching `StagedModel::create_session() const`) because
//   `skippy_model` internally synchronises its lanes and resident prefix table.

#include "checkpoint_pool.h"
#include "ggml-backend.h"
#include "llama-state.h"
#include "llama/staged.h"
#include "skippy/poison.h"
#include "skippy/state.h"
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
    skippy_kv_page_desc desc{};
    std::vector<std::byte> payload;
};

using ResidentKvPageExport = KvPageExport;

/// Move-only RAII owner of a `skippy_session*` restored from a resident prefix.
class ResidentPrefixSession {
public:
    ResidentPrefixSession() = default;
    ResidentPrefixSession(ResidentPrefixSession&&) noexcept = default;
    ResidentPrefixSession& operator=(ResidentPrefixSession&&) noexcept = default;
    ResidentPrefixSession(const ResidentPrefixSession&) = delete;
    ResidentPrefixSession& operator=(const ResidentPrefixSession&) = delete;
    ~ResidentPrefixSession() noexcept = default;

    [[nodiscard]] explicit operator bool() const noexcept { return session_ != nullptr; }
    [[nodiscard]] skippy_session* native() const noexcept { return session_.get(); }
    [[nodiscard]] std::uint32_t batch_width() noexcept;
    [[nodiscard]] std::expected<void, StateFailure> reset() noexcept;

private:
    friend std::expected<ResidentPrefixSession, StateFailure>
    create_session_from_resident_prefix(const StagedModel& model, ResidentCacheSeqId cache_seq_id,
                                        std::span<const Token> tokens) noexcept;

    explicit ResidentPrefixSession(
        std::unique_ptr<skippy_session, StagedSessionDeleter> session) noexcept
        : session_(std::move(session)) {}

    std::unique_ptr<skippy_session, StagedSessionDeleter> session_;
};

static_assert(!std::is_copy_constructible_v<ResidentPrefixSession>);
static_assert(!std::is_copy_assignable_v<ResidentPrefixSession>);
static_assert(std::is_nothrow_move_constructible_v<ResidentPrefixSession>);
static_assert(std::is_nothrow_move_assignable_v<ResidentPrefixSession>);
static_assert(std::is_nothrow_destructible_v<ResidentPrefixSession>);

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
reserve_resident_checkpoints(StagedModel& model, std::uint64_t max_bytes) noexcept;

[[nodiscard]] std::expected<ResidentPrefixSession, StateFailure>
create_session_from_resident_prefix(const StagedModel& model, ResidentCacheSeqId cache_seq_id,
                                    std::span<const Token> tokens) noexcept;

[[nodiscard]] std::expected<void, StateFailure>
save_resident_prefix(StagedSession& session, ResidentCacheSeqId cache_seq_id,
                     ResidentPrefixLength prefix_length) noexcept;
[[nodiscard]] std::expected<void, StateFailure>
save_resident_prefix(ResidentPrefixSession& session, ResidentCacheSeqId cache_seq_id,
                     ResidentPrefixLength prefix_length) noexcept;

[[nodiscard]] std::expected<void, StateFailure>
restore_resident_prefix(StagedSession& session, ResidentCacheSeqId cache_seq_id,
                        std::span<const Token> tokens) noexcept;
[[nodiscard]] std::expected<void, StateFailure>
restore_resident_prefix(ResidentPrefixSession& session, ResidentCacheSeqId cache_seq_id,
                        std::span<const Token> tokens) noexcept;

[[nodiscard]] std::expected<ResidentKvPageExport, StateFailure>
export_resident_kv_page(StagedSession& session, ResidentCacheSeqId cache_seq_id,
                        const KvPageQuerySpec& query) noexcept;
[[nodiscard]] std::expected<ResidentKvPageExport, StateFailure>
export_resident_kv_page(ResidentPrefixSession& session, ResidentCacheSeqId cache_seq_id,
                        const KvPageQuerySpec& query) noexcept;

[[nodiscard]] std::expected<std::size_t, StateFailure>
export_resident_kv_page_into(StagedSession& session, ResidentCacheSeqId cache_seq_id,
                             const KvPageQuerySpec& query, skippy_kv_page_desc& out_desc,
                             std::span<std::byte> output) noexcept;

[[nodiscard]] std::expected<std::vector<std::byte>, StateFailure>
export_resident_recurrent_state(StagedSession& session, ResidentCacheSeqId cache_seq_id) noexcept;
[[nodiscard]] std::expected<std::vector<std::byte>, StateFailure>
export_resident_recurrent_state(ResidentPrefixSession& session,
                                ResidentCacheSeqId cache_seq_id) noexcept;

[[nodiscard]] std::expected<std::size_t, StateFailure>
export_resident_recurrent_state_into(StagedSession& session, ResidentCacheSeqId cache_seq_id,
                                     std::span<std::byte> output) noexcept;

[[nodiscard]] std::expected<std::uint64_t, StateFailure>
resident_prefix_bytes(StagedSession& session, ResidentCacheSeqId cache_seq_id) noexcept;
[[nodiscard]] std::expected<std::uint64_t, StateFailure>
resident_prefix_bytes(ResidentPrefixSession& session, ResidentCacheSeqId cache_seq_id) noexcept;

[[nodiscard]] std::expected<std::uint64_t, StateFailure>
memory_used_cells(StagedSession& session) noexcept;
[[nodiscard]] std::expected<std::uint64_t, StateFailure>
memory_used_cells(ResidentPrefixSession& session) noexcept;

[[nodiscard]] std::expected<void, StateFailure>
drop_resident_sequence(StagedSession& session, ResidentCacheSeqId cache_seq_id) noexcept;
[[nodiscard]] std::expected<void, StateFailure>
drop_resident_sequence(ResidentPrefixSession& session, ResidentCacheSeqId cache_seq_id) noexcept;

} // namespace skippy::llama
