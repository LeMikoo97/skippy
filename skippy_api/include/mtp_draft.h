#pragma once

// Pure C++23 multi-token prediction (MTP) draft planning and prefix state:
// models bounded draft proposals (up to 8 tokens), sidecar prefix hidden state
// and recent-row trim retention, target-to-sidecar sync plans, single-head vs
// chained-head draft planning, and activation-frame input-embedding lookup.
//
// Ownership:
//   MtpDraftError, MtpChainingMode, MtpSyncAction,
//   MtpPendingDraftDisposition, MtpProposeMode, MtpTrimDecision
//                           closed value enums
//   MtpHiddenWidth          value: positive hidden width proven by make()
//   MtpHeadDepth            value: validated NextN head depth fitting int32_t
//   MtpDraftCount           value: bounded draft token count in [0, 8]
//   MtpBatchRow             value: validated 0-based batch row index fitting int32_t
//   MtpDraftProposal        value: bounded MTP draft proposal (0..8 valid tokens);
//                           `tokens()` borrows `*this` (`&`-qualified, deleted on `const&&`)
//   MtpPendingDraft         value: validated pending draft anchor (pos, token, end_pos > pos)
//   MtpRuntimeCapabilities  value: observed MTP capability/architecture summary
//   MtpPrefixState          move-only owner of `pending_hidden_` and `recent_hidden_`;
//                           `pending_hidden()` and `recent_hidden_at()` return views into
//                           owned storage (`&`-qualified, deleted on `const&&`)
//   MtpSyncPlan             move-only validated sync plan owning `decode_rows_`;
//                           `decode_rows()` borrows `*this` (`&`-qualified, deleted on `const&&`)
//   MtpProposePlan          value: validated proposal mode, draft limit, and resume position
//
// Threading: `MtpPrefixState` and `MtpSyncPlan` are *not thread-affine; serialise
// calls*: each may move to another thread, and its owner serialises every call on it.
//
// Nothing here depends on llama.cpp.

#include "activation_layout.h"
#include "session_state.h"
#include "skippy/narrow.h"
#include "skippy/poison.h"
#include "types.h"

#include <algorithm>
#include <array>
#include <compare>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <limits>
#include <optional>
#include <span>
#include <type_traits>
#include <utility>
#include <vector>

namespace skippy {

inline constexpr std::size_t kMtpMaxDraftTokens = 8;
inline constexpr std::size_t kMtpRecentHiddenRowLimit = 16;
inline constexpr std::uint32_t kMtpDraftVersion = 1;
inline constexpr std::uint32_t kMtpF32GgmlTypeId = 0;

/// Inkling MTP input-embedding activation part identity (32 bytes).
inline constexpr std::array<std::uint8_t, kActivationIdentityBytes> kMtpInputEmbeddingIdentityBytes{
    0x0d, 0x5b, 0x22, 0xa5, 0xde, 0x94, 0xde, 0x79, 0x94, 0xcb, 0x12, 0x03, 0x9a, 0x51, 0xd3, 0x41,
    0x4d, 0x8a, 0x65, 0x4f, 0x67, 0xbc, 0x21, 0xdb, 0x43, 0x58, 0x56, 0xf7, 0x8c, 0x52, 0x9c, 0x89,
};

/// Returns the validated `ActivationIdentity` for MTP input-embedding parts.
[[nodiscard]] std::expected<ActivationIdentity, ActivationLayoutError>
mtp_input_embedding_identity() noexcept;

/// Why an MTP pure validation, state update, or planning operation was refused.
enum class MtpDraftError : std::uint8_t {
    EmptyProposal,
    DraftLimitExceeded,
    InvalidToken,
    InvalidDuration,
    InvalidPosition,
    PositionOverflow,
    HiddenWidthMismatch,
    EmptyHiddenRow,
    InvalidHiddenRowLength,
    InvalidDepthCount,
    InvalidBatchCount,
};

/// How NextN heads execute when drafting or syncing sidecar inputs.
enum class MtpChainingMode : std::uint8_t {
    SingleHead = 0,
    ChainedAdvancing = 1,
    ChainedSamePosition = 2,
};

/// Top-level action for syncing target inputs into the MTP sidecar.
enum class MtpSyncAction : std::uint8_t {
    NoOp = 0,
    PrimePendingHidden = 1,
    SyncSidecar = 2,
};

/// How an unconsumed pending draft overlaps the target batch being synced.
enum class MtpPendingDraftDisposition : std::uint8_t {
    None = 0,
    PruneFullWindow = 1,
    KeepAcceptedFirstPruneTail = 2,
    PruneRejectedDraft = 3,
};

/// Execution strategy for `MtpProposePlan`.
enum class MtpProposeMode : std::uint8_t {
    Skip = 0,
    ChainedPrefixRows = 1,
    SingleRowIterative = 2,
};

/// Outcome of rewinding `MtpPrefixState` to a kept token count.
enum class MtpTrimDecision : std::uint8_t {
    ClearAll = 0,
    KeepPrefix = 1,
};

/// Validated positive hidden dimension (`> 0`) for MTP pre-norm state rows.
class MtpHiddenWidth {
public:
    [[nodiscard]] static constexpr std::expected<MtpHiddenWidth, MtpDraftError>
    make(std::int32_t width) noexcept {
        if (width <= 0) {
            return std::unexpected(MtpDraftError::HiddenWidthMismatch);
        }
        return MtpHiddenWidth{width};
    }

    [[nodiscard]] constexpr std::int32_t as_i32() const noexcept { return width_; }
    [[nodiscard]] constexpr std::size_t as_size() const noexcept {
        return static_cast<std::size_t>(width_); // bounded by: make() enforces width_ > 0
    }

    [[nodiscard]] constexpr std::optional<std::size_t> row_bytes() const noexcept {
        return checked_mul<std::size_t>(as_size(), sizeof(float));
    }

    friend constexpr bool operator==(MtpHiddenWidth, MtpHiddenWidth) = default;
    friend constexpr auto operator<=>(MtpHiddenWidth, MtpHiddenWidth) = default;

private:
    explicit constexpr MtpHiddenWidth(std::int32_t width) noexcept : width_{width} {}
    std::int32_t width_;
};

static_assert(!std::is_default_constructible_v<MtpHiddenWidth>);
static_assert(!std::is_constructible_v<MtpHiddenWidth, std::int32_t>);
static_assert(std::is_trivially_copyable_v<MtpHiddenWidth>);

/// Validated NextN head depth count (`>= 0`, fitting `int32_t`).
class MtpHeadDepth {
public:
    [[nodiscard]] static constexpr MtpHeadDepth zero() noexcept { return MtpHeadDepth{0U}; }
    [[nodiscard]] static constexpr MtpHeadDepth single() noexcept { return MtpHeadDepth{1U}; }

    [[nodiscard]] static constexpr std::expected<MtpHeadDepth, MtpDraftError>
    make(std::uint32_t depth_count) noexcept {
        if (!narrow<std::int32_t>(depth_count).has_value()) {
            return std::unexpected(MtpDraftError::InvalidDepthCount);
        }
        return MtpHeadDepth{depth_count};
    }

    [[nodiscard]] static constexpr std::expected<MtpHeadDepth, MtpDraftError>
    from_i32(std::int32_t depth_count) noexcept {
        const auto narrowed = narrow<std::uint32_t>(depth_count);
        if (!narrowed.has_value()) {
            return std::unexpected(MtpDraftError::InvalidDepthCount);
        }
        return MtpHeadDepth{*narrowed};
    }

    [[nodiscard]] constexpr std::uint32_t count() const noexcept { return depth_count_; }
    [[nodiscard]] constexpr bool chains_heads() const noexcept { return depth_count_ > 1U; }

    [[nodiscard]] constexpr std::int32_t offset_for_step(std::size_t draft_step) const noexcept {
        if (depth_count_ == 0U) return 0;
        const std::size_t mod = draft_step % static_cast<std::size_t>(depth_count_);
        return static_cast<std::int32_t>(mod); // bounded by: mod < depth_count_ <= INT32_MAX
    }

    friend constexpr bool operator==(MtpHeadDepth, MtpHeadDepth) = default;
    friend constexpr auto operator<=>(MtpHeadDepth, MtpHeadDepth) = default;

private:
    explicit constexpr MtpHeadDepth(std::uint32_t depth_count) noexcept
        : depth_count_{depth_count} {}
    std::uint32_t depth_count_;
};

static_assert(!std::is_default_constructible_v<MtpHeadDepth>);
static_assert(!std::is_constructible_v<MtpHeadDepth, std::uint32_t>);
static_assert(!std::is_constructible_v<MtpHeadDepth, std::int32_t>);
static_assert(std::is_trivially_copyable_v<MtpHeadDepth>);

/// Validated MTP draft budget in `[0, kMtpMaxDraftTokens]`.
class MtpDraftCount {
public:
    [[nodiscard]] static constexpr MtpDraftCount zero() noexcept { return MtpDraftCount{0U}; }

    [[nodiscard]] static constexpr MtpDraftCount clamp(std::size_t requested) noexcept {
        return MtpDraftCount{std::min(requested, kMtpMaxDraftTokens)};
    }

    [[nodiscard]] static constexpr std::expected<MtpDraftCount, MtpDraftError>
    make(std::size_t requested) noexcept {
        if (requested > kMtpMaxDraftTokens) {
            return std::unexpected(MtpDraftError::DraftLimitExceeded);
        }
        return MtpDraftCount{requested};
    }

    [[nodiscard]] constexpr std::size_t tokens() const noexcept { return tokens_; }
    [[nodiscard]] constexpr std::int32_t as_i32() const noexcept {
        return static_cast<std::int32_t>(tokens_); // bounded by: tokens_ <= kMtpMaxDraftTokens (8)
    }

    friend constexpr bool operator==(MtpDraftCount, MtpDraftCount) = default;
    friend constexpr auto operator<=>(MtpDraftCount, MtpDraftCount) = default;

private:
    explicit constexpr MtpDraftCount(std::size_t tokens) noexcept : tokens_{tokens} {}
    std::size_t tokens_;
};

static_assert(!std::is_default_constructible_v<MtpDraftCount>);
static_assert(!std::is_constructible_v<MtpDraftCount, std::size_t>);
static_assert(std::is_trivially_copyable_v<MtpDraftCount>);

/// Validated non-negative 0-based batch row index fitting signed 32-bit batch indices.
class MtpBatchRow {
public:
    [[nodiscard]] static constexpr std::expected<MtpBatchRow, MtpDraftError>
    from_index(std::size_t index) noexcept {
        const auto i32 = narrow<std::int32_t>(index);
        if (!i32.has_value()) {
            return std::unexpected(MtpDraftError::InvalidBatchCount);
        }
        return MtpBatchRow{Raw{.index = index, .i32 = *i32}};
    }

    [[nodiscard]] constexpr std::size_t as_size() const noexcept { return index_; }
    [[nodiscard]] constexpr std::int32_t as_i32() const noexcept { return as_i32_; }

    friend constexpr bool operator==(MtpBatchRow, MtpBatchRow) = default;
    friend constexpr auto operator<=>(MtpBatchRow, MtpBatchRow) = default;

private:
    struct Raw {
        std::size_t index;
        std::int32_t i32;
    };

    explicit constexpr MtpBatchRow(Raw raw) noexcept : index_{raw.index}, as_i32_{raw.i32} {}

    std::size_t index_;
    std::int32_t as_i32_;
};

static_assert(!std::is_default_constructible_v<MtpBatchRow>);
static_assert(!std::is_constructible_v<MtpBatchRow, std::size_t>);
static_assert(!std::is_constructible_v<MtpBatchRow, std::int32_t>);
static_assert(std::is_trivially_copyable_v<MtpBatchRow>);

/// Bounded native MTP draft proposal holding at most 8 validated non-negative tokens.
class MtpDraftProposal {
public:
    static constexpr std::uint32_t kVersion = kMtpDraftVersion;
    static constexpr std::size_t kMaxDraftTokens = kMtpMaxDraftTokens;

    [[nodiscard]] static constexpr MtpDraftProposal unavailable() noexcept {
        return MtpDraftProposal{false, 0U, {}, 0};
    }

    [[nodiscard]] static constexpr std::expected<MtpDraftProposal, MtpDraftError>
    make(std::span<const Token> tokens, std::int64_t proposal_compute_us = 0) noexcept {
        if (tokens.empty()) {
            return std::unexpected(MtpDraftError::EmptyProposal);
        }
        if (tokens.size() > kMaxDraftTokens) {
            return std::unexpected(MtpDraftError::DraftLimitExceeded);
        }
        if (proposal_compute_us < 0) {
            return std::unexpected(MtpDraftError::InvalidDuration);
        }
        const bool all_valid = std::ranges::all_of(
            tokens, [](Token token) noexcept { return std::to_underlying(token) >= 0; });
        if (!all_valid) {
            return std::unexpected(MtpDraftError::InvalidToken);
        }
        std::array<Token, kMaxDraftTokens> copied{};
        std::ranges::copy(tokens, copied.begin());
        return MtpDraftProposal{true, tokens.size(), copied, proposal_compute_us};
    }

    [[nodiscard]] constexpr std::uint32_t version() const noexcept { return version_; }
    [[nodiscard]] constexpr bool available() const noexcept { return available_; }
    [[nodiscard]] constexpr std::size_t token_count() const noexcept { return token_count_; }
    [[nodiscard]] constexpr std::int64_t proposal_compute_us() const noexcept {
        return proposal_compute_us_;
    }

    /// View into `token_ids_`.
    [[nodiscard]] constexpr std::span<const Token> tokens() const& noexcept {
        return std::span<const Token>{token_ids_}.first(token_count_);
    }
    [[nodiscard]] std::span<const Token> tokens() const&& SKIPPY_DELETE(
        "a temporary MTP draft proposal cannot hand out tokens it borrows; name the proposal "
        "first");

    friend constexpr bool operator==(const MtpDraftProposal&, const MtpDraftProposal&) = default;

private:
    constexpr MtpDraftProposal(bool available, std::size_t token_count,
                               std::array<Token, kMaxDraftTokens> token_ids,
                               std::int64_t proposal_compute_us) noexcept
        : available_{available}, token_count_{token_count}, token_ids_{token_ids},
          proposal_compute_us_{proposal_compute_us} {}

    std::uint32_t version_ = kVersion;
    bool available_ = false;
    std::size_t token_count_ = 0;
    std::array<Token, kMaxDraftTokens> token_ids_{};
    std::int64_t proposal_compute_us_ = 0;
};

static_assert(!std::is_default_constructible_v<MtpDraftProposal>);
static_assert(!std::is_constructible_v<MtpDraftProposal, std::span<const Token>>);
static_assert(!std::is_constructible_v<MtpDraftProposal, std::span<const Token>, std::int64_t>);
static_assert(std::is_trivially_copyable_v<MtpDraftProposal>);

/// Validated pending draft anchor `[pos, end_pos)` for the first proposed draft token.
class MtpPendingDraft {
public:
    struct Spec {
        SessionPosition pos{SessionPosition::zero()};
        Token token{0};
        SessionPosition end_pos{SessionPosition::zero()};
    };

    [[nodiscard]] static constexpr std::expected<MtpPendingDraft, MtpDraftError>
    make(Spec spec) noexcept {
        if (std::to_underlying(spec.token) < 0) {
            return std::unexpected(MtpDraftError::InvalidToken);
        }
        if (spec.end_pos <= spec.pos) {
            return std::unexpected(MtpDraftError::InvalidPosition);
        }
        return MtpPendingDraft{spec};
    }

    [[nodiscard]] constexpr SessionPosition pos() const noexcept { return pos_; }
    [[nodiscard]] constexpr Token token() const noexcept { return token_; }
    [[nodiscard]] constexpr SessionPosition end_pos() const noexcept { return end_pos_; }

    friend constexpr bool operator==(MtpPendingDraft, MtpPendingDraft) = default;

private:
    explicit constexpr MtpPendingDraft(Spec spec) noexcept
        : pos_{spec.pos}, token_{spec.token}, end_pos_{spec.end_pos} {}

    SessionPosition pos_;
    Token token_;
    SessionPosition end_pos_;
};

static_assert(!std::is_default_constructible_v<MtpPendingDraft>);
static_assert(!std::is_constructible_v<MtpPendingDraft, MtpPendingDraft::Spec>);
static_assert(std::is_trivially_copyable_v<MtpPendingDraft>);

/// Pure MTP capability summary resolved by model builders and runtime context checks.
struct MtpRuntimeCapabilities {
    bool has_mtp_context = false;
    bool is_terminal_stage = true;
    MtpHeadDepth depth{MtpHeadDepth::single()};
    bool shares_target_memory = false;
    bool chains_at_same_position = false;
    std::optional<MtpHiddenWidth> target_hidden_width = std::nullopt;
    std::optional<MtpHiddenWidth> mtp_hidden_width = std::nullopt;
    std::optional<MtpHiddenWidth> target_input_width = std::nullopt;

    [[nodiscard]] constexpr bool available() const noexcept {
        return has_mtp_context && is_terminal_stage;
    }

    [[nodiscard]] constexpr bool chains_heads() const noexcept { return depth.chains_heads(); }

    [[nodiscard]] constexpr MtpChainingMode chaining_mode() const noexcept {
        if (!chains_heads()) return MtpChainingMode::SingleHead;
        return chains_at_same_position ? MtpChainingMode::ChainedSamePosition
                                       : MtpChainingMode::ChainedAdvancing;
    }

    [[nodiscard]] constexpr bool hidden_widths_match() const noexcept {
        return target_hidden_width.has_value() && mtp_hidden_width.has_value() &&
               *target_hidden_width == *mtp_hidden_width;
    }

    friend constexpr bool operator==(const MtpRuntimeCapabilities&,
                                     const MtpRuntimeCapabilities&) = default;
};

static_assert(std::is_trivially_copyable_v<MtpRuntimeCapabilities>);

/// Move-only owner of MTP sidecar prefix position, pending trunk hidden state,
/// unverified draft anchor, and up to 16 recent trunk hidden rows for trim recovery.
class MtpPrefixState {
public:
    static constexpr std::size_t kMaxRecentHiddenRows = kMtpRecentHiddenRowLimit;

    [[nodiscard]] static std::expected<MtpPrefixState, MtpDraftError>
    make(MtpHiddenWidth hidden_width, SessionPosition initial_pos = SessionPosition::zero());

    MtpPrefixState(const MtpPrefixState&) = delete;
    MtpPrefixState& operator=(const MtpPrefixState&) = delete;
    MtpPrefixState(MtpPrefixState&& other) noexcept;
    MtpPrefixState& operator=(MtpPrefixState&& other) noexcept;
    ~MtpPrefixState() = default;

    [[nodiscard]] MtpHiddenWidth hidden_width() const noexcept { return hidden_width_; }
    [[nodiscard]] SessionPosition next_pos() const noexcept { return next_pos_; }
    [[nodiscard]] bool prefix_valid() const noexcept { return prefix_valid_; }
    [[nodiscard]] bool has_pending_hidden() const noexcept { return has_pending_hidden_; }
    [[nodiscard]] std::optional<MtpPendingDraft> pending_draft() const noexcept {
        return pending_draft_;
    }
    [[nodiscard]] SessionPosition recent_hidden_start() const noexcept {
        return recent_hidden_start_;
    }
    [[nodiscard]] std::size_t recent_hidden_rows() const noexcept {
        return recent_hidden_.size() / hidden_width_.as_size();
    }

    /// View into `pending_hidden_` when `has_pending_hidden()`, or empty otherwise.
    [[nodiscard]] std::span<const float> pending_hidden() const& noexcept;
    [[nodiscard]] std::span<const float> pending_hidden() const&& SKIPPY_DELETE(
        "a temporary MTP prefix state cannot hand out pending hidden state it borrows; name the "
        "state first");

    /// View into the pre-sized `pending_hidden_` buffer (zero-initialised before the first
    /// captured target row), for seeding `src_index == 0` during initial sidecar sync.
    [[nodiscard]] std::span<const float> seed_hidden() const& noexcept { return pending_hidden_; }
    [[nodiscard]] std::span<const float> seed_hidden() const&& SKIPPY_DELETE(
        "a temporary MTP prefix state cannot hand out seed hidden state it borrows; name the "
        "state first");

    /// View into one row of `recent_hidden_` at `pos`, or `std::nullopt` if absent.
    [[nodiscard]] std::optional<std::span<const float>>
    recent_hidden_at(SessionPosition pos) const& noexcept;
    [[nodiscard]] std::optional<std::span<const float>>
    recent_hidden_at(SessionPosition pos) const&& SKIPPY_DELETE(
        "a temporary MTP prefix state cannot hand out recent hidden rows it borrows; name the "
        "state first");

    /// Clears sidecar prefix tracking to `session_pos`, priming validity iff `session_pos == 0`.
    void clear(SessionPosition session_pos) noexcept;

    /// Replaces `pending_hidden_` with `row` (`row.size() == hidden_width().as_size()`).
    [[nodiscard]] std::expected<void, MtpDraftError> set_pending_hidden(std::span<const float> row);

    /// Prepares `recent_hidden_` to record the tail `<= 16` rows of a batch starting at
    /// `token_start` with `token_count` rows, returning the first batch row index to capture.
    [[nodiscard]] std::expected<std::size_t, MtpDraftError>
    begin_remember_recent_hidden(SessionPosition token_start, std::size_t token_count) noexcept;

    /// Appends one hidden row (`row.size() == hidden_width().as_size()`) to `recent_hidden_`.
    [[nodiscard]] std::expected<void, MtpDraftError>
    append_recent_hidden_row(std::span<const float> row);

    /// Drops partially recorded recent hidden rows on native read failure.
    void abort_remember_recent_hidden() noexcept;

    void record_pending_draft(MtpPendingDraft draft) noexcept { pending_draft_ = draft; }
    void clear_pending_draft() noexcept { pending_draft_.reset(); }

    /// Decides and applies prefix rewind to `target`: single-head sidecars with an intact
    /// recent hidden seed preserve prefix `[0, target)` via `KeepPrefix`; all others clear.
    [[nodiscard]] MtpTrimDecision apply_trim(SessionPosition target,
                                             const MtpRuntimeCapabilities& capabilities) noexcept;

    void complete_prime_sync(SessionPosition next_pos) noexcept;
    void complete_sync(SessionPosition next_pos, bool mark_prefix_valid) noexcept;
    void invalidate_prefix() noexcept { prefix_valid_ = false; }

private:
    MtpPrefixState(MtpHiddenWidth hidden_width, SessionPosition initial_pos,
                   std::vector<float> pending_hidden) noexcept
        : hidden_width_{hidden_width}, next_pos_{initial_pos},
          prefix_valid_{initial_pos == SessionPosition::zero()},
          pending_hidden_{std::move(pending_hidden)} {}

    MtpHiddenWidth hidden_width_;
    SessionPosition next_pos_{SessionPosition::zero()};
    bool prefix_valid_ = true;
    bool has_pending_hidden_ = false;
    std::vector<float> pending_hidden_;
    std::optional<MtpPendingDraft> pending_draft_;
    std::vector<float> recent_hidden_;
    SessionPosition recent_hidden_start_{SessionPosition::zero()};
};

static_assert(!std::is_default_constructible_v<MtpPrefixState>);
static_assert(!std::is_constructible_v<MtpPrefixState, MtpHiddenWidth>);
static_assert(!std::is_copy_constructible_v<MtpPrefixState>);
static_assert(!std::is_copy_assignable_v<MtpPrefixState>);
static_assert(std::is_nothrow_move_constructible_v<MtpPrefixState>);
static_assert(std::is_nothrow_move_assignable_v<MtpPrefixState>);
static_assert(std::is_nothrow_destructible_v<MtpPrefixState>);

/// One planned decode row when syncing target outputs into the MTP sidecar.
struct MtpSyncDecodeRow {
    std::size_t src_index = 0;
    SessionPosition pos{SessionPosition::zero()};
    std::optional<MtpBatchRow> target_hidden_row = std::nullopt;
    bool request_logits = false;

    [[nodiscard]] constexpr bool uses_pending_hidden() const noexcept {
        return !target_hidden_row.has_value();
    }

    friend constexpr bool operator==(const MtpSyncDecodeRow&, const MtpSyncDecodeRow&) = default;
};

static_assert(std::is_trivially_copyable_v<MtpSyncDecodeRow>);

/// Caller-supplied inputs for `MtpSyncPlan::make`.
struct MtpSyncSpec {
    MtpRuntimeCapabilities capabilities{};
    SessionPosition token_start{SessionPosition::zero()};
    std::span<const Token> token_ids;
    bool has_input_embeddings = false;
    std::size_t token_count = 0;
    bool prefix_valid = false;
    bool has_pending_hidden = false;
    SessionPosition next_pos{SessionPosition::zero()};
    std::optional<MtpPendingDraft> pending_draft = std::nullopt;
};

/// Move-only validated plan describing how to sync target outputs into the MTP sidecar.
class MtpSyncPlan {
public:
    [[nodiscard]] static std::expected<MtpSyncPlan, MtpDraftError> make(const MtpSyncSpec& spec);

    MtpSyncPlan(const MtpSyncPlan&) = delete;
    MtpSyncPlan& operator=(const MtpSyncPlan&) = delete;
    MtpSyncPlan(MtpSyncPlan&& other) noexcept;
    MtpSyncPlan& operator=(MtpSyncPlan&& other) noexcept;
    ~MtpSyncPlan() = default;

    [[nodiscard]] MtpSyncAction action() const noexcept { return state_.action; }
    [[nodiscard]] MtpChainingMode chaining_mode() const noexcept { return state_.chaining_mode; }
    [[nodiscard]] MtpPendingDraftDisposition pending_disposition() const noexcept {
        return state_.pending_disposition;
    }
    [[nodiscard]] bool should_prune_memory() const noexcept { return state_.should_prune_memory; }
    [[nodiscard]] SessionPosition prune_from_pos() const noexcept { return state_.prune_from_pos; }
    [[nodiscard]] bool reprime_prefix() const noexcept { return state_.reprime_prefix; }
    [[nodiscard]] bool should_decode_sidecar() const noexcept {
        return !state_.decode_rows.empty();
    }
    [[nodiscard]] std::uint32_t sync_depth_count() const noexcept {
        return state_.sync_depth_count;
    }
    [[nodiscard]] SessionPosition decode_start_pos() const noexcept {
        return state_.decode_start_pos;
    }
    [[nodiscard]] SessionPosition result_next_pos() const noexcept {
        return state_.result_next_pos;
    }
    [[nodiscard]] std::optional<MtpBatchRow> capture_last_row() const noexcept {
        return state_.capture_last_row;
    }

    /// View into `state_.decode_rows`.
    [[nodiscard]] std::span<const MtpSyncDecodeRow> decode_rows() const& noexcept {
        return state_.decode_rows;
    }
    [[nodiscard]] std::span<const MtpSyncDecodeRow> decode_rows() const&& SKIPPY_DELETE(
        "a temporary MTP sync plan cannot hand out decode rows it borrows; name the plan first");

private:
    struct State {
        MtpSyncAction action = MtpSyncAction::NoOp;
        MtpChainingMode chaining_mode = MtpChainingMode::SingleHead;
        MtpPendingDraftDisposition pending_disposition = MtpPendingDraftDisposition::None;
        bool should_prune_memory = false;
        SessionPosition prune_from_pos{SessionPosition::zero()};
        bool reprime_prefix = false;
        std::uint32_t sync_depth_count = 1;
        SessionPosition decode_start_pos{SessionPosition::zero()};
        SessionPosition result_next_pos{SessionPosition::zero()};
        std::optional<MtpBatchRow> capture_last_row = std::nullopt;
        std::vector<MtpSyncDecodeRow> decode_rows;
    };

    explicit MtpSyncPlan(State state) noexcept : state_{std::move(state)} {}

    State state_;
};

static_assert(!std::is_default_constructible_v<MtpSyncPlan>);
static_assert(!std::is_constructible_v<MtpSyncPlan, MtpSyncSpec>);
static_assert(!std::is_copy_constructible_v<MtpSyncPlan>);
static_assert(!std::is_copy_assignable_v<MtpSyncPlan>);
static_assert(std::is_nothrow_move_constructible_v<MtpSyncPlan>);
static_assert(std::is_nothrow_move_assignable_v<MtpSyncPlan>);
static_assert(std::is_nothrow_destructible_v<MtpSyncPlan>);

/// Caller-supplied inputs for `MtpProposePlan::make`.
struct MtpProposeSpec {
    MtpRuntimeCapabilities capabilities{};
    bool prefix_valid = false;
    bool has_pending_hidden = false;
    std::size_t pending_hidden_size = 0;
    Token predicted_token{0};
    std::size_t max_draft_tokens = 0;
    SessionPosition resume_pos{SessionPosition::zero()};
};

/// Caller-supplied inputs for `MtpProposePlan::make_after_row`.
struct MtpProposeAfterRowSpec {
    MtpProposeSpec base{};
    SessionPosition token_start{SessionPosition::zero()};
    std::size_t anchor_row = 0;
    SessionPosition verified_end{SessionPosition::zero()};
};

/// Validated execution plan for proposing up to 8 speculative MTP draft tokens.
class MtpProposePlan {
public:
    [[nodiscard]] static std::expected<MtpProposePlan, MtpDraftError>
    make(const MtpProposeSpec& spec) noexcept;

    [[nodiscard]] static std::expected<MtpProposePlan, MtpDraftError>
    make_after_row(const MtpProposeAfterRowSpec& spec) noexcept;

    [[nodiscard]] constexpr MtpProposeMode mode() const noexcept { return mode_; }
    [[nodiscard]] constexpr MtpChainingMode chaining_mode() const noexcept {
        return chaining_mode_;
    }
    [[nodiscard]] constexpr MtpDraftCount draft_limit() const noexcept { return draft_limit_; }
    [[nodiscard]] constexpr bool shares_target_memory() const noexcept {
        return shares_target_memory_;
    }
    [[nodiscard]] constexpr bool should_advance_pos() const noexcept { return should_advance_pos_; }
    [[nodiscard]] constexpr bool needs_trim_before_propose() const noexcept {
        return needs_trim_before_propose_;
    }
    [[nodiscard]] constexpr SessionPosition resume_pos() const noexcept { return resume_pos_; }
    [[nodiscard]] constexpr SessionPosition initial_proposal_end_pos() const noexcept {
        return initial_proposal_end_pos_;
    }

    friend constexpr bool operator==(const MtpProposePlan&, const MtpProposePlan&) = default;

private:
    struct Raw {
        MtpProposeMode mode = MtpProposeMode::Skip;
        MtpChainingMode chaining_mode = MtpChainingMode::SingleHead;
        MtpDraftCount draft_limit{MtpDraftCount::zero()};
        bool shares_target_memory = false;
        bool should_advance_pos = false;
        bool needs_trim_before_propose = false;
        SessionPosition resume_pos{SessionPosition::zero()};
        SessionPosition initial_proposal_end_pos{SessionPosition::zero()};
    };

    explicit constexpr MtpProposePlan(Raw raw) noexcept
        : mode_{raw.mode}, chaining_mode_{raw.chaining_mode}, draft_limit_{raw.draft_limit},
          shares_target_memory_{raw.shares_target_memory},
          should_advance_pos_{raw.should_advance_pos},
          needs_trim_before_propose_{raw.needs_trim_before_propose}, resume_pos_{raw.resume_pos},
          initial_proposal_end_pos_{raw.initial_proposal_end_pos} {}

    MtpProposeMode mode_;
    MtpChainingMode chaining_mode_;
    MtpDraftCount draft_limit_;
    bool shares_target_memory_;
    bool should_advance_pos_;
    bool needs_trim_before_propose_;
    SessionPosition resume_pos_;
    SessionPosition initial_proposal_end_pos_;
};

static_assert(!std::is_default_constructible_v<MtpProposePlan>);
static_assert(!std::is_constructible_v<MtpProposePlan, MtpProposeSpec>);
static_assert(std::is_trivially_copyable_v<MtpProposePlan>);

/// Extracts the packed F32 MTP input-embedding payload slice from an activation frame,
/// validating rank 2, token axis 1, matching `expected_token_count`, float stride, and bounds.
[[nodiscard]] std::optional<std::span<const std::byte>>
find_mtp_input_embedding_slice(const ActivationFrameDescriptor& desc,
                               std::span<const std::byte> payload,
                               std::size_t expected_token_count) noexcept;

} // namespace skippy
