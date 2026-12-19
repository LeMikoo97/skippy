#pragma once

// Pure C++23 session state machine: tracks a session's KV position
// (`SessionPosition`), decoded token history, per-token uncertainty signals,
// pending log probabilities, verify-window rollback counters, and whether the
// session requires a reset before further decoding.
//
// Ownership:
//   SessionStateError       a value
//   SessionPosition         a value: non-negative 32-bit position proven by make()
//   VerifyRollbackCounters  a value: in-place vs checkpointed verify counts
//   SessionState            move-only owner of `token_history_`,
//                           `signal_history_`, and `token_logprobs_`; borrows
//                           nothing. `token_history()`, `signal_history()`,
//                           and `pending_logprobs()` return views into owned
//                           storage, valid until the next mutating call.
//
// Threading: `SessionState` is *not thread-affine; serialise calls*: it may
// move to another thread, and its owner serialises every call on it.
//
// Nothing here depends on llama.cpp.

#include "logprobs.h"
#include "signals.h"
#include "skippy/poison.h"
#include "types.h"

#include <compare>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <limits>
#include <optional>
#include <span>
#include <type_traits>
#include <vector>

namespace skippy {

/// Why a session state transition was refused.
enum class SessionStateError : std::uint8_t {
    NegativePosition,
    PositionOverflow,
    PositionExceedsHistory,
    HistoryLengthMismatch,
    ResetRequired,
};

/// Non-negative 32-bit session token position, proven at construction by `make`.
class SessionPosition {
public:
    /// Returns `NegativePosition` when `pos < 0`.
    [[nodiscard]] static constexpr std::expected<SessionPosition, SessionStateError>
    make(std::int32_t pos) noexcept {
        if (pos < 0) return std::unexpected(SessionStateError::NegativePosition);
        return SessionPosition{pos};
    }

    [[nodiscard]] static constexpr SessionPosition zero() noexcept { return SessionPosition{0}; }

    [[nodiscard]] constexpr std::int32_t value() const noexcept { return pos_; }

    [[nodiscard]] constexpr std::size_t as_size() const noexcept {
        return static_cast<std::size_t>(pos_); // bounded by: SessionPosition invariant pos_ >= 0
    }

    friend constexpr bool operator==(SessionPosition, SessionPosition) = default;
    friend constexpr auto operator<=>(SessionPosition, SessionPosition) = default;

private:
    explicit constexpr SessionPosition(std::int32_t pos) noexcept : pos_{pos} {}
    std::int32_t pos_;
};

static_assert(!std::is_default_constructible_v<SessionPosition>);
static_assert(!std::is_constructible_v<SessionPosition, std::int32_t>);
static_assert(std::is_trivially_copyable_v<SessionPosition>);

/// Counts of speculative verify windows held in place vs restored via host checkpoint.
struct VerifyRollbackCounters {
    std::uint64_t in_place = 0;
    std::uint64_t checkpointed = 0;

    friend constexpr bool operator==(const VerifyRollbackCounters&,
                                     const VerifyRollbackCounters&) = default;
};

static_assert(std::is_trivially_copyable_v<VerifyRollbackCounters>);

namespace detail {

/// Returns true iff `current + added` fits within `[0, INT32_MAX]`.
[[nodiscard]] constexpr bool session_position_fits(std::size_t current,
                                                   std::size_t added) noexcept {
    constexpr auto kMaxPosition =
        static_cast<std::size_t>(std::numeric_limits<std::int32_t>::max());
    return added <= kMaxPosition && current <= kMaxPosition - added;
}

} // namespace detail

/// Move-only owner of per-session decode position, token history, signals,
/// pending logprobs, verify rollback counters, and reset requirement.
class SessionState {
public:
    SessionState() noexcept = default;
    SessionState(const SessionState&) = delete;
    SessionState& operator=(const SessionState&) = delete;
    SessionState(SessionState&& other) noexcept;
    SessionState& operator=(SessionState&& other) noexcept;
    ~SessionState() = default;

    /// Creates a session pre-positioned at a borrowed prefix of `prefix_tokens`.
    [[nodiscard]] static SessionState from_borrowed_prefix(SessionPosition prefix_tokens) noexcept;

    [[nodiscard]] SessionPosition position() const noexcept { return n_past_; }
    [[nodiscard]] std::optional<SessionPosition> borrowed_prefix_tokens() const noexcept {
        return borrowed_prefix_tokens_;
    }
    [[nodiscard]] bool reset_required() const noexcept { return reset_required_; }
    [[nodiscard]] VerifyRollbackCounters verify_rollbacks() const noexcept {
        return verify_rollbacks_;
    }

    /// View into `token_history_`.
    [[nodiscard]] std::span<const Token> token_history() const& noexcept { return token_history_; }
    [[nodiscard]] std::span<const Token> token_history() const&& SKIPPY_DELETE(
        "a temporary cannot hand out the token history it borrows; name the session state first");

    /// View into `signal_history_`.
    [[nodiscard]] std::span<const TokenSignal> signal_history() const& noexcept {
        return signal_history_;
    }
    [[nodiscard]] std::span<const TokenSignal> signal_history() const&& SKIPPY_DELETE(
        "a temporary cannot hand out the signal history it borrows; name the session state first");

    /// View into `token_logprobs_`.
    [[nodiscard]] std::span<const TokenLogprobs> pending_logprobs() const& noexcept {
        return token_logprobs_;
    }
    [[nodiscard]] std::span<const TokenLogprobs> pending_logprobs() const&& SKIPPY_DELETE(
        "a temporary cannot hand out the pending logprobs it borrows; name the session state "
        "first");

    /// Appends `tokens` and advances `position()`, refusing if reset is required
    /// or the resulting position would exceed `INT32_MAX`.
    [[nodiscard]] std::expected<void, SessionStateError>
    record_decoded_tokens(std::span<const Token> tokens);

    void record_token_signal(TokenSignal signal);
    void record_token_logprobs(TokenLogprobs entry);

    /// Takes up to `max_count` pending logprob entries oldest-first and removes them.
    [[nodiscard]] std::vector<TokenLogprobs> take_token_logprobs(std::size_t max_count);

    void record_verify_in_place() noexcept;
    void record_verify_checkpointed() noexcept;
    void mark_reset_required() noexcept;

    /// Rolls back to `target`, refusing `target > position()` and clearing pending
    /// logprobs when rolling strictly backwards.
    [[nodiscard]] std::expected<void, SessionStateError> trim(SessionPosition target);

    /// Sets `position()` to `target`, truncating histories when shrinking or
    /// clearing them when advancing past `position()`.
    void set_position(SessionPosition target) noexcept;

    /// Replaces `token_history_` with `prefix_tokens`, clearing signals/logprobs.
    [[nodiscard]] std::expected<void, SessionStateError>
    restore_prefix(std::span<const Token> prefix_tokens);

    /// Replaces `token_history_` after verifying its length matches `position()`.
    [[nodiscard]] std::expected<void, SessionStateError>
    restore_token_history(std::span<const Token> tokens);

    /// Restores the session to its initial plain or borrowed-prefix position.
    void reset() noexcept;

    /// Clears position, token history, signals, and pending logprobs for non-chat workloads.
    void clear_for_non_chat_workload() noexcept;

private:
    explicit SessionState(SessionPosition borrowed_prefix) noexcept
        : n_past_{borrowed_prefix}, borrowed_prefix_tokens_{borrowed_prefix},
          prefix_offset_{borrowed_prefix.as_size()} {}

    SessionPosition n_past_{SessionPosition::zero()};
    std::optional<SessionPosition> borrowed_prefix_tokens_;
    std::size_t prefix_offset_ = 0;
    bool reset_required_ = false;
    VerifyRollbackCounters verify_rollbacks_{};
    std::vector<Token> token_history_;
    std::vector<TokenSignal> signal_history_;
    std::vector<TokenLogprobs> token_logprobs_;
};

static_assert(std::is_nothrow_default_constructible_v<SessionState>);
static_assert(!std::is_copy_constructible_v<SessionState>);
static_assert(!std::is_copy_assignable_v<SessionState>);
static_assert(std::is_nothrow_move_constructible_v<SessionState>);
static_assert(std::is_nothrow_move_assignable_v<SessionState>);
static_assert(std::is_nothrow_destructible_v<SessionState>);

} // namespace skippy
