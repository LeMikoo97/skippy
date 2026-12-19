#pragma once

// Pure C++23 speculative verify-window bookkeeping: models whether a window
// may roll back in place through recurrent rollback snapshots or must take a
// host checkpoint, settles pipelined in-place windows before a subsequent
// decode overwrites their snapshots, resolves trims/restores, and pools up to
// two retired checkpoint buffers for zero-reallocation reuse.
//
// Ownership:
//   VerifyWindowError        a value
//   VerifyWindowMode         a value
//   VerifyWindowSpec         a value
//   VerifyWindowBounds       a value: non-empty window [token_start, token_end) fitting
//                            SessionPosition, proven by make()
//   VerifyRollbackEligibility
//                            a value: architectural and sequence-snapshot eligibility
//   VerifyActivationInput    a value + non-owning spans over caller activation input
//   VerifyTrimRequest        a value: named (current_pos, target) pair for trim checks
//   VerifyWindowPlan         a value: begin_window decision (mode + optional settle target)
//   VerifyCheckpoint         move-only owner of `state_`, `token_ids_`, `input_desc_bytes_`,
//                            and `input_payload_`; borrows nothing. Borrow accessors return
//                            spans into owned storage, valid until the next mutating call.
//   VerifyWindowTracker      move-only owner of `inplace_`, `checkpoints_`, and `pool_`;
//                            borrows nothing. `find_restore_checkpoint()` and `inplace_window()`
//                            return borrows into owned storage, valid until the next mutating call.
//
// Threading: `VerifyCheckpoint` and `VerifyWindowTracker` are *not thread-affine; serialise
// calls*: each may move to another thread, and its owner serialises every call on it.
//
// Nothing here depends on llama.cpp.

#include "session_state.h"
#include "skippy/narrow.h"
#include "skippy/poison.h"
#include "types.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <functional>
#include <optional>
#include <span>
#include <type_traits>
#include <vector>

namespace skippy {

/// Why a verify-window bounds check, transition, trim, or retirement was refused.
enum class VerifyWindowError : std::uint8_t {
    EmptyWindow,
    PositionOverflow,
    DepthExceeded,
    CheckpointNotFound,
    TrimPastInPlaceAnchor,
    MissingSnapshot,
    RollbackPastStart,
};

/// How rollback state is held for a speculative verify window.
enum class VerifyWindowMode : std::uint8_t {
    InPlace,
    Checkpointed,
};

/// Named inputs for `VerifyWindowBounds::make`.
struct VerifyWindowSpec {
    SessionPosition token_start = SessionPosition::zero();
    std::size_t token_count = 0;
};

/// Validated non-empty verify window `[token_start, token_end)` fitting `SessionPosition`.
class VerifyWindowBounds {
public:
    [[nodiscard]] static constexpr std::expected<VerifyWindowBounds, VerifyWindowError>
    make(VerifyWindowSpec spec) noexcept {
        if (spec.token_count == 0U) {
            return std::unexpected(VerifyWindowError::EmptyWindow);
        }
        if (!detail::session_position_fits(spec.token_start.as_size(), spec.token_count)) {
            return std::unexpected(VerifyWindowError::PositionOverflow);
        }
        const std::optional<std::int32_t> end_i32 =
            skippy::narrow<std::int32_t>(spec.token_start.as_size() + spec.token_count);
        if (!end_i32.has_value()) {
            return std::unexpected(VerifyWindowError::PositionOverflow);
        }
        const auto token_end = SessionPosition::make(*end_i32);
        if (!token_end.has_value()) {
            return std::unexpected(VerifyWindowError::PositionOverflow);
        }
        return VerifyWindowBounds{spec.token_start, spec.token_count, *token_end};
    }

    [[nodiscard]] constexpr SessionPosition token_start() const noexcept { return token_start_; }
    [[nodiscard]] constexpr std::size_t token_count() const noexcept { return token_count_; }
    [[nodiscard]] constexpr SessionPosition token_end() const noexcept { return token_end_; }

    friend constexpr bool operator==(VerifyWindowBounds, VerifyWindowBounds) = default;

private:
    constexpr VerifyWindowBounds(SessionPosition token_start, std::size_t token_count,
                                 SessionPosition token_end) noexcept
        : token_start_{token_start}, token_count_{token_count}, token_end_{token_end} {}

    SessionPosition token_start_;
    std::size_t token_count_;
    SessionPosition token_end_;
};

static_assert(!std::is_default_constructible_v<VerifyWindowBounds>);
static_assert(!std::is_constructible_v<VerifyWindowBounds, VerifyWindowSpec>);
static_assert(!std::is_constructible_v<VerifyWindowBounds, SessionPosition, std::size_t>);
static_assert(std::is_trivially_copyable_v<VerifyWindowBounds>);

/// Architectural and sequence-snapshot parameters deciding whether a window may roll back in place.
struct VerifyRollbackEligibility {
    bool is_hybrid_iswa = false;
    bool arch_supports_rollback = false;
    std::uint32_t n_rs_seq = 0;

    [[nodiscard]] constexpr bool allows_in_place(std::size_t token_count) const noexcept {
        if (is_hybrid_iswa || !arch_supports_rollback) {
            return false;
        }
        if (n_rs_seq == 0U || token_count == 0U) {
            return false;
        }
        return token_count <= static_cast<std::size_t>(n_rs_seq);
    }

    friend constexpr bool operator==(const VerifyRollbackEligibility&,
                                     const VerifyRollbackEligibility&) = default;
};

static_assert(std::is_trivially_copyable_v<VerifyRollbackEligibility>);

/// Non-owning activation frame descriptor/payload bytes captured with a verify window.
struct VerifyActivationInput {
    bool present = false;
    std::span<const std::byte> desc_bytes;
    std::span<const std::byte> payload;
};

/// Named trim positions for `VerifyWindowTracker::can_trim_to`.
struct VerifyTrimRequest {
    SessionPosition current_pos = SessionPosition::zero();
    SessionPosition target = SessionPosition::zero();
};

/// Decision returned by `VerifyWindowTracker::begin_window`.
struct VerifyWindowPlan {
    VerifyWindowMode mode = VerifyWindowMode::Checkpointed;
    std::optional<VerifyWindowBounds> settle_inplace_window;

    friend constexpr bool operator==(const VerifyWindowPlan&, const VerifyWindowPlan&) = default;
};

/// Move-only owner of one verify window's rollback snapshot and replay inputs.
/// Reused across windows via `reset_for_reuse()` while retaining vector capacities.
class VerifyCheckpoint {
public:
    VerifyCheckpoint() noexcept = default;
    VerifyCheckpoint(const VerifyCheckpoint&) = delete;
    VerifyCheckpoint& operator=(const VerifyCheckpoint&) = delete;
    VerifyCheckpoint(VerifyCheckpoint&& other) noexcept;
    VerifyCheckpoint& operator=(VerifyCheckpoint&& other) noexcept;
    ~VerifyCheckpoint() = default;

    /// Records the window's bounds, tokens, and optional activation inputs, reusing capacity.
    void record_inputs(VerifyWindowBounds bounds, std::span<const Token> token_ids,
                       VerifyActivationInput activation = {});

    /// Replaces `state_` with `bytes`, reusing buffer capacity when already sized.
    void assign_state(std::span<const std::byte> bytes);

    /// Resizes `state_` to `size` and returns a mutable view for in-place native writes.
    [[nodiscard]] std::span<std::byte> resize_state(std::size_t size) &;
    [[nodiscard]] std::span<std::byte> resize_state(std::size_t size) &&
        SKIPPY_DELETE("a temporary checkpoint cannot hand out a mutable state buffer; name the "
                      "checkpoint first");

    /// Sets `state_offset_` (`0` or `1`), validating it remains strictly inside the window.
    [[nodiscard]] std::expected<void, VerifyWindowError>
    set_state_offset(std::size_t offset) noexcept;

    /// Transfers window bounds, tokens, and activation inputs out of `source` into `*this`,
    /// preserving `*this`'s own `state_` and leaving `source` reset.
    void transfer_inputs_from(VerifyCheckpoint& source) noexcept;

    /// Clears `valid`, `bounds`, and replay/state sizes while preserving vector capacities.
    void reset_for_reuse() noexcept;

    [[nodiscard]] bool valid() const noexcept { return valid_; }
    [[nodiscard]] std::optional<VerifyWindowBounds> bounds() const noexcept {
        return valid_ ? bounds_ : std::nullopt;
    }
    [[nodiscard]] std::size_t state_offset() const noexcept { return state_offset_; }
    [[nodiscard]] std::size_t state_capacity() const noexcept { return state_.capacity(); }
    [[nodiscard]] bool has_activation_input() const noexcept { return has_activation_input_; }

    /// View into `state_`.
    [[nodiscard]] std::span<const std::byte> state() const& noexcept { return state_; }
    [[nodiscard]] std::span<const std::byte> state() const&& SKIPPY_DELETE(
        "a temporary checkpoint cannot hand out the state it borrows; name the checkpoint first");

    /// View into `token_ids_`.
    [[nodiscard]] std::span<const Token> token_ids() const& noexcept { return token_ids_; }
    [[nodiscard]] std::span<const Token> token_ids() const&& SKIPPY_DELETE(
        "a temporary checkpoint cannot hand out the token ids it borrows; name the checkpoint "
        "first");

    /// View into `input_desc_bytes_`.
    [[nodiscard]] std::span<const std::byte> input_desc_bytes() const& noexcept {
        return input_desc_bytes_;
    }
    [[nodiscard]] std::span<const std::byte> input_desc_bytes() const&& SKIPPY_DELETE(
        "a temporary checkpoint cannot hand out the activation descriptor it borrows; name the "
        "checkpoint first");

    /// View into `input_payload_`.
    [[nodiscard]] std::span<const std::byte> input_payload() const& noexcept {
        return input_payload_;
    }
    [[nodiscard]] std::span<const std::byte> input_payload() const&& SKIPPY_DELETE(
        "a temporary checkpoint cannot hand out the activation payload it borrows; name the "
        "checkpoint first");

    /// Returns accepted replay tokens after `token_start + state_offset` up to `target`.
    [[nodiscard]] std::expected<std::span<const Token>, VerifyWindowError>
    replay_tokens(SessionPosition target) const& noexcept;
    [[nodiscard]] std::expected<std::span<const Token>, VerifyWindowError>
    replay_tokens(SessionPosition target) const&& SKIPPY_DELETE(
        "a temporary checkpoint cannot hand out replay tokens it borrows; name the checkpoint "
        "first");

private:
    bool valid_ = false;
    std::optional<VerifyWindowBounds> bounds_;
    std::size_t state_offset_ = 0;
    std::vector<std::byte> state_;
    std::vector<Token> token_ids_;
    bool has_activation_input_ = false;
    std::vector<std::byte> input_desc_bytes_;
    std::vector<std::byte> input_payload_;
};

static_assert(std::is_nothrow_default_constructible_v<VerifyCheckpoint>);
static_assert(!std::is_copy_constructible_v<VerifyCheckpoint>);
static_assert(!std::is_copy_assignable_v<VerifyCheckpoint>);
static_assert(std::is_nothrow_move_constructible_v<VerifyCheckpoint>);
static_assert(std::is_nothrow_move_assignable_v<VerifyCheckpoint>);
static_assert(std::is_nothrow_destructible_v<VerifyCheckpoint>);

/// Removes the first valid checkpoint in `checkpoints` matching `bounds` exactly and returns it
/// for buffer reuse, preserving the relative order of remaining entries.
[[nodiscard]] std::expected<VerifyCheckpoint, VerifyWindowError>
retire_verify_checkpoint_exact(std::vector<VerifyCheckpoint>& checkpoints,
                               VerifyWindowBounds bounds) noexcept;

/// Move-only tracker for speculative verify-window checkpoints, in-place rollback
/// windows, and pooled reusable checkpoint buffers.
class VerifyWindowTracker {
public:
    static constexpr std::size_t kMaxActiveCheckpoints = 64;
    static constexpr std::size_t kMaxPooledCheckpoints = 2;

    VerifyWindowTracker() noexcept = default;
    VerifyWindowTracker(const VerifyWindowTracker&) = delete;
    VerifyWindowTracker& operator=(const VerifyWindowTracker&) = delete;
    VerifyWindowTracker(VerifyWindowTracker&& other) noexcept;
    VerifyWindowTracker& operator=(VerifyWindowTracker&& other) noexcept;
    ~VerifyWindowTracker() = default;

    /// Evaluates how a new window at `current_pos` should be tracked and whether an
    /// active decoded in-place window must first be settled into a host checkpoint.
    [[nodiscard]] std::expected<VerifyWindowPlan, VerifyWindowError>
    begin_window(SessionPosition current_pos, VerifyWindowBounds bounds,
                 VerifyRollbackEligibility eligibility) noexcept;

    /// Takes a pooled checkpoint buffer for reuse, or an empty one if the pool is empty.
    [[nodiscard]] VerifyCheckpoint acquire_checkpoint() noexcept;

    /// Resets `checkpoint` and returns it to the pool while fewer than `kMaxPooledCheckpoints`
    /// are held.
    void recycle_checkpoint(VerifyCheckpoint checkpoint) noexcept;

    /// Records the active in-place verify window.
    void record_inplace(VerifyWindowBounds bounds, std::span<const Token> token_ids,
                        VerifyActivationInput activation = {});

    /// True when an active in-place window decoded at least 2 rows and still ends at
    /// `current_pos`, so its snapshots must be saved before another decode overwrites them.
    [[nodiscard]] bool should_settle_inplace(SessionPosition current_pos) const noexcept;

    /// Moves the active in-place window's inputs into `settled` (holding its rolled-back
    /// `state`), sets `state_offset = 1`, pushes to active checkpoints, and increments
    /// `counters_.checkpointed`.
    [[nodiscard]] std::expected<void, VerifyWindowError>
    settle_inplace_to_checkpoint(VerifyCheckpoint settled);

    /// Pushes a pre-window host checkpoint into active retention and increments
    /// `counters_.checkpointed`.
    [[nodiscard]] std::expected<void, VerifyWindowError>
    push_checkpoint(VerifyCheckpoint checkpoint);

    /// Validates whether a trim to `request.target` from `request.current_pos` is permitted
    /// relative to an active trailing in-place window.
    [[nodiscard]] std::expected<void, VerifyWindowError>
    can_trim_to(VerifyTrimRequest request) const noexcept;

    /// Finalises a completed trim at `current_pos`, accounting for any in-place window
    /// resolved at the tail and recycling all active checkpoints.
    void resolve_trim(SessionPosition current_pos) noexcept;

    /// Searches active checkpoints newest-first for one covering `target` in
    /// `[token_start + state_offset, token_end)`.
    [[nodiscard]] std::optional<std::reference_wrapper<const VerifyCheckpoint>>
    find_restore_checkpoint(SessionPosition target) const& noexcept;
    [[nodiscard]] std::optional<std::reference_wrapper<const VerifyCheckpoint>>
    find_restore_checkpoint(SessionPosition target) const&& SKIPPY_DELETE(
        "a temporary tracker cannot hand out a checkpoint reference it borrows; name the tracker "
        "first");

    /// Retires an accepted verify window by exact bounds, resolving in-place or recycling the
    /// matching checkpoint into the pool.
    [[nodiscard]] std::expected<void, VerifyWindowError>
    retire_exact(VerifyWindowBounds bounds, VerifyRollbackEligibility eligibility) noexcept;

    /// Clears the in-place window and recycles all active checkpoints up to pool capacity.
    void clear() noexcept;

    [[nodiscard]] VerifyRollbackCounters counters() const noexcept { return counters_; }
    [[nodiscard]] std::size_t active_checkpoint_count() const noexcept {
        return checkpoints_.size();
    }
    [[nodiscard]] std::size_t pooled_checkpoint_count() const noexcept { return pooled_count_; }
    [[nodiscard]] bool has_inplace_window() const noexcept { return inplace_.valid(); }
    [[nodiscard]] std::optional<VerifyWindowBounds> inplace_bounds() const noexcept {
        return inplace_.bounds();
    }

    /// View of `inplace_`.
    [[nodiscard]] const VerifyCheckpoint& inplace_window() const& noexcept { return inplace_; }
    [[nodiscard]] const VerifyCheckpoint& inplace_window() const&& SKIPPY_DELETE(
        "a temporary tracker cannot hand out the in-place window it borrows; name the tracker "
        "first");

private:
    VerifyCheckpoint inplace_;
    std::vector<VerifyCheckpoint> checkpoints_;
    std::array<VerifyCheckpoint, kMaxPooledCheckpoints> pool_;
    std::size_t pooled_count_ = 0;
    VerifyRollbackCounters counters_{};
};

static_assert(std::is_nothrow_default_constructible_v<VerifyWindowTracker>);
static_assert(!std::is_copy_constructible_v<VerifyWindowTracker>);
static_assert(!std::is_copy_assignable_v<VerifyWindowTracker>);
static_assert(std::is_nothrow_move_constructible_v<VerifyWindowTracker>);
static_assert(std::is_nothrow_move_assignable_v<VerifyWindowTracker>);
static_assert(std::is_nothrow_destructible_v<VerifyWindowTracker>);

} // namespace skippy
