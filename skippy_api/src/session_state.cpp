#include "session_state.h"

#include "skippy/narrow.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <iterator>
#include <optional>
#include <span>
#include <utility>
#include <vector>

namespace skippy {
namespace {

template <typename T> void truncate_to(std::vector<T>& values, std::size_t target_size) noexcept {
    if (values.size() <= target_size) return;
    if (target_size == 0) {
        values.clear();
        return;
    }
    const std::optional<std::ptrdiff_t> offset = narrow<std::ptrdiff_t>(target_size);
    if (!offset) return;
    values.erase(std::next(values.begin(), *offset), values.end());
}

} // namespace

SessionState::SessionState(SessionState&& other) noexcept
    : n_past_(std::exchange(other.n_past_, SessionPosition::zero())),
      borrowed_prefix_tokens_(std::exchange(other.borrowed_prefix_tokens_, std::nullopt)),
      prefix_offset_(std::exchange(other.prefix_offset_, std::size_t{0})),
      reset_required_(std::exchange(other.reset_required_, false)),
      verify_rollbacks_(std::exchange(other.verify_rollbacks_, VerifyRollbackCounters{})),
      token_history_(std::exchange(other.token_history_, {})),
      signal_history_(std::exchange(other.signal_history_, {})),
      token_logprobs_(std::exchange(other.token_logprobs_, {})) {}

SessionState& SessionState::operator=(SessionState&& other) noexcept {
    if (this == &other) return *this;
    n_past_ = std::exchange(other.n_past_, SessionPosition::zero());
    borrowed_prefix_tokens_ = std::exchange(other.borrowed_prefix_tokens_, std::nullopt);
    prefix_offset_ = std::exchange(other.prefix_offset_, std::size_t{0});
    reset_required_ = std::exchange(other.reset_required_, false);
    verify_rollbacks_ = std::exchange(other.verify_rollbacks_, VerifyRollbackCounters{});
    token_history_ = std::exchange(other.token_history_, {});
    signal_history_ = std::exchange(other.signal_history_, {});
    token_logprobs_ = std::exchange(other.token_logprobs_, {});
    return *this;
}

SessionState SessionState::from_borrowed_prefix(SessionPosition prefix_tokens) noexcept {
    return SessionState{prefix_tokens};
}

std::expected<void, SessionStateError>
SessionState::record_decoded_tokens(std::span<const Token> tokens) {
    if (reset_required_) return std::unexpected(SessionStateError::ResetRequired);
    const std::size_t current = n_past_.as_size();
    if (!detail::session_position_fits(current, tokens.size())) {
        return std::unexpected(SessionStateError::PositionOverflow);
    }
    const std::optional<std::int32_t> narrowed = narrow<std::int32_t>(current + tokens.size());
    if (!narrowed) return std::unexpected(SessionStateError::PositionOverflow);
    const auto next_pos = SessionPosition::make(*narrowed);
    if (!next_pos) return std::unexpected(next_pos.error());

    if (!tokens.empty()) {
        token_history_.insert(token_history_.end(), tokens.begin(), tokens.end());
    }
    n_past_ = *next_pos;
    return {};
}

void SessionState::record_token_signal(TokenSignal signal) { signal_history_.push_back(signal); }

void SessionState::record_token_logprobs(TokenLogprobs entry) { token_logprobs_.push_back(entry); }

std::vector<TokenLogprobs> SessionState::take_token_logprobs(std::size_t max_count) {
    const std::size_t taken = std::min(max_count, token_logprobs_.size());
    if (taken == 0) return {};

    const std::optional<std::ptrdiff_t> offset = narrow<std::ptrdiff_t>(taken);
    const auto end_it =
        offset ? std::next(token_logprobs_.begin(), *offset) : token_logprobs_.end();
    std::vector<TokenLogprobs> out(token_logprobs_.begin(), end_it);
    token_logprobs_.erase(token_logprobs_.begin(), end_it);
    return out;
}

void SessionState::record_verify_in_place() noexcept { ++verify_rollbacks_.in_place; }

void SessionState::record_verify_checkpointed() noexcept { ++verify_rollbacks_.checkpointed; }

void SessionState::mark_reset_required() noexcept { reset_required_ = true; }

std::expected<void, SessionStateError> SessionState::trim(SessionPosition target) {
    if (target > n_past_) return std::unexpected(SessionStateError::PositionExceedsHistory);
    const SessionPosition old_n_past = n_past_;
    n_past_ = target;
    const std::size_t target_pos = target.as_size();
    const std::size_t target_size =
        target_pos > prefix_offset_ ? target_pos - prefix_offset_ : std::size_t{0};
    truncate_to(token_history_, target_size);
    truncate_to(signal_history_, target_size);
    prefix_offset_ = std::min(prefix_offset_, target_pos);
    if (target < old_n_past) token_logprobs_.clear();
    return {};
}

void SessionState::set_position(SessionPosition target) noexcept {
    const std::size_t target_pos = target.as_size();
    if (target > n_past_) {
        n_past_ = target;
        token_history_.clear();
        signal_history_.clear();
        prefix_offset_ = target_pos;
        return;
    }
    n_past_ = target;
    const std::size_t target_size =
        target_pos > prefix_offset_ ? target_pos - prefix_offset_ : std::size_t{0};
    truncate_to(token_history_, target_size);
    truncate_to(signal_history_, target_size);
    prefix_offset_ = std::min(prefix_offset_, target_pos);
}

std::expected<void, SessionStateError>
SessionState::restore_prefix(std::span<const Token> prefix_tokens) {
    if (!detail::session_position_fits(0, prefix_tokens.size())) {
        return std::unexpected(SessionStateError::PositionOverflow);
    }
    const std::optional<std::int32_t> narrowed = narrow<std::int32_t>(prefix_tokens.size());
    if (!narrowed) return std::unexpected(SessionStateError::PositionOverflow);
    const auto next_pos = SessionPosition::make(*narrowed);
    if (!next_pos) return std::unexpected(next_pos.error());

    std::vector<Token> restored(prefix_tokens.begin(), prefix_tokens.end());
    token_history_ = std::move(restored);
    signal_history_.clear();
    token_logprobs_.clear();
    n_past_ = *next_pos;
    prefix_offset_ = 0;
    return {};
}

std::expected<void, SessionStateError>
SessionState::restore_token_history(std::span<const Token> tokens) {
    if (tokens.size() != n_past_.as_size()) {
        return std::unexpected(SessionStateError::HistoryLengthMismatch);
    }
    std::vector<Token> restored(tokens.begin(), tokens.end());
    token_history_ = std::move(restored);
    prefix_offset_ = 0;
    return {};
}

void SessionState::reset() noexcept {
    n_past_ = borrowed_prefix_tokens_.value_or(SessionPosition::zero());
    const std::size_t target_pos = n_past_.as_size();
    if (borrowed_prefix_tokens_.has_value()) {
        if (prefix_offset_ + token_history_.size() < target_pos) {
            token_history_.clear();
            prefix_offset_ = target_pos;
        } else {
            const std::size_t keep =
                target_pos > prefix_offset_ ? target_pos - prefix_offset_ : std::size_t{0};
            truncate_to(token_history_, keep);
            prefix_offset_ = std::min(prefix_offset_, target_pos);
        }
    } else {
        token_history_.clear();
        prefix_offset_ = 0;
    }
    signal_history_.clear();
    token_logprobs_.clear();
    verify_rollbacks_ = {};
    reset_required_ = false;
}

void SessionState::clear_for_non_chat_workload() noexcept {
    n_past_ = SessionPosition::zero();
    prefix_offset_ = 0;
    token_history_.clear();
    signal_history_.clear();
    token_logprobs_.clear();
}

} // namespace skippy
