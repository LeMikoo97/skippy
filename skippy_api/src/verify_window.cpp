#include "verify_window.h"

#include "session_state.h"
#include "skippy/narrow.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <functional>
#include <optional>
#include <span>
#include <utility>
#include <vector>

namespace skippy {

VerifyCheckpoint::VerifyCheckpoint(VerifyCheckpoint&& other) noexcept
    : valid_(std::exchange(other.valid_, false)),
      bounds_(std::exchange(other.bounds_, std::nullopt)),
      state_offset_(std::exchange(other.state_offset_, 0U)),
      state_(std::exchange(other.state_, {})), token_ids_(std::exchange(other.token_ids_, {})),
      has_activation_input_(std::exchange(other.has_activation_input_, false)),
      input_desc_bytes_(std::exchange(other.input_desc_bytes_, {})),
      input_payload_(std::exchange(other.input_payload_, {})) {}

VerifyCheckpoint& VerifyCheckpoint::operator=(VerifyCheckpoint&& other) noexcept {
    if (this == &other) return *this;
    valid_ = std::exchange(other.valid_, false);
    bounds_ = std::exchange(other.bounds_, std::nullopt);
    state_offset_ = std::exchange(other.state_offset_, 0U);
    state_ = std::exchange(other.state_, {});
    token_ids_ = std::exchange(other.token_ids_, {});
    has_activation_input_ = std::exchange(other.has_activation_input_, false);
    input_desc_bytes_ = std::exchange(other.input_desc_bytes_, {});
    input_payload_ = std::exchange(other.input_payload_, {});
    return *this;
}

void VerifyCheckpoint::record_inputs(VerifyWindowBounds bounds, std::span<const Token> token_ids,
                                     VerifyActivationInput activation) {
    valid_ = true;
    bounds_ = bounds;
    state_offset_ = 0U;
    token_ids_.assign(token_ids.begin(), token_ids.end());
    has_activation_input_ = activation.present;
    if (activation.present) {
        input_desc_bytes_.assign(activation.desc_bytes.begin(), activation.desc_bytes.end());
        input_payload_.assign(activation.payload.begin(), activation.payload.end());
    } else {
        input_desc_bytes_.clear();
        input_payload_.clear();
    }
}

void VerifyCheckpoint::assign_state(std::span<const std::byte> bytes) {
    state_.assign(bytes.begin(), bytes.end());
}

std::span<std::byte> VerifyCheckpoint::resize_state(std::size_t size) & {
    state_.resize(size);
    return state_;
}

std::expected<void, VerifyWindowError>
VerifyCheckpoint::set_state_offset(std::size_t offset) noexcept {
    if (offset > 1U) {
        return std::unexpected(VerifyWindowError::RollbackPastStart);
    }
    if (bounds_.has_value() && offset >= bounds_->token_count()) {
        return std::unexpected(VerifyWindowError::RollbackPastStart);
    }
    state_offset_ = offset;
    return {};
}

void VerifyCheckpoint::transfer_inputs_from(VerifyCheckpoint& source) noexcept {
    std::swap(token_ids_, source.token_ids_);
    std::swap(input_desc_bytes_, source.input_desc_bytes_);
    std::swap(input_payload_, source.input_payload_);
    has_activation_input_ = source.has_activation_input_;
    bounds_ = source.bounds_;
    state_offset_ = source.state_offset_;
    valid_ = source.valid_;
    source.reset_for_reuse();
}

void VerifyCheckpoint::reset_for_reuse() noexcept {
    valid_ = false;
    bounds_.reset();
    state_offset_ = 0U;
    has_activation_input_ = false;
    state_.clear();
    token_ids_.clear();
    input_desc_bytes_.clear();
    input_payload_.clear();
}

std::expected<std::span<const Token>, VerifyWindowError>
VerifyCheckpoint::replay_tokens(SessionPosition target) const& noexcept {
    if (!valid_ || !bounds_.has_value()) {
        return std::unexpected(VerifyWindowError::CheckpointNotFound);
    }
    const std::size_t state_start = bounds_->token_start().as_size() + state_offset_;
    const std::size_t target_pos = target.as_size();
    if (target_pos < state_start) {
        return std::unexpected(VerifyWindowError::RollbackPastStart);
    }
    if (target_pos >= bounds_->token_end().as_size()) {
        return std::unexpected(VerifyWindowError::CheckpointNotFound);
    }
    const std::size_t accepted_count = target_pos - state_start;
    if (accepted_count > 0U && token_ids_.size() < state_offset_ + accepted_count) {
        return std::unexpected(VerifyWindowError::MissingSnapshot);
    }
    if (accepted_count == 0U) {
        return std::span<const Token>{};
    }
    return std::span<const Token>{token_ids_}.subspan(state_offset_, accepted_count);
}

VerifyCheckpointSlot::VerifyCheckpointSlot(VerifyCheckpointSlot&& other) noexcept
    : bounds_(std::exchange(other.bounds_, std::nullopt)),
      checkpoint_(std::move(other.checkpoint_)) {}

VerifyCheckpointSlot& VerifyCheckpointSlot::operator=(VerifyCheckpointSlot&& other) noexcept {
    if (this == &other) return *this;
    bounds_ = std::exchange(other.bounds_, std::nullopt);
    checkpoint_ = std::move(other.checkpoint_);
    return *this;
}

std::expected<VerifyCheckpointSlot, VerifyWindowError>
VerifyCheckpointSlot::make(VerifyCheckpoint checkpoint) noexcept {
    const std::optional<VerifyWindowBounds> bounds = checkpoint.bounds();
    if (!checkpoint.valid() || !bounds.has_value()) {
        return std::unexpected(VerifyWindowError::EmptyWindow);
    }
    if (checkpoint.state().empty()) {
        return std::unexpected(VerifyWindowError::MissingSnapshot);
    }
    if (checkpoint.state_offset() > kMaxStateOffset ||
        checkpoint.state_offset() >= bounds->token_count()) {
        return std::unexpected(VerifyWindowError::RollbackPastStart);
    }
    return VerifyCheckpointSlot{*bounds, std::move(checkpoint)};
}

std::expected<VerifyCheckpointSlot, VerifyWindowError>
VerifyCheckpointSlot::make_from_parts(VerifyWindowBounds bounds, std::span<const Token> token_ids,
                                      std::span<const std::byte> state, std::size_t state_offset,
                                      VerifyActivationInput activation) {
    if (state.empty()) {
        return std::unexpected(VerifyWindowError::MissingSnapshot);
    }
    if (state_offset > kMaxStateOffset || state_offset >= bounds.token_count()) {
        return std::unexpected(VerifyWindowError::RollbackPastStart);
    }
    VerifyCheckpoint checkpoint;
    checkpoint.record_inputs(bounds, token_ids, activation);
    if (const auto offset_ok = checkpoint.set_state_offset(state_offset); !offset_ok.has_value()) {
        return std::unexpected(offset_ok.error());
    }
    checkpoint.assign_state(state);
    return VerifyCheckpointSlot{bounds, std::move(checkpoint)};
}

VerifyCheckpoint VerifyCheckpointSlot::release() noexcept {
    bounds_.reset();
    return std::move(checkpoint_);
}

std::expected<VerifyCheckpointSlot, VerifyWindowError>
retire_verify_checkpoint_exact(std::vector<VerifyCheckpointSlot>& checkpoints,
                               VerifyWindowBounds bounds) noexcept {
    const auto it =
        std::ranges::find_if(checkpoints, [bounds](const VerifyCheckpointSlot& slot) noexcept {
            return slot.valid() && slot.bounds() == bounds;
        });
    if (it == checkpoints.end()) {
        return std::unexpected(VerifyWindowError::CheckpointNotFound);
    }
    VerifyCheckpointSlot retired = std::move(*it);
    checkpoints.erase(it);
    return retired;
}

std::expected<VerifyCheckpoint, VerifyWindowError>
retire_verify_checkpoint_exact(std::vector<VerifyCheckpoint>& checkpoints,
                               VerifyWindowBounds bounds) noexcept {
    const auto it =
        std::ranges::find_if(checkpoints, [bounds](const VerifyCheckpoint& checkpoint) noexcept {
            return checkpoint.valid() && checkpoint.bounds() == bounds;
        });
    if (it == checkpoints.end()) {
        return std::unexpected(VerifyWindowError::CheckpointNotFound);
    }
    VerifyCheckpoint retired = std::move(*it);
    checkpoints.erase(it);
    return retired;
}

VerifyCheckpointPool::VerifyCheckpointPool(VerifyCheckpointPool&& other) noexcept
    : limits_(std::exchange(other.limits_, VerifyCheckpointPoolLimits::standard())),
      active_(std::exchange(other.active_, {})), pool_(std::move(other.pool_)),
      pooled_count_(std::exchange(other.pooled_count_, 0U)) {}

VerifyCheckpointPool& VerifyCheckpointPool::operator=(VerifyCheckpointPool&& other) noexcept {
    if (this == &other) return *this;
    limits_ = std::exchange(other.limits_, VerifyCheckpointPoolLimits::standard());
    active_ = std::exchange(other.active_, {});
    pool_ = std::move(other.pool_);
    pooled_count_ = std::exchange(other.pooled_count_, 0U);
    return *this;
}

VerifyCheckpoint VerifyCheckpointPool::acquire() noexcept {
    if (pooled_count_ == 0U) {
        return VerifyCheckpoint{};
    }
    --pooled_count_;
    return std::move(pool_[pooled_count_]);
}

void VerifyCheckpointPool::recycle(VerifyCheckpoint checkpoint) noexcept {
    checkpoint.reset_for_reuse();
    if (pooled_count_ >= limits_.max_pool_depth()) {
        return;
    }
    pool_[pooled_count_] = std::move(checkpoint);
    ++pooled_count_;
}

std::expected<void, VerifyWindowError> VerifyCheckpointPool::push(VerifyCheckpointSlot slot) {
    if (!slot.valid()) {
        recycle(slot.release());
        return std::unexpected(VerifyWindowError::EmptyWindow);
    }
    if (active_.size() >= limits_.max_active()) {
        recycle(slot.release());
        return std::unexpected(VerifyWindowError::DepthExceeded);
    }
    active_.push_back(std::move(slot));
    return {};
}

std::expected<void, VerifyWindowError>
VerifyCheckpointPool::retire_exact(VerifyWindowBounds bounds) noexcept {
    auto retired = retire_verify_checkpoint_exact(active_, bounds);
    if (!retired.has_value()) {
        return std::unexpected(retired.error());
    }
    recycle(retired->release());
    return {};
}

std::optional<std::reference_wrapper<const VerifyCheckpointSlot>>
VerifyCheckpointPool::find_restore(SessionPosition target) const& noexcept {
    const auto it = std::ranges::find_if(
        active_.rbegin(), active_.rend(), [target](const VerifyCheckpointSlot& slot) noexcept {
            if (!slot.valid()) return false;
            const std::optional<VerifyWindowBounds> bounds = slot.bounds();
            if (!bounds.has_value()) return false;
            const std::size_t state_start = bounds->token_start().as_size() + slot.state_offset();
            const std::size_t target_pos = target.as_size();
            return target_pos >= state_start && target_pos < bounds->token_end().as_size();
        });
    if (it == active_.rend()) {
        return std::nullopt;
    }
    return std::cref(*it);
}

void VerifyCheckpointPool::clear() noexcept {
    const std::size_t max_depth = limits_.max_pool_depth();
    std::ranges::for_each(active_, [&pool = pool_, &pooled_count = pooled_count_,
                                    max_depth](VerifyCheckpointSlot& slot) noexcept {
        VerifyCheckpoint released = slot.release();
        released.reset_for_reuse();
        if (pooled_count < max_depth) {
            pool[pooled_count] = std::move(released);
            ++pooled_count;
        }
    });
    active_.clear();
}

VerifyWindowTracker::VerifyWindowTracker(VerifyWindowTracker&& other) noexcept
    : inplace_(std::move(other.inplace_)), checkpoints_(std::exchange(other.checkpoints_, {})),
      pool_(std::move(other.pool_)), pooled_count_(std::exchange(other.pooled_count_, 0U)),
      counters_(std::exchange(other.counters_, VerifyRollbackCounters{})) {}

VerifyWindowTracker& VerifyWindowTracker::operator=(VerifyWindowTracker&& other) noexcept {
    if (this == &other) return *this;
    inplace_ = std::move(other.inplace_);
    checkpoints_ = std::exchange(other.checkpoints_, {});
    pool_ = std::move(other.pool_);
    pooled_count_ = std::exchange(other.pooled_count_, 0U);
    counters_ = std::exchange(other.counters_, VerifyRollbackCounters{});
    return *this;
}

std::expected<VerifyWindowPlan, VerifyWindowError>
VerifyWindowTracker::begin_window(SessionPosition current_pos, VerifyWindowBounds bounds,
                                  VerifyRollbackEligibility eligibility) noexcept {
    if (inplace_.valid()) {
        const std::optional<VerifyWindowBounds> ib = inplace_.bounds();
        if (ib.has_value() && current_pos == ib->token_start()) {
            // A recorded window that never decoded drops before checking quiescence.
            inplace_.reset_for_reuse();
        }
    }

    const bool quiescent = !inplace_.valid() && checkpoints_.empty();

    std::optional<VerifyWindowBounds> settle_target;
    if (inplace_.valid()) {
        if (should_settle_inplace(current_pos)) {
            if (checkpoints_.size() >= kMaxActiveCheckpoints) {
                return std::unexpected(VerifyWindowError::DepthExceeded);
            }
            settle_target = inplace_.bounds();
        } else {
            inplace_.reset_for_reuse();
            ++counters_.in_place;
        }
    }

    if (quiescent && eligibility.allows_in_place(bounds.token_count())) {
        return VerifyWindowPlan{
            .mode = VerifyWindowMode::InPlace,
            .settle_inplace_window = std::nullopt,
        };
    }

    if (checkpoints_.size() >= kMaxActiveCheckpoints) {
        return std::unexpected(VerifyWindowError::DepthExceeded);
    }

    return VerifyWindowPlan{
        .mode = VerifyWindowMode::Checkpointed,
        .settle_inplace_window = settle_target,
    };
}

VerifyCheckpoint VerifyWindowTracker::acquire_checkpoint() noexcept {
    if (pooled_count_ == 0U) {
        return VerifyCheckpoint{};
    }
    --pooled_count_;
    return std::move(pool_[pooled_count_]);
}

void VerifyWindowTracker::recycle_checkpoint(VerifyCheckpoint checkpoint) noexcept {
    checkpoint.reset_for_reuse();
    if (pooled_count_ >= kMaxPooledCheckpoints) {
        return;
    }
    pool_[pooled_count_] = std::move(checkpoint);
    ++pooled_count_;
}

void VerifyWindowTracker::record_inplace(VerifyWindowBounds bounds,
                                         std::span<const Token> token_ids,
                                         VerifyActivationInput activation) {
    inplace_.record_inputs(bounds, token_ids, activation);
}

bool VerifyWindowTracker::should_settle_inplace(SessionPosition current_pos) const noexcept {
    if (!inplace_.valid()) {
        return false;
    }
    const std::optional<VerifyWindowBounds> bounds = inplace_.bounds();
    if (!bounds.has_value()) {
        return false;
    }
    return current_pos != bounds->token_start() && current_pos == bounds->token_end() &&
           bounds->token_count() >= 2U;
}

std::expected<void, VerifyWindowError>
VerifyWindowTracker::settle_inplace_to_checkpoint(VerifyCheckpoint settled) {
    const std::optional<VerifyWindowBounds> ib = inplace_.bounds();
    if (!inplace_.valid() || !ib.has_value()) {
        recycle_checkpoint(std::move(settled));
        return std::unexpected(VerifyWindowError::CheckpointNotFound);
    }
    if (ib->token_count() < 2U) {
        recycle_checkpoint(std::move(settled));
        return std::unexpected(VerifyWindowError::RollbackPastStart);
    }
    if (settled.state().empty()) {
        recycle_checkpoint(std::move(settled));
        return std::unexpected(VerifyWindowError::MissingSnapshot);
    }
    if (checkpoints_.size() >= kMaxActiveCheckpoints) {
        recycle_checkpoint(std::move(settled));
        return std::unexpected(VerifyWindowError::DepthExceeded);
    }
    checkpoints_.reserve(checkpoints_.size() + 1U);
    settled.transfer_inputs_from(inplace_);
    if (const auto offset_ok = settled.set_state_offset(1U); !offset_ok.has_value()) {
        recycle_checkpoint(std::move(settled));
        return std::unexpected(offset_ok.error());
    }
    checkpoints_.push_back(std::move(settled));
    ++counters_.checkpointed;
    return {};
}

std::expected<void, VerifyWindowError>
VerifyWindowTracker::push_checkpoint(VerifyCheckpoint checkpoint) {
    if (!checkpoint.valid() || !checkpoint.bounds().has_value()) {
        recycle_checkpoint(std::move(checkpoint));
        return std::unexpected(VerifyWindowError::EmptyWindow);
    }
    if (checkpoint.state().empty()) {
        recycle_checkpoint(std::move(checkpoint));
        return std::unexpected(VerifyWindowError::MissingSnapshot);
    }
    if (checkpoints_.size() >= kMaxActiveCheckpoints) {
        recycle_checkpoint(std::move(checkpoint));
        return std::unexpected(VerifyWindowError::DepthExceeded);
    }
    checkpoints_.push_back(std::move(checkpoint));
    ++counters_.checkpointed;
    return {};
}

std::expected<void, VerifyWindowError>
VerifyWindowTracker::can_trim_to(VerifyTrimRequest request) const noexcept {
    if (request.target > request.current_pos) {
        return std::unexpected(VerifyWindowError::PositionOverflow);
    }
    if (inplace_.valid()) {
        const std::optional<VerifyWindowBounds> bounds = inplace_.bounds();
        if (bounds.has_value() && request.current_pos == bounds->token_end() &&
            request.target <= bounds->token_start() && request.target < request.current_pos) {
            return std::unexpected(VerifyWindowError::TrimPastInPlaceAnchor);
        }
    }
    return {};
}

void VerifyWindowTracker::resolve_trim(SessionPosition current_pos) noexcept {
    if (inplace_.valid()) {
        const std::optional<VerifyWindowBounds> bounds = inplace_.bounds();
        if (bounds.has_value() && current_pos != bounds->token_start()) {
            ++counters_.in_place;
        }
    }
    clear();
}

std::optional<std::reference_wrapper<const VerifyCheckpoint>>
VerifyWindowTracker::find_restore_checkpoint(SessionPosition target) const& noexcept {
    const auto it = std::ranges::find_if(
        checkpoints_.rbegin(), checkpoints_.rend(),
        [target](const VerifyCheckpoint& checkpoint) noexcept {
            if (!checkpoint.valid()) return false;
            const std::optional<VerifyWindowBounds> bounds = checkpoint.bounds();
            if (!bounds.has_value()) return false;
            const std::size_t state_start =
                bounds->token_start().as_size() + checkpoint.state_offset();
            const std::size_t target_pos = target.as_size();
            return target_pos >= state_start && target_pos < bounds->token_end().as_size();
        });
    if (it == checkpoints_.rend()) {
        return std::nullopt;
    }
    return std::cref(*it);
}

std::expected<void, VerifyWindowError>
VerifyWindowTracker::retire_exact(VerifyWindowBounds bounds,
                                  VerifyRollbackEligibility eligibility) noexcept {
    if (inplace_.valid() && inplace_.bounds() == bounds) {
        inplace_.reset_for_reuse();
        ++counters_.in_place;
        return {};
    }
    if (auto retired = retire_verify_checkpoint_exact(checkpoints_, bounds); retired.has_value()) {
        recycle_checkpoint(std::move(*retired));
        return {};
    }
    if (eligibility.allows_in_place(bounds.token_count())) {
        return {};
    }
    return std::unexpected(VerifyWindowError::CheckpointNotFound);
}

void VerifyWindowTracker::clear() noexcept {
    std::ranges::for_each(checkpoints_, [&pool = pool_, &pooled_count = pooled_count_](
                                            VerifyCheckpoint& checkpoint) noexcept {
        checkpoint.reset_for_reuse();
        if (pooled_count < kMaxPooledCheckpoints) {
            pool[pooled_count] = std::move(checkpoint);
            ++pooled_count;
        }
    });
    checkpoints_.clear();
    inplace_.reset_for_reuse();
}

} // namespace skippy
