#include "mtp_draft.h"

#include "activation_layout.h"
#include "session_state.h"
#include "skippy/narrow.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <iterator>
#include <limits>
#include <optional>
#include <ranges>
#include <span>
#include <utility>
#include <vector>

namespace skippy {
namespace {

[[nodiscard]] constexpr std::int32_t to_i32(SessionPosition pos) noexcept {
    return static_cast<std::int32_t>(pos.as_size()); // bounded by: pos <= INT32_MAX
}

struct PendingDraftSyncOutcome {
    MtpPendingDraftDisposition disposition = MtpPendingDraftDisposition::None;
    bool should_prune_memory = false;
    SessionPosition prune_from_pos{SessionPosition::zero()};
    SessionPosition effective_next_pos{SessionPosition::zero()};
};

[[nodiscard]] std::expected<PendingDraftSyncOutcome, MtpDraftError>
resolve_pending_draft_sync(const MtpSyncSpec& spec, SessionPosition token_end) noexcept {
    PendingDraftSyncOutcome out{.effective_next_pos = spec.next_pos};
    if (!spec.pending_draft.has_value()) {
        return out;
    }
    if (spec.capabilities.chains_heads()) {
        out.disposition = MtpPendingDraftDisposition::PruneFullWindow;
        out.should_prune_memory = true;
        out.prune_from_pos = spec.token_start;
        out.effective_next_pos = std::min(spec.next_pos, spec.token_start);
        return out;
    }
    const MtpPendingDraft pending = *spec.pending_draft;
    if (pending.pos() < spec.token_start || pending.pos() >= token_end) {
        return out;
    }
    const std::size_t draft_index = pending.pos().as_size() - spec.token_start.as_size();
    const bool matched = !spec.token_ids.empty() && spec.token_ids[draft_index] == pending.token();
    const auto next_after_draft = SessionPosition::make(to_i32(pending.pos()) + 1);
    if (!next_after_draft.has_value()) {
        return std::unexpected(MtpDraftError::PositionOverflow);
    }
    if (matched) {
        out.disposition = MtpPendingDraftDisposition::KeepAcceptedFirstPruneTail;
        out.should_prune_memory =
            !spec.capabilities.shares_target_memory && (pending.end_pos() > *next_after_draft);
        out.prune_from_pos = *next_after_draft;
        out.effective_next_pos = std::max(spec.next_pos, *next_after_draft);
        return out;
    }
    out.disposition = MtpPendingDraftDisposition::PruneRejectedDraft;
    out.should_prune_memory = true;
    out.prune_from_pos = pending.pos();
    out.effective_next_pos = std::min(spec.next_pos, pending.pos());
    return out;
}

[[nodiscard]] std::expected<std::pair<SessionPosition, std::vector<MtpSyncDecodeRow>>,
                            MtpDraftError>
build_sync_decode_rows(const MtpSyncSpec& spec, SessionPosition effective_next_pos) {
    const std::size_t first_index =
        (!spec.capabilities.chains_heads() && effective_next_pos > spec.token_start)
            ? std::min(spec.token_count, effective_next_pos.as_size() - spec.token_start.as_size())
            : 0U;
    const auto decode_start_i32 = narrow<std::int32_t>(spec.token_start.as_size() + first_index);
    if (!decode_start_i32.has_value()) {
        return std::unexpected(MtpDraftError::PositionOverflow);
    }
    const auto decode_start_pos = SessionPosition::make(*decode_start_i32);
    if (!decode_start_pos.has_value()) {
        return std::unexpected(MtpDraftError::PositionOverflow);
    }

    std::vector<MtpSyncDecodeRow> rows;
    const std::size_t decode_count = spec.token_count - first_index;
    const bool chain_at_same_position =
        (spec.capabilities.chaining_mode() == MtpChainingMode::ChainedSamePosition);
    if (!spec.capabilities.shares_target_memory && decode_count > 0U) {
        rows.reserve(decode_count);
        std::expected<void, MtpDraftError> row_status{};
        const auto row_indices = std::views::iota(std::size_t{0}, decode_count);
        (void)std::ranges::find_if(row_indices, [&](std::size_t out_i) {
            const std::size_t src_i = first_index + out_i;
            const auto pos_i32 = narrow<std::int32_t>(spec.token_start.as_size() + src_i);
            if (!pos_i32.has_value()) {
                row_status = std::unexpected(MtpDraftError::PositionOverflow);
                return true;
            }
            const auto row_pos = SessionPosition::make(*pos_i32);
            if (!row_pos.has_value()) {
                row_status = std::unexpected(MtpDraftError::PositionOverflow);
                return true;
            }
            std::optional<MtpBatchRow> target_row = std::nullopt;
            if (src_i > 0U) {
                const auto row_idx = MtpBatchRow::from_index(src_i - 1U);
                if (!row_idx.has_value()) {
                    row_status = std::unexpected(MtpDraftError::InvalidBatchCount);
                    return true;
                }
                target_row = *row_idx;
            }
            rows.push_back(MtpSyncDecodeRow{
                .src_index = src_i,
                .pos = *row_pos,
                .target_hidden_row = target_row,
                .request_logits = chain_at_same_position && (out_i + 1U == decode_count),
            });
            return false;
        });
        if (!row_status.has_value()) {
            return std::unexpected(row_status.error());
        }
    }
    return std::pair<SessionPosition, std::vector<MtpSyncDecodeRow>>{*decode_start_pos,
                                                                     std::move(rows)};
}

} // namespace

std::expected<ActivationIdentity, ActivationLayoutError> mtp_input_embedding_identity() noexcept {
    return ActivationIdentity::from_bytes(kMtpInputEmbeddingIdentityBytes);
}

std::expected<MtpPrefixState, MtpDraftError> MtpPrefixState::make(MtpHiddenWidth hidden_width,
                                                                  SessionPosition initial_pos) {
    try {
        std::vector<float> pending(hidden_width.as_size(), 0.0F);
        return MtpPrefixState{hidden_width, initial_pos, std::move(pending)};
    } catch (...) {
        return std::unexpected(MtpDraftError::EmptyHiddenRow);
    }
}

MtpPrefixState::MtpPrefixState(MtpPrefixState&& other) noexcept
    : hidden_width_{other.hidden_width_},
      next_pos_{std::exchange(other.next_pos_, SessionPosition::zero())},
      prefix_valid_{std::exchange(other.prefix_valid_, false)},
      has_pending_hidden_{std::exchange(other.has_pending_hidden_, false)},
      pending_hidden_{std::exchange(other.pending_hidden_, {})},
      pending_draft_{std::exchange(other.pending_draft_, std::nullopt)},
      recent_hidden_{std::exchange(other.recent_hidden_, {})},
      recent_hidden_start_{std::exchange(other.recent_hidden_start_, SessionPosition::zero())} {}

MtpPrefixState& MtpPrefixState::operator=(MtpPrefixState&& other) noexcept {
    if (this == &other) return *this;
    hidden_width_ = other.hidden_width_;
    next_pos_ = std::exchange(other.next_pos_, SessionPosition::zero());
    prefix_valid_ = std::exchange(other.prefix_valid_, false);
    has_pending_hidden_ = std::exchange(other.has_pending_hidden_, false);
    pending_hidden_ = std::exchange(other.pending_hidden_, {});
    pending_draft_ = std::exchange(other.pending_draft_, std::nullopt);
    recent_hidden_ = std::exchange(other.recent_hidden_, {});
    recent_hidden_start_ = std::exchange(other.recent_hidden_start_, SessionPosition::zero());
    return *this;
}

std::span<const float> MtpPrefixState::pending_hidden() const& noexcept {
    if (!has_pending_hidden_) return {};
    return pending_hidden_;
}

std::optional<std::span<const float>>
MtpPrefixState::recent_hidden_at(SessionPosition pos) const& noexcept {
    const std::size_t width = hidden_width_.as_size();
    if (width == 0U || pos < recent_hidden_start_) {
        return std::nullopt;
    }
    const std::size_t row = pos.as_size() - recent_hidden_start_.as_size();
    const std::optional<std::size_t> end_offset = checked_mul<std::size_t>(row + 1U, width);
    if (!end_offset.has_value() || *end_offset > recent_hidden_.size()) {
        return std::nullopt;
    }
    return std::span<const float>{recent_hidden_}.subspan(row * width, width);
}

void MtpPrefixState::clear(SessionPosition session_pos) noexcept {
    next_pos_ = session_pos;
    prefix_valid_ = (session_pos == SessionPosition::zero());
    has_pending_hidden_ = false;
    if (pending_hidden_.size() == hidden_width_.as_size()) {
        std::ranges::fill(pending_hidden_, 0.0F);
    }
    pending_draft_.reset();
    recent_hidden_.clear();
    recent_hidden_start_ = SessionPosition::zero();
}

std::expected<void, MtpDraftError> MtpPrefixState::set_pending_hidden(std::span<const float> row) {
    if (row.size() != hidden_width_.as_size()) {
        return std::unexpected(MtpDraftError::InvalidHiddenRowLength);
    }
    pending_hidden_.assign(row.begin(), row.end());
    has_pending_hidden_ = true;
    return {};
}

std::expected<std::size_t, MtpDraftError>
MtpPrefixState::begin_remember_recent_hidden(SessionPosition token_start,
                                             std::size_t token_count) noexcept {
    if (token_count == 0U) {
        return std::unexpected(MtpDraftError::InvalidBatchCount);
    }
    if (!detail::session_position_fits(token_start.as_size(), token_count)) {
        return std::unexpected(MtpDraftError::PositionOverflow);
    }
    const std::size_t kept = std::min(token_count, kMaxRecentHiddenRows);
    const std::size_t first_row = token_count - kept;
    const auto start_i32 = narrow<std::int32_t>(token_start.as_size() + first_row);
    if (!start_i32.has_value()) {
        return std::unexpected(MtpDraftError::PositionOverflow);
    }
    const auto start_pos = SessionPosition::make(*start_i32);
    if (!start_pos.has_value()) {
        return std::unexpected(MtpDraftError::PositionOverflow);
    }
    recent_hidden_.clear();
    recent_hidden_start_ = *start_pos;
    return first_row;
}

std::expected<void, MtpDraftError>
MtpPrefixState::append_recent_hidden_row(std::span<const float> row) {
    if (row.size() != hidden_width_.as_size()) {
        return std::unexpected(MtpDraftError::InvalidHiddenRowLength);
    }
    recent_hidden_.insert(recent_hidden_.end(), row.begin(), row.end());
    return {};
}

void MtpPrefixState::abort_remember_recent_hidden() noexcept { recent_hidden_.clear(); }

MtpTrimDecision MtpPrefixState::apply_trim(SessionPosition target,
                                           const MtpRuntimeCapabilities& capabilities) noexcept {
    std::optional<std::span<const float>> seed = std::nullopt;
    if (target > SessionPosition::zero()) {
        const auto prev_pos = SessionPosition::make(to_i32(target) - 1);
        if (prev_pos.has_value()) {
            seed = recent_hidden_at(*prev_pos);
        }
    }
    const bool single_head = !capabilities.chains_heads();
    const bool keep_prefix = single_head && prefix_valid_ && seed.has_value() &&
                             next_pos_ >= target && !capabilities.shares_target_memory &&
                             pending_hidden_.size() == hidden_width_.as_size();
    if (!keep_prefix) {
        clear(target);
        return MtpTrimDecision::ClearAll;
    }
    std::ranges::copy(*seed, pending_hidden_.begin());
    has_pending_hidden_ = true;
    next_pos_ = target;
    pending_draft_.reset();
    const std::size_t keep_floats =
        (target.as_size() - recent_hidden_start_.as_size()) * hidden_width_.as_size();
    if (const auto keep_offset = narrow<std::ptrdiff_t>(keep_floats);
        keep_offset.has_value() && keep_floats < recent_hidden_.size()) {
        recent_hidden_.erase(std::next(recent_hidden_.begin(), *keep_offset), recent_hidden_.end());
    }
    return MtpTrimDecision::KeepPrefix;
}

void MtpPrefixState::complete_prime_sync(SessionPosition next_pos) noexcept {
    prefix_valid_ = false;
    next_pos_ = next_pos;
    pending_draft_.reset();
}

void MtpPrefixState::complete_sync(SessionPosition next_pos, bool mark_prefix_valid) noexcept {
    next_pos_ = next_pos;
    if (mark_prefix_valid) {
        prefix_valid_ = true;
    }
}

MtpSyncPlan::MtpSyncPlan(MtpSyncPlan&& other) noexcept : state_{std::exchange(other.state_, {})} {}

MtpSyncPlan& MtpSyncPlan::operator=(MtpSyncPlan&& other) noexcept {
    if (this == &other) return *this;
    state_ = std::exchange(other.state_, {});
    return *this;
}

std::expected<MtpSyncPlan, MtpDraftError> MtpSyncPlan::make(const MtpSyncSpec& spec) {
    if (!spec.capabilities.available() || (spec.token_ids.empty() && !spec.has_input_embeddings) ||
        spec.token_count == 0U) {
        return MtpSyncPlan{State{
            .action = MtpSyncAction::NoOp,
            .chaining_mode = spec.capabilities.chaining_mode(),
            .result_next_pos = spec.next_pos,
            .decode_rows = {},
        }};
    }
    if (!spec.token_ids.empty() && spec.token_ids.size() != spec.token_count) {
        return std::unexpected(MtpDraftError::InvalidBatchCount);
    }
    if (!narrow<std::int32_t>(spec.token_count).has_value()) {
        return std::unexpected(MtpDraftError::InvalidBatchCount);
    }
    if (!detail::session_position_fits(spec.token_start.as_size(), spec.token_count)) {
        return std::unexpected(MtpDraftError::PositionOverflow);
    }
    if (!spec.capabilities.hidden_widths_match()) {
        return std::unexpected(MtpDraftError::HiddenWidthMismatch);
    }

    const auto end_i32 = narrow<std::int32_t>(spec.token_start.as_size() + spec.token_count);
    const auto token_end = end_i32.has_value()
                               ? SessionPosition::make(*end_i32)
                               : std::unexpected(SessionStateError::PositionOverflow);
    if (!token_end.has_value()) {
        return std::unexpected(MtpDraftError::PositionOverflow);
    }
    const auto last_row = MtpBatchRow::from_index(spec.token_count - 1U);
    if (!last_row.has_value()) {
        return std::unexpected(last_row.error());
    }

    const MtpChainingMode mode = spec.capabilities.chaining_mode();
    const bool has_forward_gap = spec.token_start > spec.next_pos;
    if (has_forward_gap || (!spec.prefix_valid && !spec.has_pending_hidden)) {
        return MtpSyncPlan{State{
            .action = MtpSyncAction::PrimePendingHidden,
            .chaining_mode = mode,
            .should_prune_memory = has_forward_gap && !spec.capabilities.shares_target_memory,
            .prune_from_pos = SessionPosition::zero(),
            .result_next_pos = *token_end,
            .capture_last_row = *last_row,
            .decode_rows = {},
        }};
    }

    const auto pending = resolve_pending_draft_sync(spec, *token_end);
    if (!pending.has_value()) {
        return std::unexpected(pending.error());
    }
    auto rows = build_sync_decode_rows(spec, pending->effective_next_pos);
    if (!rows.has_value()) {
        return std::unexpected(rows.error());
    }

    const SessionPosition next_pos_after =
        rows->second.empty() ? pending->effective_next_pos : *token_end;
    return MtpSyncPlan{State{
        .action = MtpSyncAction::SyncSidecar,
        .chaining_mode = mode,
        .pending_disposition = pending->disposition,
        .should_prune_memory = pending->should_prune_memory,
        .prune_from_pos = pending->prune_from_pos,
        .reprime_prefix = !spec.prefix_valid,
        .sync_depth_count = spec.capabilities.chains_heads() ? spec.capabilities.depth.count() : 1U,
        .decode_start_pos = rows->first,
        .result_next_pos = next_pos_after,
        .capture_last_row = *last_row,
        .decode_rows = std::move(rows->second),
    }};
}

std::expected<MtpProposePlan, MtpDraftError>
MtpProposePlan::make(const MtpProposeSpec& spec) noexcept {
    const MtpChainingMode chaining = spec.capabilities.chaining_mode();
    if (!spec.capabilities.available() || !spec.prefix_valid ||
        std::to_underlying(spec.predicted_token) < 0 || !spec.has_pending_hidden) {
        return MtpProposePlan{Raw{
            .mode = MtpProposeMode::Skip,
            .chaining_mode = chaining,
            .draft_limit = MtpDraftCount::zero(),
            .shares_target_memory = spec.capabilities.shares_target_memory,
            .should_advance_pos = false,
            .needs_trim_before_propose = false,
            .resume_pos = spec.resume_pos,
            .initial_proposal_end_pos = spec.resume_pos,
        }};
    }
    if (!spec.capabilities.hidden_widths_match() ||
        !spec.capabilities.target_hidden_width.has_value()) {
        return std::unexpected(MtpDraftError::HiddenWidthMismatch);
    }
    if (spec.pending_hidden_size != spec.capabilities.target_hidden_width->as_size()) {
        return MtpProposePlan{Raw{
            .mode = MtpProposeMode::Skip,
            .chaining_mode = chaining,
            .draft_limit = MtpDraftCount::zero(),
            .shares_target_memory = spec.capabilities.shares_target_memory,
            .should_advance_pos = false,
            .needs_trim_before_propose = false,
            .resume_pos = spec.resume_pos,
            .initial_proposal_end_pos = spec.resume_pos,
        }};
    }

    std::size_t bounded = std::min<std::size_t>(spec.max_draft_tokens, kMtpMaxDraftTokens);
    if (spec.capabilities.chains_heads()) {
        bounded = std::min<std::size_t>(bounded, spec.capabilities.depth.count());
    }
    const MtpDraftCount limit = MtpDraftCount::clamp(bounded);
    if (limit.tokens() == 0U) {
        return MtpProposePlan{Raw{
            .mode = MtpProposeMode::Skip,
            .chaining_mode = chaining,
            .draft_limit = limit,
            .shares_target_memory = spec.capabilities.shares_target_memory,
            .should_advance_pos = false,
            .needs_trim_before_propose = false,
            .resume_pos = spec.resume_pos,
            .initial_proposal_end_pos = spec.resume_pos,
        }};
    }

    const auto end_i32 = narrow<std::int32_t>(spec.resume_pos.as_size() + 1U);
    if (!end_i32.has_value()) {
        return std::unexpected(MtpDraftError::PositionOverflow);
    }
    const auto end_pos = SessionPosition::make(*end_i32);
    if (!end_pos.has_value()) {
        return std::unexpected(MtpDraftError::PositionOverflow);
    }

    const bool chains_heads = spec.capabilities.chains_heads();
    const bool chains_same_pos = (chaining == MtpChainingMode::ChainedSamePosition);
    const MtpProposeMode mode = (chains_heads && !chains_same_pos)
                                    ? MtpProposeMode::ChainedPrefixRows
                                    : MtpProposeMode::SingleRowIterative;
    const bool shares_target_memory = spec.capabilities.shares_target_memory;
    const bool should_advance_pos = !shares_target_memory && !chains_same_pos;

    return MtpProposePlan{Raw{
        .mode = mode,
        .chaining_mode = chaining,
        .draft_limit = limit,
        .shares_target_memory = shares_target_memory,
        .should_advance_pos = should_advance_pos,
        .needs_trim_before_propose = false,
        .resume_pos = spec.resume_pos,
        .initial_proposal_end_pos = *end_pos,
    }};
}

std::expected<MtpProposePlan, MtpDraftError>
MtpProposePlan::make_after_row(const MtpProposeAfterRowSpec& spec) noexcept {
    if (!detail::session_position_fits(spec.token_start.as_size(), spec.anchor_row + 1U)) {
        return std::unexpected(MtpDraftError::PositionOverflow);
    }
    const auto anchor_end_i32 =
        narrow<std::int32_t>(spec.token_start.as_size() + spec.anchor_row + 1U);
    if (!anchor_end_i32.has_value()) {
        return std::unexpected(MtpDraftError::PositionOverflow);
    }
    const auto anchor_end = SessionPosition::make(*anchor_end_i32);
    if (!anchor_end.has_value()) {
        return std::unexpected(MtpDraftError::PositionOverflow);
    }
    if (*anchor_end > spec.verified_end) {
        return MtpProposePlan{Raw{
            .mode = MtpProposeMode::Skip,
            .chaining_mode = spec.base.capabilities.chaining_mode(),
            .draft_limit = MtpDraftCount::zero(),
            .shares_target_memory = spec.base.capabilities.shares_target_memory,
            .should_advance_pos = false,
            .needs_trim_before_propose = false,
            .resume_pos = *anchor_end,
            .initial_proposal_end_pos = *anchor_end,
        }};
    }

    MtpProposeSpec base = spec.base;
    base.resume_pos = *anchor_end;
    auto plan = make(base);
    if (!plan.has_value()) {
        return plan;
    }
    return MtpProposePlan{Raw{
        .mode = plan->mode(),
        .chaining_mode = plan->chaining_mode(),
        .draft_limit = plan->draft_limit(),
        .shares_target_memory = plan->shares_target_memory(),
        .should_advance_pos = plan->should_advance_pos(),
        .needs_trim_before_propose =
            (*anchor_end < spec.verified_end) && (plan->mode() != MtpProposeMode::Skip),
        .resume_pos = plan->resume_pos(),
        .initial_proposal_end_pos = plan->initial_proposal_end_pos(),
    }};
}

std::optional<std::span<const std::byte>>
find_mtp_input_embedding_slice(const ActivationFrameDescriptor& desc,
                               std::span<const std::byte> payload,
                               std::size_t expected_token_count) noexcept {
    if (payload.empty() || expected_token_count == 0U) {
        return std::nullopt;
    }
    const auto expected_id = mtp_input_embedding_identity();
    const auto expected_f32_spec = ActivationBlockSpec::make(kMtpF32GgmlTypeId, 1U, sizeof(float));
    if (!expected_id.has_value() || !expected_f32_spec.has_value()) {
        return std::nullopt;
    }
    const std::optional<std::size_t> part_idx = find_activation_part(desc.parts(), *expected_id);
    if (!part_idx.has_value()) {
        return std::nullopt;
    }
    const ActivationPartDescriptor& part = desc.parts()[*part_idx];
    if (part.block_spec != *expected_f32_spec || part.rank.as_index() != 2U ||
        part.token_axis.as_index() != 1U || part.byte_strides[0] != sizeof(float) ||
        part.dimensions[0] <= 0 || part.dimensions[1] <= 0) {
        return std::nullopt;
    }
    const auto tok_dim = narrow<std::size_t>(part.dimensions[1]);
    const auto embd_dim = narrow<std::size_t>(part.dimensions[0]);
    if (!tok_dim.has_value() || !embd_dim.has_value() || *tok_dim != expected_token_count) {
        return std::nullopt;
    }
    const auto elem_count = checked_mul<std::size_t>(*embd_dim, *tok_dim);
    if (!elem_count.has_value()) {
        return std::nullopt;
    }
    const auto required_bytes = checked_mul<std::size_t>(*elem_count, sizeof(float));
    if (!required_bytes.has_value()) {
        return std::nullopt;
    }
    const auto offset = narrow<std::size_t>(part.payload_offset);
    const auto part_bytes = narrow<std::size_t>(part.payload_bytes);
    if (!offset.has_value() || !part_bytes.has_value() || *part_bytes < *required_bytes) {
        return std::nullopt;
    }
    if (*offset > payload.size() || *part_bytes > payload.size() - *offset) {
        return std::nullopt;
    }
    return payload.subspan(*offset, *part_bytes);
}

} // namespace skippy
