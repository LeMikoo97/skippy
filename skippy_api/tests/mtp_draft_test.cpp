#include "mtp_draft.h"

#include "activation_layout.h"
#include "session_state.h"
#include "types.h"

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include <rapidcheck.h>
#include <rapidcheck/gtest.h>

#include <algorithm>
#include <array>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <optional>
#include <ranges>
#include <span>
#include <type_traits>
#include <utility>
#include <vector>

namespace {

using skippy::ActivationBlockSpec;
using skippy::ActivationFrameDescriptor;
using skippy::ActivationIdentity;
using skippy::ActivationPartDescriptor;
using skippy::ActivationPartRank;
using skippy::MtpBatchRow;
using skippy::MtpChainingMode;
using skippy::MtpDraftCount;
using skippy::MtpDraftError;
using skippy::MtpDraftProposal;
using skippy::MtpHeadDepth;
using skippy::MtpHiddenWidth;
using skippy::MtpPendingDraft;
using skippy::MtpPendingDraftDisposition;
using skippy::MtpPrefixState;
using skippy::MtpProposeAfterRowSpec;
using skippy::MtpProposeMode;
using skippy::MtpProposePlan;
using skippy::MtpProposeSpec;
using skippy::MtpRuntimeCapabilities;
using skippy::MtpSyncAction;
using skippy::MtpSyncPlan;
using skippy::MtpSyncSpec;
using skippy::MtpTrimDecision;
using skippy::SessionPosition;
using skippy::Token;
using skippy::TokenAxis;
using ::testing::ElementsAre;
using ::testing::IsEmpty;

// ---- T12 negative compilation pins ------------------------------------------

static_assert(!std::is_default_constructible_v<MtpHiddenWidth>);
static_assert(!std::is_constructible_v<MtpHiddenWidth, std::int32_t>);
static_assert(std::is_trivially_copyable_v<MtpHiddenWidth>);

static_assert(!std::is_default_constructible_v<MtpHeadDepth>);
static_assert(!std::is_constructible_v<MtpHeadDepth, std::uint32_t>);
static_assert(!std::is_constructible_v<MtpHeadDepth, std::int32_t>);
static_assert(std::is_trivially_copyable_v<MtpHeadDepth>);

static_assert(!std::is_default_constructible_v<MtpDraftCount>);
static_assert(!std::is_constructible_v<MtpDraftCount, std::size_t>);
static_assert(std::is_trivially_copyable_v<MtpDraftCount>);

static_assert(!std::is_default_constructible_v<MtpBatchRow>);
static_assert(!std::is_constructible_v<MtpBatchRow, std::size_t>);
static_assert(!std::is_constructible_v<MtpBatchRow, std::int32_t>);
static_assert(std::is_trivially_copyable_v<MtpBatchRow>);

static_assert(!std::is_default_constructible_v<MtpDraftProposal>);
static_assert(!std::is_constructible_v<MtpDraftProposal, std::span<const Token>>);
static_assert(!std::is_constructible_v<MtpDraftProposal, std::span<const Token>, std::int64_t>);
static_assert(std::is_trivially_copyable_v<MtpDraftProposal>);

static_assert(!std::is_default_constructible_v<MtpPendingDraft>);
static_assert(!std::is_constructible_v<MtpPendingDraft, MtpPendingDraft::Spec>);
static_assert(std::is_trivially_copyable_v<MtpPendingDraft>);

static_assert(!std::is_default_constructible_v<MtpPrefixState>);
static_assert(!std::is_constructible_v<MtpPrefixState, MtpHiddenWidth>);
static_assert(!std::is_copy_constructible_v<MtpPrefixState>);
static_assert(!std::is_copy_assignable_v<MtpPrefixState>);
static_assert(std::is_nothrow_move_constructible_v<MtpPrefixState>);
static_assert(std::is_nothrow_move_assignable_v<MtpPrefixState>);
static_assert(std::is_nothrow_destructible_v<MtpPrefixState>);

static_assert(!std::is_default_constructible_v<MtpSyncPlan>);
static_assert(!std::is_constructible_v<MtpSyncPlan, MtpSyncSpec>);
static_assert(!std::is_copy_constructible_v<MtpSyncPlan>);
static_assert(!std::is_copy_assignable_v<MtpSyncPlan>);
static_assert(std::is_nothrow_move_constructible_v<MtpSyncPlan>);
static_assert(std::is_nothrow_move_assignable_v<MtpSyncPlan>);
static_assert(std::is_nothrow_destructible_v<MtpSyncPlan>);

static_assert(!std::is_default_constructible_v<MtpProposePlan>);
static_assert(!std::is_constructible_v<MtpProposePlan, MtpProposeSpec>);
static_assert(std::is_trivially_copyable_v<MtpProposePlan>);

static_assert(std::same_as<std::underlying_type_t<MtpDraftError>, std::uint8_t>);
static_assert(std::same_as<std::underlying_type_t<MtpChainingMode>, std::uint8_t>);
static_assert(std::same_as<std::underlying_type_t<MtpSyncAction>, std::uint8_t>);
static_assert(std::same_as<std::underlying_type_t<MtpPendingDraftDisposition>, std::uint8_t>);
static_assert(std::same_as<std::underlying_type_t<MtpProposeMode>, std::uint8_t>);
static_assert(std::same_as<std::underlying_type_t<MtpTrimDecision>, std::uint8_t>);

// ---- Borrow `&`-qualification pins ----------------------------------------

template <typename T>
concept ProposalTokensLvalue = requires(const T& p) { p.tokens(); };
template <typename T>
concept ProposalTokensTemporary = requires(T p) { std::move(p).tokens(); };
static_assert(ProposalTokensLvalue<MtpDraftProposal>);
static_assert(!ProposalTokensTemporary<MtpDraftProposal>);

template <typename T>
concept PendingHiddenLvalue = requires(const T& s) { s.pending_hidden(); };
template <typename T>
concept PendingHiddenTemporary = requires(T s) { std::move(s).pending_hidden(); };
static_assert(PendingHiddenLvalue<MtpPrefixState>);
static_assert(!PendingHiddenTemporary<MtpPrefixState>);

template <typename T>
concept SeedHiddenLvalue = requires(const T& s) { s.seed_hidden(); };
template <typename T>
concept SeedHiddenTemporary = requires(T s) { std::move(s).seed_hidden(); };
static_assert(SeedHiddenLvalue<MtpPrefixState>);
static_assert(!SeedHiddenTemporary<MtpPrefixState>);

template <typename T>
concept RecentHiddenAtLvalue =
    requires(const T& s, SessionPosition pos) { s.recent_hidden_at(pos); };
template <typename T>
concept RecentHiddenAtTemporary =
    requires(T s, SessionPosition pos) { std::move(s).recent_hidden_at(pos); };
static_assert(RecentHiddenAtLvalue<MtpPrefixState>);
static_assert(!RecentHiddenAtTemporary<MtpPrefixState>);

template <typename T>
concept DecodeRowsLvalue = requires(const T& p) { p.decode_rows(); };
template <typename T>
concept DecodeRowsTemporary = requires(T p) { std::move(p).decode_rows(); };
static_assert(DecodeRowsLvalue<MtpSyncPlan>);
static_assert(!DecodeRowsTemporary<MtpSyncPlan>);

// ---- Helpers ----------------------------------------------------------------

SessionPosition pos(std::int32_t v) {
    const auto p = SessionPosition::make(v);
    if (!p.has_value()) std::abort();
    return *p;
}

MtpHiddenWidth width_of(std::int32_t w) {
    const auto hw = MtpHiddenWidth::make(w);
    if (!hw.has_value()) std::abort();
    return *hw;
}

MtpHeadDepth depth_of(std::uint32_t d) {
    const auto hd = MtpHeadDepth::make(d);
    if (!hd.has_value()) std::abort();
    return *hd;
}

MtpRuntimeCapabilities make_caps(bool available, std::uint32_t depth, bool shares_target_memory,
                                 bool chains_at_same_position, std::int32_t target_w = 4,
                                 std::int32_t mtp_w = 4) {
    return MtpRuntimeCapabilities{
        .has_mtp_context = available,
        .is_terminal_stage = true,
        .depth = depth_of(depth),
        .shares_target_memory = shares_target_memory,
        .chains_at_same_position = chains_at_same_position,
        .target_hidden_width = width_of(target_w),
        .mtp_hidden_width = width_of(mtp_w),
        .target_input_width = width_of(target_w),
    };
}

TEST(MtpDraftTest, HiddenWidthDepthAndDraftProposalValidation) {
    const auto width_zero = MtpHiddenWidth::make(0);
    ASSERT_FALSE(width_zero.has_value());
    EXPECT_EQ(width_zero.error(), MtpDraftError::HiddenWidthMismatch);
    const auto width_neg = MtpHiddenWidth::make(-8);
    ASSERT_FALSE(width_neg.has_value());
    EXPECT_EQ(width_neg.error(), MtpDraftError::HiddenWidthMismatch);
    const auto w = MtpHiddenWidth::make(4);
    ASSERT_TRUE(w.has_value());
    EXPECT_EQ(w->as_size(), 4U);
    EXPECT_EQ(w->row_bytes(), 4U * sizeof(float));

    const auto depth_neg = MtpHeadDepth::from_i32(-1);
    ASSERT_FALSE(depth_neg.has_value());
    EXPECT_EQ(depth_neg.error(), MtpDraftError::InvalidDepthCount);
    const auto depth_huge = MtpHeadDepth::make(std::numeric_limits<std::uint32_t>::max());
    ASSERT_FALSE(depth_huge.has_value());
    EXPECT_EQ(depth_huge.error(), MtpDraftError::InvalidDepthCount);

    struct DepthStepCase {
        std::size_t step;
        std::uint32_t depth;
        std::int32_t expected;
    };
    constexpr std::array<DepthStepCase, 5> kDepthCases{{
        {0, 8, 0},
        {7, 8, 7},
        {8, 8, 0},
        {5, 1, 0},
        {5, 0, 0},
    }};
    std::ranges::for_each(kDepthCases, [](const DepthStepCase& c) {
        EXPECT_EQ(depth_of(c.depth).offset_for_step(c.step), c.expected);
    });

    const auto count_oob = MtpDraftCount::make(9);
    ASSERT_FALSE(count_oob.has_value());
    EXPECT_EQ(count_oob.error(), MtpDraftError::DraftLimitExceeded);
    EXPECT_EQ(MtpDraftCount::clamp(99).tokens(), 8U);

    const auto row_oob = MtpBatchRow::from_index(
        static_cast<std::size_t>(std::numeric_limits<std::int32_t>::max()) + 1U);
    ASSERT_FALSE(row_oob.has_value());
    EXPECT_EQ(row_oob.error(), MtpDraftError::InvalidBatchCount);
    const auto row_ok = MtpBatchRow::from_index(3U);
    ASSERT_TRUE(row_ok.has_value());
    EXPECT_EQ(row_ok->as_i32(), 3);

    const MtpDraftProposal unavail = MtpDraftProposal::unavailable();
    EXPECT_EQ(unavail.version(), 1U);
    EXPECT_FALSE(unavail.available());
    EXPECT_EQ(unavail.token_count(), 0U);
    EXPECT_THAT(unavail.tokens(), IsEmpty());

    const auto empty_prop = MtpDraftProposal::make({});
    ASSERT_FALSE(empty_prop.has_value());
    EXPECT_EQ(empty_prop.error(), MtpDraftError::EmptyProposal);
    const std::array<Token, 9> nine_tokens{};
    const auto nine_prop = MtpDraftProposal::make(nine_tokens);
    ASSERT_FALSE(nine_prop.has_value());
    EXPECT_EQ(nine_prop.error(), MtpDraftError::DraftLimitExceeded);
    const std::array<Token, 2> bad_tokens{Token{1}, Token{-1}};
    const auto bad_tok_prop = MtpDraftProposal::make(bad_tokens);
    ASSERT_FALSE(bad_tok_prop.has_value());
    EXPECT_EQ(bad_tok_prop.error(), MtpDraftError::InvalidToken);
    const std::array<Token, 3> three_tokens{Token{10}, Token{11}, Token{12}};
    const auto bad_dur_prop = MtpDraftProposal::make(three_tokens, -1);
    ASSERT_FALSE(bad_dur_prop.has_value());
    EXPECT_EQ(bad_dur_prop.error(), MtpDraftError::InvalidDuration);

    const auto bad_pending =
        MtpPendingDraft::make({.pos = pos(5), .token = Token{1}, .end_pos = pos(5)});
    ASSERT_FALSE(bad_pending.has_value());
    EXPECT_EQ(bad_pending.error(), MtpDraftError::InvalidPosition);

    const std::array<Token, 8> eight_tokens{
        Token{1}, Token{2}, Token{3}, Token{4}, Token{5}, Token{6}, Token{7}, Token{8},
    };
    const auto full = MtpDraftProposal::make(eight_tokens, 42);
    ASSERT_TRUE(full.has_value());
    EXPECT_TRUE(full->available());
    EXPECT_EQ(full->token_count(), 8U);
    EXPECT_EQ(full->proposal_compute_us(), 42);
    EXPECT_THAT(full->tokens(), ElementsAre(Token{1}, Token{2}, Token{3}, Token{4}, Token{5},
                                            Token{6}, Token{7}, Token{8}));
}

TEST(MtpDraftTest, RuntimeCapabilitiesClassifySharingAndChainingModes) {
    struct ModeCase {
        MtpRuntimeCapabilities caps;
        bool expected_avail;
        bool expected_shared;
        bool expected_chains;
        MtpChainingMode expected_mode;
    };
    const std::array<ModeCase, 5> kCases{{
        {make_caps(false, 1, false, false), false, false, false, MtpChainingMode::SingleHead},
        {make_caps(true, 1, true, false), true, true, false, MtpChainingMode::SingleHead},
        // Single-head depth ignores same-position flag and stays SingleHead.
        {make_caps(true, 1, false, true), true, false, false, MtpChainingMode::SingleHead},
        {make_caps(true, 4, false, false), true, false, true, MtpChainingMode::ChainedAdvancing},
        // Independent depth caches with same-position chaining.
        {make_caps(true, 8, false, true), true, false, true, MtpChainingMode::ChainedSamePosition},
    }};
    std::ranges::for_each(kCases, [](const ModeCase& c) {
        EXPECT_EQ(c.caps.available(), c.expected_avail);
        EXPECT_EQ(c.caps.shares_target_memory, c.expected_shared);
        EXPECT_EQ(c.caps.chains_heads(), c.expected_chains);
        EXPECT_EQ(c.caps.chaining_mode(), c.expected_mode);
    });
}

TEST(MtpDraftTest, PrefixStateRecentRowsTrimAndMoveSafety) {
    auto state_res = MtpPrefixState::make(width_of(2), pos(0));
    ASSERT_TRUE(state_res.has_value());
    MtpPrefixState state = std::move(*state_res);
    EXPECT_TRUE(state.prefix_valid());
    EXPECT_FALSE(state.has_pending_hidden());
    EXPECT_THAT(state.pending_hidden(), IsEmpty());
    EXPECT_EQ(state.seed_hidden().size(), 2U);

    // Non-zero initial position starts unprimed (`prefix_valid == false`).
    auto non_zero = MtpPrefixState::make(width_of(2), pos(5));
    ASSERT_TRUE(non_zero.has_value());
    EXPECT_FALSE(non_zero->prefix_valid());

    const std::array<float, 3> bad_row{1.0F, 2.0F, 3.0F};
    const auto bad_pending_set = state.set_pending_hidden(bad_row);
    ASSERT_FALSE(bad_pending_set.has_value());
    EXPECT_EQ(bad_pending_set.error(), MtpDraftError::InvalidHiddenRowLength);

    // Record 20 rows starting at pos(10): only the last 16 [14, 30) are retained.
    const auto first_row = state.begin_remember_recent_hidden(pos(10), 20U);
    ASSERT_TRUE(first_row.has_value());
    EXPECT_EQ(*first_row, 4U);
    std::ranges::for_each(std::views::iota(*first_row, std::size_t{20}), [&](std::size_t r) {
        const std::array<float, 2> row{static_cast<float>(r), static_cast<float>(r * 10U)};
        ASSERT_TRUE(state.append_recent_hidden_row(row).has_value());
    });
    EXPECT_EQ(state.recent_hidden_start(), pos(14));
    EXPECT_EQ(state.recent_hidden_rows(), 16U);
    EXPECT_FALSE(state.recent_hidden_at(pos(13)).has_value());
    EXPECT_FALSE(state.recent_hidden_at(pos(30)).has_value());
    const auto row_18 = state.recent_hidden_at(pos(18));
    ASSERT_TRUE(row_18.has_value());
    EXPECT_THAT(*row_18, ElementsAre(8.0F, 80.0F));

    state.complete_sync(pos(30), true);
    ASSERT_TRUE(state.set_pending_hidden(std::array<float, 2>{99.0F, 99.0F}).has_value());

    // Trim back to 19: keeps prefix [0, 19) and promotes pos(18) row as pending seed.
    const MtpRuntimeCapabilities single_independent = make_caps(true, 1, false, false);
    EXPECT_EQ(state.apply_trim(pos(19), single_independent), MtpTrimDecision::KeepPrefix);
    EXPECT_TRUE(state.prefix_valid());
    EXPECT_TRUE(state.has_pending_hidden());
    EXPECT_EQ(state.next_pos(), pos(19));
    EXPECT_EQ(state.recent_hidden_rows(), 5U);
    EXPECT_THAT(state.pending_hidden(), ElementsAre(8.0F, 80.0F));

    // Trim when sharing target memory clears everything even for single-head depth.
    EXPECT_EQ(state.apply_trim(pos(18), make_caps(true, 1, true, false)),
              MtpTrimDecision::ClearAll);
    EXPECT_FALSE(state.prefix_valid());

    // Trim when chained head clears everything.
    MtpPrefixState moved{std::move(state)};
    EXPECT_FALSE(state.prefix_valid());
    EXPECT_FALSE(state.has_pending_hidden());
    EXPECT_EQ(state.recent_hidden_rows(), 0U);

    EXPECT_EQ(moved.apply_trim(pos(16), make_caps(true, 4, false, false)),
              MtpTrimDecision::ClearAll);
    EXPECT_FALSE(moved.prefix_valid());
    EXPECT_FALSE(moved.has_pending_hidden());
    EXPECT_EQ(moved.next_pos(), pos(16));
}

TEST(MtpDraftTest, SyncPlanHandlesPrimingPendingDraftsAndChainedModes) {
    const std::array<Token, 4> tokens{Token{10}, Token{11}, Token{12}, Token{13}};

    // Unprimed non-zero prefix captures last row without decoding sidecar.
    const auto prime = MtpSyncPlan::make(MtpSyncSpec{
        .capabilities = make_caps(true, 1, false, false),
        .token_start = pos(4),
        .token_ids = tokens,
        .token_count = tokens.size(),
        .prefix_valid = false,
        .has_pending_hidden = false,
        .next_pos = pos(4),
    });
    ASSERT_TRUE(prime.has_value());
    EXPECT_EQ(prime->action(), MtpSyncAction::PrimePendingHidden);
    ASSERT_TRUE(prime->capture_last_row().has_value());
    EXPECT_EQ(prime->capture_last_row()->as_i32(), 3);
    EXPECT_EQ(prime->result_next_pos(), pos(8));
    EXPECT_FALSE(prime->should_decode_sidecar());

    // Single-head with matching pending draft at pos(4) and end_pos(7): keeps row 0, prunes [5,
    // 7), and decodes only indices [1, 4).
    const auto pending =
        MtpPendingDraft::make({.pos = pos(4), .token = Token{10}, .end_pos = pos(7)});
    ASSERT_TRUE(pending.has_value());
    const auto accepted_sync = MtpSyncPlan::make(MtpSyncSpec{
        .capabilities = make_caps(true, 1, false, false),
        .token_start = pos(4),
        .token_ids = tokens,
        .token_count = tokens.size(),
        .prefix_valid = true,
        .has_pending_hidden = true,
        .next_pos = pos(4),
        .pending_draft = *pending,
    });
    ASSERT_TRUE(accepted_sync.has_value());
    EXPECT_EQ(accepted_sync->action(), MtpSyncAction::SyncSidecar);
    EXPECT_EQ(accepted_sync->pending_disposition(),
              MtpPendingDraftDisposition::KeepAcceptedFirstPruneTail);
    EXPECT_TRUE(accepted_sync->should_prune_memory());
    EXPECT_EQ(accepted_sync->prune_from_pos(), pos(5));
    EXPECT_EQ(accepted_sync->decode_start_pos(), pos(5));
    ASSERT_EQ(accepted_sync->decode_rows().size(), 3U);
    EXPECT_EQ(accepted_sync->decode_rows()[0].src_index, 1U);
    EXPECT_FALSE(accepted_sync->decode_rows()[0].uses_pending_hidden());
    ASSERT_TRUE(accepted_sync->decode_rows()[0].target_hidden_row.has_value());
    EXPECT_EQ(accepted_sync->decode_rows()[0].target_hidden_row->as_i32(), 0);

    // Same-position chained mode requests logits only on last row and runs all depth heads.
    const auto same_pos_sync = MtpSyncPlan::make(MtpSyncSpec{
        .capabilities = make_caps(true, 8, false, true),
        .token_start = pos(0),
        .token_ids = tokens,
        .token_count = tokens.size(),
        .prefix_valid = true,
        .has_pending_hidden = false,
        .next_pos = pos(0),
        .pending_draft = *pending,
    });
    ASSERT_TRUE(same_pos_sync.has_value());
    EXPECT_EQ(same_pos_sync->chaining_mode(), MtpChainingMode::ChainedSamePosition);
    EXPECT_EQ(same_pos_sync->pending_disposition(), MtpPendingDraftDisposition::PruneFullWindow);
    EXPECT_EQ(same_pos_sync->sync_depth_count(), 8U);
    ASSERT_EQ(same_pos_sync->decode_rows().size(), 4U);
    EXPECT_TRUE(same_pos_sync->decode_rows()[0].uses_pending_hidden());
    EXPECT_FALSE(same_pos_sync->decode_rows()[0].target_hidden_row.has_value());
    EXPECT_FALSE(same_pos_sync->decode_rows()[0].request_logits);
    EXPECT_TRUE(same_pos_sync->decode_rows()[3].request_logits);

    // Sharing target memory skips sidecar decode rows.
    const auto shared_sync = MtpSyncPlan::make(MtpSyncSpec{
        .capabilities = make_caps(true, 1, true, false),
        .token_start = pos(0),
        .token_ids = tokens,
        .token_count = tokens.size(),
        .prefix_valid = true,
        .has_pending_hidden = false,
        .next_pos = pos(0),
    });
    ASSERT_TRUE(shared_sync.has_value());
    EXPECT_FALSE(shared_sync->should_decode_sidecar());

    // Any forward discontinuity (token_start > next_pos) must prune stale sidecar memory
    // from position 0 and re-prime from the current batch instead of decoding across a gap.
    const auto gap_from_zero = MtpSyncPlan::make(MtpSyncSpec{
        .capabilities = make_caps(true, 1, false, false),
        .token_start = pos(32),
        .token_ids = tokens,
        .token_count = tokens.size(),
        .prefix_valid = true,
        .has_pending_hidden = false,
        .next_pos = pos(0),
    });
    ASSERT_TRUE(gap_from_zero.has_value());
    EXPECT_EQ(gap_from_zero->action(), MtpSyncAction::PrimePendingHidden);
    EXPECT_TRUE(gap_from_zero->should_prune_memory());
    EXPECT_EQ(gap_from_zero->prune_from_pos(), pos(0));
    EXPECT_EQ(gap_from_zero->result_next_pos(), pos(36));

    const auto gap_with_pending = MtpSyncPlan::make(MtpSyncSpec{
        .capabilities = make_caps(true, 1, false, false),
        .token_start = pos(32),
        .token_ids = tokens,
        .token_count = tokens.size(),
        .prefix_valid = true,
        .has_pending_hidden = true,
        .next_pos = pos(5),
    });
    ASSERT_TRUE(gap_with_pending.has_value());
    EXPECT_EQ(gap_with_pending->action(), MtpSyncAction::PrimePendingHidden);
    EXPECT_TRUE(gap_with_pending->should_prune_memory());
    EXPECT_EQ(gap_with_pending->prune_from_pos(), pos(0));
    EXPECT_EQ(gap_with_pending->result_next_pos(), pos(36));
}

TEST(MtpDraftTest, ProposePlanAndActivationInputEmbeddingLookup) {
    const auto chained = MtpProposePlan::make(MtpProposeSpec{
        .capabilities = make_caps(true, 4, false, false),
        .prefix_valid = true,
        .has_pending_hidden = true,
        .pending_hidden_size = 4U,
        .predicted_token = Token{7},
        .max_draft_tokens = 8U,
        .resume_pos = pos(10),
    });
    ASSERT_TRUE(chained.has_value());
    EXPECT_EQ(chained->mode(), MtpProposeMode::ChainedPrefixRows);
    EXPECT_EQ(chained->draft_limit().tokens(), 4U);
    EXPECT_TRUE(chained->should_advance_pos());

    const auto after_row = MtpProposePlan::make_after_row(MtpProposeAfterRowSpec{
        .base =
            MtpProposeSpec{
                .capabilities = make_caps(true, 1, false, false),
                .prefix_valid = true,
                .has_pending_hidden = true,
                .pending_hidden_size = 4U,
                .predicted_token = Token{7},
                .max_draft_tokens = 6U,
                .resume_pos = pos(14),
            },
        .token_start = pos(10),
        .anchor_row = 1U,
        .verified_end = pos(14),
    });
    ASSERT_TRUE(after_row.has_value());
    EXPECT_EQ(after_row->mode(), MtpProposeMode::SingleRowIterative);
    EXPECT_EQ(after_row->resume_pos(), pos(12));
    EXPECT_TRUE(after_row->needs_trim_before_propose());

    const auto after_row_skip = MtpProposePlan::make_after_row(MtpProposeAfterRowSpec{
        .base =
            MtpProposeSpec{
                .capabilities = make_caps(true, 1, false, false),
                .prefix_valid = true,
                .has_pending_hidden = true,
                .pending_hidden_size = 4U,
                .predicted_token = Token{7},
                .max_draft_tokens = 6U,
                .resume_pos = pos(14),
            },
        .token_start = pos(10),
        .anchor_row = 4U,
        .verified_end = pos(14),
    });
    ASSERT_TRUE(after_row_skip.has_value());
    EXPECT_EQ(after_row_skip->mode(), MtpProposeMode::Skip);

    // Activation input embedding lookup.
    const auto id = skippy::mtp_input_embedding_identity();
    const auto f32 = ActivationBlockSpec::make(0U, 1U, sizeof(float));
    const auto rank2 = ActivationPartRank::make(2U);
    ASSERT_TRUE(id.has_value() && f32.has_value() && rank2.has_value());
    const auto axis1 = TokenAxis::make(1, *rank2);
    ASSERT_TRUE(axis1.has_value());

    const ActivationPartDescriptor part{
        .identity = *id,
        .block_spec = *f32,
        .rank = *rank2,
        .token_axis = *axis1,
        .optional = true,
        .dimensions = {4, 3, 1, 1},
        .byte_strides = {sizeof(float), 4U * sizeof(float), 0U, 0U},
        .payload_offset = 16U,
        .payload_bytes = 4U * 3U * sizeof(float),
    };
    const ActivationFrameDescriptor frame = ActivationFrameDescriptor::from_spec({
        .token_count = 3U,
        .parts = {part},
        .payload_bytes = 16U + 4U * 3U * sizeof(float),
    });
    const std::vector<std::byte> payload(16U + 4U * 3U * sizeof(float), std::byte{0x2A});
    const auto slice = skippy::find_mtp_input_embedding_slice(frame, payload, 3U);
    ASSERT_TRUE(slice.has_value());
    EXPECT_EQ(slice->size(), 4U * 3U * sizeof(float));
    EXPECT_FALSE(skippy::find_mtp_input_embedding_slice(frame, payload, 2U).has_value());
    EXPECT_FALSE(skippy::find_mtp_input_embedding_slice(frame, std::span{payload}.first(32U), 3U)
                     .has_value());
}

RC_GTEST_PROP(MtpDraftProperty, PrefixTrimAndSyncPlanHoldBounds, ()) {
    const auto width_val = *rc::gen::inRange<std::int32_t>(1, 16);
    const auto start_val = *rc::gen::inRange<std::int32_t>(0, 100);
    const auto count_val = *rc::gen::inRange<std::size_t>(1, 24);
    const auto depth_val = *rc::gen::inRange<std::uint32_t>(1, 9);
    const bool shares_target_memory = *rc::gen::arbitrary<bool>();
    const bool chains_at_same_position = *rc::gen::arbitrary<bool>();

    auto state_res = MtpPrefixState::make(width_of(width_val), pos(start_val));
    RC_ASSERT(state_res.has_value());
    MtpPrefixState state = std::move(*state_res);

    const auto first_row = state.begin_remember_recent_hidden(pos(start_val), count_val);
    RC_ASSERT(first_row.has_value());
    std::ranges::for_each(std::views::iota(*first_row, count_val), [&](std::size_t) {
        const std::vector<float> row(static_cast<std::size_t>(width_val), 1.0F);
        RC_ASSERT(state.append_recent_hidden_row(row).has_value());
    });
    RC_ASSERT(state.recent_hidden_rows() <= MtpPrefixState::kMaxRecentHiddenRows);
    state.complete_sync(pos(start_val + static_cast<std::int32_t>(count_val)), true);

    const std::vector<Token> toks(count_val, Token{5});
    const auto plan = MtpSyncPlan::make(MtpSyncSpec{
        .capabilities = make_caps(true, depth_val, shares_target_memory, chains_at_same_position,
                                  width_val, width_val),
        .token_start = pos(start_val),
        .token_ids = toks,
        .token_count = count_val,
        .prefix_valid = true,
        .has_pending_hidden = true,
        .next_pos = pos(start_val),
    });
    RC_ASSERT(plan.has_value());
    if (shares_target_memory) {
        RC_ASSERT(!plan->should_decode_sidecar());
        RC_ASSERT(plan->result_next_pos() == pos(start_val));
    } else {
        RC_ASSERT(plan->result_next_pos() == pos(start_val + static_cast<std::int32_t>(count_val)));
    }
}

} // namespace
