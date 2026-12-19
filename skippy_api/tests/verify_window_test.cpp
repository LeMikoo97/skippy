#include "verify_window.h"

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

using skippy::retire_verify_checkpoint_exact;
using skippy::SessionPosition;
using skippy::Token;
using skippy::VerifyActivationInput;
using skippy::VerifyCheckpoint;
using skippy::VerifyRollbackCounters;
using skippy::VerifyRollbackEligibility;
using skippy::VerifyTrimRequest;
using skippy::VerifyWindowBounds;
using skippy::VerifyWindowError;
using skippy::VerifyWindowMode;
using skippy::VerifyWindowPlan;
using skippy::VerifyWindowSpec;
using skippy::VerifyWindowTracker;
using ::testing::ElementsAre;
using ::testing::IsEmpty;

static_assert(!std::is_default_constructible_v<VerifyWindowBounds>);
static_assert(!std::is_constructible_v<VerifyWindowBounds, VerifyWindowSpec>);
static_assert(!std::is_constructible_v<VerifyWindowBounds, SessionPosition, std::size_t>);
static_assert(std::is_trivially_copyable_v<VerifyWindowBounds>);
static_assert(std::is_trivially_copyable_v<VerifyRollbackEligibility>);

static_assert(std::is_nothrow_default_constructible_v<VerifyCheckpoint>);
static_assert(!std::is_copy_constructible_v<VerifyCheckpoint>);
static_assert(!std::is_copy_assignable_v<VerifyCheckpoint>);
static_assert(std::is_nothrow_move_constructible_v<VerifyCheckpoint>);
static_assert(std::is_nothrow_move_assignable_v<VerifyCheckpoint>);
static_assert(std::is_nothrow_destructible_v<VerifyCheckpoint>);

static_assert(std::is_nothrow_default_constructible_v<VerifyWindowTracker>);
static_assert(!std::is_copy_constructible_v<VerifyWindowTracker>);
static_assert(!std::is_copy_assignable_v<VerifyWindowTracker>);
static_assert(std::is_nothrow_move_constructible_v<VerifyWindowTracker>);
static_assert(std::is_nothrow_move_assignable_v<VerifyWindowTracker>);
static_assert(std::is_nothrow_destructible_v<VerifyWindowTracker>);

template <typename T>
concept StateOfLvalue = requires(const T& cp) { cp.state(); };
template <typename T>
concept StateOfTemporary = requires(T cp) { std::move(cp).state(); };
template <typename T>
concept TokenIdsOfLvalue = requires(const T& cp) { cp.token_ids(); };
template <typename T>
concept TokenIdsOfTemporary = requires(T cp) { std::move(cp).token_ids(); };
template <typename T>
concept InputPayloadOfLvalue = requires(const T& cp) { cp.input_payload(); };
template <typename T>
concept InputPayloadOfTemporary = requires(T cp) { std::move(cp).input_payload(); };
template <typename T>
concept FindRestoreOfLvalue =
    requires(const T& tr, SessionPosition target) { tr.find_restore_checkpoint(target); };
template <typename T>
concept FindRestoreOfTemporary =
    requires(T tr, SessionPosition target) { std::move(tr).find_restore_checkpoint(target); };

static_assert(StateOfLvalue<VerifyCheckpoint>);
static_assert(!StateOfTemporary<VerifyCheckpoint>);
static_assert(TokenIdsOfLvalue<VerifyCheckpoint>);
static_assert(!TokenIdsOfTemporary<VerifyCheckpoint>);
static_assert(InputPayloadOfLvalue<VerifyCheckpoint>);
static_assert(!InputPayloadOfTemporary<VerifyCheckpoint>);
static_assert(FindRestoreOfLvalue<VerifyWindowTracker>);
static_assert(!FindRestoreOfTemporary<VerifyWindowTracker>);

SessionPosition pos(std::int32_t value) {
    const auto made = SessionPosition::make(value);
    if (!made.has_value()) std::abort();
    return *made;
}

VerifyWindowBounds make_bounds(std::int32_t start, std::size_t count) {
    const auto bounds = VerifyWindowBounds::make({.token_start = pos(start), .token_count = count});
    if (!bounds.has_value()) std::abort();
    return *bounds;
}

VerifyCheckpoint make_checkpoint(std::int32_t start, std::span<const Token> tokens,
                                 std::size_t state_bytes = 64) {
    VerifyCheckpoint cp;
    cp.record_inputs(make_bounds(start, tokens.size()), tokens);
    const std::span<std::byte> buf = cp.resize_state(state_bytes);
    std::ranges::fill(buf, std::byte{0x5A});
    return cp;
}

TEST(VerifyWindowBoundsTest, RejectsEmptyAndOverflowAndComputesEnd) {
    const auto empty = VerifyWindowBounds::make({.token_start = pos(0), .token_count = 0});
    ASSERT_FALSE(empty.has_value());
    EXPECT_EQ(empty.error(), VerifyWindowError::EmptyWindow);

    constexpr std::int32_t kMaxI32 = std::numeric_limits<std::int32_t>::max();
    const auto overflow = VerifyWindowBounds::make({.token_start = pos(kMaxI32), .token_count = 1});
    ASSERT_FALSE(overflow.has_value());
    EXPECT_EQ(overflow.error(), VerifyWindowError::PositionOverflow);

    const auto huge_count = VerifyWindowBounds::make(
        {.token_start = pos(1), .token_count = std::numeric_limits<std::size_t>::max()});
    ASSERT_FALSE(huge_count.has_value());
    EXPECT_EQ(huge_count.error(), VerifyWindowError::PositionOverflow);

    const auto exact_max =
        VerifyWindowBounds::make({.token_start = pos(kMaxI32 - 4), .token_count = 4});
    ASSERT_TRUE(exact_max.has_value());
    EXPECT_EQ(exact_max->token_start(), pos(kMaxI32 - 4));
    EXPECT_EQ(exact_max->token_count(), 4U);
    EXPECT_EQ(exact_max->token_end(), pos(kMaxI32));
}

TEST(VerifyRollbackEligibilityTest, TableDrivenInPlaceEligibilityRules) {
    struct Case {
        VerifyRollbackEligibility elig;
        std::size_t token_count;
        bool expected;
    };
    constexpr std::array<Case, 7> kCases{{
        {{.is_hybrid_iswa = true, .arch_supports_rollback = true, .n_rs_seq = 8}, 4, false},
        {{.is_hybrid_iswa = false, .arch_supports_rollback = false, .n_rs_seq = 8}, 4, false},
        {{.is_hybrid_iswa = false, .arch_supports_rollback = true, .n_rs_seq = 0}, 4, false},
        {{.is_hybrid_iswa = false, .arch_supports_rollback = true, .n_rs_seq = 8}, 0, false},
        {{.is_hybrid_iswa = false, .arch_supports_rollback = true, .n_rs_seq = 8}, 9, false},
        {{.is_hybrid_iswa = false, .arch_supports_rollback = true, .n_rs_seq = 8}, 8, true},
        {{.is_hybrid_iswa = false, .arch_supports_rollback = true, .n_rs_seq = 8}, 1, true},
    }};
    std::ranges::for_each(kCases, [](const Case& c) {
        EXPECT_EQ(c.elig.allows_in_place(c.token_count), c.expected);
    });
}

TEST(VerifyWindowTrackerTest, QuiescentInPlaceRetiresToInPlaceCountOne) {
    VerifyWindowTracker tracker;
    const VerifyRollbackEligibility elig{
        .is_hybrid_iswa = false,
        .arch_supports_rollback = true,
        .n_rs_seq = 8,
    };
    const std::array<Token, 5> window_tokens{Token{10}, Token{11}, Token{12}, Token{13}, Token{14}};
    const VerifyWindowBounds bounds = make_bounds(6, window_tokens.size());

    const auto plan = tracker.begin_window(pos(6), bounds, elig);
    ASSERT_TRUE(plan.has_value());
    EXPECT_EQ(plan->mode, VerifyWindowMode::InPlace);
    EXPECT_FALSE(plan->settle_inplace_window.has_value());

    tracker.record_inplace(bounds, window_tokens);
    EXPECT_TRUE(tracker.has_inplace_window());
    EXPECT_EQ(tracker.inplace_bounds(), bounds);
    EXPECT_EQ(tracker.counters(), (VerifyRollbackCounters{0, 0}));
    EXPECT_TRUE(tracker.should_settle_inplace(pos(11)));
    EXPECT_FALSE(tracker.should_settle_inplace(pos(6)));

    ASSERT_TRUE(tracker.retire_exact(bounds, elig).has_value());
    EXPECT_FALSE(tracker.has_inplace_window());
    EXPECT_EQ(tracker.counters(), (VerifyRollbackCounters{1, 0}));
}

TEST(VerifyWindowTrackerTest, PipelinedSettleTransitionsInPlaceToCheckpointedOffsetOne) {
    VerifyWindowTracker tracker;
    const VerifyRollbackEligibility elig{
        .is_hybrid_iswa = false,
        .arch_supports_rollback = true,
        .n_rs_seq = 8,
    };
    const std::array<Token, 5> w1_tokens{Token{1}, Token{2}, Token{3}, Token{4}, Token{5}};
    const std::array<Token, 5> w2_tokens{Token{6}, Token{7}, Token{8}, Token{9}, Token{10}};
    const std::array<std::byte, 2> act_desc{std::byte{0xAA}, std::byte{0xBB}};
    const std::array<std::byte, 4> act_payload{std::byte{0x11}, std::byte{0x22}, std::byte{0x33},
                                               std::byte{0x44}};
    const VerifyWindowBounds b1 = make_bounds(6, 5);
    const VerifyWindowBounds b2 = make_bounds(11, 5);

    const auto plan1 = tracker.begin_window(pos(6), b1, elig);
    ASSERT_TRUE(plan1.has_value());
    EXPECT_EQ(plan1->mode, VerifyWindowMode::InPlace);
    tracker.record_inplace(b1, w1_tokens,
                           VerifyActivationInput{
                               .present = true,
                               .desc_bytes = act_desc,
                               .payload = act_payload,
                           });

    // Second window starts after window 1 decoded to position 11.
    const auto plan2 = tracker.begin_window(pos(11), b2, elig);
    ASSERT_TRUE(plan2.has_value());
    EXPECT_EQ(plan2->mode, VerifyWindowMode::Checkpointed);
    EXPECT_EQ(plan2->settle_inplace_window, b1);

    // Settling without snapshot bytes fails closed.
    VerifyCheckpoint empty_settled = tracker.acquire_checkpoint();
    const auto missing_snap = tracker.settle_inplace_to_checkpoint(std::move(empty_settled));
    ASSERT_FALSE(missing_snap.has_value());
    EXPECT_EQ(missing_snap.error(), VerifyWindowError::MissingSnapshot);
    EXPECT_TRUE(tracker.has_inplace_window());

    VerifyCheckpoint settled = tracker.acquire_checkpoint();
    const std::array<std::byte, 16> state_bytes{std::byte{7}};
    settled.assign_state(state_bytes);
    ASSERT_TRUE(tracker.settle_inplace_to_checkpoint(std::move(settled)).has_value());

    EXPECT_FALSE(tracker.has_inplace_window());
    EXPECT_EQ(tracker.active_checkpoint_count(), 1U);
    EXPECT_EQ(tracker.counters(), (VerifyRollbackCounters{0, 1}));

    // Push window 2 checkpoint:
    ASSERT_TRUE(tracker.push_checkpoint(make_checkpoint(11, w2_tokens)).has_value());
    EXPECT_EQ(tracker.active_checkpoint_count(), 2U);
    EXPECT_EQ(tracker.counters(), (VerifyRollbackCounters{0, 2}));

    // Settled window 1 starts restoring at token_start + state_offset == 7, not 6.
    EXPECT_FALSE(tracker.find_restore_checkpoint(pos(6)).has_value());
    const auto found1 = tracker.find_restore_checkpoint(pos(7));
    ASSERT_TRUE(found1.has_value());
    const VerifyCheckpoint& cp1 = found1->get();
    EXPECT_EQ(cp1.bounds(), b1);
    EXPECT_EQ(cp1.state_offset(), 1U);
    EXPECT_TRUE(cp1.has_activation_input());
    EXPECT_THAT(cp1.input_desc_bytes(), ElementsAre(std::byte{0xAA}, std::byte{0xBB}));
    EXPECT_THAT(cp1.input_payload(),
                ElementsAre(std::byte{0x11}, std::byte{0x22}, std::byte{0x33}, std::byte{0x44}));

    // Replay tokens at pos(9) skips row 0 (state_offset=1) and returns rows [1, 3): tokens {2, 3}.
    const auto replay = cp1.replay_tokens(pos(9));
    ASSERT_TRUE(replay.has_value());
    EXPECT_THAT(*replay, ElementsAre(Token{2}, Token{3}));

    const auto rollback_past_start = cp1.replay_tokens(pos(6));
    ASSERT_FALSE(rollback_past_start.has_value());
    EXPECT_EQ(rollback_past_start.error(), VerifyWindowError::RollbackPastStart);

    const auto found2 = tracker.find_restore_checkpoint(pos(11));
    ASSERT_TRUE(found2.has_value());
    EXPECT_EQ(found2->get().bounds(), b2);
    EXPECT_EQ(found2->get().state_offset(), 0U);
}

TEST(VerifyWindowTrackerTest, NeverDecodedAndSingleTokenInPlaceEdgeCases) {
    VerifyWindowTracker tracker;
    const VerifyRollbackEligibility elig{
        .is_hybrid_iswa = false,
        .arch_supports_rollback = true,
        .n_rs_seq = 8,
    };
    const std::array<Token, 4> four_tokens{Token{1}, Token{2}, Token{3}, Token{4}};
    const std::array<Token, 1> one_token{Token{9}};

    // Window 1 never decoded (current_pos == token_start == 6): drops silently, stays quiescent.
    tracker.record_inplace(make_bounds(6, 4), four_tokens);
    const auto plan_after_unrun = tracker.begin_window(pos(6), make_bounds(6, 4), elig);
    ASSERT_TRUE(plan_after_unrun.has_value());
    EXPECT_EQ(plan_after_unrun->mode, VerifyWindowMode::InPlace);
    EXPECT_FALSE(plan_after_unrun->settle_inplace_window.has_value());
    EXPECT_FALSE(tracker.has_inplace_window());
    EXPECT_EQ(tracker.counters(), (VerifyRollbackCounters{0, 0}));

    // Single-token window decoded (token_count == 1): resolves in-place on next begin_window.
    tracker.record_inplace(make_bounds(6, 1), one_token);
    EXPECT_FALSE(tracker.should_settle_inplace(pos(7)));
    const auto plan_after_one = tracker.begin_window(pos(7), make_bounds(7, 4), elig);
    ASSERT_TRUE(plan_after_one.has_value());
    EXPECT_EQ(plan_after_one->mode, VerifyWindowMode::Checkpointed);
    EXPECT_FALSE(plan_after_one->settle_inplace_window.has_value());
    EXPECT_FALSE(tracker.has_inplace_window());
    EXPECT_EQ(tracker.counters(), (VerifyRollbackCounters{1, 0}));
}

TEST(VerifyWindowTrackerTest, TrimPastInPlaceFirstRowRejectedAndValidTrimCounted) {
    VerifyWindowTracker tracker;
    const std::array<Token, 4> tokens{Token{1}, Token{2}, Token{3}, Token{4}};
    const VerifyWindowBounds b = make_bounds(10, 4);
    tracker.record_inplace(b, tokens);

    const auto trim_to_start = tracker.can_trim_to({.current_pos = pos(14), .target = pos(10)});
    ASSERT_FALSE(trim_to_start.has_value());
    EXPECT_EQ(trim_to_start.error(), VerifyWindowError::TrimPastInPlaceAnchor);

    const auto trim_before_start = tracker.can_trim_to({.current_pos = pos(14), .target = pos(5)});
    ASSERT_FALSE(trim_before_start.has_value());
    EXPECT_EQ(trim_before_start.error(), VerifyWindowError::TrimPastInPlaceAnchor);

    const auto trim_past_end = tracker.can_trim_to({.current_pos = pos(14), .target = pos(15)});
    ASSERT_FALSE(trim_past_end.has_value());
    EXPECT_EQ(trim_past_end.error(), VerifyWindowError::PositionOverflow);

    EXPECT_TRUE(tracker.can_trim_to({.current_pos = pos(14), .target = pos(11)}).has_value());
    EXPECT_TRUE(tracker.can_trim_to({.current_pos = pos(14), .target = pos(14)}).has_value());

    tracker.resolve_trim(pos(14));
    EXPECT_FALSE(tracker.has_inplace_window());
    EXPECT_EQ(tracker.counters(), (VerifyRollbackCounters{1, 0}));
}

TEST(VerifyWindowTrackerTest, DepthCap64AndRetireSemantics) {
    VerifyWindowTracker tracker;
    const std::array<Token, 2> two_tokens{Token{1}, Token{2}};
    const VerifyRollbackEligibility in_place_elig{
        .is_hybrid_iswa = false,
        .arch_supports_rollback = true,
        .n_rs_seq = 4,
    };
    const VerifyRollbackEligibility checkpoint_only_elig{
        .is_hybrid_iswa = true,
        .arch_supports_rollback = true,
        .n_rs_seq = 4,
    };

    const auto indices =
        std::views::iota(std::size_t{0}, VerifyWindowTracker::kMaxActiveCheckpoints);
    std::ranges::for_each(indices, [&](std::size_t i) {
        const auto start = static_cast<std::int32_t>(i * 2);
        ASSERT_TRUE(tracker.push_checkpoint(make_checkpoint(start, two_tokens)).has_value());
    });
    EXPECT_EQ(tracker.active_checkpoint_count(), 64U);
    EXPECT_EQ(tracker.counters(), (VerifyRollbackCounters{0, 64}));

    const auto over = tracker.push_checkpoint(make_checkpoint(128, two_tokens));
    ASSERT_FALSE(over.has_value());
    EXPECT_EQ(over.error(), VerifyWindowError::DepthExceeded);
    EXPECT_EQ(tracker.active_checkpoint_count(), 64U);
    EXPECT_EQ(tracker.pooled_checkpoint_count(), 1U);

    const auto plan_over = tracker.begin_window(pos(128), make_bounds(128, 2), in_place_elig);
    ASSERT_FALSE(plan_over.has_value());
    EXPECT_EQ(plan_over.error(), VerifyWindowError::DepthExceeded);

    // Retiring an un-checkpointed window succeeds iff in-place eligible.
    EXPECT_TRUE(tracker.retire_exact(make_bounds(500, 2), in_place_elig).has_value());
    const auto missing_retire = tracker.retire_exact(make_bounds(500, 2), checkpoint_only_elig);
    ASSERT_FALSE(missing_retire.has_value());
    EXPECT_EQ(missing_retire.error(), VerifyWindowError::CheckpointNotFound);

    // Retiring a real checkpoint removes it and recycles to pool.
    ASSERT_TRUE(tracker.retire_exact(make_bounds(0, 2), checkpoint_only_elig).has_value());
    EXPECT_EQ(tracker.active_checkpoint_count(), 63U);
    EXPECT_EQ(tracker.pooled_checkpoint_count(), 2U);
}

TEST(VerifyWindowTrackerTest, PoolCapTwoAndBufferReusePreservesCapacityUnderMove) {
    VerifyWindowTracker tracker;
    const std::array<Token, 4> tokens{Token{1}, Token{2}, Token{3}, Token{4}};

    ASSERT_TRUE(tracker.push_checkpoint(make_checkpoint(0, tokens, 256)).has_value());
    ASSERT_TRUE(tracker.push_checkpoint(make_checkpoint(4, tokens, 512)).has_value());
    ASSERT_TRUE(tracker.push_checkpoint(make_checkpoint(8, tokens, 1024)).has_value());
    EXPECT_EQ(tracker.active_checkpoint_count(), 3U);

    tracker.clear();
    EXPECT_EQ(tracker.active_checkpoint_count(), 0U);
    EXPECT_EQ(tracker.pooled_checkpoint_count(), VerifyWindowTracker::kMaxPooledCheckpoints);

    VerifyCheckpoint reused = tracker.acquire_checkpoint();
    EXPECT_EQ(tracker.pooled_checkpoint_count(), 1U);
    EXPECT_FALSE(reused.valid());
    EXPECT_THAT(reused.state(), IsEmpty());
    EXPECT_THAT(reused.token_ids(), IsEmpty());
    EXPECT_GE(reused.state_capacity(), 512U);

    // Writing into reused buffer avoids reallocation when within recycled capacity.
    const std::array<std::byte, 128> small_state{};
    const auto span_before = reused.resize_state(small_state.size());
    EXPECT_EQ(span_before.size(), 128U);
    reused.record_inputs(make_bounds(12, 4), tokens);
    EXPECT_TRUE(reused.valid());

    // Move tracker & checkpoint leave moved-from objects reset and clean.
    VerifyWindowTracker moved_tracker{std::move(tracker)};
    EXPECT_EQ(tracker.pooled_checkpoint_count(), 0U);
    EXPECT_EQ(tracker.active_checkpoint_count(), 0U);
    EXPECT_EQ(moved_tracker.pooled_checkpoint_count(), 1U);

    VerifyCheckpoint moved_cp{std::move(reused)};
    EXPECT_FALSE(reused.valid());
    EXPECT_THAT(reused.state(), IsEmpty());
    EXPECT_THAT(reused.token_ids(), IsEmpty());
    EXPECT_TRUE(moved_cp.valid());
    EXPECT_EQ(moved_cp.state().size(), 128U);
}

RC_GTEST_PROP(VerifyWindowProperty, TrackerMatchesReferenceCountersAndInvariants, ()) {
    VerifyWindowTracker tracker;
    const std::uint32_t n_rs_seq = *rc::gen::inRange<std::uint32_t>(0, 6);
    const bool is_iswa = *rc::gen::arbitrary<bool>();
    const VerifyRollbackEligibility elig{
        .is_hybrid_iswa = is_iswa,
        .arch_supports_rollback = true,
        .n_rs_seq = n_rs_seq,
    };

    std::int32_t current_pos = 0;
    VerifyRollbackCounters prev_counters{};
    const std::size_t steps = *rc::gen::inRange<std::size_t>(1, 24);
    const auto step_indices = std::views::iota(std::size_t{0}, steps);
    std::ranges::for_each(step_indices, [&](std::size_t) {
        const auto count = *rc::gen::inRange<std::size_t>(1, 6);
        const VerifyWindowBounds b = make_bounds(current_pos, count);
        const std::vector<Token> toks(count, Token{1});
        const auto plan = tracker.begin_window(pos(current_pos), b, elig);
        if (!plan.has_value()) {
            RC_ASSERT(plan.error() == VerifyWindowError::DepthExceeded);
            tracker.clear();
        } else {
            if (plan->settle_inplace_window.has_value()) {
                auto settled = tracker.acquire_checkpoint();
                settled.assign_state(std::array<std::byte, 8>{std::byte{1}});
                RC_ASSERT(tracker.settle_inplace_to_checkpoint(std::move(settled)).has_value());
            }
            if (plan->mode == VerifyWindowMode::InPlace) {
                tracker.record_inplace(b, toks);
            } else {
                auto cp = tracker.acquire_checkpoint();
                cp.record_inputs(b, toks);
                cp.assign_state(std::array<std::byte, 8>{std::byte{2}});
                RC_ASSERT(tracker.push_checkpoint(std::move(cp)).has_value());
            }
            current_pos += static_cast<std::int32_t>(count); // bounded by <= 24 * 6
            if (*rc::gen::inRange<int>(0, 3) == 0) {
                RC_ASSERT(tracker.retire_exact(b, elig).has_value());
            }
        }
        const VerifyRollbackCounters now = tracker.counters();
        RC_ASSERT(now.in_place >= prev_counters.in_place);
        RC_ASSERT(now.checkpointed >= prev_counters.checkpointed);
        RC_ASSERT(tracker.active_checkpoint_count() <= VerifyWindowTracker::kMaxActiveCheckpoints);
        RC_ASSERT(tracker.pooled_checkpoint_count() <= VerifyWindowTracker::kMaxPooledCheckpoints);
        prev_counters = now;
    });
}

TEST(VerifyWindowTrackerTest, RejectsInvalidCheckpointPushAndOffsetBounds) {
    VerifyWindowTracker tracker;
    VerifyCheckpoint empty_cp;
    const auto empty_push = tracker.push_checkpoint(std::move(empty_cp));
    ASSERT_FALSE(empty_push.has_value());
    EXPECT_EQ(empty_push.error(), VerifyWindowError::EmptyWindow);

    const std::array<Token, 2> two_tokens{Token{1}, Token{2}};
    VerifyCheckpoint no_state;
    no_state.record_inputs(make_bounds(0, 2), two_tokens);
    ASSERT_EQ(no_state.resize_state(256).size(), 256U);
    no_state.assign_state({});
    const auto no_state_push = tracker.push_checkpoint(std::move(no_state));
    ASSERT_FALSE(no_state_push.has_value());
    EXPECT_EQ(no_state_push.error(), VerifyWindowError::MissingSnapshot);
    EXPECT_EQ(tracker.pooled_checkpoint_count(), 1U);
    EXPECT_GE(tracker.acquire_checkpoint().state_capacity(), 256U);

    const std::array<Token, 1> one_token{Token{9}};
    VerifyCheckpoint single_tok;
    single_tok.record_inputs(make_bounds(0, 1), one_token);
    const auto single_offset_err = single_tok.set_state_offset(1U);
    ASSERT_FALSE(single_offset_err.has_value());
    EXPECT_EQ(single_offset_err.error(), VerifyWindowError::RollbackPastStart);

    VerifyCheckpoint two_tok;
    two_tok.record_inputs(make_bounds(0, 2), two_tokens);
    const auto two_offset_err = two_tok.set_state_offset(2U);
    ASSERT_FALSE(two_offset_err.has_value());
    EXPECT_EQ(two_offset_err.error(), VerifyWindowError::RollbackPastStart);
}

TEST(VerifyWindowTrackerTest, SequentialReuseAndOutOfOrderExactRetirement) {
    const std::array<Token, 4> four_tokens{Token{1}, Token{2}, Token{3}, Token{4}};
    const VerifyRollbackEligibility checkpoint_only_elig{
        .is_hybrid_iswa = true,
        .arch_supports_rollback = true,
        .n_rs_seq = 4,
    };

    // 129 sequential add+retire cycles keep the active vector empty and reuse pooled buffers.
    VerifyWindowTracker tracker;
    std::ranges::for_each(std::views::iota(0, 129), [&](int window) {
        VerifyCheckpoint cp = tracker.acquire_checkpoint();
        const VerifyWindowBounds b = make_bounds(window * 4, 4);
        cp.record_inputs(b, four_tokens);
        std::ranges::fill(cp.resize_state(128), std::byte{0x33});
        ASSERT_TRUE(tracker.push_checkpoint(std::move(cp)).has_value());
        ASSERT_TRUE(tracker.retire_exact(b, checkpoint_only_elig).has_value());
        EXPECT_EQ(tracker.active_checkpoint_count(), 0U);
        EXPECT_EQ(tracker.pooled_checkpoint_count(), 1U);
    });

    // Out-of-order retirement removes the middle checkpoint while keeping others restorable.
    ASSERT_TRUE(tracker.push_checkpoint(make_checkpoint(10, four_tokens)).has_value());
    ASSERT_TRUE(tracker.push_checkpoint(make_checkpoint(14, four_tokens)).has_value());
    ASSERT_TRUE(tracker.push_checkpoint(make_checkpoint(18, four_tokens)).has_value());

    ASSERT_TRUE(tracker.retire_exact(make_bounds(14, 4), checkpoint_only_elig).has_value());
    EXPECT_EQ(tracker.active_checkpoint_count(), 2U);
    EXPECT_FALSE(tracker.find_restore_checkpoint(pos(15)).has_value());
    EXPECT_TRUE(tracker.find_restore_checkpoint(pos(11)).has_value());
    EXPECT_TRUE(tracker.find_restore_checkpoint(pos(19)).has_value());

    // Duplicate retirement and mismatched bounds fail with CheckpointNotFound.
    const auto dup_retire = tracker.retire_exact(make_bounds(14, 4), checkpoint_only_elig);
    ASSERT_FALSE(dup_retire.has_value());
    EXPECT_EQ(dup_retire.error(), VerifyWindowError::CheckpointNotFound);

    const auto mismatch_count = tracker.retire_exact(make_bounds(10, 3), checkpoint_only_elig);
    ASSERT_FALSE(mismatch_count.has_value());
    EXPECT_EQ(mismatch_count.error(), VerifyWindowError::CheckpointNotFound);

    const auto mismatch_start = tracker.retire_exact(make_bounds(11, 4), checkpoint_only_elig);
    ASSERT_FALSE(mismatch_start.has_value());
    EXPECT_EQ(mismatch_start.error(), VerifyWindowError::CheckpointNotFound);

    // Invalid (reset/empty) entries inside a raw vector are skipped rather than matched.
    std::vector<VerifyCheckpoint> raw_checkpoints;
    raw_checkpoints.push_back(make_checkpoint(20, four_tokens));
    raw_checkpoints.push_back(make_checkpoint(24, four_tokens));
    raw_checkpoints[0].reset_for_reuse();
    const auto missing_raw = retire_verify_checkpoint_exact(raw_checkpoints, make_bounds(20, 4));
    ASSERT_FALSE(missing_raw.has_value());
    EXPECT_EQ(missing_raw.error(), VerifyWindowError::CheckpointNotFound);

    const auto retired = retire_verify_checkpoint_exact(raw_checkpoints, make_bounds(24, 4));
    ASSERT_TRUE(retired.has_value());
    EXPECT_EQ(retired->bounds(), make_bounds(24, 4));
    EXPECT_EQ(raw_checkpoints.size(), 1U);
}

} // namespace
