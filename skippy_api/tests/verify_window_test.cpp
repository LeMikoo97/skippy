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
using skippy::VerifyCheckpointPool;
using skippy::VerifyCheckpointPoolConfig;
using skippy::VerifyCheckpointPoolLimits;
using skippy::VerifyCheckpointSlot;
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

static_assert(!std::is_default_constructible_v<VerifyCheckpointPoolLimits>);
static_assert(!std::is_constructible_v<VerifyCheckpointPoolLimits, VerifyCheckpointPoolConfig>);
static_assert(!std::is_constructible_v<VerifyCheckpointPoolLimits, std::size_t, std::size_t>);
static_assert(std::is_trivially_copyable_v<VerifyCheckpointPoolLimits>);

static_assert(std::is_nothrow_default_constructible_v<VerifyCheckpoint>);
static_assert(!std::is_copy_constructible_v<VerifyCheckpoint>);
static_assert(!std::is_copy_assignable_v<VerifyCheckpoint>);
static_assert(std::is_nothrow_move_constructible_v<VerifyCheckpoint>);
static_assert(std::is_nothrow_move_assignable_v<VerifyCheckpoint>);
static_assert(std::is_nothrow_destructible_v<VerifyCheckpoint>);

static_assert(!std::is_default_constructible_v<VerifyCheckpointSlot>);
static_assert(!std::is_constructible_v<VerifyCheckpointSlot, VerifyCheckpoint>);
static_assert(!std::is_copy_constructible_v<VerifyCheckpointSlot>);
static_assert(!std::is_copy_assignable_v<VerifyCheckpointSlot>);
static_assert(std::is_nothrow_move_constructible_v<VerifyCheckpointSlot>);
static_assert(std::is_nothrow_move_assignable_v<VerifyCheckpointSlot>);
static_assert(std::is_nothrow_destructible_v<VerifyCheckpointSlot>);

static_assert(std::is_nothrow_default_constructible_v<VerifyCheckpointPool>);
static_assert(!std::is_copy_constructible_v<VerifyCheckpointPool>);
static_assert(!std::is_copy_assignable_v<VerifyCheckpointPool>);
static_assert(std::is_nothrow_move_constructible_v<VerifyCheckpointPool>);
static_assert(std::is_nothrow_move_assignable_v<VerifyCheckpointPool>);
static_assert(std::is_nothrow_destructible_v<VerifyCheckpointPool>);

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
concept SlotCheckpointOfLvalue = requires(const T& slot) { slot.checkpoint(); };
template <typename T>
concept SlotCheckpointOfTemporary = requires(T slot) { std::move(slot).checkpoint(); };
template <typename T>
concept ActiveSlotsOfLvalue = requires(const T& pool) { pool.active_slots(); };
template <typename T>
concept ActiveSlotsOfTemporary = requires(T pool) { std::move(pool).active_slots(); };
template <typename T>
concept PoolFindRestoreOfLvalue =
    requires(const T& pool, SessionPosition target) { pool.find_restore(target); };
template <typename T>
concept PoolFindRestoreOfTemporary =
    requires(T pool, SessionPosition target) { std::move(pool).find_restore(target); };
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
static_assert(StateOfLvalue<VerifyCheckpointSlot>);
static_assert(!StateOfTemporary<VerifyCheckpointSlot>);
static_assert(TokenIdsOfLvalue<VerifyCheckpointSlot>);
static_assert(!TokenIdsOfTemporary<VerifyCheckpointSlot>);
static_assert(InputPayloadOfLvalue<VerifyCheckpointSlot>);
static_assert(!InputPayloadOfTemporary<VerifyCheckpointSlot>);
static_assert(SlotCheckpointOfLvalue<VerifyCheckpointSlot>);
static_assert(!SlotCheckpointOfTemporary<VerifyCheckpointSlot>);
static_assert(ActiveSlotsOfLvalue<VerifyCheckpointPool>);
static_assert(!ActiveSlotsOfTemporary<VerifyCheckpointPool>);
static_assert(PoolFindRestoreOfLvalue<VerifyCheckpointPool>);
static_assert(!PoolFindRestoreOfTemporary<VerifyCheckpointPool>);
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

    EXPECT_EQ(tracker.can_trim_to({.current_pos = pos(14), .target = pos(10)}).error(),
              VerifyWindowError::TrimPastInPlaceAnchor);
    EXPECT_EQ(tracker.can_trim_to({.current_pos = pos(14), .target = pos(5)}).error(),
              VerifyWindowError::TrimPastInPlaceAnchor);
    EXPECT_EQ(tracker.can_trim_to({.current_pos = pos(14), .target = pos(15)}).error(),
              VerifyWindowError::PositionOverflow);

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
    EXPECT_EQ(tracker.retire_exact(make_bounds(500, 2), checkpoint_only_elig).error(),
              VerifyWindowError::CheckpointNotFound);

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

VerifyCheckpointSlot make_slot(std::int32_t start, std::span<const Token> tokens,
                               std::size_t state_bytes = 64, std::size_t state_offset = 0) {
    std::vector<std::byte> state(state_bytes, std::byte{0x5A});
    auto slot = VerifyCheckpointSlot::make_from_parts(make_bounds(start, tokens.size()), tokens,
                                                      state, state_offset);
    if (!slot.has_value()) std::abort();
    return std::move(*slot);
}

TEST(VerifyCheckpointSlotTest, EnforcesLimitsAndSlotInvariants) {
    struct LimitCase {
        VerifyCheckpointPoolConfig cfg;
        bool valid;
    };
    constexpr std::array<LimitCase, 6> kLimitCases{{
        {{.max_active = 0, .max_pool_depth = 2}, false},
        {{.max_active = 65, .max_pool_depth = 2}, false},
        {{.max_active = 64, .max_pool_depth = 3}, false},
        {{.max_active = 64, .max_pool_depth = 0}, true},
        {{.max_active = 1, .max_pool_depth = 1}, true},
        {{.max_active = 64, .max_pool_depth = 2}, true},
    }};
    std::ranges::for_each(kLimitCases, [](const LimitCase& c) {
        const auto made = VerifyCheckpointPoolLimits::make(c.cfg);
        EXPECT_EQ(made.has_value(), c.valid);
        if (!made.has_value()) {
            EXPECT_EQ(made.error(), VerifyWindowError::DepthExceeded);
        }
    });

    VerifyCheckpoint empty_cp;
    EXPECT_EQ(VerifyCheckpointSlot::make(std::move(empty_cp)).error(),
              VerifyWindowError::EmptyWindow);

    const std::array<Token, 2> two_tokens{Token{1}, Token{2}};
    VerifyCheckpoint no_state;
    no_state.record_inputs(make_bounds(0, 2), two_tokens);
    EXPECT_EQ(VerifyCheckpointSlot::make(std::move(no_state)).error(),
              VerifyWindowError::MissingSnapshot);

    const std::array<Token, 1> one_token{Token{9}};
    const std::array<std::byte, 8> state{std::byte{1}};
    EXPECT_EQ(
        VerifyCheckpointSlot::make_from_parts(make_bounds(0, 1), one_token, state, 1U).error(),
        VerifyWindowError::RollbackPastStart);
    EXPECT_EQ(
        VerifyCheckpointSlot::make_from_parts(make_bounds(0, 2), two_tokens, state, 2U).error(),
        VerifyWindowError::RollbackPastStart);

    auto valid_slot =
        VerifyCheckpointSlot::make_from_parts(make_bounds(4, 2), two_tokens, state, 1U);
    ASSERT_TRUE(valid_slot.has_value());
    EXPECT_TRUE(valid_slot->valid());
    EXPECT_EQ(valid_slot->bounds(), make_bounds(4, 2));
    EXPECT_EQ(valid_slot->state_offset(), 1U);
    EXPECT_THAT(valid_slot->token_ids(), ElementsAre(Token{1}, Token{2}));
    EXPECT_THAT(valid_slot->state(),
                ElementsAre(std::byte{1}, std::byte{0}, std::byte{0}, std::byte{0}, std::byte{0},
                            std::byte{0}, std::byte{0}, std::byte{0}));

    VerifyCheckpoint released = valid_slot->release();
    EXPECT_FALSE(valid_slot->valid());
    EXPECT_FALSE(valid_slot->bounds().has_value());
    EXPECT_TRUE(released.valid());
}

TEST(VerifyCheckpointPoolTest, EnforcesActiveCap64AndPoolDepth2WithBufferReuse) {
    VerifyCheckpointPool pool;
    EXPECT_EQ(pool.active_limit(), 64U);
    EXPECT_EQ(pool.pool_depth_limit(), 2U);
    const std::array<Token, 2> two_tokens{Token{1}, Token{2}};

    std::ranges::for_each(
        std::views::iota(std::size_t{0}, VerifyCheckpointPool::kMaxActiveCheckpoints),
        [&](std::size_t idx) {
            const auto start = static_cast<std::int32_t>(idx * 2U);
            ASSERT_TRUE(pool.push(make_slot(start, two_tokens, 64)).has_value());
        });
    EXPECT_EQ(pool.active_count(), 64U);
    EXPECT_EQ(pool.pooled_count(), 0U);

    // Pushing past capacity fails with DepthExceeded and recycles the rejected slot's buffer.
    const auto overflow = pool.push(make_slot(128, two_tokens, 512));
    ASSERT_FALSE(overflow.has_value());
    EXPECT_EQ(overflow.error(), VerifyWindowError::DepthExceeded);
    EXPECT_EQ(pool.active_count(), 64U);
    EXPECT_EQ(pool.pooled_count(), 1U);

    // Retiring three active slots fills the pool to depth 2 and drops the third.
    ASSERT_TRUE(pool.retire_exact(make_bounds(0, 2)).has_value());
    ASSERT_TRUE(pool.retire_exact(make_bounds(2, 2)).has_value());
    ASSERT_TRUE(pool.retire_exact(make_bounds(4, 2)).has_value());
    EXPECT_EQ(pool.active_count(), 61U);
    EXPECT_EQ(pool.pooled_count(), 2U);

    VerifyCheckpoint reused = pool.acquire();
    EXPECT_EQ(pool.pooled_count(), 1U);
    EXPECT_FALSE(reused.valid());
    EXPECT_THAT(reused.state(), IsEmpty());
    EXPECT_GE(reused.state_capacity(), 64U);

    pool.clear();
    EXPECT_EQ(pool.active_count(), 0U);
    EXPECT_EQ(pool.pooled_count(), 2U);
}

TEST(VerifyCheckpointPoolTest, ExactOutOfOrderDuplicateAndInvalidRetirement) {
    const std::array<Token, 4> four_tokens{Token{1}, Token{2}, Token{3}, Token{4}};

    // 129 sequential add+retire cycles keep the active vector empty and reuse pooled buffers.
    VerifyCheckpointPool pool;
    std::ranges::for_each(std::views::iota(0, 129), [&](int window) {
        VerifyCheckpoint cp = pool.acquire();
        const VerifyWindowBounds b = make_bounds(window * 4, 4);
        cp.record_inputs(b, four_tokens);
        std::ranges::fill(cp.resize_state(128), std::byte{0x33});
        auto slot = VerifyCheckpointSlot::make(std::move(cp));
        ASSERT_TRUE(slot.has_value());
        ASSERT_TRUE(pool.push(std::move(*slot)).has_value());
        ASSERT_TRUE(pool.retire_exact(b).has_value());
        EXPECT_EQ(pool.active_count(), 0U);
        EXPECT_EQ(pool.pooled_count(), 1U);
    });

    // Out-of-order retirement removes the middle slot and preserves remaining order.
    ASSERT_TRUE(pool.push(make_slot(10, four_tokens)).has_value());
    ASSERT_TRUE(pool.push(make_slot(14, four_tokens)).has_value());
    ASSERT_TRUE(pool.push(make_slot(18, four_tokens)).has_value());

    ASSERT_TRUE(pool.retire_exact(make_bounds(14, 4)).has_value());
    ASSERT_EQ(pool.active_slots().size(), 2U);
    EXPECT_EQ(pool.active_slots()[0].bounds(), make_bounds(10, 4));
    EXPECT_EQ(pool.active_slots()[1].bounds(), make_bounds(18, 4));

    // Duplicate retirement and mismatched bounds fail with CheckpointNotFound.
    EXPECT_EQ(pool.retire_exact(make_bounds(14, 4)).error(), VerifyWindowError::CheckpointNotFound);
    EXPECT_EQ(pool.retire_exact(make_bounds(10, 3)).error(), VerifyWindowError::CheckpointNotFound);
    EXPECT_EQ(pool.retire_exact(make_bounds(11, 4)).error(), VerifyWindowError::CheckpointNotFound);

    // Invalid (released/empty) entries inside a raw vector are skipped rather than matched.
    std::vector<VerifyCheckpointSlot> raw_slots;
    raw_slots.push_back(make_slot(20, four_tokens));
    raw_slots.push_back(make_slot(24, four_tokens));
    (void)raw_slots[0].release();
    EXPECT_EQ(retire_verify_checkpoint_exact(raw_slots, make_bounds(20, 4)).error(),
              VerifyWindowError::CheckpointNotFound);
    auto retired = retire_verify_checkpoint_exact(raw_slots, make_bounds(24, 4));
    ASSERT_TRUE(retired.has_value());
    EXPECT_EQ(retired->bounds(), make_bounds(24, 4));
    EXPECT_EQ(raw_slots.size(), 1U);

    // Invalid bounds cannot be formed to retire an empty or overflowing window.
    EXPECT_EQ(VerifyWindowBounds::make({.token_start = pos(10), .token_count = 0}).error(),
              VerifyWindowError::EmptyWindow);
    EXPECT_EQ(VerifyWindowBounds::make(
                  {.token_start = pos(std::numeric_limits<std::int32_t>::max()), .token_count = 1})
                  .error(),
              VerifyWindowError::PositionOverflow);
}

} // namespace
