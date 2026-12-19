#include "session_state.h"

#include "logprobs.h"
#include "signals.h"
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
#include <initializer_list>
#include <iterator>
#include <limits>
#include <optional>
#include <ranges>
#include <span>
#include <type_traits>
#include <utility>
#include <vector>

namespace {

using skippy::SessionPosition;
using skippy::SessionState;
using skippy::SessionStateError;
using skippy::Token;
using skippy::TokenLogprobs;
using skippy::TokenSignal;
using skippy::VerifyRollbackCounters;
using ::testing::ElementsAre;
using ::testing::IsEmpty;

static_assert(!std::is_default_constructible_v<SessionPosition>);
static_assert(!std::is_constructible_v<SessionPosition, std::int32_t>);
static_assert(std::is_trivially_copyable_v<SessionPosition>);
static_assert(std::is_trivially_copyable_v<VerifyRollbackCounters>);
static_assert(SessionPosition::zero().value() == 0);
static_assert(!SessionPosition::make(-1).has_value());
static_assert(SessionPosition::make(-1).error() == SessionStateError::NegativePosition);
static_assert(SessionPosition::make(42)->as_size() == 42U);

static_assert(std::is_nothrow_default_constructible_v<SessionState>);
static_assert(!std::is_copy_constructible_v<SessionState>);
static_assert(!std::is_copy_assignable_v<SessionState>);
static_assert(std::is_nothrow_move_constructible_v<SessionState>);
static_assert(std::is_nothrow_move_assignable_v<SessionState>);
static_assert(std::is_nothrow_destructible_v<SessionState>);

template <typename T>
concept TokenHistoryOfLvalue = requires(const T& state) { state.token_history(); };
template <typename T>
concept TokenHistoryOfTemporary = requires(T state) { std::move(state).token_history(); };
template <typename T>
concept SignalHistoryOfLvalue = requires(const T& state) { state.signal_history(); };
template <typename T>
concept SignalHistoryOfTemporary = requires(T state) { std::move(state).signal_history(); };
template <typename T>
concept PendingLogprobsOfLvalue = requires(const T& state) { state.pending_logprobs(); };
template <typename T>
concept PendingLogprobsOfTemporary = requires(T state) { std::move(state).pending_logprobs(); };

static_assert(TokenHistoryOfLvalue<SessionState>);
static_assert(!TokenHistoryOfTemporary<SessionState>);
static_assert(SignalHistoryOfLvalue<SessionState>);
static_assert(!SignalHistoryOfTemporary<SessionState>);
static_assert(PendingLogprobsOfLvalue<SessionState>);
static_assert(!PendingLogprobsOfTemporary<SessionState>);

SessionPosition pos(std::int32_t value) {
    const auto p = SessionPosition::make(value);
    if (!p) std::abort();
    return *p;
}

std::vector<Token> tokens(std::initializer_list<std::int32_t> ids) {
    std::vector<Token> out;
    out.reserve(ids.size());
    std::ranges::transform(ids, std::back_inserter(out), [](std::int32_t id) { return Token{id}; });
    return out;
}

TokenSignal make_signal(std::int32_t top_id, float entropy = 1.0F) {
    return TokenSignal{
        .entropy = entropy,
        .top_logprob = -0.25F,
        .second_logprob = -1.5F,
        .margin = 1.25F,
        .top_token = Token{top_id},
        .second_token = Token{top_id + 1},
    };
}

TokenLogprobs make_logprobs(std::int32_t token_id, float logprob = -0.5F) {
    TokenLogprobs entry;
    entry.token = Token{token_id};
    entry.logprob = logprob;
    return entry;
}

TEST(SessionPosition, RejectsNegativeAndAcceptsNonNegativeBounds) {
    for (const std::int32_t bad : {-1, -100, std::numeric_limits<std::int32_t>::min()}) {
        const auto res = SessionPosition::make(bad);
        ASSERT_FALSE(res.has_value());
        EXPECT_EQ(res.error(), SessionStateError::NegativePosition);
    }

    constexpr std::int32_t kMaxI32 = std::numeric_limits<std::int32_t>::max();
    for (const std::int32_t ok : {0, 1, 512, kMaxI32}) {
        const auto res = SessionPosition::make(ok);
        ASSERT_TRUE(res.has_value());
        EXPECT_EQ(res->value(), ok);
        EXPECT_EQ(res->as_size(), static_cast<std::size_t>(ok));
    }

    EXPECT_EQ(pos(0), SessionPosition::zero());
    EXPECT_LT(pos(3), pos(7));
    EXPECT_EQ(pos(7), pos(7));

    constexpr auto kMaxPos = static_cast<std::size_t>(kMaxI32);
    EXPECT_TRUE(skippy::detail::session_position_fits(0, kMaxPos));
    EXPECT_TRUE(skippy::detail::session_position_fits(kMaxPos, 0));
    EXPECT_TRUE(skippy::detail::session_position_fits(kMaxPos - 1, 1));
    EXPECT_FALSE(skippy::detail::session_position_fits(0, kMaxPos + 1));
    EXPECT_FALSE(skippy::detail::session_position_fits(kMaxPos, 1));
    EXPECT_FALSE(skippy::detail::session_position_fits(1, std::numeric_limits<std::size_t>::max()));
}

TEST(SessionState, RecordDecodedTokensAdvancesEnforcesResetRequiredAndRejectsOverflow) {
    SessionState state;
    EXPECT_EQ(state.position(), SessionPosition::zero());
    EXPECT_FALSE(state.borrowed_prefix_tokens().has_value());
    EXPECT_FALSE(state.reset_required());
    EXPECT_EQ(state.verify_rollbacks(), (VerifyRollbackCounters{0, 0}));
    EXPECT_THAT(state.token_history(), IsEmpty());

    ASSERT_TRUE(state.record_decoded_tokens({}).has_value());
    EXPECT_EQ(state.position(), SessionPosition::zero());

    ASSERT_TRUE(state.record_decoded_tokens(tokens({10, 20})).has_value());
    ASSERT_TRUE(state.record_decoded_tokens(tokens({30})).has_value());
    EXPECT_EQ(state.position(), pos(3));
    EXPECT_THAT(state.token_history(), ElementsAre(Token{10}, Token{20}, Token{30}));

    state.mark_reset_required();
    EXPECT_TRUE(state.reset_required());
    const auto blocked = state.record_decoded_tokens(tokens({40}));
    ASSERT_FALSE(blocked.has_value());
    EXPECT_EQ(blocked.error(), SessionStateError::ResetRequired);
    const auto blocked_empty = state.record_decoded_tokens({});
    ASSERT_FALSE(blocked_empty.has_value());
    EXPECT_EQ(blocked_empty.error(), SessionStateError::ResetRequired);
    EXPECT_EQ(state.position(), pos(3));
    EXPECT_THAT(state.token_history(), ElementsAre(Token{10}, Token{20}, Token{30}));

    constexpr std::int32_t kMaxI32 = std::numeric_limits<std::int32_t>::max();
    SessionState near_limit = SessionState::from_borrowed_prefix(pos(kMaxI32 - 2));
    const auto three = tokens({1, 2, 3});
    const auto overflow_first = near_limit.record_decoded_tokens(three);
    ASSERT_FALSE(overflow_first.has_value());
    EXPECT_EQ(overflow_first.error(), SessionStateError::PositionOverflow);
    EXPECT_EQ(near_limit.position(), pos(kMaxI32 - 2));
    EXPECT_THAT(near_limit.token_history(), IsEmpty());

    ASSERT_TRUE(near_limit.record_decoded_tokens(tokens({4, 5})).has_value());
    EXPECT_EQ(near_limit.position(), pos(kMaxI32));
    EXPECT_THAT(near_limit.token_history(), ElementsAre(Token{4}, Token{5}));

    ASSERT_TRUE(near_limit.record_decoded_tokens({}).has_value());
    const auto overflow_at_max = near_limit.record_decoded_tokens(tokens({6}));
    ASSERT_FALSE(overflow_at_max.has_value());
    EXPECT_EQ(overflow_at_max.error(), SessionStateError::PositionOverflow);
    EXPECT_EQ(near_limit.position(), pos(kMaxI32));
    EXPECT_THAT(near_limit.token_history(), ElementsAre(Token{4}, Token{5}));
}

TEST(SessionState, TrimAndSetPositionManageHistoriesAndLogprobs) {
    SessionState state;
    ASSERT_TRUE(state.record_decoded_tokens(tokens({1, 2, 3, 4})).has_value());
    state.record_token_signal(make_signal(1));
    state.record_token_signal(make_signal(2));
    state.record_token_signal(make_signal(3));
    state.record_token_signal(make_signal(4));
    state.record_token_logprobs(make_logprobs(3));
    state.record_token_logprobs(make_logprobs(4));

    const auto too_far = state.trim(pos(5));
    ASSERT_FALSE(too_far.has_value());
    EXPECT_EQ(too_far.error(), SessionStateError::PositionExceedsHistory);
    EXPECT_EQ(state.position(), pos(4));
    EXPECT_EQ(state.token_history().size(), 4U);
    EXPECT_EQ(state.signal_history().size(), 4U);
    EXPECT_EQ(state.pending_logprobs().size(), 2U);

    // Trimming to the current position is a no-op and preserves pending logprobs.
    ASSERT_TRUE(state.trim(pos(4)).has_value());
    EXPECT_EQ(state.position(), pos(4));
    EXPECT_EQ(state.token_history().size(), 4U);
    EXPECT_EQ(state.signal_history().size(), 4U);
    EXPECT_EQ(state.pending_logprobs().size(), 2U);

    // Trimming strictly backwards truncates histories and clears pending logprobs.
    ASSERT_TRUE(state.trim(pos(2)).has_value());
    EXPECT_EQ(state.position(), pos(2));
    EXPECT_THAT(state.token_history(), ElementsAre(Token{1}, Token{2}));
    ASSERT_EQ(state.signal_history().size(), 2U);
    EXPECT_EQ(state.signal_history()[0].top_token, Token{1});
    EXPECT_EQ(state.signal_history()[1].top_token, Token{2});
    EXPECT_THAT(state.pending_logprobs(), IsEmpty());

    // set_position truncates when shrinking and clears non-contiguous history when advancing.
    state.record_token_logprobs(make_logprobs(9));
    state.set_position(pos(1));
    EXPECT_EQ(state.position(), pos(1));
    EXPECT_THAT(state.token_history(), ElementsAre(Token{1}));
    EXPECT_EQ(state.signal_history().size(), 1U);
    EXPECT_EQ(state.pending_logprobs().size(), 1U);

    state.set_position(pos(5));
    EXPECT_EQ(state.position(), pos(5));
    EXPECT_THAT(state.token_history(), IsEmpty());
    EXPECT_THAT(state.signal_history(), IsEmpty());
    EXPECT_EQ(state.pending_logprobs().size(), 1U);

    ASSERT_TRUE(state.record_decoded_tokens(tokens({50, 51})).has_value());
    ASSERT_TRUE(state.trim(pos(6)).has_value());
    EXPECT_THAT(state.token_history(), ElementsAre(Token{50}));
}

TEST(SessionState, SuffixOnlyBorrowedPrefixTrimAndSetPositionUseRelativeOffset) {
    SessionState state = SessionState::from_borrowed_prefix(pos(100));
    ASSERT_TRUE(state.record_decoded_tokens(tokens({10, 11, 12, 13, 14})).has_value());
    for (const std::int32_t id : {10, 11, 12, 13, 14}) {
        state.record_token_signal(make_signal(id));
    }
    state.record_token_logprobs(make_logprobs(14));

    ASSERT_TRUE(state.trim(pos(102)).has_value());
    EXPECT_EQ(state.position(), pos(102));
    EXPECT_THAT(state.token_history(), ElementsAre(Token{10}, Token{11}));
    ASSERT_EQ(state.signal_history().size(), 2U);
    EXPECT_EQ(state.signal_history()[0].top_token, Token{10});
    EXPECT_EQ(state.signal_history()[1].top_token, Token{11});
    EXPECT_THAT(state.pending_logprobs(), IsEmpty());

    ASSERT_TRUE(state.trim(pos(100)).has_value());
    EXPECT_EQ(state.position(), pos(100));
    EXPECT_THAT(state.token_history(), IsEmpty());
    EXPECT_THAT(state.signal_history(), IsEmpty());

    // set_position also truncates relative to the borrowed-prefix offset.
    ASSERT_TRUE(state.record_decoded_tokens(tokens({20, 21, 22})).has_value());
    for (const std::int32_t id : {20, 21, 22}) {
        state.record_token_signal(make_signal(id));
    }
    state.set_position(pos(101));
    EXPECT_EQ(state.position(), pos(101));
    EXPECT_THAT(state.token_history(), ElementsAre(Token{20}));
    EXPECT_EQ(state.signal_history().size(), 1U);

    // Advancing past position() with set_position clears non-contiguous suffix
    // history and advances the offset to target; trimming below the borrowed
    // prefix clears suffix history and lowers the offset to target.
    state.set_position(pos(110));
    EXPECT_THAT(state.token_history(), IsEmpty());
    EXPECT_THAT(state.signal_history(), IsEmpty());
    ASSERT_TRUE(state.record_decoded_tokens(tokens({25, 26})).has_value());
    ASSERT_TRUE(state.trim(pos(111)).has_value());
    EXPECT_THAT(state.token_history(), ElementsAre(Token{25}));
    ASSERT_TRUE(state.trim(pos(50)).has_value());
    EXPECT_EQ(state.position(), pos(50));
    EXPECT_THAT(state.token_history(), IsEmpty());
    EXPECT_THAT(state.signal_history(), IsEmpty());

    ASSERT_TRUE(state.record_decoded_tokens(tokens({30, 31})).has_value());
    ASSERT_TRUE(state.trim(pos(51)).has_value());
    EXPECT_THAT(state.token_history(), ElementsAre(Token{30}));

    // Restoring full token history restores absolute truncation coordinates.
    SessionState full = SessionState::from_borrowed_prefix(pos(3));
    ASSERT_TRUE(full.restore_token_history(tokens({7, 8, 9})).has_value());
    ASSERT_TRUE(full.record_decoded_tokens(tokens({10, 11})).has_value());
    ASSERT_TRUE(full.trim(pos(4)).has_value());
    EXPECT_THAT(full.token_history(), ElementsAre(Token{7}, Token{8}, Token{9}, Token{10}));
}

TEST(SessionState, PlainAndBorrowedPrefixResetBehaviour) {
    SessionState plain;
    ASSERT_TRUE(plain.record_decoded_tokens(tokens({1, 2, 3})).has_value());
    plain.record_token_signal(make_signal(1));
    plain.record_token_logprobs(make_logprobs(1));
    plain.record_verify_in_place();
    plain.record_verify_checkpointed();
    plain.record_verify_checkpointed();
    EXPECT_EQ(plain.verify_rollbacks(), (VerifyRollbackCounters{1, 2}));
    plain.mark_reset_required();

    plain.reset();
    EXPECT_EQ(plain.position(), SessionPosition::zero());
    EXPECT_FALSE(plain.borrowed_prefix_tokens().has_value());
    EXPECT_FALSE(plain.reset_required());
    EXPECT_EQ(plain.verify_rollbacks(), (VerifyRollbackCounters{0, 0}));
    EXPECT_THAT(plain.token_history(), IsEmpty());
    EXPECT_THAT(plain.signal_history(), IsEmpty());
    EXPECT_THAT(plain.pending_logprobs(), IsEmpty());

    // Borrowed prefix of zero remains an engaged borrowed prefix.
    SessionState zero_borrowed = SessionState::from_borrowed_prefix(SessionPosition::zero());
    ASSERT_TRUE(zero_borrowed.borrowed_prefix_tokens().has_value());
    EXPECT_EQ(*zero_borrowed.borrowed_prefix_tokens(), SessionPosition::zero());

    SessionState borrowed = SessionState::from_borrowed_prefix(pos(3));
    ASSERT_TRUE(borrowed.borrowed_prefix_tokens().has_value());
    EXPECT_EQ(*borrowed.borrowed_prefix_tokens(), pos(3));
    EXPECT_EQ(borrowed.position(), pos(3));
    ASSERT_TRUE(borrowed.restore_token_history(tokens({7, 8, 9})).has_value());
    ASSERT_TRUE(borrowed.record_decoded_tokens(tokens({10, 11})).has_value());
    borrowed.record_token_signal(make_signal(10));
    borrowed.record_token_logprobs(make_logprobs(10));
    borrowed.record_verify_in_place();
    borrowed.mark_reset_required();

    borrowed.reset();
    EXPECT_EQ(borrowed.position(), pos(3));
    ASSERT_TRUE(borrowed.borrowed_prefix_tokens().has_value());
    EXPECT_EQ(*borrowed.borrowed_prefix_tokens(), pos(3));
    EXPECT_FALSE(borrowed.reset_required());
    EXPECT_EQ(borrowed.verify_rollbacks(), (VerifyRollbackCounters{0, 0}));
    EXPECT_THAT(borrowed.token_history(), ElementsAre(Token{7}, Token{8}, Token{9}));
    EXPECT_THAT(borrowed.signal_history(), IsEmpty());
    EXPECT_THAT(borrowed.pending_logprobs(), IsEmpty());

    // Without restored prefix tokens, reset drops post-prefix decoded suffix tokens
    // regardless of whether fewer or more tokens than the prefix length were decoded.
    SessionState sparse = SessionState::from_borrowed_prefix(pos(100));
    ASSERT_TRUE(sparse.record_decoded_tokens(tokens({42, 43, 44, 45, 46})).has_value());
    sparse.reset();
    EXPECT_EQ(sparse.position(), pos(100));
    EXPECT_THAT(sparse.token_history(), IsEmpty());
    ASSERT_TRUE(sparse.record_decoded_tokens(tokens({70, 71})).has_value());
    ASSERT_TRUE(sparse.trim(pos(101)).has_value());
    EXPECT_THAT(sparse.token_history(), ElementsAre(Token{70}));

    SessionState long_suffix = SessionState::from_borrowed_prefix(pos(4));
    ASSERT_TRUE(long_suffix.record_decoded_tokens(tokens({1, 2, 3, 4, 5, 6})).has_value());
    long_suffix.reset();
    EXPECT_EQ(long_suffix.position(), pos(4));
    EXPECT_THAT(long_suffix.token_history(), IsEmpty());

    // After clear_for_non_chat_workload + decode, reset restores the borrowed-prefix
    // position without retaining unrelated post-clear tokens.
    SessionState after_clear = SessionState::from_borrowed_prefix(pos(100));
    after_clear.clear_for_non_chat_workload();
    ASSERT_TRUE(after_clear.record_decoded_tokens(tokens({1, 2})).has_value());
    after_clear.reset();
    EXPECT_EQ(after_clear.position(), pos(100));
    EXPECT_THAT(after_clear.token_history(), IsEmpty());
}

TEST(SessionState, RestorePrefixAndRestoreTokenHistoryValidateLengths) {
    SessionState state;
    ASSERT_TRUE(state.record_decoded_tokens(tokens({1, 2})).has_value());
    state.record_token_signal(make_signal(1));
    state.record_token_logprobs(make_logprobs(2));
    state.record_verify_in_place();

    ASSERT_TRUE(state.restore_prefix(tokens({100, 200, 300})).has_value());
    EXPECT_EQ(state.position(), pos(3));
    EXPECT_THAT(state.token_history(), ElementsAre(Token{100}, Token{200}, Token{300}));
    EXPECT_THAT(state.signal_history(), IsEmpty());
    EXPECT_THAT(state.pending_logprobs(), IsEmpty());
    EXPECT_EQ(state.verify_rollbacks(), (VerifyRollbackCounters{1, 0}));

    const auto too_short = state.restore_token_history(tokens({1, 2}));
    ASSERT_FALSE(too_short.has_value());
    EXPECT_EQ(too_short.error(), SessionStateError::HistoryLengthMismatch);
    EXPECT_THAT(state.token_history(), ElementsAre(Token{100}, Token{200}, Token{300}));

    const auto too_long = state.restore_token_history(tokens({1, 2, 3, 4}));
    ASSERT_FALSE(too_long.has_value());
    EXPECT_EQ(too_long.error(), SessionStateError::HistoryLengthMismatch);
    EXPECT_THAT(state.token_history(), ElementsAre(Token{100}, Token{200}, Token{300}));

    state.record_token_signal(make_signal(300));
    state.record_token_logprobs(make_logprobs(300));
    ASSERT_TRUE(state.restore_token_history(tokens({400, 500, 600})).has_value());
    EXPECT_EQ(state.position(), pos(3));
    EXPECT_THAT(state.token_history(), ElementsAre(Token{400}, Token{500}, Token{600}));
    EXPECT_EQ(state.signal_history().size(), 1U);
    EXPECT_EQ(state.pending_logprobs().size(), 1U);
}

TEST(SessionState, TakeTokenLogprobsDrainsOldestFirst) {
    SessionState state;
    for (const std::int32_t id : {11, 22, 33, 44, 55}) {
        state.record_token_logprobs(make_logprobs(id, -0.1F * static_cast<float>(id)));
    }
    ASSERT_EQ(state.pending_logprobs().size(), 5U);

    EXPECT_THAT(state.take_token_logprobs(0), IsEmpty());
    EXPECT_EQ(state.pending_logprobs().size(), 5U);

    const auto first_two = state.take_token_logprobs(2);
    ASSERT_EQ(first_two.size(), 2U);
    EXPECT_EQ(first_two[0].token, Token{11});
    EXPECT_EQ(first_two[1].token, Token{22});
    ASSERT_EQ(state.pending_logprobs().size(), 3U);
    EXPECT_EQ(state.pending_logprobs()[0].token, Token{33});

    const auto remaining = state.take_token_logprobs(10);
    ASSERT_EQ(remaining.size(), 3U);
    EXPECT_EQ(remaining[0].token, Token{33});
    EXPECT_EQ(remaining[1].token, Token{44});
    EXPECT_EQ(remaining[2].token, Token{55});
    EXPECT_THAT(state.pending_logprobs(), IsEmpty());
    EXPECT_THAT(state.take_token_logprobs(4), IsEmpty());
}

TEST(SessionState, ClearForNonChatWorkloadClearsHistoriesAndPosition) {
    SessionState state = SessionState::from_borrowed_prefix(pos(2));
    ASSERT_TRUE(state.record_decoded_tokens(tokens({7, 8})).has_value());
    state.record_token_signal(make_signal(7));
    state.record_token_logprobs(make_logprobs(8));
    state.record_verify_checkpointed();

    state.clear_for_non_chat_workload();
    EXPECT_EQ(state.position(), SessionPosition::zero());
    EXPECT_THAT(state.token_history(), IsEmpty());
    EXPECT_THAT(state.signal_history(), IsEmpty());
    EXPECT_THAT(state.pending_logprobs(), IsEmpty());
    ASSERT_TRUE(state.borrowed_prefix_tokens().has_value());
    EXPECT_EQ(*state.borrowed_prefix_tokens(), pos(2));
    EXPECT_EQ(state.verify_rollbacks(), (VerifyRollbackCounters{0, 1}));
}

TEST(SessionState, MoveLeavesMovedFromEmptyAndPreservesViewsAcrossGrowth) {
    SessionState source = SessionState::from_borrowed_prefix(pos(2));
    ASSERT_TRUE(source.restore_token_history(tokens({1, 2})).has_value());
    for (std::int32_t i = 0; i < 64; ++i) {
        const std::array step{Token{i + 10}};
        ASSERT_TRUE(source.record_decoded_tokens(step).has_value());
        source.record_token_signal(make_signal(i + 10));
        source.record_token_logprobs(make_logprobs(i + 10));
    }
    source.record_verify_in_place();
    source.mark_reset_required();

    SessionState moved{std::move(source)};
    EXPECT_EQ(source.position(), SessionPosition::zero());
    EXPECT_FALSE(source.borrowed_prefix_tokens().has_value());
    EXPECT_FALSE(source.reset_required());
    EXPECT_EQ(source.verify_rollbacks(), (VerifyRollbackCounters{0, 0}));
    EXPECT_THAT(source.token_history(), IsEmpty());
    EXPECT_THAT(source.signal_history(), IsEmpty());
    EXPECT_THAT(source.pending_logprobs(), IsEmpty());

    EXPECT_EQ(moved.position(), pos(66));
    ASSERT_TRUE(moved.borrowed_prefix_tokens().has_value());
    EXPECT_EQ(*moved.borrowed_prefix_tokens(), pos(2));
    EXPECT_TRUE(moved.reset_required());
    EXPECT_EQ(moved.verify_rollbacks(), (VerifyRollbackCounters{1, 0}));
    EXPECT_EQ(moved.token_history().size(), 66U);
    EXPECT_EQ(moved.token_history().front(), Token{1});
    EXPECT_EQ(moved.token_history().back(), Token{73});
    EXPECT_EQ(moved.signal_history().size(), 64U);
    EXPECT_EQ(moved.pending_logprobs().size(), 64U);

    SessionState assigned;
    assigned = std::move(moved);
    EXPECT_EQ(moved.position(), SessionPosition::zero());
    EXPECT_THAT(moved.token_history(), IsEmpty());
    EXPECT_EQ(assigned.position(), pos(66));
    EXPECT_EQ(assigned.token_history().size(), 66U);
}

RC_GTEST_PROP(SessionPositionProperty, MakeMatchesNonNegativeDomainAndPreservesOrder,
              (std::int32_t raw_a, std::int32_t raw_b)) {
    const auto a = SessionPosition::make(raw_a);
    const auto b = SessionPosition::make(raw_b);
    RC_ASSERT(a.has_value() == (raw_a >= 0));
    RC_ASSERT(b.has_value() == (raw_b >= 0));
    if (!a.has_value()) {
        RC_ASSERT(a.error() == SessionStateError::NegativePosition);
    } else {
        RC_ASSERT(a->value() == raw_a);
        RC_ASSERT(a->as_size() == static_cast<std::size_t>(raw_a));
    }
    if (a.has_value() && b.has_value()) {
        RC_ASSERT((*a < *b) == (raw_a < raw_b));
        RC_ASSERT((*a == *b) == (raw_a == raw_b));
    }
}

RC_GTEST_PROP(SessionStateProperty, OperationSequenceMatchesReferenceModel, ()) {
    const bool use_borrowed = *rc::gen::arbitrary<bool>();
    const std::int32_t prefix_len = use_borrowed ? *rc::gen::inRange<std::int32_t>(0, 8) : 0;

    SessionState state =
        use_borrowed ? SessionState::from_borrowed_prefix(pos(prefix_len)) : SessionState{};

    std::int32_t model_n_past = prefix_len;
    std::optional<std::int32_t> model_borrowed =
        use_borrowed ? std::optional<std::int32_t>{prefix_len} : std::nullopt;
    std::vector<std::optional<Token>> model_timeline(static_cast<std::size_t>(prefix_len),
                                                     std::nullopt);
    bool model_reset_required = false;
    VerifyRollbackCounters model_rollbacks{};
    std::vector<TokenSignal> model_signals;
    std::vector<TokenLogprobs> model_logprobs;

    const auto timeline_prefix_offset = [&]() -> std::size_t {
        std::size_t known = 0;
        for (auto it = model_timeline.rbegin(); it != model_timeline.rend() && it->has_value();
             ++it) {
            ++known;
        }
        return model_timeline.size() - known;
    };

    const auto steps = *rc::gen::inRange<std::size_t>(1, 32);
    for ([[maybe_unused]] const std::size_t step : std::views::iota(std::size_t{0}, steps)) {
        const auto op = *rc::gen::inRange<int>(0, 12);
        switch (op) {
        case 0: {
            const auto count = *rc::gen::inRange<std::size_t>(0, 5);
            std::vector<Token> batch;
            batch.reserve(count);
            for ([[maybe_unused]] const std::size_t i : std::views::iota(std::size_t{0}, count)) {
                batch.push_back(Token{*rc::gen::inRange<std::int32_t>(0, 1000)});
            }
            const auto res = state.record_decoded_tokens(batch);
            if (model_reset_required) {
                RC_ASSERT(!res.has_value());
                RC_ASSERT(res.error() == SessionStateError::ResetRequired);
            } else {
                RC_ASSERT(res.has_value());
                for (const Token tok : batch)
                    model_timeline.emplace_back(tok);
                model_n_past += static_cast<std::int32_t>(count);
            }
            break;
        }
        case 1: {
            const auto sig = make_signal(*rc::gen::inRange<std::int32_t>(0, 100));
            state.record_token_signal(sig);
            model_signals.push_back(sig);
            break;
        }
        case 2: {
            const auto lp = make_logprobs(*rc::gen::inRange<std::int32_t>(0, 100));
            state.record_token_logprobs(lp);
            model_logprobs.push_back(lp);
            break;
        }
        case 3: {
            const auto max_take = *rc::gen::inRange<std::size_t>(0, 6);
            const auto taken = state.take_token_logprobs(max_take);
            const std::size_t n = std::min(max_take, model_logprobs.size());
            RC_ASSERT(taken.size() == n);
            for (const std::size_t i : std::views::iota(std::size_t{0}, n)) {
                RC_ASSERT(taken[i].token == model_logprobs[i].token);
                RC_ASSERT(taken[i].logprob == model_logprobs[i].logprob);
            }
            model_logprobs.erase(model_logprobs.begin(),
                                 model_logprobs.begin() + static_cast<std::ptrdiff_t>(n));
            break;
        }
        case 4: {
            const auto target = *rc::gen::inRange<std::int32_t>(0, model_n_past + 4);
            const auto res = state.trim(pos(target));
            if (target > model_n_past) {
                RC_ASSERT(!res.has_value());
                RC_ASSERT(res.error() == SessionStateError::PositionExceedsHistory);
            } else {
                RC_ASSERT(res.has_value());
                const std::int32_t old_n_past = model_n_past;
                const std::size_t old_offset = timeline_prefix_offset();
                model_n_past = target;
                const auto target_pos = static_cast<std::size_t>(target);
                model_timeline.resize(target_pos);
                const std::size_t target_sz =
                    target_pos > old_offset ? target_pos - old_offset : 0U;
                if (model_signals.size() > target_sz) model_signals.resize(target_sz);
                if (target < old_n_past) model_logprobs.clear();
            }
            break;
        }
        case 5: {
            const auto target = *rc::gen::inRange<std::int32_t>(0, 16);
            state.set_position(pos(target));
            const auto target_pos = static_cast<std::size_t>(target);
            if (target > model_n_past) {
                model_timeline.assign(target_pos, std::nullopt);
                model_signals.clear();
            } else {
                const std::size_t old_offset = timeline_prefix_offset();
                model_timeline.resize(target_pos);
                const std::size_t target_sz =
                    target_pos > old_offset ? target_pos - old_offset : 0U;
                if (model_signals.size() > target_sz) model_signals.resize(target_sz);
            }
            model_n_past = target;
            break;
        }
        case 6: {
            const auto count = *rc::gen::inRange<std::size_t>(0, 8);
            std::vector<Token> prefix;
            prefix.reserve(count);
            for ([[maybe_unused]] const std::size_t i : std::views::iota(std::size_t{0}, count)) {
                prefix.push_back(Token{*rc::gen::inRange<std::int32_t>(0, 1000)});
            }
            RC_ASSERT(state.restore_prefix(prefix).has_value());
            model_timeline.clear();
            for (const Token tok : prefix)
                model_timeline.emplace_back(tok);
            model_signals.clear();
            model_logprobs.clear();
            model_n_past = static_cast<std::int32_t>(count);
            break;
        }
        case 7: {
            const bool matching = *rc::gen::arbitrary<bool>();
            const std::size_t len = matching ? static_cast<std::size_t>(model_n_past)
                                             : static_cast<std::size_t>(model_n_past) + 1;
            std::vector<Token> replacement(len, Token{77});
            const auto res = state.restore_token_history(replacement);
            if (!matching) {
                RC_ASSERT(!res.has_value());
                RC_ASSERT(res.error() == SessionStateError::HistoryLengthMismatch);
            } else {
                RC_ASSERT(res.has_value());
                model_timeline.clear();
                for (const Token tok : replacement)
                    model_timeline.emplace_back(tok);
            }
            break;
        }
        case 8: {
            state.record_verify_in_place();
            ++model_rollbacks.in_place;
            break;
        }
        case 9: {
            state.record_verify_checkpointed();
            ++model_rollbacks.checkpointed;
            break;
        }
        case 10: {
            state.mark_reset_required();
            model_reset_required = true;
            break;
        }
        case 11: {
            if (*rc::gen::arbitrary<bool>()) {
                state.reset();
                model_n_past = model_borrowed.value_or(0);
                if (model_borrowed.has_value()) {
                    const auto target_pos = static_cast<std::size_t>(*model_borrowed);
                    if (model_timeline.size() < target_pos) {
                        model_timeline.assign(target_pos, std::nullopt);
                    } else {
                        model_timeline.resize(target_pos);
                    }
                } else {
                    model_timeline.clear();
                }
                model_signals.clear();
                model_logprobs.clear();
                model_rollbacks = {};
                model_reset_required = false;
            } else {
                state.clear_for_non_chat_workload();
                model_n_past = 0;
                model_timeline.clear();
                model_signals.clear();
                model_logprobs.clear();
            }
            break;
        }
        default: break;
        }

        const std::size_t offset = timeline_prefix_offset();
        std::vector<Token> expected_tokens;
        for (const std::size_t i : std::views::iota(std::size_t{0}, model_timeline.size())) {
            if (i < offset) {
                RC_ASSERT(!model_timeline[i].has_value());
            } else {
                RC_ASSERT(model_timeline[i].has_value());
                expected_tokens.push_back(*model_timeline[i]);
            }
        }
        RC_ASSERT(offset + expected_tokens.size() == model_timeline.size());

        RC_ASSERT(state.position() == pos(model_n_past));
        RC_ASSERT(state.position().as_size() == model_timeline.size());
        RC_ASSERT(state.borrowed_prefix_tokens().has_value() == model_borrowed.has_value());
        if (model_borrowed.has_value()) {
            RC_ASSERT(*state.borrowed_prefix_tokens() == pos(*model_borrowed));
        }
        RC_ASSERT(state.reset_required() == model_reset_required);
        RC_ASSERT(state.verify_rollbacks() == model_rollbacks);
        RC_ASSERT(std::ranges::equal(state.token_history(), expected_tokens));
        RC_ASSERT(state.signal_history().size() == model_signals.size());
        RC_ASSERT(state.pending_logprobs().size() == model_logprobs.size());
    }
}

} // namespace
