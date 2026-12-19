// The cache-based N-gram proposer, pinned to llama.cpp's: the cases the
// runtime's own suite ran against the native cache
// (crates/skippy-runtime/src/ngram.rs), the window's bounds, the legacy
// guard's arithmetic, and the drafting rules the facade keeps - longest
// match first, the lax thresholds, a null successor.
#include "ngram_cache.h"

#include <gmock/gmock.h>
#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdlib>
#include <initializer_list>
#include <iterator>
#include <limits>
#include <span>
#include <type_traits>
#include <utility>
#include <vector>

namespace {

using skippy::kNgramMax;
using skippy::kNgramMin;
using skippy::kNgramStaticMinHistory;
using skippy::NgramCache;
using skippy::NgramError;
using skippy::NgramWindow;
using skippy::Token;
using skippy::detail::ngram_history_fits;
using ::testing::ElementsAre;
using ::testing::IsEmpty;

// The header's pins (TYPE-RULES.md §3.4), repeated where a failure names its test.
static_assert(!std::is_default_constructible_v<NgramWindow>);
static_assert(!std::is_constructible_v<NgramWindow, std::uint16_t, std::uint16_t>);
static_assert(!std::is_copy_constructible_v<NgramCache>);
static_assert(std::is_nothrow_move_constructible_v<NgramCache>);
static_assert(kNgramMin == 1);
static_assert(kNgramMax == 4);
static_assert(kNgramStaticMinHistory == 2);

// A fixture's bounds are valid by construction; anything else is a crash, not a skip.
NgramWindow valid_window(std::uint16_t min_len, std::uint16_t max_len) {
    const auto window = NgramWindow::make(min_len, max_len);
    if (!window) std::abort();
    return *window;
}

std::vector<Token> tokens(std::initializer_list<std::int32_t> ids) {
    std::vector<Token> out;
    std::ranges::transform(ids, std::back_inserter(out), [](std::int32_t id) { return Token{id}; });
    return out;
}

// What the cache drafts after `prefix`, as plain token ids.
std::vector<std::int32_t> draft_after(const NgramCache& cache,
                                      std::initializer_list<std::int32_t> prefix,
                                      std::uint16_t max_draft) {
    const auto drafted = cache.draft_after(tokens(prefix), max_draft);
    std::vector<std::int32_t> ids;
    std::ranges::transform(drafted, std::back_inserter(ids),
                           [](Token token) { return std::to_underlying(token); });
    return ids;
}

TEST(NgramWindow, MakeAcceptsEveryBoundedRange) {
    struct Bounds {
        std::uint16_t min_len;
        std::uint16_t max_len;
    };
    for (const auto& [min_len, max_len] :
         {Bounds{1, 1}, Bounds{1, 4}, Bounds{2, 2}, Bounds{4, 4}, Bounds{2, 3}}) {
        const auto window = NgramWindow::make(min_len, max_len);
        ASSERT_TRUE(window.has_value());
        EXPECT_EQ(window->min(), min_len);
        EXPECT_EQ(window->max(), max_len);
    }
}

TEST(NgramWindow, MakeRejectsEverythingElse) {
    struct Bounds {
        std::uint16_t min_len;
        std::uint16_t max_len;
    };
    // Below kNgramMin, above kNgramMax, inverted, and both at once.
    for (const auto& [min_len, max_len] :
         {Bounds{0, 1}, Bounds{0, 4}, Bounds{1, 5}, Bounds{4, 5}, Bounds{2, 1}, Bounds{5, 5}}) {
        const auto window = NgramWindow::make(min_len, max_len);
        ASSERT_FALSE(window.has_value());
        EXPECT_EQ(window.error(), NgramError::InvalidWindow);
    }
}

// crates/skippy-runtime/src/ngram.rs: the same history drafts the same tokens,
// and a provisional prefix leaves the committed state alone.
TEST(NgramCache, DraftsFromCommittedHistoryAndNeverMutatesForAPrefix) {
    NgramCache cache{valid_window(2, 2)};
    ASSERT_TRUE(cache.reset(tokens({1, 2, 3, 1, 2, 3, 1, 2})).has_value());

    EXPECT_THAT(draft_after(cache, {}, 2), ElementsAre(3, 1));
    EXPECT_THAT(draft_after(cache, {9}, 2), IsEmpty());
    EXPECT_THAT(draft_after(cache, {}, 2), ElementsAre(3, 1));
}

// crates/skippy-runtime/src/ngram.rs: appended tokens extend the history the drafts read.
TEST(NgramCache, AppendExtendsTheCommittedHistory) {
    NgramCache cache{valid_window(2, 2)};
    ASSERT_TRUE(cache.reset(tokens({1, 9, 7, 1, 9, 7, 1})).has_value());

    EXPECT_THAT(draft_after(cache, {9}, 1), ElementsAre(7));
    ASSERT_TRUE(cache.append(tokens({9, 7, 1})).has_value());
    EXPECT_THAT(draft_after(cache, {9}, 1), ElementsAre(7));
}

TEST(NgramCache, AppendCountsTheNGramsSpanningTheOldEnd) {
    NgramCache cache{valid_window(1, 1)};
    ASSERT_TRUE(cache.reset(tokens({3, 4, 5, 3, 4, 5})).has_value());
    // `5 -> 3` was seen once: below the one-gram threshold of two.
    EXPECT_THAT(draft_after(cache, {5}, 1), IsEmpty());

    ASSERT_TRUE(cache.append(tokens({3, 4, 6})).has_value());
    // The second `5 -> 3` is the old end's `5` followed by the first appended token.
    EXPECT_THAT(draft_after(cache, {5}, 1), ElementsAre(3));
    EXPECT_THAT(draft_after(cache, {3}, 2), ElementsAre(4, 5));
}

TEST(NgramCache, ResetForgetsThePreviousHistory) {
    NgramCache cache{valid_window(1, kNgramMax)};
    ASSERT_TRUE(cache.reset(tokens({1, 2, 3, 1, 2, 3, 1, 2})).has_value());
    EXPECT_THAT(draft_after(cache, {}, 2), ElementsAre(3, 1));

    // An empty append changes nothing; an empty reset clears everything.
    ASSERT_TRUE(cache.append(tokens({})).has_value());
    EXPECT_THAT(draft_after(cache, {}, 2), ElementsAre(3, 1));
    ASSERT_TRUE(cache.reset(tokens({})).has_value());
    EXPECT_THAT(draft_after(cache, {}, 2), IsEmpty());

    ASSERT_TRUE(cache.reset(tokens({7, 7, 7, 7})).has_value());
    EXPECT_THAT(draft_after(cache, {}, 2), ElementsAre(7, 7));
}

TEST(NgramCache, ZeroDraftLimitIsAnEmptyDraft) {
    NgramCache cache{valid_window(1, kNgramMax)};
    ASSERT_TRUE(cache.reset(tokens({1, 2, 3, 1, 2, 3, 1, 2})).has_value());

    EXPECT_THAT(draft_after(cache, {}, 0), IsEmpty());
    EXPECT_EQ(cache.draft_after(std::span<const Token>{}, std::span<Token>{}), 0U);
}

TEST(NgramCache, AHistoryTooShortToHoldAnNGramDraftsNothing) {
    const auto none = draft_after(NgramCache{valid_window(1, kNgramMax)}, {}, 2);
    EXPECT_THAT(none, IsEmpty());

    NgramCache cache{valid_window(1, kNgramMax)};
    ASSERT_TRUE(cache.reset(tokens({5})).has_value());
    // One token of history is below kNgramStaticMinHistory, with or without a prefix.
    EXPECT_THAT(draft_after(cache, {}, 2), IsEmpty());
    EXPECT_THAT(draft_after(cache, {5}, 2), IsEmpty());
}

TEST(NgramCache, ASpanShorterThanTheDraftTakesTheDraftsHead) {
    NgramCache cache{valid_window(1, kNgramMax)};
    ASSERT_TRUE(cache.reset(tokens({1, 2, 3, 1, 2, 3, 1, 2})).has_value());
    // Four is the whole chain this history supports: 2 -> 3 -> 1 -> 2 -> 3.
    ASSERT_THAT(draft_after(cache, {}, 4), ElementsAre(3, 1, 2, 3));

    std::array<Token, 1> head{};
    EXPECT_EQ(cache.draft_after(tokens({}), head), 1U);
    EXPECT_THAT(head, ElementsAre(Token{3}));
    EXPECT_THAT(draft_after(cache, {}, 1), ElementsAre(3));
}

// [6,7,8,9] was always followed by 7, while [7,8,9] was mostly followed by 4:
// the window decides which n-gram answers, the longest that matches first.
TEST(NgramCache, TheLongestMatchingNGramDraftsFirst) {
    const auto history = tokens({5, 7, 8, 9, 4, 5, 7, 8, 9, 4, 5, 7, 8, 9, 4, 5, 7, 8, 9, 4,
                                 6, 7, 8, 9, 7, 6, 7, 8, 9, 7, 6, 7, 8, 9, 7, 6, 7, 8, 9});
    NgramCache four{valid_window(1, 4)};
    ASSERT_TRUE(four.reset(history).has_value());
    EXPECT_THAT(draft_after(four, {}, 1), ElementsAre(7));
    EXPECT_THAT(draft_after(four, {}, 3), ElementsAre(7, 6, 7));

    NgramCache three{valid_window(1, 3)};
    ASSERT_TRUE(three.reset(history).has_value());
    EXPECT_THAT(draft_after(three, {}, 1), ElementsAre(4));

    // [9] is followed by 4 four times and by 7 three: under two thirds.
    NgramCache one{valid_window(1, 1)};
    ASSERT_TRUE(one.reset(history).has_value());
    EXPECT_THAT(draft_after(one, {}, 1), IsEmpty());
}

// The lax thresholds: a one-gram needs two observations and strictly more
// than two thirds of them; a two-gram needs two observations and at least half.
TEST(NgramCache, TheLaxThresholdsGateTheDraft) {
    NgramCache tied{valid_window(1, 1)};
    ASSERT_TRUE(tied.reset(tokens({5, 1, 5, 2})).has_value());
    EXPECT_THAT(draft_after(tied, {}, 1), IsEmpty());

    // Three of five is 60%: under the one-gram's 66.
    NgramCache minority{valid_window(1, 1)};
    ASSERT_TRUE(minority.reset(tokens({7, 9, 5, 9, 5, 9, 6, 9, 5, 9, 6, 9})).has_value());
    EXPECT_THAT(draft_after(minority, {}, 1), IsEmpty());

    // Two of three is 67%: over it, unlike a 2:2 tie.
    NgramCache majority{valid_window(1, 1)};
    ASSERT_TRUE(majority.reset(tokens({5, 1, 5, 2, 5, 1, 5})).has_value());
    EXPECT_THAT(draft_after(majority, {}, 1), ElementsAre(1));

    NgramCache once{valid_window(2, 2)};
    ASSERT_TRUE(once.reset(tokens({7, 3, 4, 5, 9, 9})).has_value());
    EXPECT_THAT(draft_after(once, {3, 4}, 1), IsEmpty());

    // Two of four is exactly half: enough for a two-gram.
    NgramCache half{valid_window(2, 2)};
    ASSERT_TRUE(half.reset(tokens({7, 3, 4, 5, 9, 3, 4, 5, 8, 3, 4, 6, 9, 3, 4, 7})).has_value());
    EXPECT_THAT(draft_after(half, {3, 4}, 1), ElementsAre(5));
}

// The null token is llama.cpp's "no successor" and is never drafted: when it
// leads an n-gram's successors, that n-gram answers nothing. (A vocabulary
// never issues it; a history that held one would also share keys with the
// table's padding, exactly as the legacy's did, so this stays away from one.)
TEST(NgramCache, ANullSuccessorIsNeverDrafted) {
    const auto with_null =
        tokens({1, 9, 5, 2, 9, 5, 3, 9, 5, 7, 8, 9, -1, 7, 8, 9, -1, 7, 8, 9, 5, 7, 8, 9});
    NgramCache null_leads{valid_window(3, 3)};
    ASSERT_TRUE(null_leads.reset(with_null).has_value());
    EXPECT_THAT(draft_after(null_leads, {}, 1), IsEmpty());

    // The same history, with a real token where the null one was, drafts it.
    const auto with_real =
        tokens({1, 9, 5, 2, 9, 5, 3, 9, 5, 7, 8, 9, 4, 7, 8, 9, 4, 7, 8, 9, 5, 7, 8, 9});
    NgramCache real_leads{valid_window(3, 3)};
    ASSERT_TRUE(real_leads.reset(with_real).has_value());
    EXPECT_THAT(draft_after(real_leads, {}, 1), ElementsAre(4));
}

TEST(NgramCache, AMovedCacheDraftsAndTheMovedFromOneIsEmpty) {
    NgramCache cache{valid_window(1, kNgramMax)};
    ASSERT_TRUE(cache.reset(tokens({1, 2, 3, 1, 2, 3, 1, 2})).has_value());

    NgramCache moved{std::move(cache)};
    EXPECT_THAT(draft_after(moved, {}, 2), ElementsAre(3, 1));
    EXPECT_THAT(draft_after(cache, {}, 2), IsEmpty());
}

// The legacy guard's arithmetic, at its boundary: a history plus the new
// tokens up to INT32_MAX tokens is admitted, one more is not. (The guard
// itself needs a history of billions of tokens to reach; its rule is pure.)
TEST(NgramCache, TheHistoryGuardAdmitsUpToTheLastIndexedToken) {
    constexpr auto most_indexed =
        static_cast<std::size_t>(std::numeric_limits<std::int32_t>::max());

    EXPECT_TRUE(ngram_history_fits(0, most_indexed));
    EXPECT_TRUE(ngram_history_fits(most_indexed, 0));
    EXPECT_TRUE(ngram_history_fits(most_indexed - 1, 1));

    EXPECT_FALSE(ngram_history_fits(0, most_indexed + 1));
    EXPECT_FALSE(ngram_history_fits(most_indexed, 1));
    EXPECT_FALSE(ngram_history_fits(most_indexed - 1, 2));
}

} // namespace
