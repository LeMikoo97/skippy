#include "selected_log_probs.h"

#include <gtest/gtest.h>

#include <array>
#include <cmath>
#include <cstddef>
#include <limits>
#include <ranges>
#include <span>
#include <vector>

namespace {

constexpr auto masked = -std::numeric_limits<float>::infinity();
constexpr auto kNaN = std::numeric_limits<float>::quiet_NaN();

skippy::Token token(const std::int32_t id) { return skippy::Token{id}; }

/// Vocabulary widths around the four-lane stride, so every remainder shape runs.
constexpr std::array<std::size_t, 8> kWidths{1, 2, 3, 4, 5, 6, 7, 9};

} // namespace

TEST(SelectedLogProbs, OrdersScoresAndNormalises) {
    const std::array<float, 4> logits = {1000.0F, 999.0F, 998.0F, masked};
    const std::array<skippy::Token, 3> selected = {token(2), token(0), token(1)};
    std::array<float, 3> result = {7, 7, 7};

    ASSERT_TRUE(skippy::detail::selected_log_probabilities(logits, selected, result));

    EXPECT_GT(result[1], result[2]);
    EXPECT_GT(result[2], result[0]);
    EXPECT_NEAR(std::exp(result[0]) + std::exp(result[1]) + std::exp(result[2]), 1.0, 1e-6);
}

TEST(SelectedLogProbs, RejectsTokenOutsideVocabularyWithoutPublishing) {
    const std::array<float, 4> logits = {1000.0F, 999.0F, 998.0F, masked};
    const std::array<skippy::Token, 2> invalid = {token(0), token(4)};
    std::array<float, 2> result = {7, 7};

    EXPECT_FALSE(skippy::detail::selected_log_probabilities(logits, invalid, result));
    EXPECT_FLOAT_EQ(result[0], 7);
    EXPECT_FLOAT_EQ(result[1], 7);
}

TEST(SelectedLogProbs, RejectsEntirelyMaskedRow) {
    const std::array<float, 2> logits = {masked, masked};
    const std::array<skippy::Token, 2> selected = {token(0), token(1)};
    std::array<float, 1> result = {7};

    EXPECT_FALSE(skippy::detail::selected_log_probabilities(logits, selected, result));
    EXPECT_FLOAT_EQ(result[0], 7);
}

TEST(SelectedLogProbs, RejectsNaNRowEntry) {
    const std::array<float, 2> logits = {0.0F, kNaN};
    const std::array<skippy::Token, 2> selected = {token(0), token(1)};
    std::array<float, 1> result = {7};

    EXPECT_FALSE(skippy::detail::selected_log_probabilities(logits, selected, result));
    EXPECT_FLOAT_EQ(result[0], 7);
}

TEST(SelectedLogProbs, RejectsInfiniteRowEntry) {
    const std::array<float, 2> logits = {0.0F, std::numeric_limits<float>::infinity()};
    const std::array<skippy::Token, 2> selected = {token(0), token(1)};
    std::array<float, 1> result = {7};

    EXPECT_FALSE(skippy::detail::selected_log_probabilities(logits, selected, result));
    EXPECT_FLOAT_EQ(result[0], 7);
}

TEST(SelectedLogProbs, RejectsSelectedMaskedTokenWithoutPublishing) {
    const std::array<float, 4> logits = {1000.0F, 999.0F, 998.0F, masked};
    const std::array<skippy::Token, 2> selected = {token(0), token(3)};
    std::array<float, 2> result = {7, 7};

    EXPECT_FALSE(skippy::detail::selected_log_probabilities(logits, selected, result));
    EXPECT_FLOAT_EQ(result[0], 7);
    EXPECT_FLOAT_EQ(result[1], 7);
}

TEST(SelectedLogProbs, RejectsEmptyAndUndersizedOutput) {
    const std::array<float, 2> logits = {1.0F, 0.0F};
    const std::array<skippy::Token, 2> selected = {token(0), token(1)};
    std::array<float, 1> result = {7};

    EXPECT_FALSE(skippy::detail::selected_log_probabilities(logits, {}, result));
    EXPECT_FALSE(
        skippy::detail::selected_log_probabilities(std::span<const float>{}, selected, result));
    EXPECT_FALSE(skippy::detail::selected_log_probabilities(logits, selected, {}));
}

TEST(SelectedLogProbs, RejectsSelectionBeyondTheBoundedMaximum) {
    const std::array<float, 2> logits = {1.0F, 0.0F};
    const std::array<skippy::Token, skippy::detail::max_selected_tokens + 1> selected{};
    std::array<float, skippy::detail::max_selected_tokens + 1> result{};

    EXPECT_FALSE(skippy::detail::selected_log_probabilities(logits, selected, result));
    EXPECT_FLOAT_EQ(result[0], 0);
}

/// A row of `width` unit logits with `logits[at]` replaced by `value`.
std::vector<float> row_with(const std::size_t width, const std::size_t at, const float value) {
    std::vector<float> logits(width, 1.0F);
    logits[at] = value;
    return logits;
}

TEST(SelectedLogProbs, PassOneRejectsNaNorPlusInfinityAtEveryLanePosition) {
    for (const std::size_t width : kWidths) {
        // Every offset, so each of the four lanes and every tail shape is probed.
        for (const std::size_t at : std::views::iota(std::size_t{0}, width)) {
            SCOPED_TRACE("width = " + std::to_string(width) + ", at = " + std::to_string(at));
            for (const float value : {kNaN, std::numeric_limits<float>::infinity()}) {
                const std::vector<float> logits = row_with(width, at, value);
                const std::array<skippy::Token, 1> selected = {token(0)};
                std::array<float, 1> result = {7};
                EXPECT_FALSE(skippy::detail::selected_log_probabilities(logits, selected, result));
                EXPECT_FLOAT_EQ(result[0], 7);
            }
        }
    }
}

TEST(SelectedLogProbs, PassOneTreatsMinusInfinityAsMaskedNotInvalid) {
    for (const std::size_t width : kWidths) {
        SCOPED_TRACE("width = " + std::to_string(width));
        const std::vector<float> all_masked(width, masked);
        const std::array<skippy::Token, 1> first = {token(0)};
        std::array<float, 1> result = {7};
        EXPECT_FALSE(skippy::detail::selected_log_probabilities(all_masked, first, result));
        EXPECT_FLOAT_EQ(result[0], 7);

        if (width < 2) continue;
        const std::size_t at = width / 2;
        const std::vector<float> partly_masked = row_with(width, at, masked);
        const std::array<skippy::Token, 1> masked_token = {token(static_cast<std::int32_t>(at))};
        EXPECT_FALSE(
            skippy::detail::selected_log_probabilities(partly_masked, masked_token, result));
        EXPECT_FLOAT_EQ(result[0], 7);

        const std::array<skippy::Token, 1> live = {token(0)};
        ASSERT_TRUE(skippy::detail::selected_log_probabilities(partly_masked, live, result));
        // width - 1 unit logits share the mass equally; the masked one gets none.
        EXPECT_NEAR(std::exp(result[0]), 1.0F / static_cast<float>(width - 1), 1e-6);
    }
}
