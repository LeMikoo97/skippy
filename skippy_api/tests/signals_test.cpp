#include "signals.h"
#include "types.h"

#include <gtest/gtest.h>
#include <rapidcheck.h>
#include <rapidcheck/gtest.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <numbers>
#include <random>
#include <ranges>
#include <span>
#include <type_traits>
#include <vector>

namespace {

constexpr float kMasked = -std::numeric_limits<float>::infinity();
constexpr float kPositiveInfinity = std::numeric_limits<float>::infinity();
constexpr float kNaN = std::numeric_limits<float>::quiet_NaN();

static_assert(!std::is_default_constructible_v<skippy::SignalWindowSize>);
static_assert(!std::is_constructible_v<skippy::SignalWindowSize, std::uint32_t>);
static_assert(std::is_trivially_copyable_v<skippy::SignalWindowSize>);
static_assert(std::is_trivially_copyable_v<skippy::TokenSignal>);
static_assert(std::is_trivially_copyable_v<skippy::GenerationSignalWindow>);
static_assert(skippy::SignalWindowSize::make(0).error() == skippy::SignalError::ZeroWindowSize);
static_assert(skippy::SignalWindowSize::make(8)->value() == 8);

skippy::TokenSignal double_reference(std::span<const float> logits) {
    std::int32_t top_token = 0;
    std::int32_t second_token = 0;
    float top_logit = kMasked;
    float second_logit = kMasked;
    float max_logit = kMasked;

    for (std::size_t i = 0; i < logits.size(); ++i) {
        const float logit = logits[i];
        max_logit = std::max(max_logit, logit);
        const auto token = static_cast<std::int32_t>(i);
        if (logit > top_logit) {
            second_logit = top_logit;
            second_token = top_token;
            top_logit = logit;
            top_token = token;
        } else if (logit > second_logit) {
            second_logit = logit;
            second_token = token;
        }
    }

    double sum_exp = 0.0;
    for (const float logit : logits) {
        sum_exp += std::exp(static_cast<double>(logit) - max_logit);
    }
    const auto score = [max_logit, log_sum = std::log(sum_exp)](float logit) {
        return (static_cast<double>(logit) - max_logit) - log_sum;
    };
    double entropy = 0.0;
    for (const float logit : logits) {
        const double logprob = score(logit);
        const double prob = std::exp(logprob);
        if (prob != 0.0) {
            entropy -= prob * logprob;
        }
    }

    const auto top_logprob = static_cast<float>(score(top_logit));
    const auto second_logprob = static_cast<float>(score(second_logit));
    return skippy::TokenSignal{
        .entropy = static_cast<float>(std::max(0.0, entropy)),
        .top_logprob = top_logprob,
        .second_logprob = second_logprob,
        .margin = top_logprob - second_logprob,
        .top_token = skippy::Token{top_token},
        .second_token = skippy::Token{second_token},
    };
}

skippy::SignalWindowSize make_window(std::uint32_t size) {
    const auto window = skippy::SignalWindowSize::make(size);
    if (!window) std::abort();
    return *window;
}

TEST(SignalsTest, EqualLargeLogitsSplitTheMassBetweenBothTokens) {
    constexpr std::array logits{0x1p60f, 0x1p60f};
    const auto signal = skippy::compute_token_signal(logits);
    ASSERT_TRUE(signal.has_value());
    EXPECT_NEAR(signal->top_logprob, -std::numbers::ln2, 1e-7);
    EXPECT_NEAR(signal->second_logprob, -std::numbers::ln2, 1e-7);
    EXPECT_NEAR(signal->entropy, std::numbers::ln2, 1e-7);
}

TEST(SignalsTest, WindowSizeRejectsZeroAndAcceptsPositive) {
    const auto zero = skippy::SignalWindowSize::make(0);
    ASSERT_FALSE(zero.has_value());
    EXPECT_EQ(zero.error(), skippy::SignalError::ZeroWindowSize);

    for (const std::uint32_t size : {1U, 16U, std::numeric_limits<std::uint32_t>::max()}) {
        const auto valid = skippy::SignalWindowSize::make(size);
        ASSERT_TRUE(valid.has_value());
        EXPECT_EQ(valid->value(), size);
    }
    EXPECT_EQ(make_window(4), make_window(4));
    EXPECT_NE(make_window(4), make_window(5));
}

TEST(SignalsTest, RejectsEmptyNaNPlusInfinityAndAllMaskedRows) {
    const auto empty = skippy::compute_token_signal({});
    ASSERT_FALSE(empty.has_value());
    EXPECT_EQ(empty.error(), skippy::SignalError::EmptyLogits);

    constexpr std::size_t n = 5003;
    const std::vector<float> all_masked(n, kMasked);
    const auto masked_res = skippy::compute_token_signal(all_masked);
    ASSERT_FALSE(masked_res.has_value());
    EXPECT_EQ(masked_res.error(), skippy::SignalError::NonFiniteLogits);

    for (const std::size_t pos : {std::size_t{0}, std::size_t{17}, std::size_t{4095},
                                  std::size_t{4096}, std::size_t{5000}, n - 1}) {
        for (const float poison : {kNaN, kPositiveInfinity}) {
            std::vector<float> logits(n, 0.0F);
            logits[pos] = poison;
            const auto res = skippy::compute_token_signal(logits);
            ASSERT_FALSE(res.has_value());
            EXPECT_EQ(res.error(), skippy::SignalError::NonFiniteLogits);
        }
    }
}

TEST(SignalsTest, HandlesSingleTokenAndSingleUnmaskedVocabularies) {
    const std::array<float, 1> single{3.5F};
    const auto res_single = skippy::compute_token_signal(single);
    ASSERT_TRUE(res_single.has_value());
    EXPECT_EQ(res_single->entropy, 0.0F);
    EXPECT_EQ(res_single->top_logprob, 0.0F);
    EXPECT_EQ(res_single->second_logprob, kMasked);
    EXPECT_EQ(res_single->margin, kPositiveInfinity);
    EXPECT_EQ(res_single->top_token, skippy::Token{0});
    EXPECT_EQ(res_single->second_token, skippy::Token{0});

    const std::array<float, 3> masked_pair{kMasked, 2.0F, kMasked};
    const auto res_masked = skippy::compute_token_signal(masked_pair);
    ASSERT_TRUE(res_masked.has_value());
    EXPECT_EQ(res_masked->entropy, 0.0F);
    EXPECT_EQ(res_masked->top_logprob, 0.0F);
    EXPECT_EQ(res_masked->second_logprob, kMasked);
    EXPECT_EQ(res_masked->margin, kPositiveInfinity);
    EXPECT_EQ(res_masked->top_token, skippy::Token{1});
    EXPECT_EQ(res_masked->second_token, skippy::Token{0});
}

TEST(SignalsTest, TieBreakingMatchesLegacySmallestTokenOrder) {
    const std::array<float, 6> tied{2.0F, 5.0F, 5.0F, 5.0F, 3.0F, 5.0F};
    const auto res = skippy::compute_token_signal(tied);
    ASSERT_TRUE(res.has_value());
    EXPECT_EQ(res->top_token, skippy::Token{1});
    EXPECT_EQ(res->second_token, skippy::Token{2});
    EXPECT_EQ(res->margin, 0.0F);

    const std::array<float, 4> displaced{4.0F, 4.0F, 6.0F, 4.0F};
    const auto disp = skippy::compute_token_signal(displaced);
    ASSERT_TRUE(disp.has_value());
    EXPECT_EQ(disp->top_token, skippy::Token{2});
    EXPECT_EQ(disp->second_token, skippy::Token{0});

    const std::vector<float> all_equal(12, 4.0F);
    const auto eq = skippy::compute_token_signal(all_equal);
    ASSERT_TRUE(eq.has_value());
    EXPECT_EQ(eq->top_token, skippy::Token{0});
    EXPECT_EQ(eq->second_token, skippy::Token{1});
    EXPECT_NEAR(eq->entropy, std::log(12.0F), 1e-5F);
}

TEST(SignalsTest, MatchesDoubleReferenceAcrossSizesAndExtremes) {
    std::mt19937 rng(12345);
    std::normal_distribution<float> normal(0.0F, 2.0F);

    for (const std::size_t vocab : {std::size_t{2}, std::size_t{7}, std::size_t{25},
                                    std::size_t{4096}, std::size_t{4097}, std::size_t{32000}}) {
        std::vector<float> logits(vocab);
        std::ranges::generate(logits, [&] { return normal(rng); });

        const auto res = skippy::compute_token_signal(logits);
        ASSERT_TRUE(res.has_value());
        const skippy::TokenSignal ref = double_reference(logits);
        EXPECT_EQ(res->top_token, ref.top_token);
        EXPECT_EQ(res->second_token, ref.second_token);
        EXPECT_NEAR(res->entropy, ref.entropy, 1e-4F);
        EXPECT_NEAR(res->top_logprob, ref.top_logprob, 1e-4F);
        EXPECT_NEAR(res->second_logprob, ref.second_logprob, 1e-4F);
        EXPECT_NEAR(res->margin, ref.margin, 1e-4F);
    }

    const std::array<float, 5> extreme{1000.0F, 999.0F, -1000.0F,
                                       -std::numeric_limits<float>::max(), kMasked};
    const auto res = skippy::compute_token_signal(extreme);
    ASSERT_TRUE(res.has_value());
    const skippy::TokenSignal ref = double_reference(extreme);
    EXPECT_EQ(res->top_token, ref.top_token);
    EXPECT_EQ(res->second_token, ref.second_token);
    EXPECT_NEAR(res->entropy, ref.entropy, 1e-4F);
    EXPECT_NEAR(res->top_logprob, ref.top_logprob, 1e-4F);
    EXPECT_NEAR(res->second_logprob, ref.second_logprob, 1e-4F);
    EXPECT_NEAR(res->margin, ref.margin, 1e-4F);
}

RC_GTEST_PROP(SignalsProperty, MatchesDoubleReferenceWithinTolerance, ()) {
    const std::size_t vocab = *rc::gen::inRange<std::size_t>(1, 300);
    std::vector<float> logits(vocab);
    for (float& v : logits) {
        v = static_cast<float>(*rc::gen::inRange<int>(-500, 501)) * 0.1F;
    }

    const auto res = skippy::compute_token_signal(logits);
    RC_ASSERT(res.has_value());
    const skippy::TokenSignal ref = double_reference(logits);
    RC_ASSERT(res->top_token == ref.top_token);
    RC_ASSERT(res->second_token == ref.second_token);
    RC_ASSERT(std::abs(res->entropy - ref.entropy) < 1e-4F);
    RC_ASSERT(std::abs(res->top_logprob - ref.top_logprob) < 1e-4F);
    if (std::isfinite(ref.second_logprob)) {
        RC_ASSERT(std::abs(res->second_logprob - ref.second_logprob) < 1e-4F);
        RC_ASSERT(std::abs(res->margin - ref.margin) < 1e-4F);
    } else {
        RC_ASSERT(res->second_logprob == ref.second_logprob);
        RC_ASSERT(res->margin == ref.margin);
    }
}

TEST(SignalsTest, SummarizeSignalWindowRejectsEmptyHistoryAndSlicesTrailingWindow) {
    const auto empty = skippy::summarize_signal_window({}, {}, make_window(4));
    ASSERT_FALSE(empty.has_value());
    EXPECT_EQ(empty.error(), skippy::SignalError::EmptyHistory);

    const std::array<skippy::TokenSignal, 4> signals{
        skippy::TokenSignal{.entropy = 9.0F, .margin = 0.05F},
        skippy::TokenSignal{.entropy = 4.0F, .margin = 1.0F},
        skippy::TokenSignal{.entropy = 4.001F, .margin = 2.0F},
        skippy::TokenSignal{.entropy = 2.0F, .margin = 3.0F},
    };
    const std::array<skippy::Token, 6> tokens{
        skippy::Token{7}, skippy::Token{7}, skippy::Token{1},
        skippy::Token{2}, skippy::Token{2}, skippy::Token{2},
    };

    // Partial window (window 10 > 4 signals): includes all 4 signals and all 6 tokens.
    const auto full = skippy::summarize_signal_window(signals, tokens, make_window(10));
    ASSERT_TRUE(full.has_value());
    EXPECT_EQ(full->token_count, 4U);
    EXPECT_NEAR(full->mean_entropy, (9.0F + 4.0F + 4.001F + 2.0F) / 4.0F, 1e-5F);
    EXPECT_EQ(full->max_entropy, 9.0F);
    EXPECT_NEAR(full->mean_margin, (0.05F + 1.0F + 2.0F + 3.0F) / 4.0F, 1e-5F);
    EXPECT_EQ(full->min_margin, 0.05F);
    // 4.0F is NOT > 4.0F; only 9.0F and 4.001F count.
    EXPECT_EQ(full->high_entropy_count, 2U);
    // Adjacent pairs in [7, 7, 1, 2, 2, 2]: (7,7), (2,2), (2,2) => 3.
    EXPECT_EQ(full->repetition_count, 3U);

    // Trailing window of 3: signals[1..4], tokens[3..6] = [2, 2, 2].
    const auto trailing = skippy::summarize_signal_window(signals, tokens, make_window(3));
    ASSERT_TRUE(trailing.has_value());
    EXPECT_EQ(trailing->token_count, 3U);
    EXPECT_NEAR(trailing->mean_entropy, (4.0F + 4.001F + 2.0F) / 3.0F, 1e-5F);
    EXPECT_EQ(trailing->max_entropy, 4.001F);
    EXPECT_NEAR(trailing->mean_margin, (1.0F + 2.0F + 3.0F) / 3.0F, 1e-5F);
    EXPECT_EQ(trailing->min_margin, 1.0F);
    EXPECT_EQ(trailing->high_entropy_count, 1U);
    EXPECT_EQ(trailing->repetition_count, 2U);

    // Window size 1 and empty token history both report 0 repetitions.
    const auto single_window = skippy::summarize_signal_window(signals, tokens, make_window(1));
    ASSERT_TRUE(single_window.has_value());
    EXPECT_EQ(single_window->token_count, 1U);
    EXPECT_EQ(single_window->repetition_count, 0U);

    const auto no_tokens = skippy::summarize_signal_window(signals, {}, make_window(3));
    ASSERT_TRUE(no_tokens.has_value());
    EXPECT_EQ(no_tokens->repetition_count, 0U);
}

} // namespace
