#include "logit_math.h"
#include "logprobs.h"
#include "types.h"

#include <gtest/gtest.h>
#include <rapidcheck.h>
#include <rapidcheck/gtest.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <numbers>
#include <numeric>
#include <random>
#include <ranges>
#include <span>
#include <type_traits>
#include <vector>

namespace {

constexpr float kMasked = -std::numeric_limits<float>::infinity();
constexpr float kPositiveInfinity = std::numeric_limits<float>::infinity();
constexpr float kNaN = std::numeric_limits<float>::quiet_NaN();

template <typename T>
concept TopEntriesOfNamed = requires(const T& result) { result.top_entries(); };
template <typename T>
concept TopEntriesOfTemporary = requires(T result) { std::move(result).top_entries(); };

static_assert(TopEntriesOfNamed<skippy::TokenLogprobs>);
static_assert(!TopEntriesOfTemporary<skippy::TokenLogprobs>);
static_assert(!std::is_default_constructible_v<skippy::TopLogprobCount>);
static_assert(!std::is_constructible_v<skippy::TopLogprobCount, std::uint32_t>);

struct ReferenceResult {
    float logprob = 0.0F;
    std::vector<skippy::TokenLogprob> top;
};

ReferenceResult double_reference(std::span<const float> logits, std::int32_t sampled,
                                 std::uint32_t top_k) {
    float max_logit = kMasked;
    for (const float logit : logits) {
        max_logit = std::max(max_logit, logit);
    }
    double sum_exp = 0.0;
    for (const float logit : logits) {
        sum_exp += std::exp(static_cast<double>(logit) - max_logit);
    }
    const auto score = [logits, max_logit, log_sum = std::log(sum_exp)](std::int32_t id) {
        const double value = logits[static_cast<std::size_t>(id)];
        return static_cast<float>((value - max_logit) - log_sum);
    };
    ReferenceResult out;
    out.logprob = score(sampled);

    std::vector<std::int32_t> order(logits.size());
    std::iota(order.begin(), order.end(), 0);
    std::ranges::stable_sort(order, [&](std::int32_t a, std::int32_t b) {
        return logits[static_cast<std::size_t>(a)] > logits[static_cast<std::size_t>(b)];
    });
    const std::size_t keep = std::min<std::size_t>(top_k, logits.size());
    out.top.reserve(keep);
    for (std::size_t i = 0; i < keep; ++i) {
        const std::int32_t id = order[i];
        out.top.push_back(skippy::TokenLogprob{
            .token = skippy::Token{id},
            .logprob = score(id),
        });
    }
    return out;
}

TEST(LogprobsTest, EqualLargeLogitsEachHaveHalfTheMass) {
    constexpr std::array logits{0x1p60f, 0x1p60f};
    const auto count = skippy::TopLogprobCount::make(2);
    ASSERT_TRUE(count.has_value());
    const auto scores = skippy::compute_token_logprobs(logits, skippy::Token{1}, *count);
    ASSERT_TRUE(scores.has_value());
    EXPECT_NEAR(scores->logprob, -std::numbers::ln2, 1e-7);
    ASSERT_EQ(scores->top_entries().size(), 2U);
    for (const auto& entry : scores->top_entries()) {
        EXPECT_NEAR(entry.logprob, -std::numbers::ln2, 1e-7);
    }
}

void expect_translation_invariance(std::span<const float> row, float offset) {
    SCOPED_TRACE(testing::Message()
                 << "offset=" << offset << " row=" << testing::PrintToString(row));
    std::vector<float> shifted(row.size());
    std::ranges::transform(row, shifted.begin(), [offset](float x) { return x + offset; });
    const auto count = skippy::TopLogprobCount::make(skippy::kMaxTopLogprobs);
    ASSERT_TRUE(count.has_value());
    const auto base = skippy::compute_token_logprobs(row, skippy::Token{1}, *count);
    const auto translated = skippy::compute_token_logprobs(shifted, skippy::Token{1}, *count);
    ASSERT_TRUE(base.has_value());
    ASSERT_TRUE(translated.has_value());
    EXPECT_NEAR(translated->logprob, base->logprob, 1e-6);
    ASSERT_EQ(translated->top_entries().size(), base->top_entries().size());
    for (const auto& [actual, expected] :
         std::views::zip(translated->top_entries(), base->top_entries())) {
        EXPECT_EQ(actual.token, expected.token);
        if (expected.logprob == kMasked) {
            EXPECT_EQ(actual.logprob, kMasked);
        } else {
            EXPECT_NEAR(actual.logprob, expected.logprob, 1e-6);
        }
    }
    for (const auto entropy : {skippy::logit_entropy, skippy::detail::logit_entropy_portable,
                               skippy::logit_entropy_scalar}) {
        const auto original = entropy(row);
        const auto moved = entropy(shifted);
        ASSERT_TRUE(original.has_value());
        ASSERT_TRUE(moved.has_value());
        EXPECT_NEAR(moved->entropy, original->entropy, 1e-6);
    }
}

TEST(LogprobsTest, TranslationPreservesSampledAndTopScoresAndEntropy) {
    // Unit differences are smaller than a float ULP at 2^60. Only translate
    // rows whose finite differences survive the addition exactly.
    for (const float offset : {-0x1p60f, 0x1p60f, -100.0F, 100.0F, 0.5F}) {
        expect_translation_invariance(std::array{0.0F, 0.0F}, offset);
        expect_translation_invariance(std::array{kMasked, 0.0F, 0.0F, 0.0F}, offset);
    }
    for (const float offset : {-100.0F, 100.0F, 0.5F}) {
        expect_translation_invariance(std::array{2.0F, -1.0F, 0.5F}, offset);
        expect_translation_invariance(std::array{1.0F, -0.5F, kMasked, 1.0F}, offset);
    }
}

TEST(LogprobsTest, TopCountAcceptsZeroThroughMaxAndRejectsPastMax) {
    for (std::uint32_t k = 0; k <= skippy::kMaxTopLogprobs; ++k) {
        const auto count = skippy::TopLogprobCount::make(k);
        ASSERT_TRUE(count.has_value());
        EXPECT_EQ(count->value(), k);
    }
    for (const std::uint32_t invalid :
         {skippy::kMaxTopLogprobs + 1, 100U, std::numeric_limits<std::uint32_t>::max()}) {
        const auto count = skippy::TopLogprobCount::make(invalid);
        ASSERT_FALSE(count.has_value());
        EXPECT_EQ(count.error(), skippy::LogprobError::TopCountTooLarge);
    }
}

TEST(LogprobsTest, RejectsEmptyAndOutOfRangeToken) {
    const auto top0 = skippy::TopLogprobCount::make(0);
    ASSERT_TRUE(top0.has_value());

    const auto empty = skippy::compute_token_logprobs({}, skippy::Token{0}, *top0);
    ASSERT_FALSE(empty.has_value());
    EXPECT_EQ(empty.error(), skippy::LogprobError::EmptyLogits);

    const std::array<float, 4> logits{1.0F, 2.0F, 3.0F, 4.0F};
    for (const std::int32_t bad : {-1, -100, 4, 5, 1000}) {
        const auto res = skippy::compute_token_logprobs(logits, skippy::Token{bad}, *top0);
        ASSERT_FALSE(res.has_value());
        EXPECT_EQ(res.error(), skippy::LogprobError::TokenOutOfRange);
    }
}

TEST(LogprobsTest, RejectsNaNPlusInfinityAndAllMaskedRows) {
    const auto top5 = skippy::TopLogprobCount::make(5);
    ASSERT_TRUE(top5.has_value());

    constexpr std::size_t n = 5003;
    const std::vector<float> all_masked(n, kMasked);
    const auto masked_res = skippy::compute_token_logprobs(all_masked, skippy::Token{0}, *top5);
    ASSERT_FALSE(masked_res.has_value());
    EXPECT_EQ(masked_res.error(), skippy::LogprobError::NonFiniteLogits);

    for (const std::size_t pos : {std::size_t{0}, std::size_t{17}, std::size_t{4095},
                                  std::size_t{4096}, std::size_t{5000}, n - 1}) {
        for (const float poison : {kNaN, kPositiveInfinity}) {
            std::vector<float> logits(n, 0.0F);
            logits[pos] = poison;
            const auto res = skippy::compute_token_logprobs(logits, skippy::Token{0}, *top5);
            ASSERT_FALSE(res.has_value());
            EXPECT_EQ(res.error(), skippy::LogprobError::NonFiniteLogits);
        }
    }
}

TEST(LogprobsTest, MatchesDoubleReferenceAcrossSizesTopCountsAndExtremes) {
    std::mt19937 rng(12345);
    std::normal_distribution<float> normal(0.0F, 2.0F);

    for (const std::size_t vocab : {std::size_t{1}, std::size_t{7}, std::size_t{25},
                                    std::size_t{4096}, std::size_t{4097}, std::size_t{32000}}) {
        std::vector<float> logits(vocab);
        std::ranges::generate(logits, [&] { return normal(rng); });

        for (const std::uint32_t k : {0U, 1U, 5U, 20U}) {
            const auto top_k = skippy::TopLogprobCount::make(k);
            ASSERT_TRUE(top_k.has_value());
            const std::int32_t sampled = static_cast<std::int32_t>(vocab / 2);
            const auto res = skippy::compute_token_logprobs(logits, skippy::Token{sampled}, *top_k);
            ASSERT_TRUE(res.has_value());

            const ReferenceResult ref = double_reference(logits, sampled, k);
            EXPECT_EQ(res->token, skippy::Token{sampled});
            EXPECT_NEAR(res->logprob, ref.logprob, 1e-5F);
            const auto entries = res->top_entries();
            ASSERT_EQ(entries.size(), ref.top.size());
            for (std::size_t i = 0; i < entries.size(); ++i) {
                EXPECT_EQ(entries[i].token, ref.top[i].token);
                EXPECT_NEAR(entries[i].logprob, ref.top[i].logprob, 1e-5F);
            }
        }
    }

    const std::array<float, 5> extreme{1000.0F, 999.0F, -1000.0F,
                                       -std::numeric_limits<float>::max(), kMasked};
    const auto top5 = skippy::TopLogprobCount::make(5);
    ASSERT_TRUE(top5.has_value());
    const auto res = skippy::compute_token_logprobs(extreme, skippy::Token{1}, *top5);
    ASSERT_TRUE(res.has_value());
    const ReferenceResult ref = double_reference(extreme, 1, 5);
    EXPECT_NEAR(res->logprob, ref.logprob, 1e-5F);
    const auto entries = res->top_entries();
    ASSERT_EQ(entries.size(), 5U);
    EXPECT_EQ(entries[0].token, skippy::Token{0});
    EXPECT_EQ(entries[1].token, skippy::Token{1});
    EXPECT_EQ(entries[2].token, skippy::Token{2});
    EXPECT_EQ(entries[3].token, skippy::Token{3});
    EXPECT_EQ(entries[4].token, skippy::Token{4});
    EXPECT_EQ(entries[4].logprob, kMasked);
}

TEST(LogprobsTest, MaskedSampledTokenRecordsNegativeInfinity) {
    const std::array<float, 4> logits{2.0F, 1.0F, kMasked, 0.0F};
    const auto top3 = skippy::TopLogprobCount::make(3);
    ASSERT_TRUE(top3.has_value());
    const auto res = skippy::compute_token_logprobs(logits, skippy::Token{2}, *top3);
    ASSERT_TRUE(res.has_value());
    EXPECT_EQ(res->token, skippy::Token{2});
    EXPECT_EQ(res->logprob, kMasked);
    const auto entries = res->top_entries();
    ASSERT_EQ(entries.size(), 3U);
    EXPECT_EQ(entries[0].token, skippy::Token{0});
    EXPECT_EQ(entries[1].token, skippy::Token{1});
    EXPECT_EQ(entries[2].token, skippy::Token{3});
}

TEST(LogprobsTest, TiesPreserveSmallerTokenId) {
    const std::array<float, 6> tied{2.0F, 5.0F, 5.0F, 5.0F, 3.0F, 5.0F};
    const auto top3 = skippy::TopLogprobCount::make(3);
    ASSERT_TRUE(top3.has_value());
    const auto res = skippy::compute_token_logprobs(tied, skippy::Token{0}, *top3);
    ASSERT_TRUE(res.has_value());
    const auto entries = res->top_entries();
    ASSERT_EQ(entries.size(), 3U);
    EXPECT_EQ(entries[0].token, skippy::Token{1});
    EXPECT_EQ(entries[1].token, skippy::Token{2});
    EXPECT_EQ(entries[2].token, skippy::Token{3});

    const std::vector<float> all_equal(30, 4.0F);
    const auto top5 = skippy::TopLogprobCount::make(5);
    ASSERT_TRUE(top5.has_value());
    const auto equal_res = skippy::compute_token_logprobs(all_equal, skippy::Token{17}, *top5);
    ASSERT_TRUE(equal_res.has_value());
    const auto equal_entries = equal_res->top_entries();
    ASSERT_EQ(equal_entries.size(), 5U);
    for (std::size_t i = 0; i < 5; ++i) {
        EXPECT_EQ(equal_entries[i].token, skippy::Token{static_cast<std::int32_t>(i)});
    }

    const std::array<float, 4> displaced{4.0F, 4.0F, 6.0F, 4.0F};
    const auto top2 = skippy::TopLogprobCount::make(2);
    ASSERT_TRUE(top2.has_value());
    const auto disp_res = skippy::compute_token_logprobs(displaced, skippy::Token{2}, *top2);
    ASSERT_TRUE(disp_res.has_value());
    ASSERT_EQ(disp_res->top_entries().size(), 2U);
    EXPECT_EQ(disp_res->top_entries()[0].token, skippy::Token{2});
    EXPECT_EQ(disp_res->top_entries()[1].token, skippy::Token{0});
}

RC_GTEST_PROP(LogprobsProperty, MatchesDoubleReferenceAndOrdersDescendingWithSmallestTokenTieBreak,
              ()) {
    const std::size_t vocab = *rc::gen::inRange<std::size_t>(1, 300);
    const std::uint32_t k = *rc::gen::inRange<std::uint32_t>(0, skippy::kMaxTopLogprobs + 1);
    const std::int32_t sampled =
        static_cast<std::int32_t>(*rc::gen::inRange<std::size_t>(0, vocab));
    std::vector<float> logits(vocab);
    for (float& v : logits) {
        v = static_cast<float>(*rc::gen::inRange<int>(-500, 501)) * 0.1F;
    }

    const auto top_k = skippy::TopLogprobCount::make(k);
    RC_ASSERT(top_k.has_value());
    const auto res = skippy::compute_token_logprobs(logits, skippy::Token{sampled}, *top_k);
    RC_ASSERT(res.has_value());

    const ReferenceResult ref = double_reference(logits, sampled, k);
    RC_ASSERT(std::abs(res->logprob - ref.logprob) < 1e-4F);
    const auto entries = res->top_entries();
    RC_ASSERT(entries.size() == ref.top.size());
    for (std::size_t i = 0; i < entries.size(); ++i) {
        RC_ASSERT(entries[i].token == ref.top[i].token);
        RC_ASSERT(std::abs(entries[i].logprob - ref.top[i].logprob) < 1e-4F);
    }
}

} // namespace
