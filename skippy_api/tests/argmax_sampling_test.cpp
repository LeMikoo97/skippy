#include "argmax_sampling.h"

#include <gtest/gtest.h>

#include <array>
#include <cstddef>
#include <limits>
#include <optional>
#include <span>
#include <string>
#include <utility>
#include <vector>

namespace {

using skippy::ArgmaxEligibility;
using skippy::ArgmaxPlan;
using skippy::LogitBias;
using skippy::SamplerKind;
using skippy::Token;

constexpr float kNaN = std::numeric_limits<float>::quiet_NaN();
constexpr float kInf = std::numeric_limits<float>::infinity();

TEST(ArgmaxSampling, ZeroValuePolicyOnTheDefaultChainSelectsArgmax) {
    EXPECT_TRUE(skippy::selects_argmax(ArgmaxEligibility{}));
}

TEST(ArgmaxSampling, PositiveOrNaNTemperatureIsNotArgmax) {
    ArgmaxEligibility knobs{};
    knobs.temperature = 0.7f;
    EXPECT_FALSE(skippy::selects_argmax(knobs));
    knobs.temperature = kNaN;
    // The native guard is !(temperature <= 0), so NaN fails it too.
    EXPECT_FALSE(skippy::selects_argmax(knobs));
}

TEST(ArgmaxSampling, DynatempAndMirostatDisqualify) {
    ArgmaxEligibility dynatemp{};
    dynatemp.dynatemp_range = 0.1f;
    EXPECT_FALSE(skippy::selects_argmax(dynatemp));
    ArgmaxEligibility mirostat{};
    mirostat.mirostat_mode = 2;
    EXPECT_FALSE(skippy::selects_argmax(mirostat));
}

TEST(ArgmaxSampling, CustomOrderMustIncludeTheTemperatureSampler) {
    const std::array<SamplerKind, 2> chain{SamplerKind::top_k, SamplerKind::min_p};
    EXPECT_FALSE(skippy::selects_argmax(ArgmaxEligibility{}, chain));
    const std::array<SamplerKind, 2> with_temperature{SamplerKind::top_k, SamplerKind::temperature};
    EXPECT_TRUE(skippy::selects_argmax(ArgmaxEligibility{}, with_temperature));
}

TEST(ArgmaxSampling, UnknownSamplerKindDisqualifies) {
    const auto rogue = static_cast<SamplerKind>(42);
    const std::array<SamplerKind, 2> chain{rogue, SamplerKind::temperature};
    EXPECT_FALSE(skippy::selects_argmax(ArgmaxEligibility{}, chain));
}

TEST(ArgmaxSampling, ActivePenaltiesBlockAndInertOnesPass) {
    ArgmaxEligibility active{};
    active.penalty_last_n = 64;
    active.repeat_penalty = 1.2f;
    EXPECT_FALSE(skippy::selects_argmax(active));

    // A zero window maps to -1, which disables the penalties sampler, so
    // non-zero penalty factors inside it stay eligible.
    ArgmaxEligibility inert_window{};
    inert_window.penalty_last_n = 0;
    inert_window.presence_penalty = 0.5f;
    inert_window.frequency_penalty = 0.5f;
    EXPECT_TRUE(skippy::selects_argmax(inert_window));

    // A neutral or zero repeat penalty with a live window changes nothing:
    // the chain maps zero to the neutral 1.0.
    ArgmaxEligibility neutral_repeat{};
    neutral_repeat.penalty_last_n = 64;
    EXPECT_TRUE(skippy::selects_argmax(neutral_repeat));

    ArgmaxEligibility active_repeat = neutral_repeat;
    active_repeat.repeat_penalty = 1.2f;
    EXPECT_FALSE(skippy::selects_argmax(active_repeat));
}

TEST(ArgmaxSampling, DryAndTypicalAndXtcFollowTheNativeRules) {
    ArgmaxEligibility dry_active{};
    dry_active.dry_multiplier = 0.8f;
    dry_active.dry_base = 1.5f;
    dry_active.dry_penalty_last_n = 2;
    EXPECT_FALSE(skippy::selects_argmax(dry_active));

    // Typical sampling can drop the top token: the default order skips it
    // outside (0, 1), and that exemption does not travel with a custom order.
    ArgmaxEligibility typical_default{};
    typical_default.typical_p = 0.9f;
    EXPECT_FALSE(skippy::selects_argmax(typical_default));
    ArgmaxEligibility typical_zero{};
    typical_zero.typical_p = 0.0f;
    EXPECT_TRUE(skippy::selects_argmax(typical_zero));
    const std::array<SamplerKind, 2> custom{SamplerKind::typical_p, SamplerKind::temperature};
    EXPECT_FALSE(skippy::selects_argmax(typical_zero, custom));
    ArgmaxEligibility typical_wide{};
    typical_wide.typical_p = 1.0f;
    EXPECT_TRUE(skippy::selects_argmax(typical_wide, custom));

    ArgmaxEligibility xtc_active{};
    xtc_active.xtc_probability = 0.3f;
    xtc_active.xtc_threshold = 0.2f;
    EXPECT_FALSE(skippy::selects_argmax(xtc_active));
}

TEST(ArgmaxSampling, DefaultOrderEndsWithTemperature) {
    static_assert(skippy::default_sampler_order.size() == 9);
    static_assert(skippy::default_sampler_order.back() == SamplerKind::temperature);
}

TEST(ArgmaxSampling, PlainArgmaxWithoutBiases) {
    const ArgmaxPlan plan{std::span<const LogitBias>{}, 3};
    const std::array<float, 3> logits{0.1f, 0.9f, 0.5f};
    const auto token = plan.select_unique(logits);
    ASSERT_TRUE(token.has_value());
    EXPECT_EQ(*token, Token{1});
}

TEST(ArgmaxSampling, RepeatedBiasesApplyInOrderWithoutPreSumming) {
    const std::array<LogitBias, 4> biases{
        LogitBias{.token = Token{0}, .bias = -1e20f},
        LogitBias{.token = Token{1}, .bias = 0.0f},
        LogitBias{.token = Token{0}, .bias = 1.0f},
        LogitBias{.token = Token{-1}, .bias = 4.0f},
    };
    const ArgmaxPlan plan{biases, 2};
    const std::array<float, 2> logits{1e20f, 0.5f};
    const auto token = plan.select_unique(logits);
    ASSERT_TRUE(token.has_value());
    EXPECT_EQ(*token, Token{0});
}

TEST(ArgmaxSampling, TiedOrNaNOrShortInputsYieldNothing) {
    const ArgmaxPlan plan{};
    const std::array<float, 3> tied{3.0f, 1.0f, 3.0f};
    EXPECT_FALSE(plan.select_unique(tied).has_value());
    const std::array<float, 2> with_nan{kNaN, 2.0f};
    EXPECT_FALSE(plan.select_unique(with_nan).has_value());
    const std::array<float, 1> short_span{1.0f};
    const std::array<LogitBias, 1> bias{LogitBias{.token = Token{0}, .bias = 0.5f}};
    const ArgmaxPlan bounded{bias, 2};
    EXPECT_FALSE(bounded.select_unique(short_span).has_value());
}

TEST(ArgmaxSampling, OutOfRangeBiasesAreSkippedAndInRangeOnesApply) {
    const std::array<LogitBias, 2> biases{
        LogitBias{.token = Token{9}, .bias = 100.0f},
        LogitBias{.token = Token{1}, .bias = 10.0f},
    };
    const ArgmaxPlan plan{biases, 2};
    const std::array<float, 2> logits{5.0f, 1.0f};
    const auto token = plan.select_unique(logits);
    ASSERT_TRUE(token.has_value());
    EXPECT_EQ(*token, Token{1});
}

TEST(ArgmaxSampling, EmptyBiasTableBuildsAnEmptyPlan) {
    const ArgmaxPlan plan{std::span<const LogitBias>{}, 16};
    EXPECT_TRUE(plan.empty());
}

/// One plan and the result `select_unique` must produce for it.
struct Case {
    std::string name;
    std::vector<float> logits;
    std::vector<LogitBias> biases;
    std::optional<Token> expected;
};

void expect_cases(const std::vector<Case> cases) {
    for (const Case& item : cases) {
        const ArgmaxPlan plan{item.biases, static_cast<std::int32_t>(item.logits.size())};
        EXPECT_EQ(plan.select_unique(item.logits), item.expected) << item.name;
    }
}

TEST(ArgmaxSampling, BiasedDownMaximumExposesTheRunnerUpOrItsTie) {
    expect_cases({
        Case{.name = "runner-up",
             .logits = {10, 5, 1},
             .biases = {{Token{0}, -6}},
             .expected = Token{1}},
        Case{.name = "still ahead",
             .logits = {10, 5, 1},
             .biases = {{Token{0}, -4}},
             .expected = Token{0}},
        Case{.name = "runner-up tie",
             .logits = {10, 5, 5, 1},
             .biases = {{Token{0}, -6}},
             .expected = std::nullopt},
        Case{.name = "biased ties unbiased",
             .logits = {10, 5},
             .biases = {{Token{0}, -5}},
             .expected = std::nullopt},
        Case{.name = "biased-up ties unbiased",
             .logits = {3, 4},
             .biases = {{Token{0}, 1}},
             .expected = std::nullopt},
        Case{.name = "biased-up wins",
             .logits = {3, 4},
             .biases = {{Token{0}, 1.5f}},
             .expected = Token{0}},
        Case{.name = "zero-sum bias keeps the maximum",
             .logits = {3, 2},
             .biases = {{Token{0}, 1}, {Token{0}, -1}},
             .expected = Token{0}},
        Case{.name = "zero-sum bias ties the maximum",
             .logits = {3, 3},
             .biases = {{Token{0}, 1}, {Token{0}, -1}},
             .expected = std::nullopt},
        Case{.name = "two biased-up entries tie",
             .logits = {1, 2, 3},
             .biases = {{Token{0}, 10}, {Token{1}, 9}},
             .expected = std::nullopt},
    });
}

TEST(ArgmaxSampling, RepeatedBiasesKeepSequentialFloatOrder) {
    // Sequential: (1 + 2^24) loses the 1, so the row's 1.5 wins. Summed or
    // applied in reverse the biases leave 2, and token 0 would win instead.
    expect_cases({
        Case{.name = "sequential",
             .logits = {1, 1.5f},
             .biases = {{Token{0}, 16777216.0f}, {Token{0}, -16777216.0f}, {Token{0}, 1}},
             .expected = Token{1}},
    });
}

TEST(ArgmaxSampling, SkipsBiasesOutsideTheVocabulary) {
    expect_cases({
        Case{.name = "negative",
             .logits = {5, 1},
             .biases = {{Token{-5}, 100}},
             .expected = Token{0}},
        Case{.name = "past the end",
             .logits = {5, 1},
             .biases = {{Token{2}, 100}},
             .expected = Token{0}},
        Case{.name = "only the in-range one applies",
             .logits = {5, 1},
             .biases = {{Token{-1}, 100}, {Token{1}, 10}, {Token{99}, 100}},
             .expected = Token{1}},
    });
}

TEST(ArgmaxSampling, NaNAnywhereYieldsNothing) {
    expect_cases({
        Case{.name = "unbiased", .logits = {kNaN, 2}, .biases = {}, .expected = std::nullopt},
        Case{.name = "biased token's logit",
             .logits = {kNaN, 2},
             .biases = {{Token{0}, 0}},
             .expected = std::nullopt},
        Case{.name = "bias value",
             .logits = {1, 2},
             .biases = {{Token{0}, kNaN}},
             .expected = std::nullopt},
        Case{.name = "later bias value",
             .logits = {1, 2},
             .biases = {{Token{0}, 5}, {Token{0}, kNaN}},
             .expected = std::nullopt},
        Case{.name = "out-of-range bias value",
             .logits = {1, 2},
             .biases = {{Token{7}, kNaN}},
             .expected = Token{1}},
        // Seen by pass two's NaN count alone: a biased entry sits above the raw
        // maximum, so no fallback scan runs.
        Case{.name = "unbiased NaN under a biased-up entry",
             .logits = {kNaN, 2, 1},
             .biases = {{Token{1}, 10}},
             .expected = std::nullopt},
        // The masked peak routes through select_skipping, which must still see it.
        Case{.name = "unbiased NaN beside a masked peak",
             .logits = {10, kNaN, 1},
             .biases = {{Token{0}, -6}},
             .expected = std::nullopt},
        Case{.name = "all NaN", .logits = {kNaN, kNaN}, .biases = {}, .expected = std::nullopt},
    });
}

TEST(ArgmaxSampling, InfiniteInputsYieldNothing) {
    expect_cases({
        Case{.name = "plus infinity", .logits = {kInf, 1}, .biases = {}, .expected = std::nullopt},
        Case{.name = "biased up to infinity",
             .logits = {1, 2},
             .biases = {{Token{0}, kInf}},
             .expected = std::nullopt},
        Case{.name = "infinity minus infinity",
             .logits = {kInf, 2},
             .biases = {{Token{0}, -kInf}},
             .expected = std::nullopt},
        Case{
            .name = "all masked", .logits = {-kInf, -kInf}, .biases = {}, .expected = std::nullopt},
        Case{.name = "masked entries are skipped",
             .logits = {-kInf, 3, -kInf, 2},
             .biases = {},
             .expected = Token{1}},
        Case{.name = "masked biased entry",
             .logits = {-kInf, 3, -kInf, 2},
             .biases = {{Token{0}, 5}},
             .expected = Token{1}},
    });
}

/// A vocabulary of `n` rising logits whose peak sits at `peak`.
std::vector<float> rising_logits(const std::size_t n, const std::size_t peak) {
    std::vector<float> logits(n);
    for (std::size_t index = 0; index < n; ++index)
        logits[index] = static_cast<float>(index);
    logits[peak] = 1e9f;
    return logits;
}

std::vector<LogitBias> biases_on(const std::size_t first, const std::size_t last,
                                 const float bias) {
    std::vector<LogitBias> biases;
    for (std::size_t token = first; token <= last; ++token) {
        biases.push_back(LogitBias{.token = Token{static_cast<std::int32_t>(token)}, .bias = bias});
    }
    return biases;
}

TEST(ArgmaxSampling, SparseAndDensePlansAgree) {
    constexpr std::size_t vocab = skippy::kSparseBiasLimit + 2;
    constexpr std::size_t peak = skippy::kSparseBiasLimit;
    const std::vector<LogitBias> sparse = biases_on(1, skippy::kSparseBiasLimit, 0.0f);
    const std::vector<LogitBias> dense = biases_on(0, skippy::kSparseBiasLimit, 0.0f);
    ASSERT_EQ(sparse.size(), skippy::kSparseBiasLimit);
    ASSERT_EQ(dense.size(), skippy::kSparseBiasLimit + 1);
    // 2e9 clears the 1e9 peak outright; 60 would vanish into its float spacing.
    std::vector<LogitBias> sparse_down = sparse;
    sparse_down.back().bias = -2e9f;
    std::vector<LogitBias> dense_down = dense;
    dense_down.back().bias = -2e9f;

    expect_cases({
        Case{.name = "sparse keeps the peak",
             .logits = rising_logits(vocab, peak),
             .biases = sparse,
             .expected = Token{static_cast<std::int32_t>(peak)}},
        Case{.name = "dense keeps the peak",
             .logits = rising_logits(vocab, peak),
             .biases = dense,
             .expected = Token{static_cast<std::int32_t>(peak)}},
        Case{.name = "sparse unmasks the runner-up",
             .logits = rising_logits(vocab, peak),
             .biases = sparse_down,
             .expected = Token{static_cast<std::int32_t>(peak + 1)}},
        Case{.name = "dense unmasks the runner-up",
             .logits = rising_logits(vocab, peak),
             .biases = dense_down,
             .expected = Token{static_cast<std::int32_t>(peak + 1)}},
    });
    std::vector<float> tied = rising_logits(vocab, peak);
    tied.back() = 1e9f;
    const ArgmaxPlan plain{std::span<const LogitBias>{}, static_cast<std::int32_t>(vocab)};
    EXPECT_FALSE(plain.select_unique(tied).has_value());
}

TEST(ArgmaxSampling, MaskedPeakBesideABiasedEntryAboveTheRawMaximum) {
    // The biased entry stands clear of everything the raw row can reach, so a
    // masked peak beside it must cost no unbiased scan.
    expect_cases({
        Case{.name = "unique biased winner",
             .logits = {10, 1, 5},
             .biases = {{Token{0}, -6}, {Token{1}, 10}},
             .expected = Token{1}},
        Case{.name = "two-way biased tie",
             .logits = {10, 1, 1},
             .biases = {{Token{0}, -6}, {Token{1}, 10}, {Token{2}, 10}},
             .expected = std::nullopt},
        Case{.name = "biased to infinity",
             .logits = {10, 1},
             .biases = {{Token{0}, -6}, {Token{1}, kInf}},
             .expected = std::nullopt},
        Case{.name = "unbiased NaN",
             .logits = {10, kNaN, 1},
             .biases = {{Token{0}, -6}, {Token{1}, 10}},
             .expected = std::nullopt},
    });
    // The A/B row itself: a plain peak at 100 ties 151001, which a bias masks
    // down, while 151000 is biased far above both.
    std::vector<float> row(151936, 0.0f);
    row[100] = 4.0f;
    row[151000] = 3.0f;
    row[151001] = 4.0f;
    expect_cases({
        Case{.name = "A/B row",
             .logits = row,
             .biases = {{Token{151000}, 50.0f}, {Token{151001}, -1.0f}, {Token{151000}, 0.25f}},
             .expected = Token{151000}},
    });
}

/// A zero row of `width` logits with the listed offsets overwritten.
std::vector<float> row_with(const std::size_t width,
                            const std::vector<std::pair<std::size_t, float>>& at) {
    std::vector<float> logits(width, 0.0f);
    for (const auto& [index, value] : at)
        logits[index] = value;
    return logits;
}

TEST(ArgmaxSampling, TileBoundariesInLargeRows) {
    // Mirrors select_sparse's tile width, which these widths straddle.
    constexpr std::size_t tile = 1024;
    for (const std::size_t width : {tile - 1, tile, tile + 1}) {
        SCOPED_TRACE("width = " + std::to_string(width));
        const ArgmaxPlan plan{std::span<const LogitBias>{}, static_cast<std::int32_t>(width)};
        for (const std::size_t peak :
             {std::size_t{0}, std::size_t{1}, tile - 2, tile - 1, tile, width - 1}) {
            if (peak >= width) continue;
            SCOPED_TRACE("peak = " + std::to_string(peak));
            const std::vector<float> logits = rising_logits(width, peak);
            EXPECT_EQ(plan.select_unique(logits), Token{static_cast<std::int32_t>(peak)});
            std::vector<float> with_nan = logits;
            with_nan[peak] = kNaN;
            EXPECT_FALSE(plan.select_unique(with_nan).has_value());
        }
    }
    // Hits around the boundary between two tiles: a tie spans them, a lower
    // second tile never counts, and a higher one replaces the first tile's.
    const auto at = static_cast<std::int32_t>(tile);
    expect_cases({
        Case{.name = "tie across tiles",
             .logits = row_with(tile + 1, {{0, 5}, {tile, 5}}),
             .biases = {},
             .expected = std::nullopt},
        Case{.name = "lower second tile",
             .logits = row_with(tile + 1, {{0, 5}, {tile, 3}}),
             .biases = {},
             .expected = Token{0}},
        Case{.name = "higher second tile",
             .logits = row_with(tile + 1, {{0, 3}, {tile, 5}}),
             .biases = {},
             .expected = Token{at}},
        Case{.name = "adjacent across the boundary",
             .logits = row_with(tile + 1, {{tile - 1, 5}, {tile, 5}}),
             .biases = {},
             .expected = std::nullopt},
        Case{.name = "NaN in the second tile",
             .logits = row_with(tile + 1, {{0, 5}, {tile, kNaN}}),
             .biases = {},
             .expected = std::nullopt},
        Case{.name = "masked in the second tile",
             .logits = row_with(tile + 1, {{0, 5}, {tile, -kInf}}),
             .biases = {},
             .expected = Token{0}},
        Case{.name = "plus infinity in the first tile",
             .logits = row_with(tile + 1, {{0, kInf}, {tile, 1}}),
             .biases = {},
             .expected = std::nullopt},
        Case{.name = "plus infinity in the second tile",
             .logits = row_with(tile + 1, {{0, 1}, {tile, kInf}}),
             .biases = {},
             .expected = std::nullopt},
        Case{.name = "all masked across tiles",
             .logits = std::vector<float>(tile + 1, -kInf),
             .biases = {},
             .expected = std::nullopt},
    });
}

TEST(ArgmaxSampling, LargeVocabularyParity) {
    // 151936 is the real vocabulary size; 151937 leaves a ragged tail past the
    // vector width so both aligned and unaligned remainders are exercised.
    for (const std::size_t vocab : {std::size_t{151936}, std::size_t{151937}}) {
        SCOPED_TRACE("vocab = " + std::to_string(vocab));
        const std::size_t last = vocab - 1;
        for (const std::size_t peak : {std::size_t{0}, std::size_t{1}, std::size_t{15},
                                       std::size_t{16}, std::size_t{17}, last - 1, last}) {
            SCOPED_TRACE("peak = " + std::to_string(peak));
            const std::vector<float> logits = rising_logits(vocab, peak);
            const auto expected = Token{static_cast<std::int32_t>(peak)};
            const std::vector<LogitBias> inert = biases_on(0, 7, 0.0f);
            const ArgmaxPlan plain{std::span<const LogitBias>{}, static_cast<std::int32_t>(vocab)};
            const ArgmaxPlan biased{inert, static_cast<std::int32_t>(vocab)};
            EXPECT_EQ(plain.select_unique(logits), expected);
            EXPECT_EQ(biased.select_unique(logits), expected);
        }
        // One biased-up token, then a dense plan masking the peak, then a tie.
        expect_cases({
            Case{.name = "biased up",
                 .logits = rising_logits(vocab, last),
                 .biases = biases_on(5, 5, 2e9f),
                 .expected = Token{5}},
        });
        std::vector<LogitBias> down = biases_on(0, skippy::kSparseBiasLimit, 0.0f);
        down.push_back(LogitBias{.token = Token{static_cast<std::int32_t>(last)}, .bias = -1e9f});
        expect_cases({
            Case{.name = "dense unmasks the runner-up",
                 .logits = rising_logits(vocab, last),
                 .biases = down,
                 .expected = Token{static_cast<std::int32_t>(last - 1)}},
        });
        std::vector<float> tied = rising_logits(vocab, last);
        tied.front() = 1e9f;
        expect_cases({
            Case{.name = "tied peaks", .logits = tied, .biases = {}, .expected = std::nullopt},
        });
    }
}

} // namespace
