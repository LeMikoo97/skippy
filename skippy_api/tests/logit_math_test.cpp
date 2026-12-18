#include "logit_math.h"

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <functional>
#include <limits>
#include <numbers>
#include <optional>
#include <random>
#include <ranges>
#include <span>
#include <vector>

namespace {

constexpr auto masked = -std::numeric_limits<float>::infinity();
constexpr double kTolerance = 1e-6;
constexpr std::size_t kSizes[] = {1, 4096, 4097, 32000, 128256, 151936, 256000};

using LogSumExp = std::optional<double> (*)(std::span<const float>) noexcept;
using LogitEntropy = std::optional<skippy::LogitEntropy> (*)(std::span<const float>) noexcept;

struct Path {
    const char* name;
    LogSumExp log_sum_exp;
    LogitEntropy logit_entropy;
};

constexpr Path kPaths[] = {
    {.name = "active", .log_sum_exp = skippy::log_sum_exp, .logit_entropy = skippy::logit_entropy},
    {.name = "portable",
     .log_sum_exp = skippy::detail::log_sum_exp_portable,
     .logit_entropy = skippy::detail::logit_entropy_portable},
    {.name = "scalar",
     .log_sum_exp = skippy::log_sum_exp_scalar,
     .logit_entropy = skippy::logit_entropy_scalar},
};

using Fill = void (*)(std::vector<float>& logits);

void fill_uniform(std::vector<float>& logits) {
    std::mt19937 generator(42);
    std::uniform_real_distribution<float> uniform(-10.0F, 10.0F);
    std::ranges::generate(logits, [&] { return uniform(generator); });
}

void fill_normal(std::vector<float>& logits) {
    std::mt19937 generator(42);
    std::normal_distribution<float> normal(0.0F, 1.0F);
    std::ranges::generate(logits, [&] { return normal(generator); });
}

void fill_partially_masked(std::vector<float>& logits) {
    fill_normal(logits);
    for (const std::size_t index : std::views::iota(std::size_t{1}, logits.size())) {
        if (index % 3 == 1) logits[index] = masked;
    }
}

void fill_peaked(std::vector<float>& logits) {
    std::ranges::fill(logits, -80.0F);
    logits[logits.size() / 2] = 80.0F;
}

void fill_single(std::vector<float>& logits) {
    std::ranges::fill(logits, masked);
    logits[0] = 0.5F;
}

// The finite logit lands past a whole masked tile once the row has one.
void fill_late_single(std::vector<float>& logits) {
    std::ranges::fill(logits, masked);
    logits[std::min(logits.size() - 1, std::size_t{4096})] = 0.5F;
}

void fill_tail(std::vector<float>& logits, float drop) {
    std::ranges::fill(logits, drop);
    logits[0] = 0.0F;
}

// {0, 0, far_below} repeating: finite logits whose probability underflows.
void fill_finite_masked(std::vector<float>& logits, float far_below) {
    for (const std::size_t index : std::views::iota(std::size_t{0}, logits.size())) {
        logits[index] = index % 3 == 2 ? far_below : 0.0F;
    }
}

struct Shape {
    const char* name;
    Fill fill;
    bool zero_entropy = false;
};

constexpr Shape kShapes[] = {
    {.name = "uniform", .fill = fill_uniform},
    {.name = "normal", .fill = fill_normal},
    {.name = "peaked", .fill = fill_peaked},
    {.name = "partially_masked", .fill = fill_partially_masked},
    {.name = "single", .fill = fill_single, .zero_entropy = true},
    {.name = "late_single", .fill = fill_late_single, .zero_entropy = true},
    {.name = "tail_12", .fill = [](std::vector<float>& logits) { fill_tail(logits, -12.0F); }},
    {.name = "tail_15", .fill = [](std::vector<float>& logits) { fill_tail(logits, -15.0F); }},
    {.name = "finite_masked",
     .fill = [](std::vector<float>& logits) { fill_finite_masked(logits, -1000.0F); }},
    {.name = "extreme_masked",
     .fill =
         [](std::vector<float>& logits) {
             fill_finite_masked(logits, -std::numeric_limits<float>::max());
         }},
};

double entropy_oracle(std::span<const float> logits) {
    const double maximum = std::ranges::max(logits);
    const auto weight = [maximum](float value) { return std::exp(value - maximum); };
    const double sum =
        std::ranges::fold_left(logits | std::views::transform(weight), 0.0, std::plus<>{});
    return std::ranges::fold_left(logits, 0.0, [weight, sum](double total, float value) {
        const double probability = weight(value) / sum;
        if (probability == 0.0) return total;
        return total - (probability * std::log(probability));
    });
}

TEST(LogitMath, EqualLargeLogitsHaveOneBitOfEntropy) {
    constexpr std::array logits{0x1p60f, 0x1p60f};
    EXPECT_NEAR(entropy_oracle(logits), std::numbers::ln2, kTolerance);
    for (const Path& path : kPaths) {
        SCOPED_TRACE(path.name);
        const auto result = path.logit_entropy(logits);
        ASSERT_TRUE(result.has_value());
        EXPECT_NEAR(result->entropy, std::numbers::ln2, kTolerance);
    }
}

TEST(LogitMath, EveryPathMatchesTheScalarReferenceAndTheTwoPassOracle) {
    for (const std::size_t n : kSizes) {
        for (const Shape& shape : kShapes) {
            std::vector<float> logits(n);
            shape.fill(logits);
            SCOPED_TRACE(testing::Message() << "n=" << n << " shape=" << shape.name);
            const std::optional<double> reference = skippy::log_sum_exp_scalar(logits);
            ASSERT_TRUE(reference.has_value());
            const double entropy = entropy_oracle(logits);
            ASSERT_TRUE(std::isfinite(entropy));

            for (const Path& path : kPaths) {
                SCOPED_TRACE(path.name);
                const std::optional<double> lse = path.log_sum_exp(logits);
                const std::optional<skippy::LogitEntropy> ent = path.logit_entropy(logits);
                ASSERT_TRUE(lse.has_value());
                ASSERT_TRUE(ent.has_value());
                EXPECT_LT(std::abs(*lse - *reference), kTolerance);
                EXPECT_LT(std::abs(ent->log_sum_exp - *reference), kTolerance);
                EXPECT_LT(std::abs(ent->entropy - entropy), kTolerance);
                EXPECT_TRUE(std::isfinite(ent->entropy));
                EXPECT_GE(ent->entropy, 0.0);
                if (shape.zero_entropy) {
                    EXPECT_EQ(ent->entropy, 0.0);
                    EXPECT_FALSE(std::signbit(ent->entropy));
                }
            }
        }
    }
}

TEST(LogitMath, EveryPathRejectsEmptyMaskedInfiniteAndNaNRows) {
    constexpr std::size_t n = 5003; // 625 full 8-lane blocks, then a 3-element tail
    const std::vector<float> all_masked(n, masked);
    for (const Path& path : kPaths) {
        SCOPED_TRACE(path.name);
        EXPECT_FALSE(path.log_sum_exp({}).has_value());
        EXPECT_FALSE(path.logit_entropy({}).has_value());
        EXPECT_FALSE(path.log_sum_exp(all_masked).has_value());
        EXPECT_FALSE(path.logit_entropy(all_masked).has_value());
        for (const std::size_t position : {std::size_t{0}, std::size_t{4095}, std::size_t{4096},
                                           std::size_t{5000}, std::size_t{5001}, n - 1}) {
            for (const float poison : {std::numeric_limits<float>::quiet_NaN(),
                                       std::numeric_limits<float>::infinity()}) {
                SCOPED_TRACE(testing::Message() << "position=" << position << " poison=" << poison);
                std::vector<float> logits(n, 0.0F);
                logits[position] = poison;
                EXPECT_FALSE(path.log_sum_exp(logits).has_value());
                EXPECT_FALSE(path.logit_entropy(logits).has_value());
            }
        }
    }
}

} // namespace
