#include "normalize.h"

#include <gtest/gtest.h>

#include <array>
#include <cmath>
#include <cstddef>
#include <span>

TEST(EmbeddingNormalization, NormalizesFourElements) {
    const std::array<float, 4> source{1.0F, -2.0F, 2.0F, -4.0F};
    std::array<float, 4> output{99.0F, 99.0F, 99.0F, 99.0F};

    skippy::detail::normalize_embedding(source, output);

    EXPECT_FLOAT_EQ(output[0], 0.2F);
    EXPECT_FLOAT_EQ(output[1], -0.4F);
    EXPECT_FLOAT_EQ(output[2], 0.4F);
    EXPECT_FLOAT_EQ(output[3], -0.8F);
}

TEST(EmbeddingNormalization, NormalizesSevenElementsIncludingRemainder) {
    const std::array<float, 7> source{1.0F, -2.0F, 3.0F, -4.0F, 5.0F, -6.0F, 7.0F};
    std::array<float, 7> output{99.0F, 99.0F, 99.0F, 99.0F, 99.0F, 99.0F, 99.0F};

    skippy::detail::normalize_embedding(source, output);

    const double length = std::sqrt(140.0);
    double squared_norm = 0.0;

    for (std::size_t i = 0; i < 7; ++i) {
        EXPECT_FLOAT_EQ(output[i], static_cast<float>(source[i] / length)) << "at index " << i;

        squared_norm += static_cast<double>(output[i]) * output[i];
    }

    EXPECT_NEAR(squared_norm, 1.0, 1e-6);
}

TEST(EmbeddingNormalization, SupportsInPlaceNormalization) {
    std::array<float, 4> values{1.0F, -2.0F, 2.0F, -4.0F};

    skippy::detail::normalize_embedding(values, values);

    EXPECT_FLOAT_EQ(values[0], 0.2F);
    EXPECT_FLOAT_EQ(values[1], -0.4F);
    EXPECT_FLOAT_EQ(values[2], 0.4F);
    EXPECT_FLOAT_EQ(values[3], -0.8F);
}

TEST(EmbeddingNormalization, ZeroDimensionsLeavesOutputUntouched) {
    const std::array<float, 1> source{3.0F};
    std::array<float, 1> output{99.0F};

    skippy::detail::normalize_embedding(std::span<const float>{source}.first(0),
                                        std::span<float>{output}.first(0));

    EXPECT_FLOAT_EQ(output[0], 99.0F);
}

TEST(EmbeddingNormalization, ZeroVectorIsCopiedUnchanged) {
    const std::array<float, 3> source{0.0F, 0.0F, 0.0F};
    std::array<float, 3> output{99.0F, 99.0F, 99.0F};

    skippy::detail::normalize_embedding(source, output);

    EXPECT_FLOAT_EQ(output[0], 0.0F);
    EXPECT_FLOAT_EQ(output[1], 0.0F);
    EXPECT_FLOAT_EQ(output[2], 0.0F);
}
