#include "range_collect.h"

#include <gmock/gmock.h>
#include <gtest/gtest.h>

#include <array>
#include <ranges>
#include <string>
#include <string_view>
#include <vector>

namespace {

using ::testing::ElementsAre;

TEST(RangeCollect, ToVectorCollectsSizedAndUnsizedRanges) {
    const auto doubled =
        std::views::iota(1, 5) | std::views::transform([](int v) { return v * 2; });
    EXPECT_THAT(skippy::to_vector(doubled), ElementsAre(2, 4, 6, 8));

    constexpr std::array<int, 5> kValues{1, 2, 3, 4, 5};
    auto odds = kValues | std::views::filter([](int v) { return v % 2 != 0; });
    EXPECT_THAT(skippy::to_vector(odds), ElementsAre(1, 3, 5));

    const auto empty = std::views::iota(0, 0);
    EXPECT_TRUE(skippy::to_vector(empty).empty());
}

TEST(RangeCollect, ToStringCollectsSizedAndUnsizedRanges) {
    constexpr std::string_view kSource{"skippy"};
    const auto upper = kSource | std::views::transform([](char ch) {
                           return static_cast<char>(ch >= 'a' && ch <= 'z' ? ch - ('a' - 'A') : ch);
                       });
    EXPECT_EQ(skippy::to_string(upper), "SKIPPY");

    auto vowels = kSource | std::views::filter([](char ch) { return ch == 'i' || ch == 'y'; });
    EXPECT_EQ(skippy::to_string(vowels), "iy");

    EXPECT_TRUE(skippy::to_string(std::string_view{}).empty());
}

} // namespace
