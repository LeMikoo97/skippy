#define SKIPPY_TEST_RANGES_TO_FALLBACK 1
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

// Unique closure/value tags keep fallback instantiations distinct from the
// primary std::ranges::to test translation unit under ODR.
struct FallbackInt {
    int value;
    bool operator==(const FallbackInt&) const = default;
};

struct FallbackChar {
    char value;
    operator char() const noexcept { return value; }
};

TEST(RangeCollectFallback, ToVectorCollectsSizedAndUnsizedRanges) {
    const auto sized =
        std::views::iota(1, 4) | std::views::transform([](int v) { return FallbackInt{v * 10}; });
    EXPECT_THAT(skippy::to_vector(sized),
                ElementsAre(FallbackInt{10}, FallbackInt{20}, FallbackInt{30}));

    constexpr std::array<FallbackInt, 4> kInput{{{1}, {2}, {3}, {4}}};
    auto unsized =
        kInput | std::views::filter([](FallbackInt item) { return item.value % 2 == 0; });
    EXPECT_THAT(skippy::to_vector(unsized), ElementsAre(FallbackInt{2}, FallbackInt{4}));
}

TEST(RangeCollectFallback, ToStringCollectsSizedAndUnsizedRanges) {
    constexpr std::array<FallbackChar, 4> kChars{{{'a'}, {'b'}, {'c'}, {'d'}}};
    const auto sized = kChars | std::views::transform([](FallbackChar item) {
                           return static_cast<char>(item.value + 1);
                       });
    EXPECT_EQ(skippy::to_string(sized), "bcde");

    auto unsized = kChars | std::views::filter([](FallbackChar item) {
                       return item.value == 'a' || item.value == 'd';
                   }) |
                   std::views::transform([](FallbackChar item) { return item.value; });
    EXPECT_EQ(skippy::to_string(unsized), "ad");
}

} // namespace
