// The llama-free half of borrowed-model vocabulary support: optimistic buffer
// sizing bounds and error/failure value types.
#include "vocab.h"

#include <gtest/gtest.h>
#include <rapidcheck.h>
#include <rapidcheck/gtest.h>

#include <algorithm>
#include <cstddef>
#include <limits>
#include <type_traits>

namespace {

using skippy::optimistic_tokenize_capacity;
using skippy::VocabErrorCode;
using skippy::VocabFailure;

constexpr std::size_t kMaxSize = std::numeric_limits<std::size_t>::max();

static_assert(optimistic_tokenize_capacity(0, 0) == 0);
static_assert(optimistic_tokenize_capacity(1000, 0) == 0);
static_assert(optimistic_tokenize_capacity(kMaxSize, 0) == 0);
static_assert(optimistic_tokenize_capacity(1000, kMaxSize) == 508);
static_assert(optimistic_tokenize_capacity(1000, 100) == 100);
static_assert(optimistic_tokenize_capacity(0, 1) == 1);
static_assert(optimistic_tokenize_capacity(kMaxSize, 64) == 64);
static_assert(std::is_nothrow_move_constructible_v<VocabFailure>);

TEST(VocabTest, ZeroMaxTokensAlwaysReturnsZero) {
    EXPECT_EQ(optimistic_tokenize_capacity(0, 0), 0U);
    EXPECT_EQ(optimistic_tokenize_capacity(1, 0), 0U);
    EXPECT_EQ(optimistic_tokenize_capacity(1024, 0), 0U);
    EXPECT_EQ(optimistic_tokenize_capacity(kMaxSize, 0), 0U);
}

TEST(VocabTest, SmallAndLargeInputsAreOptimisticAndBounded) {
    EXPECT_EQ(optimistic_tokenize_capacity(0, 1), 1U);
    EXPECT_EQ(optimistic_tokenize_capacity(0, 8), 8U);
    EXPECT_EQ(optimistic_tokenize_capacity(0, 100), 8U);
    EXPECT_EQ(optimistic_tokenize_capacity(1, 1), 1U);
    EXPECT_EQ(optimistic_tokenize_capacity(1, 16), 8U);
    EXPECT_EQ(optimistic_tokenize_capacity(1000, kMaxSize), 508U);
    EXPECT_EQ(optimistic_tokenize_capacity(1000, 100), 100U);
    EXPECT_EQ(optimistic_tokenize_capacity(1000, 508), 508U);
}

TEST(VocabTest, MaxSizeInputsDoNotOverflow) {
    const std::size_t capacity = optimistic_tokenize_capacity(kMaxSize, kMaxSize);
    EXPECT_GE(capacity, 1U);
    EXPECT_EQ(capacity, kMaxSize / 2 + 8);
    EXPECT_EQ(optimistic_tokenize_capacity(kMaxSize - 1, kMaxSize), (kMaxSize - 1) / 2 + 8);
    EXPECT_EQ(optimistic_tokenize_capacity(kMaxSize, 32), 32U);
}

RC_GTEST_PROP(VocabProperty, OptimisticCapacityRespectsBounds,
              (std::size_t text_bytes, std::size_t max_tokens)) {
    const std::size_t capacity = optimistic_tokenize_capacity(text_bytes, max_tokens);
    if (max_tokens == 0) {
        RC_ASSERT(capacity == 0U);
    } else {
        RC_ASSERT(capacity >= 1U);
        RC_ASSERT(capacity <= max_tokens);
        RC_ASSERT(capacity == std::min(max_tokens, text_bytes / 2 + 8));
    }
}

TEST(VocabTest, VocabFailurePreservesCodeAndMessage) {
    const VocabFailure invalid{.code = VocabErrorCode::InvalidArgument, .message = "null model"};
    const VocabFailure runtime{.code = VocabErrorCode::RuntimeError, .message = "tokenize failed"};
    const VocabFailure unsupported{.code = VocabErrorCode::Unsupported, .message = "core only"};

    EXPECT_EQ(invalid.code, VocabErrorCode::InvalidArgument);
    EXPECT_EQ(invalid.message, "null model");
    EXPECT_EQ(runtime.code, VocabErrorCode::RuntimeError);
    EXPECT_EQ(runtime.message, "tokenize failed");
    EXPECT_EQ(unsupported.code, VocabErrorCode::Unsupported);
    EXPECT_EQ(unsupported.message, "core only");
    EXPECT_NE(invalid.code, runtime.code);
    EXPECT_NE(runtime.code, unsupported.code);
}

} // namespace
