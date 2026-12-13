#include "receipts_draw.h"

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
#include <numeric>
#include <ranges>
#include <span>
#include <type_traits>
#include <vector>

namespace {

using skippy::ReceiptDrawError;
using skippy::ReceiptDrawIndex;
using skippy::ReceiptDrawSeed;
using skippy::ReceiptDrawUniform;
using skippy::ReceiptTokenCandidate;
using skippy::Token;

static_assert(!std::is_default_constructible_v<ReceiptDrawSeed>);
static_assert(!std::is_constructible_v<ReceiptDrawSeed, std::uint32_t>);
static_assert(std::is_trivially_copyable_v<ReceiptDrawSeed>);
static_assert(!std::is_default_constructible_v<ReceiptDrawIndex>);
static_assert(!std::is_constructible_v<ReceiptDrawIndex, std::uint64_t>);
static_assert(std::is_trivially_copyable_v<ReceiptDrawIndex>);
static_assert(!std::is_default_constructible_v<ReceiptDrawUniform>);
static_assert(!std::is_constructible_v<ReceiptDrawUniform, double>);
static_assert(std::is_trivially_copyable_v<ReceiptDrawUniform>);
static_assert(ReceiptDrawSeed::zero().value() == 0U);
static_assert(ReceiptDrawIndex::zero().value() == 0ULL);
static_assert(ReceiptDrawUniform::from_u53_bits(0ULL).value() == 0.0);

ReceiptDrawUniform make_uniform(double u) {
    const auto res = ReceiptDrawUniform::make(u);
    if (!res.has_value()) std::abort();
    return *res;
}

Token pick_token(std::vector<ReceiptTokenCandidate> candidates, double u) {
    const auto picked = skippy::receipt_draw_pick(candidates, make_uniform(u));
    if (!picked.has_value()) std::abort();
    return candidates[*picked].id;
}

TEST(ReceiptsDraw, UniformValidationRejectsOutOfRangeAndNonFinite) {
    const double kInf = std::numeric_limits<double>::infinity();
    const double kNaN = std::numeric_limits<double>::quiet_NaN();
    for (const double bad : {-0.0001, -1.0, 1.0, 1.5, kInf, -kInf, kNaN}) {
        const auto res = ReceiptDrawUniform::make(bad);
        ASSERT_FALSE(res.has_value());
        EXPECT_EQ(res.error(), ReceiptDrawError::InvalidUniform);
    }

    for (const double ok : {0.0, -0.0, 0.5, std::nextafter(1.0, 0.0)}) {
        const auto res = ReceiptDrawUniform::make(ok);
        ASSERT_TRUE(res.has_value());
        EXPECT_GE(res->value(), 0.0);
        EXPECT_LT(res->value(), 1.0);
    }

    const auto masked =
        ReceiptDrawUniform::from_u53_bits(std::numeric_limits<std::uint64_t>::max());
    const auto exact_max = ReceiptDrawUniform::from_u53_bits((std::uint64_t{1} << 53) - 1);
    EXPECT_EQ(masked, exact_max);
    EXPECT_LT(masked.value(), 1.0);
}

TEST(ReceiptsDraw, UniformMatchesAllSharedVectorsAndMasksIndexTo32Bits) {
    struct VectorCase {
        std::uint32_t seed;
        std::uint64_t index;
        std::uint64_t bits;
    };

    // Shared with skippy-receipts (head/draw.rs) and test-skippy-receipt-draw.cpp.
    constexpr std::array<VectorCase, 9> kVectors{{
        {0U, 0ULL, 0x1c4415072f63b9ULL},
        {0U, 1ULL, 0x122145bd91204bULL},
        {0U, 4096ULL, 0x1ae75347b283cfULL},
        {1U, 0ULL, 0x18858b43547040ULL},
        {1U, 7ULL, 0x04f9e2e0f8dc3aULL},
        {42U, 1ULL, 0x0d32e6600c0afeULL},
        {42U, 4294967295ULL, 0x1f14ea3899a69fULL},
        {4294967295U, 4096ULL, 0x00ca3fff389d1dULL},
        {123456789U, 7ULL, 0x1f660139cb7f55ULL},
    }};

    for (const VectorCase& v : kVectors) {
        const ReceiptDrawUniform u = skippy::receipt_draw_uniform(
            ReceiptDrawSeed::from_u32(v.seed), ReceiptDrawIndex::from_u64(v.index));
        EXPECT_EQ(u.value(), static_cast<double>(v.bits) * 0x1.0p-53);
        EXPECT_GE(u.value(), 0.0);
        EXPECT_LT(u.value(), 1.0);
    }

    EXPECT_EQ(
        skippy::receipt_draw_uniform(ReceiptDrawSeed::from_u32(7), ReceiptDrawIndex::from_u64(5)),
        skippy::receipt_draw_uniform(ReceiptDrawSeed::from_u32(7),
                                     ReceiptDrawIndex::from_u64((1ULL << 32) + 5)));
}

TEST(ReceiptsDraw, PickRejectsEmptyCandidates) {
    std::vector<ReceiptTokenCandidate> empty;
    const auto res = skippy::receipt_draw_pick(empty, make_uniform(0.0));
    ASSERT_FALSE(res.has_value());
    EXPECT_EQ(res.error(), ReceiptDrawError::EmptyCandidates);
}

TEST(ReceiptsDraw, PickWalksTokenIdsInOrderAndNormalizesInPlace) {
    const float l = 0.0F;
    const float h = std::log(2.0F);
    const std::vector<ReceiptTokenCandidate> ascending = {
        {Token{3}, l, 0.0F}, {Token{5}, h, 0.0F}, {Token{9}, l, 0.0F}};
    const std::vector<ReceiptTokenCandidate> by_logit = {
        {Token{5}, h, 0.0F}, {Token{9}, l, 0.0F}, {Token{3}, l, 0.0F}};

    struct Probe {
        double u;
        Token expected;
    };
    constexpr std::array<Probe, 6> kProbes{{
        {0.0, Token{3}},
        {0.24, Token{3}},
        {0.26, Token{5}},
        {0.74, Token{5}},
        {0.76, Token{9}},
        {0.9999999, Token{9}},
    }};

    for (const auto& data : {ascending, by_logit}) {
        for (const Probe& probe : kProbes) {
            EXPECT_EQ(pick_token(data, probe.u), probe.expected);
        }
    }

    constexpr float kNegInf = -std::numeric_limits<float>::infinity();
    const std::vector<ReceiptTokenCandidate> masked = {
        {Token{1}, kNegInf, 0.0F}, {Token{2}, l, 0.0F}, {Token{4}, kNegInf, 0.0F}};
    EXPECT_EQ(pick_token(masked, 0.0), Token{2});
    EXPECT_EQ(pick_token(masked, 0.999), Token{2});

    // When all candidates are masked (-inf), total weight is 0 and the last id in order wins.
    std::vector<ReceiptTokenCandidate> all_masked = {
        {Token{8}, kNegInf, 1.0F}, {Token{2}, kNegInf, 1.0F}, {Token{5}, kNegInf, 1.0F}};
    const auto all_masked_pick = skippy::receipt_draw_pick(all_masked, make_uniform(0.5));
    ASSERT_TRUE(all_masked_pick.has_value());
    EXPECT_EQ(all_masked[*all_masked_pick].id, Token{8});
    for (const auto& c : all_masked) {
        EXPECT_EQ(c.p, 0.0F);
    }

    auto normalized = by_logit;
    ASSERT_TRUE(skippy::receipt_draw_pick(normalized, make_uniform(0.5)).has_value());
    EXPECT_NEAR(normalized[0].p, 0.5F, 1e-6F);
    EXPECT_NEAR(normalized[1].p, 0.25F, 1e-6F);
    EXPECT_NEAR(normalized[2].p, 0.25F, 1e-6F);
}

TEST(ReceiptsDraw, LargeUnorderedBucketAndFallbackSortPathsMatchTokenIdOrder) {
    constexpr std::size_t kCount = 10000;
    std::vector<ReceiptTokenCandidate> dense_desc;
    dense_desc.reserve(kCount);
    for (std::size_t i = 0; i < kCount; ++i) {
        dense_desc.push_back({Token{static_cast<std::int32_t>(kCount - 1 - i)}, 0.0F, 0.0F});
    }
    EXPECT_EQ(pick_token(dense_desc, 0.0), Token{0});
    EXPECT_EQ(pick_token(dense_desc, 0.50001), Token{5000});
    EXPECT_EQ(pick_token(dense_desc, 0.99999), Token{static_cast<std::int32_t>(kCount - 1)});

    // Sparse ids (> 4 * size) above kSortedMax exercise the sort fallback instead of the table.
    constexpr std::size_t kSparseCount = 5000;
    std::vector<ReceiptTokenCandidate> sparse_desc;
    sparse_desc.reserve(kSparseCount);
    for (std::size_t i = 0; i < kSparseCount; ++i) {
        sparse_desc.push_back(
            {Token{static_cast<std::int32_t>((kSparseCount - 1 - i) * 6)}, 0.0F, 0.0F});
    }
    EXPECT_EQ(pick_token(sparse_desc, 0.0), Token{0});
    EXPECT_EQ(pick_token(sparse_desc, 0.50001), Token{2500 * 6});
    EXPECT_EQ(pick_token(sparse_desc, 0.99999),
              Token{static_cast<std::int32_t>((kSparseCount - 1) * 6)});
}

RC_GTEST_PROP(ReceiptsDrawProp, PickIsPermutationInvariantInTokenIdOrder, ()) {
    const auto n = *rc::gen::inRange<std::size_t>(1, 64);
    const auto raw_ids =
        *rc::gen::unique<std::vector<std::int32_t>>(n, rc::gen::inRange<std::int32_t>(0, 20000));
    std::vector<ReceiptTokenCandidate> ordered;
    ordered.reserve(n);
    for (std::size_t i = 0; i < n; ++i) {
        const auto logit = static_cast<float>(*rc::gen::inRange(-50, 50)) * 0.1F;
        ordered.push_back({Token{raw_ids[i]}, logit, 0.0F});
    }
    auto sorted = ordered;
    std::ranges::sort(sorted, {},
                      [](const ReceiptTokenCandidate& c) { return std::to_underlying(c.id); });
    const auto u_bits = *rc::gen::arbitrary<std::uint64_t>();
    const ReceiptDrawUniform u = ReceiptDrawUniform::from_u53_bits(u_bits);

    const auto picked_ordered = skippy::receipt_draw_pick(ordered, u);
    const auto picked_sorted = skippy::receipt_draw_pick(sorted, u);
    RC_ASSERT(picked_ordered.has_value());
    RC_ASSERT(picked_sorted.has_value());
    RC_ASSERT(ordered[*picked_ordered].id == sorted[*picked_sorted].id);
}

} // namespace
