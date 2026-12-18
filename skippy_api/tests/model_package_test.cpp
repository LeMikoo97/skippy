#include "model_package.h"

#include <gtest/gtest.h>

#include <rapidcheck.h>
#include <rapidcheck/gtest.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace {

using skippy::checked_package_element_count;
using skippy::classify_package_tensor_role;
using skippy::package_align_up;
using skippy::PackageErrorCode;
using skippy::PackageTensorRole;
using skippy::parse_package_layer_index;

TEST(ModelPackageLayerIndex, ParsesBlkAndCacheTensorNames) {
    EXPECT_EQ(parse_package_layer_index("blk.0.attn_q.weight"), 0U);
    EXPECT_EQ(parse_package_layer_index("blk.42.ffn_gate.weight"), 42U);
    EXPECT_EQ(parse_package_layer_index("blk.007.norm.weight"), 7U);
    EXPECT_EQ(parse_package_layer_index("blk.2147483647.weight"), 2147483647U);

    EXPECT_EQ(parse_package_layer_index("cache_k_l0"), 0U);
    EXPECT_EQ(parse_package_layer_index("cache_v_l15"), 15U);
    EXPECT_EQ(parse_package_layer_index("cache__l3"), 3U);
    EXPECT_EQ(parse_package_layer_index("cache_layer_l9"), 9U);
}

TEST(ModelPackageLayerIndex, RejectsNonMatchingAndOverflowingNames) {
    for (const std::string_view name : {
             "",
             "token_embd.weight",
             "blk..weight",
             "blk.-1.weight",
             "blk.+1.weight",
             "blk.1a.weight",
             "blk.0",
             "xblk.0.weight",
             "blk.2147483648.weight",
             "blk.99999999999999999999.weight",
             "cache_l0",
             "cache_k_l",
             "cache_k_l0_extra",
             "cache_k_l-1",
             "cache_k_l+1",
             "cache_k_l2147483648",
             "cache_k_l99999999999999999999",
         }) {
        EXPECT_EQ(parse_package_layer_index(name), std::nullopt) << name;
    }
}

TEST(ModelPackageRole, MatchesLegacyClassification) {
    EXPECT_EQ(std::to_underlying(PackageTensorRole::Unknown), 0U);
    EXPECT_EQ(std::to_underlying(PackageTensorRole::Metadata), 1U);
    EXPECT_EQ(std::to_underlying(PackageTensorRole::Embedding), 2U);
    EXPECT_EQ(std::to_underlying(PackageTensorRole::Layer), 3U);
    EXPECT_EQ(std::to_underlying(PackageTensorRole::FinalNorm), 4U);
    EXPECT_EQ(std::to_underlying(PackageTensorRole::Output), 5U);

    EXPECT_EQ(classify_package_tensor_role("blk.0.attn_q.weight", 0U), PackageTensorRole::Layer);
    EXPECT_EQ(classify_package_tensor_role("token_embd.weight", 0U), PackageTensorRole::Layer);
    EXPECT_EQ(classify_package_tensor_role("token_embd.weight", std::nullopt),
              PackageTensorRole::Embedding);
    EXPECT_EQ(classify_package_tensor_role("per_layer_token_embd.weight", std::nullopt),
              PackageTensorRole::Embedding);
    EXPECT_EQ(classify_package_tensor_role("output.weight", std::nullopt),
              PackageTensorRole::Output);
    EXPECT_EQ(classify_package_tensor_role("output.bias", std::nullopt), PackageTensorRole::Output);
    EXPECT_EQ(classify_package_tensor_role("output_norm.weight", std::nullopt),
              PackageTensorRole::FinalNorm);
    EXPECT_EQ(classify_package_tensor_role("output_norm.bias", std::nullopt),
              PackageTensorRole::FinalNorm);
    EXPECT_EQ(classify_package_tensor_role("rope_freqs.weight", std::nullopt),
              PackageTensorRole::Metadata);
    EXPECT_EQ(classify_package_tensor_role("", std::nullopt), PackageTensorRole::Metadata);

    // Ensure error enum values exist cleanly.
    EXPECT_NE(PackageErrorCode::InvalidArgument, PackageErrorCode::ModelError);
    EXPECT_NE(PackageErrorCode::IoError, PackageErrorCode::InternalError);
    EXPECT_NE(PackageErrorCode::Unsupported, PackageErrorCode::IoError);
}

TEST(ModelPackageElementCount, ComputesCheckedProductsAndRejectsOverflow) {
    EXPECT_EQ(checked_package_element_count({}), 0U);

    const std::array<std::int64_t, 1> d1{42};
    EXPECT_EQ(checked_package_element_count(d1), 42U);

    const std::array<std::int64_t, 3> d3{2, 3, 4};
    EXPECT_EQ(checked_package_element_count(d3), 24U);

    const std::array<std::int64_t, 3> zero_dim{4, 0, 2};
    EXPECT_EQ(checked_package_element_count(zero_dim), 0U);

    const std::array<std::int64_t, 2> negative_dim{-1, 8};
    EXPECT_EQ(checked_package_element_count(negative_dim), 0U);

    const std::array<std::int64_t, 2> max_fits{std::numeric_limits<std::int64_t>::max(), 2};
    EXPECT_EQ(checked_package_element_count(max_fits),
              static_cast<std::uint64_t>(std::numeric_limits<std::int64_t>::max()) * 2ULL);

    const std::array<std::int64_t, 2> overflows{std::numeric_limits<std::int64_t>::max(), 3};
    EXPECT_EQ(checked_package_element_count(overflows), 0U);

    const std::array<std::int64_t, 2> square_overflow{1LL << 32, 1LL << 32};
    EXPECT_EQ(checked_package_element_count(square_overflow), 0U);
}

TEST(ModelPackageAlignUp, AlignsMultiplesAndZeroAlignment) {
    EXPECT_EQ(package_align_up(0, 0), 0U);
    EXPECT_EQ(package_align_up(17, 0), 17U);
    EXPECT_EQ(package_align_up(17, 1), 17U);
    EXPECT_EQ(package_align_up(0, 32), 0U);
    EXPECT_EQ(package_align_up(1, 32), 32U);
    EXPECT_EQ(package_align_up(32, 32), 32U);
    EXPECT_EQ(package_align_up(33, 32), 64U);
}

RC_GTEST_PROP(ModelPackageLayerIndexProp, BlkPrefixParsesUpToInt32Max,
              (const std::string& suffix)) {
    const auto layer =
        *rc::gen::inRange<std::uint32_t>(0, std::numeric_limits<std::int32_t>::max());
    const std::string name = "blk." + std::to_string(layer) + "." + suffix;
    RC_ASSERT(parse_package_layer_index(name) == layer);
}

RC_GTEST_PROP(ModelPackageLayerIndexProp, CachePrefixParsesUpToInt32Max,
              (const std::string& middle)) {
    const auto layer =
        *rc::gen::inRange<std::uint32_t>(0, std::numeric_limits<std::int32_t>::max());
    const std::string name = "cache_" + middle + "_l" + std::to_string(layer);
    RC_ASSERT(parse_package_layer_index(name) == layer);
}

RC_GTEST_PROP(ModelPackageAlignUpProp, AlignUpSatisfiesMultipleAndIdempotence, ()) {
    const auto value = *rc::gen::inRange<std::size_t>(0, 1ULL << 40);
    const auto alignment = *rc::gen::inRange<std::size_t>(1, 4097);
    const std::size_t aligned = package_align_up(value, alignment);
    RC_ASSERT(aligned >= value);
    RC_ASSERT(aligned - value < alignment);
    RC_ASSERT(aligned % alignment == 0U);
    RC_ASSERT(package_align_up(aligned, alignment) == aligned);
}

RC_GTEST_PROP(ModelPackageElementCountProp, AnyNonPositiveDimensionProducesZero,
              (std::vector<std::int64_t> dims)) {
    RC_PRE(!dims.empty());
    const auto idx = *rc::gen::inRange<std::size_t>(0, dims.size());
    dims[idx] = *rc::gen::inRange<std::int64_t>(-1000, 1);
    RC_ASSERT(checked_package_element_count(dims) == 0U);
}

} // namespace
