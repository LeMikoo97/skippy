#include "receipts_values.h"

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include <rapidcheck.h>
#include <rapidcheck/gtest.h>

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <limits>
#include <ranges>
#include <span>
#include <type_traits>
#include <vector>

namespace {

using skippy::bf16_bits_to_f32;
using skippy::clear_negative_zeros_f32;
using skippy::coalesce_row_copies;
using skippy::column_length;
using skippy::columns_of;
using skippy::compute_receipt_row_distance;
using skippy::contiguous_columns;
using skippy::f16_bits_to_f32;
using skippy::needs_column_conversion;
using skippy::read_columns_to_host;
using skippy::ReceiptBlockSize;
using skippy::ReceiptColumnTargetFlags;
using skippy::ReceiptCopyRange;
using skippy::ReceiptRowCopySpec;
using skippy::ReceiptRowDistance;
using skippy::ReceiptRowDistanceInputs;
using skippy::ReceiptScalarType;
using skippy::ReceiptTensorLayout;
using skippy::ReceiptTokenAxis;
using skippy::ReceiptValueError;
using skippy::reported_scalar_type;
using ::testing::ElementsAre;
using ::testing::IsEmpty;

template <typename T, typename E> consteval bool is_error(std::expected<T, E> res, E expected) {
    return !res.has_value() && res.error() == expected;
}

template <typename T, typename E> void expect_error(const std::expected<T, E>& res, E expected) {
    ASSERT_FALSE(res.has_value());
    EXPECT_EQ(res.error(), expected);
}

static_assert(!std::is_default_constructible_v<ReceiptTokenAxis>);
static_assert(!std::is_constructible_v<ReceiptTokenAxis, std::int32_t>);
static_assert(std::is_trivially_copyable_v<ReceiptTokenAxis>);
static_assert(ReceiptTokenAxis::single().is_single());
static_assert(!ReceiptTokenAxis::single().is_tracked());
static_assert(ReceiptTokenAxis::make(2).has_value());
static_assert(ReceiptTokenAxis::make(2)->axis_index() == std::size_t{2});
static_assert(is_error(ReceiptTokenAxis::make(-1), ReceiptValueError::InvalidAxis));
static_assert(is_error(ReceiptTokenAxis::make(5), ReceiptValueError::InvalidAxis));

static_assert(!std::is_default_constructible_v<ReceiptBlockSize>);
static_assert(!std::is_constructible_v<ReceiptBlockSize, std::size_t>);
static_assert(std::is_trivially_copyable_v<ReceiptBlockSize>);
static_assert(ReceiptBlockSize::one().elements() == 1U);
static_assert(is_error(ReceiptBlockSize::make(0), ReceiptValueError::ZeroBlockSize));

static_assert(!std::is_default_constructible_v<ReceiptTensorLayout>);
static_assert(
    !std::is_constructible_v<ReceiptTensorLayout, ReceiptScalarType, std::size_t,
                             std::array<std::int64_t, 4>, std::array<std::size_t, 4>, std::size_t>);
static_assert(std::is_trivially_copyable_v<ReceiptTensorLayout>);

ReceiptTokenAxis must_axis(std::int32_t axis) {
    const auto res = ReceiptTokenAxis::make(axis);
    EXPECT_TRUE(res.has_value());
    return *res;
}

std::vector<std::byte> bytes_from_u16(std::span<const std::uint16_t> words) {
    std::vector<std::byte> out(words.size() * 2U);
    for (std::size_t i = 0; i < words.size(); ++i) {
        const auto raw = std::bit_cast<std::array<std::byte, 2>>(words[i]);
        std::ranges::copy(raw, out.begin() + static_cast<std::ptrdiff_t>(i * 2U));
    }
    return out;
}

std::vector<std::byte> bytes_from_f32(std::span<const float> values) {
    std::vector<std::byte> out(values.size() * 4U);
    for (std::size_t i = 0; i < values.size(); ++i) {
        const auto raw = std::bit_cast<std::array<std::byte, 4>>(values[i]);
        std::ranges::copy(raw, out.begin() + static_cast<std::ptrdiff_t>(i * 4U));
    }
    return out;
}

std::vector<std::uint32_t> u32_from_bytes(std::span<const std::byte> bytes) {
    EXPECT_EQ(bytes.size() % 4U, 0U);
    std::vector<std::uint32_t> out(bytes.size() / 4U);
    for (std::size_t i = 0; i < out.size(); ++i) {
        std::array<std::byte, 4> raw{};
        std::ranges::copy(bytes.subspan(i * 4U, 4U), raw.begin());
        out[i] = std::bit_cast<std::uint32_t>(raw);
    }
    return out;
}

std::vector<float> f32_from_bytes(std::span<const std::byte> bytes) {
    EXPECT_EQ(bytes.size() % 4U, 0U);
    std::vector<float> out(bytes.size() / 4U);
    for (std::size_t i = 0; i < out.size(); ++i) {
        std::array<std::byte, 4> raw{};
        std::ranges::copy(bytes.subspan(i * 4U, 4U), raw.begin());
        out[i] = std::bit_cast<float>(raw);
    }
    return out;
}

TEST(ReceiptTensorLayout, ValidatesExtentsElementBytesBlocksAndOverflow) {
    expect_error(ReceiptTensorLayout::make(ReceiptScalarType::F32, 4, {-1, 2, 1, 1}, {4, 4, 8, 8}),
                 ReceiptValueError::NegativeExtent);
    expect_error(ReceiptTensorLayout::make(ReceiptScalarType::F32, 0, {2, 2, 1, 1}, {4, 8, 16, 16}),
                 ReceiptValueError::MissingElementSize);
    expect_error(ReceiptTensorLayout::make(ReceiptScalarType::F32, 2, {2, 2, 1, 1}, {2, 4, 8, 8}),
                 ReceiptValueError::ElementSizeMismatch);
    expect_error(ReceiptTensorLayout::make(ReceiptScalarType::F16, 4, {2, 2, 1, 1}, {4, 8, 16, 16}),
                 ReceiptValueError::ElementSizeMismatch);

    const auto q4_block = ReceiptBlockSize::make(32);
    ASSERT_TRUE(q4_block.has_value());
    expect_error(ReceiptTensorLayout::make(ReceiptScalarType::F32, 4, {32, 2, 1, 1},
                                           {4, 128, 256, 256}, 0, *q4_block),
                 ReceiptValueError::InvalidBlockExtent);
    expect_error(ReceiptTensorLayout::make(ReceiptScalarType::Other, 18, {33, 2, 1, 1},
                                           {18, 18, 36, 36}, 0, *q4_block),
                 ReceiptValueError::InvalidBlockExtent);

    const auto q4 = ReceiptTensorLayout::make(ReceiptScalarType::Other, 18, {64, 3, 1, 1},
                                              {18, 36, 108, 108}, 16, *q4_block);
    ASSERT_TRUE(q4.has_value());
    EXPECT_EQ(q4->element_count(), 192U);
    EXPECT_EQ(q4->byte_size(), 108U);
    EXPECT_TRUE(q4->is_contiguous());

    const auto empty_other =
        ReceiptTensorLayout::make(ReceiptScalarType::Other, 0, {4, 0, 1, 1}, {0, 0, 0, 0});
    ASSERT_TRUE(empty_other.has_value());
    EXPECT_TRUE(empty_other->is_empty());
    EXPECT_EQ(empty_other->element_count(), 0U);
    EXPECT_EQ(empty_other->byte_size(), 0U);

    // Overflow in element count, stride byte span, and view offset.
    expect_error(
        ReceiptTensorLayout::make_contiguous(ReceiptScalarType::F32, 4,
                                             {std::numeric_limits<std::int64_t>::max(), 2, 1, 1}),
        ReceiptValueError::Overflow);
    expect_error(ReceiptTensorLayout::make(ReceiptScalarType::F32, 4, {2, 2, 1, 1},
                                           {4, std::numeric_limits<std::size_t>::max(), 0, 0}),
                 ReceiptValueError::Overflow);
    expect_error(ReceiptTensorLayout::make(ReceiptScalarType::F32, 4, {2, 2, 1, 1}, {4, 8, 16, 16},
                                           std::numeric_limits<std::size_t>::max() - 4U),
                 ReceiptValueError::Overflow);
}

TEST(ReceiptValuesMath, ColumnGeometryContiguityAndColumnLengthOverflow) {
    const auto mat = ReceiptTensorLayout::make_contiguous(ReceiptScalarType::F32, 4, {8, 5, 1, 1});
    ASSERT_TRUE(mat.has_value());
    EXPECT_EQ(columns_of(*mat, must_axis(1)), 5);
    EXPECT_EQ(columns_of(*mat, ReceiptTokenAxis::single()), 1);
    EXPECT_EQ(column_length(*mat, must_axis(1)), 8);
    EXPECT_EQ(column_length(*mat, must_axis(0)), 5);
    EXPECT_TRUE(contiguous_columns(*mat, must_axis(1)));
    EXPECT_TRUE(contiguous_columns(*mat, ReceiptTokenAxis::single()));
    EXPECT_FALSE(contiguous_columns(*mat, must_axis(0)));

    EXPECT_FALSE(needs_column_conversion(
        *mat, must_axis(1), ReceiptColumnTargetFlags{.stored_rows = false, .digested = false}));
    EXPECT_TRUE(needs_column_conversion(
        *mat, must_axis(0), ReceiptColumnTargetFlags{.stored_rows = false, .digested = false}));
    EXPECT_FALSE(needs_column_conversion(
        *mat, must_axis(0), ReceiptColumnTargetFlags{.stored_rows = true, .digested = false}));
    EXPECT_FALSE(needs_column_conversion(
        *mat, must_axis(0), ReceiptColumnTargetFlags{.stored_rows = false, .digested = true}));

    const auto f16_mat =
        ReceiptTensorLayout::make_contiguous(ReceiptScalarType::F16, 2, {8, 5, 1, 1});
    ASSERT_TRUE(f16_mat.has_value());
    EXPECT_EQ(reported_scalar_type(ReceiptScalarType::F16), ReceiptScalarType::F32);
    EXPECT_EQ(reported_scalar_type(ReceiptScalarType::I32), ReceiptScalarType::I32);
    EXPECT_TRUE(needs_column_conversion(*f16_mat, must_axis(1), ReceiptColumnTargetFlags{}));

    // Empty tensor with huge non-axis dimensions overflows `column_length`.
    const auto huge_empty = ReceiptTensorLayout::make(
        ReceiptScalarType::F32, 4, {4'000'000'000LL, 0, 4'000'000'000LL, 1}, {4, 16, 16, 16});
    ASSERT_TRUE(huge_empty.has_value());
    EXPECT_EQ(columns_of(*huge_empty, must_axis(1)), 0);
    EXPECT_FALSE(column_length(*huge_empty, must_axis(1)).has_value());
}

TEST(ReceiptValuesScalar, F16AndBf16AndNegativeZeroCanonicalization) {
    EXPECT_EQ(std::bit_cast<std::uint32_t>(f16_bits_to_f32(0x0000U)), 0x0000'0000U); // +0.0
    EXPECT_EQ(std::bit_cast<std::uint32_t>(f16_bits_to_f32(0x8000U)), 0x8000'0000U); // -0.0
    EXPECT_FLOAT_EQ(f16_bits_to_f32(0x3C00U), 1.0F);
    EXPECT_FLOAT_EQ(f16_bits_to_f32(0xC000U), -2.0F);
    EXPECT_FLOAT_EQ(f16_bits_to_f32(0x7BFFU), 65504.0F);
    EXPECT_FLOAT_EQ(f16_bits_to_f32(0x0001U), std::ldexp(1.0F, -24)); // smallest F16 subnormal
    EXPECT_TRUE(std::isinf(f16_bits_to_f32(0x7C00U)));
    EXPECT_TRUE(std::isnan(f16_bits_to_f32(0x7E00U)));

    EXPECT_EQ(std::bit_cast<std::uint32_t>(bf16_bits_to_f32(0x0000U)), 0x0000'0000U);
    EXPECT_EQ(std::bit_cast<std::uint32_t>(bf16_bits_to_f32(0x8000U)), 0x8000'0000U);
    EXPECT_FLOAT_EQ(bf16_bits_to_f32(0x3F80U), 1.0F);
    EXPECT_FLOAT_EQ(bf16_bits_to_f32(0xC000U), -2.0F);
    EXPECT_TRUE(std::isinf(bf16_bits_to_f32(0xFF80U)));
    EXPECT_TRUE(std::isnan(bf16_bits_to_f32(0x7FC0U)));

    std::vector<float> vals = {0.0F, -0.0F, 1.5F, -0.0F, -3.25F};
    auto raw = bytes_from_f32(vals);
    ASSERT_TRUE(clear_negative_zeros_f32(raw).has_value());
    const auto words = u32_from_bytes(raw);
    EXPECT_EQ(words[0], 0x0000'0000U);
    EXPECT_EQ(words[1], 0x0000'0000U);
    EXPECT_EQ(words[2], std::bit_cast<std::uint32_t>(1.5F));
    EXPECT_EQ(words[3], 0x0000'0000U);
    EXPECT_EQ(words[4], std::bit_cast<std::uint32_t>(-3.25F));

    std::array<std::byte, 3> odd{};
    expect_error(clear_negative_zeros_f32(odd), ReceiptValueError::MismatchedLengths);
}

TEST(ReceiptValuesReadback, ReadColumnsZeroCopyRowFastPathAndConversion) {
    // 1. Zero-copy contiguous F32 with view_offset > 0
    const auto f32_layout =
        ReceiptTensorLayout::make_contiguous(ReceiptScalarType::F32, 4, {3, 2, 1, 1}, 8U);
    ASSERT_TRUE(f32_layout.has_value());
    std::vector<float> root_vals = {-1.0F, -2.0F, 10.0F, 20.0F, 30.0F, 40.0F, 50.0F, 60.0F};
    const auto root_f32 = bytes_from_f32(root_vals);
    std::vector<std::byte> scratch;
    const auto zc = read_columns_to_host(root_f32, *f32_layout, must_axis(1), scratch);
    ASSERT_TRUE(zc.has_value());
    EXPECT_EQ(zc->data(), root_f32.data() + 8U);
    EXPECT_THAT(f32_from_bytes(*zc), ElementsAre(10.0F, 20.0F, 30.0F, 40.0F, 50.0F, 60.0F));

    // 2. Fast row-copy path: non-contiguous outer stride or axis=1 with ne[2]>1
    const auto strided_f32 =
        ReceiptTensorLayout::make(ReceiptScalarType::F32, 4, {2, 2, 2, 1}, {4U, 8U, 24U, 48U});
    ASSERT_TRUE(strided_f32.has_value());
    std::vector<float> padded_root = {
        1.0F, 2.0F, 3.0F, 4.0F, 99.0F, 99.0F, // slice i2=0 + 8 bytes padding
        5.0F, 6.0F, 7.0F, 8.0F, 99.0F, 99.0F, // slice i2=1
    };
    const auto padded_bytes = bytes_from_f32(padded_root);
    const auto fast = read_columns_to_host(padded_bytes, *strided_f32, must_axis(1), scratch);
    ASSERT_TRUE(fast.has_value());
    // Column 0 (i1=0): i2=0 -> {1,2}, i2=1 -> {5,6}. Column 1 (i1=1): i2=0 -> {3,4}, i2=1 -> {7,8}
    EXPECT_THAT(f32_from_bytes(*fast), ElementsAre(1.0F, 2.0F, 5.0F, 6.0F, 3.0F, 4.0F, 7.0F, 8.0F));

    // 3. F16 with axis = 0 (element-wise conversion)
    const auto f16_layout =
        ReceiptTensorLayout::make_contiguous(ReceiptScalarType::F16, 2, {2, 3, 1, 1});
    ASSERT_TRUE(f16_layout.has_value());
    const std::array<std::uint16_t, 6> f16_words = {
        0x3C00U, 0x4000U, // col 0: 1.0, col 1: 2.0 (at i1=0)
        0x4200U, 0x4400U, // col 0: 3.0, col 1: 4.0 (at i1=1)
        0x4500U, 0x4600U, // col 0: 5.0, col 1: 6.0 (at i1=2)
    };
    const auto f16_bytes = bytes_from_u16(f16_words);
    const auto conv = read_columns_to_host(f16_bytes, *f16_layout, must_axis(0), scratch);
    ASSERT_TRUE(conv.has_value());
    EXPECT_THAT(f32_from_bytes(*conv), ElementsAre(1.0F, 3.0F, 5.0F, 2.0F, 4.0F, 6.0F));

    // 4. Bf16 -> F32
    const auto bf16_layout =
        ReceiptTensorLayout::make_contiguous(ReceiptScalarType::Bf16, 2, {2, 1, 1, 1});
    ASSERT_TRUE(bf16_layout.has_value());
    const std::array<std::uint16_t, 2> bf16_words = {0x3F80U, 0xC000U};
    const auto bf16_bytes = bytes_from_u16(bf16_words);
    const auto bf_conv =
        read_columns_to_host(bf16_bytes, *bf16_layout, ReceiptTokenAxis::single(), scratch);
    ASSERT_TRUE(bf_conv.has_value());
    EXPECT_THAT(f32_from_bytes(*bf_conv), ElementsAre(1.0F, -2.0F));

    // 5. I32 transposed (axis = 0)
    const auto i32_layout =
        ReceiptTensorLayout::make_contiguous(ReceiptScalarType::I32, 4, {2, 2, 1, 1});
    ASSERT_TRUE(i32_layout.has_value());
    const std::array<std::int32_t, 4> i32_vals = {10, 20, 30, 40};
    std::vector<std::byte> i32_bytes(16);
    for (std::size_t i = 0; i < 4; ++i) {
        const auto raw = std::bit_cast<std::array<std::byte, 4>>(i32_vals[i]);
        std::ranges::copy(raw, i32_bytes.begin() + static_cast<std::ptrdiff_t>(i * 4U));
    }
    const auto i32_conv = read_columns_to_host(i32_bytes, *i32_layout, must_axis(0), scratch);
    ASSERT_TRUE(i32_conv.has_value());
    EXPECT_THAT(u32_from_bytes(*i32_conv), ElementsAre(10U, 30U, 20U, 40U));

    // 6. Error paths: truncated buffer & UnsupportedScalarType
    expect_error(
        read_columns_to_host(std::span{root_f32}.first(12U), *f32_layout, must_axis(1), scratch),
        ReceiptValueError::TruncatedBuffer);
    const auto other_layout =
        ReceiptTensorLayout::make_contiguous(ReceiptScalarType::Other, 4, {2, 1, 1, 1});
    ASSERT_TRUE(other_layout.has_value());
    expect_error(read_columns_to_host(root_f32, *other_layout, ReceiptTokenAxis::single(), scratch),
                 ReceiptValueError::UnsupportedScalarType);
}

TEST(ReceiptValuesCoalesce, CoalescesContiguousRunsAndRejectsOverflow) {
    const auto empty = coalesce_row_copies({}, ReceiptRowCopySpec{
                                                   .base_offset = 100,
                                                   .row_bytes = 64,
                                                   .row_stride = 64,
                                                   .dst_offset = 200,
                                               });
    ASSERT_TRUE(empty.has_value());
    EXPECT_THAT(*empty, IsEmpty());

    const std::array<std::uint32_t, 6> cells = {5, 6, 7, 2, 3, 9};
    const auto coalesced = coalesce_row_copies(cells, ReceiptRowCopySpec{
                                                          .base_offset = 100,
                                                          .row_bytes = 64,
                                                          .row_stride = 64,
                                                          .dst_offset = 200,
                                                      });
    ASSERT_TRUE(coalesced.has_value());
    EXPECT_THAT(
        *coalesced,
        ElementsAre(
            ReceiptCopyRange{.src_offset = 100 + 5 * 64, .dst_offset = 200, .size_bytes = 192},
            ReceiptCopyRange{
                .src_offset = 100 + 2 * 64, .dst_offset = 200 + 3 * 64, .size_bytes = 128},
            ReceiptCopyRange{
                .src_offset = 100 + 9 * 64, .dst_offset = 200 + 5 * 64, .size_bytes = 64}));

    // When row_stride != row_bytes, contiguous cell ids still emit one range per row.
    const auto uncoalesced = coalesce_row_copies(cells, ReceiptRowCopySpec{
                                                            .base_offset = 100,
                                                            .row_bytes = 64,
                                                            .row_stride = 128,
                                                            .dst_offset = 200,
                                                        });
    ASSERT_TRUE(uncoalesced.has_value());
    ASSERT_EQ(uncoalesced->size(), cells.size());
    EXPECT_EQ((*uncoalesced)[1], (ReceiptCopyRange{
                                     .src_offset = 100 + 6 * 128,
                                     .dst_offset = 200 + 64,
                                     .size_bytes = 64,
                                 }));

    const std::array<std::uint32_t, 2> one_cell = {2, 3};
    expect_error(coalesce_row_copies(one_cell,
                                     ReceiptRowCopySpec{
                                         .base_offset = std::numeric_limits<std::size_t>::max(),
                                         .row_bytes = 64,
                                         .row_stride = 64,
                                         .dst_offset = 0,
                                     }),
                 ReceiptValueError::Overflow);
}

TEST(ReceiptValuesDistance, ComputesExactL2DistancesAndRejectsMismatchedSpans) {
    const std::array<float, 3> stored = {1.0F, 4.0F, 0.0F};
    const std::array<float, 3> rounded = {1.0F, 2.0F, 1.0F};
    const std::array<float, 3> computed = {1.0F, 1.0F, 0.0F};
    const auto dist = compute_receipt_row_distance(ReceiptRowDistanceInputs{
        .stored_dequantized = stored,
        .rounded_reference = rounded,
        .computed_reference = computed,
    });
    ASSERT_TRUE(dist.has_value());
    EXPECT_DOUBLE_EQ(dist->stored_l2, 3.0);
    EXPECT_DOUBLE_EQ(dist->rounding_l2, std::sqrt(2.0));
    EXPECT_DOUBLE_EQ(dist->reference_norm, std::sqrt(2.0));

    const auto empty = compute_receipt_row_distance(ReceiptRowDistanceInputs{});
    ASSERT_TRUE(empty.has_value());
    EXPECT_EQ(*empty,
              (ReceiptRowDistance{.stored_l2 = 0.0, .rounding_l2 = 0.0, .reference_norm = 0.0}));

    const std::array<float, 2> short_span = {1.0F, 2.0F};
    expect_error(compute_receipt_row_distance(ReceiptRowDistanceInputs{
                     .stored_dequantized = short_span,
                     .rounded_reference = rounded,
                     .computed_reference = computed,
                 }),
                 ReceiptValueError::MismatchedLengths);
}

RC_GTEST_PROP(ReceiptValuesProp, ReadColumnsMatchesElementByElementReference, ()) {
    const auto d0 = *rc::gen::inRange<std::int64_t>(1, 5);
    const auto d1 = *rc::gen::inRange<std::int64_t>(1, 5);
    const auto d2 = *rc::gen::inRange<std::int64_t>(1, 4);
    const auto d3 = *rc::gen::inRange<std::int64_t>(1, 3);
    const auto axis_raw = *rc::gen::inRange<std::int32_t>(0, 5);
    const auto view_elems = *rc::gen::inRange<std::size_t>(0, 4);
    const ReceiptTokenAxis axis = *ReceiptTokenAxis::make(axis_raw);

    const std::array<std::int64_t, 4> ne = {d0, d1, d2, d3};
    const std::size_t view_offset = view_elems * 4U;
    const auto layout =
        ReceiptTensorLayout::make_contiguous(ReceiptScalarType::F32, 4, ne, view_offset);
    RC_ASSERT(layout.has_value());

    const std::size_t total_elems = layout->element_count() + view_elems;
    std::vector<float> host(total_elems);
    for (std::size_t i = 0; i < total_elems; ++i) {
        host[i] = static_cast<float>(i) * 0.25F - 3.5F;
    }
    const auto root_bytes = bytes_from_f32(host);

    std::vector<std::byte> scratch;
    const auto result = read_columns_to_host(root_bytes, *layout, axis, scratch);
    RC_ASSERT(result.has_value());
    const auto out_f32 = f32_from_bytes(*result);
    RC_ASSERT(out_f32.size() == layout->element_count());

    const std::int64_t n_cols = columns_of(*layout, axis);
    const std::optional<std::int64_t> col_len = column_length(*layout, axis);
    RC_ASSERT(col_len.has_value());

    std::array<std::int64_t, 4> col_ne = ne;
    const auto tracked = axis.axis_index();
    if (tracked) col_ne[*tracked] = 1;

    std::size_t cursor = 0;
    for (std::int64_t j = 0; j < n_cols; ++j) {
        for (std::int64_t i3 = 0; i3 < col_ne[3]; ++i3) {
            for (std::int64_t i2 = 0; i2 < col_ne[2]; ++i2) {
                for (std::int64_t i1 = 0; i1 < col_ne[1]; ++i1) {
                    for (std::int64_t i0 = 0; i0 < col_ne[0]; ++i0) {
                        std::array<std::int64_t, 4> coord = {i0, i1, i2, i3};
                        if (tracked) coord[*tracked] = j;
                        const std::size_t elem_offset =
                            view_elems + static_cast<std::size_t>(coord[0]) +
                            static_cast<std::size_t>(coord[1]) * static_cast<std::size_t>(ne[0]) +
                            static_cast<std::size_t>(coord[2]) *
                                static_cast<std::size_t>(ne[0] * ne[1]) +
                            static_cast<std::size_t>(coord[3]) *
                                static_cast<std::size_t>(ne[0] * ne[1] * ne[2]);
                        RC_ASSERT(out_f32[cursor++] == host[elem_offset]);
                    }
                }
            }
        }
    }
}

RC_GTEST_PROP(ReceiptValuesProp, CoalesceRowCopiesPreservesTotalSizeAndRowOffsets, ()) {
    const auto cells = *rc::gen::container<std::vector<std::uint32_t>>(
        *rc::gen::inRange<std::size_t>(0, 24), rc::gen::inRange<std::uint32_t>(0, 16));
    const std::size_t row_bytes = 64U;
    const bool dense = *rc::gen::arbitrary<bool>();
    const std::size_t row_stride = dense ? row_bytes : 128U;
    const ReceiptRowCopySpec spec{
        .base_offset = 32U,
        .row_bytes = row_bytes,
        .row_stride = row_stride,
        .dst_offset = 16U,
    };
    const auto ranges = coalesce_row_copies(cells, spec);
    RC_ASSERT(ranges.has_value());

    std::size_t total_bytes = 0;
    std::size_t row_idx = 0;
    for (const auto& r : *ranges) {
        RC_ASSERT(r.size_bytes % row_bytes == 0U);
        const std::size_t rows = r.size_bytes / row_bytes;
        RC_ASSERT(r.dst_offset == spec.dst_offset + row_idx * row_bytes);
        for (std::size_t k = 0; k < rows; ++k) {
            RC_ASSERT(r.src_offset + k * row_stride ==
                      spec.base_offset + static_cast<std::size_t>(cells[row_idx + k]) * row_stride);
        }
        total_bytes += r.size_bytes;
        row_idx += rows;
    }
    RC_ASSERT(row_idx == cells.size());
    RC_ASSERT(total_bytes == cells.size() * row_bytes);
}

} // namespace
