#include "receipts_digest.h"

#include <gtest/gtest.h>

#include <array>
#include <concepts>
#include <cstdint>
#include <limits>
#include <optional>
#include <span>
#include <type_traits>
#include <utility>
#include <vector>

namespace {

using skippy::ReceiptDigestAxis;
using skippy::ReceiptDigestConversion;
using skippy::ReceiptDigestDescriptor;
using skippy::ReceiptDigestError;
using skippy::ReceiptDigestFlags;
using skippy::ReceiptDigestPlan;
using skippy::ReceiptDigestTargetSpec;

// ---- T12 strong-type and borrow-view contract pins --------------------------

static_assert(!std::is_default_constructible_v<ReceiptDigestAxis>);
static_assert(!std::is_constructible_v<ReceiptDigestAxis, std::int32_t>);
static_assert(std::is_trivially_copyable_v<ReceiptDigestAxis>);

static_assert(ReceiptDigestAxis::make(0).has_value());
static_assert(ReceiptDigestAxis::make(3).has_value());
static_assert(ReceiptDigestAxis::make(4).has_value());
static_assert(!ReceiptDigestAxis::make(-1).has_value());
static_assert(!ReceiptDigestAxis::make(5).has_value());
static_assert(ReceiptDigestAxis::single().is_single());
static_assert(!ReceiptDigestAxis::single().is_tracked());
static_assert(ReceiptDigestAxis::single().axis_index() == std::nullopt);
static_assert(ReceiptDigestAxis::make(2).has_value() && (*ReceiptDigestAxis::make(2)).is_tracked());
static_assert(ReceiptDigestAxis::make(2).has_value() &&
              (*ReceiptDigestAxis::make(2)).axis_index() == std::optional<std::size_t>{2});

static_assert(std::to_underlying(ReceiptDigestConversion::Raw) == 0);
static_assert(std::to_underlying(ReceiptDigestConversion::F16) == 1);
static_assert(std::to_underlying(ReceiptDigestConversion::Bf16) == 2);
static_assert(sizeof(ReceiptDigestDescriptor) == 64);

template <typename T>
concept HasDescriptorsOnLvalue = requires(const T& p) { p.descriptors(); };
template <typename T>
concept HasDescriptorsOnRvalue = requires(T p) { std::move(p).descriptors(); };
template <typename T>
concept HasFirstDigestsOnRvalue = requires(T p) { std::move(p).first_digests(); };
template <typename T>
concept HasCellsOnRvalue = requires(T p) { std::move(p).cells(); };
template <typename T>
concept HasBasesOnRvalue = requires(T p) { std::move(p).bases(); };
template <typename T>
concept HasMutableBasesOnRvalue = requires(T p) { std::move(p).mutable_bases(); };

static_assert(HasDescriptorsOnLvalue<ReceiptDigestPlan>);
static_assert(!HasDescriptorsOnRvalue<ReceiptDigestPlan>);
static_assert(!HasFirstDigestsOnRvalue<ReceiptDigestPlan>);
static_assert(!HasCellsOnRvalue<ReceiptDigestPlan>);
static_assert(!HasBasesOnRvalue<ReceiptDigestPlan>);
static_assert(!HasMutableBasesOnRvalue<ReceiptDigestPlan>);

static_assert(ReceiptDigestPlan::kOnHost == std::numeric_limits<std::uint64_t>::max());

TEST(ReceiptsDigestTest, AxisValidationBounds) {
    for (std::int32_t axis = 0; axis <= 3; ++axis) {
        const auto made = ReceiptDigestAxis::make(axis);
        ASSERT_TRUE(made.has_value());
        EXPECT_TRUE(made->is_tracked());
        EXPECT_FALSE(made->is_single());
        EXPECT_EQ(made->axis_index(), static_cast<std::size_t>(axis));
        EXPECT_EQ(made->value(), axis);
    }
    const auto single = ReceiptDigestAxis::make(4);
    ASSERT_TRUE(single.has_value());
    EXPECT_EQ(*single, ReceiptDigestAxis::single());
    EXPECT_TRUE(single->is_single());
    EXPECT_FALSE(single->is_tracked());
    EXPECT_EQ(single->axis_index(), std::nullopt);

    for (std::int32_t bad : {-100, -1, 5, 42}) {
        const auto res = ReceiptDigestAxis::make(bad);
        ASSERT_FALSE(res.has_value());
        EXPECT_EQ(res.error(), ReceiptDigestError::InvalidExtents);
    }
}

TEST(ReceiptsDigestTest, ValueDescriptorPlansContiguousTrackedAndSingleLayouts) {
    const auto axis1 = ReceiptDigestAxis::make(1);
    ASSERT_TRUE(axis1.has_value());

    const ReceiptDigestTargetSpec f32_spec{
        .device_address = 0x1000'0000ULL,
        .conversion = ReceiptDigestConversion::Raw,
        .element_bytes = 4,
        .ne = {64, 5, 1, 1},
        .nb = {4, 256, 1280, 1280},
        .axis = *axis1,
        .unsigned_zeros = true,
        .on_compute_device = true,
    };
    const auto f32_desc = skippy::plan_value_digest_descriptor(f32_spec);
    ASSERT_TRUE(f32_desc.has_value());
    EXPECT_EQ(f32_desc->device_address(), 0x1000'0000ULL);
    EXPECT_EQ(f32_desc->segment_bytes(), 256ULL);
    EXPECT_EQ(f32_desc->segment_stride(), 256ULL);
    EXPECT_EQ(f32_desc->segment_count(), 1ULL);
    EXPECT_EQ(f32_desc->column_stride(), 256ULL);
    EXPECT_EQ(f32_desc->column_count(), 5ULL);
    EXPECT_EQ(f32_desc->flags(), std::to_underlying(ReceiptDigestConversion::Raw) |
                                     std::to_underlying(ReceiptDigestFlags::UnsignedZero));
    EXPECT_EQ(f32_desc->reserved(), 0ULL);

    const auto axis3 = ReceiptDigestAxis::make(3);
    ASSERT_TRUE(axis3.has_value());
    const ReceiptDigestTargetSpec f16_strided{
        .device_address = 0x2000'0000ULL,
        .conversion = ReceiptDigestConversion::F16,
        .element_bytes = 2,
        .ne = {8, 3, 2, 4},
        .nb = {2, 32, 96, 192},
        .axis = *axis3,
        .on_compute_device = true,
    };
    const auto f16_desc = skippy::plan_value_digest_descriptor(f16_strided);
    ASSERT_TRUE(f16_desc.has_value());
    EXPECT_EQ(f16_desc->segment_bytes(), 16ULL);
    EXPECT_EQ(f16_desc->segment_stride(), 32ULL);
    EXPECT_EQ(f16_desc->segment_count(), 6ULL);
    EXPECT_EQ(f16_desc->column_stride(), 192ULL);
    EXPECT_EQ(f16_desc->column_count(), 4ULL);
    EXPECT_EQ(f16_desc->flags(), std::to_underlying(ReceiptDigestConversion::F16));

    const ReceiptDigestTargetSpec bf16_single{
        .device_address = 0x3000'0000ULL,
        .conversion = ReceiptDigestConversion::Bf16,
        .element_bytes = 2,
        .ne = {16, 2, 3, 1},
        .nb = {2, 32, 64, 192},
        .axis = ReceiptDigestAxis::single(),
        .on_compute_device = true,
    };
    const auto bf16_desc = skippy::plan_value_digest_descriptor(bf16_single);
    ASSERT_TRUE(bf16_desc.has_value());
    EXPECT_EQ(bf16_desc->segment_bytes(), 32ULL);
    EXPECT_EQ(bf16_desc->segment_stride(), 32ULL);
    EXPECT_EQ(bf16_desc->segment_count(), 6ULL);
    EXPECT_EQ(bf16_desc->column_stride(), 0ULL);
    EXPECT_EQ(bf16_desc->column_count(), 1ULL);
    EXPECT_EQ(bf16_desc->flags(), std::to_underlying(ReceiptDigestConversion::Bf16));
}

TEST(ReceiptsDigestTest, ValueDescriptorHandlesZeroExtentAndRejectsMalformedLayouts) {
    const auto axis1 = ReceiptDigestAxis::make(1);
    ASSERT_TRUE(axis1.has_value());

    const ReceiptDigestTargetSpec empty_tensor{
        .device_address = 0x1000ULL,
        .conversion = ReceiptDigestConversion::Raw,
        .element_bytes = 4,
        .ne = {16, 0, 1, 1},
        .nb = {4, 64, 64, 64},
        .axis = *axis1,
        .on_compute_device = true,
    };
    const auto empty_desc = skippy::plan_value_digest_descriptor(empty_tensor);
    ASSERT_TRUE(empty_desc.has_value());
    EXPECT_EQ(empty_desc->column_count(), 0ULL);

    const auto axis0 = ReceiptDigestAxis::make(0);
    ASSERT_TRUE(axis0.has_value());
    {
        auto bad = empty_tensor;
        bad.ne = {4, 2, 1, 1};
        bad.axis = *axis0;
        const auto res = skippy::plan_value_digest_descriptor(bad);
        ASSERT_FALSE(res.has_value());
        EXPECT_EQ(res.error(), ReceiptDigestError::AxisZeroUnsupported);
    }
    {
        auto bad = empty_tensor;
        bad.ne = {4, 2, 1, 1};
        bad.nb[0] = 8;
        const auto res = skippy::plan_value_digest_descriptor(bad);
        ASSERT_FALSE(res.has_value());
        EXPECT_EQ(res.error(), ReceiptDigestError::NonContiguousDim0);
    }
    {
        auto bad = empty_tensor;
        bad.conversion = std::nullopt;
        const auto res = skippy::plan_value_digest_descriptor(bad);
        ASSERT_FALSE(res.has_value());
        EXPECT_EQ(res.error(), ReceiptDigestError::UnsupportedScalarType);
    }
    {
        auto bad = empty_tensor;
        bad.element_bytes = 0;
        const auto res = skippy::plan_value_digest_descriptor(bad);
        ASSERT_FALSE(res.has_value());
        EXPECT_EQ(res.error(), ReceiptDigestError::UnsupportedScalarType);
    }
    {
        auto bad = empty_tensor;
        bad.ne = {4, -1, 1, 1};
        const auto res = skippy::plan_value_digest_descriptor(bad);
        ASSERT_FALSE(res.has_value());
        EXPECT_EQ(res.error(), ReceiptDigestError::InvalidExtents);
    }
    {
        const ReceiptDigestTargetSpec non_uniform{
            .device_address = 0x1000ULL,
            .conversion = ReceiptDigestConversion::Raw,
            .element_bytes = 4,
            .ne = {4, 2, 2, 1},
            .nb = {4, 16, 48, 96},
            .axis = ReceiptDigestAxis::single(),
            .on_compute_device = true,
        };
        const auto res = skippy::plan_value_digest_descriptor(non_uniform);
        ASSERT_FALSE(res.has_value());
        EXPECT_EQ(res.error(), ReceiptDigestError::NonUniformSegmentStrides);
    }
    {
        const auto axis2 = ReceiptDigestAxis::make(2);
        ASSERT_TRUE(axis2.has_value());
        const ReceiptDigestTargetSpec split_axis_non_uniform{
            .device_address = 0x1000ULL,
            .conversion = ReceiptDigestConversion::F16,
            .element_bytes = 2,
            .ne = {8, 3, 4, 2},
            .nb = {2, 32, 96, 384},
            .axis = *axis2,
            .on_compute_device = true,
        };
        const auto res = skippy::plan_value_digest_descriptor(split_axis_non_uniform);
        ASSERT_FALSE(res.has_value());
        EXPECT_EQ(res.error(), ReceiptDigestError::NonUniformSegmentStrides);
    }
    {
        const ReceiptDigestTargetSpec overflow_seg{
            .device_address = 0x1000ULL,
            .conversion = ReceiptDigestConversion::Raw,
            .element_bytes = 4,
            .ne = {std::numeric_limits<std::int64_t>::max(), 1, 1, 1},
            .nb = {4, 16, 16, 16},
            .axis = *axis1,
            .on_compute_device = true,
        };
        const auto res = skippy::plan_value_digest_descriptor(overflow_seg);
        ASSERT_FALSE(res.has_value());
        EXPECT_EQ(res.error(), ReceiptDigestError::Overflow);
    }
}

TEST(ReceiptsDigestTest, StoredRowsDescriptorPlansCellIndexedLayout) {
    const ReceiptDigestTargetSpec rows_spec{
        .device_address = 0x4000'0000ULL,
        .is_stored_rows = true,
        .on_compute_device = true,
        .row_bytes = 128,
        .stored_stride = 256,
    };
    const auto desc = skippy::plan_stored_rows_digest_descriptor(rows_spec, 3);
    ASSERT_TRUE(desc.has_value());
    EXPECT_EQ(desc->device_address(), 0x4000'0000ULL);
    EXPECT_EQ(desc->segment_bytes(), 128ULL);
    EXPECT_EQ(desc->segment_stride(), 128ULL);
    EXPECT_EQ(desc->segment_count(), 1ULL);
    EXPECT_EQ(desc->column_stride(), 256ULL);
    EXPECT_EQ(desc->column_count(), 3ULL);
    EXPECT_EQ(desc->flags(), std::to_underlying(ReceiptDigestConversion::Raw) |
                                 std::to_underlying(ReceiptDigestFlags::CellIndexed));
    EXPECT_EQ(desc->reserved(), 0ULL);

    ReceiptDigestTargetSpec zero_row = rows_spec;
    zero_row.row_bytes = 0;
    const auto bad = skippy::plan_stored_rows_digest_descriptor(zero_row, 3);
    ASSERT_FALSE(bad.has_value());
    EXPECT_EQ(bad.error(), ReceiptDigestError::InvalidExtents);
}

TEST(ReceiptsDigestTest, PlanAggregatesHostDeviceAndStoredRowsTargets) {
    const auto axis1 = ReceiptDigestAxis::make(1);
    ASSERT_TRUE(axis1.has_value());

    const std::array<ReceiptDigestTargetSpec, 3> targets{
        ReceiptDigestTargetSpec{
            .on_host = true,
        },
        ReceiptDigestTargetSpec{
            .device_address = 0x1111'0000ULL,
            .conversion = ReceiptDigestConversion::F16,
            .element_bytes = 2,
            .ne = {8, 4, 1, 1},
            .nb = {2, 16, 64, 64},
            .axis = *axis1,
            .unsigned_zeros = true,
            .on_compute_device = true,
        },
        ReceiptDigestTargetSpec{
            .device_address = 0x2222'0000ULL,
            .is_stored_rows = true,
            .on_compute_device = true,
            .row_bytes = 64,
            .stored_stride = 128,
        },
    };
    const std::array<std::uint32_t, 2> cells{7U, 19U};
    auto planned = skippy::plan_receipt_digests(targets, cells);
    ASSERT_TRUE(planned.has_value());
    EXPECT_FALSE(planned->empty());
    EXPECT_EQ(planned->total_digests(), 6ULL);
    ASSERT_EQ(planned->descriptors().size(), 2U);
    ASSERT_EQ(planned->first_digests().size(), 3U);
    EXPECT_EQ(planned->first_digests()[0], ReceiptDigestPlan::kOnHost);
    EXPECT_EQ(planned->first_digests()[1], 0ULL);
    EXPECT_EQ(planned->first_digests()[2], 4ULL);
    ASSERT_EQ(planned->cells().size(), 2U);
    EXPECT_EQ(planned->cells()[0], 7U);
    EXPECT_EQ(planned->cells()[1], 19U);
    ASSERT_EQ(planned->bases().size(), 2U * (2U + 1U));
    for (std::uint64_t b : planned->bases()) {
        EXPECT_EQ(b, 0ULL);
    }

    planned->mutable_bases()[0] = 42ULL;
    EXPECT_EQ(planned->bases()[0], 42ULL);
}

TEST(ReceiptsDigestTest, PlanRejectsEmptyHostOnlyAndOffDeviceTargets) {
    const std::array<std::uint32_t, 2> cells{0U, 1U};

    {
        const auto res = skippy::plan_receipt_digests({}, cells);
        ASSERT_FALSE(res.has_value());
        EXPECT_EQ(res.error(), ReceiptDigestError::EmptyTargets);
    }
    {
        const std::array<ReceiptDigestTargetSpec, 2> host_only{
            ReceiptDigestTargetSpec{.on_host = true},
            ReceiptDigestTargetSpec{.on_host = true},
        };
        const auto res = skippy::plan_receipt_digests(host_only, cells);
        ASSERT_FALSE(res.has_value());
        EXPECT_EQ(res.error(), ReceiptDigestError::HostOnlyTargets);
    }
    {
        const std::array<ReceiptDigestTargetSpec, 1> off_device_value{
            ReceiptDigestTargetSpec{.on_host = false, .on_compute_device = false},
        };
        const auto res = skippy::plan_receipt_digests(off_device_value, cells);
        ASSERT_FALSE(res.has_value());
        EXPECT_EQ(res.error(), ReceiptDigestError::DeviceMismatch);
    }
    {
        const std::array<ReceiptDigestTargetSpec, 1> host_stored_rows{
            ReceiptDigestTargetSpec{
                .is_stored_rows = true,
                .on_host = true,
                .on_compute_device = false,
                .row_bytes = 64,
                .stored_stride = 64,
            },
        };
        const auto res = skippy::plan_receipt_digests(host_stored_rows, cells);
        ASSERT_FALSE(res.has_value());
        EXPECT_EQ(res.error(), ReceiptDigestError::DeviceMismatch);
    }
}

TEST(ReceiptsDigestTest, MoveResetsSourceAndPreservesBorrowViewsUnderAsan) {
    const auto axis1 = ReceiptDigestAxis::make(1);
    ASSERT_TRUE(axis1.has_value());

    std::vector<ReceiptDigestTargetSpec> targets;
    targets.reserve(64);
    for (std::size_t i = 0; i < 64; ++i) {
        targets.push_back(ReceiptDigestTargetSpec{
            .device_address = 0x1000'0000ULL + (i * 0x1000ULL),
            .conversion = ReceiptDigestConversion::Raw,
            .element_bytes = 4,
            .ne = {16, 3, 1, 1},
            .nb = {4, 64, 192, 192},
            .axis = *axis1,
            .on_compute_device = true,
        });
    }
    std::vector<std::uint32_t> cells(128);
    for (std::uint32_t i = 0; i < 128; ++i) {
        cells[i] = i * 2U;
    }

    auto plan = skippy::plan_receipt_digests(targets, cells);
    ASSERT_TRUE(plan.has_value());
    ASSERT_EQ(plan->descriptors().size(), 64U);
    EXPECT_EQ(plan->total_digests(), 192ULL);

    ReceiptDigestPlan moved_ctor{std::move(*plan)};
    EXPECT_TRUE(plan->empty());
    EXPECT_TRUE(plan->descriptors().empty());
    EXPECT_TRUE(plan->first_digests().empty());
    EXPECT_TRUE(plan->cells().empty());
    EXPECT_TRUE(plan->bases().empty());
    EXPECT_EQ(plan->total_digests(), 0ULL);

    ASSERT_EQ(moved_ctor.descriptors().size(), 64U);
    EXPECT_EQ(moved_ctor.descriptors().front().device_address(), 0x1000'0000ULL);
    EXPECT_EQ(moved_ctor.descriptors().back().device_address(),
              0x1000'0000ULL + (63ULL * 0x1000ULL));
    EXPECT_EQ(moved_ctor.total_digests(), 192ULL);

    ReceiptDigestPlan moved_assign;
    moved_assign = std::move(moved_ctor);
    EXPECT_TRUE(moved_ctor.empty());
    EXPECT_TRUE(moved_ctor.descriptors().empty());
    EXPECT_EQ(moved_ctor.total_digests(), 0ULL);

    const std::span<const ReceiptDigestDescriptor> descs = moved_assign.descriptors();
    const std::span<const std::uint64_t> firsts = moved_assign.first_digests();
    const std::span<const std::uint32_t> cell_view = moved_assign.cells();
    const std::span<const std::uint64_t> base_view = moved_assign.bases();
    ASSERT_EQ(descs.size(), 64U);
    ASSERT_EQ(firsts.size(), 64U);
    ASSERT_EQ(cell_view.size(), 128U);
    ASSERT_EQ(base_view.size(), 130U);
    EXPECT_EQ(firsts.back(), 189ULL);
    EXPECT_EQ(cell_view.back(), 254U);
}

} // namespace
