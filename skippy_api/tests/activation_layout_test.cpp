#include "activation_layout.h"

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <expected>
#include <functional>
#include <limits>
#include <optional>
#include <ranges>
#include <span>
#include <type_traits>
#include <utility>
#include <vector>

namespace {

using skippy::ActivationBlockSpec;
using skippy::ActivationBoundarySpec;
using skippy::ActivationFrameDescriptor;
using skippy::ActivationIdentity;
using skippy::ActivationInputValidationRequest;
using skippy::ActivationLayoutError;
using skippy::ActivationPartDescriptor;
using skippy::ActivationPartRank;
using skippy::ActivationPartSpec;
using skippy::ActivationResolvedPart;
using skippy::OutputFramePlanRequest;
using skippy::PackedPartLayout;
using skippy::TokenAxis;

// ---- T12 strong-type contracts and borrow pins ----------------------------

static_assert(!std::is_default_constructible_v<ActivationIdentity>);
static_assert(!std::is_constructible_v<ActivationIdentity,
                                       std::array<std::uint8_t, skippy::kActivationIdentityBytes>>);
static_assert(!std::is_constructible_v<ActivationIdentity, std::span<const std::uint8_t>>);
static_assert(std::is_trivially_copyable_v<ActivationIdentity>);

static_assert(!std::is_default_constructible_v<ActivationPartRank>);
static_assert(!std::is_constructible_v<ActivationPartRank, std::uint32_t>);
static_assert(std::is_trivially_copyable_v<ActivationPartRank>);

static_assert(!std::is_default_constructible_v<TokenAxis>);
static_assert(!std::is_constructible_v<TokenAxis, std::int32_t>);
static_assert(!std::is_constructible_v<TokenAxis, std::int32_t, ActivationPartRank>);
static_assert(std::is_trivially_copyable_v<TokenAxis>);

static_assert(!std::is_default_constructible_v<ActivationBlockSpec>);
static_assert(
    !std::is_constructible_v<ActivationBlockSpec, std::uint32_t, std::uint64_t, std::uint64_t>);
static_assert(std::is_trivially_copyable_v<ActivationBlockSpec>);

static_assert(!std::is_default_constructible_v<ActivationPartSpec>);
static_assert(!std::is_constructible_v<ActivationPartSpec, ActivationPartSpec::Spec>);
static_assert(std::is_trivially_copyable_v<ActivationPartSpec>);

static_assert(!std::is_default_constructible_v<ActivationBoundarySpec>);
static_assert(std::is_nothrow_move_constructible_v<ActivationBoundarySpec>);
static_assert(std::is_nothrow_destructible_v<ActivationBoundarySpec>);
static_assert(std::is_nothrow_move_constructible_v<ActivationFrameDescriptor>);
static_assert(std::is_nothrow_destructible_v<ActivationFrameDescriptor>);

template <typename T>
concept IdentityBytesOfLvalue = requires(const T& id) { id.as_bytes(); };
template <typename T>
concept IdentityBytesOfTemporary = requires(T id) { std::move(id).as_bytes(); };
template <typename T>
concept IdentityBytesOfConstTemporary = requires(const T id) { std::move(id).as_bytes(); };

static_assert(IdentityBytesOfLvalue<ActivationIdentity>);
static_assert(!IdentityBytesOfTemporary<ActivationIdentity>);
static_assert(!IdentityBytesOfConstTemporary<ActivationIdentity>);
static_assert(std::same_as<decltype(std::declval<const ActivationIdentity&>().as_bytes()),
                           std::span<const std::uint8_t, skippy::kActivationIdentityBytes>>);

template <typename T>
concept PartsOfLvalue = requires(const T& holder) { holder.parts(); };
template <typename T>
concept PartsOfTemporary = requires(T holder) { std::move(holder).parts(); };
template <typename T>
concept PartsOfConstTemporary = requires(const T holder) { std::move(holder).parts(); };

static_assert(PartsOfLvalue<ActivationBoundarySpec>);
static_assert(!PartsOfTemporary<ActivationBoundarySpec>);
static_assert(!PartsOfConstTemporary<ActivationBoundarySpec>);
static_assert(PartsOfLvalue<ActivationFrameDescriptor>);
static_assert(!PartsOfTemporary<ActivationFrameDescriptor>);
static_assert(!PartsOfConstTemporary<ActivationFrameDescriptor>);

ActivationIdentity make_id(std::uint8_t tag) {
    std::array<std::uint8_t, skippy::kActivationIdentityBytes> raw{};
    raw.fill(tag);
    raw[0] = tag;
    raw[31] = static_cast<std::uint8_t>(tag ^ 0xA5U);
    const auto id = ActivationIdentity::from_bytes(raw);
    if (!id.has_value()) std::abort();
    return *id;
}

ActivationPartRank must_rank(std::uint32_t r) {
    const auto rank = ActivationPartRank::make(r);
    if (!rank.has_value()) std::abort();
    return *rank;
}

TokenAxis must_axis(std::int32_t axis, ActivationPartRank rank) {
    const auto ax = TokenAxis::make(axis, rank);
    if (!ax.has_value()) std::abort();
    return *ax;
}

ActivationBlockSpec must_block(std::uint32_t type_id, std::uint64_t block_size,
                               std::uint64_t type_bytes) {
    const auto spec = ActivationBlockSpec::make(type_id, block_size, type_bytes);
    if (!spec.has_value()) std::abort();
    return *spec;
}

ActivationBoundarySpec must_boundary(std::uint32_t version, ActivationIdentity frontier_id,
                                     std::span<const ActivationPartSpec> parts) {
    const auto boundary = ActivationBoundarySpec::make(version, frontier_id, parts);
    if (!boundary.has_value()) std::abort();
    return *boundary;
}

ActivationPartSpec must_part_spec(ActivationPartSpec::Spec spec) {
    const auto out = ActivationPartSpec::make(spec);
    if (!out.has_value()) std::abort();
    return *out;
}

ActivationPartDescriptor make_part_desc(ActivationIdentity id, ActivationBlockSpec block,
                                        ActivationPartRank rank, TokenAxis axis,
                                        std::array<std::int64_t, skippy::kMaxActivationDims> dims,
                                        std::uint64_t offset, bool optional = false) {
    const auto layout = skippy::compute_packed_part_layout(block, rank, dims);
    if (!layout.has_value()) std::abort();
    return ActivationPartDescriptor{
        .identity = id,
        .block_spec = block,
        .rank = rank,
        .token_axis = axis,
        .optional = optional,
        .dimensions = dims,
        .byte_strides = layout->byte_strides,
        .payload_offset = offset,
        .payload_bytes = layout->payload_bytes,
    };
}

// ---- Strong-type construction & boundary spec tests -----------------------

TEST(ActivationLayoutStrongTypes, RejectsInvalidDomainsAndComputesRowBytes) {
    const auto zero_id = ActivationIdentity::zero();
    EXPECT_EQ(zero_id.as_bytes().size(), skippy::kActivationIdentityBytes);
    EXPECT_TRUE(std::ranges::all_of(zero_id.as_bytes(), [](std::uint8_t b) { return b == 0; }));
    const auto id_short = ActivationIdentity::from_bytes(std::array<std::uint8_t, 31>{});
    ASSERT_FALSE(id_short.has_value());
    EXPECT_EQ(id_short.error(), ActivationLayoutError::FrontierIdentityMismatch);
    const auto id_long = ActivationIdentity::from_bytes(std::array<std::uint8_t, 33>{});
    ASSERT_FALSE(id_long.has_value());
    EXPECT_EQ(id_long.error(), ActivationLayoutError::FrontierIdentityMismatch);
    const auto id1 = make_id(1);
    const auto id2 = make_id(2);
    EXPECT_NE(id1, id2);
    EXPECT_EQ(id1, make_id(1));

    struct RankCase {
        std::uint32_t raw;
        std::optional<ActivationLayoutError> err;
    };
    for (const RankCase& tc : std::array<RankCase, 6>{{
             {0, ActivationLayoutError::InvalidRank},
             {1, std::nullopt},
             {2, std::nullopt},
             {4, std::nullopt},
             {5, ActivationLayoutError::InvalidRank},
             {99, ActivationLayoutError::InvalidRank},
         }}) {
        const auto res = ActivationPartRank::make(tc.raw);
        if (tc.err.has_value()) {
            ASSERT_FALSE(res.has_value());
            EXPECT_EQ(res.error(), *tc.err);
        } else {
            ASSERT_TRUE(res.has_value());
            EXPECT_EQ(res->value(), tc.raw);
        }
    }

    const auto rank2 = must_rank(2);
    const auto axis_neg = TokenAxis::make(-1, rank2);
    ASSERT_FALSE(axis_neg.has_value());
    EXPECT_EQ(axis_neg.error(), ActivationLayoutError::InvalidTokenAxis);
    const auto axis_oob = TokenAxis::make(2, rank2);
    ASSERT_FALSE(axis_oob.has_value());
    EXPECT_EQ(axis_oob.error(), ActivationLayoutError::InvalidTokenAxis);
    const auto axis1 = must_axis(1, rank2);
    EXPECT_EQ(axis1.value(), 1);
    EXPECT_EQ(axis1.as_index(), 1U);

    const auto rank3 = must_rank(3);
    const auto axis2_for_rank3 = must_axis(2, rank3);
    const auto bad_part_spec = ActivationPartSpec::make({
        .identity = id1,
        .block_spec = must_block(0, 1, 4),
        .rank = rank2,
        .token_axis = axis2_for_rank3,
        .dimensions = {4, 2, 1, 1},
    });
    ASSERT_FALSE(bad_part_spec.has_value());
    EXPECT_EQ(bad_part_spec.error(), ActivationLayoutError::InvalidTokenAxis);

    const auto bad_block_size = ActivationBlockSpec::make(0, 0, 4);
    ASSERT_FALSE(bad_block_size.has_value());
    EXPECT_EQ(bad_block_size.error(), ActivationLayoutError::InvalidBlockSpec);
    const auto bad_block_bytes = ActivationBlockSpec::make(0, 32, 0);
    ASSERT_FALSE(bad_block_bytes.has_value());
    EXPECT_EQ(bad_block_bytes.error(), ActivationLayoutError::InvalidBlockSpec);

    const auto q4 = must_block(2, 32, 18);
    const auto row_zero = q4.row_bytes(0);
    ASSERT_FALSE(row_zero.has_value());
    EXPECT_EQ(row_zero.error(), ActivationLayoutError::DimensionMismatch);
    const auto row_neg = q4.row_bytes(-32);
    ASSERT_FALSE(row_neg.has_value());
    EXPECT_EQ(row_neg.error(), ActivationLayoutError::DimensionMismatch);
    const auto row_unaligned = q4.row_bytes(33);
    ASSERT_FALSE(row_unaligned.has_value());
    EXPECT_EQ(row_unaligned.error(), ActivationLayoutError::UnalignedWidth);
    EXPECT_EQ(q4.row_bytes(64).value_or(0), 36U);

    const auto huge_block = must_block(9, 1, std::numeric_limits<std::uint64_t>::max() / 2);
    const auto row_overflow = huge_block.row_bytes(4);
    ASSERT_FALSE(row_overflow.has_value());
    EXPECT_EQ(row_overflow.error(), ActivationLayoutError::ByteCountOverflow);
}

TEST(ActivationBoundarySpec, ValidatesVersionEmptyTooManyPartsAndDuplicates) {
    const auto f32 = must_block(0, 1, 4);
    const auto rank2 = must_rank(2);
    const auto axis1 = must_axis(1, rank2);
    const auto fid = make_id(0xF0);

    const ActivationPartSpec part_a = must_part_spec({
        .identity = make_id(1),
        .block_spec = f32,
        .rank = rank2,
        .token_axis = axis1,
        .optional = false,
        .dimensions = {64, -1, 1, 1},
    });
    const auto bad_ver = ActivationBoundarySpec::make(1, fid, std::span{&part_a, 1});
    ASSERT_FALSE(bad_ver.has_value());
    EXPECT_EQ(bad_ver.error(), ActivationLayoutError::InvalidDescriptorVersion);
    const auto empty_parts =
        ActivationBoundarySpec::make(skippy::kActivationBoundaryDescVersion, fid, {});
    ASSERT_FALSE(empty_parts.has_value());
    EXPECT_EQ(empty_parts.error(), ActivationLayoutError::EmptyFrontier);

    const std::array<ActivationPartSpec, 2> dup_parts{part_a, part_a};
    const auto dup_res =
        ActivationBoundarySpec::make(skippy::kActivationBoundaryDescVersion, fid, dup_parts);
    ASSERT_FALSE(dup_res.has_value());
    EXPECT_EQ(dup_res.error(), ActivationLayoutError::DuplicateIdentity);

    std::vector<ActivationPartSpec> seventeen;
    for (std::uint8_t i = 0; i < 17; ++i) {
        seventeen.push_back(must_part_spec({
            .identity = make_id(static_cast<std::uint8_t>(i + 1)),
            .block_spec = f32,
            .rank = rank2,
            .token_axis = axis1,
            .optional = false,
            .dimensions = {64, -1, 1, 1},
        }));
    }
    const auto too_many_res =
        ActivationBoundarySpec::make(skippy::kActivationBoundaryDescVersion, fid, seventeen);
    ASSERT_FALSE(too_many_res.has_value());
    EXPECT_EQ(too_many_res.error(), ActivationLayoutError::TooManyParts);

    const auto valid = ActivationBoundarySpec::make(skippy::kActivationBoundaryDescVersion, fid,
                                                    std::span{&part_a, 1});
    ASSERT_TRUE(valid.has_value());
    EXPECT_EQ(valid->parts().size(), 1U);
    EXPECT_EQ(valid->parts()[0].dimensions()[1], -1);
}

TEST(ActivationPackedLayout, ComputesStridesAndRejectsInvalidWidthsOrOverflow) {
    struct StrideCase {
        ActivationBlockSpec block;
        ActivationPartRank rank;
        std::array<std::int64_t, 4> dims;
        std::optional<PackedPartLayout> expected;
        std::optional<ActivationLayoutError> expected_err;
    };

    const auto f32 = must_block(0, 1, 4);
    const auto q4 = must_block(2, 32, 18);
    const auto big_elem = must_block(7, 1, std::numeric_limits<std::uint64_t>::max() / 4);

    const std::array<StrideCase, 6> cases{{
        {f32, must_rank(2), {8, 3, 1, 1}, PackedPartLayout{{4, 32, 0, 0}, 96}, std::nullopt},
        {q4, must_rank(1), {64, 1, 1, 1}, PackedPartLayout{{18, 0, 0, 0}, 36}, std::nullopt},
        {q4, must_rank(3), {64, 2, 5, 1}, PackedPartLayout{{18, 36, 72, 0}, 360}, std::nullopt},
        {q4, must_rank(2), {65, 2, 1, 1}, std::nullopt, ActivationLayoutError::UnalignedWidth},
        {f32, must_rank(2), {8, 0, 1, 1}, std::nullopt, ActivationLayoutError::DimensionMismatch},
        {big_elem,
         must_rank(2),
         {2, 4, 1, 1},
         std::nullopt,
         ActivationLayoutError::ByteCountOverflow},
    }};

    for (const StrideCase& tc : cases) {
        const auto layout = skippy::compute_packed_part_layout(tc.block, tc.rank, tc.dims);
        const auto strides = skippy::compute_packed_part_strides(tc.block, tc.rank, tc.dims);
        if (tc.expected_err.has_value()) {
            ASSERT_FALSE(layout.has_value());
            ASSERT_FALSE(strides.has_value());
            EXPECT_EQ(layout.error(), *tc.expected_err);
            EXPECT_EQ(strides.error(), *tc.expected_err);
        } else {
            ASSERT_TRUE(layout.has_value());
            ASSERT_TRUE(strides.has_value());
            EXPECT_EQ(*layout, *tc.expected);
            EXPECT_EQ(*strides, tc.expected->byte_strides);
        }
    }
}

// ---- Table-driven input validation tests ----------------------------------

TEST(ActivationInputValidation, CoversSourceStageValidFramesAndAllRejectionPaths) {
    const auto f32 = must_block(0, 1, 4);
    const auto f16 = must_block(1, 1, 2);
    const auto q4 = must_block(2, 32, 18);
    const auto rank2 = must_rank(2);
    const auto rank3 = must_rank(3);
    const auto axis1 = must_axis(1, rank2);
    const auto axis2 = must_axis(2, rank3);
    const auto fid = make_id(0xAA);
    const auto id_hidden = make_id(0x01);
    const auto id_aux = make_id(0x02);
    const auto id_opt = make_id(0x03);
    const auto id_unplanned_opt = make_id(0x04);
    const auto id_unplanned_req = make_id(0x05);

    const std::array<ActivationPartSpec, 3> boundary_parts{{
        must_part_spec({.identity = id_hidden,
                        .block_spec = f32,
                        .rank = rank2,
                        .token_axis = axis1,
                        .optional = false,
                        .dimensions = {8, -1, 1, 1}}),
        must_part_spec({.identity = id_aux,
                        .block_spec = q4,
                        .rank = rank3,
                        .token_axis = axis2,
                        .optional = false,
                        .dimensions = {64, 2, -1, 1}}),
        must_part_spec({.identity = id_opt,
                        .block_spec = f16,
                        .rank = rank2,
                        .token_axis = axis1,
                        .optional = true,
                        .dimensions = {4, -1, 1, 1}}),
    }};
    const auto boundary =
        must_boundary(skippy::kActivationBoundaryDescVersion, fid, boundary_parts);

    const auto part_hidden = make_part_desc(id_hidden, f32, rank2, axis1, {8, 3, 1, 1}, 0);
    const auto part_aux =
        make_part_desc(id_aux, q4, rank3, axis2, {64, 2, 3, 1}, part_hidden.payload_bytes);
    const auto part_opt = make_part_desc(id_opt, f16, rank2, axis1, {4, 3, 1, 1},
                                         part_hidden.payload_bytes + part_aux.payload_bytes, true);
    const auto part_forwarded_opt = make_part_desc(
        id_unplanned_opt, f16, rank2, axis1, {2, 3, 1, 1},
        part_hidden.payload_bytes + part_aux.payload_bytes + part_opt.payload_bytes, true);
    const std::uint64_t full_bytes = part_hidden.payload_bytes + part_aux.payload_bytes +
                                     part_opt.payload_bytes + part_forwarded_opt.payload_bytes;
    const std::uint64_t required_bytes = part_hidden.payload_bytes + part_aux.payload_bytes;

    auto make_frame = [&](std::vector<ActivationPartDescriptor> parts, std::uint64_t total_bytes,
                          std::uint32_t version = skippy::kActivationFrameVersion,
                          std::int32_t layer_end = 8, std::uint32_t tok = 3, std::uint32_t seq = 1,
                          std::optional<ActivationIdentity> frame_fid = std::nullopt) {
        return ActivationFrameDescriptor::from_spec({
            .version = version,
            .layer_start = 0,
            .layer_end = layer_end,
            .token_count = tok,
            .sequence_count = seq,
            .frontier_identity = frame_fid.value_or(fid),
            .parts = std::move(parts),
            .payload_bytes = total_bytes,
        });
    };

    const std::vector<std::uint8_t> buf(full_bytes, std::uint8_t{0x5A});

    struct ValidationCase {
        const char* name;
        bool is_source;
        bool has_boundary;
        std::optional<ActivationFrameDescriptor> frame;
        std::size_t payload_len;
        std::size_t expected_tokens;
        std::uint32_t expected_seqs;
        std::int32_t stage_layer_start;
        std::optional<ActivationLayoutError> expected_err;
    };

    std::vector<ValidationCase> cases;

    // 1. Source stage accepts empty/absent input and rejects activation input.
    cases.push_back({"source_empty_ok", true, false, std::nullopt, 0, 3, 1, 0, std::nullopt});
    cases.push_back({"source_rejects_activation", true, false,
                     make_frame({part_hidden, part_aux}, required_bytes), required_bytes, 3, 1, 0,
                     ActivationLayoutError::ExpectedTokenInput});

    // 2. Valid multi-part frame (with optional planned + unplanned optional, and with planned
    // optional omitted).
    cases.push_back({"valid_multipart_with_optionals", false, true,
                     make_frame({part_hidden, part_aux, part_opt, part_forwarded_opt}, full_bytes),
                     full_bytes, 3, 1, 8, std::nullopt});
    cases.push_back({"valid_multipart_omitting_optional", false, true,
                     make_frame({part_hidden, part_aux}, required_bytes), required_bytes, 3, 1, 8,
                     std::nullopt});
    // Out-of-order contiguous parts are valid after sorting ranges.
    cases.push_back({"valid_out_of_order_contiguous", false, true,
                     make_frame({part_aux, part_hidden}, required_bytes), required_bytes, 3, 1, 8,
                     std::nullopt});

    // 3. Header/contract rejections.
    cases.push_back({"missing_desc", false, true, std::nullopt, required_bytes, 3, 1, 8,
                     ActivationLayoutError::MissingActivationInput});
    cases.push_back({"empty_payload", false, true,
                     make_frame({part_hidden, part_aux}, required_bytes), 0, 3, 1, 8,
                     ActivationLayoutError::MissingActivationInput});
    cases.push_back({"bad_version", false, true,
                     make_frame({part_hidden, part_aux}, required_bytes, 1), required_bytes, 3, 1,
                     8, ActivationLayoutError::InvalidDescriptorVersion});
    cases.push_back({"empty_parts", false, true, make_frame({}, required_bytes), required_bytes, 3,
                     1, 8, ActivationLayoutError::EmptyFrontier});
    {
        std::vector<ActivationPartDescriptor> seventeen(17, part_hidden);
        cases.push_back({"too_many_parts", false, true,
                         make_frame(std::move(seventeen), required_bytes), required_bytes, 3, 1, 8,
                         ActivationLayoutError::TooManyParts});
    }
    cases.push_back({"seq_mismatch", false, true,
                     make_frame({part_hidden, part_aux}, required_bytes,
                                skippy::kActivationFrameVersion, 8, 3, 2),
                     required_bytes, 3, 1, 8, ActivationLayoutError::SequenceCountMismatch});
    cases.push_back({"token_mismatch", false, true,
                     make_frame({part_hidden, part_aux}, required_bytes,
                                skippy::kActivationFrameVersion, 8, 4, 1),
                     required_bytes, 3, 1, 8, ActivationLayoutError::TokenCountMismatch});
    cases.push_back({"layer_mismatch", false, true,
                     make_frame({part_hidden, part_aux}, required_bytes,
                                skippy::kActivationFrameVersion, 7, 3, 1),
                     required_bytes, 3, 1, 8, ActivationLayoutError::StageLayerMismatch});
    cases.push_back({"missing_boundary", false, false,
                     make_frame({part_hidden, part_aux}, required_bytes), required_bytes, 3, 1, 8,
                     ActivationLayoutError::FrontierIdentityMismatch});
    cases.push_back({"frontier_id_mismatch", false, true,
                     make_frame({part_hidden, part_aux}, required_bytes,
                                skippy::kActivationFrameVersion, 8, 3, 1, make_id(0xBB)),
                     required_bytes, 3, 1, 8, ActivationLayoutError::FrontierIdentityMismatch});

    // 4. Duplicate identity, unaligned width, stride mismatch, overflow.
    cases.push_back({"duplicate_identity", false, true,
                     make_frame({part_hidden, part_hidden}, part_hidden.payload_bytes * 2),
                     full_bytes, 3, 1, 8, ActivationLayoutError::DuplicateIdentity});
    {
        auto unaligned = part_aux;
        unaligned.dimensions[0] = 65; // not a multiple of 32
        cases.push_back({"unaligned_width", false, true,
                         make_frame({part_hidden, unaligned}, required_bytes), required_bytes, 3, 1,
                         8, ActivationLayoutError::UnalignedWidth});
    }
    {
        auto bad_axis_part = part_hidden;
        bad_axis_part.token_axis = axis2;
        cases.push_back({"part_descriptor_axis_oob", false, true,
                         make_frame({bad_axis_part, part_aux}, required_bytes), required_bytes, 3,
                         1, 8, ActivationLayoutError::InvalidTokenAxis});
    }
    {
        auto bad_stride = part_hidden;
        bad_stride.byte_strides[1] += 4;
        cases.push_back({"stride_mismatch", false, true,
                         make_frame({bad_stride, part_aux}, required_bytes), required_bytes, 3, 1,
                         8, ActivationLayoutError::StrideMismatch});
    }
    {
        auto overflow_part = part_hidden;
        overflow_part.block_spec = must_block(9, 1, std::numeric_limits<std::uint64_t>::max() / 4);
        overflow_part.dimensions[0] = 8;
        cases.push_back({"byte_count_overflow", false, true,
                         make_frame({overflow_part, part_aux}, required_bytes), required_bytes, 3,
                         1, 8, ActivationLayoutError::ByteCountOverflow});
    }

    // 5. Unplanned required, missing required, planned mismatch.
    {
        const auto unplanned = make_part_desc(id_unplanned_req, f32, rank2, axis1, {2, 3, 1, 1},
                                              required_bytes, false);
        cases.push_back({"unplanned_required_part", false, true,
                         make_frame({part_hidden, part_aux, unplanned},
                                    required_bytes + unplanned.payload_bytes),
                         full_bytes, 3, 1, 8, ActivationLayoutError::UnplannedRequiredPart});
    }
    cases.push_back({"missing_required_part", false, true,
                     make_frame({part_hidden}, part_hidden.payload_bytes), full_bytes, 3, 1, 8,
                     ActivationLayoutError::MissingRequiredPart});
    {
        auto wrong_rank_part = make_part_desc(id_hidden, f32, rank3, axis2, {8, 1, 3, 1}, 0);
        auto shifted_aux = part_aux;
        shifted_aux.payload_offset = wrong_rank_part.payload_bytes;
        cases.push_back({"planned_rank_mismatch", false, true,
                         make_frame({wrong_rank_part, shifted_aux},
                                    wrong_rank_part.payload_bytes + shifted_aux.payload_bytes),
                         full_bytes, 3, 1, 8, ActivationLayoutError::InvalidRank});
    }

    // 6. Payload range error and overlap / gap rejections.
    cases.push_back({"payload_buffer_too_short", false, true,
                     make_frame({part_hidden, part_aux}, required_bytes), required_bytes - 1, 3, 1,
                     8, ActivationLayoutError::PayloadRangeError});
    {
        auto overlapping = part_aux;
        overlapping.payload_offset = 0; // overlaps part_hidden [0, 96)
        cases.push_back({"payload_overlap", false, true,
                         make_frame({part_hidden, overlapping}, required_bytes), required_bytes, 3,
                         1, 8, ActivationLayoutError::PayloadOverlapOrGap});
    }
    {
        auto gapped = part_aux;
        gapped.payload_offset = part_hidden.payload_bytes + 4;
        cases.push_back({"payload_gap", false, true,
                         make_frame({part_hidden, gapped}, required_bytes + 4), full_bytes, 3, 1, 8,
                         ActivationLayoutError::PayloadOverlapOrGap});
    }

    for (const ValidationCase& tc : cases) {
        SCOPED_TRACE(tc.name);
        const ActivationInputValidationRequest req{
            .boundary = tc.has_boundary ? std::optional{std::cref(boundary)} : std::nullopt,
            .is_source_stage = tc.is_source,
            .stage_layer_start = tc.stage_layer_start,
            .expected_token_count = tc.expected_tokens,
            .expected_sequence_count = tc.expected_seqs,
            .input_desc = tc.frame.has_value() ? std::optional{std::cref(*tc.frame)} : std::nullopt,
            .input_payload = std::span{buf}.first(tc.payload_len),
        };
        const auto res = skippy::validate_activation_frame_input(req);
        if (tc.expected_err.has_value()) {
            ASSERT_FALSE(res.has_value());
            EXPECT_EQ(res.error(), *tc.expected_err);
        } else {
            EXPECT_TRUE(res.has_value());
        }
    }
}

// ---- Output frame planning & payload lookup tests -------------------------

TEST(ActivationOutputPlanning, ResolvesDynamicDimsForwardsOptionalsAndChecksCapacity) {
    const auto f32 = must_block(0, 1, 4);
    const auto f16 = must_block(1, 1, 2);
    const auto q4 = must_block(2, 32, 18);
    const auto rank2 = must_rank(2);
    const auto axis1 = must_axis(1, rank2);
    const auto fid = make_id(0xCC);
    const auto id_a = make_id(0x11);
    const auto id_b = make_id(0x12);
    const auto id_opt_in = make_id(0x13);
    const auto id_opt_pending = make_id(0x14);

    // Non-emitting stage returns an empty descriptor with zero payload bytes.
    OutputFramePlanRequest non_emitting_req;
    non_emitting_req.emits_activation_frame = false;
    non_emitting_req.layer_start = 8;
    non_emitting_req.layer_end = 16;
    non_emitting_req.token_count = 4;
    const auto non_emitting = skippy::plan_output_activation_frame(non_emitting_req);
    ASSERT_TRUE(non_emitting.has_value());
    EXPECT_EQ(non_emitting->payload_bytes(), 0U);
    EXPECT_TRUE(non_emitting->parts().empty());
    EXPECT_EQ(non_emitting->sequence_count(), 1U);

    // Boundary with dynamic width on part A (forwarded from input) and dynamic dim on part B (from
    // resolved_parts).
    const std::array<ActivationPartSpec, 2> out_specs{{
        must_part_spec({.identity = id_a,
                        .block_spec = f32,
                        .rank = rank2,
                        .token_axis = axis1,
                        .optional = false,
                        .dimensions = {-1, -1, 1, 1}}),
        must_part_spec({.identity = id_b,
                        .block_spec = q4,
                        .rank = rank2,
                        .token_axis = axis1,
                        .optional = false,
                        .dimensions = {-1, -1, 1, 1}}),
    }};
    const auto boundary = must_boundary(skippy::kActivationBoundaryDescVersion, fid, out_specs);

    const auto in_part_a = make_part_desc(id_a, f32, rank2, axis1, {16, 5, 1, 1}, 0);
    const auto in_part_opt =
        make_part_desc(id_opt_in, f16, rank2, axis1, {4, 5, 1, 1}, in_part_a.payload_bytes, true);
    const auto input_desc = ActivationFrameDescriptor::from_spec({
        .parts = {in_part_a, in_part_opt},
        .payload_bytes = in_part_a.payload_bytes + in_part_opt.payload_bytes,
    });

    const std::array<ActivationResolvedPart, 1> resolved{{
        {.identity = id_b, .block_spec = q4, .token_axis = axis1, .dimensions = {64, 5, 1, 1}},
    }};
    const auto pending_opt =
        make_part_desc(id_opt_pending, f32, rank2, axis1, {2, 5, 1, 1}, 0, true);
    const auto pending_dup = make_part_desc(id_opt_in, f16, rank2, axis1, {4, 5, 1, 1}, 0, true);
    const std::array<ActivationPartDescriptor, 2> pending_list{pending_dup, pending_opt};

    // Unresolved dynamic dimension when resolved_parts omits part B.
    OutputFramePlanRequest unresolved_req;
    unresolved_req.output_boundary = std::cref(boundary);
    unresolved_req.emits_activation_frame = true;
    unresolved_req.layer_start = 0;
    unresolved_req.layer_end = 8;
    unresolved_req.token_count = 5;
    unresolved_req.input_desc = std::cref(input_desc);
    const auto unresolved = skippy::plan_output_activation_frame(unresolved_req);
    ASSERT_FALSE(unresolved.has_value());
    EXPECT_EQ(unresolved.error(), ActivationLayoutError::UnresolvedDynamicDimension);

    // Full plan: resolves id_a=16x5 (320 B), id_b=64x5 (180 B), forwards id_opt_in (40 B), appends
    // id_opt_pending (40 B).
    const std::uint64_t expected_total = 320ULL + 180ULL + 40ULL + 40ULL;
    OutputFramePlanRequest plan_req;
    plan_req.output_boundary = std::cref(boundary);
    plan_req.emits_activation_frame = true;
    plan_req.layer_start = 0;
    plan_req.layer_end = 8;
    plan_req.token_count = 5;
    plan_req.input_desc = std::cref(input_desc);
    plan_req.resolved_parts = resolved;
    plan_req.pending_optional_parts = pending_list;
    plan_req.output_capacity = expected_total;
    const auto planned = skippy::plan_output_activation_frame(plan_req);
    ASSERT_TRUE(planned.has_value());
    EXPECT_EQ(planned->payload_bytes(), expected_total);
    ASSERT_EQ(planned->parts().size(), 4U);
    EXPECT_EQ(planned->parts()[0].payload_offset, 0U);
    EXPECT_EQ(planned->parts()[0].payload_bytes, 320U);
    EXPECT_EQ(planned->parts()[1].payload_offset, 320U);
    EXPECT_EQ(planned->parts()[1].payload_bytes, 180U);
    EXPECT_EQ(planned->parts()[2].payload_offset, 500U);
    EXPECT_EQ(planned->parts()[2].payload_bytes, 40U);
    EXPECT_EQ(planned->parts()[3].payload_offset, 540U);
    EXPECT_EQ(planned->parts()[3].payload_bytes, 40U);

    // Capacity 1 byte short fails with BufferTooSmall.
    plan_req.output_capacity = expected_total - 1;
    const auto too_small = skippy::plan_output_activation_frame(plan_req);
    ASSERT_FALSE(too_small.has_value());
    EXPECT_EQ(too_small.error(), ActivationLayoutError::BufferTooSmall);

    // Exceeding kMaxActivationParts via pending optionals fails with TooManyParts.
    std::vector<ActivationPartDescriptor> fifteen_optionals;
    for (std::uint8_t i = 0; i < 15; ++i) {
        fifteen_optionals.push_back(make_part_desc(make_id(static_cast<std::uint8_t>(0x40 + i)),
                                                   f32, rank2, axis1, {2, 5, 1, 1}, 0, true));
    }
    plan_req.output_capacity = std::nullopt;
    plan_req.pending_optional_parts = fifteen_optionals;
    const auto too_many = skippy::plan_output_activation_frame(plan_req);
    ASSERT_FALSE(too_many.has_value());
    EXPECT_EQ(too_many.error(), ActivationLayoutError::TooManyParts);

    // Total output payload overflow via pending optional part fails with ByteCountOverflow.
    auto overflow_opt = make_part_desc(make_id(0x50), f32, rank2, axis1, {2, 5, 1, 1}, 0, true);
    overflow_opt.payload_bytes = std::numeric_limits<std::uint64_t>::max();
    plan_req.pending_optional_parts = std::span{&overflow_opt, 1};
    const auto overflow_plan = skippy::plan_output_activation_frame(plan_req);
    ASSERT_FALSE(overflow_plan.has_value());
    EXPECT_EQ(overflow_plan.error(), ActivationLayoutError::ByteCountOverflow);

    // Payload slice lookup.
    EXPECT_EQ(skippy::find_activation_part(planned->parts(), id_b), std::optional<std::size_t>{1});
    EXPECT_EQ(skippy::find_activation_part(planned->parts(), make_id(0xFF)), std::nullopt);

    std::vector<std::uint8_t> bytes(expected_total, std::uint8_t{0});
    bytes[320] = 0x7E;
    const auto slice = skippy::activation_part_payload(*planned, bytes, planned->parts()[1]);
    ASSERT_TRUE(slice.has_value());
    EXPECT_EQ(slice->size(), 180U);
    EXPECT_EQ((*slice)[0], 0x7E);

    const auto short_slice =
        skippy::activation_part_payload(*planned, std::span{bytes}.first(400), planned->parts()[1]);
    ASSERT_FALSE(short_slice.has_value());
    EXPECT_EQ(short_slice.error(), ActivationLayoutError::PayloadRangeError);

    auto out_of_desc = planned->parts()[1];
    out_of_desc.payload_offset = expected_total;
    const auto out_slice = skippy::activation_part_payload(*planned, bytes, out_of_desc);
    ASSERT_FALSE(out_slice.has_value());
    EXPECT_EQ(out_slice.error(), ActivationLayoutError::PayloadRangeError);
}

// ---- Batch compatibility & token offset tests -----------------------------

TEST(ActivationBatch, ChecksPartCompatibilityAndPrefixTokenOffsets) {
    const auto f32 = must_block(0, 1, 4);
    const auto f16 = must_block(1, 1, 2);
    const auto rank2 = must_rank(2);
    const auto rank3 = must_rank(3);
    const auto axis1 = must_axis(1, rank2);
    const auto axis0 = must_axis(0, rank2);
    const auto axis2 = must_axis(2, rank3);
    const auto id_a = make_id(1);
    const auto id_b = make_id(2);

    const auto base = make_part_desc(id_a, f32, rank2, axis1, {64, 3, 1, 1}, 0, false);
    const auto diff_tokens = make_part_desc(id_a, f32, rank2, axis1, {64, 9, 1, 1}, 0, false);
    const auto diff_width = make_part_desc(id_a, f32, rank2, axis1, {32, 3, 1, 1}, 0, false);
    const auto diff_id = make_part_desc(id_b, f32, rank2, axis1, {64, 3, 1, 1}, 0, false);
    const auto diff_block = make_part_desc(id_a, f16, rank2, axis1, {64, 3, 1, 1}, 0, false);
    const auto diff_axis = make_part_desc(id_a, f32, rank2, axis0, {64, 3, 1, 1}, 0, false);
    const auto diff_rank = make_part_desc(id_a, f32, rank3, axis2, {64, 1, 3, 1}, 0, false);
    const auto diff_opt = make_part_desc(id_a, f32, rank2, axis1, {64, 3, 1, 1}, 0, true);

    struct BatchCase {
        ActivationPartDescriptor rhs;
        bool expected;
    };
    for (const BatchCase& tc : std::array<BatchCase, 7>{{
             {diff_tokens, true},
             {diff_width, false},
             {diff_id, false},
             {diff_block, false},
             {diff_axis, false},
             {diff_rank, false},
             {diff_opt, false},
         }}) {
        EXPECT_EQ(skippy::batch_parts_compatible(base, tc.rhs), tc.expected);
    }

    constexpr auto kMaxI32 = static_cast<std::size_t>(std::numeric_limits<std::int32_t>::max());
    struct OffsetCase {
        std::vector<std::size_t> counts;
        std::vector<std::size_t> expected;
        std::optional<ActivationLayoutError> err;
    };
    const std::array<OffsetCase, 6> offset_cases{{
        {{3, 5, 2}, {0, 3, 8, 10}, std::nullopt},
        {{kMaxI32}, {0, kMaxI32}, std::nullopt},
        {{}, {}, ActivationLayoutError::TokenCountMismatch},
        {{4, 0, 2}, {}, ActivationLayoutError::TokenCountMismatch},
        {{kMaxI32, 1}, {}, ActivationLayoutError::TokenCountMismatch},
        {{kMaxI32 - 1, 2}, {}, ActivationLayoutError::TokenCountMismatch},
    }};
    for (const OffsetCase& tc : offset_cases) {
        const auto res = skippy::compute_batch_token_offsets(tc.counts);
        if (tc.err.has_value()) {
            ASSERT_FALSE(res.has_value());
            EXPECT_EQ(res.error(), *tc.err);
        } else {
            ASSERT_TRUE(res.has_value());
            EXPECT_EQ(*res, tc.expected);
        }
    }
}

} // namespace
