#include "kv_page.h"

#include "session_state.h"
#include "state_wire.h"
#include "types.h"

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include <rapidcheck.h>
#include <rapidcheck/gtest.h>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <optional>
#include <ranges>
#include <span>
#include <type_traits>
#include <utility>
#include <vector>

namespace {

using skippy::CacheGenRecordKind;
using skippy::CacheGenRecordLayout;
using skippy::CheckpointEnvelope;
using skippy::CheckpointEnvelopeSpec;
using skippy::CheckpointPartSelection;
using skippy::KvCompositeComponents;
using skippy::KvCompositePageSpec;
using skippy::KvLayerBounds;
using skippy::KvLayerRange;
using skippy::KvPageCodec;
using skippy::KvPageComponent;
using skippy::KvPageComponentRole;
using skippy::KvPageComponentSpec;
using skippy::KvPageDescriptor;
using skippy::KvPageDescriptorSpec;
using skippy::KvPageError;
using skippy::KvPageFlagBit;
using skippy::KvPageGeometry;
using skippy::KvSinglePageSpec;
using skippy::KvTokenBounds;
using skippy::KvTokenRange;
using skippy::PayloadBounds;
using skippy::PayloadSlice;
using skippy::SessionPosition;
using skippy::Token;

static_assert(!std::is_default_constructible_v<KvLayerRange>);
static_assert(!std::is_constructible_v<KvLayerRange, KvLayerBounds>);
static_assert(!std::is_constructible_v<KvLayerRange, std::int32_t, std::int32_t>);
static_assert(std::is_trivially_copyable_v<KvLayerRange>);

static_assert(!std::is_default_constructible_v<KvTokenRange>);
static_assert(!std::is_constructible_v<KvTokenRange, KvTokenBounds>);
static_assert(std::is_trivially_copyable_v<KvTokenRange>);

static_assert(!std::is_default_constructible_v<PayloadSlice>);
static_assert(!std::is_constructible_v<PayloadSlice, PayloadBounds>);
static_assert(std::is_trivially_copyable_v<PayloadSlice>);

static_assert(!std::is_default_constructible_v<KvPageComponent>);
static_assert(!std::is_constructible_v<KvPageComponent, KvPageComponentSpec>);
static_assert(std::is_trivially_copyable_v<KvPageComponent>);

static_assert(!std::is_default_constructible_v<KvPageDescriptor>);
static_assert(!std::is_constructible_v<KvPageDescriptor, KvPageDescriptorSpec>);
static_assert(std::is_trivially_copyable_v<KvPageDescriptor>);

static_assert(!std::is_default_constructible_v<CheckpointEnvelope>);
static_assert(!std::is_constructible_v<CheckpointEnvelope, CheckpointEnvelopeSpec>);
static_assert(std::is_trivially_copyable_v<CheckpointEnvelope>);

template <typename T>
concept ComponentsOfLvalue = requires(const T& desc) { desc.components(); };
template <typename T>
concept ComponentsOfTemporary = requires(T desc) { std::move(desc).components(); };

static_assert(ComponentsOfLvalue<KvPageDescriptor>);
static_assert(!ComponentsOfTemporary<KvPageDescriptor>);

SessionPosition pos(std::int32_t value) {
    const auto made = SessionPosition::make(value);
    if (!made.has_value()) std::abort();
    return *made;
}

KvPageGeometry sample_geometry(std::uint32_t layers = 4) {
    return KvPageGeometry{
        .layer_count = layers,
        .k_type = 0,
        .v_type = 0,
        .k_row_bytes = 256,
        .v_row_bytes = 0,
        .v_element_bytes = 2,
        .k_idx_row_bytes = 0,
        .flags = static_cast<std::uint64_t>(std::to_underlying(KvPageFlagBit::VTransposed)) |
                 static_cast<std::uint64_t>(std::to_underlying(KvPageFlagBit::CanonicalPositions)),
    };
}

KvPageDescriptorSpec valid_composite_spec() {
    KvPageDescriptorSpec spec;
    spec.version = 2;
    spec.codec = std::to_underlying(KvPageCodec::IswaCompositeV1);
    spec.component_count = 2;
    spec.layer_range = {.start = 0, .end = 8};
    spec.token_range = {.start = 4, .count = 12};
    spec.payload_bytes = 300;
    spec.components[0] = KvPageComponentSpec{
        .version = 1,
        .role = std::to_underlying(KvPageComponentRole::Base),
        .token_range = {.start = 4, .count = 12},
        .geometry = sample_geometry(4),
        .payload = {.offset = 0, .bytes = 200},
    };
    spec.components[1] = KvPageComponentSpec{
        .version = 1,
        .role = std::to_underlying(KvPageComponentRole::Swa),
        .token_range = {.start = 10, .count = 6},
        .geometry = sample_geometry(4),
        .payload = {.offset = 200, .bytes = 100},
    };
    return spec;
}

TEST(KvPageRanges, TableDrivenLayerRangeValidation) {
    struct Case {
        KvLayerBounds bounds;
        std::optional<KvPageError> error;
        std::uint32_t expected_count = 0;
    };
    constexpr std::array<Case, 6> kCases{{
        {.bounds = {.start = -1, .end = 4}, .error = KvPageError::NegativeLayer},
        {.bounds = {.start = 2, .end = -1}, .error = KvPageError::NegativeLayer},
        {.bounds = {.start = 5, .end = 3}, .error = KvPageError::InvalidLayerRange},
        {.bounds = {.start = 0, .end = 0}, .error = std::nullopt, .expected_count = 0},
        {.bounds = {.start = 3, .end = 3}, .error = std::nullopt, .expected_count = 0},
        {.bounds = {.start = 2, .end = 10}, .error = std::nullopt, .expected_count = 8},
    }};
    std::ranges::for_each(kCases, [](const Case& c) {
        const auto res = KvLayerRange::make(c.bounds);
        if (c.error.has_value()) {
            ASSERT_FALSE(res.has_value());
            EXPECT_EQ(res.error(), *c.error);
        } else {
            ASSERT_TRUE(res.has_value());
            EXPECT_EQ(res->start(), c.bounds.start);
            EXPECT_EQ(res->end(), c.bounds.end);
            EXPECT_EQ(res->count(), c.expected_count);
            EXPECT_EQ(res->empty(), c.expected_count == 0);
        }
    });
}

TEST(KvPageRanges, TableDrivenTokenRangeAndPayloadSliceOverflowChecks) {
    constexpr std::uint64_t kMaxU64 = std::numeric_limits<std::uint64_t>::max();
    struct TokenCase {
        KvTokenBounds bounds;
        bool ok;
        std::uint64_t expected_end;
    };
    constexpr std::array<TokenCase, 5> kTokenCases{{
        {.bounds = {.start = 0, .count = 0}, .ok = true, .expected_end = 0},
        {.bounds = {.start = 10, .count = 20}, .ok = true, .expected_end = 30},
        {.bounds = {.start = kMaxU64, .count = 0}, .ok = true, .expected_end = kMaxU64},
        {.bounds = {.start = kMaxU64 - 5, .count = 5}, .ok = true, .expected_end = kMaxU64},
        {.bounds = {.start = kMaxU64 - 4, .count = 5}, .ok = false, .expected_end = 0},
    }};
    std::ranges::for_each(kTokenCases, [](const TokenCase& c) {
        const auto res = KvTokenRange::make(c.bounds);
        EXPECT_EQ(res.has_value(), c.ok);
        if (c.ok) {
            ASSERT_TRUE(res.has_value());
            EXPECT_EQ(res->end(), c.expected_end);
        } else {
            EXPECT_EQ(res.error(), KvPageError::TokenRangeOverflow);
        }
    });

    const auto slice_ok = PayloadSlice::make({.offset = kMaxU64 - 8, .bytes = 8});
    ASSERT_TRUE(slice_ok.has_value());
    EXPECT_EQ(slice_ok->end(), kMaxU64);

    const auto slice_bad = PayloadSlice::make({.offset = kMaxU64 - 7, .bytes = 8});
    ASSERT_FALSE(slice_bad.has_value());
    EXPECT_EQ(slice_bad.error(), KvPageError::PayloadSizeMismatch);
}

TEST(KvPageDescriptorTest, SingleV1ValidationAndErrorPaths) {
    const auto single = KvPageDescriptor::make_single(KvSinglePageSpec{
        .layer_range = {.start = 0, .end = 4},
        .token_range = {.start = 0, .count = 16},
        .geometry = sample_geometry(),
        .payload_bytes = 1024,
    });
    ASSERT_TRUE(single.has_value());
    EXPECT_EQ(single->version(), 1U);
    EXPECT_EQ(single->codec(), KvPageCodec::SingleV1);
    EXPECT_EQ(single->component_count(), 0U);
    EXPECT_TRUE(single->components().empty());
    EXPECT_FALSE(single->base_component().has_value());
    EXPECT_FALSE(single->swa_component().has_value());
    EXPECT_TRUE(single->geometry().has_flag(KvPageFlagBit::VTransposed));
    EXPECT_FALSE(single->geometry().has_flag(KvPageFlagBit::HasKIdx));
    EXPECT_TRUE(single->validate_single(1024).has_value());

    const auto size_err = single->validate_single(1023);
    ASSERT_FALSE(size_err.has_value());
    EXPECT_EQ(size_err.error(), KvPageError::PayloadSizeMismatch);

    const auto wrong_codec = single->validate_composite(1024);
    ASSERT_FALSE(wrong_codec.has_value());
    EXPECT_EQ(wrong_codec.error(), KvPageError::InvalidCodec);

    struct SpecRejection {
        std::uint32_t codec;
        std::uint32_t version;
        std::uint32_t component_count;
        KvPageError expected;
    };
    constexpr std::array<SpecRejection, 4> kBadSingleSpecs{{
        {.codec = 0, .version = 1, .component_count = 0, .expected = KvPageError::InvalidCodec},
        {.codec = 99, .version = 1, .component_count = 0, .expected = KvPageError::InvalidCodec},
        {.codec = 1, .version = 2, .component_count = 0, .expected = KvPageError::InvalidCodec},
        {.codec = 1,
         .version = 1,
         .component_count = 1,
         .expected = KvPageError::InvalidComponentLayout},
    }};
    std::ranges::for_each(kBadSingleSpecs, [](const SpecRejection& c) {
        KvPageDescriptorSpec spec;
        spec.codec = c.codec;
        spec.version = c.version;
        spec.component_count = c.component_count;
        const auto res = KvPageDescriptor::make(spec);
        ASSERT_FALSE(res.has_value());
        EXPECT_EQ(res.error(), c.expected);
    });
}

TEST(KvPageDescriptorTest, CompositeIswaV2ValidationAndAllRejectionBranches) {
    const KvPageDescriptorSpec good = valid_composite_spec();
    const auto desc = KvPageDescriptor::make(good);
    ASSERT_TRUE(desc.has_value());
    EXPECT_EQ(desc->version(), 2U);
    EXPECT_EQ(desc->codec(), KvPageCodec::IswaCompositeV1);
    EXPECT_EQ(desc->component_count(), 2U);
    ASSERT_EQ(desc->components().size(), 2U);
    EXPECT_TRUE(desc->validate_composite(300).has_value());

    const auto mismatch = desc->validate_composite(299);
    ASSERT_FALSE(mismatch.has_value());
    EXPECT_EQ(mismatch.error(), KvPageError::PayloadSizeMismatch);

    const auto base_proj = desc->component_page(0);
    ASSERT_TRUE(base_proj.has_value());
    EXPECT_EQ(base_proj->codec(), KvPageCodec::SingleV1);
    EXPECT_EQ(base_proj->payload_bytes(), 200U);
    EXPECT_EQ(base_proj->token_range(),
              (KvTokenRange::make({4, 12}).value_or(KvTokenRange::zero())));

    const auto swa_proj = desc->component_page(1);
    ASSERT_TRUE(swa_proj.has_value());
    EXPECT_EQ(swa_proj->codec(), KvPageCodec::SingleV1);
    EXPECT_EQ(swa_proj->payload_bytes(), 100U);
    EXPECT_EQ(swa_proj->token_range().start(), 10U);
    EXPECT_EQ(swa_proj->token_range().end(), 16U);

    const auto oob_proj = desc->component_page(2);
    ASSERT_FALSE(oob_proj.has_value());
    EXPECT_EQ(oob_proj.error(), KvPageError::InvalidComponentLayout);

    struct CompositeRejection {
        const char* name;
        KvPageError expected;
        void (*mutate)(KvPageDescriptorSpec&);
    };
    constexpr std::uint64_t kMaxU64 = std::numeric_limits<std::uint64_t>::max();
    const std::array<CompositeRejection, 14> kRejections{{
        {.name = "logical_token_overflow",
         .expected = KvPageError::TokenRangeOverflow,
         .mutate = [](KvPageDescriptorSpec& s) { s.token_range = {kMaxU64, 1}; }},
        {.name = "swa_token_overflow",
         .expected = KvPageError::TokenRangeOverflow,
         .mutate = [](KvPageDescriptorSpec& s) { s.components[1].token_range = {kMaxU64, 1}; }},
        {.name = "wrong_desc_version",
         .expected = KvPageError::InvalidCodec,
         .mutate = [](KvPageDescriptorSpec& s) { s.version = 1; }},
        {.name = "wrong_component_count",
         .expected = KvPageError::InvalidComponentLayout,
         .mutate = [](KvPageDescriptorSpec& s) { s.component_count = 1; }},
        {.name = "base_wrong_version",
         .expected = KvPageError::InvalidComponentVersion,
         .mutate = [](KvPageDescriptorSpec& s) { s.components[0].version = 2; }},
        {.name = "swa_wrong_version",
         .expected = KvPageError::InvalidComponentVersion,
         .mutate = [](KvPageDescriptorSpec& s) { s.components[1].version = 0; }},
        {.name = "base_wrong_role",
         .expected = KvPageError::InvalidComponentRole,
         .mutate =
             [](KvPageDescriptorSpec& s) {
                 s.components[0].role = std::to_underlying(KvPageComponentRole::Swa);
             }},
        {.name = "swa_wrong_role",
         .expected = KvPageError::InvalidComponentRole,
         .mutate =
             [](KvPageDescriptorSpec& s) {
                 s.components[1].role = std::to_underlying(KvPageComponentRole::Base);
             }},
        {.name = "base_nonzero_offset",
         .expected = KvPageError::InvalidComponentLayout,
         .mutate = [](KvPageDescriptorSpec& s) { s.components[0].payload.offset = 1; }},
        {.name = "base_token_start_mismatch",
         .expected = KvPageError::InvalidComponentLayout,
         .mutate = [](KvPageDescriptorSpec& s) { s.components[0].token_range.start = 5; }},
        {.name = "base_token_count_mismatch",
         .expected = KvPageError::InvalidComponentLayout,
         .mutate = [](KvPageDescriptorSpec& s) { s.components[0].token_range.count = 11; }},
        {.name = "swa_starts_before_logical",
         .expected = KvPageError::InvalidComponentLayout,
         .mutate =
             [](KvPageDescriptorSpec& s) {
                 s.components[1].token_range = {.start = 3, .count = 13};
             }},
        {.name = "swa_end_mismatch",
         .expected = KvPageError::InvalidComponentLayout,
         .mutate =
             [](KvPageDescriptorSpec& s) {
                 s.components[1].token_range = {.start = 10, .count = 5};
             }},
        {.name = "swa_payload_offset_or_bytes_mismatch",
         .expected = KvPageError::InvalidComponentLayout,
         .mutate = [](KvPageDescriptorSpec& s) { s.components[1].payload.offset = 199; }},
    }};

    std::ranges::for_each(kRejections, [&good](const CompositeRejection& c) {
        KvPageDescriptorSpec mutated = good;
        c.mutate(mutated);
        const auto res = KvPageDescriptor::make(mutated);
        ASSERT_FALSE(res.has_value()) << c.name;
        EXPECT_EQ(res.error(), c.expected) << c.name;
    });

    // swa payload_bytes mismatch with total payload_bytes:
    KvPageDescriptorSpec bad_swa_bytes = good;
    bad_swa_bytes.components[1].payload.bytes = 99;
    const auto bad_swa_bytes_res = KvPageDescriptor::make(bad_swa_bytes);
    ASSERT_FALSE(bad_swa_bytes_res.has_value());
    EXPECT_EQ(bad_swa_bytes_res.error(), KvPageError::InvalidComponentLayout);

    // make_composite with valid components but mismatched total payload_bytes:
    const auto base_comp = KvPageComponent::make(good.components[0]);
    const auto swa_comp = KvPageComponent::make(good.components[1]);
    ASSERT_TRUE(base_comp.has_value());
    ASSERT_TRUE(swa_comp.has_value());
    const auto composite_bad_total = KvPageDescriptor::make_composite(KvCompositePageSpec{
        .layer_range = good.layer_range,
        .token_range = good.token_range,
        .payload_bytes = 250,
        .components = KvCompositeComponents{.base = *base_comp, .swa = *swa_comp},
    });
    ASSERT_FALSE(composite_bad_total.has_value());
    EXPECT_EQ(composite_bad_total.error(), KvPageError::InvalidComponentLayout);
}

TEST(CacheGenRecordLayoutTest, RecordValidationAndIswaSplit) {
    constexpr std::array<std::uint32_t, 7> kValidKinds{0, 1, 2, 3, 4, 5, 6};
    std::ranges::for_each(kValidKinds, [](std::uint32_t raw) {
        const auto kind = skippy::parse_cachegen_record_kind(raw);
        ASSERT_TRUE(kind.has_value());
        EXPECT_EQ(std::to_underlying(*kind), raw);
    });
    const auto bad_kind = skippy::parse_cachegen_record_kind(7);
    ASSERT_FALSE(bad_kind.has_value());
    EXPECT_EQ(bad_kind.error(), KvPageError::UnsupportedRecordKind);

    const std::array<std::byte, 4> bytes{std::byte{1}, std::byte{2}, std::byte{3}, std::byte{4}};
    const auto range_ok = KvTokenRange::make({0, 8});
    ASSERT_TRUE(range_ok.has_value());
    const CacheGenRecordLayout valid_rec{
        .abi_version = CacheGenRecordLayout::kAbiVersion,
        .kind = CacheGenRecordKind::F16,
        .element_bytes = 2,
        .output_offset = 0,
        .decoded_bytes = 64,
        .range = *range_ok,
        .total_tokens = 8,
        .payload = bytes,
    };
    EXPECT_TRUE(skippy::validate_cachegen_record(valid_rec).has_value());

    CacheGenRecordLayout bad_ver = valid_rec;
    bad_ver.abi_version = 2;
    EXPECT_EQ(skippy::validate_cachegen_record(bad_ver).error(),
              KvPageError::InvalidComponentVersion);

    CacheGenRecordLayout empty_payload = valid_rec;
    empty_payload.payload = {};
    EXPECT_EQ(skippy::validate_cachegen_record(empty_payload).error(), KvPageError::EmptyPayload);

    CacheGenRecordLayout empty_range = valid_rec;
    empty_range.range = KvTokenRange::zero();
    EXPECT_EQ(skippy::validate_cachegen_record(empty_range).error(),
              KvPageError::InvalidComponentLayout);

    CacheGenRecordLayout zero_decoded = valid_rec;
    zero_decoded.decoded_bytes = 0;
    EXPECT_EQ(skippy::validate_cachegen_record(zero_decoded).error(),
              KvPageError::PayloadSizeMismatch);

    const std::array<CacheGenRecordLayout, 4> records{{
        CacheGenRecordLayout{.output_offset = 0, .payload = bytes},
        CacheGenRecordLayout{.output_offset = 100, .payload = bytes},
        CacheGenRecordLayout{.output_offset = 200, .payload = bytes},
        CacheGenRecordLayout{.output_offset = 250, .payload = bytes},
    }};
    const auto split = skippy::split_iswa_records(records, 200);
    ASSERT_TRUE(split.has_value());
    EXPECT_EQ(*split, 2U);

    EXPECT_EQ(skippy::split_iswa_records({}, 200).error(), KvPageError::EmptyPayload);
    EXPECT_EQ(skippy::split_iswa_records(records, 300).error(),
              KvPageError::InvalidComponentLayout);
    EXPECT_EQ(skippy::split_iswa_records(records, 0).error(), KvPageError::InvalidComponentLayout);

    const std::array<CacheGenRecordLayout, 3> unsorted{{
        CacheGenRecordLayout{.output_offset = 0, .payload = bytes},
        CacheGenRecordLayout{.output_offset = 200, .payload = bytes},
        CacheGenRecordLayout{.output_offset = 50, .payload = bytes},
    }};
    EXPECT_EQ(skippy::split_iswa_records(unsorted, 200).error(),
              KvPageError::InvalidComponentLayout);
}

TEST(CheckpointEnvelopeTest, ValidatesPartsFreshSessionPositionAndTokens) {
    const std::array<std::byte, 16> kv_bytes{};
    const std::array<std::byte, 32> rec_bytes{};
    const std::array<Token, 4> token_history{Token{1}, Token{2}, Token{3}, Token{4}};

    const auto kv_page = KvPageDescriptor::make_single(KvSinglePageSpec{
        .layer_range = {.start = 0, .end = 4},
        .token_range = {.start = 0, .count = 4},
        .geometry = sample_geometry(),
        .payload_bytes = kv_bytes.size(),
    });
    ASSERT_TRUE(kv_page.has_value());

    const CheckpointPartSelection both{.has_kv_page = true, .has_recurrent = true};
    const CheckpointPartSelection kv_only{.has_kv_page = true, .has_recurrent = false};
    const CheckpointPartSelection rec_only{.has_kv_page = false, .has_recurrent = true};
    EXPECT_NE(both, kv_only);
    EXPECT_TRUE((CheckpointPartSelection{}.empty()));

    // Both parts present with tokens:
    const auto env_ok = CheckpointEnvelope::make(CheckpointEnvelopeSpec{
        .needed = both,
        .session_position = SessionPosition::zero(),
        .token_count = 4,
        .kv_page = *kv_page,
        .kv_page_payload = kv_bytes,
        .recurrent_state = rec_bytes,
        .tokens = std::span<const Token>{token_history},
    });
    ASSERT_TRUE(env_ok.has_value());
    EXPECT_EQ(env_ok->carried_parts(), both);
    EXPECT_EQ(env_ok->token_count(), pos(4));
    ASSERT_TRUE(env_ok->tokens().has_value());
    EXPECT_EQ(env_ok->tokens()->size(), 4U);

    // Omitted optional tokens is valid:
    const auto env_no_tokens = CheckpointEnvelope::make(CheckpointEnvelopeSpec{
        .needed = rec_only,
        .session_position = SessionPosition::zero(),
        .token_count = 4,
        .kv_page = std::nullopt,
        .kv_page_payload = {},
        .recurrent_state = rec_bytes,
        .tokens = std::nullopt,
    });
    ASSERT_TRUE(env_no_tokens.has_value());
    EXPECT_FALSE(env_no_tokens->tokens().has_value());

    // Parts mismatch:
    EXPECT_EQ(CheckpointEnvelope::make(CheckpointEnvelopeSpec{
                                           .needed = both,
                                           .session_position = SessionPosition::zero(),
                                           .token_count = 4,
                                           .kv_page = *kv_page,
                                           .kv_page_payload = kv_bytes,
                                           .recurrent_state = {},
                                           .tokens = std::nullopt,
                                       })
                  .error(),
              KvPageError::CheckpointPartsMismatch);

    EXPECT_EQ(CheckpointEnvelope::make(CheckpointEnvelopeSpec{
                                           .needed = {},
                                           .session_position = SessionPosition::zero(),
                                           .token_count = 0,
                                           .kv_page = std::nullopt,
                                           .kv_page_payload = {},
                                           .recurrent_state = {},
                                           .tokens = std::nullopt,
                                       })
                  .error(),
              KvPageError::CheckpointPartsMismatch);

    // Non-fresh session:
    EXPECT_EQ(CheckpointEnvelope::make(CheckpointEnvelopeSpec{
                                           .needed = kv_only,
                                           .session_position = pos(1),
                                           .token_count = 4,
                                           .kv_page = *kv_page,
                                           .kv_page_payload = kv_bytes,
                                           .recurrent_state = {},
                                           .tokens = std::nullopt,
                                       })
                  .error(),
              KvPageError::SessionNotFresh);

    // Token count overflow beyond INT32_MAX:
    constexpr std::uint64_t kTooLargePos =
        static_cast<std::uint64_t>(std::numeric_limits<std::int32_t>::max()) + 1ULL;
    EXPECT_EQ(CheckpointEnvelope::make(CheckpointEnvelopeSpec{
                                           .needed = rec_only,
                                           .session_position = SessionPosition::zero(),
                                           .token_count = kTooLargePos,
                                           .kv_page = std::nullopt,
                                           .kv_page_payload = {},
                                           .recurrent_state = rec_bytes,
                                           .tokens = std::nullopt,
                                       })
                  .error(),
              KvPageError::TokenRangeOverflow);

    // KV page end != token_count:
    EXPECT_EQ(CheckpointEnvelope::make(CheckpointEnvelopeSpec{
                                           .needed = kv_only,
                                           .session_position = SessionPosition::zero(),
                                           .token_count = 5,
                                           .kv_page = *kv_page,
                                           .kv_page_payload = kv_bytes,
                                           .recurrent_state = {},
                                           .tokens = std::nullopt,
                                       })
                  .error(),
              KvPageError::CheckpointPositionMismatch);

    // Empty KV page payload:
    EXPECT_EQ(CheckpointEnvelope::make(CheckpointEnvelopeSpec{
                                           .needed = kv_only,
                                           .session_position = SessionPosition::zero(),
                                           .token_count = 4,
                                           .kv_page = *kv_page,
                                           .kv_page_payload = {},
                                           .recurrent_state = {},
                                           .tokens = std::nullopt,
                                       })
                  .error(),
              KvPageError::EmptyPayload);

    // Token history length mismatch (shorter and longer):
    const std::span<const Token> short_tokens = std::span<const Token>{token_history}.first(3);
    EXPECT_EQ(CheckpointEnvelope::make(CheckpointEnvelopeSpec{
                                           .needed = both,
                                           .session_position = SessionPosition::zero(),
                                           .token_count = 4,
                                           .kv_page = *kv_page,
                                           .kv_page_payload = kv_bytes,
                                           .recurrent_state = rec_bytes,
                                           .tokens = short_tokens,
                                       })
                  .error(),
              KvPageError::MissingTokens);
    EXPECT_EQ(CheckpointEnvelope::make(CheckpointEnvelopeSpec{
                                           .needed = both,
                                           .session_position = SessionPosition::zero(),
                                           .token_count = 4,
                                           .kv_page = *kv_page,
                                           .kv_page_payload = kv_bytes,
                                           .recurrent_state = rec_bytes,
                                           .tokens = std::span<const Token>{},
                                       })
                  .error(),
              KvPageError::MissingTokens);
}

RC_GTEST_PROP(KvPageProperty, CompositeSplitAndRangeBoundsHold, ()) {
    const auto start = *rc::gen::inRange<std::uint64_t>(0, 1000);
    const auto base_count = *rc::gen::inRange<std::uint64_t>(1, 500);
    const auto swa_count = *rc::gen::inRange<std::uint64_t>(1, base_count + 1);
    const auto base_bytes = *rc::gen::inRange<std::uint64_t>(1, 4096);
    const auto swa_bytes = *rc::gen::inRange<std::uint64_t>(1, 4096);

    KvPageDescriptorSpec spec;
    spec.version = 2;
    spec.codec = std::to_underlying(KvPageCodec::IswaCompositeV1);
    spec.component_count = 2;
    spec.layer_range = {.start = 0, .end = 4};
    spec.token_range = {.start = start, .count = base_count};
    spec.payload_bytes = base_bytes + swa_bytes;
    spec.components[0] = KvPageComponentSpec{
        .version = 1,
        .role = std::to_underlying(KvPageComponentRole::Base),
        .token_range = {.start = start, .count = base_count},
        .geometry = sample_geometry(),
        .payload = {.offset = 0, .bytes = base_bytes},
    };
    spec.components[1] = KvPageComponentSpec{
        .version = 1,
        .role = std::to_underlying(KvPageComponentRole::Swa),
        .token_range = {.start = start + base_count - swa_count, .count = swa_count},
        .geometry = sample_geometry(),
        .payload = {.offset = base_bytes, .bytes = swa_bytes},
    };

    const auto desc = KvPageDescriptor::make(spec);
    RC_ASSERT(desc.has_value());
    RC_ASSERT(desc->validate_composite(base_bytes + swa_bytes).has_value());
    RC_ASSERT(!desc->validate_composite(base_bytes + swa_bytes - 1).has_value());
    const auto proj0 = desc->component_page(0);
    const auto proj1 = desc->component_page(1);
    RC_ASSERT(proj0.has_value());
    RC_ASSERT(proj1.has_value());
    RC_ASSERT(proj0->token_range().end() == proj1->token_range().end());
}

TEST(StateWireHeaderTest, RoundTripAndHeaderValidation) {
    constexpr skippy::StateWireHeader kExpected{
        .schema_version = skippy::kStateWireSchemaVersion,
        .abi_tag = 0x0000'0001'0000'005BULL,
    };
    const std::array<std::byte, 4> body{std::byte{0xDE}, std::byte{0xAD}, std::byte{0xBE},
                                        std::byte{0xEF}};
    std::array<std::byte, skippy::kStateWireHeaderBytes + body.size()> wire{};
    skippy::encode_state_wire_header(
        kExpected, std::span<std::byte>{wire}.first<skippy::kStateWireHeaderBytes>());
    std::ranges::copy(body,
                      std::span<std::byte>{wire}.subspan(skippy::kStateWireHeaderBytes).begin());

    const auto parsed = skippy::parse_state_wire_payload(wire, kExpected);
    ASSERT_TRUE(parsed.has_value());
    EXPECT_TRUE(std::ranges::equal(*parsed, body));

    EXPECT_EQ(
        skippy::parse_state_wire_payload(
            std::span<const std::byte>{wire}.first(skippy::kStateWireHeaderBytes - 1U), kExpected)
            .error(),
        skippy::StateWireError::TruncatedHeader);
    EXPECT_EQ(skippy::parse_state_wire_payload(
                  std::span<const std::byte>{wire}.first(skippy::kStateWireHeaderBytes), kExpected)
                  .error(),
              skippy::StateWireError::EmptyStatePayload);

    auto bad_magic = wire;
    bad_magic[0] = std::byte{'X'};
    EXPECT_EQ(skippy::parse_state_wire_payload(bad_magic, kExpected).error(),
              skippy::StateWireError::InvalidMagic);

    auto bad_version = wire;
    bad_version[4] = static_cast<std::byte>(std::to_integer<std::uint8_t>(bad_version[4]) + 1U);
    EXPECT_EQ(skippy::parse_state_wire_payload(bad_version, kExpected).error(),
              skippy::StateWireError::SchemaVersionMismatch);

    auto bad_abi = wire;
    bad_abi[8] ^= std::byte{0x01};
    EXPECT_EQ(skippy::parse_state_wire_payload(bad_abi, kExpected).error(),
              skippy::StateWireError::AbiTagMismatch);

    constexpr std::uint64_t kTagA = skippy::compose_state_wire_abi_tag(0x10002ULL, 0xABCDULL);
    constexpr std::uint64_t kTagB = skippy::compose_state_wire_abi_tag(0x10002ULL, 0xABCEULL);
    constexpr std::uint64_t kTagC = skippy::compose_state_wire_abi_tag(0x10003ULL, 0xABCDULL);
    static_assert(kTagA == skippy::compose_state_wire_abi_tag(0x10002ULL, 0xABCDULL));
    static_assert(kTagA != kTagB);
    static_assert(kTagA != kTagC);
    EXPECT_NE(kTagA, kTagB);
    EXPECT_NE(kTagA, kTagC);
}

} // namespace
