// The llama-free half of Laya decision reads: sequence budget validation,
// question-type conversion, host scratch sizing, and greedy multi-pass
// packing with per-pass token, position, sequence, and marker layouts.
#include "laya.h"
#include "laya_c.h"

#ifdef SKIPPY_HAS_LAYA
#include "../src/laya/laya.h"
#endif

#include <gmock/gmock.h>
#include <gtest/gtest.h>

#include <rapidcheck.h>
#include <rapidcheck/gtest.h>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <limits>
#include <numeric>
#include <ranges>
#include <span>
#include <string_view>
#include <type_traits>
#include <utility>
#include <vector>

static_assert(std::is_standard_layout_v<laya_batch> && std::is_trivially_copyable_v<laya_batch>);
static_assert(std::is_standard_layout_v<laya_c_hparams> &&
              std::is_trivially_copyable_v<laya_c_hparams>);

namespace {

using skippy::kLayaDefaultHeadMaxLen;
using skippy::kLayaDefaultMaxLen;
using skippy::kLayaMaxMarkers;
using skippy::kLayaMaxSequenceTokens;
using skippy::kLayaQuestionTypeCount;
using skippy::LayaErrorCode;
using skippy::LayaFailure;
using skippy::LayaMemoryInfo;
using skippy::LayaModelInfo;
using skippy::LayaPackedPass;
using skippy::LayaQuestionType;
using skippy::LayaSequenceBudget;
using skippy::LayaSequenceSpec;
using skippy::Token;
using ::testing::ElementsAre;

static_assert(kLayaQuestionTypeCount == 3);
static_assert(kLayaMaxMarkers == 16);
static_assert(kLayaMaxSequenceTokens == 4096);
static_assert(kLayaDefaultMaxLen == 1024);
static_assert(kLayaDefaultHeadMaxLen == 256);

static_assert(std::to_underlying(LayaQuestionType::Choice) == 0);
static_assert(std::to_underlying(LayaQuestionType::Score) == 1);
static_assert(std::to_underlying(LayaQuestionType::Noul) == 2);

static_assert(!std::is_default_constructible_v<LayaSequenceBudget>);
static_assert(!std::is_constructible_v<LayaSequenceBudget, int, int, int>);
static_assert(std::is_trivially_copyable_v<LayaSequenceBudget>);
static_assert(std::is_nothrow_move_constructible_v<LayaSequenceBudget>);
static_assert(std::is_nothrow_destructible_v<LayaSequenceBudget>);

static_assert(!std::is_default_constructible_v<LayaModelInfo>);
static_assert(std::is_trivially_copyable_v<LayaModelInfo>);
static_assert(std::is_trivially_copyable_v<LayaMemoryInfo>);
static_assert(std::is_trivially_copyable_v<LayaSequenceSpec>);
static_assert(std::is_nothrow_move_constructible_v<LayaPackedPass>);
static_assert(std::is_nothrow_destructible_v<LayaPackedPass>);

static_assert(LayaMemoryInfo::host_scratch_bytes_for(0) == 0);
static_assert(LayaMemoryInfo::host_scratch_bytes_for(1) == 8);
static_assert(LayaMemoryInfo::host_scratch_bytes_for(1024) == 2ULL * 1024 * 1024 * sizeof(float));

LayaSequenceBudget valid_budget(std::int32_t max_len, std::int32_t head_max_len,
                                std::int32_t action_classes) {
    const auto budget = LayaSequenceBudget::make(max_len, head_max_len, action_classes);
    if (!budget) std::abort();
    return *budget;
}

TEST(LayaQuestionType, MapsKnownRawValuesAndRejectsUnknownOnes) {
    EXPECT_EQ(skippy::laya_question_type_from_raw(0), LayaQuestionType::Choice);
    EXPECT_EQ(skippy::laya_question_type_from_raw(1), LayaQuestionType::Score);
    EXPECT_EQ(skippy::laya_question_type_from_raw(2), LayaQuestionType::Noul);

    for (const std::int32_t raw : {-1, 3, 99, std::numeric_limits<std::int32_t>::min(),
                                   std::numeric_limits<std::int32_t>::max()}) {
        EXPECT_EQ(skippy::laya_question_type_from_raw(raw), std::nullopt) << raw;
    }
}

TEST(LayaSequenceBudget, AppliesDefaultsWhenNonPositiveAndAdmitsUpToCap) {
    for (const std::int32_t zero_or_neg : {0, -1, std::numeric_limits<std::int32_t>::min()}) {
        const auto budget = LayaSequenceBudget::make(zero_or_neg, zero_or_neg, 4);
        ASSERT_TRUE(budget.has_value()) << zero_or_neg;
        EXPECT_EQ(budget->max_len(), kLayaDefaultMaxLen);
        EXPECT_EQ(budget->head_max_len(), kLayaDefaultHeadMaxLen);
        EXPECT_EQ(budget->action_classes(), 4);
    }

    const auto at_cap = LayaSequenceBudget::make(kLayaMaxSequenceTokens, kLayaMaxSequenceTokens, 1);
    ASSERT_TRUE(at_cap.has_value());
    EXPECT_EQ(at_cap->max_len(), 4096);
    EXPECT_EQ(at_cap->head_max_len(), 4096);
    EXPECT_EQ(at_cap->action_classes(), 1);

    const auto min_explicit = LayaSequenceBudget::make(1, 1, 2);
    ASSERT_TRUE(min_explicit.has_value());
    EXPECT_EQ(min_explicit->max_len(), 1);
    EXPECT_EQ(min_explicit->head_max_len(), 1);
    EXPECT_EQ(min_explicit->action_classes(), 2);

    // Explicit max_len < default head_max_len succeeds when head_max_len is also explicit <=
    // max_len.
    const auto small = LayaSequenceBudget::make(128, 128, 3);
    ASSERT_TRUE(small.has_value());
    EXPECT_EQ(small->max_len(), 128);
    EXPECT_EQ(small->head_max_len(), 128);
}

TEST(LayaSequenceBudget, RejectsOverCapHeadExceedingMaxOrMissingActionClasses) {
    struct BadBudget {
        std::int32_t max_len;
        std::int32_t head_max_len;
        std::int32_t action_classes;
    };
    for (const auto& [raw_max, raw_head, raw_act] : {
             BadBudget{kLayaMaxSequenceTokens + 1, 256, 2},
             BadBudget{std::numeric_limits<std::int32_t>::max(), 256, 2},
             BadBudget{1024, 1025, 2},
             BadBudget{128, 0, 2}, // head defaults to 256 > 128
             BadBudget{kLayaMaxSequenceTokens, kLayaMaxSequenceTokens + 1, 2},
             BadBudget{1024, 256, 0},
             BadBudget{1024, 256, -1},
             BadBudget{1024, 256, std::numeric_limits<std::int32_t>::min()},
         }) {
        const auto budget = LayaSequenceBudget::make(raw_max, raw_head, raw_act);
        ASSERT_FALSE(budget.has_value()) << raw_max << ", " << raw_head << ", " << raw_act;
        EXPECT_EQ(budget.error().code, LayaErrorCode::ModelError);
        EXPECT_FALSE(budget.error().message.empty());
    }
}

RC_GTEST_PROP(LayaSequenceBudget, EnforcesValidatedBoundsForArbitraryInputs,
              (std::int32_t raw_max, std::int32_t raw_head, std::int32_t raw_act)) {
    const std::int32_t expected_max = raw_max > 0 ? raw_max : kLayaDefaultMaxLen;
    const std::int32_t expected_head = raw_head > 0 ? raw_head : kLayaDefaultHeadMaxLen;
    const bool valid =
        expected_max <= kLayaMaxSequenceTokens && expected_head <= expected_max && raw_act > 0;

    const auto result = LayaSequenceBudget::make(raw_max, raw_head, raw_act);
    RC_ASSERT(result.has_value() == valid);
    if (result.has_value()) {
        RC_ASSERT(result->max_len() == expected_max);
        RC_ASSERT(result->head_max_len() == expected_head);
        RC_ASSERT(result->action_classes() == raw_act);
        RC_ASSERT(result->head_max_len() <= result->max_len());
        RC_ASSERT(result->max_len() <= kLayaMaxSequenceTokens);
        RC_ASSERT(result->action_classes() > 0);
    } else {
        RC_ASSERT(result.error().code == LayaErrorCode::ModelError);
        RC_ASSERT(!result.error().message.empty());
    }
}

TEST(LayaMemoryInfo, ComputesHostScratchBytesForDenseAttentionMasks) {
    EXPECT_EQ(LayaMemoryInfo::host_scratch_bytes_for(0), 0U);
    EXPECT_EQ(LayaMemoryInfo::host_scratch_bytes_for(256), 2ULL * 256 * 256 * sizeof(float));
    EXPECT_EQ(LayaMemoryInfo::host_scratch_bytes_for(1024), 2ULL * 1024 * 1024 * sizeof(float));
    EXPECT_EQ(LayaMemoryInfo::host_scratch_bytes_for(4096), 134'217'728ULL);
}

TEST(LayaModelInfo, HoldsValidatedBudgetAndDescriptorFields) {
    const LayaModelInfo info{
        .budget = valid_budget(512, 128, 5),
        .max_markers = static_cast<std::int32_t>(kLayaMaxMarkers),
        .cls_token_id = Token{101},
        .sep_token_id = Token{102},
        .mask_token_id = Token{103},
        .embedding_size = 768,
        .layer_count = 12,
        .parameter_count = 110'000'000,
        .temperature = {1.0F, 1.5F, 0.8F},
    };
    EXPECT_EQ(info.budget.max_len(), 512);
    EXPECT_EQ(info.budget.head_max_len(), 128);
    EXPECT_EQ(info.budget.action_classes(), 5);
    EXPECT_EQ(info.cls_token_id, Token{101});
    EXPECT_EQ(info.temperature[2], 0.8F);
}

TEST(LayaPlanReadPasses, RejectsEmptySequencesAndInvalidRanges) {
    const auto budget = valid_budget(8, 4, 2);
    const std::vector<std::int32_t> tokens(10, 42);
    const std::vector<std::int32_t> markers{0, 1, 2, -1, 8, 9};

    const auto expect_invalid = [](const auto& result) {
        ASSERT_FALSE(result.has_value());
        EXPECT_EQ(result.error().code, LayaErrorCode::InvalidArgument);
        EXPECT_FALSE(result.error().message.empty());
    };

    // Empty sequence span.
    expect_invalid(skippy::laya_plan_read_passes(budget, tokens, markers, {}));

    // Zero tokens or exceeding budget.max_len().
    expect_invalid(skippy::laya_plan_read_passes(
        budget, tokens, markers,
        std::array{LayaSequenceSpec{
            .token_offset = 0, .token_count = 0, .marker_offset = 0, .marker_count = 1}}));
    expect_invalid(skippy::laya_plan_read_passes(
        budget, tokens, markers,
        std::array{LayaSequenceSpec{
            .token_offset = 0, .token_count = 9, .marker_offset = 0, .marker_count = 1}}));

    // Token slice out of bounds, including offset + count overflow.
    expect_invalid(skippy::laya_plan_read_passes(
        budget, tokens, markers,
        std::array{LayaSequenceSpec{
            .token_offset = 11, .token_count = 1, .marker_offset = 0, .marker_count = 1}}));
    expect_invalid(skippy::laya_plan_read_passes(
        budget, tokens, markers,
        std::array{LayaSequenceSpec{
            .token_offset = 8, .token_count = 3, .marker_offset = 0, .marker_count = 1}}));
    expect_invalid(skippy::laya_plan_read_passes(
        budget, tokens, markers,
        std::array{LayaSequenceSpec{.token_offset = std::numeric_limits<std::size_t>::max(),
                                    .token_count = 1,
                                    .marker_offset = 0,
                                    .marker_count = 1}}));

    // Invalid question type.
    expect_invalid(skippy::laya_plan_read_passes(
        budget, tokens, markers,
        std::array{LayaSequenceSpec{.token_offset = 0,
                                    .token_count = 4,
                                    .qtype = static_cast<LayaQuestionType>(3),
                                    .marker_offset = 0,
                                    .marker_count = 1}}));
    expect_invalid(skippy::laya_plan_read_passes(
        budget, tokens, markers,
        std::array{LayaSequenceSpec{.token_offset = 0,
                                    .token_count = 4,
                                    .qtype = static_cast<LayaQuestionType>(-1),
                                    .marker_offset = 0,
                                    .marker_count = 1}}));

    // Marker count zero, > kLayaMaxMarkers, or marker slice out of bounds.
    expect_invalid(skippy::laya_plan_read_passes(
        budget, tokens, markers,
        std::array{LayaSequenceSpec{
            .token_offset = 0, .token_count = 4, .marker_offset = 0, .marker_count = 0}}));
    const std::vector<std::int32_t> twenty_markers(20, 0);
    expect_invalid(skippy::laya_plan_read_passes(
        budget, tokens, twenty_markers,
        std::array{LayaSequenceSpec{.token_offset = 0,
                                    .token_count = 4,
                                    .marker_offset = 0,
                                    .marker_count = kLayaMaxMarkers + 1}}));
    expect_invalid(skippy::laya_plan_read_passes(
        budget, tokens, markers,
        std::array{LayaSequenceSpec{
            .token_offset = 0, .token_count = 4, .marker_offset = 7, .marker_count = 1}}));
    expect_invalid(skippy::laya_plan_read_passes(
        budget, tokens, markers,
        std::array{LayaSequenceSpec{
            .token_offset = 0, .token_count = 4, .marker_offset = 5, .marker_count = 2}}));

    // Marker position negative or >= seq.token_count.
    expect_invalid(skippy::laya_plan_read_passes(
        budget, tokens, markers,
        std::array{LayaSequenceSpec{
            .token_offset = 0, .token_count = 4, .marker_offset = 3, .marker_count = 1}}));
    expect_invalid(skippy::laya_plan_read_passes(
        budget, tokens, markers,
        std::array{LayaSequenceSpec{
            .token_offset = 0, .token_count = 8, .marker_offset = 4, .marker_count = 1}}));

    // Second sequence invalid after a valid first sequence.
    const auto second_bad = skippy::laya_plan_read_passes(
        budget, tokens, markers,
        std::array{
            LayaSequenceSpec{
                .token_offset = 0, .token_count = 3, .marker_offset = 0, .marker_count = 2},
            LayaSequenceSpec{
                .token_offset = 0, .token_count = 3, .marker_offset = 2, .marker_count = 2},
        });
    expect_invalid(second_bad);
    EXPECT_NE(second_bad.error().message.find("sequence 1"), std::string::npos);
}

TEST(LayaPlanReadPasses, PacksMultipleSequencesInOnePassMatchingNativeLayout) {
    const auto budget = valid_budget(8, 4, 3);
    const std::vector<std::int32_t> tokens{999, 10, 11, 12, 20, 21, 22, 23, 888};
    const std::vector<std::int32_t> markers{77, 0, 2, 1, 3};
    const std::array sequences{
        LayaSequenceSpec{
            .token_offset = 1,
            .token_count = 3,
            .qtype = LayaQuestionType::Choice,
            .marker_offset = 1,
            .marker_count = 2,
        },
        LayaSequenceSpec{
            .token_offset = 4,
            .token_count = 4,
            .qtype = LayaQuestionType::Noul,
            .marker_offset = 3,
            .marker_count = 2,
        },
    };

    const auto passes = skippy::laya_plan_read_passes(budget, tokens, markers, sequences);
    ASSERT_TRUE(passes.has_value());
    ASSERT_EQ(passes->size(), 1U);

    const LayaPackedPass& pass = (*passes)[0];
    EXPECT_EQ(pass.first_sequence, 0U);
    EXPECT_EQ(pass.sequence_count, 2U);
    EXPECT_THAT(pass.tokens, ElementsAre(10, 11, 12, 20, 21, 22, 23));
    EXPECT_THAT(pass.positions, ElementsAre(0, 1, 2, 0, 1, 2, 3));
    EXPECT_THAT(pass.seq_id, ElementsAre(0, 0, 0, 1, 1, 1, 1));
    EXPECT_THAT(pass.qtype, ElementsAre(0, 0, 0, 2, 2, 2, 2));
    EXPECT_THAT(pass.seq_start, ElementsAre(0, 3));

    ASSERT_EQ(pass.marker_pos.size(), kLayaMaxMarkers * 2);
    ASSERT_EQ(pass.marker_mask.size(), kLayaMaxMarkers * 2);

    std::vector<std::int32_t> expected_pos(kLayaMaxMarkers * 2, 0);
    expected_pos[0] = 0;
    expected_pos[1] = 2;
    expected_pos[kLayaMaxMarkers + 0] = 3 + 1;
    expected_pos[kLayaMaxMarkers + 1] = 3 + 3;

    std::vector<std::int32_t> expected_mask(kLayaMaxMarkers * 2, 0);
    expected_mask[0] = 1;
    expected_mask[1] = 1;
    expected_mask[kLayaMaxMarkers + 0] = 1;
    expected_mask[kLayaMaxMarkers + 1] = 1;

    EXPECT_EQ(pass.marker_pos, expected_pos);
    EXPECT_EQ(pass.marker_mask, expected_mask);
}

TEST(LayaPlanReadPasses, GreedilySplitsAcrossPassesAndHandlesMaxMarkersAndCap) {
    const auto budget = valid_budget(7, 4, 2);
    // Token counts: [3, 4, 2, 5, 2] -> passes: [0..2) (7), [2..4) (7), [4..5) (2).
    const std::vector<std::int32_t> tokens{1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16};
    const std::vector<std::int32_t> markers{0, 2, 1, 0, 1, 4, 0, 1};
    const std::array sequences{
        LayaSequenceSpec{.token_offset = 0,
                         .token_count = 3,
                         .qtype = LayaQuestionType::Choice,
                         .marker_offset = 0,
                         .marker_count = 2},
        LayaSequenceSpec{.token_offset = 3,
                         .token_count = 4,
                         .qtype = LayaQuestionType::Score,
                         .marker_offset = 2,
                         .marker_count = 1},
        LayaSequenceSpec{.token_offset = 7,
                         .token_count = 2,
                         .qtype = LayaQuestionType::Noul,
                         .marker_offset = 3,
                         .marker_count = 1},
        LayaSequenceSpec{.token_offset = 9,
                         .token_count = 5,
                         .qtype = LayaQuestionType::Score,
                         .marker_offset = 4,
                         .marker_count = 2},
        LayaSequenceSpec{.token_offset = 14,
                         .token_count = 2,
                         .qtype = LayaQuestionType::Choice,
                         .marker_offset = 6,
                         .marker_count = 2},
    };

    const auto passes = skippy::laya_plan_read_passes(budget, tokens, markers, sequences);
    ASSERT_TRUE(passes.has_value());
    ASSERT_EQ(passes->size(), 3U);

    EXPECT_EQ((*passes)[0].first_sequence, 0U);
    EXPECT_EQ((*passes)[0].sequence_count, 2U);
    EXPECT_THAT((*passes)[0].tokens, ElementsAre(1, 2, 3, 4, 5, 6, 7));
    EXPECT_THAT((*passes)[0].seq_start, ElementsAre(0, 3));

    EXPECT_EQ((*passes)[1].first_sequence, 2U);
    EXPECT_EQ((*passes)[1].sequence_count, 2U);
    EXPECT_THAT((*passes)[1].tokens, ElementsAre(8, 9, 10, 11, 12, 13, 14));
    EXPECT_THAT((*passes)[1].positions, ElementsAre(0, 1, 0, 1, 2, 3, 4));
    EXPECT_THAT((*passes)[1].seq_id, ElementsAre(0, 0, 1, 1, 1, 1, 1));
    EXPECT_THAT((*passes)[1].qtype, ElementsAre(2, 2, 1, 1, 1, 1, 1));
    EXPECT_THAT((*passes)[1].seq_start, ElementsAre(0, 2));
    // Sequence 1 in pass 1 starts at 2, markers [1, 4] -> [3, 6].
    EXPECT_EQ((*passes)[1].marker_pos[0], 0);
    EXPECT_EQ((*passes)[1].marker_mask[0], 1);
    EXPECT_EQ((*passes)[1].marker_pos[kLayaMaxMarkers + 0], 2 + 1);
    EXPECT_EQ((*passes)[1].marker_pos[kLayaMaxMarkers + 1], 2 + 4);
    EXPECT_EQ((*passes)[1].marker_mask[kLayaMaxMarkers + 0], 1);
    EXPECT_EQ((*passes)[1].marker_mask[kLayaMaxMarkers + 1], 1);

    EXPECT_EQ((*passes)[2].first_sequence, 4U);
    EXPECT_EQ((*passes)[2].sequence_count, 1U);
    EXPECT_THAT((*passes)[2].tokens, ElementsAre(15, 16));
    EXPECT_THAT((*passes)[2].seq_id, ElementsAre(0, 0));
    EXPECT_THAT((*passes)[2].seq_start, ElementsAre(0));
    EXPECT_EQ((*passes)[2].marker_pos[0], 0);
    EXPECT_EQ((*passes)[2].marker_pos[1], 1);

    // Full 4096-token sequence with all 16 markers enabled.
    const auto full_budget = valid_budget(kLayaMaxSequenceTokens, kLayaMaxSequenceTokens, 1);
    std::vector<std::int32_t> full_tokens(kLayaMaxSequenceTokens);
    std::iota(full_tokens.begin(), full_tokens.end(), 100);
    std::vector<std::int32_t> full_markers(kLayaMaxMarkers);
    std::iota(full_markers.begin(), full_markers.end(), 0);
    const std::array full_seq{LayaSequenceSpec{
        .token_offset = 0,
        .token_count = kLayaMaxSequenceTokens,
        .qtype = LayaQuestionType::Noul,
        .marker_offset = 0,
        .marker_count = kLayaMaxMarkers,
    }};

    const auto full_passes =
        skippy::laya_plan_read_passes(full_budget, full_tokens, full_markers, full_seq);
    ASSERT_TRUE(full_passes.has_value());
    ASSERT_EQ(full_passes->size(), 1U);
    EXPECT_EQ((*full_passes)[0].tokens.size(), static_cast<std::size_t>(kLayaMaxSequenceTokens));
    EXPECT_EQ((*full_passes)[0].marker_pos, full_markers);
    EXPECT_EQ((*full_passes)[0].marker_mask, std::vector<std::int32_t>(kLayaMaxMarkers, 1));
}

RC_GTEST_PROP(LayaPlanReadPasses, PreservesGreedyPackingAndMarkerInvariants, ()) {
    const auto max_len = *rc::gen::inRange<std::int32_t>(1, 65);
    const auto budget = valid_budget(max_len, 1, 1);
    const auto n_seqs = *rc::gen::inRange<std::size_t>(1, 20);

    std::vector<std::int32_t> tokens;
    std::vector<std::int32_t> markers;
    std::vector<LayaSequenceSpec> sequences;
    sequences.reserve(n_seqs);

    std::ranges::for_each(std::views::iota(std::size_t{0}, n_seqs), [&](std::size_t) {
        const auto len = *rc::gen::inRange<std::size_t>(1, static_cast<std::size_t>(max_len) + 1);
        const auto n_markers = *rc::gen::inRange<std::size_t>(1, kLayaMaxMarkers + 1);
        const auto qtype_raw = *rc::gen::inRange<std::int32_t>(0, 3);

        const std::size_t tok_off = tokens.size();
        std::ranges::for_each(std::views::iota(std::size_t{0}, len), [&](std::size_t) {
            tokens.push_back(*rc::gen::arbitrary<std::int32_t>());
        });

        const std::size_t mark_off = markers.size();
        std::ranges::for_each(std::views::iota(std::size_t{0}, n_markers), [&](std::size_t) {
            markers.push_back(*rc::gen::inRange<std::int32_t>(0, static_cast<std::int32_t>(len)));
        });

        sequences.push_back(LayaSequenceSpec{
            .token_offset = tok_off,
            .token_count = len,
            .qtype = static_cast<LayaQuestionType>(qtype_raw),
            .marker_offset = mark_off,
            .marker_count = n_markers,
        });
    });

    const auto result = skippy::laya_plan_read_passes(budget, tokens, markers, sequences);
    RC_ASSERT(result.has_value());
    const auto& passes = *result;
    RC_ASSERT(!passes.empty());

    std::size_t expected_seq = 0;
    std::ranges::for_each(std::views::iota(std::size_t{0}, passes.size()), [&](std::size_t p) {
        const LayaPackedPass& pass = passes[p];
        RC_ASSERT(pass.first_sequence == expected_seq);
        RC_ASSERT(pass.sequence_count >= 1U);
        RC_ASSERT(!pass.tokens.empty());
        RC_ASSERT(pass.tokens.size() <= static_cast<std::size_t>(max_len));
        RC_ASSERT(pass.positions.size() == pass.tokens.size());
        RC_ASSERT(pass.seq_id.size() == pass.tokens.size());
        RC_ASSERT(pass.qtype.size() == pass.tokens.size());
        RC_ASSERT(pass.marker_pos.size() == kLayaMaxMarkers * pass.sequence_count);
        RC_ASSERT(pass.marker_mask.size() == kLayaMaxMarkers * pass.sequence_count);
        RC_ASSERT(pass.seq_start.size() == pass.sequence_count);

        if (p + 1 < passes.size()) {
            const std::size_t next_first = pass.first_sequence + pass.sequence_count;
            RC_ASSERT(pass.tokens.size() + sequences[next_first].token_count >
                      static_cast<std::size_t>(max_len));
        }

        std::size_t pass_offset = 0;
        std::ranges::for_each(
            std::views::iota(std::size_t{0}, pass.sequence_count), [&](std::size_t s) {
                const LayaSequenceSpec& seq = sequences[pass.first_sequence + s];
                RC_ASSERT(pass.seq_start[s] == static_cast<std::int32_t>(pass_offset));
                std::ranges::for_each(
                    std::views::iota(std::size_t{0}, seq.token_count), [&](std::size_t i) {
                        const std::size_t t = pass_offset + i;
                        RC_ASSERT(pass.tokens[t] == tokens[seq.token_offset + i]);
                        RC_ASSERT(pass.positions[t] == static_cast<std::int32_t>(i));
                        RC_ASSERT(pass.seq_id[t] == static_cast<std::int32_t>(s));
                        RC_ASSERT(pass.qtype[t] == std::to_underlying(seq.qtype));
                    });
                std::ranges::for_each(
                    std::views::iota(std::size_t{0}, kLayaMaxMarkers), [&](std::size_t m) {
                        const std::size_t slot = m + kLayaMaxMarkers * s;
                        if (m < seq.marker_count) {
                            RC_ASSERT(pass.marker_mask[slot] == 1);
                            RC_ASSERT(pass.marker_pos[slot] ==
                                      pass.seq_start[s] + markers[seq.marker_offset + m]);
                        } else {
                            RC_ASSERT(pass.marker_mask[slot] == 0);
                            RC_ASSERT(pass.marker_pos[slot] == 0);
                        }
                    });
                pass_offset += seq.token_count;
            });
        RC_ASSERT(pass_offset == pass.tokens.size());
        expected_seq += pass.sequence_count;
    });
    RC_ASSERT(expected_seq == sequences.size());
}

struct TestBatchBuffers {
    std::array<std::int32_t, 2> tokens{1, 2};
    std::array<std::int32_t, 2> positions{0, 1};
    std::array<std::int32_t, 2> seq_id{0, 0};
    std::array<std::int32_t, 2> qtype{0, 0};
    std::array<std::int32_t, kLayaMaxMarkers> marker_pos{};
    std::array<std::int32_t, kLayaMaxMarkers> marker_mask{};
    std::array<std::int32_t, 1> seq_start{0};
    std::array<float, kLayaMaxMarkers> out_logits{};
    std::array<float, 2> out_act_logits{};

    laya_batch make_batch() const noexcept {
        return laya_batch{
            .n_tokens = 2,
            .n_seqs = 1,
            .tokens = tokens.data(),
            .positions = positions.data(),
            .seq_id = seq_id.data(),
            .qtype = qtype.data(),
            .marker_pos = marker_pos.data(),
            .marker_mask = marker_mask.data(),
            .seq_start = seq_start.data(),
        };
    }
};

TEST(LayaBatchValidation, RejectsNullPointersAndOutOfRangePayloadsUnderCore) {
    const skippy::LayaEncodeBounds bounds{
        .n_vocab = 100,
        .n_qtype = 3,
        .n_act = 2,
        .max_len = 8,
    };
    TestBatchBuffers buf;
    const laya_batch valid = buf.make_batch();
    EXPECT_EQ(skippy::laya_validate_c_encode_batch(bounds, valid, true, buf.out_logits.size(), true,
                                                   buf.out_act_logits.size()),
              std::nullopt);
    EXPECT_EQ(skippy::laya_validate_encode_batch_payloads(bounds, valid), std::nullopt);

    struct NullCase {
        void (*mutate)(laya_batch&);
        const char* expected_field;
    };
    const std::array<NullCase, 7> null_cases{{
        {[](laya_batch& b) { b.tokens = nullptr; }, "tokens"},
        {[](laya_batch& b) { b.positions = nullptr; }, "positions"},
        {[](laya_batch& b) { b.seq_id = nullptr; }, "seq_id"},
        {[](laya_batch& b) { b.qtype = nullptr; }, "qtype"},
        {[](laya_batch& b) { b.marker_pos = nullptr; }, "marker_pos"},
        {[](laya_batch& b) { b.marker_mask = nullptr; }, "marker_mask"},
        {[](laya_batch& b) { b.seq_start = nullptr; }, "seq_start"},
    }};
    for (const auto& [mutate, expected_field] : null_cases) {
        laya_batch b = buf.make_batch();
        mutate(b);
        const auto err = skippy::laya_validate_c_encode_batch(
            bounds, b, true, buf.out_logits.size(), true, buf.out_act_logits.size());
        ASSERT_TRUE(err.has_value()) << expected_field;
        EXPECT_NE(err->find(expected_field), std::string_view::npos) << *err;
    }

    const auto over_cap_err = skippy::laya_validate_c_encode_batch(
        skippy::LayaEncodeBounds{
            .n_vocab = 100,
            .n_qtype = 3,
            .n_act = 2,
            .max_len = skippy::kLayaMaxModelLenCap + 1,
        },
        valid, true, buf.out_logits.size(), true, buf.out_act_logits.size());
    ASSERT_TRUE(over_cap_err.has_value());

    struct PayloadCase {
        void (*mutate)(TestBatchBuffers&, laya_batch&);
        const char* expected_text;
    };
    const std::array<PayloadCase, 14> payload_cases{{
        {[](TestBatchBuffers& b, laya_batch&) { b.tokens[1] = -1; }, "tokens"},
        {[](TestBatchBuffers& b, laya_batch&) { b.tokens[1] = 100; }, "tokens"},
        {[](TestBatchBuffers& b, laya_batch&) { b.positions[1] = -1; }, "positions"},
        {[](TestBatchBuffers& b, laya_batch&) { b.positions[1] = 8; }, "positions"},
        {[](TestBatchBuffers& b, laya_batch&) { b.seq_id[1] = -1; }, "seq_id"},
        {[](TestBatchBuffers& b, laya_batch&) { b.seq_id[1] = 1; }, "seq_id"},
        {[](TestBatchBuffers& b, laya_batch&) { b.qtype[1] = -1; }, "qtype"},
        {[](TestBatchBuffers& b, laya_batch&) { b.qtype[1] = 3; }, "qtype"},
        {[](TestBatchBuffers& b, laya_batch&) { b.marker_pos[0] = -1; }, "marker_pos"},
        {[](TestBatchBuffers& b, laya_batch&) { b.marker_pos[0] = 2; }, "marker_pos"},
        {[](TestBatchBuffers& b, laya_batch&) { b.marker_mask[0] = -1; }, "marker_mask"},
        {[](TestBatchBuffers& b, laya_batch&) { b.marker_mask[0] = 2; }, "marker_mask"},
        {[](TestBatchBuffers& b, laya_batch&) { b.seq_start[0] = -1; }, "seq_start"},
        {[](TestBatchBuffers& b, laya_batch&) { b.seq_start[0] = 2; }, "seq_start"},
    }};
    for (const auto& [mutate, expected_text] : payload_cases) {
        TestBatchBuffers local;
        laya_batch b = local.make_batch();
        mutate(local, b);
        const auto err = skippy::laya_validate_encode_batch_payloads(bounds, b);
        ASSERT_TRUE(err.has_value()) << expected_text;
        EXPECT_NE(err->find(expected_text), std::string_view::npos) << *err;
    }
}

#ifdef SKIPPY_HAS_LAYA
skippy::laya_detail::LayaValidationContextPtr make_test_laya_context() {
    skippy::laya_detail::laya_hparams hp{};
    hp.n_embd = 64;
    hp.n_layer = 1;
    hp.n_head = 4;
    hp.n_embd_head = 16;
    hp.n_ff = 128;
    hp.n_vocab = 100;
    hp.n_qtype = 3;
    hp.max_len = 8;
    hp.head_max_len = 4;
    hp.n_act = 2;
    hp.n_head_layers = 1;
    return skippy::laya_detail::laya_make_validation_context(hp);
}

TEST(LayaCEncode, RejectsNullInteriorBatchPointersWithoutCrashing) {
    const auto ctx = make_test_laya_context();
    ASSERT_NE(ctx, nullptr);

    TestBatchBuffers buf;

    struct MutatorCase {
        void (*mutate)(laya_batch&);
        const char* expected_field;
    };
    const std::array<MutatorCase, 7> null_field_mutators{{
        {[](laya_batch& b) { b.tokens = nullptr; }, "tokens"},
        {[](laya_batch& b) { b.positions = nullptr; }, "positions"},
        {[](laya_batch& b) { b.seq_id = nullptr; }, "seq_id"},
        {[](laya_batch& b) { b.qtype = nullptr; }, "qtype"},
        {[](laya_batch& b) { b.marker_pos = nullptr; }, "marker_pos"},
        {[](laya_batch& b) { b.marker_mask = nullptr; }, "marker_mask"},
        {[](laya_batch& b) { b.seq_start = nullptr; }, "seq_start"},
    }};

    for (const auto& [mutate, expected_field] : null_field_mutators) {
        laya_batch batch = buf.make_batch();
        mutate(batch);
        std::array<char, 128> err{};
        EXPECT_EQ(laya_c_encode(ctx.get(), &batch, buf.out_logits.data(), buf.out_logits.size(),
                                buf.out_act_logits.data(), buf.out_act_logits.size(), err.data(),
                                err.size()),
                  -1)
            << expected_field;
        EXPECT_NE(std::string_view{err.data()}.find(expected_field), std::string_view::npos)
            << err.data();
    }

    {
        const laya_batch batch = buf.make_batch();
        std::array<char, 128> err{};
        EXPECT_EQ(laya_c_encode(ctx.get(), &batch, nullptr, buf.out_logits.size(),
                                buf.out_act_logits.data(), buf.out_act_logits.size(), err.data(),
                                err.size()),
                  -1);
        EXPECT_NE(std::string_view{err.data()}.find("out_logits"), std::string_view::npos)
            << err.data();
    }

    {
        const laya_batch batch = buf.make_batch();
        std::array<char, 128> err{};
        EXPECT_EQ(laya_c_encode(ctx.get(), &batch, buf.out_logits.data(), buf.out_logits.size(),
                                nullptr, buf.out_act_logits.size(), err.data(), err.size()),
                  -1);
        EXPECT_NE(std::string_view{err.data()}.find("out_act_logits"), std::string_view::npos)
            << err.data();
    }

    {
        const laya_batch batch = buf.make_batch();
        std::array<char, 128> err{};
        EXPECT_EQ(laya_c_encode(nullptr, &batch, buf.out_logits.data(), buf.out_logits.size(),
                                buf.out_act_logits.data(), buf.out_act_logits.size(), err.data(),
                                err.size()),
                  -1);
        EXPECT_NE(std::string_view{err.data()}.find("context"), std::string_view::npos)
            << err.data();
    }

    {
        std::array<char, 128> err{};
        EXPECT_EQ(laya_c_encode(ctx.get(), nullptr, buf.out_logits.data(), buf.out_logits.size(),
                                buf.out_act_logits.data(), buf.out_act_logits.size(), err.data(),
                                err.size()),
                  -1);
        EXPECT_NE(std::string_view{err.data()}.find("batch"), std::string_view::npos) << err.data();
    }
}

TEST(LayaCEncode, RejectsOutOfRangeBatchPayloads) {
    const auto ctx = make_test_laya_context();
    ASSERT_NE(ctx, nullptr);

    struct PayloadCase {
        void (*mutate)(TestBatchBuffers&, laya_batch&);
        const char* expected_text;
    };
    const std::array<PayloadCase, 17> cases{{
        {[](TestBatchBuffers&, laya_batch& b) { b.n_tokens = 0; }, "n_tokens"},
        {[](TestBatchBuffers&, laya_batch& b) { b.n_tokens = 9; }, "max_len"},
        {[](TestBatchBuffers&, laya_batch& b) { b.n_seqs = 0; }, "n_seqs"},
        {[](TestBatchBuffers& buf, laya_batch&) { buf.tokens[1] = -1; }, "tokens"},
        {[](TestBatchBuffers& buf, laya_batch&) { buf.tokens[1] = 100; }, "tokens"},
        {[](TestBatchBuffers& buf, laya_batch&) { buf.positions[1] = -1; }, "positions"},
        {[](TestBatchBuffers& buf, laya_batch&) { buf.positions[1] = 8; }, "positions"},
        {[](TestBatchBuffers& buf, laya_batch&) { buf.seq_id[1] = -1; }, "seq_id"},
        {[](TestBatchBuffers& buf, laya_batch&) { buf.seq_id[1] = 1; }, "seq_id"},
        {[](TestBatchBuffers& buf, laya_batch&) { buf.qtype[1] = -1; }, "qtype"},
        {[](TestBatchBuffers& buf, laya_batch&) { buf.qtype[1] = 3; }, "qtype"},
        {[](TestBatchBuffers& buf, laya_batch&) { buf.marker_pos[0] = -1; }, "marker_pos"},
        {[](TestBatchBuffers& buf, laya_batch&) { buf.marker_pos[0] = 2; }, "marker_pos"},
        {[](TestBatchBuffers& buf, laya_batch&) { buf.marker_mask[0] = -1; }, "marker_mask"},
        {[](TestBatchBuffers& buf, laya_batch&) { buf.marker_mask[0] = 2; }, "marker_mask"},
        {[](TestBatchBuffers& buf, laya_batch&) { buf.seq_start[0] = -1; }, "seq_start"},
        {[](TestBatchBuffers& buf, laya_batch&) { buf.seq_start[0] = 2; }, "seq_start"},
    }};

    for (const auto& [mutate, expected_text] : cases) {
        TestBatchBuffers buf;
        laya_batch batch = buf.make_batch();
        mutate(buf, batch);
        std::array<char, 128> err{};
        EXPECT_EQ(laya_c_encode(ctx.get(), &batch, buf.out_logits.data(), buf.out_logits.size(),
                                buf.out_act_logits.data(), buf.out_act_logits.size(), err.data(),
                                err.size()),
                  -1)
            << expected_text;
        EXPECT_NE(std::string_view{err.data()}.find(expected_text), std::string_view::npos)
            << err.data();
    }

    {
        TestBatchBuffers buf;
        const laya_batch batch = buf.make_batch();
        std::array<char, 128> err{};
        EXPECT_EQ(laya_c_encode(ctx.get(), &batch, buf.out_logits.data(), kLayaMaxMarkers - 1,
                                buf.out_act_logits.data(), buf.out_act_logits.size(), err.data(),
                                err.size()),
                  -1);
        EXPECT_NE(std::string_view{err.data()}.find("too small"), std::string_view::npos)
            << err.data();
    }
    {
        TestBatchBuffers buf;
        const laya_batch batch = buf.make_batch();
        std::array<char, 128> err{};
        EXPECT_EQ(laya_c_encode(ctx.get(), &batch, buf.out_logits.data(), buf.out_logits.size(),
                                buf.out_act_logits.data(), 1, err.data(), err.size()),
                  -1);
        EXPECT_NE(std::string_view{err.data()}.find("too small"), std::string_view::npos)
            << err.data();
    }
}

class MiniGgufBuilder {
public:
    void add_str(std::string_view key, std::string_view val) {
        ++kv_count_;
        write_str(key);
        write_u32(8U); // GGUF_TYPE_STRING
        write_str(val);
    }

    void add_u32(std::string_view key, std::uint32_t val) {
        ++kv_count_;
        write_str(key);
        write_u32(4U); // GGUF_TYPE_UINT32
        write_u32(val);
    }

    void add_i8_array(std::string_view key, std::span<const std::int8_t> vals) {
        ++kv_count_;
        write_str(key);
        write_u32(9U); // GGUF_TYPE_ARRAY
        write_u32(1U); // GGUF_TYPE_INT8
        write_u64(vals.size());
        for (const std::int8_t v : vals) {
            body_.push_back(static_cast<char>(v));
        }
    }

    void add_u32_array(std::string_view key, std::span<const std::uint32_t> vals) {
        ++kv_count_;
        write_str(key);
        write_u32(9U); // GGUF_TYPE_ARRAY
        write_u32(4U); // GGUF_TYPE_UINT32
        write_u64(vals.size());
        for (const std::uint32_t v : vals) {
            write_u32(v);
        }
    }

    void write_to(const std::filesystem::path& path) const {
        std::ofstream out(path, std::ios::binary | std::ios::trunc);
        ASSERT_TRUE(out.is_open()) << path;
        std::string hdr;
        hdr.append("GGUF", 4);
        append_u32(hdr, 3U);
        append_u64(hdr, 0U);
        append_u64(hdr, kv_count_);
        out.write(hdr.data(), static_cast<std::streamsize>(hdr.size()));
        out.write(body_.data(), static_cast<std::streamsize>(body_.size()));
        ASSERT_TRUE(out.good());
    }

private:
    static void append_u32(std::string& dst, std::uint32_t v) {
        for (int shift = 0; shift < 32; shift += 8) {
            dst.push_back(static_cast<char>((v >> shift) & 0xFFU));
        }
    }

    static void append_u64(std::string& dst, std::uint64_t v) {
        for (int shift = 0; shift < 64; shift += 8) {
            dst.push_back(static_cast<char>((v >> shift) & 0xFFU));
        }
    }

    void write_u32(std::uint32_t v) { append_u32(body_, v); }
    void write_u64(std::uint64_t v) { append_u64(body_, v); }
    void write_str(std::string_view s) {
        write_u64(s.size());
        body_.append(s.data(), s.size());
    }

    std::uint64_t kv_count_ = 0;
    std::string body_;
};

void add_base_laya_hparams(MiniGgufBuilder& b, std::uint32_t max_len = 32,
                           std::uint32_t marker_id = 0) {
    b.add_str("general.architecture", "laya");
    b.add_u32("laya.embedding_length", 8);
    b.add_u32("laya.block_count", 1);
    b.add_u32("laya.attention.head_count", 2);
    b.add_u32("laya.feed_forward_length", 16);
    b.add_u32("laya.vocab_size", 16);
    b.add_u32("laya.n_qtype", 3);
    b.add_u32("laya.marker_token_id", marker_id);
    b.add_u32("laya.max_len", max_len);
    b.add_u32("laya.head_max_len", std::min<std::uint32_t>(max_len, 16));
    b.add_u32("laya.act_classes", 2);
}

TEST(LayaHostileGguf, RejectsWrongArrayTypesOutOfRangeTokensAndOversizedMaxLen) {
    const auto tmp_dir = std::filesystem::temp_directory_path();
    const auto expect_rejected = [&](const MiniGgufBuilder& builder, const char* name,
                                     std::string_view expected_substr) {
        const auto path = tmp_dir / (std::string("skippy_laya_hostile_") + name + ".gguf");
        builder.write_to(path);
        struct laya_model* model = nullptr;
        std::array<char, 256> err{};
        const int32_t rc =
            laya_c_model_load_from_file(path.c_str(), "CPU", &model, err.data(), err.size());
        std::error_code ec;
        std::filesystem::remove(path, ec);
        EXPECT_EQ(rc, -1) << name;
        EXPECT_EQ(model, nullptr) << name;
        EXPECT_NE(std::string_view{err.data()}.find(expected_substr), std::string_view::npos)
            << name << ": " << err.data();
    };

    {
        MiniGgufBuilder b;
        add_base_laya_hparams(b);
        const std::array<std::int8_t, 3> bad_temp{1, 2, 3};
        b.add_i8_array("laya.temperature", bad_temp);
        expect_rejected(b, "temp_i8_array", "invalid GGUF array element type");
    }
    {
        MiniGgufBuilder b;
        add_base_laya_hparams(b);
        const std::array<std::uint32_t, 2> bad_tokens{1, 2};
        b.add_u32_array("tokenizer.ggml.tokens", bad_tokens);
        expect_rejected(b, "tokens_u32_array", "invalid GGUF array element type");
    }
    {
        MiniGgufBuilder b;
        add_base_laya_hparams(b, static_cast<std::uint32_t>(skippy::kLayaMaxModelLenCap) + 1U);
        expect_rejected(b, "max_len_cap", "max_len exceeds domain cap");
    }
    {
        MiniGgufBuilder b;
        add_base_laya_hparams(b, 32, 16);
        expect_rejected(b, "marker_id_oob", "laya.marker_token_id");
    }
    {
        MiniGgufBuilder b;
        add_base_laya_hparams(b);
        b.add_u32("tokenizer.ggml.bos_token_id", 16);
        expect_rejected(b, "bos_id_oob", "tokenizer.ggml.bos_token_id");
    }
}
#endif

} // namespace
