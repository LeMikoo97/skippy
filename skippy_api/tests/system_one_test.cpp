#include "system_one.h"

#include <gmock/gmock.h>
#include <gtest/gtest.h>

#include <rapidcheck.h>
#include <rapidcheck/gtest.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <numeric>
#include <ranges>
#include <span>
#include <type_traits>
#include <utility>
#include <vector>

namespace {

using skippy::score_system_one_slot_logits;
using skippy::SystemOneErrorCode;
using skippy::SystemOneReadPlan;
using skippy::SystemOneSlot;
using skippy::Token;
using ::testing::ElementsAre;
using ::testing::FloatNear;

static_assert(!std::is_default_constructible_v<SystemOneReadPlan>);
static_assert(!std::is_copy_constructible_v<SystemOneReadPlan>);
static_assert(std::is_nothrow_move_constructible_v<SystemOneReadPlan>);
static_assert(std::is_nothrow_move_assignable_v<SystemOneReadPlan>);
static_assert(std::is_nothrow_destructible_v<SystemOneReadPlan>);
static_assert(std::is_trivially_copyable_v<SystemOneSlot>);

template <typename T>
concept ActivePositionsOfLvalue = requires(const T& plan) { plan.active_canvas_positions(); };
template <typename T>
concept ActivePositionsOfTemporary =
    requires(T plan) { std::move(plan).active_canvas_positions(); };
template <typename T>
concept SlotsOfLvalue = requires(const T& plan) { plan.slots(); };
template <typename T>
concept SlotsOfTemporary = requires(T plan) { std::move(plan).slots(); };

static_assert(ActivePositionsOfLvalue<SystemOneReadPlan>);
static_assert(!ActivePositionsOfTemporary<SystemOneReadPlan>);
static_assert(SlotsOfLvalue<SystemOneReadPlan>);
static_assert(!SlotsOfTemporary<SystemOneReadPlan>);
static_assert(
    std::same_as<decltype(std::declval<const SystemOneReadPlan&>().active_canvas_positions()),
                 std::span<const std::uint8_t>>);
static_assert(std::same_as<decltype(std::declval<const SystemOneReadPlan&>().slots()),
                           std::span<const SystemOneSlot>>);

TEST(SystemOneReadPlan, AcceptsValidMultiSlotPlansAndTracksActiveCanvasPositions) {
    const std::array labels{Token{5}, Token{12}, Token{0}, Token{9}, Token{7}};
    // Out-of-order slot label ranges still partition [0, 5) cleanly.
    const std::array slots{
        SystemOneSlot{.canvas_position = 4, .label_token_offset = 2, .label_token_count = 3},
        SystemOneSlot{.canvas_position = 1, .label_token_offset = 0, .label_token_count = 2},
    };

    auto plan = SystemOneReadPlan::make(6, labels, slots, 16);
    ASSERT_TRUE(plan.has_value());

    EXPECT_EQ(plan->label_count(), 5U);
    EXPECT_THAT(plan->active_canvas_positions(), ElementsAre(0, 1, 0, 0, 1, 0));
    EXPECT_FALSE(plan->is_active_position(0));
    EXPECT_TRUE(plan->is_active_position(1));
    EXPECT_FALSE(plan->is_active_position(2));
    EXPECT_FALSE(plan->is_active_position(3));
    EXPECT_TRUE(plan->is_active_position(4));
    EXPECT_FALSE(plan->is_active_position(5));
    EXPECT_FALSE(plan->is_active_position(6));
    EXPECT_FALSE(plan->is_active_position(std::numeric_limits<std::size_t>::max()));

    ASSERT_EQ(plan->slots().size(), 2U);
    EXPECT_EQ(plan->slots()[0].canvas_position, 4U);
    EXPECT_EQ(plan->slots()[0].label_token_offset, 2U);
    EXPECT_EQ(plan->slots()[0].label_token_count, 3U);
    EXPECT_EQ(plan->slots()[1].canvas_position, 1U);
    EXPECT_EQ(plan->slots()[1].label_token_offset, 0U);
    EXPECT_EQ(plan->slots()[1].label_token_count, 2U);

    // Moving transfers ownership and leaves moved-from state consistent.
    SystemOneReadPlan moved{std::move(*plan)};
    EXPECT_EQ(plan->label_count(), 0U);
    EXPECT_TRUE(plan->slots().empty());
    EXPECT_TRUE(plan->active_canvas_positions().empty());
    EXPECT_FALSE(plan->is_active_position(1));

    EXPECT_EQ(moved.label_count(), 5U);
    EXPECT_THAT(moved.active_canvas_positions(), ElementsAre(0, 1, 0, 0, 1, 0));
    EXPECT_EQ(moved.slots().size(), 2U);
}

TEST(SystemOneReadPlan, RejectsInvalidInputsAndBoundaryViolations) {
    struct InvalidCase {
        const char* name;
        std::size_t canvas_token_count;
        std::vector<Token> labels;
        std::vector<SystemOneSlot> slots;
        std::int32_t n_vocab;
    };

    constexpr auto kSizeMax = std::numeric_limits<std::size_t>::max();
    const std::array cases{
        InvalidCase{
            .name = "zero_canvas",
            .canvas_token_count = 0,
            .labels = {Token{0}},
            .slots = {{.canvas_position = 0, .label_token_offset = 0, .label_token_count = 1}},
            .n_vocab = 4,
        },
        InvalidCase{
            .name = "empty_labels",
            .canvas_token_count = 2,
            .labels = {},
            .slots = {{.canvas_position = 0, .label_token_offset = 0, .label_token_count = 1}},
            .n_vocab = 4,
        },
        InvalidCase{
            .name = "empty_slots",
            .canvas_token_count = 2,
            .labels = {Token{0}},
            .slots = {},
            .n_vocab = 4,
        },
        InvalidCase{
            .name = "non_positive_vocab_zero",
            .canvas_token_count = 2,
            .labels = {Token{0}},
            .slots = {{.canvas_position = 0, .label_token_offset = 0, .label_token_count = 1}},
            .n_vocab = 0,
        },
        InvalidCase{
            .name = "non_positive_vocab_negative",
            .canvas_token_count = 2,
            .labels = {Token{0}},
            .slots = {{.canvas_position = 0, .label_token_offset = 0, .label_token_count = 1}},
            .n_vocab = -1,
        },
        InvalidCase{
            .name = "duplicate_canvas_position",
            .canvas_token_count = 4,
            .labels = {Token{0}, Token{1}},
            .slots =
                {
                    {.canvas_position = 2, .label_token_offset = 0, .label_token_count = 1},
                    {.canvas_position = 2, .label_token_offset = 1, .label_token_count = 1},
                },
            .n_vocab = 4,
        },
        InvalidCase{
            .name = "canvas_position_equal_count",
            .canvas_token_count = 3,
            .labels = {Token{0}},
            .slots = {{.canvas_position = 3, .label_token_offset = 0, .label_token_count = 1}},
            .n_vocab = 4,
        },
        InvalidCase{
            .name = "canvas_position_way_out_of_range",
            .canvas_token_count = 3,
            .labels = {Token{0}},
            .slots = {{.canvas_position = std::numeric_limits<std::uint32_t>::max(),
                       .label_token_offset = 0,
                       .label_token_count = 1}},
            .n_vocab = 4,
        },
        InvalidCase{
            .name = "zero_label_count_slot",
            .canvas_token_count = 3,
            .labels = {Token{0}},
            .slots =
                {
                    {.canvas_position = 0, .label_token_offset = 0, .label_token_count = 1},
                    {.canvas_position = 1, .label_token_offset = 1, .label_token_count = 0},
                },
            .n_vocab = 4,
        },
        InvalidCase{
            .name = "offset_past_end",
            .canvas_token_count = 3,
            .labels = {Token{0}, Token{1}},
            .slots = {{.canvas_position = 0, .label_token_offset = 3, .label_token_count = 1}},
            .n_vocab = 4,
        },
        InvalidCase{
            .name = "offset_plus_count_overflow_size_max_offset",
            .canvas_token_count = 3,
            .labels = {Token{0}, Token{1}},
            .slots = {{.canvas_position = 0,
                       .label_token_offset = kSizeMax,
                       .label_token_count = 1}},
            .n_vocab = 4,
        },
        InvalidCase{
            .name = "offset_plus_count_overflow_wrap_around",
            .canvas_token_count = 3,
            .labels = {Token{0}, Token{1}},
            .slots = {{.canvas_position = 0,
                       .label_token_offset = kSizeMax - 1U,
                       .label_token_count = 3U}},
            .n_vocab = 4,
        },
        InvalidCase{
            .name = "offset_plus_count_overflow_size_max_count",
            .canvas_token_count = 3,
            .labels = {Token{0}, Token{1}},
            .slots = {{.canvas_position = 0,
                       .label_token_offset = 1U,
                       .label_token_count = kSizeMax}},
            .n_vocab = 4,
        },
        InvalidCase{
            .name = "overlapping_ranges_partial",
            .canvas_token_count = 4,
            .labels = {Token{0}, Token{1}, Token{2}},
            .slots =
                {
                    {.canvas_position = 0, .label_token_offset = 0, .label_token_count = 2},
                    {.canvas_position = 1, .label_token_offset = 1, .label_token_count = 2},
                },
            .n_vocab = 4,
        },
        InvalidCase{
            .name = "overlapping_ranges_identical",
            .canvas_token_count = 4,
            .labels = {Token{0}, Token{1}},
            .slots =
                {
                    {.canvas_position = 0, .label_token_offset = 0, .label_token_count = 2},
                    {.canvas_position = 1, .label_token_offset = 0, .label_token_count = 2},
                },
            .n_vocab = 4,
        },
        InvalidCase{
            .name = "gap_at_start",
            .canvas_token_count = 4,
            .labels = {Token{0}, Token{1}, Token{2}},
            .slots = {{.canvas_position = 0, .label_token_offset = 1, .label_token_count = 2}},
            .n_vocab = 4,
        },
        InvalidCase{
            .name = "gap_in_middle",
            .canvas_token_count = 4,
            .labels = {Token{0}, Token{1}, Token{2}, Token{3}},
            .slots =
                {
                    {.canvas_position = 0, .label_token_offset = 0, .label_token_count = 1},
                    {.canvas_position = 1, .label_token_offset = 2, .label_token_count = 2},
                },
            .n_vocab = 4,
        },
        InvalidCase{
            .name = "gap_at_end",
            .canvas_token_count = 4,
            .labels = {Token{0}, Token{1}, Token{2}},
            .slots = {{.canvas_position = 0, .label_token_offset = 0, .label_token_count = 2}},
            .n_vocab = 4,
        },
        InvalidCase{
            .name = "negative_label_token",
            .canvas_token_count = 2,
            .labels = {Token{0}, Token{-1}},
            .slots = {{.canvas_position = 0, .label_token_offset = 0, .label_token_count = 2}},
            .n_vocab = 4,
        },
        InvalidCase{
            .name = "min_i32_label_token",
            .canvas_token_count = 2,
            .labels = {Token{std::numeric_limits<std::int32_t>::min()}},
            .slots = {{.canvas_position = 0, .label_token_offset = 0, .label_token_count = 1}},
            .n_vocab = 4,
        },
        InvalidCase{
            .name = "label_token_equal_vocab",
            .canvas_token_count = 2,
            .labels = {Token{0}, Token{4}},
            .slots = {{.canvas_position = 0, .label_token_offset = 0, .label_token_count = 2}},
            .n_vocab = 4,
        },
        InvalidCase{
            .name = "label_token_above_vocab",
            .canvas_token_count = 2,
            .labels = {Token{std::numeric_limits<std::int32_t>::max()}},
            .slots = {{.canvas_position = 0, .label_token_offset = 0, .label_token_count = 1}},
            .n_vocab = 4,
        },
    };

    for (const InvalidCase& tc : cases) {
        const auto result =
            SystemOneReadPlan::make(tc.canvas_token_count, tc.labels, tc.slots, tc.n_vocab);
        ASSERT_FALSE(result.has_value()) << tc.name;
        EXPECT_EQ(result.error().code, SystemOneErrorCode::InvalidArgument) << tc.name;
        EXPECT_FALSE(result.error().message.empty()) << tc.name;
    }
}

TEST(SystemOneScoreLogits, ComputesNormalizedProbabilitiesAndHandlesMaskedEntries) {
    constexpr float kNegInf = -std::numeric_limits<float>::infinity();
    constexpr float kNaN = std::numeric_limits<float>::quiet_NaN();
    const std::array logits{1.0F, 3.0F, 1.0F, kNegInf, kNaN};
    const std::array labels{Token{2}, Token{1}, Token{0}, Token{3}};
    std::array<float, 5> output{-9.0F, -9.0F, -9.0F, -9.0F, -9.0F};

    const auto result = score_system_one_slot_logits(logits, labels, output);
    ASSERT_TRUE(result.has_value());

    const double e0 = std::exp(1.0 - 3.0);
    const double e1 = 1.0;
    const double denom = (2.0 * e0) + e1;
    EXPECT_THAT(output[0], FloatNear(static_cast<float>(e0 / denom), 1e-6F));
    EXPECT_THAT(output[1], FloatNear(static_cast<float>(e1 / denom), 1e-6F));
    EXPECT_THAT(output[2], FloatNear(static_cast<float>(e0 / denom), 1e-6F));
    EXPECT_EQ(output[3], 0.0F);
    // Trailing capacity beyond slot_labels.size() stays untouched.
    EXPECT_EQ(output[4], -9.0F);

    const double sum = static_cast<double>(output[0]) + static_cast<double>(output[1]) +
                       static_cast<double>(output[2]) + static_cast<double>(output[3]);
    EXPECT_NEAR(sum, 1.0, 1e-6);
}

TEST(SystemOneScoreLogits, RejectsInvalidInputsAndNonFiniteLogitsWithoutPublishingPartialOutput) {
    constexpr float kNegInf = -std::numeric_limits<float>::infinity();
    constexpr float kPosInf = std::numeric_limits<float>::infinity();
    constexpr float kNaN = std::numeric_limits<float>::quiet_NaN();
    constexpr float kSentinel = -42.5F;

    struct RejectionCase {
        const char* name;
        std::vector<float> logits;
        std::vector<Token> labels;
        std::size_t out_size;
        SystemOneErrorCode expected_code;
    };

    const std::array cases{
        RejectionCase{
            .name = "empty_logits",
            .logits = {},
            .labels = {Token{0}},
            .out_size = 1,
            .expected_code = SystemOneErrorCode::InvalidArgument,
        },
        RejectionCase{
            .name = "empty_labels",
            .logits = {1.0F},
            .labels = {},
            .out_size = 1,
            .expected_code = SystemOneErrorCode::InvalidArgument,
        },
        RejectionCase{
            .name = "buffer_too_small_empty",
            .logits = {1.0F, 2.0F},
            .labels = {Token{0}, Token{1}},
            .out_size = 0,
            .expected_code = SystemOneErrorCode::BufferTooSmall,
        },
        RejectionCase{
            .name = "buffer_too_small_short",
            .logits = {1.0F, 2.0F, 3.0F},
            .labels = {Token{0}, Token{1}, Token{2}},
            .out_size = 2,
            .expected_code = SystemOneErrorCode::BufferTooSmall,
        },
        RejectionCase{
            .name = "negative_token",
            .logits = {1.0F, 2.0F},
            .labels = {Token{0}, Token{-1}},
            .out_size = 2,
            .expected_code = SystemOneErrorCode::InvalidArgument,
        },
        RejectionCase{
            .name = "token_equal_logits_size",
            .logits = {1.0F, 2.0F},
            .labels = {Token{0}, Token{2}},
            .out_size = 2,
            .expected_code = SystemOneErrorCode::InvalidArgument,
        },
        RejectionCase{
            .name = "all_negative_infinity",
            .logits = {kNegInf, kNegInf, 1.0F},
            .labels = {Token{0}, Token{1}},
            .out_size = 2,
            .expected_code = SystemOneErrorCode::RuntimeError,
        },
        RejectionCase{
            .name = "contains_positive_infinity",
            .logits = {1.0F, kPosInf},
            .labels = {Token{0}, Token{1}},
            .out_size = 2,
            .expected_code = SystemOneErrorCode::RuntimeError,
        },
        RejectionCase{
            .name = "contains_nan_first",
            .logits = {kNaN, 1.0F},
            .labels = {Token{0}, Token{1}},
            .out_size = 2,
            .expected_code = SystemOneErrorCode::RuntimeError,
        },
        RejectionCase{
            .name = "contains_nan_after_finite",
            .logits = {1.0F, kNaN},
            .labels = {Token{0}, Token{1}},
            .out_size = 2,
            .expected_code = SystemOneErrorCode::RuntimeError,
        },
    };

    for (const RejectionCase& tc : cases) {
        std::vector<float> output(tc.out_size, kSentinel);
        const auto result = score_system_one_slot_logits(tc.logits, tc.labels, output);
        ASSERT_FALSE(result.has_value()) << tc.name;
        EXPECT_EQ(result.error().code, tc.expected_code) << tc.name;
        EXPECT_FALSE(result.error().message.empty()) << tc.name;
        EXPECT_TRUE(std::ranges::all_of(output, [&](float value) { return value == kSentinel; }))
            << tc.name;
    }
}

RC_GTEST_PROP(SystemOneReadPlan, AcceptsArbitraryPartitionOverUniqueCanvasPositions, ()) {
    const auto canvas_count = *rc::gen::inRange<std::size_t>(1, 64);
    const auto slot_count = *rc::gen::inRange<std::size_t>(1, canvas_count + 1);
    const auto n_vocab = *rc::gen::inRange<std::int32_t>(1, 1000);

    std::vector<std::uint32_t> canvas_pool(canvas_count);
    std::iota(canvas_pool.begin(), canvas_pool.end(), std::uint32_t{0});
    std::vector<std::uint32_t> chosen_positions;
    chosen_positions.reserve(slot_count);
    for (const std::size_t idx : std::views::iota(std::size_t{0}, slot_count)) {
        const auto pick = *rc::gen::inRange<std::size_t>(idx, canvas_count);
        std::swap(canvas_pool[idx], canvas_pool[pick]);
        chosen_positions.push_back(canvas_pool[idx]);
    }

    std::vector<SystemOneSlot> slots;
    slots.reserve(slot_count);
    std::size_t total_labels = 0;
    for (const std::uint32_t pos : chosen_positions) {
        const auto count = *rc::gen::inRange<std::size_t>(1, 8);
        slots.push_back(SystemOneSlot{
            .canvas_position = pos,
            .label_token_offset = total_labels,
            .label_token_count = count,
        });
        total_labels += count;
    }

    // Shuffle slot order so partitioning is verified regardless of slot ordering.
    for (const std::size_t idx : std::views::iota(std::size_t{0}, slot_count)) {
        const auto pick = *rc::gen::inRange<std::size_t>(idx, slot_count);
        std::swap(slots[idx], slots[pick]);
    }

    std::vector<Token> labels;
    labels.reserve(total_labels);
    for ([[maybe_unused]] const std::size_t idx : std::views::iota(std::size_t{0}, total_labels)) {
        labels.push_back(Token{*rc::gen::inRange<std::int32_t>(0, n_vocab)});
    }

    const auto plan = SystemOneReadPlan::make(canvas_count, labels, slots, n_vocab);
    RC_ASSERT(plan.has_value());
    RC_ASSERT(plan->label_count() == total_labels);
    RC_ASSERT(plan->active_canvas_positions().size() == canvas_count);
    RC_ASSERT(plan->slots().size() == slot_count);
    RC_ASSERT(std::cmp_equal(std::ranges::count(plan->active_canvas_positions(), std::uint8_t{1}),
                             slot_count));
    for (const std::size_t pos : std::views::iota(std::size_t{0}, canvas_count)) {
        const bool expected = std::ranges::find(chosen_positions, pos) != chosen_positions.end();
        RC_ASSERT(plan->is_active_position(pos) == expected);
    }
    RC_ASSERT(!plan->is_active_position(canvas_count));
}

RC_GTEST_PROP(SystemOneScoreLogits, ProbabilitiesSumToOneAndAreShiftInvariant, ()) {
    const auto vocab_size = *rc::gen::inRange<std::size_t>(1, 32);
    const auto label_count = *rc::gen::inRange<std::size_t>(1, 16);
    const auto shift_tenths = *rc::gen::inRange<std::int32_t>(-1000, 1001);
    const float shift = static_cast<float>(shift_tenths) * 0.1F;

    std::vector<float> logits;
    std::vector<float> shifted_logits;
    logits.reserve(vocab_size);
    shifted_logits.reserve(vocab_size);
    for ([[maybe_unused]] const std::size_t idx : std::views::iota(std::size_t{0}, vocab_size)) {
        const auto value_tenths = *rc::gen::inRange<std::int32_t>(-400, 401);
        const float value = static_cast<float>(value_tenths) * 0.1F;
        logits.push_back(value);
        shifted_logits.push_back(value + shift);
    }

    std::vector<Token> labels;
    labels.reserve(label_count);
    for ([[maybe_unused]] const std::size_t idx : std::views::iota(std::size_t{0}, label_count)) {
        labels.push_back(
            Token{*rc::gen::inRange<std::int32_t>(0, static_cast<std::int32_t>(vocab_size))});
    }

    std::vector<float> probs(label_count, 0.0F);
    std::vector<float> shifted_probs(label_count, 0.0F);
    RC_ASSERT(score_system_one_slot_logits(logits, labels, probs).has_value());
    RC_ASSERT(score_system_one_slot_logits(shifted_logits, labels, shifted_probs).has_value());

    double sum = 0.0;
    for (const std::size_t i : std::views::iota(std::size_t{0}, label_count)) {
        RC_ASSERT(std::isfinite(probs[i]));
        RC_ASSERT(probs[i] >= 0.0F);
        RC_ASSERT(probs[i] <= 1.0F);
        RC_ASSERT(std::abs(probs[i] - shifted_probs[i]) < 1e-5F);
        sum += static_cast<double>(probs[i]);
    }
    RC_ASSERT(std::abs(sum - 1.0) < 1e-5);
}

} // namespace
