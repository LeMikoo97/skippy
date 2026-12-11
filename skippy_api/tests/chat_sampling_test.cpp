#include "chat_sampling.h"

#include <gtest/gtest.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <span>
#include <string>
#include <type_traits>
#include <vector>

namespace {

using skippy::BackendAttachEligibility;
using skippy::BackendSamplerState;
using skippy::BackendSamplerStatus;
using skippy::ChatSamplingError;
using skippy::ChatSamplingMetadataSpec;
using skippy::GrammarTriggerKind;
using skippy::GrammarTriggerSpec;
using skippy::LogitBias;
using skippy::MirostatMode;
using skippy::PromptGeneratedBoundary;
using skippy::ReasoningBudget;
using skippy::SamplerHistoryCursor;
using skippy::SamplerKind;
using skippy::SamplingPolicy;
using skippy::Token;

// ---- T12 Negative Compilation Pins ------------------------------------------

static_assert(!std::is_default_constructible_v<ReasoningBudget>);
static_assert(!std::is_constructible_v<ReasoningBudget, std::int32_t>);
static_assert(std::is_trivially_copyable_v<ReasoningBudget>);

static_assert(!std::is_default_constructible_v<PromptGeneratedBoundary>);
static_assert(!std::is_constructible_v<PromptGeneratedBoundary, std::uint64_t>);
static_assert(std::is_trivially_copyable_v<PromptGeneratedBoundary>);

static_assert(std::is_trivially_copyable_v<BackendAttachEligibility>);
static_assert(std::is_trivially_copyable_v<BackendSamplerState>);
static_assert(std::is_trivially_copyable_v<SamplerHistoryCursor>);

// ---- Constexpr Enum & Strong Type Pins --------------------------------------

static_assert(skippy::parse_grammar_trigger_kind(0) == GrammarTriggerKind::Token);
static_assert(skippy::parse_grammar_trigger_kind(1) == GrammarTriggerKind::Word);
static_assert(skippy::parse_grammar_trigger_kind(2) == GrammarTriggerKind::Pattern);
static_assert(skippy::parse_grammar_trigger_kind(3) == GrammarTriggerKind::PatternFull);
static_assert(skippy::parse_grammar_trigger_kind(-1) ==
              std::unexpected(ChatSamplingError::UnknownGrammarTriggerKind));
static_assert(skippy::parse_grammar_trigger_kind(4) ==
              std::unexpected(ChatSamplingError::UnknownGrammarTriggerKind));

static_assert(ReasoningBudget::disabled().raw_tokens() == -1);
static_assert(!ReasoningBudget::disabled().is_enforced());
static_assert(ReasoningBudget::close_immediately().raw_tokens() == 0);
static_assert(ReasoningBudget::close_immediately().is_enforced());
static_assert(!ReasoningBudget::finite(0).has_value());
static_assert(!ReasoningBudget::finite(-5).has_value());
static_assert(ReasoningBudget::finite(64).has_value());
static_assert(ReasoningBudget::finite(64)->raw_tokens() == 64);
static_assert(ReasoningBudget::from_raw(-99) == ReasoningBudget::disabled());
static_assert(ReasoningBudget::from_raw(0) == ReasoningBudget::close_immediately());
static_assert(ReasoningBudget::from_raw(12) == *ReasoningBudget::finite(12));

static_assert(PromptGeneratedBoundary::zero().get() == 0U);
static_assert(PromptGeneratedBoundary::make(128U).get() == 128U);

TEST(ChatSamplingTest, NormalizesPlanFieldsAndResolvesEffectiveSamplers) {
    SamplingPolicy stochastic{};
    stochastic.flags.enabled = true;
    stochastic.flags.ignore_eos = true;
    stochastic.flags.indexed_draw = true;
    stochastic.seed = 0U;
    stochastic.penalty_last_n = 0;
    stochastic.repeat_penalty = 0.0F;
    stochastic.temperature = 0.75F;
    stochastic.top_p = 0.9F;
    stochastic.mirostat_mode = MirostatMode::V2;
    stochastic.reasoning_budget_tokens = 256;
    stochastic.dry_sequence_breakers = {"\n", ":"};
    stochastic.logit_bias = {LogitBias{.token = Token{5}, .bias = -2.0F}};

    ChatSamplingMetadataSpec metadata{};
    metadata.supports_thinking = true;
    metadata.thinking_start_tag = "<think>";
    metadata.thinking_end_tags = {"", "</think>"};

    const auto plan = skippy::validate_chat_sampling_plan(stochastic, metadata, true);
    ASSERT_TRUE(plan.has_value());
    EXPECT_EQ(plan->seed, skippy::kDefaultSamplingSeed);
    EXPECT_EQ(plan->penalty_last_n, -1);
    EXPECT_FLOAT_EQ(plan->repeat_penalty, 1.0F);
    EXPECT_FLOAT_EQ(plan->temperature, 0.75F);
    EXPECT_EQ(plan->mirostat, MirostatMode::V2);
    EXPECT_TRUE(plan->ignore_eos);
    EXPECT_TRUE(plan->indexed_draw);
    EXPECT_FALSE(plan->greedy_equivalent);
    EXPECT_FALSE(plan->has_grammar);
    EXPECT_TRUE(plan->has_reasoning_budget);
    EXPECT_FALSE(plan->grammar_lazy);
    EXPECT_EQ(plan->reasoning_budget, *ReasoningBudget::finite(256));
    EXPECT_EQ(plan->dry_sequence_breakers, stochastic.dry_sequence_breakers);
    ASSERT_EQ(plan->logit_bias.size(), 1U);
    EXPECT_EQ(plan->logit_bias.front().token, Token{5});

    const auto expected_samplers = skippy::resolve_effective_samplers(stochastic);
    ASSERT_TRUE(expected_samplers.has_value());
    EXPECT_EQ(plan->effective_samplers, *expected_samplers);

    // Non-zero normalized fields are preserved verbatim.
    stochastic.seed = 42U;
    stochastic.penalty_last_n = 32;
    stochastic.repeat_penalty = 1.25F;
    const auto explicit_plan = skippy::validate_sampling_plan(stochastic);
    ASSERT_TRUE(explicit_plan.has_value());
    EXPECT_EQ(explicit_plan->seed, 42U);
    EXPECT_EQ(explicit_plan->penalty_last_n, 32);
    EXPECT_FLOAT_EQ(explicit_plan->repeat_penalty, 1.25F);
    EXPECT_FALSE(explicit_plan->has_grammar);
    EXPECT_FALSE(explicit_plan->has_reasoning_budget);

    // Disabled or greedy-equivalent policies collapse effective_samplers to {temperature}
    // and temperature to 0.0F, matching sampling_config.cpp:40-48.
    SamplingPolicy enabled_greedy{};
    enabled_greedy.flags.enabled = true;
    enabled_greedy.temperature = 0.0F;
    enabled_greedy.top_p = 0.9F;
    const auto greedy_plan = skippy::validate_sampling_plan(enabled_greedy);
    ASSERT_TRUE(greedy_plan.has_value());
    EXPECT_TRUE(greedy_plan->greedy_equivalent);
    EXPECT_FLOAT_EQ(greedy_plan->temperature, 0.0F);
    EXPECT_EQ(greedy_plan->effective_samplers, std::vector<SamplerKind>{SamplerKind::temperature});

    // Plain disabled sampling strips inactive bias/budget, whereas chat keeps them active.
    SamplingPolicy disabled_with_bias{};
    disabled_with_bias.flags.enabled = false;
    disabled_with_bias.flags.ignore_eos = true;
    disabled_with_bias.temperature = 0.8F;
    disabled_with_bias.reasoning_budget_tokens = 16;
    disabled_with_bias.logit_bias = {LogitBias{.token = Token{3}, .bias = 1.0F}};

    const auto plain_disabled = skippy::validate_sampling_plan(disabled_with_bias);
    ASSERT_TRUE(plain_disabled.has_value());
    EXPECT_FALSE(plain_disabled->ignore_eos);
    EXPECT_TRUE(plain_disabled->logit_bias.empty());
    EXPECT_EQ(plain_disabled->reasoning_budget, ReasoningBudget::disabled());
    EXPECT_FLOAT_EQ(plain_disabled->temperature, 0.0F);
    EXPECT_EQ(plain_disabled->effective_samplers,
              std::vector<SamplerKind>{SamplerKind::temperature});

    ChatSamplingMetadataSpec lazy_only{};
    lazy_only.grammar = R"(root ::= "ok")";
    lazy_only.grammar_lazy = true;
    lazy_only.thinking_start_tag = "<think>";
    lazy_only.thinking_end_tags = {"</think>"};
    lazy_only.triggers = {
        GrammarTriggerSpec{.kind = GrammarTriggerKind::Word, .value = "call", .token = Token{-1}},
    };
    SamplingPolicy lazy_policy{};
    lazy_policy.flags.enabled = true;
    lazy_policy.reasoning_budget_tokens = -1;
    const auto lazy_plan = skippy::validate_chat_sampling_plan(lazy_policy, lazy_only, true);
    ASSERT_TRUE(lazy_plan.has_value());
    EXPECT_TRUE(lazy_plan->has_grammar);
    EXPECT_TRUE(lazy_plan->grammar_lazy);
    EXPECT_TRUE(lazy_plan->has_reasoning_budget);
    EXPECT_EQ(lazy_plan->effective_samplers, std::vector<SamplerKind>{SamplerKind::temperature});
}

TEST(ChatSamplingTest, RejectsInvalidPoliciesAndMetadataCombinations) {
    SamplingPolicy base{};
    base.flags.enabled = true;

    // Grammar + ignore_eos
    {
        SamplingPolicy p = base;
        p.flags.ignore_eos = true;
        ChatSamplingMetadataSpec meta{};
        meta.grammar = R"(root ::= "a")";
        EXPECT_EQ(skippy::validate_chat_sampling_plan(p, meta, true),
                  std::unexpected(ChatSamplingError::GrammarWithIgnoreEos));

        // Even with sampling disabled, chat metadata honors ignore_eos.
        p.flags.enabled = false;
        EXPECT_EQ(skippy::validate_chat_sampling_plan(p, meta, false),
                  std::unexpected(ChatSamplingError::GrammarWithIgnoreEos));
    }

    // Finite / close-immediately reasoning budget without valid tags
    for (const std::int32_t enforced_budget : {0, 1, 64}) {
        SamplingPolicy p = base;
        p.reasoning_budget_tokens = enforced_budget;

        ChatSamplingMetadataSpec missing_start{};
        missing_start.supports_thinking = true;
        missing_start.thinking_end_tags = {"</think>"};
        EXPECT_EQ(skippy::validate_chat_sampling_plan(p, missing_start, true),
                  std::unexpected(ChatSamplingError::FiniteReasoningBudgetWithoutTags));

        ChatSamplingMetadataSpec only_empty_ends{};
        only_empty_ends.supports_thinking = true;
        only_empty_ends.thinking_start_tag = "<think>";
        only_empty_ends.thinking_end_tags = {"", ""};
        EXPECT_EQ(skippy::validate_chat_sampling_plan(p, only_empty_ends, true),
                  std::unexpected(ChatSamplingError::FiniteReasoningBudgetWithoutTags));

        // Allowed when configure_reasoning is false or supports_thinking is false.
        EXPECT_TRUE(skippy::validate_chat_sampling_plan(p, missing_start, false).has_value());
        missing_start.supports_thinking = false;
        EXPECT_TRUE(skippy::validate_chat_sampling_plan(p, missing_start, true).has_value());
    }

    // Unknown mirostat mode
    {
        SamplingPolicy p = base;
        p.mirostat_mode = static_cast<MirostatMode>(9);
        EXPECT_EQ(skippy::validate_sampling_plan(p),
                  std::unexpected(ChatSamplingError::UnknownMirostatMode));
    }

    // Too many samplers & unknown sampler kind
    {
        SamplingPolicy p = base;
        p.samplers.assign(skippy::kMaxSamplers + 1U, SamplerKind::temperature);
        EXPECT_EQ(skippy::validate_sampling_plan(p),
                  std::unexpected(ChatSamplingError::TooManySamplers));

        p.samplers = {static_cast<SamplerKind>(99)};
        EXPECT_EQ(skippy::validate_sampling_plan(p),
                  std::unexpected(ChatSamplingError::UnknownSamplerKind));
    }

    // Too many logit biases
    {
        SamplingPolicy p = base;
        p.logit_bias.assign(skippy::kMaxLogitBias + 1U, LogitBias{.token = Token{1}, .bias = 0.0F});
        EXPECT_EQ(skippy::validate_sampling_plan(p),
                  std::unexpected(ChatSamplingError::TooManyLogitBiases));
    }

    // Too many DRY breakers & overly long DRY breaker
    {
        SamplingPolicy p = base;
        p.dry_sequence_breakers.assign(skippy::kMaxDrySequenceBreakers + 1U, ":");
        EXPECT_EQ(skippy::validate_sampling_plan(p),
                  std::unexpected(ChatSamplingError::TooManyDryBreakers));

        p.dry_sequence_breakers = {std::string(skippy::kMaxDrySequenceBreakerBytes, 'x')};
        EXPECT_TRUE(skippy::validate_sampling_plan(p).has_value());

        p.dry_sequence_breakers = {std::string(skippy::kMaxDrySequenceBreakerBytes + 1U, 'x')};
        EXPECT_EQ(skippy::validate_sampling_plan(p),
                  std::unexpected(ChatSamplingError::DryBreakerTooLong));
    }

    // Unknown grammar trigger kind in metadata & empty grammar root
    {
        ChatSamplingMetadataSpec meta{};
        meta.triggers.push_back(GrammarTriggerSpec{
            .kind = static_cast<GrammarTriggerKind>(42), .value = "x", .token = Token{-1}});
        EXPECT_EQ(skippy::validate_chat_sampling_plan(base, meta, true),
                  std::unexpected(ChatSamplingError::UnknownGrammarTriggerKind));

        ChatSamplingMetadataSpec empty_root{};
        empty_root.grammar = R"(root ::= "a")";
        empty_root.grammar_root.clear();
        EXPECT_EQ(skippy::validate_chat_sampling_plan(base, empty_root, true),
                  std::unexpected(ChatSamplingError::EmptyGrammarRoot));
    }

    // Invalid non-finite or non-positive penalties
    {
        SamplingPolicy p = base;
        p.temperature = 0.8F;
        p.repeat_penalty = -1.0F;
        EXPECT_EQ(skippy::validate_sampling_plan(p),
                  std::unexpected(ChatSamplingError::InvalidPenaltyValue));

        p.repeat_penalty = std::numeric_limits<float>::infinity();
        EXPECT_EQ(skippy::validate_sampling_plan(p),
                  std::unexpected(ChatSamplingError::InvalidPenaltyValue));

        p.repeat_penalty = 1.0F;
        p.frequency_penalty = std::numeric_limits<float>::quiet_NaN();
        EXPECT_EQ(skippy::validate_sampling_plan(p),
                  std::unexpected(ChatSamplingError::InvalidPenaltyValue));

        p.frequency_penalty = 0.0F;
        p.presence_penalty = -std::numeric_limits<float>::infinity();
        EXPECT_EQ(skippy::validate_sampling_plan(p),
                  std::unexpected(ChatSamplingError::InvalidPenaltyValue));
    }
}

TEST(ChatSamplingTest, BackendSamplerStateEnforcesOneShotRetirementAndRowValidity) {
    const BackendAttachEligibility eligible{
        .embeddings_context = false,
        .has_chain = true,
        .has_grammar = false,
        .has_reasoning_budget = false,
        .wants_logprobs = false,
        .greedy_equivalent = true,
    };

    BackendSamplerState state{};
    EXPECT_EQ(state.status(), BackendSamplerStatus::Detached);
    EXPECT_FALSE(state.verifying());
    EXPECT_FALSE(state.row_invalid());
    EXPECT_TRUE(state.can_attach(eligible));
    EXPECT_TRUE(state.can_reset_reusable(false));
    EXPECT_FALSE(state.can_reset_reusable(true));

    // Table of eligibility disqualifiers
    for (const auto& ineligible : std::array<BackendAttachEligibility, 6>{{
             {.embeddings_context = true, .has_chain = true, .greedy_equivalent = true},
             {.has_chain = false, .greedy_equivalent = true},
             {.has_chain = true, .has_grammar = true, .greedy_equivalent = true},
             {.has_chain = true, .has_reasoning_budget = true, .greedy_equivalent = true},
             {.has_chain = true, .wants_logprobs = true, .greedy_equivalent = true},
             {.has_chain = true, .greedy_equivalent = false},
         }}) {
        EXPECT_FALSE(state.can_attach(ineligible));
    }

    // Attach -> decode row valid -> verify retires chain one-shot
    state.mark_attached();
    EXPECT_EQ(state.status(), BackendSamplerStatus::Attached);
    EXPECT_FALSE(state.can_attach(eligible));
    EXPECT_FALSE(state.must_discard_processed_row(false));
    EXPECT_FALSE(state.must_discard_processed_row(true));

    state.mark_row_invalid();
    EXPECT_TRUE(state.must_discard_processed_row(true));
    EXPECT_FALSE(state.must_discard_processed_row(false));
    state.mark_row_valid();
    EXPECT_FALSE(state.must_discard_processed_row(true));

    state.retire();
    state.begin_verifying();
    EXPECT_EQ(state.status(), BackendSamplerStatus::Retired);
    EXPECT_TRUE(state.verifying());
    EXPECT_TRUE(state.row_invalid());
    EXPECT_TRUE(state.must_discard_processed_row(true));
    EXPECT_FALSE(state.can_attach(eligible));
    EXPECT_FALSE(state.can_reset_reusable(false));

    // One-shot invariant: Retired cannot re-attach even via mark_attached()
    state.mark_attached();
    EXPECT_EQ(state.status(), BackendSamplerStatus::Retired);
    EXPECT_FALSE(state.can_attach(eligible));

    // Session reset clears retirement and verifying, and invalidates prior row
    state.reset_for_new_session();
    EXPECT_EQ(state.status(), BackendSamplerStatus::Detached);
    EXPECT_FALSE(state.verifying());
    EXPECT_TRUE(state.row_invalid());
    EXPECT_TRUE(state.must_discard_processed_row(true));
    EXPECT_TRUE(state.can_attach(eligible));
    EXPECT_TRUE(state.can_reset_reusable(false));

    // Verifying blocks attachment even while Detached; clear_verifying and reset_for_new_turn
    // restore eligibility while preserving Attached/Retired status.
    state.begin_verifying();
    EXPECT_FALSE(state.can_attach(eligible));
    state.mark_attached();
    EXPECT_EQ(state.status(), BackendSamplerStatus::Detached);
    state.clear_verifying();
    EXPECT_FALSE(state.verifying());
    EXPECT_TRUE(state.can_attach(eligible));

    state.mark_attached();
    state.begin_verifying();
    state.mark_row_invalid();
    state.reset_for_new_turn();
    EXPECT_EQ(state.status(), BackendSamplerStatus::Attached);
    EXPECT_FALSE(state.verifying());
    EXPECT_FALSE(state.row_invalid());

    state.record_reuse_hit();
    state.record_rebuild();
    state.record_argmax();
    EXPECT_EQ(state.reuse_hit_count(), 1U);
    EXPECT_EQ(state.rebuild_count(), 1U);
    EXPECT_EQ(state.argmax_count(), 1U);
}

TEST(ChatSamplingTest, SamplerHistoryCursorTracksAcceptedAndGeneratedBoundary) {
    SamplerHistoryCursor cursor{PromptGeneratedBoundary::make(3U)};
    EXPECT_EQ(cursor.accepted_count(), 0U);
    EXPECT_EQ(cursor.generated_start().get(), 3U);
    EXPECT_FALSE(cursor.is_generated_at(0U));
    EXPECT_FALSE(cursor.is_generated_at(2U));
    EXPECT_TRUE(cursor.is_generated_at(3U));
    EXPECT_TRUE(cursor.is_generated_at(4U));

    const std::array<Token, 5> history{Token{10}, Token{11}, Token{12}, Token{13}, Token{14}};
    EXPECT_EQ(cursor.pending_tokens(history).size(), 5U);

    cursor.advance(3U);
    EXPECT_EQ(cursor.accepted_count(), 3U);
    const auto tail = cursor.pending_tokens(history);
    ASSERT_EQ(tail.size(), 2U);
    EXPECT_EQ(tail[0], Token{13});
    EXPECT_EQ(tail[1], Token{14});

    // Clamped safely when history is shorter than accepted_count
    const std::span<const Token> truncated = std::span{history}.first(2U);
    EXPECT_TRUE(cursor.pending_tokens(truncated).empty());

    // Saturation prevents wrap-around
    cursor.advance(std::numeric_limits<std::size_t>::max());
    EXPECT_EQ(cursor.accepted_count(), std::numeric_limits<std::size_t>::max());
    EXPECT_TRUE(cursor.pending_tokens(history).empty());

    cursor.reset(PromptGeneratedBoundary::make(1U));
    EXPECT_EQ(cursor.accepted_count(), 0U);
    EXPECT_EQ(cursor.generated_start().get(), 1U);
    EXPECT_FALSE(cursor.is_generated_at(0U));
    EXPECT_TRUE(cursor.is_generated_at(1U));
}

} // namespace
