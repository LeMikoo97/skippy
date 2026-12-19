#include "argmax_sampling.h"
#include "sampling_policy.h"
#include "types.h"

#include <gtest/gtest.h>
#include <rapidcheck.h>
#include <rapidcheck/gtest.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <ranges>
#include <span>
#include <string>
#include <unordered_set>
#include <utility>
#include <vector>

namespace {

using skippy::LogitBias;
using skippy::MirostatMode;
using skippy::SamplerKind;
using skippy::SamplingFlags;
using skippy::SamplingPolicy;
using skippy::SamplingPolicyError;
using skippy::Token;

constexpr float kInf = std::numeric_limits<float>::infinity();
constexpr float kNaN = std::numeric_limits<float>::quiet_NaN();

static_assert(skippy::mirostat_mode_from_raw(0) == MirostatMode::Disabled);
static_assert(skippy::mirostat_mode_from_raw(1) == MirostatMode::V1);
static_assert(skippy::mirostat_mode_from_raw(2) == MirostatMode::V2);
static_assert(skippy::mirostat_mode_from_raw(-1) ==
              std::unexpected(SamplingPolicyError::UnknownMirostatMode));
static_assert(skippy::mirostat_mode_from_raw(3) ==
              std::unexpected(SamplingPolicyError::UnknownMirostatMode));

static_assert(skippy::sampler_kind_from_raw(1) == SamplerKind::penalties);
static_assert(skippy::sampler_kind_from_raw(9) == SamplerKind::temperature);
static_assert(skippy::sampler_kind_from_raw(0) ==
              std::unexpected(SamplingPolicyError::UnknownSamplerKind));
static_assert(skippy::sampler_kind_from_raw(10) ==
              std::unexpected(SamplingPolicyError::UnknownSamplerKind));

TEST(SamplingPolicyTest, ParsesMirostatModesAndRejectsUnknown) {
    EXPECT_EQ(skippy::mirostat_mode_from_raw(0), MirostatMode::Disabled);
    EXPECT_EQ(skippy::mirostat_mode_from_raw(1), MirostatMode::V1);
    EXPECT_EQ(skippy::mirostat_mode_from_raw(2), MirostatMode::V2);

    for (const std::int32_t bad : {std::numeric_limits<std::int32_t>::min(), -2, -1, 3, 42,
                                   std::numeric_limits<std::int32_t>::max()}) {
        const auto parsed = skippy::mirostat_mode_from_raw(bad);
        ASSERT_FALSE(parsed.has_value());
        EXPECT_EQ(parsed.error(), SamplingPolicyError::UnknownMirostatMode);
    }
}

TEST(SamplingPolicyTest, ParsesSamplerKindsAndRejectsUnknown) {
    constexpr std::array<std::pair<std::uint32_t, SamplerKind>, 9> kValid{{
        {1U, SamplerKind::penalties},
        {2U, SamplerKind::dry},
        {3U, SamplerKind::top_n_sigma},
        {4U, SamplerKind::top_k},
        {5U, SamplerKind::typical_p},
        {6U, SamplerKind::top_p},
        {7U, SamplerKind::min_p},
        {8U, SamplerKind::xtc},
        {9U, SamplerKind::temperature},
    }};
    for (const auto& [raw, expected] : kValid) {
        const auto parsed = skippy::sampler_kind_from_raw(raw);
        ASSERT_TRUE(parsed.has_value());
        EXPECT_EQ(*parsed, expected);
    }
    for (const std::uint32_t bad : {0U, 10U, 99U, std::numeric_limits<std::uint32_t>::max()}) {
        const auto parsed = skippy::sampler_kind_from_raw(bad);
        ASSERT_FALSE(parsed.has_value());
        EXPECT_EQ(parsed.error(), SamplingPolicyError::UnknownSamplerKind);
    }
}

TEST(SamplingPolicyTest, GreedyEquivalenceFollowsEnabledAndActiveModifiers) {
    SamplingPolicy disabled{};
    disabled.flags.enabled = false;
    disabled.flags.ignore_eos = true;
    disabled.temperature = 0.8F;
    disabled.presence_penalty = 0.5F;
    disabled.frequency_penalty = 0.4F;
    disabled.repeat_penalty = 1.3F;
    disabled.logit_bias.push_back(LogitBias{.token = Token{1}, .bias = 2.0F});
    EXPECT_TRUE(skippy::is_greedy_equivalent(disabled));

    SamplingPolicy enabled_greedy{};
    enabled_greedy.flags.enabled = true;
    enabled_greedy.flags.record_logprobs = true;
    enabled_greedy.flags.indexed_draw = true;
    enabled_greedy.seed = 123U;
    enabled_greedy.top_k = 40;
    enabled_greedy.top_p = 0.9F;
    enabled_greedy.min_p = 0.05F;
    enabled_greedy.penalty_last_n = 64;
    enabled_greedy.repeat_penalty = 0.0F;
    enabled_greedy.top_logprobs = 5U;
    EXPECT_TRUE(skippy::is_greedy_equivalent(enabled_greedy));

    enabled_greedy.temperature = -0.5F;
    enabled_greedy.repeat_penalty = 1.0F;
    EXPECT_TRUE(skippy::is_greedy_equivalent(enabled_greedy));

    SamplingPolicy non_greedy = enabled_greedy;
    non_greedy.temperature = 0.1F;
    EXPECT_FALSE(skippy::is_greedy_equivalent(non_greedy));

    non_greedy = enabled_greedy;
    non_greedy.temperature = kNaN;
    EXPECT_FALSE(skippy::is_greedy_equivalent(non_greedy));

    non_greedy = enabled_greedy;
    non_greedy.flags.ignore_eos = true;
    EXPECT_FALSE(skippy::is_greedy_equivalent(non_greedy));

    non_greedy = enabled_greedy;
    non_greedy.presence_penalty = 0.1F;
    EXPECT_FALSE(skippy::is_greedy_equivalent(non_greedy));

    non_greedy = enabled_greedy;
    non_greedy.frequency_penalty = -0.1F;
    EXPECT_FALSE(skippy::is_greedy_equivalent(non_greedy));

    non_greedy = enabled_greedy;
    non_greedy.repeat_penalty = 1.1F;
    EXPECT_FALSE(skippy::is_greedy_equivalent(non_greedy));

    non_greedy = enabled_greedy;
    non_greedy.logit_bias.push_back(LogitBias{.token = Token{7}, .bias = -1.0F});
    EXPECT_FALSE(skippy::is_greedy_equivalent(non_greedy));
}

TEST(SamplingPolicyTest, PoliciesEqualComparesAllFieldsExceptTopLogprobs) {
    SamplingPolicy base{};
    base.flags = SamplingFlags{
        .enabled = true, .ignore_eos = false, .record_logprobs = true, .indexed_draw = true};
    base.seed = 42U;
    base.top_k = 20;
    base.penalty_last_n = 64;
    base.temperature = 0.7F;
    base.top_p = 0.95F;
    base.presence_penalty = 0.1F;
    base.frequency_penalty = 0.2F;
    base.repeat_penalty = 1.15F;
    base.min_p = 0.05F;
    base.typical_p = 0.9F;
    base.top_nsigma = 1.5F;
    base.dynatemp_range = 0.2F;
    base.dynatemp_exponent = 1.1F;
    base.dry_multiplier = 0.8F;
    base.dry_base = 1.75F;
    base.dry_allowed_length = 2;
    base.dry_penalty_last_n = 128;
    base.xtc_probability = 0.1F;
    base.xtc_threshold = 0.2F;
    base.mirostat_mode = MirostatMode::V2;
    base.mirostat_entropy = 5.0F;
    base.mirostat_learning_rate = 0.1F;
    base.reasoning_budget_tokens = 256;
    base.top_logprobs = 3U;
    base.samplers = {SamplerKind::top_k, SamplerKind::temperature};
    base.dry_sequence_breakers = {"\n", ":"};
    base.logit_bias = {LogitBias{.token = Token{5}, .bias = -2.0F}};

    SamplingPolicy other_top_logprobs = base;
    other_top_logprobs.top_logprobs = 19U;
    EXPECT_TRUE(skippy::sampling_policies_equal(base, other_top_logprobs));

    auto expect_differs = [&](auto mutate) {
        SamplingPolicy copy = base;
        mutate(copy);
        EXPECT_FALSE(skippy::sampling_policies_equal(base, copy));
    };

    expect_differs([](SamplingPolicy& p) { p.flags.enabled = false; });
    expect_differs([](SamplingPolicy& p) { p.flags.ignore_eos = true; });
    expect_differs([](SamplingPolicy& p) { p.flags.record_logprobs = false; });
    expect_differs([](SamplingPolicy& p) { p.flags.indexed_draw = false; });
    expect_differs([](SamplingPolicy& p) { p.seed = 43U; });
    expect_differs([](SamplingPolicy& p) { p.top_k = 21; });
    expect_differs([](SamplingPolicy& p) { p.penalty_last_n = 32; });
    expect_differs([](SamplingPolicy& p) { p.temperature = 0.8F; });
    expect_differs([](SamplingPolicy& p) { p.top_p = 0.9F; });
    expect_differs([](SamplingPolicy& p) { p.presence_penalty = 0.0F; });
    expect_differs([](SamplingPolicy& p) { p.frequency_penalty = 0.0F; });
    expect_differs([](SamplingPolicy& p) { p.repeat_penalty = 1.0F; });
    expect_differs([](SamplingPolicy& p) { p.min_p = 0.1F; });
    expect_differs([](SamplingPolicy& p) { p.typical_p = 0.8F; });
    expect_differs([](SamplingPolicy& p) { p.top_nsigma = 2.0F; });
    expect_differs([](SamplingPolicy& p) { p.dynatemp_range = 0.0F; });
    expect_differs([](SamplingPolicy& p) { p.dynatemp_exponent = 1.0F; });
    expect_differs([](SamplingPolicy& p) { p.dry_multiplier = 0.0F; });
    expect_differs([](SamplingPolicy& p) { p.dry_base = 1.5F; });
    expect_differs([](SamplingPolicy& p) { p.dry_allowed_length = 3; });
    expect_differs([](SamplingPolicy& p) { p.dry_penalty_last_n = 64; });
    expect_differs([](SamplingPolicy& p) { p.xtc_probability = 0.0F; });
    expect_differs([](SamplingPolicy& p) { p.xtc_threshold = 0.5F; });
    expect_differs([](SamplingPolicy& p) { p.mirostat_mode = MirostatMode::V1; });
    expect_differs([](SamplingPolicy& p) { p.mirostat_entropy = 4.0F; });
    expect_differs([](SamplingPolicy& p) { p.mirostat_learning_rate = 0.2F; });
    expect_differs([](SamplingPolicy& p) { p.reasoning_budget_tokens = 128; });
    expect_differs([](SamplingPolicy& p) { p.samplers.push_back(SamplerKind::min_p); });
    expect_differs([](SamplingPolicy& p) { p.dry_sequence_breakers.emplace_back(";"); });
    expect_differs([](SamplingPolicy& p) { p.logit_bias.front().token = Token{6}; });
    expect_differs([](SamplingPolicy& p) { p.logit_bias.front().bias = -1.0F; });

    SamplingPolicy nan_policy = base;
    nan_policy.temperature = kNaN;
    EXPECT_FALSE(skippy::sampling_policies_equal(nan_policy, nan_policy));
}

TEST(SamplingPolicyTest, ChainReuseMatchesRetiredLogprobsChatBiasAndGreedyRules) {
    SamplingPolicy greedy_a{};
    greedy_a.flags.enabled = true;
    greedy_a.seed = 1U;
    greedy_a.top_p = 0.9F;

    SamplingPolicy greedy_b = greedy_a;
    greedy_b.seed = 2U;
    greedy_b.top_p = 0.5F;
    greedy_b.top_logprobs = 4U;

    EXPECT_TRUE(skippy::can_reuse_sampling_chain(greedy_a, greedy_b, false, false, false));
    EXPECT_TRUE(skippy::can_reuse_sampling_chain(greedy_a, greedy_b, true, true, false));

    // Retired backend never reuses even an identical policy.
    EXPECT_FALSE(skippy::can_reuse_sampling_chain(greedy_a, greedy_a, false, false, true));

    // Active backend sampler cannot be reused when requested policy asks for logprobs.
    SamplingPolicy wants_logprobs = greedy_a;
    wants_logprobs.flags.record_logprobs = true;
    EXPECT_FALSE(
        skippy::can_reuse_sampling_chain(wants_logprobs, wants_logprobs, false, true, false));
    EXPECT_TRUE(
        skippy::can_reuse_sampling_chain(wants_logprobs, wants_logprobs, false, false, false));

    // Chat metadata forbids reusing chains across unequal policies when either has explicit bias,
    // even when flags.enabled is false.
    SamplingPolicy disabled_bias{};
    disabled_bias.flags.enabled = false;
    disabled_bias.flags.ignore_eos = true;
    SamplingPolicy disabled_plain{};
    disabled_plain.flags.enabled = false;

    EXPECT_TRUE(skippy::can_reuse_sampling_chain(disabled_bias, disabled_bias, true, false, false));
    EXPECT_FALSE(
        skippy::can_reuse_sampling_chain(disabled_bias, disabled_plain, true, false, false));
    EXPECT_FALSE(
        skippy::can_reuse_sampling_chain(disabled_plain, disabled_bias, true, false, false));
    // Without chat metadata, disabled policies are both greedy-equivalent.
    EXPECT_TRUE(
        skippy::can_reuse_sampling_chain(disabled_bias, disabled_plain, false, false, false));

    // Non-greedy unequal policies cannot reuse.
    SamplingPolicy stochastic_a = greedy_a;
    stochastic_a.temperature = 0.7F;
    SamplingPolicy stochastic_b = stochastic_a;
    stochastic_b.seed = 99U;
    EXPECT_TRUE(skippy::can_reuse_sampling_chain(stochastic_a, stochastic_a, false, false, false));
    EXPECT_FALSE(skippy::can_reuse_sampling_chain(stochastic_a, stochastic_b, false, false, false));
}

TEST(SamplingPolicyTest, ResolveEffectiveSamplersHonorsCustomOrderCapsAndFiltering) {
    SamplingPolicy custom{};
    custom.samplers = {SamplerKind::top_k, SamplerKind::temperature};
    const auto resolved_custom = skippy::resolve_effective_samplers(custom);
    ASSERT_TRUE(resolved_custom.has_value());
    EXPECT_EQ(*resolved_custom, custom.samplers);

    SamplingPolicy at_cap{};
    at_cap.samplers.assign(skippy::kMaxSamplers, SamplerKind::temperature);
    EXPECT_TRUE(skippy::resolve_effective_samplers(at_cap).has_value());

    SamplingPolicy over_cap{};
    over_cap.samplers.assign(skippy::kMaxSamplers + 1U, SamplerKind::temperature);
    const auto rejected = skippy::resolve_effective_samplers(over_cap);
    ASSERT_FALSE(rejected.has_value());
    EXPECT_EQ(rejected.error(), SamplingPolicyError::TooManySamplers);

    // Default order filters typical_p and top_p unless strictly in (0, 1).
    for (const float edge : {0.0F, -0.1F, 1.0F, 1.5F, kNaN}) {
        SamplingPolicy p{};
        p.typical_p = edge;
        p.top_p = edge;
        const auto resolved = skippy::resolve_effective_samplers(p);
        ASSERT_TRUE(resolved.has_value());
        EXPECT_FALSE(std::ranges::contains(*resolved, SamplerKind::typical_p));
        EXPECT_FALSE(std::ranges::contains(*resolved, SamplerKind::top_p));
        EXPECT_EQ(resolved->size(), 7U);
    }

    SamplingPolicy both_active{};
    both_active.typical_p = 0.85F;
    both_active.top_p = 0.9F;
    const auto full = skippy::resolve_effective_samplers(both_active);
    ASSERT_TRUE(full.has_value());
    EXPECT_EQ(full->size(), skippy::default_sampler_order.size());
    EXPECT_TRUE(std::ranges::equal(*full, skippy::default_sampler_order));
}

TEST(SamplingPolicyTest, ArgmaxEligibilityIntegrationWithSelectsArgmax) {
    SamplingPolicy greedy{};
    greedy.flags.enabled = true;
    const auto greedy_samplers = skippy::resolve_effective_samplers(greedy);
    ASSERT_TRUE(greedy_samplers.has_value());
    EXPECT_TRUE(skippy::selects_argmax(skippy::to_argmax_eligibility(greedy)));
    EXPECT_TRUE(skippy::selects_argmax(skippy::to_argmax_eligibility(greedy), *greedy_samplers));

    SamplingPolicy stochastic = greedy;
    stochastic.temperature = 0.6F;
    EXPECT_FALSE(skippy::selects_argmax(skippy::to_argmax_eligibility(stochastic)));

    SamplingPolicy mirostat = greedy;
    mirostat.mirostat_mode = MirostatMode::V1;
    EXPECT_FALSE(skippy::selects_argmax(skippy::to_argmax_eligibility(mirostat)));

    SamplingPolicy active_typical = greedy;
    active_typical.typical_p = 0.9F;
    const auto active_typical_samplers = skippy::resolve_effective_samplers(active_typical);
    ASSERT_TRUE(active_typical_samplers.has_value());
    EXPECT_FALSE(skippy::selects_argmax(skippy::to_argmax_eligibility(active_typical)));
    EXPECT_FALSE(skippy::selects_argmax(skippy::to_argmax_eligibility(active_typical),
                                        *active_typical_samplers));

    SamplingPolicy custom_typical_at_zero = greedy;
    custom_typical_at_zero.samplers = {SamplerKind::typical_p, SamplerKind::temperature};
    const auto custom_samplers = skippy::resolve_effective_samplers(custom_typical_at_zero);
    ASSERT_TRUE(custom_samplers.has_value());
    EXPECT_FALSE(skippy::selects_argmax(skippy::to_argmax_eligibility(custom_typical_at_zero),
                                        *custom_samplers));

    SamplingPolicy missing_temp = greedy;
    missing_temp.samplers = {SamplerKind::top_k, SamplerKind::min_p};
    const auto no_temp_samplers = skippy::resolve_effective_samplers(missing_temp);
    ASSERT_TRUE(no_temp_samplers.has_value());
    EXPECT_FALSE(
        skippy::selects_argmax(skippy::to_argmax_eligibility(missing_temp), *no_temp_samplers));
}

TEST(SamplingPolicyTest, MergeSuppressedTokenBiasesPreventsPlusInfCancellation) {
    const std::array<LogitBias, 5> user_biases{{
        {.token = Token{2}, .bias = 1.5F},
        {.token = Token{0}, .bias = kInf},
        {.token = Token{1}, .bias = kInf},
        {.token = Token{2}, .bias = -0.25F},
        {.token = Token{0}, .bias = 3.0F},
    }};
    const std::array<Token, 2> suppressed{Token{0}, Token{0}};
    const std::array<Token, 2> eog{Token{1}, Token{0}};

    // When ignore_eos is false, only model-suppressed tokens are stripped/masked;
    // user bias on EOG token 1 remains intact.
    const auto keep_eog =
        skippy::merge_suppressed_token_biases(user_biases, suppressed, eog, false);
    ASSERT_EQ(keep_eog.size(), 4U);
    EXPECT_EQ(keep_eog[0].token, Token{2});
    EXPECT_FLOAT_EQ(keep_eog[0].bias, 1.5F);
    EXPECT_EQ(keep_eog[1].token, Token{1});
    EXPECT_EQ(keep_eog[1].bias, kInf);
    EXPECT_EQ(keep_eog[2].token, Token{2});
    EXPECT_FLOAT_EQ(keep_eog[2].bias, -0.25F);
    EXPECT_EQ(keep_eog[3].token, Token{0});
    EXPECT_EQ(keep_eog[3].bias, -kInf);

    // When ignore_eos is true, both suppressed (0) and EOG (1) have their +inf
    // user biases removed and emit exactly one -inf entry per unique token.
    const auto drop_eog = skippy::merge_suppressed_token_biases(user_biases, suppressed, eog, true);
    ASSERT_EQ(drop_eog.size(), 4U);
    EXPECT_EQ(drop_eog[0].token, Token{2});
    EXPECT_FLOAT_EQ(drop_eog[0].bias, 1.5F);
    EXPECT_EQ(drop_eog[1].token, Token{2});
    EXPECT_FLOAT_EQ(drop_eog[1].bias, -0.25F);
    EXPECT_EQ(drop_eog[2].token, Token{0});
    EXPECT_EQ(drop_eog[2].bias, -kInf);
    EXPECT_EQ(drop_eog[3].token, Token{1});
    EXPECT_EQ(drop_eog[3].bias, -kInf);

    // Integration with ArgmaxPlan: +inf + (-inf) would be NaN and return nullopt;
    // merged biases avoid NaN and select the highest allowed token.
    const std::array<float, 4> logits{0.0F, 0.0F, 2.0F, 5.0F};
    const skippy::ArgmaxPlan safe_plan{drop_eog, 4};
    EXPECT_EQ(safe_plan.select_unique(logits), Token{3});

    // Without ignore_eos, a finite positive user bias on EOG token 1 still wins.
    const std::array<LogitBias, 2> finite_user_biases{{
        {.token = Token{0}, .bias = kInf},
        {.token = Token{1}, .bias = 10.0F},
    }};
    const auto eog_allowed =
        skippy::merge_suppressed_token_biases(finite_user_biases, suppressed, eog, false);
    const skippy::ArgmaxPlan eog_plan{eog_allowed, 4};
    EXPECT_EQ(eog_plan.select_unique(logits), Token{1});
}

RC_GTEST_PROP(SamplingPolicyProperty, ChainReuseRespectsEquivalenceAndInvariants, ()) {
    auto gen_policy = [] {
        SamplingPolicy p{};
        p.flags.enabled = *rc::gen::arbitrary<bool>();
        p.flags.ignore_eos = *rc::gen::arbitrary<bool>();
        p.flags.record_logprobs = *rc::gen::arbitrary<bool>();
        p.flags.indexed_draw = *rc::gen::arbitrary<bool>();
        p.seed = *rc::gen::arbitrary<std::uint32_t>();
        p.top_k = *rc::gen::inRange<std::int32_t>(0, 100);
        p.temperature = static_cast<float>(*rc::gen::inRange<int>(-1, 5)) * 0.25F;
        p.top_p = static_cast<float>(*rc::gen::inRange<int>(0, 5)) * 0.25F;
        p.presence_penalty = static_cast<float>(*rc::gen::inRange<int>(0, 3)) * 0.25F;
        p.frequency_penalty = static_cast<float>(*rc::gen::inRange<int>(0, 3)) * 0.25F;
        p.repeat_penalty = static_cast<float>(*rc::gen::inRange<int>(0, 5)) * 0.5F;
        p.top_logprobs = *rc::gen::inRange<std::uint32_t>(0, 21);
        if (*rc::gen::arbitrary<bool>()) {
            p.logit_bias.push_back(LogitBias{
                .token = Token{*rc::gen::inRange<std::int32_t>(0, 32)},
                .bias = static_cast<float>(*rc::gen::inRange<int>(-5, 6)),
            });
        }
        return p;
    };

    const SamplingPolicy active = gen_policy();
    const SamplingPolicy requested = gen_policy();
    const bool has_chat = *rc::gen::arbitrary<bool>();
    const bool backend_enabled = *rc::gen::arbitrary<bool>();
    const bool backend_retired = *rc::gen::arbitrary<bool>();

    const bool reusable = skippy::can_reuse_sampling_chain(active, requested, has_chat,
                                                           backend_enabled, backend_retired);
    if (backend_retired) {
        RC_ASSERT(!reusable);
        return;
    }
    if (backend_enabled && requested.flags.record_logprobs) {
        RC_ASSERT(!reusable);
        return;
    }
    if (skippy::sampling_policies_equal(active, requested)) {
        RC_ASSERT(reusable);
        return;
    }
    if (has_chat && (skippy::has_explicit_bias(active) || skippy::has_explicit_bias(requested))) {
        RC_ASSERT(!reusable);
        return;
    }
    RC_ASSERT(reusable ==
              (skippy::is_greedy_equivalent(active) && skippy::is_greedy_equivalent(requested)));
}

RC_GTEST_PROP(SamplingPolicyProperty, DefaultSamplerResolutionMatchesSelectsArgmax, ()) {
    SamplingPolicy policy{};
    policy.flags.enabled = true;
    policy.temperature = static_cast<float>(*rc::gen::inRange<int>(-1, 4)) * 0.25F;
    policy.dynatemp_range = static_cast<float>(*rc::gen::inRange<int>(0, 2)) * 0.25F;
    policy.mirostat_mode = static_cast<MirostatMode>(*rc::gen::inRange<int>(0, 3));
    policy.penalty_last_n = *rc::gen::inRange<std::int32_t>(0, 32);
    policy.repeat_penalty = static_cast<float>(*rc::gen::inRange<int>(0, 4)) * 0.5F;
    policy.frequency_penalty = static_cast<float>(*rc::gen::inRange<int>(0, 2)) * 0.25F;
    policy.presence_penalty = static_cast<float>(*rc::gen::inRange<int>(0, 2)) * 0.25F;
    policy.dry_multiplier = static_cast<float>(*rc::gen::inRange<int>(0, 2)) * 0.5F;
    policy.dry_base = static_cast<float>(*rc::gen::inRange<int>(0, 4)) * 0.5F;
    policy.dry_penalty_last_n = *rc::gen::inRange<std::int32_t>(0, 8);
    policy.typical_p = static_cast<float>(*rc::gen::inRange<int>(0, 5)) * 0.25F;
    policy.top_p = static_cast<float>(*rc::gen::inRange<int>(0, 5)) * 0.25F;
    policy.xtc_probability = static_cast<float>(*rc::gen::inRange<int>(0, 3)) * 0.25F;
    policy.xtc_threshold = static_cast<float>(*rc::gen::inRange<int>(0, 4)) * 0.25F;

    const auto samplers = skippy::resolve_effective_samplers(policy);
    RC_ASSERT(samplers.has_value());
    const auto eligibility = skippy::to_argmax_eligibility(policy);
    RC_ASSERT(skippy::selects_argmax(eligibility) ==
              skippy::selects_argmax(eligibility, *samplers));
}

RC_GTEST_PROP(SamplingPolicyProperty, MergeSuppressedBiasesStripsConflictsAndDeduplicates, ()) {
    const auto user_raw = *rc::gen::container<std::vector<std::pair<std::int32_t, float>>>(
        rc::gen::pair(rc::gen::inRange<std::int32_t>(-2, 20),
                      rc::gen::element(-kInf, -1.0F, 0.0F, 1.0F, kInf)));
    const auto suppressed_raw =
        *rc::gen::container<std::vector<std::int32_t>>(rc::gen::inRange<std::int32_t>(-2, 20));
    const auto eog_raw =
        *rc::gen::container<std::vector<std::int32_t>>(rc::gen::inRange<std::int32_t>(-2, 20));
    const bool ignore_eos = *rc::gen::arbitrary<bool>();

    std::vector<LogitBias> user_biases;
    user_biases.reserve(user_raw.size());
    for (const auto& [id, bias] : user_raw) {
        user_biases.push_back(LogitBias{.token = Token{id}, .bias = bias});
    }
    std::vector<Token> suppressed;
    suppressed.reserve(suppressed_raw.size());
    for (const std::int32_t id : suppressed_raw) {
        suppressed.push_back(Token{id});
    }
    std::vector<Token> eog;
    eog.reserve(eog_raw.size());
    for (const std::int32_t id : eog_raw) {
        eog.push_back(Token{id});
    }

    const auto merged =
        skippy::merge_suppressed_token_biases(user_biases, suppressed, eog, ignore_eos);

    std::unordered_set<std::int32_t> blocked;
    for (const Token t : suppressed) {
        blocked.insert(std::to_underlying(t));
    }
    if (ignore_eos) {
        for (const Token t : eog) {
            blocked.insert(std::to_underlying(t));
        }
    }

    std::vector<LogitBias> expected_kept;
    for (const LogitBias& entry : user_biases) {
        if (!blocked.contains(std::to_underlying(entry.token))) {
            expected_kept.push_back(entry);
        }
    }

    RC_ASSERT(merged.size() == expected_kept.size() + blocked.size());
    for (std::size_t i = 0; i < expected_kept.size(); ++i) {
        RC_ASSERT(merged[i].token == expected_kept[i].token);
        RC_ASSERT(merged[i].bias == expected_kept[i].bias);
    }

    std::unordered_set<std::int32_t> appended;
    for (std::size_t i = expected_kept.size(); i < merged.size(); ++i) {
        const std::int32_t id = std::to_underlying(merged[i].token);
        RC_ASSERT(blocked.contains(id));
        RC_ASSERT(merged[i].bias == -kInf);
        RC_ASSERT(appended.insert(id).second);
    }
    RC_ASSERT(appended == blocked);
}

} // namespace
