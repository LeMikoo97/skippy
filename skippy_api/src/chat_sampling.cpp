#include "chat_sampling.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <ranges>
#include <string>
#include <utility>
#include <vector>

namespace skippy {
namespace {

struct ValidatedPolicyInputs {
    MirostatMode mirostat = MirostatMode::Disabled;
    std::vector<SamplerKind> effective_samplers;
};

struct ValidatedChatMetadata {
    bool has_grammar = false;
    bool has_reasoning_budget = false;
    bool grammar_lazy = false;
};

[[nodiscard]] constexpr bool is_valid_sampler_kind(SamplerKind kind) noexcept {
    switch (kind) {
    case SamplerKind::penalties:
    case SamplerKind::dry:
    case SamplerKind::top_n_sigma:
    case SamplerKind::top_k:
    case SamplerKind::typical_p:
    case SamplerKind::top_p:
    case SamplerKind::min_p:
    case SamplerKind::xtc:
    case SamplerKind::temperature: return true;
    }
    return false;
}

[[nodiscard]] constexpr ChatSamplingError map_policy_error(SamplingPolicyError error) noexcept {
    switch (error) {
    case SamplingPolicyError::UnknownSamplerKind: return ChatSamplingError::UnknownSamplerKind;
    case SamplingPolicyError::UnknownMirostatMode: return ChatSamplingError::UnknownMirostatMode;
    case SamplingPolicyError::TooManySamplers: return ChatSamplingError::TooManySamplers;
    case SamplingPolicyError::TooManyLogitBiases: return ChatSamplingError::TooManyLogitBiases;
    case SamplingPolicyError::TooManyDryBreakers: return ChatSamplingError::TooManyDryBreakers;
    case SamplingPolicyError::DryBreakerTooLong: return ChatSamplingError::DryBreakerTooLong;
    case SamplingPolicyError::GrammarWithIgnoreEos: return ChatSamplingError::GrammarWithIgnoreEos;
    }
    return ChatSamplingError::UnknownSamplerKind;
}

[[nodiscard]] std::expected<ValidatedPolicyInputs, ChatSamplingError>
validate_policy_inputs(const SamplingPolicy& policy) {
    const auto mirostat = mirostat_mode_from_raw(std::to_underlying(policy.mirostat_mode));
    if (!mirostat.has_value()) {
        return std::unexpected(ChatSamplingError::UnknownMirostatMode);
    }
    if (policy.logit_bias.size() > kMaxLogitBias) {
        return std::unexpected(ChatSamplingError::TooManyLogitBiases);
    }
    if (policy.dry_sequence_breakers.size() > kMaxDrySequenceBreakers) {
        return std::unexpected(ChatSamplingError::TooManyDryBreakers);
    }
    const bool breaker_too_long =
        std::ranges::any_of(policy.dry_sequence_breakers, [](const std::string& breaker) noexcept {
            return breaker.size() > kMaxDrySequenceBreakerBytes;
        });
    if (breaker_too_long) {
        return std::unexpected(ChatSamplingError::DryBreakerTooLong);
    }

    const auto resolved_samplers = resolve_effective_samplers(policy);
    if (!resolved_samplers.has_value()) {
        return std::unexpected(map_policy_error(resolved_samplers.error()));
    }
    if (!std::ranges::all_of(*resolved_samplers, is_valid_sampler_kind)) {
        return std::unexpected(ChatSamplingError::UnknownSamplerKind);
    }
    if (policy.flags.enabled && !is_greedy_equivalent(policy)) {
        const float effective_repeat = policy.repeat_penalty == 0.0F ? 1.0F : policy.repeat_penalty;
        if (!std::isfinite(effective_repeat) || effective_repeat <= 0.0F ||
            !std::isfinite(1.0F / effective_repeat)) {
            return std::unexpected(ChatSamplingError::InvalidPenaltyValue);
        }
        if (!std::isfinite(policy.frequency_penalty) || !std::isfinite(policy.presence_penalty)) {
            return std::unexpected(ChatSamplingError::InvalidPenaltyValue);
        }
    }
    return ValidatedPolicyInputs{
        .mirostat = *mirostat,
        .effective_samplers = *resolved_samplers,
    };
}

struct ChatMetadataValidationInputs {
    bool effective_ignore_eos = false;
    bool configure_reasoning = false;
    ReasoningBudget budget{ReasoningBudget::disabled()};
};

[[nodiscard]] std::expected<ValidatedChatMetadata, ChatSamplingError>
validate_chat_metadata(const ChatSamplingMetadataSpec& metadata,
                       ChatMetadataValidationInputs inputs) {
    const bool has_grammar = !metadata.grammar.empty();
    if (has_grammar && metadata.grammar_root.empty()) {
        return std::unexpected(ChatSamplingError::EmptyGrammarRoot);
    }
    if (has_grammar && inputs.effective_ignore_eos) {
        return std::unexpected(ChatSamplingError::GrammarWithIgnoreEos);
    }
    const bool valid_triggers =
        std::ranges::all_of(metadata.triggers, [](const GrammarTriggerSpec& trigger) noexcept {
            return parse_grammar_trigger_kind(std::to_underlying(trigger.kind)).has_value();
        });
    if (!valid_triggers) {
        return std::unexpected(ChatSamplingError::UnknownGrammarTriggerKind);
    }

    const auto non_empty_end_tags = std::ranges::count_if(
        metadata.thinking_end_tags, [](const std::string& tag) noexcept { return !tag.empty(); });
    const bool has_thinking_tags = inputs.configure_reasoning &&
                                   !metadata.thinking_start_tag.empty() && non_empty_end_tags > 0;
    if (inputs.configure_reasoning && inputs.budget.is_enforced() && metadata.supports_thinking &&
        !has_thinking_tags) {
        return std::unexpected(ChatSamplingError::FiniteReasoningBudgetWithoutTags);
    }

    return ValidatedChatMetadata{
        .has_grammar = has_grammar,
        .has_reasoning_budget =
            has_thinking_tags && (metadata.grammar_lazy || inputs.budget.is_enforced()),
        .grammar_lazy = metadata.grammar_lazy,
    };
}

[[nodiscard]] NormalizedSamplingSpec
build_normalized_sampling_spec(const SamplingPolicy& policy, ValidatedPolicyInputs policy_inputs,
                               bool chat_active, ValidatedChatMetadata chat) {
    const bool effective_ignore_eos = chat_active && policy.flags.ignore_eos;
    const ReasoningBudget budget = chat_active
                                       ? ReasoningBudget::from_raw(policy.reasoning_budget_tokens)
                                       : ReasoningBudget::disabled();
    const bool greedy_equivalent = is_greedy_equivalent(policy);
    const bool collapse_to_greedy = !policy.flags.enabled || greedy_equivalent;
    std::vector<SamplerKind> effective_samplers =
        collapse_to_greedy ? std::vector<SamplerKind>{SamplerKind::temperature}
                           : std::move(policy_inputs.effective_samplers);

    return NormalizedSamplingSpec{
        .seed = policy.seed == 0U ? kDefaultSamplingSeed : policy.seed,
        .top_k = policy.top_k,
        .penalty_last_n = policy.penalty_last_n == 0 ? -1 : policy.penalty_last_n,
        .temperature = collapse_to_greedy ? 0.0F : policy.temperature,
        .top_p = policy.top_p,
        .presence_penalty = policy.presence_penalty,
        .frequency_penalty = policy.frequency_penalty,
        .repeat_penalty = policy.repeat_penalty == 0.0F ? 1.0F : policy.repeat_penalty,
        .min_p = policy.min_p,
        .typical_p = policy.typical_p,
        .top_nsigma = policy.top_nsigma,
        .dynatemp_range = policy.dynatemp_range,
        .dynatemp_exponent = policy.dynatemp_exponent,
        .dry_multiplier = policy.dry_multiplier,
        .dry_base = policy.dry_base,
        .dry_allowed_length = policy.dry_allowed_length,
        .dry_penalty_last_n = policy.dry_penalty_last_n,
        .xtc_probability = policy.xtc_probability,
        .xtc_threshold = policy.xtc_threshold,
        .mirostat = policy_inputs.mirostat,
        .mirostat_entropy = policy.mirostat_entropy,
        .mirostat_learning_rate = policy.mirostat_learning_rate,
        .enabled = policy.flags.enabled,
        .ignore_eos = effective_ignore_eos,
        .record_logprobs = policy.flags.record_logprobs,
        .indexed_draw = policy.flags.indexed_draw,
        .greedy_equivalent = greedy_equivalent,
        .effective_samplers = std::move(effective_samplers),
        .dry_sequence_breakers = policy.dry_sequence_breakers,
        .logit_bias = chat_active ? policy.logit_bias : std::vector<LogitBias>{},
        .reasoning_budget = budget,
        .has_grammar = chat.has_grammar,
        .has_reasoning_budget = chat.has_reasoning_budget,
        .grammar_lazy = chat.grammar_lazy,
    };
}

} // namespace

std::expected<NormalizedSamplingSpec, ChatSamplingError>
validate_sampling_plan(const SamplingPolicy& policy) {
    auto policy_inputs = validate_policy_inputs(policy);
    if (!policy_inputs.has_value()) {
        return std::unexpected(policy_inputs.error());
    }
    return build_normalized_sampling_spec(policy, std::move(*policy_inputs), policy.flags.enabled,
                                          ValidatedChatMetadata{});
}

std::expected<NormalizedSamplingSpec, ChatSamplingError>
validate_chat_sampling_plan(const SamplingPolicy& policy, const ChatSamplingMetadataSpec& metadata,
                            bool configure_reasoning) {
    auto policy_inputs = validate_policy_inputs(policy);
    if (!policy_inputs.has_value()) {
        return std::unexpected(policy_inputs.error());
    }
    const auto validated_chat = validate_chat_metadata(
        metadata, ChatMetadataValidationInputs{
                      .effective_ignore_eos = policy.flags.ignore_eos,
                      .configure_reasoning = configure_reasoning,
                      .budget = ReasoningBudget::from_raw(policy.reasoning_budget_tokens),
                  });
    if (!validated_chat.has_value()) {
        return std::unexpected(validated_chat.error());
    }
    return build_normalized_sampling_spec(policy, std::move(*policy_inputs), true, *validated_chat);
}

} // namespace skippy
