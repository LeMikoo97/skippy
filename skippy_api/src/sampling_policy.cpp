#include "sampling_policy.h"

#include <algorithm>
#include <cstdint>
#include <expected>
#include <iterator>
#include <limits>
#include <ranges>
#include <span>
#include <unordered_set>
#include <utility>
#include <vector>

namespace skippy {

bool is_greedy_equivalent(const SamplingPolicy& policy) noexcept {
    if (!policy.flags.enabled) return true;
    return policy.temperature <= 0.0F && !policy.flags.ignore_eos &&
           policy.presence_penalty == 0.0F && policy.frequency_penalty == 0.0F &&
           (policy.repeat_penalty == 0.0F || policy.repeat_penalty == 1.0F) &&
           policy.logit_bias.empty();
}

bool has_explicit_bias(const SamplingPolicy& policy) noexcept {
    return !policy.logit_bias.empty() || policy.flags.ignore_eos;
}

bool sampling_policies_equal(const SamplingPolicy& lhs, const SamplingPolicy& rhs) noexcept {
    if (lhs.flags != rhs.flags || lhs.seed != rhs.seed || lhs.top_k != rhs.top_k ||
        lhs.penalty_last_n != rhs.penalty_last_n || lhs.temperature != rhs.temperature ||
        lhs.top_p != rhs.top_p || lhs.presence_penalty != rhs.presence_penalty ||
        lhs.frequency_penalty != rhs.frequency_penalty ||
        lhs.repeat_penalty != rhs.repeat_penalty || lhs.min_p != rhs.min_p ||
        lhs.typical_p != rhs.typical_p || lhs.top_nsigma != rhs.top_nsigma ||
        lhs.dynatemp_range != rhs.dynatemp_range ||
        lhs.dynatemp_exponent != rhs.dynatemp_exponent ||
        lhs.dry_multiplier != rhs.dry_multiplier || lhs.dry_base != rhs.dry_base ||
        lhs.dry_allowed_length != rhs.dry_allowed_length ||
        lhs.dry_penalty_last_n != rhs.dry_penalty_last_n ||
        lhs.xtc_probability != rhs.xtc_probability || lhs.xtc_threshold != rhs.xtc_threshold ||
        lhs.mirostat_mode != rhs.mirostat_mode || lhs.mirostat_entropy != rhs.mirostat_entropy ||
        lhs.mirostat_learning_rate != rhs.mirostat_learning_rate ||
        lhs.reasoning_budget_tokens != rhs.reasoning_budget_tokens) {
        return false;
    }
    return std::ranges::equal(lhs.samplers, rhs.samplers) &&
           std::ranges::equal(lhs.dry_sequence_breakers, rhs.dry_sequence_breakers) &&
           std::ranges::equal(lhs.logit_bias, rhs.logit_bias,
                              [](const LogitBias& a, const LogitBias& b) noexcept {
                                  return a.token == b.token && a.bias == b.bias;
                              });
}

bool can_reuse_sampling_chain(const SamplingPolicy& active, const SamplingPolicy& requested,
                              bool has_chat_metadata, bool backend_enabled,
                              bool backend_retired) noexcept {
    if (backend_retired) return false;
    if (backend_enabled && requested.flags.record_logprobs) return false;
    if (sampling_policies_equal(active, requested)) return true;
    // Chat configuration honors explicit biases even when stochastic sampling
    // is disabled, so those chains cannot stand in for plain greedy chains.
    if (has_chat_metadata && (has_explicit_bias(active) || has_explicit_bias(requested))) {
        return false;
    }
    return is_greedy_equivalent(active) && is_greedy_equivalent(requested);
}

ArgmaxEligibility to_argmax_eligibility(const SamplingPolicy& policy) noexcept {
    return ArgmaxEligibility{
        .temperature = policy.temperature,
        .dynatemp_range = policy.dynatemp_range,
        .mirostat_mode = static_cast<std::int32_t>(std::to_underlying(policy.mirostat_mode)),
        .penalty_last_n = policy.penalty_last_n,
        .repeat_penalty = policy.repeat_penalty,
        .frequency_penalty = policy.frequency_penalty,
        .presence_penalty = policy.presence_penalty,
        .dry_multiplier = policy.dry_multiplier,
        .dry_base = policy.dry_base,
        .dry_penalty_last_n = policy.dry_penalty_last_n,
        .typical_p = policy.typical_p,
        .xtc_probability = policy.xtc_probability,
        .xtc_threshold = policy.xtc_threshold,
    };
}

std::expected<std::vector<SamplerKind>, SamplingPolicyError>
resolve_effective_samplers(const SamplingPolicy& policy) {
    if (policy.samplers.size() > kMaxSamplers) {
        return std::unexpected(SamplingPolicyError::TooManySamplers);
    }
    if (!policy.samplers.empty()) {
        return policy.samplers;
    }
    std::vector<SamplerKind> effective;
    effective.reserve(default_sampler_order.size());
    std::ranges::copy_if(default_sampler_order, std::back_inserter(effective),
                         [&](SamplerKind kind) noexcept {
                             if (kind == SamplerKind::typical_p) {
                                 return policy.typical_p > 0.0F && policy.typical_p < 1.0F;
                             }
                             if (kind == SamplerKind::top_p) {
                                 return policy.top_p > 0.0F && policy.top_p < 1.0F;
                             }
                             return true;
                         });
    return effective;
}

// NOLINTBEGIN(bugprone-easily-swappable-parameters): suppressed_tokens precedes eog_tokens per the prescribed API; eog_tokens is gated by ignore_eos
std::vector<LogitBias> merge_suppressed_token_biases(std::span<const LogitBias> user_biases,
                                                     std::span<const Token> suppressed_tokens,
                                                     std::span<const Token> eog_tokens,
                                                     bool ignore_eos) {
    // NOLINTEND(bugprone-easily-swappable-parameters)
    const std::span<const Token> active_eog = ignore_eos ? eog_tokens : std::span<const Token>{};
    if (suppressed_tokens.empty() && active_eog.empty()) {
        return {user_biases.begin(), user_biases.end()};
    }

    std::vector<Token> unique_suppressed;
    unique_suppressed.reserve(suppressed_tokens.size() + active_eog.size());
    std::unordered_set<std::int32_t> suppressed_set;
    suppressed_set.reserve(suppressed_tokens.size() + active_eog.size());

    const auto record_unique = [&](Token token) {
        if (suppressed_set.insert(std::to_underlying(token)).second) {
            unique_suppressed.push_back(token);
        }
    };
    std::ranges::for_each(suppressed_tokens, record_unique);
    std::ranges::for_each(active_eog, record_unique);

    std::vector<LogitBias> merged;
    merged.reserve(user_biases.size() + unique_suppressed.size());
    std::ranges::copy_if(user_biases, std::back_inserter(merged), [&](const LogitBias& entry) {
        return !suppressed_set.contains(std::to_underlying(entry.token));
    });
    constexpr float kNegInf = -std::numeric_limits<float>::infinity();
    std::ranges::transform(
        unique_suppressed, std::back_inserter(merged),
        [&](Token token) noexcept { return LogitBias{.token = token, .bias = kNegInf}; });
    return merged;
}

} // namespace skippy
