#pragma once

// Pure C++23 sampling policy equivalence, sampler-order resolution, argmax
// eligibility projection, and suppressed/EOG logit-bias merging: the
// llama-free half of `src/skippy/sampling.cpp`, `sampling_config.cpp`, and
// `sampling_vocab.cpp`.
//
// Ownership: `SamplingFlags` and `SamplingPolicy` are value types owning their
// vectors and strings; nothing holds a handle or borrows from a runtime. Every
// function is pure over its inputs and safe to call from any thread.
//
// Nothing here depends on llama.cpp or nlohmann::json.

#include "argmax_sampling.h"
#include "types.h"

#include <cstddef>
#include <cstdint>
#include <expected>
#include <span>
#include <string>
#include <type_traits>
#include <vector>

namespace skippy {

inline constexpr std::size_t kMaxSamplers = 16;
inline constexpr std::size_t kMaxLogitBias = 256;
inline constexpr std::size_t kMaxDrySequenceBreakers = 8;
inline constexpr std::size_t kMaxDrySequenceBreakerBytes = 16;

enum class MirostatMode : std::uint8_t {
    Disabled = 0,
    V1 = 1,
    V2 = 2,
};

enum class SamplingPolicyError : std::uint8_t {
    UnknownSamplerKind,
    UnknownMirostatMode,
    TooManySamplers,
    TooManyLogitBiases,
    TooManyDryBreakers,
    DryBreakerTooLong,
    GrammarWithIgnoreEos,
};

[[nodiscard]] constexpr std::expected<MirostatMode, SamplingPolicyError>
mirostat_mode_from_raw(std::int32_t raw) noexcept {
    switch (raw) {
    case 0: return MirostatMode::Disabled;
    case 1: return MirostatMode::V1;
    case 2: return MirostatMode::V2;
    default: return std::unexpected(SamplingPolicyError::UnknownMirostatMode);
    }
}

[[nodiscard]] constexpr std::expected<SamplerKind, SamplingPolicyError>
sampler_kind_from_raw(std::uint32_t raw) noexcept {
    switch (raw) {
    case 1: return SamplerKind::penalties;
    case 2: return SamplerKind::dry;
    case 3: return SamplerKind::top_n_sigma;
    case 4: return SamplerKind::top_k;
    case 5: return SamplerKind::typical_p;
    case 6: return SamplerKind::top_p;
    case 7: return SamplerKind::min_p;
    case 8: return SamplerKind::xtc;
    case 9: return SamplerKind::temperature;
    default: return std::unexpected(SamplingPolicyError::UnknownSamplerKind);
    }
}

struct SamplingFlags {
    bool enabled = false;
    bool ignore_eos = false;
    bool record_logprobs = false;
    bool indexed_draw = false;

    friend constexpr bool operator==(const SamplingFlags&, const SamplingFlags&) = default;
};

static_assert(std::is_trivially_copyable_v<SamplingFlags>);

struct SamplingPolicy {
    SamplingFlags flags{};
    std::uint32_t seed = 0;
    std::int32_t top_k = 0;
    std::int32_t penalty_last_n = 0;
    float temperature = 0.0F;
    float top_p = 0.0F;
    float presence_penalty = 0.0F;
    float frequency_penalty = 0.0F;
    float repeat_penalty = 0.0F;
    float min_p = 0.0F;
    float typical_p = 0.0F;
    float top_nsigma = 0.0F;
    float dynatemp_range = 0.0F;
    float dynatemp_exponent = 0.0F;
    float dry_multiplier = 0.0F;
    float dry_base = 0.0F;
    std::int32_t dry_allowed_length = 0;
    std::int32_t dry_penalty_last_n = 0;
    float xtc_probability = 0.0F;
    float xtc_threshold = 0.0F;
    MirostatMode mirostat_mode = MirostatMode::Disabled;
    float mirostat_entropy = 0.0F;
    float mirostat_learning_rate = 0.0F;
    std::int32_t reasoning_budget_tokens = -1;
    std::uint32_t top_logprobs = 0;
    std::vector<SamplerKind> samplers;
    std::vector<std::string> dry_sequence_breakers;
    std::vector<LogitBias> logit_bias;
};

static_assert(std::is_nothrow_move_constructible_v<SamplingPolicy>);

/// True when `policy` collapses to deterministic greedy selection.
[[nodiscard]] bool is_greedy_equivalent(const SamplingPolicy& policy) noexcept;

/// True when `policy` carries explicit logit biases or `ignore_eos`.
[[nodiscard]] bool has_explicit_bias(const SamplingPolicy& policy) noexcept;

/// Compares all sampling-chain fields, `samplers`, `dry_sequence_breakers`, and
/// `logit_bias`, excluding `top_logprobs`.
[[nodiscard]] bool sampling_policies_equal(const SamplingPolicy& lhs,
                                           const SamplingPolicy& rhs) noexcept;

/// True when an active sampler chain built for `active` can be reused for `requested`.
[[nodiscard]] bool can_reuse_sampling_chain(const SamplingPolicy& active,
                                            const SamplingPolicy& requested, bool has_chat_metadata,
                                            bool backend_enabled, bool backend_retired) noexcept;

/// Projects `policy` into the fields read by `selects_argmax`.
[[nodiscard]] ArgmaxEligibility to_argmax_eligibility(const SamplingPolicy& policy) noexcept;

/// Resolves the effective sampler chain order, rejecting `samplers.size() > kMaxSamplers`.
[[nodiscard]] std::expected<std::vector<SamplerKind>, SamplingPolicyError>
resolve_effective_samplers(const SamplingPolicy& policy);

/// Discards user biases targeting `suppressed_tokens` (and `eog_tokens` when
/// `ignore_eos` is set) so `+inf` cannot cancel `-inf`, and appends
/// `{token, -infinity}` once per unique suppressed/EOG token.
[[nodiscard]] std::vector<LogitBias>
merge_suppressed_token_biases(std::span<const LogitBias> user_biases,
                              std::span<const Token> suppressed_tokens,
                              std::span<const Token> eog_tokens, bool ignore_eos);

} // namespace skippy
