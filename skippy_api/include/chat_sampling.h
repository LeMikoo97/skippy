#pragma once

// Pure C++23 chat-sampling plan validation, parameter normalization, backend
// sampler one-shot lifecycle state machine, and history acceptance cursor: the
// llama-free half of `src/skippy/sampling_config.cpp`, `chat_sampling.cpp`,
// and `sampling.cpp`.
//
// Ownership:
//   GrammarTriggerKind, ChatSamplingError, BackendSamplerStatus,
//   ReasoningBudget, PromptGeneratedBoundary, BackendAttachEligibility,
//   BackendSamplerState, SamplerHistoryCursor
//                                  trivially copyable values
//   GrammarTriggerSpec, ChatSamplingMetadataSpec, NormalizedSamplingSpec
//                                  value types owning their vectors/strings
//
// Threading: `BackendSamplerState` and `SamplerHistoryCursor` are *not
// thread-affine; serialise calls*: owners serialise access per session.
// Validation functions are pure and safe to call concurrently.
//
// Nothing here depends on llama.cpp or nlohmann::json.

#include "argmax_sampling.h"
#include "sampling_policy.h"
#include "types.h"

#include <algorithm>
#include <compare>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <limits>
#include <optional>
#include <span>
#include <string>
#include <type_traits>
#include <vector>

namespace skippy {

inline constexpr std::uint32_t kDefaultSamplingSeed = 0xFFFF'FFFFU;

enum class GrammarTriggerKind : std::uint8_t {
    Token = 0,
    Word = 1,
    Pattern = 2,
    PatternFull = 3,
};

enum class ChatSamplingError : std::uint8_t {
    UnknownGrammarTriggerKind,
    GrammarWithIgnoreEos,
    FiniteReasoningBudgetWithoutTags,
    UnknownMirostatMode,
    UnknownSamplerKind,
    TooManySamplers,
    TooManyLogitBiases,
    TooManyDryBreakers,
    DryBreakerTooLong,
    EmptyChatMetadata,
    EmptyGrammarRoot,
    InvalidPenaltyValue,
};

enum class BackendSamplerStatus : std::uint8_t {
    Detached,
    Attached,
    Retired,
};

[[nodiscard]] constexpr std::expected<GrammarTriggerKind, ChatSamplingError>
parse_grammar_trigger_kind(std::int32_t raw) noexcept {
    switch (raw) {
    case 0: return GrammarTriggerKind::Token;
    case 1: return GrammarTriggerKind::Word;
    case 2: return GrammarTriggerKind::Pattern;
    case 3: return GrammarTriggerKind::PatternFull;
    default: return std::unexpected(ChatSamplingError::UnknownGrammarTriggerKind);
    }
}

/// Reasoning token budget: `-1` disabled, `0` close immediately, `> 0` finite token cap.
class ReasoningBudget {
public:
    [[nodiscard]] static constexpr ReasoningBudget disabled() noexcept {
        return ReasoningBudget{-1};
    }

    [[nodiscard]] static constexpr ReasoningBudget close_immediately() noexcept {
        return ReasoningBudget{0};
    }

    [[nodiscard]] static constexpr std::optional<ReasoningBudget>
    finite(std::int32_t tokens) noexcept {
        if (tokens <= 0) return std::nullopt;
        return ReasoningBudget{tokens};
    }

    [[nodiscard]] static constexpr ReasoningBudget from_raw(std::int32_t raw) noexcept {
        return raw < 0 ? disabled() : ReasoningBudget{raw};
    }

    [[nodiscard]] constexpr std::int32_t raw_tokens() const noexcept { return tokens_; }
    [[nodiscard]] constexpr bool is_enforced() const noexcept { return tokens_ >= 0; }

    friend constexpr bool operator==(ReasoningBudget, ReasoningBudget) = default;
    friend constexpr auto operator<=>(ReasoningBudget, ReasoningBudget) = default;

private:
    explicit constexpr ReasoningBudget(std::int32_t tokens) noexcept : tokens_{tokens} {}
    std::int32_t tokens_;
};

static_assert(!std::is_default_constructible_v<ReasoningBudget>);
static_assert(!std::is_constructible_v<ReasoningBudget, std::int32_t>);
static_assert(std::is_trivially_copyable_v<ReasoningBudget>);

/// Absolute token offset in session history where model-generated output begins.
class PromptGeneratedBoundary {
public:
    [[nodiscard]] static constexpr PromptGeneratedBoundary
    make(std::uint64_t token_offset) noexcept {
        return PromptGeneratedBoundary{token_offset};
    }

    [[nodiscard]] static constexpr PromptGeneratedBoundary zero() noexcept {
        return PromptGeneratedBoundary{0U};
    }

    [[nodiscard]] constexpr std::uint64_t get() const noexcept { return offset_; }

    friend constexpr bool operator==(PromptGeneratedBoundary, PromptGeneratedBoundary) = default;
    friend constexpr auto operator<=>(PromptGeneratedBoundary, PromptGeneratedBoundary) = default;

private:
    explicit constexpr PromptGeneratedBoundary(std::uint64_t token_offset) noexcept
        : offset_{token_offset} {}
    std::uint64_t offset_;
};

static_assert(!std::is_default_constructible_v<PromptGeneratedBoundary>);
static_assert(!std::is_constructible_v<PromptGeneratedBoundary, std::uint64_t>);
static_assert(std::is_trivially_copyable_v<PromptGeneratedBoundary>);

struct GrammarTriggerSpec {
    GrammarTriggerKind kind = GrammarTriggerKind::Token;
    std::string value;
    Token token{-1};
};

struct ChatSamplingMetadataSpec {
    std::string grammar;
    std::string grammar_root{"root"};
    bool grammar_lazy = false;
    bool prefill_grammar = true;
    std::string generation_prompt;
    std::vector<GrammarTriggerSpec> triggers;
    bool supports_thinking = false;
    std::string thinking_start_tag;
    std::vector<std::string> thinking_end_tags;
};

struct NormalizedSamplingSpec {
    std::uint32_t seed = kDefaultSamplingSeed;
    std::int32_t top_k = 0;
    std::int32_t penalty_last_n = -1;
    float temperature = 0.0F;
    float top_p = 0.0F;
    float presence_penalty = 0.0F;
    float frequency_penalty = 0.0F;
    float repeat_penalty = 1.0F;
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
    MirostatMode mirostat = MirostatMode::Disabled;
    float mirostat_entropy = 0.0F;
    float mirostat_learning_rate = 0.0F;
    bool enabled = false;
    bool ignore_eos = false;
    bool record_logprobs = false;
    bool indexed_draw = false;
    bool greedy_equivalent = true;
    std::vector<SamplerKind> effective_samplers;
    std::vector<std::string> dry_sequence_breakers;
    std::vector<LogitBias> logit_bias;
    ReasoningBudget reasoning_budget{ReasoningBudget::disabled()};
    bool has_grammar = false;
    bool has_reasoning_budget = false;
    bool grammar_lazy = false;
};

static_assert(std::is_nothrow_move_constructible_v<NormalizedSamplingSpec>);
static_assert(std::is_nothrow_move_assignable_v<NormalizedSamplingSpec>);

/// Validates and normalizes a plain `SamplingPolicy` (no chat metadata).
[[nodiscard]] std::expected<NormalizedSamplingSpec, ChatSamplingError>
validate_sampling_plan(const SamplingPolicy& policy);

/// Validates and normalizes `policy` together with chat `metadata`.
[[nodiscard]] std::expected<NormalizedSamplingSpec, ChatSamplingError>
validate_chat_sampling_plan(const SamplingPolicy& policy, const ChatSamplingMetadataSpec& metadata,
                            bool configure_reasoning);

struct BackendAttachEligibility {
    bool embeddings_context = false;
    bool has_chain = false;
    bool has_grammar = false;
    bool has_reasoning_budget = false;
    bool wants_logprobs = false;
    bool greedy_equivalent = false;

    friend constexpr bool operator==(const BackendAttachEligibility&,
                                     const BackendAttachEligibility&) = default;
};

static_assert(std::is_trivially_copyable_v<BackendAttachEligibility>);

/// Tracks the backend-offloaded sampler chain's one-shot attachment and retirement lifecycle.
class BackendSamplerState {
public:
    [[nodiscard]] constexpr BackendSamplerStatus status() const noexcept { return status_; }
    [[nodiscard]] constexpr bool verifying() const noexcept { return verifying_; }
    [[nodiscard]] constexpr bool row_invalid() const noexcept { return row_invalid_; }
    [[nodiscard]] constexpr std::uint64_t reuse_hit_count() const noexcept {
        return reuse_hit_count_;
    }
    [[nodiscard]] constexpr std::uint64_t rebuild_count() const noexcept { return rebuild_count_; }
    [[nodiscard]] constexpr std::uint64_t argmax_count() const noexcept { return argmax_count_; }

    [[nodiscard]] constexpr bool
    can_attach(const BackendAttachEligibility& eligibility) const noexcept {
        return status_ == BackendSamplerStatus::Detached && !verifying_ &&
               !eligibility.embeddings_context && eligibility.has_chain &&
               !eligibility.has_grammar && !eligibility.has_reasoning_budget &&
               !eligibility.wants_logprobs && eligibility.greedy_equivalent;
    }

    constexpr void mark_attached() noexcept {
        if (status_ == BackendSamplerStatus::Detached && !verifying_) {
            status_ = BackendSamplerStatus::Attached;
        }
    }

    constexpr void retire() noexcept {
        status_ = BackendSamplerStatus::Retired;
        row_invalid_ = true;
    }

    constexpr void begin_verifying() noexcept { verifying_ = true; }
    constexpr void clear_verifying() noexcept { verifying_ = false; }
    constexpr void mark_row_valid() noexcept { row_invalid_ = false; }
    constexpr void mark_row_invalid() noexcept { row_invalid_ = true; }

    [[nodiscard]] constexpr bool must_discard_processed_row(bool processed_row) const noexcept {
        return processed_row && (row_invalid_ || status_ != BackendSamplerStatus::Attached);
    }

    [[nodiscard]] constexpr bool can_reset_reusable(bool detach_on_reset) const noexcept {
        return !detach_on_reset && status_ != BackendSamplerStatus::Retired;
    }

    constexpr void reset_for_new_turn() noexcept {
        verifying_ = false;
        row_invalid_ = false;
    }

    constexpr void reset_for_new_session() noexcept {
        status_ = BackendSamplerStatus::Detached;
        verifying_ = false;
        row_invalid_ = true;
    }

    constexpr void record_reuse_hit() noexcept { ++reuse_hit_count_; }
    constexpr void record_rebuild() noexcept { ++rebuild_count_; }
    constexpr void record_argmax() noexcept { ++argmax_count_; }

private:
    BackendSamplerStatus status_ = BackendSamplerStatus::Detached;
    bool verifying_ = false;
    bool row_invalid_ = false;
    std::uint64_t reuse_hit_count_ = 0;
    std::uint64_t rebuild_count_ = 0;
    std::uint64_t argmax_count_ = 0;
};

static_assert(std::is_nothrow_default_constructible_v<BackendSamplerState>);
static_assert(std::is_trivially_copyable_v<BackendSamplerState>);

/// Tracks how much of the session token history the active sampler has accepted,
/// and distinguishes prompt tokens from generated tokens for grammar/reasoning tracking.
class SamplerHistoryCursor {
public:
    constexpr SamplerHistoryCursor() noexcept = default;
    explicit constexpr SamplerHistoryCursor(PromptGeneratedBoundary generated_start) noexcept
        : generated_start_{generated_start} {}

    [[nodiscard]] constexpr std::size_t accepted_count() const noexcept { return accepted_count_; }
    [[nodiscard]] constexpr PromptGeneratedBoundary generated_start() const noexcept {
        return generated_start_;
    }

    [[nodiscard]] constexpr std::span<const Token>
    pending_tokens(std::span<const Token> history) const noexcept {
        const std::size_t clamped = std::min(accepted_count_, history.size());
        return history.subspan(clamped);
    }

    [[nodiscard]] constexpr bool is_generated_at(std::size_t index) const noexcept {
        return static_cast<std::uint64_t>(index) >= generated_start_.get();
    }

    constexpr void advance(std::size_t count) noexcept {
        const std::size_t remaining = std::numeric_limits<std::size_t>::max() - accepted_count_;
        accepted_count_ += std::min(count, remaining);
    }

    constexpr void reset(PromptGeneratedBoundary generated_start) noexcept {
        accepted_count_ = 0;
        generated_start_ = generated_start;
    }

    friend constexpr bool operator==(const SamplerHistoryCursor&,
                                     const SamplerHistoryCursor&) = default;

private:
    std::size_t accepted_count_ = 0;
    PromptGeneratedBoundary generated_start_{PromptGeneratedBoundary::zero()};
};

static_assert(std::is_nothrow_default_constructible_v<SamplerHistoryCursor>);
static_assert(std::is_trivially_copyable_v<SamplerHistoryCursor>);

} // namespace skippy
