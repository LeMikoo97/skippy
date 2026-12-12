#pragma once

// Native llama.cpp chat sampler wrapper over the public `llama.h` sampler C ABI.
//
// Ownership:
//   ChatSamplerError, ChatSamplerFailure, ReasoningBudgetState,
//   ReasoningBudgetSamplerSpec, ChatSamplerConfig
//                        value types owning their strings and vectors
//   LlamaSamplerDeleter  deleter invoking `llama_sampler_free()`
//   ChatSampler          move-only owner of `chain_`, optional `grammar_`, and
//                        optional `reasoning_budget_`
//                        (`std::unique_ptr<llama_sampler, LlamaSamplerDeleter>`),
//                        `NormalizedSamplingSpec`, `BackendSamplerState`,
//                        `SamplerHistoryCursor`, cached `ArgmaxPlan`, and reusable
//                        `candidates_` scratch. Never retains `llama_vocab*` or
//                        `llama_context*` beyond a call. `policy()`, `spec()`,
//                        and `last_candidates()` return views/references into
//                        owned storage valid until the next mutating call.
//
// Threading: `ChatSampler` is single-threaded; owner serialises every call on
// the sampler and any `llama_context` it is attached to.

#include "../argmax_sampling.h"
#include "../chat_sampling.h"
#include "../receipts_draw.h"
#include "../sampling_policy.h"
#include "../types.h"
#include "llama.h"
#include "skippy/poison.h"

#include <cstddef>
#include <cstdint>
#include <expected>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <type_traits>
#include <vector>

namespace skippy::llama {

/// Why a native chat sampler operation failed.
enum class ChatSamplerError : std::uint8_t {
    InvalidArgument,
    Unsupported,
    InitFailed,
    BackendAttachFailed,
    SamplingFailed,
    Exhausted,
};

/// A chat sampler failure and the message explaining it.
struct ChatSamplerFailure {
    ChatSamplerError code = ChatSamplerError::InvalidArgument;
    std::string message;
};

static_assert(std::is_nothrow_move_constructible_v<ChatSamplerFailure>);

/// Deleter for owning `llama_sampler*` handles via `std::unique_ptr`.
struct LlamaSamplerDeleter {
    // NOLINTNEXTLINE(skippy-no-raw-pointer): C ABI deleter for std::unique_ptr<llama_sampler, LlamaSamplerDeleter>
    void operator()(llama_sampler* smpl) const noexcept;
};

using LlamaSamplerPtr = std::unique_ptr<llama_sampler, LlamaSamplerDeleter>;

/// State of a `llama_sampler_i` reasoning-budget state machine.
enum class ReasoningBudgetState : std::uint8_t {
    Idle,
    Counting,
    Forcing,
    WaitingUtf8,
    Done,
};

/// Configuration for building a standalone `llama_sampler` reasoning-budget stage.
struct ReasoningBudgetSamplerSpec {
    std::vector<std::vector<skippy::Token>> start_sequences;
    std::vector<std::vector<skippy::Token>> end_sequences;
    std::vector<skippy::Token> forced_tokens;
    skippy::ReasoningBudget budget{skippy::ReasoningBudget::disabled()};
    ReasoningBudgetState initial_state = ReasoningBudgetState::Idle;
};

/// Constructs a standalone `llama_sampler_i` reasoning-budget sampler without UTF-8 lookup
/// (all tokens treated as UTF-8 boundary complete).
[[nodiscard]] LlamaSamplerPtr make_reasoning_budget_sampler(const ReasoningBudgetSamplerSpec& spec);

/// Constructs a standalone `llama_sampler_i` reasoning-budget sampler with UTF-8 piece boundary
/// detection precomputed from `vocab` (retains no `llama_vocab*` beyond this call).
[[nodiscard]] LlamaSamplerPtr make_reasoning_budget_sampler(const llama_vocab& vocab,
                                                            const ReasoningBudgetSamplerSpec& spec);

/// Queries the current state of a reasoning-budget sampler (returns `Idle` for any other sampler).
[[nodiscard]] ReasoningBudgetState reasoning_budget_state(const llama_sampler& sampler) noexcept;

/// Returns the end sequence that transitioned a reasoning-budget sampler to `Done`, if any.
[[nodiscard]] std::optional<std::span<const skippy::Token>>
reasoning_budget_end_match(const llama_sampler& sampler) noexcept;
[[nodiscard]] std::optional<std::span<const skippy::Token>>
reasoning_budget_end_match(const llama_sampler&&)
    SKIPPY_DELETE("a temporary llama_sampler cannot hand out a view of its end match");

/// Manually forces a `Counting` reasoning-budget sampler into `Forcing`.
[[nodiscard]] bool force_reasoning_budget(llama_sampler& sampler) noexcept;

/// Full configuration for constructing a `ChatSampler`.
struct ChatSamplerConfig {
    skippy::SamplingPolicy policy;
    std::optional<skippy::ChatSamplingMetadataSpec> chat_metadata;
    bool configure_reasoning = true;
};

/// Move-only owner of a `llama_sampler` chain, optional grammar sampler, and
/// reusable sampling buffers.
class ChatSampler {
public:
    ChatSampler() = delete;
    ChatSampler(const ChatSampler&) = delete;
    ChatSampler& operator=(const ChatSampler&) = delete;
    ChatSampler(ChatSampler&& other) noexcept;
    ChatSampler& operator=(ChatSampler&& other) noexcept;
    ~ChatSampler() noexcept = default;

    /// Validates `config` and constructs a sampler chain for `vocab`.
    [[nodiscard]] static std::expected<ChatSampler, ChatSamplerFailure>
    create(const llama_vocab& vocab, const ChatSamplerConfig& config);

    /// Attaches the sampler chain to `ctx` on `seq_id` when eligible for backend
    /// sampling. Returns true when attached on the backend, false when left on CPU.
    [[nodiscard]] bool attach_to_context(llama_context& ctx, llama_seq_id seq_id) noexcept;

    /// Synchronises `ctx`, clones the sampler chain onto fresh CPU nodes, and
    /// detaches backend sampling from `seq_id`.
    [[nodiscard]] std::expected<void, ChatSamplerFailure> retire_from_context(llama_context& ctx,
                                                                              llama_seq_id seq_id);

    /// Accepts unconsumed tokens from `history` in order, feeding `grammar_` and
    /// `reasoning_budget_` only for indices `>= generated_start().get()`.
    void accept_pending(std::span<const skippy::Token> history) noexcept;

    /// Samples one token from row `logits_index` of `ctx` using `vocab`,
    /// advancing accepted sampler state on success.
    // NOLINTBEGIN(bugprone-easily-swappable-parameters): logits_index precedes draw_index per prescribed ChatSampler::sample_ith API
    [[nodiscard]] std::expected<skippy::Token, ChatSamplerFailure>
    sample_ith(const llama_vocab& vocab, llama_context& ctx, std::int32_t logits_index,
               std::size_t draw_index);
    // NOLINTEND(bugprone-easily-swappable-parameters)

    /// Manually transitions an active `Counting` reasoning-budget sampler to `Forcing`.
    [[nodiscard]] bool force_reasoning_budget() noexcept;

    /// Resets sampler state and accepted-token counters for a new turn starting at
    /// `generated_start`.
    void reset(skippy::PromptGeneratedBoundary generated_start =
                   skippy::PromptGeneratedBoundary::zero()) noexcept;

    /// True when this active chain can be reset and reused for `requested` without rebuilding.
    [[nodiscard]] bool can_reuse_for(const skippy::SamplingPolicy& requested,
                                     bool has_chat_metadata) const noexcept;

    /// If reusable for `requested`, resets the chain, updates stored policy/spec,
    /// increments `reuse_hit_count()`, and returns true.
    [[nodiscard]] bool try_reuse(
        const skippy::SamplingPolicy& requested, bool has_chat_metadata,
        skippy::PromptGeneratedBoundary generated_start = skippy::PromptGeneratedBoundary::zero());

    void mark_verifying() noexcept { backend_state_.begin_verifying(); }
    void clear_verifying() noexcept { backend_state_.clear_verifying(); }
    void mark_row_valid() noexcept { backend_state_.mark_row_valid(); }
    void mark_row_invalid() noexcept { backend_state_.mark_row_invalid(); }

    [[nodiscard]] explicit operator bool() const noexcept { return chain_ != nullptr; }
    [[nodiscard]] bool valid() const noexcept { return chain_ != nullptr; }

    /// View into `policy_`, valid until the next mutating call.
    [[nodiscard]] const skippy::SamplingPolicy& policy() const& noexcept { return policy_; }
    [[nodiscard]] const skippy::SamplingPolicy& policy() const&& SKIPPY_DELETE(
        "a temporary ChatSampler cannot hand out a reference to its policy");

    /// View into `spec_`, valid until the next mutating call.
    [[nodiscard]] const skippy::NormalizedSamplingSpec& spec() const& noexcept { return spec_; }
    [[nodiscard]] const skippy::NormalizedSamplingSpec& spec() const&& SKIPPY_DELETE(
        "a temporary ChatSampler cannot hand out a reference to its normalized spec");

    /// View into `candidates_` from the last `llama_sampler_apply`, valid until the next mutating
    /// call.
    [[nodiscard]] std::span<const llama_token_data> last_candidates() const& noexcept {
        return candidates_;
    }
    [[nodiscard]] std::span<const llama_token_data> last_candidates() const&& SKIPPY_DELETE(
        "a temporary ChatSampler cannot hand out a view of its candidate buffer");

    [[nodiscard]] bool has_grammar() const noexcept { return spec_.has_grammar; }
    [[nodiscard]] bool grammar_lazy() const noexcept { return spec_.grammar_lazy; }
    [[nodiscard]] bool has_reasoning_budget() const noexcept { return spec_.has_reasoning_budget; }
    [[nodiscard]] skippy::ReasoningBudget reasoning_budget() const noexcept {
        return spec_.reasoning_budget;
    }
    [[nodiscard]] ReasoningBudgetState reasoning_budget_state() const noexcept;
    [[nodiscard]] bool has_chat_metadata() const noexcept { return has_chat_metadata_; }
    [[nodiscard]] bool indexed_draw() const noexcept { return indexed_draw_; }
    [[nodiscard]] bool argmax_eligible() const noexcept { return argmax_eligible_; }
    [[nodiscard]] skippy::BackendSamplerState backend_state() const noexcept {
        return backend_state_;
    }
    [[nodiscard]] bool backend_enabled() const noexcept {
        return backend_state_.status() == skippy::BackendSamplerStatus::Attached;
    }
    [[nodiscard]] bool backend_retired() const noexcept {
        return backend_state_.status() == skippy::BackendSamplerStatus::Retired;
    }
    [[nodiscard]] bool backend_verifying() const noexcept { return backend_state_.verifying(); }
    [[nodiscard]] bool backend_row_invalid() const noexcept { return backend_state_.row_invalid(); }
    [[nodiscard]] skippy::SamplerHistoryCursor history_cursor() const noexcept {
        return history_cursor_;
    }
    [[nodiscard]] skippy::PromptGeneratedBoundary generated_start() const noexcept {
        return history_cursor_.generated_start();
    }
    [[nodiscard]] std::size_t accepted_count() const noexcept {
        return history_cursor_.accepted_count();
    }
    [[nodiscard]] std::uint64_t reuse_hit_count() const noexcept {
        return backend_state_.reuse_hit_count();
    }
    [[nodiscard]] std::uint64_t argmax_count() const noexcept {
        return backend_state_.argmax_count();
    }

    [[nodiscard]] llama_sampler* native() noexcept { return chain_.get(); }
    [[nodiscard]] const llama_sampler* native() const noexcept { return chain_.get(); }

private:
    struct InitState {
        LlamaSamplerPtr chain;
        LlamaSamplerPtr grammar;
        LlamaSamplerPtr reasoning_budget;
        skippy::SamplingPolicy policy;
        skippy::NormalizedSamplingSpec spec;
        skippy::ArgmaxPlan argmax_plan;
        std::vector<llama_token> prefill_tokens;
        std::vector<llama_token> biased_tokens;
        std::size_t top_k_prefix = 0;
        bool argmax_eligible = false;
        bool has_chat_metadata = false;
        bool indexed_draw = false;
        bool prefill_grammar = false;
        bool has_non_finite_bias = false;
    };

    explicit ChatSampler(InitState&& state) noexcept;

    [[nodiscard]] bool grammar_should_apply_internal() const noexcept;
    void replay_prefill_tokens() noexcept;
    void accept_token_internal(llama_token token) noexcept;
    void set_indexed_draw_index(std::size_t draw_index) noexcept;

    LlamaSamplerPtr chain_;
    LlamaSamplerPtr grammar_;
    LlamaSamplerPtr reasoning_budget_;
    skippy::SamplingPolicy policy_;
    skippy::NormalizedSamplingSpec spec_;
    skippy::ArgmaxPlan argmax_plan_;
    std::vector<llama_token> prefill_tokens_;
    std::vector<llama_token> biased_tokens_;
    std::vector<llama_token> kept_scratch_;
    std::vector<llama_token_data> candidates_;
    std::size_t top_k_prefix_ = 0;
    std::optional<llama_seq_id> attached_seq_id_;
    skippy::BackendSamplerState backend_state_;
    skippy::SamplerHistoryCursor history_cursor_;
    bool argmax_eligible_ = false;
    bool has_chat_metadata_ = false;
    bool indexed_draw_ = false;
    bool prefill_grammar_ = false;
    bool has_non_finite_bias_ = false;
};

static_assert(!std::is_default_constructible_v<ChatSampler>);
static_assert(!std::is_copy_constructible_v<ChatSampler>);
static_assert(!std::is_copy_assignable_v<ChatSampler>);
static_assert(std::is_nothrow_move_constructible_v<ChatSampler>);
static_assert(std::is_nothrow_move_assignable_v<ChatSampler>);
static_assert(std::is_nothrow_destructible_v<ChatSampler>);

} // namespace skippy::llama
