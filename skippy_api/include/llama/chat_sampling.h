#pragma once

// Native llama.cpp chat sampler wrapper over the public `llama.h` sampler C ABI.
//
// Ownership:
//   ChatSamplerError, ChatSamplerFailure, NativeGrammarTrigger,
//   NativeChatGrammarSpec, ChatSamplerConfig
//                        value types owning their strings and vectors
//   LlamaSamplerDeleter  deleter invoking `llama_sampler_free()`
//   ChatSampler          move-only owner of `chain_` and optional `grammar_`
//                        (`std::unique_ptr<llama_sampler, LlamaSamplerDeleter>`),
//                        cached `ArgmaxPlan`, and reusable `candidates_` scratch.
//                        Never retains `llama_vocab*` or `llama_context*` beyond
//                        a call. `policy()` and `last_candidates()` return
//                        views/references into owned storage valid until the
//                        next mutating call.
//
// Threading: `ChatSampler` is single-threaded; owner serialises every call on
// the sampler and any `llama_context` it is attached to.

#include "../argmax_sampling.h"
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

/// Trigger matching modes for lazy chat grammars (`common_grammar_trigger_type` values).
enum class NativeGrammarTriggerType : std::int32_t {
    Token = 0,
    Word = 1,
    Pattern = 2,
    PatternFull = 3,
};

/// One lazy-grammar trigger entry.
struct NativeGrammarTrigger {
    std::int32_t type = 0;
    std::string value;
    skippy::Token token{0};
};

/// Native grammar constraint specification for chat sampling.
struct NativeChatGrammarSpec {
    std::string grammar;
    std::string grammar_root{"root"};
    bool lazy = false;
    std::vector<NativeGrammarTrigger> triggers;
};

/// Full configuration for constructing a `ChatSampler`.
struct ChatSamplerConfig {
    skippy::SamplingPolicy policy;
    std::optional<NativeChatGrammarSpec> grammar;
    bool has_reasoning_budget = false;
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

    /// Accepts unconsumed tokens from `history` in order, feeding `grammar_`
    /// only for indices `>= generated_start()`.
    void accept_pending(std::span<const skippy::Token> history) noexcept;

    /// Samples one token from row `logits_index` of `ctx` using `vocab`,
    /// advancing accepted sampler state on success.
    // NOLINTBEGIN(bugprone-easily-swappable-parameters): logits_index precedes draw_index per prescribed ChatSampler::sample_ith API
    [[nodiscard]] std::expected<skippy::Token, ChatSamplerFailure>
    sample_ith(const llama_vocab& vocab, llama_context& ctx, std::int32_t logits_index,
               std::size_t draw_index);
    // NOLINTEND(bugprone-easily-swappable-parameters)

    /// Resets sampler state and accepted-token counters for a new turn starting at
    /// `generated_start`.
    void reset(std::uint64_t generated_start = 0) noexcept;

    /// True when this active chain can be reset and reused for `requested` without rebuilding.
    [[nodiscard]] bool can_reuse_for(const skippy::SamplingPolicy& requested,
                                     bool has_chat_metadata) const noexcept;

    /// If reusable for `requested`, resets the chain, updates stored policy/metadata,
    /// increments `reuse_hit_count()`, and returns true.
    [[nodiscard]] bool try_reuse(const skippy::SamplingPolicy& requested, bool has_chat_metadata,
                                 std::uint64_t generated_start = 0);

    void mark_verifying() noexcept { backend_verifying_ = true; }
    void clear_verifying() noexcept { backend_verifying_ = false; }
    void mark_row_valid() noexcept { backend_row_invalid_ = false; }
    void mark_row_invalid() noexcept { backend_row_invalid_ = true; }

    [[nodiscard]] explicit operator bool() const noexcept { return chain_ != nullptr; }
    [[nodiscard]] bool valid() const noexcept { return chain_ != nullptr; }

    /// View into `policy_`, valid until the next mutating call.
    [[nodiscard]] const skippy::SamplingPolicy& policy() const& noexcept { return policy_; }
    [[nodiscard]] const skippy::SamplingPolicy& policy() const&& SKIPPY_DELETE(
        "a temporary ChatSampler cannot hand out a reference to its policy");

    /// View into `candidates_` from the last `llama_sampler_apply`, valid until the next mutating
    /// call.
    [[nodiscard]] std::span<const llama_token_data> last_candidates() const& noexcept {
        return candidates_;
    }
    [[nodiscard]] std::span<const llama_token_data> last_candidates() const&& SKIPPY_DELETE(
        "a temporary ChatSampler cannot hand out a view of its candidate buffer");

    [[nodiscard]] bool has_grammar() const noexcept { return has_grammar_; }
    [[nodiscard]] bool has_chat_metadata() const noexcept { return has_chat_metadata_; }
    [[nodiscard]] bool indexed_draw() const noexcept { return indexed_draw_; }
    [[nodiscard]] bool argmax_eligible() const noexcept { return argmax_eligible_; }
    [[nodiscard]] bool backend_enabled() const noexcept { return backend_enabled_; }
    [[nodiscard]] bool backend_retired() const noexcept { return backend_retired_; }
    [[nodiscard]] bool backend_verifying() const noexcept { return backend_verifying_; }
    [[nodiscard]] bool backend_row_invalid() const noexcept { return backend_row_invalid_; }
    [[nodiscard]] std::uint64_t generated_start() const noexcept { return generated_start_; }
    [[nodiscard]] std::size_t accepted_count() const noexcept { return accepted_count_; }
    [[nodiscard]] std::uint64_t reuse_hit_count() const noexcept { return reuse_hit_count_; }
    [[nodiscard]] std::uint64_t argmax_count() const noexcept { return argmax_count_; }

    [[nodiscard]] llama_sampler* native() noexcept { return chain_.get(); }
    [[nodiscard]] const llama_sampler* native() const noexcept { return chain_.get(); }

private:
    struct InitState {
        LlamaSamplerPtr chain;
        LlamaSamplerPtr grammar;
        skippy::SamplingPolicy policy;
        skippy::ArgmaxPlan argmax_plan;
        bool argmax_eligible = false;
        bool has_grammar = false;
        bool has_chat_metadata = false;
        bool indexed_draw = false;
    };

    explicit ChatSampler(InitState&& state) noexcept;

    void accept_token_internal(llama_token token) noexcept;
    void set_indexed_draw_index(std::size_t draw_index) noexcept;

    LlamaSamplerPtr chain_;
    LlamaSamplerPtr grammar_;
    skippy::SamplingPolicy policy_;
    skippy::ArgmaxPlan argmax_plan_;
    std::vector<llama_token_data> candidates_;
    std::optional<llama_seq_id> attached_seq_id_;
    bool argmax_eligible_ = false;
    bool has_grammar_ = false;
    bool has_chat_metadata_ = false;
    bool indexed_draw_ = false;
    bool backend_enabled_ = false;
    bool backend_retired_ = false;
    bool backend_verifying_ = false;
    bool backend_row_invalid_ = false;
    std::uint64_t generated_start_ = 0;
    std::size_t accepted_count_ = 0;
    std::uint64_t reuse_hit_count_ = 0;
    std::uint64_t argmax_count_ = 0;
};

static_assert(!std::is_default_constructible_v<ChatSampler>);
static_assert(!std::is_copy_constructible_v<ChatSampler>);
static_assert(!std::is_copy_assignable_v<ChatSampler>);
static_assert(std::is_nothrow_move_constructible_v<ChatSampler>);
static_assert(std::is_nothrow_move_assignable_v<ChatSampler>);
static_assert(std::is_nothrow_destructible_v<ChatSampler>);

} // namespace skippy::llama
