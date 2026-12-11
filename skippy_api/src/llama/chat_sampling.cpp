#include "llama/chat_sampling.h"

#include "skippy/narrow.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <expected>
#include <limits>
#include <memory>
#include <optional>
#include <ranges>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace skippy::llama {
namespace {

constexpr std::string_view kRegexSpecialChars = ".^$|()*+?[]{}\\";
constexpr std::int32_t kMirostatM = 100;

struct IndexedDrawState {
    skippy::ReceiptDrawSeed seed;
    skippy::ReceiptDrawIndex index;
    std::vector<skippy::ReceiptTokenCandidate> scratch;
};

[[nodiscard]] std::unexpected<ChatSamplerFailure> fail(ChatSamplerError code, std::string message) {
    return std::unexpected(ChatSamplerFailure{.code = code, .message = std::move(message)});
}

// NOLINTBEGIN(skippy-no-raw-pointer): llama_sampler_i C ABI callbacks and borrowed native C handles

const char* indexed_draw_name(const llama_sampler* /*smpl*/) noexcept {
    return "skippy-indexed-draw";
}

void indexed_draw_apply(llama_sampler* smpl, llama_token_data_array* cur_p) {
    if (cur_p == nullptr) return;
    if (cur_p->size == 0 || smpl == nullptr || smpl->ctx == nullptr) {
        cur_p->selected = -1;
        return;
    }
    auto* const state = static_cast<IndexedDrawState*>(smpl->ctx);
    const std::span<llama_token_data> native_candidates{cur_p->data, cur_p->size};
    state->scratch.resize(native_candidates.size());
    std::ranges::transform(native_candidates, state->scratch.begin(),
                           [](const llama_token_data& item) noexcept {
                               return skippy::ReceiptTokenCandidate{
                                   .id = skippy::Token{item.id},
                                   .logit = item.logit,
                                   .p = item.p,
                               };
                           });

    const skippy::ReceiptDrawUniform uniform =
        skippy::receipt_draw_uniform(state->seed, state->index);
    const auto picked = skippy::receipt_draw_pick(state->scratch, uniform);
    if (!picked) {
        cur_p->selected = -1;
        return;
    }

    std::ranges::for_each(std::views::zip(native_candidates, state->scratch), [](auto&& pair) {
        auto&& [dst, src] = pair;
        dst.p = src.p;
    });
    const auto selected = skippy::narrow<std::int64_t>(*picked);
    cur_p->selected = selected.value_or(-1);
}

void indexed_draw_reset(llama_sampler* smpl) noexcept {
    if (smpl != nullptr && smpl->ctx != nullptr) {
        static_cast<IndexedDrawState*>(smpl->ctx)->index = skippy::ReceiptDrawIndex::zero();
    }
}

llama_sampler* indexed_draw_clone(const llama_sampler* smpl);

void indexed_draw_free(llama_sampler* smpl) noexcept {
    if (smpl != nullptr) {
        delete static_cast<IndexedDrawState*>(smpl->ctx);
        smpl->ctx = nullptr;
    }
}

constexpr llama_sampler_i kIndexedDrawIface = {
    .name = indexed_draw_name,
    .accept = nullptr,
    .apply = indexed_draw_apply,
    .reset = indexed_draw_reset,
    .clone = indexed_draw_clone,
    .free = indexed_draw_free,
    .backend_init = nullptr,
    .backend_accept = nullptr,
    .backend_apply = nullptr,
    .backend_set_input = nullptr,
    .backend_reset = nullptr,
    .copy_state = nullptr,
};

[[nodiscard]] LlamaSamplerPtr make_indexed_draw_sampler(skippy::ReceiptDrawSeed seed,
                                                        skippy::ReceiptDrawIndex index) {
    auto state = std::make_unique<IndexedDrawState>(IndexedDrawState{
        .seed = seed,
        .index = index,
        .scratch = {},
    });
    LlamaSamplerPtr sampler{
        llama_sampler_init(const_cast<llama_sampler_i*>(&kIndexedDrawIface), state.get())};
    if (sampler) {
        // Ownership transferred to llama_sampler via state.get() above.
        if (state.release() == nullptr) return nullptr;
    }
    return sampler;
}

llama_sampler* indexed_draw_clone(const llama_sampler* smpl) {
    if (smpl == nullptr || smpl->ctx == nullptr) return nullptr;
    const auto* const state = static_cast<const IndexedDrawState*>(smpl->ctx);
    return make_indexed_draw_sampler(state->seed, state->index).release();
}

// NOLINTEND(skippy-no-raw-pointer)

[[nodiscard]] std::string regex_escape(std::string_view word) {
    std::string escaped;
    escaped.reserve(word.size());
    std::ranges::for_each(word, [&](char ch) {
        if (kRegexSpecialChars.contains(ch)) {
            escaped.push_back('\\');
        }
        escaped.push_back(ch);
    });
    return escaped;
}

[[nodiscard]] std::string anchor_pattern_full(std::string_view pattern) {
    if (pattern.empty()) return "^$";
    std::string anchored;
    anchored.reserve(pattern.size() + 2U);
    if (pattern.front() != '^') anchored.push_back('^');
    anchored.append(pattern);
    if (pattern.back() != '$') anchored.push_back('$');
    return anchored;
}

[[nodiscard]] std::expected<void, ChatSamplerFailure>
collect_lazy_triggers(std::span<const NativeGrammarTrigger> triggers,
                      std::vector<std::string>& trigger_patterns,
                      std::vector<llama_token>& trigger_tokens) {
    trigger_patterns.reserve(triggers.size());
    trigger_tokens.reserve(triggers.size());

    std::expected<void, ChatSamplerFailure> status;
    std::ranges::for_each(triggers, [&](const NativeGrammarTrigger& trigger) {
        if (!status) return;
        switch (trigger.type) {
        case std::to_underlying(NativeGrammarTriggerType::Token):
            trigger_tokens.push_back(std::to_underlying(trigger.token));
            break;
        case std::to_underlying(NativeGrammarTriggerType::Word):
            trigger_patterns.push_back(regex_escape(trigger.value));
            break;
        case std::to_underlying(NativeGrammarTriggerType::Pattern):
            trigger_patterns.push_back(trigger.value);
            break;
        case std::to_underlying(NativeGrammarTriggerType::PatternFull):
            trigger_patterns.push_back(anchor_pattern_full(trigger.value));
            break;
        default:
            status = fail(ChatSamplerError::InvalidArgument, "unknown chat grammar trigger type");
            break;
        }
    });
    return status;
}

[[nodiscard]] std::expected<LlamaSamplerPtr, ChatSamplerFailure>
build_grammar_sampler(const llama_vocab& vocab, const NativeChatGrammarSpec& spec) {
    if (spec.grammar.starts_with("%llguidance")) {
        return fail(ChatSamplerError::Unsupported,
                    "llguidance grammars are not supported by native ChatSampler");
    }
    if (spec.grammar_root.empty()) {
        return fail(ChatSamplerError::InvalidArgument, "chat grammar root cannot be empty");
    }

    if (!spec.lazy) {
        LlamaSamplerPtr grammar{
            llama_sampler_init_grammar(&vocab, spec.grammar.c_str(), spec.grammar_root.c_str())};
        if (!grammar) {
            return fail(ChatSamplerError::InitFailed, "failed to parse chat grammar");
        }
        return grammar;
    }

    std::vector<std::string> trigger_patterns;
    std::vector<llama_token> trigger_tokens;
    if (auto res = collect_lazy_triggers(spec.triggers, trigger_patterns, trigger_tokens); !res) {
        return std::unexpected(res.error());
    }

    // NOLINTBEGIN(skippy-no-raw-pointer): C ABI string array for llama_sampler_init_grammar_lazy_patterns
    auto trigger_patterns_c =
        trigger_patterns |
        std::views::transform([](const std::string& pattern) noexcept { return pattern.c_str(); }) |
        std::ranges::to<std::vector>();

    LlamaSamplerPtr grammar{llama_sampler_init_grammar_lazy_patterns(
        &vocab, spec.grammar.c_str(), spec.grammar_root.c_str(),
        trigger_patterns_c.empty() ? nullptr : trigger_patterns_c.data(), trigger_patterns_c.size(),
        trigger_tokens.empty() ? nullptr : trigger_tokens.data(), trigger_tokens.size())};
    // NOLINTEND(skippy-no-raw-pointer)
    if (!grammar) {
        return fail(ChatSamplerError::InitFailed, "failed to parse lazy chat grammar");
    }
    return grammar;
}

[[nodiscard]] std::expected<void, ChatSamplerFailure>
append_stage(LlamaSamplerPtr& chain, LlamaSamplerPtr stage, std::string_view stage_name) {
    if (!stage) {
        return fail(ChatSamplerError::InitFailed,
                    "failed to initialize sampler stage: " + std::string{stage_name});
    }
    llama_sampler_chain_add(chain.get(), stage.release());
    return {};
}

[[nodiscard]] std::vector<skippy::Token> read_suppressed_tokens(const llama_vocab& vocab) {
    std::int32_t count = 0;
    // NOLINTNEXTLINE(skippy-no-raw-pointer): borrowed C ABI pointer from llama_vocab_get_suppress_tokens
    const llama_token* const suppressed = llama_vocab_get_suppress_tokens(&vocab, &count);
    if (suppressed == nullptr || count <= 0) return {};
    const auto n = skippy::narrow<std::size_t>(count);
    if (!n) return {};
    return std::span<const llama_token>{suppressed, *n} |
           std::views::transform([](llama_token id) noexcept { return skippy::Token{id}; }) |
           std::ranges::to<std::vector>();
}

[[nodiscard]] std::vector<skippy::Token> read_eog_tokens(const llama_vocab& vocab,
                                                         std::int32_t n_vocab) {
    std::vector<skippy::Token> tokens;
    std::ranges::for_each(std::views::iota(llama_token{0}, n_vocab), [&](llama_token token) {
        if (llama_vocab_is_eog(&vocab, token)) {
            tokens.push_back(skippy::Token{token});
        }
    });
    return tokens;
}

[[nodiscard]] std::expected<std::vector<skippy::SamplerKind>, ChatSamplerFailure>
validate_policy_and_grammar(const llama_vocab& vocab, const ChatSamplerConfig& config,
                            bool has_grammar, bool effective_ignore_eos) {
    const skippy::SamplingPolicy& policy = config.policy;
    if (config.has_reasoning_budget || policy.reasoning_budget_tokens >= 0) {
        return fail(ChatSamplerError::Unsupported,
                    "reasoning budget enforcement requires Phase B runtime integration");
    }
    if (!skippy::mirostat_mode_from_raw(std::to_underlying(policy.mirostat_mode))) {
        return fail(ChatSamplerError::InvalidArgument, "unknown Skippy mirostat mode");
    }
    if (policy.logit_bias.size() > skippy::kMaxLogitBias) {
        return fail(ChatSamplerError::InvalidArgument, "logit_bias count exceeds maximum");
    }
    if (policy.dry_sequence_breakers.size() > skippy::kMaxDrySequenceBreakers) {
        return fail(ChatSamplerError::InvalidArgument,
                    "dry_sequence_breakers count exceeds maximum");
    }
    if (std::ranges::any_of(policy.dry_sequence_breakers, [](const std::string& breaker) noexcept {
            return breaker.size() > skippy::kMaxDrySequenceBreakerBytes;
        })) {
        return fail(ChatSamplerError::InvalidArgument,
                    "dry sequence breaker length exceeds maximum");
    }
    if (has_grammar && effective_ignore_eos) {
        return fail(
            ChatSamplerError::InvalidArgument,
            "ignore_eos cannot be combined with a grammar; grammar completion requires EOG");
    }
    if (has_grammar &&
        std::ranges::any_of(policy.logit_bias, [&](const skippy::LogitBias& entry) noexcept {
            return std::isinf(entry.bias) && entry.bias < 0.0F &&
                   llama_vocab_is_eog(&vocab, std::to_underlying(entry.token));
        })) {
        return fail(ChatSamplerError::InvalidArgument,
                    "EOG tokens cannot be banned when a grammar is set");
    }

    auto effective_samplers = skippy::resolve_effective_samplers(policy);
    if (!effective_samplers) {
        return fail(ChatSamplerError::InvalidArgument, "sampler count exceeds maximum");
    }
    const bool valid_kinds = std::ranges::all_of(*effective_samplers, [](skippy::SamplerKind kind) {
        const auto raw = skippy::narrow<std::uint32_t>(std::to_underlying(kind));
        return raw && skippy::sampler_kind_from_raw(*raw).has_value();
    });
    if (!valid_kinds) {
        return fail(ChatSamplerError::InvalidArgument, "unknown Skippy sampler kind");
    }

    if (policy.flags.enabled && !skippy::is_greedy_equivalent(policy)) {
        const float effective_repeat = policy.repeat_penalty == 0.0F ? 1.0F : policy.repeat_penalty;
        if (!std::isfinite(effective_repeat) || effective_repeat <= 0.0F ||
            !std::isfinite(1.0F / effective_repeat)) {
            return fail(ChatSamplerError::InvalidArgument,
                        "repeat_penalty must be finite and greater than 0");
        }
        if (!std::isfinite(policy.frequency_penalty) || !std::isfinite(policy.presence_penalty)) {
            return fail(ChatSamplerError::InvalidArgument,
                        "frequency_penalty and presence_penalty must be finite");
        }
    }

    return *effective_samplers;
}

[[nodiscard]] std::expected<void, ChatSamplerFailure>
append_one_sampler_kind(LlamaSamplerPtr& chain, const llama_vocab& vocab, std::int32_t n_vocab,
                        const skippy::SamplingPolicy& policy, std::uint32_t llama_seed,
                        skippy::SamplerKind kind) {
    switch (kind) {
    case skippy::SamplerKind::penalties: {
        const std::int32_t penalty_last_n = policy.penalty_last_n == 0 ? -1 : policy.penalty_last_n;
        const float repeat_penalty = policy.repeat_penalty == 0.0F ? 1.0F : policy.repeat_penalty;
        return append_stage(chain,
                            LlamaSamplerPtr{llama_sampler_init_penalties(
                                n_vocab, penalty_last_n, repeat_penalty, policy.frequency_penalty,
                                policy.presence_penalty)},
                            "penalties");
    }
    case skippy::SamplerKind::dry: {
        // NOLINTBEGIN(skippy-no-raw-pointer): C ABI string array for llama_sampler_init_dry
        auto breakers_c =
            policy.dry_sequence_breakers |
            std::views::transform([](const std::string& s) noexcept { return s.c_str(); }) |
            std::ranges::to<std::vector>();
        return append_stage(
            chain,
            LlamaSamplerPtr{llama_sampler_init_dry(
                &vocab, policy.dry_multiplier, policy.dry_base, policy.dry_allowed_length,
                policy.dry_penalty_last_n, breakers_c.empty() ? nullptr : breakers_c.data(),
                breakers_c.size())},
            "dry");
        // NOLINTEND(skippy-no-raw-pointer)
    }
    case skippy::SamplerKind::top_n_sigma:
        return append_stage(chain,
                            LlamaSamplerPtr{llama_sampler_init_top_n_sigma(policy.top_nsigma)},
                            "top_n_sigma");
    case skippy::SamplerKind::top_k:
        return append_stage(chain, LlamaSamplerPtr{llama_sampler_init_top_k(policy.top_k)},
                            "top_k");
    case skippy::SamplerKind::typical_p:
        return append_stage(chain, LlamaSamplerPtr{llama_sampler_init_typical(policy.typical_p, 0)},
                            "typical_p");
    case skippy::SamplerKind::top_p:
        return append_stage(chain, LlamaSamplerPtr{llama_sampler_init_top_p(policy.top_p, 0)},
                            "top_p");
    case skippy::SamplerKind::min_p:
        return append_stage(chain, LlamaSamplerPtr{llama_sampler_init_min_p(policy.min_p, 0)},
                            "min_p");
    case skippy::SamplerKind::xtc:
        return append_stage(chain,
                            LlamaSamplerPtr{llama_sampler_init_xtc(
                                policy.xtc_probability, policy.xtc_threshold, 0, llama_seed)},
                            "xtc");
    case skippy::SamplerKind::temperature:
        return append_stage(
            chain,
            LlamaSamplerPtr{llama_sampler_init_temp_ext(policy.temperature, policy.dynatemp_range,
                                                        policy.dynatemp_exponent)},
            "temp_ext");
    }
    return fail(ChatSamplerError::InvalidArgument, "unknown Skippy sampler kind");
}

[[nodiscard]] std::expected<void, ChatSamplerFailure>
append_mirostat_stages(LlamaSamplerPtr& chain, std::int32_t n_vocab,
                       const skippy::SamplingPolicy& policy, std::uint32_t llama_seed) {
    if (auto res =
            append_stage(chain,
                         LlamaSamplerPtr{llama_sampler_init_temp_ext(
                             policy.temperature, policy.dynatemp_range, policy.dynatemp_exponent)},
                         "temp_ext");
        !res) {
        return res;
    }
    if (policy.mirostat_mode == skippy::MirostatMode::V1) {
        return append_stage(chain,
                            LlamaSamplerPtr{llama_sampler_init_mirostat(
                                n_vocab, llama_seed, policy.mirostat_entropy,
                                policy.mirostat_learning_rate, kMirostatM)},
                            "mirostat");
    }
    return append_stage(chain,
                        LlamaSamplerPtr{llama_sampler_init_mirostat_v2(
                            llama_seed, policy.mirostat_entropy, policy.mirostat_learning_rate)},
                        "mirostat_v2");
}

[[nodiscard]] bool ends_with_greedy_selector(std::span<const skippy::SamplerKind> samplers,
                                             const skippy::SamplingPolicy& policy) noexcept {
    if (samplers.empty()) return false;
    const skippy::SamplerKind last = samplers.back();
    if (last == skippy::SamplerKind::temperature) {
        return policy.temperature <= 0.0F && policy.dynatemp_range <= 0.0F;
    }
    return last == skippy::SamplerKind::top_k && policy.top_k == 1;
}

[[nodiscard]] std::expected<void, ChatSamplerFailure>
append_configured_stages(LlamaSamplerPtr& chain, const llama_vocab& vocab, std::int32_t n_vocab,
                         const skippy::SamplingPolicy& policy,
                         std::span<const skippy::SamplerKind> effective_samplers,
                         std::uint32_t llama_seed, bool& indexed_draw_out) {
    if (policy.mirostat_mode != skippy::MirostatMode::Disabled) {
        return append_mirostat_stages(chain, n_vocab, policy, llama_seed);
    }

    std::expected<void, ChatSamplerFailure> stage_status;
    std::ranges::for_each(effective_samplers, [&](skippy::SamplerKind kind) {
        if (!stage_status) return;
        stage_status = append_one_sampler_kind(chain, vocab, n_vocab, policy, llama_seed, kind);
    });
    if (!stage_status) return stage_status;

    if (ends_with_greedy_selector(effective_samplers, policy)) {
        return append_stage(chain, LlamaSamplerPtr{llama_sampler_init_greedy()}, "greedy");
    }
    if (policy.flags.indexed_draw) {
        indexed_draw_out = true;
        return append_stage(
            chain,
            make_indexed_draw_sampler(skippy::ReceiptDrawSeed::from_u32(policy.seed),
                                      skippy::ReceiptDrawIndex::zero()),
            "indexed_draw");
    }
    return append_stage(chain, LlamaSamplerPtr{llama_sampler_init_dist(llama_seed)}, "dist");
}

[[nodiscard]] std::expected<std::vector<skippy::LogitBias>, ChatSamplerFailure>
append_merged_logit_biases(LlamaSamplerPtr& chain, const llama_vocab& vocab, std::int32_t n_vocab,
                           const skippy::SamplingPolicy& policy, bool honor_chat_params,
                           bool effective_ignore_eos) {
    const std::span<const skippy::LogitBias> user_biases =
        honor_chat_params ? std::span<const skippy::LogitBias>{policy.logit_bias}
                          : std::span<const skippy::LogitBias>{};
    const std::vector<skippy::Token> suppressed = read_suppressed_tokens(vocab);
    const std::vector<skippy::Token> eog =
        effective_ignore_eos ? read_eog_tokens(vocab, n_vocab) : std::vector<skippy::Token>{};
    std::vector<skippy::LogitBias> merged_biases =
        skippy::merge_suppressed_token_biases(user_biases, suppressed, eog, effective_ignore_eos);

    if (merged_biases.empty()) return merged_biases;

    const auto native_biases = merged_biases |
                               std::views::transform([](const skippy::LogitBias& entry) noexcept {
                                   return llama_logit_bias{
                                       .token = std::to_underlying(entry.token),
                                       .bias = entry.bias,
                                   };
                               }) |
                               std::ranges::to<std::vector>();
    const auto n_biases = skippy::narrow<std::int32_t>(native_biases.size());
    if (!n_biases) {
        return fail(ChatSamplerError::InvalidArgument, "merged logit_bias count overflows int32");
    }
    if (auto res = append_stage(chain,
                                LlamaSamplerPtr{llama_sampler_init_logit_bias(
                                    n_vocab, *n_biases, native_biases.data())},
                                "logit_bias");
        !res) {
        return std::unexpected(res.error());
    }
    return merged_biases;
}

// NOLINTBEGIN(skippy-no-raw-pointer): borrowed native logit/probability/candidate arrays from llama_context
struct SampledBuffers {
    const float* backend_probs = nullptr;
    const float* backend_logits = nullptr;
    const float* raw_logits = nullptr;
};

[[nodiscard]] bool populate_candidates(const llama_vocab& vocab, llama_context& ctx,
                                       std::int32_t logits_index, const SampledBuffers& buffers,
                                       std::vector<llama_token_data>& candidates) {
    if (buffers.backend_probs != nullptr) {
        const std::uint32_t count = llama_get_sampled_probs_count_ith(&ctx, logits_index);
        const llama_token* const ids = llama_get_sampled_candidates_ith(&ctx, logits_index);
        if (count == 0 || ids == nullptr || buffers.backend_logits == nullptr) return false;
        candidates.resize(count);
        std::ranges::for_each(std::views::iota(std::uint32_t{0}, count), [&](std::uint32_t i) {
            candidates[i] = llama_token_data{
                .id = ids[i],
                .logit = buffers.backend_logits[i],
                .p = buffers.backend_probs[i],
            };
        });
        return true;
    }
    if (buffers.backend_logits != nullptr) {
        const std::uint32_t count = llama_get_sampled_logits_count_ith(&ctx, logits_index);
        const llama_token* const ids = llama_get_sampled_candidates_ith(&ctx, logits_index);
        if (count == 0 || ids == nullptr) return false;
        candidates.resize(count);
        std::ranges::for_each(std::views::iota(std::uint32_t{0}, count), [&](std::uint32_t i) {
            candidates[i] = llama_token_data{
                .id = ids[i],
                .logit = buffers.backend_logits[i],
                .p = 0.0F,
            };
        });
        return true;
    }
    const std::int32_t n_vocab = llama_vocab_n_tokens(&vocab);
    if (n_vocab <= 0 || buffers.raw_logits == nullptr) return false;
    const auto vocab_size = skippy::narrow<std::size_t>(n_vocab);
    if (!vocab_size) return false;
    candidates.resize(*vocab_size);
    const std::span<const float> logits_span{buffers.raw_logits, *vocab_size};
    std::ranges::for_each(std::views::iota(std::int32_t{0}, n_vocab), [&](llama_token tok) {
        const auto idx = static_cast<std::size_t>(tok); // bounded by: tok in [0, n_vocab)
        candidates[idx] = llama_token_data{
            .id = tok,
            .logit = logits_span[idx],
            .p = 0.0F,
        };
    });
    return true;
}
// NOLINTEND(skippy-no-raw-pointer)

[[nodiscard]] std::expected<llama_token, ChatSamplerFailure>
read_selected_viable_token(const llama_token_data_array& cur_p) {
    if (cur_p.selected < 0) {
        return fail(ChatSamplerError::Exhausted, "sampler selected no token");
    }
    const auto selected_idx = skippy::narrow<std::size_t>(cur_p.selected);
    if (!selected_idx || *selected_idx >= cur_p.size) {
        return fail(ChatSamplerError::Exhausted, "sampler selected index out of range");
    }
    const std::span<const llama_token_data> view{cur_p.data, cur_p.size};
    const llama_token_data& chosen = view[*selected_idx];
    if (!std::isfinite(chosen.logit) || chosen.logit == -std::numeric_limits<float>::infinity()) {
        return fail(ChatSamplerError::Exhausted, "all candidate tokens were masked or non-finite");
    }
    return chosen.id;
}

// NOLINTBEGIN(skippy-no-raw-pointer): borrowed sampler handles owned by ChatSampler
[[nodiscard]] std::expected<std::optional<skippy::Token>, ChatSamplerFailure>
try_argmax_fast_path(const llama_vocab& vocab, const skippy::ArgmaxPlan& plan,
                     const SampledBuffers& buffers) {
    if (buffers.raw_logits == nullptr) return std::optional<skippy::Token>{std::nullopt};
    const auto vocab_size = skippy::narrow<std::size_t>(llama_vocab_n_tokens(&vocab));
    if (!vocab_size || *vocab_size == 0) {
        return fail(ChatSamplerError::InvalidArgument,
                    "vocabulary must contain at least one token");
    }
    return plan.select_unique(std::span<const float>{buffers.raw_logits, *vocab_size});
}

[[nodiscard]] bool has_viable_candidate(const llama_token_data_array& cur_p) noexcept {
    if (cur_p.data == nullptr || cur_p.size == 0) return false;
    const std::span<const llama_token_data> view{cur_p.data, cur_p.size};
    return std::ranges::any_of(
        view, [](const llama_token_data& cand) noexcept { return std::isfinite(cand.logit); });
}

[[nodiscard]] std::expected<void, ChatSamplerFailure>
apply_chain_stages(llama_sampler* chain, llama_token_data_array& cur_p) {
    if (!has_viable_candidate(cur_p)) {
        return fail(ChatSamplerError::Exhausted, "all candidate tokens were masked or non-finite");
    }
    const auto stage_count = skippy::narrow<std::size_t>(llama_sampler_chain_n(chain));
    if (!stage_count) {
        return fail(ChatSamplerError::SamplingFailed, "invalid sampler chain stage count");
    }
    const bool viable =
        std::ranges::all_of(std::views::iota(std::size_t{0}, *stage_count), [&](std::size_t idx) {
            const auto stage_idx = skippy::narrow<std::int32_t>(idx);
            if (!stage_idx) return false;
            llama_sampler* stage = llama_sampler_chain_get(chain, *stage_idx);
            if (stage == nullptr || stage->iface == nullptr || stage->iface->apply == nullptr) {
                return true;
            }
            llama_sampler_apply(stage, &cur_p);
            return has_viable_candidate(cur_p);
        });
    if (!viable) {
        return fail(ChatSamplerError::Exhausted, "all candidate tokens were masked or non-finite");
    }
    return {};
}

struct SamplerHandles {
    llama_sampler* chain = nullptr;
    llama_sampler* grammar = nullptr;
};

[[nodiscard]] std::expected<llama_token, ChatSamplerFailure>
apply_chain_and_grammar(SamplerHandles handles, const llama_vocab& vocab, llama_context& ctx,
                        std::int32_t logits_index, const SampledBuffers& buffers,
                        std::vector<llama_token_data>& candidates) {
    try {
        llama_token_data_array cur_p{
            .data = candidates.data(),
            .size = candidates.size(),
            .selected = -1,
            .sorted = false,
        };
        if (const auto applied = apply_chain_stages(handles.chain, cur_p); !applied) {
            return std::unexpected(applied.error());
        }
        auto chosen = read_selected_viable_token(cur_p);
        if (!chosen || handles.grammar == nullptr) return chosen;

        llama_token_data single_token{.id = *chosen, .logit = 1.0F, .p = 0.0F};
        llama_token_data_array single_array{
            .data = &single_token,
            .size = 1,
            .selected = -1,
            .sorted = false,
        };
        llama_sampler_apply(handles.grammar, &single_array);
        if (single_token.logit != -std::numeric_limits<float>::infinity()) {
            return chosen;
        }

        if (!populate_candidates(vocab, ctx, logits_index, buffers, candidates)) {
            return fail(ChatSamplerError::Exhausted,
                        "no candidate logits available for grammar resampling");
        }
        cur_p = llama_token_data_array{
            .data = candidates.data(),
            .size = candidates.size(),
            .selected = -1,
            .sorted = false,
        };
        llama_sampler_apply(handles.grammar, &cur_p);
        if (const auto applied = apply_chain_stages(handles.chain, cur_p); !applied) {
            return std::unexpected(applied.error());
        }
        return read_selected_viable_token(cur_p);
    } catch (const std::exception& error) {
        return fail(ChatSamplerError::SamplingFailed,
                    error.what() != nullptr ? error.what() : "sampling failed");
    } catch (...) {
        return fail(ChatSamplerError::SamplingFailed, "sampling failed");
    }
}
// NOLINTEND(skippy-no-raw-pointer)

} // namespace

// NOLINTNEXTLINE(skippy-no-raw-pointer): C ABI deleter for std::unique_ptr<llama_sampler, LlamaSamplerDeleter>
void LlamaSamplerDeleter::operator()(llama_sampler* smpl) const noexcept {
    if (smpl != nullptr) {
        llama_sampler_free(smpl);
    }
}

ChatSampler::ChatSampler(InitState&& state) noexcept
    : chain_(std::move(state.chain)), grammar_(std::move(state.grammar)),
      policy_(std::move(state.policy)), argmax_plan_(std::move(state.argmax_plan)),
      argmax_eligible_(state.argmax_eligible), has_grammar_(state.has_grammar),
      has_chat_metadata_(state.has_chat_metadata), indexed_draw_(state.indexed_draw) {}

ChatSampler::ChatSampler(ChatSampler&& other) noexcept
    : chain_(std::move(other.chain_)), grammar_(std::move(other.grammar_)),
      policy_(std::move(other.policy_)), argmax_plan_(std::move(other.argmax_plan_)),
      candidates_(std::move(other.candidates_)),
      attached_seq_id_(std::exchange(other.attached_seq_id_, std::nullopt)),
      argmax_eligible_(std::exchange(other.argmax_eligible_, false)),
      has_grammar_(std::exchange(other.has_grammar_, false)),
      has_chat_metadata_(std::exchange(other.has_chat_metadata_, false)),
      indexed_draw_(std::exchange(other.indexed_draw_, false)),
      backend_enabled_(std::exchange(other.backend_enabled_, false)),
      backend_retired_(std::exchange(other.backend_retired_, false)),
      backend_verifying_(std::exchange(other.backend_verifying_, false)),
      backend_row_invalid_(std::exchange(other.backend_row_invalid_, false)),
      generated_start_(std::exchange(other.generated_start_, 0)),
      accepted_count_(std::exchange(other.accepted_count_, 0)),
      reuse_hit_count_(std::exchange(other.reuse_hit_count_, 0)),
      argmax_count_(std::exchange(other.argmax_count_, 0)) {}

ChatSampler& ChatSampler::operator=(ChatSampler&& other) noexcept {
    if (this == &other) return *this;
    chain_ = std::move(other.chain_);
    grammar_ = std::move(other.grammar_);
    policy_ = std::move(other.policy_);
    argmax_plan_ = std::move(other.argmax_plan_);
    candidates_ = std::move(other.candidates_);
    attached_seq_id_ = std::exchange(other.attached_seq_id_, std::nullopt);
    argmax_eligible_ = std::exchange(other.argmax_eligible_, false);
    has_grammar_ = std::exchange(other.has_grammar_, false);
    has_chat_metadata_ = std::exchange(other.has_chat_metadata_, false);
    indexed_draw_ = std::exchange(other.indexed_draw_, false);
    backend_enabled_ = std::exchange(other.backend_enabled_, false);
    backend_retired_ = std::exchange(other.backend_retired_, false);
    backend_verifying_ = std::exchange(other.backend_verifying_, false);
    backend_row_invalid_ = std::exchange(other.backend_row_invalid_, false);
    generated_start_ = std::exchange(other.generated_start_, 0);
    accepted_count_ = std::exchange(other.accepted_count_, 0);
    reuse_hit_count_ = std::exchange(other.reuse_hit_count_, 0);
    argmax_count_ = std::exchange(other.argmax_count_, 0);
    return *this;
}

std::expected<ChatSampler, ChatSamplerFailure>
ChatSampler::create(const llama_vocab& vocab, const ChatSamplerConfig& config) {
    const std::int32_t n_vocab = llama_vocab_n_tokens(&vocab);
    if (n_vocab <= 0) {
        return fail(ChatSamplerError::InvalidArgument,
                    "vocabulary must contain at least one token");
    }

    const bool has_chat_metadata = config.grammar.has_value();
    const bool has_grammar = has_chat_metadata && !config.grammar->grammar.empty();
    const skippy::SamplingPolicy& policy = config.policy;
    const bool honor_chat_params = policy.flags.enabled || has_chat_metadata;
    const bool effective_ignore_eos = honor_chat_params && policy.flags.ignore_eos;

    const auto effective_samplers =
        validate_policy_and_grammar(vocab, config, has_grammar, effective_ignore_eos);
    if (!effective_samplers) return std::unexpected(effective_samplers.error());

    llama_sampler_chain_params chain_params = llama_sampler_chain_default_params();
    chain_params.no_perf = true;
    LlamaSamplerPtr chain{llama_sampler_chain_init(chain_params)};
    if (!chain) {
        return fail(ChatSamplerError::InitFailed, "failed to initialize llama sampler chain");
    }

    LlamaSamplerPtr grammar;
    if (has_grammar) {
        auto built_grammar = build_grammar_sampler(vocab, *config.grammar);
        if (!built_grammar) return std::unexpected(built_grammar.error());
        grammar = std::move(*built_grammar);
    }

    const auto merged_biases = append_merged_logit_biases(chain, vocab, n_vocab, policy,
                                                          honor_chat_params, effective_ignore_eos);
    if (!merged_biases) return std::unexpected(merged_biases.error());

    const bool use_greedy_chain = !policy.flags.enabled || skippy::is_greedy_equivalent(policy);
    bool argmax_eligible = false;
    skippy::ArgmaxPlan argmax_plan;
    bool indexed_draw = false;

    if (use_greedy_chain) {
        if (auto res = append_stage(chain, LlamaSamplerPtr{llama_sampler_init_greedy()}, "greedy");
            !res) {
            return std::unexpected(res.error());
        }
        argmax_eligible = !has_grammar;
    } else {
        const std::uint32_t llama_seed = policy.seed == 0 ? LLAMA_DEFAULT_SEED : policy.seed;
        if (auto res = append_configured_stages(chain, vocab, n_vocab, policy, *effective_samplers,
                                                llama_seed, indexed_draw);
            !res) {
            return std::unexpected(res.error());
        }
        argmax_eligible =
            !has_grammar && policy.mirostat_mode == skippy::MirostatMode::Disabled &&
            skippy::selects_argmax(skippy::to_argmax_eligibility(policy), *effective_samplers);
    }

    if (argmax_eligible) {
        argmax_plan = skippy::ArgmaxPlan{*merged_biases, n_vocab};
    }

    return ChatSampler{InitState{
        .chain = std::move(chain),
        .grammar = std::move(grammar),
        .policy = policy,
        .argmax_plan = std::move(argmax_plan),
        .argmax_eligible = argmax_eligible,
        .has_grammar = has_grammar,
        .has_chat_metadata = has_chat_metadata,
        .indexed_draw = indexed_draw,
    }};
}

bool ChatSampler::attach_to_context(llama_context& ctx, llama_seq_id seq_id) noexcept {
    if (!chain_) return false;
    if (backend_enabled_) return true;
    if (backend_retired_ || backend_verifying_) return false;
    if (has_grammar_ || policy_.flags.record_logprobs || !skippy::is_greedy_equivalent(policy_)) {
        return false;
    }
    if (has_chat_metadata_ && skippy::has_explicit_bias(policy_)) {
        return false;
    }
    if (llama_pooling_type(&ctx) != LLAMA_POOLING_TYPE_NONE) {
        return false;
    }
    backend_enabled_ = llama_set_sampler(&ctx, seq_id, chain_.get());
    if (backend_enabled_) {
        attached_seq_id_ = seq_id;
    }
    return backend_enabled_;
}

std::expected<void, ChatSamplerFailure> ChatSampler::retire_from_context(llama_context& ctx,
                                                                         llama_seq_id seq_id) {
    if (!backend_enabled_) return {};
    if (!chain_) {
        return fail(ChatSamplerError::InvalidArgument, "chat sampler has no active chain");
    }
    try {
        llama_synchronize(&ctx);
        LlamaSamplerPtr replacement{llama_sampler_clone(chain_.get())};
        if (!replacement) {
            return fail(ChatSamplerError::BackendAttachFailed,
                        "failed to clone sampler chain while retiring backend sampler");
        }
        if (!llama_set_sampler(&ctx, seq_id, nullptr)) {
            return fail(ChatSamplerError::BackendAttachFailed,
                        "failed to detach backend sampler from context");
        }
        chain_ = std::move(replacement);
        attached_seq_id_.reset();
        backend_enabled_ = false;
        backend_retired_ = true;
        backend_row_invalid_ = true;
        return {};
    } catch (const std::exception& error) {
        return fail(ChatSamplerError::BackendAttachFailed,
                    error.what() != nullptr ? error.what() : "failed to retire backend sampler");
    } catch (...) {
        return fail(ChatSamplerError::BackendAttachFailed, "failed to retire backend sampler");
    }
}

void ChatSampler::accept_token_internal(llama_token token) noexcept {
    if (!chain_) return;
    try {
        if (grammar_ && accepted_count_ >= generated_start_) {
            llama_sampler_accept(grammar_.get(), token);
        }
        llama_sampler_accept(chain_.get(), token);
    } catch (...) {
        backend_row_invalid_ = true;
    }
    ++accepted_count_;
}

void ChatSampler::accept_pending(std::span<const skippy::Token> history) noexcept {
    if (!chain_ || accepted_count_ >= history.size()) return;
    ChatSampler& self = *this;
    std::ranges::for_each(std::views::iota(accepted_count_, history.size()),
                          [&self, history](std::size_t index) {
                              self.accept_token_internal(std::to_underlying(history[index]));
                          });
}

void ChatSampler::set_indexed_draw_index(std::size_t draw_index) noexcept {
    if (!indexed_draw_ || !chain_) return;
    const std::int32_t n = llama_sampler_chain_n(chain_.get());
    if (n <= 0) return;
    // NOLINTNEXTLINE(skippy-no-raw-pointer): borrowed terminal sampler node from llama_sampler_chain_get
    llama_sampler* const last = llama_sampler_chain_get(chain_.get(), n - 1);
    if (last != nullptr && last->iface == &kIndexedDrawIface && last->ctx != nullptr) {
        static_cast<IndexedDrawState*>(last->ctx)->index =
            skippy::ReceiptDrawIndex::from_u64(draw_index);
    }
}

// NOLINTBEGIN(bugprone-easily-swappable-parameters): logits_index precedes draw_index per prescribed ChatSampler::sample_ith API
std::expected<skippy::Token, ChatSamplerFailure> ChatSampler::sample_ith(const llama_vocab& vocab,
                                                                         llama_context& ctx,
                                                                         std::int32_t logits_index,
                                                                         std::size_t draw_index) {
    // NOLINTEND(bugprone-easily-swappable-parameters)
    if (!chain_) {
        return fail(ChatSamplerError::InvalidArgument, "chat sampler has no active chain");
    }

    const llama_token backend_token = llama_get_sampled_token_ith(&ctx, logits_index);
    // NOLINTBEGIN(skippy-no-raw-pointer): borrowed native logits/probability pointers from llama_context
    const float* const backend_probs = llama_get_sampled_probs_ith(&ctx, logits_index);
    const float* const backend_logits = llama_get_sampled_logits_ith(&ctx, logits_index);
    const bool processed_row =
        backend_token != LLAMA_TOKEN_NULL || backend_probs != nullptr || backend_logits != nullptr;
    if (processed_row && (backend_row_invalid_ || !backend_enabled_)) {
        return fail(ChatSamplerError::SamplingFailed,
                    "cannot sample stale backend-processed logits row");
    }

    if (backend_enabled_) {
        if (backend_token != LLAMA_TOKEN_NULL) {
            accept_token_internal(backend_token);
            return skippy::Token{backend_token};
        }
        if (auto retired = retire_from_context(ctx, attached_seq_id_.value_or(0)); !retired) {
            return std::unexpected(retired.error());
        }
    }

    const SampledBuffers buffers{
        .backend_probs = backend_probs,
        .backend_logits = backend_logits,
        .raw_logits = (backend_probs == nullptr && backend_logits == nullptr)
                          ? llama_get_logits_ith(&ctx, logits_index)
                          : nullptr,
    };
    if (buffers.backend_probs == nullptr && buffers.backend_logits == nullptr &&
        buffers.raw_logits == nullptr) {
        return fail(ChatSamplerError::Exhausted, "logits row is unavailable");
    }
    // NOLINTEND(skippy-no-raw-pointer)

    if (argmax_eligible_ && !has_grammar_) {
        const auto fast = try_argmax_fast_path(vocab, argmax_plan_, buffers);
        if (!fast) return std::unexpected(fast.error());
        if (*fast) {
            ++argmax_count_;
            ++accepted_count_;
            return **fast;
        }
    }

    if (!populate_candidates(vocab, ctx, logits_index, buffers, candidates_)) {
        return fail(ChatSamplerError::Exhausted, "no candidate logits available for sampling");
    }

    set_indexed_draw_index(draw_index);
    const auto chosen =
        apply_chain_and_grammar(SamplerHandles{.chain = chain_.get(), .grammar = grammar_.get()},
                                vocab, ctx, logits_index, buffers, candidates_);
    if (!chosen) return std::unexpected(chosen.error());

    accept_token_internal(*chosen);
    return skippy::Token{*chosen};
}

void ChatSampler::reset(std::uint64_t generated_start) noexcept {
    try {
        if (chain_) llama_sampler_reset(chain_.get());
        if (grammar_) llama_sampler_reset(grammar_.get());
        backend_row_invalid_ = false;
    } catch (...) {
        backend_row_invalid_ = true;
    }
    generated_start_ = generated_start;
    accepted_count_ = 0;
    backend_verifying_ = false;
}

bool ChatSampler::can_reuse_for(const skippy::SamplingPolicy& requested,
                                bool has_chat_metadata) const noexcept {
    if (!chain_ || has_grammar_ || requested.reasoning_budget_tokens >= 0) {
        return false;
    }
    return skippy::can_reuse_sampling_chain(policy_, requested,
                                            has_chat_metadata || has_chat_metadata_,
                                            backend_enabled_, backend_retired_);
}

bool ChatSampler::try_reuse(const skippy::SamplingPolicy& requested, bool has_chat_metadata,
                            std::uint64_t generated_start) {
    if (!can_reuse_for(requested, has_chat_metadata)) return false;
    reset(generated_start);
    policy_ = requested;
    has_chat_metadata_ = has_chat_metadata;
    ++reuse_hit_count_;
    return true;
}

} // namespace skippy::llama
