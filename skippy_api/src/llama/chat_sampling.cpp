#include "llama/chat_sampling.h"

#include "llama/quiesced_context.h"
#include "range_collect.h"
#include "skippy/narrow.h"

#include <algorithm>
#include <array>
#include <bit>
#include <cctype>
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
constexpr std::size_t kStackPieceBytes = 64;

static_assert(skippy::kDefaultSamplingSeed == LLAMA_DEFAULT_SEED);
static_assert(sizeof(skippy::Token) == sizeof(llama_token) &&
              alignof(skippy::Token) == alignof(llama_token));

struct IndexedDrawState {
    skippy::ReceiptDrawSeed seed;
    skippy::ReceiptDrawIndex index;
    std::vector<skippy::ReceiptTokenCandidate> scratch;
};

struct TokenSequenceMatcher {
    std::vector<std::vector<skippy::Token>> seqs;
    std::vector<skippy::Token> recent;
    std::size_t max_length = 0;

    [[nodiscard]] static TokenSequenceMatcher
    from_sequences(std::span<const std::vector<skippy::Token>> raw_seqs) {
        TokenSequenceMatcher matcher;
        std::ranges::for_each(raw_seqs, [&](const std::vector<skippy::Token>& seq) {
            if (!seq.empty() && std::ranges::find(matcher.seqs, seq) == matcher.seqs.end()) {
                matcher.max_length = std::max(matcher.max_length, seq.size());
                matcher.seqs.push_back(seq);
            }
        });
        return matcher;
    }

    [[nodiscard]] std::optional<std::size_t> advance(skippy::Token token) {
        if (max_length == 0U) return std::nullopt;
        recent.push_back(token);
        if (recent.size() > max_length) {
            recent.erase(recent.begin());
        }
        std::optional<std::size_t> match;
        std::size_t match_length = 0U;
        const auto& sequences = seqs;
        const auto& history = recent;
        std::ranges::for_each(std::views::iota(std::size_t{0}, sequences.size()),
                              [&sequences, &history, &match, &match_length](std::size_t idx) {
                                  const std::vector<skippy::Token>& seq = sequences[idx];
                                  if (seq.size() >= match_length && seq.size() <= history.size() &&
                                      std::equal(seq.rbegin(), seq.rend(), history.rbegin())) {
                                      match = idx;
                                      match_length = seq.size();
                                  }
                              });
        if (match.has_value()) {
            recent.clear();
        }
        return match;
    }

    void reset() noexcept { recent.clear(); }
};

struct ReasoningBudgetSamplerCtx {
    TokenSequenceMatcher start_matcher;
    TokenSequenceMatcher end_matcher;
    std::vector<skippy::Token> forced_tokens;
    std::vector<std::uint64_t> utf8_complete_bits;
    std::size_t vocab_size = 0;
    std::int32_t budget = 0;
    std::int32_t remaining = 0;
    ReasoningBudgetState state = ReasoningBudgetState::Idle;
    std::size_t force_pos = 0;
    bool forcing_started = false;
    std::optional<std::size_t> end_match;
};

[[nodiscard]] std::unexpected<ChatSamplerFailure> fail(ChatSamplerError code, std::string message) {
    return std::unexpected(ChatSamplerFailure{.code = code, .message = std::move(message)});
}

[[nodiscard]] ChatSamplerFailure map_chat_sampling_error(skippy::ChatSamplingError error) {
    switch (error) {
    case skippy::ChatSamplingError::UnknownGrammarTriggerKind:
        return {
            .code = ChatSamplerError::InvalidArgument,
            .message = "unknown chat grammar trigger type",
        };
    case skippy::ChatSamplingError::GrammarWithIgnoreEos:
        return {
            .code = ChatSamplerError::InvalidArgument,
            .message =
                "ignore_eos cannot be combined with a grammar; grammar completion requires EOG",
        };
    case skippy::ChatSamplingError::FiniteReasoningBudgetWithoutTags:
        return {
            .code = ChatSamplerError::InvalidArgument,
            .message = "finite reasoning budget requires non-empty thinking tags",
        };
    case skippy::ChatSamplingError::UnknownMirostatMode:
        return {
            .code = ChatSamplerError::InvalidArgument,
            .message = "unknown Skippy mirostat mode",
        };
    case skippy::ChatSamplingError::UnknownSamplerKind:
        return {
            .code = ChatSamplerError::InvalidArgument,
            .message = "unknown Skippy sampler kind",
        };
    case skippy::ChatSamplingError::TooManySamplers:
        return {
            .code = ChatSamplerError::InvalidArgument,
            .message = "sampler count exceeds maximum",
        };
    case skippy::ChatSamplingError::TooManyLogitBiases:
        return {
            .code = ChatSamplerError::InvalidArgument,
            .message = "logit_bias count exceeds maximum",
        };
    case skippy::ChatSamplingError::TooManyDryBreakers:
        return {
            .code = ChatSamplerError::InvalidArgument,
            .message = "dry_sequence_breakers count exceeds maximum",
        };
    case skippy::ChatSamplingError::DryBreakerTooLong:
        return {
            .code = ChatSamplerError::InvalidArgument,
            .message = "dry sequence breaker length exceeds maximum",
        };
    case skippy::ChatSamplingError::EmptyChatMetadata:
        return {.code = ChatSamplerError::InvalidArgument, .message = "chat metadata is empty"};
    case skippy::ChatSamplingError::EmptyGrammarRoot:
        return {
            .code = ChatSamplerError::InvalidArgument,
            .message = "chat grammar root cannot be empty",
        };
    case skippy::ChatSamplingError::InvalidPenaltyValue:
        return {
            .code = ChatSamplerError::InvalidArgument,
            .message = "repeat_penalty must be finite and greater than 0, and penalties finite",
        };
    }
    return {.code = ChatSamplerError::InvalidArgument, .message = "invalid chat sampling policy"};
}

[[nodiscard]] constexpr std::size_t utf8_expected_bytes(std::uint8_t byte) noexcept {
    if (byte >= 0xF0U) return 4U;
    if (byte >= 0xE0U) return 3U;
    if (byte >= 0xC0U) return 2U;
    return 1U;
}

[[nodiscard]] bool utf8_is_complete(std::string_view value) noexcept {
    if (value.empty()) return true;
    const std::size_t max_offset = std::min<std::size_t>(4U, value.size());
    const auto offsets = std::views::iota(std::size_t{1}, max_offset + 1U);
    const auto it = std::ranges::find_if(offsets, [value](std::size_t offset) noexcept {
        const auto byte = std::bit_cast<std::uint8_t>(value[value.size() - offset]);
        return (byte & 0xC0U) != 0x80U;
    });
    if (it == offsets.end()) return false;
    const std::size_t offset = *it;
    const auto byte = std::bit_cast<std::uint8_t>(value[value.size() - offset]);
    return offset >= utf8_expected_bytes(byte);
}

[[nodiscard]] bool is_token_utf8_complete(const ReasoningBudgetSamplerCtx& ctx,
                                          llama_token token) noexcept {
    if (ctx.utf8_complete_bits.empty()) return true;
    const auto tok_idx = skippy::narrow<std::size_t>(token);
    if (!tok_idx || *tok_idx >= ctx.vocab_size) return true;
    const std::size_t word = *tok_idx >> 6U;
    const std::size_t bit = *tok_idx & 63U;
    return (ctx.utf8_complete_bits[word] & (std::uint64_t{1} << bit)) != 0ULL;
}

[[nodiscard]] std::string token_to_piece_str(const llama_vocab& vocab, llama_token token,
                                             bool special) {
    std::array<char, kStackPieceBytes> stack_buf{};
    const auto stack_cap = skippy::narrow<std::int32_t>(stack_buf.size());
    if (!stack_cap) return {};
    const std::int32_t written =
        llama_token_to_piece(&vocab, token, stack_buf.data(), *stack_cap, 0, special);
    if (written >= 0) {
        const auto len = skippy::narrow<std::size_t>(written);
        if (!len || *len > stack_buf.size()) return {};
        return std::string{stack_buf.data(), *len};
    }
    const auto needed = skippy::narrow<std::size_t>(-static_cast<std::int64_t>(written));
    if (!needed) return {};
    const auto retry_cap = skippy::narrow<std::int32_t>(*needed);
    if (!retry_cap) return {};
    std::string piece(*needed, '\0');
    const std::int32_t rewritten =
        llama_token_to_piece(&vocab, token, piece.data(), *retry_cap, 0, special);
    const auto len = skippy::narrow<std::size_t>(rewritten);
    if (!len || *len > piece.size()) return {};
    piece.resize(*len);
    return piece;
}

[[nodiscard]] std::expected<std::vector<skippy::Token>, ChatSamplerFailure>
tokenize_text(const llama_vocab& vocab, std::string_view text) {
    if (text.empty()) return std::vector<skippy::Token>{};
    const auto text_len = skippy::narrow<std::int32_t>(text.size());
    if (!text_len) {
        return fail(ChatSamplerError::InvalidArgument, "text length exceeds int32 limit");
    }
    constexpr auto kMaxInt32 = static_cast<std::size_t>(std::numeric_limits<std::int32_t>::max());
    const std::size_t initial_cap = std::min(text.size(), kMaxInt32);
    const auto initial_cap_i32 = skippy::narrow<std::int32_t>(initial_cap);
    if (!initial_cap_i32) {
        return fail(ChatSamplerError::InitFailed, "tokenization capacity exceeds int32 limit");
    }
    std::vector<llama_token> tokens(initial_cap);
    // NOLINTNEXTLINE(bugprone-suspicious-stringview-data-usage): llama_tokenize takes explicit byte length *text_len
    std::int32_t n_tokens = llama_tokenize(&vocab, text.data(), *text_len, tokens.data(),
                                           *initial_cap_i32, false, true);
    if (n_tokens == std::numeric_limits<std::int32_t>::min()) {
        return fail(ChatSamplerError::InvalidArgument,
                    "tokenization result exceeds int32 token limit");
    }
    if (n_tokens < 0) {
        const auto required = skippy::narrow<std::size_t>(-static_cast<std::int64_t>(n_tokens));
        if (!required) {
            return fail(ChatSamplerError::InitFailed,
                        "llama_tokenize returned invalid token count");
        }
        const auto retry_cap = skippy::narrow<std::int32_t>(*required);
        if (!retry_cap) {
            return fail(ChatSamplerError::InvalidArgument,
                        "tokenization result exceeds int32 token limit");
        }
        tokens.resize(*required);
        // NOLINTBEGIN(bugprone-suspicious-stringview-data-usage): llama_tokenize takes explicit byte length *text_len
        n_tokens =
            llama_tokenize(&vocab, text.data(), *text_len, tokens.data(), *retry_cap, false, true);
        // NOLINTEND(bugprone-suspicious-stringview-data-usage)
        if (n_tokens < 0) {
            return fail(ChatSamplerError::InitFailed, "llama_tokenize failed after buffer resize");
        }
    }
    const auto count = skippy::narrow<std::size_t>(n_tokens);
    if (!count) {
        return fail(ChatSamplerError::InitFailed, "llama_tokenize returned negative token count");
    }
    tokens.resize(*count);
    return skippy::to_vector(
        tokens | std::views::transform([](llama_token id) noexcept { return skippy::Token{id}; }));
}

[[nodiscard]] std::vector<std::uint64_t> build_utf8_complete_bits(const llama_vocab& vocab,
                                                                  std::size_t vocab_size) {
    const std::size_t word_count = (vocab_size + 63U) / 64U;
    std::vector<std::uint64_t> bits(word_count, 0ULL);
    std::ranges::for_each(std::views::iota(std::size_t{0}, vocab_size), [&](std::size_t idx) {
        const auto tok = skippy::narrow<llama_token>(idx);
        if (!tok) return;
        const std::string piece = token_to_piece_str(vocab, *tok, false);
        if (utf8_is_complete(piece)) {
            bits[idx >> 6U] |= (std::uint64_t{1} << (idx & 63U));
        }
    });
    return bits;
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

static_assert(sizeof(llama_sampler_i) == 12U * sizeof(void (*)(llama_sampler*)),
              "llama_sampler_i vtable size drifted; audit sampler adapter structs");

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

const char* reasoning_budget_name(const llama_sampler* /*smpl*/) noexcept {
    return "skippy-reasoning-budget";
}

void enter_counting_from_start(ReasoningBudgetSamplerCtx& ctx, skippy::Token token) {
    if (!ctx.start_matcher.advance(token).has_value()) return;
    ctx.state = ReasoningBudgetState::Counting;
    ctx.remaining = ctx.budget;
    ctx.end_matcher.reset();
    ctx.end_match.reset();
    if (ctx.remaining <= 0) {
        ctx.state = ReasoningBudgetState::Forcing;
        ctx.force_pos = 0;
        ctx.forcing_started = false;
    }
}

void accept_counting_or_waiting(ReasoningBudgetSamplerCtx& ctx, llama_token token) {
    const auto match = ctx.end_matcher.advance(skippy::Token{token});
    if (match.has_value()) {
        ctx.state = ReasoningBudgetState::Done;
        ctx.end_match = match;
        return;
    }
    const bool utf8_complete = is_token_utf8_complete(ctx, token);
    if (ctx.state == ReasoningBudgetState::WaitingUtf8) {
        if (utf8_complete) {
            ctx.state = ReasoningBudgetState::Forcing;
            ctx.force_pos = 0;
            ctx.forcing_started = false;
            ctx.end_matcher.reset();
        }
        return;
    }
    --ctx.remaining;
    if (ctx.remaining > 0) return;
    ctx.end_matcher.reset();
    if (utf8_complete) {
        ctx.state = ReasoningBudgetState::Forcing;
        ctx.force_pos = 0;
        ctx.forcing_started = false;
    } else {
        ctx.state = ReasoningBudgetState::WaitingUtf8;
    }
}

void accept_forcing(ReasoningBudgetSamplerCtx& ctx, skippy::Token token) {
    const auto match = ctx.end_matcher.advance(token);
    ++ctx.force_pos;
    if (match.has_value()) {
        ctx.end_match = match;
    }
    if ((!ctx.forcing_started && match.has_value()) || ctx.force_pos >= ctx.forced_tokens.size()) {
        ctx.state = ReasoningBudgetState::Done;
    }
}

void reasoning_budget_accept(llama_sampler* smpl, llama_token token) {
    if (smpl == nullptr || smpl->ctx == nullptr) return;
    auto* const ctx = static_cast<ReasoningBudgetSamplerCtx*>(smpl->ctx);
    const skippy::Token typed_token{token};

    switch (ctx->state) {
    case ReasoningBudgetState::Idle:
    case ReasoningBudgetState::Done: enter_counting_from_start(*ctx, typed_token); break;
    case ReasoningBudgetState::Counting:
    case ReasoningBudgetState::WaitingUtf8: accept_counting_or_waiting(*ctx, token); break;
    case ReasoningBudgetState::Forcing: accept_forcing(*ctx, typed_token); break;
    }
}

void reasoning_budget_apply(llama_sampler* smpl, llama_token_data_array* cur_p) {
    if (cur_p == nullptr || cur_p->data == nullptr || cur_p->size == 0 || smpl == nullptr ||
        smpl->ctx == nullptr) {
        return;
    }
    auto* const ctx = static_cast<ReasoningBudgetSamplerCtx*>(smpl->ctx);
    if (ctx->state != ReasoningBudgetState::Forcing ||
        ctx->force_pos >= ctx->forced_tokens.size()) {
        return;
    }

    ctx->forcing_started = true;
    const llama_token forced = std::to_underlying(ctx->forced_tokens[ctx->force_pos]);
    const std::span<llama_token_data> candidates{cur_p->data, cur_p->size};
    constexpr float kNegInf = -std::numeric_limits<float>::infinity();
    std::ranges::for_each(candidates, [forced](llama_token_data& cand) noexcept {
        if (cand.id != forced || !std::isfinite(cand.logit)) {
            cand.logit = kNegInf;
        }
    });
}

void reasoning_budget_reset(llama_sampler* smpl) noexcept {
    if (smpl == nullptr || smpl->ctx == nullptr) return;
    auto* const ctx = static_cast<ReasoningBudgetSamplerCtx*>(smpl->ctx);
    ctx->state = ReasoningBudgetState::Idle;
    ctx->remaining = ctx->budget;
    ctx->start_matcher.reset();
    ctx->end_matcher.reset();
    ctx->force_pos = 0;
    ctx->forcing_started = false;
    ctx->end_match.reset();
}

llama_sampler* reasoning_budget_clone(const llama_sampler* smpl);

void reasoning_budget_free(llama_sampler* smpl) noexcept {
    if (smpl != nullptr) {
        delete static_cast<ReasoningBudgetSamplerCtx*>(smpl->ctx);
        smpl->ctx = nullptr;
    }
}

constexpr llama_sampler_i kReasoningBudgetIface = {
    .name = reasoning_budget_name,
    .accept = reasoning_budget_accept,
    .apply = reasoning_budget_apply,
    .reset = reasoning_budget_reset,
    .clone = reasoning_budget_clone,
    .free = reasoning_budget_free,
    .backend_init = nullptr,
    .backend_accept = nullptr,
    .backend_apply = nullptr,
    .backend_set_input = nullptr,
    .backend_reset = nullptr,
    .copy_state = nullptr,
};

[[nodiscard]] LlamaSamplerPtr init_reasoning_budget_sampler(ReasoningBudgetSamplerCtx state) {
    auto holder = std::make_unique<ReasoningBudgetSamplerCtx>(std::move(state));
    LlamaSamplerPtr sampler{
        llama_sampler_init(const_cast<llama_sampler_i*>(&kReasoningBudgetIface), holder.get())};
    if (sampler) {
        if (holder.release() == nullptr) return nullptr;
    }
    return sampler;
}

llama_sampler* reasoning_budget_clone(const llama_sampler* smpl) {
    if (smpl == nullptr || smpl->ctx == nullptr) return nullptr;
    const auto* const ctx = static_cast<const ReasoningBudgetSamplerCtx*>(smpl->ctx);
    return init_reasoning_budget_sampler(*ctx).release();
}

[[nodiscard]] const ReasoningBudgetSamplerCtx*
as_reasoning_budget_ctx(const llama_sampler& sampler) noexcept {
    if (sampler.iface != &kReasoningBudgetIface || sampler.ctx == nullptr) return nullptr;
    return static_cast<const ReasoningBudgetSamplerCtx*>(sampler.ctx);
}

[[nodiscard]] ReasoningBudgetSamplerCtx* as_reasoning_budget_ctx(llama_sampler& sampler) noexcept {
    if (sampler.iface != &kReasoningBudgetIface || sampler.ctx == nullptr) return nullptr;
    return static_cast<ReasoningBudgetSamplerCtx*>(sampler.ctx);
}

// NOLINTEND(skippy-no-raw-pointer)

[[nodiscard]] LlamaSamplerPtr
build_reasoning_budget_sampler_impl(const ReasoningBudgetSamplerSpec& spec,
                                    std::vector<std::uint64_t> utf8_bits, std::size_t vocab_size) {
    const std::int32_t raw_budget = spec.budget.is_enforced()
                                        ? spec.budget.raw_tokens()
                                        : std::numeric_limits<std::int32_t>::max();
    ReasoningBudgetState initial_state = spec.initial_state;
    if (initial_state == ReasoningBudgetState::Counting && raw_budget <= 0) {
        initial_state = ReasoningBudgetState::Forcing;
    }
    return init_reasoning_budget_sampler(ReasoningBudgetSamplerCtx{
        .start_matcher = TokenSequenceMatcher::from_sequences(spec.start_sequences),
        .end_matcher = TokenSequenceMatcher::from_sequences(spec.end_sequences),
        .forced_tokens = spec.forced_tokens,
        .utf8_complete_bits = std::move(utf8_bits),
        .vocab_size = vocab_size,
        .budget = raw_budget,
        .remaining = raw_budget,
        .state = initial_state,
        .force_pos = 0,
        .forcing_started = false,
        .end_match = std::nullopt,
    });
}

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
collect_lazy_triggers(std::span<const skippy::GrammarTriggerSpec> triggers,
                      std::vector<std::string>& trigger_patterns,
                      std::vector<llama_token>& trigger_tokens) {
    trigger_patterns.reserve(triggers.size());
    trigger_tokens.reserve(triggers.size());

    std::expected<void, ChatSamplerFailure> status;
    std::ranges::for_each(triggers, [&](const skippy::GrammarTriggerSpec& trigger) {
        if (!status) return;
        switch (trigger.kind) {
        case skippy::GrammarTriggerKind::Token:
            trigger_tokens.push_back(std::to_underlying(trigger.token));
            return;
        case skippy::GrammarTriggerKind::Word:
            trigger_patterns.push_back(regex_escape(trigger.value));
            return;
        case skippy::GrammarTriggerKind::Pattern: trigger_patterns.push_back(trigger.value); return;
        case skippy::GrammarTriggerKind::PatternFull:
            trigger_patterns.push_back(anchor_pattern_full(trigger.value));
            return;
        }
        status = fail(ChatSamplerError::InvalidArgument, "unknown chat grammar trigger type");
    });
    return status;
}

[[nodiscard]] std::expected<LlamaSamplerPtr, ChatSamplerFailure>
build_grammar_sampler(const llama_vocab& vocab, const skippy::ChatSamplingMetadataSpec& metadata) {
    if (metadata.grammar.starts_with("%llguidance")) {
        return fail(ChatSamplerError::Unsupported,
                    "llguidance grammars are not supported by native ChatSampler");
    }
    if (metadata.grammar_root.empty()) {
        return fail(ChatSamplerError::InvalidArgument, "chat grammar root cannot be empty");
    }

    if (!metadata.grammar_lazy) {
        LlamaSamplerPtr grammar{llama_sampler_init_grammar(&vocab, metadata.grammar.c_str(),
                                                           metadata.grammar_root.c_str())};
        if (!grammar) {
            return fail(ChatSamplerError::InitFailed, "failed to parse chat grammar");
        }
        return grammar;
    }

    std::vector<std::string> trigger_patterns;
    std::vector<llama_token> trigger_tokens;
    if (auto res = collect_lazy_triggers(metadata.triggers, trigger_patterns, trigger_tokens);
        !res) {
        return std::unexpected(res.error());
    }

    // NOLINTBEGIN(skippy-no-raw-pointer): C ABI string array for llama_sampler_init_grammar_lazy_patterns
    auto trigger_patterns_c = skippy::to_vector(
        trigger_patterns |
        std::views::transform([](const std::string& pattern) noexcept { return pattern.c_str(); }));

    LlamaSamplerPtr grammar{llama_sampler_init_grammar_lazy_patterns(
        &vocab, metadata.grammar.c_str(), metadata.grammar_root.c_str(),
        trigger_patterns_c.empty() ? nullptr : trigger_patterns_c.data(), trigger_patterns_c.size(),
        trigger_tokens.empty() ? nullptr : trigger_tokens.data(), trigger_tokens.size())};
    // NOLINTEND(skippy-no-raw-pointer)
    if (!grammar) {
        return fail(ChatSamplerError::InitFailed, "failed to parse lazy chat grammar");
    }
    return grammar;
}

[[nodiscard]] std::expected<std::vector<llama_token>, ChatSamplerFailure>
compute_prefill_tokens(const llama_vocab& vocab, std::string_view generation_prompt) {
    std::vector<llama_token> prefill_tokens;
    if (generation_prompt.empty()) return prefill_tokens;
    auto tokens = tokenize_text(vocab, generation_prompt);
    if (!tokens) return std::unexpected(tokens.error());
    const bool prompt_starts_with_space =
        std::isspace(std::bit_cast<std::uint8_t>(generation_prompt.front())) != 0;
    prefill_tokens.reserve(tokens->size());
    std::ranges::for_each(std::views::iota(std::size_t{0}, tokens->size()), [&](std::size_t idx) {
        const llama_token native_tok = std::to_underlying((*tokens)[idx]);
        if (idx == 0U && !prompt_starts_with_space) {
            const std::string piece = token_to_piece_str(vocab, native_tok, true);
            if (!piece.empty() && std::isspace(std::bit_cast<std::uint8_t>(piece.front())) != 0) {
                return;
            }
        }
        prefill_tokens.push_back(native_tok);
    });
    return prefill_tokens;
}

[[nodiscard]] std::expected<LlamaSamplerPtr, ChatSamplerFailure>
build_reasoning_budget_for_chat(const llama_vocab& vocab,
                                const skippy::ChatSamplingMetadataSpec& metadata,
                                skippy::NormalizedSamplingSpec& spec, bool configure_reasoning) {
    if (!spec.has_reasoning_budget) return LlamaSamplerPtr{};

    auto start_tokens = tokenize_text(vocab, metadata.thinking_start_tag);
    if (!start_tokens) return std::unexpected(start_tokens.error());

    std::vector<std::vector<skippy::Token>> end_sequences;
    end_sequences.reserve(metadata.thinking_end_tags.size());
    std::expected<void, ChatSamplerFailure> tag_status;
    std::ranges::for_each(metadata.thinking_end_tags, [&](const std::string& tag) {
        if (!tag_status || tag.empty()) return;
        auto tokens = tokenize_text(vocab, tag);
        if (!tokens) {
            tag_status = std::unexpected(tokens.error());
            return;
        }
        if (!tokens->empty()) {
            end_sequences.push_back(std::move(*tokens));
        }
    });
    if (!tag_status) return std::unexpected(tag_status.error());

    if (start_tokens->empty() || end_sequences.empty()) {
        if (configure_reasoning && spec.reasoning_budget.is_enforced() &&
            metadata.supports_thinking) {
            return fail(ChatSamplerError::InvalidArgument,
                        "finite reasoning budget requires non-empty thinking tags");
        }
        spec.has_reasoning_budget = false;
        return LlamaSamplerPtr{};
    }

    std::vector<skippy::Token> forced_tokens = end_sequences.front();
    std::vector<std::vector<skippy::Token>> start_sequences;
    start_sequences.push_back(std::move(*start_tokens));

    ReasoningBudgetSamplerSpec rspec{
        .start_sequences = std::move(start_sequences),
        .end_sequences = std::move(end_sequences),
        .forced_tokens = std::move(forced_tokens),
        .budget = spec.reasoning_budget,
        .initial_state = ReasoningBudgetState::Idle,
    };
    LlamaSamplerPtr sampler = make_reasoning_budget_sampler(vocab, rspec);
    if (!sampler) {
        return fail(ChatSamplerError::InitFailed, "failed to initialize reasoning-budget sampler");
    }
    return sampler;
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
    return skippy::to_vector(
        std::span<const llama_token>{suppressed, *n} |
        std::views::transform([](llama_token id) noexcept { return skippy::Token{id}; }));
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

[[nodiscard]] std::expected<void, ChatSamplerFailure>
append_one_sampler_kind(LlamaSamplerPtr& chain, const llama_vocab& vocab, std::int32_t n_vocab,
                        const skippy::NormalizedSamplingSpec& spec, skippy::SamplerKind kind) {
    switch (kind) {
    case skippy::SamplerKind::penalties:
        if (spec.penalty_last_n == 0 ||
            (spec.repeat_penalty == 1.0F && spec.frequency_penalty == 0.0F &&
             spec.presence_penalty == 0.0F)) {
            return {};
        }
        return append_stage(chain,
                            LlamaSamplerPtr{llama_sampler_init_penalties(
                                n_vocab, spec.penalty_last_n, spec.repeat_penalty,
                                spec.frequency_penalty, spec.presence_penalty)},
                            "penalties");
    case skippy::SamplerKind::dry: {
        if (spec.dry_multiplier == 0.0F) return {};
        // NOLINTBEGIN(skippy-no-raw-pointer): C ABI string array for llama_sampler_init_dry
        auto breakers_c = skippy::to_vector(
            spec.dry_sequence_breakers |
            std::views::transform([](const std::string& s) noexcept { return s.c_str(); }));
        return append_stage(
            chain,
            LlamaSamplerPtr{llama_sampler_init_dry(&vocab, spec.dry_multiplier, spec.dry_base,
                                                   spec.dry_allowed_length, spec.dry_penalty_last_n,
                                                   breakers_c.empty() ? nullptr : breakers_c.data(),
                                                   breakers_c.size())},
            "dry");
        // NOLINTEND(skippy-no-raw-pointer)
    }
    case skippy::SamplerKind::top_n_sigma:
        if (spec.top_nsigma < 0.0F) return {};
        return append_stage(chain, LlamaSamplerPtr{llama_sampler_init_top_n_sigma(spec.top_nsigma)},
                            "top_n_sigma");
    case skippy::SamplerKind::top_k:
        if (spec.top_k <= 0) return {};
        return append_stage(chain, LlamaSamplerPtr{llama_sampler_init_top_k(spec.top_k)}, "top_k");
    case skippy::SamplerKind::typical_p:
        if (spec.typical_p >= 1.0F) return {};
        return append_stage(chain, LlamaSamplerPtr{llama_sampler_init_typical(spec.typical_p, 0)},
                            "typical_p");
    case skippy::SamplerKind::top_p:
        if (spec.top_p >= 1.0F) return {};
        return append_stage(chain, LlamaSamplerPtr{llama_sampler_init_top_p(spec.top_p, 0)},
                            "top_p");
    case skippy::SamplerKind::min_p:
        if (spec.min_p <= 0.0F) return {};
        return append_stage(chain, LlamaSamplerPtr{llama_sampler_init_min_p(spec.min_p, 0)},
                            "min_p");
    case skippy::SamplerKind::xtc:
        if (spec.xtc_probability <= 0.0F || spec.xtc_threshold > 0.5F) return {};
        return append_stage(chain,
                            LlamaSamplerPtr{llama_sampler_init_xtc(
                                spec.xtc_probability, spec.xtc_threshold, 0, spec.seed)},
                            "xtc");
    case skippy::SamplerKind::temperature:
        if (spec.temperature == 1.0F && spec.dynatemp_range <= 0.0F) return {};
        return append_stage(chain,
                            LlamaSamplerPtr{llama_sampler_init_temp_ext(
                                spec.temperature, spec.dynatemp_range, spec.dynatemp_exponent)},
                            "temp_ext");
    }
    return fail(ChatSamplerError::InvalidArgument, "unknown Skippy sampler kind");
}

[[nodiscard]] std::expected<void, ChatSamplerFailure>
append_mirostat_stages(LlamaSamplerPtr& chain, std::int32_t n_vocab,
                       const skippy::NormalizedSamplingSpec& spec) {
    if (auto res = append_stage(chain,
                                LlamaSamplerPtr{llama_sampler_init_temp_ext(
                                    spec.temperature, spec.dynatemp_range, spec.dynatemp_exponent)},
                                "temp_ext");
        !res) {
        return res;
    }
    if (spec.mirostat == skippy::MirostatMode::V1) {
        return append_stage(
            chain,
            LlamaSamplerPtr{llama_sampler_init_mirostat(n_vocab, spec.seed, spec.mirostat_entropy,
                                                        spec.mirostat_learning_rate, kMirostatM)},
            "mirostat");
    }
    return append_stage(chain,
                        LlamaSamplerPtr{llama_sampler_init_mirostat_v2(
                            spec.seed, spec.mirostat_entropy, spec.mirostat_learning_rate)},
                        "mirostat_v2");
}

[[nodiscard]] bool ends_with_greedy_selector(const skippy::NormalizedSamplingSpec& spec) noexcept {
    if (spec.effective_samplers.empty()) return false;
    const skippy::SamplerKind last = spec.effective_samplers.back();
    if (last == skippy::SamplerKind::temperature) {
        return spec.temperature <= 0.0F && spec.dynatemp_range <= 0.0F;
    }
    return last == skippy::SamplerKind::top_k && spec.top_k == 1;
}

[[nodiscard]] std::expected<void, ChatSamplerFailure>
append_configured_stages(LlamaSamplerPtr& chain, const llama_vocab& vocab, std::int32_t n_vocab,
                         const skippy::NormalizedSamplingSpec& spec, std::uint32_t raw_policy_seed,
                         bool& indexed_draw_out) {
    if (spec.mirostat != skippy::MirostatMode::Disabled) {
        return append_mirostat_stages(chain, n_vocab, spec);
    }

    std::expected<void, ChatSamplerFailure> stage_status;
    std::ranges::for_each(spec.effective_samplers, [&](skippy::SamplerKind kind) {
        if (!stage_status) return;
        stage_status = append_one_sampler_kind(chain, vocab, n_vocab, spec, kind);
    });
    if (!stage_status) return stage_status;

    if (ends_with_greedy_selector(spec)) {
        return append_stage(chain, LlamaSamplerPtr{llama_sampler_init_greedy()}, "greedy");
    }
    if (spec.indexed_draw) {
        indexed_draw_out = true;
        return append_stage(
            chain,
            make_indexed_draw_sampler(skippy::ReceiptDrawSeed::from_u32(raw_policy_seed),
                                      skippy::ReceiptDrawIndex::zero()),
            "indexed_draw");
    }
    return append_stage(chain, LlamaSamplerPtr{llama_sampler_init_dist(spec.seed)}, "dist");
}

[[nodiscard]] std::expected<std::vector<skippy::LogitBias>, ChatSamplerFailure>
append_merged_logit_biases(LlamaSamplerPtr& chain, const llama_vocab& vocab, std::int32_t n_vocab,
                           const skippy::NormalizedSamplingSpec& spec) {
    const std::vector<skippy::Token> suppressed = read_suppressed_tokens(vocab);
    const std::vector<skippy::Token> eog =
        spec.ignore_eos ? read_eog_tokens(vocab, n_vocab) : std::vector<skippy::Token>{};
    std::vector<skippy::LogitBias> merged_biases =
        skippy::merge_suppressed_token_biases(spec.logit_bias, suppressed, eog, spec.ignore_eos);

    if (merged_biases.empty()) return merged_biases;

    const auto native_biases = skippy::to_vector(
        merged_biases | std::views::transform([](const skippy::LogitBias& entry) noexcept {
            return llama_logit_bias{
                .token = std::to_underlying(entry.token),
                .bias = entry.bias,
            };
        }));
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

struct PopulateResult {
    bool populated = false;
    bool viable = false;
};

struct TopKPrefixSpec {
    std::int32_t top_k = 0;
    std::size_t n_biased = 0;
    std::size_t n_vocab = 0;
};

[[nodiscard]] std::size_t compute_top_k_prefix(const llama_sampler* chain,
                                               const TopKPrefixSpec& spec) noexcept {
    if (chain == nullptr || spec.top_k <= 0) return 0U;
    const auto top_k_u = skippy::narrow<std::size_t>(spec.top_k);
    if (!top_k_u) return 0U;
    const auto stage_count = skippy::narrow<std::size_t>(llama_sampler_chain_n(chain));
    if (!stage_count || *stage_count == 0U) return 0U;

    const auto stage_name = [&](std::size_t idx) noexcept -> std::string_view {
        const auto stage_idx = skippy::narrow<std::int32_t>(idx);
        if (!stage_idx) return {};
        const llama_sampler* const stage =
            llama_sampler_chain_get(const_cast<llama_sampler*>(chain), *stage_idx);
        if (stage == nullptr) return {};
        const char* const raw_name = llama_sampler_name(stage);
        return raw_name != nullptr ? std::string_view{raw_name} : std::string_view{};
    };

    const auto indices = std::views::iota(std::size_t{0}, *stage_count);
    const auto first = std::ranges::find_if(indices, [&](std::size_t idx) noexcept {
        const std::string_view name = stage_name(idx);
        return !name.empty() && !name.starts_with('?') && name != "logit-bias";
    });
    if (first == indices.end() || stage_name(*first) != "top-k") return 0U;

    const auto prefix = skippy::checked_add<std::size_t>(*top_k_u, spec.n_biased);
    if (!prefix || *prefix >= spec.n_vocab) return 0U;
    return *prefix;
}

[[nodiscard]] PopulateResult populate_top_candidates(std::span<const float> logits_span,
                                                     std::size_t keep,
                                                     std::span<const llama_token> biased,
                                                     std::vector<llama_token_data>& out,
                                                     std::vector<llama_token>& kept_scratch) {
    constexpr float kMaxFinite = std::numeric_limits<float>::max();
    constexpr float kNegInf = -std::numeric_limits<float>::infinity();
    constexpr std::size_t kChunk = 64U;
    const auto larger = [](const llama_token_data& a, const llama_token_data& b) noexcept {
        return a.logit > b.logit;
    };

    out.clear();
    out.reserve(keep + biased.size());
    const std::size_t n_chunks = (logits_span.size() + kChunk - 1U) / kChunk;
    const bool has_bad =
        std::ranges::any_of(std::views::iota(std::size_t{0}, n_chunks), [&](std::size_t chunk_idx) {
            const std::size_t start = chunk_idx * kChunk;
            const std::size_t end = std::min(logits_span.size(), start + kChunk);
            const auto chunk_span = logits_span.subspan(start, end - start);
            const bool full = out.size() == keep;
            const float floor = full ? out.front().logit : kNegInf;
            std::size_t beats = 0U;
            std::size_t bad = 0U;
            std::ranges::for_each(chunk_span, [&](float v) noexcept {
                beats += static_cast<std::size_t>(v > floor);
                bad += static_cast<std::size_t>(!(v <= kMaxFinite));
            });
            if (bad > 0U) return true;
            if (!full || beats > 0U) {
                std::ranges::for_each(std::views::iota(start, end), [&](std::size_t idx) {
                    const float logit = logits_span[idx];
                    const auto id =
                        static_cast<llama_token>(idx); // bounded by: idx < n_vocab <= INT32_MAX
                    if (out.size() < keep) {
                        out.push_back(llama_token_data{.id = id, .logit = logit, .p = 0.0F});
                        std::ranges::push_heap(out, larger);
                    } else if (logit > out.front().logit) {
                        std::ranges::pop_heap(out, larger);
                        out.back() = llama_token_data{.id = id, .logit = logit, .p = 0.0F};
                        std::ranges::push_heap(out, larger);
                    }
                });
            }
            return false;
        });
    if (has_bad) {
        return {.populated = true, .viable = false};
    }

    if (!biased.empty()) {
        kept_scratch.clear();
        kept_scratch.reserve(out.size());
        std::ranges::transform(out, std::back_inserter(kept_scratch),
                               [](const llama_token_data& d) noexcept { return d.id; });
        std::ranges::sort(kept_scratch);
        std::ranges::for_each(biased, [&](llama_token id) {
            const auto idx = skippy::narrow<std::size_t>(id);
            if (idx && *idx < logits_span.size() && !std::ranges::binary_search(kept_scratch, id)) {
                out.push_back(llama_token_data{.id = id, .logit = logits_span[*idx], .p = 0.0F});
            }
        });
    }

    const bool any_finite = std::ranges::any_of(
        out, [](const llama_token_data& d) noexcept { return std::isfinite(d.logit); });
    return {.populated = true, .viable = any_finite};
}

[[nodiscard]] PopulateResult
populate_candidates(const llama_vocab& vocab, llama_context& ctx, std::int32_t logits_index,
                    const SampledBuffers& buffers, std::vector<llama_token_data>& candidates,
                    std::size_t top_k_prefix = 0U, std::span<const llama_token> biased_tokens = {},
                    std::vector<llama_token>* kept_scratch = nullptr) {
    constexpr float kNegInf = -std::numeric_limits<float>::infinity();
    if (buffers.backend_probs != nullptr) {
        const std::uint32_t count = llama_get_sampled_probs_count_ith(&ctx, logits_index);
        const llama_token* const ids = llama_get_sampled_candidates_ith(&ctx, logits_index);
        if (count == 0 || ids == nullptr || buffers.backend_logits == nullptr) return {};
        candidates.resize(count);
        bool any_finite = false;
        bool all_safe = true;
        std::ranges::for_each(std::views::iota(std::uint32_t{0}, count), [&](std::uint32_t i) {
            const float logit = buffers.backend_logits[i];
            const bool finite = std::isfinite(logit);
            any_finite = any_finite || finite;
            all_safe = all_safe && (finite || logit == kNegInf);
            candidates[i] = llama_token_data{
                .id = ids[i],
                .logit = logit,
                .p = buffers.backend_probs[i],
            };
        });
        return {.populated = true, .viable = all_safe && any_finite};
    }
    if (buffers.backend_logits != nullptr) {
        const std::uint32_t count = llama_get_sampled_logits_count_ith(&ctx, logits_index);
        const llama_token* const ids = llama_get_sampled_candidates_ith(&ctx, logits_index);
        if (count == 0 || ids == nullptr) return {};
        candidates.resize(count);
        bool any_finite = false;
        bool all_safe = true;
        std::ranges::for_each(std::views::iota(std::uint32_t{0}, count), [&](std::uint32_t i) {
            const float logit = buffers.backend_logits[i];
            const bool finite = std::isfinite(logit);
            any_finite = any_finite || finite;
            all_safe = all_safe && (finite || logit == kNegInf);
            candidates[i] = llama_token_data{
                .id = ids[i],
                .logit = logit,
                .p = 0.0F,
            };
        });
        return {.populated = true, .viable = all_safe && any_finite};
    }
    const std::int32_t n_vocab = llama_vocab_n_tokens(&vocab);
    if (n_vocab <= 0 || buffers.raw_logits == nullptr) return {};
    const auto vocab_size = skippy::narrow<std::size_t>(n_vocab);
    if (!vocab_size) return {};
    const std::span<const float> logits_span{buffers.raw_logits, *vocab_size};
    if (top_k_prefix > 0U && top_k_prefix < *vocab_size && kept_scratch != nullptr) {
        return populate_top_candidates(logits_span, top_k_prefix, biased_tokens, candidates,
                                       *kept_scratch);
    }
    candidates.resize(*vocab_size);
    bool any_finite = false;
    bool all_safe = true;
    std::ranges::for_each(std::views::iota(std::int32_t{0}, n_vocab), [&](llama_token tok) {
        const auto idx = static_cast<std::size_t>(tok); // bounded by: tok in [0, n_vocab)
        const float logit = logits_span[idx];
        const bool finite = std::isfinite(logit);
        any_finite = any_finite || finite;
        all_safe = all_safe && (finite || logit == kNegInf);
        candidates[idx] = llama_token_data{
            .id = tok,
            .logit = logit,
            .p = 0.0F,
        };
    });
    return {.populated = true, .viable = all_safe && any_finite};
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
    bool any_finite = false;
    const bool all_safe = std::ranges::all_of(view, [&](const llama_token_data& cand) noexcept {
        if (std::isfinite(cand.logit)) {
            any_finite = true;
            return true;
        }
        return cand.logit == -std::numeric_limits<float>::infinity();
    });
    return all_safe && any_finite;
}

[[nodiscard]] std::expected<void, ChatSamplerFailure>
apply_chain_stages(llama_sampler* chain, llama_token_data_array& cur_p) {
    if (cur_p.data == nullptr || cur_p.size == 0) {
        return fail(ChatSamplerError::Exhausted, "all candidate tokens were masked or non-finite");
    }
    const auto stage_count = skippy::narrow<std::size_t>(llama_sampler_chain_n(chain));
    if (!stage_count || *stage_count == 0) {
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
            if (idx + 1U == *stage_count && !has_viable_candidate(cur_p)) {
                return false;
            }
            llama_sampler_apply(stage, &cur_p);
            return cur_p.size > 0;
        });
    if (!viable) {
        return fail(ChatSamplerError::Exhausted, "all candidate tokens were masked or non-finite");
    }
    return {};
}

struct SamplerHandles {
    llama_sampler* chain = nullptr;
    llama_sampler* grammar = nullptr;
    llama_sampler* reasoning_budget = nullptr;
    bool grammar_lazy = false;
};

[[nodiscard]] bool grammar_should_apply(const SamplerHandles& handles) noexcept {
    if (handles.grammar == nullptr) return false;
    if (handles.reasoning_budget == nullptr || !handles.grammar_lazy) return true;
    const ReasoningBudgetState state = reasoning_budget_state(*handles.reasoning_budget);
    return state == ReasoningBudgetState::Idle || state == ReasoningBudgetState::Done;
}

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
        if (handles.reasoning_budget != nullptr) {
            llama_sampler_apply(handles.reasoning_budget, &cur_p);
        }
        if (const auto applied = apply_chain_stages(handles.chain, cur_p); !applied) {
            return std::unexpected(applied.error());
        }
        auto chosen = read_selected_viable_token(cur_p);
        if (!chosen || !grammar_should_apply(handles)) return chosen;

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

        const PopulateResult repop =
            populate_candidates(vocab, ctx, logits_index, buffers, candidates);
        if (!repop.populated) {
            return fail(ChatSamplerError::Exhausted,
                        "no candidate logits available for grammar resampling");
        }
        if (!repop.viable) {
            return fail(ChatSamplerError::Exhausted,
                        "all candidate tokens were masked or non-finite");
        }
        cur_p = llama_token_data_array{
            .data = candidates.data(),
            .size = candidates.size(),
            .selected = -1,
            .sorted = false,
        };
        if (handles.reasoning_budget != nullptr) {
            llama_sampler_apply(handles.reasoning_budget, &cur_p);
        }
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

struct ChatConstraintSamplers {
    LlamaSamplerPtr grammar;
    LlamaSamplerPtr reasoning_budget;
    std::vector<llama_token> prefill_tokens;
    bool prefill_grammar = false;
};

[[nodiscard]] std::expected<ChatConstraintSamplers, ChatSamplerFailure>
build_chat_constraint_samplers(const llama_vocab& vocab, const ChatSamplerConfig& config,
                               skippy::NormalizedSamplingSpec& spec) {
    ChatConstraintSamplers out;
    if (!config.chat_metadata.has_value()) return out;
    const skippy::ChatSamplingMetadataSpec& metadata = *config.chat_metadata;

    if (spec.has_grammar) {
        auto built_grammar = build_grammar_sampler(vocab, metadata);
        if (!built_grammar) return std::unexpected(built_grammar.error());
        out.grammar = std::move(*built_grammar);
    }

    auto computed_prefill = compute_prefill_tokens(vocab, metadata.generation_prompt);
    if (!computed_prefill) return std::unexpected(computed_prefill.error());
    out.prefill_tokens = std::move(*computed_prefill);
    out.prefill_grammar = metadata.prefill_grammar;

    if (spec.has_reasoning_budget) {
        auto built_rbudget =
            build_reasoning_budget_for_chat(vocab, metadata, spec, config.configure_reasoning);
        if (!built_rbudget) return std::unexpected(built_rbudget.error());
        out.reasoning_budget = std::move(*built_rbudget);
    }

    try {
        if (out.grammar && !spec.grammar_lazy && out.prefill_grammar) {
            llama_sampler& grmr = *out.grammar;
            std::ranges::for_each(out.prefill_tokens,
                                  [&grmr](llama_token tok) { llama_sampler_accept(&grmr, tok); });
        }
        if (out.reasoning_budget) {
            llama_sampler& rbudget = *out.reasoning_budget;
            std::ranges::for_each(out.prefill_tokens, [&rbudget](llama_token tok) {
                llama_sampler_accept(&rbudget, tok);
            });
        }
    } catch (const std::exception& error) {
        return fail(ChatSamplerError::InitFailed,
                    error.what() != nullptr ? error.what() : "failed to apply generation prefill");
    } catch (...) {
        return fail(ChatSamplerError::InitFailed, "failed to apply generation prefill");
    }

    return out;
}

[[nodiscard]] std::expected<bool, ChatSamplerFailure>
append_sampling_selector_stages(LlamaSamplerPtr& chain, const llama_vocab& vocab,
                                std::int32_t n_vocab, const skippy::SamplingPolicy& policy,
                                const skippy::NormalizedSamplingSpec& spec,
                                bool& indexed_draw_out) {
    const bool use_greedy_chain = !spec.enabled || spec.greedy_equivalent;
    if (use_greedy_chain) {
        if (auto res = append_stage(chain, LlamaSamplerPtr{llama_sampler_init_greedy()}, "greedy");
            !res) {
            return std::unexpected(res.error());
        }
        return !spec.has_grammar && !spec.has_reasoning_budget;
    }
    if (auto res =
            append_configured_stages(chain, vocab, n_vocab, spec, policy.seed, indexed_draw_out);
        !res) {
        return std::unexpected(res.error());
    }
    return !spec.has_grammar && !spec.has_reasoning_budget &&
           spec.mirostat == skippy::MirostatMode::Disabled &&
           skippy::selects_argmax(skippy::to_argmax_eligibility(policy), spec.effective_samplers);
}

} // namespace

// NOLINTNEXTLINE(skippy-no-raw-pointer): C ABI deleter for std::unique_ptr<llama_sampler, LlamaSamplerDeleter>
void LlamaSamplerDeleter::operator()(llama_sampler* smpl) const noexcept {
    if (smpl != nullptr) {
        llama_sampler_free(smpl);
    }
}

LlamaSamplerPtr make_reasoning_budget_sampler(const ReasoningBudgetSamplerSpec& spec) {
    return build_reasoning_budget_sampler_impl(spec, {}, 0U);
}

LlamaSamplerPtr make_reasoning_budget_sampler(const llama_vocab& vocab,
                                              const ReasoningBudgetSamplerSpec& spec) {
    const std::int32_t n_vocab = llama_vocab_n_tokens(&vocab);
    const auto vocab_size = skippy::narrow<std::size_t>(n_vocab);
    if (!vocab_size || !spec.budget.is_enforced()) {
        return build_reasoning_budget_sampler_impl(spec, {}, 0U);
    }
    return build_reasoning_budget_sampler_impl(spec, build_utf8_complete_bits(vocab, *vocab_size),
                                               *vocab_size);
}

ReasoningBudgetState reasoning_budget_state(const llama_sampler& sampler) noexcept {
    // NOLINTNEXTLINE(skippy-no-raw-pointer): non-owning probe of reasoning-budget ctx
    const ReasoningBudgetSamplerCtx* const ctx = as_reasoning_budget_ctx(sampler);
    return ctx != nullptr ? ctx->state : ReasoningBudgetState::Idle;
}

std::optional<std::span<const skippy::Token>>
reasoning_budget_end_match(const llama_sampler& sampler) noexcept {
    // NOLINTNEXTLINE(skippy-no-raw-pointer): non-owning probe of reasoning-budget ctx
    const ReasoningBudgetSamplerCtx* const ctx = as_reasoning_budget_ctx(sampler);
    if (ctx == nullptr || ctx->state != ReasoningBudgetState::Done || !ctx->end_match.has_value() ||
        *ctx->end_match >= ctx->end_matcher.seqs.size()) {
        return std::nullopt;
    }
    return std::span<const skippy::Token>{ctx->end_matcher.seqs[*ctx->end_match]};
}

bool force_reasoning_budget(llama_sampler& sampler) noexcept {
    // NOLINTNEXTLINE(skippy-no-raw-pointer): non-owning mutation of reasoning-budget ctx
    ReasoningBudgetSamplerCtx* const ctx = as_reasoning_budget_ctx(sampler);
    if (ctx == nullptr || ctx->state != ReasoningBudgetState::Counting) return false;
    ctx->state = ReasoningBudgetState::Forcing;
    ctx->force_pos = 0;
    ctx->forcing_started = false;
    ctx->end_matcher.reset();
    return true;
}

ChatSampler::ChatSampler(InitState&& state) noexcept
    : chain_(std::move(state.chain)), grammar_(std::move(state.grammar)),
      reasoning_budget_(std::move(state.reasoning_budget)), policy_(std::move(state.policy)),
      spec_(std::move(state.spec)), argmax_plan_(std::move(state.argmax_plan)),
      prefill_tokens_(std::move(state.prefill_tokens)),
      biased_tokens_(std::move(state.biased_tokens)), top_k_prefix_(state.top_k_prefix),
      argmax_eligible_(state.argmax_eligible), has_chat_metadata_(state.has_chat_metadata),
      indexed_draw_(state.indexed_draw), prefill_grammar_(state.prefill_grammar),
      has_non_finite_bias_(state.has_non_finite_bias) {}

ChatSampler::ChatSampler(ChatSampler&& other) noexcept
    : chain_(std::move(other.chain_)), grammar_(std::move(other.grammar_)),
      reasoning_budget_(std::move(other.reasoning_budget_)), policy_(std::move(other.policy_)),
      spec_(std::exchange(other.spec_, skippy::NormalizedSamplingSpec{})),
      argmax_plan_(std::move(other.argmax_plan_)),
      prefill_tokens_(std::move(other.prefill_tokens_)),
      biased_tokens_(std::move(other.biased_tokens_)),
      kept_scratch_(std::move(other.kept_scratch_)), candidates_(std::move(other.candidates_)),
      top_k_prefix_(std::exchange(other.top_k_prefix_, 0U)),
      attached_seq_id_(std::exchange(other.attached_seq_id_, std::nullopt)),
      backend_state_(std::exchange(other.backend_state_, skippy::BackendSamplerState{})),
      history_cursor_(std::exchange(other.history_cursor_, skippy::SamplerHistoryCursor{})),
      argmax_eligible_(std::exchange(other.argmax_eligible_, false)),
      has_chat_metadata_(std::exchange(other.has_chat_metadata_, false)),
      indexed_draw_(std::exchange(other.indexed_draw_, false)),
      prefill_grammar_(std::exchange(other.prefill_grammar_, false)),
      has_non_finite_bias_(std::exchange(other.has_non_finite_bias_, false)) {}

ChatSampler& ChatSampler::operator=(ChatSampler&& other) noexcept {
    if (this == &other) return *this;
    chain_ = std::move(other.chain_);
    grammar_ = std::move(other.grammar_);
    reasoning_budget_ = std::move(other.reasoning_budget_);
    policy_ = std::move(other.policy_);
    spec_ = std::exchange(other.spec_, skippy::NormalizedSamplingSpec{});
    argmax_plan_ = std::move(other.argmax_plan_);
    prefill_tokens_ = std::move(other.prefill_tokens_);
    biased_tokens_ = std::move(other.biased_tokens_);
    kept_scratch_ = std::move(other.kept_scratch_);
    candidates_ = std::move(other.candidates_);
    top_k_prefix_ = std::exchange(other.top_k_prefix_, 0U);
    attached_seq_id_ = std::exchange(other.attached_seq_id_, std::nullopt);
    backend_state_ = std::exchange(other.backend_state_, skippy::BackendSamplerState{});
    history_cursor_ = std::exchange(other.history_cursor_, skippy::SamplerHistoryCursor{});
    argmax_eligible_ = std::exchange(other.argmax_eligible_, false);
    has_chat_metadata_ = std::exchange(other.has_chat_metadata_, false);
    indexed_draw_ = std::exchange(other.indexed_draw_, false);
    prefill_grammar_ = std::exchange(other.prefill_grammar_, false);
    has_non_finite_bias_ = std::exchange(other.has_non_finite_bias_, false);
    return *this;
}

std::expected<ChatSampler, ChatSamplerFailure>
ChatSampler::create(const llama_vocab& vocab, const ChatSamplerConfig& config) {
    const std::int32_t n_vocab = llama_vocab_n_tokens(&vocab);
    if (n_vocab <= 0) {
        return fail(ChatSamplerError::InvalidArgument,
                    "vocabulary must contain at least one token");
    }

    auto planned = config.chat_metadata.has_value()
                       ? skippy::validate_chat_sampling_plan(config.policy, *config.chat_metadata,
                                                             config.configure_reasoning)
                       : skippy::validate_sampling_plan(config.policy);
    if (!planned) {
        return std::unexpected(map_chat_sampling_error(planned.error()));
    }
    skippy::NormalizedSamplingSpec spec = std::move(*planned);

    if (spec.has_grammar &&
        std::ranges::any_of(spec.logit_bias, [&vocab](const skippy::LogitBias& entry) noexcept {
            return std::isinf(entry.bias) && entry.bias < 0.0F &&
                   llama_vocab_is_eog(&vocab, std::to_underlying(entry.token));
        })) {
        return fail(ChatSamplerError::InvalidArgument,
                    "EOG tokens cannot be banned when a grammar is set");
    }

    llama_sampler_chain_params chain_params = llama_sampler_chain_default_params();
    chain_params.no_perf = true;
    LlamaSamplerPtr chain{llama_sampler_chain_init(chain_params)};
    if (!chain) {
        return fail(ChatSamplerError::InitFailed, "failed to initialize llama sampler chain");
    }

    auto constraints = build_chat_constraint_samplers(vocab, config, spec);
    if (!constraints) return std::unexpected(constraints.error());

    const auto merged_biases = append_merged_logit_biases(chain, vocab, n_vocab, spec);
    if (!merged_biases) return std::unexpected(merged_biases.error());

    bool indexed_draw = false;
    const auto argmax_eligible =
        append_sampling_selector_stages(chain, vocab, n_vocab, config.policy, spec, indexed_draw);
    if (!argmax_eligible) return std::unexpected(argmax_eligible.error());

    const bool has_non_finite_bias =
        std::ranges::any_of(*merged_biases, [](const skippy::LogitBias& entry) noexcept {
            return !std::isfinite(entry.bias) &&
                   entry.bias != -std::numeric_limits<float>::infinity();
        });

    auto biased_tokens = skippy::to_vector(
        *merged_biases | std::views::transform([](const skippy::LogitBias& entry) noexcept {
            return std::to_underlying(entry.token);
        }));
    std::ranges::sort(biased_tokens);
    const bool biased_unique = std::ranges::adjacent_find(biased_tokens) == biased_tokens.end();
    const bool whole_vocab =
        spec.has_grammar || spec.has_reasoning_budget || spec.record_logprobs || !biased_unique;
    const auto vocab_size = skippy::narrow<std::size_t>(n_vocab);
    const std::size_t top_k_prefix =
        (whole_vocab || !vocab_size)
            ? 0U
            : compute_top_k_prefix(chain.get(), TopKPrefixSpec{
                                                    .top_k = spec.top_k,
                                                    .n_biased = biased_tokens.size(),
                                                    .n_vocab = *vocab_size,
                                                });

    skippy::ArgmaxPlan argmax_plan;
    if (*argmax_eligible) {
        argmax_plan = skippy::ArgmaxPlan{*merged_biases, n_vocab};
    }

    return ChatSampler{InitState{
        .chain = std::move(chain),
        .grammar = std::move(constraints->grammar),
        .reasoning_budget = std::move(constraints->reasoning_budget),
        .policy = config.policy,
        .spec = std::move(spec),
        .argmax_plan = std::move(argmax_plan),
        .prefill_tokens = std::move(constraints->prefill_tokens),
        .biased_tokens = std::move(biased_tokens),
        .top_k_prefix = top_k_prefix,
        .argmax_eligible = *argmax_eligible,
        .has_chat_metadata = config.chat_metadata.has_value(),
        .indexed_draw = indexed_draw,
        .prefill_grammar = constraints->prefill_grammar,
        .has_non_finite_bias = has_non_finite_bias,
    }};
}

bool ChatSampler::attach_to_context(llama_context& ctx, llama_seq_id seq_id) noexcept {
    if (!chain_) return false;
    if (backend_state_.status() == skippy::BackendSamplerStatus::Attached) return true;
    const skippy::BackendAttachEligibility eligibility{
        .embeddings_context = llama_pooling_type(&ctx) != LLAMA_POOLING_TYPE_NONE,
        .has_chain = chain_ != nullptr,
        .has_grammar = spec_.has_grammar,
        .has_reasoning_budget = spec_.has_reasoning_budget,
        .wants_logprobs = spec_.record_logprobs,
        .greedy_equivalent =
            spec_.greedy_equivalent && !spec_.ignore_eos && spec_.logit_bias.empty(),
    };
    if (!backend_state_.can_attach(eligibility)) return false;
    const auto valid_seq = skippy::ValidSequenceId::parse(seq_id);
    if (!valid_seq || !attach_context_sampler(ctx, *valid_seq, *chain_)) return false;
    backend_state_.mark_attached();
    attached_seq_id_ = seq_id;
    return true;
}

std::expected<void, ChatSamplerFailure> ChatSampler::retire_from_context(llama_context& ctx,
                                                                         llama_seq_id seq_id) {
    if (backend_state_.status() != skippy::BackendSamplerStatus::Attached) return {};
    if (!chain_) {
        return fail(ChatSamplerError::InvalidArgument, "chat sampler has no active chain");
    }
    const auto valid_seq = skippy::ValidSequenceId::parse(seq_id);
    if (!valid_seq) {
        return fail(ChatSamplerError::InvalidArgument, "sequence id must be non-negative");
    }
    try {
        const QuiescedContext quiesced = quiesce(ctx);
        LlamaSamplerPtr replacement{llama_sampler_clone(chain_.get())};
        if (!replacement) {
            return fail(ChatSamplerError::BackendAttachFailed,
                        "failed to clone sampler chain while retiring backend sampler");
        }
        if (!detach_context_sampler(quiesced, *valid_seq)) {
            return fail(ChatSamplerError::BackendAttachFailed,
                        "failed to detach backend sampler from context");
        }
        chain_ = std::move(replacement);
        attached_seq_id_.reset();
        backend_state_.retire();
        return {};
    } catch (const std::exception& error) {
        return fail(ChatSamplerError::BackendAttachFailed,
                    error.what() != nullptr ? error.what() : "failed to retire backend sampler");
    } catch (...) {
        return fail(ChatSamplerError::BackendAttachFailed, "failed to retire backend sampler");
    }
}

bool ChatSampler::grammar_should_apply_internal() const noexcept {
    return grammar_should_apply(SamplerHandles{
        .chain = chain_.get(),
        .grammar = grammar_.get(),
        .reasoning_budget = reasoning_budget_.get(),
        .grammar_lazy = spec_.grammar_lazy,
    });
}

void ChatSampler::replay_prefill_tokens() noexcept {
    if (prefill_tokens_.empty()) return;
    if (grammar_ && !spec_.grammar_lazy && prefill_grammar_) {
        llama_sampler& grmr = *grammar_;
        std::ranges::for_each(prefill_tokens_,
                              [&grmr](llama_token tok) { llama_sampler_accept(&grmr, tok); });
    }
    if (reasoning_budget_) {
        llama_sampler& rbudget = *reasoning_budget_;
        std::ranges::for_each(prefill_tokens_,
                              [&rbudget](llama_token tok) { llama_sampler_accept(&rbudget, tok); });
    }
}

void ChatSampler::accept_token_internal(llama_token token) noexcept {
    if (!chain_) return;
    try {
        const bool is_generated = history_cursor_.is_generated_at(history_cursor_.accepted_count());
        const bool accept_grammar = is_generated && grammar_should_apply_internal();

        if (reasoning_budget_ && is_generated) {
            llama_sampler_accept(reasoning_budget_.get(), token);

            if (grammar_ && !accept_grammar &&
                skippy::llama::reasoning_budget_state(*reasoning_budget_) ==
                    ReasoningBudgetState::Done) {
                if (const auto end_seq = reasoning_budget_end_match(*reasoning_budget_);
                    end_seq.has_value()) {
                    llama_sampler& grmr = *grammar_;
                    std::ranges::for_each(*end_seq, [&grmr](skippy::Token end_tok) {
                        llama_sampler_accept(&grmr, std::to_underlying(end_tok));
                    });
                }
            }
        }
        if (grammar_ && accept_grammar) {
            llama_sampler_accept(grammar_.get(), token);
        }
        llama_sampler_accept(chain_.get(), token);
    } catch (...) {
        backend_state_.mark_row_invalid();
    }
    history_cursor_.advance(1U);
}

void ChatSampler::accept_pending(std::span<const skippy::Token> history) noexcept {
    if (!chain_) return;
    const std::span<const skippy::Token> pending = history_cursor_.pending_tokens(history);
    if (pending.empty()) return;
    ChatSampler& self = *this;
    std::ranges::for_each(pending, [&self](skippy::Token tok) {
        self.accept_token_internal(std::to_underlying(tok));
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
    if (backend_state_.must_discard_processed_row(processed_row)) {
        return fail(ChatSamplerError::SamplingFailed,
                    "cannot sample stale backend-processed logits row");
    }

    if (backend_state_.status() == skippy::BackendSamplerStatus::Attached) {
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

    if (argmax_eligible_ && !spec_.has_grammar && !spec_.has_reasoning_budget) {
        const auto fast = try_argmax_fast_path(vocab, argmax_plan_, buffers);
        if (!fast) return std::unexpected(fast.error());
        if (*fast) {
            backend_state_.record_argmax();
            history_cursor_.advance(1U);
            return **fast;
        }
    }

    if (has_non_finite_bias_) {
        return fail(ChatSamplerError::Exhausted, "logit bias contains +inf or NaN");
    }

    const PopulateResult pop = populate_candidates(vocab, ctx, logits_index, buffers, candidates_,
                                                   top_k_prefix_, biased_tokens_, &kept_scratch_);
    if (!pop.populated) {
        return fail(ChatSamplerError::Exhausted, "no candidate logits available for sampling");
    }
    if (!pop.viable) {
        return fail(ChatSamplerError::Exhausted, "all candidate tokens were masked or non-finite");
    }

    set_indexed_draw_index(draw_index);
    const SamplerHandles handles{
        .chain = chain_.get(),
        .grammar = grammar_.get(),
        .reasoning_budget = reasoning_budget_.get(),
        .grammar_lazy = spec_.grammar_lazy,
    };
    const auto chosen =
        apply_chain_and_grammar(handles, vocab, ctx, logits_index, buffers, candidates_);
    if (!chosen) return std::unexpected(chosen.error());

    accept_token_internal(*chosen);
    return skippy::Token{*chosen};
}

bool ChatSampler::force_reasoning_budget() noexcept {
    if (!reasoning_budget_) return false;
    return skippy::llama::force_reasoning_budget(*reasoning_budget_);
}

ReasoningBudgetState ChatSampler::reasoning_budget_state() const noexcept {
    if (!reasoning_budget_) return ReasoningBudgetState::Idle;
    return skippy::llama::reasoning_budget_state(*reasoning_budget_);
}

void ChatSampler::reset(skippy::PromptGeneratedBoundary generated_start) noexcept {
    try {
        if (chain_) llama_sampler_reset(chain_.get());
        if (grammar_) llama_sampler_reset(grammar_.get());
        if (reasoning_budget_) llama_sampler_reset(reasoning_budget_.get());
        replay_prefill_tokens();
        backend_state_.reset_for_new_turn();
    } catch (...) {
        backend_state_.reset_for_new_turn();
        backend_state_.mark_row_invalid();
    }
    history_cursor_.reset(generated_start);
}

bool ChatSampler::can_reuse_for(const skippy::SamplingPolicy& requested,
                                bool has_chat_metadata) const noexcept {
    if (!chain_ || spec_.has_grammar || spec_.has_reasoning_budget ||
        skippy::ReasoningBudget::from_raw(requested.reasoning_budget_tokens).is_enforced()) {
        return false;
    }
    if (!has_chat_metadata && has_chat_metadata_ &&
        (spec_.ignore_eos || !spec_.logit_bias.empty())) {
        return false;
    }
    return skippy::can_reuse_sampling_chain(
        policy_, requested, has_chat_metadata || has_chat_metadata_,
        backend_state_.status() == skippy::BackendSamplerStatus::Attached,
        backend_state_.status() == skippy::BackendSamplerStatus::Retired);
}

bool ChatSampler::try_reuse(const skippy::SamplingPolicy& requested, bool has_chat_metadata,
                            skippy::PromptGeneratedBoundary generated_start) {
    if (!can_reuse_for(requested, has_chat_metadata)) return false;
    const skippy::ChatSamplingMetadataSpec empty_metadata{};
    auto validated = has_chat_metadata
                         ? skippy::validate_chat_sampling_plan(requested, empty_metadata, false)
                         : skippy::validate_sampling_plan(requested);
    if (!validated) return false;
    reset(generated_start);
    policy_ = requested;
    spec_ = std::move(*validated);
    has_chat_metadata_ = has_chat_metadata;
    backend_state_.record_reuse_hit();
    return true;
}

} // namespace skippy::llama
