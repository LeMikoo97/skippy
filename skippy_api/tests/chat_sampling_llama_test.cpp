#include "llama/chat_sampling.h"

#include "ggml-backend.h"
#include "gguf.h"
#include "llama-cpp.h"

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <concepts>
#include <cstdint>
#include <limits>
#include <memory>
#include <optional>
#include <ranges>
#include <span>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>
#include <vector>

namespace {

using skippy::ChatSamplingMetadataSpec;
using skippy::GrammarTriggerKind;
using skippy::GrammarTriggerSpec;
using skippy::LogitBias;
using skippy::MirostatMode;
using skippy::PromptGeneratedBoundary;
using skippy::ReasoningBudget;
using skippy::SamplerKind;
using skippy::SamplingFlags;
using skippy::SamplingPolicy;
using skippy::Token;
using skippy::llama::ChatSampler;
using skippy::llama::ChatSamplerConfig;
using skippy::llama::ChatSamplerError;
using skippy::llama::ReasoningBudgetSamplerSpec;
using skippy::llama::ReasoningBudgetState;

// ---- Ownership and borrow pins ---------------------------------------------

static_assert(!std::is_default_constructible_v<ChatSampler>);
static_assert(!std::is_copy_constructible_v<ChatSampler>);
static_assert(!std::is_copy_assignable_v<ChatSampler>);
static_assert(std::is_nothrow_move_constructible_v<ChatSampler>);
static_assert(std::is_nothrow_move_assignable_v<ChatSampler>);
static_assert(std::is_nothrow_destructible_v<ChatSampler>);

template <typename T>
concept PolicyBorrow = requires(const T& sampler) { sampler.policy(); };
template <typename T>
concept PolicyBorrowTemporary = requires(T sampler) { std::move(sampler).policy(); };
static_assert(PolicyBorrow<ChatSampler>);
static_assert(!PolicyBorrowTemporary<ChatSampler>);

template <typename T>
concept SpecBorrow = requires(const T& sampler) { sampler.spec(); };
template <typename T>
concept SpecBorrowTemporary = requires(T sampler) { std::move(sampler).spec(); };
static_assert(SpecBorrow<ChatSampler>);
static_assert(!SpecBorrowTemporary<ChatSampler>);

template <typename T>
concept CandidatesBorrow = requires(const T& sampler) { sampler.last_candidates(); };
template <typename T>
concept CandidatesBorrowTemporary = requires(T sampler) { std::move(sampler).last_candidates(); };
static_assert(CandidatesBorrow<ChatSampler>);
static_assert(!CandidatesBorrowTemporary<ChatSampler>);

template <typename T>
concept EndMatchBorrow =
    requires(const T& sampler) { skippy::llama::reasoning_budget_end_match(sampler); };
template <typename T>
concept EndMatchBorrowTemporary =
    requires(T sampler) { skippy::llama::reasoning_budget_end_match(std::move(sampler)); };
static_assert(EndMatchBorrow<llama_sampler>);
static_assert(!EndMatchBorrowTemporary<llama_sampler>);

struct GgufDeleter {
    void operator()(gguf_context* ctx) const noexcept {
        if (ctx != nullptr) gguf_free(ctx);
    }
};

using GgufPtr = std::unique_ptr<gguf_context, GgufDeleter>;

struct SyntheticModel {
    llama_model_ptr model;
    llama_context_ptr ctx;
    const llama_vocab* vocab = nullptr;
    std::int32_t n_vocab = 0;
};

void fill_synthetic_tensor(ggml_tensor* tensor, void* /*userdata*/) {
    const std::int64_t n_elem = ggml_nelements(tensor);
    std::vector<float> values(static_cast<std::size_t>(n_elem), 0.01F);
    if (std::string_view(tensor->name) == "output.weight") {
        // Give token 3 a slightly higher logit than token 4, and token 5 higher than token 3,
        // so greedy and penalty tests have deterministic non-flat logits.
        const std::size_t n_embd = static_cast<std::size_t>(tensor->ne[0]);
        const std::size_t n_vocab = static_cast<std::size_t>(tensor->ne[1]);
        std::ranges::for_each(std::views::iota(std::size_t{0}, n_vocab), [&](std::size_t row) {
            const float val = (static_cast<float>(row) + 1.0F) * 0.05F;
            std::fill_n(values.data() + row * n_embd, n_embd, val);
        });
    }
    ggml_backend_tensor_set(tensor, values.data(), 0, ggml_nbytes(tensor));
}

SyntheticModel make_synthetic_model(std::span<const std::int32_t> suppress_tokens = {},
                                    bool include_thinking_tokens = false) {
    llama_backend_init();

    // Token table: 0=<unk>, 1=<s>, 2=</s>(EOS), 3="a", 4="b", 5="{", 6="}", 7="\"", 8=":",
    // 9="0", 10="1", 11=" ", 12="foo", 13="bar", 14="x", 15="y",
    // optional thinking/UTF-8 tokens: 16="<think>", 17="</think>", 18="\xC3", 19="\xA9", 20="ok"
    std::vector<const char*> tokens{
        "<unk>", "<s>", "</s>", "a", "b",   "{",   "}", "\"",
        ":",     "0",   "1",    " ", "foo", "bar", "x", "y",
    };
    std::vector<std::int32_t> token_types{
        2, 3, 3, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
    };
    if (include_thinking_tokens) {
        tokens.insert(tokens.end(), {"<think>", "</think>", "\xC3", "\xA9", "ok"});
        token_types.insert(token_types.end(), {3, 3, 1, 1, 1});
    }
    std::vector<float> scores(tokens.size(), 0.0F);

    GgufPtr meta{gguf_init_empty()};
    gguf_set_val_str(meta.get(), "general.architecture", "llama");
    gguf_set_val_u32(meta.get(), "llama.vocab_size", static_cast<std::uint32_t>(tokens.size()));
    gguf_set_val_u32(meta.get(), "llama.context_length", 64U);
    gguf_set_val_u32(meta.get(), "llama.embedding_length", 32U);
    gguf_set_val_u32(meta.get(), "llama.feed_forward_length", 64U);
    gguf_set_val_u32(meta.get(), "llama.block_count", 1U);
    gguf_set_val_u32(meta.get(), "llama.attention.head_count", 1U);
    gguf_set_val_u32(meta.get(), "llama.attention.head_count_kv", 1U);
    gguf_set_val_f32(meta.get(), "llama.attention.layer_norm_rms_epsilon", 1e-5F);

    gguf_set_val_str(meta.get(), "tokenizer.ggml.model", "llama");
    gguf_set_arr_str(meta.get(), "tokenizer.ggml.tokens", tokens.data(), tokens.size());
    gguf_set_arr_data(meta.get(), "tokenizer.ggml.token_type", GGUF_TYPE_INT32, token_types.data(),
                      token_types.size());
    gguf_set_arr_data(meta.get(), "tokenizer.ggml.scores", GGUF_TYPE_FLOAT32, scores.data(),
                      scores.size());
    gguf_set_val_u32(meta.get(), "tokenizer.ggml.bos_token_id", 1U);
    gguf_set_val_u32(meta.get(), "tokenizer.ggml.eos_token_id", 2U);
    gguf_set_val_u32(meta.get(), "tokenizer.ggml.unknown_token_id", 0U);
    if (!suppress_tokens.empty()) {
        gguf_set_arr_data(meta.get(), "tokenizer.ggml.suppress_tokens", GGUF_TYPE_INT32,
                          suppress_tokens.data(), suppress_tokens.size());
    }

    llama_model_params mparams = llama_model_default_params();
    std::array<ggml_backend_dev_t, 1> devs{nullptr};
    mparams.devices = devs.data();
    mparams.n_gpu_layers = 0;

    llama_model_ptr model{
        llama_model_init_from_user(meta.get(), fill_synthetic_tensor, nullptr, mparams)};
    if (!model) return {};

    llama_context_params cparams = llama_context_default_params();
    cparams.n_ctx = 32U;
    cparams.n_batch = 32U;
    cparams.n_ubatch = 32U;
    cparams.n_threads = 1;
    cparams.n_threads_batch = 1;

    llama_context_ptr ctx{llama_init_from_model(model.get(), cparams)};
    if (!ctx) return {};

    const llama_vocab* const vocab = llama_model_get_vocab(model.get());
    const std::int32_t n_vocab = llama_vocab_n_tokens(vocab);
    return SyntheticModel{
        .model = std::move(model),
        .ctx = std::move(ctx),
        .vocab = vocab,
        .n_vocab = n_vocab,
    };
}

void decode_single_token(llama_context& ctx, llama_token token, llama_pos pos) {
    llama_batch_ext_ptr batch{llama_batch_ext_init(&ctx)};
    ASSERT_NE(batch, nullptr);
    const std::int32_t idx = llama_batch_ext_add_token(batch.get(), 0, token);
    ASSERT_GE(idx, 0);
    ASSERT_TRUE(llama_batch_ext_set_pos(batch.get(), idx, &pos));
    ASSERT_TRUE(llama_batch_ext_set_output_logits(batch.get(), idx, true));
    ASSERT_EQ(llama_process(&ctx, LLAMA_PROCESS_TYPE_DECODE, batch.get()), 0);
}

[[nodiscard]] std::optional<Token> probe_forced_token(llama_sampler& sampler,
                                                      std::int32_t n_vocab) {
    std::vector<llama_token_data> cur;
    cur.reserve(static_cast<std::size_t>(n_vocab));
    std::ranges::for_each(std::views::iota(std::int32_t{0}, n_vocab), [&](llama_token tok) {
        cur.push_back(llama_token_data{.id = tok, .logit = 1.0F, .p = 0.0F});
    });
    llama_token_data_array cur_p{
        .data = cur.data(), .size = cur.size(), .selected = -1, .sorted = false};
    llama_sampler_apply(&sampler, &cur_p);

    std::size_t finite_count = 0U;
    Token forced{0};
    std::ranges::for_each(cur, [&](const llama_token_data& item) {
        if (std::isfinite(item.logit)) {
            ++finite_count;
            forced = Token{item.id};
        }
    });
    if (finite_count != 1U) return std::nullopt;
    return forced;
}

TEST(ChatSamplingLlamaTest, RejectsInvalidConfigurationsAndNormalizesPlan) {
    const SyntheticModel fixture = make_synthetic_model();
    ASSERT_NE(fixture.vocab, nullptr);

    // Finite reasoning budget with supports_thinking and missing tags is rejected.
    {
        ChatSamplerConfig cfg{};
        cfg.policy.flags.enabled = true;
        cfg.policy.reasoning_budget_tokens = 128;
        cfg.chat_metadata = ChatSamplingMetadataSpec{.supports_thinking = true};
        const auto res = ChatSampler::create(*fixture.vocab, cfg);
        ASSERT_FALSE(res.has_value());
        EXPECT_EQ(res.error().code, ChatSamplerError::InvalidArgument);
        EXPECT_NE(res.error().message.find("thinking tags"), std::string::npos);
    }

    // Plain sampling without chat metadata ignores reasoning_budget_tokens (no tags).
    {
        ChatSamplerConfig cfg{};
        cfg.policy.flags.enabled = true;
        cfg.policy.reasoning_budget_tokens = 128;
        const auto res = ChatSampler::create(*fixture.vocab, cfg);
        ASSERT_TRUE(res.has_value()) << res.error().message;
        EXPECT_FALSE(res->has_reasoning_budget());
        EXPECT_EQ(res->spec().reasoning_budget, *ReasoningBudget::finite(128));
    }

    {
        ChatSamplerConfig cfg{};
        cfg.policy.flags.enabled = true;
        cfg.policy.flags.ignore_eos = true;
        cfg.chat_metadata = ChatSamplingMetadataSpec{.grammar = "root ::= \"a\""};
        const auto res = ChatSampler::create(*fixture.vocab, cfg);
        ASSERT_FALSE(res.has_value());
        EXPECT_EQ(res.error().code, ChatSamplerError::InvalidArgument);
        EXPECT_NE(res.error().message.find("ignore_eos"), std::string::npos);
    }

    {
        // Even with sampling disabled, chat grammar honors ignore_eos and refuses it.
        ChatSamplerConfig cfg{};
        cfg.policy.flags.enabled = false;
        cfg.policy.flags.ignore_eos = true;
        cfg.chat_metadata = ChatSamplingMetadataSpec{.grammar = "root ::= \"a\""};
        const auto res = ChatSampler::create(*fixture.vocab, cfg);
        ASSERT_FALSE(res.has_value());
        EXPECT_EQ(res.error().code, ChatSamplerError::InvalidArgument);
    }

    {
        // Grammar also forbids banning EOG tokens via logit_bias.
        ChatSamplerConfig cfg{};
        cfg.policy.flags.enabled = true;
        cfg.policy.logit_bias.push_back(
            LogitBias{.token = Token{2}, .bias = -std::numeric_limits<float>::infinity()});
        cfg.chat_metadata = ChatSamplingMetadataSpec{.grammar = "root ::= \"a\""};
        const auto res = ChatSampler::create(*fixture.vocab, cfg);
        ASSERT_FALSE(res.has_value());
        EXPECT_EQ(res.error().code, ChatSamplerError::InvalidArgument);
    }

    {
        ChatSamplerConfig cfg{};
        cfg.chat_metadata = ChatSamplingMetadataSpec{.grammar = "%llguidance\nstart: \"a\""};
        const auto res = ChatSampler::create(*fixture.vocab, cfg);
        ASSERT_FALSE(res.has_value());
        EXPECT_EQ(res.error().code, ChatSamplerError::Unsupported);
    }

    {
        ChatSamplerConfig cfg{};
        cfg.chat_metadata = ChatSamplingMetadataSpec{.grammar = "root ::= (invalid"};
        const auto res = ChatSampler::create(*fixture.vocab, cfg);
        ASSERT_FALSE(res.has_value());
        EXPECT_EQ(res.error().code, ChatSamplerError::InitFailed);
    }

    {
        ChatSamplerConfig cfg{};
        cfg.chat_metadata =
            ChatSamplingMetadataSpec{.grammar = "root ::= \"a\"", .grammar_root = ""};
        const auto res = ChatSampler::create(*fixture.vocab, cfg);
        ASSERT_FALSE(res.has_value());
        EXPECT_EQ(res.error().code, ChatSamplerError::InvalidArgument);
    }

    {
        ChatSamplerConfig cfg{};
        cfg.policy.samplers.assign(skippy::kMaxSamplers + 1U, SamplerKind::temperature);
        const auto res = ChatSampler::create(*fixture.vocab, cfg);
        ASSERT_FALSE(res.has_value());
        EXPECT_EQ(res.error().code, ChatSamplerError::InvalidArgument);
    }

    {
        ChatSamplerConfig cfg{};
        cfg.policy.logit_bias.assign(skippy::kMaxLogitBias + 1U,
                                     LogitBias{.token = Token{3}, .bias = 1.0F});
        const auto res = ChatSampler::create(*fixture.vocab, cfg);
        ASSERT_FALSE(res.has_value());
        EXPECT_EQ(res.error().code, ChatSamplerError::InvalidArgument);
    }

    {
        ChatSamplerConfig cfg{};
        cfg.policy.dry_sequence_breakers.assign(skippy::kMaxDrySequenceBreakers + 1U, "\n");
        const auto res = ChatSampler::create(*fixture.vocab, cfg);
        ASSERT_FALSE(res.has_value());
        EXPECT_EQ(res.error().code, ChatSamplerError::InvalidArgument);
    }

    {
        ChatSamplerConfig cfg{};
        cfg.policy.dry_sequence_breakers = {
            std::string(skippy::kMaxDrySequenceBreakerBytes + 1U, 'x')};
        const auto res = ChatSampler::create(*fixture.vocab, cfg);
        ASSERT_FALSE(res.has_value());
        EXPECT_EQ(res.error().code, ChatSamplerError::InvalidArgument);
    }

    {
        ChatSamplerConfig cfg{};
        cfg.policy.mirostat_mode = static_cast<MirostatMode>(99);
        const auto res = ChatSampler::create(*fixture.vocab, cfg);
        ASSERT_FALSE(res.has_value());
        EXPECT_EQ(res.error().code, ChatSamplerError::InvalidArgument);
    }

    {
        ChatSamplerConfig cfg{};
        cfg.chat_metadata = ChatSamplingMetadataSpec{
            .grammar = "root ::= \"a\"",
            .grammar_lazy = true,
            .triggers = {GrammarTriggerSpec{.kind = static_cast<GrammarTriggerKind>(99),
                                            .value = "bad"}},
        };
        const auto res = ChatSampler::create(*fixture.vocab, cfg);
        ASSERT_FALSE(res.has_value());
        EXPECT_EQ(res.error().code, ChatSamplerError::InvalidArgument);
    }
}

TEST(ChatSamplingLlamaTest, GreedyArgmaxPathSuppressedTokensAndMoveInvariants) {
    const std::array<std::int32_t, 1> suppressed{14};
    SyntheticModel fixture = make_synthetic_model(suppressed);
    ASSERT_NE(fixture.vocab, nullptr);
    ASSERT_NE(fixture.ctx, nullptr);

    decode_single_token(*fixture.ctx, 1, 0);

    ChatSamplerConfig cfg{};
    cfg.policy.flags.enabled = true;
    cfg.policy.temperature = 0.0F;
    auto created = ChatSampler::create(*fixture.vocab, cfg);
    ASSERT_TRUE(created.has_value()) << created.error().message;
    EXPECT_TRUE(created->valid());
    EXPECT_TRUE(created->argmax_eligible());
    EXPECT_FALSE(created->has_grammar());
    EXPECT_FALSE(created->has_reasoning_budget());
    EXPECT_EQ(created->reasoning_budget(), ReasoningBudget::disabled());
    EXPECT_FALSE(created->indexed_draw());
    EXPECT_EQ(created->spec().seed, skippy::kDefaultSamplingSeed);

    const auto picked = created->sample_ith(*fixture.vocab, *fixture.ctx, 0, 0);
    ASSERT_TRUE(picked.has_value()) << picked.error().message;
    EXPECT_EQ(created->argmax_count(), 1ULL);
    EXPECT_EQ(created->accepted_count(), 1U);

    // Move construction and move assignment reset all source state.
    ChatSampler moved_ctor{std::move(*created)};
    EXPECT_FALSE(created->valid());
    EXPECT_EQ(created->native(), nullptr);
    EXPECT_FALSE(created->argmax_eligible());
    EXPECT_FALSE(created->backend_enabled());
    EXPECT_FALSE(created->backend_retired());
    EXPECT_EQ(created->accepted_count(), 0U);
    EXPECT_EQ(created->argmax_count(), 0ULL);
    EXPECT_FALSE(created->can_reuse_for(cfg.policy, false));
    EXPECT_FALSE(created->attach_to_context(*fixture.ctx, 0));
    const auto moved_from_sample = created->sample_ith(*fixture.vocab, *fixture.ctx, 0, 0);
    ASSERT_FALSE(moved_from_sample.has_value());
    EXPECT_EQ(moved_from_sample.error().code, ChatSamplerError::InvalidArgument);

    EXPECT_TRUE(moved_ctor.valid());
    EXPECT_EQ(moved_ctor.argmax_count(), 1ULL);
    EXPECT_EQ(moved_ctor.accepted_count(), 1U);

    // Conflicting +inf bias on suppressed token 14 must be discarded so token 4 (+50.0F) wins.
    ChatSamplerConfig bias_cfg{};
    bias_cfg.policy.flags.enabled = true;
    bias_cfg.policy.temperature = 0.0F;
    bias_cfg.policy.logit_bias = {
        LogitBias{.token = Token{14}, .bias = std::numeric_limits<float>::infinity()},
        LogitBias{.token = Token{4}, .bias = 50.0F},
    };
    auto biased = ChatSampler::create(*fixture.vocab, bias_cfg);
    ASSERT_TRUE(biased.has_value()) << biased.error().message;
    EXPECT_TRUE(biased->argmax_eligible());
    const auto biased_pick = biased->sample_ith(*fixture.vocab, *fixture.ctx, 0, 0);
    ASSERT_TRUE(biased_pick.has_value()) << biased_pick.error().message;
    EXPECT_EQ(*biased_pick, Token{4});
}

TEST(ChatSamplingLlamaTest, ExhaustedAndNonFiniteLogitsAreRejectedBeforeDistApply) {
    SyntheticModel fixture = make_synthetic_model();
    ASSERT_NE(fixture.vocab, nullptr);
    ASSERT_NE(fixture.ctx, nullptr);

    decode_single_token(*fixture.ctx, 1, 0);

    // All tokens banned -> Exhausted before accept.
    {
        ChatSamplerConfig cfg{};
        cfg.policy.flags.enabled = true;
        cfg.policy.temperature = 0.8F;
        cfg.policy.samplers = {SamplerKind::top_k, SamplerKind::temperature};
        cfg.policy.top_k = 16;
        std::ranges::for_each(
            std::views::iota(std::int32_t{0}, fixture.n_vocab), [&](llama_token tok) {
                cfg.policy.logit_bias.push_back(LogitBias{
                    .token = Token{tok}, .bias = -std::numeric_limits<float>::infinity()});
            });

        auto sampler = ChatSampler::create(*fixture.vocab, cfg);
        ASSERT_TRUE(sampler.has_value()) << sampler.error().message;
        EXPECT_EQ(sampler->accepted_count(), 0U);

        const auto res = sampler->sample_ith(*fixture.vocab, *fixture.ctx, 0, 0);
        ASSERT_FALSE(res.has_value());
        EXPECT_EQ(res.error().code, ChatSamplerError::Exhausted);
        EXPECT_EQ(sampler->accepted_count(), 0U);
    }

    // +inf or NaN bias with stochastic dist sampler must reject cleanly via std::isfinite guard
    // rather than triggering llama_sampler_dist_apply Debug assert(found).
    std::ranges::for_each(
        std::array<float, 2>{std::numeric_limits<float>::infinity(),
                             std::numeric_limits<float>::quiet_NaN()},
        [&](float bad_bias) {
            ChatSamplerConfig cfg{};
            cfg.policy.flags.enabled = true;
            cfg.policy.seed = 42U;
            cfg.policy.temperature = 0.8F;
            cfg.policy.samplers = {SamplerKind::temperature};
            cfg.policy.logit_bias = {LogitBias{.token = Token{4}, .bias = bad_bias}};

            auto sampler = ChatSampler::create(*fixture.vocab, cfg);
            ASSERT_TRUE(sampler.has_value()) << sampler.error().message;
            const auto res = sampler->sample_ith(*fixture.vocab, *fixture.ctx, 0, 0);
            ASSERT_FALSE(res.has_value());
            EXPECT_EQ(res.error().code, ChatSamplerError::Exhausted);
            EXPECT_EQ(sampler->accepted_count(), 0U);
        });
}

TEST(ChatSamplingLlamaTest, IndexedDrawDeterminismAndGrammarPrefillIsolation) {
    SyntheticModel fixture = make_synthetic_model();
    ASSERT_NE(fixture.vocab, nullptr);
    ASSERT_NE(fixture.ctx, nullptr);

    decode_single_token(*fixture.ctx, 1, 0);

    // Indexed draw must reproduce identical tokens for equal (seed, draw_index) across resets.
    ChatSamplerConfig draw_cfg{};
    draw_cfg.policy.flags.enabled = true;
    draw_cfg.policy.flags.indexed_draw = true;
    draw_cfg.policy.seed = 4242U;
    draw_cfg.policy.temperature = 1.0F;
    draw_cfg.policy.top_k = 16;
    draw_cfg.policy.top_p = 0.95F;
    draw_cfg.policy.min_p = 0.01F;
    draw_cfg.policy.samplers = {SamplerKind::top_k, SamplerKind::top_p, SamplerKind::min_p,
                                SamplerKind::temperature};

    auto draw_sampler = ChatSampler::create(*fixture.vocab, draw_cfg);
    ASSERT_TRUE(draw_sampler.has_value()) << draw_sampler.error().message;
    EXPECT_TRUE(draw_sampler->indexed_draw());

    const auto first_draw = draw_sampler->sample_ith(*fixture.vocab, *fixture.ctx, 0, 7);
    ASSERT_TRUE(first_draw.has_value()) << first_draw.error().message;
    draw_sampler->reset(PromptGeneratedBoundary::zero());
    EXPECT_EQ(draw_sampler->accepted_count(), 0U);
    const auto replay_draw = draw_sampler->sample_ith(*fixture.vocab, *fixture.ctx, 0, 7);
    ASSERT_TRUE(replay_draw.has_value()) << replay_draw.error().message;
    EXPECT_EQ(*replay_draw, *first_draw);

    // Grammar sampler must restrict output to token 3 ("a") even when token 4 ("b") has +50 bias,
    // and accept_pending must ignore prompt tokens prior to `generated_start`.
    ChatSamplerConfig grammar_cfg{};
    grammar_cfg.policy.flags.enabled = true;
    grammar_cfg.policy.temperature = 0.0F;
    grammar_cfg.policy.logit_bias = {LogitBias{.token = Token{4}, .bias = 50.0F}};
    grammar_cfg.chat_metadata = ChatSamplingMetadataSpec{.grammar = "root ::= \"a\""};

    auto grammar_sampler = ChatSampler::create(*fixture.vocab, grammar_cfg);
    ASSERT_TRUE(grammar_sampler.has_value()) << grammar_sampler.error().message;
    EXPECT_TRUE(grammar_sampler->has_grammar());
    EXPECT_FALSE(grammar_sampler->argmax_eligible());

    // Prompt ends with "b" (token 4), which violates `root ::= "a"` if fed into grammar.
    grammar_sampler->reset(PromptGeneratedBoundary::make(2U));
    EXPECT_EQ(grammar_sampler->generated_start().get(), 2U);
    const std::array<Token, 2> prompt{Token{1}, Token{4}};
    grammar_sampler->accept_pending(prompt);
    EXPECT_EQ(grammar_sampler->accepted_count(), 2U);

    const auto constrained = grammar_sampler->sample_ith(*fixture.vocab, *fixture.ctx, 0, 2);
    ASSERT_TRUE(constrained.has_value()) << constrained.error().message;
    EXPECT_EQ(*constrained, Token{3});
    EXPECT_EQ(grammar_sampler->accepted_count(), 3U);

    // Lazy grammar triggers: Token, Word, Pattern, PatternFull.
    ChatSamplerConfig lazy_cfg{};
    lazy_cfg.policy.flags.enabled = true;
    lazy_cfg.policy.temperature = 0.0F;
    lazy_cfg.chat_metadata = ChatSamplingMetadataSpec{
        .grammar = "root ::= \"foo\"",
        .grammar_root = "root",
        .grammar_lazy = true,
        .triggers =
            {
                GrammarTriggerSpec{.kind = GrammarTriggerKind::Token, .token = Token{5}},
                GrammarTriggerSpec{.kind = GrammarTriggerKind::Word, .value = "{a.b}"},
                GrammarTriggerSpec{.kind = GrammarTriggerKind::Pattern, .value = "foo|bar"},
                GrammarTriggerSpec{.kind = GrammarTriggerKind::PatternFull, .value = "foo"},
            },
    };
    auto lazy_sampler = ChatSampler::create(*fixture.vocab, lazy_cfg);
    ASSERT_TRUE(lazy_sampler.has_value()) << lazy_sampler.error().message;
    EXPECT_TRUE(lazy_sampler->has_grammar());
    EXPECT_TRUE(lazy_sampler->grammar_lazy());
}

TEST(ChatSamplingLlamaTest, FullStageChainMirostatReuseAndBackendLifecycle) {
    SyntheticModel fixture = make_synthetic_model();
    ASSERT_NE(fixture.vocab, nullptr);
    ASSERT_NE(fixture.ctx, nullptr);

    decode_single_token(*fixture.ctx, 1, 0);

    // All 9 SamplerKind stages.
    ChatSamplerConfig all_stages{};
    all_stages.policy.flags = SamplingFlags{.enabled = true, .indexed_draw = false};
    all_stages.policy.seed = 77U;
    all_stages.policy.temperature = 0.7F;
    all_stages.policy.dynatemp_range = 0.1F;
    all_stages.policy.dynatemp_exponent = 1.0F;
    all_stages.policy.top_k = 8;
    all_stages.policy.top_p = 0.9F;
    all_stages.policy.min_p = 0.05F;
    all_stages.policy.typical_p = 0.9F;
    all_stages.policy.top_nsigma = 1.5F;
    all_stages.policy.xtc_probability = 0.1F;
    all_stages.policy.xtc_threshold = 0.2F;
    all_stages.policy.penalty_last_n = 8;
    all_stages.policy.repeat_penalty = 1.1F;
    all_stages.policy.dry_multiplier = 0.5F;
    all_stages.policy.dry_base = 1.5F;
    all_stages.policy.dry_allowed_length = 2;
    all_stages.policy.dry_penalty_last_n = 8;
    all_stages.policy.dry_sequence_breakers = {"\n", ":"};
    all_stages.policy.samplers = {
        SamplerKind::penalties, SamplerKind::dry,       SamplerKind::top_n_sigma,
        SamplerKind::top_k,     SamplerKind::typical_p, SamplerKind::top_p,
        SamplerKind::min_p,     SamplerKind::xtc,       SamplerKind::temperature,
    };

    auto stage_sampler = ChatSampler::create(*fixture.vocab, all_stages);
    ASSERT_TRUE(stage_sampler.has_value()) << stage_sampler.error().message;
    const auto staged_pick = stage_sampler->sample_ith(*fixture.vocab, *fixture.ctx, 0, 0);
    ASSERT_TRUE(staged_pick.has_value()) << staged_pick.error().message;

    // Mirostat v1 & v2.
    std::ranges::for_each(
        std::array<MirostatMode, 2>{MirostatMode::V1, MirostatMode::V2}, [&](MirostatMode mode) {
            ChatSamplerConfig miro{};
            miro.policy.flags.enabled = true;
            miro.policy.seed = 9U;
            miro.policy.temperature = 0.8F;
            miro.policy.mirostat_mode = mode;
            miro.policy.mirostat_entropy = 5.0F;
            miro.policy.mirostat_learning_rate = 0.1F;
            auto m_sampler = ChatSampler::create(*fixture.vocab, miro);
            ASSERT_TRUE(m_sampler.has_value()) << m_sampler.error().message;
            const auto m_pick = m_sampler->sample_ith(*fixture.vocab, *fixture.ctx, 0, 0);
            ASSERT_TRUE(m_pick.has_value()) << m_pick.error().message;
        });

    // Backend attach / retire / reuse lifecycle on greedy sampler.
    ChatSamplerConfig greedy_cfg{};
    greedy_cfg.policy.flags.enabled = true;
    greedy_cfg.policy.temperature = 0.0F;
    greedy_cfg.policy.seed = 1U;
    auto backend_sampler = ChatSampler::create(*fixture.vocab, greedy_cfg);
    ASSERT_TRUE(backend_sampler.has_value()) << backend_sampler.error().message;

    SamplingPolicy alt_greedy = greedy_cfg.policy;
    alt_greedy.seed = 2U;
    alt_greedy.top_p = 0.5F;
    EXPECT_TRUE(backend_sampler->can_reuse_for(alt_greedy, false));
    EXPECT_TRUE(backend_sampler->try_reuse(alt_greedy, false, PromptGeneratedBoundary::zero()));
    EXPECT_EQ(backend_sampler->reuse_hit_count(), 1ULL);
    EXPECT_EQ(backend_sampler->spec().seed, 2U);

    const bool attached = backend_sampler->attach_to_context(*fixture.ctx, 0);
    if (attached) {
        EXPECT_TRUE(backend_sampler->backend_enabled());
        const auto ret = backend_sampler->retire_from_context(*fixture.ctx, 0);
        ASSERT_TRUE(ret.has_value()) << ret.error().message;
        EXPECT_FALSE(backend_sampler->backend_enabled());
        EXPECT_TRUE(backend_sampler->backend_retired());
        EXPECT_TRUE(backend_sampler->backend_row_invalid());
        EXPECT_FALSE(backend_sampler->can_reuse_for(alt_greedy, false));

        backend_sampler->mark_row_valid();
        EXPECT_FALSE(backend_sampler->backend_row_invalid());
    }

    backend_sampler->mark_verifying();
    EXPECT_TRUE(backend_sampler->backend_verifying());
    EXPECT_FALSE(backend_sampler->attach_to_context(*fixture.ctx, 0));
    backend_sampler->clear_verifying();
    EXPECT_FALSE(backend_sampler->backend_verifying());
}

TEST(ChatSamplingLlamaTest, StandaloneReasoningBudgetStateMachineCloneResetAndUtf8) {
    // Multi-sequence start/end, finite countdown, re-arming after Done, reset, and clone.
    {
        const ReasoningBudgetSamplerSpec spec{
            .start_sequences = {{Token{10}}, {Token{11}, Token{12}}},
            .end_sequences = {{Token{20}}, {Token{21}, Token{22}}},
            .forced_tokens = {Token{30}, Token{21}, Token{22}},
            .budget = *ReasoningBudget::finite(3),
            .initial_state = ReasoningBudgetState::Idle,
        };
        auto smpl = skippy::llama::make_reasoning_budget_sampler(spec);
        ASSERT_NE(smpl, nullptr);
        EXPECT_EQ(skippy::llama::reasoning_budget_state(*smpl), ReasoningBudgetState::Idle);
        EXPECT_FALSE(skippy::llama::force_reasoning_budget(*smpl));

        // Second start sequence activates Counting.
        llama_sampler_accept(smpl.get(), 11);
        EXPECT_EQ(skippy::llama::reasoning_budget_state(*smpl), ReasoningBudgetState::Idle);
        llama_sampler_accept(smpl.get(), 12);
        EXPECT_EQ(skippy::llama::reasoning_budget_state(*smpl), ReasoningBudgetState::Counting);

        // Clone mid-counting preserves remaining=2 after accepting one token.
        llama_sampler_accept(smpl.get(), 5);
        skippy::llama::LlamaSamplerPtr cloned{llama_sampler_clone(smpl.get())};
        ASSERT_NE(cloned, nullptr);
        EXPECT_EQ(skippy::llama::reasoning_budget_state(*cloned), ReasoningBudgetState::Counting);

        llama_sampler_accept(cloned.get(), 6);
        EXPECT_EQ(skippy::llama::reasoning_budget_state(*cloned), ReasoningBudgetState::Counting);
        llama_sampler_accept(cloned.get(), 7);
        EXPECT_EQ(skippy::llama::reasoning_budget_state(*cloned), ReasoningBudgetState::Forcing);
        EXPECT_EQ(probe_forced_token(*cloned, 32), Token{30});

        // Clone mid-forcing preserves force_pos and end_match recording.
        llama_sampler_accept(cloned.get(), 30);
        skippy::llama::LlamaSamplerPtr cloned_forcing{llama_sampler_clone(cloned.get())};
        ASSERT_NE(cloned_forcing, nullptr);
        EXPECT_EQ(probe_forced_token(*cloned_forcing, 32), Token{21});
        llama_sampler_accept(cloned_forcing.get(), 21);
        EXPECT_EQ(probe_forced_token(*cloned_forcing, 32), Token{22});
        llama_sampler_accept(cloned_forcing.get(), 22);
        EXPECT_EQ(skippy::llama::reasoning_budget_state(*cloned_forcing),
                  ReasoningBudgetState::Done);
        const auto end_match = skippy::llama::reasoning_budget_end_match(*cloned_forcing);
        ASSERT_TRUE(end_match.has_value());
        EXPECT_EQ(end_match->size(), 2U);
        EXPECT_EQ((*end_match)[0], Token{21});
        EXPECT_EQ((*end_match)[1], Token{22});

        // Re-arm on new start tag clears end_match and gives fresh budget window.
        llama_sampler_accept(cloned_forcing.get(), 10);
        EXPECT_EQ(skippy::llama::reasoning_budget_state(*cloned_forcing),
                  ReasoningBudgetState::Counting);
        EXPECT_FALSE(skippy::llama::reasoning_budget_end_match(*cloned_forcing).has_value());

        // Reset restores Idle and full budget.
        llama_sampler_reset(cloned_forcing.get());
        EXPECT_EQ(skippy::llama::reasoning_budget_state(*cloned_forcing),
                  ReasoningBudgetState::Idle);
        EXPECT_FALSE(probe_forced_token(*cloned_forcing, 32).has_value());

        // Original sampler still has 1 token remaining -> natural end via {21, 22}.
        llama_sampler_accept(smpl.get(), 21);
        llama_sampler_accept(smpl.get(), 22);
        EXPECT_EQ(skippy::llama::reasoning_budget_state(*smpl), ReasoningBudgetState::Done);
        const auto natural_match = skippy::llama::reasoning_budget_end_match(*smpl);
        ASSERT_TRUE(natural_match.has_value());
        EXPECT_EQ((*natural_match)[0], Token{21});
    }

    // Budget = 0 close-immediately & prompt-closed early termination.
    {
        const ReasoningBudgetSamplerSpec zero_spec{
            .start_sequences = {{Token{10}}},
            .end_sequences = {{Token{20}, Token{21}}, {Token{21}}},
            .forced_tokens = {Token{20}, Token{21}},
            .budget = ReasoningBudget::close_immediately(),
            .initial_state = ReasoningBudgetState::Idle,
        };
        auto smpl = skippy::llama::make_reasoning_budget_sampler(zero_spec);
        ASSERT_NE(smpl, nullptr);
        llama_sampler_accept(smpl.get(), 10);
        EXPECT_EQ(skippy::llama::reasoning_budget_state(*smpl), ReasoningBudgetState::Forcing);
        // Without apply() setting forcing_started, prompt-history end tag finishes immediately.
        llama_sampler_accept(smpl.get(), 21);
        EXPECT_EQ(skippy::llama::reasoning_budget_state(*smpl), ReasoningBudgetState::Done);
        const auto match = skippy::llama::reasoning_budget_end_match(*smpl);
        ASSERT_TRUE(match.has_value());
        EXPECT_EQ(match->size(), 1U);
        EXPECT_EQ((*match)[0], Token{21});
    }

    // Manual force_reasoning_budget() from Counting.
    {
        const ReasoningBudgetSamplerSpec spec{
            .start_sequences = {{Token{10}}},
            .end_sequences = {{Token{20}}},
            .forced_tokens = {Token{20}},
            .budget = *ReasoningBudget::finite(5),
            .initial_state = ReasoningBudgetState::Idle,
        };
        auto smpl = skippy::llama::make_reasoning_budget_sampler(spec);
        ASSERT_NE(smpl, nullptr);
        llama_sampler_accept(smpl.get(), 10);
        EXPECT_TRUE(skippy::llama::force_reasoning_budget(*smpl));
        EXPECT_EQ(skippy::llama::reasoning_budget_state(*smpl), ReasoningBudgetState::Forcing);
        EXPECT_FALSE(skippy::llama::force_reasoning_budget(*smpl));
        EXPECT_EQ(probe_forced_token(*smpl, 25), Token{20});
    }

    // UTF-8 boundary delay with real synthetic vocab: token 18 ("\xC3") and 19 ("\xA9") are
    // incomplete UTF-8 pieces; token 3 ("a") is complete and transitions WaitingUtf8 -> Forcing.
    {
        const SyntheticModel utf8_model = make_synthetic_model({}, true);
        ASSERT_NE(utf8_model.vocab, nullptr);
        const ReasoningBudgetSamplerSpec utf8_spec{
            .start_sequences = {{Token{16}}},
            .end_sequences = {{Token{17}}},
            .forced_tokens = {Token{17}},
            .budget = *ReasoningBudget::finite(1),
            .initial_state = ReasoningBudgetState::Idle,
        };
        auto smpl = skippy::llama::make_reasoning_budget_sampler(*utf8_model.vocab, utf8_spec);
        ASSERT_NE(smpl, nullptr);
        llama_sampler_accept(smpl.get(), 16); // <think> -> Counting(1)
        llama_sampler_accept(smpl.get(), 18); // "\xC3" exhausts budget -> WaitingUtf8
        EXPECT_EQ(skippy::llama::reasoning_budget_state(*smpl), ReasoningBudgetState::WaitingUtf8);
        llama_sampler_accept(smpl.get(), 19); // "\xA9" orphan continuation -> still WaitingUtf8
        EXPECT_EQ(skippy::llama::reasoning_budget_state(*smpl), ReasoningBudgetState::WaitingUtf8);
        llama_sampler_accept(smpl.get(), 3); // "a" ASCII complete -> Forcing
        EXPECT_EQ(skippy::llama::reasoning_budget_state(*smpl), ReasoningBudgetState::Forcing);
        EXPECT_EQ(probe_forced_token(*smpl, utf8_model.n_vocab), Token{17});
    }
}

TEST(ChatSamplingLlamaTest, ChatSamplerReasoningBudgetEndToEndAndLazyGrammar) {
    SyntheticModel fixture = make_synthetic_model({}, true);
    ASSERT_NE(fixture.vocab, nullptr);
    ASSERT_NE(fixture.ctx, nullptr);

    decode_single_token(*fixture.ctx, 1, 0);

    // 1. Disabled reasoning budget (-1) without lazy grammar leaves reasoning_budget inactive.
    {
        ChatSamplerConfig cfg{};
        cfg.policy.flags.enabled = true;
        cfg.policy.temperature = 0.0F;
        cfg.policy.reasoning_budget_tokens = -1;
        cfg.chat_metadata = ChatSamplingMetadataSpec{
            .supports_thinking = true,
            .thinking_start_tag = "<think>",
            .thinking_end_tags = {"</think>"},
        };
        auto sampler = ChatSampler::create(*fixture.vocab, cfg);
        ASSERT_TRUE(sampler.has_value()) << sampler.error().message;
        EXPECT_FALSE(sampler->has_reasoning_budget());
        EXPECT_EQ(sampler->reasoning_budget(), ReasoningBudget::disabled());
        EXPECT_TRUE(sampler->argmax_eligible());
    }

    // 2. Budget = 0 (close immediately) with generation_prompt prefill "<think>" forces "</think>"
    // on the very first sampled token, disables argmax and backend attach, and replays prefill on
    // reset.
    {
        ChatSamplerConfig cfg{};
        cfg.policy.flags.enabled = true;
        cfg.policy.temperature = 0.0F;
        cfg.policy.reasoning_budget_tokens = 0;
        cfg.chat_metadata = ChatSamplingMetadataSpec{
            .generation_prompt = "<think>",
            .supports_thinking = true,
            .thinking_start_tag = "<think>",
            .thinking_end_tags = {"</think>"},
        };
        auto sampler = ChatSampler::create(*fixture.vocab, cfg);
        ASSERT_TRUE(sampler.has_value()) << sampler.error().message;
        EXPECT_TRUE(sampler->has_reasoning_budget());
        EXPECT_EQ(sampler->reasoning_budget(), ReasoningBudget::close_immediately());
        EXPECT_EQ(sampler->reasoning_budget_state(), ReasoningBudgetState::Forcing);
        EXPECT_FALSE(sampler->argmax_eligible());
        EXPECT_FALSE(sampler->attach_to_context(*fixture.ctx, 0));
        EXPECT_FALSE(sampler->can_reuse_for(cfg.policy, true));

        const auto forced = sampler->sample_ith(*fixture.vocab, *fixture.ctx, 0, 0);
        ASSERT_TRUE(forced.has_value()) << forced.error().message;
        EXPECT_EQ(*forced, Token{17}); // "</think>"
        EXPECT_EQ(sampler->reasoning_budget_state(), ReasoningBudgetState::Done);

        // Next token passes through without forcing (highest synthetic logit is token 20 "ok").
        const auto after_think = sampler->sample_ith(*fixture.vocab, *fixture.ctx, 0, 1);
        ASSERT_TRUE(after_think.has_value()) << after_think.error().message;
        EXPECT_EQ(*after_think, Token{20});

        // Reset replays generation_prompt prefill back to Forcing.
        sampler->reset(PromptGeneratedBoundary::make(1U));
        EXPECT_EQ(sampler->reasoning_budget_state(), ReasoningBudgetState::Forcing);
        EXPECT_EQ(sampler->generated_start().get(), 1U);
        const auto forced_again = sampler->sample_ith(*fixture.vocab, *fixture.ctx, 0, 1);
        ASSERT_TRUE(forced_again.has_value()) << forced_again.error().message;
        EXPECT_EQ(*forced_again, Token{17});
    }

    // 3. Finite budget (2 tokens) with stochastic dist sampling + logit bias.
    {
        ChatSamplerConfig cfg{};
        cfg.policy.flags.enabled = true;
        cfg.policy.seed = 13U;
        cfg.policy.temperature = 0.8F;
        cfg.policy.samplers = {SamplerKind::temperature};
        cfg.policy.reasoning_budget_tokens = 2;
        cfg.policy.logit_bias = {LogitBias{.token = Token{3}, .bias = 20.0F}};
        cfg.chat_metadata = ChatSamplingMetadataSpec{
            .supports_thinking = true,
            .thinking_start_tag = "<think>",
            .thinking_end_tags = {"</think>"},
        };
        auto sampler = ChatSampler::create(*fixture.vocab, cfg);
        ASSERT_TRUE(sampler.has_value()) << sampler.error().message;
        EXPECT_EQ(sampler->reasoning_budget(), *ReasoningBudget::finite(2));
        EXPECT_EQ(sampler->reasoning_budget_state(), ReasoningBudgetState::Idle);

        // Generated "<think>" transitions Idle -> Counting(2).
        const std::array<Token, 1> start_hist{Token{16}};
        sampler->accept_pending(start_hist);
        EXPECT_EQ(sampler->reasoning_budget_state(), ReasoningBudgetState::Counting);

        // Sample 2 reasoning tokens, exhausting budget -> Forcing.
        const auto r1 = sampler->sample_ith(*fixture.vocab, *fixture.ctx, 0, 1);
        ASSERT_TRUE(r1.has_value()) << r1.error().message;
        EXPECT_EQ(sampler->reasoning_budget_state(), ReasoningBudgetState::Counting);

        const auto r2 = sampler->sample_ith(*fixture.vocab, *fixture.ctx, 0, 2);
        ASSERT_TRUE(r2.has_value()) << r2.error().message;
        EXPECT_EQ(sampler->reasoning_budget_state(), ReasoningBudgetState::Forcing);

        // 3rd sample forces "</think>" despite +20 bias on token 3!
        const auto forced_end = sampler->sample_ith(*fixture.vocab, *fixture.ctx, 0, 3);
        ASSERT_TRUE(forced_end.has_value()) << forced_end.error().message;
        EXPECT_EQ(*forced_end, Token{17});
        EXPECT_EQ(sampler->reasoning_budget_state(), ReasoningBudgetState::Done);
    }

    // 4. Exhausted forced token with -inf bias hits Exhausted cleanly (no dist assert(found)).
    {
        ChatSamplerConfig cfg{};
        cfg.policy.flags.enabled = true;
        cfg.policy.seed = 5U;
        cfg.policy.temperature = 0.8F;
        cfg.policy.samplers = {SamplerKind::temperature};
        cfg.policy.reasoning_budget_tokens = 0;
        cfg.policy.logit_bias = {
            LogitBias{.token = Token{17}, .bias = -std::numeric_limits<float>::infinity()}};
        cfg.chat_metadata = ChatSamplingMetadataSpec{
            .generation_prompt = "<think>",
            .supports_thinking = true,
            .thinking_start_tag = "<think>",
            .thinking_end_tags = {"</think>"},
        };
        auto sampler = ChatSampler::create(*fixture.vocab, cfg);
        ASSERT_TRUE(sampler.has_value()) << sampler.error().message;
        EXPECT_EQ(sampler->reasoning_budget_state(), ReasoningBudgetState::Forcing);
        const auto res = sampler->sample_ith(*fixture.vocab, *fixture.ctx, 0, 0);
        ASSERT_FALSE(res.has_value());
        EXPECT_EQ(res.error().code, ChatSamplerError::Exhausted);
    }

    // 5. Unlimited budget + lazy grammar: suppresses grammar inside <think>...</think>
    // and replays end match into lazy grammar when thinking closes.
    {
        ChatSamplerConfig cfg{};
        cfg.policy.flags.enabled = true;
        cfg.policy.temperature = 0.0F;
        cfg.policy.reasoning_budget_tokens = -1;
        cfg.chat_metadata = ChatSamplingMetadataSpec{
            .grammar = R"(root ::= "</think>a")",
            .grammar_lazy = true,
            .triggers = {GrammarTriggerSpec{.kind = GrammarTriggerKind::Token, .token = Token{17}}},
            .supports_thinking = true,
            .thinking_start_tag = "<think>",
            .thinking_end_tags = {"</think>"},
        };
        auto sampler = ChatSampler::create(*fixture.vocab, cfg);
        ASSERT_TRUE(sampler.has_value()) << sampler.error().message;
        EXPECT_TRUE(sampler->has_reasoning_budget());
        EXPECT_TRUE(sampler->has_grammar());
        EXPECT_TRUE(sampler->grammar_lazy());

        // Inside thinking: "<think>" then "b" (token 4, which would be invalid once triggered)
        // must be accepted without triggering lazy grammar, then "</think>" ends thinking and
        // replays Token{17} into lazy grammar, constraining the next token to "a" (token 3)!
        const std::array<Token, 3> history{Token{16}, Token{4}, Token{17}};
        sampler->accept_pending(history);
        EXPECT_EQ(sampler->reasoning_budget_state(), ReasoningBudgetState::Done);

        const auto after_close = sampler->sample_ith(*fixture.vocab, *fixture.ctx, 0, 3);
        ASSERT_TRUE(after_close.has_value()) << after_close.error().message;
        EXPECT_EQ(*after_close, Token{3}); // "a"
    }
}

TEST(ChatSamplingLlamaTest, DegenerateLogitsNanInfAllNegativeDoNotUb) {
    const SyntheticModel fixture = make_synthetic_model();
    ASSERT_NE(fixture.ctx, nullptr);
    ASSERT_NE(fixture.vocab, nullptr);
    ASSERT_GT(fixture.n_vocab, 8);

    decode_single_token(*fixture.ctx, 1, 0);
    float* const raw_logits = llama_get_logits_ith(fixture.ctx.get(), 0);
    ASSERT_NE(raw_logits, nullptr);
    const std::span<float> logits{raw_logits, static_cast<std::size_t>(fixture.n_vocab)};

    ChatSamplerConfig greedy_cfg{};
    greedy_cfg.policy.flags.enabled = true;
    greedy_cfg.policy.temperature = 0.0F;
    auto greedy = ChatSampler::create(*fixture.vocab, greedy_cfg);
    ASSERT_TRUE(greedy.has_value()) << greedy.error().message;

    ChatSamplerConfig stoch_cfg{};
    stoch_cfg.policy.flags.enabled = true;
    stoch_cfg.policy.seed = 42U;
    stoch_cfg.policy.temperature = 0.8F;
    stoch_cfg.policy.top_k = 4;
    stoch_cfg.policy.top_p = 0.9F;
    stoch_cfg.policy.min_p = 0.05F;
    stoch_cfg.policy.samplers = {SamplerKind::top_k, SamplerKind::top_p, SamplerKind::min_p,
                                 SamplerKind::temperature};
    auto stoch = ChatSampler::create(*fixture.vocab, stoch_cfg);
    ASSERT_TRUE(stoch.has_value()) << stoch.error().message;

    const auto check_sample_in_bounds = [&](const auto& result) {
        if (result.has_value()) {
            const std::int32_t raw = std::to_underlying(*result);
            EXPECT_GE(raw, 0);
            EXPECT_LT(raw, fixture.n_vocab);
        }
    };

    // 1. All-negative logits: greedy picks the least-negative token.
    std::ranges::fill(logits, -10.0F);
    logits[6] = -1.0F;
    const auto neg_greedy = greedy->sample_ith(*fixture.vocab, *fixture.ctx, 0, 0);
    ASSERT_TRUE(neg_greedy.has_value()) << neg_greedy.error().message;
    EXPECT_EQ(*neg_greedy, Token{6});
    check_sample_in_bounds(stoch->sample_ith(*fixture.vocab, *fixture.ctx, 0, 0));

    // 2. Partial NaN + finite peak.
    std::ranges::fill(logits, 0.0F);
    logits[3] = std::numeric_limits<float>::quiet_NaN();
    logits[7] = 2.5F;
    check_sample_in_bounds(greedy->sample_ith(*fixture.vocab, *fixture.ctx, 0, 1));
    check_sample_in_bounds(stoch->sample_ith(*fixture.vocab, *fixture.ctx, 0, 1));

    // 3. All NaN logits.
    std::ranges::fill(logits, std::numeric_limits<float>::quiet_NaN());
    check_sample_in_bounds(greedy->sample_ith(*fixture.vocab, *fixture.ctx, 0, 2));
    check_sample_in_bounds(stoch->sample_ith(*fixture.vocab, *fixture.ctx, 0, 2));

    // 4. +inf and -inf mixed logits.
    std::ranges::fill(logits, 0.0F);
    logits[4] = std::numeric_limits<float>::infinity();
    logits[5] = -std::numeric_limits<float>::infinity();
    check_sample_in_bounds(greedy->sample_ith(*fixture.vocab, *fixture.ctx, 0, 3));
    check_sample_in_bounds(stoch->sample_ith(*fixture.vocab, *fixture.ctx, 0, 3));

    // 5. All -inf logits.
    std::ranges::fill(logits, -std::numeric_limits<float>::infinity());
    check_sample_in_bounds(greedy->sample_ith(*fixture.vocab, *fixture.ctx, 0, 4));
    check_sample_in_bounds(stoch->sample_ith(*fixture.vocab, *fixture.ctx, 0, 4));
}

TEST(ChatSamplingLlamaTest, TopKPrefixPreFilterMatchesFullVocabAndRejectsNonFinite) {
    SyntheticModel fixture = make_synthetic_model();
    ASSERT_NE(fixture.vocab, nullptr);
    ASSERT_NE(fixture.ctx, nullptr);
    ASSERT_GE(fixture.n_vocab, 16);

    decode_single_token(*fixture.ctx, 1, 0);
    float* const raw = llama_get_logits_ith(fixture.ctx.get(), 0);
    ASSERT_NE(raw, nullptr);
    const std::span<float> logits{raw, static_cast<std::size_t>(fixture.n_vocab)};

    // Distinct descending peaks at known token ids so top-k pre-filter exercises heap + biased
    // merge.
    std::ranges::fill(logits, -5.0F);
    logits[2] = 6.0F;
    logits[5] = 5.5F;
    logits[9] = 5.0F;
    logits[12] = 4.5F;

    ChatSamplerConfig cfg{};
    cfg.policy.flags.enabled = true;
    cfg.policy.flags.ignore_eos = true;
    cfg.policy.seed = 42U;
    cfg.policy.temperature = 0.7F;
    cfg.policy.top_k = 4;
    cfg.policy.top_p = 0.95F;
    cfg.policy.min_p = 0.05F;
    cfg.policy.samplers = {SamplerKind::top_k, SamplerKind::top_p, SamplerKind::min_p,
                           SamplerKind::temperature};

    auto prefiltered = ChatSampler::create(*fixture.vocab, cfg);
    ASSERT_TRUE(prefiltered.has_value()) << prefiltered.error().message;

    // Setting record_logprobs forces the whole-vocab path while running the identical chain.
    ChatSamplerConfig full_cfg = cfg;
    full_cfg.policy.flags.record_logprobs = true;
    auto full_vocab = ChatSampler::create(*fixture.vocab, full_cfg);
    ASSERT_TRUE(full_vocab.has_value()) << full_vocab.error().message;

    const auto tok_fast = prefiltered->sample_ith(*fixture.vocab, *fixture.ctx, 0, 0);
    const auto tok_full = full_vocab->sample_ith(*fixture.vocab, *fixture.ctx, 0, 0);
    ASSERT_TRUE(tok_fast.has_value()) << tok_fast.error().message;
    ASSERT_TRUE(tok_full.has_value()) << tok_full.error().message;
    EXPECT_EQ(*tok_fast, *tok_full);
    EXPECT_LT(prefiltered->last_candidates().size(), static_cast<std::size_t>(fixture.n_vocab));

    // Partial NaN or +inf anywhere in the vocab must still fail cleanly with Exhausted.
    logits[fixture.n_vocab - 1] = std::numeric_limits<float>::quiet_NaN();
    const auto nan_res = prefiltered->sample_ith(*fixture.vocab, *fixture.ctx, 0, 1);
    ASSERT_FALSE(nan_res.has_value());
    EXPECT_EQ(nan_res.error().code, ChatSamplerError::Exhausted);

    logits[fixture.n_vocab - 1] = std::numeric_limits<float>::infinity();
    const auto inf_res = prefiltered->sample_ith(*fixture.vocab, *fixture.ctx, 0, 2);
    ASSERT_FALSE(inf_res.has_value());
    EXPECT_EQ(inf_res.error().code, ChatSamplerError::Exhausted);
}

} // namespace
