#include "llama/chat_sampling.h"

#include "ggml-backend.h"
#include "gguf.h"
#include "llama-cpp.h"

#include <gtest/gtest.h>

#include <array>
#include <cmath>
#include <concepts>
#include <cstdint>
#include <limits>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>
#include <vector>

namespace {

using skippy::LogitBias;
using skippy::MirostatMode;
using skippy::ReceiptDrawIndex;
using skippy::ReceiptDrawSeed;
using skippy::SamplerKind;
using skippy::SamplingFlags;
using skippy::SamplingPolicy;
using skippy::Token;
using skippy::llama::ChatSampler;
using skippy::llama::ChatSamplerConfig;
using skippy::llama::ChatSamplerError;
using skippy::llama::NativeChatGrammarSpec;
using skippy::llama::NativeGrammarTrigger;
using skippy::llama::NativeGrammarTriggerType;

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
concept CandidatesBorrow = requires(const T& sampler) { sampler.last_candidates(); };
template <typename T>
concept CandidatesBorrowTemporary = requires(T sampler) { std::move(sampler).last_candidates(); };
static_assert(CandidatesBorrow<ChatSampler>);
static_assert(!CandidatesBorrowTemporary<ChatSampler>);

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
        for (std::size_t row = 0; row < n_vocab; ++row) {
            const float val = (static_cast<float>(row) + 1.0F) * 0.05F;
            std::fill_n(values.data() + row * n_embd, n_embd, val);
        }
    }
    ggml_backend_tensor_set(tensor, values.data(), 0, ggml_nbytes(tensor));
}

SyntheticModel make_synthetic_model(std::span<const std::int32_t> suppress_tokens = {}) {
    llama_backend_init();

    // Token table: 0=<unk>, 1=<s>, 2=</s>(EOS), 3="a", 4="b", 5="{", 6="}", 7="\"", 8=":",
    // 9="0", 10="1", 11=" ", 12="foo", 13="bar", 14="x", 15="y"
    std::array<const char*, 16> kTokens{{
        "<unk>",
        "<s>",
        "</s>",
        "a",
        "b",
        "{",
        "}",
        "\"",
        ":",
        "0",
        "1",
        " ",
        "foo",
        "bar",
        "x",
        "y",
    }};
    constexpr std::array<std::int32_t, 16> kTokenTypes{{
        2,
        3,
        3,
        1,
        1,
        1,
        1,
        1,
        1,
        1,
        1,
        1,
        1,
        1,
        1,
        1,
    }};
    constexpr std::array<float, 16> kScores{};

    GgufPtr meta{gguf_init_empty()};
    gguf_set_val_str(meta.get(), "general.architecture", "llama");
    gguf_set_val_u32(meta.get(), "llama.vocab_size", static_cast<std::uint32_t>(kTokens.size()));
    gguf_set_val_u32(meta.get(), "llama.context_length", 64U);
    gguf_set_val_u32(meta.get(), "llama.embedding_length", 32U);
    gguf_set_val_u32(meta.get(), "llama.feed_forward_length", 64U);
    gguf_set_val_u32(meta.get(), "llama.block_count", 1U);
    gguf_set_val_u32(meta.get(), "llama.attention.head_count", 1U);
    gguf_set_val_u32(meta.get(), "llama.attention.head_count_kv", 1U);
    gguf_set_val_f32(meta.get(), "llama.attention.layer_norm_rms_epsilon", 1e-5F);

    gguf_set_val_str(meta.get(), "tokenizer.ggml.model", "llama");
    gguf_set_arr_str(meta.get(), "tokenizer.ggml.tokens", kTokens.data(), kTokens.size());
    gguf_set_arr_data(meta.get(), "tokenizer.ggml.token_type", GGUF_TYPE_INT32, kTokenTypes.data(),
                      kTokenTypes.size());
    gguf_set_arr_data(meta.get(), "tokenizer.ggml.scores", GGUF_TYPE_FLOAT32, kScores.data(),
                      kScores.size());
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

TEST(ChatSamplerLlamaTest, RejectsReasoningBudgetAndInvalidConfigurations) {
    const SyntheticModel fixture = make_synthetic_model();
    ASSERT_NE(fixture.vocab, nullptr);

    {
        ChatSamplerConfig cfg{};
        cfg.has_reasoning_budget = true;
        const auto res = ChatSampler::create(*fixture.vocab, cfg);
        ASSERT_FALSE(res.has_value());
        EXPECT_EQ(res.error().code, ChatSamplerError::Unsupported);
        EXPECT_NE(res.error().message.find("Phase B"), std::string::npos);
    }

    {
        ChatSamplerConfig cfg{};
        cfg.policy.reasoning_budget_tokens = 128;
        const auto res = ChatSampler::create(*fixture.vocab, cfg);
        ASSERT_FALSE(res.has_value());
        EXPECT_EQ(res.error().code, ChatSamplerError::Unsupported);
    }

    {
        ChatSamplerConfig cfg{};
        cfg.policy.flags.enabled = true;
        cfg.policy.flags.ignore_eos = true;
        cfg.grammar = NativeChatGrammarSpec{.grammar = "root ::= \"a\""};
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
        cfg.grammar = NativeChatGrammarSpec{.grammar = "root ::= \"a\""};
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
        cfg.grammar = NativeChatGrammarSpec{.grammar = "root ::= \"a\""};
        const auto res = ChatSampler::create(*fixture.vocab, cfg);
        ASSERT_FALSE(res.has_value());
        EXPECT_EQ(res.error().code, ChatSamplerError::InvalidArgument);
    }

    {
        ChatSamplerConfig cfg{};
        cfg.grammar = NativeChatGrammarSpec{.grammar = "%llguidance\nstart: \"a\""};
        const auto res = ChatSampler::create(*fixture.vocab, cfg);
        ASSERT_FALSE(res.has_value());
        EXPECT_EQ(res.error().code, ChatSamplerError::Unsupported);
    }

    {
        ChatSamplerConfig cfg{};
        cfg.grammar = NativeChatGrammarSpec{.grammar = "root ::= (invalid"};
        const auto res = ChatSampler::create(*fixture.vocab, cfg);
        ASSERT_FALSE(res.has_value());
        EXPECT_EQ(res.error().code, ChatSamplerError::InitFailed);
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
        cfg.grammar = NativeChatGrammarSpec{
            .grammar = "root ::= \"a\"",
            .lazy = true,
            .triggers = {NativeGrammarTrigger{.type = 99, .value = "bad"}},
        };
        const auto res = ChatSampler::create(*fixture.vocab, cfg);
        ASSERT_FALSE(res.has_value());
        EXPECT_EQ(res.error().code, ChatSamplerError::InvalidArgument);
    }
}

TEST(ChatSamplerLlamaTest, GreedyArgmaxPathSuppressedTokensAndMoveInvariants) {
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
    EXPECT_FALSE(created->indexed_draw());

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

TEST(ChatSamplerLlamaTest, ExhaustedLogitsAreRejectedBeforeAccept) {
    SyntheticModel fixture = make_synthetic_model();
    ASSERT_NE(fixture.vocab, nullptr);
    ASSERT_NE(fixture.ctx, nullptr);

    decode_single_token(*fixture.ctx, 1, 0);

    ChatSamplerConfig cfg{};
    cfg.policy.flags.enabled = true;
    cfg.policy.temperature = 0.8F;
    cfg.policy.samplers = {SamplerKind::top_k, SamplerKind::temperature};
    cfg.policy.top_k = 16;
    for (std::int32_t tok = 0; tok < fixture.n_vocab; ++tok) {
        cfg.policy.logit_bias.push_back(
            LogitBias{.token = Token{tok}, .bias = -std::numeric_limits<float>::infinity()});
    }

    auto sampler = ChatSampler::create(*fixture.vocab, cfg);
    ASSERT_TRUE(sampler.has_value()) << sampler.error().message;
    EXPECT_EQ(sampler->accepted_count(), 0U);

    const auto res = sampler->sample_ith(*fixture.vocab, *fixture.ctx, 0, 0);
    ASSERT_FALSE(res.has_value());
    EXPECT_EQ(res.error().code, ChatSamplerError::Exhausted);
    EXPECT_EQ(sampler->accepted_count(), 0U);
}

TEST(ChatSamplerLlamaTest, IndexedDrawDeterminismAndGrammarPrefillIsolation) {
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
    draw_sampler->reset(0);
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
    grammar_cfg.grammar = NativeChatGrammarSpec{.grammar = "root ::= \"a\""};

    auto grammar_sampler = ChatSampler::create(*fixture.vocab, grammar_cfg);
    ASSERT_TRUE(grammar_sampler.has_value()) << grammar_sampler.error().message;
    EXPECT_TRUE(grammar_sampler->has_grammar());
    EXPECT_FALSE(grammar_sampler->argmax_eligible());

    // Prompt ends with "b" (token 4), which violates `root ::= "a"` if fed into grammar.
    grammar_sampler->reset(2);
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
    lazy_cfg.grammar = NativeChatGrammarSpec{
        .grammar = "root ::= \"foo\"",
        .grammar_root = "root",
        .lazy = true,
        .triggers =
            {
                NativeGrammarTrigger{.type = std::to_underlying(NativeGrammarTriggerType::Token),
                                     .token = Token{5}},
                NativeGrammarTrigger{.type = std::to_underlying(NativeGrammarTriggerType::Word),
                                     .value = "{a.b}"},
                NativeGrammarTrigger{.type = std::to_underlying(NativeGrammarTriggerType::Pattern),
                                     .value = "foo|bar"},
                NativeGrammarTrigger{.type =
                                         std::to_underlying(NativeGrammarTriggerType::PatternFull),
                                     .value = "foo"},
            },
    };
    auto lazy_sampler = ChatSampler::create(*fixture.vocab, lazy_cfg);
    ASSERT_TRUE(lazy_sampler.has_value()) << lazy_sampler.error().message;
    EXPECT_TRUE(lazy_sampler->has_grammar());
}

TEST(ChatSamplerLlamaTest, FullStageChainMirostatReuseAndBackendLifecycle) {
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
    for (const MirostatMode mode : {MirostatMode::V1, MirostatMode::V2}) {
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
    }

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
    EXPECT_TRUE(backend_sampler->try_reuse(alt_greedy, false, 0));
    EXPECT_EQ(backend_sampler->reuse_hit_count(), 1ULL);

    const bool attached = backend_sampler->attach_to_context(*fixture.ctx, 0);
    if (attached) {
        EXPECT_TRUE(backend_sampler->backend_enabled());
        // Already decoded row 0 had no backend sampler attached; sampling row 0 retires safely.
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

} // namespace
