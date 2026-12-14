#include "llama/mtp.h"

#include "ggml-backend.h"
#include "gguf.h"
#include "llama-cpp.h"

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <ranges>
#include <span>
#include <string_view>
#include <type_traits>
#include <utility>
#include <vector>

namespace {

using skippy::MtpDraftProposal;
using skippy::MtpHiddenWidth;
using skippy::MtpPrefixState;
using skippy::SequenceId;
using skippy::SessionPosition;
using skippy::Token;
using skippy::llama::MtpDeviceTransferConfig;
using skippy::llama::MtpErrorCode;
using skippy::llama::MtpFailure;
using skippy::llama::MtpNextnMaskMode;
using skippy::llama::MtpNextnRowSlice;
using skippy::llama::MtpProposeAfterRowRequest;
using skippy::llama::MtpProposeRequest;
using skippy::llama::MtpScratch;
using skippy::llama::MtpSyncInput;
using skippy::llama::MtpTargetHandles;

static_assert(std::is_nothrow_move_constructible_v<MtpFailure>);
static_assert(noexcept(MtpFailure::out_of_memory()));
static_assert(!std::is_copy_constructible_v<MtpScratch>);
static_assert(!std::is_copy_assignable_v<MtpScratch>);
static_assert(std::is_nothrow_move_constructible_v<MtpScratch>);
static_assert(std::is_nothrow_move_assignable_v<MtpScratch>);
static_assert(std::is_nothrow_destructible_v<MtpScratch>);
static_assert(std::same_as<std::underlying_type_t<MtpErrorCode>, std::uint8_t>);
static_assert(std::same_as<std::underlying_type_t<MtpNextnMaskMode>, std::uint8_t>);

struct GgufDeleter {
    void operator()(gguf_context* ctx) const noexcept {
        if (ctx != nullptr) gguf_free(ctx);
    }
};

using GgufPtr = std::unique_ptr<gguf_context, GgufDeleter>;

struct SyntheticModel {
    llama_model_ptr model;
    llama_context_ptr ctx;
    std::int32_t n_vocab = 0;
    std::int32_t n_embd = 0;
};

void fill_synthetic_tensor(ggml_tensor* tensor, void* /*userdata*/) {
    const std::int64_t n_elem = ggml_nelements(tensor);
    std::vector<float> values(static_cast<std::size_t>(n_elem), 0.01F);
    if (std::string_view(tensor->name) == "output.weight") {
        const std::size_t n_embd = static_cast<std::size_t>(tensor->ne[0]);
        const std::size_t n_vocab = static_cast<std::size_t>(tensor->ne[1]);
        std::ranges::for_each(std::views::iota(std::size_t{0}, n_vocab), [&](std::size_t row) {
            const float val = (static_cast<float>(row) + 1.0F) * 0.05F;
            std::fill_n(values.data() + row * n_embd, n_embd, val);
        });
    }
    ggml_backend_tensor_set(tensor, values.data(), 0, ggml_nbytes(tensor));
}

SyntheticModel make_synthetic_model(std::span<const std::int32_t> suppress_tokens = {}) {
    llama_backend_init();

    std::vector<const char*> tokens{
        "<unk>", "<s>", "</s>", "a", "b", "c", "d", "e",
    };
    const std::vector<std::int32_t> token_types{
        2, 3, 3, 1, 1, 1, 1, 1,
    };
    const std::vector<float> scores(tokens.size(), 0.0F);

    GgufPtr meta{gguf_init_empty()};
    gguf_set_val_str(meta.get(), "general.architecture", "llama");
    gguf_set_val_u32(meta.get(), "llama.vocab_size", static_cast<std::uint32_t>(tokens.size()));
    gguf_set_val_u32(meta.get(), "llama.context_length", 32U);
    gguf_set_val_u32(meta.get(), "llama.embedding_length", 16U);
    gguf_set_val_u32(meta.get(), "llama.feed_forward_length", 32U);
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
    const std::int32_t n_embd = llama_model_n_embd_out(model.get());
    return SyntheticModel{
        .model = std::move(model),
        .ctx = std::move(ctx),
        .n_vocab = n_vocab,
        .n_embd = n_embd,
    };
}

void expect_invalid(const auto& result) {
    ASSERT_FALSE(result.has_value());
    EXPECT_EQ(result.error().code, MtpErrorCode::InvalidArgument);
    EXPECT_FALSE(result.error().message.empty());
}

TEST(MtpLlamaTest, RejectsNullAndNegativeHandlesBeforeNativeCalls) {
    alignas(64) std::array<std::byte, 64> dummy_storage{};
    auto* fake_ctx = reinterpret_cast<llama_context*>(dummy_storage.data());
    auto* fake_model = reinterpret_cast<const llama_model*>(dummy_storage.data());

    expect_invalid(skippy::llama::inspect_mtp_capabilities(MtpTargetHandles{}));
    expect_invalid(skippy::llama::inspect_mtp_capabilities(
        MtpTargetHandles{.target_ctx = fake_ctx, .sequence_id = SequenceId{-1}}));

    expect_invalid(
        skippy::llama::configure_nextn_embeddings(nullptr, true, MtpNextnMaskMode::Unmasked));
    expect_invalid(skippy::llama::configure_nextn_device_transfer(
        MtpDeviceTransferConfig{.target_ctx = nullptr, .mtp_ctx = fake_ctx, .enabled = true}));
    expect_invalid(skippy::llama::configure_nextn_device_transfer(
        MtpDeviceTransferConfig{.target_ctx = fake_ctx, .mtp_ctx = nullptr, .enabled = true}));

    std::array<float, 32> buf{};
    expect_invalid(skippy::llama::read_nextn_embeddings_rows(
        nullptr, MtpNextnRowSlice{.row0 = 0, .n_rows = 1}, buf));
    expect_invalid(skippy::llama::read_nextn_embeddings_rows(
        fake_ctx, MtpNextnRowSlice{.row0 = -1, .n_rows = 1}, buf));
    expect_invalid(skippy::llama::read_nextn_embeddings_rows(
        fake_ctx, MtpNextnRowSlice{.row0 = 0, .n_rows = 0}, buf));

    expect_invalid(skippy::llama::write_nextn_embeddings_rows(
        nullptr, MtpNextnRowSlice{.row0 = 0, .n_rows = 1}, buf));
    expect_invalid(skippy::llama::write_nextn_embeddings_rows(
        fake_ctx, MtpNextnRowSlice{.row0 = -1, .n_rows = 1}, buf));
    expect_invalid(skippy::llama::write_nextn_embeddings_rows(
        fake_ctx, MtpNextnRowSlice{.row0 = 0, .n_rows = 0}, buf));

    expect_invalid(skippy::llama::greedy_sample_context(nullptr, fake_ctx, 0));
    expect_invalid(skippy::llama::greedy_sample_context(fake_model, nullptr, 0));

    const auto width = MtpHiddenWidth::make(4);
    ASSERT_TRUE(width.has_value());
    auto state_res = MtpPrefixState::make(*width, SessionPosition::zero());
    ASSERT_TRUE(state_res.has_value());
    MtpPrefixState state = std::move(*state_res);
    MtpScratch scratch;
    const std::array<Token, 2> toks{Token{1}, Token{2}};

    expect_invalid(skippy::llama::sync_target_inputs(
        MtpTargetHandles{}, MtpSyncInput{.token_ids = toks, .token_count = 2U}, state, scratch));
    expect_invalid(skippy::llama::sync_target_inputs(
        MtpTargetHandles{.target_ctx = fake_ctx, .sequence_id = SequenceId{-1}},
        MtpSyncInput{.token_ids = toks, .token_count = 2U}, state, scratch));

    expect_invalid(skippy::llama::propose_next_draft(
        MtpTargetHandles{}, MtpProposeRequest{.predicted_token = Token{3}, .max_draft_tokens = 4U},
        state, scratch));
    expect_invalid(skippy::llama::propose_after_row(
        MtpTargetHandles{},
        MtpProposeAfterRowRequest{.predicted_token = Token{3}, .max_draft_tokens = 4U}, state,
        scratch));

    const auto pos5 = SessionPosition::make(5);
    ASSERT_TRUE(pos5.has_value());
    skippy::llama::clear_mtp_state(MtpTargetHandles{}, *pos5, state);
    EXPECT_EQ(state.next_pos(), *pos5);
    EXPECT_FALSE(state.prefix_valid());
    skippy::llama::trim_mtp_state(MtpTargetHandles{}, SessionPosition::zero(), state);
    EXPECT_EQ(state.next_pos(), SessionPosition::zero());
    EXPECT_TRUE(state.prefix_valid());
}

TEST(MtpLlamaTest, InspectsSyntheticModelAndRespectsSuppressedTokensInGreedySample) {
    const std::array<std::int32_t, 1> suppressed{7};
    SyntheticModel synth = make_synthetic_model(suppressed);
    ASSERT_NE(synth.model, nullptr);
    ASSERT_NE(synth.ctx, nullptr);

    const auto caps = skippy::llama::inspect_mtp_capabilities(
        MtpTargetHandles{.target_ctx = synth.ctx.get(), .mtp_ctx = nullptr});
    ASSERT_TRUE(caps.has_value());
    EXPECT_FALSE(caps->available());
    EXPECT_FALSE(caps->is_inkling_arch);
    ASSERT_TRUE(caps->target_hidden_width.has_value());
    EXPECT_EQ(caps->target_hidden_width->as_i32(), 16);

    // Sync/propose cleanly no-op when mtp_ctx is absent.
    auto state_res = MtpPrefixState::make(*caps->target_hidden_width);
    ASSERT_TRUE(state_res.has_value());
    MtpPrefixState state = std::move(*state_res);
    MtpScratch scratch;
    const std::array<Token, 2> prompt{Token{1}, Token{3}};
    EXPECT_TRUE(skippy::llama::sync_target_inputs(
                    MtpTargetHandles{.target_ctx = synth.ctx.get()},
                    MtpSyncInput{.token_ids = prompt, .token_count = 2U}, state, scratch)
                    .has_value());
    const auto proposal = skippy::llama::propose_next_draft(
        MtpTargetHandles{.target_ctx = synth.ctx.get()},
        MtpProposeRequest{.predicted_token = Token{3}, .max_draft_tokens = 4U}, state, scratch);
    ASSERT_TRUE(proposal.has_value());
    EXPECT_FALSE(proposal->available());

    // Configure NextN embeddings and verify row slice validation rejects short buffers.
    EXPECT_TRUE(
        skippy::llama::configure_nextn_embeddings(synth.ctx.get(), true, MtpNextnMaskMode::Unmasked)
            .has_value());
    std::array<float, 4> short_buf{};
    expect_invalid(skippy::llama::read_nextn_embeddings_rows(
        synth.ctx.get(), MtpNextnRowSlice{.row0 = 0, .n_rows = 1}, short_buf));
    expect_invalid(skippy::llama::write_nextn_embeddings_rows(
        synth.ctx.get(), MtpNextnRowSlice{.row0 = 0, .n_rows = 1}, short_buf));

    // Decode 1 token and verify greedy sampling skips suppressed token 7.
    llama_batch_ext* const raw_batch = llama_batch_ext_init(synth.ctx.get());
    ASSERT_NE(raw_batch, nullptr);
    const llama_pos pos0 = 0;
    const std::int32_t idx = llama_batch_ext_add_token(raw_batch, 0, 1);
    ASSERT_GE(idx, 0);
    ASSERT_TRUE(llama_batch_ext_set_pos(raw_batch, idx, &pos0));
    ASSERT_TRUE(llama_batch_ext_set_output_logits(raw_batch, idx, true));
    const std::int32_t rc = llama_process(synth.ctx.get(), LLAMA_PROCESS_TYPE_DECODE, raw_batch);
    llama_batch_ext_free(raw_batch);
    ASSERT_EQ(rc, 0);

    const auto sampled =
        skippy::llama::greedy_sample_context(synth.model.get(), synth.ctx.get(), 0);
    ASSERT_TRUE(sampled.has_value());
    EXPECT_NE(*sampled, Token{7});
    EXPECT_GE(std::to_underlying(*sampled), 0);
    EXPECT_LT(std::to_underlying(*sampled), synth.n_vocab);
}

} // namespace
