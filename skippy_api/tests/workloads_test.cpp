#include "llama/workloads.h"

#include "ggml-backend.h"
#include "ggml.h"
#include "gguf.h"
#include "llama-cpp.h"
#include "llama/backend.h"
#include "llama/classifier_head.h"
#include "llama/model_inventory.h"

#include <gtest/gtest.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <string>
#include <tuple>
#include <type_traits>
#include <vector>

namespace {

using skippy::Token;
using skippy::llama::borrowed_model_workload_info;
using skippy::llama::borrowed_session_embed;
using skippy::llama::borrowed_session_encode_prompt;
using skippy::llama::borrowed_session_rerank;
using skippy::llama::BorrowedRerankResult;
using skippy::llama::BorrowedWorkloadErrorCode;
using skippy::llama::BorrowedWorkloadFailure;

static_assert(std::is_nothrow_move_constructible_v<BorrowedWorkloadFailure>);
static_assert(std::is_trivially_copyable_v<BorrowedRerankResult>);

TEST(BorrowedWorkloadsTest, ErrorCodesAndResultDefaultsAreDistinctAndZeroed) {
    EXPECT_NE(BorrowedWorkloadErrorCode::InvalidArgument, BorrowedWorkloadErrorCode::Unsupported);
    EXPECT_NE(BorrowedWorkloadErrorCode::Unsupported, BorrowedWorkloadErrorCode::ModelError);
    EXPECT_NE(BorrowedWorkloadErrorCode::ModelError, BorrowedWorkloadErrorCode::RuntimeError);
    EXPECT_NE(BorrowedWorkloadErrorCode::RuntimeError, BorrowedWorkloadErrorCode::BufferTooSmall);

    const BorrowedWorkloadFailure default_failure{};
    EXPECT_EQ(default_failure.code, BorrowedWorkloadErrorCode::InvalidArgument);
    EXPECT_TRUE(default_failure.message.empty());

    const BorrowedRerankResult default_rerank{};
    EXPECT_EQ(default_rerank.score, 0.0F);
    EXPECT_EQ(default_rerank.token_count, 0U);
}

TEST(BorrowedWorkloadsTest, WorkloadInfoRejectsNullPointers) {
    alignas(64) std::array<std::byte, 64> dummy_storage{};
    const auto* fake_model = reinterpret_cast<const llama_model*>(dummy_storage.data());
    const auto* fake_ctx = reinterpret_cast<const llama_context*>(dummy_storage.data());

    for (const auto& [model, ctx] : {
             std::tuple<const llama_model*, const llama_context*>{nullptr, nullptr},
             std::tuple<const llama_model*, const llama_context*>{nullptr, fake_ctx},
             std::tuple<const llama_model*, const llama_context*>{fake_model, nullptr},
         }) {
        const auto result = borrowed_model_workload_info(model, ctx);
        ASSERT_FALSE(result.has_value());
        EXPECT_EQ(result.error().code, BorrowedWorkloadErrorCode::InvalidArgument);
        EXPECT_FALSE(result.error().message.empty());
    }
}

TEST(BorrowedWorkloadsTest, SessionEmbedRejectsNullPointers) {
    alignas(64) std::array<std::byte, 64> dummy_storage{};
    const auto* fake_model = reinterpret_cast<const llama_model*>(dummy_storage.data());
    auto* fake_ctx = reinterpret_cast<llama_context*>(dummy_storage.data());
    const std::array<Token, 2> tokens{Token{1}, Token{2}};
    std::array<float, 4> output{};

    for (const auto& [model, ctx] : {
             std::tuple<const llama_model*, llama_context*>{nullptr, nullptr},
             std::tuple<const llama_model*, llama_context*>{nullptr, fake_ctx},
             std::tuple<const llama_model*, llama_context*>{fake_model, nullptr},
         }) {
        const auto result = borrowed_session_embed(model, ctx, 0, tokens, output);
        ASSERT_FALSE(result.has_value());
        EXPECT_EQ(result.error().code, BorrowedWorkloadErrorCode::InvalidArgument);
        EXPECT_FALSE(result.error().message.empty());
    }
}

TEST(BorrowedWorkloadsTest, SessionRerankRejectsNullPointers) {
    alignas(64) std::array<std::byte, 64> dummy_storage{};
    const auto* fake_model = reinterpret_cast<const llama_model*>(dummy_storage.data());
    auto* fake_ctx = reinterpret_cast<llama_context*>(dummy_storage.data());

    for (const auto& [model, ctx] : {
             std::tuple<const llama_model*, llama_context*>{nullptr, nullptr},
             std::tuple<const llama_model*, llama_context*>{nullptr, fake_ctx},
             std::tuple<const llama_model*, llama_context*>{fake_model, nullptr},
         }) {
        const auto result = borrowed_session_rerank(model, ctx, 0, "query", "document");
        ASSERT_FALSE(result.has_value());
        EXPECT_EQ(result.error().code, BorrowedWorkloadErrorCode::InvalidArgument);
        EXPECT_FALSE(result.error().message.empty());
    }
}

TEST(BorrowedWorkloadsTest, SessionEncodePromptRejectsNullPointers) {
    alignas(64) std::array<std::byte, 64> dummy_storage{};
    const auto* fake_model = reinterpret_cast<const llama_model*>(dummy_storage.data());
    auto* fake_ctx = reinterpret_cast<llama_context*>(dummy_storage.data());
    const std::array<Token, 2> tokens{Token{1}, Token{2}};

    for (const auto& [model, ctx] : {
             std::tuple<const llama_model*, llama_context*>{nullptr, nullptr},
             std::tuple<const llama_model*, llama_context*>{nullptr, fake_ctx},
             std::tuple<const llama_model*, llama_context*>{fake_model, nullptr},
         }) {
        const auto result = borrowed_session_encode_prompt(model, ctx, tokens);
        ASSERT_FALSE(result.has_value());
        EXPECT_EQ(result.error().code, BorrowedWorkloadErrorCode::InvalidArgument);
        EXPECT_FALSE(result.error().message.empty());
    }
}

struct TempFileGuard {
    std::filesystem::path path;
    ~TempFileGuard() {
        std::error_code ec;
        std::filesystem::remove(path, ec);
    }
};

void write_synthetic_qwen3_gguf(const std::filesystem::path& path, bool with_pooling,
                                bool with_cls_head) {
    struct gguf_context* const gguf = gguf_init_empty();
    ASSERT_NE(gguf, nullptr);
    struct ggml_context* const ggml = ggml_init(
        ggml_init_params{.mem_size = 4U * 1024U * 1024U, .mem_buffer = nullptr, .no_alloc = false});
    ASSERT_NE(ggml, nullptr);

    constexpr std::int64_t n_embd = 32;
    constexpr std::int64_t n_vocab = 16;
    constexpr std::int64_t n_ff = 64;
    constexpr std::int64_t n_cls_out = 3;

    std::array<const char*, n_vocab> tokens{"<unk>", "<s>", "</s>", "a", "b", "c", "d", "e",
                                            "f",     "g",   "h",    "i", "j", "k", "l", "m"};
    const std::array<std::int32_t, n_vocab> token_types{2, 3, 3, 1, 1, 1, 1, 1,
                                                        1, 1, 1, 1, 1, 1, 1, 1};
    const std::array<float, n_vocab> scores{};

    gguf_set_val_str(gguf, "general.architecture", "qwen3");
    gguf_set_val_u32(gguf, "qwen3.vocab_size", static_cast<std::uint32_t>(n_vocab));
    gguf_set_val_u32(gguf, "qwen3.context_length", 64U);
    gguf_set_val_u32(gguf, "qwen3.embedding_length", static_cast<std::uint32_t>(n_embd));
    gguf_set_val_u32(gguf, "qwen3.feed_forward_length", static_cast<std::uint32_t>(n_ff));
    gguf_set_val_u32(gguf, "qwen3.block_count", 1U);
    gguf_set_val_u32(gguf, "qwen3.attention.head_count", 1U);
    gguf_set_val_u32(gguf, "qwen3.attention.head_count_kv", 1U);
    gguf_set_val_u32(gguf, "qwen3.attention.key_length", static_cast<std::uint32_t>(n_embd));
    gguf_set_val_u32(gguf, "qwen3.attention.value_length", static_cast<std::uint32_t>(n_embd));
    gguf_set_val_u32(gguf, "qwen3.rope.dimension_count", static_cast<std::uint32_t>(n_embd));
    gguf_set_val_f32(gguf, "qwen3.attention.layer_norm_rms_epsilon", 1e-5F);
    gguf_set_val_f32(gguf, "qwen3.rope.freq_base", 1000000.0F);
    if (with_pooling) {
        gguf_set_val_u32(gguf, "qwen3.pooling_type",
                         static_cast<std::uint32_t>(LLAMA_POOLING_TYPE_LAST));
    }

    gguf_set_val_str(gguf, "tokenizer.ggml.model", "llama");
    gguf_set_arr_str(gguf, "tokenizer.ggml.tokens", tokens.data(), tokens.size());
    gguf_set_arr_data(gguf, "tokenizer.ggml.token_type", GGUF_TYPE_INT32, token_types.data(),
                      token_types.size());
    gguf_set_arr_data(gguf, "tokenizer.ggml.scores", GGUF_TYPE_FLOAT32, scores.data(),
                      scores.size());
    gguf_set_val_u32(gguf, "tokenizer.ggml.bos_token_id", 1U);
    gguf_set_val_u32(gguf, "tokenizer.ggml.eos_token_id", 2U);
    gguf_set_val_u32(gguf, "tokenizer.ggml.unknown_token_id", 0U);

    const auto add_1d = [&](const char* name, std::int64_t ne0) {
        ggml_tensor* const t = ggml_new_tensor_1d(ggml, GGML_TYPE_F32, ne0);
        ggml_set_name(t, name);
        gguf_add_tensor(gguf, t);
    };
    const auto add_2d = [&](const char* name, std::int64_t ne0, std::int64_t ne1) {
        ggml_tensor* const t = ggml_new_tensor_2d(ggml, GGML_TYPE_F32, ne0, ne1);
        ggml_set_name(t, name);
        gguf_add_tensor(gguf, t);
    };

    add_2d("token_embd.weight", n_embd, n_vocab);
    add_1d("output_norm.weight", n_embd);
    add_2d("output.weight", n_embd, n_vocab);
    add_1d("blk.0.attn_norm.weight", n_embd);
    add_2d("blk.0.attn_q.weight", n_embd, n_embd);
    add_2d("blk.0.attn_k.weight", n_embd, n_embd);
    add_2d("blk.0.attn_v.weight", n_embd, n_embd);
    add_2d("blk.0.attn_output.weight", n_embd, n_embd);
    add_1d("blk.0.attn_k_norm.weight", n_embd);
    add_1d("blk.0.attn_q_norm.weight", n_embd);
    add_1d("blk.0.ffn_norm.weight", n_embd);
    add_2d("blk.0.ffn_gate.weight", n_embd, n_ff);
    add_2d("blk.0.ffn_down.weight", n_ff, n_embd);
    add_2d("blk.0.ffn_up.weight", n_embd, n_ff);

    if (with_cls_head) {
        std::array<const char*, n_cls_out> cls_labels{"c0", "c1", "c2"};
        gguf_set_arr_str(gguf, "qwen3.classifier.output_labels", cls_labels.data(),
                         cls_labels.size());
        add_2d("cls.output.weight", n_embd, n_cls_out);
    }

    ASSERT_TRUE(gguf_write_to_file(gguf, path.c_str(), false));
    ggml_free(ggml);
    gguf_free(gguf);
}

TEST(MetadataCanaryTest, ModelPoolingTypeAndClassifierHeadMatchLoadedLlamaModel) {
    llama_backend_init();
    skippy::llama::LlamaBackend backend;

    // 1. Model with qwen3.pooling_type = LAST and cls.output.weight [32, 3].
    {
        const TempFileGuard guard{std::filesystem::temp_directory_path() /
                                  "skippy_s4_canary_cls.gguf"};
        write_synthetic_qwen3_gguf(guard.path, true, true);

        const auto loaded = backend.load_model(skippy::ModelConfig{.path = guard.path.string()});
        ASSERT_TRUE(loaded.has_value()) << loaded.error().message;
        const auto inventory = skippy::probe::read_inventory(guard.path.string());
        ASSERT_TRUE(inventory.has_value()) << inventory.error();

        const auto head = skippy::llama::ClassifierHead::detect(*inventory);
        ASSERT_TRUE(head.has_value());
        EXPECT_EQ(head->outputs(), 3U);
        EXPECT_EQ((*loaded)->traits().classifier_outputs, head->outputs());
        EXPECT_EQ((*loaded)->traits().declared_pooling, LLAMA_POOLING_TYPE_LAST);

        llama_model_params mparams = llama_model_default_params();
        std::array<ggml_backend_dev_t, 1> devs{nullptr};
        mparams.devices = devs.data();
        mparams.n_gpu_layers = 0;
        const llama_model_ptr raw_model{llama_model_load_from_file(guard.path.c_str(), mparams)};
        ASSERT_NE(raw_model, nullptr);
        EXPECT_EQ(head->outputs(), llama_model_n_cls_out(raw_model.get()));

        llama_context_params cparams = llama_context_default_params();
        cparams.n_ctx = 32U;
        cparams.n_batch = 32U;
        cparams.n_ubatch = 32U;
        cparams.n_threads = 1;
        cparams.n_threads_batch = 1;
        cparams.pooling_type = LLAMA_POOLING_TYPE_UNSPECIFIED;
        const llama_context_ptr ctx{llama_init_from_model(raw_model.get(), cparams)};
        ASSERT_NE(ctx, nullptr);
        EXPECT_EQ(llama_pooling_type(ctx.get()), (*loaded)->traits().declared_pooling);
    }

    // 2. Decoder without pooling_type or cls.output.weight: ClassifierHead is absent
    //    even though llama_model_n_cls_out defaults to 1.
    {
        const TempFileGuard guard{std::filesystem::temp_directory_path() /
                                  "skippy_s4_canary_plain.gguf"};
        write_synthetic_qwen3_gguf(guard.path, false, false);

        const auto loaded = backend.load_model(skippy::ModelConfig{.path = guard.path.string()});
        ASSERT_TRUE(loaded.has_value()) << loaded.error().message;
        const auto inventory = skippy::probe::read_inventory(guard.path.string());
        ASSERT_TRUE(inventory.has_value()) << inventory.error();

        const auto head = skippy::llama::ClassifierHead::detect(*inventory);
        EXPECT_FALSE(head.has_value());
        EXPECT_EQ((*loaded)->traits().classifier_outputs, 0U);
        EXPECT_EQ((*loaded)->traits().declared_pooling, LLAMA_POOLING_TYPE_UNSPECIFIED);
    }
}

} // namespace
