#include "llama/workloads.h"

#include <gtest/gtest.h>

#include <array>
#include <cstddef>
#include <tuple>
#include <type_traits>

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

    for (const auto& [model, ctx, has_cls] : {
             std::tuple<const llama_model*, const llama_context*, bool>{nullptr, nullptr, false},
             std::tuple<const llama_model*, const llama_context*, bool>{nullptr, nullptr, true},
             std::tuple<const llama_model*, const llama_context*, bool>{nullptr, fake_ctx, false},
             std::tuple<const llama_model*, const llama_context*, bool>{fake_model, nullptr, true},
         }) {
        const auto result = borrowed_model_workload_info(model, ctx, has_cls);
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

    for (const auto& [model, ctx, has_cls] : {
             std::tuple<const llama_model*, llama_context*, bool>{nullptr, nullptr, false},
             std::tuple<const llama_model*, llama_context*, bool>{nullptr, nullptr, true},
             std::tuple<const llama_model*, llama_context*, bool>{nullptr, fake_ctx, false},
             std::tuple<const llama_model*, llama_context*, bool>{fake_model, nullptr, true},
         }) {
        const auto result = borrowed_session_embed(model, ctx, 0, has_cls, tokens, output);
        ASSERT_FALSE(result.has_value());
        EXPECT_EQ(result.error().code, BorrowedWorkloadErrorCode::InvalidArgument);
        EXPECT_FALSE(result.error().message.empty());
    }
}

TEST(BorrowedWorkloadsTest, SessionRerankRejectsNullPointers) {
    alignas(64) std::array<std::byte, 64> dummy_storage{};
    const auto* fake_model = reinterpret_cast<const llama_model*>(dummy_storage.data());
    auto* fake_ctx = reinterpret_cast<llama_context*>(dummy_storage.data());

    for (const auto& [model, ctx, has_cls] : {
             std::tuple<const llama_model*, llama_context*, bool>{nullptr, nullptr, false},
             std::tuple<const llama_model*, llama_context*, bool>{nullptr, nullptr, true},
             std::tuple<const llama_model*, llama_context*, bool>{nullptr, fake_ctx, false},
             std::tuple<const llama_model*, llama_context*, bool>{fake_model, nullptr, true},
         }) {
        const auto result = borrowed_session_rerank(model, ctx, 0, has_cls, "query", "document");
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

    for (const auto& [model, ctx, has_cls] : {
             std::tuple<const llama_model*, llama_context*, bool>{nullptr, nullptr, false},
             std::tuple<const llama_model*, llama_context*, bool>{nullptr, nullptr, true},
             std::tuple<const llama_model*, llama_context*, bool>{nullptr, fake_ctx, false},
             std::tuple<const llama_model*, llama_context*, bool>{fake_model, nullptr, true},
         }) {
        const auto result = borrowed_session_encode_prompt(model, ctx, has_cls, tokens);
        ASSERT_FALSE(result.has_value());
        EXPECT_EQ(result.error().code, BorrowedWorkloadErrorCode::InvalidArgument);
        EXPECT_FALSE(result.error().message.empty());
    }
}

} // namespace
