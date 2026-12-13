#include "llama/logprobs.h"

#include <gtest/gtest.h>

#include <array>
#include <cstddef>
#include <tuple>

namespace {

using skippy::LogprobError;
using skippy::Token;
using skippy::TopLogprobCount;
using skippy::llama::compute_context_token_logprobs;

TEST(ContextLogprobsTest, RejectsNullModelOrContext) {
    alignas(64) std::array<std::byte, 64> dummy_storage{};
    const auto* fake_model = reinterpret_cast<const llama_model*>(dummy_storage.data());
    auto* fake_ctx = reinterpret_cast<llama_context*>(dummy_storage.data());
    const auto top0 = TopLogprobCount::make(0);
    ASSERT_TRUE(top0.has_value());

    for (const auto& [model, ctx] : {
             std::tuple<const llama_model*, llama_context*>{nullptr, nullptr},
             std::tuple<const llama_model*, llama_context*>{nullptr, fake_ctx},
             std::tuple<const llama_model*, llama_context*>{fake_model, nullptr},
         }) {
        const auto result = compute_context_token_logprobs(model, ctx, -1, Token{0}, *top0);
        ASSERT_FALSE(result.has_value());
        EXPECT_EQ(result.error(), LogprobError::EmptyLogits);
    }
}

} // namespace
