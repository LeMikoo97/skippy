#include "llama/signals.h"

#include "skippy/narrow.h"

#include <cstddef>
#include <cstdint>
#include <expected>
#include <span>

namespace skippy::llama {

// NOLINTBEGIN(skippy-no-raw-pointer): borrowed non-owning llama_model/llama_context pointers and borrowed native logits/vocab views
std::expected<TokenSignal, SignalError>
compute_context_token_signal(const llama_model* model, llama_context* ctx,
                             std::int32_t logits_index) noexcept {
    if (model == nullptr || ctx == nullptr) {
        return std::unexpected(SignalError::EmptyLogits);
    }
    const llama_vocab* const vocab = llama_model_get_vocab(model);
    if (vocab == nullptr) {
        return std::unexpected(SignalError::EmptyLogits);
    }
    const std::int32_t n_vocab = llama_vocab_n_tokens(vocab);
    if (n_vocab <= 0) {
        return std::unexpected(SignalError::EmptyLogits);
    }
    const float* const logits = llama_get_logits_ith(ctx, logits_index);
    if (logits == nullptr) {
        return std::unexpected(SignalError::EmptyLogits);
    }
    const auto vocab_size = skippy::narrow<std::size_t>(n_vocab);
    if (!vocab_size) {
        return std::unexpected(SignalError::EmptyLogits);
    }
    return skippy::compute_token_signal(std::span<const float>{logits, *vocab_size});
}
// NOLINTEND(skippy-no-raw-pointer)

} // namespace skippy::llama
