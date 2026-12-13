#pragma once

// Borrowed-context per-token log-probability computation over a caller-owned
// `llama_model` and `llama_context`.
//
// Ownership: `compute_context_token_logprobs` borrows `const llama_model*` and
// `llama_context*` for the duration of the call only and returns an owned
// `TokenLogprobs` or `LogprobError`. Nothing stores a pointer to the model,
// vocabulary, context, or logits buffer.

#include "../logprobs.h"
#include "../types.h"
#include "llama.h"

#include <cstdint>
#include <expected>

namespace skippy::llama {

// NOLINTBEGIN(skippy-no-raw-pointer): borrowed non-owning llama_model/llama_context pointers from FFI caller

/// Reads the logits row at `logits_index` from `ctx` (sized by `model`'s
/// vocabulary) and computes `log P(sampled)` plus up to `top_count`
/// alternatives. Returns `LogprobError::EmptyLogits` when `model` or `ctx` is
/// null, the vocabulary is missing or non-positive, or `llama_get_logits_ith`
/// returns null.
[[nodiscard]] std::expected<TokenLogprobs, LogprobError>
compute_context_token_logprobs(const llama_model* model, llama_context* ctx,
                               std::int32_t logits_index, Token sampled,
                               TopLogprobCount top_count) noexcept;

// NOLINTEND(skippy-no-raw-pointer)

} // namespace skippy::llama
