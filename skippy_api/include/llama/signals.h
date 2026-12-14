#pragma once

// Borrowed-context token signal computation over a caller-owned `llama_model`
// and `llama_context`.
//
// Ownership: `compute_context_token_signal` borrows `const llama_model*` and
// `llama_context*` for the duration of the call only and returns an owned
// `TokenSignal` or `SignalError`. Nothing stores a pointer to the model,
// vocabulary, context, or logits buffer.

#include "../signals.h"
#include "llama.h"

#include <cstdint>
#include <expected>

namespace skippy::llama {

// NOLINTBEGIN(skippy-no-raw-pointer): borrowed non-owning llama_model/llama_context pointers from FFI caller

/// Reads the logits row at `logits_index` from `ctx` (sized by `model`'s
/// vocabulary) and computes its `TokenSignal`. Returns `SignalError::EmptyLogits`
/// when `model` or `ctx` is null, the vocabulary is non-positive, or
/// `llama_get_logits_ith` returns null.
[[nodiscard]] std::expected<TokenSignal, SignalError>
compute_context_token_signal(const llama_model* model, llama_context* ctx,
                             std::int32_t logits_index = -1) noexcept;

// NOLINTEND(skippy-no-raw-pointer)

} // namespace skippy::llama
