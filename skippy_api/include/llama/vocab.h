#pragma once

// Borrowed-model vocabulary operations over a caller-owned `llama_model`:
// bounded tokenisation, single-scratch byte detokenisation, and end-of-generation
// token checks.
//
// Ownership: every function borrows `const llama_model*` for the duration of
// the call only and returns owned values (`std::vector<Token>`,
// `std::vector<std::uint8_t>`, `bool`) or `VocabFailure`. None stores a pointer
// to the model or its vocabulary.

#include "../types.h"
#include "../vocab.h"
#include "llama.h"

#include <cstddef>
#include <cstdint>
#include <expected>
#include <optional>
#include <span>
#include <string_view>
#include <vector>

namespace skippy::llama {

// NOLINTBEGIN(skippy-no-raw-pointer): borrowed non-owning llama_model pointer from FFI caller

/// Tokenises `text` using `model`'s vocabulary up to `max_tokens`. Returns
/// `std::nullopt` when the resulting token count exceeds `max_tokens`.
[[nodiscard]] std::expected<std::optional<std::vector<Token>>, VocabFailure>
vocab_tokenize_bounded(const llama_model* model, std::string_view text, bool add_special,
                       std::size_t max_tokens);

/// Detokenises `tokens` into UTF-8 piece bytes using `model`'s vocabulary.
/// Uses one stack buffer and one reused overflow buffer across all tokens.
[[nodiscard]] std::expected<std::vector<std::uint8_t>, VocabFailure>
vocab_detokenize_bytes(const llama_model* model, std::span<const Token> tokens);

/// Returns whether `token` is an end-of-generation token in `model`'s vocabulary.
[[nodiscard]] std::expected<bool, VocabFailure> vocab_token_is_eog(const llama_model* model,
                                                                   Token token);

// NOLINTEND(skippy-no-raw-pointer)

} // namespace skippy::llama
