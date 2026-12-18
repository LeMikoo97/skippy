#pragma once

// Borrowed-model vocabulary helpers, the llama-free half: typed failure
// reporting and optimistic token buffer sizing bounded by a caller token cap.
//
// Ownership: `VocabFailure` is a value type carrying its error code and
// message; nothing holds a handle or borrows from a model.
//
// Nothing here depends on llama.cpp.

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <string>

namespace skippy {

/// Why a borrowed-model vocabulary operation failed.
enum class VocabErrorCode : std::uint8_t {
    InvalidArgument,
    RuntimeError,
    Unsupported,
};

/// A vocabulary failure and the message that explains it.
struct VocabFailure {
    VocabErrorCode code = VocabErrorCode::RuntimeError;
    std::string message;
};

/// Computes an optimistic initial token buffer capacity for `text_bytes`,
/// bounded by `max_tokens` without arithmetic overflow. Returns 0 when
/// `max_tokens == 0` and at least 1 when `max_tokens > 0`.
// NOLINTNEXTLINE(bugprone-easily-swappable-parameters): explicit byte count and token limit
[[nodiscard]] constexpr std::size_t optimistic_tokenize_capacity(std::size_t text_bytes,
                                                                 std::size_t max_tokens) noexcept {
    if (max_tokens == 0) return 0;
    constexpr std::size_t kHeadroom = 8;
    const std::size_t half = text_bytes / 2;
    const std::size_t estimate = half > std::numeric_limits<std::size_t>::max() - kHeadroom
                                     ? std::numeric_limits<std::size_t>::max()
                                     : half + kHeadroom;
    return std::min(max_tokens, std::max<std::size_t>(1, estimate));
}

} // namespace skippy
