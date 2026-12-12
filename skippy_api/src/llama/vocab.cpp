#include "llama/vocab.h"

#include "range_collect.h"
#include "skippy/narrow.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <iterator>
#include <limits>
#include <optional>
#include <ranges>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace skippy::llama {
namespace {

constexpr std::size_t kStackPieceBytes = 128;

[[nodiscard]] std::unexpected<VocabFailure> fail(VocabErrorCode code, std::string message) {
    return std::unexpected(VocabFailure{.code = code, .message = std::move(message)});
}

void append_piece_bytes(std::span<const char> piece, std::vector<std::uint8_t>& output) {
    const std::span<const std::byte> bytes = std::as_bytes(piece);
    std::ranges::transform(bytes, std::back_inserter(output),
                           [](std::byte byte) { return std::to_underlying(byte); });
}

} // namespace

std::expected<std::optional<std::vector<Token>>, VocabFailure> vocab_tokenize_bounded(
    // NOLINTNEXTLINE(skippy-no-raw-pointer): borrowed non-owning llama_model pointer from FFI caller
    const llama_model* model, std::string_view text, bool add_special, std::size_t max_tokens) {
    if (model == nullptr) {
        return fail(VocabErrorCode::InvalidArgument, "model must not be null");
    }
    const auto text_len = skippy::narrow<std::int32_t>(text.size());
    if (!text_len) {
        return fail(VocabErrorCode::InvalidArgument, "text length exceeds int32 limit");
    }
    // NOLINTNEXTLINE(skippy-no-raw-pointer): llama_model_get_vocab returns a borrowed pointer owned by llama_model
    const llama_vocab* const vocab = llama_model_get_vocab(model);
    if (vocab == nullptr) {
        return fail(VocabErrorCode::RuntimeError, "llama_model_get_vocab returned null");
    }

    constexpr auto kMaxInt32 = static_cast<std::size_t>(std::numeric_limits<std::int32_t>::max());
    const std::size_t initial_capacity =
        std::min(optimistic_tokenize_capacity(text.size(), max_tokens), kMaxInt32);
    const auto initial_cap_i32 = skippy::narrow<std::int32_t>(initial_capacity);
    if (!initial_cap_i32) {
        return fail(VocabErrorCode::RuntimeError, "initial token capacity exceeds int32 limit");
    }

    std::vector<llama_token> native_tokens(initial_capacity);
    // NOLINTNEXTLINE(bugprone-suspicious-stringview-data-usage): llama_tokenize takes explicit byte length *text_len
    std::int32_t result = llama_tokenize(vocab, text.empty() ? "" : text.data(), *text_len,
                                         native_tokens.data(), *initial_cap_i32, add_special, true);
    if (result < 0) {
        const auto required_opt = skippy::narrow<std::size_t>(-static_cast<std::int64_t>(result));
        if (!required_opt) {
            return fail(VocabErrorCode::RuntimeError,
                        "llama_tokenize returned invalid negative token count");
        }
        const std::size_t required = *required_opt;
        if (required > max_tokens) {
            return std::optional<std::vector<Token>>{std::nullopt};
        }
        const auto retry_cap_i32 = skippy::narrow<std::int32_t>(required);
        if (!retry_cap_i32) {
            return fail(VocabErrorCode::RuntimeError,
                        "required token capacity exceeds int32 limit");
        }
        native_tokens.resize(required);
        result = llama_tokenize(
            // NOLINTNEXTLINE(bugprone-suspicious-stringview-data-usage): llama_tokenize takes explicit byte length *text_len
            vocab, text.empty() ? "" : text.data(), *text_len, native_tokens.data(), *retry_cap_i32,
            add_special, true);
        if (result < 0) {
            const auto retry_required =
                skippy::narrow<std::size_t>(-static_cast<std::int64_t>(result));
            if (retry_required && *retry_required > max_tokens) {
                return std::optional<std::vector<Token>>{std::nullopt};
            }
            return fail(VocabErrorCode::RuntimeError, "llama_tokenize failed after buffer resize");
        }
    }

    const auto count = skippy::narrow<std::size_t>(result);
    if (!count) {
        return fail(VocabErrorCode::RuntimeError, "llama_tokenize returned negative count");
    }
    if (*count > max_tokens) {
        return std::optional<std::vector<Token>>{std::nullopt};
    }
    native_tokens.resize(*count);
    return std::optional<std::vector<Token>>{skippy::to_vector(
        native_tokens | std::views::transform([](llama_token id) { return Token{id}; }))};
}

std::expected<std::vector<std::uint8_t>, VocabFailure> vocab_detokenize_bytes(
    // NOLINTNEXTLINE(skippy-no-raw-pointer): borrowed non-owning llama_model pointer from FFI caller
    const llama_model* model, std::span<const Token> tokens) {
    if (model == nullptr) {
        return fail(VocabErrorCode::InvalidArgument, "model must not be null");
    }
    if (!skippy::narrow<std::int32_t>(tokens.size())) {
        return fail(VocabErrorCode::InvalidArgument, "token count exceeds int32 limit");
    }
    // NOLINTNEXTLINE(skippy-no-raw-pointer): llama_model_get_vocab returns a borrowed pointer owned by llama_model
    const llama_vocab* const vocab = llama_model_get_vocab(model);
    if (vocab == nullptr) {
        return fail(VocabErrorCode::RuntimeError, "llama_model_get_vocab returned null");
    }
    if (tokens.empty()) {
        return std::vector<std::uint8_t>{};
    }

    const std::int32_t vocab_size = llama_vocab_n_tokens(vocab);
    if (std::ranges::any_of(tokens, [vocab_size](Token token) {
            const std::int32_t raw = std::to_underlying(token);
            return raw < 0 || raw >= vocab_size;
        })) {
        return fail(VocabErrorCode::InvalidArgument, "token id is out of vocabulary bounds");
    }

    std::array<char, kStackPieceBytes> stack_buf{};
    const auto stack_cap_i32 = skippy::narrow<std::int32_t>(stack_buf.size());
    if (!stack_cap_i32) {
        return fail(VocabErrorCode::RuntimeError, "stack piece buffer exceeds int32 limit");
    }
    std::string overflow_buf;
    std::vector<std::uint8_t> output;
    output.reserve(tokens.size());

    for (const Token token : tokens) {
        const std::int32_t raw_token = std::to_underlying(token);
        const std::int32_t piece_bytes =
            llama_token_to_piece(vocab, raw_token, stack_buf.data(), *stack_cap_i32, 0, true);
        if (const auto written = skippy::narrow<std::size_t>(piece_bytes)) {
            if (*written > stack_buf.size()) {
                return fail(VocabErrorCode::RuntimeError,
                            "llama_token_to_piece exceeded stack buffer capacity");
            }
            append_piece_bytes(std::span<const char>{stack_buf}.first(*written), output);
            continue;
        }
        const auto needed = skippy::narrow<std::size_t>(-static_cast<std::int64_t>(piece_bytes));
        if (!needed) {
            return fail(VocabErrorCode::RuntimeError, "token piece size overflowed");
        }
        if (*needed > overflow_buf.size()) {
            overflow_buf.resize(*needed);
        }
        const auto overflow_cap_i32 = skippy::narrow<std::int32_t>(overflow_buf.size());
        if (!overflow_cap_i32) {
            return fail(VocabErrorCode::RuntimeError, "token piece buffer exceeds int32 limit");
        }
        const std::int32_t rewritten =
            llama_token_to_piece(vocab, raw_token, overflow_buf.data(), *overflow_cap_i32, 0, true);
        const auto written = skippy::narrow<std::size_t>(rewritten);
        if (!written) {
            return fail(VocabErrorCode::RuntimeError,
                        "llama_token_to_piece failed after buffer resize");
        }
        if (*written > overflow_buf.size()) {
            return fail(VocabErrorCode::RuntimeError,
                        "llama_token_to_piece exceeded overflow buffer capacity");
        }
        append_piece_bytes(std::span<const char>{overflow_buf}.first(*written), output);
    }
    return output;
}

std::expected<bool, VocabFailure> vocab_token_is_eog(
    // NOLINTNEXTLINE(skippy-no-raw-pointer): borrowed non-owning llama_model pointer from FFI caller
    const llama_model* model, Token token) {
    if (model == nullptr) {
        return fail(VocabErrorCode::InvalidArgument, "model must not be null");
    }
    // NOLINTNEXTLINE(skippy-no-raw-pointer): llama_model_get_vocab returns a borrowed pointer owned by llama_model
    const llama_vocab* const vocab = llama_model_get_vocab(model);
    if (vocab == nullptr) {
        return fail(VocabErrorCode::RuntimeError, "llama_model_get_vocab returned null");
    }
    return llama_vocab_is_eog(vocab, std::to_underlying(token));
}

} // namespace skippy::llama
