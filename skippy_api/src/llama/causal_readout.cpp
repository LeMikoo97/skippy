#include "llama/causal_readout.h"

#include "skippy/execution.h"
#include "skippy/runtime.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <iterator>
#include <span>
#include <string>
#include <vector>

namespace skippy::llama {
namespace {

/// Fed runs up to this length stay on the stack; the session batch width
/// bounds them far below a secondary thread's stack.
constexpr std::size_t kFedStackTokens = 512;

/// Owns the native error until the call's scope ends, so no path leaks it —
/// not even the message copy into `ReadoutFailure` throwing `std::bad_alloc`.
struct ErrorSlot {
    skippy_error* raw = nullptr; // NOLINT(skippy-no-raw-pointer): owning cell for the ABI's error

    ErrorSlot() = default;
    ErrorSlot(const ErrorSlot&) = delete;
    ErrorSlot& operator=(const ErrorSlot&) = delete;

    ~ErrorSlot() {
        if (raw != nullptr) skippy_error_free(raw);
    }
};

[[nodiscard]] llama_token native(const skippy::Token token) noexcept {
    return static_cast<llama_token>(token);
}

[[nodiscard]] constexpr int status_code(const enum skippy_status status) noexcept {
    return static_cast<int>(status); // bounded by: enumerators are 0..7
}

} // namespace

// NOLINTNEXTLINE(skippy-no-raw-pointer): borrowed non-owning llama_model pointer from FFI caller
bool supports_causal_readout(const llama_model* model) noexcept {
    return model != nullptr && llama_model_has_decoder(model) && !llama_model_has_encoder(model) &&
           llama_model_has_causal_attn(model) && !llama_model_is_diffusion(model);
}

bool supports_causal_readout(const StagedModel& model) noexcept {
    return supports_causal_readout(skippy_model_llama_model(model.native()));
}

std::expected<void, ReadoutFailure> read_selected_log_probs(StagedSession& session,
                                                            std::span<const skippy::Token> tokens,
                                                            std::span<const skippy::Token> selected,
                                                            std::span<float> out_scores) {
    constexpr int kInvalidArgument = status_code(SKIPPY_STATUS_INVALID_ARGUMENT);
    if (selected.empty() || out_scores.size() < selected.size() ||
        selected.size() > skippy::detail::max_selected_tokens) {
        return std::unexpected(ReadoutFailure{
            .status = kInvalidArgument,
            .message = "selected readout exceeds its bound or the output is undersized",
        });
    }
    // The session owns its batch width: it is read from the native session,
    // never supplied by the caller, so every fed-token path pays this check
    // and no caller can mislabel it with its own geometry. Feeding past the
    // width is a GGML_ASSERT abort inside llama_decode, not an error.
    const std::int64_t reported_width = skippy_session_batch_size(session.native());
    if (reported_width < 0) {
        return std::unexpected(ReadoutFailure{
            .status = kInvalidArgument,
            .message = "the session reported a negative batch width (" +
                       std::to_string(reported_width) + ")",
        });
    }
    // reported_width is non-negative here, so widening it cannot change it.
    const auto batch_width =
        static_cast<std::size_t>(reported_width); // bounded by: the sign check above
    if (tokens.size() > batch_width) {
        return std::unexpected(ReadoutFailure{
            .status = kInvalidArgument,
            .message = "fed tokens exceed the session batch width (" +
                       std::to_string(tokens.size()) + " > " + std::to_string(batch_width) + ")",
        });
    }
    // The native ABI speaks int32 tokens; convert once, here, at the boundary.
    // The selection always fits its bound; a fed run longer than the stack
    // buffer is the one case that allocates.
    std::array<llama_token, kFedStackTokens> fed_stack{};
    std::vector<llama_token> fed_heap;
    std::span<llama_token> fed;
    if (tokens.size() > fed_stack.size()) {
        fed_heap.reserve(tokens.size());
        std::ranges::transform(tokens, std::back_inserter(fed_heap), native);
        fed = fed_heap;
    } else {
        std::ranges::transform(tokens, fed_stack.begin(), native);
        fed = std::span<llama_token>{fed_stack}.first(tokens.size());
    }
    std::array<llama_token, skippy::detail::max_selected_tokens> ids_buf{};
    std::ranges::transform(selected, ids_buf.begin(), native);

    skippy_token_score_request score{
        .token_ids = ids_buf.data(),
        .token_count = selected.size(),
        .out_log_probabilities = out_scores.data(),
    };
    skippy_iteration_request request{
        .session = session.native(),
        .token_ids = fed.data(),
        .token_count = fed.size(),
        .positions = nullptr,
        .position_count = 0,
        .sampling = nullptr,
        .input_desc = nullptr,
        .input_payload = nullptr,
        .sample_last = false,
        .readout = &score,
    };
    size_t sampled_count = 0;
    ErrorSlot error;
    const skippy_status status =
        skippy_iteration_batch_sampled(&request, 1, nullptr, nullptr, nullptr, nullptr, nullptr,
                                       nullptr, 0, &sampled_count, &error.raw);
    if (status != SKIPPY_STATUS_OK) {
        return std::unexpected(ReadoutFailure{
            .status = status_code(status),
            .message =
                error.raw != nullptr && error.raw->message != nullptr ? error.raw->message : "",
        });
    }
    return {};
}

} // namespace skippy::llama
