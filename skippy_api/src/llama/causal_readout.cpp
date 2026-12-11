#include "llama/causal_readout.h"

#include "llama-stage.h"
#include "llama/stage_execution.h"
#include "skippy/narrow.h"
#include "skippy/runtime.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <span>
#include <string>
#include <utility>

namespace skippy::llama {
namespace {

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
    constexpr int kUnsupported = status_code(SKIPPY_STATUS_UNSUPPORTED);
    constexpr int kRuntimeError = status_code(SKIPPY_STATUS_RUNTIME_ERROR);
    if (tokens.empty()) {
        return std::unexpected(ReadoutFailure{
            .status = kInvalidArgument,
            .message = "causal readout requires at least one fed token",
        });
    }
    if (selected.empty() || out_scores.size() < selected.size() ||
        selected.size() > skippy::detail::max_selected_tokens) {
        return std::unexpected(ReadoutFailure{
            .status = kInvalidArgument,
            .message = "selected readout exceeds its bound or the output is undersized",
        });
    }
    if (session.native() == nullptr) {
        return std::unexpected(ReadoutFailure{
            .status = kInvalidArgument,
            .message = "an active session is required for causal readout",
        });
    }
    // The session owns its batch width: it is read from the native session,
    // never supplied by the caller, so every fed-token path pays this check
    // and no caller can mislabel it with its own geometry. Feeding past the
    // width is a GGML_ASSERT abort inside llama_decode, not an error.
    const auto batch_width = std::size_t{session.batch_width()};
    if (tokens.size() > batch_width) {
        return std::unexpected(ReadoutFailure{
            .status = kInvalidArgument,
            .message = "fed tokens exceed the session batch width (" +
                       std::to_string(tokens.size()) + " > " + std::to_string(batch_width) + ")",
        });
    }

    // NOLINTBEGIN(skippy-no-raw-pointer): borrowed non-owning llama.cpp handles extracted from active session
    llama_context* const ctx = skippy_session_llama_context(session.native());
    const llama_model* const model = ctx != nullptr ? llama_get_model(ctx) : nullptr;
    if (ctx == nullptr || model == nullptr) {
        return std::unexpected(ReadoutFailure{
            .status = kInvalidArgument,
            .message = "session has no active llama context or model",
        });
    }
    if (!supports_causal_readout(model)) {
        return std::unexpected(ReadoutFailure{
            .status = kUnsupported,
            .message = "model does not support causal token-probability readouts",
        });
    }
    const llama_vocab* const vocab = llama_model_get_vocab(model);
    const std::int32_t n_vocab = vocab != nullptr ? llama_vocab_n_tokens(vocab) : 0;
    if (n_vocab <= 0) {
        return std::unexpected(ReadoutFailure{
            .status = kRuntimeError,
            .message = "model vocabulary is unavailable for causal readout",
        });
    }
    const std::int32_t seq_id = skippy_session_sequence_id(session.native());
    const std::int32_t n_past = skippy_session_position(session.native());
    if (seq_id < 0 || n_past < 0) {
        return std::unexpected(ReadoutFailure{
            .status = kInvalidArgument,
            .message = "session sequence id or position is invalid",
        });
    }
    const auto token_count_i32 = skippy::narrow<std::int32_t>(tokens.size());
    if (!token_count_i32.has_value() ||
        *token_count_i32 > std::numeric_limits<std::int32_t>::max() - n_past) {
        return std::unexpected(ReadoutFailure{
            .status = kInvalidArgument,
            .message = "causal readout token count overflows session position",
        });
    }

    const auto pos_per_embd = PosPerEmbedding::from_model(model);
    if (!pos_per_embd.has_value()) {
        return std::unexpected(ReadoutFailure{
            .status = kRuntimeError,
            .message = "model position dimensions are unavailable",
        });
    }

    NativeBatchScratch scratch;
    if (const auto prep = scratch.prepare_single(NativeBatchScratch::SingleBatchSpec{
            .tokens = tokens,
            .positions = {},
            .pos_per_embd = *pos_per_embd,
            .sequence_id = skippy::SequenceId{seq_id},
            .session_n_past = n_past,
            .request_logits = true,
            .logits_all = false,
        });
        !prep.has_value()) {
        return std::unexpected(ReadoutFailure{
            .status = kInvalidArgument,
            .message = prep.error().message,
        });
    }

    const StageDecodeInputs decode_inputs{};
    if (const auto decoded =
            decode_stage_checked(ctx, scratch.native_batch(), decode_inputs, tokens.size());
        !decoded.has_value()) {
        return std::unexpected(ReadoutFailure{
            .status = kRuntimeError,
            .message = decoded.error().message,
        });
    }
    llama_synchronize(ctx);

    ErrorSlot error;
    const skippy_status pos_status =
        skippy_session_set_position(session.native(), n_past + *token_count_i32, &error.raw);
    if (pos_status != SKIPPY_STATUS_OK) {
        return std::unexpected(ReadoutFailure{
            .status = status_code(pos_status),
            .message =
                error.raw != nullptr && error.raw->message != nullptr ? error.raw->message : "",
        });
    }

    const float* const logits = llama_get_logits_ith(ctx, *token_count_i32 - 1);
    if (logits == nullptr) {
        return std::unexpected(ReadoutFailure{
            .status = kRuntimeError,
            .message = "causal readout logits row is unavailable",
        });
    }
    const std::span<const float> logits_span{
        logits, static_cast<std::size_t>(n_vocab)}; // bounded by: n_vocab > 0 checked above
    // NOLINTEND(skippy-no-raw-pointer)

    if (!skippy::detail::selected_log_probabilities(logits_span, selected, out_scores)) {
        return std::unexpected(ReadoutFailure{
            .status = kInvalidArgument,
            .message = "selected causal readout rejected out-of-range tokens or non-finite logits",
        });
    }
    return {};
}

} // namespace skippy::llama
