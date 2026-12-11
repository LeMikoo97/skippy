#include "llama/verify_window.h"

#include "skippy/narrow.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <iterator>
#include <new>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace skippy::llama {
namespace {

constexpr std::size_t kStackTokens = 512;

struct ErrorSlot {
    skippy_error* raw = nullptr; // NOLINT(skippy-no-raw-pointer): owning cell for the ABI's error

    ErrorSlot() = default;
    ErrorSlot(const ErrorSlot&) = delete;
    ErrorSlot& operator=(const ErrorSlot&) = delete;

    ~ErrorSlot() {
        if (raw != nullptr) skippy_error_free(raw);
    }

    void reset() noexcept {
        if (raw != nullptr) {
            skippy_error_free(std::exchange(raw, nullptr));
        }
    }
};

[[nodiscard]] constexpr StateErrorCode map_status(enum skippy_status status) noexcept {
    switch (status) {
    case SKIPPY_STATUS_INVALID_ARGUMENT: return StateErrorCode::InvalidArgument;
    case SKIPPY_STATUS_UNSUPPORTED: return StateErrorCode::Unsupported;
    case SKIPPY_STATUS_BUFFER_TOO_SMALL: return StateErrorCode::BufferTooSmall;
    case SKIPPY_STATUS_OK:
    case SKIPPY_STATUS_ERROR:
    case SKIPPY_STATUS_IO_ERROR:
    case SKIPPY_STATUS_MODEL_ERROR:
    case SKIPPY_STATUS_RUNTIME_ERROR: return StateErrorCode::RuntimeError;
    }
    return StateErrorCode::RuntimeError;
}

[[nodiscard]] std::unexpected<StateFailure> make_failure(enum skippy_status status,
                                                         const ErrorSlot& error) {
    return std::unexpected(StateFailure{
        .code = map_status(status),
        .message = error.raw != nullptr && error.raw->message != nullptr ? error.raw->message : "",
    });
}

[[nodiscard]] std::unexpected<StateFailure> fail_with(StateErrorCode code,
                                                      std::string_view message) noexcept {
    try {
        return std::unexpected(StateFailure{
            .code = code,
            .message = std::string{message},
        });
    } catch (const std::bad_alloc&) {
        return std::unexpected(StateFailure{.code = StateErrorCode::OutOfMemory, .message = {}});
    } catch (...) {
        return std::unexpected(StateFailure{.code = StateErrorCode::RuntimeError, .message = {}});
    }
}

[[nodiscard]] constexpr llama_token to_native_token(Token token) noexcept {
    return static_cast<llama_token>(token);
}

class TokenScratch {
public:
    explicit TokenScratch(std::span<const Token> tokens) {
        if (tokens.size() <= stack_.size()) {
            std::ranges::transform(tokens, stack_.begin(), to_native_token);
            view_ = std::span<const llama_token>{stack_}.first(tokens.size());
        } else {
            heap_.reserve(tokens.size());
            std::ranges::transform(tokens, std::back_inserter(heap_), to_native_token);
            view_ = heap_;
        }
    }

    [[nodiscard]] std::span<const llama_token> view() const noexcept { return view_; }

private:
    std::array<llama_token, kStackTokens> stack_{};
    std::vector<llama_token> heap_;
    std::span<const llama_token> view_;
};

[[nodiscard]] std::vector<Token> to_tokens(std::span<const llama_token> native) {
    std::vector<Token> out;
    out.reserve(native.size());
    std::ranges::transform(native, std::back_inserter(out),
                           [](llama_token id) { return Token{id}; });
    return out;
}

// NOLINTBEGIN(skippy-no-raw-pointer): borrowed non-owning skippy_session handle extracted at ABI boundary

[[nodiscard]] std::expected<std::vector<Token>, StateFailure>
verify_tokens_raw(skippy_session* session, std::span<const Token> tokens) noexcept {
    if (session == nullptr) {
        return fail_with(StateErrorCode::InvalidArgument, "an active session is required");
    }
    if (tokens.empty()) {
        return fail_with(StateErrorCode::InvalidArgument, "verify tokens must be non-empty");
    }
    if (!skippy::narrow<std::int32_t>(tokens.size()).has_value()) {
        return fail_with(StateErrorCode::InvalidArgument, "token count exceeds int32_t range");
    }
    try {
        const TokenScratch native_input{tokens};
        std::vector<llama_token> native_output(tokens.size());
        std::size_t out_count = 0;
        ErrorSlot error;
        const skippy_status status = skippy_verify_tokens(
            session, native_input.view().data(), native_input.view().size(), native_output.data(),
            native_output.size(), &out_count, &error.raw);
        if (status != SKIPPY_STATUS_OK) {
            return make_failure(status, error);
        }
        const std::size_t accepted = std::min(out_count, native_output.size());
        return to_tokens(std::span<const llama_token>{native_output}.first(accepted));
    } catch (const std::bad_alloc&) {
        return std::unexpected(StateFailure{.code = StateErrorCode::OutOfMemory, .message = {}});
    } catch (...) {
        return std::unexpected(StateFailure{.code = StateErrorCode::RuntimeError, .message = {}});
    }
}

[[nodiscard]] std::expected<VerifyFrameOutput, StateFailure>
verify_tokens_frame_sampled_raw(skippy_session* session,
                                const VerifyFrameRequest& request) noexcept {
    if (session == nullptr) {
        return fail_with(StateErrorCode::InvalidArgument, "an active session is required");
    }
    if (request.tokens.empty()) {
        return fail_with(StateErrorCode::InvalidArgument, "verify tokens must be non-empty");
    }
    if (!skippy::narrow<std::uint32_t>(request.tokens.size()).has_value()) {
        return fail_with(StateErrorCode::InvalidArgument,
                         "token count exceeds activation descriptor range");
    }
    if (request.input_desc != nullptr &&
        request.input_payload.size() < request.input_desc->payload_bytes) {
        return fail_with(StateErrorCode::InvalidArgument,
                         "verify input payload is smaller than input activation descriptor");
    }
    try {
        const TokenScratch native_input{request.tokens};
        VerifyFrameOutput out{};
        out.output_payload.resize(request.output_payload_capacity);
        std::vector<llama_token> native_predicted(request.tokens.size());
        std::size_t output_payload_bytes = 0;
        std::size_t output_token_count = 0;
        const std::size_t bounded_draft =
            std::min<std::size_t>(request.max_draft_tokens, SKIPPY_NATIVE_MTP_MAX_DRAFT_TOKENS);

        const auto run_call = [&](std::byte& fallback_byte, ErrorSlot& error) noexcept {
            void* const payload_ptr = out.output_payload.empty()
                                          ? static_cast<void*>(&fallback_byte)
                                          : static_cast<void*>(out.output_payload.data());
            return skippy_verify_tokens_frame_sampled(
                session, native_input.view().data(), native_input.view().size(), request.sampling,
                request.input_desc,
                request.input_payload.empty() ? nullptr : request.input_payload.data(),
                &out.output_desc, payload_ptr, out.output_payload.size(), &output_payload_bytes,
                native_predicted.data(), native_predicted.size(), &output_token_count,
                bounded_draft, &out.mtp_draft, &error.raw);
        };

        std::byte fallback_byte{};
        ErrorSlot error;
        skippy_status status = run_call(fallback_byte, error);
        if (status == SKIPPY_STATUS_BUFFER_TOO_SMALL &&
            output_payload_bytes > out.output_payload.size()) {
            error.reset();
            out.output_payload.resize(output_payload_bytes);
            output_payload_bytes = 0;
            output_token_count = 0;
            status = run_call(fallback_byte, error);
        }
        if (status != SKIPPY_STATUS_OK) {
            return make_failure(status, error);
        }
        out.output_payload.resize(std::min(output_payload_bytes, out.output_payload.size()));
        const std::size_t predicted_count = std::min(output_token_count, native_predicted.size());
        out.predicted_tokens =
            to_tokens(std::span<const llama_token>{native_predicted}.first(predicted_count));
        return out;
    } catch (const std::bad_alloc&) {
        return std::unexpected(StateFailure{.code = StateErrorCode::OutOfMemory, .message = {}});
    } catch (...) {
        return std::unexpected(StateFailure{.code = StateErrorCode::RuntimeError, .message = {}});
    }
}

[[nodiscard]] std::expected<void, StateFailure> trim_session_raw(skippy_session* session,
                                                                 SessionPosition target) noexcept {
    if (session == nullptr) {
        return fail_with(StateErrorCode::InvalidArgument, "an active session is required");
    }
    try {
        ErrorSlot error;
        const skippy_status status =
            skippy_trim_session(session, static_cast<std::uint64_t>(target.as_size()), &error.raw);
        if (status != SKIPPY_STATUS_OK) {
            return make_failure(status, error);
        }
        return {};
    } catch (const std::bad_alloc&) {
        return std::unexpected(StateFailure{.code = StateErrorCode::OutOfMemory, .message = {}});
    } catch (...) {
        return std::unexpected(StateFailure{.code = StateErrorCode::RuntimeError, .message = {}});
    }
}

[[nodiscard]] std::expected<void, StateFailure>
retire_verify_checkpoint_raw(skippy_session* session, VerifyRetireSpec spec) noexcept {
    if (session == nullptr) {
        return fail_with(StateErrorCode::InvalidArgument, "an active session is required");
    }
    try {
        ErrorSlot error;
        const skippy_status status = skippy_retire_verify_checkpoint(session, spec.token_start,
                                                                     spec.token_count, &error.raw);
        if (status != SKIPPY_STATUS_OK) {
            return make_failure(status, error);
        }
        return {};
    } catch (const std::bad_alloc&) {
        return std::unexpected(StateFailure{.code = StateErrorCode::OutOfMemory, .message = {}});
    } catch (...) {
        return std::unexpected(StateFailure{.code = StateErrorCode::RuntimeError, .message = {}});
    }
}

[[nodiscard]] std::expected<VerifyRollbackCounters, StateFailure>
verify_rollback_counts_raw(const skippy_session* session) noexcept {
    if (session == nullptr) {
        return fail_with(StateErrorCode::InvalidArgument, "an active session is required");
    }
    try {
        VerifyRollbackCounters counters{};
        ErrorSlot error;
        const skippy_status status = skippy_session_verify_rollback_counts(
            session, &counters.in_place, &counters.checkpointed, &error.raw);
        if (status != SKIPPY_STATUS_OK) {
            return make_failure(status, error);
        }
        return counters;
    } catch (const std::bad_alloc&) {
        return std::unexpected(StateFailure{.code = StateErrorCode::OutOfMemory, .message = {}});
    } catch (...) {
        return std::unexpected(StateFailure{.code = StateErrorCode::RuntimeError, .message = {}});
    }
}

// NOLINTEND(skippy-no-raw-pointer)

} // namespace

std::expected<std::vector<Token>, StateFailure>
verify_tokens(StagedSession& session, std::span<const Token> tokens) noexcept {
    return verify_tokens_raw(session.native(), tokens);
}

std::expected<std::vector<Token>, StateFailure>
verify_tokens(ResidentPrefixSession& session, std::span<const Token> tokens) noexcept {
    return verify_tokens_raw(session.native(), tokens);
}

std::expected<VerifyFrameOutput, StateFailure>
verify_tokens_frame_sampled(StagedSession& session, const VerifyFrameRequest& request) noexcept {
    return verify_tokens_frame_sampled_raw(session.native(), request);
}

std::expected<VerifyFrameOutput, StateFailure>
verify_tokens_frame_sampled(ResidentPrefixSession& session,
                            const VerifyFrameRequest& request) noexcept {
    return verify_tokens_frame_sampled_raw(session.native(), request);
}

std::expected<void, StateFailure> trim_session(StagedSession& session,
                                               SessionPosition target) noexcept {
    return trim_session_raw(session.native(), target);
}

std::expected<void, StateFailure> trim_session(ResidentPrefixSession& session,
                                               SessionPosition target) noexcept {
    return trim_session_raw(session.native(), target);
}

std::expected<void, StateFailure> retire_verify_checkpoint(StagedSession& session,
                                                           VerifyRetireSpec spec) noexcept {
    return retire_verify_checkpoint_raw(session.native(), spec);
}

std::expected<void, StateFailure> retire_verify_checkpoint(ResidentPrefixSession& session,
                                                           VerifyRetireSpec spec) noexcept {
    return retire_verify_checkpoint_raw(session.native(), spec);
}

std::expected<VerifyRollbackCounters, StateFailure>
verify_rollback_counts(const StagedSession& session) noexcept {
    return verify_rollback_counts_raw(session.native());
}

std::expected<VerifyRollbackCounters, StateFailure>
verify_rollback_counts(const ResidentPrefixSession& session) noexcept {
    return verify_rollback_counts_raw(session.native());
}

// NOLINTNEXTLINE(skippy-no-raw-pointer): borrowed non-owning llama_context handle for external decode lanes
std::expected<void, StateFailure> borrowed_trim_sequence(llama_context* ctx, SequenceId seq_id,
                                                         llama_pos pos_start) noexcept {
    if (ctx == nullptr) {
        return fail_with(StateErrorCode::InvalidArgument, "llama context is required");
    }
    const std::int32_t raw_seq = std::to_underlying(seq_id);
    if (raw_seq < 0) {
        return fail_with(StateErrorCode::InvalidArgument, "sequence id must be non-negative");
    }
    llama_memory_t memory = llama_get_memory(ctx);
    if (memory == nullptr) {
        return fail_with(StateErrorCode::RuntimeError, "runtime memory is unavailable");
    }
    llama_synchronize(ctx);
    if (!llama_memory_seq_rm(memory, raw_seq, pos_start, -1)) {
        return fail_with(StateErrorCode::RuntimeError, "failed to trim llama sequence memory");
    }
    return {};
}

} // namespace skippy::llama
