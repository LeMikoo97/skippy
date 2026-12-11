#include "llama/kv_pages.h"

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

// NOLINTBEGIN(skippy-no-raw-pointer): borrowed non-owning skippy_session handle extracted at ABI boundary

template <typename Fn>
[[nodiscard]] std::expected<std::vector<std::byte>, StateFailure>
two_phase_state_export(skippy_session* session, Fn&& call) noexcept {
    if (session == nullptr) {
        return fail_with(StateErrorCode::InvalidArgument, "an active session is required");
    }
    try {
        std::size_t needed = 0;
        ErrorSlot error;
        skippy_status status = call(nullptr, 0, &needed, &error.raw);
        if (status == SKIPPY_STATUS_OK) {
            return std::vector<std::byte>{};
        }
        if (status != SKIPPY_STATUS_BUFFER_TOO_SMALL) {
            return make_failure(status, error);
        }
        if (needed == 0) {
            return std::vector<std::byte>{};
        }
        error.reset();
        std::vector<std::byte> out(needed);
        std::size_t written = 0;
        status = call(out.data(), out.size(), &written, &error.raw);
        if (status != SKIPPY_STATUS_OK) {
            return make_failure(status, error);
        }
        out.resize(std::min(written, out.size()));
        return out;
    } catch (const std::bad_alloc&) {
        return std::unexpected(StateFailure{.code = StateErrorCode::OutOfMemory, .message = {}});
    } catch (...) {
        return std::unexpected(StateFailure{.code = StateErrorCode::RuntimeError, .message = {}});
    }
}

[[nodiscard]] std::expected<std::vector<std::byte>, StateFailure>
export_state_raw(skippy_session* session, StateRangeSpec range) noexcept {
    return two_phase_state_export(session, [&](void* output, std::size_t capacity,
                                               std::size_t* out_bytes,
                                               skippy_error** out_error) noexcept {
        return skippy_export_state(session, range.layer_start, range.layer_end, output, capacity,
                                   out_bytes, out_error);
    });
}

[[nodiscard]] std::expected<void, StateFailure>
import_state_raw(skippy_session* session, StateRangeSpec range,
                 std::span<const std::byte> payload) noexcept {
    if (session == nullptr) {
        return fail_with(StateErrorCode::InvalidArgument, "an active session is required");
    }
    try {
        ErrorSlot error;
        const skippy_status status =
            skippy_import_state(session, range.layer_start, range.layer_end, payload.data(),
                                payload.size(), &error.raw);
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

[[nodiscard]] std::expected<std::vector<std::byte>, StateFailure>
export_full_state_raw(skippy_session* session, StateRangeSpec range) noexcept {
    return two_phase_state_export(session, [&](void* output, std::size_t capacity,
                                               std::size_t* out_bytes,
                                               skippy_error** out_error) noexcept {
        return skippy_export_full_state(session, range.layer_start, range.layer_end, output,
                                        capacity, out_bytes, out_error);
    });
}

[[nodiscard]] std::expected<void, StateFailure>
import_full_state_raw(skippy_session* session, StateRangeSpec range,
                      std::span<const std::byte> payload) noexcept {
    if (session == nullptr) {
        return fail_with(StateErrorCode::InvalidArgument, "an active session is required");
    }
    try {
        ErrorSlot error;
        const skippy_status status =
            skippy_import_full_state(session, range.layer_start, range.layer_end, payload.data(),
                                     payload.size(), &error.raw);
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

[[nodiscard]] std::expected<std::vector<std::byte>, StateFailure>
export_recurrent_state_raw(skippy_session* session) noexcept {
    return two_phase_state_export(session, [&](void* output, std::size_t capacity,
                                               std::size_t* out_bytes,
                                               skippy_error** out_error) noexcept {
        return skippy_export_recurrent_state(session, output, capacity, out_bytes, out_error);
    });
}

[[nodiscard]] std::expected<void, StateFailure>
import_recurrent_state_raw(skippy_session* session, std::span<const std::byte> payload) noexcept {
    if (session == nullptr) {
        return fail_with(StateErrorCode::InvalidArgument, "an active session is required");
    }
    try {
        ErrorSlot error;
        const skippy_status status =
            skippy_import_recurrent_state(session, payload.data(), payload.size(), &error.raw);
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

[[nodiscard]] std::expected<KvPageExport, StateFailure>
export_kv_page_raw(skippy_session* session, const KvPageQuerySpec& query) noexcept {
    if (session == nullptr) {
        return fail_with(StateErrorCode::InvalidArgument, "an active session is required");
    }
    try {
        KvPageExport out{};
        std::size_t needed = 0;
        ErrorSlot error;
        skippy_status status = skippy_export_kv_page(
            session, query.layers.layer_start, query.layers.layer_end, query.token_start,
            query.token_count, &out.desc, nullptr, 0, &needed, &error.raw);
        if (status == SKIPPY_STATUS_OK) {
            return out;
        }
        if (status != SKIPPY_STATUS_BUFFER_TOO_SMALL) {
            return make_failure(status, error);
        }
        if (needed == 0) {
            return out;
        }
        error.reset();
        out.payload.resize(needed);
        std::size_t written = 0;
        status =
            skippy_export_kv_page(session, query.layers.layer_start, query.layers.layer_end,
                                  query.token_start, query.token_count, &out.desc,
                                  out.payload.data(), out.payload.size(), &written, &error.raw);
        if (status != SKIPPY_STATUS_OK) {
            return make_failure(status, error);
        }
        out.payload.resize(std::min(written, out.payload.size()));
        return out;
    } catch (const std::bad_alloc&) {
        return std::unexpected(StateFailure{.code = StateErrorCode::OutOfMemory, .message = {}});
    } catch (...) {
        return std::unexpected(StateFailure{.code = StateErrorCode::RuntimeError, .message = {}});
    }
}

[[nodiscard]] std::expected<void, StateFailure>
import_kv_page_raw(skippy_session* session, const skippy_kv_page_desc& desc,
                   std::span<const std::byte> payload) noexcept {
    if (session == nullptr) {
        return fail_with(StateErrorCode::InvalidArgument, "an active session is required");
    }
    try {
        ErrorSlot error;
        const skippy_status status =
            skippy_import_kv_page(session, &desc, payload.data(), payload.size(), &error.raw);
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
import_cachegen_kv_page_raw(skippy_session* session, const skippy_kv_page_desc& desc,
                            std::span<const skippy_cachegen_record_v1> records) noexcept {
    if (session == nullptr) {
        return fail_with(StateErrorCode::InvalidArgument, "an active session is required");
    }
    try {
        ErrorSlot error;
        const skippy_status status = skippy_import_cachegen_kv_page_v1(
            session, &desc, records.data(), records.size(), &error.raw);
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
import_checkpoint_raw(skippy_session* session, const CheckpointImportSpec& spec) noexcept {
    if (session == nullptr) {
        return fail_with(StateErrorCode::InvalidArgument, "an active session is required");
    }
    if (!spec.tokens.empty() && spec.tokens.size() != spec.token_count) {
        return fail_with(StateErrorCode::InvalidArgument,
                         "checkpoint token history length must match token_count when provided");
    }
    try {
        const TokenScratch native_tokens{spec.tokens};
        const skippy_checkpoint_view view{
            .page = spec.page,
            .page_payload = spec.page_payload.empty() ? nullptr : spec.page_payload.data(),
            .page_payload_bytes = spec.page_payload.size(),
            .recurrent = spec.recurrent_state.empty() ? nullptr : spec.recurrent_state.data(),
            .recurrent_bytes = spec.recurrent_state.size(),
            .token_count = spec.token_count,
            .tokens = native_tokens.view().empty() ? nullptr : native_tokens.view().data(),
        };
        ErrorSlot error;
        const skippy_status status = skippy_import_checkpoint(session, &view, &error.raw);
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

// NOLINTEND(skippy-no-raw-pointer)

} // namespace

std::expected<std::vector<std::byte>, StateFailure> export_state(StagedSession& session,
                                                                 StateRangeSpec range) noexcept {
    return export_state_raw(session.native(), range);
}

std::expected<std::vector<std::byte>, StateFailure> export_state(ResidentPrefixSession& session,
                                                                 StateRangeSpec range) noexcept {
    return export_state_raw(session.native(), range);
}

std::expected<void, StateFailure> import_state(StagedSession& session, StateRangeSpec range,
                                               std::span<const std::byte> payload) noexcept {
    return import_state_raw(session.native(), range, payload);
}

std::expected<void, StateFailure> import_state(ResidentPrefixSession& session, StateRangeSpec range,
                                               std::span<const std::byte> payload) noexcept {
    return import_state_raw(session.native(), range, payload);
}

std::expected<std::vector<std::byte>, StateFailure>
export_full_state(StagedSession& session, StateRangeSpec range) noexcept {
    return export_full_state_raw(session.native(), range);
}

std::expected<std::vector<std::byte>, StateFailure>
export_full_state(ResidentPrefixSession& session, StateRangeSpec range) noexcept {
    return export_full_state_raw(session.native(), range);
}

std::expected<void, StateFailure> import_full_state(StagedSession& session, StateRangeSpec range,
                                                    std::span<const std::byte> payload) noexcept {
    return import_full_state_raw(session.native(), range, payload);
}

std::expected<void, StateFailure> import_full_state(ResidentPrefixSession& session,
                                                    StateRangeSpec range,
                                                    std::span<const std::byte> payload) noexcept {
    return import_full_state_raw(session.native(), range, payload);
}

std::expected<std::vector<std::byte>, StateFailure>
export_recurrent_state(StagedSession& session) noexcept {
    return export_recurrent_state_raw(session.native());
}

std::expected<std::vector<std::byte>, StateFailure>
export_recurrent_state(ResidentPrefixSession& session) noexcept {
    return export_recurrent_state_raw(session.native());
}

std::expected<void, StateFailure>
import_recurrent_state(StagedSession& session, std::span<const std::byte> payload) noexcept {
    return import_recurrent_state_raw(session.native(), payload);
}

std::expected<void, StateFailure>
import_recurrent_state(ResidentPrefixSession& session,
                       std::span<const std::byte> payload) noexcept {
    return import_recurrent_state_raw(session.native(), payload);
}

std::expected<KvPageExport, StateFailure> export_kv_page(StagedSession& session,
                                                         const KvPageQuerySpec& query) noexcept {
    return export_kv_page_raw(session.native(), query);
}

std::expected<KvPageExport, StateFailure> export_kv_page(ResidentPrefixSession& session,
                                                         const KvPageQuerySpec& query) noexcept {
    return export_kv_page_raw(session.native(), query);
}

std::expected<std::size_t, StateFailure> export_kv_page_into(StagedSession& session,
                                                             const KvPageQuerySpec& query,
                                                             skippy_kv_page_desc& out_desc,
                                                             std::span<std::byte> output) noexcept {
    if (session.native() == nullptr) {
        return fail_with(StateErrorCode::InvalidArgument, "an active session is required");
    }
    try {
        std::size_t written = 0;
        ErrorSlot error;
        const skippy_status status = skippy_export_kv_page(
            session.native(), query.layers.layer_start, query.layers.layer_end, query.token_start,
            query.token_count, &out_desc, output.data(), output.size(), &written, &error.raw);
        if (status != SKIPPY_STATUS_OK) {
            return make_failure(status, error);
        }
        return written;
    } catch (const std::bad_alloc&) {
        return std::unexpected(StateFailure{.code = StateErrorCode::OutOfMemory, .message = {}});
    } catch (...) {
        return std::unexpected(StateFailure{.code = StateErrorCode::RuntimeError, .message = {}});
    }
}

std::expected<void, StateFailure> import_kv_page(StagedSession& session,
                                                 const skippy_kv_page_desc& desc,
                                                 std::span<const std::byte> payload) noexcept {
    return import_kv_page_raw(session.native(), desc, payload);
}

std::expected<void, StateFailure> import_kv_page(ResidentPrefixSession& session,
                                                 const skippy_kv_page_desc& desc,
                                                 std::span<const std::byte> payload) noexcept {
    return import_kv_page_raw(session.native(), desc, payload);
}

std::expected<void, StateFailure>
import_cachegen_kv_page(StagedSession& session, const skippy_kv_page_desc& desc,
                        std::span<const skippy_cachegen_record_v1> records) noexcept {
    return import_cachegen_kv_page_raw(session.native(), desc, records);
}

std::expected<void, StateFailure>
import_cachegen_kv_page(ResidentPrefixSession& session, const skippy_kv_page_desc& desc,
                        std::span<const skippy_cachegen_record_v1> records) noexcept {
    return import_cachegen_kv_page_raw(session.native(), desc, records);
}

std::expected<void, StateFailure> import_checkpoint(StagedSession& session,
                                                    const CheckpointImportSpec& spec) noexcept {
    return import_checkpoint_raw(session.native(), spec);
}

std::expected<void, StateFailure> import_checkpoint(ResidentPrefixSession& session,
                                                    const CheckpointImportSpec& spec) noexcept {
    return import_checkpoint_raw(session.native(), spec);
}

// NOLINTBEGIN(skippy-no-raw-pointer): borrowed non-owning llama_context handle for external decode lanes

std::expected<std::vector<std::byte>, StateFailure>
export_llama_sequence_state(llama_context* ctx, llama_seq_id seq_id, bool partial_only) noexcept {
    if (ctx == nullptr) {
        return fail_with(StateErrorCode::InvalidArgument, "llama context is required");
    }
    if (seq_id < 0) {
        return fail_with(StateErrorCode::InvalidArgument, "sequence id must be non-negative");
    }
    try {
        llama_synchronize(ctx);
        const llama_state_seq_flags flags =
            partial_only ? LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY : LLAMA_STATE_SEQ_FLAGS_NONE;
        const std::size_t required = llama_state_seq_get_size_ext(ctx, seq_id, flags);
        if (required == 0) {
            return std::vector<std::byte>{};
        }
        std::vector<std::byte> out(required);
        const std::size_t written = llama_state_seq_get_data_ext(
            ctx, reinterpret_cast<std::uint8_t*>(out.data()), out.size(), seq_id, flags);
        if (written != required) {
            return fail_with(StateErrorCode::RuntimeError, "failed to export llama sequence state");
        }
        return out;
    } catch (const std::bad_alloc&) {
        return std::unexpected(StateFailure{.code = StateErrorCode::OutOfMemory, .message = {}});
    } catch (...) {
        return std::unexpected(StateFailure{.code = StateErrorCode::RuntimeError, .message = {}});
    }
}

std::expected<void, StateFailure> import_llama_sequence_state(llama_context* ctx,
                                                              llama_seq_id seq_id,
                                                              std::span<const std::byte> payload,
                                                              bool partial_only) noexcept {
    if (ctx == nullptr) {
        return fail_with(StateErrorCode::InvalidArgument, "llama context is required");
    }
    if (seq_id < 0) {
        return fail_with(StateErrorCode::InvalidArgument, "sequence id must be non-negative");
    }
    if (payload.empty()) {
        return fail_with(StateErrorCode::InvalidArgument, "sequence state payload is required");
    }
    try {
        llama_synchronize(ctx);
        const llama_state_seq_flags flags =
            partial_only ? LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY : LLAMA_STATE_SEQ_FLAGS_NONE;
        const std::size_t read =
            llama_state_seq_set_data_ext(ctx, reinterpret_cast<const std::uint8_t*>(payload.data()),
                                         payload.size(), seq_id, flags);
        if (read == 0 || read != payload.size()) {
            return fail_with(StateErrorCode::RuntimeError, "failed to import llama sequence state");
        }
        return {};
    } catch (const std::bad_alloc&) {
        return std::unexpected(StateFailure{.code = StateErrorCode::OutOfMemory, .message = {}});
    } catch (...) {
        return std::unexpected(StateFailure{.code = StateErrorCode::RuntimeError, .message = {}});
    }
}

// NOLINTEND(skippy-no-raw-pointer)

} // namespace skippy::llama
