#include "llama/resident_prefix.h"

#include "llama/batch_limit.h"
#include "skippy/runtime.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <iterator>
#include <memory>
#include <new>
#include <optional>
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

[[nodiscard]] std::unexpected<StateFailure> fail_invalid(std::string_view message) noexcept {
    return fail_with(StateErrorCode::InvalidArgument, message);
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

[[nodiscard]] std::expected<void, StateFailure>
save_prefix_raw(skippy_session* session, ResidentCacheSeqId cache_seq_id,
                ResidentPrefixLength prefix_length) noexcept {
    if (session == nullptr) {
        return fail_invalid("an active session is required");
    }
    try {
        ErrorSlot error;
        const skippy_status status = skippy_session_save_prefix(session, cache_seq_id.get(),
                                                                prefix_length.as_u64(), &error.raw);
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
restore_prefix_raw(skippy_session* session, ResidentCacheSeqId cache_seq_id,
                   std::span<const Token> tokens) noexcept {
    if (session == nullptr) {
        return fail_invalid("an active session is required");
    }
    try {
        const TokenScratch native_tokens{tokens};
        ErrorSlot error;
        const skippy_status status =
            skippy_session_restore_prefix(session, cache_seq_id.get(), native_tokens.view().data(),
                                          native_tokens.view().size(), &error.raw);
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

[[nodiscard]] std::expected<ResidentKvPageExport, StateFailure>
export_resident_kv_page_raw(skippy_session* session, ResidentCacheSeqId cache_seq_id,
                            const KvPageQuerySpec& query) noexcept {
    if (session == nullptr) {
        return fail_invalid("an active session is required");
    }
    try {
        ResidentKvPageExport out{};
        std::size_t needed = 0;
        ErrorSlot error;
        skippy_status status = skippy_session_export_resident_kv_page(
            session, cache_seq_id.get(), query.layers.layer_start, query.layers.layer_end,
            query.token_start, query.token_count, &out.desc, nullptr, 0, &needed, &error.raw);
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
        status = skippy_session_export_resident_kv_page(
            session, cache_seq_id.get(), query.layers.layer_start, query.layers.layer_end,
            query.token_start, query.token_count, &out.desc, out.payload.data(), out.payload.size(),
            &written, &error.raw);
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

[[nodiscard]] std::expected<std::vector<std::byte>, StateFailure>
export_resident_recurrent_state_raw(skippy_session* session,
                                    ResidentCacheSeqId cache_seq_id) noexcept {
    if (session == nullptr) {
        return fail_invalid("an active session is required");
    }
    try {
        std::size_t needed = 0;
        ErrorSlot error;
        skippy_status status = skippy_session_export_resident_recurrent_state(
            session, cache_seq_id.get(), nullptr, 0, &needed, &error.raw);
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
        status = skippy_session_export_resident_recurrent_state(
            session, cache_seq_id.get(), out.data(), out.size(), &written, &error.raw);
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

[[nodiscard]] std::expected<std::uint64_t, StateFailure>
resident_prefix_bytes_raw(skippy_session* session, ResidentCacheSeqId cache_seq_id) noexcept {
    if (session == nullptr) {
        return fail_invalid("an active session is required");
    }
    try {
        std::uint64_t bytes = 0;
        ErrorSlot error;
        const skippy_status status =
            skippy_session_resident_prefix_bytes(session, cache_seq_id.get(), &bytes, &error.raw);
        if (status != SKIPPY_STATUS_OK) {
            return make_failure(status, error);
        }
        return bytes;
    } catch (const std::bad_alloc&) {
        return std::unexpected(StateFailure{.code = StateErrorCode::OutOfMemory, .message = {}});
    } catch (...) {
        return std::unexpected(StateFailure{.code = StateErrorCode::RuntimeError, .message = {}});
    }
}

[[nodiscard]] std::expected<std::uint64_t, StateFailure>
memory_used_cells_raw(skippy_session* session) noexcept {
    if (session == nullptr) {
        return fail_invalid("an active session is required");
    }
    const llama_context* const ctx = skippy_session_llama_context(session);
    if (ctx == nullptr) {
        return fail_invalid("an active session is required");
    }
    return context_memory_used_attention_cells(ctx);
}

[[nodiscard]] std::expected<void, StateFailure>
drop_resident_sequence_raw(skippy_session* session, ResidentCacheSeqId cache_seq_id) noexcept {
    if (session == nullptr) {
        return fail_invalid("an active session is required");
    }
    try {
        ErrorSlot error;
        const skippy_status status =
            skippy_session_drop_sequence(session, cache_seq_id.get(), &error.raw);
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

// NOLINTNEXTLINE(skippy-no-raw-pointer): borrowed non-owning ggml backend buffer type handle
std::optional<GgmlPinnedBuffer>
GgmlPinnedBuffer::allocate_if_exact(ggml_backend_buffer_type_t pinned, std::size_t size) noexcept {
    if (pinned == nullptr || size == 0) {
        return std::nullopt;
    }
    GgmlPinnedBuffer owned{ggml_backend_buft_alloc_buffer(pinned, size), size};
    if (!owned) {
        return std::nullopt;
    }
    if (ggml_backend_buffer_get_type(owned.buffer_) != pinned ||
        ggml_backend_buffer_get_size(owned.buffer_) < size ||
        ggml_backend_buffer_get_base(owned.buffer_) == nullptr) {
        return std::nullopt;
    }
    return owned;
}

std::span<std::byte> GgmlPinnedBuffer::bytes() & noexcept {
    if (buffer_ == nullptr || size_ == 0) {
        return {};
    }
    return {static_cast<std::byte*>(ggml_backend_buffer_get_base(buffer_)), size_};
}

std::span<const std::byte> GgmlPinnedBuffer::bytes() const& noexcept {
    if (buffer_ == nullptr || size_ == 0) {
        return {};
    }
    return {static_cast<const std::byte*>(ggml_backend_buffer_get_base(buffer_)), size_};
}

void GgmlPinnedBuffer::reset() noexcept {
    if (buffer_ != nullptr) {
        ggml_backend_buffer_free(std::exchange(buffer_, nullptr));
    }
    size_ = 0;
}

std::uint32_t ResidentPrefixSession::batch_width() noexcept {
    if (session_ == nullptr) {
        return 0;
    }
    // NOLINTNEXTLINE(skippy-no-raw-pointer): borrowed llama_context handle exposed by skippy_session
    const llama_context* const ctx = skippy_session_llama_context(session_.get());
    return ctx != nullptr ? BatchLimit{*ctx}.batch() : 0;
}

std::expected<void, StateFailure> ResidentPrefixSession::reset() noexcept {
    if (session_ == nullptr) {
        return fail_invalid("an active session is required");
    }
    try {
        ErrorSlot error;
        const skippy_status status = skippy_session_reset(session_.get(), &error.raw);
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

// NOLINTBEGIN(skippy-no-raw-pointer): borrowed non-owning llama_context handle

std::expected<MemoryCacheCapabilities, StateFailure>
context_memory_cache_capabilities(const llama_context* ctx) noexcept {
    if (ctx == nullptr) {
        return MemoryCacheCapabilities::none();
    }
    const std::uint32_t bits = llama_context_memory_cache_capabilities(ctx);
    const auto parsed = MemoryCacheCapabilities::from_bits(bits);
    if (!parsed.has_value()) {
        return fail_with(StateErrorCode::Unsupported,
                         "native context reported unknown memory cache capability bits");
    }
    return *parsed;
}

std::uint32_t context_kv_pool_cells(const llama_context* ctx) noexcept {
    return ctx != nullptr ? llama_kv_pool_cells(ctx) : 0U;
}

std::expected<CheckpointPartMask, StateFailure>
context_checkpoint_parts(const llama_context* ctx) noexcept {
    if (ctx == nullptr) {
        return CheckpointPartMask::full_state_only();
    }
    const std::uint32_t bits = llama_context_checkpoint_parts(ctx);
    const auto parsed = CheckpointPartMask::from_bits(bits);
    if (!parsed.has_value()) {
        return fail_with(StateErrorCode::Unsupported,
                         "native context reported unknown checkpoint part bits");
    }
    return *parsed;
}

std::expected<std::uint64_t, StateFailure>
context_memory_used_attention_cells(const llama_context* ctx) noexcept {
    if (ctx == nullptr) {
        return fail_invalid("llama context is required");
    }
    std::uint64_t cells = 0;
    if (!llama_memory_used_attention_cells(ctx, &cells)) {
        return fail_with(StateErrorCode::Unsupported,
                         "physical occupancy is unavailable for this memory type");
    }
    return cells;
}

// NOLINTEND(skippy-no-raw-pointer)

std::uint32_t memory_cache_capabilities(const StagedModel& model) noexcept {
    // NOLINTNEXTLINE(skippy-no-raw-pointer): borrowed llama_context handle owned by skippy_model
    const llama_context* const ctx =
        model.native() != nullptr ? skippy_model_llama_context(model.native()) : nullptr;
    const auto caps = context_memory_cache_capabilities(ctx);
    return caps.has_value() ? caps->raw_bits() : 0U;
}

std::uint32_t kv_pool_cells(const StagedModel& model) noexcept {
    // NOLINTNEXTLINE(skippy-no-raw-pointer): borrowed llama_context handle owned by skippy_model
    const llama_context* const ctx =
        model.native() != nullptr ? skippy_model_llama_context(model.native()) : nullptr;
    return context_kv_pool_cells(ctx);
}

std::uint32_t checkpoint_parts(const StagedModel& model) noexcept {
    // NOLINTNEXTLINE(skippy-no-raw-pointer): borrowed llama_context handle owned by skippy_model
    const llama_context* const ctx =
        model.native() != nullptr ? skippy_model_llama_context(model.native()) : nullptr;
    const auto parts = context_checkpoint_parts(ctx);
    return parts.has_value() ? parts->raw_bits() : 0U;
}

std::expected<std::uint64_t, StateFailure>
reserve_resident_checkpoints(StagedModel& model, std::uint64_t max_bytes) noexcept {
    if (model.native() == nullptr) {
        return fail_invalid("a staged model is required");
    }
    try {
        std::uint64_t reserved = 0;
        ErrorSlot error;
        const skippy_status status = skippy_model_reserve_resident_checkpoints(
            model.native(), max_bytes, &reserved, &error.raw);
        if (status != SKIPPY_STATUS_OK) {
            return make_failure(status, error);
        }
        return reserved;
    } catch (const std::bad_alloc&) {
        return std::unexpected(StateFailure{.code = StateErrorCode::OutOfMemory, .message = {}});
    } catch (...) {
        return std::unexpected(StateFailure{.code = StateErrorCode::RuntimeError, .message = {}});
    }
}

std::expected<ResidentPrefixSession, StateFailure>
create_session_from_resident_prefix(const StagedModel& model, ResidentCacheSeqId cache_seq_id,
                                    std::span<const Token> tokens) noexcept {
    if (model.native() == nullptr) {
        return fail_invalid("a staged model is required");
    }
    try {
        const TokenScratch native_tokens{tokens};
        ErrorSlot error;
        // NOLINTNEXTLINE(skippy-no-raw-pointer): out-parameter adopted into unique_ptr on the next statement
        skippy_session* raw_session = nullptr;
        const skippy_status status = skippy_session_create_from_resident_prefix(
            model.native(), cache_seq_id.get(), native_tokens.view().data(),
            native_tokens.view().size(), &raw_session, &error.raw);
        std::unique_ptr<skippy_session, StagedSessionDeleter> owned{raw_session};
        if (status != SKIPPY_STATUS_OK) {
            return make_failure(status, error);
        }
        if (owned == nullptr) {
            return std::unexpected(StateFailure{
                .code = StateErrorCode::RuntimeError,
                .message = "native runtime returned a null resident prefix session",
            });
        }
        return ResidentPrefixSession{std::move(owned)};
    } catch (const std::bad_alloc&) {
        return std::unexpected(StateFailure{.code = StateErrorCode::OutOfMemory, .message = {}});
    } catch (...) {
        return std::unexpected(StateFailure{.code = StateErrorCode::RuntimeError, .message = {}});
    }
}

std::expected<void, StateFailure>
save_resident_prefix(StagedSession& session, ResidentCacheSeqId cache_seq_id,
                     ResidentPrefixLength prefix_length) noexcept {
    return save_prefix_raw(session.native(), cache_seq_id, prefix_length);
}

std::expected<void, StateFailure>
save_resident_prefix(ResidentPrefixSession& session, ResidentCacheSeqId cache_seq_id,
                     ResidentPrefixLength prefix_length) noexcept {
    return save_prefix_raw(session.native(), cache_seq_id, prefix_length);
}

std::expected<void, StateFailure> restore_resident_prefix(StagedSession& session,
                                                          ResidentCacheSeqId cache_seq_id,
                                                          std::span<const Token> tokens) noexcept {
    return restore_prefix_raw(session.native(), cache_seq_id, tokens);
}

std::expected<void, StateFailure> restore_resident_prefix(ResidentPrefixSession& session,
                                                          ResidentCacheSeqId cache_seq_id,
                                                          std::span<const Token> tokens) noexcept {
    return restore_prefix_raw(session.native(), cache_seq_id, tokens);
}

std::expected<ResidentKvPageExport, StateFailure>
export_resident_kv_page(StagedSession& session, ResidentCacheSeqId cache_seq_id,
                        const KvPageQuerySpec& query) noexcept {
    return export_resident_kv_page_raw(session.native(), cache_seq_id, query);
}

std::expected<ResidentKvPageExport, StateFailure>
export_resident_kv_page(ResidentPrefixSession& session, ResidentCacheSeqId cache_seq_id,
                        const KvPageQuerySpec& query) noexcept {
    return export_resident_kv_page_raw(session.native(), cache_seq_id, query);
}

std::expected<std::size_t, StateFailure>
export_resident_kv_page_into(StagedSession& session, ResidentCacheSeqId cache_seq_id,
                             const KvPageQuerySpec& query, skippy_kv_page_desc& out_desc,
                             std::span<std::byte> output) noexcept {
    if (session.native() == nullptr) {
        return fail_invalid("an active session is required");
    }
    try {
        std::size_t written = 0;
        ErrorSlot error;
        const skippy_status status = skippy_session_export_resident_kv_page(
            session.native(), cache_seq_id.get(), query.layers.layer_start, query.layers.layer_end,
            query.token_start, query.token_count, &out_desc, output.data(), output.size(), &written,
            &error.raw);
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

std::expected<std::vector<std::byte>, StateFailure>
export_resident_recurrent_state(StagedSession& session, ResidentCacheSeqId cache_seq_id) noexcept {
    return export_resident_recurrent_state_raw(session.native(), cache_seq_id);
}

std::expected<std::vector<std::byte>, StateFailure>
export_resident_recurrent_state(ResidentPrefixSession& session,
                                ResidentCacheSeqId cache_seq_id) noexcept {
    return export_resident_recurrent_state_raw(session.native(), cache_seq_id);
}

std::expected<std::size_t, StateFailure>
export_resident_recurrent_state_into(StagedSession& session, ResidentCacheSeqId cache_seq_id,
                                     std::span<std::byte> output) noexcept {
    if (session.native() == nullptr) {
        return fail_invalid("an active session is required");
    }
    try {
        std::size_t written = 0;
        ErrorSlot error;
        const skippy_status status = skippy_session_export_resident_recurrent_state(
            session.native(), cache_seq_id.get(), output.data(), output.size(), &written,
            &error.raw);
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

std::expected<std::uint64_t, StateFailure>
resident_prefix_bytes(StagedSession& session, ResidentCacheSeqId cache_seq_id) noexcept {
    return resident_prefix_bytes_raw(session.native(), cache_seq_id);
}

std::expected<std::uint64_t, StateFailure>
resident_prefix_bytes(ResidentPrefixSession& session, ResidentCacheSeqId cache_seq_id) noexcept {
    return resident_prefix_bytes_raw(session.native(), cache_seq_id);
}

std::expected<std::uint64_t, StateFailure> memory_used_cells(StagedSession& session) noexcept {
    return memory_used_cells_raw(session.native());
}

std::expected<std::uint64_t, StateFailure>
memory_used_cells(ResidentPrefixSession& session) noexcept {
    return memory_used_cells_raw(session.native());
}

std::expected<void, StateFailure> drop_resident_sequence(StagedSession& session,
                                                         ResidentCacheSeqId cache_seq_id) noexcept {
    return drop_resident_sequence_raw(session.native(), cache_seq_id);
}

std::expected<void, StateFailure> drop_resident_sequence(ResidentPrefixSession& session,
                                                         ResidentCacheSeqId cache_seq_id) noexcept {
    return drop_resident_sequence_raw(session.native(), cache_seq_id);
}

} // namespace skippy::llama
