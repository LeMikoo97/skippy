#include "llama/resident_prefix.h"

#include "llama/kv_pages.h"
#include "llama/quiesced_context.h"
#include "skippy/narrow.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <memory>
#include <new>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <utility>

namespace skippy::llama {
namespace {

constexpr std::size_t kNativeErrorCap = 512;

[[nodiscard]] constexpr StateErrorCode
map_llama_state_status(enum llama_state_status status) noexcept {
    switch (status) {
    case LLAMA_STATE_INVALID_ARGUMENT: return StateErrorCode::InvalidArgument;
    case LLAMA_STATE_UNSUPPORTED: return StateErrorCode::Unsupported;
    case LLAMA_STATE_BUFFER_TOO_SMALL: return StateErrorCode::BufferTooSmall;
    case LLAMA_STATE_OK:
    case LLAMA_STATE_RUNTIME_ERROR: return StateErrorCode::RuntimeError;
    }
    return StateErrorCode::RuntimeError;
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

[[nodiscard]] std::unexpected<StateFailure>
make_llama_state_failure(enum llama_state_status status,
                         const std::array<char, kNativeErrorCap>& buf,
                         std::string_view fallback) noexcept {
    const std::string_view msg = buf[0] != '\0' ? std::string_view{buf.data()} : fallback;
    return fail_with(map_llama_state_status(status), msg);
}

[[nodiscard]] std::unexpected<StateFailure> map_pool_error(CheckpointPoolError error) noexcept {
    switch (error) {
    case CheckpointPoolError::InvalidByteCount:
        return fail_invalid("checkpoint byte count exceeds platform range");
    case CheckpointPoolError::InvalidBufferSize:
        return fail_invalid("checkpoint buffer size does not match pool slot size");
    case CheckpointPoolError::InvalidLaneCount:
        return fail_invalid("execution lane count must be in [1, 128]");
    case CheckpointPoolError::InvalidCacheSequence:
        return fail_invalid("cache sequence id is outside the resident cache range");
    case CheckpointPoolError::ExhaustedResidentCells:
        return fail_with(StateErrorCode::RuntimeError, "resident recurrent cell budget exhausted");
    case CheckpointPoolError::SequenceNotFound:
        return fail_invalid("resident checkpoint is unavailable");
    case CheckpointPoolError::SequenceConflict:
        return fail_invalid("resident cache sequence already owns a different prefix");
    case CheckpointPoolError::SequenceBoundaryMismatch:
        return fail_invalid("resident save requires an available exact checkpoint boundary");
    case CheckpointPoolError::UnsupportedMemory:
        return fail_with(StateErrorCode::Unsupported,
                         "memory does not support complete shared resident prefixes");
    case CheckpointPoolError::AllocationFailed:
        return std::unexpected(StateFailure{.code = StateErrorCode::OutOfMemory, .message = {}});
    }
    return fail_with(StateErrorCode::RuntimeError, "resident checkpoint operation failed");
}

class GgmlPinnedBacking final : public CheckpointBuffer::Backing {
public:
    explicit GgmlPinnedBacking(GgmlPinnedBuffer buffer) noexcept : buffer_(std::move(buffer)) {}

    [[nodiscard]] std::span<std::byte> bytes() noexcept override { return buffer_.bytes(); }

private:
    GgmlPinnedBuffer buffer_;
};

class GgmlPinnedAllocator final : public PinnedAllocator {
public:
    // NOLINTNEXTLINE(skippy-no-raw-pointer): borrowed non-owning ggml backend buffer type handle
    explicit GgmlPinnedAllocator(ggml_backend_buffer_type_t pinned) noexcept : pinned_(pinned) {}

    [[nodiscard]] std::unique_ptr<CheckpointBuffer::Backing> allocate(std::size_t bytes) override {
        if (pinned_ == nullptr || bytes == 0U) {
            return nullptr;
        }
        auto pinned = GgmlPinnedBuffer::allocate_if_exact(pinned_, bytes);
        if (!pinned.has_value()) {
            return nullptr;
        }
        return std::make_unique<GgmlPinnedBacking>(std::move(*pinned));
    }

private:
    // NOLINTNEXTLINE(skippy-no-raw-pointer): borrowed non-owning ggml backend buffer type handle
    ggml_backend_buffer_type_t pinned_;
};

// NOLINTBEGIN(skippy-no-raw-pointer): borrowed non-owning llama_context and skippy_session handles at ABI boundary

[[nodiscard]] std::expected<void, StateFailure>
validate_resident_context(const llama_context* ctx) noexcept {
    if (ctx == nullptr) {
        return fail_invalid("llama context is required");
    }
    auto caps = context_memory_cache_capabilities(ctx);
    if (!caps) {
        return std::unexpected(std::move(caps).error());
    }
    if (!caps->supports_resident() ||
        (llama_memory_has_attention(ctx) && !llama_context_kv_unified(ctx))) {
        return fail_with(StateErrorCode::Unsupported,
                         "memory does not support complete shared resident prefixes");
    }
    return {};
}

[[nodiscard]] std::expected<CacheSeqId, StateFailure>
validate_resident_context_and_seq(const llama_context* ctx, LaneBound lane_count,
                                  std::int32_t cache_seq_id) noexcept {
    if (auto ctx_ok = validate_resident_context(ctx); !ctx_ok) {
        return std::unexpected(std::move(ctx_ok).error());
    }
    auto cache_id = CacheSeqId::make(cache_seq_id, lane_count);
    if (!cache_id) {
        return map_pool_error(cache_id.error());
    }
    return *cache_id;
}

[[nodiscard]] std::expected<ResidentSaveOutcome, StateFailure>
resident_save_outcome(const ResidentPrefixTable& table, CacheSeqId cache_id) noexcept {
    const auto bytes = table.resident_bytes(cache_id);
    if (!bytes) {
        return map_pool_error(bytes.error());
    }
    return ResidentSaveOutcome{
        .resident_bytes = bytes->bytes(),
        .uses_resident_cell = table.resident_cell_of(cache_id).has_value(),
    };
}

[[nodiscard]] ResidentDropOutcome read_drop_outcome(const llama_context* ctx) noexcept {
    const auto used = context_memory_used_attention_cells(ctx);
    if (!used.has_value()) {
        return ResidentDropOutcome{
            .used_attention_cells = 0,
            .attention_cells_known = false,
        };
    }
    return ResidentDropOutcome{
        .used_attention_cells = *used,
        .attention_cells_known = true,
    };
}

[[nodiscard]] std::expected<std::uint64_t, StateFailure>
memory_used_cells_raw(StagedSession& session) noexcept {
    if (!session.is_open()) {
        return fail_invalid("an active session is required");
    }
    const llama_context* const ctx = session.llama_context();
    if (ctx == nullptr) {
        return fail_invalid("an active session is required");
    }
    return context_memory_used_attention_cells(ctx);
}

void clear_sequence_components(llama_context* ctx, llama_seq_id seq_id, bool has_attention,
                               bool has_recurrent) noexcept {
    const auto valid_seq = skippy::ValidSequenceId::parse(seq_id);
    if (ctx == nullptr || !valid_seq) return;
    const QuiescedContext quiesced = quiesce(*ctx);
    const auto target = skippy::SequenceTarget::one(*valid_seq);
    if (has_attention) {
        (void)quiesced_attention_seq_rm(quiesced, target, skippy::PositionRange::all());
    }
    if (has_recurrent) {
        (void)quiesced_recurrent_seq_rm(quiesced, target, skippy::PositionRange::all());
    }
}

[[nodiscard]] std::expected<void, StateFailure>
capture_recurrent_checkpoint(llama_context* ctx, ResidentPrefixTable& table, std::int32_t raw_src,
                             CacheSeqId cache_id, std::span<const Token> prefix_tokens,
                             ResidentCellSharing sharing, bool& attached_cell) noexcept {
    try {
        const std::int32_t raw_cache = cache_id.raw();
        const bool can_share = sharing == ResidentCellSharing::Allow &&
                               llama_recurrent_seq_can_share_cell(ctx, raw_src, raw_cache) &&
                               table.cell_budget().available() > 0U;
        if (can_share) {
            const auto cell_bytes = CheckpointByteCount::from_size(table.pool().buffer_size());
            if (const auto saved = table.save_with_cell(cache_id, prefix_tokens, cell_bytes);
                !saved) {
                return map_pool_error(saved.error());
            }
            std::array<char, kNativeErrorCap> err_buf{};
            const enum llama_state_status st =
                llama_recurrent_seq_cp(ctx, raw_src, raw_cache, err_buf.data(), err_buf.size());
            if (st != LLAMA_STATE_OK) {
                [[maybe_unused]] const auto dropped = table.drop(cache_id);
                return make_llama_state_failure(st, err_buf,
                                                "failed to share recurrent checkpoint cell");
            }
            attached_cell = true;
            return {};
        }

        auto buffer = table.pool().take();
        if (!buffer) {
            return map_pool_error(buffer.error());
        }
        std::array<char, kNativeErrorCap> err_buf{};
        const std::span<std::byte> dest = buffer->bytes();
        const enum llama_state_status st = llama_recurrent_seq_write_exact(
            ctx, raw_src, dest.data(), dest.size(), err_buf.data(), err_buf.size());
        if (st != LLAMA_STATE_OK) {
            [[maybe_unused]] const auto returned = table.pool().give_back(std::move(*buffer));
            return make_llama_state_failure(st, err_buf, "failed to capture recurrent checkpoint");
        }
        if (const auto saved = table.save_with_buffer(cache_id, prefix_tokens, std::move(*buffer));
            !saved) {
            return map_pool_error(saved.error());
        }
        return {};
    } catch (const std::bad_alloc&) {
        return std::unexpected(StateFailure{.code = StateErrorCode::OutOfMemory, .message = {}});
    } catch (...) {
        return std::unexpected(StateFailure{.code = StateErrorCode::RuntimeError, .message = {}});
    }
}

[[nodiscard]] std::expected<void, StateFailure>
restore_recurrent_component(llama_context* ctx, const ResidentPrefixTable& table,
                            std::int32_t raw_dst, CacheSeqId cache_id) noexcept {
    const bool uses_cell = table.resident_cell_of(cache_id).has_value();
    const std::optional<std::span<const std::byte>> host_bytes =
        table.checkpoint_bytes_of(cache_id);
    if (!uses_cell && !host_bytes.has_value()) {
        return fail_invalid("resident prefix identity or exact recurrent boundary does not match");
    }
    std::array<char, kNativeErrorCap> err_buf{};
    const enum llama_state_status st =
        uses_cell
            ? llama_recurrent_seq_cp(ctx, cache_id.raw(), raw_dst, err_buf.data(), err_buf.size())
            : llama_recurrent_seq_set_data(ctx, raw_dst,
                                           host_bytes->empty() ? nullptr : host_bytes->data(),
                                           host_bytes->size(), err_buf.data(), err_buf.size());
    if (st != LLAMA_STATE_OK) {
        return make_llama_state_failure(st, err_buf, "failed to restore recurrent resident prefix");
    }
    return {};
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

// NOLINTBEGIN(skippy-no-raw-pointer): borrowed non-owning llama_context handle

std::expected<ResidentPrefixCache, StateFailure>
ResidentPrefixCache::create(const llama_context* ctx, std::uint32_t lane_count) noexcept {
    const auto lanes = LaneBound::make(lane_count);
    if (!lanes) {
        return map_pool_error(lanes.error());
    }
    if (ctx == nullptr) {
        return fail_invalid("llama context is required");
    }
    try {
        const std::size_t cell_bytes = llama_recurrent_one_cell_size(ctx);
        ggml_backend_buffer_type_t const pinned = llama_context_pinned_host_buft(ctx);
        const std::uint32_t cell_capacity = llama_context_resident_cell_capacity(ctx);
        std::unique_ptr<PinnedAllocator> pinned_alloc;
        if (pinned != nullptr && cell_bytes > 0U) {
            pinned_alloc = std::make_unique<GgmlPinnedAllocator>(pinned);
        }
        CheckpointPool pool{cell_bytes, std::move(pinned_alloc)};
        ResidentPrefixTable table{std::move(pool), ResidentCellBudget{cell_capacity}};
        return ResidentPrefixCache{*lanes, std::move(table)};
    } catch (const std::bad_alloc&) {
        return std::unexpected(StateFailure{.code = StateErrorCode::OutOfMemory, .message = {}});
    } catch (...) {
        return std::unexpected(StateFailure{.code = StateErrorCode::RuntimeError, .message = {}});
    }
}

std::expected<std::uint64_t, StateFailure>
ResidentPrefixCache::reserve_checkpoints(std::uint64_t max_bytes) noexcept {
    const auto budget = CheckpointByteCount::make(max_bytes);
    if (!budget) {
        return map_pool_error(budget.error());
    }
    try {
        const auto reserved = table_.pool().reserve_budget(*budget);
        if (!reserved) {
            return map_pool_error(reserved.error());
        }
        return reserved->bytes();
    } catch (const std::bad_alloc&) {
        return std::unexpected(StateFailure{.code = StateErrorCode::OutOfMemory, .message = {}});
    } catch (...) {
        return std::unexpected(StateFailure{.code = StateErrorCode::RuntimeError, .message = {}});
    }
}

std::expected<ResidentSaveOutcome, StateFailure>
ResidentPrefixCache::save_prefix(llama_context* ctx, SequenceId src_seq_id,
                                 std::int32_t cache_seq_id, SessionPosition session_pos,
                                 std::span<const Token> prefix_tokens,
                                 ResidentCellSharing sharing) noexcept {
    auto cache_id = validate_resident_context_and_seq(ctx, lane_count_, cache_seq_id);
    if (!cache_id) {
        return std::unexpected(std::move(cache_id).error());
    }
    const std::int32_t raw_src = std::to_underlying(src_seq_id);
    if (raw_src < 0 || raw_src == cache_seq_id) {
        return fail_invalid("source sequence id is invalid for resident prefix save");
    }
    const auto end_pos = skippy::narrow<llama_pos>(prefix_tokens.size());
    if (!end_pos.has_value() || !ResidentPrefixLength::make(prefix_tokens.size()).has_value()) {
        return fail_invalid("resident prefix length exceeds int32_t range");
    }
    const bool has_recurrent = llama_memory_has_recurrent(ctx);
    const bool has_attention = llama_memory_has_attention(ctx);
    if (prefix_tokens.empty() || prefix_tokens.size() > session_pos.as_size() ||
        (has_recurrent && prefix_tokens.size() != session_pos.as_size())) {
        return fail_invalid("resident save requires an available exact checkpoint boundary");
    }
    if (const auto existing = table_.tokens_of(*cache_id); existing.has_value()) {
        if (std::ranges::equal(*existing, prefix_tokens)) {
            return resident_save_outcome(table_, *cache_id);
        }
        return fail_invalid("resident cache sequence already owns a different prefix");
    }

    llama_synchronize(ctx);
    bool attached_cell = false;
    if (has_recurrent) {
        auto captured = capture_recurrent_checkpoint(ctx, table_, raw_src, *cache_id, prefix_tokens,
                                                     sharing, attached_cell);
        if (!captured) {
            return std::unexpected(std::move(captured).error());
        }
    } else if (const auto saved = table_.save_attention_only(*cache_id, prefix_tokens); !saved) {
        return map_pool_error(saved.error());
    }

    if (has_attention) {
        std::array<char, kNativeErrorCap> err_buf{};
        const enum llama_state_status st = llama_attention_seq_cp(
            ctx, raw_src, cache_seq_id, 0, *end_pos, err_buf.data(), err_buf.size());
        if (st != LLAMA_STATE_OK) {
            clear_sequence_components(ctx, cache_seq_id, true, attached_cell);
            [[maybe_unused]] const auto dropped = table_.drop(*cache_id);
            return make_llama_state_failure(st, err_buf, "failed to copy attention prefix");
        }
    }
    return resident_save_outcome(table_, *cache_id);
}

std::expected<void, StateFailure>
ResidentPrefixCache::restore_prefix(llama_context* ctx, SequenceId dst_seq_id,
                                    std::int32_t cache_seq_id,
                                    std::span<const Token> tokens) noexcept {
    auto cache_id = validate_resident_context_and_seq(ctx, lane_count_, cache_seq_id);
    if (!cache_id) {
        return std::unexpected(std::move(cache_id).error());
    }
    const std::int32_t raw_dst = std::to_underlying(dst_seq_id);
    if (raw_dst < 0 || raw_dst == cache_seq_id) {
        return fail_invalid("destination sequence id is invalid for resident prefix restore");
    }
    const auto end_pos = skippy::narrow<llama_pos>(tokens.size());
    if (!end_pos.has_value() || !ResidentPrefixLength::make(tokens.size()).has_value()) {
        return fail_invalid("resident prefix tokens exceed int32_t range");
    }
    if (!table_.matches_tokens(*cache_id, tokens)) {
        return fail_invalid("resident prefix identity or exact recurrent boundary does not match");
    }
    const bool has_attention = llama_memory_has_attention(ctx);
    const bool has_recurrent = llama_memory_has_recurrent(ctx);
    if (has_attention && !tokens.empty() &&
        llama_attention_seq_pos_max(ctx, cache_seq_id) < (*end_pos - 1)) {
        return fail_invalid("resident attention prefix is incomplete");
    }
    if (has_recurrent && !table_.resident_cell_of(*cache_id).has_value() &&
        !table_.checkpoint_bytes_of(*cache_id).has_value()) {
        return fail_invalid("resident prefix identity or exact recurrent boundary does not match");
    }

    const auto valid_dst = skippy::ValidSequenceId::parse(raw_dst);
    const QuiescedContext quiesced = quiesce(*ctx);
    const auto dst_target =
        valid_dst ? std::optional{skippy::SequenceTarget::one(*valid_dst)} : std::nullopt;
    if (!dst_target ||
        (has_attention &&
         !quiesced_attention_seq_rm(quiesced, *dst_target, skippy::PositionRange::all())) ||
        (has_recurrent &&
         !quiesced_recurrent_seq_rm(quiesced, *dst_target, skippy::PositionRange::all()))) {
        clear_sequence_components(ctx, raw_dst, has_attention, false);
        return fail_with(StateErrorCode::RuntimeError,
                         "failed to clear execution lane for resident prefix");
    }

    // Hybrid checkpoints validate attention seq_pos_max == recurrent seq_pos_max, so
    // attention cells must be attached before importing or sharing recurrent state.
    if (has_attention && !tokens.empty()) {
        std::array<char, kNativeErrorCap> err_buf{};
        const enum llama_state_status st = llama_attention_seq_cp(
            ctx, cache_seq_id, raw_dst, 0, *end_pos, err_buf.data(), err_buf.size());
        if (st != LLAMA_STATE_OK) {
            clear_sequence_components(ctx, raw_dst, has_attention, has_recurrent);
            return make_llama_state_failure(st, err_buf,
                                            "failed to restore attention resident prefix");
        }
    }
    if (has_recurrent) {
        auto restored = restore_recurrent_component(ctx, table_, raw_dst, *cache_id);
        if (!restored) {
            clear_sequence_components(ctx, raw_dst, has_attention, has_recurrent);
            return std::unexpected(std::move(restored).error());
        }
    }
    return {};
}

std::expected<ResidentDropOutcome, StateFailure>
ResidentPrefixCache::drop_sequence(llama_context* ctx, std::int32_t cache_seq_id) noexcept {
    return drop_sequences(ctx, std::span<const std::int32_t>{&cache_seq_id, 1U});
}

std::expected<ResidentDropOutcome, StateFailure>
ResidentPrefixCache::drop_sequences(llama_context* ctx,
                                    std::span<const std::int32_t> cache_seq_ids) noexcept {
    if (auto ctx_ok = validate_resident_context(ctx); !ctx_ok) {
        return std::unexpected(std::move(ctx_ok).error());
    }
    if (cache_seq_ids.empty()) {
        return read_drop_outcome(ctx);
    }

    std::expected<void, StateFailure> valid{};
    (void)std::ranges::find_if(cache_seq_ids, [&](std::int32_t cache_seq_id) noexcept {
        const auto cache_id = CacheSeqId::make(cache_seq_id, lane_count_);
        if (!cache_id) {
            valid = std::unexpected(map_pool_error(cache_id.error()).error());
            return true;
        }
        if (!skippy::ValidSequenceId::parse(cache_seq_id).has_value()) {
            valid = std::unexpected(
                fail_invalid("resident prefix sequence id must be non-negative").error());
            return true;
        }
        return false;
    });
    if (!valid) {
        return std::unexpected(std::move(valid).error());
    }

    const QuiescedContext quiesced = quiesce(*ctx);
    const bool has_attention = llama_memory_has_attention(ctx);
    const bool has_recurrent = llama_memory_has_recurrent(ctx);
    std::expected<void, StateFailure> dropped_ok{};
    (void)std::ranges::find_if(cache_seq_ids, [&](std::int32_t cache_seq_id) noexcept {
        const auto cache_id = CacheSeqId::make(cache_seq_id, lane_count_);
        const auto valid_cache = skippy::ValidSequenceId::parse(cache_seq_id);
        if (!cache_id || !valid_cache) {
            dropped_ok =
                std::unexpected(fail_invalid("resident prefix sequence id is invalid").error());
            return true;
        }
        const auto cache_target = skippy::SequenceTarget::one(*valid_cache);
        if (has_attention &&
            !quiesced_attention_seq_rm(quiesced, cache_target, skippy::PositionRange::all())) {
            dropped_ok = std::unexpected(
                fail_with(StateErrorCode::RuntimeError, "failed to drop resident attention prefix")
                    .error());
            return true;
        }
        if (!table_.has(*cache_id)) {
            return false;
        }
        if (table_.resident_cell_of(*cache_id).has_value() && has_recurrent) {
            (void)quiesced_recurrent_seq_rm(quiesced, cache_target, skippy::PositionRange::all());
        }
        if (const auto dropped = table_.drop(*cache_id); !dropped) {
            dropped_ok = std::unexpected(map_pool_error(dropped.error()).error());
            return true;
        }
        return false;
    });
    if (!dropped_ok) {
        return std::unexpected(std::move(dropped_ok).error());
    }
    return read_drop_outcome(ctx);
}

bool ResidentPrefixCache::uses_resident_cell(std::int32_t cache_seq_id) const noexcept {
    const auto cache_id = CacheSeqId::make(cache_seq_id, lane_count_);
    return cache_id.has_value() && table_.resident_cell_of(*cache_id).has_value();
}

std::expected<std::uint64_t, StateFailure>
ResidentPrefixCache::resident_prefix_bytes(const llama_context* ctx,
                                           std::int32_t cache_seq_id) const noexcept {
    auto cache_id = validate_resident_context_and_seq(ctx, lane_count_, cache_seq_id);
    if (!cache_id) {
        return std::unexpected(std::move(cache_id).error());
    }
    if (!table_.has(*cache_id)) {
        return std::uint64_t{0};
    }
    const auto bytes = table_.resident_bytes(*cache_id);
    if (!bytes) {
        return map_pool_error(bytes.error());
    }
    return bytes->bytes();
}

std::expected<llama_kv_page_desc, StateFailure>
ResidentPrefixCache::export_resident_kv_page_layout(llama_context* ctx, std::int32_t cache_seq_id,
                                                    const KvPageQuerySpec& query) noexcept {
    auto cache_id = validate_resident_context_and_seq(ctx, lane_count_, cache_seq_id);
    if (!cache_id) {
        return std::unexpected(std::move(cache_id).error());
    }
    const auto tokens = table_.tokens_of(*cache_id);
    if (!tokens.has_value() || query.token_start > tokens->size() ||
        query.token_count > tokens->size() - query.token_start) {
        return fail_invalid("resident KV export exceeds the saved prefix");
    }
    return borrowed_kv_page_layout(ctx, SequenceId{cache_seq_id}, query);
}

std::expected<std::size_t, StateFailure> ResidentPrefixCache::export_resident_kv_page_into(
    llama_context* ctx, std::int32_t cache_seq_id, const KvPageQuerySpec& query,
    llama_kv_page_desc& out_desc, std::span<std::byte> output) noexcept {
    auto cache_id = validate_resident_context_and_seq(ctx, lane_count_, cache_seq_id);
    if (!cache_id) {
        return std::unexpected(std::move(cache_id).error());
    }
    const auto tokens = table_.tokens_of(*cache_id);
    if (!tokens.has_value() || query.token_start > tokens->size() ||
        query.token_count > tokens->size() - query.token_start) {
        return fail_invalid("resident KV export exceeds the saved prefix");
    }
    return borrowed_export_kv_page_into(ctx, SequenceId{cache_seq_id}, query, out_desc, output);
}

std::expected<std::size_t, StateFailure>
ResidentPrefixCache::export_resident_kv_page_component_into(llama_context* ctx,
                                                            std::int32_t cache_seq_id,
                                                            KvPageComponentRole role,
                                                            const KvPageQuerySpec& query,
                                                            llama_kv_page_desc& out_desc,
                                                            std::span<std::byte> output) noexcept {
    auto cache_id = validate_resident_context_and_seq(ctx, lane_count_, cache_seq_id);
    if (!cache_id) {
        return std::unexpected(std::move(cache_id).error());
    }
    const auto tokens = table_.tokens_of(*cache_id);
    if (!tokens.has_value() || query.token_start > tokens->size() ||
        query.token_count > tokens->size() - query.token_start) {
        return fail_invalid("resident KV export exceeds the saved prefix");
    }
    return borrowed_export_kv_page_component_into(ctx, SequenceId{cache_seq_id}, role, query,
                                                  out_desc, output);
}

std::expected<std::size_t, StateFailure>
ResidentPrefixCache::resident_recurrent_state_size(const llama_context* ctx,
                                                   std::int32_t cache_seq_id) const noexcept {
    auto cache_id = validate_resident_context_and_seq(ctx, lane_count_, cache_seq_id);
    if (!cache_id) {
        return std::unexpected(std::move(cache_id).error());
    }
    if (!table_.has(*cache_id)) {
        return fail_invalid("resident checkpoint is unavailable");
    }
    if (const auto cell_bytes = table_.resident_cell_of(*cache_id); cell_bytes.has_value()) {
        return cell_bytes->as_size();
    }
    if (const auto bytes = table_.checkpoint_bytes_of(*cache_id); bytes.has_value()) {
        return bytes->size();
    }
    return std::size_t{0};
}

std::expected<std::size_t, StateFailure> ResidentPrefixCache::export_resident_recurrent_state_into(
    llama_context* ctx, std::int32_t cache_seq_id, std::span<std::byte> output) noexcept {
    auto cache_id = validate_resident_context_and_seq(ctx, lane_count_, cache_seq_id);
    if (!cache_id) {
        return std::unexpected(std::move(cache_id).error());
    }
    if (!table_.has(*cache_id)) {
        return fail_invalid("resident checkpoint is unavailable");
    }
    if (const auto cell_bytes = table_.resident_cell_of(*cache_id); cell_bytes.has_value()) {
        const std::size_t needed = cell_bytes->as_size();
        if (needed == 0U) {
            return std::size_t{0};
        }
        if (output.size() < needed) {
            return fail_with(StateErrorCode::BufferTooSmall,
                             "recurrent output buffer is too small");
        }
        llama_synchronize(ctx);
        std::array<char, kNativeErrorCap> err_buf{};
        std::size_t written = 0;
        const enum llama_state_status st =
            llama_recurrent_seq_get_data(ctx, cache_seq_id, output.data(), output.size(), &written,
                                         err_buf.data(), err_buf.size());
        if (st != LLAMA_STATE_OK) {
            return make_llama_state_failure(st, err_buf,
                                            "failed to export resident recurrent checkpoint");
        }
        return written;
    }
    if (const auto payload = table_.checkpoint_bytes_of(*cache_id); payload.has_value()) {
        if (payload->empty()) {
            return std::size_t{0};
        }
        if (output.size() < payload->size()) {
            return fail_with(StateErrorCode::BufferTooSmall,
                             "recurrent output buffer is too small");
        }
        std::ranges::copy(*payload, output.begin());
        return payload->size();
    }
    return std::size_t{0};
}

std::expected<void, StateFailure>
ResidentPrefixCache::copy_resident_recurrent_range(llama_context* ctx, std::int32_t cache_seq_id,
                                                   std::size_t offset,
                                                   std::span<std::byte> output) noexcept {
    if (output.empty()) {
        return fail_invalid("recurrent destination range is required");
    }
    auto cache_id = validate_resident_context_and_seq(ctx, lane_count_, cache_seq_id);
    if (!cache_id) {
        return std::unexpected(std::move(cache_id).error());
    }
    if (!table_.has(*cache_id)) {
        return fail_invalid("resident checkpoint is unavailable");
    }
    auto total = resident_recurrent_state_size(ctx, cache_seq_id);
    if (!total) {
        return std::unexpected(std::move(total).error());
    }
    if (offset > *total || output.size() > *total - offset) {
        return fail_invalid("recurrent copy exceeds the saved prefix");
    }
    if (table_.resident_cell_of(*cache_id).has_value()) {
        llama_synchronize(ctx);
        std::array<char, kNativeErrorCap> err_buf{};
        const enum llama_state_status st =
            llama_recurrent_seq_get_range(ctx, cache_seq_id, offset, output.data(), output.size(),
                                          err_buf.data(), err_buf.size());
        if (st != LLAMA_STATE_OK) {
            return make_llama_state_failure(st, err_buf, "failed to copy resident recurrent range");
        }
        return {};
    }
    if (const auto payload = table_.checkpoint_bytes_of(*cache_id); payload.has_value()) {
        const auto view = payload->subspan(offset, output.size());
        std::ranges::copy(view, output.begin());
        return {};
    }
    return fail_invalid("resident checkpoint is unavailable");
}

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
    // NOLINTNEXTLINE(skippy-no-raw-pointer): borrowed llama_context handle owned by StagedModel
    const llama_context* const ctx = model.is_open() ? model.llama_context() : nullptr;
    const auto caps = context_memory_cache_capabilities(ctx);
    return caps.has_value() ? caps->raw_bits() : 0U;
}

std::uint32_t kv_pool_cells(const StagedModel& model) noexcept {
    // NOLINTNEXTLINE(skippy-no-raw-pointer): borrowed llama_context handle owned by StagedModel
    const llama_context* const ctx = model.is_open() ? model.llama_context() : nullptr;
    return context_kv_pool_cells(ctx);
}

std::uint32_t checkpoint_parts(const StagedModel& model) noexcept {
    // NOLINTNEXTLINE(skippy-no-raw-pointer): borrowed llama_context handle owned by StagedModel
    const llama_context* const ctx = model.is_open() ? model.llama_context() : nullptr;
    const auto parts = context_checkpoint_parts(ctx);
    return parts.has_value() ? parts->raw_bits() : 0U;
}

std::expected<std::uint64_t, StateFailure> memory_used_cells(StagedSession& session) noexcept {
    return memory_used_cells_raw(session);
}

} // namespace skippy::llama
