#include "llama/kv_pages.h"

#include "llama-stage.h"
#include "llama/quiesced_context.h"
#include "llama/sized_type.h"
#include "skippy/narrow.h"
#include "state_wire.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <iterator>
#include <limits>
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
constexpr std::size_t kNativeErrorCap = 512;
inline constexpr std::uint64_t kStateWireVersionTag =
    (static_cast<std::uint64_t>(LLAMA_SKIPPY_ABI_VERSION_MAJOR) << 32U) |
    (static_cast<std::uint64_t>(LLAMA_SKIPPY_ABI_VERSION_MINOR) << 16U) |
    static_cast<std::uint64_t>(LLAMA_SKIPPY_ABI_VERSION_PATCH);

[[nodiscard]] StateWireHeader current_state_wire_header() noexcept {
    return StateWireHeader{
        .schema_version = skippy::kStateWireSchemaVersion,
        .abi_tag = skippy::compose_state_wire_abi_tag(kStateWireVersionTag,
                                                      llama_skippy_abi_fingerprint()),
    };
}

[[nodiscard]] constexpr StateErrorCode map_llama_state_status_code(int status) noexcept {
    switch (status) {
    case LLAMA_STATE_INVALID_ARGUMENT: return StateErrorCode::InvalidArgument;
    case LLAMA_STATE_UNSUPPORTED: return StateErrorCode::Unsupported;
    case LLAMA_STATE_BUFFER_TOO_SMALL: return StateErrorCode::BufferTooSmall;
    case LLAMA_STATE_OK:
    case LLAMA_STATE_RUNTIME_ERROR:
    default: return StateErrorCode::RuntimeError;
    }
}

[[nodiscard]] constexpr StateErrorCode
map_llama_state_status(enum llama_state_status status) noexcept {
    return map_llama_state_status_code(status);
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

[[nodiscard]] std::unexpected<StateFailure>
make_staged_failure(const StagedFailure& failure) noexcept {
    return fail_with(map_llama_state_status_code(failure.status), failure.message);
}

[[nodiscard]] std::unexpected<StateFailure>
make_llama_state_failure(enum llama_state_status status,
                         const std::array<char, kNativeErrorCap>& buf,
                         std::string_view fallback) noexcept {
    const std::string_view msg = buf[0] != '\0' ? std::string_view{buf.data()} : fallback;
    return fail_with(map_llama_state_status(status), msg);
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

[[nodiscard]] constexpr KvPageComponentSpec
to_component_spec(const llama_kv_page_component_desc& src) noexcept {
    return KvPageComponentSpec{
        .version = src.version,
        .role = src.role,
        .token_range = KvTokenBounds{.start = src.token_start, .count = src.token_count},
        .geometry =
            KvPageGeometry{
                .layer_count = src.layer_count,
                .k_type = src.k_type,
                .v_type = src.v_type,
                .k_row_bytes = src.k_row_bytes,
                .v_row_bytes = src.v_row_bytes,
                .v_element_bytes = src.v_element_bytes,
                .k_idx_row_bytes = src.k_idx_row_bytes,
                .flags = src.flags,
            },
        .payload = PayloadBounds{.offset = src.payload_offset, .bytes = src.payload_bytes},
    };
}

[[nodiscard]] constexpr KvPageDescriptorSpec
to_descriptor_spec(const llama_kv_page_desc& src) noexcept {
    return KvPageDescriptorSpec{
        .version = src.version,
        .layer_range = KvLayerBounds{.start = src.layer_start, .end = src.layer_end},
        .token_range = KvTokenBounds{.start = src.token_start, .count = src.token_count},
        .geometry =
            KvPageGeometry{
                .layer_count = src.layer_count,
                .k_type = src.k_type,
                .v_type = src.v_type,
                .k_row_bytes = src.k_row_bytes,
                .v_row_bytes = src.v_row_bytes,
                .v_element_bytes = src.v_element_bytes,
                .k_idx_row_bytes = src.k_idx_row_bytes,
                .flags = src.flags,
            },
        .payload_bytes = src.payload_bytes,
        .codec = src.codec,
        .component_count = src.component_count,
        .components =
            {
                to_component_spec(src.components[0]),
                to_component_spec(src.components[1]),
            },
    };
}

[[nodiscard]] constexpr std::string_view describe_kv_page_error(KvPageError error) noexcept {
    switch (error) {
    case KvPageError::NegativeLayer:
    case KvPageError::InvalidLayerRange: return "KV page layer range is invalid";
    case KvPageError::TokenRangeOverflow: return "KV page token range overflows";
    case KvPageError::InvalidCodec: return "unsupported native KV page codec";
    case KvPageError::InvalidComponentVersion:
    case KvPageError::InvalidComponentRole:
    case KvPageError::InvalidComponentLayout: return "invalid composite ISWA KV page descriptor";
    case KvPageError::PayloadSizeMismatch: return "KV page payload size does not match descriptor";
    case KvPageError::UnsupportedRecordKind: return "unsupported CacheGen record kind";
    case KvPageError::EmptyPayload: return "KV page payload must be non-empty";
    case KvPageError::CheckpointPartsMismatch: return "checkpoint parts do not match stage";
    case KvPageError::SessionNotFresh:
        return "composite ISWA KV page import requires a fresh session";
    case KvPageError::CheckpointPositionMismatch:
        return "checkpoint KV page end mismatches position";
    case KvPageError::MissingTokens: return "checkpoint tokens mismatch";
    }
    return "invalid KV page descriptor";
}

[[nodiscard]] std::expected<void, StateFailure>
validate_state_range(StateRangeSpec range) noexcept {
    if (const auto layers =
            KvLayerRange::make(KvLayerBounds{.start = range.layer_start, .end = range.layer_end});
        !layers.has_value()) {
        return fail_with(StateErrorCode::InvalidArgument, describe_kv_page_error(layers.error()));
    }
    return {};
}

[[nodiscard]] std::expected<void, StateFailure>
validate_kv_query(const KvPageQuerySpec& query) noexcept {
    if (const auto layers = KvLayerRange::make(
            KvLayerBounds{.start = query.layers.layer_start, .end = query.layers.layer_end});
        !layers.has_value()) {
        return fail_with(StateErrorCode::InvalidArgument, describe_kv_page_error(layers.error()));
    }
    if (const auto tokens = KvTokenRange::make(
            KvTokenBounds{.start = query.token_start, .count = query.token_count});
        !tokens.has_value()) {
        return fail_with(StateErrorCode::InvalidArgument, describe_kv_page_error(tokens.error()));
    }
    return {};
}

[[nodiscard]] std::expected<void, StateFailure>
validate_iswa_import_descriptor(const llama_kv_page_desc& desc, std::size_t payload_bytes,
                                SessionPosition session_position,
                                bool check_payload_bytes) noexcept {
    if (session_position != SessionPosition::zero()) {
        return fail_with(StateErrorCode::InvalidArgument,
                         "composite ISWA KV page import requires a fresh session");
    }
    const auto parsed = KvPageDescriptor::make(to_descriptor_spec(desc));
    if (!parsed.has_value()) {
        return fail_with(StateErrorCode::InvalidArgument, describe_kv_page_error(parsed.error()));
    }
    const std::size_t expected_bytes =
        check_payload_bytes ? payload_bytes : static_cast<std::size_t>(desc.payload_bytes);
    if (const auto valid = parsed->validate_composite(expected_bytes); !valid.has_value()) {
        return fail_with(StateErrorCode::InvalidArgument, describe_kv_page_error(valid.error()));
    }
    return {};
}

[[nodiscard]] std::expected<void, StateFailure>
validate_single_import_descriptor(const llama_kv_page_desc& desc, std::size_t payload_bytes,
                                  bool check_payload_bytes) noexcept {
    const auto parsed = KvPageDescriptor::make(to_descriptor_spec(desc));
    if (!parsed.has_value()) {
        return fail_with(StateErrorCode::InvalidArgument, describe_kv_page_error(parsed.error()));
    }
    if (check_payload_bytes) {
        if (const auto valid = parsed->validate_single(payload_bytes); !valid.has_value()) {
            return fail_with(StateErrorCode::InvalidArgument,
                             describe_kv_page_error(valid.error()));
        }
    }
    return {};
}

[[nodiscard]] std::expected<void, StateFailure>
validate_legacy_import_descriptor(const llama_kv_page_desc& desc, std::size_t payload_bytes,
                                  bool check_payload_bytes) noexcept {
    if (const auto layers =
            KvLayerRange::make(KvLayerBounds{.start = desc.layer_start, .end = desc.layer_end});
        !layers.has_value()) {
        return fail_with(StateErrorCode::InvalidArgument, describe_kv_page_error(layers.error()));
    }
    if (const auto tokens =
            KvTokenRange::make(KvTokenBounds{.start = desc.token_start, .count = desc.token_count});
        !tokens.has_value()) {
        return fail_with(StateErrorCode::InvalidArgument, describe_kv_page_error(tokens.error()));
    }
    if (check_payload_bytes && desc.payload_bytes != static_cast<std::uint64_t>(payload_bytes)) {
        return fail_with(StateErrorCode::InvalidArgument,
                         "KV page payload size does not match descriptor");
    }
    return {};
}

[[nodiscard]] std::expected<void, StateFailure>
validate_descriptor_ggml_types(const llama_kv_page_desc& desc) noexcept {
    const auto valid_pair = [](std::uint32_t k_type, std::uint32_t v_type) noexcept -> bool {
        return SizedGgmlType::parse(k_type).has_value() && SizedGgmlType::parse(v_type).has_value();
    };
    if (desc.codec == LLAMA_KV_PAGE_CODEC_ISWA_COMPOSITE_V1) {
        if (!valid_pair(desc.components[0].k_type, desc.components[0].v_type) ||
            !valid_pair(desc.components[1].k_type, desc.components[1].v_type)) {
            return fail_with(StateErrorCode::InvalidArgument,
                             "unsupported or out-of-range KV page component ggml type");
        }
        return {};
    }
    if (!valid_pair(desc.k_type, desc.v_type)) {
        return fail_with(StateErrorCode::InvalidArgument,
                         "unsupported or out-of-range KV page ggml type");
    }
    return {};
}

[[nodiscard]] std::expected<void, StateFailure>
validate_import_descriptor(const llama_kv_page_desc& desc, std::size_t payload_bytes,
                           SessionPosition session_position, bool check_payload_bytes) noexcept {
    if (auto types = validate_descriptor_ggml_types(desc); !types) {
        return types;
    }
    if (desc.codec == LLAMA_KV_PAGE_CODEC_ISWA_COMPOSITE_V1) {
        return validate_iswa_import_descriptor(desc, payload_bytes, session_position,
                                               check_payload_bytes);
    }
    if (desc.codec == LLAMA_KV_PAGE_CODEC_SINGLE_V1 && desc.version == 1U) {
        return validate_single_import_descriptor(desc, payload_bytes, check_payload_bytes);
    }
    if (desc.codec == 0U) {
        return validate_legacy_import_descriptor(desc, payload_bytes, check_payload_bytes);
    }
    return fail_with(StateErrorCode::InvalidArgument, "unsupported native KV page codec");
}

[[nodiscard]] std::expected<void, StateFailure>
validate_cachegen_records(const llama_kv_page_desc& desc,
                          std::span<const llama_cachegen_record_v1> records) {
    if (records.empty()) {
        return fail_with(StateErrorCode::InvalidArgument, "CacheGen records are required");
    }
    std::vector<CacheGenRecordLayout> layouts;
    layouts.reserve(records.size());
    std::expected<void, StateFailure> validation{};
    (void)std::ranges::all_of(records, [&](const llama_cachegen_record_v1& rec) {
        const auto kind = parse_cachegen_record_kind(rec.kind);
        if (!kind.has_value()) {
            validation =
                fail_with(StateErrorCode::InvalidArgument, describe_kv_page_error(kind.error()));
            return false;
        }
        const auto range =
            KvTokenRange::make(KvTokenBounds{.start = rec.token_start, .count = rec.token_count});
        if (!range.has_value()) {
            validation =
                fail_with(StateErrorCode::InvalidArgument, describe_kv_page_error(range.error()));
            return false;
        }
        const std::span<const std::byte> payload =
            rec.payload != nullptr && rec.payload_bytes > 0
                ? std::as_bytes(std::span<const std::uint8_t>{
                      static_cast<const std::uint8_t*>(rec.payload), rec.payload_bytes})
                : std::span<const std::byte>{};
        const CacheGenRecordLayout layout{
            .abi_version = rec.abi_version,
            .kind = *kind,
            .element_bytes = rec.element_bytes,
            .output_offset = rec.output_offset,
            .decoded_bytes = rec.decoded_bytes,
            .range = *range,
            .total_tokens = rec.total_tokens,
            .payload = payload,
        };
        if (const auto valid = validate_cachegen_record(layout); !valid.has_value()) {
            validation =
                fail_with(StateErrorCode::InvalidArgument, describe_kv_page_error(valid.error()));
            return false;
        }
        layouts.push_back(layout);
        return true;
    });
    if (!validation.has_value()) {
        return validation;
    }
    if (desc.codec == LLAMA_KV_PAGE_CODEC_ISWA_COMPOSITE_V1) {
        if (const auto split = split_iswa_records(layouts, desc.components[1].payload_offset);
            !split.has_value()) {
            return fail_with(StateErrorCode::InvalidArgument,
                             "CacheGen records do not cover both ISWA components");
        }
    }
    return {};
}

// NOLINTBEGIN(skippy-no-raw-pointer): borrowed non-owning llama_context handle at ABI boundary

[[nodiscard]] std::expected<llama_state_seq_flags, StateFailure>
resolve_state_flags(const llama_context* ctx, bool full_state) noexcept {
    if (ctx == nullptr) {
        return fail_with(StateErrorCode::InvalidArgument, "llama context is required");
    }
    if (full_state || llama_memory_has_recurrent(ctx)) {
        return LLAMA_STATE_SEQ_FLAGS_NONE;
    }
    return LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY;
}

[[nodiscard]] std::expected<std::uint32_t, StateFailure>
imported_sequence_position(const llama_context* ctx, llama_seq_id seq_id,
                           bool partial_only) noexcept {
    const bool has_recurrent = llama_memory_has_recurrent(ctx);
    const llama_pos attn_max = llama_attention_seq_pos_max(ctx, seq_id);
    const llama_pos recr_max = llama_recurrent_seq_pos_max(ctx, seq_id);
    llama_pos max_pos = -1;
    if (has_recurrent) {
        if (partial_only) {
            max_pos = recr_max;
        } else if (attn_max >= 0 && recr_max >= 0) {
            max_pos = std::min(attn_max, recr_max);
        } else {
            max_pos = std::max(attn_max, recr_max);
        }
    } else {
        max_pos = attn_max;
    }
    if (max_pos < 0) {
        return std::uint32_t{0};
    }
    if (max_pos >= std::numeric_limits<std::int32_t>::max()) {
        return fail_with(StateErrorCode::RuntimeError,
                         "imported state position exceeds the supported range");
    }
    return static_cast<std::uint32_t>(max_pos) + 1U; // bounded by: 0 <= max_pos < INT32_MAX
}

[[nodiscard]] constexpr std::int32_t
updated_position_after_import(SessionPosition current_pos, std::uint32_t imported_pos) noexcept {
    constexpr auto kMaxI32 = static_cast<std::uint32_t>(std::numeric_limits<std::int32_t>::max());
    const std::size_t clamped = std::min(imported_pos, kMaxI32);
    const std::size_t next = std::max(current_pos.as_size(), clamped);
    return static_cast<std::int32_t>(next); // bounded by: <= INT32_MAX
}

[[nodiscard]] constexpr std::int32_t
updated_position_after_kv_import(SessionPosition current_pos, KvTokenBounds bounds) noexcept {
    constexpr auto kMaxI32 = static_cast<std::uint64_t>(std::numeric_limits<std::int32_t>::max());
    const std::uint64_t end = bounds.start <= kMaxI32
                                  ? bounds.start + std::min(bounds.count, kMaxI32 - bounds.start)
                                  : kMaxI32;
    const auto imported = static_cast<std::size_t>(end); // bounded by: end <= INT32_MAX
    const std::size_t next = std::max(current_pos.as_size(), imported);
    return static_cast<std::int32_t>(next); // bounded by: <= INT32_MAX
}

[[nodiscard]] std::expected<void, StateFailure>
update_session_position(StagedSession& session, std::int32_t next_pos) noexcept {
    if (const auto res = session.set_position(next_pos); !res) {
        return make_staged_failure(res.error());
    }
    return {};
}

[[nodiscard]] std::expected<std::pair<llama_context*, SequenceId>, StateFailure>
session_context_and_seq(StagedSession& session) noexcept {
    if (!session.is_open()) {
        return fail_with(StateErrorCode::InvalidArgument, "an active session is required");
    }
    llama_context* const ctx = session.llama_context();
    const std::int32_t seq_id = session.sequence_id();
    if (ctx == nullptr || seq_id < 0) {
        return fail_with(StateErrorCode::InvalidArgument, "an active session context is required");
    }
    return std::pair<llama_context*, SequenceId>{ctx, SequenceId{seq_id}};
}

[[nodiscard]] std::expected<std::vector<std::byte>, StateFailure>
export_state_raw(StagedSession& session, StateRangeSpec range, bool full_state) noexcept {
    auto target = session_context_and_seq(session);
    if (!target) return std::unexpected(std::move(target).error());
    return borrowed_export_state(target->first, target->second, range, full_state);
}

[[nodiscard]] std::expected<void, StateFailure> import_state_raw(StagedSession& session,
                                                                 StateRangeSpec range,
                                                                 std::span<const std::byte> payload,
                                                                 bool full_state) noexcept {
    auto target = session_context_and_seq(session);
    if (!target) return std::unexpected(std::move(target).error());
    const auto current_pos = SessionPosition::make(session.position());
    if (!current_pos.has_value()) {
        return fail_with(StateErrorCode::InvalidArgument, "an active session is required");
    }
    auto imported_pos =
        borrowed_import_state(target->first, target->second, range, payload, full_state);
    if (!imported_pos) return std::unexpected(std::move(imported_pos).error());
    return update_session_position(session,
                                   updated_position_after_import(*current_pos, *imported_pos));
}

[[nodiscard]] std::expected<std::vector<std::byte>, StateFailure>
export_recurrent_state_raw(StagedSession& session) noexcept {
    auto target = session_context_and_seq(session);
    if (!target) return std::unexpected(std::move(target).error());
    return borrowed_export_recurrent_state(target->first, target->second);
}

void reset_session_position_best_effort(StagedSession& session) noexcept {
    if (!session.set_position(0).has_value()) {
        // Best-effort cleanup on invalid state; caller returns original error.
    }
}

void reset_session_best_effort(StagedSession& session) noexcept {
    if (!session.reset().has_value()) {
        // Best-effort cleanup on import failure; caller returns original error.
    }
}

[[nodiscard]] std::expected<void, StateFailure>
import_recurrent_state_raw(StagedSession& session, std::span<const std::byte> payload) noexcept {
    auto target = session_context_and_seq(session);
    if (!target) return std::unexpected(std::move(target).error());
    auto res = borrowed_import_recurrent_state(target->first, target->second, payload);
    if (!res) {
        if (res.error().code == StateErrorCode::InvalidArgument) {
            reset_session_position_best_effort(session);
        }
        return std::unexpected(std::move(res).error());
    }
    return {};
}

[[nodiscard]] std::expected<KvPageExport, StateFailure>
export_kv_page_raw(StagedSession& session, const KvPageQuerySpec& query) noexcept {
    auto target = session_context_and_seq(session);
    if (!target) return std::unexpected(std::move(target).error());
    auto layout = borrowed_kv_page_layout(target->first, target->second, query);
    if (!layout) return std::unexpected(std::move(layout).error());
    const auto needed = skippy::narrow<std::size_t>(layout->payload_bytes);
    if (!needed.has_value()) {
        return fail_with(StateErrorCode::InvalidArgument, "KV page payload size exceeds size_t");
    }
    try {
        KvPageExport out{};
        out.desc = *layout;
        if (*needed == 0U) {
            return out;
        }
        out.payload.resize(*needed);
        auto written = borrowed_export_kv_page_into(target->first, target->second, query, out.desc,
                                                    out.payload);
        if (!written) return std::unexpected(std::move(written).error());
        out.payload.resize(std::min(*written, out.payload.size()));
        return out;
    } catch (const std::bad_alloc&) {
        return std::unexpected(StateFailure{.code = StateErrorCode::OutOfMemory, .message = {}});
    } catch (...) {
        return std::unexpected(StateFailure{.code = StateErrorCode::RuntimeError, .message = {}});
    }
}

[[nodiscard]] std::expected<void, StateFailure>
import_kv_page_raw(StagedSession& session, const llama_kv_page_desc& desc,
                   std::span<const std::byte> payload) noexcept {
    auto target = session_context_and_seq(session);
    if (!target) return std::unexpected(std::move(target).error());
    const auto session_pos = SessionPosition::make(session.position());
    if (!session_pos.has_value()) {
        return fail_with(StateErrorCode::InvalidArgument, "session position is invalid");
    }
    auto res = borrowed_import_kv_page(target->first, target->second, *session_pos, desc, payload);
    if (!res) return std::unexpected(std::move(res).error());
    return update_session_position(
        session,
        updated_position_after_kv_import(
            *session_pos, KvTokenBounds{.start = desc.token_start, .count = desc.token_count}));
}

[[nodiscard]] std::expected<void, StateFailure>
import_cachegen_kv_page_raw(StagedSession& session, const llama_kv_page_desc& desc,
                            std::span<const llama_cachegen_record_v1> records) noexcept {
    auto target = session_context_and_seq(session);
    if (!target) return std::unexpected(std::move(target).error());
    const auto session_pos = SessionPosition::make(session.position());
    if (!session_pos.has_value()) {
        return fail_with(StateErrorCode::InvalidArgument, "session position is invalid");
    }
    auto res = borrowed_import_cachegen_kv_page(target->first, target->second, *session_pos, desc,
                                                records);
    if (!res) return std::unexpected(std::move(res).error());
    return update_session_position(
        session,
        updated_position_after_kv_import(
            *session_pos, KvTokenBounds{.start = desc.token_start, .count = desc.token_count}));
}

[[nodiscard]] constexpr std::string_view describe_checkpoint_parts(bool has_page,
                                                                   bool has_recurrent) noexcept {
    if (has_page && has_recurrent) {
        return "KV page + recurrent state";
    }
    if (has_page) {
        return "KV page";
    }
    if (has_recurrent) {
        return "recurrent state";
    }
    return "none";
}

[[nodiscard]] std::expected<void, StateFailure>
import_checkpoint_raw(StagedSession& session, const CheckpointImportSpec& spec) noexcept {
    auto target = session_context_and_seq(session);
    if (!target) {
        return std::unexpected(std::move(target).error());
    }
    const auto session_pos = SessionPosition::make(session.position());
    if (!session_pos.has_value()) {
        return fail_with(StateErrorCode::InvalidArgument, "an active session is required");
    }
    if (!spec.tokens.empty() && spec.tokens.size() != spec.token_count) {
        return fail_with(StateErrorCode::InvalidArgument,
                         "checkpoint token history length must match token_count when provided");
    }
    const BorrowedCheckpointImportSpec borrowed_spec{
        .page = spec.page,
        .page_payload = spec.page_payload,
        .recurrent_state = spec.recurrent_state,
        .token_count = spec.token_count,
    };
    auto imported =
        borrowed_import_checkpoint(target->first, target->second, *session_pos, borrowed_spec);
    if (!imported) {
        if (*session_pos == SessionPosition::zero()) {
            reset_session_best_effort(session);
        }
        return std::unexpected(std::move(imported).error());
    }
    const auto token_count_i32 = skippy::narrow<std::int32_t>(spec.token_count);
    if (!token_count_i32.has_value()) {
        reset_session_best_effort(session);
        return fail_with(StateErrorCode::InvalidArgument,
                         "checkpoint token_count exceeds supported range");
    }
    if (auto pos_res = update_session_position(session, *token_count_i32); !pos_res) {
        reset_session_best_effort(session);
        return std::unexpected(std::move(pos_res).error());
    }
    if (!spec.tokens.empty()) {
        try {
            const TokenScratch native_tokens{spec.tokens};
            if (const auto hist = session.restore_token_history(native_tokens.view()); !hist) {
                reset_session_best_effort(session);
                return make_staged_failure(hist.error());
            }
        } catch (const std::bad_alloc&) {
            reset_session_best_effort(session);
            return std::unexpected(
                StateFailure{.code = StateErrorCode::OutOfMemory, .message = {}});
        } catch (...) {
            reset_session_best_effort(session);
            return std::unexpected(
                StateFailure{.code = StateErrorCode::RuntimeError, .message = {}});
        }
    }
    return {};
}

// NOLINTEND(skippy-no-raw-pointer)

} // namespace

std::expected<std::vector<std::byte>, StateFailure> export_state(StagedSession& session,
                                                                 StateRangeSpec range) noexcept {
    return export_state_raw(session, range, false);
}

std::expected<void, StateFailure> import_state(StagedSession& session, StateRangeSpec range,
                                               std::span<const std::byte> payload) noexcept {
    return import_state_raw(session, range, payload, false);
}

std::expected<std::vector<std::byte>, StateFailure>
export_full_state(StagedSession& session, StateRangeSpec range) noexcept {
    return export_state_raw(session, range, true);
}

std::expected<void, StateFailure> import_full_state(StagedSession& session, StateRangeSpec range,
                                                    std::span<const std::byte> payload) noexcept {
    return import_state_raw(session, range, payload, true);
}

std::expected<std::vector<std::byte>, StateFailure>
export_recurrent_state(StagedSession& session) noexcept {
    return export_recurrent_state_raw(session);
}

std::expected<void, StateFailure>
import_recurrent_state(StagedSession& session, std::span<const std::byte> payload) noexcept {
    return import_recurrent_state_raw(session, payload);
}

std::expected<KvPageExport, StateFailure> export_kv_page(StagedSession& session,
                                                         const KvPageQuerySpec& query) noexcept {
    return export_kv_page_raw(session, query);
}

std::expected<std::size_t, StateFailure> export_kv_page_into(StagedSession& session,
                                                             const KvPageQuerySpec& query,
                                                             llama_kv_page_desc& out_desc,
                                                             std::span<std::byte> output) noexcept {
    auto target = session_context_and_seq(session);
    if (!target) return std::unexpected(std::move(target).error());
    return borrowed_export_kv_page_into(target->first, target->second, query, out_desc, output);
}

std::expected<void, StateFailure> import_kv_page(StagedSession& session,
                                                 const llama_kv_page_desc& desc,
                                                 std::span<const std::byte> payload) noexcept {
    return import_kv_page_raw(session, desc, payload);
}

std::expected<void, StateFailure>
import_cachegen_kv_page(StagedSession& session, const llama_kv_page_desc& desc,
                        std::span<const llama_cachegen_record_v1> records) noexcept {
    return import_cachegen_kv_page_raw(session, desc, records);
}

std::expected<void, StateFailure> import_checkpoint(StagedSession& session,
                                                    const CheckpointImportSpec& spec) noexcept {
    return import_checkpoint_raw(session, spec);
}

// NOLINTBEGIN(skippy-no-raw-pointer): borrowed non-owning llama_context handle for external/staged lanes

namespace {

std::expected<std::pair<ValidSequenceId, llama_state_seq_flags>, StateFailure>
validate_borrowed_state_args(llama_context* ctx, SequenceId seq_id, StateRangeSpec range,
                             bool full_state) noexcept {
    if (ctx == nullptr) {
        return fail_with(StateErrorCode::InvalidArgument, "llama context is required");
    }
    const auto valid_seq = skippy::ValidSequenceId::parse(seq_id);
    if (!valid_seq) {
        return fail_with(StateErrorCode::InvalidArgument, "sequence id must be non-negative");
    }
    if (auto valid = validate_state_range(range); !valid) {
        return std::unexpected(std::move(valid).error());
    }
    auto flags = resolve_state_flags(ctx, full_state);
    if (!flags) return std::unexpected(std::move(flags).error());
    return std::pair<ValidSequenceId, llama_state_seq_flags>{*valid_seq, *flags};
}

std::expected<std::size_t, StateFailure>
quiesced_state_size_bytes(const QuiescedContext& quiesced, ValidSequenceId valid_seq,
                          llama_state_seq_flags flags, std::size_t& out_native_bytes) noexcept {
    out_native_bytes = llama_state_seq_get_size_ext(&quiesced.native(), valid_seq.raw(), flags);
    if (out_native_bytes == 0U) {
        return std::size_t{0};
    }
    if (out_native_bytes >
        std::numeric_limits<std::size_t>::max() - skippy::kStateWireHeaderBytes) {
        return fail_with(StateErrorCode::InvalidArgument, "sequence state size overflows");
    }
    return skippy::kStateWireHeaderBytes + out_native_bytes;
}

std::expected<std::size_t, StateFailure>
quiesced_export_state_into(const QuiescedContext& quiesced, ValidSequenceId valid_seq,
                           llama_state_seq_flags flags, std::span<std::byte> output) noexcept {
    std::size_t native_required = 0;
    auto total_required = quiesced_state_size_bytes(quiesced, valid_seq, flags, native_required);
    if (!total_required) return std::unexpected(std::move(total_required).error());
    if (*total_required == 0U) {
        return std::size_t{0};
    }
    if (output.size() < *total_required) {
        return fail_with(StateErrorCode::BufferTooSmall, "state output buffer is too small");
    }
    skippy::encode_state_wire_header(current_state_wire_header(),
                                     output.first<skippy::kStateWireHeaderBytes>());
    const std::size_t written = quiesced_state_seq_get_data(
        quiesced, output.subspan(skippy::kStateWireHeaderBytes), valid_seq, flags);
    if (written != native_required) {
        return fail_with(StateErrorCode::RuntimeError, "failed to export sequence state");
    }
    return skippy::kStateWireHeaderBytes + written;
}

} // namespace

std::expected<std::size_t, StateFailure> borrowed_state_size(llama_context* ctx, SequenceId seq_id,
                                                             StateRangeSpec range,
                                                             bool full_state) noexcept {
    auto validated = validate_borrowed_state_args(ctx, seq_id, range, full_state);
    if (!validated) return std::unexpected(std::move(validated).error());
    const QuiescedContext quiesced = quiesce(*ctx);
    std::size_t native_bytes = 0;
    return quiesced_state_size_bytes(quiesced, validated->first, validated->second, native_bytes);
}

std::expected<std::size_t, StateFailure>
borrowed_export_state_into(llama_context* ctx, SequenceId seq_id, StateRangeSpec range,
                           bool full_state, std::span<std::byte> output) noexcept {
    auto validated = validate_borrowed_state_args(ctx, seq_id, range, full_state);
    if (!validated) return std::unexpected(std::move(validated).error());
    const QuiescedContext quiesced = quiesce(*ctx);
    return quiesced_export_state_into(quiesced, validated->first, validated->second, output);
}

std::expected<std::vector<std::byte>, StateFailure>
borrowed_export_state(llama_context* ctx, SequenceId seq_id, StateRangeSpec range,
                      bool full_state) noexcept {
    auto validated = validate_borrowed_state_args(ctx, seq_id, range, full_state);
    if (!validated) return std::unexpected(std::move(validated).error());
    const QuiescedContext quiesced = quiesce(*ctx);
    std::size_t native_bytes = 0;
    auto required =
        quiesced_state_size_bytes(quiesced, validated->first, validated->second, native_bytes);
    if (!required) return std::unexpected(std::move(required).error());
    if (*required == 0U) {
        return std::vector<std::byte>{};
    }
    try {
        std::vector<std::byte> out(*required);
        auto written =
            quiesced_export_state_into(quiesced, validated->first, validated->second, out);
        if (!written) return std::unexpected(std::move(written).error());
        out.resize(std::min(*written, out.size()));
        return out;
    } catch (const std::bad_alloc&) {
        return std::unexpected(StateFailure{.code = StateErrorCode::OutOfMemory, .message = {}});
    } catch (...) {
        return std::unexpected(StateFailure{.code = StateErrorCode::RuntimeError, .message = {}});
    }
}

std::expected<std::uint32_t, StateFailure>
borrowed_import_state(llama_context* ctx, SequenceId seq_id, StateRangeSpec range,
                      std::span<const std::byte> payload, bool full_state) noexcept {
    if (ctx == nullptr) {
        return fail_with(StateErrorCode::InvalidArgument, "llama context is required");
    }
    const auto valid_seq = skippy::ValidSequenceId::parse(seq_id);
    if (!valid_seq) {
        return fail_with(StateErrorCode::InvalidArgument, "sequence id must be non-negative");
    }
    if (auto valid = validate_state_range(range); !valid) {
        return std::unexpected(std::move(valid).error());
    }
    if (payload.empty()) {
        return fail_with(StateErrorCode::InvalidArgument, "sequence state payload is required");
    }
    const auto raw_payload = skippy::parse_state_wire_payload(payload, current_state_wire_header());
    if (!raw_payload) {
        return fail_with(StateErrorCode::InvalidArgument,
                         skippy::describe_state_wire_error(raw_payload.error()));
    }
    auto flags = resolve_state_flags(ctx, full_state);
    if (!flags) return std::unexpected(std::move(flags).error());
    llama_synchronize(ctx);
    const std::size_t read = llama_state_seq_set_data_ext(
        ctx, reinterpret_cast<const std::uint8_t*>(raw_payload->data()), raw_payload->size(),
        valid_seq->raw(), *flags);
    if (read == 0U || read != raw_payload->size()) {
        return fail_with(StateErrorCode::RuntimeError, "failed to import sequence state");
    }
    llama_synchronize(ctx);
    return imported_sequence_position(ctx, valid_seq->raw(),
                                      *flags == LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY);
}

std::expected<std::size_t, StateFailure> borrowed_recurrent_state_size(llama_context* ctx,
                                                                       SequenceId seq_id) noexcept {
    if (ctx == nullptr) {
        return fail_with(StateErrorCode::InvalidArgument, "llama context is required");
    }
    const std::int32_t raw_seq = std::to_underlying(seq_id);
    if (raw_seq < 0) {
        return fail_with(StateErrorCode::InvalidArgument, "sequence id must be non-negative");
    }
    std::array<char, kNativeErrorCap> err_buf{};
    std::size_t needed = 0;
    const enum llama_state_status status = llama_recurrent_seq_get_data(
        ctx, raw_seq, nullptr, 0, &needed, err_buf.data(), err_buf.size());
    if (status == LLAMA_STATE_OK || status == LLAMA_STATE_BUFFER_TOO_SMALL) {
        return needed;
    }
    return make_llama_state_failure(status, err_buf, "failed to size recurrent state");
}

std::expected<std::size_t, StateFailure>
borrowed_export_recurrent_state_into(llama_context* ctx, SequenceId seq_id,
                                     std::span<std::byte> output) noexcept {
    if (ctx == nullptr) {
        return fail_with(StateErrorCode::InvalidArgument, "llama context is required");
    }
    const std::int32_t raw_seq = std::to_underlying(seq_id);
    if (raw_seq < 0) {
        return fail_with(StateErrorCode::InvalidArgument, "sequence id must be non-negative");
    }
    std::array<char, kNativeErrorCap> err_buf{};
    std::size_t written = 0;
    std::byte dummy{};
    void* const out_ptr =
        output.empty() ? static_cast<void*>(&dummy) : static_cast<void*>(output.data());
    const enum llama_state_status status = llama_recurrent_seq_get_data(
        ctx, raw_seq, out_ptr, output.size(), &written, err_buf.data(), err_buf.size());
    if (status != LLAMA_STATE_OK) {
        return make_llama_state_failure(status, err_buf, "failed to export recurrent state");
    }
    return written;
}

std::expected<std::vector<std::byte>, StateFailure>
borrowed_export_recurrent_state(llama_context* ctx, SequenceId seq_id) noexcept {
    auto needed = borrowed_recurrent_state_size(ctx, seq_id);
    if (!needed) return std::unexpected(std::move(needed).error());
    if (*needed == 0U) {
        return std::vector<std::byte>{};
    }
    try {
        std::vector<std::byte> out(*needed);
        auto written = borrowed_export_recurrent_state_into(ctx, seq_id, out);
        if (!written) return std::unexpected(std::move(written).error());
        out.resize(std::min(*written, out.size()));
        return out;
    } catch (const std::bad_alloc&) {
        return std::unexpected(StateFailure{.code = StateErrorCode::OutOfMemory, .message = {}});
    } catch (...) {
        return std::unexpected(StateFailure{.code = StateErrorCode::RuntimeError, .message = {}});
    }
}

std::expected<void, StateFailure>
borrowed_import_recurrent_state(llama_context* ctx, SequenceId seq_id,
                                std::span<const std::byte> payload) noexcept {
    if (ctx == nullptr) {
        return fail_with(StateErrorCode::InvalidArgument, "llama context is required");
    }
    const std::int32_t raw_seq = std::to_underlying(seq_id);
    if (raw_seq < 0) {
        return fail_with(StateErrorCode::InvalidArgument, "sequence id must be non-negative");
    }
    std::array<char, kNativeErrorCap> err_buf{};
    const enum llama_state_status status =
        llama_recurrent_seq_set_data(ctx, raw_seq, payload.empty() ? nullptr : payload.data(),
                                     payload.size(), err_buf.data(), err_buf.size());
    if (status != LLAMA_STATE_OK) {
        return make_llama_state_failure(status, err_buf, "failed to import recurrent state");
    }
    return {};
}

std::expected<llama_kv_page_desc, StateFailure>
borrowed_kv_page_layout(llama_context* ctx, SequenceId seq_id,
                        const KvPageQuerySpec& query) noexcept {
    if (ctx == nullptr) {
        return fail_with(StateErrorCode::InvalidArgument, "llama context is required");
    }
    const auto valid_seq = skippy::ValidSequenceId::parse(seq_id);
    if (!valid_seq) {
        return fail_with(StateErrorCode::InvalidArgument, "sequence id must be non-negative");
    }
    if (auto valid = validate_kv_query(query); !valid) {
        return std::unexpected(std::move(valid).error());
    }
    llama_kv_page_desc desc{};
    std::size_t needed = 0;
    std::array<char, kNativeErrorCap> err_buf{};
    const QuiescedContext quiesced = quiesce(*ctx);
    const QuiescedKvPageSlice slice{
        .layer_start = query.layers.layer_start,
        .layer_end = query.layers.layer_end,
        .token_start = query.token_start,
        .token_count = query.token_count,
    };
    const enum llama_state_status status =
        quiesced_kv_page_export(quiesced, *valid_seq, slice, desc, {}, needed, err_buf);
    if (status != LLAMA_STATE_OK && status != LLAMA_STATE_BUFFER_TOO_SMALL) {
        return make_llama_state_failure(status, err_buf, "failed to query KV page layout");
    }
    desc.payload_bytes = static_cast<std::uint64_t>(needed);
    return desc;
}

std::expected<std::size_t, StateFailure>
borrowed_export_kv_page_into(llama_context* ctx, SequenceId seq_id, const KvPageQuerySpec& query,
                             llama_kv_page_desc& out_desc, std::span<std::byte> output) noexcept {
    if (ctx == nullptr) {
        return fail_with(StateErrorCode::InvalidArgument, "llama context is required");
    }
    const auto valid_seq = skippy::ValidSequenceId::parse(seq_id);
    if (!valid_seq) {
        return fail_with(StateErrorCode::InvalidArgument, "sequence id must be non-negative");
    }
    if (auto valid = validate_kv_query(query); !valid) {
        return std::unexpected(std::move(valid).error());
    }
    std::size_t written = 0;
    std::array<char, kNativeErrorCap> err_buf{};
    const QuiescedContext quiesced = quiesce(*ctx);
    const QuiescedKvPageSlice slice{
        .layer_start = query.layers.layer_start,
        .layer_end = query.layers.layer_end,
        .token_start = query.token_start,
        .token_count = query.token_count,
    };
    const enum llama_state_status status =
        quiesced_kv_page_export(quiesced, *valid_seq, slice, out_desc, output, written, err_buf);
    if (status != LLAMA_STATE_OK) {
        return make_llama_state_failure(status, err_buf, "failed to export KV page");
    }
    return written;
}

std::expected<std::size_t, StateFailure> borrowed_export_kv_page_component_into(
    llama_context* ctx, SequenceId seq_id, KvPageComponentRole role, const KvPageQuerySpec& query,
    llama_kv_page_desc& out_desc, std::span<std::byte> output) noexcept {
    if (ctx == nullptr) {
        return fail_with(StateErrorCode::InvalidArgument, "llama context is required");
    }
    const auto valid_seq = skippy::ValidSequenceId::parse(seq_id);
    if (!valid_seq) {
        return fail_with(StateErrorCode::InvalidArgument, "sequence id must be non-negative");
    }
    if (role != KvPageComponentRole::Base && role != KvPageComponentRole::Swa) {
        return fail_with(StateErrorCode::InvalidArgument, "invalid KV page component role");
    }
    if (auto valid = validate_kv_query(query); !valid) {
        return std::unexpected(std::move(valid).error());
    }
    if (output.empty()) {
        return fail_with(StateErrorCode::BufferTooSmall, "KV component output buffer is required");
    }
    std::size_t written = 0;
    std::array<char, kNativeErrorCap> err_buf{};
    const QuiescedContext quiesced = quiesce(*ctx);
    const QuiescedKvPageSlice slice{
        .layer_start = query.layers.layer_start,
        .layer_end = query.layers.layer_end,
        .token_start = query.token_start,
        .token_count = query.token_count,
    };
    const auto native_role = role == KvPageComponentRole::Base ? LLAMA_KV_PAGE_COMPONENT_BASE
                                                               : LLAMA_KV_PAGE_COMPONENT_SWA;
    const enum llama_state_status status = quiesced_kv_page_export_component(
        quiesced, *valid_seq, native_role, slice, out_desc, output, written, err_buf);
    if (status != LLAMA_STATE_OK) {
        return make_llama_state_failure(status, err_buf, "failed to export KV page component");
    }
    return written;
}

std::expected<void, StateFailure>
borrowed_import_kv_page(llama_context* ctx, SequenceId seq_id, SessionPosition session_position,
                        const llama_kv_page_desc& desc,
                        std::span<const std::byte> payload) noexcept {
    if (ctx == nullptr) {
        return fail_with(StateErrorCode::InvalidArgument, "llama context is required");
    }
    const std::int32_t raw_seq = std::to_underlying(seq_id);
    if (raw_seq < 0) {
        return fail_with(StateErrorCode::InvalidArgument, "sequence id must be non-negative");
    }
    if (auto valid = validate_import_descriptor(desc, payload.size(), session_position, true);
        !valid) {
        return std::unexpected(std::move(valid).error());
    }
    std::array<char, kNativeErrorCap> err_buf{};
    const enum llama_state_status status =
        llama_kv_page_import(ctx, raw_seq, &desc, payload.empty() ? nullptr : payload.data(),
                             payload.size(), err_buf.data(), err_buf.size());
    if (status != LLAMA_STATE_OK) {
        return make_llama_state_failure(status, err_buf, "failed to import KV page");
    }
    return {};
}

std::expected<void, StateFailure>
borrowed_import_kv_page_chunks(llama_context* ctx, SequenceId seq_id,
                               SessionPosition session_position, const llama_kv_page_desc& desc,
                               std::span<const std::span<const std::byte>> chunks) noexcept {
    if (ctx == nullptr) {
        return fail_with(StateErrorCode::InvalidArgument, "llama context is required");
    }
    const std::int32_t raw_seq = std::to_underlying(seq_id);
    if (raw_seq < 0) {
        return fail_with(StateErrorCode::InvalidArgument, "sequence id must be non-negative");
    }
    if (desc.codec != 0U && desc.codec != LLAMA_KV_PAGE_CODEC_SINGLE_V1) {
        return fail_with(StateErrorCode::Unsupported,
                         "chunked KV import requires a single raw page");
    }
    if (chunks.empty() || chunks.size() > desc.payload_bytes) {
        return fail_with(StateErrorCode::InvalidArgument, "KV page chunks are required");
    }
    std::size_t total_bytes = 0;
    for (const auto chunk : chunks) {
        if (chunk.empty() || chunk.size() > std::numeric_limits<std::size_t>::max() - total_bytes ||
            chunk.size() > desc.payload_bytes - total_bytes) {
            return fail_with(StateErrorCode::InvalidArgument, "invalid KV page chunk");
        }
        total_bytes += chunk.size();
    }
    if (total_bytes != desc.payload_bytes) {
        return fail_with(StateErrorCode::InvalidArgument, "KV chunks do not cover the page");
    }
    if (auto valid = validate_import_descriptor(desc, total_bytes, session_position, true);
        !valid) {
        return std::unexpected(std::move(valid).error());
    }
    try {
        std::vector<llama_kv_page_chunk> native_chunks;
        native_chunks.reserve(chunks.size());
        std::ranges::transform(chunks, std::back_inserter(native_chunks),
                               [](const std::span<const std::byte> chunk) {
                                   return llama_kv_page_chunk{
                                       .data = chunk.data(),
                                       .bytes = chunk.size(),
                                   };
                               });
        std::array<char, kNativeErrorCap> err_buf{};
        const enum llama_state_status status =
            llama_kv_page_import_chunks(ctx, raw_seq, &desc, native_chunks.data(),
                                        native_chunks.size(), err_buf.data(), err_buf.size());
        if (status != LLAMA_STATE_OK) {
            return make_llama_state_failure(status, err_buf, "failed to import KV page chunks");
        }
        return {};
    } catch (const std::bad_alloc&) {
        return std::unexpected(StateFailure{.code = StateErrorCode::OutOfMemory, .message = {}});
    } catch (...) {
        return std::unexpected(StateFailure{.code = StateErrorCode::RuntimeError, .message = {}});
    }
}

std::expected<void, StateFailure>
borrowed_import_cachegen_kv_page(llama_context* ctx, SequenceId seq_id,
                                 SessionPosition session_position, const llama_kv_page_desc& desc,
                                 std::span<const llama_cachegen_record_v1> records) noexcept {
    if (ctx == nullptr) {
        return fail_with(StateErrorCode::InvalidArgument, "llama context is required");
    }
    const std::int32_t raw_seq = std::to_underlying(seq_id);
    if (raw_seq < 0) {
        return fail_with(StateErrorCode::InvalidArgument, "sequence id must be non-negative");
    }
    try {
        if (auto valid = validate_import_descriptor(desc, 0U, session_position, false); !valid) {
            return std::unexpected(std::move(valid).error());
        }
        if (auto rec_valid = validate_cachegen_records(desc, records); !rec_valid) {
            return std::unexpected(std::move(rec_valid).error());
        }
        std::array<char, kNativeErrorCap> err_buf{};
        const enum llama_state_status status = llama_kv_page_import_cachegen_v1(
            ctx, raw_seq, &desc, records.data(), records.size(), err_buf.data(), err_buf.size());
        if (status != LLAMA_STATE_OK) {
            return make_llama_state_failure(status, err_buf, "failed to import CacheGen KV page");
        }
        return {};
    } catch (const std::bad_alloc&) {
        return std::unexpected(StateFailure{.code = StateErrorCode::OutOfMemory, .message = {}});
    } catch (...) {
        return std::unexpected(StateFailure{.code = StateErrorCode::RuntimeError, .message = {}});
    }
}

[[nodiscard]] std::expected<void, StateFailure>
validate_checkpoint_import_spec(const llama_context* ctx, SessionPosition session_position,
                                const BorrowedCheckpointImportSpec& spec) noexcept {
    if (spec.page != nullptr && spec.page_payload.empty()) {
        return fail_with(StateErrorCode::InvalidArgument,
                         "checkpoint KV page payload must be non-empty");
    }
    if (spec.page == nullptr && !spec.page_payload.empty()) {
        return fail_with(StateErrorCode::InvalidArgument,
                         "a checkpoint KV page descriptor is required for KV page payload");
    }
    auto needed = context_checkpoint_parts(ctx);
    if (!needed) {
        return std::unexpected(std::move(needed).error());
    }
    if (needed->raw_bits() == 0U) {
        return fail_with(StateErrorCode::Unsupported, "only full state checkpoints this stage");
    }
    const bool has_page = spec.page != nullptr;
    const bool has_recurrent = !spec.recurrent_state.empty();
    if (has_page != needed->needs_kv_page() || has_recurrent != needed->needs_recurrent()) {
        try {
            std::string message = "this stage is checkpointed by ";
            message.append(
                describe_checkpoint_parts(needed->needs_kv_page(), needed->needs_recurrent()));
            message.append(", but the checkpoint carries ");
            message.append(describe_checkpoint_parts(has_page, has_recurrent));
            return std::unexpected(StateFailure{
                .code = StateErrorCode::InvalidArgument,
                .message = std::move(message),
            });
        } catch (const std::bad_alloc&) {
            return std::unexpected(
                StateFailure{.code = StateErrorCode::OutOfMemory, .message = {}});
        } catch (...) {
            return std::unexpected(
                StateFailure{.code = StateErrorCode::RuntimeError, .message = {}});
        }
    }
    if (session_position != SessionPosition::zero()) {
        return fail_with(StateErrorCode::InvalidArgument,
                         "a checkpoint is imported into a fresh session");
    }
    if (!skippy::narrow<std::int32_t>(spec.token_count).has_value()) {
        return fail_with(StateErrorCode::InvalidArgument,
                         "checkpoint token_count exceeds supported range");
    }
    if (spec.page != nullptr &&
        (spec.page->token_start > spec.token_count ||
         spec.page->token_count != spec.token_count - spec.page->token_start)) {
        return fail_with(StateErrorCode::InvalidArgument,
                         "the checkpoint's KV page must end at its position");
    }
    return {};
}

std::expected<void, StateFailure>
borrowed_import_checkpoint(llama_context* ctx, SequenceId seq_id, SessionPosition session_position,
                           const BorrowedCheckpointImportSpec& spec) noexcept {
    if (ctx == nullptr) {
        return fail_with(StateErrorCode::InvalidArgument, "llama context is required");
    }
    const auto valid_seq = skippy::ValidSequenceId::parse(seq_id);
    if (!valid_seq) {
        return fail_with(StateErrorCode::InvalidArgument, "sequence id must be non-negative");
    }
    if (auto valid = validate_checkpoint_import_spec(ctx, session_position, spec); !valid) {
        return std::unexpected(std::move(valid).error());
    }

    // Apply attention KV page BEFORE recurrent state because llama_recurrent_seq_set_data
    // asserts attention seq_pos_max matches recurrent seq_pos_max on hybrid models.
    if (spec.page != nullptr) {
        auto page_res =
            borrowed_import_kv_page(ctx, seq_id, session_position, *spec.page, spec.page_payload);
        if (!page_res) {
            (void)quiesced_attention_seq_rm(quiesce(*ctx), skippy::SequenceTarget::one(*valid_seq),
                                            skippy::PositionRange::all());
            return std::unexpected(std::move(page_res).error());
        }
    }
    if (!spec.recurrent_state.empty()) {
        auto rec_res = borrowed_import_recurrent_state(ctx, seq_id, spec.recurrent_state);
        if (!rec_res) {
            const QuiescedContext quiesced = quiesce(*ctx);
            const auto target = skippy::SequenceTarget::one(*valid_seq);
            if (spec.page != nullptr) {
                (void)quiesced_attention_seq_rm(quiesced, target, skippy::PositionRange::all());
            }
            (void)quiesced_recurrent_seq_rm(quiesced, target, skippy::PositionRange::all());
            return std::unexpected(std::move(rec_res).error());
        }
    }
    return {};
}

std::expected<std::vector<std::byte>, StateFailure>
export_llama_sequence_state(llama_context* ctx, llama_seq_id seq_id, bool partial_only) noexcept {
    if (ctx == nullptr) {
        return fail_with(StateErrorCode::InvalidArgument, "llama context is required");
    }
    const auto valid_seq = skippy::ValidSequenceId::parse(seq_id);
    if (!valid_seq) {
        return fail_with(StateErrorCode::InvalidArgument, "sequence id must be non-negative");
    }
    try {
        const QuiescedContext quiesced = quiesce(*ctx);
        const llama_state_seq_flags flags =
            partial_only ? LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY : LLAMA_STATE_SEQ_FLAGS_NONE;
        const std::size_t native_required =
            llama_state_seq_get_size_ext(&quiesced.native(), valid_seq->raw(), flags);
        if (native_required == 0U) {
            return std::vector<std::byte>{};
        }
        if (native_required >
            std::numeric_limits<std::size_t>::max() - skippy::kStateWireHeaderBytes) {
            return fail_with(StateErrorCode::InvalidArgument, "sequence state size overflows");
        }
        std::vector<std::byte> out(skippy::kStateWireHeaderBytes + native_required);
        const std::span<std::byte> out_span{out};
        skippy::encode_state_wire_header(current_state_wire_header(),
                                         out_span.first<skippy::kStateWireHeaderBytes>());
        const std::size_t written = quiesced_state_seq_get_data(
            quiesced, out_span.subspan(skippy::kStateWireHeaderBytes), *valid_seq, flags);
        if (written != native_required) {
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
    const auto valid_seq = skippy::ValidSequenceId::parse(seq_id);
    if (!valid_seq) {
        return fail_with(StateErrorCode::InvalidArgument, "sequence id must be non-negative");
    }
    if (payload.empty()) {
        return fail_with(StateErrorCode::InvalidArgument, "sequence state payload is required");
    }
    const auto raw_payload = skippy::parse_state_wire_payload(payload, current_state_wire_header());
    if (!raw_payload) {
        return fail_with(StateErrorCode::InvalidArgument,
                         skippy::describe_state_wire_error(raw_payload.error()));
    }
    try {
        llama_synchronize(ctx);
        const llama_state_seq_flags flags =
            partial_only ? LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY : LLAMA_STATE_SEQ_FLAGS_NONE;
        const std::size_t read = llama_state_seq_set_data_ext(
            ctx, reinterpret_cast<const std::uint8_t*>(raw_payload->data()), raw_payload->size(),
            valid_seq->raw(), flags);
        if (read == 0U || read != raw_payload->size()) {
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

static_assert(sizeof(llama_kv_page_component_desc) == 80U);
static_assert(offsetof(llama_kv_page_component_desc, token_start) == 8U);
static_assert(offsetof(llama_kv_page_component_desc, payload_offset) == 56U);
static_assert(offsetof(llama_kv_page_component_desc, flags) == 72U);

static_assert(sizeof(llama_kv_page_desc) == 248U);
static_assert(offsetof(llama_kv_page_desc, token_start) == 16U);
static_assert(offsetof(llama_kv_page_desc, payload_bytes) == 64U);
static_assert(offsetof(llama_kv_page_desc, components) == 88U);

static_assert(std::to_underlying(KvPageCodec::SingleV1) == LLAMA_KV_PAGE_CODEC_SINGLE_V1);
static_assert(std::to_underlying(KvPageCodec::IswaCompositeV1) ==
              LLAMA_KV_PAGE_CODEC_ISWA_COMPOSITE_V1);
static_assert(std::to_underlying(KvPageComponentRole::Base) == LLAMA_KV_PAGE_COMPONENT_BASE);
static_assert(std::to_underlying(KvPageComponentRole::Swa) == LLAMA_KV_PAGE_COMPONENT_SWA);
static_assert(std::to_underlying(KvPageFlagBit::VTransposed) == LLAMA_KV_PAGE_FLAG_V_TRANSPOSED);
static_assert(std::to_underlying(KvPageFlagBit::HasKIdx) == LLAMA_KV_PAGE_FLAG_HAS_K_IDX);
static_assert(std::to_underlying(KvPageFlagBit::CanonicalPositions) ==
              LLAMA_KV_PAGE_FLAG_CANONICAL_POSITIONS);
static_assert(std::to_underlying(CacheGenRecordKind::F16) == LLAMA_CACHEGEN_RECORD_F16);
static_assert(std::to_underlying(CacheGenRecordKind::Exact) == LLAMA_CACHEGEN_RECORD_EXACT);
static_assert(std::to_underlying(CacheGenRecordKind::F16Transposed) ==
              LLAMA_CACHEGEN_RECORD_F16_TRANSPOSED);
static_assert(std::to_underlying(CacheGenRecordKind::F32) == LLAMA_CACHEGEN_RECORD_F32);
static_assert(std::to_underlying(CacheGenRecordKind::F32Transposed) ==
              LLAMA_CACHEGEN_RECORD_F32_TRANSPOSED);
static_assert(std::to_underlying(CacheGenRecordKind::Q8_0) == LLAMA_CACHEGEN_RECORD_Q8_0);
static_assert(std::to_underlying(CacheGenRecordKind::Q4_0) == LLAMA_CACHEGEN_RECORD_Q4_0);
static_assert(LLAMA_CHECKPOINT_PART_KV_PAGE == 1);
static_assert(LLAMA_CHECKPOINT_PART_RECURRENT == 2);

} // namespace skippy::llama
