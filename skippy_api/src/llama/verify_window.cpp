#include "llama/verify_window.h"

#include "llama/logprobs.h"
#include "llama/quiesced_context.h"
#include "llama/signals.h"
#include "skippy/narrow.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <expected>
#include <iterator>
#include <limits>
#include <new>
#include <optional>
#include <ranges>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace skippy::llama {
namespace {

constexpr std::size_t kErrBufBytes = 256;

[[nodiscard]] constexpr StateErrorCode map_state_status_code(int status) noexcept {
    switch (status) {
    case LLAMA_STATE_INVALID_ARGUMENT: return StateErrorCode::InvalidArgument;
    case LLAMA_STATE_UNSUPPORTED: return StateErrorCode::Unsupported;
    case LLAMA_STATE_BUFFER_TOO_SMALL: return StateErrorCode::BufferTooSmall;
    case LLAMA_STATE_OK:
    case LLAMA_STATE_RUNTIME_ERROR:
    default: return StateErrorCode::RuntimeError;
    }
}

[[nodiscard]] constexpr StateErrorCode map_state_status(enum llama_state_status status) noexcept {
    return map_state_status_code(status);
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
    return fail_with(map_state_status_code(failure.status), failure.message);
}

[[nodiscard]] constexpr std::string_view
describe_verify_error(skippy::VerifyWindowError err) noexcept {
    switch (err) {
    case skippy::VerifyWindowError::EmptyWindow: return "verify window must be non-empty";
    case skippy::VerifyWindowError::PositionOverflow:
        return "verify window or trim position exceeds supported range";
    case skippy::VerifyWindowError::DepthExceeded: return "verify checkpoint depth limit exceeded";
    case skippy::VerifyWindowError::CheckpointNotFound: return "verify checkpoint was not found";
    case skippy::VerifyWindowError::MissingSnapshot:
        return "verify checkpoint snapshot state is missing";
    case skippy::VerifyWindowError::RollbackPastStart:
        return "trim target precedes checkpoint start";
    case skippy::VerifyWindowError::TrimPastInPlaceAnchor:
        return "cannot trim to or before the anchor of an active in-place verify window";
    }
    return "verify window operation failed";
}

// NOLINTBEGIN(skippy-no-raw-pointer): borrowed non-owning handles extracted from active StagedSession
struct SessionTarget {
    StagedSession* session = nullptr;
    llama_context* ctx = nullptr;
    const llama_model* model = nullptr;
    SequenceId seq_id{0};
    SessionPosition position{SessionPosition::zero()};
};

[[nodiscard]] std::expected<SessionTarget, StateFailure>
extract_session_target(StagedSession& session) noexcept {
    if (!session.is_open()) {
        return fail_with(StateErrorCode::InvalidArgument, "an active session is required");
    }
    llama_context* const ctx = session.llama_context();
    const llama_model* const model = ctx != nullptr ? llama_get_model(ctx) : nullptr;
    if (ctx == nullptr || model == nullptr) {
        return fail_with(StateErrorCode::InvalidArgument, "session has no active llama context");
    }
    const std::int32_t seq_raw = session.sequence_id();
    const std::int32_t pos_raw = session.position();
    const auto pos = SessionPosition::make(pos_raw);
    if (seq_raw < 0 || !pos.has_value()) {
        return fail_with(StateErrorCode::InvalidArgument,
                         "session sequence id or position is invalid");
    }
    return SessionTarget{
        .session = &session,
        .ctx = ctx,
        .model = model,
        .seq_id = SequenceId{seq_raw},
        .position = *pos,
    };
}

[[nodiscard]] std::expected<void, StateFailure>
sync_native_session_position_and_history(StagedSession& session, SessionPosition target,
                                         std::span<const Token> history) noexcept {
    const auto target_i32 = skippy::narrow<std::int32_t>(target.as_size());
    if (!target_i32.has_value()) {
        return fail_with(StateErrorCode::InvalidArgument, "session position exceeds int32_t range");
    }
    if (const auto pos_res = session.set_position(*target_i32); !pos_res.has_value()) {
        return make_staged_failure(pos_res.error());
    }
    if (target.as_size() == 0U) {
        return {};
    }
    if (history.size() != target.as_size()) {
        return fail_with(StateErrorCode::InvalidArgument,
                         "session history length mismatches target position");
    }
    try {
        std::vector<llama_token> native_tokens;
        native_tokens.reserve(history.size());
        std::ranges::transform(history, std::back_inserter(native_tokens),
                               [](Token tok) noexcept { return static_cast<llama_token>(tok); });
        if (const auto hist_res = session.restore_token_history(native_tokens);
            !hist_res.has_value()) {
            return make_staged_failure(hist_res.error());
        }
        return {};
    } catch (const std::bad_alloc&) {
        return std::unexpected(StateFailure{.code = StateErrorCode::OutOfMemory, .message = {}});
    } catch (...) {
        return fail_with(StateErrorCode::RuntimeError, "failed to sync session history");
    }
}

[[nodiscard]] std::expected<void, StateFailure>
export_recurrent_seq_rolled_back_into(llama_context* ctx, SequenceId seq_id,
                                      std::uint32_t rollback_tokens, llama_pos snapshot_pos,
                                      skippy::VerifyCheckpoint& target) noexcept {
    if (ctx == nullptr || std::to_underlying(seq_id) < 0) {
        return fail_with(StateErrorCode::InvalidArgument,
                         "llama_context and non-negative sequence id are required");
    }
    std::array<char, kErrBufBytes> err_buf{};
    std::size_t needed = 0;
    const enum llama_state_status size_status = llama_recurrent_seq_get_rolled_back_data(
        ctx, std::to_underlying(seq_id), rollback_tokens, snapshot_pos, nullptr, 0U, &needed,
        err_buf.data(), err_buf.size());
    if (size_status != LLAMA_STATE_OK && size_status != LLAMA_STATE_BUFFER_TOO_SMALL) {
        return fail_with(map_state_status(size_status), err_buf.data());
    }
    try {
        const std::span<std::byte> dst = target.resize_state(needed);
        if (needed == 0U) return {};
        std::size_t written = 0;
        err_buf.fill('\0');
        const enum llama_state_status copy_status = llama_recurrent_seq_get_rolled_back_data(
            ctx, std::to_underlying(seq_id), rollback_tokens, snapshot_pos, dst.data(), dst.size(),
            &written, err_buf.data(), err_buf.size());
        if (copy_status != LLAMA_STATE_OK) {
            return fail_with(map_state_status(copy_status), err_buf.data());
        }
        if (written < dst.size()) {
            (void)target.resize_state(written);
        }
        return {};
    } catch (const std::bad_alloc&) {
        return std::unexpected(StateFailure{.code = StateErrorCode::OutOfMemory, .message = {}});
    } catch (...) {
        return fail_with(StateErrorCode::RuntimeError,
                         "failed to export rolled-back recurrent state");
    }
}

[[nodiscard]] std::expected<void, StateFailure>
export_recurrent_seq_into(llama_context* ctx, SequenceId seq_id,
                          skippy::VerifyCheckpoint& target) noexcept {
    if (ctx == nullptr || std::to_underlying(seq_id) < 0) {
        return fail_with(StateErrorCode::InvalidArgument,
                         "llama_context and non-negative sequence id are required");
    }
    const std::size_t needed = llama_recurrent_seq_get_size(ctx, std::to_underlying(seq_id));
    try {
        const std::span<std::byte> dst = target.resize_state(needed);
        if (needed == 0U) return {};
        std::array<char, kErrBufBytes> err_buf{};
        std::size_t written = 0;
        const enum llama_state_status status =
            llama_recurrent_seq_get_data(ctx, std::to_underlying(seq_id), dst.data(), dst.size(),
                                         &written, err_buf.data(), err_buf.size());
        if (status != LLAMA_STATE_OK) {
            return fail_with(map_state_status(status), err_buf.data());
        }
        if (written < dst.size()) {
            (void)target.resize_state(written);
        }
        return {};
    } catch (const std::bad_alloc&) {
        return std::unexpected(StateFailure{.code = StateErrorCode::OutOfMemory, .message = {}});
    } catch (...) {
        return fail_with(StateErrorCode::RuntimeError, "failed to export recurrent state");
    }
}

[[nodiscard]] std::expected<skippy::VerifyCheckpoint, StateFailure>
prepare_settled_inplace_checkpoint(llama_context* ctx, SequenceId seq_id,
                                   VerifyWindowHostState& host) noexcept {
    try {
        const std::optional<skippy::VerifyWindowBounds> ib = host.tracker().inplace_bounds();
        if (!ib.has_value() || ib->token_count() < 2U) {
            return fail_with(StateErrorCode::RuntimeError,
                             "active in-place verify window cannot be settled");
        }
        const auto rollback_u32 = skippy::narrow<std::uint32_t>(ib->token_count() - 1U);
        const auto snapshot_pos = skippy::narrow<llama_pos>(ib->token_start().as_size());
        if (!rollback_u32.has_value() || !snapshot_pos.has_value()) {
            return fail_with(StateErrorCode::InvalidArgument,
                             "in-place verify window bounds exceed native range");
        }
        skippy::VerifyCheckpoint settled = host.tracker().acquire_checkpoint();
        if (const auto exported = export_recurrent_seq_rolled_back_into(ctx, seq_id, *rollback_u32,
                                                                        *snapshot_pos, settled);
            !exported.has_value()) {
            host.tracker().recycle_checkpoint(std::move(settled));
            return std::unexpected(exported.error());
        }
        return settled;
    } catch (const std::bad_alloc&) {
        return std::unexpected(StateFailure{.code = StateErrorCode::OutOfMemory, .message = {}});
    } catch (...) {
        return fail_with(StateErrorCode::RuntimeError,
                         "failed to prepare settled verify checkpoint");
    }
}

[[nodiscard]] skippy::VerifyActivationInput capture_verify_activation(
    const llama_activation_frame_desc* input_desc, std::span<const std::byte> input_payload,
    std::array<std::byte, sizeof(llama_activation_frame_desc)>& desc_storage) noexcept {
    if (input_desc == nullptr) {
        return skippy::VerifyActivationInput{};
    }
    std::memcpy(desc_storage.data(), input_desc, sizeof(llama_activation_frame_desc));
    return skippy::VerifyActivationInput{
        .present = true,
        .desc_bytes = desc_storage,
        .payload = input_payload,
    };
}

[[nodiscard]] std::expected<void, StateFailure>
compute_replay_slice_layout(const llama_activation_frame_desc& src, std::size_t replay_count,
                            llama_activation_frame_desc& dst,
                            std::size_t& total_dst_bytes) noexcept {
    const auto src_tokens = std::size_t{src.token_count};
    std::expected<void, StateFailure> layout_ok{};
    (void)std::ranges::find_if(
        std::views::iota(std::uint32_t{0}, dst.part_count), [&](std::uint32_t p) noexcept {
            const llama_activation_part_desc& in_part = src.parts[p];
            llama_activation_part_desc& out_part = dst.parts[p];
            if (in_part.rank == 0U || in_part.rank > LLAMA_ACTIVATION_MAX_DIMS ||
                in_part.token_axis < 0 ||
                std::cmp_greater_equal(in_part.token_axis, in_part.rank)) {
                layout_ok = fail_with(StateErrorCode::InvalidArgument,
                                      "verify checkpoint activation part rank/axis is invalid");
                return true;
            }
            const auto axis =
                static_cast<std::size_t>(in_part.token_axis); // bounded by: 0 <= token_axis < rank
            const auto inner = skippy::narrow<std::size_t>(in_part.byte_strides[axis]);
            const auto in_bytes = skippy::narrow<std::size_t>(in_part.payload_bytes);
            if (!inner.has_value() || *inner == 0U || !in_bytes.has_value()) {
                layout_ok = fail_with(StateErrorCode::InvalidArgument,
                                      "verify checkpoint activation part stride is invalid");
                return true;
            }
            const auto src_plane = skippy::checked_mul<std::size_t>(*inner, src_tokens);
            const auto dst_plane = skippy::checked_mul<std::size_t>(*inner, replay_count);
            if (!src_plane.has_value() || *src_plane == 0U || (*in_bytes % *src_plane) != 0U ||
                !dst_plane.has_value()) {
                layout_ok = fail_with(StateErrorCode::InvalidArgument,
                                      "verify checkpoint activation part plane geometry mismatch");
                return true;
            }
            const std::size_t outer_count = *in_bytes / *src_plane;
            const auto out_bytes = skippy::checked_mul<std::size_t>(*dst_plane, outer_count);
            const auto next_total =
                out_bytes.has_value()
                    ? skippy::checked_add<std::size_t>(total_dst_bytes, *out_bytes)
                    : std::nullopt;
            const auto replay_i64 = skippy::narrow<std::int64_t>(replay_count);
            if (!out_bytes.has_value() || !next_total.has_value() || !replay_i64.has_value()) {
                layout_ok = fail_with(StateErrorCode::InvalidArgument,
                                      "verify checkpoint activation slice size overflows");
                return true;
            }
            out_part.dimensions[axis] = *replay_i64;
            const auto next_dim =
                static_cast<std::uint32_t>(axis + 1U); // bounded by: axis < rank <= 4
            (void)std::ranges::find_if(
                std::views::iota(next_dim, in_part.rank), [&](std::uint32_t d) noexcept {
                    const auto prev_dim =
                        skippy::narrow<std::uint64_t>(out_part.dimensions[d - 1U]);
                    if (!prev_dim.has_value()) {
                        layout_ok = fail_with(StateErrorCode::InvalidArgument,
                                              "verify checkpoint activation dimension is negative");
                        return true;
                    }
                    out_part.byte_strides[d] = out_part.byte_strides[d - 1U] * *prev_dim;
                    return false;
                });
            if (!layout_ok.has_value()) return true;
            out_part.payload_offset = static_cast<std::uint64_t>(total_dst_bytes);
            out_part.payload_bytes = static_cast<std::uint64_t>(*out_bytes);
            total_dst_bytes = *next_total;
            return false;
        });
    return layout_ok;
}

[[nodiscard]] std::expected<void, StateFailure>
copy_replay_slice_payload(const llama_activation_frame_desc& src,
                          const llama_activation_frame_desc& dst, std::size_t state_offset,
                          std::span<const std::byte> src_payload,
                          std::vector<std::byte>& dst_payload) noexcept {
    const auto src_tokens = std::size_t{src.token_count};
    const auto replay_count = std::size_t{dst.token_count};
    std::expected<void, StateFailure> copy_ok{};
    (void)std::ranges::find_if(
        std::views::iota(std::uint32_t{0}, dst.part_count), [&](std::uint32_t p) noexcept {
            const llama_activation_part_desc& in_part = src.parts[p];
            const llama_activation_part_desc& out_part = dst.parts[p];
            const auto axis_opt = skippy::narrow<std::size_t>(in_part.token_axis);
            if (!axis_opt.has_value()) {
                copy_ok = fail_with(StateErrorCode::InvalidArgument,
                                    "verify checkpoint activation part axis is invalid");
                return true;
            }
            const std::size_t axis = *axis_opt;
            const auto inner = static_cast<std::size_t>(in_part.byte_strides[axis]);
            const std::size_t src_plane = inner * src_tokens;
            const std::size_t dst_plane = inner * replay_count;
            const std::size_t outer_count =
                static_cast<std::size_t>(in_part.payload_bytes) / src_plane;
            const auto base_src = static_cast<std::size_t>(in_part.payload_offset);
            const auto base_dst = static_cast<std::size_t>(out_part.payload_offset);
            const std::size_t offset_bytes = state_offset * inner;
            if (base_src + static_cast<std::size_t>(in_part.payload_bytes) > src_payload.size()) {
                copy_ok = fail_with(StateErrorCode::InvalidArgument,
                                    "verify checkpoint activation payload is truncated");
                return true;
            }
            std::ranges::for_each(
                std::views::iota(std::size_t{0}, outer_count), [&](std::size_t outer) noexcept {
                    const std::size_t s_off = base_src + (outer * src_plane) + offset_bytes;
                    const std::size_t d_off = base_dst + (outer * dst_plane);
                    const auto d_diff = skippy::narrow<std::ptrdiff_t>(d_off);
                    if (!d_diff.has_value()) {
                        copy_ok = fail_with(StateErrorCode::InvalidArgument,
                                            "verify checkpoint replay offset overflows");
                        return;
                    }
                    const auto src_slice = src_payload.subspan(s_off, dst_plane);
                    std::ranges::copy(src_slice, std::next(dst_payload.begin(), *d_diff));
                });
            return !copy_ok.has_value();
        });
    return copy_ok;
}

[[nodiscard]] std::expected<std::optional<llama_activation_frame_desc>, StateFailure>
slice_activation_frame_for_replay(const llama_activation_frame_desc& src, std::size_t state_offset,
                                  std::size_t replay_count, std::span<const std::byte> src_payload,
                                  std::vector<std::byte>& dst_payload) noexcept {
    try {
        if (replay_count == 0U) {
            dst_payload.clear();
            return std::nullopt;
        }
        if (state_offset == 0U && replay_count == std::size_t{src.token_count}) {
            dst_payload.assign(src_payload.begin(), src_payload.end());
            return src;
        }
        const auto replay_u32 = skippy::narrow<std::uint32_t>(replay_count);
        const auto src_tokens = std::size_t{src.token_count};
        if (!replay_u32.has_value() || src.part_count > LLAMA_ACTIVATION_MAX_PARTS ||
            state_offset > src_tokens || replay_count > src_tokens - state_offset) {
            return fail_with(StateErrorCode::InvalidArgument,
                             "verify checkpoint activation slice bounds are invalid");
        }

        llama_activation_frame_desc dst = src;
        dst.token_count = *replay_u32;
        dst.sequence_count = 1U;
        std::size_t total_dst_bytes = 0U;
        if (const auto layout_ok =
                compute_replay_slice_layout(src, replay_count, dst, total_dst_bytes);
            !layout_ok.has_value()) {
            return std::unexpected(layout_ok.error());
        }
        dst.payload_bytes = static_cast<std::uint64_t>(total_dst_bytes);
        dst_payload.resize(total_dst_bytes);

        if (const auto copy_ok =
                copy_replay_slice_payload(src, dst, state_offset, src_payload, dst_payload);
            !copy_ok.has_value()) {
            return std::unexpected(copy_ok.error());
        }
        return dst;
    } catch (const std::bad_alloc&) {
        return std::unexpected(StateFailure{.code = StateErrorCode::OutOfMemory, .message = {}});
    } catch (const std::exception& err) {
        return fail_with(StateErrorCode::RuntimeError, err.what());
    } catch (...) {
        return fail_with(StateErrorCode::RuntimeError,
                         "verify checkpoint activation frame slice failed");
    }
}

class PendingVerifyWindow {
public:
    PendingVerifyWindow(VerifyWindowHostState& host, const skippy::VerifyWindowBounds& bounds,
                        const VerifyFrameRequest& request) noexcept
        : host_(&host), bounds_(bounds), request_(&request) {}

    PendingVerifyWindow(const PendingVerifyWindow&) = delete;
    PendingVerifyWindow& operator=(const PendingVerifyWindow&) = delete;
    PendingVerifyWindow(PendingVerifyWindow&&) = delete;
    PendingVerifyWindow& operator=(PendingVerifyWindow&&) = delete;

    ~PendingVerifyWindow() {
        if (committed_) return;
        if (settled_cp_.has_value()) {
            host_->tracker().recycle_checkpoint(std::move(*settled_cp_));
        }
        if (window_cp_.has_value()) {
            host_->tracker().recycle_checkpoint(std::move(*window_cp_));
        }
    }

    [[nodiscard]] std::expected<void, StateFailure> prepare(const SessionTarget& target) noexcept {
        try {
            if (!llama_memory_needs_verify_checkpoint(target.ctx)) return {};
            const skippy::VerifyRollbackEligibility eligibility =
                inspect_verify_rollback_eligibility(target.ctx);
            const auto plan = host_->tracker().begin_window(target.position, bounds_, eligibility);
            if (!plan.has_value()) {
                return fail_with(StateErrorCode::RuntimeError, describe_verify_error(plan.error()));
            }
            const bool need_settle = plan->settle_inplace_window.has_value();
            const bool need_cp = (plan->mode == skippy::VerifyWindowMode::Checkpointed) &&
                                 (target.position.as_size() > 0U);
            const std::size_t new_slots = (need_settle ? 1U : 0U) + (need_cp ? 1U : 0U);
            if (host_->tracker().active_checkpoint_count() + new_slots >
                skippy::VerifyWindowTracker::kMaxActiveCheckpoints) {
                return fail_with(StateErrorCode::RuntimeError,
                                 describe_verify_error(skippy::VerifyWindowError::DepthExceeded));
            }
            if (need_settle) {
                auto settled =
                    prepare_settled_inplace_checkpoint(target.ctx, target.seq_id, *host_);
                if (!settled.has_value()) {
                    return std::unexpected(std::move(settled).error());
                }
                settled_cp_.emplace(std::move(*settled));
            }
            if (plan->mode == skippy::VerifyWindowMode::InPlace) {
                record_inplace_ = true;
                active_ = true;
                return {};
            }
            if (!need_cp) {
                active_ = true;
                return {};
            }
            skippy::VerifyCheckpoint cp = host_->tracker().acquire_checkpoint();
            const skippy::VerifyActivationInput act_in = capture_verify_activation(
                request_->input_desc, request_->input_payload, desc_storage_);
            cp.record_inputs(bounds_, request_->tokens, act_in);
            if (const auto exported = export_recurrent_seq_into(target.ctx, target.seq_id, cp);
                !exported.has_value()) {
                host_->tracker().recycle_checkpoint(std::move(cp));
                return std::unexpected(exported.error());
            }
            window_cp_.emplace(std::move(cp));
            active_ = true;
            return {};
        } catch (const std::bad_alloc&) {
            return std::unexpected(
                StateFailure{.code = StateErrorCode::OutOfMemory, .message = {}});
        } catch (const std::exception& err) {
            return fail_with(StateErrorCode::RuntimeError, err.what());
        } catch (...) {
            return fail_with(StateErrorCode::RuntimeError,
                             "verify checkpoint preparation failed unexpectedly");
        }
    }

    [[nodiscard]] std::expected<void, StateFailure> commit() noexcept {
        committed_ = true;
        if (!active_) return {};
        try {
            if (settled_cp_.has_value()) {
                skippy::VerifyCheckpoint settled = std::move(*settled_cp_);
                settled_cp_.reset();
                if (const auto pushed =
                        host_->tracker().settle_inplace_to_checkpoint(std::move(settled));
                    !pushed.has_value()) {
                    return fail_with(StateErrorCode::RuntimeError,
                                     describe_verify_error(pushed.error()));
                }
            }
            if (record_inplace_) {
                const skippy::VerifyActivationInput act_in = capture_verify_activation(
                    request_->input_desc, request_->input_payload, desc_storage_);
                host_->tracker().record_inplace(bounds_, request_->tokens, act_in);
                return {};
            }
            if (window_cp_.has_value()) {
                skippy::VerifyCheckpoint cp = std::move(*window_cp_);
                window_cp_.reset();
                if (const auto pushed = host_->tracker().push_checkpoint(std::move(cp));
                    !pushed.has_value()) {
                    return fail_with(StateErrorCode::RuntimeError,
                                     describe_verify_error(pushed.error()));
                }
            }
            return {};
        } catch (const std::bad_alloc&) {
            return std::unexpected(
                StateFailure{.code = StateErrorCode::OutOfMemory, .message = {}});
        } catch (const std::exception& err) {
            return fail_with(StateErrorCode::RuntimeError, err.what());
        } catch (...) {
            return fail_with(StateErrorCode::RuntimeError,
                             "verify checkpoint commit failed unexpectedly");
        }
    }

private:
    // NOLINTBEGIN(skippy-no-raw-pointer): borrowed non-owning host and request references within verify_tokens_frame_sampled
    VerifyWindowHostState* host_;
    skippy::VerifyWindowBounds bounds_;
    const VerifyFrameRequest* request_;
    // NOLINTEND(skippy-no-raw-pointer)
    std::array<std::byte, sizeof(llama_activation_frame_desc)> desc_storage_{};
    std::optional<skippy::VerifyCheckpoint> settled_cp_;
    std::optional<skippy::VerifyCheckpoint> window_cp_;
    bool record_inplace_ = false;
    bool active_ = false;
    bool committed_ = false;
};

[[nodiscard]] std::expected<void, StateFailure>
sync_verify_mtp_inputs(const SessionTarget& target, VerifyWindowHostState& host,
                       const VerifyFrameRequest& request) noexcept {
    if (!request.is_terminal_stage) return {};
    // NOLINTNEXTLINE(skippy-no-raw-pointer): borrowed non-owning companion MTP context
    llama_context* const mtp_ctx = companion_mtp_context(target.ctx);
    if (mtp_ctx == nullptr) return {};

    const MtpTargetHandles handles{
        .target_ctx = target.ctx,
        .mtp_ctx = mtp_ctx,
        .sequence_id = target.seq_id,
        .is_terminal_stage = request.is_terminal_stage,
    };
    auto& mtp_state_opt = host.mtp_state();
    if (!mtp_state_opt.has_value()) {
        const auto mtp_caps = inspect_mtp_capabilities(handles);
        if (mtp_caps.has_value() && mtp_caps->target_hidden_width.has_value()) {
            if (auto state = skippy::MtpPrefixState::make(*mtp_caps->target_hidden_width);
                state.has_value()) {
                mtp_state_opt = std::move(*state);
            }
        }
    }
    if (!mtp_state_opt.has_value()) return {};

    try {
        std::vector<float> mtp_embd_storage;
        if (request.input_desc != nullptr && !request.input_payload.empty()) {
            if (const auto parsed_desc = from_native_activation_frame_desc(*request.input_desc);
                parsed_desc.has_value()) {
                if (const auto embd_bytes = skippy::find_mtp_input_embedding_slice(
                        *parsed_desc, request.input_payload, request.tokens.size());
                    embd_bytes.has_value() && (embd_bytes->size() % sizeof(float)) == 0U) {
                    mtp_embd_storage.resize(embd_bytes->size() / sizeof(float));
                    std::memcpy(mtp_embd_storage.data(), embd_bytes->data(), embd_bytes->size());
                }
            }
        }
        const auto synced = sync_target_inputs(handles,
                                               MtpSyncInput{
                                                   .token_ids = request.tokens,
                                                   .input_embeddings = mtp_embd_storage,
                                                   .token_count = request.tokens.size(),
                                                   .token_start = target.position,
                                               },
                                               *mtp_state_opt, host.mtp_scratch());
        if (!synced.has_value()) {
            return fail_with(StateErrorCode::RuntimeError, synced.error().message);
        }
        return {};
    } catch (const std::bad_alloc&) {
        return std::unexpected(StateFailure{.code = StateErrorCode::OutOfMemory, .message = {}});
    } catch (const std::exception& err) {
        return fail_with(StateErrorCode::RuntimeError, err.what());
    }
}

// NOLINTNEXTLINE(skippy-no-raw-pointer): borrowed non-owning llama_vocab handle
[[nodiscard]] std::expected<Token, StateFailure>
sample_single_verify_row(const SessionTarget& target, const llama_vocab& vocab, std::size_t row,
                         std::span<const Token> full_history, skippy::SessionState& session_state,
                         VerifyWindowHostState& host, const VerifyFrameRequest& request,
                         VerifyFrameOutput& out) {
    const auto row_i32 = skippy::narrow<std::int32_t>(row);
    if (!row_i32.has_value()) {
        return fail_with(StateErrorCode::InvalidArgument, "verify row overflows int32_t");
    }
    Token predicted{0};
    if (request.sampler != nullptr) {
        const std::size_t prefix_len = target.position.as_size() + row + 1U;
        request.sampler->accept_pending(full_history.first(prefix_len));
        const auto sampled =
            request.sampler->sample_ith(vocab, *target.ctx, *row_i32, prefix_len - 1U);
        if (!sampled.has_value()) {
            return fail_with(StateErrorCode::RuntimeError, sampled.error().message);
        }
        predicted = *sampled;
    } else {
        const auto greedy =
            greedy_sample_context(target.model, target.ctx, *row_i32, host.mtp_scratch());
        if (!greedy.has_value()) {
            return fail_with(StateErrorCode::RuntimeError, greedy.error().message);
        }
        predicted = *greedy;
    }
    if (request.top_logprobs.has_value()) {
        const auto lp = compute_context_token_logprobs(target.model, target.ctx, *row_i32,
                                                       predicted, *request.top_logprobs);
        if (!lp.has_value()) {
            return fail_with(StateErrorCode::RuntimeError,
                             "failed to compute verified token logprobs");
        }
        out.sampled_logprobs.push_back(*lp);
        session_state.record_token_logprobs(*lp);
    }
    if (request.record_signal) {
        const auto sig = compute_context_token_signal(target.model, target.ctx, *row_i32);
        if (!sig.has_value()) {
            return fail_with(StateErrorCode::RuntimeError,
                             "failed to compute verified token signal");
        }
        out.last_signal = *sig;
        session_state.record_token_signal(*sig);
    }
    return predicted;
}

void maybe_propose_verify_mtp(const SessionTarget& target, VerifyWindowHostState& host,
                              const VerifyFrameRequest& request, VerifyFrameOutput& out) {
    // NOLINTNEXTLINE(skippy-no-raw-pointer): borrowed non-owning companion MTP context
    llama_context* const mtp_ctx = companion_mtp_context(target.ctx);
    auto& mtp_state_opt = host.mtp_state();
    if (request.max_draft_tokens == 0U || mtp_ctx == nullptr || !mtp_state_opt.has_value() ||
        out.predicted_tokens.empty()) {
        return;
    }
    const std::size_t anchor_row = out.predicted_tokens.size() - 1U;
    const auto verified_end_i32 =
        skippy::narrow<std::int32_t>(target.position.as_size() + anchor_row + 1U);
    if (!verified_end_i32.has_value()) return;
    const auto verified_end = SessionPosition::make(*verified_end_i32);
    if (!verified_end.has_value()) return;
    const MtpTargetHandles handles{
        .target_ctx = target.ctx,
        .mtp_ctx = mtp_ctx,
        .sequence_id = target.seq_id,
        .is_terminal_stage = request.is_terminal_stage,
    };
    const auto draft = propose_after_row(handles,
                                         MtpProposeAfterRowRequest{
                                             .token_start = target.position,
                                             .anchor_row = anchor_row,
                                             .predicted_token = out.predicted_tokens.back(),
                                             .max_draft_tokens = request.max_draft_tokens,
                                             .verified_end = *verified_end,
                                         },
                                         *mtp_state_opt, host.mtp_scratch());
    if (draft.has_value()) {
        out.mtp_draft = *draft;
    }
}

[[nodiscard]] std::expected<void, StateFailure>
sample_and_propose_verify_rows(const SessionTarget& target, VerifyWindowHostState& host,
                               skippy::SessionState& session_state,
                               const VerifyFrameRequest& request, VerifyFrameOutput& out) noexcept {
    if (!request.is_terminal_stage) return {};
    try {
        // NOLINTNEXTLINE(skippy-no-raw-pointer): borrowed non-owning llama_vocab handle from model
        const auto* const vocab = llama_model_get_vocab(target.model);
        if (vocab == nullptr) {
            return fail_with(StateErrorCode::RuntimeError, "model vocabulary is unavailable");
        }
        if (request.sampler != nullptr) {
            request.sampler->mark_verifying();
            request.sampler->mark_row_valid();
        }
        const std::span<const Token> full_history = session_state.token_history();
        out.predicted_tokens.reserve(request.tokens.size());

        std::expected<void, StateFailure> sample_ok{};
        (void)std::ranges::find_if(
            std::views::iota(std::size_t{0}, request.tokens.size()), [&](std::size_t row) {
                const auto predicted = sample_single_verify_row(target, *vocab, row, full_history,
                                                                session_state, host, request, out);
                if (!predicted.has_value()) {
                    sample_ok = std::unexpected(predicted.error());
                    return true;
                }
                out.predicted_tokens.push_back(*predicted);
                return row + 1U < request.tokens.size() && *predicted != request.tokens[row + 1U];
            });
        if (!sample_ok.has_value()) return std::unexpected(std::move(sample_ok).error());

        if (request.sampler != nullptr) {
            request.sampler->clear_verifying();
        }
        maybe_propose_verify_mtp(target, host, request, out);
        return {};
    } catch (const std::bad_alloc&) {
        return std::unexpected(StateFailure{.code = StateErrorCode::OutOfMemory, .message = {}});
    } catch (const std::exception& err) {
        return fail_with(StateErrorCode::RuntimeError, err.what());
    } catch (...) {
        return fail_with(StateErrorCode::RuntimeError, "verify row sampling failed unexpectedly");
    }
}

[[nodiscard]] std::expected<void, StateFailure>
replay_checkpoint_tokens(const SessionTarget& session_target, VerifyWindowHostState& host,
                         const skippy::VerifyCheckpoint& cp, std::span<const Token> replay_tokens,
                         llama_pos state_pos) {
    if (replay_tokens.empty()) return {};
    const auto pos_per_embd = PosPerEmbedding::from_model(session_target.model);
    if (!pos_per_embd.has_value()) {
        return fail_with(StateErrorCode::RuntimeError, "model position dimensions are unavailable");
    }
    if (const auto prep = host.batch_scratch().prepare_single(NativeBatchScratch::SingleBatchSpec{
            .tokens = replay_tokens,
            .positions = {},
            .pos_per_embd = *pos_per_embd,
            .sequence_id = session_target.seq_id,
            .session_n_past = state_pos,
            .request_logits = false,
            .logits_all = false,
        });
        !prep.has_value()) {
        return fail_with(StateErrorCode::RuntimeError, prep.error().message);
    }

    std::optional<llama_activation_frame_desc> replay_frame;
    std::vector<std::byte> replay_payload;
    if (cp.has_activation_input() &&
        cp.input_desc_bytes().size() == sizeof(llama_activation_frame_desc)) {
        llama_activation_frame_desc orig_desc{};
        std::memcpy(&orig_desc, cp.input_desc_bytes().data(), sizeof(orig_desc));
        auto sliced = slice_activation_frame_for_replay(
            orig_desc, cp.state_offset(), replay_tokens.size(), cp.input_payload(), replay_payload);
        if (!sliced.has_value()) return std::unexpected(std::move(sliced).error());
        replay_frame = *sliced;
    }
    const StageDecodeInputs replay_inputs{
        .input_frame = replay_frame.has_value() ? &(*replay_frame) : nullptr,
        .input_payload =
            replay_frame.has_value() && !replay_payload.empty() ? replay_payload.data() : nullptr,
        .mtp_tokens = {},
        .mtp_embeddings = {},
        .glm_dsa_phase_hint = 1,
    };
    if (const auto decoded =
            decode_stage_checked(session_target.ctx, host.batch_scratch().native_batch(),
                                 replay_inputs, replay_tokens.size());
        !decoded.has_value()) {
        return fail_with(StateErrorCode::RuntimeError, decoded.error().message);
    }
    llama_synchronize(session_target.ctx);
    return {};
}

[[nodiscard]] std::expected<void, StateFailure>
restore_verify_checkpoint_and_replay(const SessionTarget& session_target,
                                     VerifyWindowHostState& host, SessionPosition target) noexcept {
    try {
        const auto target_pos = skippy::narrow<llama_pos>(target.as_size());
        if (!target_pos.has_value()) {
            return fail_with(StateErrorCode::InvalidArgument, "trim position overflows llama_pos");
        }
        if (!llama_memory_needs_verify_checkpoint(session_target.ctx)) {
            return borrowed_trim_sequence(session_target.ctx, session_target.seq_id, *target_pos);
        }
        const auto can_trim = host.tracker().can_trim_to(
            skippy::VerifyTrimRequest{.current_pos = session_target.position, .target = target});
        if (!can_trim.has_value()) {
            return fail_with(StateErrorCode::RuntimeError, describe_verify_error(can_trim.error()));
        }
        const auto checkpoint = host.tracker().find_restore_checkpoint(target);
        if (!checkpoint.has_value()) {
            if (const auto trimmed =
                    borrowed_trim_sequence(session_target.ctx, session_target.seq_id, *target_pos);
                !trimmed.has_value()) {
                return trimmed;
            }
            host.tracker().resolve_trim(target);
            return {};
        }

        const skippy::VerifyCheckpoint& cp = checkpoint->get();
        const std::optional<skippy::VerifyWindowBounds> bounds = cp.bounds();
        if (!bounds.has_value()) {
            return fail_with(StateErrorCode::RuntimeError,
                             "verify checkpoint bounds are unavailable");
        }
        const auto replay_tokens = cp.replay_tokens(target);
        if (!replay_tokens.has_value()) {
            return fail_with(StateErrorCode::RuntimeError,
                             describe_verify_error(replay_tokens.error()));
        }
        const std::size_t state_pos_size = bounds->token_start().as_size() + cp.state_offset();
        const auto state_pos = skippy::narrow<llama_pos>(state_pos_size);
        if (!state_pos.has_value()) {
            return fail_with(StateErrorCode::InvalidArgument,
                             "checkpoint restore position overflows llama_pos");
        }
        if (llama_memory_has_attention(session_target.ctx)) {
            if (const auto attn_trimmed = borrowed_trim_attention_sequence(
                    session_target.ctx, session_target.seq_id, *state_pos);
                !attn_trimmed.has_value()) {
                return attn_trimmed;
            }
        }
        if (const auto rec_restored =
                import_recurrent_seq_data(session_target.ctx, session_target.seq_id, cp.state());
            !rec_restored.has_value()) {
            return rec_restored;
        }
        if (const auto replayed =
                replay_checkpoint_tokens(session_target, host, cp, *replay_tokens, *state_pos);
            !replayed.has_value()) {
            return replayed;
        }
        host.tracker().resolve_trim(target);
        return {};
    } catch (const std::bad_alloc&) {
        return std::unexpected(StateFailure{.code = StateErrorCode::OutOfMemory, .message = {}});
    } catch (const std::exception& err) {
        return fail_with(StateErrorCode::RuntimeError, err.what());
    } catch (...) {
        return fail_with(StateErrorCode::RuntimeError,
                         "verify checkpoint restore failed unexpectedly");
    }
}
// NOLINTEND(skippy-no-raw-pointer)

[[nodiscard]] std::expected<skippy::VerifyWindowBounds, StateFailure>
validate_verify_frame_preconditions(const SessionTarget& target,
                                    const VerifyFrameRequest& request) noexcept {
    if (request.tokens.empty()) {
        return fail_with(StateErrorCode::InvalidArgument, "verify tokens must be non-empty");
    }
    if (!skippy::narrow<std::int32_t>(request.tokens.size()).has_value() ||
        !skippy::narrow<std::uint32_t>(request.tokens.size()).has_value()) {
        return fail_with(StateErrorCode::InvalidArgument,
                         "token count exceeds native descriptor range");
    }
    if (request.input_desc != nullptr &&
        request.input_payload.size() < request.input_desc->payload_bytes) {
        return fail_with(StateErrorCode::InvalidArgument,
                         "verify input payload is smaller than input activation descriptor");
    }
    if (request.sampler != nullptr && request.sampler->backend_enabled()) {
        if (const auto retired = request.sampler->retire_from_context(
                *target.ctx, std::to_underlying(target.seq_id));
            !retired.has_value()) {
            return fail_with(StateErrorCode::RuntimeError, retired.error().message);
        }
    }
    const auto bounds = skippy::VerifyWindowBounds::make(skippy::VerifyWindowSpec{
        .token_start = target.position,
        .token_count = request.tokens.size(),
    });
    if (!bounds.has_value()) {
        return fail_with(StateErrorCode::InvalidArgument, describe_verify_error(bounds.error()));
    }
    return *bounds;
}

} // namespace

// NOLINTBEGIN(skippy-no-raw-pointer): borrowed non-owning llama_context handles for verify rollback queries/ops
bool memory_needs_verify_checkpoint(const llama_context* ctx) noexcept {
    return llama_memory_needs_verify_checkpoint(ctx);
}

std::uint32_t verify_window_inplace_capacity(const llama_context* ctx) noexcept {
    return llama_verify_window_inplace_capacity(ctx);
}

skippy::VerifyRollbackEligibility
inspect_verify_rollback_eligibility(const llama_context* ctx) noexcept {
    if (ctx == nullptr) {
        return skippy::VerifyRollbackEligibility{};
    }
    const std::uint32_t inplace_cap = llama_verify_window_inplace_capacity(ctx);
    return skippy::VerifyRollbackEligibility{
        .is_hybrid_iswa = inplace_cap == 0U && llama_memory_needs_verify_checkpoint(ctx),
        .arch_supports_rollback = inplace_cap > 0U,
        .n_rs_seq = inplace_cap,
    };
}

std::expected<std::vector<std::byte>, StateFailure>
export_recurrent_seq_rolled_back_data(llama_context* ctx, SequenceId seq_id,
                                      std::uint32_t rollback_tokens, llama_pos snapshot_pos,
                                      std::vector<std::byte> reusable) noexcept {
    if (ctx == nullptr || std::to_underlying(seq_id) < 0) {
        return fail_with(StateErrorCode::InvalidArgument,
                         "llama_context and non-negative sequence id are required");
    }
    std::array<char, kErrBufBytes> err_buf{};
    std::size_t needed = 0;
    const enum llama_state_status size_status = llama_recurrent_seq_get_rolled_back_data(
        ctx, std::to_underlying(seq_id), rollback_tokens, snapshot_pos, nullptr, 0U, &needed,
        err_buf.data(), err_buf.size());
    if (size_status != LLAMA_STATE_OK && size_status != LLAMA_STATE_BUFFER_TOO_SMALL) {
        return fail_with(map_state_status(size_status), err_buf.data());
    }
    try {
        reusable.resize(needed);
        if (needed == 0U) return reusable;
        std::size_t written = 0;
        err_buf.fill('\0');
        const enum llama_state_status copy_status = llama_recurrent_seq_get_rolled_back_data(
            ctx, std::to_underlying(seq_id), rollback_tokens, snapshot_pos, reusable.data(),
            reusable.size(), &written, err_buf.data(), err_buf.size());
        if (copy_status != LLAMA_STATE_OK) {
            return fail_with(map_state_status(copy_status), err_buf.data());
        }
        reusable.resize(std::min(written, reusable.size()));
        return reusable;
    } catch (const std::bad_alloc&) {
        return std::unexpected(StateFailure{.code = StateErrorCode::OutOfMemory, .message = {}});
    } catch (...) {
        return fail_with(StateErrorCode::RuntimeError,
                         "failed to export rolled-back recurrent state");
    }
}

std::expected<std::vector<std::byte>, StateFailure>
export_recurrent_seq_data(llama_context* ctx, SequenceId seq_id,
                          std::vector<std::byte> reusable) noexcept {
    if (ctx == nullptr || std::to_underlying(seq_id) < 0) {
        return fail_with(StateErrorCode::InvalidArgument,
                         "llama_context and non-negative sequence id are required");
    }
    const std::size_t needed = llama_recurrent_seq_get_size(ctx, std::to_underlying(seq_id));
    try {
        reusable.resize(needed);
        if (needed == 0U) return reusable;
        std::array<char, kErrBufBytes> err_buf{};
        std::size_t written = 0;
        const enum llama_state_status status =
            llama_recurrent_seq_get_data(ctx, std::to_underlying(seq_id), reusable.data(),
                                         reusable.size(), &written, err_buf.data(), err_buf.size());
        if (status != LLAMA_STATE_OK) {
            return fail_with(map_state_status(status), err_buf.data());
        }
        reusable.resize(std::min(written, reusable.size()));
        return reusable;
    } catch (const std::bad_alloc&) {
        return std::unexpected(StateFailure{.code = StateErrorCode::OutOfMemory, .message = {}});
    } catch (...) {
        return fail_with(StateErrorCode::RuntimeError, "failed to export recurrent state");
    }
}

std::expected<void, StateFailure>
import_recurrent_seq_data(llama_context* ctx, SequenceId seq_id,
                          std::span<const std::byte> payload) noexcept {
    if (ctx == nullptr || std::to_underlying(seq_id) < 0 || payload.empty()) {
        return fail_with(StateErrorCode::InvalidArgument,
                         "llama_context, non-negative sequence id, and non-empty payload required");
    }
    std::array<char, kErrBufBytes> err_buf{};
    const enum llama_state_status status =
        llama_recurrent_seq_set_data(ctx, std::to_underlying(seq_id), payload.data(),
                                     payload.size(), err_buf.data(), err_buf.size());
    if (status != LLAMA_STATE_OK) {
        return fail_with(map_state_status(status), err_buf.data());
    }
    return {};
}

std::expected<void, StateFailure> borrowed_trim_sequence(llama_context* ctx, SequenceId seq_id,
                                                         llama_pos pos_start) noexcept {
    if (ctx == nullptr) {
        return fail_with(StateErrorCode::InvalidArgument, "llama context is required");
    }
    const auto valid_seq = skippy::ValidSequenceId::parse(seq_id);
    if (!valid_seq) {
        return fail_with(StateErrorCode::InvalidArgument, "sequence id must be non-negative");
    }
    const auto start_pos = skippy::TokenPosition::parse(pos_start);
    if (!start_pos) {
        return fail_with(StateErrorCode::InvalidArgument, "position start must be non-negative");
    }
    if (llama_get_memory(ctx) == nullptr) {
        return fail_with(StateErrorCode::RuntimeError, "runtime memory is unavailable");
    }
    if (!quiesced_memory_seq_rm(quiesce(*ctx), skippy::SequenceTarget::one(*valid_seq),
                                skippy::PositionRange::from(*start_pos))) {
        return fail_with(StateErrorCode::RuntimeError, "failed to trim llama sequence memory");
    }
    return {};
}

std::expected<void, StateFailure> borrowed_trim_attention_sequence(llama_context* ctx,
                                                                   SequenceId seq_id,
                                                                   llama_pos pos_start) noexcept {
    const auto valid_seq = skippy::ValidSequenceId::parse(seq_id);
    const auto start_pos = skippy::TokenPosition::parse(pos_start);
    if (ctx == nullptr || !valid_seq || !start_pos) {
        return fail_with(
            StateErrorCode::InvalidArgument,
            "llama context, non-negative sequence id, and start position are required");
    }
    if (!quiesced_attention_seq_rm(quiesce(*ctx), skippy::SequenceTarget::one(*valid_seq),
                                   skippy::PositionRange::from(*start_pos))) {
        return fail_with(StateErrorCode::RuntimeError,
                         "failed to trim llama attention sequence memory");
    }
    return {};
}
// NOLINTEND(skippy-no-raw-pointer)

std::expected<void, StateFailure>
settle_verify_before_decode(StagedSession& session, VerifyWindowHostState& host,
                            const skippy::SessionState& session_state) noexcept {
    auto target = extract_session_target(session);
    if (!target.has_value()) return std::unexpected(std::move(target).error());
    if (!llama_memory_needs_verify_checkpoint(target->ctx)) return {};
    if (!host.tracker().should_settle_inplace(session_state.position())) return {};
    auto settled = prepare_settled_inplace_checkpoint(target->ctx, target->seq_id, host);
    if (!settled.has_value()) {
        return std::unexpected(std::move(settled).error());
    }
    if (const auto pushed = host.tracker().settle_inplace_to_checkpoint(std::move(*settled));
        !pushed.has_value()) {
        return fail_with(StateErrorCode::RuntimeError, describe_verify_error(pushed.error()));
    }
    return {};
}

std::expected<std::vector<Token>, StateFailure>
verify_tokens(StagedSession& session, VerifyWindowHostState& host,
              skippy::SessionState& session_state, std::span<const Token> tokens) noexcept {
    VerifyFrameRequest req{};
    req.tokens = tokens;
    auto res = verify_tokens_frame_sampled(session, host, session_state, req);
    if (!res.has_value()) return std::unexpected(std::move(res).error());
    return std::move(res->predicted_tokens);
}

std::expected<VerifyFrameOutput, StateFailure>
verify_tokens_frame_sampled(StagedSession& session, VerifyWindowHostState& host,
                            skippy::SessionState& session_state,
                            const VerifyFrameRequest& request) noexcept {
    try {
        auto target = extract_session_target(session);
        if (!target.has_value()) return std::unexpected(std::move(target).error());
        const auto bounds = validate_verify_frame_preconditions(*target, request);
        if (!bounds.has_value()) return std::unexpected(bounds.error());
        PendingVerifyWindow pending_window{host, *bounds, request};
        if (const auto cp_ok = pending_window.prepare(*target); !cp_ok.has_value()) {
            return std::unexpected(cp_ok.error());
        }

        const auto pos_per_embd = PosPerEmbedding::from_model(target->model);
        if (!pos_per_embd.has_value()) {
            return fail_with(StateErrorCode::RuntimeError,
                             "model position dimensions are unavailable");
        }
        const auto n_past = skippy::narrow<std::int32_t>(target->position.as_size());
        if (!n_past.has_value()) {
            return fail_with(StateErrorCode::InvalidArgument, "session position overflows int32_t");
        }
        if (const auto prep =
                host.batch_scratch().prepare_single(NativeBatchScratch::SingleBatchSpec{
                    .tokens = request.tokens,
                    .positions = {},
                    .pos_per_embd = *pos_per_embd,
                    .sequence_id = target->seq_id,
                    .session_n_past = *n_past,
                    .request_logits = request.is_terminal_stage,
                    .logits_all = request.is_terminal_stage,
                });
            !prep.has_value()) {
            return fail_with(StateErrorCode::RuntimeError, prep.error().message);
        }

        const StageDecodeInputs decode_inputs{
            .input_frame = request.input_desc,
            .input_payload = request.input_payload.empty() ? nullptr : request.input_payload.data(),
            .mtp_tokens = {},
            .mtp_embeddings = {},
            .glm_dsa_phase_hint = 3,
        };
        if (const auto decoded =
                decode_stage_checked(target->ctx, host.batch_scratch().native_batch(),
                                     decode_inputs, request.tokens.size());
            !decoded.has_value()) {
            return fail_with(StateErrorCode::RuntimeError, decoded.error().message);
        }
        llama_synchronize(target->ctx);

        if (const auto committed = pending_window.commit(); !committed.has_value()) {
            return std::unexpected(committed.error());
        }

        if (const auto rec = session_state.record_decoded_tokens(request.tokens);
            !rec.has_value()) {
            return fail_with(StateErrorCode::RuntimeError, "failed to record verified tokens");
        }
        if (const auto sync = sync_native_session_position_and_history(
                *target->session, bounds->token_end(), session_state.token_history());
            !sync.has_value()) {
            return std::unexpected(sync.error());
        }

        VerifyFrameOutput out{};
        if (const auto mtp_ok = sync_verify_mtp_inputs(*target, host, request);
            !mtp_ok.has_value()) {
            return std::unexpected(mtp_ok.error());
        }
        if (const auto sample_ok =
                sample_and_propose_verify_rows(*target, host, session_state, request, out);
            !sample_ok.has_value()) {
            return std::unexpected(sample_ok.error());
        }

        if (request.emit_activation_frame) {
            const auto token_count_u32 = skippy::narrow<std::uint32_t>(request.tokens.size());
            if (!token_count_u32.has_value()) {
                return fail_with(StateErrorCode::InvalidArgument,
                                 "request token count overflows uint32_t");
            }
            const ActivationFrameReadoutSpec export_spec{
                .producer_stage_index = request.producer_stage_index,
                .layer_range = request.stage_range,
                .token_count = *token_count_u32,
                .sequence_count = 1U,
                .frontier_identity = request.output_frontier_identity,
            };
            if (const auto exported = read_context_activation_frame(
                    target->ctx, export_spec, out.output_desc, out.output_payload);
                !exported.has_value()) {
                return fail_with(StateErrorCode::RuntimeError, exported.error().message);
            }
        }

        return out;
    } catch (const std::bad_alloc&) {
        return std::unexpected(StateFailure{.code = StateErrorCode::OutOfMemory, .message = {}});
    } catch (const std::exception& err) {
        return fail_with(StateErrorCode::RuntimeError, err.what());
    } catch (...) {
        return fail_with(StateErrorCode::RuntimeError, "verify frame failed unexpectedly");
    }
}

std::expected<void, StateFailure>
trim_session(StagedSession& session, VerifyWindowHostState& host,
             skippy::SessionState& session_state, SessionPosition target,
             std::optional<std::reference_wrapper<ChatSampler>> sampler) noexcept {
    try {
        auto session_target = extract_session_target(session);
        if (!session_target.has_value()) return std::unexpected(std::move(session_target).error());

        const SessionPosition current_pos = session_target->position;
        if (target > current_pos) {
            return fail_with(StateErrorCode::InvalidArgument,
                             "trim target exceeds current session position");
        }

        if (target < current_pos) {
            if (const auto rewound =
                    restore_verify_checkpoint_and_replay(*session_target, host, target);
                !rewound.has_value()) {
                return std::unexpected(rewound.error());
            }
        } else if (llama_memory_needs_verify_checkpoint(session_target->ctx)) {
            host.tracker().resolve_trim(target);
        }

        if (const auto trimmed_state = session_state.trim(target); !trimmed_state.has_value()) {
            return fail_with(StateErrorCode::InvalidArgument,
                             "failed to trim session state to target");
        }
        if (sampler.has_value() && sampler->get().accepted_count() > target.as_size()) {
            const auto gen_start = sampler->get().generated_start();
            sampler->get().reset(gen_start);
            sampler->get().accept_pending(session_state.token_history());
        }
        if (const auto sync = sync_native_session_position_and_history(
                *session_target->session, target, session_state.token_history());
            !sync.has_value()) {
            return std::unexpected(sync.error());
        }

        // NOLINTNEXTLINE(skippy-no-raw-pointer): borrowed non-owning companion MTP context
        llama_context* const mtp_ctx = companion_mtp_context(session_target->ctx);
        auto& mtp_state_opt = host.mtp_state();
        if (mtp_ctx != nullptr && mtp_state_opt.has_value()) {
            trim_mtp_state(
                MtpTargetHandles{
                    .target_ctx = session_target->ctx,
                    .mtp_ctx = mtp_ctx,
                    .sequence_id = session_target->seq_id,
                    .is_terminal_stage = true,
                },
                target, *mtp_state_opt);
        }
        return {};
    } catch (const std::bad_alloc&) {
        return std::unexpected(StateFailure{.code = StateErrorCode::OutOfMemory, .message = {}});
    } catch (const std::exception& err) {
        return fail_with(StateErrorCode::RuntimeError, err.what());
    } catch (...) {
        return fail_with(StateErrorCode::RuntimeError, "trim session failed unexpectedly");
    }
}

std::expected<void, StateFailure> retire_verify_checkpoint(StagedSession& session,
                                                           VerifyWindowHostState& host,
                                                           VerifyRetireSpec spec) noexcept {
    auto session_target = extract_session_target(session);
    if (!session_target.has_value()) return std::unexpected(std::move(session_target).error());
    if (!llama_memory_needs_verify_checkpoint(session_target->ctx)) {
        return {};
    }
    const auto token_start_i32 = skippy::narrow<std::int32_t>(spec.token_start);
    if (!token_start_i32.has_value()) {
        return fail_with(StateErrorCode::InvalidArgument,
                         "retire verify window bounds exceed supported range");
    }
    const auto token_start = SessionPosition::make(*token_start_i32);
    const auto token_count = skippy::narrow<std::size_t>(spec.token_count);
    if (!token_start.has_value() || !token_count.has_value()) {
        return fail_with(StateErrorCode::InvalidArgument,
                         "retire verify window bounds exceed supported range");
    }
    const auto bounds = skippy::VerifyWindowBounds::make(skippy::VerifyWindowSpec{
        .token_start = *token_start,
        .token_count = *token_count,
    });
    if (!bounds.has_value()) {
        return fail_with(StateErrorCode::InvalidArgument, describe_verify_error(bounds.error()));
    }
    const auto retired = host.tracker().retire_exact(
        *bounds, inspect_verify_rollback_eligibility(session_target->ctx));
    if (!retired.has_value()) {
        return fail_with(StateErrorCode::RuntimeError, describe_verify_error(retired.error()));
    }
    return {};
}

std::expected<VerifyRollbackCounters, StateFailure>
verify_rollback_counts(const StagedSession& session, const VerifyWindowHostState& host) noexcept {
    if (!session.is_open()) {
        return fail_with(StateErrorCode::InvalidArgument, "an active session is required");
    }
    return host.tracker().counters();
}

} // namespace skippy::llama
