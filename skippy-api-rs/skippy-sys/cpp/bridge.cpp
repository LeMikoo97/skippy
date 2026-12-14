#include "skippy-sys/cpp/bridge.h"

#include "logprobs.h"
#include "signals.h"
#include "skippy-sys/src/lib.rs.h"
#include "skippy/narrow.h"

#include <algorithm>
#include <array>
#include <bit>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <expected>
#include <iterator>
#include <memory>
#include <new>
#include <optional>
#include <ranges>
#include <span>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>
#include <vector>

namespace skippy::ffi {

template <typename Status> struct boundary_status;
template <> struct boundary_status<RuntimeStatus> {
    static constexpr auto allocation = RuntimeStatus::AllocationFailed;
    static constexpr auto internal = RuntimeStatus::InternalError;
};
template <> struct boundary_status<WorkloadStatus> {
    static constexpr auto allocation = WorkloadStatus::AllocationFailed;
    static constexpr auto internal = WorkloadStatus::InternalError;
};
// A family probe has no failure status to spell: any failure, allocation
// included, reads as the unknown family.
template <> struct boundary_status<ModelFamily> {
    static constexpr auto allocation = ModelFamily::Unknown;
    static constexpr auto internal = ModelFamily::Unknown;
};
// Out of memory is a code, never text: both arms leave `error` empty.
template <> struct boundary_status<AsrStatus> {
    static constexpr auto allocation = AsrStatus::RuntimeError;
    static constexpr auto internal = AsrStatus::RuntimeError;
};
template <> struct boundary_status<ClefStatus> {
    static constexpr auto allocation = ClefStatus::AllocationFailed;
    static constexpr auto internal = ClefStatus::InternalError;
};
template <> struct boundary_status<NgramStatus> {
    static constexpr auto allocation = NgramStatus::AllocationFailed;
    static constexpr auto internal = NgramStatus::InternalError;
};
template <> struct boundary_status<DeviceStatus> {
    static constexpr auto allocation = DeviceStatus::AllocationFailed;
    static constexpr auto internal = DeviceStatus::InternalError;
};
template <> struct boundary_status<LogprobStatus> {
    static constexpr auto allocation = LogprobStatus::AllocationFailed;
    static constexpr auto internal = LogprobStatus::InternalError;
};
template <> struct boundary_status<SignalStatus> {
    static constexpr auto allocation = SignalStatus::AllocationFailed;
    static constexpr auto internal = SignalStatus::InternalError;
};
template <> struct boundary_status<VocabStatus> {
    static constexpr auto allocation = VocabStatus::RuntimeError;
    static constexpr auto internal = VocabStatus::InternalError;
};
template <> struct boundary_status<PackageStatus> {
    static constexpr auto allocation = PackageStatus::InternalError;
    static constexpr auto internal = PackageStatus::InternalError;
};
template <> struct boundary_status<LayaStatus> {
    static constexpr auto allocation = LayaStatus::AllocationFailed;
    static constexpr auto internal = LayaStatus::InternalError;
};
template <> struct boundary_status<SystemOneStatus> {
    static constexpr auto allocation = SystemOneStatus::AllocationFailed;
    static constexpr auto internal = SystemOneStatus::InternalError;
};
template <> struct boundary_status<BorrowedWorkloadStatus> {
    static constexpr auto allocation = BorrowedWorkloadStatus::AllocationFailed;
    static constexpr auto internal = BorrowedWorkloadStatus::InternalError;
};
template <> struct boundary_status<TracingStatus> {
    static constexpr auto allocation = TracingStatus::OutOfMemory;
    static constexpr auto internal = TracingStatus::Internal;
};
template <> struct boundary_status<SessionStateStatus> {
    static constexpr auto allocation = SessionStateStatus::OutOfMemory;
    static constexpr auto internal = SessionStateStatus::InternalError;
};
template <> struct boundary_status<StateStatus> {
    static constexpr auto allocation = StateStatus::OutOfMemory;
    static constexpr auto internal = StateStatus::InternalError;
};
template <> struct boundary_status<ChatSamplerStatus> {
    static constexpr auto allocation = ChatSamplerStatus::OutOfMemory;
    static constexpr auto internal = ChatSamplerStatus::InternalError;
};
template <> struct boundary_status<ExecutionStatus> {
    static constexpr auto allocation = ExecutionStatus::OutOfMemory;
    static constexpr auto internal = ExecutionStatus::InternalError;
};
template <> struct boundary_status<VerifyWindowStatus> {
    static constexpr auto allocation = VerifyWindowStatus::OutOfMemory;
    static constexpr auto internal = VerifyWindowStatus::InternalError;
};
template <> struct boundary_status<MtpDraftStatus> {
    static constexpr auto allocation = MtpDraftStatus::OutOfMemory;
    static constexpr auto internal = MtpDraftStatus::InternalError;
};
template <> struct boundary_status<MtpErrorCode> {
    static constexpr auto allocation = MtpErrorCode::OutOfMemory;
    static constexpr auto internal = MtpErrorCode::InternalError;
};

namespace {

enum class StagePlanBatchStatus : std::int32_t {
    Ok = 0,
    Unsupported = 1,
    Rejected = 2,
    BackendFailed = 3,
    AllocationFailed = 4,
    InternalError = 5,
};

} // namespace

template <> struct boundary_status<std::int32_t> {
    static constexpr std::int32_t allocation =
        std::to_underlying(StagePlanBatchStatus::AllocationFailed);
    static constexpr std::int32_t internal =
        std::to_underlying(StagePlanBatchStatus::InternalError);
};

namespace {

template <typename Result> struct status_of {
    using type = decltype(Result::status);
};
template <typename Result>
    requires std::is_enum_v<Result>
struct status_of<Result> {
    using type = Result;
};

template <typename Result>
constexpr Result failed_with(typename status_of<Result>::type status) noexcept {
    if constexpr (std::is_enum_v<Result>) {
        return status;
    } else {
        Result result{};
        result.status = status;
        return result;
    }
}

// Last line of defence: nothing below may unwind into Rust.
template <typename Result, std::invocable Body>
    requires std::same_as<std::invoke_result_t<Body>, Result>
Result guarded(Body&& body) noexcept {
    using Boundary = boundary_status<typename status_of<Result>::type>;
    try {
        return std::forward<Body>(body)();
    } catch (const std::bad_alloc&) {
        return failed_with<Result>(Boundary::allocation);
    } catch (...) {
        return failed_with<Result>(Boundary::internal);
    }
}

// The staged and plan surface reports failure in-band - ok=false plus a
// message - so guarded<Result> cannot shape it. lossy never throws: it
// crosses into Rust's from_utf8_lossy, so a message with arbitrary bytes
// from a hostile file survives instead of vanishing into a dropped catch.
template <typename Result> Result in_band_failed(const std::string& message) noexcept {
    Result result{};
    result.ok = false;
    result.error = rust::String::lossy(message);
    return result;
}
// The (where, what) spelling keeps the concatenation inside its own catch:
// a caller in a catch arm of a noexcept function must not allocate inline.
template <typename Result> Result in_band_failed(const char* where, const char* what) noexcept {
    try {
        return in_band_failed<Result>(std::string(where) + ": " + what);
    } catch (...) {
        Result bare{};
        bare.ok = false;
        return bare;
    }
}

// The out-of-memory arm must not allocate: in_band_failed's lossy conversion
// builds a rust::String, and under bad_alloc that second allocation is a
// terminate waiting inside noexcept - the run_pass trap. The flag alone is
// the contract here, so the message stays empty.
template <typename Result> Result in_band_oom() noexcept {
    Result result{};
    result.ok = false;
    return result;
}

// The in-band mirror of guarded<>: the result reports failure through
// ok=false plus a message, so the catch arms write that message instead of
// a status. Every catch ladder on the staged and chain surface collapses
// into one call; the prefix names the entry point that failed.
template <typename Result, std::invocable Body>
    requires std::same_as<std::invoke_result_t<Body>, Result>
Result guarded_message(const char* where, Body&& body) noexcept {
    try {
        return std::forward<Body>(body)();
    } catch (const std::bad_alloc&) {
        return in_band_oom<Result>();
    } catch (const std::exception& failure) {
        try {
            return in_band_failed<Result>(where, failure.what());
        } catch (...) {
            return in_band_oom<Result>();
        }
    } catch (...) {
        try {
            return in_band_failed<Result>(where, "unknown failure");
        } catch (...) {
            return in_band_oom<Result>();
        }
    }
}

// A Rust &[i32] is layout-compatible with Token; `scratch` is written only on
// standard libraries without start_lifetime_as.
std::span<const Token> as_tokens(rust::Slice<const std::int32_t> tokens,
                                 std::vector<Token>& scratch) {
    return detail::tokens_from_native(std::span<const std::int32_t>{tokens.data(), tokens.size()},
                                      scratch);
}

std::span<const std::byte> as_const_bytes(rust::Slice<const std::uint8_t> bytes) noexcept {
    return bytes.empty() ? std::span<const std::byte>{}
                         : std::as_bytes(std::span<const std::uint8_t>{bytes.data(), bytes.size()});
}

rust::Slice<const std::uint8_t> slice_from_bytes(std::span<const std::byte> bytes) noexcept {
    if (bytes.empty()) return {};
    return {reinterpret_cast<const std::uint8_t*>(bytes.data()), bytes.size()};
}

rust::Slice<const std::int32_t> slice_from_tokens(std::span<const Token> tokens) noexcept {
    if (tokens.empty()) return {};
    static_assert(sizeof(Token) == sizeof(std::int32_t) && alignof(Token) == alignof(std::int32_t));
    return {reinterpret_cast<const std::int32_t*>(tokens.data()), tokens.size()};
}

rust::Slice<const float> slice_from_floats(std::span<const float> values) noexcept {
    if (values.empty()) return {};
    return {values.data(), values.size()};
}

// --- VerifyWindow & MtpDraft pure helpers ---

constexpr VerifyWindowStatus to_status(skippy::VerifyWindowError error) noexcept {
    switch (error) {
    case skippy::VerifyWindowError::EmptyWindow: return VerifyWindowStatus::EmptyWindow;
    case skippy::VerifyWindowError::PositionOverflow: return VerifyWindowStatus::PositionOverflow;
    case skippy::VerifyWindowError::DepthExceeded: return VerifyWindowStatus::DepthExceeded;
    case skippy::VerifyWindowError::CheckpointNotFound:
        return VerifyWindowStatus::CheckpointNotFound;
    case skippy::VerifyWindowError::TrimPastInPlaceAnchor:
        return VerifyWindowStatus::TrimPastInPlaceAnchor;
    case skippy::VerifyWindowError::MissingSnapshot: return VerifyWindowStatus::MissingSnapshot;
    case skippy::VerifyWindowError::RollbackPastStart: return VerifyWindowStatus::RollbackPastStart;
    }
    return VerifyWindowStatus::InternalError;
}

constexpr const char* describe_verify_window_error(skippy::VerifyWindowError error) noexcept {
    switch (error) {
    case skippy::VerifyWindowError::EmptyWindow: return "verify window must be non-empty";
    case skippy::VerifyWindowError::PositionOverflow: return "verify window position overflow";
    case skippy::VerifyWindowError::DepthExceeded:
        return "verify checkpoint pool or active limit exceeded";
    case skippy::VerifyWindowError::CheckpointNotFound:
        return "matching verify checkpoint was not found";
    case skippy::VerifyWindowError::TrimPastInPlaceAnchor:
        return "cannot trim past active in-place verify window anchor";
    case skippy::VerifyWindowError::MissingSnapshot:
        return "verify checkpoint requires a non-empty state snapshot";
    case skippy::VerifyWindowError::RollbackPastStart:
        return "verify checkpoint rollback target or state offset is out of range";
    }
    return "unknown verify window error";
}

template <typename Result>
Result verify_window_failed(skippy::VerifyWindowError error,
                            std::string_view message = {}) noexcept {
    Result result{};
    result.status = to_status(error);
    const std::string_view text = message.empty() ? describe_verify_window_error(error) : message;
    result.error = rust::String::lossy(text.data(), text.size());
    return result;
}

constexpr VerifyWindowMode to_ffi_verify_mode(skippy::VerifyWindowMode mode) noexcept {
    switch (mode) {
    case skippy::VerifyWindowMode::InPlace: return VerifyWindowMode::InPlace;
    case skippy::VerifyWindowMode::Checkpointed: return VerifyWindowMode::Checkpointed;
    }
    return VerifyWindowMode::Checkpointed;
}

constexpr VerifyWindowBoundsRecord
to_ffi_verify_bounds(skippy::VerifyWindowBounds bounds) noexcept {
    return VerifyWindowBoundsRecord{
        // NOLINTNEXTLINE(skippy-no-throwing-accessor): TokenPosition::value() is constexpr noexcept, not std::optional::value()
        .token_start = bounds.token_start().value(),
        .token_count = bounds.token_count(),
        // NOLINTNEXTLINE(skippy-no-throwing-accessor): TokenPosition::value() is constexpr noexcept, not std::optional::value()
        .token_end = bounds.token_end().value(),
    };
}

constexpr VerifyCheckpointMetaRecord
to_ffi_checkpoint_meta(const skippy::VerifyCheckpoint& cp) noexcept {
    const auto bounds = cp.bounds();
    return VerifyCheckpointMetaRecord{
        .valid = cp.valid(),
        .has_bounds = bounds.has_value(),
        .bounds = bounds.has_value() ? to_ffi_verify_bounds(*bounds) : VerifyWindowBoundsRecord{},
        .state_offset = cp.state_offset(),
        .state_capacity = cp.state_capacity(),
        .has_activation_input = cp.has_activation_input(),
    };
}

constexpr VerifyCheckpointMetaRecord
to_ffi_slot_meta(const skippy::VerifyCheckpointSlot& slot) noexcept {
    const auto bounds = slot.bounds();
    return VerifyCheckpointMetaRecord{
        .valid = slot.valid(),
        .has_bounds = bounds.has_value(),
        .bounds = bounds.has_value() ? to_ffi_verify_bounds(*bounds) : VerifyWindowBoundsRecord{},
        .state_offset = slot.state_offset(),
        .state_capacity = slot.state_capacity(),
        .has_activation_input = slot.has_activation_input(),
    };
}

template <typename Spec>
std::expected<skippy::VerifyWindowBounds, skippy::VerifyWindowError>
from_ffi_verify_bounds(const Spec& rec) noexcept {
    const auto start = skippy::SessionPosition::make(rec.token_start);
    if (!start) return std::unexpected(skippy::VerifyWindowError::PositionOverflow);
    return skippy::VerifyWindowBounds::make(skippy::VerifyWindowSpec{
        .token_start = *start,
        .token_count = rec.token_count,
    });
}

constexpr skippy::VerifyRollbackEligibility
from_ffi_eligibility(const VerifyRollbackEligibilityRecord& rec) noexcept {
    return skippy::VerifyRollbackEligibility{
        .is_hybrid_iswa = rec.is_hybrid_iswa,
        .arch_supports_rollback = rec.arch_supports_rollback,
        .n_rs_seq = rec.n_rs_seq,
    };
}

VerifyReplayRangeResult replay_range_of(const skippy::VerifyCheckpoint& cp,
                                        std::int32_t target) noexcept {
    const auto pos = skippy::SessionPosition::make(target);
    if (!pos) {
        return verify_window_failed<VerifyReplayRangeResult>(
            skippy::VerifyWindowError::RollbackPastStart);
    }
    const auto replay = cp.replay_tokens(*pos);
    if (!replay) {
        return verify_window_failed<VerifyReplayRangeResult>(replay.error());
    }
    if (replay->empty()) {
        return VerifyReplayRangeResult{
            .status = VerifyWindowStatus::Ok, .offset = 0U, .len = 0U, .error = {}};
    }
    const auto all_tokens = cp.token_ids();
    const auto offset = skippy::narrow<std::size_t>(replay->data() - all_tokens.data());
    if (!offset || *offset > all_tokens.size() || replay->size() > all_tokens.size() - *offset) {
        return verify_window_failed<VerifyReplayRangeResult>(
            skippy::VerifyWindowError::CheckpointNotFound);
    }
    return VerifyReplayRangeResult{
        .status = VerifyWindowStatus::Ok,
        .offset = *offset,
        .len = replay->size(),
        .error = {},
    };
}

constexpr MtpDraftStatus to_status(skippy::MtpDraftError error) noexcept {
    switch (error) {
    case skippy::MtpDraftError::Unavailable: return MtpDraftStatus::Unavailable;
    case skippy::MtpDraftError::EmptyProposal: return MtpDraftStatus::EmptyProposal;
    case skippy::MtpDraftError::DraftLimitExceeded: return MtpDraftStatus::DraftLimitExceeded;
    case skippy::MtpDraftError::InvalidToken: return MtpDraftStatus::InvalidToken;
    case skippy::MtpDraftError::InvalidDuration: return MtpDraftStatus::InvalidDuration;
    case skippy::MtpDraftError::InvalidPosition: return MtpDraftStatus::InvalidPosition;
    case skippy::MtpDraftError::PositionOverflow: return MtpDraftStatus::PositionOverflow;
    case skippy::MtpDraftError::HiddenWidthMismatch: return MtpDraftStatus::HiddenWidthMismatch;
    case skippy::MtpDraftError::EmptyHiddenRow: return MtpDraftStatus::EmptyHiddenRow;
    case skippy::MtpDraftError::InvalidHiddenRowLength:
        return MtpDraftStatus::InvalidHiddenRowLength;
    case skippy::MtpDraftError::AnchorOutOfRange: return MtpDraftStatus::AnchorOutOfRange;
    case skippy::MtpDraftError::InvalidDepthCount: return MtpDraftStatus::InvalidDepthCount;
    case skippy::MtpDraftError::InvalidBatchCount: return MtpDraftStatus::InvalidBatchCount;
    }
    return MtpDraftStatus::InternalError;
}

constexpr const char* describe_mtp_draft_error(skippy::MtpDraftError error) noexcept {
    switch (error) {
    case skippy::MtpDraftError::Unavailable: return "MTP drafting is unavailable";
    case skippy::MtpDraftError::EmptyProposal: return "MTP draft proposal must be non-empty";
    case skippy::MtpDraftError::DraftLimitExceeded:
        return "MTP draft proposal exceeds maximum draft token limit";
    case skippy::MtpDraftError::InvalidToken: return "MTP token id must be non-negative";
    case skippy::MtpDraftError::InvalidDuration:
        return "MTP proposal duration must be non-negative";
    case skippy::MtpDraftError::InvalidPosition: return "MTP session position must be valid";
    case skippy::MtpDraftError::PositionOverflow: return "MTP session position overflow";
    case skippy::MtpDraftError::HiddenWidthMismatch:
        return "MTP hidden width must be positive and match target";
    case skippy::MtpDraftError::EmptyHiddenRow: return "MTP hidden state row allocation failed";
    case skippy::MtpDraftError::InvalidHiddenRowLength:
        return "MTP hidden row length does not match hidden width";
    case skippy::MtpDraftError::AnchorOutOfRange: return "MTP anchor row is out of range";
    case skippy::MtpDraftError::InvalidDepthCount: return "MTP NextN head depth is invalid";
    case skippy::MtpDraftError::InvalidBatchCount:
        return "MTP batch count is invalid or mismatches token slice";
    }
    return "unknown MTP draft error";
}

template <typename Result>
Result mtp_draft_failed(skippy::MtpDraftError error, std::string_view message = {}) noexcept {
    Result result{};
    result.status = to_status(error);
    const std::string_view text = message.empty() ? describe_mtp_draft_error(error) : message;
    result.error = rust::String::lossy(text.data(), text.size());
    return result;
}

constexpr MtpChainingMode to_ffi_chaining_mode(skippy::MtpChainingMode mode) noexcept {
    switch (mode) {
    case skippy::MtpChainingMode::SingleHead: return MtpChainingMode::SingleHead;
    case skippy::MtpChainingMode::ChainedAdvancing: return MtpChainingMode::ChainedAdvancing;
    case skippy::MtpChainingMode::ChainedSamePosition: return MtpChainingMode::ChainedSamePosition;
    }
    return MtpChainingMode::SingleHead;
}

constexpr MtpSyncAction to_ffi_sync_action(skippy::MtpSyncAction action) noexcept {
    switch (action) {
    case skippy::MtpSyncAction::NoOp: return MtpSyncAction::NoOp;
    case skippy::MtpSyncAction::PrimePendingHidden: return MtpSyncAction::PrimePendingHidden;
    case skippy::MtpSyncAction::SyncSidecar: return MtpSyncAction::SyncSidecar;
    }
    return MtpSyncAction::NoOp;
}

constexpr MtpPendingDraftDisposition
to_ffi_pending_disposition(skippy::MtpPendingDraftDisposition disp) noexcept {
    switch (disp) {
    case skippy::MtpPendingDraftDisposition::None: return MtpPendingDraftDisposition::None;
    case skippy::MtpPendingDraftDisposition::PruneFullWindow:
        return MtpPendingDraftDisposition::PruneFullWindow;
    case skippy::MtpPendingDraftDisposition::KeepAcceptedFirstPruneTail:
        return MtpPendingDraftDisposition::KeepAcceptedFirstPruneTail;
    case skippy::MtpPendingDraftDisposition::PruneRejectedDraft:
        return MtpPendingDraftDisposition::PruneRejectedDraft;
    }
    return MtpPendingDraftDisposition::None;
}

constexpr MtpProposeMode to_ffi_propose_mode(skippy::MtpProposeMode mode) noexcept {
    switch (mode) {
    case skippy::MtpProposeMode::Skip: return MtpProposeMode::Skip;
    case skippy::MtpProposeMode::ChainedPrefixRows: return MtpProposeMode::ChainedPrefixRows;
    case skippy::MtpProposeMode::SingleRowIterative: return MtpProposeMode::SingleRowIterative;
    }
    return MtpProposeMode::Skip;
}

constexpr MtpTrimDecision to_ffi_trim_decision(skippy::MtpTrimDecision decision) noexcept {
    switch (decision) {
    case skippy::MtpTrimDecision::ClearAll: return MtpTrimDecision::ClearAll;
    case skippy::MtpTrimDecision::KeepPrefix: return MtpTrimDecision::KeepPrefix;
    }
    return MtpTrimDecision::ClearAll;
}

std::expected<skippy::MtpRuntimeCapabilities, skippy::MtpDraftError>
from_ffi_mtp_capabilities(const MtpRuntimeCapabilitiesRecord& rec) noexcept {
    const auto depth = skippy::MtpHeadDepth::make(rec.depth);
    if (!depth) return std::unexpected(depth.error());

    std::optional<skippy::MtpHiddenWidth> target_hidden;
    if (rec.has_target_hidden_width) {
        const auto w = skippy::MtpHiddenWidth::make(rec.target_hidden_width);
        if (!w) return std::unexpected(w.error());
        target_hidden = *w;
    }
    std::optional<skippy::MtpHiddenWidth> mtp_hidden;
    if (rec.has_mtp_hidden_width) {
        const auto w = skippy::MtpHiddenWidth::make(rec.mtp_hidden_width);
        if (!w) return std::unexpected(w.error());
        mtp_hidden = *w;
    }
    std::optional<skippy::MtpHiddenWidth> target_input;
    if (rec.has_target_input_width) {
        const auto w = skippy::MtpHiddenWidth::make(rec.target_input_width);
        if (!w) return std::unexpected(w.error());
        target_input = *w;
    }
    return skippy::MtpRuntimeCapabilities{
        .has_mtp_context = rec.has_mtp_context,
        .is_terminal_stage = rec.is_terminal_stage,
        .depth = *depth,
        .is_inkling_arch = rec.is_inkling_arch,
        .ctx_other_matches_target = rec.ctx_other_matches_target,
        .target_hidden_width = target_hidden,
        .mtp_hidden_width = mtp_hidden,
        .target_input_width = target_input,
    };
}

std::expected<skippy::MtpPendingDraft, skippy::MtpDraftError>
from_ffi_pending_draft(const MtpPendingDraftRecord& rec) noexcept {
    const auto pos = skippy::SessionPosition::make(rec.pos);
    if (!pos) return std::unexpected(skippy::MtpDraftError::InvalidPosition);
    const auto end_pos = skippy::SessionPosition::make(rec.end_pos);
    if (!end_pos) return std::unexpected(skippy::MtpDraftError::InvalidPosition);
    return skippy::MtpPendingDraft::make(skippy::MtpPendingDraft::Spec{
        .pos = *pos,
        .token = skippy::Token{rec.token},
        .end_pos = *end_pos,
    });
}

constexpr MtpPendingDraftRecord
to_ffi_pending_draft(const skippy::MtpPendingDraft& draft) noexcept {
    return MtpPendingDraftRecord{
        // NOLINTNEXTLINE(skippy-no-throwing-accessor): TokenPosition::value() is constexpr noexcept, not std::optional::value()
        .pos = draft.pos().value(),
        .token = std::to_underlying(draft.token()),
        // NOLINTNEXTLINE(skippy-no-throwing-accessor): TokenPosition::value() is constexpr noexcept, not std::optional::value()
        .end_pos = draft.end_pos().value(),
    };
}

std::expected<skippy::MtpProposeSpec, skippy::MtpDraftError>
from_ffi_propose_spec(const MtpProposePlanSpecRecord& rec) noexcept {
    const auto caps = from_ffi_mtp_capabilities(rec.capabilities);
    if (!caps) return std::unexpected(caps.error());
    const auto resume_pos = skippy::SessionPosition::make(rec.resume_pos);
    if (!resume_pos) return std::unexpected(skippy::MtpDraftError::InvalidPosition);
    return skippy::MtpProposeSpec{
        .capabilities = *caps,
        .prefix_valid = rec.prefix_valid,
        .has_pending_hidden = rec.has_pending_hidden,
        .pending_hidden_size = rec.pending_hidden_size,
        .predicted_token = skippy::Token{rec.predicted_token},
        .max_draft_tokens = rec.max_draft_tokens,
        .resume_pos = *resume_pos,
    };
}

constexpr MtpProposePlanRecord to_ffi_propose_plan(const skippy::MtpProposePlan& plan) noexcept {
    return MtpProposePlanRecord{
        .mode = to_ffi_propose_mode(plan.mode()),
        .chaining_mode = to_ffi_chaining_mode(plan.chaining_mode()),
        .draft_limit = plan.draft_limit().tokens(),
        .shares_target_memory = plan.shares_target_memory(),
        .should_advance_pos = plan.should_advance_pos(),
        .needs_trim_before_propose = plan.needs_trim_before_propose(),
        // NOLINTNEXTLINE(skippy-no-throwing-accessor): TokenPosition::value() is constexpr noexcept, not std::optional::value()
        .resume_pos = plan.resume_pos().value(),
        // NOLINTNEXTLINE(skippy-no-throwing-accessor): TokenPosition::value() is constexpr noexcept, not std::optional::value()
        .initial_proposal_end_pos = plan.initial_proposal_end_pos().value(),
    };
}

constexpr NgramStatus to_status(skippy::NgramError error) noexcept {
    switch (error) {
    case skippy::NgramError::InvalidWindow: return NgramStatus::InvalidWindow;
    case skippy::NgramError::HistoryOverflow: return NgramStatus::HistoryOverflow;
    }
    return NgramStatus::InternalError;
}

constexpr const char* describe_ngram_error(skippy::NgramError error) noexcept {
    switch (error) {
    case skippy::NgramError::InvalidWindow:
        return "invalid n-gram window: must satisfy 1 <= min <= max <= 4";
    case skippy::NgramError::HistoryOverflow: return "n-gram history exceeds INT32_MAX tokens";
    }
    return "unknown n-gram error";
}

inline rust::String error_text(skippy::NgramError error) noexcept {
    return rust::String::lossy(describe_ngram_error(error));
}

template <typename Result> Result ngram_failed(skippy::NgramError error) noexcept {
    Result result{};
    result.status = to_status(error);
    result.error = error_text(error);
    return result;
}

constexpr LogprobStatus to_status(skippy::LogprobError error) noexcept {
    switch (error) {
    case skippy::LogprobError::EmptyLogits: return LogprobStatus::EmptyLogits;
    case skippy::LogprobError::TokenOutOfRange: return LogprobStatus::TokenOutOfRange;
    case skippy::LogprobError::TopCountTooLarge: return LogprobStatus::TopCountTooLarge;
    case skippy::LogprobError::NonFiniteLogits: return LogprobStatus::NonFiniteLogits;
    }
    return LogprobStatus::InternalError;
}

constexpr const char* describe_logprob_error(skippy::LogprobError error) noexcept {
    switch (error) {
    case skippy::LogprobError::EmptyLogits: return "logits row is empty";
    case skippy::LogprobError::TokenOutOfRange: return "sampled token is out of range";
    case skippy::LogprobError::TopCountTooLarge:
        return "requested top_logprobs exceeds maximum (20)";
    case skippy::LogprobError::NonFiniteLogits:
        return "logits row contains NaN, +infinity, or only masked entries";
    }
    return "unknown logprob failure";
}

inline rust::String error_text(skippy::LogprobError error) noexcept {
    return rust::String::lossy(describe_logprob_error(error));
}

inline TokenLogprobsResult logprobs_failed(skippy::LogprobError error,
                                           std::int32_t sampled_token) noexcept {
    return TokenLogprobsResult{.status = to_status(error),
                               .token = sampled_token,
                               .logprob = 0.0F,
                               .top = {},
                               .error = error_text(error)};
}

TokenLogprobsResult to_ffi_logprobs(const skippy::TokenLogprobs& computed) {
    TokenLogprobsResult result{};
    result.status = LogprobStatus::Ok;
    result.token = std::to_underlying(computed.token);
    result.logprob = computed.logprob;
    const auto top = computed.top_entries();
    result.top.reserve(top.size());
    std::ranges::for_each(top, [&](const skippy::TokenLogprob& entry) {
        result.top.push_back(TokenLogprobEntry{
            .token = std::to_underlying(entry.token),
            .logprob = entry.logprob,
        });
    });
    return result;
}

constexpr SignalStatus to_status(skippy::SignalError error) noexcept {
    switch (error) {
    case skippy::SignalError::EmptyLogits: return SignalStatus::EmptyLogits;
    case skippy::SignalError::NonFiniteLogits: return SignalStatus::NonFiniteLogits;
    case skippy::SignalError::ZeroWindowSize: return SignalStatus::ZeroWindowSize;
    case skippy::SignalError::EmptyHistory: return SignalStatus::EmptyHistory;
    }
    return SignalStatus::InternalError;
}

constexpr const char* describe_signal_error(skippy::SignalError error) noexcept {
    switch (error) {
    case skippy::SignalError::EmptyLogits: return "logits row is empty";
    case skippy::SignalError::NonFiniteLogits:
        return "logits row contains NaN, +infinity, or only masked entries";
    case skippy::SignalError::ZeroWindowSize: return "signal window size must be greater than zero";
    case skippy::SignalError::EmptyHistory: return "token signal history is empty";
    }
    return "unknown signal failure";
}

inline rust::String error_text(skippy::SignalError error) noexcept {
    return rust::String::lossy(describe_signal_error(error));
}

constexpr TokenSignalRecord to_ffi(const skippy::TokenSignal& signal) noexcept {
    return TokenSignalRecord{
        .entropy = signal.entropy,
        .top_logprob = signal.top_logprob,
        .second_logprob = signal.second_logprob,
        .margin = signal.margin,
        .top_token = std::to_underlying(signal.top_token),
        .second_token = std::to_underlying(signal.second_token),
    };
}

constexpr skippy::TokenSignal from_ffi(const TokenSignalRecord& record) noexcept {
    return skippy::TokenSignal{
        .entropy = record.entropy,
        .top_logprob = record.top_logprob,
        .second_logprob = record.second_logprob,
        .margin = record.margin,
        .top_token = skippy::Token{record.top_token},
        .second_token = skippy::Token{record.second_token},
    };
}

constexpr GenerationSignalWindowRecord
to_ffi(const skippy::GenerationSignalWindow& window) noexcept {
    return GenerationSignalWindowRecord{
        .token_count = window.token_count,
        .mean_entropy = window.mean_entropy,
        .max_entropy = window.max_entropy,
        .mean_margin = window.mean_margin,
        .min_margin = window.min_margin,
        .high_entropy_count = window.high_entropy_count,
        .repetition_count = window.repetition_count,
    };
}

} // namespace

// NOLINTBEGIN(bugprone-easily-swappable-parameters): cxx bridge signature fixed by skippy-sys/src/lib.rs
TokenLogprobsResult compute_token_logprobs(rust::Slice<const float> logits,
                                           std::int32_t sampled_token,
                                           std::uint32_t top_logprobs) noexcept {
    // NOLINTEND(bugprone-easily-swappable-parameters)
    return guarded<TokenLogprobsResult>([&] {
        const auto wanted = skippy::TopLogprobCount::make(top_logprobs);
        if (!wanted) return logprobs_failed(wanted.error(), sampled_token);
        const auto computed =
            skippy::compute_token_logprobs(std::span<const float>{logits.data(), logits.size()},
                                           skippy::Token{sampled_token}, *wanted);
        if (!computed) return logprobs_failed(computed.error(), sampled_token);
        return to_ffi_logprobs(*computed);
    });
}

TokenSignalResult compute_token_signal(rust::Slice<const float> logits) noexcept {
    return guarded<TokenSignalResult>([&] {
        const auto computed =
            skippy::compute_token_signal(std::span<const float>{logits.data(), logits.size()});
        if (!computed) {
            return TokenSignalResult{.status = to_status(computed.error()),
                                     .signal = {},
                                     .error = error_text(computed.error())};
        }
        return TokenSignalResult{
            .status = SignalStatus::Ok,
            .signal = to_ffi(*computed),
            .error = {},
        };
    });
}

SignalWindowResult summarize_signal_window(rust::Slice<const TokenSignalRecord> signals,
                                           rust::Slice<const std::int32_t> recent_tokens,
                                           std::uint32_t window_tokens) noexcept {
    return guarded<SignalWindowResult>([&] {
        const auto window = skippy::SignalWindowSize::make(window_tokens);
        if (!window) {
            return SignalWindowResult{.status = to_status(window.error()),
                                      .window = {},
                                      .error = error_text(window.error())};
        }
        if (signals.empty()) {
            return SignalWindowResult{.status = to_status(skippy::SignalError::EmptyHistory),
                                      .window = {},
                                      .error = error_text(skippy::SignalError::EmptyHistory)};
        }
        const auto tail_records =
            std::span<const TokenSignalRecord>{signals.data(), signals.size()}.last(
                std::min<std::size_t>(window_tokens, signals.size()));
        std::vector<skippy::TokenSignal> native_signals;
        native_signals.reserve(tail_records.size());
        std::ranges::transform(tail_records, std::back_inserter(native_signals),
                               [](const TokenSignalRecord& record) { return from_ffi(record); });
        std::vector<Token> token_scratch;
        const auto summary = skippy::summarize_signal_window(
            native_signals, as_tokens(recent_tokens, token_scratch), *window);
        if (!summary) {
            return SignalWindowResult{.status = to_status(summary.error()),
                                      .window = {},
                                      .error = error_text(summary.error())};
        }
        return SignalWindowResult{
            .status = SignalStatus::Ok,
            .window = to_ffi(*summary),
            .error = {},
        };
    });
}

static_assert(to_status(skippy::SignalError::EmptyLogits) == SignalStatus::EmptyLogits);
static_assert(to_status(skippy::SignalError::NonFiniteLogits) == SignalStatus::NonFiniteLogits);
static_assert(to_status(skippy::SignalError::ZeroWindowSize) == SignalStatus::ZeroWindowSize);
static_assert(to_status(skippy::SignalError::EmptyHistory) == SignalStatus::EmptyHistory);

// NOLINTNEXTLINE(bugprone-easily-swappable-parameters): cxx bridge signature fixed by skippy-sys/src/lib.rs
NgramCacheResult ngram_cache_create(std::uint16_t min_len, std::uint16_t max_len) noexcept {
    return guarded<NgramCacheResult>([&] {
        const auto window = skippy::NgramWindow::make(min_len, max_len);
        if (!window) return ngram_failed<NgramCacheResult>(window.error());
        return NgramCacheResult{
            .status = NgramStatus::Ok,
            .cache = std::make_unique<NgramCacheHandle>(skippy::NgramCache{*window}),
            .error = {},
        };
    });
}

NgramOpResult NgramCacheHandle::reset(rust::Slice<const std::int32_t> tokens) noexcept {
    return guarded<NgramOpResult>([&] {
        const auto result = cache_.reset(as_tokens(tokens, token_scratch_));
        if (!result) return ngram_failed<NgramOpResult>(result.error());
        return NgramOpResult{.status = NgramStatus::Ok, .error = {}};
    });
}

NgramOpResult NgramCacheHandle::append(rust::Slice<const std::int32_t> tokens) noexcept {
    return guarded<NgramOpResult>([&] {
        const auto result = cache_.append(as_tokens(tokens, token_scratch_));
        if (!result) return ngram_failed<NgramOpResult>(result.error());
        return NgramOpResult{.status = NgramStatus::Ok, .error = {}};
    });
}

NgramDraftResult NgramCacheHandle::draft_after(rust::Slice<const std::int32_t> prefix,
                                               std::uint16_t max_draft) const noexcept {
    return guarded<NgramDraftResult>([&] {
        NgramDraftResult result{};
        result.status = NgramStatus::Ok;
        if (max_draft == 0) return result;
        std::vector<Token> prefix_scratch;
        const auto drafted = cache_.draft_after(as_tokens(prefix, prefix_scratch), max_draft);
        result.tokens.reserve(drafted.size());
        std::ranges::for_each(
            drafted, [&](Token token) { result.tokens.push_back(std::to_underlying(token)); });
        return result;
    });
}

static_assert(skippy::kNgramMin == 1);
static_assert(skippy::kNgramMax == 4);
static_assert(to_status(skippy::NgramError::InvalidWindow) == NgramStatus::InvalidWindow);
static_assert(to_status(skippy::NgramError::HistoryOverflow) == NgramStatus::HistoryOverflow);

// --- Tracing ---

namespace {

inline rust::String lossy_trace_view(std::string_view text) noexcept {
    return text.empty() ? rust::String{} : rust::String::lossy(text.data(), text.size());
}

[[nodiscard]] skippy::SpanText to_span_text(const rust::String& text) noexcept {
    return skippy::SpanText::from_bytes(std::string_view{text.data(), text.size()});
}

constexpr GpuOpClass to_ffi_op_class(skippy::GpuOpClass op_class) noexcept {
    switch (op_class) {
    case skippy::GpuOpClass::Other: return GpuOpClass::Other;
    case skippy::GpuOpClass::Attention: return GpuOpClass::Attention;
    case skippy::GpuOpClass::Matmul: return GpuOpClass::Matmul;
    case skippy::GpuOpClass::Recurrent: return GpuOpClass::Recurrent;
    case skippy::GpuOpClass::KvWrite: return GpuOpClass::KvWrite;
    case skippy::GpuOpClass::Mixed: return GpuOpClass::Mixed;
    }
    return GpuOpClass::Mixed;
}

constexpr skippy::GpuOpClass from_ffi_op_class(GpuOpClass op_class) noexcept {
    switch (op_class) {
    case GpuOpClass::Other: return skippy::GpuOpClass::Other;
    case GpuOpClass::Attention: return skippy::GpuOpClass::Attention;
    case GpuOpClass::Matmul: return skippy::GpuOpClass::Matmul;
    case GpuOpClass::Recurrent: return skippy::GpuOpClass::Recurrent;
    case GpuOpClass::KvWrite: return skippy::GpuOpClass::KvWrite;
    case GpuOpClass::Mixed: return skippy::GpuOpClass::Mixed;
    }
    return skippy::GpuOpClass::Mixed;
}

NativeSpanRecord to_ffi_span(const skippy::NativeSpanRecord& rec) noexcept {
    return NativeSpanRecord{
        .abi_version = rec.abi_version,
        .id = rec.id.raw(),
        .parent = rec.parent,
        .name = lossy_trace_view(rec.name.as_view()),
        .detail = lossy_trace_view(rec.detail.as_view()),
        .start_unix_ns = rec.timestamps.start_unix_ns,
        .end_unix_ns = rec.timestamps.end_unix_ns,
        .value_name = lossy_trace_view(rec.value_name.as_view()),
        .value = rec.value,
        .name_truncated = rec.name.truncated(),
        .detail_truncated = rec.detail.truncated(),
        .value_name_truncated = rec.value_name.truncated(),
    };
}

GpuCommandTimingRecord to_ffi_timing(const skippy::GpuCommandTimingRecord& rec) noexcept {
    return GpuCommandTimingRecord{
        .abi_version = rec.abi_version,
        .tag = rec.tag.raw(),
        .backend_name = lossy_trace_view(rec.backend_name.as_view()),
        .context_id = rec.context_id,
        .compute_index = rec.compute_index,
        .command_index = rec.command_index,
        .command_count = rec.command_count,
        .node_count = rec.node_count,
        .status = rec.status,
        .encode_start_unix_ns = rec.timestamps.encode_start_unix_ns,
        .encode_end_unix_ns = rec.timestamps.encode_end_unix_ns,
        .execute_start_unix_ns = rec.timestamps.execute_start_unix_ns,
        .execute_end_unix_ns = rec.timestamps.execute_end_unix_ns,
        .op_class = to_ffi_op_class(rec.op_class),
        .layer = rec.layer,
        .split_by_class = rec.split_by_class,
        .attention_kv_cells = rec.attention_kv_cells,
        .attention_queries = rec.attention_queries,
        .attention_row_list_nodes = rec.attention_row_list_nodes,
        .attention_flash_nodes = rec.attention_flash_nodes,
        .attention_nodes = rec.attention_nodes,
        .matmul_nodes = rec.matmul_nodes,
        .recurrent_nodes = rec.recurrent_nodes,
        .kv_write_nodes = rec.kv_write_nodes,
        .other_nodes = rec.other_nodes,
        .attention_bytes = rec.attention_bytes,
        .matmul_bytes = rec.matmul_bytes,
        .recurrent_bytes = rec.recurrent_bytes,
        .kv_write_bytes = rec.kv_write_bytes,
        .other_bytes = rec.other_bytes,
        .recurrent_states = rec.recurrent_states,
        .recurrent_states_carried = rec.recurrent_states_carried,
    };
}

} // namespace

TraceCollectorResult create_trace_collector() noexcept {
    return guarded<TraceCollectorResult>([] {
        return TraceCollectorResult{
            .status = TracingStatus::Ok,
            .collector = std::make_unique<TraceCollectorHandle>(),
            .error = {},
        };
    });
}

// NOLINTNEXTLINE(skippy-bridge-barrier): lock-free atomic fetch_add; cannot throw
std::uint64_t TraceCollectorHandle::next_span_id() const noexcept {
    return collector_ref().next_span_id().raw();
}

TraceRecordResult TraceCollectorHandle::record_span(const NativeSpanRecord& record) const noexcept {
    return guarded<TraceRecordResult>([&] {
        const auto span_id = record.id == 0
                                 ? std::optional<skippy::SpanId>{collector_ref().next_span_id()}
                                 : skippy::SpanId::parse(record.id);
        if (!span_id) {
            return TraceRecordResult{
                .status = TracingStatus::InvalidTag,
                .recorded = false,
                .error = rust::String::lossy("invalid native span id: bit 63 must be set"),
            };
        }
        const bool recorded = collector_ref().record_span(skippy::NativeSpanRecord{
            .abi_version =
                record.abi_version == 0 ? skippy::kNativeSpanAbiVersion : record.abi_version,
            .id = *span_id,
            .parent = record.parent,
            .name = to_span_text(record.name),
            .detail = to_span_text(record.detail),
            .timestamps =
                {
                    .start_unix_ns = record.start_unix_ns,
                    .end_unix_ns = record.end_unix_ns,
                },
            .value_name = to_span_text(record.value_name),
            .value = record.value,
        });
        return TraceRecordResult{.status = TracingStatus::Ok, .recorded = recorded, .error = {}};
    });
}

TraceRecordResult
TraceCollectorHandle::record_gpu_timing(const GpuCommandTimingRecord& record) const noexcept {
    return guarded<TraceRecordResult>([&] {
        const auto tag = skippy::TraceTag::make(record.tag);
        if (!tag) {
            return TraceRecordResult{
                .status = TracingStatus::InvalidTag,
                .recorded = false,
                .error = rust::String::lossy(
                    "invalid trace tag: bit 63 is reserved for native span IDs"),
            };
        }
        const bool recorded = collector_ref().record_gpu_timing(skippy::GpuCommandTimingRecord{
            .abi_version =
                record.abi_version == 0 ? skippy::kGpuCommandTimingAbiVersion : record.abi_version,
            .tag = *tag,
            .backend_name = to_span_text(record.backend_name),
            .context_id = record.context_id,
            .compute_index = record.compute_index,
            .command_index = record.command_index,
            .command_count = record.command_count,
            .node_count = record.node_count,
            .status = record.status,
            .timestamps =
                {
                    .encode_start_unix_ns = record.encode_start_unix_ns,
                    .encode_end_unix_ns = record.encode_end_unix_ns,
                    .execute_start_unix_ns = record.execute_start_unix_ns,
                    .execute_end_unix_ns = record.execute_end_unix_ns,
                },
            .op_class = from_ffi_op_class(record.op_class),
            .layer = record.layer,
            .split_by_class = record.split_by_class,
            .attention_kv_cells = record.attention_kv_cells,
            .attention_queries = record.attention_queries,
            .attention_row_list_nodes = record.attention_row_list_nodes,
            .attention_flash_nodes = record.attention_flash_nodes,
            .attention_nodes = record.attention_nodes,
            .matmul_nodes = record.matmul_nodes,
            .recurrent_nodes = record.recurrent_nodes,
            .kv_write_nodes = record.kv_write_nodes,
            .other_nodes = record.other_nodes,
            .attention_bytes = record.attention_bytes,
            .matmul_bytes = record.matmul_bytes,
            .recurrent_bytes = record.recurrent_bytes,
            .kv_write_bytes = record.kv_write_bytes,
            .other_bytes = record.other_bytes,
            .recurrent_states = record.recurrent_states,
            .recurrent_states_carried = record.recurrent_states_carried,
        });
        return TraceRecordResult{.status = TracingStatus::Ok, .recorded = recorded, .error = {}};
    });
}

TraceSpansResult TraceCollectorHandle::drain_spans(std::size_t max_records) const noexcept {
    return guarded<TraceSpansResult>([&] {
        const auto drained = collector_ref().drain_spans(max_records);
        TraceSpansResult result{};
        result.status = TracingStatus::Ok;
        result.dropped = collector_ref().dropped_spans();
        result.spans.reserve(drained.size());
        std::ranges::transform(drained, std::back_inserter(result.spans), to_ffi_span);
        return result;
    });
}

GpuTimingsResult TraceCollectorHandle::drain_gpu_timings(std::size_t max_records) const noexcept {
    return guarded<GpuTimingsResult>([&] {
        const auto drained = collector_ref().drain_gpu_timings(max_records);
        GpuTimingsResult result{};
        result.status = TracingStatus::Ok;
        result.dropped = collector_ref().dropped_gpu_timings();
        result.timings.reserve(drained.size());
        std::ranges::transform(drained, std::back_inserter(result.timings), to_ffi_timing);
        return result;
    });
}

// NOLINTNEXTLINE(skippy-bridge-barrier): lock-free atomic load; cannot throw
std::uint64_t TraceCollectorHandle::dropped_spans() const noexcept {
    return collector_ref().dropped_spans();
}

// NOLINTNEXTLINE(skippy-bridge-barrier): lock-free atomic load; cannot throw
std::uint64_t TraceCollectorHandle::dropped_gpu_timings() const noexcept {
    return collector_ref().dropped_gpu_timings();
}

// --- Context Logprobs & SessionState ---

namespace {

constexpr SessionStateStatus to_status(skippy::SessionStateError error) noexcept {
    switch (error) {
    case skippy::SessionStateError::NegativePosition: return SessionStateStatus::NegativePosition;
    case skippy::SessionStateError::PositionOverflow: return SessionStateStatus::PositionOverflow;
    case skippy::SessionStateError::PositionExceedsHistory:
        return SessionStateStatus::PositionExceedsHistory;
    case skippy::SessionStateError::HistoryLengthMismatch:
        return SessionStateStatus::HistoryLengthMismatch;
    case skippy::SessionStateError::ResetRequired: return SessionStateStatus::ResetRequired;
    }
    return SessionStateStatus::InternalError;
}

static_assert(to_status(skippy::SessionStateError::NegativePosition) ==
              SessionStateStatus::NegativePosition);
static_assert(to_status(skippy::SessionStateError::PositionOverflow) ==
              SessionStateStatus::PositionOverflow);
static_assert(to_status(skippy::SessionStateError::PositionExceedsHistory) ==
              SessionStateStatus::PositionExceedsHistory);
static_assert(to_status(skippy::SessionStateError::HistoryLengthMismatch) ==
              SessionStateStatus::HistoryLengthMismatch);
static_assert(to_status(skippy::SessionStateError::ResetRequired) ==
              SessionStateStatus::ResetRequired);

constexpr const char* describe_session_state_error(skippy::SessionStateError error) noexcept {
    switch (error) {
    case skippy::SessionStateError::NegativePosition:
        return "session position must be non-negative";
    case skippy::SessionStateError::PositionOverflow: return "session position exceeds INT32_MAX";
    case skippy::SessionStateError::PositionExceedsHistory:
        return "trim target position exceeds current session position";
    case skippy::SessionStateError::HistoryLengthMismatch:
        return "restored token history length does not match session position";
    case skippy::SessionStateError::ResetRequired:
        return "session requires reset before recording additional decoded tokens";
    }
    return "unknown session state error";
}

template <typename Result>
Result session_state_failed(SessionStateStatus status, const char* message) noexcept {
    Result result{};
    result.status = status;
    result.error = rust::String::lossy(message);
    return result;
}

template <typename Result> Result session_state_failed(skippy::SessionStateError error) noexcept {
    return session_state_failed<Result>(to_status(error), describe_session_state_error(error));
}

SessionTokenLogprobsRecord to_ffi_session_logprobs(const skippy::TokenLogprobs& entry) {
    SessionTokenLogprobsRecord record{};
    record.token = std::to_underlying(entry.token);
    record.logprob = entry.logprob;
    const auto top = entry.top_entries();
    record.top.reserve(top.size());
    std::ranges::for_each(top, [&](const skippy::TokenLogprob& item) {
        record.top.push_back(TokenLogprobEntry{
            .token = std::to_underlying(item.token),
            .logprob = item.logprob,
        });
    });
    return record;
}

} // namespace

SessionStateCreateResult new_session_state() noexcept {
    return guarded<SessionStateCreateResult>([] {
        return SessionStateCreateResult{
            .status = SessionStateStatus::Ok,
            .state = std::make_unique<SessionStateHandle>(),
            .error = {},
        };
    });
}

SessionStateCreateResult session_state_from_borrowed_prefix(std::int32_t prefix_tokens) noexcept {
    return guarded<SessionStateCreateResult>([&] {
        const auto pos = skippy::SessionPosition::make(prefix_tokens);
        if (!pos) return session_state_failed<SessionStateCreateResult>(pos.error());
        return SessionStateCreateResult{
            .status = SessionStateStatus::Ok,
            .state = std::make_unique<SessionStateHandle>(
                skippy::SessionState::from_borrowed_prefix(*pos)),
            .error = {},
        };
    });
}

// NOLINTNEXTLINE(skippy-bridge-barrier): nothrow scalar getter; cannot throw
std::int32_t SessionStateHandle::position() const noexcept {
    // NOLINTNEXTLINE(skippy-no-throwing-accessor): TokenPosition::value() is constexpr noexcept, not std::optional::value()
    return state_.position().value();
}

// NOLINTNEXTLINE(skippy-bridge-barrier): nothrow boolean getter; cannot throw
bool SessionStateHandle::has_borrowed_prefix() const noexcept {
    return state_.borrowed_prefix_tokens().has_value();
}

// NOLINTNEXTLINE(skippy-bridge-barrier): nothrow scalar getter; cannot throw
std::int32_t SessionStateHandle::borrowed_prefix_tokens() const noexcept {
    const auto prefix = state_.borrowed_prefix_tokens();
    // NOLINTNEXTLINE(skippy-no-throwing-accessor): strong-type value() is constexpr noexcept, not std::optional::value()
    return prefix ? prefix->value() : 0;
}

// NOLINTNEXTLINE(skippy-bridge-barrier): nothrow boolean getter; cannot throw
bool SessionStateHandle::reset_required() const noexcept { return state_.reset_required(); }

// NOLINTNEXTLINE(skippy-bridge-barrier): nothrow POD counter getter; cannot throw
SessionVerifyRollbackCounts SessionStateHandle::verify_rollbacks() const noexcept {
    const auto counts = state_.verify_rollbacks();
    return SessionVerifyRollbackCounts{
        .in_place = counts.in_place,
        .checkpointed = counts.checkpointed,
    };
}

SessionTokenHistoryResult SessionStateHandle::token_history() const noexcept {
    return guarded<SessionTokenHistoryResult>([&] {
        const auto history = state_.token_history();
        SessionTokenHistoryResult result{};
        result.status = SessionStateStatus::Ok;
        result.tokens.reserve(history.size());
        std::ranges::for_each(
            history, [&](Token token) { result.tokens.push_back(std::to_underlying(token)); });
        return result;
    });
}

SessionSignalsResult SessionStateHandle::signal_history() const noexcept {
    return guarded<SessionSignalsResult>([&] {
        const auto signals = state_.signal_history();
        SessionSignalsResult result{};
        result.status = SessionStateStatus::Ok;
        result.signals.reserve(signals.size());
        std::ranges::for_each(signals, [&](const skippy::TokenSignal& signal) {
            result.signals.push_back(to_ffi(signal));
        });
        return result;
    });
}

// NOLINTNEXTLINE(skippy-bridge-barrier): nothrow size getter; cannot throw
std::size_t SessionStateHandle::pending_logprobs_count() const noexcept {
    return state_.pending_logprobs().size();
}

SessionStateOpResult
SessionStateHandle::record_decoded_tokens(rust::Slice<const std::int32_t> tokens) noexcept {
    return guarded<SessionStateOpResult>([&] {
        const auto res = state_.record_decoded_tokens(as_tokens(tokens, token_scratch_));
        if (!res) return session_state_failed<SessionStateOpResult>(res.error());
        return SessionStateOpResult{.status = SessionStateStatus::Ok, .error = {}};
    });
}

SessionStateOpResult SessionStateHandle::record_token_signal(TokenSignalRecord signal) noexcept {
    return guarded<SessionStateOpResult>([&] {
        state_.record_token_signal(from_ffi(signal));
        return SessionStateOpResult{.status = SessionStateStatus::Ok, .error = {}};
    });
}

// NOLINTNEXTLINE(skippy-bridge-barrier): delegates to noexcept signal clear; cannot throw
void SessionStateHandle::clear_signals() noexcept { state_.clear_signals(); }

// NOLINTBEGIN(bugprone-easily-swappable-parameters): cxx bridge signature fixed by skippy-sys/src/lib.rs
SessionStateOpResult
SessionStateHandle::record_token_logprobs(std::int32_t sampled_token, float logprob,
                                          rust::Slice<const TokenLogprobEntry> top) noexcept {
    // NOLINTEND(bugprone-easily-swappable-parameters)
    return guarded<SessionStateOpResult>([&] {
        const auto narrowed = skippy::narrow<std::uint32_t>(top.size());
        if (!narrowed) {
            return session_state_failed<SessionStateOpResult>(SessionStateStatus::TopCountTooLarge,
                                                              "requested top_logprobs exceeds "
                                                              "maximum (20)");
        }
        const auto count = skippy::TopLogprobCount::make(*narrowed);
        if (!count) {
            return session_state_failed<SessionStateOpResult>(SessionStateStatus::TopCountTooLarge,
                                                              "requested top_logprobs exceeds "
                                                              "maximum (20)");
        }
        skippy::TokenLogprobs entry{};
        entry.token = skippy::Token{sampled_token};
        entry.logprob = logprob;
        entry.top_count = *narrowed;
        std::ranges::transform(top, entry.top.begin(), [](const TokenLogprobEntry& item) {
            return skippy::TokenLogprob{
                .token = skippy::Token{item.token},
                .logprob = item.logprob,
            };
        });
        state_.record_token_logprobs(entry);
        return SessionStateOpResult{.status = SessionStateStatus::Ok, .error = {}};
    });
}

SessionLogprobsBatchResult SessionStateHandle::take_token_logprobs(std::size_t max_count) noexcept {
    return guarded<SessionLogprobsBatchResult>([&] {
        const auto taken = state_.take_token_logprobs(max_count);
        SessionLogprobsBatchResult result{};
        result.status = SessionStateStatus::Ok;
        result.entries.reserve(taken.size());
        std::ranges::transform(
            taken, std::back_inserter(result.entries),
            [](const skippy::TokenLogprobs& entry) { return to_ffi_session_logprobs(entry); });
        return result;
    });
}

// NOLINTNEXTLINE(skippy-bridge-barrier): delegates to noexcept counter increment; cannot throw
void SessionStateHandle::record_verify_in_place() noexcept { state_.record_verify_in_place(); }

// NOLINTNEXTLINE(skippy-bridge-barrier): delegates to noexcept counter increment; cannot throw
void SessionStateHandle::record_verify_checkpointed() noexcept {
    state_.record_verify_checkpointed();
}

// NOLINTNEXTLINE(skippy-bridge-barrier): delegates to noexcept flag setter; cannot throw
void SessionStateHandle::mark_reset_required() noexcept { state_.mark_reset_required(); }

SessionStateOpResult SessionStateHandle::trim(std::int32_t target) noexcept {
    return guarded<SessionStateOpResult>([&] {
        const auto pos = skippy::SessionPosition::make(target);
        if (!pos) return session_state_failed<SessionStateOpResult>(pos.error());
        const auto trimmed = state_.trim(*pos);
        if (!trimmed) return session_state_failed<SessionStateOpResult>(trimmed.error());
        return SessionStateOpResult{.status = SessionStateStatus::Ok, .error = {}};
    });
}

SessionStateOpResult SessionStateHandle::set_position(std::int32_t target) noexcept {
    return guarded<SessionStateOpResult>([&] {
        const auto pos = skippy::SessionPosition::make(target);
        if (!pos) return session_state_failed<SessionStateOpResult>(pos.error());
        state_.set_position(*pos);
        return SessionStateOpResult{.status = SessionStateStatus::Ok, .error = {}};
    });
}

SessionStateOpResult
SessionStateHandle::restore_prefix(rust::Slice<const std::int32_t> prefix_tokens) noexcept {
    return guarded<SessionStateOpResult>([&] {
        const auto res = state_.restore_prefix(as_tokens(prefix_tokens, token_scratch_));
        if (!res) return session_state_failed<SessionStateOpResult>(res.error());
        return SessionStateOpResult{.status = SessionStateStatus::Ok, .error = {}};
    });
}

SessionStateOpResult
SessionStateHandle::restore_token_history(rust::Slice<const std::int32_t> tokens) noexcept {
    return guarded<SessionStateOpResult>([&] {
        const auto res = state_.restore_token_history(as_tokens(tokens, token_scratch_));
        if (!res) return session_state_failed<SessionStateOpResult>(res.error());
        return SessionStateOpResult{.status = SessionStateStatus::Ok, .error = {}};
    });
}

// NOLINTNEXTLINE(skippy-bridge-barrier): delegates to noexcept reset; cannot throw
void SessionStateHandle::reset() noexcept { state_.reset(); }

// NOLINTNEXTLINE(skippy-bridge-barrier): delegates to noexcept state clear; cannot throw
void SessionStateHandle::clear_for_non_chat_workload() noexcept {
    state_.clear_for_non_chat_workload();
}

// --- Pure Stage Contract Validation (Available in SKIPPY_SYS_CORE_ONLY) ---

namespace {

constexpr StagePlanRejectCode to_plan_reject_code(skippy::StageExecutionError err) noexcept {
    switch (err) {
    case skippy::StageExecutionError::MissingExecutionContract:
        return StagePlanRejectCode::MissingExecutionContract;
    case skippy::StageExecutionError::UnsupportedContractVersion:
        return StagePlanRejectCode::UnsupportedContractVersion;
    case skippy::StageExecutionError::ContractStageRangeMismatch:
        return StagePlanRejectCode::ContractStageRangeMismatch;
    case skippy::StageExecutionError::EmptyParameterName:
        return StagePlanRejectCode::EmptyParameterName;
    case skippy::StageExecutionError::ParametersNotSortedOrUnique:
        return StagePlanRejectCode::ParametersNotSortedOrUnique;
    case skippy::StageExecutionError::InvalidAuxiliaryOffset:
        return StagePlanRejectCode::InvalidAuxiliaryOffset;
    case skippy::StageExecutionError::MissingAuxiliaryProfile:
        return StagePlanRejectCode::MissingAuxiliaryProfile;
    case skippy::StageExecutionError::MissingEmbeddingProfile:
        return StagePlanRejectCode::MissingEmbeddingProfile;
    case skippy::StageExecutionError::ResidentSetMismatch:
        return StagePlanRejectCode::ResidentSetMismatch;
    case skippy::StageExecutionError::RealizedDependencyMismatch:
        return StagePlanRejectCode::RealizedDependencyMismatch;
    case skippy::StageExecutionError::EmptyRequestBatch:
        return StagePlanRejectCode::EmptyRequestBatch;
    case skippy::StageExecutionError::EmptyTokenInput: return StagePlanRejectCode::EmptyTokenInput;
    case skippy::StageExecutionError::TokenCountOverflow:
        return StagePlanRejectCode::TokenCountOverflow;
    case skippy::StageExecutionError::ZeroPosDimensions:
        return StagePlanRejectCode::ZeroPosDimensions;
    case skippy::StageExecutionError::InvalidStageRole:
        return StagePlanRejectCode::InvalidStageRole;
    case skippy::StageExecutionError::ActivationInputRequired:
        return StagePlanRejectCode::ActivationInputRequired;
    case skippy::StageExecutionError::DuplicateLaneSession:
        return StagePlanRejectCode::DuplicateLaneSession;
    case skippy::StageExecutionError::MismatchedContextOrStage:
        return StagePlanRejectCode::MismatchedContextOrStage;
    case skippy::StageExecutionError::InvalidPositionSideband:
        return StagePlanRejectCode::InvalidPositionSideband;
    case skippy::StageExecutionError::PositionOverflow:
        return StagePlanRejectCode::PositionOverflow;
    case skippy::StageExecutionError::OutputCapacityTooSmall:
        return StagePlanRejectCode::OutputCapacityTooSmall;
    case skippy::StageExecutionError::CausalReadoutUnsupported:
        return StagePlanRejectCode::CausalReadoutUnsupported;
    case skippy::StageExecutionError::ReadoutConflictsWithSampling:
        return StagePlanRejectCode::ReadoutConflictsWithSampling;
    case skippy::StageExecutionError::InvalidReadoutRequest:
        return StagePlanRejectCode::InvalidReadoutRequest;
    case skippy::StageExecutionError::ReadoutTokenOutOfVocabulary:
        return StagePlanRejectCode::ReadoutTokenOutOfVocabulary;
    case skippy::StageExecutionError::ExportBatchRequiresUnifiedKv:
        return StagePlanRejectCode::ExportBatchRequiresUnifiedKv;
    case skippy::StageExecutionError::ExportBatchDisallowedForRecurrentOrHybrid:
        return StagePlanRejectCode::ExportBatchDisallowedForRecurrentOrHybrid;
    case skippy::StageExecutionError::ExportBatchExceedsUbatch:
        return StagePlanRejectCode::ExportBatchExceedsUbatch;
    case skippy::StageExecutionError::IncompatibleBatchFrontier:
        return StagePlanRejectCode::IncompatibleBatchFrontier;
    case skippy::StageExecutionError::InvalidTokenAxis:
        return StagePlanRejectCode::InvalidTokenAxis;
    case skippy::StageExecutionError::ExportTensorShapeMismatch:
        return StagePlanRejectCode::ExportTensorShapeMismatch;
    case skippy::StageExecutionError::InvalidActivationLayout:
        return StagePlanRejectCode::InvalidActivationLayout;
    }
    return StagePlanRejectCode::None;
}

constexpr const char* describe_stage_plan_error(skippy::StageExecutionError err) noexcept {
    switch (err) {
    case skippy::StageExecutionError::MissingExecutionContract:
        return "stage execution contract is missing";
    case skippy::StageExecutionError::UnsupportedContractVersion:
        return "stage execution contract version is unsupported";
    case skippy::StageExecutionError::ContractStageRangeMismatch:
        return "stage execution contract layer range mismatches stage";
    case skippy::StageExecutionError::EmptyParameterName:
        return "stage execution contract contains an empty parameter name";
    case skippy::StageExecutionError::ParametersNotSortedOrUnique:
        return "stage execution contract parameters must be sorted and unique";
    case skippy::StageExecutionError::InvalidAuxiliaryOffset:
        return "stage execution contract auxiliary profile offsets must be dense";
    case skippy::StageExecutionError::MissingAuxiliaryProfile:
        return "stage execution contract lacks the requested auxiliary profile";
    case skippy::StageExecutionError::MissingEmbeddingProfile:
        return "stage execution contract lacks the decoder embedding profile";
    case skippy::StageExecutionError::ResidentSetMismatch:
        return "stage resident tensors do not match the admitted execution contract";
    case skippy::StageExecutionError::RealizedDependencyMismatch:
        return "realized graph dependencies do not match the admitted execution contract";
    case skippy::StageExecutionError::EmptyRequestBatch: return "execution request batch is empty";
    case skippy::StageExecutionError::EmptyTokenInput: return "token input must not be empty";
    case skippy::StageExecutionError::TokenCountOverflow:
        return "token count exceeds execution limits";
    case skippy::StageExecutionError::ZeroPosDimensions:
        return "model position dimensions per embedding must be positive";
    case skippy::StageExecutionError::InvalidStageRole:
        return "stage role cannot execute the requested token-only batch";
    case skippy::StageExecutionError::ActivationInputRequired:
        return "non-source filtered stage requires an activation frame input";
    case skippy::StageExecutionError::DuplicateLaneSession:
        return "batched execution requires unique session handles";
    case skippy::StageExecutionError::MismatchedContextOrStage:
        return "batch item context or stage model id mismatches target";
    case skippy::StageExecutionError::InvalidPositionSideband:
        return "position sideband length does not match token_count * pos_per_embd";
    case skippy::StageExecutionError::PositionOverflow:
        return "session position exceeds 32-bit range";
    case skippy::StageExecutionError::OutputCapacityTooSmall:
        return "output buffer capacity is smaller than required";
    case skippy::StageExecutionError::CausalReadoutUnsupported:
        return "model does not support causal token-probability readouts";
    case skippy::StageExecutionError::ReadoutConflictsWithSampling:
        return "causal readout and last-token sampling are mutually exclusive";
    case skippy::StageExecutionError::InvalidReadoutRequest:
        return "causal readout token selection is empty or exceeds bound";
    case skippy::StageExecutionError::ReadoutTokenOutOfVocabulary:
        return "causal readout token is outside model vocabulary";
    case skippy::StageExecutionError::ExportBatchRequiresUnifiedKv:
        return "batched activation exports require a unified KV cache";
    case skippy::StageExecutionError::ExportBatchDisallowedForRecurrentOrHybrid:
        return "recurrent and hybrid stages cannot batch activation exports";
    case skippy::StageExecutionError::ExportBatchExceedsUbatch:
        return "exporting iteration batch exceeds native microbatch capacity";
    case skippy::StageExecutionError::IncompatibleBatchFrontier:
        return "batched activation frontier descriptors are incompatible";
    case skippy::StageExecutionError::InvalidTokenAxis:
        return "activation export has an invalid token axis";
    case skippy::StageExecutionError::ExportTensorShapeMismatch:
        return "live export tensor shape does not match activation descriptor";
    case skippy::StageExecutionError::InvalidActivationLayout:
        return "activation frame layout validation failed";
    }
    return "stage execution plan rejected";
}

struct ConvertedExecutionFailure {
    ExecutionStatus status = ExecutionStatus::InvalidArgument;
    StagePlanRejectCode plan_error = StagePlanRejectCode::None;
    std::string message;
};

template <typename Result>
Result execution_failed(ExecutionStatus status, StagePlanRejectCode plan_error,
                        std::string_view message) noexcept {
    Result result{};
    result.status = status;
    result.plan_error = plan_error;
    result.error =
        message.empty() ? rust::String{} : rust::String::lossy(message.data(), message.size());
    return result;
}

template <typename Result>
Result execution_failed(const ConvertedExecutionFailure& failure) noexcept {
    return execution_failed<Result>(failure.status, failure.plan_error, failure.message);
}

constexpr skippy::LayerRange from_ffi_layer_range(StageLayerRange range) noexcept {
    return skippy::LayerRange{.start = range.start, .end = range.end};
}

std::expected<skippy::ExecutionProfileSelection, ConvertedExecutionFailure>
from_ffi_profile_selection(ExecutionProfileKind kind, std::int32_t auxiliary_offset) {
    switch (kind) {
    case ExecutionProfileKind::Decoder: return skippy::ExecutionProfileSelection::decoder();
    case ExecutionProfileKind::DecoderEmbeddings:
        return skippy::ExecutionProfileSelection::decoder_embeddings();
    case ExecutionProfileKind::Auxiliary: {
        const auto selected = skippy::ExecutionProfileSelection::auxiliary(auxiliary_offset);
        if (!selected) {
            return std::unexpected(ConvertedExecutionFailure{
                .status = ExecutionStatus::ContractValidationFailed,
                .plan_error = to_plan_reject_code(selected.error()),
                .message = std::string{describe_stage_plan_error(selected.error())},
            });
        }
        return *selected;
    }
    }
    return std::unexpected(ConvertedExecutionFailure{
        .status = ExecutionStatus::InvalidArgument,
        .plan_error = StagePlanRejectCode::None,
        .message = "unknown stage execution profile kind",
    });
}

std::vector<std::string_view> to_string_views(rust::Slice<const rust::Str> values) {
    std::vector<std::string_view> views;
    views.reserve(values.size());
    std::ranges::transform(values, std::back_inserter(views), [](const rust::Str& item) {
        return std::string_view{item.data(), item.size()};
    });
    return views;
}

std::expected<std::span<const std::string_view>, ConvertedExecutionFailure> slice_contract_views(
    std::span<const std::string_view> all_views,
    std::size_t start, // NOLINT(bugprone-easily-swappable-parameters): bounds checked immediately
    std::size_t len) {
    if (start > all_views.size() || len > all_views.size() - start) {
        return std::unexpected(ConvertedExecutionFailure{
            .status = ExecutionStatus::InvalidArgument,
            .plan_error = StagePlanRejectCode::None,
            .message = "stage execution contract string slice is out of range",
        });
    }
    return all_views.subspan(start, len);
}

struct ConvertedStageContract {
    std::vector<std::string_view> all_strings;
    std::vector<skippy::StageExecutionContract::AuxiliarySpec> aux_specs;
    std::optional<skippy::StageExecutionContract> contract;
};

std::expected<ConvertedStageContract, ConvertedExecutionFailure>
from_ffi_stage_contract(bool has_contract, const StageExecutionContractRecord& rec,
                        rust::Slice<const rust::Str> contract_strs,
                        rust::Slice<const StageContractAuxRange> contract_aux) {
    ConvertedStageContract out;
    if (!has_contract) return out;

    out.all_strings = to_string_views(contract_strs);
    const std::span<const std::string_view> all_views{out.all_strings};

    const auto decoder_views = slice_contract_views(all_views, rec.decoder_start, rec.decoder_len);
    if (!decoder_views) return std::unexpected(decoder_views.error());

    std::optional<std::span<const std::string_view>> embeddings_views;
    if (rec.has_decoder_embeddings) {
        const auto slice =
            slice_contract_views(all_views, rec.embeddings_start, rec.embeddings_len);
        if (!slice) return std::unexpected(slice.error());
        embeddings_views = *slice;
    }

    std::optional<std::span<const std::string_view>> borrowed_views;
    if (rec.has_borrowed) {
        const auto slice = slice_contract_views(all_views, rec.borrowed_start, rec.borrowed_len);
        if (!slice) return std::unexpected(slice.error());
        borrowed_views = *slice;
    }

    if (rec.aux_start > contract_aux.size() || rec.aux_len > contract_aux.size() - rec.aux_start) {
        return std::unexpected(ConvertedExecutionFailure{
            .status = ExecutionStatus::InvalidArgument,
            .plan_error = StagePlanRejectCode::None,
            .message = "stage execution contract auxiliary range is out of range",
        });
    }
    out.aux_specs.reserve(rec.aux_len);
    const auto aux_slice =
        std::span<const StageContractAuxRange>{contract_aux.data(), contract_aux.size()}.subspan(
            rec.aux_start, rec.aux_len);
    for (const StageContractAuxRange& aux : aux_slice) {
        const auto params = slice_contract_views(all_views, aux.start, aux.len);
        if (!params) return std::unexpected(params.error());
        out.aux_specs.push_back(skippy::StageExecutionContract::AuxiliarySpec{
            .offset = aux.offset,
            .parameters = *params,
        });
    }

    auto built = skippy::StageExecutionContract::make(skippy::StageExecutionContract::Spec{
        .version = rec.version,
        .range = from_ffi_layer_range(rec.range),
        .decoder = *decoder_views,
        .decoder_embeddings = embeddings_views,
        .auxiliary = out.aux_specs,
        .borrowed = borrowed_views,
    });
    if (!built) {
        return std::unexpected(ConvertedExecutionFailure{
            .status = ExecutionStatus::ContractValidationFailed,
            .plan_error = to_plan_reject_code(built.error()),
            .message = std::string{describe_stage_plan_error(built.error())},
        });
    }
    out.contract = std::move(*built);
    return out;
}

std::expected<skippy::ActivationIdentity, ConvertedExecutionFailure>
from_ffi_identity(const std::array<std::uint8_t, 32>& bytes) {
    const auto id = skippy::ActivationIdentity::from_bytes(std::span{bytes});
    if (!id) {
        return std::unexpected(ConvertedExecutionFailure{
            .status = ExecutionStatus::FrameValidationFailed,
            .plan_error = StagePlanRejectCode::InvalidActivationLayout,
            .message = "invalid 32-byte activation identity",
        });
    }
    return *id;
}

std::expected<skippy::ActivationBlockSpec, ConvertedExecutionFailure>
from_ffi_block_spec(const ActivationBlockSpecRecord& rec) {
    const auto spec =
        skippy::ActivationBlockSpec::make(rec.ggml_type_id, rec.block_size, rec.type_bytes);
    if (!spec) {
        return std::unexpected(ConvertedExecutionFailure{
            .status = ExecutionStatus::FrameValidationFailed,
            .plan_error = StagePlanRejectCode::InvalidActivationLayout,
            .message = "activation block_size and type_bytes must be positive",
        });
    }
    return *spec;
}

std::expected<skippy::ActivationPartDescriptor, ConvertedExecutionFailure>
from_ffi_part_desc(const ActivationPartDescRecord& rec) {
    const auto identity = from_ffi_identity(rec.identity);
    if (!identity) return std::unexpected(identity.error());
    const auto block = from_ffi_block_spec(rec.block_spec);
    if (!block) return std::unexpected(block.error());
    const auto rank = skippy::ActivationPartRank::make(rec.rank);
    if (!rank) {
        return std::unexpected(ConvertedExecutionFailure{
            .status = ExecutionStatus::FrameValidationFailed,
            .plan_error = StagePlanRejectCode::InvalidActivationLayout,
            .message = "activation part rank must be in [1, 4]",
        });
    }
    const auto token_axis = skippy::TokenAxis::make(rec.token_axis, *rank);
    if (!token_axis) {
        return std::unexpected(ConvertedExecutionFailure{
            .status = ExecutionStatus::FrameValidationFailed,
            .plan_error = StagePlanRejectCode::InvalidTokenAxis,
            .message = "activation part token axis must be in [0, rank)",
        });
    }
    return skippy::ActivationPartDescriptor{
        .identity = *identity,
        .block_spec = *block,
        .rank = *rank,
        .token_axis = *token_axis,
        .optional = rec.optional,
        .dimensions = rec.dimensions,
        .byte_strides = rec.byte_strides,
        .payload_offset = rec.payload_offset,
        .payload_bytes = rec.payload_bytes,
    };
}

std::expected<skippy::ActivationFrameDescriptor, ConvertedExecutionFailure>
from_ffi_frame_desc(const ActivationFrameDescRecord& rec) {
    const auto frontier = from_ffi_identity(rec.frontier_identity);
    if (!frontier) return std::unexpected(frontier.error());

    std::vector<skippy::ActivationPartDescriptor> parts;
    parts.reserve(rec.parts.size());
    for (const ActivationPartDescRecord& part : rec.parts) {
        auto parsed = from_ffi_part_desc(part);
        if (!parsed) return std::unexpected(parsed.error());
        parts.push_back(*parsed);
    }
    return skippy::ActivationFrameDescriptor::from_spec(skippy::ActivationFrameDescriptor::Spec{
        .version = rec.version,
        .producer_stage_index = rec.producer_stage_index,
        .layer_start = rec.layer_start,
        .layer_end = rec.layer_end,
        .token_count = rec.token_count,
        .sequence_count = rec.sequence_count,
        .frontier_identity = *frontier,
        .parts = std::move(parts),
        .payload_bytes = rec.payload_bytes,
    });
}

} // namespace

// NOLINTBEGIN(bugprone-easily-swappable-parameters): cxx bridge signature fixed by skippy-sys/src/lib.rs
ExecutionOpResult
validate_stage_contract(const StageContractValidationInputsRecord& inputs,
                        rust::Slice<const rust::Str> contract_strs,
                        rust::Slice<const StageContractAuxRange> contract_aux,
                        rust::Slice<const rust::Str> resident_tensor_names,
                        rust::Slice<const rust::Str> realized_parameters) noexcept {
    // NOLINTEND(bugprone-easily-swappable-parameters)
    return guarded<ExecutionOpResult>([&] {
        auto contract = from_ffi_stage_contract(inputs.has_contract, inputs.contract, contract_strs,
                                                contract_aux);
        if (!contract) return execution_failed<ExecutionOpResult>(contract.error());

        const auto profile =
            from_ffi_profile_selection(inputs.profile_kind, inputs.auxiliary_offset);
        if (!profile) return execution_failed<ExecutionOpResult>(profile.error());

        const auto resident = to_string_views(resident_tensor_names);
        const auto realized = to_string_views(realized_parameters);

        const skippy::ExecutionDependencyCheckInputs check_inputs{
            .stage_range = from_ffi_layer_range(inputs.stage_range),
            .contract = contract->contract.has_value()
                            ? std::optional<std::reference_wrapper<
                                  const skippy::StageExecutionContract>>{*contract->contract}
                            : std::nullopt,
            .profile = *profile,
            .resident_tensor_names = resident,
            .realized_parameters = realized,
        };
        const auto valid = skippy::validate_execution_dependencies(check_inputs);
        if (!valid) {
            return execution_failed<ExecutionOpResult>(ExecutionStatus::ContractValidationFailed,
                                                       to_plan_reject_code(valid.error()),
                                                       describe_stage_plan_error(valid.error()));
        }
        return ExecutionOpResult{
            .status = ExecutionStatus::Ok,
            .plan_error = StagePlanRejectCode::None,
            .error = {},
        };
    });
}

// --- VerifyCheckpointPool, VerifyWindowLedger & MtpPrefixState (pure skippy_core) ---

VerifyCheckpointCreateResult new_verify_checkpoint() noexcept {
    return guarded<VerifyCheckpointCreateResult>([] {
        return VerifyCheckpointCreateResult{
            .status = VerifyWindowStatus::Ok,
            .checkpoint = std::make_unique<VerifyCheckpointHandle>(),
            .error = {},
        };
    });
}

// NOLINTBEGIN(bugprone-easily-swappable-parameters): distinct caller slices fixed by cxx bridge signature
VerifyWindowOpResult VerifyCheckpointHandle::record_inputs(
    const VerifyCheckpointInputSpecRecord& spec, rust::Slice<const std::int32_t> token_ids,
    rust::Slice<const std::uint8_t> desc_bytes, rust::Slice<const std::uint8_t> payload) noexcept {
    // NOLINTEND(bugprone-easily-swappable-parameters)
    return guarded<VerifyWindowOpResult>([&] {
        const auto bounds = from_ffi_verify_bounds(spec);
        if (!bounds) return verify_window_failed<VerifyWindowOpResult>(bounds.error());
        const auto tok_span =
            token_ids.empty() ? std::span<const Token>{} : as_tokens(token_ids, token_scratch_);
        const skippy::VerifyActivationInput activation{
            .present = spec.has_activation,
            .desc_bytes = as_const_bytes(desc_bytes),
            .payload = as_const_bytes(payload),
        };
        checkpoint_.record_inputs(*bounds, tok_span, activation);
        return VerifyWindowOpResult{.status = VerifyWindowStatus::Ok, .error = {}};
    });
}

VerifyWindowOpResult
VerifyCheckpointHandle::assign_state(rust::Slice<const std::uint8_t> bytes) noexcept {
    return guarded<VerifyWindowOpResult>([&] {
        checkpoint_.assign_state(as_const_bytes(bytes));
        return VerifyWindowOpResult{.status = VerifyWindowStatus::Ok, .error = {}};
    });
}

VerifyWindowOpResult VerifyCheckpointHandle::set_state_offset(std::size_t offset) noexcept {
    return guarded<VerifyWindowOpResult>([&] {
        const auto res = checkpoint_.set_state_offset(offset);
        if (!res) return verify_window_failed<VerifyWindowOpResult>(res.error());
        return VerifyWindowOpResult{.status = VerifyWindowStatus::Ok, .error = {}};
    });
}

// NOLINTNEXTLINE(skippy-bridge-barrier): delegates to noexcept reset_for_reuse; cannot throw
void VerifyCheckpointHandle::reset_for_reuse() noexcept { checkpoint_.reset_for_reuse(); }

// NOLINTNEXTLINE(skippy-bridge-barrier): noexcept POD metadata snapshot; cannot throw
VerifyCheckpointMetaRecord VerifyCheckpointHandle::meta() const noexcept {
    return to_ffi_checkpoint_meta(checkpoint_);
}

// NOLINTNEXTLINE(skippy-bridge-barrier): noexcept non-allocating span view; cannot throw
rust::Slice<const std::uint8_t> VerifyCheckpointHandle::state() const noexcept {
    return slice_from_bytes(checkpoint_.state());
}

// NOLINTNEXTLINE(skippy-bridge-barrier): noexcept non-allocating span view; cannot throw
rust::Slice<const std::int32_t> VerifyCheckpointHandle::token_ids() const noexcept {
    return slice_from_tokens(checkpoint_.token_ids());
}

// NOLINTNEXTLINE(skippy-bridge-barrier): noexcept non-allocating span view; cannot throw
rust::Slice<const std::uint8_t> VerifyCheckpointHandle::input_desc_bytes() const noexcept {
    return slice_from_bytes(checkpoint_.input_desc_bytes());
}

// NOLINTNEXTLINE(skippy-bridge-barrier): noexcept non-allocating span view; cannot throw
rust::Slice<const std::uint8_t> VerifyCheckpointHandle::input_payload() const noexcept {
    return slice_from_bytes(checkpoint_.input_payload());
}

VerifyReplayRangeResult
VerifyCheckpointHandle::replay_token_range(std::int32_t target) const noexcept {
    return guarded<VerifyReplayRangeResult>([&] { return replay_range_of(checkpoint_, target); });
}

VerifyCheckpointPoolCreateResult new_verify_checkpoint_pool() noexcept {
    return guarded<VerifyCheckpointPoolCreateResult>([] {
        return VerifyCheckpointPoolCreateResult{
            .status = VerifyWindowStatus::Ok,
            .pool = std::make_unique<VerifyCheckpointPoolHandle>(),
            .error = {},
        };
    });
}

VerifyCheckpointPoolCreateResult
new_verify_checkpoint_pool_with_limits(VerifyCheckpointPoolConfigRecord config) noexcept {
    return guarded<VerifyCheckpointPoolCreateResult>([&] {
        const auto limits =
            skippy::VerifyCheckpointPoolLimits::make(skippy::VerifyCheckpointPoolConfig{
                .max_active = config.max_active,
                .max_pool_depth = config.max_pool_depth,
            });
        if (!limits) return verify_window_failed<VerifyCheckpointPoolCreateResult>(limits.error());
        return VerifyCheckpointPoolCreateResult{
            .status = VerifyWindowStatus::Ok,
            .pool = std::make_unique<VerifyCheckpointPoolHandle>(*limits),
            .error = {},
        };
    });
}

VerifyCheckpointCreateResult VerifyCheckpointPoolHandle::acquire() noexcept {
    return guarded<VerifyCheckpointCreateResult>([&] {
        return VerifyCheckpointCreateResult{
            .status = VerifyWindowStatus::Ok,
            .checkpoint = std::make_unique<VerifyCheckpointHandle>(pool_.acquire()),
            .error = {},
        };
    });
}

VerifyWindowOpResult
VerifyCheckpointPoolHandle::recycle(std::unique_ptr<VerifyCheckpointHandle> checkpoint) noexcept {
    return guarded<VerifyWindowOpResult>([&] {
        if (!checkpoint) {
            return verify_window_failed<VerifyWindowOpResult>(
                skippy::VerifyWindowError::EmptyWindow, "verify checkpoint handle is null");
        }
        pool_.recycle(checkpoint->release_owned());
        return VerifyWindowOpResult{.status = VerifyWindowStatus::Ok, .error = {}};
    });
}

VerifyWindowOpResult VerifyCheckpointPoolHandle::push_checkpoint(
    std::unique_ptr<VerifyCheckpointHandle> checkpoint) noexcept {
    return guarded<VerifyWindowOpResult>([&] {
        if (!checkpoint) {
            return verify_window_failed<VerifyWindowOpResult>(
                skippy::VerifyWindowError::EmptyWindow, "verify checkpoint handle is null");
        }
        skippy::VerifyCheckpoint owned = checkpoint->release_owned();
        auto slot = skippy::VerifyCheckpointSlot::make(std::move(owned));
        if (!slot) {
            return verify_window_failed<VerifyWindowOpResult>(slot.error());
        }
        const auto pushed = pool_.push(std::move(*slot));
        if (!pushed) return verify_window_failed<VerifyWindowOpResult>(pushed.error());
        return VerifyWindowOpResult{.status = VerifyWindowStatus::Ok, .error = {}};
    });
}

// NOLINTBEGIN(bugprone-easily-swappable-parameters): distinct caller slices fixed by cxx bridge signature
VerifyWindowOpResult VerifyCheckpointPoolHandle::record_parts(
    const VerifyCheckpointRecordPartsSpecRecord& spec, rust::Slice<const std::int32_t> token_ids,
    rust::Slice<const std::uint8_t> state, rust::Slice<const std::uint8_t> desc_bytes,
    rust::Slice<const std::uint8_t> payload) noexcept {
    // NOLINTEND(bugprone-easily-swappable-parameters)
    return guarded<VerifyWindowOpResult>([&] {
        const auto bounds = from_ffi_verify_bounds(spec);
        if (!bounds) return verify_window_failed<VerifyWindowOpResult>(bounds.error());
        skippy::VerifyCheckpoint cp = pool_.acquire();
        const auto tok_span =
            token_ids.empty() ? std::span<const Token>{} : as_tokens(token_ids, token_scratch_);
        cp.record_inputs(*bounds, tok_span,
                         skippy::VerifyActivationInput{
                             .present = spec.has_activation,
                             .desc_bytes = as_const_bytes(desc_bytes),
                             .payload = as_const_bytes(payload),
                         });
        if (const auto off = cp.set_state_offset(spec.state_offset); !off) {
            pool_.recycle(std::move(cp));
            return verify_window_failed<VerifyWindowOpResult>(off.error());
        }
        cp.assign_state(as_const_bytes(state));
        auto slot = skippy::VerifyCheckpointSlot::make(std::move(cp));
        if (!slot) {
            return verify_window_failed<VerifyWindowOpResult>(slot.error());
        }
        const auto pushed = pool_.push(std::move(*slot));
        if (!pushed) return verify_window_failed<VerifyWindowOpResult>(pushed.error());
        return VerifyWindowOpResult{.status = VerifyWindowStatus::Ok, .error = {}};
    });
}

VerifyWindowOpResult
VerifyCheckpointPoolHandle::retire_exact(VerifyWindowBoundsRecord bounds) noexcept {
    return guarded<VerifyWindowOpResult>([&] {
        const auto parsed = from_ffi_verify_bounds(bounds);
        if (!parsed) return verify_window_failed<VerifyWindowOpResult>(parsed.error());
        const auto res = pool_.retire_exact(*parsed);
        if (!res) return verify_window_failed<VerifyWindowOpResult>(res.error());
        return VerifyWindowOpResult{.status = VerifyWindowStatus::Ok, .error = {}};
    });
}

VerifyFindSlotResult
VerifyCheckpointPoolHandle::find_restore_index(std::int32_t target) const noexcept {
    return guarded<VerifyFindSlotResult>([&] {
        const auto pos = skippy::SessionPosition::make(target);
        if (!pos) {
            return verify_window_failed<VerifyFindSlotResult>(
                skippy::VerifyWindowError::RollbackPastStart);
        }
        const auto found = pool_.find_restore(*pos);
        if (!found) {
            return VerifyFindSlotResult{
                .status = VerifyWindowStatus::Ok,
                .found = false,
                .index = 0U,
                .meta = VerifyCheckpointMetaRecord{},
                .error = {},
            };
        }
        const auto slots = pool_.active_slots();
        const skippy::VerifyCheckpointSlot* const ptr = &found->get();
        const auto idx = skippy::narrow<std::size_t>(ptr - slots.data());
        if (!idx || *idx >= slots.size()) {
            return verify_window_failed<VerifyFindSlotResult>(
                skippy::VerifyWindowError::CheckpointNotFound);
        }
        return VerifyFindSlotResult{
            .status = VerifyWindowStatus::Ok,
            .found = true,
            .index = *idx,
            .meta = to_ffi_slot_meta(*ptr),
            .error = {},
        };
    });
}

// NOLINTBEGIN(skippy-bridge-barrier): noexcept bounds-checked metadata and non-allocating span views; cannot throw
VerifyCheckpointMetaRecord VerifyCheckpointPoolHandle::slot_meta(std::size_t index) const noexcept {
    const auto slots = pool_.active_slots();
    if (index >= slots.size()) return VerifyCheckpointMetaRecord{};
    return to_ffi_slot_meta(slots[index]);
}

rust::Slice<const std::uint8_t>
VerifyCheckpointPoolHandle::slot_state(std::size_t index) const noexcept {
    const auto slots = pool_.active_slots();
    if (index >= slots.size()) return {};
    return slice_from_bytes(slots[index].state());
}

rust::Slice<const std::int32_t>
VerifyCheckpointPoolHandle::slot_token_ids(std::size_t index) const noexcept {
    const auto slots = pool_.active_slots();
    if (index >= slots.size()) return {};
    return slice_from_tokens(slots[index].token_ids());
}

rust::Slice<const std::uint8_t>
VerifyCheckpointPoolHandle::slot_input_desc_bytes(std::size_t index) const noexcept {
    const auto slots = pool_.active_slots();
    if (index >= slots.size()) return {};
    return slice_from_bytes(slots[index].input_desc_bytes());
}

rust::Slice<const std::uint8_t>
VerifyCheckpointPoolHandle::slot_input_payload(std::size_t index) const noexcept {
    const auto slots = pool_.active_slots();
    if (index >= slots.size()) return {};
    return slice_from_bytes(slots[index].input_payload());
}
// NOLINTEND(skippy-bridge-barrier)

VerifyReplayRangeResult
VerifyCheckpointPoolHandle::slot_replay_token_range(std::size_t index,
                                                    std::int32_t target) const noexcept {
    return guarded<VerifyReplayRangeResult>([&] {
        const auto slots = pool_.active_slots();
        if (index >= slots.size()) {
            return verify_window_failed<VerifyReplayRangeResult>(
                skippy::VerifyWindowError::CheckpointNotFound);
        }
        return replay_range_of(slots[index].checkpoint(), target);
    });
}

// NOLINTNEXTLINE(skippy-bridge-barrier): delegates to noexcept clear; cannot throw
void VerifyCheckpointPoolHandle::clear() noexcept { pool_.clear(); }

// NOLINTNEXTLINE(skippy-bridge-barrier): noexcept scalar getter; cannot throw
std::size_t VerifyCheckpointPoolHandle::active_count() const noexcept {
    return pool_.active_count();
}

// NOLINTNEXTLINE(skippy-bridge-barrier): noexcept scalar getter; cannot throw
std::size_t VerifyCheckpointPoolHandle::pooled_count() const noexcept {
    return pool_.pooled_count();
}

// NOLINTNEXTLINE(skippy-bridge-barrier): noexcept scalar getter; cannot throw
std::size_t VerifyCheckpointPoolHandle::active_limit() const noexcept {
    return pool_.active_limit();
}

// NOLINTNEXTLINE(skippy-bridge-barrier): noexcept scalar getter; cannot throw
std::size_t VerifyCheckpointPoolHandle::pool_depth_limit() const noexcept {
    return pool_.pool_depth_limit();
}

VerifyWindowLedgerCreateResult new_verify_window_ledger() noexcept {
    return guarded<VerifyWindowLedgerCreateResult>([] {
        return VerifyWindowLedgerCreateResult{
            .status = VerifyWindowStatus::Ok,
            .ledger = std::make_unique<VerifyWindowLedgerHandle>(),
            .error = {},
        };
    });
}

VerifyWindowPlanResult
VerifyWindowLedgerHandle::begin_window(const VerifyBeginWindowSpecRecord& spec) noexcept {
    return guarded<VerifyWindowPlanResult>([&] {
        const auto pos = skippy::SessionPosition::make(spec.current_pos);
        if (!pos) {
            return verify_window_failed<VerifyWindowPlanResult>(
                skippy::VerifyWindowError::PositionOverflow);
        }
        const auto bounds = from_ffi_verify_bounds(spec.bounds);
        if (!bounds) return verify_window_failed<VerifyWindowPlanResult>(bounds.error());
        const auto plan =
            tracker_.begin_window(*pos, *bounds, from_ffi_eligibility(spec.eligibility));
        if (!plan) return verify_window_failed<VerifyWindowPlanResult>(plan.error());
        return VerifyWindowPlanResult{
            .status = VerifyWindowStatus::Ok,
            .plan =
                VerifyWindowPlanRecord{
                    .mode = to_ffi_verify_mode(plan->mode),
                    .has_settle_window = plan->settle_inplace_window.has_value(),
                    .settle_window = plan->settle_inplace_window.has_value()
                                         ? to_ffi_verify_bounds(*plan->settle_inplace_window)
                                         : VerifyWindowBoundsRecord{},
                },
            .error = {},
        };
    });
}

VerifyCheckpointCreateResult VerifyWindowLedgerHandle::acquire_checkpoint() noexcept {
    return guarded<VerifyCheckpointCreateResult>([&] {
        return VerifyCheckpointCreateResult{
            .status = VerifyWindowStatus::Ok,
            .checkpoint = std::make_unique<VerifyCheckpointHandle>(tracker_.acquire_checkpoint()),
            .error = {},
        };
    });
}

VerifyWindowOpResult VerifyWindowLedgerHandle::recycle_checkpoint(
    std::unique_ptr<VerifyCheckpointHandle> checkpoint) noexcept {
    return guarded<VerifyWindowOpResult>([&] {
        if (!checkpoint) {
            return verify_window_failed<VerifyWindowOpResult>(
                skippy::VerifyWindowError::EmptyWindow, "verify checkpoint handle is null");
        }
        tracker_.recycle_checkpoint(checkpoint->release_owned());
        return VerifyWindowOpResult{.status = VerifyWindowStatus::Ok, .error = {}};
    });
}

// NOLINTBEGIN(bugprone-easily-swappable-parameters): distinct caller slices fixed by cxx bridge signature
VerifyWindowOpResult VerifyWindowLedgerHandle::record_inplace(
    const VerifyCheckpointInputSpecRecord& spec, rust::Slice<const std::int32_t> token_ids,
    rust::Slice<const std::uint8_t> desc_bytes, rust::Slice<const std::uint8_t> payload) noexcept {
    // NOLINTEND(bugprone-easily-swappable-parameters)
    return guarded<VerifyWindowOpResult>([&] {
        const auto bounds = from_ffi_verify_bounds(spec);
        if (!bounds) return verify_window_failed<VerifyWindowOpResult>(bounds.error());
        const auto tok_span =
            token_ids.empty() ? std::span<const Token>{} : as_tokens(token_ids, token_scratch_);
        tracker_.record_inplace(*bounds, tok_span,
                                skippy::VerifyActivationInput{
                                    .present = spec.has_activation,
                                    .desc_bytes = as_const_bytes(desc_bytes),
                                    .payload = as_const_bytes(payload),
                                });
        return VerifyWindowOpResult{.status = VerifyWindowStatus::Ok, .error = {}};
    });
}

VerifyBoolResult
VerifyWindowLedgerHandle::should_settle_inplace(std::int32_t current_pos) const noexcept {
    return guarded<VerifyBoolResult>([&] {
        const auto pos = skippy::SessionPosition::make(current_pos);
        if (!pos) {
            return verify_window_failed<VerifyBoolResult>(
                skippy::VerifyWindowError::PositionOverflow);
        }
        return VerifyBoolResult{
            .status = VerifyWindowStatus::Ok,
            .value = tracker_.should_settle_inplace(*pos),
            .error = {},
        };
    });
}

VerifyWindowOpResult VerifyWindowLedgerHandle::settle_inplace_to_checkpoint(
    std::unique_ptr<VerifyCheckpointHandle> settled) noexcept {
    return guarded<VerifyWindowOpResult>([&] {
        if (!settled) {
            return verify_window_failed<VerifyWindowOpResult>(
                skippy::VerifyWindowError::EmptyWindow, "verify checkpoint handle is null");
        }
        const auto res = tracker_.settle_inplace_to_checkpoint(settled->release_owned());
        if (!res) return verify_window_failed<VerifyWindowOpResult>(res.error());
        return VerifyWindowOpResult{.status = VerifyWindowStatus::Ok, .error = {}};
    });
}

VerifyWindowOpResult VerifyWindowLedgerHandle::settle_inplace_with_state(
    rust::Slice<const std::uint8_t> state) noexcept {
    return guarded<VerifyWindowOpResult>([&] {
        skippy::VerifyCheckpoint settled = tracker_.acquire_checkpoint();
        settled.assign_state(as_const_bytes(state));
        const auto res = tracker_.settle_inplace_to_checkpoint(std::move(settled));
        if (!res) return verify_window_failed<VerifyWindowOpResult>(res.error());
        return VerifyWindowOpResult{.status = VerifyWindowStatus::Ok, .error = {}};
    });
}

VerifyWindowOpResult VerifyWindowLedgerHandle::push_checkpoint(
    std::unique_ptr<VerifyCheckpointHandle> checkpoint) noexcept {
    return guarded<VerifyWindowOpResult>([&] {
        if (!checkpoint) {
            return verify_window_failed<VerifyWindowOpResult>(
                skippy::VerifyWindowError::EmptyWindow, "verify checkpoint handle is null");
        }
        const auto res = tracker_.push_checkpoint(checkpoint->release_owned());
        if (!res) return verify_window_failed<VerifyWindowOpResult>(res.error());
        return VerifyWindowOpResult{.status = VerifyWindowStatus::Ok, .error = {}};
    });
}

// NOLINTBEGIN(bugprone-easily-swappable-parameters): distinct caller slices fixed by cxx bridge signature
VerifyWindowOpResult VerifyWindowLedgerHandle::push_checkpoint_parts(
    const VerifyCheckpointRecordPartsSpecRecord& spec, rust::Slice<const std::int32_t> token_ids,
    rust::Slice<const std::uint8_t> state, rust::Slice<const std::uint8_t> desc_bytes,
    rust::Slice<const std::uint8_t> payload) noexcept {
    // NOLINTEND(bugprone-easily-swappable-parameters)
    return guarded<VerifyWindowOpResult>([&] {
        const auto bounds = from_ffi_verify_bounds(spec);
        if (!bounds) return verify_window_failed<VerifyWindowOpResult>(bounds.error());
        skippy::VerifyCheckpoint cp = tracker_.acquire_checkpoint();
        const auto tok_span =
            token_ids.empty() ? std::span<const Token>{} : as_tokens(token_ids, token_scratch_);
        cp.record_inputs(*bounds, tok_span,
                         skippy::VerifyActivationInput{
                             .present = spec.has_activation,
                             .desc_bytes = as_const_bytes(desc_bytes),
                             .payload = as_const_bytes(payload),
                         });
        if (const auto off = cp.set_state_offset(spec.state_offset); !off) {
            tracker_.recycle_checkpoint(std::move(cp));
            return verify_window_failed<VerifyWindowOpResult>(off.error());
        }
        cp.assign_state(as_const_bytes(state));
        const auto res = tracker_.push_checkpoint(std::move(cp));
        if (!res) return verify_window_failed<VerifyWindowOpResult>(res.error());
        return VerifyWindowOpResult{.status = VerifyWindowStatus::Ok, .error = {}};
    });
}

VerifyWindowOpResult
VerifyWindowLedgerHandle::can_trim_to(VerifyTrimRequestRecord request) const noexcept {
    return guarded<VerifyWindowOpResult>([&] {
        const auto current_pos = skippy::SessionPosition::make(request.current_pos);
        const auto target = skippy::SessionPosition::make(request.target);
        if (!current_pos || !target) {
            return verify_window_failed<VerifyWindowOpResult>(
                skippy::VerifyWindowError::PositionOverflow);
        }
        const auto res = tracker_.can_trim_to(skippy::VerifyTrimRequest{
            .current_pos = *current_pos,
            .target = *target,
        });
        if (!res) return verify_window_failed<VerifyWindowOpResult>(res.error());
        return VerifyWindowOpResult{.status = VerifyWindowStatus::Ok, .error = {}};
    });
}

VerifyWindowOpResult VerifyWindowLedgerHandle::resolve_trim(std::int32_t current_pos) noexcept {
    return guarded<VerifyWindowOpResult>([&] {
        const auto pos = skippy::SessionPosition::make(current_pos);
        if (!pos) {
            return verify_window_failed<VerifyWindowOpResult>(
                skippy::VerifyWindowError::PositionOverflow);
        }
        tracker_.resolve_trim(*pos);
        return VerifyWindowOpResult{.status = VerifyWindowStatus::Ok, .error = {}};
    });
}

VerifyRestoreLookupResult
VerifyWindowLedgerHandle::find_restore_checkpoint(std::int32_t target) const noexcept {
    return guarded<VerifyRestoreLookupResult>([&] {
        const auto pos = skippy::SessionPosition::make(target);
        if (!pos) {
            return verify_window_failed<VerifyRestoreLookupResult>(
                skippy::VerifyWindowError::RollbackPastStart);
        }
        const auto found = tracker_.find_restore_checkpoint(*pos);
        if (!found) {
            return VerifyRestoreLookupResult{
                .status = VerifyWindowStatus::Ok,
                .found = false,
                .meta = VerifyCheckpointMetaRecord{},
                .error = {},
            };
        }
        return VerifyRestoreLookupResult{
            .status = VerifyWindowStatus::Ok,
            .found = true,
            .meta = to_ffi_checkpoint_meta(found->get()),
            .error = {},
        };
    });
}

// NOLINTBEGIN(skippy-bridge-barrier): noexcept non-allocating lookup views; cannot throw
rust::Slice<const std::uint8_t>
VerifyWindowLedgerHandle::restore_state(std::int32_t target) const noexcept {
    const auto pos = skippy::SessionPosition::make(target);
    if (!pos) return {};
    const auto found = tracker_.find_restore_checkpoint(*pos);
    return found.has_value() ? slice_from_bytes(found->get().state())
                             : rust::Slice<const std::uint8_t>{};
}

rust::Slice<const std::int32_t>
VerifyWindowLedgerHandle::restore_token_ids(std::int32_t target) const noexcept {
    const auto pos = skippy::SessionPosition::make(target);
    if (!pos) return {};
    const auto found = tracker_.find_restore_checkpoint(*pos);
    return found.has_value() ? slice_from_tokens(found->get().token_ids())
                             : rust::Slice<const std::int32_t>{};
}

rust::Slice<const std::uint8_t>
VerifyWindowLedgerHandle::restore_input_desc_bytes(std::int32_t target) const noexcept {
    const auto pos = skippy::SessionPosition::make(target);
    if (!pos) return {};
    const auto found = tracker_.find_restore_checkpoint(*pos);
    return found.has_value() ? slice_from_bytes(found->get().input_desc_bytes())
                             : rust::Slice<const std::uint8_t>{};
}

rust::Slice<const std::uint8_t>
VerifyWindowLedgerHandle::restore_input_payload(std::int32_t target) const noexcept {
    const auto pos = skippy::SessionPosition::make(target);
    if (!pos) return {};
    const auto found = tracker_.find_restore_checkpoint(*pos);
    return found.has_value() ? slice_from_bytes(found->get().input_payload())
                             : rust::Slice<const std::uint8_t>{};
}
// NOLINTEND(skippy-bridge-barrier)

VerifyReplayRangeResult
VerifyWindowLedgerHandle::restore_replay_token_range(std::int32_t target) const noexcept {
    return guarded<VerifyReplayRangeResult>([&] {
        const auto pos = skippy::SessionPosition::make(target);
        if (!pos) {
            return verify_window_failed<VerifyReplayRangeResult>(
                skippy::VerifyWindowError::RollbackPastStart);
        }
        const auto found = tracker_.find_restore_checkpoint(*pos);
        if (!found) {
            return verify_window_failed<VerifyReplayRangeResult>(
                skippy::VerifyWindowError::CheckpointNotFound);
        }
        return replay_range_of(found->get(), target);
    });
}

VerifyWindowOpResult
VerifyWindowLedgerHandle::retire_exact(const VerifyRetireEligibilitySpecRecord& spec) noexcept {
    return guarded<VerifyWindowOpResult>([&] {
        const auto bounds = from_ffi_verify_bounds(spec.bounds);
        if (!bounds) return verify_window_failed<VerifyWindowOpResult>(bounds.error());
        const auto res = tracker_.retire_exact(*bounds, from_ffi_eligibility(spec.eligibility));
        if (!res) return verify_window_failed<VerifyWindowOpResult>(res.error());
        return VerifyWindowOpResult{.status = VerifyWindowStatus::Ok, .error = {}};
    });
}

// NOLINTNEXTLINE(skippy-bridge-barrier): delegates to noexcept clear; cannot throw
void VerifyWindowLedgerHandle::clear() noexcept { tracker_.clear(); }

// NOLINTNEXTLINE(skippy-bridge-barrier): noexcept POD counter getter; cannot throw
SessionVerifyRollbackCounts VerifyWindowLedgerHandle::counters() const noexcept {
    const auto counts = tracker_.counters();
    return SessionVerifyRollbackCounts{
        .in_place = counts.in_place,
        .checkpointed = counts.checkpointed,
    };
}

// NOLINTNEXTLINE(skippy-bridge-barrier): noexcept scalar getter; cannot throw
std::size_t VerifyWindowLedgerHandle::active_checkpoint_count() const noexcept {
    return tracker_.active_checkpoint_count();
}

// NOLINTNEXTLINE(skippy-bridge-barrier): noexcept scalar getter; cannot throw
std::size_t VerifyWindowLedgerHandle::pooled_checkpoint_count() const noexcept {
    return tracker_.pooled_checkpoint_count();
}

// NOLINTNEXTLINE(skippy-bridge-barrier): noexcept scalar getter; cannot throw
bool VerifyWindowLedgerHandle::has_inplace_window() const noexcept {
    return tracker_.has_inplace_window();
}

// NOLINTNEXTLINE(skippy-bridge-barrier): noexcept POD metadata snapshot; cannot throw
VerifyCheckpointMetaRecord VerifyWindowLedgerHandle::inplace_meta() const noexcept {
    return to_ffi_checkpoint_meta(tracker_.inplace_window());
}

// NOLINTNEXTLINE(skippy-bridge-barrier): noexcept non-allocating span view; cannot throw
rust::Slice<const std::uint8_t> VerifyWindowLedgerHandle::inplace_state() const noexcept {
    return slice_from_bytes(tracker_.inplace_window().state());
}

// NOLINTNEXTLINE(skippy-bridge-barrier): noexcept non-allocating span view; cannot throw
rust::Slice<const std::int32_t> VerifyWindowLedgerHandle::inplace_token_ids() const noexcept {
    return slice_from_tokens(tracker_.inplace_window().token_ids());
}

// NOLINTBEGIN(skippy-bridge-barrier): noexcept non-allocating span views; cannot throw
rust::Slice<const std::uint8_t>
VerifyWindowLedgerHandle::inplace_input_desc_bytes() const noexcept {
    return slice_from_bytes(tracker_.inplace_window().input_desc_bytes());
}

rust::Slice<const std::uint8_t> VerifyWindowLedgerHandle::inplace_input_payload() const noexcept {
    return slice_from_bytes(tracker_.inplace_window().input_payload());
}
// NOLINTEND(skippy-bridge-barrier)

VerifyReplayRangeResult
VerifyWindowLedgerHandle::inplace_replay_token_range(std::int32_t target) const noexcept {
    return guarded<VerifyReplayRangeResult>(
        [&] { return replay_range_of(tracker_.inplace_window(), target); });
}

MtpPrefixStateCreateResult new_mtp_prefix_state(MtpPrefixStateInitRecord init) noexcept {
    return guarded<MtpPrefixStateCreateResult>([&] {
        const auto width = skippy::MtpHiddenWidth::make(init.hidden_width);
        if (!width) return mtp_draft_failed<MtpPrefixStateCreateResult>(width.error());
        const auto pos = skippy::SessionPosition::make(init.initial_pos);
        if (!pos) {
            return mtp_draft_failed<MtpPrefixStateCreateResult>(
                skippy::MtpDraftError::InvalidPosition);
        }
        auto state = skippy::MtpPrefixState::make(*width, *pos);
        if (!state) return mtp_draft_failed<MtpPrefixStateCreateResult>(state.error());
        return MtpPrefixStateCreateResult{
            .status = MtpDraftStatus::Ok,
            .state = std::make_unique<MtpPrefixStateHandle>(std::move(*state)),
            .error = {},
        };
    });
}

// NOLINTNEXTLINE(skippy-bridge-barrier): noexcept scalar getter; cannot throw
std::int32_t MtpPrefixStateHandle::hidden_width() const noexcept {
    return state_.hidden_width().as_i32();
}

// NOLINTNEXTLINE(skippy-bridge-barrier): noexcept scalar getter; cannot throw
std::int32_t MtpPrefixStateHandle::next_pos() const noexcept {
    // NOLINTNEXTLINE(skippy-no-throwing-accessor): TokenPosition::value() is constexpr noexcept, not std::optional::value()
    return state_.next_pos().value();
}

// NOLINTNEXTLINE(skippy-bridge-barrier): noexcept scalar getter; cannot throw
bool MtpPrefixStateHandle::prefix_valid() const noexcept { return state_.prefix_valid(); }

// NOLINTNEXTLINE(skippy-bridge-barrier): noexcept scalar getter; cannot throw
bool MtpPrefixStateHandle::has_pending_hidden() const noexcept {
    return state_.has_pending_hidden();
}

// NOLINTNEXTLINE(skippy-bridge-barrier): noexcept scalar getter; cannot throw
bool MtpPrefixStateHandle::has_pending_draft() const noexcept {
    return state_.pending_draft().has_value();
}

// NOLINTNEXTLINE(skippy-bridge-barrier): noexcept POD metadata snapshot; cannot throw
MtpPendingDraftRecord MtpPrefixStateHandle::pending_draft() const noexcept {
    const auto draft = state_.pending_draft();
    return draft.has_value() ? to_ffi_pending_draft(*draft) : MtpPendingDraftRecord{};
}

// NOLINTNEXTLINE(skippy-bridge-barrier): noexcept scalar getter; cannot throw
std::int32_t MtpPrefixStateHandle::recent_hidden_start() const noexcept {
    // NOLINTNEXTLINE(skippy-no-throwing-accessor): TokenPosition::value() is constexpr noexcept, not std::optional::value()
    return state_.recent_hidden_start().value();
}

// NOLINTNEXTLINE(skippy-bridge-barrier): noexcept scalar getter; cannot throw
std::size_t MtpPrefixStateHandle::recent_hidden_rows() const noexcept {
    return state_.recent_hidden_rows();
}

// NOLINTNEXTLINE(skippy-bridge-barrier): noexcept non-allocating span view; cannot throw
rust::Slice<const float> MtpPrefixStateHandle::pending_hidden() const noexcept {
    return slice_from_floats(state_.pending_hidden());
}

// NOLINTNEXTLINE(skippy-bridge-barrier): noexcept non-allocating span view; cannot throw
rust::Slice<const float> MtpPrefixStateHandle::seed_hidden() const noexcept {
    return slice_from_floats(state_.seed_hidden());
}

MtpBoolResult MtpPrefixStateHandle::has_recent_hidden_at(std::int32_t pos) const noexcept {
    return guarded<MtpBoolResult>([&] {
        const auto parsed = skippy::SessionPosition::make(pos);
        if (!parsed) {
            return mtp_draft_failed<MtpBoolResult>(skippy::MtpDraftError::InvalidPosition);
        }
        return MtpBoolResult{
            .status = MtpDraftStatus::Ok,
            .value = state_.recent_hidden_at(*parsed).has_value(),
            .error = {},
        };
    });
}

// NOLINTNEXTLINE(skippy-bridge-barrier): noexcept non-allocating lookup view; cannot throw
rust::Slice<const float> MtpPrefixStateHandle::recent_hidden_at(std::int32_t pos) const noexcept {
    const auto parsed = skippy::SessionPosition::make(pos);
    if (!parsed) return {};
    const auto row = state_.recent_hidden_at(*parsed);
    return row.has_value() ? slice_from_floats(*row) : rust::Slice<const float>{};
}

MtpOpResult MtpPrefixStateHandle::clear(std::int32_t session_pos) noexcept {
    return guarded<MtpOpResult>([&] {
        const auto pos = skippy::SessionPosition::make(session_pos);
        if (!pos) return mtp_draft_failed<MtpOpResult>(skippy::MtpDraftError::InvalidPosition);
        state_.clear(*pos);
        return MtpOpResult{.status = MtpDraftStatus::Ok, .error = {}};
    });
}

MtpOpResult MtpPrefixStateHandle::set_pending_hidden(rust::Slice<const float> row) noexcept {
    return guarded<MtpOpResult>([&] {
        const std::span<const float> view =
            row.empty() ? std::span<const float>{} : std::span<const float>{row.data(), row.size()};
        const auto res = state_.set_pending_hidden(view);
        if (!res) return mtp_draft_failed<MtpOpResult>(res.error());
        return MtpOpResult{.status = MtpDraftStatus::Ok, .error = {}};
    });
}

// NOLINTBEGIN(bugprone-easily-swappable-parameters): signed token_start and unsigned token_count fixed by cxx bridge signature
MtpIndexResult
MtpPrefixStateHandle::begin_remember_recent_hidden(std::int32_t token_start,
                                                   std::size_t token_count) noexcept {
    // NOLINTEND(bugprone-easily-swappable-parameters)
    return guarded<MtpIndexResult>([&] {
        const auto pos = skippy::SessionPosition::make(token_start);
        if (!pos) {
            return mtp_draft_failed<MtpIndexResult>(skippy::MtpDraftError::InvalidPosition);
        }
        const auto res = state_.begin_remember_recent_hidden(*pos, token_count);
        if (!res) return mtp_draft_failed<MtpIndexResult>(res.error());
        return MtpIndexResult{.status = MtpDraftStatus::Ok, .index = *res, .error = {}};
    });
}

MtpOpResult MtpPrefixStateHandle::append_recent_hidden_row(rust::Slice<const float> row) noexcept {
    return guarded<MtpOpResult>([&] {
        const std::span<const float> view =
            row.empty() ? std::span<const float>{} : std::span<const float>{row.data(), row.size()};
        const auto res = state_.append_recent_hidden_row(view);
        if (!res) return mtp_draft_failed<MtpOpResult>(res.error());
        return MtpOpResult{.status = MtpDraftStatus::Ok, .error = {}};
    });
}

// NOLINTNEXTLINE(skippy-bridge-barrier): delegates to noexcept abort helper; cannot throw
void MtpPrefixStateHandle::abort_remember_recent_hidden() noexcept {
    state_.abort_remember_recent_hidden();
}

MtpOpResult MtpPrefixStateHandle::record_pending_draft(MtpPendingDraftRecord draft) noexcept {
    return guarded<MtpOpResult>([&] {
        const auto parsed = from_ffi_pending_draft(draft);
        if (!parsed) return mtp_draft_failed<MtpOpResult>(parsed.error());
        state_.record_pending_draft(*parsed);
        return MtpOpResult{.status = MtpDraftStatus::Ok, .error = {}};
    });
}

// NOLINTNEXTLINE(skippy-bridge-barrier): delegates to noexcept clear; cannot throw
void MtpPrefixStateHandle::clear_pending_draft() noexcept { state_.clear_pending_draft(); }

MtpTrimResult MtpPrefixStateHandle::apply_trim(MtpApplyTrimSpecRecord spec) noexcept {
    return guarded<MtpTrimResult>([&] {
        const auto target = skippy::SessionPosition::make(spec.target);
        if (!target) {
            return mtp_draft_failed<MtpTrimResult>(skippy::MtpDraftError::InvalidPosition);
        }
        const auto decision =
            state_.apply_trim(*target, spec.single_head, spec.shares_target_memory);
        return MtpTrimResult{
            .status = MtpDraftStatus::Ok,
            .decision = to_ffi_trim_decision(decision),
            .error = {},
        };
    });
}

MtpOpResult MtpPrefixStateHandle::complete_prime_sync(std::int32_t next_pos) noexcept {
    return guarded<MtpOpResult>([&] {
        const auto pos = skippy::SessionPosition::make(next_pos);
        if (!pos) return mtp_draft_failed<MtpOpResult>(skippy::MtpDraftError::InvalidPosition);
        state_.complete_prime_sync(*pos);
        return MtpOpResult{.status = MtpDraftStatus::Ok, .error = {}};
    });
}

MtpOpResult MtpPrefixStateHandle::complete_sync(std::int32_t next_pos,
                                                bool mark_prefix_valid) noexcept {
    return guarded<MtpOpResult>([&] {
        const auto pos = skippy::SessionPosition::make(next_pos);
        if (!pos) return mtp_draft_failed<MtpOpResult>(skippy::MtpDraftError::InvalidPosition);
        state_.complete_sync(*pos, mark_prefix_valid);
        return MtpOpResult{.status = MtpDraftStatus::Ok, .error = {}};
    });
}

// NOLINTNEXTLINE(skippy-bridge-barrier): delegates to noexcept flag setter; cannot throw
void MtpPrefixStateHandle::invalidate_prefix() noexcept { state_.invalidate_prefix(); }

MtpSyncPlanResult plan_mtp_sync(const MtpSyncPlanSpecRecord& spec,
                                rust::Slice<const std::int32_t> token_ids) noexcept {
    return guarded<MtpSyncPlanResult>([&] {
        const auto caps = from_ffi_mtp_capabilities(spec.capabilities);
        if (!caps) return mtp_draft_failed<MtpSyncPlanResult>(caps.error());
        const auto token_start = skippy::SessionPosition::make(spec.token_start);
        const auto next_pos = skippy::SessionPosition::make(spec.next_pos);
        if (!token_start || !next_pos) {
            return mtp_draft_failed<MtpSyncPlanResult>(skippy::MtpDraftError::InvalidPosition);
        }
        std::optional<skippy::MtpPendingDraft> pending_draft;
        if (spec.has_pending_draft) {
            const auto parsed = from_ffi_pending_draft(spec.pending_draft);
            if (!parsed) return mtp_draft_failed<MtpSyncPlanResult>(parsed.error());
            pending_draft = *parsed;
        }
        std::vector<Token> token_scratch;
        const std::span<const Token> tok_span =
            token_ids.empty() ? std::span<const Token>{} : as_tokens(token_ids, token_scratch);
        const auto plan = skippy::MtpSyncPlan::make(skippy::MtpSyncSpec{
            .capabilities = *caps,
            .token_start = *token_start,
            .token_ids = tok_span,
            .has_input_embeddings = spec.has_input_embeddings,
            .token_count = spec.token_count,
            .prefix_valid = spec.prefix_valid,
            .has_pending_hidden = spec.has_pending_hidden,
            .next_pos = *next_pos,
            .pending_draft = pending_draft,
        });
        if (!plan) return mtp_draft_failed<MtpSyncPlanResult>(plan.error());

        MtpSyncPlanRecord rec{};
        rec.action = to_ffi_sync_action(plan->action());
        rec.chaining_mode = to_ffi_chaining_mode(plan->chaining_mode());
        rec.pending_disposition = to_ffi_pending_disposition(plan->pending_disposition());
        rec.should_prune_memory = plan->should_prune_memory();
        // NOLINTNEXTLINE(skippy-no-throwing-accessor): TokenPosition::value() is constexpr noexcept, not std::optional::value()
        rec.prune_from_pos = plan->prune_from_pos().value();
        rec.reprime_prefix = plan->reprime_prefix();
        rec.should_decode_sidecar = plan->should_decode_sidecar();
        rec.sync_depth_count = plan->sync_depth_count();
        // NOLINTNEXTLINE(skippy-no-throwing-accessor): TokenPosition::value() is constexpr noexcept, not std::optional::value()
        rec.decode_start_pos = plan->decode_start_pos().value();
        // NOLINTNEXTLINE(skippy-no-throwing-accessor): TokenPosition::value() is constexpr noexcept, not std::optional::value()
        rec.result_next_pos = plan->result_next_pos().value();
        rec.capture_last_row = plan->capture_last_row();
        const auto rows = plan->decode_rows();
        rec.decode_rows.reserve(rows.size());
        std::ranges::transform(
            rows, std::back_inserter(rec.decode_rows), [](const skippy::MtpSyncDecodeRow& row) {
                return MtpSyncDecodeRowRecord{
                    .src_index = row.src_index,
                    // NOLINTNEXTLINE(skippy-no-throwing-accessor): TokenPosition::value() is constexpr noexcept, not std::optional::value()
                    .pos = row.pos.value(),
                    .uses_pending_hidden = row.uses_pending_hidden,
                    .target_hidden_row = row.target_hidden_row,
                    .request_logits = row.request_logits,
                };
            });
        return MtpSyncPlanResult{
            .status = MtpDraftStatus::Ok,
            .plan = std::move(rec),
            .error = {},
        };
    });
}

MtpProposePlanResult plan_mtp_propose(const MtpProposePlanSpecRecord& spec) noexcept {
    return guarded<MtpProposePlanResult>([&] {
        const auto native_spec = from_ffi_propose_spec(spec);
        if (!native_spec) return mtp_draft_failed<MtpProposePlanResult>(native_spec.error());
        const auto plan = skippy::MtpProposePlan::make(*native_spec);
        if (!plan) return mtp_draft_failed<MtpProposePlanResult>(plan.error());
        return MtpProposePlanResult{
            .status = MtpDraftStatus::Ok,
            .plan = to_ffi_propose_plan(*plan),
            .error = {},
        };
    });
}

MtpProposePlanResult
plan_mtp_propose_after_row(const MtpProposeAfterRowPlanSpecRecord& spec) noexcept {
    return guarded<MtpProposePlanResult>([&] {
        const auto base = from_ffi_propose_spec(spec.base);
        if (!base) return mtp_draft_failed<MtpProposePlanResult>(base.error());
        const auto token_start = skippy::SessionPosition::make(spec.token_start);
        const auto verified_end = skippy::SessionPosition::make(spec.verified_end);
        if (!token_start || !verified_end) {
            return mtp_draft_failed<MtpProposePlanResult>(skippy::MtpDraftError::InvalidPosition);
        }
        const auto plan = skippy::MtpProposePlan::make_after_row(skippy::MtpProposeAfterRowSpec{
            .base = *base,
            .token_start = *token_start,
            .anchor_row = spec.anchor_row,
            .verified_end = *verified_end,
        });
        if (!plan) return mtp_draft_failed<MtpProposePlanResult>(plan.error());
        return MtpProposePlanResult{
            .status = MtpDraftStatus::Ok,
            .plan = to_ffi_propose_plan(*plan),
            .error = {},
        };
    });
}

// NOLINTBEGIN(skippy-bridge-barrier): returns bounded slice offset without throwing on bad allocs
MtpSliceRangeResult find_mtp_input_embedding_range(const ActivationFrameDescRecord& desc,
                                                   rust::Slice<const std::uint8_t> payload,
                                                   std::size_t expected_token_count) noexcept {
    try {
        const auto parsed = from_ffi_frame_desc(desc);
        if (!parsed) return MtpSliceRangeResult{.found = false, .offset = 0U, .len = 0U};
        const std::span<const std::byte> payload_bytes = as_const_bytes(payload);
        const auto found =
            skippy::find_mtp_input_embedding_slice(*parsed, payload_bytes, expected_token_count);
        if (!found) return MtpSliceRangeResult{.found = false, .offset = 0U, .len = 0U};
        const auto delta = skippy::narrow<std::size_t>(found->data() - payload_bytes.data());
        if (!delta || *delta > payload_bytes.size() ||
            found->size() > payload_bytes.size() - *delta) {
            return MtpSliceRangeResult{.found = false, .offset = 0U, .len = 0U};
        }
        return MtpSliceRangeResult{
            .found = true,
            .offset = *delta,
            .len = found->size(),
        };
    } catch (...) {
        return MtpSliceRangeResult{.found = false, .offset = 0U, .len = 0U};
    }
}
// NOLINTEND(skippy-bridge-barrier)

// NOLINTNEXTLINE(skippy-bridge-barrier): constexpr byte array copy; cannot throw
std::array<std::uint8_t, 32> mtp_input_embedding_identity() noexcept {
    return skippy::kMtpInputEmbeddingIdentityBytes;
}

} // namespace skippy::ffi

#if defined(SKIPPY_SYS_CORE_ONLY)

// skippy-sys built without a llama.cpp checkout (build.rs: `dynamic-loader` with
// no prepared headers). skippy_core is linked and the Bridge exists, so the Rust
// facade constructs; every workload answers with a typed failure carrying
// kCoreOnly instead of a link error or a null dereference.

namespace skippy::ffi {

namespace {

constexpr const char* kCoreOnly = "skippy-sys was built without llama.cpp headers "
                                  "(SKIPPY_SYS_CORE_ONLY): the llama backend is unavailable";

template <typename Result> Result state_core_only() noexcept {
    Result result{};
    result.status = StateStatus::Unsupported;
    result.error = rust::String::lossy(kCoreOnly);
    return result;
}

template <typename Result> Result mtp_native_core_only() noexcept {
    Result result{};
    result.status = MtpErrorCode::Unsupported;
    result.error = rust::String::lossy(kCoreOnly);
    return result;
}

} // namespace

struct Bridge::Impl {};

Bridge::Bridge() : impl_(std::make_unique<Impl>()) {}
Bridge::~Bridge() = default;

std::unique_ptr<Bridge> new_bridge() noexcept {
    try {
        return std::make_unique<Bridge>();
    } catch (...) {
        return nullptr;
    }
}

ModelResult Bridge::load_model(rust::Str /*path*/) noexcept {
    return {.status = RuntimeStatus::LoadFailed,
            .model = nullptr,
            .error = rust::String::lossy(kCoreOnly)};
}

PlanStagesResult Bridge::plan_stages(rust::Str /*path*/,
                                     std::uint32_t /*stage_count*/) const noexcept {
    return {.ok = false, .error = rust::String::lossy(kCoreOnly), .stages = {}};
}

StagedModelResult Bridge::load_staged_model(rust::Str /*path*/, std::uint32_t /*stages*/,
                                            std::uint32_t /*index*/) noexcept {
    return {.ok = false, .error = rust::String::lossy(kCoreOnly), .model = nullptr};
}

StagedModelResult Bridge::load_staged_model_host_experts(rust::Str /*path*/,
                                                         std::uint32_t /*stages*/,
                                                         std::uint32_t /*index*/,
                                                         std::int32_t /*host_start*/,
                                                         std::int32_t /*host_end*/) noexcept {
    return {.ok = false, .error = rust::String::lossy(kCoreOnly), .model = nullptr};
}

StagedModelResult Bridge::load_staged_model_verify_rollback(rust::Str /*path*/,
                                                            std::uint32_t /*stages*/,
                                                            std::uint32_t /*index*/,
                                                            std::uint32_t /*rollback*/) noexcept {
    return {.ok = false, .error = rust::String::lossy(kCoreOnly), .model = nullptr};
}

StagedModelResult Bridge::open_staged_model(rust::Str /*path*/,
                                            const StagedOpenConfigRecord& /*config*/) noexcept {
    return guarded_message<StagedModelResult>("open_staged_model", [] {
        return StagedModelResult{
            .ok = false, .error = rust::String::lossy(kCoreOnly), .model = nullptr};
    });
}

StagedModelResult Bridge::open_staged_model_with_events(
    rust::Str /*path*/, const StagedOpenConfigRecord& /*config*/,
    const skippy::ffi::BorrowedRuntimeEventReporter* /*reporter*/) noexcept {
    return guarded_message<StagedModelResult>("open_staged_model_with_events", [] {
        return StagedModelResult{
            .ok = false, .error = rust::String::lossy(kCoreOnly), .model = nullptr};
    });
}

StagedModelResult
Bridge::open_staged_model_from_parts(rust::Slice<const rust::String> /*paths*/,
                                     const StagedOpenConfigRecord& /*config*/) noexcept {
    return guarded_message<StagedModelResult>("open_staged_model_from_parts", [] {
        return StagedModelResult{
            .ok = false, .error = rust::String::lossy(kCoreOnly), .model = nullptr};
    });
}

StagedModelResult Bridge::open_staged_model_from_parts_with_events(
    rust::Slice<const rust::String> /*paths*/, const StagedOpenConfigRecord& /*config*/,
    const skippy::ffi::BorrowedRuntimeEventReporter* /*reporter*/) noexcept {
    return guarded_message<StagedModelResult>("open_staged_model_from_parts_with_events", [] {
        return StagedModelResult{
            .ok = false, .error = rust::String::lossy(kCoreOnly), .model = nullptr};
    });
}

StagedOpResult Bridge::attach_mtp_draft_model(StagedModel& /*model*/, rust::Str /*path*/,
                                              const StagedOpenConfigRecord& /*config*/) noexcept {
    return guarded_message<StagedOpResult>("attach_mtp_draft_model", [] {
        return StagedOpResult{.ok = false, .status = -1, .error = rust::String::lossy(kCoreOnly)};
    });
}

StagedSessionResult Bridge::create_staged_session(const StagedModel& /*model*/) noexcept {
    return {.ok = false, .error = rust::String::lossy(kCoreOnly), .session = nullptr};
}

StagedEmbedResult Bridge::staged_embed(StagedSession& /*session*/,
                                       rust::Slice<const std::int32_t> /*tokens*/,
                                       rust::Slice<float> /*output*/) noexcept {
    return {.ok = false, .error = rust::String::lossy(kCoreOnly), .dimensions = 0};
}

ReadoutResult Bridge::staged_readout(StagedSession& /*session*/,
                                     rust::Slice<const std::int32_t> /*tokens*/,
                                     rust::Slice<const std::int32_t> /*selected*/) noexcept {
    return {.ok = false, .error = rust::String::lossy(kCoreOnly), .status = 0, .scores = {}};
}

std::int32_t Bridge::staged_batch_width(const StagedSession& /*session*/) const noexcept {
    return 0;
}

BorrowedStateOpResult
Bridge::staged_settle_verify_before_decode(StagedSession& /*session*/,
                                           VerifyWindowHostHandle& /*host*/,
                                           const SessionStateHandle& /*session_state*/) noexcept {
    return guarded<BorrowedStateOpResult>([] { return state_core_only<BorrowedStateOpResult>(); });
}

BorrowedStateOpResult
Bridge::staged_verify_tokens(StagedSession& /*session*/, VerifyWindowHostHandle& /*host*/,
                             SessionStateHandle& /*session_state*/,
                             rust::Slice<const std::int32_t> /*tokens*/,
                             rust::Vec<std::int32_t>& /*predicted_out*/) noexcept {
    return guarded<BorrowedStateOpResult>([] { return state_core_only<BorrowedStateOpResult>(); });
}

VerifyFrameResult Bridge::staged_verify_tokens_frame_sampled(
    StagedSession& /*session*/, VerifyWindowHostHandle& /*host*/,
    SessionStateHandle& /*session_state*/, ChatSamplerHandle* /*sampler*/,
    rust::Slice<const std::int32_t> /*tokens*/, const VerifyFrameRequestRecord& /*request*/,
    rust::Slice<const std::uint8_t> /*input_payload*/, rust::Vec<std::int32_t>& /*predicted_out*/,
    rust::Vec<std::uint8_t>& /*output_payload_out*/) noexcept {
    return guarded<VerifyFrameResult>([] { return state_core_only<VerifyFrameResult>(); });
}

BorrowedStateOpResult Bridge::staged_trim_session(StagedSession& /*session*/,
                                                  VerifyWindowHostHandle& /*host*/,
                                                  SessionStateHandle& /*session_state*/,
                                                  ChatSamplerHandle* /*sampler*/,
                                                  std::int32_t /*target*/) noexcept {
    return guarded<BorrowedStateOpResult>([] { return state_core_only<BorrowedStateOpResult>(); });
}

BorrowedStateOpResult
Bridge::staged_retire_verify_checkpoint(StagedSession& /*session*/,
                                        VerifyWindowHostHandle& /*host*/,
                                        VerifyRetireSpecRecord /*spec*/) noexcept {
    return guarded<BorrowedStateOpResult>([] { return state_core_only<BorrowedStateOpResult>(); });
}

StagedVerifyRollbackCountsResult
Bridge::staged_verify_rollback_counts(const StagedSession& /*session*/,
                                      const VerifyWindowHostHandle& /*host*/) const noexcept {
    return guarded<StagedVerifyRollbackCountsResult>(
        [] { return state_core_only<StagedVerifyRollbackCountsResult>(); });
}

ChainResult Bridge::open_chain(rust::Str /*path*/,
                               rust::Slice<const std::int32_t> /*ranges*/) noexcept {
    return {.ok = false,
            .error = rust::String::lossy(kCoreOnly),
            .chain = std::make_unique<StageChainHandle>()};
}

ChainRunResult Bridge::run_chain(StageChainHandle& /*chain*/,
                                 rust::Slice<const std::int32_t> /*tokens*/) noexcept {
    return {.ok = false, .error = rust::String::lossy(kCoreOnly), .has_frame = false, .frame = {}};
}

ModelFamily Bridge::model_family(rust::Str /*path*/) const noexcept { return ModelFamily::Unknown; }

ChainValidation Bridge::validate_chain(rust::Str /*path*/,
                                       std::uint32_t /*stage_count*/) const noexcept {
    return {.ok = false, .error = rust::String::lossy(kCoreOnly)};
}

RuntimeStatus Bridge::unload_model(Model& /*model*/) noexcept {
    return RuntimeStatus::InvalidModel;
}

SessionResult Bridge::create_session(const Model& /*model*/, SessionConfig /*config*/) noexcept {
    return {.status = RuntimeStatus::InvalidModel, .session = nullptr};
}

RuntimeStatus Bridge::release_session(Session& /*session*/) noexcept {
    return RuntimeStatus::InvalidSession;
}

WorkloadResult Bridge::workload(const Session& /*session*/) const noexcept {
    return {.status = RuntimeStatus::InvalidSession, .info = {}};
}

WorkloadStatus Bridge::tokenize(const Session& /*session*/, rust::Str /*text*/,
                                rust::Vec<std::int32_t>& /*tokens*/) noexcept {
    return WorkloadStatus::UnsupportedWorkload;
}

EmbedResult Bridge::embed(const Session& /*session*/, rust::Slice<const std::int32_t> /*tokens*/,
                          rust::Slice<float> /*output*/) noexcept {
    return {.status = WorkloadStatus::UnsupportedWorkload,
            .dimensions = 0,
            .error = rust::String::lossy(kCoreOnly)};
}

EmbedResult Bridge::embed_batch(const Session& /*session*/,
                                rust::Slice<const std::int32_t> /*tokens*/,
                                rust::Slice<const std::uint32_t> /*lengths*/,
                                rust::Slice<float> /*output*/) noexcept {
    return {.status = WorkloadStatus::UnsupportedWorkload,
            .dimensions = 0,
            .error = rust::String::lossy(kCoreOnly)};
}

RerankResult Bridge::rerank(const Session& /*session*/, rust::Str /*query*/,
                            rust::Str /*document*/) noexcept {
    return {.status = WorkloadStatus::UnsupportedWorkload,
            .score = 0.0F,
            .token_count = 0,
            .error = rust::String::lossy(kCoreOnly)};
}

RerankBatchResult Bridge::rerank_batch(const Session& /*session*/, rust::Str /*query*/,
                                       rust::Slice<const rust::Str> /*documents*/,
                                       rust::Slice<float> /*scores*/) noexcept {
    return {.status = WorkloadStatus::UnsupportedWorkload, .error = rust::String::lossy(kCoreOnly)};
}

EncodeResult Bridge::encode(const Session& /*session*/,
                            rust::Slice<const std::int32_t> /*tokens*/) noexcept {
    return {.status = WorkloadStatus::UnsupportedWorkload,
            .decoder_start = -1,
            .error = rust::String::lossy(kCoreOnly)};
}

// Speech recognition needs no Bridge, and has as little here: no model can
// be opened, so asr_model_info has nothing to read and answers with zeros.
bool asr_supported() noexcept { return false; }

AsrDecodeResult asr_decode_audio(rust::Slice<const std::uint8_t> /*bytes*/) noexcept {
    return {
        .status = AsrStatus::Unsupported, .samples = {}, .error = rust::String::lossy(kCoreOnly)};
}

AsrModelResult asr_model_open(rust::Str /*path*/, rust::Str /*device*/) noexcept {
    return {.status = AsrStatus::Unsupported,
            .model = nullptr,
            .error = rust::String::lossy(kCoreOnly)};
}

AsrModelInfo asr_model_info(const AsrModel& /*model*/) noexcept { return {}; }

AsrTranscribeResult AsrModel::transcribe(rust::Slice<const float> /*samples*/,
                                         const AsrTranscribeOptions& /*options*/,
                                         AsrAbort& /*abort*/) const noexcept {
    return {.status = AsrStatus::Unsupported,
            .segments = {},
            .language = "",
            .duration_seconds = 0.0,
            .error = rust::String::lossy(kCoreOnly)};
}

ClefModelResult clef_model_open(rust::Str /*path*/, std::uint32_t /*context_tokens*/,
                                std::int32_t /*threads*/, std::int32_t /*gpu_layers*/) noexcept {
    return guarded<ClefModelResult>([] {
        return ClefModelResult{
            .status = ClefStatus::Unsupported,
            .model = nullptr,
            .info = {},
            .error = rust::String::lossy(kCoreOnly),
        };
    });
}

ClefPlanResult ClefModel::plan(rust::Str /*request_json*/) const noexcept {
    return guarded<ClefPlanResult>([] {
        return ClefPlanResult{
            .status = ClefStatus::Unsupported,
            .tokens = {},
            .orders = {},
            .option_count = 0,
            .error = rust::String::lossy(kCoreOnly),
        };
    });
}

ClefReadResult ClefModel::read(rust::Str /*request_json*/) noexcept {
    return guarded<ClefReadResult>([] {
        return ClefReadResult{
            .status = ClefStatus::Unsupported,
            .scores = {},
            .error = rust::String::lossy(kCoreOnly),
        };
    });
}

// Nothing to bind: this build puts no llama.cpp entry point behind a pointer.
extern "C" bool skippy_sys_bind_dynamic_symbols(const void* (* /*lookup*/)(const char*,
                                                                           const void*),
                                                const void* /*ctx*/) noexcept {
    return true;
}

extern "C" bool skippy_sys_dynamic_whisper_available() noexcept { return false; }
extern "C" bool skippy_sys_dynamic_laya_available() noexcept { return false; }
extern "C" bool skippy_sys_dynamic_diffusion_available() noexcept { return false; }

bool laya_supported() noexcept { return false; }

LayaModelResult laya_model_open(rust::Str /*path*/, std::int32_t /*n_threads*/,
                                rust::Str /*device*/) noexcept {
    return guarded<LayaModelResult>([] {
        return LayaModelResult{
            .status = LayaStatus::Unsupported,
            .model = nullptr,
            .info = {},
            .error = rust::String::lossy(kCoreOnly),
        };
    });
}

LayaMemoryResult LayaModel::memory() noexcept {
    return guarded<LayaMemoryResult>([] {
        return LayaMemoryResult{
            .status = LayaStatus::Unsupported,
            .memory = {},
            .error = rust::String::lossy(kCoreOnly),
        };
    });
}

LayaTokenizeResult LayaModel::tokenize(rust::Str /*text*/) const noexcept {
    return guarded<LayaTokenizeResult>([] {
        return LayaTokenizeResult{
            .status = LayaStatus::Unsupported,
            .tokens = {},
            .error = rust::String::lossy(kCoreOnly),
        };
    });
}

LayaReadResult LayaModel::read(rust::Slice<const std::int32_t> /*tokens*/,
                               rust::Slice<const std::int32_t> /*marker_positions*/,
                               rust::Slice<const LayaSequence> /*sequences*/) noexcept {
    return guarded<LayaReadResult>([] {
        return LayaReadResult{
            .status = LayaStatus::Unsupported,
            .logits = {},
            .act_logits = {},
            .error = rust::String::lossy(kCoreOnly),
        };
    });
}

BackendDevicesResult backend_devices() noexcept {
    return guarded<BackendDevicesResult>([] {
        return BackendDevicesResult{
            .status = DeviceStatus::Unsupported,
            .devices = {},
            .error = rust::String::lossy("built without llama backend"),
        };
    });
}

VocabTokenizeResult vocab_tokenize_bounded(const BorrowedLlamaModel* /*model*/, rust::Str /*text*/,
                                           bool /*add_special*/,
                                           std::size_t /*max_tokens*/) noexcept {
    return guarded<VocabTokenizeResult>([] {
        return VocabTokenizeResult{
            .status = VocabStatus::Unsupported,
            .exceeded_limit = false,
            .tokens = {},
            .error = rust::String::lossy(kCoreOnly),
        };
    });
}

VocabDetokenizeResult vocab_detokenize_bytes(const BorrowedLlamaModel* /*model*/,
                                             rust::Slice<const std::int32_t> /*tokens*/) noexcept {
    return guarded<VocabDetokenizeResult>([] {
        return VocabDetokenizeResult{
            .status = VocabStatus::Unsupported,
            .bytes = {},
            .error = rust::String::lossy(kCoreOnly),
        };
    });
}

VocabBoolResult vocab_token_is_eog(const BorrowedLlamaModel* /*model*/,
                                   std::int32_t /*token*/) noexcept {
    return guarded<VocabBoolResult>([] {
        return VocabBoolResult{
            .status = VocabStatus::Unsupported,
            .value = false,
            .error = rust::String::lossy(kCoreOnly),
        };
    });
}

TokenSignalResult compute_context_token_signal(const BorrowedLlamaModel* /*model*/,
                                               BorrowedLlamaContext* /*ctx*/,
                                               std::int32_t /*logits_index*/) noexcept {
    return guarded<TokenSignalResult>([] {
        return TokenSignalResult{
            .status = SignalStatus::Unsupported,
            .signal = {},
            .error = rust::String::lossy(kCoreOnly),
        };
    });
}

ModelPackageOpenResult model_package_open(rust::Str /*path*/) noexcept {
    return guarded<ModelPackageOpenResult>([] {
        return ModelPackageOpenResult{
            .status = PackageStatus::Unsupported,
            .info = nullptr,
            .error = rust::String::lossy(kCoreOnly),
        };
    });
}

// NOLINTNEXTLINE(skippy-bridge-barrier): nothrow size getter; nothing can throw
std::size_t ModelPackageInfo::tensor_count() const noexcept { return 0; }

ModelPackageTensorResult ModelPackageInfo::tensor_at(std::size_t /*index*/) const noexcept {
    return guarded<ModelPackageTensorResult>([] {
        return ModelPackageTensorResult{
            .status = PackageStatus::Unsupported,
            .tensor = {},
            .error = rust::String::lossy(kCoreOnly),
        };
    });
}

PackageWriteResult write_gguf_metadata_from_parts(rust::Slice<const rust::Str> /*input_paths*/,
                                                  rust::Str /*output_path*/) noexcept {
    return guarded<PackageWriteResult>([] {
        return PackageWriteResult{
            .status = PackageStatus::Unsupported,
            .error = rust::String::lossy(kCoreOnly),
        };
    });
}

PackageWriteResult write_gguf_from_parts(rust::Slice<const rust::Str> /*input_paths*/,
                                         rust::Str /*output_path*/,
                                         bool /*consume_inputs*/) noexcept {
    return guarded<PackageWriteResult>([] {
        return PackageWriteResult{
            .status = PackageStatus::Unsupported,
            .error = rust::String::lossy(kCoreOnly),
        };
    });
}

// NOLINTNEXTLINE(skippy-bridge-barrier): constant false in SKIPPY_SYS_CORE_ONLY
bool system_one_supported() noexcept { return false; }

SystemOneCanvasLengthResult system_one_canvas_length(const BorrowedLlamaModel* /*model*/) noexcept {
    return guarded<SystemOneCanvasLengthResult>([] {
        return SystemOneCanvasLengthResult{
            .status = SystemOneStatus::Unsupported,
            .canvas_length = 0,
            .error = rust::String::lossy(kCoreOnly),
        };
    });
}

SystemOneReadResult system_one_read(BorrowedLlamaModel* /*model*/, BorrowedLlamaContext* /*ctx*/,
                                    std::int32_t /*seq_id*/,
                                    rust::Slice<const std::int32_t> /*prompt_tokens*/,
                                    rust::Slice<const std::int32_t> /*canvas_tokens*/,
                                    rust::Slice<const std::int32_t> /*label_token_ids*/,
                                    rust::Slice<const SystemOneSlot> /*slots*/) noexcept {
    return guarded<SystemOneReadResult>([] {
        return SystemOneReadResult{
            .status = SystemOneStatus::Unsupported,
            .probabilities = {},
            .error = rust::String::lossy(kCoreOnly),
        };
    });
}

// NOLINTNEXTLINE(skippy-bridge-barrier): constant false in SKIPPY_SYS_CORE_ONLY
bool model_supports_causal_readout(const BorrowedLlamaModel* /*model*/) noexcept { return false; }

BorrowedWorkloadInfoResult
borrowed_model_workload_info(const BorrowedLlamaModel* /*model*/,
                             const BorrowedLlamaContext* /*ctx*/) noexcept {
    return guarded<BorrowedWorkloadInfoResult>([] {
        return BorrowedWorkloadInfoResult{
            .status = BorrowedWorkloadStatus::Unsupported,
            .info =
                WorkloadInfo{
                    .kind = WorkloadKind::CausalGeneration,
                    .pooling = NativePooling::Unspecified,
                    .embedding_pooling = NativePooling::Unspecified,
                    .output_dimensions = 0,
                    .classifier_outputs = 0,
                    .has_encoder = false,
                    .has_decoder = false,
                },
            .error = rust::String::lossy(kCoreOnly),
        };
    });
}

BorrowedEmbedResult borrowed_session_embed(const BorrowedLlamaModel* /*model*/,
                                           BorrowedLlamaContext* /*ctx*/, std::int32_t /*seq_id*/,
                                           rust::Slice<const std::int32_t> /*tokens*/,
                                           std::size_t /*dimensions*/) noexcept {
    return guarded<BorrowedEmbedResult>([] {
        return BorrowedEmbedResult{
            .status = BorrowedWorkloadStatus::Unsupported,
            .dimensions = 0,
            .values = {},
            .error = rust::String::lossy(kCoreOnly),
        };
    });
}

BorrowedEmbedBatchCapacityResult
borrowed_session_embed_batch_capacity(const BorrowedLlamaModel* /*model*/,
                                      const BorrowedLlamaContext* /*ctx*/,
                                      std::uint32_t /*lane_count*/) noexcept {
    return guarded<BorrowedEmbedBatchCapacityResult>([] {
        return BorrowedEmbedBatchCapacityResult{
            .status = BorrowedWorkloadStatus::Unsupported,
            .max_inputs = 0,
            .max_tokens = 0,
            .error = rust::String::lossy(kCoreOnly),
        };
    });
}

BorrowedEmbedResult borrowed_session_embed_batch(
    const BorrowedLlamaModel* /*model*/, BorrowedLlamaContext* /*ctx*/, std::int32_t /*seq_id*/,
    std::uint32_t /*lane_count*/, rust::Slice<const std::int32_t> /*tokens*/,
    rust::Slice<const std::size_t> /*token_counts*/, std::size_t /*dimensions*/) noexcept {
    return guarded<BorrowedEmbedResult>([] {
        return BorrowedEmbedResult{
            .status = BorrowedWorkloadStatus::Unsupported,
            .dimensions = 0,
            .values = {},
            .error = rust::String::lossy(kCoreOnly),
        };
    });
}

// NOLINTNEXTLINE(bugprone-easily-swappable-parameters): cxx bridge signature fixed by skippy-sys/src/lib.rs
BorrowedRerankResult borrowed_session_rerank(const BorrowedLlamaModel* /*model*/,
                                             BorrowedLlamaContext* /*ctx*/, std::int32_t /*seq_id*/,
                                             rust::Str /*query*/, rust::Str /*document*/) noexcept {
    return guarded<BorrowedRerankResult>([] {
        return BorrowedRerankResult{
            .status = BorrowedWorkloadStatus::Unsupported,
            .score = 0.0F,
            .token_count = 0,
            .error = rust::String::lossy(kCoreOnly),
        };
    });
}

BorrowedEncodeResult
borrowed_session_encode_prompt(const BorrowedLlamaModel* /*model*/, BorrowedLlamaContext* /*ctx*/,
                               rust::Slice<const std::int32_t> /*tokens*/) noexcept {
    return guarded<BorrowedEncodeResult>([] {
        return BorrowedEncodeResult{
            .status = BorrowedWorkloadStatus::Unsupported,
            .decoder_start = -1,
            .error = rust::String::lossy(kCoreOnly),
        };
    });
}

StagePlanBatchResult plan_gguf_stages(const StagePlannerConfigInput& /*config*/,
                                      rust::Slice<const StageLayerRange> /*ranges*/,
                                      bool /*validate_chain*/) noexcept {
    return guarded<StagePlanBatchResult>([] {
        return StagePlanBatchResult{
            .ok = false,
            .status = std::to_underlying(StagePlanBatchStatus::Unsupported),
            .error_message =
                rust::String::lossy("stage planning requires the native llama backend"),
            .plans = {},
        };
    });
}

// --- Tracing ---

TraceOpResult TraceCollectorHandle::enable_backend_tracing() noexcept {
    return guarded<TraceOpResult>([] {
        return TraceOpResult{
            .status = TracingStatus::Unsupported,
            .error = rust::String::lossy(kCoreOnly),
        };
    });
}

TraceOpResult TraceCollectorHandle::disable_backend_tracing() noexcept {
    return guarded<TraceOpResult>(
        [] { return TraceOpResult{.status = TracingStatus::Ok, .error = {}}; });
}

// NOLINTNEXTLINE(skippy-bridge-barrier): constant false in SKIPPY_SYS_CORE_ONLY; cannot throw
bool TraceCollectorHandle::backend_tracing_enabled() const noexcept { return false; }

TraceOpResult TraceCollectorHandle::set_trace_tag(std::uint64_t tag) const noexcept {
    return guarded<TraceOpResult>([&] {
        const auto parsed = skippy::TraceTag::make(tag);
        if (!parsed) {
            return TraceOpResult{
                .status = TracingStatus::InvalidTag,
                .error = rust::String::lossy(
                    "invalid trace tag: bit 63 is reserved for native span IDs"),
            };
        }
        skippy::swap_thread_trace_tag(*parsed);
        return TraceOpResult{.status = TracingStatus::Ok, .error = {}};
    });
}

// --- Context Logprobs & SessionState ---

// NOLINTBEGIN(bugprone-easily-swappable-parameters): cxx bridge signature fixed by skippy-sys/src/lib.rs
TokenLogprobsResult compute_context_token_logprobs(const BorrowedLlamaModel* /*model*/,
                                                   BorrowedLlamaContext* /*ctx*/,
                                                   std::int32_t /*logits_index*/,
                                                   std::int32_t sampled_token,
                                                   std::uint32_t /*top_logprobs*/) noexcept {
    // NOLINTEND(bugprone-easily-swappable-parameters)
    return guarded<TokenLogprobsResult>([&] {
        return TokenLogprobsResult{
            .status = LogprobStatus::Unsupported,
            .token = sampled_token,
            .logprob = 0.0F,
            .top = {},
            .error = rust::String::lossy(kCoreOnly),
        };
    });
}

// --- Context Memory Queries, State & KV Pages ---

BorrowedMemoryCapabilitiesResult
borrowed_context_memory_cache_capabilities(const BorrowedLlamaContext* /*ctx*/) noexcept {
    return guarded<BorrowedMemoryCapabilitiesResult>(
        [] { return state_core_only<BorrowedMemoryCapabilitiesResult>(); });
}

BorrowedKvPoolCellsResult
borrowed_context_kv_pool_cells(const BorrowedLlamaContext* /*ctx*/) noexcept {
    return guarded<BorrowedKvPoolCellsResult>(
        [] { return state_core_only<BorrowedKvPoolCellsResult>(); });
}

BorrowedCheckpointPartsResult
borrowed_context_checkpoint_parts(const BorrowedLlamaContext* /*ctx*/) noexcept {
    return guarded<BorrowedCheckpointPartsResult>(
        [] { return state_core_only<BorrowedCheckpointPartsResult>(); });
}

BorrowedUsedCellsResult
borrowed_context_memory_used_attention_cells(const BorrowedLlamaContext* /*ctx*/) noexcept {
    return guarded<BorrowedUsedCellsResult>(
        [] { return state_core_only<BorrowedUsedCellsResult>(); });
}

BorrowedStateBytesResult borrowed_context_state_size(BorrowedLlamaContext* /*ctx*/,
                                                     std::int32_t /*seq_id*/,
                                                     BorrowedStateRange /*range*/,
                                                     bool /*full_state*/) noexcept {
    return guarded<BorrowedStateBytesResult>(
        [] { return state_core_only<BorrowedStateBytesResult>(); });
}

BorrowedStateBytesResult
borrowed_context_export_state_into(BorrowedLlamaContext* /*ctx*/, std::int32_t /*seq_id*/,
                                   BorrowedStateRange /*range*/, bool /*full_state*/,
                                   rust::Slice<std::uint8_t> /*output*/) noexcept {
    return guarded<BorrowedStateBytesResult>(
        [] { return state_core_only<BorrowedStateBytesResult>(); });
}

BorrowedStateImportResult
borrowed_context_import_state(BorrowedLlamaContext* /*ctx*/, std::int32_t /*seq_id*/,
                              BorrowedStateRange /*range*/, bool /*full_state*/,
                              rust::Slice<const std::uint8_t> /*payload*/) noexcept {
    return guarded<BorrowedStateImportResult>(
        [] { return state_core_only<BorrowedStateImportResult>(); });
}

BorrowedStateBytesResult borrowed_context_recurrent_state_size(BorrowedLlamaContext* /*ctx*/,
                                                               std::int32_t /*seq_id*/) noexcept {
    return guarded<BorrowedStateBytesResult>(
        [] { return state_core_only<BorrowedStateBytesResult>(); });
}

BorrowedStateBytesResult
borrowed_context_export_recurrent_state_into(BorrowedLlamaContext* /*ctx*/, std::int32_t /*seq_id*/,
                                             rust::Slice<std::uint8_t> /*output*/) noexcept {
    return guarded<BorrowedStateBytesResult>(
        [] { return state_core_only<BorrowedStateBytesResult>(); });
}

BorrowedStateOpResult
borrowed_context_import_recurrent_state(BorrowedLlamaContext* /*ctx*/, std::int32_t /*seq_id*/,
                                        rust::Slice<const std::uint8_t> /*payload*/) noexcept {
    return guarded<BorrowedStateOpResult>([] { return state_core_only<BorrowedStateOpResult>(); });
}

BorrowedKvPageLayoutResult borrowed_context_kv_page_layout(BorrowedLlamaContext* /*ctx*/,
                                                           std::int32_t /*seq_id*/,
                                                           BorrowedKvPageQuery /*query*/) noexcept {
    return guarded<BorrowedKvPageLayoutResult>(
        [] { return state_core_only<BorrowedKvPageLayoutResult>(); });
}

BorrowedKvPageExportResult
borrowed_context_export_kv_page_into(BorrowedLlamaContext* /*ctx*/, std::int32_t /*seq_id*/,
                                     BorrowedKvPageQuery /*query*/,
                                     rust::Slice<std::uint8_t> /*output*/) noexcept {
    return guarded<BorrowedKvPageExportResult>(
        [] { return state_core_only<BorrowedKvPageExportResult>(); });
}

BorrowedStateOpResult
borrowed_context_import_kv_page(BorrowedLlamaContext* /*ctx*/, BorrowedKvImportTarget /*target*/,
                                const BorrowedKvPageDesc& /*desc*/,
                                rust::Slice<const std::uint8_t> /*payload*/) noexcept {
    return guarded<BorrowedStateOpResult>([] { return state_core_only<BorrowedStateOpResult>(); });
}

BorrowedStateOpResult
borrowed_context_import_kv_page_chunks(BorrowedLlamaContext* /*ctx*/,
                                       BorrowedKvImportTarget /*target*/,
                                       const BorrowedKvPageDesc& /*desc*/,
                                       rust::Slice<const BorrowedKvPageChunk> /*chunks*/) noexcept {
    return guarded<BorrowedStateOpResult>([] { return state_core_only<BorrowedStateOpResult>(); });
}

BorrowedStateOpResult borrowed_context_import_cachegen_kv_page(
    BorrowedLlamaContext* /*ctx*/, BorrowedKvImportTarget /*target*/,
    const BorrowedKvPageDesc& /*desc*/,
    rust::Slice<const BorrowedCacheGenRecordV1> /*records*/) noexcept {
    return guarded<BorrowedStateOpResult>([] { return state_core_only<BorrowedStateOpResult>(); });
}

BorrowedStateOpResult borrowed_context_import_checkpoint(
    BorrowedLlamaContext* /*ctx*/, BorrowedCheckpointImportTarget /*target*/,
    const BorrowedKvPageDesc& /*page*/, rust::Slice<const std::uint8_t> /*page_payload*/,
    rust::Slice<const std::uint8_t> /*recurrent_state*/) noexcept {
    return guarded<BorrowedStateOpResult>([] { return state_core_only<BorrowedStateOpResult>(); });
}

ResidentPrefixCacheResult new_resident_prefix_cache(const BorrowedLlamaContext* /*ctx*/,
                                                    std::uint32_t /*lane_count*/) noexcept {
    return guarded<ResidentPrefixCacheResult>(
        [] { return state_core_only<ResidentPrefixCacheResult>(); });
}

// --- ChatSampler & Stage Execution (SKIPPY_SYS_CORE_ONLY) ---

template <typename Result> Result chat_sampler_core_only() noexcept {
    Result result{};
    result.status = ChatSamplerStatus::Unsupported;
    result.error = rust::String::lossy(kCoreOnly);
    return result;
}

template <typename Result> Result execution_core_only() noexcept {
    Result result{};
    result.status = ExecutionStatus::Unsupported;
    result.plan_error = StagePlanRejectCode::None;
    result.error = rust::String::lossy(kCoreOnly);
    return result;
}

ChatSamplerCreateResult create_chat_sampler(const BorrowedLlamaModel* /*model*/,
                                            const ChatSamplerConfigRecord& /*config*/) noexcept {
    return guarded<ChatSamplerCreateResult>(
        [] { return chat_sampler_core_only<ChatSamplerCreateResult>(); });
}

ChatSamplerOpResult
ChatSamplerHandle::reconfigure(const BorrowedLlamaModel* /*model*/,
                               const ChatSamplerConfigRecord& /*config*/) noexcept {
    return guarded<ChatSamplerOpResult>(
        [] { return chat_sampler_core_only<ChatSamplerOpResult>(); });
}

ChatSamplerBoolResult ChatSamplerHandle::attach_to_context(BorrowedLlamaContext* /*ctx*/,
                                                           std::int32_t /*seq_id*/) noexcept {
    return guarded<ChatSamplerBoolResult>(
        [] { return chat_sampler_core_only<ChatSamplerBoolResult>(); });
}

ChatSamplerOpResult ChatSamplerHandle::retire_from_context(BorrowedLlamaContext* /*ctx*/,
                                                           std::int32_t /*seq_id*/) noexcept {
    return guarded<ChatSamplerOpResult>(
        [] { return chat_sampler_core_only<ChatSamplerOpResult>(); });
}

ChatSamplerOpResult
ChatSamplerHandle::accept_pending(rust::Slice<const std::int32_t> /*history*/) noexcept {
    return guarded<ChatSamplerOpResult>(
        [] { return chat_sampler_core_only<ChatSamplerOpResult>(); });
}

ChatSamplerTokenResult ChatSamplerHandle::sample_ith(const BorrowedLlamaModel* /*model*/,
                                                     BorrowedLlamaContext* /*ctx*/,
                                                     std::int32_t /*logits_index*/,
                                                     std::size_t /*draw_index*/) noexcept {
    return guarded<ChatSamplerTokenResult>(
        [] { return chat_sampler_core_only<ChatSamplerTokenResult>(); });
}

// NOLINTNEXTLINE(skippy-bridge-barrier): constant false in SKIPPY_SYS_CORE_ONLY; cannot throw
bool ChatSamplerHandle::force_reasoning_budget() noexcept { return false; }

// NOLINTNEXTLINE(skippy-bridge-barrier): no-op in SKIPPY_SYS_CORE_ONLY; cannot throw
void ChatSamplerHandle::reset(std::uint64_t /*generated_start*/) noexcept {}

ChatSamplerBoolResult ChatSamplerHandle::can_reuse_for(const SamplingPolicyRecord& /*requested*/,
                                                       bool /*has_chat_metadata*/) const noexcept {
    return guarded<ChatSamplerBoolResult>(
        [] { return chat_sampler_core_only<ChatSamplerBoolResult>(); });
}

ChatSamplerBoolResult ChatSamplerHandle::try_reuse(const SamplingPolicyRecord& /*requested*/,
                                                   bool /*has_chat_metadata*/,
                                                   std::uint64_t /*generated_start*/) noexcept {
    return guarded<ChatSamplerBoolResult>(
        [] { return chat_sampler_core_only<ChatSamplerBoolResult>(); });
}

// NOLINTNEXTLINE(skippy-bridge-barrier): no-op in SKIPPY_SYS_CORE_ONLY; cannot throw
void ChatSamplerHandle::mark_verifying() noexcept {}

// NOLINTNEXTLINE(skippy-bridge-barrier): no-op in SKIPPY_SYS_CORE_ONLY; cannot throw
void ChatSamplerHandle::clear_verifying() noexcept {}

// NOLINTNEXTLINE(skippy-bridge-barrier): no-op in SKIPPY_SYS_CORE_ONLY; cannot throw
void ChatSamplerHandle::mark_row_valid() noexcept {}

// NOLINTNEXTLINE(skippy-bridge-barrier): no-op in SKIPPY_SYS_CORE_ONLY; cannot throw
void ChatSamplerHandle::mark_row_invalid() noexcept {}

// NOLINTNEXTLINE(skippy-bridge-barrier): constant false in SKIPPY_SYS_CORE_ONLY; cannot throw
bool ChatSamplerHandle::valid() const noexcept { return false; }

// NOLINTNEXTLINE(skippy-bridge-barrier): constant default seed in SKIPPY_SYS_CORE_ONLY; cannot throw
std::uint32_t ChatSamplerHandle::seed() const noexcept { return skippy::kDefaultSamplingSeed; }

// NOLINTNEXTLINE(skippy-bridge-barrier): constant POD in SKIPPY_SYS_CORE_ONLY; cannot throw
ChatSamplerMetadataRecord ChatSamplerHandle::metadata() const noexcept {
    return ChatSamplerMetadataRecord{};
}

ChatSamplerOpResult
ChatSamplerHandle::last_candidates_into(rust::Vec<TokenCandidateRecord>& out) const noexcept {
    return guarded<ChatSamplerOpResult>([&] {
        out.clear();
        return chat_sampler_core_only<ChatSamplerOpResult>();
    });
}

NativeBatchScratchResult new_native_batch_scratch() noexcept {
    return guarded<NativeBatchScratchResult>(
        [] { return execution_core_only<NativeBatchScratchResult>(); });
}

ExecutionOpResult
NativeBatchScratchHandle::prepare_single(const SingleBatchSpecRecord& /*spec*/,
                                         rust::Slice<const std::int32_t> /*tokens*/,
                                         rust::Slice<const std::int32_t> /*positions*/) noexcept {
    return guarded<ExecutionOpResult>([] { return execution_core_only<ExecutionOpResult>(); });
}

// NOLINTNEXTLINE(skippy-bridge-barrier): constant 0 in SKIPPY_SYS_CORE_ONLY; cannot throw
std::size_t NativeBatchScratchHandle::token_count() const noexcept { return 0; }

// NOLINTNEXTLINE(skippy-bridge-barrier): constant empty slice in SKIPPY_SYS_CORE_ONLY; cannot throw
rust::Slice<const std::int32_t> NativeBatchScratchHandle::tokens() const noexcept { return {}; }

// NOLINTNEXTLINE(skippy-bridge-barrier): constant empty slice in SKIPPY_SYS_CORE_ONLY; cannot throw
rust::Slice<const std::int32_t> NativeBatchScratchHandle::positions() const noexcept { return {}; }

// NOLINTNEXTLINE(skippy-bridge-barrier): constant empty slice in SKIPPY_SYS_CORE_ONLY; cannot throw
rust::Slice<const std::int8_t> NativeBatchScratchHandle::logits_flags() const noexcept {
    return {};
}

StageCapabilitiesResult inspect_stage_capabilities(const BorrowedLlamaModel* /*model*/,
                                                   const BorrowedLlamaContext* /*ctx*/) noexcept {
    return guarded<StageCapabilitiesResult>(
        [] { return execution_core_only<StageCapabilitiesResult>(); });
}

BatchStageEnvironmentResult
build_batch_stage_environment(const BorrowedLlamaModel* /*model*/,
                              const BorrowedLlamaContext* /*ctx*/,
                              const StageEnvironmentSpecRecord& /*spec*/) noexcept {
    return guarded<BatchStageEnvironmentResult>(
        [] { return execution_core_only<BatchStageEnvironmentResult>(); });
}

SingleStepResult execute_single_step(
    const BorrowedLlamaModel* /*model*/, BorrowedLlamaContext* /*ctx*/,
    const SingleStepContextRecord& /*target*/, rust::Slice<const rust::Str> /*contract_strs*/,
    rust::Slice<const StageContractAuxRange> /*contract_aux*/,
    rust::Slice<const rust::Str> /*resident_tensor_names*/,
    rust::Slice<const rust::Str> /*realized_parameters*/,
    const SingleStepRequestRecord& /*request*/, rust::Slice<const std::int32_t> /*tokens*/,
    rust::Slice<const std::int32_t> /*positions*/,
    rust::Slice<const std::uint8_t> /*input_payload*/,
    rust::Slice<const ActivationBoundaryRecord> /*output_boundaries*/,
    rust::Slice<const ActivationFrameDescRecord> /*output_frame_descs*/,
    rust::Slice<const ActivationResolvedPartRecord> /*resolved_parts*/,
    rust::Slice<const ActivationPartDescRecord> /*pending_optional_parts*/,
    ChatSamplerHandle* /*sampler*/, SessionStateHandle& /*session_state*/,
    NativeBatchScratchHandle& /*scratch*/) noexcept {
    return guarded<SingleStepResult>([] { return execution_core_only<SingleStepResult>(); });
}

LegacyBatchResult execute_legacy_decode_batch(const BorrowedLlamaModel* /*model*/,
                                              BorrowedLlamaContext* /*ctx*/,
                                              const LegacyBatchTargetRecord& /*target*/,
                                              rust::Slice<const BorrowedNativeBatchLane> /*lanes*/,
                                              NativeBatchScratchHandle& /*scratch*/) noexcept {
    return guarded<LegacyBatchResult>([] { return execution_core_only<LegacyBatchResult>(); });
}

BatchIterationResultRecord
execute_batch_iteration(const BorrowedLlamaModel* /*model*/, BorrowedLlamaContext* /*ctx*/,
                        const BatchExecutionTargetRecord& /*target*/,
                        rust::Slice<const BorrowedNativeIterationItem> /*items*/,
                        rust::Slice<const ActivationBoundaryRecord> /*boundaries*/,
                        rust::Slice<const ActivationFrameDescRecord> /*frame_descs*/,
                        rust::Slice<const OutputFramePlanRecord> /*output_plans*/,
                        rust::Slice<const ActivationResolvedPartRecord> /*resolved_parts*/,
                        rust::Slice<const ActivationPartDescRecord> /*pending_optional_parts*/,
                        NativeBatchScratchHandle& /*scratch*/) noexcept {
    return guarded<BatchIterationResultRecord>(
        [] { return execution_core_only<BatchIterationResultRecord>(); });
}

ExportSliceResult
copy_batched_export_tensor(const BorrowedGgmlTensor* /*source_tensor*/,
                           const BatchedExportSliceTargetRecord& /*target*/,
                           rust::Slice<std::uint8_t> /*destination_payload*/) noexcept {
    return guarded<ExportSliceResult>([] { return execution_core_only<ExportSliceResult>(); });
}

ActivationFrameReadoutResult
read_context_activation_frame(BorrowedLlamaContext* /*ctx*/,
                              const ActivationFrameReadoutSpecRecord& /*spec*/) noexcept {
    return guarded<ActivationFrameReadoutResult>(
        [] { return execution_core_only<ActivationFrameReadoutResult>(); });
}

// NOLINTNEXTLINE(skippy-bridge-barrier): constant 0 in SKIPPY_SYS_CORE_ONLY; cannot throw
std::size_t ResidentPrefixCacheHandle::entry_count() const noexcept { return 0; }

BorrowedResidentBytesResult
ResidentPrefixCacheHandle::reserve_checkpoints(std::uint64_t /*max_bytes*/) noexcept {
    return guarded<BorrowedResidentBytesResult>(
        [] { return state_core_only<BorrowedResidentBytesResult>(); });
}

BorrowedResidentSaveResult
ResidentPrefixCacheHandle::save_prefix(BorrowedLlamaContext* /*ctx*/,
                                       BorrowedResidentSaveSpec /*spec*/,
                                       rust::Slice<const std::int32_t> /*prefix_tokens*/) noexcept {
    return guarded<BorrowedResidentSaveResult>(
        [] { return state_core_only<BorrowedResidentSaveResult>(); });
}

BorrowedResidentSaveResult ResidentPrefixCacheHandle::save_prefix_checked(
    BorrowedLlamaContext* /*ctx*/, const VerifyWindowHostHandle& /*verify_host*/,
    BorrowedResidentSaveSpec /*spec*/, rust::Slice<const std::int32_t> /*prefix_tokens*/) noexcept {
    return guarded<BorrowedResidentSaveResult>(
        [] { return state_core_only<BorrowedResidentSaveResult>(); });
}

BorrowedStateOpResult
ResidentPrefixCacheHandle::restore_prefix(BorrowedLlamaContext* /*ctx*/,
                                          BorrowedResidentRestoreSpec /*spec*/,
                                          rust::Slice<const std::int32_t> /*tokens*/) noexcept {
    return guarded<BorrowedStateOpResult>([] { return state_core_only<BorrowedStateOpResult>(); });
}

BorrowedResidentDropResult
ResidentPrefixCacheHandle::drop_sequence(BorrowedLlamaContext* /*ctx*/,
                                         std::int32_t /*cache_seq_id*/) noexcept {
    return guarded<BorrowedResidentDropResult>(
        [] { return state_core_only<BorrowedResidentDropResult>(); });
}

BorrowedResidentDropResult ResidentPrefixCacheHandle::drop_sequences(
    BorrowedLlamaContext* /*ctx*/, rust::Slice<const std::int32_t> /*cache_seq_ids*/) noexcept {
    return guarded<BorrowedResidentDropResult>(
        [] { return state_core_only<BorrowedResidentDropResult>(); });
}

BorrowedResidentBytesResult
ResidentPrefixCacheHandle::resident_prefix_bytes(const BorrowedLlamaContext* /*ctx*/,
                                                 std::int32_t /*cache_seq_id*/) const noexcept {
    return guarded<BorrowedResidentBytesResult>(
        [] { return state_core_only<BorrowedResidentBytesResult>(); });
}

BorrowedKvPageLayoutResult
ResidentPrefixCacheHandle::export_resident_kv_page_layout(BorrowedLlamaContext* /*ctx*/,
                                                          std::int32_t /*cache_seq_id*/,
                                                          BorrowedKvPageQuery /*query*/) noexcept {
    return guarded<BorrowedKvPageLayoutResult>(
        [] { return state_core_only<BorrowedKvPageLayoutResult>(); });
}

BorrowedKvPageExportResult ResidentPrefixCacheHandle::export_resident_kv_page_into(
    BorrowedLlamaContext* /*ctx*/, std::int32_t /*cache_seq_id*/, BorrowedKvPageQuery /*query*/,
    rust::Slice<std::uint8_t> /*output*/) noexcept {
    return guarded<BorrowedKvPageExportResult>(
        [] { return state_core_only<BorrowedKvPageExportResult>(); });
}

BorrowedKvPageExportResult ResidentPrefixCacheHandle::export_resident_kv_page_component_into(
    BorrowedLlamaContext* /*ctx*/, std::int32_t /*cache_seq_id*/, BorrowedKvPageQuery /*query*/,
    std::uint32_t /*role*/, rust::Slice<std::uint8_t> /*output*/) noexcept {
    return guarded<BorrowedKvPageExportResult>(
        [] { return state_core_only<BorrowedKvPageExportResult>(); });
}

BorrowedStateBytesResult ResidentPrefixCacheHandle::resident_recurrent_state_size(
    const BorrowedLlamaContext* /*ctx*/, std::int32_t /*cache_seq_id*/) const noexcept {
    return guarded<BorrowedStateBytesResult>(
        [] { return state_core_only<BorrowedStateBytesResult>(); });
}

BorrowedStateBytesResult ResidentPrefixCacheHandle::export_resident_recurrent_state_into(
    BorrowedLlamaContext* /*ctx*/, std::int32_t /*cache_seq_id*/,
    rust::Slice<std::uint8_t> /*output*/) noexcept {
    return guarded<BorrowedStateBytesResult>(
        [] { return state_core_only<BorrowedStateBytesResult>(); });
}

BorrowedStateOpResult ResidentPrefixCacheHandle::copy_resident_recurrent_range(
    BorrowedLlamaContext* /*ctx*/, std::int32_t /*cache_seq_id*/, std::size_t /*offset*/,
    rust::Slice<std::uint8_t> /*output*/) noexcept {
    return guarded<BorrowedStateOpResult>([] { return state_core_only<BorrowedStateOpResult>(); });
}

// --- VerifyWindow & MTP Native (SKIPPY_SYS_CORE_ONLY) ---

struct VerifyWindowHostHandle::Impl {};

VerifyWindowHostHandle::VerifyWindowHostHandle() = default;
VerifyWindowHostHandle::~VerifyWindowHostHandle() = default;

// NOLINTNEXTLINE(skippy-bridge-barrier): no-op in SKIPPY_SYS_CORE_ONLY; cannot throw
void VerifyWindowHostHandle::reset() noexcept {}

// NOLINTNEXTLINE(skippy-bridge-barrier): no-op in SKIPPY_SYS_CORE_ONLY; cannot throw
bool VerifyWindowHostHandle::has_inplace_window() const noexcept { return false; }

MtpNativeOpResult VerifyWindowHostHandle::clear_mtp_state(BorrowedMtpTargetHandles /*handles*/,
                                                          std::int32_t /*session_pos*/) noexcept {
    return guarded<MtpNativeOpResult>([] { return mtp_native_core_only<MtpNativeOpResult>(); });
}

MtpNativeOpResult VerifyWindowHostHandle::sync_mtp_target_inputs(
    BorrowedMtpTargetHandles /*handles*/, MtpSyncInputSpecRecord /*input_spec*/,
    rust::Slice<const std::int32_t> /*token_ids*/,
    rust::Slice<const float> /*input_embeddings*/) noexcept {
    return guarded<MtpNativeOpResult>([] { return mtp_native_core_only<MtpNativeOpResult>(); });
}

MtpNativeDraftResult
VerifyWindowHostHandle::propose_mtp_next_draft(BorrowedMtpTargetHandles /*handles*/,
                                               MtpProposeRequestRecord /*request*/) noexcept {
    return guarded<MtpNativeDraftResult>(
        [] { return mtp_native_core_only<MtpNativeDraftResult>(); });
}

VerifyWindowHostResult new_verify_window_host() noexcept {
    return guarded<VerifyWindowHostResult>(
        [] { return state_core_only<VerifyWindowHostResult>(); });
}

BorrowedStateOpResult borrowed_trim_sequence(BorrowedLlamaContext* /*ctx*/,
                                             BorrowedTrimSequenceSpecRecord /*spec*/) noexcept {
    return guarded<BorrowedStateOpResult>([] { return state_core_only<BorrowedStateOpResult>(); });
}

struct MtpScratchHandle::Impl {};

MtpScratchHandle::MtpScratchHandle() = default;
MtpScratchHandle::~MtpScratchHandle() = default;

// NOLINTNEXTLINE(skippy-bridge-barrier): no-op in SKIPPY_SYS_CORE_ONLY; cannot throw
void MtpScratchHandle::clear() noexcept {}

MtpScratchCreateResult new_mtp_scratch() noexcept {
    return guarded<MtpScratchCreateResult>(
        [] { return mtp_native_core_only<MtpScratchCreateResult>(); });
}

MtpCapabilitiesResult inspect_mtp_capabilities(BorrowedMtpTargetHandles /*handles*/) noexcept {
    return guarded<MtpCapabilitiesResult>(
        [] { return mtp_native_core_only<MtpCapabilitiesResult>(); });
}

MtpNativeOpResult configure_nextn_embeddings(BorrowedLlamaContext* /*ctx*/, bool /*enabled*/,
                                             MtpNextnMaskMode /*mask_mode*/) noexcept {
    return guarded<MtpNativeOpResult>([] { return mtp_native_core_only<MtpNativeOpResult>(); });
}

MtpNativeBoolResult
configure_nextn_device_transfer(BorrowedMtpDeviceTransferConfig /*config*/) noexcept {
    return guarded<MtpNativeBoolResult>([] { return mtp_native_core_only<MtpNativeBoolResult>(); });
}

MtpNativeOpResult read_nextn_embeddings_rows(BorrowedLlamaContext* /*ctx*/,
                                             MtpNextnRowSliceRecord /*slice*/,
                                             rust::Slice<float> /*out*/) noexcept {
    return guarded<MtpNativeOpResult>([] { return mtp_native_core_only<MtpNativeOpResult>(); });
}

MtpNativeOpResult write_nextn_embeddings_rows(BorrowedLlamaContext* /*ctx*/,
                                              MtpNextnRowSliceRecord /*slice*/,
                                              rust::Slice<const float> /*data*/) noexcept {
    return guarded<MtpNativeOpResult>([] { return mtp_native_core_only<MtpNativeOpResult>(); });
}

MtpNativeTokenResult greedy_sample_context(const BorrowedLlamaModel* /*model*/,
                                           BorrowedLlamaContext* /*ctx*/,
                                           std::int32_t /*row_index*/) noexcept {
    return guarded<MtpNativeTokenResult>(
        [] { return mtp_native_core_only<MtpNativeTokenResult>(); });
}

MtpNativeOpResult clear_mtp_state(BorrowedMtpTargetHandles /*handles*/,
                                  std::int32_t /*session_pos*/,
                                  MtpPrefixStateHandle& /*state*/) noexcept {
    return guarded<MtpNativeOpResult>([] { return mtp_native_core_only<MtpNativeOpResult>(); });
}

MtpNativeOpResult trim_mtp_state(BorrowedMtpTargetHandles /*handles*/, std::int32_t /*token_count*/,
                                 MtpPrefixStateHandle& /*state*/) noexcept {
    return guarded<MtpNativeOpResult>([] { return mtp_native_core_only<MtpNativeOpResult>(); });
}

MtpNativeOpResult sync_mtp_target_inputs(BorrowedMtpTargetHandles /*handles*/,
                                         MtpSyncInputSpecRecord /*input_spec*/,
                                         rust::Slice<const std::int32_t> /*token_ids*/,
                                         rust::Slice<const float> /*input_embeddings*/,
                                         MtpPrefixStateHandle& /*state*/,
                                         MtpScratchHandle& /*scratch*/) noexcept {
    return guarded<MtpNativeOpResult>([] { return mtp_native_core_only<MtpNativeOpResult>(); });
}

MtpNativeDraftResult propose_mtp_next_draft(BorrowedMtpTargetHandles /*handles*/,
                                            MtpProposeRequestRecord /*request*/,
                                            MtpPrefixStateHandle& /*state*/,
                                            MtpScratchHandle& /*scratch*/) noexcept {
    return guarded<MtpNativeDraftResult>(
        [] { return mtp_native_core_only<MtpNativeDraftResult>(); });
}

MtpNativeDraftResult propose_mtp_after_row(BorrowedMtpTargetHandles /*handles*/,
                                           MtpProposeAfterRowRequestRecord /*request*/,
                                           MtpPrefixStateHandle& /*state*/,
                                           MtpScratchHandle& /*scratch*/) noexcept {
    return guarded<MtpNativeDraftResult>(
        [] { return mtp_native_core_only<MtpNativeDraftResult>(); });
}

// NOLINTNEXTLINE(skippy-bridge-barrier): constant nullptr in SKIPPY_SYS_CORE_ONLY; cannot throw
BorrowedLlamaContext* companion_mtp_context(const BorrowedLlamaContext* /*ctx*/) noexcept {
    return nullptr;
}

MtpNativeOpResult configure_external_mtp_capture(BorrowedLlamaContext* /*ctx*/,
                                                 bool /*enable*/) noexcept {
    return guarded<MtpNativeOpResult>([] { return mtp_native_core_only<MtpNativeOpResult>(); });
}

MtpCaptureTakeResult take_external_mtp_embeddings(BorrowedLlamaContext* /*ctx*/) noexcept {
    return guarded<MtpCaptureTakeResult>(
        [] { return mtp_native_core_only<MtpCaptureTakeResult>(); });
}

// NOLINTNEXTLINE(skippy-bridge-barrier): constant POD in SKIPPY_SYS_CORE_ONLY; cannot throw
SkippyAbiVersionRecord staged_abi_version() noexcept {
    return SkippyAbiVersionRecord{.major = 0, .minor = 0, .patch = 0};
}

// NOLINTNEXTLINE(skippy-bridge-barrier): constant 0 in SKIPPY_SYS_CORE_ONLY; cannot throw
std::uint64_t staged_abi_fingerprint() noexcept { return 0; }

ChatParseJsonResult parse_chat_response_json(rust::Str /*generated_text*/,
                                             rust::Str /*metadata_json*/,
                                             bool /*is_partial*/) noexcept {
    return guarded_message<ChatParseJsonResult>("parse_chat_response_json", [] {
        return ChatParseJsonResult{
            .ok = false, .status = -1, .message_json = {}, .error = rust::String::lossy(kCoreOnly)};
    });
}

StagedBoundaryResult staged_model_input_activation_boundary(const StagedModel& /*model*/) noexcept {
    return guarded_message<StagedBoundaryResult>("staged_model_input_activation_boundary", [] {
        return StagedBoundaryResult{.ok = false,
                                    .has_boundary = false,
                                    .error = rust::String::lossy(kCoreOnly),
                                    .boundary = {}};
    });
}

StagedBoundaryResult
staged_model_output_activation_boundary(const StagedModel& /*model*/) noexcept {
    return guarded_message<StagedBoundaryResult>("staged_model_output_activation_boundary", [] {
        return StagedBoundaryResult{.ok = false,
                                    .has_boundary = false,
                                    .error = rust::String::lossy(kCoreOnly),
                                    .boundary = {}};
    });
}

ChatTemplateJsonResult
staged_model_apply_chat_template_json(const StagedModel& /*model*/,
                                      const ChatTemplateJsonRequestRecord& /*request*/) noexcept {
    return guarded_message<ChatTemplateJsonResult>("staged_model_apply_chat_template_json", [] {
        return ChatTemplateJsonResult{.ok = false,
                                      .status = -1,
                                      .prompt = {},
                                      .metadata_json = {},
                                      .error = rust::String::lossy(kCoreOnly)};
    });
}

// NOLINTNEXTLINE(skippy-bridge-barrier): constant nullptr in SKIPPY_SYS_CORE_ONLY; cannot throw
const BorrowedLlamaModel* staged_model_llama_model(const StagedModel& /*model*/) noexcept {
    return nullptr;
}

// NOLINTNEXTLINE(skippy-bridge-barrier): constant nullptr in SKIPPY_SYS_CORE_ONLY; cannot throw
BorrowedLlamaContext* staged_model_llama_context(const StagedModel& /*model*/) noexcept {
    return nullptr;
}

StagedModelStateFlagsResult staged_model_state_flags(const StagedModel& /*model*/) noexcept {
    return StagedModelStateFlagsResult{
        .present = false, .is_recurrent = false, .is_hybrid = false, .is_diffusion = false};
}

StagedMetaValResult staged_model_meta_val_str(const StagedModel& /*model*/,
                                              rust::Str /*key*/) noexcept {
    return StagedMetaValResult{.found = false, .value = {}};
}

// NOLINTNEXTLINE(skippy-bridge-barrier): constant 0 in SKIPPY_SYS_CORE_ONLY; cannot throw
std::int32_t staged_session_position(const StagedSession& /*session*/) noexcept { return 0; }

StagedOpResult staged_session_set_position(StagedSession& /*session*/,
                                           std::int32_t /*n_past*/) noexcept {
    return guarded_message<StagedOpResult>("staged_session_set_position", [] {
        return StagedOpResult{.ok = false, .status = -1, .error = rust::String::lossy(kCoreOnly)};
    });
}

// NOLINTNEXTLINE(skippy-bridge-barrier): constant -1 in SKIPPY_SYS_CORE_ONLY; cannot throw
std::int32_t staged_session_sequence_id(const StagedSession& /*session*/) noexcept { return -1; }

StagedOpResult staged_session_begin_external_decode(StagedSession& /*session*/) noexcept {
    return guarded_message<StagedOpResult>("staged_session_begin_external_decode", [] {
        return StagedOpResult{.ok = false, .status = -1, .error = rust::String::lossy(kCoreOnly)};
    });
}

StagedOpResult staged_session_end_external_decode(StagedSession& /*session*/) noexcept {
    return guarded_message<StagedOpResult>("staged_session_end_external_decode", [] {
        return StagedOpResult{.ok = false, .status = -1, .error = rust::String::lossy(kCoreOnly)};
    });
}

StagedOpResult
staged_session_restore_token_history(StagedSession& /*session*/,
                                     rust::Slice<const std::int32_t> /*tokens*/) noexcept {
    return guarded_message<StagedOpResult>("staged_session_restore_token_history", [] {
        return StagedOpResult{.ok = false, .status = -1, .error = rust::String::lossy(kCoreOnly)};
    });
}

StagedOpResult staged_session_reset(StagedSession& /*session*/) noexcept {
    return guarded_message<StagedOpResult>("staged_session_reset", [] {
        return StagedOpResult{.ok = false, .status = -1, .error = rust::String::lossy(kCoreOnly)};
    });
}

// NOLINTNEXTLINE(skippy-bridge-barrier): constant nullptr in SKIPPY_SYS_CORE_ONLY; cannot throw
BorrowedLlamaContext* staged_session_llama_context(const StagedSession& /*session*/) noexcept {
    return nullptr;
}
} // namespace skippy::ffi

#else // !SKIPPY_SYS_CORE_ONLY

#include "llama/stage_chain.h"

#include "asr.h"
#include "embed.h"
#include "encode.h"
#include "family.h"
#include "llama/asr.h"
#include "llama/backend.h"
#include "llama/causal_readout.h"
#include "llama/model_inventory.h"
#include "llama/mtp.h"
#include "llama/stage_planner.h"
#include "llama/system_one.h"
#include "llama/verify_window.h"
#include "llama/vocab.h"
#include "llama/workloads.h"
#include "rerank.h"
#include "selected_log_probs.h"
#include "types.h"
#include "workload.h"
#include "workload_error.h"

#include <algorithm>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <expected>
#include <filesystem>
#include <iterator>
#include <new>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>
#include <vector>

namespace skippy::ffi {
namespace {

constexpr RuntimeStatus to_status(RuntimeError error) noexcept {
    switch (error) {
    case RuntimeError::InvalidModel: return RuntimeStatus::InvalidModel;
    case RuntimeError::InvalidSession: return RuntimeStatus::InvalidSession;
    case RuntimeError::ModelInUse: return RuntimeStatus::ModelInUse;
    case RuntimeError::AllocationFailed: return RuntimeStatus::AllocationFailed;
    case RuntimeError::LoadFailed: return RuntimeStatus::LoadFailed;
    case RuntimeError::SessionCreationFailed: return RuntimeStatus::SessionCreationFailed;
    case RuntimeError::UnsupportedConfiguration: return RuntimeStatus::UnsupportedConfiguration;
    case RuntimeError::CapacityExceeded: return RuntimeStatus::CapacityExceeded;
    case RuntimeError::InvalidBackendResult: return RuntimeStatus::InvalidBackendResult;
    }
    return RuntimeStatus::InternalError;
}

constexpr WorkloadStatus to_status(const WorkloadFailure& failure) noexcept {
    const WorkloadError error = failure.code;
    switch (error) {
    case WorkloadError::InvalidSession: return WorkloadStatus::InvalidSession;
    case WorkloadError::UnsupportedWorkload: return WorkloadStatus::UnsupportedWorkload;
    case WorkloadError::UnsupportedClassifierCount:
        return WorkloadStatus::UnsupportedClassifierCount;
    case WorkloadError::EmptyInput: return WorkloadStatus::EmptyInput;
    case WorkloadError::TooManyTokens: return WorkloadStatus::TooManyTokens;
    case WorkloadError::TooManySequences: return WorkloadStatus::TooManySequences;
    case WorkloadError::TokenizationFailed: return WorkloadStatus::TokenizationFailed;
    case WorkloadError::NoEmbeddingDimensions: return WorkloadStatus::NoEmbeddingDimensions;
    case WorkloadError::OutputTooSmall: return WorkloadStatus::OutputTooSmall;
    case WorkloadError::AllocationFailed: return WorkloadStatus::AllocationFailed;
    case WorkloadError::DecodeFailed: return WorkloadStatus::DecodeFailed;
    case WorkloadError::EncodeFailed: return WorkloadStatus::EncodeFailed;
    case WorkloadError::NoDecoderStartToken: return WorkloadStatus::NoDecoderStartToken;
    case WorkloadError::NoOutput: return WorkloadStatus::NoOutput;
    case WorkloadError::DimensionMismatch: return WorkloadStatus::DimensionMismatch;
    }
    return WorkloadStatus::InternalError;
}

/// The backend's own failure text, crossing the boundary lossily: native
/// failure text is arbitrary bytes, and an empty message is an empty string.
inline rust::String error_text(const WorkloadFailure& failure) noexcept {
    return rust::String::lossy(failure.message);
}

/// The one spelling of a failed workload result at the boundary: the status
/// and the backend's text travel together, so no call site can keep the code
/// and drop the reason (embed_batch once returned a DecodeFailed with none).
template <typename Result> Result workload_failed(const WorkloadFailure& failure) noexcept {
    Result result{};
    result.status = to_status(failure);
    result.error = error_text(failure);
    return result;
}

constexpr AsrStatus to_status(skippy::AsrErrorKind kind) noexcept {
    switch (kind) {
    case skippy::AsrErrorKind::Unsupported: return AsrStatus::Unsupported;
    case skippy::AsrErrorKind::InvalidArgument: return AsrStatus::InvalidArgument;
    case skippy::AsrErrorKind::ModelError: return AsrStatus::ModelError;
    case skippy::AsrErrorKind::Cancelled: return AsrStatus::Cancelled;
    case skippy::AsrErrorKind::RuntimeError: return AsrStatus::RuntimeError;
    }
    return AsrStatus::RuntimeError;
}

/// An ASR failure carries its reason in the value; it crosses lossily, as
/// every native text does.
inline rust::String error_text(const skippy::AsrError& error) noexcept {
    return rust::String::lossy(error.message);
}

/// The one spelling of a failed ASR result: the status and the reason travel
/// together, as `workload_failed` does for the workload surface.
template <typename Result> Result asr_failed(const skippy::AsrError& error) noexcept {
    Result result{};
    result.status = to_status(error.kind);
    result.error = error_text(error);
    return result;
}

constexpr AsrModelInfo to_info(const skippy::AsrModelInfo& info) noexcept {
    return AsrModelInfo{.multilingual = info.multilingual,
                        .vocab_size = info.vocab_size,
                        .audio_layer_count = info.audio_layer_count,
                        .text_layer_count = info.text_layer_count,
                        .mel_count = info.mel_count,
                        .weights_bytes = info.weights_bytes,
                        .on_accelerator = info.on_accelerator};
}

#if defined(SKIPPY_SYS_DYNAMIC_LOADER)
// Defined in cpp/dynamic_stubs.cpp: whether the bound runtime exported every
// whisper entry point skippy_llama calls. False before a bind, and after a
// bind that found any of them missing.
extern "C" bool skippy_sys_dynamic_whisper_available() noexcept;

// Why an ASR call is refused while none of whisper.cpp is bound.
constexpr const char* kWhisperUnbound =
    "the loaded native runtime does not export whisper.cpp; load a Skippy native "
    "runtime built with speech recognition (skippy_ffi::load_native_runtime_libraries)";

/// The refusal of an ASR call that must not reach an unbound whisper entry
/// point: Unsupported with the reason above, in the shape every ASR failure
/// takes.
template <typename Result> Result whisper_unbound() noexcept {
    return asr_failed<Result>(
        skippy::AsrError{.kind = skippy::AsrErrorKind::Unsupported, .message = kWhisperUnbound});
}

/// Whether an ASR call may reach whisper.cpp.
bool whisper_bound() noexcept { return skippy_sys_dynamic_whisper_available(); }

extern "C" bool skippy_sys_dynamic_laya_available() noexcept;

constexpr const char* kLayaUnbound =
    "the loaded native runtime does not export Laya decision reads "
    "(skippy_ffi::load_native_runtime_libraries)";

bool laya_bound() noexcept { return skippy_sys_dynamic_laya_available(); }

extern "C" bool skippy_sys_dynamic_diffusion_available() noexcept;

constexpr const char* kDiffusionUnbound =
    "the loaded native runtime does not export DiffusionGemma system-one reads "
    "(skippy_ffi::load_native_runtime_libraries)";

bool diffusion_bound() noexcept { return skippy_sys_dynamic_diffusion_available(); }
#endif

constexpr NativePooling to_native(skippy::NativePooling pooling) noexcept {
    return static_cast<NativePooling>(std::to_underlying(pooling));
}

/// The callback whisper.cpp polls between decoder steps. Its user data is the
/// caller's poll itself, handed back unread except for this one cast.
bool asr_abort_trampoline(void* user_data) noexcept {
    return static_cast<const AsrAbort*>(user_data)->asr_abort_poll();
}

constexpr NativePooling to_native(std::optional<Pooling> pooling) noexcept {
    return pooling ? static_cast<NativePooling>(std::to_underlying(*pooling))
                   : NativePooling::Unspecified;
}

constexpr WorkloadInfo to_info(const skippy::WorkloadInfo& info) noexcept {
    return WorkloadInfo{
        .kind = static_cast<WorkloadKind>(std::to_underlying(info.kind)),
        .pooling = to_native(info.pooling),
        .embedding_pooling = to_native(info.embedding_pooling),
        .output_dimensions = info.output_dimensions,
        .classifier_outputs = info.classifier_outputs,
        .has_encoder = info.has_encoder,
        .has_decoder = info.has_decoder,
    };
}

std::string_view as_view(rust::Str text) noexcept { return {text.data(), text.size()}; }

// Moves a freshly minted handle onto the heap for Rust. If that allocation
// fails the handle has not been moved from yet, so the resource is given back.
ModelResult to_result(llama::LlamaRuntime& runtime,
                      std::expected<Model, skippy::LoadFailure> loaded) noexcept {
    if (!loaded) {
        // The loader's reason travels in the failure value; it crosses here,
        // not through state on the runtime.
        return {.status = to_status(loaded.error().code),
                .model = nullptr,
                .error = rust::String::lossy(loaded.error().message)};
    }
    std::unique_ptr<Model> model{new (std::nothrow) Model(std::move(*loaded))};
    if (!model) {
        if (!runtime.unload_model(*loaded)) { /* best-effort cleanup on OOM */
        }
        return {.status = RuntimeStatus::AllocationFailed, .model = nullptr, .error = {}};
    }
    return {.status = RuntimeStatus::Ok, .model = std::move(model), .error = {}};
}

SessionResult to_result(llama::LlamaRuntime& runtime,
                        std::expected<Session, RuntimeError> created) noexcept {
    if (!created) return {.status = to_status(created.error()), .session = nullptr};
    std::unique_ptr<Session> session{new (std::nothrow) Session(std::move(*created))};
    if (!session) {
        if (!runtime.release_session(*created)) { /* best-effort cleanup on OOM */
        }
        return {.status = RuntimeStatus::AllocationFailed, .session = nullptr};
    }
    return {.status = RuntimeStatus::Ok, .session = std::move(session)};
}

template <typename Status>
/// The runtime reports "did it fail, and why" as an unexpected error value.
Status to_plain_status(std::expected<void, RuntimeError> result) noexcept {
    return result.has_value() ? Status::Ok : to_status(result.error());
}

} // namespace

struct Bridge::Impl {
    llama::LlamaRuntime runtime{std::in_place};
    std::vector<Token> token_scratch;
    // Per-call scratch, cleared and rebuilt from the caller's slices on every
    // call and read only inside it: one embed_batch's group split, one
    // rerank_batch's document views.
    std::vector<std::span<const Token>> group_scratch;
    std::vector<std::string_view> document_scratch;
};

Bridge::Bridge() : impl_(std::make_unique<Impl>()) {}
Bridge::~Bridge() = default;

std::unique_ptr<Bridge> new_bridge() noexcept {
    try {
        return std::make_unique<Bridge>();
    } catch (...) {
        return nullptr;
    }
}

namespace {

rust::String hex_of(std::string_view value) {
    static constexpr std::string_view kHex = "0123456789abcdef";
    std::string out;
    out.reserve(value.size() * 2);
    for (const char byte : value) {
        const auto raw = std::bit_cast<unsigned char>(byte);
        out.push_back(kHex[(static_cast<unsigned>(raw) >> 4U) & 0xFU]);
        out.push_back(kHex[raw & 0xFU]);
    }
    return rust::String::lossy(out);
}

/// Splits [0, layers) into `stage_count` contiguous ranges. Both inputs are
/// bounded before any reserve: a caller-supplied stage count past the
/// model's layer count is a typed rejection, not a giant allocation or a
/// pile of zero-width stages (never allocate blind — AGENTS.md).
} // namespace

PlanStagesResult Bridge::plan_stages(rust::Str path, std::uint32_t stage_count) const noexcept {
    return guarded_message<PlanStagesResult>("plan_stages", [&]() -> PlanStagesResult {
        PlanStagesResult result{};
        const auto fail = [](const std::string& message) {
            return in_band_failed<PlanStagesResult>(message);
        };
        if (stage_count == 0) return fail("a plan needs at least one stage");

        const std::string model_path(path);
        auto inventory = skippy::probe::read_inventory(model_path);
        if (!inventory) return fail(inventory.error());
        const auto layers = skippy::probe::layer_count_from(*inventory);
        const auto ranges = split_layers(layers, stage_count);
        if (!ranges) return fail(ranges.error());

        auto lease =
            skippy::llama::plan_model_stages(impl_->runtime.backend(), model_path, *ranges);
        if (!lease) return fail(lease.error().message);
        // The lease pins the plans these configs borrow from; it lives as long as
        // the loop below and the strings are copied into StagePlanInfo anyway.
        result.stages.reserve(lease->configs().size());

        for (const skippy::StageLoadConfig& config : lease->configs()) {
            StagePlanInfo info{};
            info.stage_index = config.stage_index;
            info.profile_id_hex = hex_of(config.profile_id);
            info.graph_identity_hex = hex_of(config.graph_identity);
            info.profile_identity_hex = hex_of(config.profile_identity);
            info.slice_identity_hex = hex_of(config.slice_identity);
            info.source_snapshot_hex = hex_of(config.source_snapshot);
            info.graph_configuration_hex = hex_of(config.graph_configuration);
            info.backend_hex = hex_of(config.backend);
            info.frontier_values = config.frontier_values;
            info.state_effects = config.state_effects;
            info.written_state_effects = config.written_state_effects;
            info.recurrent_state = config.recurrent_state;
            info.layer_start = config.layers.start;
            info.layer_end = config.layers.end;
            info.execution_contract_hex = hex_of(config.execution_contract);
            info.resident_identity_hex.reserve(config.resident_identities.size());
            for (const std::string_view identity : config.resident_identities) {
                info.resident_identity_hex.push_back(hex_of(identity));
            }
            info.import_binding_hex.reserve(config.activation_import_bindings.size());
            info.import_identity_hex.reserve(config.activation_import_identities.size());
            for (const std::string_view value : config.activation_import_identities) {
                info.import_identity_hex.push_back(hex_of(value));
            }
            for (const std::string_view value : config.activation_import_bindings) {
                info.import_binding_hex.push_back(hex_of(value));
            }
            info.export_binding_hex.reserve(config.activation_export_bindings.size());
            info.export_identity_hex.reserve(config.activation_export_identities.size());
            for (const std::string_view value : config.activation_export_identities) {
                info.export_identity_hex.push_back(hex_of(value));
            }
            for (const std::string_view value : config.activation_export_bindings) {
                info.export_binding_hex.push_back(hex_of(value));
            }
            info.request_identity_hex.reserve(config.request_input_identities.size());
            for (const std::string_view value : config.request_input_identities) {
                info.request_identity_hex.push_back(hex_of(value));
            }
            info.request_binding_hex.reserve(config.request_input_bindings.size());
            for (const std::string_view value : config.request_input_bindings) {
                info.request_binding_hex.push_back(hex_of(value));
            }
            result.stages.push_back(std::move(info));
        }
        result.ok = true;
        return result;
    });
}

namespace {

/// The generated enum mirrors the facade's values; this fails to build if not.
constexpr ModelFamily to_ffi(skippy::ModelFamily family) noexcept {
    static_assert(static_cast<unsigned>(skippy::ModelFamily::Bert) ==
                  static_cast<unsigned>(ModelFamily::Bert));
    return static_cast<ModelFamily>(static_cast<unsigned>(family));
}

} // namespace

// NOLINTNEXTLINE(bugprone-easily-swappable-parameters): cxx bridge signature fixed by skippy-sys/src/lib.rs
StagedModelResult Bridge::load_staged_model(rust::Str path, std::uint32_t stages,
                                            std::uint32_t index) noexcept {
    return guarded_message<StagedModelResult>("load_staged_model", [&]() -> StagedModelResult {
        StagedModelResult result{};
        result.ok = false;

        const std::string model_path(path);
        auto inventory = skippy::probe::cached_inventory(model_path);
        if (!inventory) {
            result.error = rust::String::lossy(inventory.error());
            return result;
        }
        const auto layers = skippy::probe::layer_count_from(*inventory);
        const auto ranges = split_layers(layers, stages);
        if (!ranges) {
            result.error = rust::String::lossy(ranges.error());
            return result;
        }
        if (index >= ranges->size()) {
            result.error = rust::String::lossy("stage index is out of range");
            return result;
        }

        auto lease =
            skippy::llama::plan_model_stages(impl_->runtime.backend(), model_path, *ranges);
        if (!lease) {
            result.error = rust::String::lossy(lease.error().message);
            return result;
        }
        // A plain lane is a configless native load: it states the native
        // default rather than letting the facade pick. A caller whose
        // session never verifies drafts passes VerifyRollback::None through
        // the named lane instead.
        auto spec =
            skippy::llama::own(lease->configs()[index], skippy::VerifyRollback::native_default());
        auto model = skippy::llama::StagedModel::open(model_path, spec);
        if (!model) {
            result.error = rust::String::lossy(model.error().message);
            return result;
        }
        result.ok = true;
        result.model = std::make_unique<StagedModel>(std::move(*model));
        return result;
    });
}

// NOLINTNEXTLINE(bugprone-easily-swappable-parameters): cxx bridge signature fixed by skippy-sys/src/lib.rs
StagedModelResult Bridge::load_staged_model_host_experts(rust::Str path, std::uint32_t stages,
                                                         std::uint32_t index,
                                                         std::int32_t host_start,
                                                         std::int32_t host_end) noexcept {
    return guarded_message<StagedModelResult>(
        "load_staged_model_host_experts", [&]() -> StagedModelResult {
            StagedModelResult result{};
            result.ok = false;

            const std::string model_path(path);
            auto inventory = skippy::probe::cached_inventory(model_path);
            if (!inventory) {
                result.error = rust::String::lossy(inventory.error());
                return result;
            }
            const auto layers = skippy::probe::layer_count_from(*inventory);
            const auto ranges = split_layers(layers, stages);
            if (!ranges) {
                result.error = rust::String::lossy(ranges.error());
                return result;
            }
            if (index >= ranges->size()) {
                result.error = rust::String::lossy("stage index is out of range");
                return result;
            }

            auto lease =
                skippy::llama::plan_model_stages(impl_->runtime.backend(), model_path, *ranges);
            if (!lease) {
                result.error = rust::String::lossy(lease.error().message);
                return result;
            }
            auto spec = skippy::llama::own(lease->configs()[index],
                                           skippy::VerifyRollback::native_default());
            spec.host_experts = skippy::LayerRange{host_start, host_end};
            auto model = skippy::llama::StagedModel::open(model_path, spec);
            if (!model) {
                result.error = rust::String::lossy(model.error().message);
                return result;
            }
            result.ok = true;
            result.model = std::make_unique<StagedModel>(std::move(*model));
            return result;
        });
}

// NOLINTNEXTLINE(bugprone-easily-swappable-parameters): cxx bridge signature fixed by skippy-sys/src/lib.rs
StagedModelResult Bridge::load_staged_model_verify_rollback(rust::Str path, std::uint32_t stages,
                                                            std::uint32_t index,
                                                            std::uint32_t rollback) noexcept {
    return guarded_message<StagedModelResult>(
        "load_staged_model_verify_rollback", [&]() -> StagedModelResult {
            StagedModelResult result{};
            result.ok = false;

            const std::string model_path(path);
            auto inventory = skippy::probe::cached_inventory(model_path);
            if (!inventory) {
                result.error = rust::String::lossy(inventory.error());
                return result;
            }
            const auto layers = skippy::probe::layer_count_from(*inventory);
            const auto ranges = split_layers(layers, stages);
            if (!ranges) {
                result.error = rust::String::lossy(ranges.error());
                return result;
            }
            if (index >= ranges->size()) {
                result.error = rust::String::lossy("stage index is out of range");
                return result;
            }

            auto lease =
                skippy::llama::plan_model_stages(impl_->runtime.backend(), model_path, *ranges);
            if (!lease) {
                result.error = rust::String::lossy(lease.error().message);
                return result;
            }
            // 0 is the safe enum's None, not a depth: map it to none() so a
            // non-drafting session opens with n_rs_seq == 0 and verify falls
            // back to checkpoint restore.
            auto verify_rollback = rollback == 0 ? skippy::VerifyRollback::none()
                                                 : skippy::VerifyRollback::in_place(rollback);
            if (!verify_rollback) {
                result.error = rust::String::lossy(verify_rollback.error());
                return result;
            }
            auto spec = skippy::llama::own(lease->configs()[index], *verify_rollback);
            auto model = skippy::llama::StagedModel::open(model_path, spec);
            if (!model) {
                result.error = rust::String::lossy(model.error().message);
                return result;
            }
            result.ok = true;
            result.model = std::make_unique<StagedModel>(std::move(*model));
            return result;
        });
}

namespace {

constexpr skippy::TristateOverride from_ffi_tristate(StagedTristateOverride v) noexcept {
    switch (v) {
    case StagedTristateOverride::Auto: return skippy::TristateOverride::Auto;
    case StagedTristateOverride::ForceFalse: return skippy::TristateOverride::ForceFalse;
    case StagedTristateOverride::ForceTrue: return skippy::TristateOverride::ForceTrue;
    }
    return skippy::TristateOverride::Auto;
}

constexpr skippy::ModelLoadMode from_ffi_load_mode(StagedModelLoadMode m) noexcept {
    switch (m) {
    case StagedModelLoadMode::RuntimeSlice: return skippy::ModelLoadMode::RuntimeSlice;
    case StagedModelLoadMode::LayerPackage: return skippy::ModelLoadMode::LayerPackage;
    case StagedModelLoadMode::ArtifactSlice: return skippy::ModelLoadMode::ArtifactSlice;
    }
    return skippy::ModelLoadMode::LayerPackage;
}

constexpr skippy::MtpSourceMode from_ffi_mtp_source(StagedMtpSourceMode m) noexcept {
    switch (m) {
    case StagedMtpSourceMode::Disabled: return skippy::MtpSourceMode::Disabled;
    case StagedMtpSourceMode::Integrated: return skippy::MtpSourceMode::Integrated;
    case StagedMtpSourceMode::External: return skippy::MtpSourceMode::External;
    }
    return skippy::MtpSourceMode::Disabled;
}

constexpr skippy::ModelSplitMode from_ffi_split_mode(StagedModelSplitMode m) noexcept {
    switch (m) {
    case StagedModelSplitMode::Auto: return skippy::ModelSplitMode::Auto;
    case StagedModelSplitMode::None: return skippy::ModelSplitMode::None;
    case StagedModelSplitMode::Layer: return skippy::ModelSplitMode::Layer;
    case StagedModelSplitMode::Row: return skippy::ModelSplitMode::Row;
    case StagedModelSplitMode::Tensor: return skippy::ModelSplitMode::Tensor;
    }
    return skippy::ModelSplitMode::Auto;
}

std::vector<std::string> copy_rust_strings(const rust::Vec<rust::String>& src) {
    std::vector<std::string> dst;
    dst.reserve(src.size());
    std::ranges::transform(src, std::back_inserter(dst),
                           [](const rust::String& s) { return std::string(s); });
    return dst;
}

skippy::llama::StagedOpenConfig from_ffi_staged_open_config(const StagedOpenConfigRecord& rec) {
    return skippy::llama::StagedOpenConfig{
        .stage_index = rec.stage_index,
        .layer_start = rec.layer_start,
        .layer_end = rec.layer_end,
        .ctx_size = rec.ctx_size,
        .lane_count = rec.lane_count,
        .n_batch = rec.n_batch,
        .n_ubatch = rec.n_ubatch,
        .n_threads = rec.n_threads,
        .n_threads_batch = rec.n_threads_batch,
        .n_gpu_layers = rec.n_gpu_layers,
        .mmap = rec.has_mmap ? std::optional<bool>{rec.mmap} : std::nullopt,
        .mlock = rec.mlock,
        .disable_repack = rec.disable_repack,
        .direct_io = rec.direct_io,
        .check_tensors = rec.check_tensors,
        .no_host_buffer = rec.no_host_buffer,
        .cache_type_k = rec.cache_type_k,
        .cache_type_v = rec.cache_type_v,
        .flash_attn_type = rec.flash_attn_type,
        .load_mode = from_ffi_load_mode(rec.load_mode),
        .mtp_source = from_ffi_mtp_source(rec.mtp_source),
        .selected_backend_device = std::string(rec.selected_backend_device),
        .main_gpu = rec.has_main_gpu ? std::optional<std::int32_t>{rec.main_gpu} : std::nullopt,
        .split_mode = from_ffi_split_mode(rec.split_mode),
        .glm_dsa_policy_profile = rec.glm_dsa_policy_profile,
        .glm_dsa_policy_flags = rec.glm_dsa_policy_flags,
        .glm_dsa_short_prefill_max_tokens = rec.glm_dsa_short_prefill_max_tokens,
        .glm_dsa_direct_sparse_decode_max_top_k = rec.glm_dsa_direct_sparse_decode_max_top_k,
        .glm_dsa_dense_sparse_mask_max_bytes = rec.glm_dsa_dense_sparse_mask_max_bytes,
        .glm_dsa_compact_flash_min_kv = rec.glm_dsa_compact_flash_min_kv,
        .kv_offload = from_ffi_tristate(rec.kv_offload),
        .kv_unified = from_ffi_tristate(rec.kv_unified),
        .swa_full = from_ffi_tristate(rec.swa_full),
        .kv_pool_tokens = rec.kv_pool_tokens,
        .kv_lazy_clear = from_ffi_tristate(rec.kv_lazy_clear),
        .kv_release_pages = from_ffi_tristate(rec.kv_release_pages),
        .kv_row_attention = from_ffi_tristate(rec.kv_row_attention),
        .op_offload = from_ffi_tristate(rec.op_offload),
        .host_experts =
            skippy::LayerRange{.start = rec.host_expert_start, .end = rec.host_expert_end},
        .recurrent_rollback_tokens = rec.recurrent_rollback_tokens,
        .n_rs_resident = rec.n_rs_resident,
        .execution_contract = std::string(rec.execution_contract),
        .resident_identities = copy_rust_strings(rec.resident_identities),
        .import_identities = copy_rust_strings(rec.import_identities),
        .import_bindings = copy_rust_strings(rec.import_bindings),
        .export_identities = copy_rust_strings(rec.export_identities),
        .export_bindings = copy_rust_strings(rec.export_bindings),
    };
}

struct StagedOpenReporterCtx {
    SkippySysRuntimeEventCallback callback = nullptr;
    void* user_data = nullptr;
};

// NOLINTNEXTLINE(skippy-no-raw-pointer): llama_runtime_event_cb trampoline forwarding per-call reporter
void forward_staged_open_event(void* raw_ctx, const llama_runtime_event_v1* event) noexcept {
    if (raw_ctx == nullptr || event == nullptr) return;
    const auto* const ctx = static_cast<const StagedOpenReporterCtx*>(raw_ctx);
    if (ctx->callback == nullptr) return;
    SkippySysRuntimeEventV1 sys_event{};
    static_assert(sizeof(sys_event) == sizeof(*event));
    std::memcpy(&sys_event, event, sizeof(sys_event));
    ctx->callback(ctx->user_data, &sys_event);
}

void attach_staged_open_reporter(const skippy::ffi::BorrowedRuntimeEventReporter* reporter,
                                 StagedOpenReporterCtx& ctx,
                                 skippy::llama::StagedOpenConfig& native_cfg) noexcept {
    if (reporter == nullptr || reporter->callback == nullptr) return;
    ctx.callback = reporter->callback;
    ctx.user_data = reporter->user_data;
    native_cfg.runtime_event_callback = &forward_staged_open_event;
    native_cfg.runtime_event_user_data = &ctx;
}

StagedModelResult to_staged_model_result(
    std::expected<skippy::llama::StagedModel, skippy::llama::StagedFailure> model) {
    if (!model) {
        return StagedModelResult{
            .ok = false,
            .error = rust::String::lossy(model.error().message),
            .model = nullptr,
        };
    }
    return StagedModelResult{
        .ok = true,
        .error = {},
        .model = std::make_unique<StagedModel>(std::move(*model)),
    };
}

} // namespace

StagedModelResult Bridge::open_staged_model(rust::Str path,
                                            const StagedOpenConfigRecord& config) noexcept {
    return guarded_message<StagedModelResult>("open_staged_model", [&]() -> StagedModelResult {
        const auto native_cfg = from_ffi_staged_open_config(config);
        return to_staged_model_result(
            skippy::llama::StagedModel::open(std::string(path), native_cfg));
    });
}

StagedModelResult Bridge::open_staged_model_with_events(
    rust::Str path, const StagedOpenConfigRecord& config,
    const skippy::ffi::BorrowedRuntimeEventReporter* reporter) noexcept {
    return guarded_message<StagedModelResult>(
        "open_staged_model_with_events", [&]() -> StagedModelResult {
            auto native_cfg = from_ffi_staged_open_config(config);
            StagedOpenReporterCtx reporter_ctx{};
            attach_staged_open_reporter(reporter, reporter_ctx, native_cfg);
            return to_staged_model_result(
                skippy::llama::StagedModel::open(std::string(path), native_cfg));
        });
}

StagedModelResult
Bridge::open_staged_model_from_parts(rust::Slice<const rust::String> paths,
                                     const StagedOpenConfigRecord& config) noexcept {
    return guarded_message<StagedModelResult>(
        "open_staged_model_from_parts", [&]() -> StagedModelResult {
            std::vector<std::string> native_paths;
            native_paths.reserve(paths.size());
            std::ranges::transform(paths, std::back_inserter(native_paths),
                                   [](const rust::String& s) { return std::string(s); });
            const auto native_cfg = from_ffi_staged_open_config(config);
            return to_staged_model_result(
                skippy::llama::StagedModel::open_from_parts(native_paths, native_cfg));
        });
}

StagedModelResult Bridge::open_staged_model_from_parts_with_events(
    rust::Slice<const rust::String> paths, const StagedOpenConfigRecord& config,
    const skippy::ffi::BorrowedRuntimeEventReporter* reporter) noexcept {
    return guarded_message<StagedModelResult>(
        "open_staged_model_from_parts_with_events", [&]() -> StagedModelResult {
            std::vector<std::string> native_paths;
            native_paths.reserve(paths.size());
            std::ranges::transform(paths, std::back_inserter(native_paths),
                                   [](const rust::String& s) { return std::string(s); });
            auto native_cfg = from_ffi_staged_open_config(config);
            StagedOpenReporterCtx reporter_ctx{};
            attach_staged_open_reporter(reporter, reporter_ctx, native_cfg);
            return to_staged_model_result(
                skippy::llama::StagedModel::open_from_parts(native_paths, native_cfg));
        });
}

StagedOpResult Bridge::attach_mtp_draft_model(StagedModel& model, rust::Str path,
                                              const StagedOpenConfigRecord& config) noexcept {
    return guarded_message<StagedOpResult>("attach_mtp_draft_model", [&]() -> StagedOpResult {
        const auto native_cfg = from_ffi_staged_open_config(config);
        const auto res = model.get().attach_mtp_draft_model(std::string(path), native_cfg);
        if (!res) {
            return StagedOpResult{
                .ok = false,
                .status = res.error().status,
                .error = rust::String::lossy(res.error().message),
            };
        }
        return StagedOpResult{.ok = true, .status = 0, .error = {}};
    });
}

StagedSessionResult Bridge::create_staged_session(const StagedModel& model) noexcept {
    return guarded_message<StagedSessionResult>(
        "create_staged_session", [&]() -> StagedSessionResult {
            StagedSessionResult result{};
            result.ok = false;
            auto session = model.get().create_session();
            if (!session) {
                result.error = rust::String::lossy(session.error().message);
                return result;
            }
            result.ok = true;
            result.session = std::make_unique<StagedSession>(std::move(*session));
            return result;
        });
}

StagedEmbedResult Bridge::staged_embed(StagedSession& session,
                                       rust::Slice<const std::int32_t> tokens,
                                       rust::Slice<float> output) noexcept {
    return guarded_message<StagedEmbedResult>("staged_embed", [&]() -> StagedEmbedResult {
        StagedEmbedResult result{};
        result.ok = false;

        auto produced =
            session.get().embed(std::span<const llama_token>{tokens.data(), tokens.size()}, output);
        if (!produced) {
            result.error = rust::String::lossy(produced.error().message);
            return result;
        }
        result.ok = true;
        result.dimensions = *produced;
        return result;
    });
}

ReadoutResult Bridge::staged_readout(StagedSession& session, rust::Slice<const std::int32_t> tokens,
                                     rust::Slice<const std::int32_t> selected) noexcept {
    return guarded_message<ReadoutResult>("staged_readout", [&]() -> ReadoutResult {
        ReadoutResult result{};
        result.ok = false;

        // Scoped enums: convert the int32 wire values once, at this boundary.
        std::vector<skippy::Token> fed;
        fed.reserve(tokens.size());
        for (const std::int32_t token : tokens)
            fed.push_back(static_cast<skippy::Token>(token));
        std::vector<skippy::Token> ids;
        ids.reserve(selected.size());
        for (const std::int32_t token : selected)
            ids.push_back(static_cast<skippy::Token>(token));

        float scores[skippy::detail::max_selected_tokens];
        // The span's extent is the buffer's real one: an oversized selection
        // is rejected by the facade's bound instead of a span that lies about
        // its length steering the write past the stack buffer.
        const auto read = skippy::llama::read_selected_log_probs(session.get(), fed, ids,
                                                                 std::span<float>(scores));
        if (!read) {
            result.status = read.error().status;
            result.error = rust::String::lossy(read.error().message);
            return result;
        }
        result.scores.reserve(ids.size());
        for (const float score : std::span{scores}.first(ids.size())) {
            result.scores.push_back(score);
        }
        result.ok = true;
        return result;
    });
}

// NOLINTNEXTLINE(skippy-bridge-barrier): nothrow C-ABI getter; nothing can throw across it
std::int32_t Bridge::staged_batch_width(const StagedSession& session) const noexcept {
    return skippy::narrow<std::int32_t>(session.get().batch_width()).value_or(0);
}

ModelFamily Bridge::model_family(rust::Str path) const noexcept {
    // Any failure - including bad_alloc copying the path - reads as unknown.
    return guarded<ModelFamily>([&]() -> ModelFamily {
        const std::string model_path(path);
        auto architecture = skippy::probe::model_architecture(model_path);
        if (!architecture) return ModelFamily::Unknown;
        return to_ffi(skippy::family_of(*architecture));
    });
}

ChainValidation Bridge::validate_chain(rust::Str path, std::uint32_t stage_count) const noexcept {
    return guarded_message<ChainValidation>("validate_chain", [&]() -> ChainValidation {
        ChainValidation result{};
        result.ok = false;

        const std::string model_path(path);
        auto inventory = skippy::probe::cached_inventory(model_path);
        if (!inventory) {
            result.error = rust::String::lossy(inventory.error());
            return result;
        }
        const auto layers = skippy::probe::layer_count_from(*inventory);
        const auto ranges = split_layers(layers, stage_count);
        if (!ranges) {
            result.error = rust::String::lossy(ranges.error());
            return result;
        }

        auto plans = skippy::llama::plan_model_plans(impl_->runtime.backend(), model_path, *ranges);
        if (!plans) {
            result.error = rust::String::lossy(plans.error().message);
            return result;
        }
        if (const auto failure = skippy::validate_chain(*plans); !failure) {
            result.error = rust::String::lossy("plan chain rejected: " +
                                               std::string(skippy::describe(failure.error())));
            return result;
        }
        result.ok = true;
        return result;
    });
}

ModelResult Bridge::load_model(rust::Str path) noexcept {
    return guarded<ModelResult>([&] {
        return to_result(impl_->runtime, impl_->runtime.load_model(
                                             ModelConfig{.path = std::string(as_view(path))}));
    });
}

RuntimeStatus Bridge::unload_model(Model& model) noexcept {
    return guarded<RuntimeStatus>(
        [&] { return to_plain_status<RuntimeStatus>(impl_->runtime.unload_model(model)); });
}

SessionResult Bridge::create_session(const Model& model, SessionConfig config) noexcept {
    return guarded<SessionResult>([&] {
        return to_result(impl_->runtime,
                         impl_->runtime.create_session(
                             model, skippy::SessionConfig{.dedicated_context = true,
                                                          .max_tokens = config.max_tokens,
                                                          .sequences = config.sequences}));
    });
}

RuntimeStatus Bridge::release_session(Session& session) noexcept {
    return guarded<RuntimeStatus>(
        [&] { return to_plain_status<RuntimeStatus>(impl_->runtime.release_session(session)); });
}

WorkloadResult Bridge::workload(const Session& session) const noexcept {
    return guarded<WorkloadResult>([&] {
        const auto info = impl_->runtime.with_session(
            session, [](const llama::LlamaSession& native) { return to_info(native.workload()); });
        if (!info) return WorkloadResult{.status = to_status(info.error()), .info = {}};
        return WorkloadResult{.status = RuntimeStatus::Ok, .info = *info};
    });
}

WorkloadStatus Bridge::tokenize(const Session& session, rust::Str text,
                                rust::Vec<std::int32_t>& tokens) noexcept {
    return guarded<WorkloadStatus>([&] {
        const auto tokenized = impl_->runtime.with_session(
            session, [&](llama::LlamaSession& native) { return native.tokenize(as_view(text)); });
        if (!tokenized) return WorkloadStatus::InvalidSession;
        if (!*tokenized) return to_status(tokenized->error());

        tokens.clear();
        tokens.reserve((*tokenized)->size());
        std::ranges::for_each(**tokenized,
                              [&](Token token) { tokens.push_back(std::to_underlying(token)); });
        return WorkloadStatus::Ok;
    });
}

EmbedResult Bridge::embed(const Session& session, rust::Slice<const std::int32_t> tokens,
                          rust::Slice<float> output) noexcept {
    return guarded<EmbedResult>([&] {
        const auto result = skippy::embed(
            impl_->runtime, session, as_tokens(tokens, impl_->token_scratch),
            EmbeddingOutput<F32Format>{.values = {output.data(), output.size()}, .metadata = {}});
        if (result)
            return EmbedResult{
                .status = WorkloadStatus::Ok, .dimensions = result->dimensions, .error = {}};

        auto failed = workload_failed<EmbedResult>(result.error());
        if (result.error().code == WorkloadError::OutputTooSmall) {
            failed.dimensions = impl_->runtime
                                    .with_session(session,
                                                  [](const llama::LlamaSession& native) {
                                                      return native.embedding_dimensions();
                                                  })
                                    .value_or(0);
        }
        return failed;
    });
}

EmbedResult Bridge::embed_batch(const Session& session, rust::Slice<const std::int32_t> tokens,
                                rust::Slice<const std::uint32_t> lengths,
                                rust::Slice<float> output) noexcept {
    return guarded<EmbedResult>([&] {
        const auto flat = as_tokens(tokens, impl_->token_scratch);

        // Split the flattened buffer into the per-group views embed_batch takes.
        auto& groups = impl_->group_scratch;
        groups.clear();
        groups.reserve(lengths.size());
        std::size_t at = 0;
        for (const std::uint32_t length : lengths) {
            // `at` never exceeds flat.size(), so the difference is exact, while
            // `at + length` could wrap on a buffer near usize's limit.
            if (length > flat.size() - at)
                return EmbedResult{
                    .status = WorkloadStatus::EmptyInput, .dimensions = 0, .error = {}};
            groups.emplace_back(flat.subspan(at, length));
            at += length;
        }
        if (at != flat.size())
            return EmbedResult{.status = WorkloadStatus::EmptyInput, .dimensions = 0, .error = {}};

        const auto result = skippy::embed_batch(
            impl_->runtime, session, groups,
            EmbeddingOutput<F32Format>{.values = {output.data(), output.size()}, .metadata = {}});
        if (result)
            return EmbedResult{
                .status = WorkloadStatus::Ok, .dimensions = result->dimensions, .error = {}};

        auto failed = workload_failed<EmbedResult>(result.error());
        if (result.error().code == WorkloadError::OutputTooSmall) {
            failed.dimensions = impl_->runtime
                                    .with_session(session,
                                                  [](const llama::LlamaSession& native) {
                                                      return native.embedding_dimensions();
                                                  })
                                    .value_or(0);
        }
        return failed;
    });
}

RerankResult Bridge::rerank(const Session& session, rust::Str query, rust::Str document) noexcept {
    return guarded<RerankResult>([&] {
        const auto result =
            skippy::rerank(impl_->runtime, session, as_view(query), as_view(document));
        if (!result) return workload_failed<RerankResult>(result.error());
        return RerankResult{.status = WorkloadStatus::Ok,
                            .score = result->score,
                            .token_count = result->token_count,
                            .error = {}};
    });
}

RerankBatchResult Bridge::rerank_batch(const Session& session, rust::Str query,
                                       rust::Slice<const rust::Str> documents,
                                       rust::Slice<float> scores) noexcept {
    return guarded<RerankBatchResult>([&] {
        // The document views borrow the caller's slices, so the scratch is
        // emptied before it is rebuilt and again once the call is done.
        auto& views = impl_->document_scratch;
        views.clear();
        views.reserve(documents.size());
        for (const rust::Str document : documents) {
            views.emplace_back(document.data(), document.size());
        }
        const auto result = skippy::rerank_batch(
            impl_->runtime, session, std::string_view{query.data(), query.size()}, views,
            std::span<float>{scores.data(), scores.size()});
        views.clear();
        return result ? RerankBatchResult{.status = WorkloadStatus::Ok, .error = {}}
                      : workload_failed<RerankBatchResult>(result.error());
    });
}

EncodeResult Bridge::encode(const Session& session,
                            rust::Slice<const std::int32_t> tokens) noexcept {
    return guarded<EncodeResult>([&] {
        const auto result =
            skippy::encode_prompt(impl_->runtime, session, as_tokens(tokens, impl_->token_scratch));
        if (!result) {
            auto failed = workload_failed<EncodeResult>(result.error());
            failed.decoder_start = -1;
            return failed;
        }
        return EncodeResult{.status = WorkloadStatus::Ok,
                            .decoder_start = std::to_underlying(*result),
                            .error = {}};
    });
}

// Compile-time tests: the boundary enums stay value-compatible with the core.
static_assert(std::to_underlying(WorkloadKind::CausalGeneration) ==
              std::to_underlying(skippy::WorkloadKind::CausalGeneration));
static_assert(std::to_underlying(WorkloadKind::Embedding) ==
              std::to_underlying(skippy::WorkloadKind::Embedding));
static_assert(std::to_underlying(WorkloadKind::Rerank) ==
              std::to_underlying(skippy::WorkloadKind::Rerank));
static_assert(std::to_underlying(WorkloadKind::EncoderDecoder) ==
              std::to_underlying(skippy::WorkloadKind::EncoderDecoder));

static_assert(std::to_underlying(NativePooling::Unspecified) ==
              std::to_underlying(skippy::NativePooling::Unspecified));
static_assert(std::to_underlying(NativePooling::None) ==
              std::to_underlying(skippy::NativePooling::None));
static_assert(std::to_underlying(NativePooling::Mean) ==
              std::to_underlying(skippy::NativePooling::Mean));
static_assert(std::to_underlying(NativePooling::Cls) ==
              std::to_underlying(skippy::NativePooling::Cls));
static_assert(std::to_underlying(NativePooling::Last) ==
              std::to_underlying(skippy::NativePooling::Last));
static_assert(std::to_underlying(NativePooling::Rank) ==
              std::to_underlying(skippy::NativePooling::Rank));
static_assert(std::to_underlying(NativePooling::None) == std::to_underlying(Pooling::None));
static_assert(std::to_underlying(NativePooling::Last) == std::to_underlying(Pooling::Last));

static_assert(to_status(RuntimeError::ModelInUse) == RuntimeStatus::ModelInUse);
static_assert(to_status(WorkloadFailure::code_only(WorkloadError::OutputTooSmall)) ==
              WorkloadStatus::OutputTooSmall);
static_assert(to_native(std::optional<Pooling>{}) == NativePooling::Unspecified);
static_assert(to_native(std::optional<Pooling>{Pooling::Mean}) == NativePooling::Mean);
// The struct-path failed_with pin used EmbedResult; its error: String is not
// constexpr-constructible, so the pin lives with the enum path below and the
// struct path is pinned by the runtime suite (guarded<T> arms).
static_assert(failed_with<RuntimeStatus>(RuntimeStatus::InternalError) ==
              RuntimeStatus::InternalError);

static_assert(sizeof(Token) == sizeof(std::int32_t));
// The Rust crate spells the sample bounds as its own numbers; a change on one
// side that is not mirrored fails here or there.
static_assert(skippy::kAsrSampleRate == 16000);
static_assert(skippy::kAsrMaxSamples == 28'800'000);
static_assert(to_status(skippy::AsrErrorKind::Cancelled) == AsrStatus::Cancelled);
// A Rust &[i32] of token ids is already llama's token buffer, so the staged
// and chain paths hand it over as a span and never copy it.
static_assert(std::is_same_v<llama_token, std::int32_t>);

namespace {

/// Collects the terminal frame straight into the Rust-owned result, so no
/// second copy of the frame exists on the C++ side.
struct FrameSink {
    rust::Vec<std::uint8_t>& frame;
    std::optional<std::string> consume(skippy::FrameBytes source) {
        frame.reserve(frame.size() + source.size());
        for (const std::byte byte : source) {
            frame.push_back(std::to_underlying(byte));
        }
        return std::nullopt;
    }
};

} // namespace

ChainResult Bridge::open_chain(rust::Str path, rust::Slice<const std::int32_t> ranges) noexcept {
    return guarded_message<ChainResult>("open_chain", [&]() -> ChainResult {
        ChainResult result{};
        result.ok = false;
        result.chain = std::make_unique<StageChainHandle>();

        if (ranges.size() % 2 != 0) {
            result.error = rust::String::lossy("ranges must be start/end pairs");
            return result;
        }
        std::vector<skippy::LayerRange> layers;
        layers.reserve(ranges.size() / 2);
        for (const std::size_t pair : std::views::iota(std::size_t{0}, ranges.size() / 2)) {
            const std::size_t index = pair * 2;
            layers.push_back(skippy::LayerRange{ranges[index], ranges[index + 1]});
        }
        auto chain = skippy::llama::StageChain::open(std::string(path), layers);
        if (!chain) {
            result.error = rust::String::lossy(chain.error().message);
            return result;
        }
        result.chain = std::make_unique<StageChainHandle>(std::move(*chain));
        result.ok = true;
        return result;
    });
}

ChainRunResult Bridge::run_chain(StageChainHandle& chain,
                                 rust::Slice<const std::int32_t> tokens) noexcept {
    return guarded_message<ChainRunResult>("run_chain", [&]() -> ChainRunResult {
        ChainRunResult result{};
        result.ok = false;
        result.has_frame = false;

        FrameSink sink{result.frame};
        if (auto failure = chain.get().prefill(
                std::span<const llama_token>{tokens.data(), tokens.size()}, sink);
            !failure) {
            result.error = rust::String::lossy(failure.error().message);
            return result;
        }
        result.has_frame = !result.frame.empty();
        result.ok = true;
        return result;
    });
}

bool asr_supported() noexcept {
    bool supported = skippy::llama::asr_supported();
#if defined(SKIPPY_SYS_DYNAMIC_LOADER)
    // whisper.cpp is bound with the rest of the runtime, and a runtime built
    // without it binds none of it: no ASR call may reach it then.
    supported = supported && whisper_bound();
#endif
    return supported;
}

AsrDecodeResult asr_decode_audio(rust::Slice<const std::uint8_t> bytes) noexcept {
    return guarded<AsrDecodeResult>([&] {
#if defined(SKIPPY_SYS_DYNAMIC_LOADER)
        // The decoders are miniaudio and need no whisper entry point, but the
        // surface keeps one answer: asr_supported() is false, so this is too.
        if (!whisper_bound()) return whisper_unbound<AsrDecodeResult>();
#endif
        const auto decoded =
            skippy::llama::decode_audio(std::span<const std::uint8_t>{bytes.data(), bytes.size()});
        if (!decoded) return asr_failed<AsrDecodeResult>(decoded.error());
        AsrDecodeResult result{};
        result.status = AsrStatus::Ok;
        result.samples.reserve(decoded->size());
        std::ranges::for_each(*decoded, [&](float sample) { result.samples.push_back(sample); });
        return result;
    });
}

AsrModelResult asr_model_open(rust::Str path, rust::Str device) noexcept {
    return guarded<AsrModelResult>([&] {
#if defined(SKIPPY_SYS_DYNAMIC_LOADER)
        // Checked first: an unbound stub aborts at its first call, and opening
        // a model makes several.
        if (!whisper_bound()) return whisper_unbound<AsrModelResult>();
#endif
        auto model = skippy::llama::AsrModel::open(as_view(path), as_view(device));
        if (!model) return asr_failed<AsrModelResult>(model.error());
        AsrModelResult result{};
        result.status = AsrStatus::Ok;
        result.model = std::make_unique<AsrModel>(std::move(*model));
        return result;
    });
}

AsrModelInfo asr_model_info(const AsrModel& model) noexcept { return to_info(model.get().info()); }

AsrTranscribeResult AsrModel::transcribe(rust::Slice<const float> samples,
                                         const AsrTranscribeOptions& options,
                                         AsrAbort& abort) const noexcept {
    return guarded<AsrTranscribeResult>([&] {
        const skippy::TranscribeOptions native{
            .language = std::string(as_view(options.language)),
            .translate = options.translate,
            .prompt = std::string(as_view(options.prompt)),
            .temperature = options.temperature,
            .n_threads = options.n_threads,
        };
        auto transcribed = model_.transcribe(std::span<const float>{samples.data(), samples.size()},
                                             native, asr_abort_trampoline, &abort);
        if (!transcribed) return asr_failed<AsrTranscribeResult>(transcribed.error());
        AsrTranscribeResult result{};
        result.status = AsrStatus::Ok;
        result.language = rust::String::lossy(transcribed->language);
        result.duration_seconds = transcribed->duration_seconds;
        result.segments.reserve(transcribed->segments.size());
        for (const skippy::TranscriptSegment& segment : transcribed->segments) {
            result.segments.push_back(TranscriptSegment{
                .start_ms = segment.start_ms,
                .end_ms = segment.end_ms,
                .text = rust::String::lossy(segment.text),
                .no_speech_prob = segment.no_speech_prob,
            });
        }
        return result;
    });
}

namespace {

constexpr BackendDeviceType to_ffi(skippy::llama::BackendDeviceType type) noexcept {
    switch (type) {
    case skippy::llama::BackendDeviceType::Cpu: return BackendDeviceType::Cpu;
    case skippy::llama::BackendDeviceType::Gpu: return BackendDeviceType::Gpu;
    case skippy::llama::BackendDeviceType::IntegratedGpu: return BackendDeviceType::IntegratedGpu;
    case skippy::llama::BackendDeviceType::Accelerator: return BackendDeviceType::Accelerator;
    case skippy::llama::BackendDeviceType::Meta: return BackendDeviceType::Meta;
    }
    return BackendDeviceType::Accelerator;
}

static_assert(std::to_underlying(BackendDeviceType::Cpu) ==
              std::to_underlying(skippy::llama::BackendDeviceType::Cpu));
static_assert(std::to_underlying(BackendDeviceType::Gpu) ==
              std::to_underlying(skippy::llama::BackendDeviceType::Gpu));
static_assert(std::to_underlying(BackendDeviceType::IntegratedGpu) ==
              std::to_underlying(skippy::llama::BackendDeviceType::IntegratedGpu));
static_assert(std::to_underlying(BackendDeviceType::Accelerator) ==
              std::to_underlying(skippy::llama::BackendDeviceType::Accelerator));
static_assert(std::to_underlying(BackendDeviceType::Meta) ==
              std::to_underlying(skippy::llama::BackendDeviceType::Meta));

} // namespace

BackendDevicesResult backend_devices() noexcept {
    return guarded<BackendDevicesResult>([] {
        const auto native = skippy::llama::backend_devices();
        BackendDevicesResult result{};
        result.status = DeviceStatus::Ok;
        result.devices.reserve(native.size());
        std::ranges::for_each(native, [&](const skippy::llama::BackendDeviceInfo& info) {
            result.devices.push_back(BackendDeviceInfo{
                .name = rust::String::lossy(info.name),
                .has_description = info.description.has_value(),
                .description =
                    info.description ? rust::String::lossy(*info.description) : rust::String{},
                .has_device_id = info.device_id.has_value(),
                .device_id = info.device_id ? rust::String::lossy(*info.device_id) : rust::String{},
                .memory_free = info.memory_free,
                .memory_total = info.memory_total,
                .device_type = to_ffi(info.device_type),
                .caps = info.caps,
            });
        });
        return result;
    });
}

namespace {

constexpr ClefStatus to_status(skippy::ClefErrorCode code) noexcept {
    switch (code) {
    case skippy::ClefErrorCode::InvalidArgument: return ClefStatus::InvalidArgument;
    case skippy::ClefErrorCode::ModelError: return ClefStatus::ModelError;
    case skippy::ClefErrorCode::ContextOverflow: return ClefStatus::ContextOverflow;
    case skippy::ClefErrorCode::RuntimeError: return ClefStatus::RuntimeError;
    }
    return ClefStatus::RuntimeError;
}

constexpr ClefOrder to_ffi(skippy::ClefOrder order) noexcept {
    switch (order) {
    case skippy::ClefOrder::None: return ClefOrder::None;
    case skippy::ClefOrder::QuestionNoul: return ClefOrder::QuestionNoul;
    case skippy::ClefOrder::QuestionChoice: return ClefOrder::QuestionChoice;
    case skippy::ClefOrder::QuestionScore: return ClefOrder::QuestionScore;
    case skippy::ClefOrder::Option: return ClefOrder::Option;
    }
    return ClefOrder::None;
}

static_assert(std::to_underlying(ClefOrder::None) == std::to_underlying(skippy::ClefOrder::None));
static_assert(std::to_underlying(ClefOrder::QuestionNoul) ==
              std::to_underlying(skippy::ClefOrder::QuestionNoul));
static_assert(std::to_underlying(ClefOrder::QuestionChoice) ==
              std::to_underlying(skippy::ClefOrder::QuestionChoice));
static_assert(std::to_underlying(ClefOrder::QuestionScore) ==
              std::to_underlying(skippy::ClefOrder::QuestionScore));
static_assert(std::to_underlying(ClefOrder::Option) ==
              std::to_underlying(skippy::ClefOrder::Option));

template <typename Result> Result clef_failed(const skippy::ClefFailure& failure) {
    Result result{};
    result.status = to_status(failure.code);
    result.error = rust::String::lossy(failure.detail);
    return result;
}

ClefModelInfo to_info(const skippy::ClefModelInfo& info) {
    ClefModelInfo out{};
    out.context_tokens = info.context_tokens;
    out.embedding_size = info.embedding_size;
    out.layer_count = info.layer_count;
    out.vocab_size = info.vocab_size;
    out.parameter_count = info.parameter_count;
    out.model_bytes = info.model_bytes;
    out.decision_type = rust::String::lossy(info.decision_type);
    out.decision_metadata.reserve(info.decision_metadata.size());
    std::ranges::for_each(info.decision_metadata, [&](const skippy::ClefMetadataEntry& entry) {
        out.decision_metadata.push_back(ClefMetadataEntry{
            .key = rust::String::lossy(entry.key),
            .value = rust::String::lossy(entry.value),
        });
    });
    return out;
}

} // namespace

ClefModelResult clef_model_open(rust::Str path, std::uint32_t context_tokens, std::int32_t threads,
                                std::int32_t gpu_layers) noexcept {
    return guarded<ClefModelResult>([&] {
        const skippy::llama::ClefOpenOptions options{
            .context_tokens = context_tokens,
            .threads = threads,
            .gpu_layers = gpu_layers,
        };
        auto opened = skippy::llama::ClefModel::open(as_view(path), options);
        if (!opened) return clef_failed<ClefModelResult>(opened.error());
        ClefModelResult result{};
        result.status = ClefStatus::Ok;
        result.info = to_info(opened->info());
        result.model = std::make_unique<ClefModel>(std::move(*opened));
        return result;
    });
}

ClefPlanResult ClefModel::plan(rust::Str request_json) const noexcept {
    return guarded<ClefPlanResult>([&] {
        auto planned = model_.plan(as_view(request_json));
        if (!planned) return clef_failed<ClefPlanResult>(planned.error());
        ClefPlanResult result{};
        result.status = ClefStatus::Ok;
        result.option_count = planned->option_count;
        result.tokens.reserve(planned->tokens.size());
        std::ranges::for_each(planned->tokens, [&](Token token) {
            result.tokens.push_back(std::to_underlying(token));
        });
        result.orders.reserve(planned->orders.size());
        std::ranges::for_each(planned->orders, [&](skippy::ClefOrder order) {
            result.orders.push_back(to_ffi(order));
        });
        return result;
    });
}

ClefReadResult ClefModel::read(rust::Str request_json) noexcept {
    return guarded<ClefReadResult>([&] {
        auto scores = model_.read(as_view(request_json));
        if (!scores) return clef_failed<ClefReadResult>(scores.error());
        ClefReadResult result{};
        result.status = ClefStatus::Ok;
        result.scores.reserve(scores->size());
        std::ranges::for_each(*scores, [&](float score) { result.scores.push_back(score); });
        return result;
    });
}

namespace {

constexpr VocabStatus to_status(skippy::VocabErrorCode code) noexcept {
    switch (code) {
    case skippy::VocabErrorCode::InvalidArgument: return VocabStatus::InvalidArgument;
    case skippy::VocabErrorCode::RuntimeError: return VocabStatus::RuntimeError;
    case skippy::VocabErrorCode::Unsupported: return VocabStatus::Unsupported;
    }
    return VocabStatus::InternalError;
}

template <typename Result> Result vocab_failed(const skippy::VocabFailure& failure) {
    Result result{};
    result.status = to_status(failure.code);
    result.error = rust::String::lossy(failure.message);
    return result;
}

static_assert(std::is_same_v<BorrowedLlamaModel, ::llama_model>);
static_assert(std::is_same_v<BorrowedLlamaContext, ::llama_context>);
static_assert(to_status(skippy::VocabErrorCode::InvalidArgument) == VocabStatus::InvalidArgument);
static_assert(to_status(skippy::VocabErrorCode::RuntimeError) == VocabStatus::RuntimeError);
static_assert(to_status(skippy::VocabErrorCode::Unsupported) == VocabStatus::Unsupported);

constexpr PackageStatus to_status(skippy::PackageErrorCode code) noexcept {
    switch (code) {
    case skippy::PackageErrorCode::InvalidArgument: return PackageStatus::InvalidArgument;
    case skippy::PackageErrorCode::ModelError: return PackageStatus::ModelError;
    case skippy::PackageErrorCode::IoError: return PackageStatus::IoError;
    case skippy::PackageErrorCode::InternalError: return PackageStatus::InternalError;
    case skippy::PackageErrorCode::Unsupported: return PackageStatus::Unsupported;
    }
    return PackageStatus::InternalError;
}

constexpr PackageTensorRole to_ffi(skippy::PackageTensorRole role) noexcept {
    switch (role) {
    case skippy::PackageTensorRole::Unknown: return PackageTensorRole::Unknown;
    case skippy::PackageTensorRole::Metadata: return PackageTensorRole::Metadata;
    case skippy::PackageTensorRole::Embedding: return PackageTensorRole::Embedding;
    case skippy::PackageTensorRole::Layer: return PackageTensorRole::Layer;
    case skippy::PackageTensorRole::FinalNorm: return PackageTensorRole::FinalNorm;
    case skippy::PackageTensorRole::Output: return PackageTensorRole::Output;
    }
    return PackageTensorRole::Unknown;
}

static_assert(std::to_underlying(PackageTensorRole::Unknown) ==
              std::to_underlying(skippy::PackageTensorRole::Unknown));
static_assert(std::to_underlying(PackageTensorRole::Metadata) ==
              std::to_underlying(skippy::PackageTensorRole::Metadata));
static_assert(std::to_underlying(PackageTensorRole::Embedding) ==
              std::to_underlying(skippy::PackageTensorRole::Embedding));
static_assert(std::to_underlying(PackageTensorRole::Layer) ==
              std::to_underlying(skippy::PackageTensorRole::Layer));
static_assert(std::to_underlying(PackageTensorRole::FinalNorm) ==
              std::to_underlying(skippy::PackageTensorRole::FinalNorm));
static_assert(std::to_underlying(PackageTensorRole::Output) ==
              std::to_underlying(skippy::PackageTensorRole::Output));

template <typename Result> Result package_failed(const skippy::PackageFailure& failure) noexcept {
    Result result{};
    result.status = to_status(failure.code);
    result.error = rust::String::lossy(failure.message);
    return result;
}

char8_t to_char8(char ch) { return std::bit_cast<char8_t>(ch); }

std::filesystem::path path_from_utf8(rust::Str utf8) {
    std::u8string u8;
    u8.reserve(utf8.size());
    std::ranges::transform(std::span<const char>{utf8.data(), utf8.size()}, std::back_inserter(u8),
                           to_char8);
    return std::filesystem::path{u8};
}

std::vector<std::filesystem::path> paths_from_utf8(rust::Slice<const rust::Str> inputs) {
    std::vector<std::filesystem::path> paths;
    paths.reserve(inputs.size());
    std::ranges::transform(std::span<const rust::Str>{inputs.data(), inputs.size()},
                           std::back_inserter(paths),
                           [](rust::Str path) { return path_from_utf8(path); });
    return paths;
}

} // namespace

VocabTokenizeResult vocab_tokenize_bounded(const BorrowedLlamaModel* model, rust::Str text,
                                           bool add_special, std::size_t max_tokens) noexcept {
    return guarded<VocabTokenizeResult>([&] {
        const auto tokenized =
            skippy::llama::vocab_tokenize_bounded(model, as_view(text), add_special, max_tokens);
        if (!tokenized) return vocab_failed<VocabTokenizeResult>(tokenized.error());
        if (!*tokenized) {
            return VocabTokenizeResult{
                .status = VocabStatus::Ok,
                .exceeded_limit = true,
                .tokens = {},
                .error = {},
            };
        }
        VocabTokenizeResult result{};
        result.status = VocabStatus::Ok;
        result.exceeded_limit = false;
        result.tokens.reserve((*tokenized)->size());
        std::ranges::for_each(
            **tokenized, [&](Token token) { result.tokens.push_back(std::to_underlying(token)); });
        return result;
    });
}

VocabDetokenizeResult vocab_detokenize_bytes(const BorrowedLlamaModel* model,
                                             rust::Slice<const std::int32_t> tokens) noexcept {
    return guarded<VocabDetokenizeResult>([&] {
        std::vector<Token> scratch;
        const auto decoded =
            skippy::llama::vocab_detokenize_bytes(model, as_tokens(tokens, scratch));
        if (!decoded) return vocab_failed<VocabDetokenizeResult>(decoded.error());
        VocabDetokenizeResult result{};
        result.status = VocabStatus::Ok;
        result.bytes.reserve(decoded->size());
        std::ranges::for_each(*decoded, [&](std::uint8_t byte) { result.bytes.push_back(byte); });
        return result;
    });
}

VocabBoolResult vocab_token_is_eog(const BorrowedLlamaModel* model, std::int32_t token) noexcept {
    return guarded<VocabBoolResult>([&] {
        const auto is_eog = skippy::llama::vocab_token_is_eog(model, Token{token});
        if (!is_eog) return vocab_failed<VocabBoolResult>(is_eog.error());
        return VocabBoolResult{
            .status = VocabStatus::Ok,
            .value = *is_eog,
            .error = {},
        };
    });
}

TokenSignalResult compute_context_token_signal(const BorrowedLlamaModel* model,
                                               BorrowedLlamaContext* ctx,
                                               std::int32_t logits_index) noexcept {
    return guarded<TokenSignalResult>([&] {
        const auto computed = skippy::llama::compute_context_token_signal(model, ctx, logits_index);
        if (!computed) {
            return TokenSignalResult{.status = to_status(computed.error()),
                                     .signal = {},
                                     .error = error_text(computed.error())};
        }
        return TokenSignalResult{
            .status = SignalStatus::Ok,
            .signal = to_ffi(*computed),
            .error = {},
        };
    });
}

ModelPackageOpenResult model_package_open(rust::Str path) noexcept {
    return guarded<ModelPackageOpenResult>([&] {
        auto opened = skippy::llama::ModelPackageInfo::open(path_from_utf8(path));
        if (!opened) return package_failed<ModelPackageOpenResult>(opened.error());
        return ModelPackageOpenResult{
            .status = PackageStatus::Ok,
            .info = std::make_unique<ModelPackageInfo>(std::move(*opened)),
            .error = {},
        };
    });
}

// NOLINTNEXTLINE(skippy-bridge-barrier): nothrow size getter; nothing can throw
std::size_t ModelPackageInfo::tensor_count() const noexcept { return info_.tensor_count(); }

ModelPackageTensorResult ModelPackageInfo::tensor_at(std::size_t index) const noexcept {
    return guarded<ModelPackageTensorResult>([&] {
        const auto tensor = info_.tensor_at(index);
        if (!tensor) return package_failed<ModelPackageTensorResult>(tensor.error());
        return ModelPackageTensorResult{
            .status = PackageStatus::Ok,
            .tensor =
                PackageTensorInfo{
                    .name = rust::String::lossy(tensor->name),
                    .has_layer_index = tensor->layer_index.has_value(),
                    .layer_index = tensor->layer_index.value_or(0),
                    .role = to_ffi(tensor->role),
                    .ggml_type = tensor->ggml_type,
                    .byte_size = tensor->byte_size,
                    .element_count = tensor->element_count,
                },
            .error = {},
        };
    });
}

PackageWriteResult write_gguf_metadata_from_parts(rust::Slice<const rust::Str> input_paths,
                                                  rust::Str output_path) noexcept {
    return guarded<PackageWriteResult>([&] {
        const auto inputs = paths_from_utf8(input_paths);
        const auto output = path_from_utf8(output_path);
        const auto result = skippy::llama::write_gguf_metadata_from_parts(inputs, output);
        if (!result) return package_failed<PackageWriteResult>(result.error());
        return PackageWriteResult{.status = PackageStatus::Ok, .error = {}};
    });
}

PackageWriteResult write_gguf_from_parts(rust::Slice<const rust::Str> input_paths,
                                         rust::Str output_path, bool consume_inputs) noexcept {
    return guarded<PackageWriteResult>([&] {
        const auto inputs = paths_from_utf8(input_paths);
        const auto output = path_from_utf8(output_path);
        const auto result = skippy::llama::write_gguf_from_parts(inputs, output, consume_inputs);
        if (!result) return package_failed<PackageWriteResult>(result.error());
        return PackageWriteResult{.status = PackageStatus::Ok, .error = {}};
    });
}

namespace {

constexpr LayaStatus to_status(skippy::LayaErrorCode code) noexcept {
    switch (code) {
    case skippy::LayaErrorCode::InvalidArgument: return LayaStatus::InvalidArgument;
    case skippy::LayaErrorCode::ModelError: return LayaStatus::ModelError;
    case skippy::LayaErrorCode::RuntimeError: return LayaStatus::RuntimeError;
    case skippy::LayaErrorCode::Unsupported: return LayaStatus::Unsupported;
    }
    return LayaStatus::InternalError;
}

constexpr skippy::LayaQuestionType from_ffi(LayaQuestionType qtype) noexcept {
    switch (qtype) {
    case LayaQuestionType::Choice: return skippy::LayaQuestionType::Choice;
    case LayaQuestionType::Score: return skippy::LayaQuestionType::Score;
    case LayaQuestionType::Noul: return skippy::LayaQuestionType::Noul;
    }
    return skippy::LayaQuestionType::Choice;
}

static_assert(std::to_underlying(LayaQuestionType::Choice) ==
              std::to_underlying(skippy::LayaQuestionType::Choice));
static_assert(std::to_underlying(LayaQuestionType::Score) ==
              std::to_underlying(skippy::LayaQuestionType::Score));
static_assert(std::to_underlying(LayaQuestionType::Noul) ==
              std::to_underlying(skippy::LayaQuestionType::Noul));

template <typename Result> Result laya_failed(const skippy::LayaFailure& failure) noexcept {
    Result result{};
    result.status = to_status(failure.code);
    result.error = rust::String::lossy(failure.message);
    return result;
}

LayaModelInfo to_info(const skippy::LayaModelInfo& info) noexcept {
    LayaModelInfo out{};
    out.max_len = info.budget.max_len();
    out.head_max_len = info.budget.head_max_len();
    out.max_markers = info.max_markers;
    out.action_classes = info.budget.action_classes();
    out.cls_token_id = std::to_underlying(info.cls_token_id);
    out.sep_token_id = std::to_underlying(info.sep_token_id);
    out.mask_token_id = std::to_underlying(info.mask_token_id);
    out.embedding_size = info.embedding_size;
    out.layer_count = info.layer_count;
    out.parameter_count = info.parameter_count;
    std::ranges::copy(info.temperature, out.temperature.begin());
    return out;
}

} // namespace

// NOLINTNEXTLINE(skippy-bridge-barrier): returns dynamic availability flag or constant true; cannot throw
bool laya_supported() noexcept {
#if defined(SKIPPY_SYS_DYNAMIC_LOADER)
    return laya_bound();
#else
    return true;
#endif
}

LayaModelResult laya_model_open(rust::Str path, std::int32_t n_threads, rust::Str device) noexcept {
    return guarded<LayaModelResult>([&] {
#if defined(SKIPPY_SYS_DYNAMIC_LOADER)
        if (!laya_bound()) {
            return laya_failed<LayaModelResult>(skippy::LayaFailure{
                .code = skippy::LayaErrorCode::Unsupported,
                .message = kLayaUnbound,
            });
        }
#endif
        auto opened =
            skippy::llama::LayaModel::open(path_from_utf8(path), n_threads, as_view(device));
        if (!opened) return laya_failed<LayaModelResult>(opened.error());
        LayaModelResult result{};
        result.status = LayaStatus::Ok;
        result.info = to_info(opened->info());
        result.model = std::make_unique<LayaModel>(std::move(*opened));
        return result;
    });
}

LayaMemoryResult LayaModel::memory() noexcept {
    return guarded<LayaMemoryResult>([&] {
        const auto measured = model_.memory();
        if (!measured) return laya_failed<LayaMemoryResult>(measured.error());
        return LayaMemoryResult{
            .status = LayaStatus::Ok,
            .memory =
                LayaMemoryInfo{
                    .weights_bytes = measured->weights_bytes,
                    .compute_bytes = measured->compute_bytes,
                    .host_scratch_bytes = measured->host_scratch_bytes,
                    .on_accelerator = measured->on_accelerator,
                },
            .error = {},
        };
    });
}

LayaTokenizeResult LayaModel::tokenize(rust::Str text) const noexcept {
    return guarded<LayaTokenizeResult>([&] {
        const auto tokenized = model_.tokenize(as_view(text));
        if (!tokenized) return laya_failed<LayaTokenizeResult>(tokenized.error());
        LayaTokenizeResult result{};
        result.status = LayaStatus::Ok;
        result.tokens.reserve(tokenized->size());
        std::ranges::copy(*tokenized, std::back_inserter(result.tokens));
        return result;
    });
}

LayaReadResult LayaModel::read(rust::Slice<const std::int32_t> tokens,
                               rust::Slice<const std::int32_t> marker_positions,
                               rust::Slice<const LayaSequence> sequences) noexcept {
    return guarded<LayaReadResult>([&] {
        std::vector<skippy::LayaSequenceSpec> specs;
        specs.reserve(sequences.size());
        std::ranges::transform(sequences, std::back_inserter(specs), [](const LayaSequence& seq) {
            return skippy::LayaSequenceSpec{
                .token_offset = seq.token_offset,
                .token_count = seq.token_count,
                .qtype = from_ffi(seq.qtype),
                .marker_offset = seq.marker_offset,
                .marker_count = seq.marker_count,
            };
        });
        auto read_out = model_.read(
            std::span<const std::int32_t>{tokens.data(), tokens.size()},
            std::span<const std::int32_t>{marker_positions.data(), marker_positions.size()}, specs);
        if (!read_out) return laya_failed<LayaReadResult>(read_out.error());
        LayaReadResult result{};
        result.status = LayaStatus::Ok;
        result.logits.reserve(read_out->logits.size());
        std::ranges::copy(read_out->logits, std::back_inserter(result.logits));
        result.act_logits.reserve(read_out->act_logits.size());
        std::ranges::copy(read_out->act_logits, std::back_inserter(result.act_logits));
        return result;
    });
}

namespace {

constexpr SystemOneStatus to_status(skippy::SystemOneErrorCode code) noexcept {
    switch (code) {
    case skippy::SystemOneErrorCode::InvalidArgument: return SystemOneStatus::InvalidArgument;
    case skippy::SystemOneErrorCode::Unsupported: return SystemOneStatus::Unsupported;
    case skippy::SystemOneErrorCode::ModelError: return SystemOneStatus::ModelError;
    case skippy::SystemOneErrorCode::RuntimeError: return SystemOneStatus::RuntimeError;
    case skippy::SystemOneErrorCode::BufferTooSmall: return SystemOneStatus::BufferTooSmall;
    }
    return SystemOneStatus::InternalError;
}

template <typename Result>
Result system_one_failed(const skippy::SystemOneFailure& failure) noexcept {
    Result result{};
    result.status = to_status(failure.code);
    result.error = rust::String::lossy(failure.message);
    return result;
}

} // namespace

// NOLINTNEXTLINE(skippy-bridge-barrier): returns dynamic availability flag or constant true; cannot throw
bool system_one_supported() noexcept {
#if defined(SKIPPY_SYS_DYNAMIC_LOADER)
    return diffusion_bound();
#else
    return true;
#endif
}

SystemOneCanvasLengthResult system_one_canvas_length(const BorrowedLlamaModel* model) noexcept {
    return guarded<SystemOneCanvasLengthResult>([&] {
#if defined(SKIPPY_SYS_DYNAMIC_LOADER)
        if (!diffusion_bound()) {
            return system_one_failed<SystemOneCanvasLengthResult>(skippy::SystemOneFailure{
                .code = skippy::SystemOneErrorCode::Unsupported,
                .message = kDiffusionUnbound,
            });
        }
#endif
        const auto len = skippy::llama::system_one_canvas_length(model);
        if (!len) return system_one_failed<SystemOneCanvasLengthResult>(len.error());
        return SystemOneCanvasLengthResult{
            .status = SystemOneStatus::Ok,
            .canvas_length = *len,
            .error = {},
        };
    });
}

SystemOneReadResult system_one_read(BorrowedLlamaModel* model, BorrowedLlamaContext* ctx,
                                    std::int32_t seq_id,
                                    rust::Slice<const std::int32_t> prompt_tokens,
                                    rust::Slice<const std::int32_t> canvas_tokens,
                                    rust::Slice<const std::int32_t> label_token_ids,
                                    rust::Slice<const SystemOneSlot> slots) noexcept {
    return guarded<SystemOneReadResult>([&] {
#if defined(SKIPPY_SYS_DYNAMIC_LOADER)
        if (!diffusion_bound()) {
            return system_one_failed<SystemOneReadResult>(skippy::SystemOneFailure{
                .code = skippy::SystemOneErrorCode::Unsupported,
                .message = kDiffusionUnbound,
            });
        }
#endif
        std::vector<Token> prompt_scratch;
        std::vector<Token> canvas_scratch;
        std::vector<Token> label_scratch;
        std::vector<skippy::SystemOneSlot> native_slots;
        native_slots.reserve(slots.size());
        std::ranges::transform(slots, std::back_inserter(native_slots),
                               [](const SystemOneSlot& slot) {
                                   return skippy::SystemOneSlot{
                                       .canvas_position = slot.canvas_position,
                                       .label_token_offset = slot.label_token_offset,
                                       .label_token_count = slot.label_token_count,
                                   };
                               });
        const auto probs = skippy::llama::system_one_read(
            model, ctx, seq_id, as_tokens(prompt_tokens, prompt_scratch),
            as_tokens(canvas_tokens, canvas_scratch), as_tokens(label_token_ids, label_scratch),
            native_slots);
        if (!probs) return system_one_failed<SystemOneReadResult>(probs.error());
        SystemOneReadResult result{};
        result.status = SystemOneStatus::Ok;
        result.probabilities.reserve(probs->size());
        std::ranges::copy(*probs, std::back_inserter(result.probabilities));
        return result;
    });
}

// NOLINTNEXTLINE(skippy-bridge-barrier): pure nothrow capability check on borrowed llama_model pointer
bool model_supports_causal_readout(const BorrowedLlamaModel* model) noexcept {
    return skippy::llama::supports_causal_readout(model);
}

namespace {

constexpr BorrowedWorkloadStatus to_status(skippy::llama::BorrowedWorkloadErrorCode code) noexcept {
    switch (code) {
    case skippy::llama::BorrowedWorkloadErrorCode::InvalidArgument:
        return BorrowedWorkloadStatus::InvalidArgument;
    case skippy::llama::BorrowedWorkloadErrorCode::Unsupported:
        return BorrowedWorkloadStatus::Unsupported;
    case skippy::llama::BorrowedWorkloadErrorCode::ModelError:
        return BorrowedWorkloadStatus::ModelError;
    case skippy::llama::BorrowedWorkloadErrorCode::RuntimeError:
        return BorrowedWorkloadStatus::RuntimeError;
    case skippy::llama::BorrowedWorkloadErrorCode::BufferTooSmall:
        return BorrowedWorkloadStatus::BufferTooSmall;
    }
    return BorrowedWorkloadStatus::InternalError;
}

static_assert(to_status(skippy::llama::BorrowedWorkloadErrorCode::InvalidArgument) ==
              BorrowedWorkloadStatus::InvalidArgument);
static_assert(to_status(skippy::llama::BorrowedWorkloadErrorCode::Unsupported) ==
              BorrowedWorkloadStatus::Unsupported);
static_assert(to_status(skippy::llama::BorrowedWorkloadErrorCode::ModelError) ==
              BorrowedWorkloadStatus::ModelError);
static_assert(to_status(skippy::llama::BorrowedWorkloadErrorCode::RuntimeError) ==
              BorrowedWorkloadStatus::RuntimeError);
static_assert(to_status(skippy::llama::BorrowedWorkloadErrorCode::BufferTooSmall) ==
              BorrowedWorkloadStatus::BufferTooSmall);

template <typename Result>
Result borrowed_workload_failed(const skippy::llama::BorrowedWorkloadFailure& failure) noexcept {
    Result result{};
    result.status = to_status(failure.code);
    result.error = rust::String::lossy(failure.message);
    return result;
}

} // namespace

BorrowedWorkloadInfoResult borrowed_model_workload_info(const BorrowedLlamaModel* model,
                                                        const BorrowedLlamaContext* ctx) noexcept {
    return guarded<BorrowedWorkloadInfoResult>([&] {
        const auto info = skippy::llama::borrowed_model_workload_info(model, ctx);
        if (!info) return borrowed_workload_failed<BorrowedWorkloadInfoResult>(info.error());
        return BorrowedWorkloadInfoResult{
            .status = BorrowedWorkloadStatus::Ok,
            .info = to_info(*info),
            .error = {},
        };
    });
}

BorrowedEmbedResult borrowed_session_embed(const BorrowedLlamaModel* model,
                                           BorrowedLlamaContext* ctx, std::int32_t seq_id,
                                           rust::Slice<const std::int32_t> tokens,
                                           std::size_t dimensions) noexcept {
    return guarded<BorrowedEmbedResult>([&] {
        const auto info = skippy::llama::borrowed_model_workload_info(model, ctx);
        if (!info) return borrowed_workload_failed<BorrowedEmbedResult>(info.error());
        if (info->kind != skippy::WorkloadKind::Embedding) {
            return borrowed_workload_failed<BorrowedEmbedResult>(
                skippy::llama::BorrowedWorkloadFailure{
                    .code = skippy::llama::BorrowedWorkloadErrorCode::Unsupported,
                    .message = "model does not implement the requested workload",
                });
        }
        if (tokens.empty()) {
            return borrowed_workload_failed<BorrowedEmbedResult>(
                skippy::llama::BorrowedWorkloadFailure{
                    .code = skippy::llama::BorrowedWorkloadErrorCode::InvalidArgument,
                    .message = "at least one token is required",
                });
        }
        if (info->output_dimensions == 0) {
            return borrowed_workload_failed<BorrowedEmbedResult>(
                skippy::llama::BorrowedWorkloadFailure{
                    .code = skippy::llama::BorrowedWorkloadErrorCode::ModelError,
                    .message = "model has no embedding output dimensions",
                });
        }
        if (dimensions < info->output_dimensions) {
            BorrowedEmbedResult small = borrowed_workload_failed<BorrowedEmbedResult>(
                skippy::llama::BorrowedWorkloadFailure{
                    .code = skippy::llama::BorrowedWorkloadErrorCode::BufferTooSmall,
                    .message = "embedding output buffer is too small",
                });
            small.dimensions = info->output_dimensions;
            return small;
        }

        std::vector<Token> scratch;
        std::vector<float> output(info->output_dimensions);
        const auto written = skippy::llama::borrowed_session_embed(
            model, ctx, seq_id, as_tokens(tokens, scratch), output);
        if (!written) return borrowed_workload_failed<BorrowedEmbedResult>(written.error());

        BorrowedEmbedResult result{};
        result.status = BorrowedWorkloadStatus::Ok;
        result.dimensions = *written;
        result.values.reserve(*written);
        std::ranges::copy(std::span<const float>{output}.first(*written),
                          std::back_inserter(result.values));
        return result;
    });
}

BorrowedEmbedBatchCapacityResult
borrowed_session_embed_batch_capacity(const BorrowedLlamaModel* model,
                                      const BorrowedLlamaContext* ctx,
                                      std::uint32_t lane_count) noexcept {
    return guarded<BorrowedEmbedBatchCapacityResult>([&] {
        const auto limits =
            skippy::llama::borrowed_session_embed_batch_capacity(model, ctx, lane_count);
        if (!limits) {
            auto failed =
                borrowed_workload_failed<BorrowedEmbedBatchCapacityResult>(limits.error());
            failed.max_inputs = 0;
            failed.max_tokens = 0;
            return failed;
        }
        return BorrowedEmbedBatchCapacityResult{
            .status = BorrowedWorkloadStatus::Ok,
            .max_inputs = limits->max_inputs,
            .max_tokens = limits->max_tokens,
            .error = {},
        };
    });
}

BorrowedEmbedResult borrowed_session_embed_batch(const BorrowedLlamaModel* model,
                                                 BorrowedLlamaContext* ctx, std::int32_t seq_id,
                                                 std::uint32_t lane_count,
                                                 rust::Slice<const std::int32_t> tokens,
                                                 rust::Slice<const std::size_t> token_counts,
                                                 std::size_t dimensions) noexcept {
    return guarded<BorrowedEmbedResult>([&] {
        const auto info = skippy::llama::borrowed_model_workload_info(model, ctx);
        if (!info) return borrowed_workload_failed<BorrowedEmbedResult>(info.error());
        if (info->kind != skippy::WorkloadKind::Embedding) {
            return borrowed_workload_failed<BorrowedEmbedResult>(
                skippy::llama::BorrowedWorkloadFailure{
                    .code = skippy::llama::BorrowedWorkloadErrorCode::Unsupported,
                    .message = "model does not implement the requested workload",
                });
        }
        if (token_counts.empty()) {
            return borrowed_workload_failed<BorrowedEmbedResult>(
                skippy::llama::BorrowedWorkloadFailure{
                    .code = skippy::llama::BorrowedWorkloadErrorCode::InvalidArgument,
                    .message = "at least one embedding input is required",
                });
        }
        if (info->output_dimensions == 0) {
            return borrowed_workload_failed<BorrowedEmbedResult>(
                skippy::llama::BorrowedWorkloadFailure{
                    .code = skippy::llama::BorrowedWorkloadErrorCode::ModelError,
                    .message = "model has no embedding output dimensions",
                });
        }
        if (dimensions < info->output_dimensions) {
            BorrowedEmbedResult small = borrowed_workload_failed<BorrowedEmbedResult>(
                skippy::llama::BorrowedWorkloadFailure{
                    .code = skippy::llama::BorrowedWorkloadErrorCode::BufferTooSmall,
                    .message = "embedding output buffer holds too few rows",
                });
            small.dimensions = info->output_dimensions;
            return small;
        }

        std::vector<Token> scratch;
        std::vector<float> output(token_counts.size() * info->output_dimensions);
        const auto written_dim = skippy::llama::borrowed_session_embed_batch(
            model, ctx,
            skippy::llama::BorrowedEmbedTarget{.seq_id = seq_id, .lane_count = lane_count},
            as_tokens(tokens, scratch),
            std::span<const std::size_t>{token_counts.data(), token_counts.size()}, output);
        if (!written_dim) {
            return borrowed_workload_failed<BorrowedEmbedResult>(written_dim.error());
        }

        BorrowedEmbedResult result{};
        result.status = BorrowedWorkloadStatus::Ok;
        result.dimensions = *written_dim;
        result.values.reserve(output.size());
        std::ranges::copy(output, std::back_inserter(result.values));
        return result;
    });
}

// NOLINTNEXTLINE(bugprone-easily-swappable-parameters): cxx bridge signature fixed by skippy-sys/src/lib.rs
BorrowedRerankResult borrowed_session_rerank(const BorrowedLlamaModel* model,
                                             BorrowedLlamaContext* ctx, std::int32_t seq_id,
                                             rust::Str query, rust::Str document) noexcept {
    return guarded<BorrowedRerankResult>([&] {
        const auto reranked = skippy::llama::borrowed_session_rerank(
            model, ctx, seq_id, as_view(query), as_view(document));
        if (!reranked) return borrowed_workload_failed<BorrowedRerankResult>(reranked.error());
        return BorrowedRerankResult{
            .status = BorrowedWorkloadStatus::Ok,
            .score = reranked->score,
            .token_count = reranked->token_count,
            .error = {},
        };
    });
}

BorrowedEncodeResult
borrowed_session_encode_prompt(const BorrowedLlamaModel* model, BorrowedLlamaContext* ctx,
                               rust::Slice<const std::int32_t> tokens) noexcept {
    return guarded<BorrowedEncodeResult>([&] {
        std::vector<Token> scratch;
        const auto start =
            skippy::llama::borrowed_session_encode_prompt(model, ctx, as_tokens(tokens, scratch));
        if (!start) {
            auto failed = borrowed_workload_failed<BorrowedEncodeResult>(start.error());
            failed.decoder_start = -1;
            return failed;
        }
        return BorrowedEncodeResult{
            .status = BorrowedWorkloadStatus::Ok,
            .decoder_start = std::to_underlying(*start),
            .error = {},
        };
    });
}

namespace {

constexpr StagePlanBatchStatus to_stage_plan_status(skippy::PlanError error) noexcept {
    switch (error) {
    case skippy::PlanError::BackendFailed: return StagePlanBatchStatus::BackendFailed;
    case skippy::PlanError::EmptyChain:
    case skippy::PlanError::InvalidRange:
    case skippy::PlanError::IncompletePartition:
    case skippy::PlanError::LayerCountMismatch:
    case skippy::PlanError::PackageMismatch:
    case skippy::PlanError::ProfileCountMismatch:
    case skippy::PlanError::ProfileIdentityMismatch:
    case skippy::PlanError::ActivationFrontierMismatch:
    case skippy::PlanError::Rejected: return StagePlanBatchStatus::Rejected;
    }
    return StagePlanBatchStatus::BackendFailed;
}

inline rust::String lossy_view(std::string_view text) noexcept {
    return text.empty() ? rust::String{} : rust::String::lossy(text.data(), text.size());
}

StagePlanBatchResult stage_plan_failed(skippy::PlanError error, std::string_view message) noexcept {
    return StagePlanBatchResult{
        .ok = false,
        .status = std::to_underlying(to_stage_plan_status(error)),
        .error_message = lossy_view(message),
        .plans = {},
    };
}

StagePlanBatchResult stage_plan_failed(const skippy::PlanFailure& failure) noexcept {
    const std::string_view message = failure.message.empty() ? skippy::describe(failure.code)
                                                             : std::string_view{failure.message};
    return stage_plan_failed(failure.code, message);
}

constexpr bool has_nul(std::string_view text) noexcept {
    return text.find('\0') != std::string_view::npos;
}

std::expected<skippy::StagePlannerInputs, skippy::PlanFailure>
to_planner_inputs(const StagePlannerConfigInput& config) {
    const auto reject = [](std::string message) -> std::unexpected<skippy::PlanFailure> {
        return std::unexpected(skippy::PlanFailure{
            .code = skippy::PlanError::Rejected,
            .message = std::move(message),
        });
    };

    const std::string_view package_view{config.package_id.data(), config.package_id.size()};
    const std::string_view graph_config_view{config.graph_configuration_id.data(),
                                             config.graph_configuration_id.size()};
    const std::string_view backend_view{config.backend_id.data(), config.backend_id.size()};
    if (has_nul(package_view) || has_nul(graph_config_view) || has_nul(backend_view)) {
        return reject("stage planner configuration contains an interior NUL byte");
    }

    skippy::StagePlannerInputs inputs;
    inputs.package = skippy::PackageId{std::string(package_view)};
    inputs.graph_configuration = skippy::GraphConfigurationId{std::string(graph_config_view)};
    inputs.backend = skippy::BackendId{std::string(backend_view)};

    inputs.shard_paths.reserve(config.shard_paths.size());
    for (const rust::String& path : config.shard_paths) {
        const std::string_view view{path.data(), path.size()};
        if (has_nul(view)) return reject("stage planner shard path contains an interior NUL byte");
        inputs.shard_paths.emplace_back(view);
    }

    inputs.tensors.reserve(config.tensors.size());
    for (const StagePlannerTensorInput& tensor : config.tensors) {
        const std::string_view id_view{tensor.tensor_id.data(), tensor.tensor_id.size()};
        const std::string_view name_view{tensor.native_name.data(), tensor.native_name.size()};
        if (has_nul(id_view) || has_nul(name_view)) {
            return reject("stage planner tensor identifier contains an interior NUL byte");
        }
        if (tensor.dimensions.empty() || tensor.dimensions.size() > 4) {
            return reject("stage planner tensor rank must be between 1 and 4");
        }
        if (std::ranges::any_of(tensor.dimensions, [](std::int64_t dim) { return dim <= 0; })) {
            return reject("stage planner tensor dimensions must be positive");
        }
        skippy::PackageTensor entry{};
        entry.id = skippy::TensorId{std::string(id_view)};
        entry.native_name = std::string(name_view);
        entry.ggml_type = tensor.ggml_type;
        entry.dimension_count =
            static_cast<std::uint32_t>(tensor.dimensions.size()); // bounded by: checked <= 4 above
        std::ranges::copy(tensor.dimensions, entry.dimensions.begin());
        entry.split_no = tensor.split_no;
        entry.data_offset = tensor.data_offset;
        entry.stored_length = tensor.stored_length;
        inputs.tensors.push_back(std::move(entry));
    }

    inputs.profiles.reserve(config.profiles.size());
    for (const StagePlannerProfileInput& profile : config.profiles) {
        const std::string_view id_view{profile.profile_id.data(), profile.profile_id.size()};
        if (has_nul(id_view)) {
            return reject("stage planner profile identifier contains an interior NUL byte");
        }
        inputs.profiles.push_back(skippy::ProfileSpec{
            .id = skippy::ProfileId{std::string(id_view)},
            .tokens = profile.n_tokens,
            .sequences = profile.n_sequences,
            .outputs = profile.n_outputs,
            .recurrent_rollback_sequences = profile.n_recurrent_rollback_sequences,
        });
    }

    return inputs;
}

constexpr StageStateKind to_stage_state_kind(skippy::StateKind kind) noexcept {
    switch (kind) {
    case skippy::StateKind::KvKey: return StageStateKind::KvKey;
    case skippy::StateKind::KvValue: return StageStateKind::KvValue;
    case skippy::StateKind::RecurrentConvolution: return StageStateKind::RecurrentConv;
    case skippy::StateKind::RecurrentSsm: return StageStateKind::RecurrentSsm;
    case skippy::StateKind::DerivedPersistent: return StageStateKind::DerivedPersistent;
    }
    std::unreachable();
}

constexpr StageStateAccess to_stage_state_access(skippy::StateAccess access) noexcept {
    switch (access) {
    case skippy::StateAccess::Write: return StageStateAccess::Write;
    case skippy::StateAccess::Read: return StageStateAccess::Read;
    }
    std::unreachable();
}

constexpr StageStateResidency to_stage_state_residency(skippy::StateResidency residency) noexcept {
    switch (residency) {
    case skippy::StateResidency::PerStage: return StageStateResidency::PerStage;
    case skippy::StateResidency::LayerLocal: return StageStateResidency::LayerLocal;
    }
    std::unreachable();
}

static_assert(static_cast<std::int32_t>(StageStateKind::KvKey) == LLAMA_STAGE_PLAN_STATE_KV_KEY);
static_assert(static_cast<std::int32_t>(StageStateKind::KvValue) ==
              LLAMA_STAGE_PLAN_STATE_KV_VALUE);
static_assert(static_cast<std::int32_t>(StageStateKind::RecurrentConv) ==
              LLAMA_STAGE_PLAN_STATE_RECURRENT_CONV);
static_assert(static_cast<std::int32_t>(StageStateKind::RecurrentSsm) ==
              LLAMA_STAGE_PLAN_STATE_RECURRENT_SSM);
static_assert(static_cast<std::int32_t>(StageStateKind::DerivedPersistent) ==
              LLAMA_STAGE_PLAN_STATE_DERIVED_PERSISTENT);

std::expected<RealizedStagePlanRecord, skippy::PlanFailure>
to_ffi_plan(const skippy::StagePlan& plan, const skippy::llama::StagePlanHandle& handle) {
    RealizedStagePlanRecord record{};
    record.package_id = lossy_view(plan.package.view());
    record.plan_id = lossy_view(plan.id.view());
    record.layer_start = plan.range.start;
    record.layer_end = plan.range.end;
    record.layer_count = plan.layer_count;
    record.execution_contract = rust::String::lossy(plan.execution_contract);

    record.resident_tensor_names.reserve(plan.resident_identities.size());
    std::ranges::transform(
        plan.resident_identities, std::back_inserter(record.resident_tensor_names),
        [&](const skippy::TensorSlice& slice) { return lossy_view(plan.view(slice.slice)); });

    record.profiles.reserve(plan.profiles.size());
    std::size_t profile_index = 0;
    for (const skippy::PlanProfile& profile : plan.profiles) {
        StageProfileFrontier frontier{};
        frontier.profile_id = lossy_view(profile.id.view());
        frontier.graph_identity = lossy_view(profile.graph_identity.view());
        frontier.profile_identity = lossy_view(profile.profile_identity.view());
        frontier.slice_identity = lossy_view(profile.slice_identity.view());
        frontier.source_snapshot_identity = lossy_view(profile.source_snapshot.view());
        frontier.graph_configuration_id = lossy_view(profile.graph_configuration.view());
        frontier.backend_id = lossy_view(profile.backend.view());
        frontier.n_tokens = profile.tokens;
        frontier.n_sequences = profile.sequences;
        frontier.n_outputs = profile.outputs;
        frontier.n_recurrent_rollback_sequences = profile.recurrent_rollback_sequences;

        const auto imports = plan.activation_imports_of(profile);
        frontier.activation_imports.reserve(imports.size());
        std::ranges::transform(imports, std::back_inserter(frontier.activation_imports),
                               [&](const skippy::FrontierValue& value) {
                                   return StageValueBinding{
                                       .identity = lossy_view(plan.view(value.identity.slice)),
                                       .binding = lossy_view(plan.view(value.binding.slice)),
                                   };
                               });

        const auto exports = plan.activation_exports_of(profile);
        frontier.activation_exports.reserve(exports.size());
        std::ranges::transform(exports, std::back_inserter(frontier.activation_exports),
                               [&](const skippy::FrontierValue& value) {
                                   return StageValueBinding{
                                       .identity = lossy_view(plan.view(value.identity.slice)),
                                       .binding = lossy_view(plan.view(value.binding.slice)),
                                   };
                               });

        const auto requests = plan.request_inputs_of(profile);
        frontier.request_inputs.reserve(requests.size());
        std::ranges::transform(requests, std::back_inserter(frontier.request_inputs),
                               [&](const skippy::FrontierValue& value) {
                                   return StageValueBinding{
                                       .identity = lossy_view(plan.view(value.identity.slice)),
                                       .binding = lossy_view(plan.view(value.binding.slice)),
                                   };
                               });

        auto state_effects = handle.state_effects_with_identities(profile_index);
        if (!state_effects) return std::unexpected(state_effects.error());
        frontier.state_effects.reserve(state_effects->size());
        std::ranges::transform(*state_effects, std::back_inserter(frontier.state_effects),
                               [&](const skippy::llama::StageStateEffectRecord& effect) {
                                   return StageStateEffectRecord{
                                       .identity = rust::String::lossy(effect.identity),
                                       .kind = to_stage_state_kind(effect.kind),
                                       .access = to_stage_state_access(effect.access),
                                       .residency = to_stage_state_residency(effect.residency),
                                       .layer = effect.layer,
                                       .write_ordinal = effect.write_ordinal,
                                   };
                               });

        record.profiles.push_back(std::move(frontier));
        ++profile_index;
    }
    return record;
}

} // namespace

StagePlanBatchResult plan_gguf_stages(const StagePlannerConfigInput& config,
                                      rust::Slice<const StageLayerRange> ranges,
                                      bool validate_chain) noexcept {
    return guarded<StagePlanBatchResult>([&]() -> StagePlanBatchResult {
        auto inputs = to_planner_inputs(config);
        if (!inputs) return stage_plan_failed(inputs.error());

        if (const auto valid = skippy::validate_inputs(*inputs); !valid) {
            return stage_plan_failed(valid.error());
        }
        if (ranges.empty()) {
            return stage_plan_failed(skippy::PlanError::EmptyChain, "stage plan ranges are empty");
        }

        auto planner = skippy::llama::StagePlanner::create(*inputs);
        if (!planner) return stage_plan_failed(planner.error());

        std::vector<skippy::llama::StagePlanHandle> handles;
        handles.reserve(ranges.size());
        for (const StageLayerRange& range : ranges) {
            auto realized =
                planner->realize(skippy::LayerRange{.start = range.start, .end = range.end});
            if (!realized) return stage_plan_failed(realized.error());
            handles.push_back(std::move(*realized));
        }

        if (validate_chain) {
            if (const auto chain_ok = skippy::llama::validate_chain(handles); !chain_ok) {
                return stage_plan_failed(chain_ok.error());
            }
        }

        StagePlanBatchResult result{};
        result.ok = true;
        result.status = std::to_underlying(StagePlanBatchStatus::Ok);
        result.plans.reserve(handles.size());
        for (const skippy::llama::StagePlanHandle& handle : handles) {
            auto plan = handle.materialize();
            if (!plan) return stage_plan_failed(plan.error());
            auto ffi_plan = to_ffi_plan(*plan, handle);
            if (!ffi_plan) return stage_plan_failed(ffi_plan.error());
            result.plans.push_back(std::move(*ffi_plan));
        }
        return result;
    });
}

// --- Tracing ---

namespace {

constexpr TracingStatus to_ffi_tracing_status(skippy::TracingStatus status) noexcept {
    switch (status) {
    case skippy::TracingStatus::Ok: return TracingStatus::Ok;
    case skippy::TracingStatus::InvalidTag: return TracingStatus::InvalidTag;
    case skippy::TracingStatus::Unsupported: return TracingStatus::Unsupported;
    case skippy::TracingStatus::OutOfMemory: return TracingStatus::OutOfMemory;
    case skippy::TracingStatus::Internal: return TracingStatus::Internal;
    }
    return TracingStatus::Internal;
}

} // namespace

TraceOpResult TraceCollectorHandle::enable_backend_tracing() noexcept {
    return guarded<TraceOpResult>([&] {
        const auto status = host_.enable();
        return TraceOpResult{.status = to_ffi_tracing_status(status), .error = {}};
    });
}

TraceOpResult TraceCollectorHandle::disable_backend_tracing() noexcept {
    return guarded<TraceOpResult>([&] {
        host_.disable();
        return TraceOpResult{.status = TracingStatus::Ok, .error = {}};
    });
}

// NOLINTNEXTLINE(skippy-bridge-barrier): lock-free atomic load; cannot throw
bool TraceCollectorHandle::backend_tracing_enabled() const noexcept { return host_.enabled(); }

TraceOpResult TraceCollectorHandle::set_trace_tag(std::uint64_t tag) const noexcept {
    return guarded<TraceOpResult>([&] {
        const auto parsed = skippy::TraceTag::make(tag);
        if (!parsed) {
            return TraceOpResult{
                .status = TracingStatus::InvalidTag,
                .error = rust::String::lossy(
                    "invalid trace tag: bit 63 is reserved for native span IDs"),
            };
        }
        host_.set_trace_tag(*parsed);
        return TraceOpResult{.status = TracingStatus::Ok, .error = {}};
    });
}

static_assert(std::to_underlying(GpuOpClass::Other) ==
              std::to_underlying(skippy::GpuOpClass::Other));
static_assert(std::to_underlying(GpuOpClass::Attention) ==
              std::to_underlying(skippy::GpuOpClass::Attention));
static_assert(std::to_underlying(GpuOpClass::Matmul) ==
              std::to_underlying(skippy::GpuOpClass::Matmul));
static_assert(std::to_underlying(GpuOpClass::Recurrent) ==
              std::to_underlying(skippy::GpuOpClass::Recurrent));
static_assert(std::to_underlying(GpuOpClass::KvWrite) ==
              std::to_underlying(skippy::GpuOpClass::KvWrite));
static_assert(std::to_underlying(GpuOpClass::Mixed) ==
              std::to_underlying(skippy::GpuOpClass::Mixed));
static_assert(std::to_underlying(TracingStatus::Ok) ==
              std::to_underlying(skippy::TracingStatus::Ok));
static_assert(std::to_underlying(TracingStatus::InvalidTag) ==
              std::to_underlying(skippy::TracingStatus::InvalidTag));
static_assert(std::to_underlying(TracingStatus::Unsupported) ==
              std::to_underlying(skippy::TracingStatus::Unsupported));
static_assert(std::to_underlying(TracingStatus::OutOfMemory) ==
              std::to_underlying(skippy::TracingStatus::OutOfMemory));
static_assert(std::to_underlying(TracingStatus::Internal) ==
              std::to_underlying(skippy::TracingStatus::Internal));

// --- Context Logprobs & SessionState ---

// NOLINTBEGIN(bugprone-easily-swappable-parameters): cxx bridge signature fixed by skippy-sys/src/lib.rs
TokenLogprobsResult compute_context_token_logprobs(const BorrowedLlamaModel* model,
                                                   BorrowedLlamaContext* ctx,
                                                   std::int32_t logits_index,
                                                   std::int32_t sampled_token,
                                                   std::uint32_t top_logprobs) noexcept {
    // NOLINTEND(bugprone-easily-swappable-parameters)
    return guarded<TokenLogprobsResult>([&] {
        const auto wanted = skippy::TopLogprobCount::make(top_logprobs);
        if (!wanted) return logprobs_failed(wanted.error(), sampled_token);
        const auto computed = skippy::llama::compute_context_token_logprobs(
            model, ctx, logits_index, skippy::Token{sampled_token}, *wanted);
        if (!computed) return logprobs_failed(computed.error(), sampled_token);
        return to_ffi_logprobs(*computed);
    });
}

// --- Context Memory Queries, State & KV Pages ---

namespace {

constexpr StateStatus to_status(skippy::llama::StateErrorCode code) noexcept {
    switch (code) {
    case skippy::llama::StateErrorCode::InvalidArgument: return StateStatus::InvalidArgument;
    case skippy::llama::StateErrorCode::Unsupported: return StateStatus::Unsupported;
    case skippy::llama::StateErrorCode::BufferTooSmall: return StateStatus::BufferTooSmall;
    case skippy::llama::StateErrorCode::RuntimeError: return StateStatus::RuntimeError;
    case skippy::llama::StateErrorCode::OutOfMemory: return StateStatus::OutOfMemory;
    }
    return StateStatus::InternalError;
}

template <typename Result>
Result state_failed(const skippy::llama::StateFailure& failure) noexcept {
    Result result{};
    result.status = to_status(failure.code);
    result.error = failure.message.empty() ? rust::String{} : rust::String::lossy(failure.message);
    return result;
}

template <typename Result>
Result state_failed(skippy::llama::StateErrorCode code, std::string_view message) noexcept {
    Result result{};
    result.status = to_status(code);
    result.error =
        message.empty() ? rust::String{} : rust::String::lossy(message.data(), message.size());
    return result;
}

constexpr MemoryCacheCapabilitiesRecord
to_ffi_capabilities(skippy::MemoryCacheCapabilities caps) noexcept {
    return MemoryCacheCapabilitiesRecord{
        .raw_bits = caps.raw_bits(),
        .resident = caps.has(skippy::MemoryCacheCapabilityBit::Resident),
        .kv_recurrent = caps.has(skippy::MemoryCacheCapabilityBit::KvRecurrent),
        .full_state = caps.has(skippy::MemoryCacheCapabilityBit::FullState),
        .resident_checkpoint = caps.has(skippy::MemoryCacheCapabilityBit::ResidentCheckpoint),
        .resident_attention = caps.has(skippy::MemoryCacheCapabilityBit::ResidentAttention),
    };
}

constexpr CheckpointPartsRecord to_ffi_parts(skippy::CheckpointPartMask parts) noexcept {
    return CheckpointPartsRecord{
        .raw_bits = parts.raw_bits(),
        .kv_page = parts.needs_kv_page(),
        .recurrent = parts.needs_recurrent(),
    };
}

constexpr skippy::llama::StateRangeSpec to_state_range(BorrowedStateRange range) noexcept {
    return skippy::llama::StateRangeSpec{
        .layer_start = range.layer_start,
        .layer_end = range.layer_end,
    };
}

constexpr skippy::llama::KvPageQuerySpec to_kv_query(BorrowedKvPageQuery query) noexcept {
    return skippy::llama::KvPageQuerySpec{
        .layers =
            skippy::llama::StateRangeSpec{
                .layer_start = query.layer_start,
                .layer_end = query.layer_end,
            },
        .token_start = query.token_start,
        .token_count = query.token_count,
    };
}

constexpr BorrowedKvPageComponentDesc
to_ffi_component(const llama_kv_page_component_desc& src) noexcept {
    return BorrowedKvPageComponentDesc{
        .version = src.version,
        .role = src.role,
        .token_start = src.token_start,
        .token_count = src.token_count,
        .layer_count = src.layer_count,
        .k_type = src.k_type,
        .v_type = src.v_type,
        .k_row_bytes = src.k_row_bytes,
        .v_row_bytes = src.v_row_bytes,
        .v_element_bytes = src.v_element_bytes,
        .k_idx_row_bytes = src.k_idx_row_bytes,
        .payload_offset = src.payload_offset,
        .payload_bytes = src.payload_bytes,
        .flags = src.flags,
    };
}

constexpr llama_kv_page_component_desc
from_ffi_component(const BorrowedKvPageComponentDesc& src) noexcept {
    return llama_kv_page_component_desc{
        .version = src.version,
        .role = src.role,
        .token_start = src.token_start,
        .token_count = src.token_count,
        .layer_count = src.layer_count,
        .k_type = src.k_type,
        .v_type = src.v_type,
        .k_row_bytes = src.k_row_bytes,
        .v_row_bytes = src.v_row_bytes,
        .v_element_bytes = src.v_element_bytes,
        .k_idx_row_bytes = src.k_idx_row_bytes,
        .payload_offset = src.payload_offset,
        .payload_bytes = src.payload_bytes,
        .flags = src.flags,
    };
}

constexpr BorrowedKvPageDesc to_ffi_kv_page_desc(const llama_kv_page_desc& src) noexcept {
    return BorrowedKvPageDesc{
        .version = src.version,
        .layer_start = src.layer_start,
        .layer_end = src.layer_end,
        .token_start = src.token_start,
        .token_count = src.token_count,
        .layer_count = src.layer_count,
        .k_type = src.k_type,
        .v_type = src.v_type,
        .k_row_bytes = src.k_row_bytes,
        .v_row_bytes = src.v_row_bytes,
        .v_element_bytes = src.v_element_bytes,
        .k_idx_row_bytes = src.k_idx_row_bytes,
        .payload_bytes = src.payload_bytes,
        .flags = src.flags,
        .codec = src.codec,
        .component_count = src.component_count,
        .components =
            {
                to_ffi_component(src.components[0]),
                to_ffi_component(src.components[1]),
            },
    };
}

constexpr llama_kv_page_desc from_ffi_kv_page_desc(const BorrowedKvPageDesc& src) noexcept {
    return llama_kv_page_desc{
        .version = src.version,
        .layer_start = src.layer_start,
        .layer_end = src.layer_end,
        .token_start = src.token_start,
        .token_count = src.token_count,
        .layer_count = src.layer_count,
        .k_type = src.k_type,
        .v_type = src.v_type,
        .k_row_bytes = src.k_row_bytes,
        .v_row_bytes = src.v_row_bytes,
        .v_element_bytes = src.v_element_bytes,
        .k_idx_row_bytes = src.k_idx_row_bytes,
        .payload_bytes = src.payload_bytes,
        .flags = src.flags,
        .codec = src.codec,
        .component_count = src.component_count,
        .components =
            {
                from_ffi_component(src.components[0]),
                from_ffi_component(src.components[1]),
            },
    };
}

std::span<std::byte> as_writable_bytes(rust::Slice<std::uint8_t> bytes) noexcept {
    return bytes.empty()
               ? std::span<std::byte>{}
               : std::as_writable_bytes(std::span<std::uint8_t>{bytes.data(), bytes.size()});
}

constexpr llama_cachegen_record_v1
from_ffi_cachegen_record(const BorrowedCacheGenRecordV1& src) noexcept {
    return llama_cachegen_record_v1{
        .abi_version = src.abi_version,
        .kind = src.kind,
        .element_bytes = src.element_bytes,
        .reserved0 = src.reserved0,
        .output_offset = src.output_offset,
        .decoded_bytes = src.decoded_bytes,
        .token_count = src.token_count,
        .token_start = src.token_start,
        .total_tokens = src.total_tokens,
        .payload = src.payload,
        .payload_bytes = src.payload_bytes,
    };
}

static_assert(LLAMA_KV_PAGE_CODEC_SINGLE_V1 == 1U);
static_assert(LLAMA_KV_PAGE_CODEC_ISWA_COMPOSITE_V1 == 2U);
static_assert(LLAMA_KV_PAGE_COMPONENT_BASE == 1U);
static_assert(LLAMA_KV_PAGE_COMPONENT_SWA == 2U);
static_assert(LLAMA_KV_PAGE_FLAG_V_TRANSPOSED == (1ULL << 0U));
static_assert(LLAMA_KV_PAGE_FLAG_HAS_K_IDX == (1ULL << 1U));
static_assert(LLAMA_KV_PAGE_FLAG_CANONICAL_POSITIONS == (1ULL << 2U));
static_assert(LLAMA_CACHEGEN_RECORD_V1_ABI_VERSION == 1U);
static_assert(LLAMA_CACHEGEN_RECORD_F16 == 0U);
static_assert(LLAMA_CACHEGEN_RECORD_EXACT == 1U);
static_assert(LLAMA_CACHEGEN_RECORD_F16_TRANSPOSED == 2U);
static_assert(LLAMA_CACHEGEN_RECORD_F32 == 3U);
static_assert(LLAMA_CACHEGEN_RECORD_F32_TRANSPOSED == 4U);
static_assert(LLAMA_CACHEGEN_RECORD_Q8_0 == 5U);
static_assert(LLAMA_CACHEGEN_RECORD_Q4_0 == 6U);
static_assert(LLAMA_CHECKPOINT_PART_KV_PAGE == 1);
static_assert(LLAMA_CHECKPOINT_PART_RECURRENT == 2);

} // namespace

BorrowedMemoryCapabilitiesResult
borrowed_context_memory_cache_capabilities(const BorrowedLlamaContext* ctx) noexcept {
    return guarded<BorrowedMemoryCapabilitiesResult>([&] {
        const auto caps = skippy::llama::context_memory_cache_capabilities(ctx);
        if (!caps) return state_failed<BorrowedMemoryCapabilitiesResult>(caps.error());
        return BorrowedMemoryCapabilitiesResult{
            .status = StateStatus::Ok,
            .capabilities = to_ffi_capabilities(*caps),
            .error = {},
        };
    });
}

BorrowedKvPoolCellsResult borrowed_context_kv_pool_cells(const BorrowedLlamaContext* ctx) noexcept {
    return guarded<BorrowedKvPoolCellsResult>([&] {
        return BorrowedKvPoolCellsResult{
            .status = StateStatus::Ok,
            .cells = skippy::llama::context_kv_pool_cells(ctx),
            .error = {},
        };
    });
}

BorrowedCheckpointPartsResult
borrowed_context_checkpoint_parts(const BorrowedLlamaContext* ctx) noexcept {
    return guarded<BorrowedCheckpointPartsResult>([&] {
        const auto parts = skippy::llama::context_checkpoint_parts(ctx);
        if (!parts) return state_failed<BorrowedCheckpointPartsResult>(parts.error());
        return BorrowedCheckpointPartsResult{
            .status = StateStatus::Ok,
            .parts = to_ffi_parts(*parts),
            .error = {},
        };
    });
}

BorrowedUsedCellsResult
borrowed_context_memory_used_attention_cells(const BorrowedLlamaContext* ctx) noexcept {
    return guarded<BorrowedUsedCellsResult>([&] {
        const auto used = skippy::llama::context_memory_used_attention_cells(ctx);
        if (!used) return state_failed<BorrowedUsedCellsResult>(used.error());
        return BorrowedUsedCellsResult{
            .status = StateStatus::Ok,
            .cells = *used,
            .error = {},
        };
    });
}

BorrowedStateBytesResult borrowed_context_state_size(BorrowedLlamaContext* ctx, std::int32_t seq_id,
                                                     BorrowedStateRange range,
                                                     bool full_state) noexcept {
    return guarded<BorrowedStateBytesResult>([&] {
        const auto bytes = skippy::llama::borrowed_state_size(ctx, skippy::SequenceId{seq_id},
                                                              to_state_range(range), full_state);
        if (!bytes) return state_failed<BorrowedStateBytesResult>(bytes.error());
        return BorrowedStateBytesResult{
            .status = StateStatus::Ok,
            .bytes = *bytes,
            .error = {},
        };
    });
}

BorrowedStateBytesResult
borrowed_context_export_state_into(BorrowedLlamaContext* ctx, std::int32_t seq_id,
                                   BorrowedStateRange range, bool full_state,
                                   rust::Slice<std::uint8_t> output) noexcept {
    return guarded<BorrowedStateBytesResult>([&] {
        const auto written = skippy::llama::borrowed_export_state_into(
            ctx, skippy::SequenceId{seq_id}, to_state_range(range), full_state,
            as_writable_bytes(output));
        if (!written) return state_failed<BorrowedStateBytesResult>(written.error());
        return BorrowedStateBytesResult{
            .status = StateStatus::Ok,
            .bytes = *written,
            .error = {},
        };
    });
}

BorrowedStateImportResult
borrowed_context_import_state(BorrowedLlamaContext* ctx, std::int32_t seq_id,
                              BorrowedStateRange range, bool full_state,
                              rust::Slice<const std::uint8_t> payload) noexcept {
    return guarded<BorrowedStateImportResult>([&] {
        const auto imported_pos = skippy::llama::borrowed_import_state(
            ctx, skippy::SequenceId{seq_id}, to_state_range(range), as_const_bytes(payload),
            full_state);
        if (!imported_pos) return state_failed<BorrowedStateImportResult>(imported_pos.error());
        return BorrowedStateImportResult{
            .status = StateStatus::Ok,
            .position = *imported_pos,
            .error = {},
        };
    });
}

BorrowedStateBytesResult borrowed_context_recurrent_state_size(BorrowedLlamaContext* ctx,
                                                               std::int32_t seq_id) noexcept {
    return guarded<BorrowedStateBytesResult>([&] {
        const auto bytes =
            skippy::llama::borrowed_recurrent_state_size(ctx, skippy::SequenceId{seq_id});
        if (!bytes) return state_failed<BorrowedStateBytesResult>(bytes.error());
        return BorrowedStateBytesResult{
            .status = StateStatus::Ok,
            .bytes = *bytes,
            .error = {},
        };
    });
}

BorrowedStateBytesResult
borrowed_context_export_recurrent_state_into(BorrowedLlamaContext* ctx, std::int32_t seq_id,
                                             rust::Slice<std::uint8_t> output) noexcept {
    return guarded<BorrowedStateBytesResult>([&] {
        const auto written = skippy::llama::borrowed_export_recurrent_state_into(
            ctx, skippy::SequenceId{seq_id}, as_writable_bytes(output));
        if (!written) return state_failed<BorrowedStateBytesResult>(written.error());
        return BorrowedStateBytesResult{
            .status = StateStatus::Ok,
            .bytes = *written,
            .error = {},
        };
    });
}

BorrowedStateOpResult
borrowed_context_import_recurrent_state(BorrowedLlamaContext* ctx, std::int32_t seq_id,
                                        rust::Slice<const std::uint8_t> payload) noexcept {
    return guarded<BorrowedStateOpResult>([&] {
        const auto imported = skippy::llama::borrowed_import_recurrent_state(
            ctx, skippy::SequenceId{seq_id}, as_const_bytes(payload));
        if (!imported) return state_failed<BorrowedStateOpResult>(imported.error());
        return BorrowedStateOpResult{.status = StateStatus::Ok, .error = {}};
    });
}

BorrowedKvPageLayoutResult borrowed_context_kv_page_layout(BorrowedLlamaContext* ctx,
                                                           std::int32_t seq_id,
                                                           BorrowedKvPageQuery query) noexcept {
    return guarded<BorrowedKvPageLayoutResult>([&] {
        const auto desc = skippy::llama::borrowed_kv_page_layout(ctx, skippy::SequenceId{seq_id},
                                                                 to_kv_query(query));
        if (!desc) return state_failed<BorrowedKvPageLayoutResult>(desc.error());
        return BorrowedKvPageLayoutResult{
            .status = StateStatus::Ok,
            .desc = to_ffi_kv_page_desc(*desc),
            .error = {},
        };
    });
}

BorrowedKvPageExportResult
borrowed_context_export_kv_page_into(BorrowedLlamaContext* ctx, std::int32_t seq_id,
                                     BorrowedKvPageQuery query,
                                     rust::Slice<std::uint8_t> output) noexcept {
    return guarded<BorrowedKvPageExportResult>([&] {
        llama_kv_page_desc native_desc{};
        const auto written = skippy::llama::borrowed_export_kv_page_into(
            ctx, skippy::SequenceId{seq_id}, to_kv_query(query), native_desc,
            as_writable_bytes(output));
        if (!written) return state_failed<BorrowedKvPageExportResult>(written.error());
        return BorrowedKvPageExportResult{
            .status = StateStatus::Ok,
            .desc = to_ffi_kv_page_desc(native_desc),
            .bytes = *written,
            .error = {},
        };
    });
}

BorrowedStateOpResult
borrowed_context_import_kv_page(BorrowedLlamaContext* ctx, BorrowedKvImportTarget target,
                                const BorrowedKvPageDesc& desc,
                                rust::Slice<const std::uint8_t> payload) noexcept {
    return guarded<BorrowedStateOpResult>([&] {
        const auto pos = skippy::SessionPosition::make(target.session_position);
        if (!pos) {
            return state_failed<BorrowedStateOpResult>(
                skippy::llama::StateErrorCode::InvalidArgument,
                "session position must be non-negative");
        }
        const llama_kv_page_desc native_desc = from_ffi_kv_page_desc(desc);
        const auto imported = skippy::llama::borrowed_import_kv_page(
            ctx, skippy::SequenceId{target.seq_id}, *pos, native_desc, as_const_bytes(payload));
        if (!imported) return state_failed<BorrowedStateOpResult>(imported.error());
        return BorrowedStateOpResult{.status = StateStatus::Ok, .error = {}};
    });
}

BorrowedStateOpResult
borrowed_context_import_kv_page_chunks(BorrowedLlamaContext* ctx, BorrowedKvImportTarget target,
                                       const BorrowedKvPageDesc& desc,
                                       rust::Slice<const BorrowedKvPageChunk> chunks) noexcept {
    return guarded<BorrowedStateOpResult>([&] {
        static_assert(sizeof(BorrowedKvPageChunk) == sizeof(llama_kv_page_chunk));
        static_assert(alignof(BorrowedKvPageChunk) == alignof(llama_kv_page_chunk));
        static_assert(offsetof(BorrowedKvPageChunk, data) == offsetof(llama_kv_page_chunk, data));
        static_assert(offsetof(BorrowedKvPageChunk, bytes) == offsetof(llama_kv_page_chunk, bytes));
        const auto pos = skippy::SessionPosition::make(target.session_position);
        if (!pos) {
            return state_failed<BorrowedStateOpResult>(
                skippy::llama::StateErrorCode::InvalidArgument,
                "session position must be non-negative");
        }
        std::vector<std::span<const std::byte>> native_chunks;
        native_chunks.reserve(chunks.size());
        for (const BorrowedKvPageChunk& chunk : chunks) {
            if (chunk.data == nullptr || chunk.bytes == 0U) {
                return state_failed<BorrowedStateOpResult>(
                    skippy::llama::StateErrorCode::InvalidArgument, "invalid KV page chunk");
            }
            // NOLINTNEXTLINE(skippy-no-raw-pointer): C ABI borrowed chunk pointer validated non-null above
            native_chunks.emplace_back(static_cast<const std::byte*>(chunk.data), chunk.bytes);
        }
        const llama_kv_page_desc native_desc = from_ffi_kv_page_desc(desc);
        const auto imported = skippy::llama::borrowed_import_kv_page_chunks(
            ctx, skippy::SequenceId{target.seq_id}, *pos, native_desc, native_chunks);
        if (!imported) return state_failed<BorrowedStateOpResult>(imported.error());
        return BorrowedStateOpResult{.status = StateStatus::Ok, .error = {}};
    });
}

BorrowedStateOpResult borrowed_context_import_cachegen_kv_page(
    BorrowedLlamaContext* ctx, BorrowedKvImportTarget target, const BorrowedKvPageDesc& desc,
    rust::Slice<const BorrowedCacheGenRecordV1> records) noexcept {
    return guarded<BorrowedStateOpResult>([&] {
        static_assert(sizeof(BorrowedCacheGenRecordV1) == sizeof(llama_cachegen_record_v1));
        static_assert(alignof(BorrowedCacheGenRecordV1) == alignof(llama_cachegen_record_v1));
        static_assert(offsetof(BorrowedCacheGenRecordV1, abi_version) ==
                      offsetof(llama_cachegen_record_v1, abi_version));
        static_assert(offsetof(BorrowedCacheGenRecordV1, kind) ==
                      offsetof(llama_cachegen_record_v1, kind));
        static_assert(offsetof(BorrowedCacheGenRecordV1, element_bytes) ==
                      offsetof(llama_cachegen_record_v1, element_bytes));
        static_assert(offsetof(BorrowedCacheGenRecordV1, reserved0) ==
                      offsetof(llama_cachegen_record_v1, reserved0));
        static_assert(offsetof(BorrowedCacheGenRecordV1, output_offset) ==
                      offsetof(llama_cachegen_record_v1, output_offset));
        static_assert(offsetof(BorrowedCacheGenRecordV1, decoded_bytes) ==
                      offsetof(llama_cachegen_record_v1, decoded_bytes));
        static_assert(offsetof(BorrowedCacheGenRecordV1, token_count) ==
                      offsetof(llama_cachegen_record_v1, token_count));
        static_assert(offsetof(BorrowedCacheGenRecordV1, token_start) ==
                      offsetof(llama_cachegen_record_v1, token_start));
        static_assert(offsetof(BorrowedCacheGenRecordV1, total_tokens) ==
                      offsetof(llama_cachegen_record_v1, total_tokens));
        static_assert(offsetof(BorrowedCacheGenRecordV1, payload) ==
                      offsetof(llama_cachegen_record_v1, payload));
        static_assert(offsetof(BorrowedCacheGenRecordV1, payload_bytes) ==
                      offsetof(llama_cachegen_record_v1, payload_bytes));
        const auto pos = skippy::SessionPosition::make(target.session_position);
        if (!pos) {
            return state_failed<BorrowedStateOpResult>(
                skippy::llama::StateErrorCode::InvalidArgument,
                "session position must be non-negative");
        }
        const llama_kv_page_desc native_desc = from_ffi_kv_page_desc(desc);
        std::vector<llama_cachegen_record_v1> native_records;
        native_records.reserve(records.size());
        std::ranges::transform(records, std::back_inserter(native_records),
                               from_ffi_cachegen_record);
        const auto imported = skippy::llama::borrowed_import_cachegen_kv_page(
            ctx, skippy::SequenceId{target.seq_id}, *pos, native_desc, native_records);
        if (!imported) return state_failed<BorrowedStateOpResult>(imported.error());
        return BorrowedStateOpResult{.status = StateStatus::Ok, .error = {}};
    });
}

BorrowedStateOpResult
borrowed_context_import_checkpoint(BorrowedLlamaContext* ctx, BorrowedCheckpointImportTarget target,
                                   const BorrowedKvPageDesc& page,
                                   rust::Slice<const std::uint8_t> page_payload,
                                   rust::Slice<const std::uint8_t> recurrent_state) noexcept {
    return guarded<BorrowedStateOpResult>([&] {
        const auto pos = skippy::SessionPosition::make(target.session_position);
        if (!pos) {
            return state_failed<BorrowedStateOpResult>(
                skippy::llama::StateErrorCode::InvalidArgument,
                "session position must be non-negative");
        }
        const std::optional<llama_kv_page_desc> native_page =
            target.has_page ? std::optional<llama_kv_page_desc>{from_ffi_kv_page_desc(page)}
                            : std::nullopt;
        const skippy::llama::BorrowedCheckpointImportSpec spec{
            .page = native_page.has_value() ? &(*native_page) : nullptr,
            .page_payload = as_const_bytes(page_payload),
            .recurrent_state = as_const_bytes(recurrent_state),
            .token_count = target.token_count,
        };
        const auto imported = skippy::llama::borrowed_import_checkpoint(
            ctx, skippy::SequenceId{target.seq_id}, *pos, spec);
        if (!imported) return state_failed<BorrowedStateOpResult>(imported.error());
        return BorrowedStateOpResult{.status = StateStatus::Ok, .error = {}};
    });
}

ResidentPrefixCacheResult new_resident_prefix_cache(const BorrowedLlamaContext* ctx,
                                                    std::uint32_t lane_count) noexcept {
    return guarded<ResidentPrefixCacheResult>([&] {
        auto created = skippy::llama::ResidentPrefixCache::create(ctx, lane_count);
        if (!created) return state_failed<ResidentPrefixCacheResult>(created.error());
        return ResidentPrefixCacheResult{
            .status = StateStatus::Ok,
            .cache = std::make_unique<ResidentPrefixCacheHandle>(std::move(*created)),
            .error = {},
        };
    });
}

// NOLINTNEXTLINE(skippy-bridge-barrier): noexcept trivial getter; cannot throw
std::size_t ResidentPrefixCacheHandle::entry_count() const noexcept { return cache_.entry_count(); }

BorrowedResidentBytesResult
ResidentPrefixCacheHandle::reserve_checkpoints(std::uint64_t max_bytes) noexcept {
    return guarded<BorrowedResidentBytesResult>([&] {
        const auto reserved = cache_.reserve_checkpoints(max_bytes);
        if (!reserved) return state_failed<BorrowedResidentBytesResult>(reserved.error());
        return BorrowedResidentBytesResult{
            .status = StateStatus::Ok,
            .bytes = *reserved,
            .error = {},
        };
    });
}

[[nodiscard]] constexpr skippy::llama::ResidentCellSharing
to_resident_cell_sharing(ResidentCellSharingMode mode) noexcept {
    return mode == ResidentCellSharingMode::HostCopyOnly
               ? skippy::llama::ResidentCellSharing::HostCopyOnly
               : skippy::llama::ResidentCellSharing::Allow;
}

BorrowedResidentSaveResult
ResidentPrefixCacheHandle::save_prefix(BorrowedLlamaContext* ctx, BorrowedResidentSaveSpec spec,
                                       rust::Slice<const std::int32_t> prefix_tokens) noexcept {
    return guarded<BorrowedResidentSaveResult>([&] {
        const auto pos = skippy::SessionPosition::make(spec.session_position);
        if (!pos) {
            return state_failed<BorrowedResidentSaveResult>(
                skippy::llama::StateErrorCode::InvalidArgument,
                "session position must be non-negative");
        }
        const std::span<const Token> tokens = prefix_tokens.empty()
                                                  ? std::span<const Token>{}
                                                  : as_tokens(prefix_tokens, token_scratch_);
        const auto saved =
            cache_.save_prefix(ctx, skippy::SequenceId{spec.src_seq_id}, spec.cache_seq_id, *pos,
                               tokens, to_resident_cell_sharing(spec.cell_sharing));
        if (!saved) return state_failed<BorrowedResidentSaveResult>(saved.error());
        return BorrowedResidentSaveResult{
            .status = StateStatus::Ok,
            .resident_bytes = saved->resident_bytes,
            .uses_resident_cell = saved->uses_resident_cell,
            .error = {},
        };
    });
}

BorrowedResidentSaveResult ResidentPrefixCacheHandle::save_prefix_checked(
    BorrowedLlamaContext* ctx, const VerifyWindowHostHandle& verify_host,
    BorrowedResidentSaveSpec spec, rust::Slice<const std::int32_t> prefix_tokens) noexcept {
    return guarded<BorrowedResidentSaveResult>([&] {
        if (verify_host.has_inplace_window() &&
            spec.cell_sharing == ResidentCellSharingMode::Allow) {
            return state_failed<BorrowedResidentSaveResult>(
                skippy::llama::StateErrorCode::InvalidArgument,
                "cannot share resident cell while an in-place verify window is active");
        }
        const auto pos = skippy::SessionPosition::make(spec.session_position);
        if (!pos) {
            return state_failed<BorrowedResidentSaveResult>(
                skippy::llama::StateErrorCode::InvalidArgument,
                "session position must be non-negative");
        }
        const std::span<const Token> tokens = prefix_tokens.empty()
                                                  ? std::span<const Token>{}
                                                  : as_tokens(prefix_tokens, token_scratch_);
        const auto saved =
            cache_.save_prefix(ctx, skippy::SequenceId{spec.src_seq_id}, spec.cache_seq_id, *pos,
                               tokens, to_resident_cell_sharing(spec.cell_sharing));
        if (!saved) return state_failed<BorrowedResidentSaveResult>(saved.error());
        return BorrowedResidentSaveResult{
            .status = StateStatus::Ok,
            .resident_bytes = saved->resident_bytes,
            .uses_resident_cell = saved->uses_resident_cell,
            .error = {},
        };
    });
}

BorrowedStateOpResult
ResidentPrefixCacheHandle::restore_prefix(BorrowedLlamaContext* ctx,
                                          BorrowedResidentRestoreSpec spec,
                                          rust::Slice<const std::int32_t> tokens) noexcept {
    return guarded<BorrowedStateOpResult>([&] {
        const std::span<const Token> prefix_tokens =
            tokens.empty() ? std::span<const Token>{} : as_tokens(tokens, token_scratch_);
        const auto restored = cache_.restore_prefix(ctx, skippy::SequenceId{spec.dst_seq_id},
                                                    spec.cache_seq_id, prefix_tokens);
        if (!restored) return state_failed<BorrowedStateOpResult>(restored.error());
        return BorrowedStateOpResult{.status = StateStatus::Ok, .error = {}};
    });
}

BorrowedResidentDropResult
ResidentPrefixCacheHandle::drop_sequence(BorrowedLlamaContext* ctx,
                                         std::int32_t cache_seq_id) noexcept {
    return guarded<BorrowedResidentDropResult>([&] {
        const auto dropped = cache_.drop_sequence(ctx, cache_seq_id);
        if (!dropped) return state_failed<BorrowedResidentDropResult>(dropped.error());
        return BorrowedResidentDropResult{
            .status = StateStatus::Ok,
            .used_attention_cells = dropped->used_attention_cells,
            .attention_cells_known = dropped->attention_cells_known,
            .error = {},
        };
    });
}

BorrowedResidentDropResult
ResidentPrefixCacheHandle::drop_sequences(BorrowedLlamaContext* ctx,
                                          rust::Slice<const std::int32_t> cache_seq_ids) noexcept {
    return guarded<BorrowedResidentDropResult>([&] {
        const std::span<const std::int32_t> seq_ids{cache_seq_ids.data(), cache_seq_ids.size()};
        const auto dropped = cache_.drop_sequences(ctx, seq_ids);
        if (!dropped) return state_failed<BorrowedResidentDropResult>(dropped.error());
        return BorrowedResidentDropResult{
            .status = StateStatus::Ok,
            .used_attention_cells = dropped->used_attention_cells,
            .attention_cells_known = dropped->attention_cells_known,
            .error = {},
        };
    });
}

BorrowedResidentBytesResult
ResidentPrefixCacheHandle::resident_prefix_bytes(const BorrowedLlamaContext* ctx,
                                                 std::int32_t cache_seq_id) const noexcept {
    return guarded<BorrowedResidentBytesResult>([&] {
        const auto bytes = cache_.resident_prefix_bytes(ctx, cache_seq_id);
        if (!bytes) return state_failed<BorrowedResidentBytesResult>(bytes.error());
        return BorrowedResidentBytesResult{
            .status = StateStatus::Ok,
            .bytes = *bytes,
            .error = {},
        };
    });
}

BorrowedKvPageLayoutResult ResidentPrefixCacheHandle::export_resident_kv_page_layout(
    BorrowedLlamaContext* ctx, std::int32_t cache_seq_id, BorrowedKvPageQuery query) noexcept {
    return guarded<BorrowedKvPageLayoutResult>([&] {
        const auto desc =
            cache_.export_resident_kv_page_layout(ctx, cache_seq_id, to_kv_query(query));
        if (!desc) return state_failed<BorrowedKvPageLayoutResult>(desc.error());
        return BorrowedKvPageLayoutResult{
            .status = StateStatus::Ok,
            .desc = to_ffi_kv_page_desc(*desc),
            .error = {},
        };
    });
}

BorrowedKvPageExportResult ResidentPrefixCacheHandle::export_resident_kv_page_into(
    BorrowedLlamaContext* ctx, std::int32_t cache_seq_id, BorrowedKvPageQuery query,
    rust::Slice<std::uint8_t> output) noexcept {
    return guarded<BorrowedKvPageExportResult>([&] {
        llama_kv_page_desc native_desc{};
        const auto written = cache_.export_resident_kv_page_into(
            ctx, cache_seq_id, to_kv_query(query), native_desc, as_writable_bytes(output));
        if (!written) return state_failed<BorrowedKvPageExportResult>(written.error());
        return BorrowedKvPageExportResult{
            .status = StateStatus::Ok,
            .desc = to_ffi_kv_page_desc(native_desc),
            .bytes = *written,
            .error = {},
        };
    });
}

BorrowedKvPageExportResult ResidentPrefixCacheHandle::export_resident_kv_page_component_into(
    BorrowedLlamaContext* ctx, std::int32_t cache_seq_id, BorrowedKvPageQuery query,
    std::uint32_t role, rust::Slice<std::uint8_t> output) noexcept {
    return guarded<BorrowedKvPageExportResult>([&] {
        if (role != LLAMA_KV_PAGE_COMPONENT_BASE && role != LLAMA_KV_PAGE_COMPONENT_SWA) {
            return state_failed<BorrowedKvPageExportResult>(
                skippy::llama::StateErrorCode::InvalidArgument, "invalid KV page component role");
        }
        const auto mapped_role = role == LLAMA_KV_PAGE_COMPONENT_BASE
                                     ? skippy::KvPageComponentRole::Base
                                     : skippy::KvPageComponentRole::Swa;
        llama_kv_page_desc native_desc{};
        const auto written = cache_.export_resident_kv_page_component_into(
            ctx, cache_seq_id, mapped_role, to_kv_query(query), native_desc,
            as_writable_bytes(output));
        if (!written) return state_failed<BorrowedKvPageExportResult>(written.error());
        return BorrowedKvPageExportResult{
            .status = StateStatus::Ok,
            .desc = to_ffi_kv_page_desc(native_desc),
            .bytes = *written,
            .error = {},
        };
    });
}

BorrowedStateBytesResult
ResidentPrefixCacheHandle::resident_recurrent_state_size(const BorrowedLlamaContext* ctx,
                                                         std::int32_t cache_seq_id) const noexcept {
    return guarded<BorrowedStateBytesResult>([&] {
        const auto bytes = cache_.resident_recurrent_state_size(ctx, cache_seq_id);
        if (!bytes) return state_failed<BorrowedStateBytesResult>(bytes.error());
        return BorrowedStateBytesResult{
            .status = StateStatus::Ok,
            .bytes = *bytes,
            .error = {},
        };
    });
}

BorrowedStateBytesResult ResidentPrefixCacheHandle::export_resident_recurrent_state_into(
    BorrowedLlamaContext* ctx, std::int32_t cache_seq_id,
    rust::Slice<std::uint8_t> output) noexcept {
    return guarded<BorrowedStateBytesResult>([&] {
        const auto written = cache_.export_resident_recurrent_state_into(ctx, cache_seq_id,
                                                                         as_writable_bytes(output));
        if (!written) return state_failed<BorrowedStateBytesResult>(written.error());
        return BorrowedStateBytesResult{
            .status = StateStatus::Ok,
            .bytes = *written,
            .error = {},
        };
    });
}

BorrowedStateOpResult ResidentPrefixCacheHandle::copy_resident_recurrent_range(
    BorrowedLlamaContext* ctx, std::int32_t cache_seq_id, std::size_t offset,
    rust::Slice<std::uint8_t> output) noexcept {
    return guarded<BorrowedStateOpResult>([&] {
        const auto copied = cache_.copy_resident_recurrent_range(ctx, cache_seq_id, offset,
                                                                 as_writable_bytes(output));
        if (!copied) return state_failed<BorrowedStateOpResult>(copied.error());
        return BorrowedStateOpResult{.status = StateStatus::Ok, .error = {}};
    });
}

// --- ChatSampler & Stage Execution ---

namespace {

constexpr ChatSamplerStatus to_status(skippy::llama::ChatSamplerError code) noexcept {
    switch (code) {
    case skippy::llama::ChatSamplerError::InvalidArgument:
        return ChatSamplerStatus::InvalidArgument;
    case skippy::llama::ChatSamplerError::Unsupported: return ChatSamplerStatus::Unsupported;
    case skippy::llama::ChatSamplerError::InitFailed: return ChatSamplerStatus::InitFailed;
    case skippy::llama::ChatSamplerError::BackendAttachFailed:
        return ChatSamplerStatus::BackendAttachFailed;
    case skippy::llama::ChatSamplerError::SamplingFailed: return ChatSamplerStatus::SamplingFailed;
    case skippy::llama::ChatSamplerError::Exhausted: return ChatSamplerStatus::Exhausted;
    }
    return ChatSamplerStatus::InternalError;
}

template <typename Result>
Result chat_sampler_failed(ChatSamplerStatus status, std::string_view message) noexcept {
    Result result{};
    result.status = status;
    result.error =
        message.empty() ? rust::String{} : rust::String::lossy(message.data(), message.size());
    return result;
}

template <typename Result>
Result chat_sampler_failed(const skippy::llama::ChatSamplerFailure& failure) noexcept {
    return chat_sampler_failed<Result>(to_status(failure.code), failure.message);
}

constexpr ReasoningBudgetState
to_ffi_reasoning_state(skippy::llama::ReasoningBudgetState state) noexcept {
    switch (state) {
    case skippy::llama::ReasoningBudgetState::Idle: return ReasoningBudgetState::Idle;
    case skippy::llama::ReasoningBudgetState::Counting: return ReasoningBudgetState::Counting;
    case skippy::llama::ReasoningBudgetState::Forcing: return ReasoningBudgetState::Forcing;
    case skippy::llama::ReasoningBudgetState::WaitingUtf8: return ReasoningBudgetState::WaitingUtf8;
    case skippy::llama::ReasoningBudgetState::Done: return ReasoningBudgetState::Done;
    }
    return ReasoningBudgetState::Idle;
}

constexpr BackendSamplerStatus to_ffi_backend_status(skippy::BackendSamplerStatus status) noexcept {
    switch (status) {
    case skippy::BackendSamplerStatus::Detached: return BackendSamplerStatus::Detached;
    case skippy::BackendSamplerStatus::Attached: return BackendSamplerStatus::Attached;
    case skippy::BackendSamplerStatus::Retired: return BackendSamplerStatus::Retired;
    }
    return BackendSamplerStatus::Detached;
}

std::expected<skippy::SamplerKind, skippy::llama::ChatSamplerFailure>
from_ffi_sampler_kind(SamplerKind kind) {
    switch (kind) {
    case SamplerKind::Penalties: return skippy::SamplerKind::penalties;
    case SamplerKind::Dry: return skippy::SamplerKind::dry;
    case SamplerKind::TopNSigma: return skippy::SamplerKind::top_n_sigma;
    case SamplerKind::TopK: return skippy::SamplerKind::top_k;
    case SamplerKind::TypicalP: return skippy::SamplerKind::typical_p;
    case SamplerKind::TopP: return skippy::SamplerKind::top_p;
    case SamplerKind::MinP: return skippy::SamplerKind::min_p;
    case SamplerKind::Xtc: return skippy::SamplerKind::xtc;
    case SamplerKind::Temperature: return skippy::SamplerKind::temperature;
    }
    return std::unexpected(skippy::llama::ChatSamplerFailure{
        .code = skippy::llama::ChatSamplerError::InvalidArgument,
        .message = "unknown Skippy sampler kind",
    });
}

std::expected<skippy::MirostatMode, skippy::llama::ChatSamplerFailure>
from_ffi_mirostat_mode(MirostatMode mode) {
    switch (mode) {
    case MirostatMode::Disabled: return skippy::MirostatMode::Disabled;
    case MirostatMode::V1: return skippy::MirostatMode::V1;
    case MirostatMode::V2: return skippy::MirostatMode::V2;
    }
    return std::unexpected(skippy::llama::ChatSamplerFailure{
        .code = skippy::llama::ChatSamplerError::InvalidArgument,
        .message = "unknown Skippy mirostat mode",
    });
}

std::expected<skippy::GrammarTriggerKind, skippy::llama::ChatSamplerFailure>
from_ffi_trigger_kind(GrammarTriggerKind kind) {
    switch (kind) {
    case GrammarTriggerKind::Token: return skippy::GrammarTriggerKind::Token;
    case GrammarTriggerKind::Word: return skippy::GrammarTriggerKind::Word;
    case GrammarTriggerKind::Pattern: return skippy::GrammarTriggerKind::Pattern;
    case GrammarTriggerKind::PatternFull: return skippy::GrammarTriggerKind::PatternFull;
    }
    return std::unexpected(skippy::llama::ChatSamplerFailure{
        .code = skippy::llama::ChatSamplerError::InvalidArgument,
        .message = "unknown chat grammar trigger type",
    });
}

std::expected<skippy::SamplingPolicy, skippy::llama::ChatSamplerFailure>
from_ffi_sampling_policy(const SamplingPolicyRecord& rec) {
    const auto mirostat = from_ffi_mirostat_mode(rec.mirostat_mode);
    if (!mirostat) return std::unexpected(mirostat.error());

    skippy::SamplingPolicy policy{
        .flags =
            skippy::SamplingFlags{
                .enabled = rec.enabled,
                .ignore_eos = rec.ignore_eos,
                .record_logprobs = rec.record_logprobs,
                .indexed_draw = rec.indexed_draw,
            },
        .seed = rec.seed,
        .top_k = rec.top_k,
        .penalty_last_n = rec.penalty_last_n,
        .temperature = rec.temperature,
        .top_p = rec.top_p,
        .presence_penalty = rec.presence_penalty,
        .frequency_penalty = rec.frequency_penalty,
        .repeat_penalty = rec.repeat_penalty,
        .min_p = rec.min_p,
        .typical_p = rec.typical_p,
        .top_nsigma = rec.top_nsigma,
        .dynatemp_range = rec.dynatemp_range,
        .dynatemp_exponent = rec.dynatemp_exponent,
        .dry_multiplier = rec.dry_multiplier,
        .dry_base = rec.dry_base,
        .dry_allowed_length = rec.dry_allowed_length,
        .dry_penalty_last_n = rec.dry_penalty_last_n,
        .xtc_probability = rec.xtc_probability,
        .xtc_threshold = rec.xtc_threshold,
        .mirostat_mode = *mirostat,
        .mirostat_entropy = rec.mirostat_entropy,
        .mirostat_learning_rate = rec.mirostat_learning_rate,
        .reasoning_budget_tokens = rec.reasoning_budget_tokens,
        .top_logprobs = rec.top_logprobs,
        .samplers = {},
        .dry_sequence_breakers = {},
        .logit_bias = {},
    };

    policy.samplers.reserve(rec.samplers.size());
    for (const SamplerKind kind : rec.samplers) {
        const auto mapped = from_ffi_sampler_kind(kind);
        if (!mapped) return std::unexpected(mapped.error());
        policy.samplers.push_back(*mapped);
    }

    policy.dry_sequence_breakers.reserve(rec.dry_sequence_breakers.size());
    std::ranges::transform(rec.dry_sequence_breakers,
                           std::back_inserter(policy.dry_sequence_breakers),
                           [](const rust::String& s) { return std::string{s.data(), s.size()}; });

    policy.logit_bias.reserve(rec.logit_bias.size());
    std::ranges::transform(rec.logit_bias, std::back_inserter(policy.logit_bias),
                           [](const LogitBiasRecord& item) {
                               return skippy::LogitBias{
                                   .token = skippy::Token{item.token},
                                   .bias = item.bias,
                               };
                           });
    return policy;
}

std::expected<skippy::ChatSamplingMetadataSpec, skippy::llama::ChatSamplerFailure>
from_ffi_chat_metadata(const ChatSamplingMetadataRecord& rec) {
    skippy::ChatSamplingMetadataSpec metadata{
        .grammar = std::string{rec.grammar.data(), rec.grammar.size()},
        .grammar_root = std::string{rec.grammar_root.data(), rec.grammar_root.size()},
        .grammar_lazy = rec.grammar_lazy,
        .prefill_grammar = rec.prefill_grammar,
        .generation_prompt =
            std::string{rec.generation_prompt.data(), rec.generation_prompt.size()},
        .triggers = {},
        .supports_thinking = rec.supports_thinking,
        .thinking_start_tag =
            std::string{rec.thinking_start_tag.data(), rec.thinking_start_tag.size()},
        .thinking_end_tags = {},
    };

    metadata.triggers.reserve(rec.triggers.size());
    for (const GrammarTriggerRecord& trigger : rec.triggers) {
        const auto kind = from_ffi_trigger_kind(trigger.kind);
        if (!kind) return std::unexpected(kind.error());
        metadata.triggers.push_back(skippy::GrammarTriggerSpec{
            .kind = *kind,
            .value = std::string{trigger.value.data(), trigger.value.size()},
            .token = skippy::Token{trigger.token},
        });
    }

    metadata.thinking_end_tags.reserve(rec.thinking_end_tags.size());
    std::ranges::transform(rec.thinking_end_tags, std::back_inserter(metadata.thinking_end_tags),
                           [](const rust::String& s) { return std::string{s.data(), s.size()}; });

    return metadata;
}

std::expected<skippy::llama::ChatSamplerConfig, skippy::llama::ChatSamplerFailure>
from_ffi_chat_sampler_config(const ChatSamplerConfigRecord& rec) {
    auto policy = from_ffi_sampling_policy(rec.policy);
    if (!policy) return std::unexpected(policy.error());

    std::optional<skippy::ChatSamplingMetadataSpec> metadata;
    if (rec.has_chat_metadata) {
        auto parsed_meta = from_ffi_chat_metadata(rec.chat_metadata);
        if (!parsed_meta) return std::unexpected(parsed_meta.error());
        metadata = std::move(*parsed_meta);
    }

    return skippy::llama::ChatSamplerConfig{
        .policy = std::move(*policy),
        .chat_metadata = std::move(metadata),
        .configure_reasoning = rec.configure_reasoning,
    };
}

constexpr ExecutionStatus to_status(skippy::llama::NativeExecutionError code) noexcept {
    switch (code) {
    case skippy::llama::NativeExecutionError::InvalidArgument:
        return ExecutionStatus::InvalidArgument;
    case skippy::llama::NativeExecutionError::Unsupported: return ExecutionStatus::Unsupported;
    case skippy::llama::NativeExecutionError::ResetRequired: return ExecutionStatus::ResetRequired;
    case skippy::llama::NativeExecutionError::BatchCapacityExceeded:
        return ExecutionStatus::BatchCapacityExceeded;
    case skippy::llama::NativeExecutionError::ContractValidationFailed:
        return ExecutionStatus::ContractValidationFailed;
    case skippy::llama::NativeExecutionError::PlanRejected: return ExecutionStatus::PlanRejected;
    case skippy::llama::NativeExecutionError::FrameValidationFailed:
        return ExecutionStatus::FrameValidationFailed;
    case skippy::llama::NativeExecutionError::DecodeFailed: return ExecutionStatus::DecodeFailed;
    case skippy::llama::NativeExecutionError::SamplingFailed:
        return ExecutionStatus::SamplingFailed;
    case skippy::llama::NativeExecutionError::ReadoutFailed: return ExecutionStatus::ReadoutFailed;
    case skippy::llama::NativeExecutionError::LogprobsFailed:
        return ExecutionStatus::LogprobsFailed;
    case skippy::llama::NativeExecutionError::SignalFailed: return ExecutionStatus::SignalFailed;
    case skippy::llama::NativeExecutionError::ExportCopyFailed:
        return ExecutionStatus::ExportCopyFailed;
    case skippy::llama::NativeExecutionError::OutOfMemory: return ExecutionStatus::OutOfMemory;
    }
    return ExecutionStatus::InternalError;
}

template <typename Result>
Result execution_failed(const skippy::llama::NativeExecutionFailure& failure) noexcept {
    const StagePlanRejectCode plan_err = failure.plan_status.has_value()
                                             ? StagePlanRejectCode::None
                                             : to_plan_reject_code(failure.plan_status.error());
    return execution_failed<Result>(to_status(failure.code), plan_err, failure.message);
}

constexpr skippy::StageExecutionRole
from_ffi_stage_role(const StageExecutionRoleRecord& rec) noexcept {
    return skippy::StageExecutionRole{
        .stage_range = from_ffi_layer_range(rec.stage_range),
        .is_filtered_stage = rec.is_filtered_stage,
        .is_terminal_stage = rec.is_terminal_stage,
        .emits_activation_frame = rec.emits_activation_frame,
    };
}

constexpr CausalReadoutCapabilitiesRecord
to_ffi_readout_caps(const skippy::CausalReadoutCapabilities& caps) noexcept {
    return CausalReadoutCapabilitiesRecord{
        .has_decoder = caps.has_decoder,
        .has_encoder = caps.has_encoder,
        .has_causal_attention = caps.has_causal_attention,
        .is_diffusion = caps.is_diffusion,
        .vocabulary_size = caps.vocabulary_size,
    };
}

constexpr ExecutionPhaseHint to_ffi_phase_hint(skippy::ExecutionPhaseHint hint) noexcept {
    switch (hint) {
    case skippy::ExecutionPhaseHint::Auto: return ExecutionPhaseHint::Auto;
    case skippy::ExecutionPhaseHint::Prefill: return ExecutionPhaseHint::Prefill;
    case skippy::ExecutionPhaseHint::Decode: return ExecutionPhaseHint::Decode;
    }
    return ExecutionPhaseHint::Auto;
}

constexpr StageInputSource to_ffi_input_source(skippy::StageInputSource src) noexcept {
    switch (src) {
    case skippy::StageInputSource::Tokens: return StageInputSource::Tokens;
    case skippy::StageInputSource::ActivationFrame: return StageInputSource::ActivationFrame;
    }
    return StageInputSource::Tokens;
}

constexpr ExportSliceTransferKind
to_ffi_transfer_kind(skippy::ExportSliceTransferKind kind) noexcept {
    switch (kind) {
    case skippy::ExportSliceTransferKind::PackedPlanes:
        return ExportSliceTransferKind::PackedPlanes;
    case skippy::ExportSliceTransferKind::Strided2D: return ExportSliceTransferKind::Strided2D;
    }
    return ExportSliceTransferKind::PackedPlanes;
}

std::expected<skippy::SingleStepKind, ConvertedExecutionFailure>
from_ffi_step_kind(SingleStepKind kind) {
    switch (kind) {
    case SingleStepKind::Prefill: return skippy::SingleStepKind::Prefill;
    case SingleStepKind::Decode: return skippy::SingleStepKind::Decode;
    case SingleStepKind::Verify: return skippy::SingleStepKind::Verify;
    }
    return std::unexpected(ConvertedExecutionFailure{
        .status = ExecutionStatus::InvalidArgument,
        .plan_error = StagePlanRejectCode::None,
        .message = "unknown single-step execution kind",
    });
}

std::expected<skippy::ActivationPartSpec, ConvertedExecutionFailure>
from_ffi_part_spec(const ActivationPartSpecRecord& rec) {
    const auto identity = from_ffi_identity(rec.identity);
    if (!identity) return std::unexpected(identity.error());
    const auto block = from_ffi_block_spec(rec.block_spec);
    if (!block) return std::unexpected(block.error());
    const auto rank = skippy::ActivationPartRank::make(rec.rank);
    if (!rank) {
        return std::unexpected(ConvertedExecutionFailure{
            .status = ExecutionStatus::FrameValidationFailed,
            .plan_error = StagePlanRejectCode::InvalidActivationLayout,
            .message = "activation tensor rank must be in [1, 4]",
        });
    }
    const auto token_axis = skippy::TokenAxis::make(rec.token_axis, *rank);
    if (!token_axis) {
        return std::unexpected(ConvertedExecutionFailure{
            .status = ExecutionStatus::FrameValidationFailed,
            .plan_error = StagePlanRejectCode::InvalidTokenAxis,
            .message = "activation token axis must be in [0, rank)",
        });
    }
    return skippy::ActivationPartSpec{
        .identity = *identity,
        .block_spec = *block,
        .rank = *rank,
        .token_axis = *token_axis,
        .optional = rec.optional,
        .dimensions = rec.dimensions,
    };
}

std::expected<skippy::ActivationBoundarySpec, ConvertedExecutionFailure>
from_ffi_boundary(const ActivationBoundaryRecord& rec) {
    const auto frontier = from_ffi_identity(rec.frontier_identity);
    if (!frontier) return std::unexpected(frontier.error());

    std::vector<skippy::ActivationPartSpec> parts;
    parts.reserve(rec.parts.size());
    for (const ActivationPartSpecRecord& part : rec.parts) {
        auto parsed = from_ffi_part_spec(part);
        if (!parsed) return std::unexpected(parsed.error());
        parts.push_back(*parsed);
    }
    auto built = skippy::ActivationBoundarySpec::make(rec.version, *frontier, parts);
    if (!built) {
        return std::unexpected(ConvertedExecutionFailure{
            .status = ExecutionStatus::FrameValidationFailed,
            .plan_error = StagePlanRejectCode::InvalidActivationLayout,
            .message = "activation boundary specification is invalid",
        });
    }
    return *built;
}

std::expected<skippy::ActivationResolvedPart, ConvertedExecutionFailure>
from_ffi_resolved_part(const ActivationResolvedPartRecord& rec) {
    const auto identity = from_ffi_identity(rec.identity);
    if (!identity) return std::unexpected(identity.error());
    const auto block = from_ffi_block_spec(rec.block_spec);
    if (!block) return std::unexpected(block.error());
    const auto rank = skippy::ActivationPartRank::make(skippy::kMaxActivationDims);
    if (!rank) {
        return std::unexpected(ConvertedExecutionFailure{
            .status = ExecutionStatus::FrameValidationFailed,
            .plan_error = StagePlanRejectCode::InvalidActivationLayout,
            .message = "invalid max activation rank",
        });
    }
    const auto token_axis = skippy::TokenAxis::make(rec.token_axis, *rank);
    if (!token_axis) {
        return std::unexpected(ConvertedExecutionFailure{
            .status = ExecutionStatus::FrameValidationFailed,
            .plan_error = StagePlanRejectCode::InvalidTokenAxis,
            .message = "resolved activation token axis must be in [0, 4)",
        });
    }
    return skippy::ActivationResolvedPart{
        .identity = *identity,
        .block_spec = *block,
        .token_axis = *token_axis,
        .dimensions = rec.dimensions,
    };
}

constexpr ActivationBlockSpecRecord to_ffi_block_spec(skippy::ActivationBlockSpec spec) noexcept {
    return ActivationBlockSpecRecord{
        .ggml_type_id = spec.ggml_type_id(),
        .block_size = spec.block_size(),
        .type_bytes = spec.type_bytes(),
    };
}

ActivationPartDescRecord to_ffi_part_desc(const skippy::ActivationPartDescriptor& part) noexcept {
    std::array<std::uint8_t, 32> id{};
    std::ranges::copy(part.identity.as_bytes(), id.begin());
    return ActivationPartDescRecord{
        .identity = id,
        .block_spec = to_ffi_block_spec(part.block_spec),
        // NOLINTNEXTLINE(skippy-no-throwing-accessor): strong-type value() is constexpr noexcept, not std::optional::value()
        .rank = part.rank.value(),
        // NOLINTNEXTLINE(skippy-no-throwing-accessor): strong-type value() is constexpr noexcept, not std::optional::value()
        .token_axis = part.token_axis.value(),
        .optional = part.optional,
        .dimensions = part.dimensions,
        .byte_strides = part.byte_strides,
        .payload_offset = part.payload_offset,
        .payload_bytes = part.payload_bytes,
    };
}

ActivationFrameDescRecord to_ffi_frame_desc(const skippy::ActivationFrameDescriptor& desc) {
    ActivationFrameDescRecord rec{};
    rec.version = desc.version();
    rec.producer_stage_index = desc.producer_stage_index();
    rec.layer_start = desc.layer_start();
    rec.layer_end = desc.layer_end();
    rec.token_count = desc.token_count();
    rec.sequence_count = desc.sequence_count();
    const auto frontier_identity = desc.frontier_identity();
    std::ranges::copy(frontier_identity.as_bytes(), rec.frontier_identity.begin());
    rec.parts.reserve(desc.parts().size());
    std::ranges::transform(desc.parts(), std::back_inserter(rec.parts), to_ffi_part_desc);
    rec.payload_bytes = desc.payload_bytes();
    return rec;
}

template <typename T>
std::expected<std::span<const T>, ConvertedExecutionFailure> subspan_checked(
    rust::Slice<const T> slice,
    std::size_t offset, // NOLINT(bugprone-easily-swappable-parameters): bounds checked immediately
    std::size_t count, std::string_view label) {
    if (offset > slice.size() || count > slice.size() - offset) {
        return std::unexpected(ConvertedExecutionFailure{
            .status = ExecutionStatus::InvalidArgument,
            .plan_error = StagePlanRejectCode::None,
            .message = std::string{label} + " slice range is out of bounds",
        });
    }
    return std::span<const T>{slice.data(), slice.size()}.subspan(offset, count);
}

struct ConvertedActivationTables {
    std::vector<skippy::ActivationBoundarySpec> boundaries;
    std::vector<skippy::ActivationFrameDescriptor> frame_descs;
    std::vector<skippy::ActivationResolvedPart> resolved_parts;
    std::vector<skippy::ActivationPartDescriptor> pending_optional_parts;
};

std::expected<ConvertedActivationTables, ConvertedExecutionFailure>
convert_activation_tables(rust::Slice<const ActivationBoundaryRecord> boundaries,
                          rust::Slice<const ActivationFrameDescRecord> frame_descs,
                          rust::Slice<const ActivationResolvedPartRecord> resolved_parts,
                          rust::Slice<const ActivationPartDescRecord> pending_optional_parts) {
    ConvertedActivationTables out;
    out.boundaries.reserve(boundaries.size());
    for (const ActivationBoundaryRecord& b : boundaries) {
        auto parsed = from_ffi_boundary(b);
        if (!parsed) return std::unexpected(parsed.error());
        out.boundaries.push_back(std::move(*parsed));
    }
    out.frame_descs.reserve(frame_descs.size());
    for (const ActivationFrameDescRecord& f : frame_descs) {
        auto parsed = from_ffi_frame_desc(f);
        if (!parsed) return std::unexpected(parsed.error());
        out.frame_descs.push_back(std::move(*parsed));
    }
    out.resolved_parts.reserve(resolved_parts.size());
    for (const ActivationResolvedPartRecord& r : resolved_parts) {
        auto parsed = from_ffi_resolved_part(r);
        if (!parsed) return std::unexpected(parsed.error());
        out.resolved_parts.push_back(*parsed);
    }
    out.pending_optional_parts.reserve(pending_optional_parts.size());
    for (const ActivationPartDescRecord& p : pending_optional_parts) {
        auto parsed = from_ffi_part_desc(p);
        if (!parsed) return std::unexpected(parsed.error());
        out.pending_optional_parts.push_back(*parsed);
    }
    return out;
}

std::expected<skippy::OutputFramePlanRequest, ConvertedExecutionFailure>
build_output_frame_plan(const OutputFramePlanRecord& rec, const ConvertedActivationTables& tables) {
    std::optional<std::reference_wrapper<const skippy::ActivationBoundarySpec>> out_boundary;
    if (rec.has_output_boundary) {
        if (rec.output_boundary_index >= tables.boundaries.size()) {
            return std::unexpected(ConvertedExecutionFailure{
                .status = ExecutionStatus::InvalidArgument,
                .plan_error = StagePlanRejectCode::None,
                .message = "output boundary index is out of bounds",
            });
        }
        out_boundary = tables.boundaries[rec.output_boundary_index];
    }

    std::optional<std::reference_wrapper<const skippy::ActivationFrameDescriptor>> in_desc;
    if (rec.has_input_desc) {
        if (rec.input_desc_index >= tables.frame_descs.size()) {
            return std::unexpected(ConvertedExecutionFailure{
                .status = ExecutionStatus::InvalidArgument,
                .plan_error = StagePlanRejectCode::None,
                .message = "output plan input descriptor index is out of bounds",
            });
        }
        in_desc = tables.frame_descs[rec.input_desc_index];
    }

    if (rec.resolved_parts_offset > tables.resolved_parts.size() ||
        rec.resolved_parts_len > tables.resolved_parts.size() - rec.resolved_parts_offset) {
        return std::unexpected(ConvertedExecutionFailure{
            .status = ExecutionStatus::InvalidArgument,
            .plan_error = StagePlanRejectCode::None,
            .message = "output plan resolved_parts range is out of bounds",
        });
    }
    if (rec.pending_optional_offset > tables.pending_optional_parts.size() ||
        rec.pending_optional_len >
            tables.pending_optional_parts.size() - rec.pending_optional_offset) {
        return std::unexpected(ConvertedExecutionFailure{
            .status = ExecutionStatus::InvalidArgument,
            .plan_error = StagePlanRejectCode::None,
            .message = "output plan pending_optional_parts range is out of bounds",
        });
    }

    return skippy::OutputFramePlanRequest{
        .output_boundary = out_boundary,
        .emits_activation_frame = rec.emits_activation_frame,
        .producer_stage_index = rec.producer_stage_index,
        .layer_start = rec.layer_start,
        .layer_end = rec.layer_end,
        .token_count = rec.token_count,
        .sequence_count = rec.has_sequence_count ? std::optional<std::uint32_t>{rec.sequence_count}
                                                 : std::nullopt,
        .input_desc = in_desc,
        .resolved_parts =
            std::span<const skippy::ActivationResolvedPart>{tables.resolved_parts}.subspan(
                rec.resolved_parts_offset, rec.resolved_parts_len),
        .pending_optional_parts =
            std::span<const skippy::ActivationPartDescriptor>{tables.pending_optional_parts}
                .subspan(rec.pending_optional_offset, rec.pending_optional_len),
        .output_capacity = rec.has_output_capacity ? std::optional<std::size_t>{rec.output_capacity}
                                                   : std::nullopt,
    };
}

template <typename T>
std::expected<std::span<T>, ConvertedExecutionFailure>
span_from_raw_checked(T* ptr, std::size_t len, std::string_view label) {
    if (ptr == nullptr && len > 0U) {
        return std::unexpected(ConvertedExecutionFailure{
            .status = ExecutionStatus::InvalidArgument,
            .plan_error = StagePlanRejectCode::None,
            .message = std::string{label} + " pointer cannot be null when length is non-zero",
        });
    }
    return (ptr == nullptr || len == 0U) ? std::span<T>{} : std::span<T>{ptr, len};
}

std::expected<std::optional<skippy::TopLogprobCount>, ConvertedExecutionFailure>
from_ffi_top_logprobs(bool present, std::uint32_t count) {
    if (!present) return std::optional<skippy::TopLogprobCount>{std::nullopt};
    const auto parsed = skippy::TopLogprobCount::make(count);
    if (!parsed) {
        return std::unexpected(ConvertedExecutionFailure{
            .status = ExecutionStatus::LogprobsFailed,
            .plan_error = StagePlanRejectCode::None,
            .message = "requested top_logprobs exceeds maximum (20)",
        });
    }
    return *parsed;
}

} // namespace

ChatSamplerCreateResult create_chat_sampler(const BorrowedLlamaModel* model,
                                            const ChatSamplerConfigRecord& config) noexcept {
    return guarded<ChatSamplerCreateResult>([&] {
        if (model == nullptr) {
            return chat_sampler_failed<ChatSamplerCreateResult>(ChatSamplerStatus::InvalidArgument,
                                                                "model handle is required");
        }
        const llama_vocab* const vocab = llama_model_get_vocab(model);
        if (vocab == nullptr) {
            return chat_sampler_failed<ChatSamplerCreateResult>(ChatSamplerStatus::InvalidArgument,
                                                                "model vocabulary is unavailable");
        }
        auto native_config = from_ffi_chat_sampler_config(config);
        if (!native_config)
            return chat_sampler_failed<ChatSamplerCreateResult>(native_config.error());
        auto created = skippy::llama::ChatSampler::create(*vocab, *native_config);
        if (!created) return chat_sampler_failed<ChatSamplerCreateResult>(created.error());
        return ChatSamplerCreateResult{
            .status = ChatSamplerStatus::Ok,
            .sampler = std::make_unique<ChatSamplerHandle>(std::move(*created)),
            .error = {},
        };
    });
}

ChatSamplerOpResult ChatSamplerHandle::reconfigure(const BorrowedLlamaModel* model,
                                                   const ChatSamplerConfigRecord& config) noexcept {
    return guarded<ChatSamplerOpResult>([&] {
        if (model == nullptr) {
            return chat_sampler_failed<ChatSamplerOpResult>(ChatSamplerStatus::InvalidArgument,
                                                            "model handle is required");
        }
        const llama_vocab* const vocab = llama_model_get_vocab(model);
        if (vocab == nullptr) {
            return chat_sampler_failed<ChatSamplerOpResult>(ChatSamplerStatus::InvalidArgument,
                                                            "model vocabulary is unavailable");
        }
        auto native_config = from_ffi_chat_sampler_config(config);
        if (!native_config) return chat_sampler_failed<ChatSamplerOpResult>(native_config.error());
        if (!native_config->chat_metadata.has_value() &&
            sampler_.try_reuse(native_config->policy, false)) {
            return ChatSamplerOpResult{.status = ChatSamplerStatus::Ok, .error = {}};
        }
        auto rebuilt = skippy::llama::ChatSampler::create(*vocab, *native_config);
        if (!rebuilt) return chat_sampler_failed<ChatSamplerOpResult>(rebuilt.error());
        sampler_ = std::move(*rebuilt);
        return ChatSamplerOpResult{.status = ChatSamplerStatus::Ok, .error = {}};
    });
}

ChatSamplerBoolResult ChatSamplerHandle::attach_to_context(BorrowedLlamaContext* ctx,
                                                           std::int32_t seq_id) noexcept {
    return guarded<ChatSamplerBoolResult>([&] {
        if (ctx == nullptr) {
            return chat_sampler_failed<ChatSamplerBoolResult>(ChatSamplerStatus::InvalidArgument,
                                                              "context handle is required");
        }
        const bool attached = sampler_.attach_to_context(*ctx, seq_id);
        return ChatSamplerBoolResult{
            .status = ChatSamplerStatus::Ok,
            .value = attached,
            .error = {},
        };
    });
}

ChatSamplerOpResult ChatSamplerHandle::retire_from_context(BorrowedLlamaContext* ctx,
                                                           std::int32_t seq_id) noexcept {
    return guarded<ChatSamplerOpResult>([&] {
        if (ctx == nullptr) {
            return chat_sampler_failed<ChatSamplerOpResult>(ChatSamplerStatus::InvalidArgument,
                                                            "context handle is required");
        }
        const auto retired = sampler_.retire_from_context(*ctx, seq_id);
        if (!retired) return chat_sampler_failed<ChatSamplerOpResult>(retired.error());
        return ChatSamplerOpResult{.status = ChatSamplerStatus::Ok, .error = {}};
    });
}

ChatSamplerOpResult
ChatSamplerHandle::accept_pending(rust::Slice<const std::int32_t> history) noexcept {
    return guarded<ChatSamplerOpResult>([&] {
        const std::span<const Token> tokens =
            history.empty() ? std::span<const Token>{} : as_tokens(history, token_scratch_);
        sampler_.accept_pending(tokens);
        return ChatSamplerOpResult{.status = ChatSamplerStatus::Ok, .error = {}};
    });
}

// NOLINTBEGIN(bugprone-easily-swappable-parameters): cxx bridge signature fixed by skippy-sys/src/lib.rs
ChatSamplerTokenResult ChatSamplerHandle::sample_ith(const BorrowedLlamaModel* model,
                                                     BorrowedLlamaContext* ctx,
                                                     std::int32_t logits_index,
                                                     std::size_t draw_index) noexcept {
    // NOLINTEND(bugprone-easily-swappable-parameters)
    return guarded<ChatSamplerTokenResult>([&] {
        if (model == nullptr || ctx == nullptr) {
            return chat_sampler_failed<ChatSamplerTokenResult>(
                ChatSamplerStatus::InvalidArgument, "model and context handles are required");
        }
        const llama_vocab* const vocab = llama_model_get_vocab(model);
        if (vocab == nullptr) {
            return chat_sampler_failed<ChatSamplerTokenResult>(ChatSamplerStatus::InvalidArgument,
                                                               "model vocabulary is unavailable");
        }
        const auto sampled = sampler_.sample_ith(*vocab, *ctx, logits_index, draw_index);
        if (!sampled) return chat_sampler_failed<ChatSamplerTokenResult>(sampled.error());
        return ChatSamplerTokenResult{
            .status = ChatSamplerStatus::Ok,
            .token = std::to_underlying(*sampled),
            .error = {},
        };
    });
}

// NOLINTNEXTLINE(skippy-bridge-barrier): delegates to noexcept ChatSampler::force_reasoning_budget; cannot throw
bool ChatSamplerHandle::force_reasoning_budget() noexcept {
    return sampler_.force_reasoning_budget();
}

// NOLINTNEXTLINE(skippy-bridge-barrier): delegates to noexcept ChatSampler::reset; cannot throw
void ChatSamplerHandle::reset(std::uint64_t generated_start) noexcept {
    sampler_.reset(skippy::PromptGeneratedBoundary::make(generated_start));
}

ChatSamplerBoolResult ChatSamplerHandle::can_reuse_for(const SamplingPolicyRecord& requested,
                                                       bool has_chat_metadata) const noexcept {
    return guarded<ChatSamplerBoolResult>([&] {
        const auto policy = from_ffi_sampling_policy(requested);
        if (!policy) return chat_sampler_failed<ChatSamplerBoolResult>(policy.error());
        return ChatSamplerBoolResult{
            .status = ChatSamplerStatus::Ok,
            .value = sampler_.can_reuse_for(*policy, has_chat_metadata),
            .error = {},
        };
    });
}

ChatSamplerBoolResult ChatSamplerHandle::try_reuse(const SamplingPolicyRecord& requested,
                                                   bool has_chat_metadata,
                                                   std::uint64_t generated_start) noexcept {
    return guarded<ChatSamplerBoolResult>([&] {
        const auto policy = from_ffi_sampling_policy(requested);
        if (!policy) return chat_sampler_failed<ChatSamplerBoolResult>(policy.error());
        const bool reused = sampler_.try_reuse(
            *policy, has_chat_metadata, skippy::PromptGeneratedBoundary::make(generated_start));
        return ChatSamplerBoolResult{
            .status = ChatSamplerStatus::Ok,
            .value = reused,
            .error = {},
        };
    });
}

// NOLINTNEXTLINE(skippy-bridge-barrier): delegates to noexcept flag setter; cannot throw
void ChatSamplerHandle::mark_verifying() noexcept { sampler_.mark_verifying(); }

// NOLINTNEXTLINE(skippy-bridge-barrier): delegates to noexcept flag clearer; cannot throw
void ChatSamplerHandle::clear_verifying() noexcept { sampler_.clear_verifying(); }

// NOLINTNEXTLINE(skippy-bridge-barrier): delegates to noexcept flag setter; cannot throw
void ChatSamplerHandle::mark_row_valid() noexcept { sampler_.mark_row_valid(); }

// NOLINTNEXTLINE(skippy-bridge-barrier): delegates to noexcept flag setter; cannot throw
void ChatSamplerHandle::mark_row_invalid() noexcept { sampler_.mark_row_invalid(); }

// NOLINTNEXTLINE(skippy-bridge-barrier): noexcept scalar getter; cannot throw
bool ChatSamplerHandle::valid() const noexcept { return sampler_.valid(); }

// NOLINTNEXTLINE(skippy-bridge-barrier): noexcept scalar getter; cannot throw
std::uint32_t ChatSamplerHandle::seed() const noexcept { return sampler_.spec().seed; }

// NOLINTNEXTLINE(skippy-bridge-barrier): noexcept POD metadata snapshot; cannot throw
ChatSamplerMetadataRecord ChatSamplerHandle::metadata() const noexcept {
    const auto& spec = sampler_.spec();
    const auto& policy = sampler_.policy();
    const auto backend = sampler_.backend_state();
    return ChatSamplerMetadataRecord{
        .seed = spec.seed,
        .enabled = spec.enabled,
        .ignore_eos = spec.ignore_eos,
        .record_logprobs = spec.record_logprobs,
        .top_logprobs = policy.top_logprobs,
        .greedy_equivalent = spec.greedy_equivalent,
        .has_grammar = sampler_.has_grammar(),
        .grammar_lazy = sampler_.grammar_lazy(),
        .has_reasoning_budget = sampler_.has_reasoning_budget(),
        .reasoning_budget_tokens = sampler_.reasoning_budget().raw_tokens(),
        .reasoning_budget_state = to_ffi_reasoning_state(sampler_.reasoning_budget_state()),
        .has_chat_metadata = sampler_.has_chat_metadata(),
        .indexed_draw = sampler_.indexed_draw(),
        .argmax_eligible = sampler_.argmax_eligible(),
        .backend_status = to_ffi_backend_status(backend.status()),
        .backend_verifying = backend.verifying(),
        .backend_row_invalid = backend.row_invalid(),
        .generated_start = sampler_.generated_start().get(),
        .accepted_count = sampler_.accepted_count(),
        .reuse_hit_count = backend.reuse_hit_count(),
        .argmax_count = backend.argmax_count(),
    };
}

ChatSamplerOpResult
ChatSamplerHandle::last_candidates_into(rust::Vec<TokenCandidateRecord>& out) const noexcept {
    return guarded<ChatSamplerOpResult>([&] {
        out.clear();
        const auto candidates = sampler_.last_candidates();
        out.reserve(candidates.size());
        std::ranges::transform(candidates, std::back_inserter(out),
                               [](const llama_token_data& item) {
                                   return TokenCandidateRecord{
                                       .token = item.id,
                                       .logit = item.logit,
                                       .prob = item.p,
                                   };
                               });
        return ChatSamplerOpResult{.status = ChatSamplerStatus::Ok, .error = {}};
    });
}

NativeBatchScratchResult new_native_batch_scratch() noexcept {
    return guarded<NativeBatchScratchResult>([] {
        return NativeBatchScratchResult{
            .status = ExecutionStatus::Ok,
            .plan_error = StagePlanRejectCode::None,
            .scratch = std::make_unique<NativeBatchScratchHandle>(),
            .error = {},
        };
    });
}

ExecutionOpResult
NativeBatchScratchHandle::prepare_single(const SingleBatchSpecRecord& spec,
                                         rust::Slice<const std::int32_t> tokens,
                                         rust::Slice<const std::int32_t> positions) noexcept {
    return guarded<ExecutionOpResult>([&] {
        const auto pos_per_embd = skippy::llama::PosPerEmbedding::make(spec.pos_per_embd);
        if (!pos_per_embd) {
            return execution_failed<ExecutionOpResult>(
                ExecutionStatus::InvalidArgument, StagePlanRejectCode::ZeroPosDimensions,
                "position dimensions per embedding must be positive");
        }
        const std::span<const Token> token_span =
            tokens.empty() ? std::span<const Token>{} : as_tokens(tokens, token_scratch_);
        const std::span<const std::int32_t> pos_span =
            positions.empty() ? std::span<const std::int32_t>{}
                              : std::span<const std::int32_t>{positions.data(), positions.size()};
        const auto res = scratch_.prepare_single(skippy::llama::NativeBatchScratch::SingleBatchSpec{
            .tokens = token_span,
            .positions = pos_span,
            .pos_per_embd = *pos_per_embd,
            .sequence_id = skippy::SequenceId{spec.sequence_id},
            .session_n_past = spec.session_n_past,
            .request_logits = spec.request_logits,
            .logits_all = spec.logits_all,
        });
        if (!res) return execution_failed<ExecutionOpResult>(res.error());
        return ExecutionOpResult{
            .status = ExecutionStatus::Ok,
            .plan_error = StagePlanRejectCode::None,
            .error = {},
        };
    });
}

// NOLINTNEXTLINE(skippy-bridge-barrier): noexcept scalar getter; cannot throw
std::size_t NativeBatchScratchHandle::token_count() const noexcept {
    return scratch_.token_count();
}

// NOLINTNEXTLINE(skippy-bridge-barrier): noexcept non-allocating span view; cannot throw
rust::Slice<const std::int32_t> NativeBatchScratchHandle::tokens() const noexcept {
    const auto span = scratch_.tokens();
    return span.empty() ? rust::Slice<const std::int32_t>{}
                        : rust::Slice<const std::int32_t>{span.data(), span.size()};
}

// NOLINTNEXTLINE(skippy-bridge-barrier): noexcept non-allocating span view; cannot throw
rust::Slice<const std::int32_t> NativeBatchScratchHandle::positions() const noexcept {
    const auto span = scratch_.positions();
    return span.empty() ? rust::Slice<const std::int32_t>{}
                        : rust::Slice<const std::int32_t>{span.data(), span.size()};
}

// NOLINTNEXTLINE(skippy-bridge-barrier): noexcept non-allocating span view; cannot throw
rust::Slice<const std::int8_t> NativeBatchScratchHandle::logits_flags() const noexcept {
    const auto span = scratch_.logits_flags();
    return span.empty() ? rust::Slice<const std::int8_t>{}
                        : rust::Slice<const std::int8_t>{span.data(), span.size()};
}

StageCapabilitiesResult inspect_stage_capabilities(const BorrowedLlamaModel* model,
                                                   const BorrowedLlamaContext* ctx) noexcept {
    return guarded<StageCapabilitiesResult>([&] {
        const auto caps = skippy::llama::inspect_stage_capabilities(model, ctx);
        if (!caps) return execution_failed<StageCapabilitiesResult>(caps.error());
        return StageCapabilitiesResult{
            .status = ExecutionStatus::Ok,
            .plan_error = StagePlanRejectCode::None,
            .capabilities =
                NativeStageCapabilitiesRecord{
                    .pos_per_embd = caps->pos_per_embd.as_i32(),
                    .n_batch = caps->n_batch,
                    .n_ubatch = caps->n_ubatch,
                    .n_seq_max = caps->n_seq_max,
                    .is_recurrent_or_hybrid = caps->is_recurrent_or_hybrid,
                    .readout = to_ffi_readout_caps(caps->readout),
                },
            .error = {},
        };
    });
}

BatchStageEnvironmentResult
build_batch_stage_environment(const BorrowedLlamaModel* model, const BorrowedLlamaContext* ctx,
                              const StageEnvironmentSpecRecord& spec) noexcept {
    return guarded<BatchStageEnvironmentResult>([&] {
        const skippy::llama::NativeStageEnvironmentSpec native_spec{
            .role = from_ffi_stage_role(spec.role),
            .context_id = spec.context_id,
            .stage_model_id = spec.stage_model_id,
            .kv_unified = spec.kv_unified,
            .input_boundary = std::nullopt,
            .output_boundary = std::nullopt,
        };
        const auto env = skippy::llama::build_batch_stage_environment(model, ctx, native_spec);
        if (!env) return execution_failed<BatchStageEnvironmentResult>(env.error());
        return BatchStageEnvironmentResult{
            .status = ExecutionStatus::Ok,
            .plan_error = StagePlanRejectCode::None,
            .n_pos_per_embd = env->n_pos_per_embd,
            .n_ubatch = env->n_ubatch,
            .is_recurrent_or_hybrid = env->is_recurrent_or_hybrid,
            .readout = to_ffi_readout_caps(env->readout_capabilities),
            .error = {},
        };
    });
}

// NOLINTBEGIN(bugprone-easily-swappable-parameters): cxx bridge signature fixed by skippy-sys/src/lib.rs
SingleStepResult execute_single_step(
    const BorrowedLlamaModel* model, BorrowedLlamaContext* ctx,
    const SingleStepContextRecord& target, rust::Slice<const rust::Str> contract_strs,
    rust::Slice<const StageContractAuxRange> contract_aux,
    rust::Slice<const rust::Str> resident_tensor_names,
    rust::Slice<const rust::Str> realized_parameters, const SingleStepRequestRecord& request,
    rust::Slice<const std::int32_t> tokens, rust::Slice<const std::int32_t> positions,
    rust::Slice<const std::uint8_t> input_payload,
    rust::Slice<const ActivationBoundaryRecord> output_boundaries,
    rust::Slice<const ActivationFrameDescRecord> output_frame_descs,
    rust::Slice<const ActivationResolvedPartRecord> resolved_parts,
    rust::Slice<const ActivationPartDescRecord> pending_optional_parts, ChatSamplerHandle* sampler,
    SessionStateHandle& session_state, NativeBatchScratchHandle& scratch) noexcept {
    // NOLINTEND(bugprone-easily-swappable-parameters)
    return guarded<SingleStepResult>([&] {
        auto contract = from_ffi_stage_contract(target.has_contract, target.contract, contract_strs,
                                                contract_aux);
        if (!contract) return execution_failed<SingleStepResult>(contract.error());

        const auto profile =
            from_ffi_profile_selection(target.profile_kind, target.auxiliary_offset);
        if (!profile) return execution_failed<SingleStepResult>(profile.error());

        const auto step_kind = from_ffi_step_kind(request.kind);
        if (!step_kind) return execution_failed<SingleStepResult>(step_kind.error());

        const auto top_lp = from_ffi_top_logprobs(request.has_top_logprobs, request.top_logprobs);
        if (!top_lp) return execution_failed<SingleStepResult>(top_lp.error());

        const auto resident = to_string_views(resident_tensor_names);
        const auto realized = to_string_views(realized_parameters);

        auto tables = convert_activation_tables(output_boundaries, output_frame_descs,
                                                resolved_parts, pending_optional_parts);
        if (!tables) return execution_failed<SingleStepResult>(tables.error());

        std::optional<skippy::ActivationBoundarySpec> in_boundary;
        std::optional<skippy::ActivationFrameDescriptor> in_desc;
        std::optional<skippy::ActivationInputValidationRequest> act_input;
        if (request.has_activation_input) {
            const auto& in_rec = request.activation_input;
            if (in_rec.has_boundary) {
                auto parsed = from_ffi_boundary(in_rec.boundary);
                if (!parsed) return execution_failed<SingleStepResult>(parsed.error());
                in_boundary = std::move(*parsed);
            }
            if (in_rec.has_input_desc) {
                auto parsed = from_ffi_frame_desc(in_rec.input_desc);
                if (!parsed) return execution_failed<SingleStepResult>(parsed.error());
                in_desc = std::move(*parsed);
            }
            act_input = skippy::ActivationInputValidationRequest{
                .boundary = in_boundary.has_value()
                                ? std::optional<std::reference_wrapper<
                                      const skippy::ActivationBoundarySpec>>{*in_boundary}
                                : std::nullopt,
                .is_source_stage = in_rec.is_source_stage,
                .stage_layer_start = in_rec.stage_layer_start,
                .expected_token_count = in_rec.expected_token_count,
                .expected_sequence_count = in_rec.expected_sequence_count,
                .input_desc = in_desc.has_value()
                                  ? std::optional<std::reference_wrapper<
                                        const skippy::ActivationFrameDescriptor>>{*in_desc}
                                  : std::nullopt,
                .input_payload =
                    input_payload.empty()
                        ? std::span<const std::uint8_t>{}
                        : std::span<const std::uint8_t>{input_payload.data(), input_payload.size()},
            };
        }

        std::optional<skippy::OutputFramePlanRequest> act_output;
        if (request.has_activation_output) {
            auto built = build_output_frame_plan(request.activation_output, *tables);
            if (!built) return execution_failed<SingleStepResult>(built.error());
            act_output = *built;
        }

        std::vector<Token> token_scratch;
        const std::span<const Token> token_span =
            tokens.empty() ? std::span<const Token>{} : as_tokens(tokens, token_scratch);
        const std::span<const std::int32_t> pos_span =
            positions.empty() ? std::span<const std::int32_t>{}
                              : std::span<const std::int32_t>{positions.data(), positions.size()};

        const skippy::llama::SingleStepExecutionContext exec_ctx{
            .model = model,
            .ctx = ctx,
            .sequence_id = skippy::SequenceId{target.sequence_id},
            .role = from_ffi_stage_role(target.role),
            .contract = contract->contract.has_value()
                            ? std::optional<std::reference_wrapper<
                                  const skippy::StageExecutionContract>>{*contract->contract}
                            : std::nullopt,
            .profile = *profile,
            .resident_tensor_names = resident,
            .realized_parameters = realized,
        };
        const skippy::llama::SingleStepExecutionRequest exec_req{
            .kind = *step_kind,
            .tokens = token_span,
            .positions = pos_span,
            .request_logits = request.request_logits,
            .want_predicted_token = request.want_predicted_token,
            .requested_mtp_draft_tokens = request.requested_mtp_draft_tokens,
            .top_logprobs = *top_lp,
            .record_signal = request.record_signal,
            .activation_input = act_input,
            .activation_output = act_output,
            .sampler = sampler != nullptr ? &sampler->get() : nullptr,
        };

        auto res = skippy::llama::execute_single_step(exec_ctx, exec_req, session_state.get(),
                                                      scratch.get());
        if (!res) return execution_failed<SingleStepResult>(res.error());

        const auto& plan = res->plan();
        SingleStepResult out{};
        out.status = ExecutionStatus::Ok;
        out.plan_error = StagePlanRejectCode::None;
        out.plan = SingleStepPlanRecord{
            .token_count = plan.token_count.count(),
            .input_source = to_ffi_input_source(plan.input_source),
            .phase_hint = to_ffi_phase_hint(plan.phase_hint),
            .request_logits = plan.request_logits,
            .sample_output_token = plan.sample_output_token,
            .emits_activation_frame = plan.emits_activation_frame,
            .mtp_draft_tokens = plan.mtp_draft_budget.tokens(),
            .has_output_frame = plan.output_frame.has_value(),
            .output_frame = plan.output_frame.has_value() ? to_ffi_frame_desc(*plan.output_frame)
                                                          : ActivationFrameDescRecord{},
        };
        if (const auto pred = res->predicted_token(); pred.has_value()) {
            out.has_predicted_token = true;
            out.predicted_token = std::to_underlying(*pred);
        }
        if (const auto& lp = res->logprobs(); lp.has_value()) {
            out.has_logprobs = true;
            out.logprobs = to_ffi_session_logprobs(*lp);
        }
        if (const auto sig = res->signal(); sig.has_value()) {
            out.has_signal = true;
            out.signal = to_ffi(*sig);
        }
        if (const auto& frame = res->output_frame(); frame.has_value()) {
            out.has_output_frame = true;
            out.output_frame = to_ffi_frame_desc(*frame);
        }
        if (!res->output_payload().empty()) {
            const auto payload = res->output_payload();
            out.output_payload.reserve(payload.size());
            std::ranges::transform(payload, std::back_inserter(out.output_payload),
                                   [](std::byte b) { return std::to_integer<std::uint8_t>(b); });
        }
        return out;
    });
}

LegacyBatchResult execute_legacy_decode_batch(const BorrowedLlamaModel* model,
                                              BorrowedLlamaContext* ctx,
                                              const LegacyBatchTargetRecord& target,
                                              rust::Slice<const BorrowedNativeBatchLane> lanes,
                                              NativeBatchScratchHandle& scratch) noexcept {
    return guarded<LegacyBatchResult>([&] {
        std::vector<skippy::llama::NativeBatchLane> native_lanes;
        native_lanes.reserve(lanes.size());
        for (const BorrowedNativeBatchLane& lane : lanes) {
            if (lane.session_state == nullptr || lane.sampler == nullptr) {
                return execution_failed<LegacyBatchResult>(
                    ExecutionStatus::InvalidArgument, StagePlanRejectCode::None,
                    "legacy decode batch lane requires non-null SessionState and ChatSampler");
            }
            const auto top_lp = from_ffi_top_logprobs(lane.has_top_logprobs, lane.top_logprobs);
            if (!top_lp) return execution_failed<LegacyBatchResult>(top_lp.error());
            native_lanes.push_back(skippy::llama::NativeBatchLane{
                .session_handle_id = lane.session_handle_id,
                .context_id = lane.context_id,
                .stage_model_id = lane.stage_model_id,
                .sequence_id = skippy::SequenceId{lane.sequence_id},
                .token_id = skippy::Token{lane.token_id},
                .top_logprobs = *top_lp,
                .record_signal = lane.record_signal,
                .session_state = &lane.session_state->get(),
                .sampler = &lane.sampler->get(),
            });
        }

        const skippy::llama::LegacyBatchExecutionTarget native_target{
            .model = model,
            .ctx = ctx,
            .role = from_ffi_stage_role(target.role),
            .expected_context_id = target.expected_context_id,
            .expected_stage_model_id = target.expected_stage_model_id,
            .sample_threads = skippy::llama::SampleThreadCap::from_raw(target.sample_threads),
        };
        auto res =
            skippy::llama::execute_legacy_decode_batch(native_target, native_lanes, scratch.get());
        if (!res) return execution_failed<LegacyBatchResult>(res.error());

        LegacyBatchResult out{};
        out.status = ExecutionStatus::Ok;
        out.plan_error = StagePlanRejectCode::None;
        out.results.reserve(res->size());
        std::ranges::transform(
            *res, std::back_inserter(out.results),
            [](const skippy::llama::LegacyBatchLaneResult& item) {
                return LegacyBatchLaneResultRecord{
                    .predicted_token = std::to_underlying(item.predicted_token),
                    .has_logprobs = item.logprobs.has_value(),
                    .logprobs = item.logprobs.has_value() ? to_ffi_session_logprobs(*item.logprobs)
                                                          : SessionTokenLogprobsRecord{},
                    .has_signal = item.signal.has_value(),
                    .signal = item.signal.has_value() ? to_ffi(*item.signal) : TokenSignalRecord{},
                };
            });
        return out;
    });
}

BatchIterationResultRecord
execute_batch_iteration(const BorrowedLlamaModel* model, BorrowedLlamaContext* ctx,
                        const BatchExecutionTargetRecord& target,
                        rust::Slice<const BorrowedNativeIterationItem> items,
                        rust::Slice<const ActivationBoundaryRecord> boundaries,
                        rust::Slice<const ActivationFrameDescRecord> frame_descs,
                        rust::Slice<const OutputFramePlanRecord> output_plans,
                        rust::Slice<const ActivationResolvedPartRecord> resolved_parts,
                        rust::Slice<const ActivationPartDescRecord> pending_optional_parts,
                        NativeBatchScratchHandle& scratch) noexcept {
    return guarded<BatchIterationResultRecord>([&] {
        auto tables = convert_activation_tables(boundaries, frame_descs, resolved_parts,
                                                pending_optional_parts);
        if (!tables) return execution_failed<BatchIterationResultRecord>(tables.error());

        std::optional<std::reference_wrapper<const skippy::ActivationBoundarySpec>> in_boundary;
        if (target.has_input_boundary) {
            if (target.input_boundary_index >= tables->boundaries.size()) {
                return execution_failed<BatchIterationResultRecord>(
                    ExecutionStatus::InvalidArgument, StagePlanRejectCode::None,
                    "batch target input boundary index is out of bounds");
            }
            in_boundary = tables->boundaries[target.input_boundary_index];
        }
        std::optional<std::reference_wrapper<const skippy::ActivationBoundarySpec>> out_boundary;
        if (target.has_output_boundary) {
            if (target.output_boundary_index >= tables->boundaries.size()) {
                return execution_failed<BatchIterationResultRecord>(
                    ExecutionStatus::InvalidArgument, StagePlanRejectCode::None,
                    "batch target output boundary index is out of bounds");
            }
            out_boundary = tables->boundaries[target.output_boundary_index];
        }

        std::vector<std::vector<Token>> token_scratches(items.size());
        std::vector<std::vector<Token>> readout_token_scratches(items.size());
        std::vector<skippy::llama::NativeIterationItem> native_items;
        native_items.reserve(items.size());

        for (const std::size_t idx : std::views::iota(std::size_t{0}, items.size())) {
            const BorrowedNativeIterationItem& item = items[idx];
            if (item.session_state == nullptr) {
                return execution_failed<BatchIterationResultRecord>(
                    ExecutionStatus::InvalidArgument, StagePlanRejectCode::None,
                    "batch iteration item requires a non-null SessionState");
            }

            const auto raw_tokens =
                span_from_raw_checked(item.tokens_ptr, item.tokens_len, "iteration tokens");
            if (!raw_tokens)
                return execution_failed<BatchIterationResultRecord>(raw_tokens.error());
            const std::span<const Token> token_span =
                raw_tokens->empty()
                    ? std::span<const Token>{}
                    : skippy::detail::tokens_from_native(*raw_tokens, token_scratches[idx]);

            const auto pos_span = span_from_raw_checked(item.positions_ptr, item.positions_len,
                                                        "iteration positions");
            if (!pos_span) return execution_failed<BatchIterationResultRecord>(pos_span.error());

            const auto payload_span = span_from_raw_checked(
                item.input_payload_ptr, item.input_payload_len, "iteration input payload");
            if (!payload_span) {
                return execution_failed<BatchIterationResultRecord>(payload_span.error());
            }

            const auto readout_scores = span_from_raw_checked(
                item.readout_scores_ptr, item.readout_scores_len, "iteration readout scores");
            if (!readout_scores) {
                return execution_failed<BatchIterationResultRecord>(readout_scores.error());
            }

            std::optional<skippy::CausalReadoutSpec> readout;
            if (item.has_readout) {
                const auto raw_readout_tokens = span_from_raw_checked(
                    item.readout_tokens_ptr, item.readout_tokens_len, "iteration readout tokens");
                if (!raw_readout_tokens) {
                    return execution_failed<BatchIterationResultRecord>(raw_readout_tokens.error());
                }
                const std::span<const Token> readout_tok_span =
                    raw_readout_tokens->empty()
                        ? std::span<const Token>{}
                        : skippy::detail::tokens_from_native(*raw_readout_tokens,
                                                             readout_token_scratches[idx]);
                readout = skippy::CausalReadoutSpec{
                    .token_ids = readout_tok_span,
                    .output_capacity = item.readout_output_capacity,
                };
            }

            const auto top_lp = from_ffi_top_logprobs(item.has_top_logprobs, item.top_logprobs);
            if (!top_lp) return execution_failed<BatchIterationResultRecord>(top_lp.error());

            std::optional<std::reference_wrapper<const skippy::ActivationFrameDescriptor>> in_desc;
            if (item.has_input_desc) {
                if (item.input_desc_index >= tables->frame_descs.size()) {
                    return execution_failed<BatchIterationResultRecord>(
                        ExecutionStatus::InvalidArgument, StagePlanRejectCode::None,
                        "iteration input descriptor index is out of bounds");
                }
                in_desc = tables->frame_descs[item.input_desc_index];
            }

            std::optional<skippy::OutputFramePlanRequest> out_plan;
            if (item.has_output_plan) {
                if (item.output_plan_index >= output_plans.size()) {
                    return execution_failed<BatchIterationResultRecord>(
                        ExecutionStatus::InvalidArgument, StagePlanRejectCode::None,
                        "iteration output plan index is out of bounds");
                }
                auto built = build_output_frame_plan(output_plans[item.output_plan_index], *tables);
                if (!built) return execution_failed<BatchIterationResultRecord>(built.error());
                out_plan = *built;
            }

            native_items.push_back(skippy::llama::NativeIterationItem{
                .session_handle_id = item.session_handle_id,
                .context_id = item.context_id,
                .stage_model_id = item.stage_model_id,
                .sequence_id = skippy::SequenceId{item.sequence_id},
                .tokens = token_span,
                .positions = *pos_span,
                .sample_last = item.sample_last,
                .readout = readout,
                .readout_scores = *readout_scores,
                .top_logprobs = *top_lp,
                .record_signal = item.record_signal,
                .input_desc = in_desc,
                .input_payload = *payload_span,
                .output_plan = out_plan,
                .session_state = &item.session_state->get(),
                .sampler = item.sampler != nullptr ? &item.sampler->get() : nullptr,
            });
        }

        const skippy::llama::BatchExecutionTarget native_target{
            .model = model,
            .ctx = ctx,
            .role = from_ffi_stage_role(target.role),
            .context_id = target.context_id,
            .stage_model_id = target.stage_model_id,
            .kv_unified = target.kv_unified,
            .sample_threads = skippy::llama::SampleThreadCap::from_raw(target.sample_threads),
            .input_boundary = in_boundary,
            .output_boundary = out_boundary,
        };
        auto res =
            skippy::llama::execute_batch_iteration(native_target, native_items, scratch.get());
        if (!res) return execution_failed<BatchIterationResultRecord>(res.error());

        const auto& plan = res->plan();
        BatchIterationPlanRecord plan_rec{};
        plan_rec.total_tokens = plan.total_tokens();
        plan_rec.token_offsets.reserve(plan.token_offsets().size());
        std::ranges::copy(plan.token_offsets(), std::back_inserter(plan_rec.token_offsets));
        plan_rec.flat_tokens.reserve(plan.flat_tokens().size());
        std::ranges::transform(plan.flat_tokens(), std::back_inserter(plan_rec.flat_tokens),
                               [](Token t) { return std::to_underlying(t); });
        plan_rec.flat_positions.reserve(plan.flat_positions().size());
        std::ranges::copy(plan.flat_positions(), std::back_inserter(plan_rec.flat_positions));
        plan_rec.flat_sequence_ids.reserve(plan.flat_sequence_ids().size());
        std::ranges::transform(plan.flat_sequence_ids(),
                               std::back_inserter(plan_rec.flat_sequence_ids),
                               [](skippy::SequenceId s) { return std::to_underlying(s); });
        plan_rec.flat_logits_flags.reserve(plan.flat_logits_flags().size());
        std::ranges::copy(plan.flat_logits_flags(), std::back_inserter(plan_rec.flat_logits_flags));
        plan_rec.sampled_request_indices.reserve(plan.sampled_request_indices().size());
        std::ranges::copy(plan.sampled_request_indices(),
                          std::back_inserter(plan_rec.sampled_request_indices));
        plan_rec.sampled_batch_rows.reserve(plan.sampled_batch_rows().size());
        std::ranges::copy(plan.sampled_batch_rows(),
                          std::back_inserter(plan_rec.sampled_batch_rows));
        plan_rec.readout_request_indices.reserve(plan.readout_request_indices().size());
        std::ranges::copy(plan.readout_request_indices(),
                          std::back_inserter(plan_rec.readout_request_indices));
        plan_rec.readout_batch_rows.reserve(plan.readout_batch_rows().size());
        std::ranges::copy(plan.readout_batch_rows(),
                          std::back_inserter(plan_rec.readout_batch_rows));
        plan_rec.retire_backend_sampling_indices.reserve(
            plan.retire_backend_sampling_indices().size());
        std::ranges::copy(plan.retire_backend_sampling_indices(),
                          std::back_inserter(plan_rec.retire_backend_sampling_indices));
        plan_rec.planned_outputs.reserve(plan.planned_outputs().size());
        std::ranges::transform(plan.planned_outputs(), std::back_inserter(plan_rec.planned_outputs),
                               to_ffi_frame_desc);
        plan_rec.frontier_parts.reserve(plan.frontier_parts().size());
        for (const skippy::BatchFrontierPartPlan& part : plan.frontier_parts()) {
            BatchFrontierPartPlanRecord part_rec{};
            std::ranges::copy(part.identity.as_bytes(), part_rec.identity.begin());
            part_rec.block_spec = to_ffi_block_spec(part.block_spec);
            // NOLINTNEXTLINE(skippy-no-throwing-accessor): strong-type value() is constexpr noexcept, not std::optional::value()
            part_rec.rank = part.rank.value();
            // NOLINTNEXTLINE(skippy-no-throwing-accessor): strong-type value() is constexpr noexcept, not std::optional::value()
            part_rec.token_axis = part.token_axis.value();
            part_rec.combined_dimensions = part.combined_dimensions;
            part_rec.byte_strides = part.byte_strides;
            part_rec.total_payload_bytes = part.total_payload_bytes;
            part_rec.copy_slices.reserve(part.copy_slices.size());
            std::ranges::transform(part.copy_slices, std::back_inserter(part_rec.copy_slices),
                                   [](const skippy::BatchFrontierCopySlice& s) {
                                       return BatchFrontierCopySliceRecord{
                                           .request_index = s.request_index,
                                           .source_offset_bytes = s.source_offset_bytes,
                                           .destination_offset_bytes = s.destination_offset_bytes,
                                           .copy_bytes = s.copy_bytes,
                                       };
                                   });
            part_rec.sequence_ids.reserve(part.sequence_ids.size());
            std::ranges::transform(part.sequence_ids, std::back_inserter(part_rec.sequence_ids),
                                   [](skippy::SequenceId s) { return std::to_underlying(s); });
            part_rec.sequence_offsets.reserve(part.sequence_offsets.size());
            std::ranges::copy(part.sequence_offsets, std::back_inserter(part_rec.sequence_offsets));
            part_rec.sequence_pos_starts.reserve(part.sequence_pos_starts.size());
            std::ranges::copy(part.sequence_pos_starts,
                              std::back_inserter(part_rec.sequence_pos_starts));
            plan_rec.frontier_parts.push_back(std::move(part_rec));
        }

        BatchIterationResultRecord out{};
        out.status = ExecutionStatus::Ok;
        out.plan_error = StagePlanRejectCode::None;
        out.plan = std::move(plan_rec);
        out.sampled_request_indices.reserve(res->sampled_request_indices().size());
        std::ranges::copy(res->sampled_request_indices(),
                          std::back_inserter(out.sampled_request_indices));
        out.predicted_tokens.reserve(res->predicted_tokens().size());
        std::ranges::transform(res->predicted_tokens(), std::back_inserter(out.predicted_tokens),
                               [](Token t) { return std::to_underlying(t); });
        out.sampled_outcomes.reserve(res->sampled_outcomes().size());
        std::ranges::transform(res->sampled_outcomes(), std::back_inserter(out.sampled_outcomes),
                               [](const skippy::llama::BatchSampledOutcome& item) {
                                   return BatchSampledOutcomeRecord{
                                       .request_index = item.request_index,
                                       .predicted_token = std::to_underlying(item.predicted_token),
                                       .is_eog = item.is_eog,
                                   };
                               });
        out.sampled_logprobs.reserve(res->sampled_logprobs().size());
        std::ranges::transform(res->sampled_logprobs(), std::back_inserter(out.sampled_logprobs),
                               [](const std::optional<skippy::TokenLogprobs>& lp) {
                                   return BatchIterationOptLogprobsRecord{
                                       .present = lp.has_value(),
                                       .entry = lp.has_value() ? to_ffi_session_logprobs(*lp)
                                                               : SessionTokenLogprobsRecord{},
                                   };
                               });
        out.signals.reserve(res->signals().size());
        std::ranges::transform(res->signals(), std::back_inserter(out.signals),
                               [](const std::optional<skippy::TokenSignal>& sig) {
                                   return BatchIterationOptSignalRecord{
                                       .present = sig.has_value(),
                                       .signal =
                                           sig.has_value() ? to_ffi(*sig) : TokenSignalRecord{},
                                   };
                               });
        out.output_payloads.reserve(res->output_payloads().size());
        for (const std::vector<std::byte>& payload : res->output_payloads()) {
            BatchIterationPayloadRecord entry{};
            entry.bytes.reserve(payload.size());
            std::ranges::transform(payload, std::back_inserter(entry.bytes),
                                   [](std::byte b) { return std::to_integer<std::uint8_t>(b); });
            out.output_payloads.push_back(std::move(entry));
        }
        return out;
    });
}

ExportSliceResult
copy_batched_export_tensor(const BorrowedGgmlTensor* source_tensor,
                           const BatchedExportSliceTargetRecord& target,
                           rust::Slice<std::uint8_t> destination_payload) noexcept {
    return guarded<ExportSliceResult>([&] {
        auto dest_part = from_ffi_part_desc(target.destination_part);
        if (!dest_part) return execution_failed<ExportSliceResult>(dest_part.error());

        const skippy::llama::BatchedExportSliceTarget native_target{
            .source_tensor = source_tensor,
            .destination_part = *dest_part,
            .batch_total_tokens = target.batch_total_tokens,
            .request_token_offset = target.request_token_offset,
            .request_token_count = target.request_token_count,
            .destination_payload = as_writable_bytes(destination_payload),
        };
        const auto res = skippy::llama::copy_batched_export_tensor(native_target);
        if (!res) return execution_failed<ExportSliceResult>(res.error());

        ExportSliceResult out{};
        out.status = ExecutionStatus::Ok;
        out.plan_error = StagePlanRejectCode::None;
        out.kind = to_ffi_transfer_kind(res->kind());
        out.ops.reserve(res->ops().size());
        std::ranges::transform(
            res->ops(), std::back_inserter(out.ops), [](const skippy::ExportSliceOp& op) {
                return ExportSliceOpRecord{
                    .source_offset_bytes = op.source_offset_bytes,
                    .destination_offset_bytes = op.destination_offset_bytes,
                    .row_bytes = op.row_bytes,
                    .row_count = op.row_count,
                    .source_row_stride_bytes = op.source_row_stride_bytes,
                    .destination_row_stride_bytes = op.destination_row_stride_bytes,
                };
            });
        return out;
    });
}

// NOLINTNEXTLINE(skippy-no-raw-pointer): borrowed non-owning llama_context validated inside read_context_activation_frame
ActivationFrameReadoutResult
read_context_activation_frame(BorrowedLlamaContext* ctx,
                              const ActivationFrameReadoutSpecRecord& spec) noexcept {
    return guarded<ActivationFrameReadoutResult>([&] {
        const auto frontier_id = skippy::ActivationIdentity::from_bytes(spec.frontier_identity);
        const skippy::llama::ActivationFrameReadoutSpec native_spec{
            .producer_stage_index = spec.producer_stage_index,
            .layer_range = skippy::LayerRange{.start = spec.layer_start, .end = spec.layer_end},
            .token_count = spec.token_count,
            .sequence_count = spec.sequence_count,
            .frontier_identity =
                frontier_id.has_value() ? *frontier_id : skippy::ActivationIdentity::zero(),
        };
        llama_activation_frame_desc native_desc{};
        std::vector<std::byte> payload;
        const auto read =
            skippy::llama::read_context_activation_frame(ctx, native_spec, native_desc, payload);
        if (!read) {
            return execution_failed<ActivationFrameReadoutResult>(read.error());
        }
        ActivationFrameReadoutResult out{};
        out.status = ExecutionStatus::Ok;
        out.plan_error = StagePlanRejectCode::None;
        if (native_desc.part_count > 0U) {
            const auto parsed = skippy::llama::from_native_activation_frame_desc(native_desc);
            if (!parsed) {
                return execution_failed<ActivationFrameReadoutResult>(parsed.error());
            }
            out.has_frame = true;
            out.desc = to_ffi_frame_desc(*parsed);
            out.payload.reserve(payload.size());
            std::ranges::transform(payload, std::back_inserter(out.payload),
                                   [](std::byte b) { return std::to_integer<std::uint8_t>(b); });
        }
        return out;
    });
}

namespace {

constexpr MtpErrorCode to_status(skippy::llama::MtpErrorCode code) noexcept {
    switch (code) {
    case skippy::llama::MtpErrorCode::InvalidArgument: return MtpErrorCode::InvalidArgument;
    case skippy::llama::MtpErrorCode::HiddenWidthMismatch: return MtpErrorCode::HiddenWidthMismatch;
    case skippy::llama::MtpErrorCode::HiddenStateUnavailable:
        return MtpErrorCode::HiddenStateUnavailable;
    case skippy::llama::MtpErrorCode::DecodeFailed: return MtpErrorCode::DecodeFailed;
    case skippy::llama::MtpErrorCode::SamplingFailed: return MtpErrorCode::SamplingFailed;
    case skippy::llama::MtpErrorCode::OutOfMemory: return MtpErrorCode::OutOfMemory;
    }
    return MtpErrorCode::InternalError;
}

template <typename Result>
Result mtp_native_failed(const skippy::llama::MtpFailure& failure) noexcept {
    Result result{};
    result.status = to_status(failure.code);
    result.error = failure.message.empty() ? rust::String{} : rust::String::lossy(failure.message);
    return result;
}

template <typename Result>
Result mtp_native_failed(MtpErrorCode code, std::string_view message) noexcept {
    Result result{};
    result.status = code;
    result.error =
        message.empty() ? rust::String{} : rust::String::lossy(message.data(), message.size());
    return result;
}

constexpr skippy::llama::MtpTargetHandles
from_ffi_mtp_handles(BorrowedMtpTargetHandles handles) noexcept {
    return skippy::llama::MtpTargetHandles{
        .target_ctx = handles.target_ctx,
        .mtp_ctx = handles.mtp_ctx,
        .sequence_id = skippy::SequenceId{handles.sequence_id},
        .is_terminal_stage = handles.is_terminal_stage,
    };
}

constexpr skippy::llama::MtpNextnMaskMode from_ffi_nextn_mask_mode(MtpNextnMaskMode mode) noexcept {
    switch (mode) {
    case MtpNextnMaskMode::Unmasked: return skippy::llama::MtpNextnMaskMode::Unmasked;
    case MtpNextnMaskMode::MaskedOnly: return skippy::llama::MtpNextnMaskMode::MaskedOnly;
    }
    return skippy::llama::MtpNextnMaskMode::Unmasked;
}

constexpr MtpRuntimeCapabilitiesRecord
to_ffi_mtp_capabilities(const skippy::MtpRuntimeCapabilities& caps) noexcept {
    return MtpRuntimeCapabilitiesRecord{
        .has_mtp_context = caps.has_mtp_context,
        .is_terminal_stage = caps.is_terminal_stage,
        .depth = caps.depth.count(),
        .is_inkling_arch = caps.is_inkling_arch,
        .ctx_other_matches_target = caps.ctx_other_matches_target,
        .has_target_hidden_width = caps.target_hidden_width.has_value(),
        .target_hidden_width =
            caps.target_hidden_width.has_value() ? caps.target_hidden_width->as_i32() : 0,
        .has_mtp_hidden_width = caps.mtp_hidden_width.has_value(),
        .mtp_hidden_width = caps.mtp_hidden_width.has_value() ? caps.mtp_hidden_width->as_i32() : 0,
        .has_target_input_width = caps.target_input_width.has_value(),
        .target_input_width =
            caps.target_input_width.has_value() ? caps.target_input_width->as_i32() : 0,
    };
}

MtpDraftProposalRecord to_ffi_mtp_proposal(const skippy::MtpDraftProposal& proposal) noexcept {
    MtpDraftProposalRecord rec{
        .version = proposal.version(),
        .available = proposal.available(),
        .token_count = proposal.token_count(),
        .token_ids = {},
        .proposal_compute_us = proposal.proposal_compute_us(),
    };
    const std::span<const Token> tokens = proposal.tokens();
    std::ranges::transform(tokens, rec.token_ids.begin(),
                           [](Token token) { return std::to_underlying(token); });
    return rec;
}

std::expected<llama_activation_frame_desc, skippy::llama::StateFailure>
to_c_activation_desc(const skippy::ActivationFrameDescriptor& frame) {
    auto converted = skippy::llama::to_native_activation_frame_desc(frame);
    if (!converted) {
        return std::unexpected(skippy::llama::StateFailure{
            .code = skippy::llama::StateErrorCode::InvalidArgument,
            .message = std::move(converted).error().message,
        });
    }
    return *converted;
}

std::expected<ActivationFrameDescRecord, skippy::llama::StateFailure>
from_c_activation_desc(const llama_activation_frame_desc& raw) {
    if (raw.part_count == 0 || raw.part_count > LLAMA_ACTIVATION_MAX_PARTS) {
        return std::unexpected(skippy::llama::StateFailure{
            .code = skippy::llama::StateErrorCode::RuntimeError,
            .message = "invalid activation output descriptor part count",
        });
    }
    auto parsed = skippy::llama::from_native_activation_frame_desc(raw);
    if (!parsed) {
        return std::unexpected(skippy::llama::StateFailure{
            .code = skippy::llama::StateErrorCode::RuntimeError,
            .message = std::move(parsed).error().message,
        });
    }
    return to_ffi_frame_desc(*parsed);
}

} // namespace

// --- VerifyWindow & MTP Native (!SKIPPY_SYS_CORE_ONLY) ---

struct VerifyWindowHostHandle::Impl {
    skippy::llama::VerifyWindowHostState host;
};

VerifyWindowHostHandle::VerifyWindowHostHandle() : impl_(std::make_unique<Impl>()) {}
VerifyWindowHostHandle::~VerifyWindowHostHandle() = default;

// NOLINTNEXTLINE(skippy-bridge-barrier): delegates to noexcept host reset; cannot throw
void VerifyWindowHostHandle::reset() noexcept {
    if (impl_) impl_->host.reset();
}

// NOLINTNEXTLINE(skippy-bridge-barrier): delegates to noexcept tracker query; cannot throw
bool VerifyWindowHostHandle::has_inplace_window() const noexcept {
    return impl_ && impl_->host.tracker().has_inplace_window();
}

MtpNativeOpResult VerifyWindowHostHandle::clear_mtp_state(BorrowedMtpTargetHandles handles,
                                                          std::int32_t session_pos) noexcept {
    return guarded<MtpNativeOpResult>([&] {
        const auto pos = skippy::SessionPosition::make(session_pos);
        if (!pos) {
            return mtp_native_failed<MtpNativeOpResult>(
                MtpErrorCode::InvalidArgument, "MTP clear session_pos must be non-negative");
        }
        const auto native_handles = from_ffi_mtp_handles(handles);
        auto& mtp_state = impl_->host.mtp_state();
        if (mtp_state.has_value()) {
            skippy::llama::clear_mtp_state(native_handles, *pos, *mtp_state);
        } else {
            skippy::llama::clear_mtp_context_sequence(native_handles);
        }
        return MtpNativeOpResult{.status = MtpErrorCode::Ok, .error = {}};
    });
}

MtpNativeOpResult VerifyWindowHostHandle::sync_mtp_target_inputs(
    BorrowedMtpTargetHandles handles, MtpSyncInputSpecRecord input_spec,
    rust::Slice<const std::int32_t> token_ids, rust::Slice<const float> input_embeddings) noexcept {
    return guarded<MtpNativeOpResult>([&] {
        const auto native_handles = from_ffi_mtp_handles(handles);
        if (native_handles.mtp_ctx == nullptr || !native_handles.is_terminal_stage) {
            return MtpNativeOpResult{.status = MtpErrorCode::Ok, .error = {}};
        }
        const auto token_start = skippy::SessionPosition::make(input_spec.token_start);
        if (!token_start) {
            return mtp_native_failed<MtpNativeOpResult>(
                MtpErrorCode::InvalidArgument, "MTP sync token_start must be non-negative");
        }
        auto& host = impl_->host;
        if (!host.mtp_state().has_value()) {
            const auto caps = skippy::llama::inspect_mtp_capabilities(native_handles);
            if (!caps) return mtp_native_failed<MtpNativeOpResult>(caps.error());
            if (!caps->target_hidden_width.has_value()) {
                return MtpNativeOpResult{.status = MtpErrorCode::Ok, .error = {}};
            }
            auto state = skippy::MtpPrefixState::make(*caps->target_hidden_width, *token_start);
            if (!state)
                return mtp_native_failed<MtpNativeOpResult>(MtpErrorCode::InvalidArgument,
                                                            "failed to allocate MTP prefix state");
            host.mtp_state() = std::move(*state);
        }
        std::vector<Token> token_scratch;
        const std::span<const Token> tok_span =
            token_ids.empty() ? std::span<const Token>{} : as_tokens(token_ids, token_scratch);
        const std::span<const float> emb_span =
            input_embeddings.empty()
                ? std::span<const float>{}
                : std::span<const float>{input_embeddings.data(), input_embeddings.size()};
        const auto res =
            skippy::llama::sync_target_inputs(native_handles,
                                              skippy::llama::MtpSyncInput{
                                                  .token_ids = tok_span,
                                                  .input_embeddings = emb_span,
                                                  .token_count = input_spec.token_count,
                                                  .token_start = *token_start,
                                                  .target_row_offset = input_spec.target_row_offset,
                                              },
                                              *host.mtp_state(), host.mtp_scratch());
        if (!res) return mtp_native_failed<MtpNativeOpResult>(res.error());
        return MtpNativeOpResult{.status = MtpErrorCode::Ok, .error = {}};
    });
}

MtpNativeDraftResult
VerifyWindowHostHandle::propose_mtp_next_draft(BorrowedMtpTargetHandles handles,
                                               MtpProposeRequestRecord request) noexcept {
    return guarded<MtpNativeDraftResult>([&] {
        const auto native_handles = from_ffi_mtp_handles(handles);
        auto& host = impl_->host;
        if (native_handles.mtp_ctx == nullptr || !native_handles.is_terminal_stage ||
            !host.mtp_state().has_value()) {
            return MtpNativeDraftResult{
                .status = MtpErrorCode::Ok,
                .proposal = to_ffi_mtp_proposal(skippy::MtpDraftProposal::unavailable()),
                .error = {},
            };
        }
        const auto session_pos = skippy::SessionPosition::make(request.session_pos);
        if (!session_pos) {
            return mtp_native_failed<MtpNativeDraftResult>(
                MtpErrorCode::InvalidArgument, "MTP propose session_pos must be non-negative");
        }
        const auto res = skippy::llama::propose_next_draft(
            native_handles,
            skippy::llama::MtpProposeRequest{
                .predicted_token = skippy::Token{request.predicted_token},
                .max_draft_tokens = request.max_draft_tokens,
                .session_pos = *session_pos,
            },
            *host.mtp_state(), host.mtp_scratch());
        if (!res) return mtp_native_failed<MtpNativeDraftResult>(res.error());
        return MtpNativeDraftResult{
            .status = MtpErrorCode::Ok,
            .proposal = to_ffi_mtp_proposal(*res),
            .error = {},
        };
    });
}

VerifyWindowHostResult new_verify_window_host() noexcept {
    return guarded<VerifyWindowHostResult>([] {
        return VerifyWindowHostResult{
            .status = StateStatus::Ok,
            .host = std::make_unique<VerifyWindowHostHandle>(),
            .error = {},
        };
    });
}

BorrowedStateOpResult
Bridge::staged_settle_verify_before_decode(StagedSession& session, VerifyWindowHostHandle& host,
                                           const SessionStateHandle& session_state) noexcept {
    return guarded<BorrowedStateOpResult>([&] {
        const auto res = skippy::llama::settle_verify_before_decode(session.get(), host.impl().host,
                                                                    session_state.get());
        if (!res) return state_failed<BorrowedStateOpResult>(res.error());
        return BorrowedStateOpResult{.status = StateStatus::Ok, .error = {}};
    });
}

BorrowedStateOpResult Bridge::staged_verify_tokens(
    StagedSession& session, VerifyWindowHostHandle& host, SessionStateHandle& session_state,
    rust::Slice<const std::int32_t> tokens, rust::Vec<std::int32_t>& predicted_out) noexcept {
    return guarded<BorrowedStateOpResult>([&] {
        std::vector<Token> token_scratch;
        const std::span<const Token> token_span =
            tokens.empty() ? std::span<const Token>{} : as_tokens(tokens, token_scratch);
        const auto res = skippy::llama::verify_tokens(session.get(), host.impl().host,
                                                      session_state.get(), token_span);
        if (!res) return state_failed<BorrowedStateOpResult>(res.error());
        predicted_out.clear();
        predicted_out.reserve(res->size());
        std::ranges::transform(*res, std::back_inserter(predicted_out),
                               [](Token tok) { return std::to_underlying(tok); });
        return BorrowedStateOpResult{.status = StateStatus::Ok, .error = {}};
    });
}

// NOLINTNEXTLINE(skippy-no-raw-pointer): optional non-owning ChatSamplerHandle borrowed for one call
VerifyFrameResult Bridge::staged_verify_tokens_frame_sampled(
    StagedSession& session, VerifyWindowHostHandle& host, SessionStateHandle& session_state,
    ChatSamplerHandle* sampler, rust::Slice<const std::int32_t> tokens,
    const VerifyFrameRequestRecord& request, rust::Slice<const std::uint8_t> input_payload,
    rust::Vec<std::int32_t>& predicted_out, rust::Vec<std::uint8_t>& output_payload_out) noexcept {
    return guarded<VerifyFrameResult>([&] {
        std::optional<llama_activation_frame_desc> c_input_desc;
        if (request.has_input_desc) {
            const auto parsed = from_ffi_frame_desc(request.input_desc);
            if (!parsed) {
                return state_failed<VerifyFrameResult>(
                    skippy::llama::StateErrorCode::InvalidArgument, parsed.error().message);
            }
            const auto converted = to_c_activation_desc(*parsed);
            if (!converted) return state_failed<VerifyFrameResult>(converted.error());
            c_input_desc = *converted;
        }
        const auto frontier_id =
            skippy::ActivationIdentity::from_bytes(request.output_frontier_identity);
        const auto top_lp = from_ffi_top_logprobs(request.has_top_logprobs, request.top_logprobs);
        if (!top_lp) {
            return state_failed<VerifyFrameResult>(skippy::llama::StateErrorCode::InvalidArgument,
                                                   top_lp.error().message);
        }

        std::vector<Token> token_scratch;
        const std::span<const Token> token_span =
            tokens.empty() ? std::span<const Token>{} : as_tokens(tokens, token_scratch);
        const skippy::llama::VerifyFrameRequest native_req{
            .tokens = token_span,
            .sampler = sampler != nullptr ? &sampler->get() : nullptr,
            .input_desc = c_input_desc ? &*c_input_desc : nullptr,
            .input_payload = as_const_bytes(input_payload),
            .emit_activation_frame = request.emit_activation_frame,
            .is_terminal_stage = request.is_terminal_stage,
            .max_draft_tokens = request.max_draft_tokens,
            .stage_range = skippy::LayerRange{.start = request.stage_layer_start,
                                              .end = request.stage_layer_end},
            .producer_stage_index = request.producer_stage_index,
            .output_frontier_identity =
                frontier_id.has_value() ? *frontier_id : skippy::ActivationIdentity::zero(),
            .top_logprobs = *top_lp,
            .record_signal = request.record_signal,
        };
        const auto res = skippy::llama::verify_tokens_frame_sampled(
            session.get(), host.impl().host, session_state.get(), native_req);
        if (!res) return state_failed<VerifyFrameResult>(res.error());

        VerifyFrameResult out{};
        out.status = StateStatus::Ok;
        if (res->output_desc.part_count > 0U && res->output_desc.version != 0U) {
            auto ffi_desc = from_c_activation_desc(res->output_desc);
            if (!ffi_desc) return state_failed<VerifyFrameResult>(ffi_desc.error());
            out.has_output_desc = true;
            out.output_desc = std::move(*ffi_desc);
        }
        out.mtp_draft = to_ffi_mtp_proposal(res->mtp_draft);
        out.sampled_logprobs.reserve(res->sampled_logprobs.size());
        std::ranges::transform(
            res->sampled_logprobs, std::back_inserter(out.sampled_logprobs),
            [](const skippy::TokenLogprobs& lp) { return to_ffi_session_logprobs(lp); });
        if (res->last_signal.has_value()) {
            out.has_last_signal = true;
            out.last_signal = to_ffi(*res->last_signal);
        }

        predicted_out.clear();
        predicted_out.reserve(res->predicted_tokens.size());
        std::ranges::transform(res->predicted_tokens, std::back_inserter(predicted_out),
                               [](Token tok) { return std::to_underlying(tok); });
        output_payload_out.clear();
        output_payload_out.reserve(res->output_payload.size());
        std::ranges::transform(res->output_payload, std::back_inserter(output_payload_out),
                               [](std::byte byte) { return std::to_integer<std::uint8_t>(byte); });
        return out;
    });
}

// NOLINTNEXTLINE(skippy-no-raw-pointer): optional non-owning ChatSamplerHandle borrowed for one call
BorrowedStateOpResult Bridge::staged_trim_session(StagedSession& session,
                                                  VerifyWindowHostHandle& host,
                                                  SessionStateHandle& session_state,
                                                  ChatSamplerHandle* sampler,
                                                  std::int32_t target) noexcept {
    return guarded<BorrowedStateOpResult>([&] {
        const auto pos = skippy::SessionPosition::make(target);
        if (!pos) {
            return state_failed<BorrowedStateOpResult>(
                skippy::llama::StateErrorCode::InvalidArgument,
                "session trim target must be non-negative");
        }
        const auto res = skippy::llama::trim_session(
            session.get(), host.impl().host, session_state.get(), *pos,
            sampler != nullptr ? std::optional{std::ref(sampler->get())} : std::nullopt);
        if (!res) return state_failed<BorrowedStateOpResult>(res.error());
        return BorrowedStateOpResult{.status = StateStatus::Ok, .error = {}};
    });
}

BorrowedStateOpResult
Bridge::staged_retire_verify_checkpoint(StagedSession& session, VerifyWindowHostHandle& host,
                                        VerifyRetireSpecRecord spec) noexcept {
    return guarded<BorrowedStateOpResult>([&] {
        const auto res =
            skippy::llama::retire_verify_checkpoint(session.get(), host.impl().host,
                                                    skippy::llama::VerifyRetireSpec{
                                                        .token_start = spec.token_start,
                                                        .token_count = spec.token_count,
                                                    });
        if (!res) return state_failed<BorrowedStateOpResult>(res.error());
        return BorrowedStateOpResult{.status = StateStatus::Ok, .error = {}};
    });
}

StagedVerifyRollbackCountsResult
Bridge::staged_verify_rollback_counts(const StagedSession& session,
                                      const VerifyWindowHostHandle& host) const noexcept {
    return guarded<StagedVerifyRollbackCountsResult>([&] {
        const auto res = skippy::llama::verify_rollback_counts(session.get(), host.impl().host);
        if (!res) return state_failed<StagedVerifyRollbackCountsResult>(res.error());
        return StagedVerifyRollbackCountsResult{
            .status = StateStatus::Ok,
            .counts =
                SessionVerifyRollbackCounts{
                    .in_place = res->in_place,
                    .checkpointed = res->checkpointed,
                },
            .error = {},
        };
    });
}

// NOLINTNEXTLINE(skippy-no-raw-pointer): borrowed llama_context validated at native verify boundary
BorrowedStateOpResult borrowed_trim_sequence(BorrowedLlamaContext* ctx,
                                             BorrowedTrimSequenceSpecRecord spec) noexcept {
    return guarded<BorrowedStateOpResult>([&] {
        const auto res = skippy::llama::borrowed_trim_sequence(ctx, skippy::SequenceId{spec.seq_id},
                                                               spec.pos_start);
        if (!res) return state_failed<BorrowedStateOpResult>(res.error());
        return BorrowedStateOpResult{.status = StateStatus::Ok, .error = {}};
    });
}

namespace {

ActivationPartDescRecord to_ffi_c_part_desc(const llama_activation_part_desc& raw) noexcept {
    std::array<std::uint8_t, 32> id{};
    std::ranges::copy(raw.identity, id.begin());
    const auto gt = static_cast<ggml_type>(raw.ggml_type);
    const std::uint64_t block_size = skippy::narrow<std::uint64_t>(ggml_blck_size(gt)).value_or(0U);
    const std::uint64_t type_bytes = skippy::narrow<std::uint64_t>(ggml_type_size(gt)).value_or(0U);
    std::array<std::int64_t, 4> dims{};
    std::ranges::copy(raw.dimensions, dims.begin());
    std::array<std::uint64_t, 4> strides{};
    std::ranges::copy(raw.byte_strides, strides.begin());
    constexpr std::uint32_t kOptionalPartFlag = 1U;
    return ActivationPartDescRecord{
        .identity = id,
        .block_spec =
            ActivationBlockSpecRecord{
                .ggml_type_id = raw.ggml_type,
                .block_size = block_size,
                .type_bytes = type_bytes,
            },
        .rank = raw.rank,
        .token_axis = raw.token_axis,
        .optional = (raw.flags & kOptionalPartFlag) != 0U,
        .dimensions = dims,
        .byte_strides = strides,
        .payload_offset = raw.payload_offset,
        .payload_bytes = raw.payload_bytes,
    };
}

ActivationBoundaryDescRecord to_ffi_boundary_desc(const llama_activation_boundary_desc& raw) {
    std::array<std::uint8_t, 32> frontier{};
    std::ranges::copy(raw.frontier_identity, frontier.begin());
    const std::size_t count = std::min<std::size_t>(raw.part_count, LLAMA_ACTIVATION_MAX_PARTS);
    rust::Vec<ActivationPartDescRecord> parts;
    parts.reserve(count);
    std::ranges::transform(
        std::span<const llama_activation_part_desc>{raw.parts, count}, std::back_inserter(parts),
        [](const llama_activation_part_desc& part) { return to_ffi_c_part_desc(part); });
    return ActivationBoundaryDescRecord{
        .version = raw.version,
        .frontier_identity = frontier,
        .parts = std::move(parts),
    };
}

} // namespace

// NOLINTNEXTLINE(skippy-bridge-barrier): nothrow C-ABI value getter; nothing can throw across it
SkippyAbiVersionRecord staged_abi_version() noexcept {
    const struct llama_skippy_abi_version ver = skippy::llama::staged_abi_version();
    return SkippyAbiVersionRecord{
        .major = ver.major,
        .minor = ver.minor,
        .patch = ver.patch,
    };
}

// NOLINTNEXTLINE(skippy-bridge-barrier): nothrow C-ABI scalar getter; nothing can throw across it
std::uint64_t staged_abi_fingerprint() noexcept { return skippy::llama::staged_abi_fingerprint(); }

ChatParseJsonResult parse_chat_response_json(rust::Str generated_text, rust::Str metadata_json,
                                             bool is_partial) noexcept {
    return guarded_message<ChatParseJsonResult>("parse_chat_response_json", [&]() {
        const auto res = skippy::llama::StagedModel::parse_chat_response_json(
            as_view(generated_text), as_view(metadata_json), is_partial);
        if (!res) {
            return ChatParseJsonResult{
                .ok = false,
                .status = res.error().status,
                .message_json = {},
                .error = rust::String::lossy(res.error().message),
            };
        }
        return ChatParseJsonResult{
            .ok = true,
            .status = 0,
            .message_json = rust::String::lossy(*res),
            .error = {},
        };
    });
}

StagedBoundaryResult staged_model_input_activation_boundary(const StagedModel& model) noexcept {
    return guarded_message<StagedBoundaryResult>("staged_model_input_activation_boundary", [&]() {
        const auto boundary = model.get().input_activation_boundary();
        if (!boundary) {
            return StagedBoundaryResult{
                .ok = true,
                .has_boundary = false,
                .error = {},
                .boundary = {},
            };
        }
        return StagedBoundaryResult{
            .ok = true,
            .has_boundary = true,
            .error = {},
            .boundary = to_ffi_boundary_desc(*boundary),
        };
    });
}

StagedBoundaryResult staged_model_output_activation_boundary(const StagedModel& model) noexcept {
    return guarded_message<StagedBoundaryResult>("staged_model_output_activation_boundary", [&]() {
        const auto boundary = model.get().output_activation_boundary();
        if (!boundary) {
            return StagedBoundaryResult{
                .ok = true,
                .has_boundary = false,
                .error = {},
                .boundary = {},
            };
        }
        return StagedBoundaryResult{
            .ok = true,
            .has_boundary = true,
            .error = {},
            .boundary = to_ffi_boundary_desc(*boundary),
        };
    });
}

ChatTemplateJsonResult
staged_model_apply_chat_template_json(const StagedModel& model,
                                      const ChatTemplateJsonRequestRecord& request) noexcept {
    return guarded_message<ChatTemplateJsonResult>("staged_model_apply_chat_template_json", [&]() {
        const skippy::llama::ChatTemplateJsonRequest native_req{
            .messages_json = as_view(request.messages_json),
            .tools_json = request.has_tools_json
                              ? std::optional<std::string_view>{as_view(request.tools_json)}
                              : std::nullopt,
            .tool_choice_json =
                request.has_tool_choice_json
                    ? std::optional<std::string_view>{as_view(request.tool_choice_json)}
                    : std::nullopt,
            .add_assistant = request.add_assistant,
            .enable_thinking = request.has_enable_thinking
                                   ? std::optional<bool>{request.enable_thinking}
                                   : std::nullopt,
            .parallel_tool_calls = request.parallel_tool_calls,
            .reasoning_format_name =
                request.has_reasoning_format_name
                    ? std::optional<std::string_view>{as_view(request.reasoning_format_name)}
                    : std::nullopt,
            .chat_template_kwargs_json =
                request.has_chat_template_kwargs_json
                    ? std::optional<std::string_view>{as_view(request.chat_template_kwargs_json)}
                    : std::nullopt,
            .chat_template = request.has_chat_template
                                 ? std::optional<std::string_view>{as_view(request.chat_template)}
                                 : std::nullopt,
            .use_jinja = request.use_jinja,
            .grammar = request.has_grammar
                           ? std::optional<std::string_view>{as_view(request.grammar)}
                           : std::nullopt,
            .json_schema = request.has_json_schema
                               ? std::optional<std::string_view>{as_view(request.json_schema)}
                               : std::nullopt,
            .skip_chat_parsing = request.skip_chat_parsing,
        };
        const auto res = model.get().apply_chat_template_json(native_req);
        if (!res) {
            return ChatTemplateJsonResult{
                .ok = false,
                .status = res.error().status,
                .prompt = {},
                .metadata_json = {},
                .error = rust::String::lossy(res.error().message),
            };
        }
        return ChatTemplateJsonResult{
            .ok = true,
            .status = 0,
            .prompt = rust::String::lossy(res->prompt),
            .metadata_json = rust::String::lossy(res->metadata_json),
            .error = {},
        };
    });
}

// NOLINTNEXTLINE(skippy-bridge-barrier): nothrow non-owning handle accessor; cannot throw
const BorrowedLlamaModel* staged_model_llama_model(const StagedModel& model) noexcept {
    return model.get().llama_model();
}

// NOLINTNEXTLINE(skippy-bridge-barrier): nothrow non-owning handle accessor; cannot throw
BorrowedLlamaContext* staged_model_llama_context(const StagedModel& model) noexcept {
    return model.get().llama_context();
}

StagedModelStateFlagsResult staged_model_state_flags(const StagedModel& model) noexcept {
    const auto flags = model.get().model_state_flags();
    if (!flags.has_value()) {
        return StagedModelStateFlagsResult{
            .present = false, .is_recurrent = false, .is_hybrid = false, .is_diffusion = false};
    }
    return StagedModelStateFlagsResult{
        .present = true,
        .is_recurrent = flags->is_recurrent,
        .is_hybrid = flags->is_hybrid,
        .is_diffusion = flags->is_diffusion,
    };
}

StagedMetaValResult staged_model_meta_val_str(const StagedModel& model, rust::Str key) noexcept {
    try {
        const auto val = model.get().meta_val_str(as_view(key));
        if (!val.has_value()) {
            return StagedMetaValResult{.found = false, .value = {}};
        }
        return StagedMetaValResult{.found = true, .value = rust::String::lossy(*val)};
    } catch (...) {
        return StagedMetaValResult{.found = false, .value = {}};
    }
}

// NOLINTNEXTLINE(skippy-bridge-barrier): nothrow accessor; cannot throw
std::int32_t staged_session_position(const StagedSession& session) noexcept {
    return session.get().position();
}

StagedOpResult staged_session_set_position(StagedSession& session, std::int32_t n_past) noexcept {
    return guarded_message<StagedOpResult>("staged_session_set_position", [&]() {
        const auto res = session.get().set_position(n_past);
        if (!res) {
            return StagedOpResult{
                .ok = false,
                .status = res.error().status,
                .error = rust::String::lossy(res.error().message),
            };
        }
        return StagedOpResult{.ok = true, .status = 0, .error = {}};
    });
}

// NOLINTNEXTLINE(skippy-bridge-barrier): nothrow accessor; cannot throw
std::int32_t staged_session_sequence_id(const StagedSession& session) noexcept {
    return session.get().sequence_id();
}

StagedOpResult staged_session_begin_external_decode(StagedSession& session) noexcept {
    return guarded_message<StagedOpResult>("staged_session_begin_external_decode", [&]() {
        const auto res = session.get().begin_external_decode();
        if (!res) {
            return StagedOpResult{
                .ok = false,
                .status = res.error().status,
                .error = rust::String::lossy(res.error().message),
            };
        }
        return StagedOpResult{.ok = true, .status = 0, .error = {}};
    });
}

StagedOpResult staged_session_end_external_decode(StagedSession& session) noexcept {
    return guarded_message<StagedOpResult>("staged_session_end_external_decode", [&]() {
        const auto res = session.get().end_external_decode();
        if (!res) {
            return StagedOpResult{
                .ok = false,
                .status = res.error().status,
                .error = rust::String::lossy(res.error().message),
            };
        }
        return StagedOpResult{.ok = true, .status = 0, .error = {}};
    });
}

StagedOpResult
staged_session_restore_token_history(StagedSession& session,
                                     rust::Slice<const std::int32_t> tokens) noexcept {
    return guarded_message<StagedOpResult>("staged_session_restore_token_history", [&]() {
        const auto res = session.get().restore_token_history(
            std::span<const llama_token>{tokens.data(), tokens.size()});
        if (!res) {
            return StagedOpResult{
                .ok = false,
                .status = res.error().status,
                .error = rust::String::lossy(res.error().message),
            };
        }
        return StagedOpResult{.ok = true, .status = 0, .error = {}};
    });
}

StagedOpResult staged_session_reset(StagedSession& session) noexcept {
    return guarded_message<StagedOpResult>("staged_session_reset", [&]() {
        const auto res = session.get().reset();
        if (!res) {
            return StagedOpResult{
                .ok = false,
                .status = res.error().status,
                .error = rust::String::lossy(res.error().message),
            };
        }
        return StagedOpResult{.ok = true, .status = 0, .error = {}};
    });
}

// NOLINTNEXTLINE(skippy-bridge-barrier): nothrow non-owning handle accessor; cannot throw
BorrowedLlamaContext* staged_session_llama_context(const StagedSession& session) noexcept {
    return session.get().llama_context();
}

struct MtpScratchHandle::Impl {
    skippy::llama::MtpScratch scratch;
};

MtpScratchHandle::MtpScratchHandle() : impl_(std::make_unique<Impl>()) {}
MtpScratchHandle::~MtpScratchHandle() = default;

// NOLINTNEXTLINE(skippy-bridge-barrier): delegates to noexcept scratch reset; cannot throw
void MtpScratchHandle::clear() noexcept {
    if (impl_) impl_->scratch.clear();
}

MtpScratchCreateResult new_mtp_scratch() noexcept {
    return guarded<MtpScratchCreateResult>([] {
        return MtpScratchCreateResult{
            .status = MtpErrorCode::Ok,
            .scratch = std::make_unique<MtpScratchHandle>(),
            .error = {},
        };
    });
}

MtpCapabilitiesResult inspect_mtp_capabilities(BorrowedMtpTargetHandles handles) noexcept {
    return guarded<MtpCapabilitiesResult>([&] {
        const auto res = skippy::llama::inspect_mtp_capabilities(from_ffi_mtp_handles(handles));
        if (!res) return mtp_native_failed<MtpCapabilitiesResult>(res.error());
        return MtpCapabilitiesResult{
            .status = MtpErrorCode::Ok,
            .capabilities = to_ffi_mtp_capabilities(*res),
            .error = {},
        };
    });
}

// NOLINTNEXTLINE(skippy-no-raw-pointer): borrowed llama_context validated inside skippy::llama::configure_nextn_embeddings
MtpNativeOpResult configure_nextn_embeddings(BorrowedLlamaContext* ctx, bool enabled,
                                             MtpNextnMaskMode mask_mode) noexcept {
    return guarded<MtpNativeOpResult>([&] {
        const auto res = skippy::llama::configure_nextn_embeddings(
            ctx, enabled, from_ffi_nextn_mask_mode(mask_mode));
        if (!res) return mtp_native_failed<MtpNativeOpResult>(res.error());
        return MtpNativeOpResult{.status = MtpErrorCode::Ok, .error = {}};
    });
}

MtpNativeBoolResult
configure_nextn_device_transfer(BorrowedMtpDeviceTransferConfig config) noexcept {
    return guarded<MtpNativeBoolResult>([&] {
        const auto res =
            skippy::llama::configure_nextn_device_transfer(skippy::llama::MtpDeviceTransferConfig{
                .target_ctx = config.target_ctx,
                .mtp_ctx = config.mtp_ctx,
                .enabled = config.enabled,
            });
        if (!res) return mtp_native_failed<MtpNativeBoolResult>(res.error());
        return MtpNativeBoolResult{.status = MtpErrorCode::Ok, .value = *res, .error = {}};
    });
}

// NOLINTNEXTLINE(skippy-no-raw-pointer): borrowed llama_context validated inside skippy::llama::read_nextn_embeddings_rows
MtpNativeOpResult read_nextn_embeddings_rows(BorrowedLlamaContext* ctx,
                                             MtpNextnRowSliceRecord slice,
                                             rust::Slice<float> out) noexcept {
    return guarded<MtpNativeOpResult>([&] {
        const std::span<float> dst =
            out.empty() ? std::span<float>{} : std::span<float>{out.data(), out.size()};
        const auto res = skippy::llama::read_nextn_embeddings_rows(
            ctx, skippy::llama::MtpNextnRowSlice{.row0 = slice.row0, .n_rows = slice.n_rows}, dst);
        if (!res) return mtp_native_failed<MtpNativeOpResult>(res.error());
        return MtpNativeOpResult{.status = MtpErrorCode::Ok, .error = {}};
    });
}

// NOLINTNEXTLINE(skippy-no-raw-pointer): borrowed llama_context validated inside skippy::llama::write_nextn_embeddings_rows
MtpNativeOpResult write_nextn_embeddings_rows(BorrowedLlamaContext* ctx,
                                              MtpNextnRowSliceRecord slice,
                                              rust::Slice<const float> data) noexcept {
    return guarded<MtpNativeOpResult>([&] {
        const std::span<const float> src = data.empty()
                                               ? std::span<const float>{}
                                               : std::span<const float>{data.data(), data.size()};
        const auto res = skippy::llama::write_nextn_embeddings_rows(
            ctx, skippy::llama::MtpNextnRowSlice{.row0 = slice.row0, .n_rows = slice.n_rows}, src);
        if (!res) return mtp_native_failed<MtpNativeOpResult>(res.error());
        return MtpNativeOpResult{.status = MtpErrorCode::Ok, .error = {}};
    });
}

// NOLINTNEXTLINE(skippy-no-raw-pointer): borrowed llama handles validated inside skippy::llama::greedy_sample_context
MtpNativeTokenResult greedy_sample_context(const BorrowedLlamaModel* model,
                                           BorrowedLlamaContext* ctx,
                                           std::int32_t row_index) noexcept {
    return guarded<MtpNativeTokenResult>([&] {
        const auto res = skippy::llama::greedy_sample_context(model, ctx, row_index);
        if (!res) return mtp_native_failed<MtpNativeTokenResult>(res.error());
        return MtpNativeTokenResult{
            .status = MtpErrorCode::Ok,
            .token = std::to_underlying(*res),
            .error = {},
        };
    });
}

MtpNativeOpResult clear_mtp_state(BorrowedMtpTargetHandles handles, std::int32_t session_pos,
                                  MtpPrefixStateHandle& state) noexcept {
    return guarded<MtpNativeOpResult>([&] {
        const auto pos = skippy::SessionPosition::make(session_pos);
        if (!pos) {
            return mtp_native_failed<MtpNativeOpResult>(
                MtpErrorCode::InvalidArgument, "MTP session position must be non-negative");
        }
        skippy::llama::clear_mtp_state(from_ffi_mtp_handles(handles), *pos, state.get());
        return MtpNativeOpResult{.status = MtpErrorCode::Ok, .error = {}};
    });
}

MtpNativeOpResult trim_mtp_state(BorrowedMtpTargetHandles handles, std::int32_t token_count,
                                 MtpPrefixStateHandle& state) noexcept {
    return guarded<MtpNativeOpResult>([&] {
        const auto pos = skippy::SessionPosition::make(token_count);
        if (!pos) {
            return mtp_native_failed<MtpNativeOpResult>(
                MtpErrorCode::InvalidArgument, "MTP trim token count must be non-negative");
        }
        skippy::llama::trim_mtp_state(from_ffi_mtp_handles(handles), *pos, state.get());
        return MtpNativeOpResult{.status = MtpErrorCode::Ok, .error = {}};
    });
}

MtpNativeOpResult sync_mtp_target_inputs(BorrowedMtpTargetHandles handles,
                                         MtpSyncInputSpecRecord input_spec,
                                         rust::Slice<const std::int32_t> token_ids,
                                         rust::Slice<const float> input_embeddings,
                                         MtpPrefixStateHandle& state,
                                         MtpScratchHandle& scratch) noexcept {
    return guarded<MtpNativeOpResult>([&] {
        const auto token_start = skippy::SessionPosition::make(input_spec.token_start);
        if (!token_start) {
            return mtp_native_failed<MtpNativeOpResult>(
                MtpErrorCode::InvalidArgument, "MTP sync token_start must be non-negative");
        }
        std::vector<Token> token_scratch;
        const std::span<const Token> tok_span =
            token_ids.empty() ? std::span<const Token>{} : as_tokens(token_ids, token_scratch);
        const std::span<const float> emb_span =
            input_embeddings.empty()
                ? std::span<const float>{}
                : std::span<const float>{input_embeddings.data(), input_embeddings.size()};
        const auto res =
            skippy::llama::sync_target_inputs(from_ffi_mtp_handles(handles),
                                              skippy::llama::MtpSyncInput{
                                                  .token_ids = tok_span,
                                                  .input_embeddings = emb_span,
                                                  .token_count = input_spec.token_count,
                                                  .token_start = *token_start,
                                                  .target_row_offset = input_spec.target_row_offset,
                                              },
                                              state.get(), scratch.impl().scratch);
        if (!res) return mtp_native_failed<MtpNativeOpResult>(res.error());
        return MtpNativeOpResult{.status = MtpErrorCode::Ok, .error = {}};
    });
}

MtpNativeDraftResult propose_mtp_next_draft(BorrowedMtpTargetHandles handles,
                                            MtpProposeRequestRecord request,
                                            MtpPrefixStateHandle& state,
                                            MtpScratchHandle& scratch) noexcept {
    return guarded<MtpNativeDraftResult>([&] {
        const auto session_pos = skippy::SessionPosition::make(request.session_pos);
        if (!session_pos) {
            return mtp_native_failed<MtpNativeDraftResult>(
                MtpErrorCode::InvalidArgument, "MTP propose session_pos must be non-negative");
        }
        const auto res = skippy::llama::propose_next_draft(
            from_ffi_mtp_handles(handles),
            skippy::llama::MtpProposeRequest{
                .predicted_token = skippy::Token{request.predicted_token},
                .max_draft_tokens = request.max_draft_tokens,
                .session_pos = *session_pos,
            },
            state.get(), scratch.impl().scratch);
        if (!res) return mtp_native_failed<MtpNativeDraftResult>(res.error());
        return MtpNativeDraftResult{
            .status = MtpErrorCode::Ok,
            .proposal = to_ffi_mtp_proposal(*res),
            .error = {},
        };
    });
}

MtpNativeDraftResult propose_mtp_after_row(BorrowedMtpTargetHandles handles,
                                           MtpProposeAfterRowRequestRecord request,
                                           MtpPrefixStateHandle& state,
                                           MtpScratchHandle& scratch) noexcept {
    return guarded<MtpNativeDraftResult>([&] {
        const auto token_start = skippy::SessionPosition::make(request.token_start);
        const auto verified_end = skippy::SessionPosition::make(request.verified_end);
        if (!token_start || !verified_end) {
            return mtp_native_failed<MtpNativeDraftResult>(
                MtpErrorCode::InvalidArgument,
                "MTP propose_after_row positions must be non-negative");
        }
        const auto res = skippy::llama::propose_after_row(
            from_ffi_mtp_handles(handles),
            skippy::llama::MtpProposeAfterRowRequest{
                .token_start = *token_start,
                .anchor_row = request.anchor_row,
                .predicted_token = skippy::Token{request.predicted_token},
                .max_draft_tokens = request.max_draft_tokens,
                .verified_end = *verified_end,
            },
            state.get(), scratch.impl().scratch);
        if (!res) return mtp_native_failed<MtpNativeDraftResult>(res.error());
        return MtpNativeDraftResult{
            .status = MtpErrorCode::Ok,
            .proposal = to_ffi_mtp_proposal(*res),
            .error = {},
        };
    });
}

// NOLINTNEXTLINE(skippy-no-raw-pointer): borrowed non-owning llama_context handled inside companion_mtp_context
BorrowedLlamaContext* companion_mtp_context(const BorrowedLlamaContext* ctx) noexcept {
    return skippy::llama::companion_mtp_context(ctx);
}

// NOLINTNEXTLINE(skippy-no-raw-pointer): borrowed non-owning llama_context handled inside configure_external_mtp_capture
MtpNativeOpResult configure_external_mtp_capture(BorrowedLlamaContext* ctx, bool enable) noexcept {
    return guarded<MtpNativeOpResult>([&] {
        const auto res = skippy::llama::configure_external_mtp_capture(ctx, enable);
        if (!res) return mtp_native_failed<MtpNativeOpResult>(res.error());
        return MtpNativeOpResult{.status = MtpErrorCode::Ok, .error = {}};
    });
}

// NOLINTNEXTLINE(skippy-no-raw-pointer): borrowed non-owning llama_context handled inside take_external_mtp_embeddings
MtpCaptureTakeResult take_external_mtp_embeddings(BorrowedLlamaContext* ctx) noexcept {
    return guarded<MtpCaptureTakeResult>([&] {
        MtpCaptureTakeResult out{};
        out.status = MtpErrorCode::Ok;
        auto taken = skippy::llama::take_external_mtp_embeddings(ctx);
        if (taken.has_value()) {
            out.data.reserve(taken->size());
            std::ranges::copy(*taken, std::back_inserter(out.data));
        }
        return out;
    });
}
} // namespace skippy::ffi

#endif // SKIPPY_SYS_CORE_ONLY
