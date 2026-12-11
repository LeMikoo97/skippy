#pragma once

// Native speculative verification, session trim, checkpoint retirement, and
// rollback-counter wrappers over `llama-stage.h`, `llama-state.h`, `llama.h`,
// and pure `VerifyWindowTracker` / `SessionState` / `ChatSampler` / `MtpDrafter`.
//
// Ownership:
//   VerifyRetireSpec       a value
//   VerifyWindowHostState  move-only owner of active verify checkpoints,
//                          scratch batch buffers, and optional MTP prefix state
//   VerifyFrameRequest     borrows caller-owned token/payload spans and optional
//                          `ChatSampler*` / `llama_activation_frame_desc*` views
//                          for the duration of `verify_tokens_frame_sampled()` only
//   VerifyFrameOutput      owns `predicted_tokens`, `output_payload`, and `mtp_draft`
//   All functions borrow `StagedSession` and `llama_context*` for the duration of
//   the call only and retain no pointers.
//
// Threading:
//   `VerifyWindowHostState` is *not thread-affine; serialise calls*; callers must
//   serialise concurrent access to any shared `StagedSession`, `llama_context*`,
//   or `VerifyWindowHostState`.

#include "../verify_window.h"
#include "llama-stage.h"
#include "llama-state.h"
#include "llama.h"
#include "llama/chat_sampling.h"
#include "llama/mtp.h"
#include "llama/resident_prefix.h"
#include "llama/stage_execution.h"
#include "llama/staged.h"
#include "mtp_draft.h"
#include "session_state.h"
#include "skippy/poison.h"
#include "types.h"

#include <cstddef>
#include <cstdint>
#include <expected>
#include <optional>
#include <span>
#include <type_traits>
#include <vector>

namespace skippy::llama {

/// Token window `[token_start, token_start + token_count)` for checkpoint retirement.
struct VerifyRetireSpec {
    std::uint64_t token_start = 0;
    std::uint64_t token_count = 0;
};

/// Move-only host-owned state for speculative verification checkpoints and MTP prefix sync.
class VerifyWindowHostState {
public:
    VerifyWindowHostState() noexcept = default;
    VerifyWindowHostState(const VerifyWindowHostState&) = delete;
    VerifyWindowHostState& operator=(const VerifyWindowHostState&) = delete;
    VerifyWindowHostState(VerifyWindowHostState&&) noexcept = default;
    VerifyWindowHostState& operator=(VerifyWindowHostState&&) noexcept = default;
    ~VerifyWindowHostState() noexcept = default;

    void reset() noexcept {
        tracker_.clear();
        if (mtp_state_.has_value()) {
            mtp_state_->clear(skippy::SessionPosition::zero());
        }
        mtp_scratch_.clear();
    }

    [[nodiscard]] const skippy::VerifyWindowTracker& tracker() const& noexcept { return tracker_; }
    [[nodiscard]] skippy::VerifyWindowTracker& tracker() & noexcept { return tracker_; }
    [[nodiscard]] const skippy::VerifyWindowTracker& tracker() const&& SKIPPY_DELETE(
        "a temporary VerifyWindowHostState cannot hand out its tracker");

    [[nodiscard]] NativeBatchScratch& batch_scratch() & noexcept { return batch_scratch_; }
    [[nodiscard]] const NativeBatchScratch& batch_scratch() const&& SKIPPY_DELETE(
        "a temporary VerifyWindowHostState cannot hand out its batch scratch");

    [[nodiscard]] std::optional<skippy::MtpPrefixState>& mtp_state() & noexcept {
        return mtp_state_;
    }
    [[nodiscard]] const std::optional<skippy::MtpPrefixState>& mtp_state() const& noexcept {
        return mtp_state_;
    }
    [[nodiscard]] const std::optional<skippy::MtpPrefixState>& mtp_state() const&& SKIPPY_DELETE(
        "a temporary VerifyWindowHostState cannot hand out its MTP state");

    [[nodiscard]] MtpScratch& mtp_scratch() & noexcept { return mtp_scratch_; }
    [[nodiscard]] const MtpScratch& mtp_scratch() const&& SKIPPY_DELETE(
        "a temporary VerifyWindowHostState cannot hand out its MTP scratch");

private:
    skippy::VerifyWindowTracker tracker_;
    NativeBatchScratch batch_scratch_;
    std::optional<skippy::MtpPrefixState> mtp_state_;
    MtpScratch mtp_scratch_;
};

static_assert(std::is_nothrow_default_constructible_v<VerifyWindowHostState>);
static_assert(!std::is_copy_constructible_v<VerifyWindowHostState>);
static_assert(!std::is_copy_assignable_v<VerifyWindowHostState>);
static_assert(std::is_nothrow_move_constructible_v<VerifyWindowHostState>);
static_assert(std::is_nothrow_move_assignable_v<VerifyWindowHostState>);
static_assert(std::is_nothrow_destructible_v<VerifyWindowHostState>);

/// Inputs for framed sampled verification and optional native MTP drafting.
struct VerifyFrameRequest {
    std::span<const Token> tokens;
    // NOLINTBEGIN(skippy-no-raw-pointer): optional non-owning views borrowed during verify_tokens_frame_sampled
    ChatSampler* sampler = nullptr;
    const llama_activation_frame_desc* input_desc = nullptr;
    // NOLINTEND(skippy-no-raw-pointer)
    std::span<const std::byte> input_payload;
    bool emit_activation_frame = false;
    bool is_terminal_stage = true;
    std::size_t max_draft_tokens = 0;
    skippy::LayerRange stage_range{};
    std::int32_t producer_stage_index = -1;
    skippy::ActivationIdentity output_frontier_identity = skippy::ActivationIdentity::zero();
    std::optional<skippy::TopLogprobCount> top_logprobs = std::nullopt;
    bool record_signal = false;
};

/// Outputs produced by `verify_tokens_frame_sampled()`.
struct VerifyFrameOutput {
    std::vector<Token> predicted_tokens;
    llama_activation_frame_desc output_desc{};
    std::vector<std::byte> output_payload;
    skippy::MtpDraftProposal mtp_draft = skippy::MtpDraftProposal::unavailable();
    std::vector<skippy::TokenLogprobs> sampled_logprobs;
    std::optional<skippy::TokenSignal> last_signal = std::nullopt;
};

// NOLINTBEGIN(skippy-no-raw-pointer): borrowed non-owning llama_context handles for verify rollback queries/ops
[[nodiscard]] bool memory_needs_verify_checkpoint(const llama_context* ctx) noexcept;

[[nodiscard]] std::uint32_t verify_window_inplace_capacity(const llama_context* ctx) noexcept;

[[nodiscard]] skippy::VerifyRollbackEligibility
inspect_verify_rollback_eligibility(const llama_context* ctx) noexcept;

[[nodiscard]] std::expected<std::vector<std::byte>, StateFailure>
export_recurrent_seq_rolled_back_data(llama_context* ctx, SequenceId seq_id,
                                      std::uint32_t rollback_tokens, llama_pos snapshot_pos,
                                      std::vector<std::byte> reusable = {}) noexcept;

[[nodiscard]] std::expected<std::vector<std::byte>, StateFailure>
export_recurrent_seq_data(llama_context* ctx, SequenceId seq_id,
                          std::vector<std::byte> reusable = {}) noexcept;

[[nodiscard]] std::expected<void, StateFailure>
import_recurrent_seq_data(llama_context* ctx, SequenceId seq_id,
                          std::span<const std::byte> payload) noexcept;

[[nodiscard]] std::expected<void, StateFailure>
borrowed_trim_sequence(llama_context* ctx, SequenceId seq_id, llama_pos pos_start) noexcept;

[[nodiscard]] std::expected<void, StateFailure>
borrowed_trim_attention_sequence(llama_context* ctx, SequenceId seq_id,
                                 llama_pos pos_start) noexcept;
// NOLINTEND(skippy-no-raw-pointer)

// NOLINTBEGIN(skippy-no-raw-pointer): borrowed non-owning skippy_session handles for direct FFI interop
[[nodiscard]] std::expected<void, StateFailure>
borrowed_settle_verify_before_decode(skippy_session* session, VerifyWindowHostState& host,
                                     const skippy::SessionState& session_state) noexcept;

[[nodiscard]] std::expected<std::vector<Token>, StateFailure>
borrowed_verify_tokens(skippy_session* session, VerifyWindowHostState& host,
                       skippy::SessionState& session_state, std::span<const Token> tokens) noexcept;

[[nodiscard]] std::expected<VerifyFrameOutput, StateFailure>
borrowed_verify_tokens_frame_sampled(skippy_session* session, VerifyWindowHostState& host,
                                     skippy::SessionState& session_state,
                                     const VerifyFrameRequest& request) noexcept;

[[nodiscard]] std::expected<void, StateFailure>
borrowed_trim_session(skippy_session* session, VerifyWindowHostState& host,
                      skippy::SessionState& session_state, SessionPosition target,
                      ChatSampler* sampler = nullptr) noexcept;

[[nodiscard]] std::expected<void, StateFailure>
borrowed_retire_verify_checkpoint(skippy_session* session, VerifyWindowHostState& host,
                                  VerifyRetireSpec spec) noexcept;

[[nodiscard]] std::expected<VerifyRollbackCounters, StateFailure>
borrowed_verify_rollback_counts(const skippy_session* session,
                                const VerifyWindowHostState& host) noexcept;
// NOLINTEND(skippy-no-raw-pointer)

[[nodiscard]] std::expected<void, StateFailure>
settle_verify_before_decode(StagedSession& session, VerifyWindowHostState& host,
                            const skippy::SessionState& session_state) noexcept;

[[nodiscard]] std::expected<std::vector<Token>, StateFailure>
verify_tokens(StagedSession& session, VerifyWindowHostState& host,
              skippy::SessionState& session_state, std::span<const Token> tokens) noexcept;

[[nodiscard]] std::expected<VerifyFrameOutput, StateFailure>
verify_tokens_frame_sampled(StagedSession& session, VerifyWindowHostState& host,
                            skippy::SessionState& session_state,
                            const VerifyFrameRequest& request) noexcept;

[[nodiscard]] std::expected<void, StateFailure>
trim_session(StagedSession& session, VerifyWindowHostState& host,
             skippy::SessionState& session_state, SessionPosition target,
             ChatSampler* sampler = nullptr) noexcept;

[[nodiscard]] std::expected<void, StateFailure>
retire_verify_checkpoint(StagedSession& session, VerifyWindowHostState& host,
                         VerifyRetireSpec spec) noexcept;

[[nodiscard]] std::expected<VerifyRollbackCounters, StateFailure>
verify_rollback_counts(const StagedSession& session, const VerifyWindowHostState& host) noexcept;

} // namespace skippy::llama
