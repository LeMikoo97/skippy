#pragma once

// Native speculative verification, session trim, checkpoint retirement, and
// rollback-counter wrappers over `skippy/execution.h`, `skippy/state.h`, and `llama.h`.
//
// Ownership:
//   VerifyRetireSpec    a value
//   VerifyFrameRequest  borrows caller-owned token/payload spans and optional
//                       `skippy_sampling_config*` / `skippy_activation_desc*` views
//                       for the duration of `verify_tokens_frame_sampled()` only
//   VerifyFrameOutput   owns `predicted_tokens` and `output_payload` buffers
//   All functions borrow `StagedSession`, `ResidentPrefixSession`, and `llama_context*`
//   for the duration of the call only and retain no pointers.
//
// Threading:
//   Stateless wrappers; callers must serialise concurrent access to any shared
//   `StagedSession`, `ResidentPrefixSession`, or `llama_context*`.

#include "llama.h"
#include "llama/resident_prefix.h"
#include "llama/staged.h"
#include "session_state.h"
#include "skippy/execution.h"
#include "skippy/speculative_decoding.h"
#include "skippy/state.h"
#include "types.h"

#include <cstddef>
#include <cstdint>
#include <expected>
#include <span>
#include <vector>

namespace skippy::llama {

/// Token window `[token_start, token_start + token_count)` for checkpoint retirement.
struct VerifyRetireSpec {
    std::uint64_t token_start = 0;
    std::uint64_t token_count = 0;
};

/// Inputs for framed sampled verification and optional native MTP drafting.
struct VerifyFrameRequest {
    std::span<const Token> tokens;
    // NOLINTBEGIN(skippy-no-raw-pointer): optional non-owning C ABI views borrowed during verify_tokens_frame_sampled
    const skippy_sampling_config* sampling = nullptr;
    const skippy_activation_desc* input_desc = nullptr;
    // NOLINTEND(skippy-no-raw-pointer)
    std::span<const std::byte> input_payload;
    std::size_t output_payload_capacity = 0;
    std::size_t max_draft_tokens = 0;
};

/// Outputs produced by `verify_tokens_frame_sampled()`.
struct VerifyFrameOutput {
    std::vector<Token> predicted_tokens;
    skippy_activation_desc output_desc{};
    std::vector<std::byte> output_payload;
    skippy_native_mtp_draft mtp_draft{};
};

[[nodiscard]] std::expected<std::vector<Token>, StateFailure>
verify_tokens(StagedSession& session, std::span<const Token> tokens) noexcept;
[[nodiscard]] std::expected<std::vector<Token>, StateFailure>
verify_tokens(ResidentPrefixSession& session, std::span<const Token> tokens) noexcept;

[[nodiscard]] std::expected<VerifyFrameOutput, StateFailure>
verify_tokens_frame_sampled(StagedSession& session, const VerifyFrameRequest& request) noexcept;
[[nodiscard]] std::expected<VerifyFrameOutput, StateFailure>
verify_tokens_frame_sampled(ResidentPrefixSession& session,
                            const VerifyFrameRequest& request) noexcept;

[[nodiscard]] std::expected<void, StateFailure> trim_session(StagedSession& session,
                                                             SessionPosition target) noexcept;
[[nodiscard]] std::expected<void, StateFailure> trim_session(ResidentPrefixSession& session,
                                                             SessionPosition target) noexcept;

[[nodiscard]] std::expected<void, StateFailure>
retire_verify_checkpoint(StagedSession& session, VerifyRetireSpec spec) noexcept;
[[nodiscard]] std::expected<void, StateFailure>
retire_verify_checkpoint(ResidentPrefixSession& session, VerifyRetireSpec spec) noexcept;

[[nodiscard]] std::expected<VerifyRollbackCounters, StateFailure>
verify_rollback_counts(const StagedSession& session) noexcept;
[[nodiscard]] std::expected<VerifyRollbackCounters, StateFailure>
verify_rollback_counts(const ResidentPrefixSession& session) noexcept;

// NOLINTBEGIN(skippy-no-raw-pointer): borrowed non-owning llama_context handle for external decode lanes
[[nodiscard]] std::expected<void, StateFailure>
borrowed_trim_sequence(llama_context* ctx, SequenceId seq_id, llama_pos pos_start) noexcept;
// NOLINTEND(skippy-no-raw-pointer)

} // namespace skippy::llama
