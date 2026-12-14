#pragma once

// Native multi-token prediction (MTP) driver over public `llama.h` and `ggml.h`
// APIs, paired with pure planning and prefix state in `mtp_draft.h`.
//
// Ownership:
//   MtpErrorCode            closed value enum
//   MtpFailure              value owning its diagnostic `message`
//   MtpTargetHandles        non-owning view bundle borrowing `target_ctx` and
//                           optional `mtp_ctx` for the duration of a single call
//   MtpSyncInput            non-owning view bundle borrowing target token/embedding
//                           inputs for the duration of `sync_target_inputs()`
//   MtpProposeRequest       value request for `propose_next_draft()`
//   MtpProposeAfterRowRequest value request for `propose_after_row()`
//   MtpScratch              move-only owner of reusable draft/sync float and token
//                           vectors; retains zero `llama_context*` pointers
//
// Threading: `MtpScratch` and `skippy::MtpPrefixState` are *not thread-affine;
// serialise calls*; callers must serialise concurrent access to any shared
// `llama_context*`, `MtpScratch`, or `MtpPrefixState`.

#include "../mtp_draft.h"
#include "../session_state.h"
#include "../types.h"
#include "ggml.h"
#include "llama-stage.h"
#include "llama.h"

#include <cstddef>
#include <cstdint>
#include <expected>
#include <span>
#include <string>
#include <type_traits>
#include <vector>

namespace skippy::llama {

/// Why a native MTP driver or NextN configuration operation failed.
enum class MtpErrorCode : std::uint8_t {
    InvalidArgument,
    HiddenWidthMismatch,
    HiddenStateUnavailable,
    DecodeFailed,
    SamplingFailed,
    OutOfMemory,
};

/// Native MTP boundary failure carrying a categorised code and diagnostic message.
struct MtpFailure {
    MtpErrorCode code = MtpErrorCode::InvalidArgument;
    std::string message;

    [[nodiscard]] static MtpFailure out_of_memory() noexcept {
        return MtpFailure{.code = MtpErrorCode::OutOfMemory, .message = {}};
    }
};

static_assert(std::is_nothrow_move_constructible_v<MtpFailure>);
static_assert(noexcept(MtpFailure::out_of_memory()));

/// Whether NextN embeddings extraction writes only logit-marked rows or all batch rows.
enum class MtpNextnMaskMode : std::uint8_t {
    Unmasked = 0,
    MaskedOnly = 1,
};

/// Named row slice `[row0, row0 + n_rows)` in a context's NextN device buffer.
struct MtpNextnRowSlice {
    std::int64_t row0 = 0;
    std::int64_t n_rows = 0;
};

// NOLINTBEGIN(skippy-no-raw-pointer): borrowed non-owning caller llama_context handles for a single call
/// Borrowed target and optional MTP sidecar contexts for one MTP call.
struct MtpTargetHandles {
    llama_context* target_ctx = nullptr;
    llama_context* mtp_ctx = nullptr;
    skippy::SequenceId sequence_id{0};
    bool is_terminal_stage = true;
};

/// Inputs for configuring device-side NextN hidden-state forwarding from `target_ctx` to `mtp_ctx`.
struct MtpDeviceTransferConfig {
    llama_context* target_ctx = nullptr;
    llama_context* mtp_ctx = nullptr;
    bool enabled = false;
};

/// Inputs for syncing decoded target tokens/embeddings into the MTP sidecar.
struct MtpSyncInput {
    std::span<const skippy::Token> token_ids;
    std::span<const float> input_embeddings;
    std::size_t token_count = 0;
    skippy::SessionPosition token_start{skippy::SessionPosition::zero()};
    std::size_t target_row_offset = 0;
};

/// Request for proposing speculative draft tokens from the current committed position.
struct MtpProposeRequest {
    skippy::Token predicted_token{-1};
    std::size_t max_draft_tokens = 0;
    skippy::SessionPosition session_pos{skippy::SessionPosition::zero()};
};

/// Request for proposing speculative draft tokens after a verified batch anchor row.
struct MtpProposeAfterRowRequest {
    skippy::SessionPosition token_start{skippy::SessionPosition::zero()};
    std::size_t anchor_row = 0;
    skippy::Token predicted_token{-1};
    std::size_t max_draft_tokens = 0;
    skippy::SessionPosition verified_end{skippy::SessionPosition::zero()};
};

namespace detail {
struct MtpEngine;
} // namespace detail

/// Move-only reusable scratch buffers owned by the caller across MTP sync/draft calls.
class MtpScratch {
public:
    MtpScratch() noexcept = default;
    MtpScratch(const MtpScratch&) = delete;
    MtpScratch& operator=(const MtpScratch&) = delete;
    MtpScratch(MtpScratch&&) noexcept = default;
    MtpScratch& operator=(MtpScratch&&) noexcept = default;
    ~MtpScratch() noexcept = default;

    void clear() noexcept;

private:
    friend struct detail::MtpEngine;
    friend std::expected<skippy::Token, MtpFailure>
    greedy_sample_context(const llama_model* model, llama_context* ctx, std::int32_t row_index,
                          MtpScratch& scratch) noexcept;

    std::vector<llama_token> batch_tokens_;
    std::vector<llama_token> prefix_tokens_;
    std::vector<float> prefix_hidden_;
    std::vector<float> proposal_hidden_;
    std::vector<float> sync_next_hidden_;
    std::vector<skippy::Token> sampled_tokens_;
    std::vector<std::uint8_t> suppress_mask_;
};

static_assert(!std::is_copy_constructible_v<MtpScratch>);
static_assert(!std::is_copy_assignable_v<MtpScratch>);
static_assert(std::is_nothrow_move_constructible_v<MtpScratch>);
static_assert(std::is_nothrow_move_assignable_v<MtpScratch>);
static_assert(std::is_nothrow_destructible_v<MtpScratch>);

/// Queries public `llama.h` model and context metadata to build `MtpRuntimeCapabilities`.
[[nodiscard]] std::expected<skippy::MtpRuntimeCapabilities, MtpFailure>
inspect_mtp_capabilities(const MtpTargetHandles& handles) noexcept;

/// Enables or disables NextN hidden-state extraction on `ctx`.
[[nodiscard]] std::expected<void, MtpFailure>
configure_nextn_embeddings(llama_context* ctx, bool enabled, MtpNextnMaskMode mask_mode) noexcept;

/// Configures device-side NextN hidden-state forwarding from `target_ctx` into `mtp_ctx`,
/// rolling back cleanly if either side declines device-buffer wiring.
[[nodiscard]] std::expected<bool, MtpFailure>
configure_nextn_device_transfer(const MtpDeviceTransferConfig& config) noexcept;

/// Copies `slice.n_rows` of `ctx`'s NextN device buffer starting at `slice.row0` into `out`.
[[nodiscard]] std::expected<void, MtpFailure>
read_nextn_embeddings_rows(llama_context* ctx, MtpNextnRowSlice slice,
                           std::span<float> out) noexcept;

/// Uploads `slice.n_rows` into `ctx`'s NextN device buffer starting at `slice.row0`.
[[nodiscard]] std::expected<void, MtpFailure>
write_nextn_embeddings_rows(llama_context* ctx, MtpNextnRowSlice slice,
                            std::span<const float> data) noexcept;

/// Greedy-samples a single allowed (non-suppressed) token from row `row_index` of `ctx`.
[[nodiscard]] std::expected<skippy::Token, MtpFailure>
greedy_sample_context(const llama_model* model, llama_context* ctx,
                      std::int32_t row_index) noexcept;

/// Overload reusing `scratch.suppress_mask()` across repeated calls.
[[nodiscard]] std::expected<skippy::Token, MtpFailure>
greedy_sample_context(const llama_model* model, llama_context* ctx, std::int32_t row_index,
                      MtpScratch& scratch) noexcept;

/// Returns true when `model` declares the Inkling architecture (`general.architecture ==
/// "inkling"`).
[[nodiscard]] bool model_is_inkling(const llama_model* model) noexcept;

/// Clears MTP sidecar sequence memory for `handles` when it has an independent terminal sidecar.
void clear_mtp_context_sequence(const MtpTargetHandles& handles) noexcept;

/// Clears MTP sidecar sequence memory and resets `state` to `session_pos`.
void clear_mtp_state(const MtpTargetHandles& handles, skippy::SessionPosition session_pos,
                     skippy::MtpPrefixState& state) noexcept;

/// Rewinds MTP sidecar sequence memory and `state` to `token_count`, preserving single-head
/// prefix state when recent hidden rows cover `token_count - 1`.
void trim_mtp_state(const MtpTargetHandles& handles, skippy::SessionPosition token_count,
                    skippy::MtpPrefixState& state) noexcept;

/// Syncs target tokens or embeddings and pre-norm hidden rows into the MTP sidecar.
[[nodiscard]] std::expected<void, MtpFailure> sync_target_inputs(const MtpTargetHandles& handles,
                                                                 const MtpSyncInput& input,
                                                                 skippy::MtpPrefixState& state,
                                                                 MtpScratch& scratch) noexcept;

/// Proposes up to 8 speculative draft tokens continuing from `request.predicted_token`.
[[nodiscard]] std::expected<skippy::MtpDraftProposal, MtpFailure>
propose_next_draft(const MtpTargetHandles& handles, const MtpProposeRequest& request,
                   skippy::MtpPrefixState& state, MtpScratch& scratch) noexcept;

/// Trims rejected suffix rows past `anchor_row` (if needed) and proposes draft tokens from it.
[[nodiscard]] std::expected<skippy::MtpDraftProposal, MtpFailure>
propose_after_row(const MtpTargetHandles& handles, const MtpProposeAfterRowRequest& request,
                  skippy::MtpPrefixState& state, MtpScratch& scratch) noexcept;

/// Returns the non-owning companion MTP sidecar context attached to `target_ctx`, if any.
[[nodiscard]] llama_context* companion_mtp_context(const llama_context* target_ctx) noexcept;

/// Enables or disables external embedding-input MTP capture during `llama_decode_stage`.
[[nodiscard]] std::expected<void, MtpFailure> configure_external_mtp_capture(llama_context* ctx,
                                                                             bool enabled) noexcept;

/// Moves out the latest captured external MTP embeddings from `ctx` (empty if unavailable).
[[nodiscard]] std::expected<std::vector<float>, MtpFailure>
take_external_mtp_embeddings(llama_context* ctx) noexcept;
// NOLINTEND(skippy-no-raw-pointer)

} // namespace skippy::llama
