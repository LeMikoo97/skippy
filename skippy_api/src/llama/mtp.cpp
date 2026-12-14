#include "llama/mtp.h"

#include "argmax_sampling.h"
#include "llama/quiesced_context.h"
#include "skippy/narrow.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <iterator>
#include <limits>
#include <memory>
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

constexpr std::string_view kInklingArchitecture = "inkling";
constexpr std::size_t kArchNameBufferBytes = 64;

[[nodiscard]] std::unexpected<MtpFailure> fail_with(MtpErrorCode code,
                                                    std::string_view message) noexcept {
    try {
        return std::unexpected(MtpFailure{
            .code = code,
            .message = std::string{message},
        });
    } catch (const std::bad_alloc&) {
        return std::unexpected(MtpFailure::out_of_memory());
    } catch (...) {
        return std::unexpected(MtpFailure{.code = MtpErrorCode::DecodeFailed, .message = {}});
    }
}

[[nodiscard]] std::unexpected<MtpFailure> map_draft_error(skippy::MtpDraftError error) noexcept {
    switch (error) {
    case skippy::MtpDraftError::HiddenWidthMismatch:
        return fail_with(MtpErrorCode::HiddenWidthMismatch, "target and MTP hidden widths differ");
    case skippy::MtpDraftError::EmptyHiddenRow:
    case skippy::MtpDraftError::InvalidHiddenRowLength:
        return fail_with(MtpErrorCode::HiddenStateUnavailable,
                         "target pre-norm hidden row size mismatch");
    case skippy::MtpDraftError::Unavailable:
    case skippy::MtpDraftError::EmptyProposal:
    case skippy::MtpDraftError::DraftLimitExceeded:
    case skippy::MtpDraftError::InvalidToken:
    case skippy::MtpDraftError::InvalidDuration:
    case skippy::MtpDraftError::InvalidPosition:
    case skippy::MtpDraftError::PositionOverflow:
    case skippy::MtpDraftError::AnchorOutOfRange:
    case skippy::MtpDraftError::InvalidDepthCount:
    case skippy::MtpDraftError::InvalidBatchCount:
        return fail_with(MtpErrorCode::InvalidArgument, "invalid MTP draft input");
    }
    return fail_with(MtpErrorCode::InvalidArgument, "invalid MTP draft input");
}

[[nodiscard]] constexpr std::int32_t to_i32(skippy::SessionPosition pos) noexcept {
    return static_cast<std::int32_t>(pos.as_size()); // bounded by: pos <= INT32_MAX
}

// NOLINTBEGIN(skippy-no-raw-pointer): borrowed C ABI pointers from public llama.h

[[nodiscard]] bool read_inkling_arch(const llama_model* model) noexcept {
    if (model == nullptr) return false;
    std::array<char, kArchNameBufferBytes> arch{};
    const std::int32_t len =
        llama_model_meta_val_str(model, "general.architecture", arch.data(), arch.size());
    if (len <= 0) return false;
    const auto raw_len = static_cast<std::size_t>(len); // bounded by: len > 0 checked above
    const std::size_t bounded_len = std::min(raw_len, arch.size() - 1U);
    return std::string_view{arch.data(), bounded_len} == kInklingArchitecture;
}

struct LlamaBatchExtDeleter {
    void operator()(llama_batch_ext* batch) const noexcept {
        if (batch != nullptr) llama_batch_ext_free(batch);
    }
};

using LlamaBatchExtPtr = std::unique_ptr<llama_batch_ext, LlamaBatchExtDeleter>;

class NextnDepthScope {
public:
    explicit NextnDepthScope(llama_context* ctx, skippy::MtpHeadDepth depth) noexcept
        : ctx_{ctx}, depth_{depth} {
        if (ctx_ != nullptr) {
            llama_set_nextn_layer_offset(ctx_, 0);
        }
    }

    NextnDepthScope(const NextnDepthScope&) = delete;
    NextnDepthScope& operator=(const NextnDepthScope&) = delete;
    NextnDepthScope(NextnDepthScope&&) = delete;
    NextnDepthScope& operator=(NextnDepthScope&&) = delete;

    ~NextnDepthScope() noexcept {
        if (ctx_ != nullptr) {
            llama_set_nextn_layer_offset(ctx_, 0);
        }
    }

    void select(std::size_t draft_step) noexcept {
        if (ctx_ != nullptr && depth_.count() > 0U) {
            llama_set_nextn_layer_offset(ctx_, depth_.offset_for_step(draft_step));
        }
    }

private:
    llama_context* ctx_;
    skippy::MtpHeadDepth depth_;
};

void remove_sequence_range(llama_context* ctx, skippy::SequenceTarget seq,
                           skippy::PositionRange range) noexcept {
    if (ctx == nullptr) return;
    (void)quiesced_memory_seq_rm(quiesce(*ctx), seq, range);
}

void remove_sequence_from(llama_context* ctx, SequenceId seq_id, llama_pos pos_start) noexcept {
    const auto valid_seq = skippy::ValidSequenceId::parse(seq_id);
    const auto start_pos = skippy::TokenPosition::parse(pos_start);
    if (!valid_seq || !start_pos) return;
    remove_sequence_range(ctx, skippy::SequenceTarget::one(*valid_seq),
                          skippy::PositionRange::from(*start_pos));
}

[[nodiscard]] std::expected<void, MtpFailure>
validate_handles(const MtpTargetHandles& handles) noexcept {
    if (handles.target_ctx == nullptr) {
        return fail_with(MtpErrorCode::InvalidArgument, "target llama_context is required");
    }
    if (std::to_underlying(handles.sequence_id) < 0) {
        return fail_with(MtpErrorCode::InvalidArgument, "sequence id must be non-negative");
    }
    return {};
}

[[nodiscard]] std::expected<void, MtpFailure>
capture_last_and_recent(llama_context* target_ctx, std::size_t token_count,
                        skippy::SessionPosition token_start, std::size_t target_row_offset,
                        skippy::MtpPrefixState& state) noexcept {
    if (token_count == 0U) {
        return fail_with(MtpErrorCode::InvalidArgument, "token_count must be positive");
    }
    const std::size_t width = state.hidden_width().as_size();
    const auto last_row_u = skippy::checked_add<std::size_t>(target_row_offset, token_count - 1U);
    const auto last_row = last_row_u.has_value() ? skippy::narrow<std::int32_t>(*last_row_u)
                                                 : std::optional<std::int32_t>{std::nullopt};
    if (!last_row.has_value()) {
        return fail_with(MtpErrorCode::InvalidArgument, "token row offset exceeds int32_t range");
    }
    llama_synchronize(target_ctx);
    const float* const h_last = llama_get_embeddings_nextn_ith(target_ctx, *last_row);
    if (h_last == nullptr) {
        return fail_with(MtpErrorCode::HiddenStateUnavailable,
                         "target pre-norm hidden row was not available");
    }
    try {
        if (const auto set_res = state.set_pending_hidden(std::span<const float>{h_last, width});
            !set_res.has_value()) {
            return map_draft_error(set_res.error());
        }
        const auto first_row = state.begin_remember_recent_hidden(token_start, token_count);
        if (!first_row.has_value()) {
            state.abort_remember_recent_hidden();
            return map_draft_error(first_row.error());
        }
        bool missing_row = false;
        const auto row_indices = std::views::iota(*first_row, token_count);
        (void)std::ranges::any_of(row_indices, [&](std::size_t row) {
            const auto target_row_u = skippy::checked_add<std::size_t>(target_row_offset, row);
            const auto row_i32 = target_row_u.has_value()
                                     ? skippy::narrow<std::int32_t>(*target_row_u)
                                     : std::optional<std::int32_t>{std::nullopt};
            const float* const h = row_i32.has_value()
                                       ? llama_get_embeddings_nextn_ith(target_ctx, *row_i32)
                                       : nullptr;
            if (h == nullptr) {
                missing_row = true;
                return true;
            }
            if (!state.append_recent_hidden_row(std::span<const float>{h, width}).has_value()) {
                missing_row = true;
                return true;
            }
            return false;
        });
        if (missing_row) {
            state.abort_remember_recent_hidden();
        }
        return {};
    } catch (const std::bad_alloc&) {
        state.abort_remember_recent_hidden();
        return std::unexpected(MtpFailure::out_of_memory());
    } catch (...) {
        state.abort_remember_recent_hidden();
        return fail_with(MtpErrorCode::HiddenStateUnavailable,
                         "failed to retain recent MTP hidden rows");
    }
}

struct SyncBatchView {
    llama_context* target_ctx = nullptr;
    llama_seq_id seq_id = 0;
    std::span<const llama_token> token_ids;
    std::span<const float> input_embeddings;
    std::size_t n_input = 0;
    std::span<const float> pending_or_zero;
    std::span<const float> override_hidden;
    std::size_t n_hidden = 0;
    std::size_t target_row_offset = 0;
};

[[nodiscard]] constexpr llama_embd one_embd_row(const float* data, std::size_t n_embd) noexcept {
    return {.data = data, .n_rows = std::size_t{1}, .n_embd = n_embd};
}

[[nodiscard]] std::span<const float>
resolve_sync_target_hidden_row(const SyncBatchView& view, std::int32_t target_hidden_row) noexcept {
    const auto row_offset_u = skippy::narrow<std::size_t>(target_hidden_row);
    if (!row_offset_u.has_value()) {
        return {};
    }
    const auto hidden_row_u =
        skippy::checked_add<std::size_t>(view.target_row_offset, *row_offset_u);
    const auto hidden_row_i32 = hidden_row_u.has_value()
                                    ? skippy::narrow<std::int32_t>(*hidden_row_u)
                                    : std::optional<std::int32_t>{std::nullopt};
    if (!hidden_row_i32.has_value()) {
        return {};
    }
    const float* const h_prev = llama_get_embeddings_nextn_ith(view.target_ctx, *hidden_row_i32);
    return h_prev != nullptr ? std::span<const float>{h_prev, view.n_hidden}
                             : std::span<const float>{};
}

[[nodiscard]] std::expected<void, MtpFailure>
populate_sync_batch(llama_batch_ext* batch, const skippy::MtpSyncPlan& plan,
                    const SyncBatchView& view) noexcept {
    llama_batch_ext_clear(batch);
    const bool use_tokens = !view.token_ids.empty();
    const bool use_override = !view.override_hidden.empty();
    std::expected<void, MtpFailure> status{};
    const auto rows = plan.decode_rows();
    (void)std::ranges::any_of(
        std::views::iota(std::size_t{0}, rows.size()), [&](std::size_t out_i) {
            const skippy::MtpSyncDecodeRow& row = rows[out_i];
            std::int32_t idx = -1;
            if (use_tokens) {
                idx = llama_batch_ext_add_token(batch, view.seq_id, view.token_ids[out_i]);
            } else {
                const auto embd_offset =
                    skippy::checked_mul<std::size_t>(row.src_index, view.n_input);
                if (!embd_offset.has_value() ||
                    *embd_offset + view.n_input > view.input_embeddings.size()) {
                    status = fail_with(MtpErrorCode::InvalidArgument,
                                       "MTP input embeddings slice is out of bounds");
                    return true;
                }
                const std::span<const float> embd_row =
                    view.input_embeddings.subspan(*embd_offset, view.n_input);
                idx = llama_batch_ext_add_embd(batch, view.seq_id,
                                               one_embd_row(embd_row.data(), view.n_input));
            }
            if (idx < 0) {
                status =
                    fail_with(MtpErrorCode::DecodeFailed, "failed to append entry to MTP batch");
                return true;
            }

            const llama_pos pos = to_i32(row.pos);
            if (!llama_batch_ext_set_pos(batch, idx, &pos) ||
                !llama_batch_ext_set_output_logits(batch, idx, row.request_logits)) {
                status = fail_with(MtpErrorCode::DecodeFailed,
                                   "failed to configure MTP batch position or logits");
                return true;
            }

            std::span<const float> state_row;
            if (use_override) {
                state_row = view.override_hidden.subspan(out_i * view.n_hidden, view.n_hidden);
            } else if (row.uses_pending_hidden) {
                state_row = view.pending_or_zero;
            } else {
                state_row = resolve_sync_target_hidden_row(view, row.target_hidden_row);
                if (state_row.empty()) {
                    status = fail_with(MtpErrorCode::HiddenStateUnavailable,
                                       "target pre-norm hidden row was not available");
                    return true;
                }
            }
            if (!llama_batch_ext_set_embd_state(batch, idx,
                                                one_embd_row(state_row.data(), view.n_hidden))) {
                status = fail_with(MtpErrorCode::DecodeFailed,
                                   "MTP context rejected state embedding input");
                return true;
            }
            return false;
        });
    return status;
}

[[nodiscard]] std::expected<bool, MtpFailure>
prepare_suppress_mask(const llama_vocab* vocab, std::int32_t n_vocab,
                      std::vector<std::uint8_t>& suppress_mask) noexcept {
    std::int32_t suppress_count = 0;
    const llama_token* const suppress_ptr = llama_vocab_get_suppress_tokens(vocab, &suppress_count);
    if (suppress_ptr == nullptr || suppress_count <= 0) {
        suppress_mask.clear();
        return false;
    }
    const auto vocab_size = static_cast<std::size_t>(n_vocab);   // bounded by: n_vocab > 0
    const auto count = static_cast<std::size_t>(suppress_count); // bounded by: > 0 checked above
    try {
        suppress_mask.assign(vocab_size, std::uint8_t{0});
        const std::span<const llama_token> suppressed{suppress_ptr, count};
        std::ranges::for_each(suppressed, [&](llama_token tok) noexcept {
            if (tok >= 0 && tok < n_vocab) {
                const auto idx = static_cast<std::size_t>(tok); // bounded by: tok >= 0
                suppress_mask[idx] = std::uint8_t{1};
            }
        });
        return true;
    } catch (const std::bad_alloc&) {
        return std::unexpected(MtpFailure::out_of_memory());
    } catch (...) {
        return fail_with(MtpErrorCode::SamplingFailed, "failed to prepare MTP suppress mask");
    }
}

[[nodiscard]] std::expected<skippy::Token, MtpFailure>
greedy_sample_with_scratch(const llama_model* model, llama_context* ctx, std::int32_t row_index,
                           std::vector<std::uint8_t>& suppress_mask) noexcept {
    if (model == nullptr || ctx == nullptr) {
        return fail_with(MtpErrorCode::InvalidArgument,
                         "model and llama_context are required for MTP greedy sampling");
    }
    const llama_vocab* const vocab = llama_model_get_vocab(model);
    if (vocab == nullptr) {
        return fail_with(MtpErrorCode::SamplingFailed, "MTP vocabulary is unavailable");
    }
    const std::int32_t n_vocab = llama_vocab_n_tokens(vocab);
    if (n_vocab <= 0) {
        return fail_with(MtpErrorCode::SamplingFailed, "MTP vocabulary is empty");
    }
    llama_synchronize(ctx);
    const float* const logits_ptr = llama_get_logits_ith(ctx, row_index);
    if (logits_ptr == nullptr) {
        return fail_with(MtpErrorCode::SamplingFailed, "MTP logits row is unavailable");
    }
    const auto vocab_size = static_cast<std::size_t>(n_vocab); // bounded by: n_vocab > 0
    const std::span<const float> logits{logits_ptr, vocab_size};

    auto has_suppressed = prepare_suppress_mask(vocab, n_vocab, suppress_mask);
    if (!has_suppressed.has_value()) {
        return std::unexpected(std::move(has_suppressed).error());
    }
    if (!*has_suppressed) {
        const skippy::ArgmaxPlan plain_plan;
        if (const std::optional<skippy::Token> fast = plain_plan.select_unique(logits);
            fast.has_value()) {
            if (std::to_underlying(*fast) < 0) {
                return fail_with(MtpErrorCode::SamplingFailed,
                                 "sampling produced no allowed token");
            }
            return *fast;
        }
    }

    struct BestCandidate {
        llama_token token = LLAMA_TOKEN_NULL;
        float logit = -std::numeric_limits<float>::infinity();
    };
    const BestCandidate init{};
    const BestCandidate winner = std::ranges::fold_left(
        std::views::iota(llama_token{0}, n_vocab), init,
        [&](BestCandidate best, llama_token tok) noexcept {
            const auto idx = static_cast<std::size_t>(tok); // bounded by: tok in [0, n_vocab)
            if (!suppress_mask.empty() && suppress_mask[idx] != 0U) {
                return best;
            }
            const float value = logits[idx];
            if (!std::isnan(value) && (best.token == LLAMA_TOKEN_NULL || value > best.logit)) {
                return BestCandidate{.token = tok, .logit = value};
            }
            return best;
        });

    if (winner.token < 0) {
        return fail_with(MtpErrorCode::SamplingFailed, "sampling produced no allowed token");
    }
    return skippy::Token{winner.token};
}

// NOLINTEND(skippy-no-raw-pointer)

} // namespace

namespace detail {

// NOLINTBEGIN(skippy-no-raw-pointer): internal sync/proposal engine over non-owning llama handles
struct MtpEngine {

    [[nodiscard]] static std::expected<skippy::MtpDraftProposal, MtpFailure>
    finalize_draft_proposal(const skippy::MtpProposePlan& plan, llama_pos final_end_raw,
                            skippy::MtpPrefixState& state, const MtpScratch& scratch,
                            std::int64_t elapsed_us) noexcept {
        if (scratch.sampled_tokens_.empty()) {
            return skippy::MtpDraftProposal::unavailable();
        }
        const auto proposal = skippy::MtpDraftProposal::make(scratch.sampled_tokens_, elapsed_us);
        if (!proposal.has_value()) {
            return map_draft_error(proposal.error());
        }
        const llama_pos raw_end =
            plan.should_advance_pos() ? final_end_raw : to_i32(plan.initial_proposal_end_pos());
        if (const auto end_pos = skippy::SessionPosition::make(raw_end); end_pos.has_value()) {
            if (const auto pending = skippy::MtpPendingDraft::make(skippy::MtpPendingDraft::Spec{
                    .pos = plan.resume_pos(),
                    .token = scratch.sampled_tokens_[0],
                    .end_pos = *end_pos,
                });
                pending.has_value()) {
                state.record_pending_draft(*pending);
            }
        }
        return *proposal;
    }

    [[nodiscard]] static std::expected<void, MtpFailure>
    prepare_sync_scratch(const skippy::MtpSyncPlan& plan, const MtpSyncInput& input,
                         std::size_t hidden_floats, MtpScratch& scratch) noexcept {
        try {
            scratch.batch_tokens_.clear();
            if (!input.token_ids.empty()) {
                const auto rows = plan.decode_rows();
                scratch.batch_tokens_.reserve(rows.size());
                std::ranges::transform(rows, std::back_inserter(scratch.batch_tokens_),
                                       [&](const skippy::MtpSyncDecodeRow& row) noexcept {
                                           return static_cast<llama_token>(
                                               input.token_ids[row.src_index]);
                                       });
            }
            if (plan.chaining_mode() == skippy::MtpChainingMode::ChainedSamePosition &&
                plan.sync_depth_count() > 1U) {
                scratch.sync_next_hidden_.resize(hidden_floats);
            }
            return {};
        } catch (const std::bad_alloc&) {
            return std::unexpected(MtpFailure::out_of_memory());
        } catch (...) {
            return fail_with(MtpErrorCode::DecodeFailed, "failed to prepare MTP sync scratch");
        }
    }

    [[nodiscard]] static std::expected<void, MtpFailure>
    advance_chained_same_pos_sync(const MtpTargetHandles& handles, const MtpSyncInput& input,
                                  const skippy::MtpSyncPlan& plan, llama_batch_ext* batch,
                                  std::size_t n_input, skippy::MtpPrefixState& state,
                                  MtpScratch& scratch) noexcept {
        const std::size_t n_hidden = state.hidden_width().as_size();
        const std::size_t decode_count = plan.decode_rows().size();
        llama_synchronize(handles.mtp_ctx);
        bool missing_next_h = false;
        (void)std::ranges::any_of(
            std::views::iota(std::size_t{0}, decode_count), [&](std::size_t i) {
                const auto row_i32 =
                    static_cast<std::int32_t>(i); // bounded by: decode_count <= INT32_MAX
                const float* const h_next =
                    llama_get_embeddings_nextn_ith(handles.mtp_ctx, row_i32);
                if (h_next == nullptr) {
                    missing_next_h = true;
                    return true;
                }
                const std::span<float> dst_slice =
                    std::span<float>{scratch.sync_next_hidden_}.subspan(i * n_hidden, n_hidden);
                std::ranges::copy(std::span<const float>{h_next, n_hidden}, dst_slice.begin());
                return false;
            });
        if (missing_next_h) {
            state.invalidate_prefix();
            return fail_with(MtpErrorCode::HiddenStateUnavailable,
                             "MTP chained sync hidden row was unavailable");
        }
        if (!scratch.batch_tokens_.empty()) {
            std::ranges::copy(std::span<const llama_token>{scratch.batch_tokens_}.subspan(1U),
                              scratch.batch_tokens_.begin());
            const llama_model* const mtp_model = llama_get_model(handles.mtp_ctx);
            auto sampled =
                greedy_sample_with_scratch(mtp_model, handles.mtp_ctx, -1, scratch.suppress_mask_);
            if (!sampled.has_value()) {
                clear_mtp_state(handles, state.next_pos(), state);
                return std::unexpected(std::move(sampled).error());
            }
            scratch.batch_tokens_.back() = static_cast<llama_token>(*sampled);
        }
        return populate_sync_batch(batch, plan,
                                   SyncBatchView{
                                       .target_ctx = handles.target_ctx,
                                       .seq_id = std::to_underlying(handles.sequence_id),
                                       .token_ids = scratch.batch_tokens_,
                                       .input_embeddings = input.input_embeddings,
                                       .n_input = n_input,
                                       .pending_or_zero = state.seed_hidden(),
                                       .override_hidden = scratch.sync_next_hidden_,
                                       .n_hidden = n_hidden,
                                   });
    }

    [[nodiscard]] static std::expected<void, MtpFailure>
    execute_sidecar_sync(const MtpTargetHandles& handles,
                         const skippy::MtpRuntimeCapabilities& caps, const MtpSyncInput& input,
                         const skippy::MtpSyncPlan& plan, skippy::MtpPrefixState& state,
                         MtpScratch& scratch) noexcept {
        const std::size_t n_hidden = state.hidden_width().as_size();
        const std::size_t n_input =
            caps.target_input_width.has_value() ? caps.target_input_width->as_size() : 0U;
        if (input.token_ids.empty() && n_input == 0U) {
            return fail_with(MtpErrorCode::InvalidArgument,
                             "target input embedding width is unavailable");
        }
        const std::optional<std::size_t> hidden_floats =
            skippy::checked_mul<std::size_t>(plan.decode_rows().size(), n_hidden);
        if (!hidden_floats.has_value()) {
            return fail_with(MtpErrorCode::InvalidArgument, "MTP decode batch size overflows");
        }
        if (auto prep = prepare_sync_scratch(plan, input, *hidden_floats, scratch);
            !prep.has_value()) {
            return std::unexpected(std::move(prep).error());
        }

        const LlamaBatchExtPtr batch{llama_batch_ext_init(handles.mtp_ctx)};
        if (batch == nullptr) {
            return std::unexpected(MtpFailure::out_of_memory());
        }
        NextnDepthScope depth_scope{handles.mtp_ctx, caps.depth};
        const llama_seq_id seq_id = std::to_underlying(handles.sequence_id);
        const bool chains_heads = (plan.chaining_mode() != skippy::MtpChainingMode::SingleHead);
        const bool chain_at_same_position =
            (plan.chaining_mode() == skippy::MtpChainingMode::ChainedSamePosition);
        llama_synchronize(handles.target_ctx);

        if (auto pop_res = populate_sync_batch(batch.get(), plan,
                                               SyncBatchView{
                                                   .target_ctx = handles.target_ctx,
                                                   .seq_id = seq_id,
                                                   .token_ids = scratch.batch_tokens_,
                                                   .input_embeddings = input.input_embeddings,
                                                   .n_input = n_input,
                                                   .pending_or_zero = state.seed_hidden(),
                                                   .override_hidden = {},
                                                   .n_hidden = n_hidden,
                                                   .target_row_offset = input.target_row_offset,
                                               });
            !pop_res.has_value()) {
            return std::unexpected(std::move(pop_res).error());
        }

        std::expected<void, MtpFailure> decode_status{};
        (void)std::ranges::any_of(
            std::views::iota(std::uint32_t{0}, plan.sync_depth_count()), [&](std::uint32_t depth) {
                if (chains_heads) {
                    remove_sequence_from(handles.mtp_ctx, handles.sequence_id,
                                         to_i32(plan.decode_start_pos()));
                    depth_scope.select(depth);
                }
                if (llama_process(handles.mtp_ctx, LLAMA_PROCESS_TYPE_DECODE, batch.get()) != 0) {
                    state.invalidate_prefix();
                    decode_status = fail_with(MtpErrorCode::DecodeFailed,
                                              "llama_process failed for MTP sidecar sync");
                    return true;
                }
                if (!chains_heads || depth + 1U == plan.sync_depth_count() ||
                    !chain_at_same_position) {
                    return false;
                }
                if (auto adv = advance_chained_same_pos_sync(handles, input, plan, batch.get(),
                                                             n_input, state, scratch);
                    !adv.has_value()) {
                    decode_status = std::unexpected(std::move(adv).error());
                    return true;
                }
                return false;
            });
        if (!decode_status.has_value()) {
            return std::unexpected(std::move(decode_status).error());
        }
        state.complete_sync(plan.result_next_pos(), false);
        return {};
    }

    struct ChainedBatchTarget {
        llama_seq_id seq_id = 0;
        llama_pos resume_pos = 0;
        std::size_t n_hidden = 0;
    };

    [[nodiscard]] static bool populate_chained_rows_batch(llama_batch_ext* batch,
                                                          const ChainedBatchTarget& target,
                                                          const MtpScratch& scratch) noexcept {
        llama_batch_ext_clear(batch);
        const std::size_t n_rows = scratch.prefix_tokens_.size();
        return !std::ranges::any_of(std::views::iota(std::size_t{0}, n_rows), [&](std::size_t row) {
            const std::int32_t idx =
                llama_batch_ext_add_token(batch, target.seq_id, scratch.prefix_tokens_[row]);
            const auto row_i32 =
                static_cast<llama_pos>(row); // bounded by: row <= kMtpMaxDraftTokens
            const llama_pos pos = target.resume_pos + row_i32;
            const std::span<const float> h_slice =
                std::span<const float>{scratch.prefix_hidden_}.subspan(row * target.n_hidden,
                                                                       target.n_hidden);
            return idx < 0 || !llama_batch_ext_set_pos(batch, idx, &pos) ||
                   !llama_batch_ext_set_output_logits(batch, idx, row + 1U == n_rows) ||
                   !llama_batch_ext_set_embd_state(batch, idx,
                                                   one_embd_row(h_slice.data(), target.n_hidden));
        });
    }

    [[nodiscard]] static std::expected<skippy::MtpDraftProposal, MtpFailure>
    propose_chained_rows(const MtpTargetHandles& handles, const MtpProposeRequest& request,
                         const skippy::MtpRuntimeCapabilities& caps,
                         const skippy::MtpProposePlan& plan, skippy::MtpPrefixState& state,
                         MtpScratch& scratch, llama_batch_ext* batch) noexcept {
        const std::size_t n_hidden = state.hidden_width().as_size();
        const std::size_t draft_limit = plan.draft_limit().tokens();
        try {
            scratch.prefix_tokens_.assign(1U, static_cast<llama_token>(request.predicted_token));
            scratch.prefix_tokens_.reserve(draft_limit + 1U);
            scratch.prefix_hidden_.assign(state.pending_hidden().begin(),
                                          state.pending_hidden().end());
            scratch.prefix_hidden_.reserve((draft_limit + 1U) * n_hidden);
        } catch (const std::bad_alloc&) {
            return std::unexpected(MtpFailure::out_of_memory());
        } catch (...) {
            return fail_with(MtpErrorCode::DecodeFailed, "failed to prepare chained MTP scratch");
        }

        const llama_model* const mtp_model = llama_get_model(handles.mtp_ctx);
        const ChainedBatchTarget target{
            .seq_id = std::to_underlying(handles.sequence_id),
            .resume_pos = to_i32(plan.resume_pos()),
            .n_hidden = n_hidden,
        };
        NextnDepthScope depth_scope{handles.mtp_ctx, caps.depth};
        std::int64_t elapsed_us = 0;
        std::expected<void, MtpFailure> step_status{};

        (void)std::ranges::any_of(
            std::views::iota(std::size_t{0}, draft_limit), [&](std::size_t depth) {
                const std::size_t n_rows = scratch.prefix_tokens_.size();
                if (!populate_chained_rows_batch(batch, target, scratch)) {
                    step_status = fail_with(MtpErrorCode::DecodeFailed,
                                            "failed to build chained MTP proposal batch");
                    return true;
                }
                remove_sequence_from(handles.mtp_ctx, SequenceId{target.seq_id}, target.resume_pos);
                depth_scope.select(depth);
                const std::int64_t t_start_us = ggml_time_us();
                const std::int32_t rc =
                    llama_process(handles.mtp_ctx, LLAMA_PROCESS_TYPE_DECODE, batch);
                elapsed_us += ggml_time_us() - t_start_us;
                if (rc != 0) {
                    step_status = fail_with(MtpErrorCode::DecodeFailed,
                                            "llama_process failed for chained MTP proposal");
                    return true;
                }
                auto sampled = greedy_sample_with_scratch(mtp_model, handles.mtp_ctx, -1,
                                                          scratch.suppress_mask_);
                if (!sampled.has_value()) {
                    clear_mtp_state(handles, request.session_pos, state);
                    step_status = std::unexpected(std::move(sampled).error());
                    return true;
                }
                try {
                    scratch.sampled_tokens_.push_back(*sampled);
                    const auto tail_i32 =
                        static_cast<std::int32_t>(n_rows - 1U); // bounded by: <= 8
                    const float* const h_next =
                        llama_get_embeddings_nextn_ith(handles.mtp_ctx, tail_i32);
                    if (h_next == nullptr) {
                        return true;
                    }
                    if (depth + 1U < draft_limit) {
                        scratch.prefix_tokens_.push_back(static_cast<llama_token>(*sampled));
                        const std::span<const float> next_row{h_next, n_hidden};
                        scratch.prefix_hidden_.insert(scratch.prefix_hidden_.end(),
                                                      next_row.begin(), next_row.end());
                    }
                } catch (const std::bad_alloc&) {
                    step_status = std::unexpected(MtpFailure::out_of_memory());
                    return true;
                } catch (...) {
                    step_status = fail_with(MtpErrorCode::DecodeFailed,
                                            "failed to extend chained MTP proposal");
                    return true;
                }
                return false;
            });
        if (!step_status.has_value()) {
            return std::unexpected(std::move(step_status).error());
        }
        return finalize_draft_proposal(plan, target.resume_pos + 1, state, scratch, elapsed_us);
    }

    [[nodiscard]] static std::expected<skippy::MtpDraftProposal, MtpFailure>
    propose_single_row(const MtpTargetHandles& handles, const MtpProposeRequest& request,
                       const skippy::MtpRuntimeCapabilities& caps,
                       const skippy::MtpProposePlan& plan, skippy::MtpPrefixState& state,
                       MtpScratch& scratch, llama_batch_ext* batch) noexcept {
        const std::size_t n_hidden = state.hidden_width().as_size();
        const std::size_t draft_limit = plan.draft_limit().tokens();
        try {
            scratch.proposal_hidden_.assign(state.pending_hidden().begin(),
                                            state.pending_hidden().end());
        } catch (const std::bad_alloc&) {
            return std::unexpected(MtpFailure::out_of_memory());
        } catch (...) {
            return fail_with(MtpErrorCode::DecodeFailed, "failed to copy MTP proposal hidden seed");
        }

        const llama_model* const mtp_model = llama_get_model(handles.mtp_ctx);
        const llama_seq_id seq_id = std::to_underlying(handles.sequence_id);
        NextnDepthScope depth_scope{handles.mtp_ctx, caps.depth};
        auto cur_token = static_cast<llama_token>(request.predicted_token);
        llama_pos cur_pos = to_i32(plan.resume_pos());
        remove_sequence_from(handles.mtp_ctx, handles.sequence_id, cur_pos);
        std::int64_t elapsed_us = 0;
        std::expected<void, MtpFailure> step_status{};

        (void)std::ranges::any_of(
            std::views::iota(std::size_t{0}, draft_limit), [&](std::size_t depth) {
                depth_scope.select(depth);
                llama_batch_ext_clear(batch);
                const std::int32_t idx = llama_batch_ext_add_token(batch, seq_id, cur_token);
                if (idx < 0 || !llama_batch_ext_set_pos(batch, idx, &cur_pos) ||
                    !llama_batch_ext_set_output_logits(batch, idx, true) ||
                    !llama_batch_ext_set_embd_state(
                        batch, idx, one_embd_row(scratch.proposal_hidden_.data(), n_hidden))) {
                    step_status = fail_with(MtpErrorCode::DecodeFailed,
                                            "failed to build single-row MTP proposal batch");
                    return true;
                }
                const std::int64_t t_start_us = ggml_time_us();
                const std::int32_t rc =
                    llama_process(handles.mtp_ctx, LLAMA_PROCESS_TYPE_DECODE, batch);
                elapsed_us += ggml_time_us() - t_start_us;
                if (rc != 0) {
                    step_status = fail_with(MtpErrorCode::DecodeFailed,
                                            "llama_process failed for MTP sidecar proposal");
                    return true;
                }
                auto sampled = greedy_sample_with_scratch(mtp_model, handles.mtp_ctx, -1,
                                                          scratch.suppress_mask_);
                if (!sampled.has_value()) {
                    clear_mtp_state(handles, request.session_pos, state);
                    step_status = std::unexpected(std::move(sampled).error());
                    return true;
                }
                cur_token = static_cast<llama_token>(*sampled);
                try {
                    scratch.sampled_tokens_.push_back(*sampled);
                } catch (const std::bad_alloc&) {
                    step_status = std::unexpected(MtpFailure::out_of_memory());
                    return true;
                } catch (...) {
                    step_status =
                        fail_with(MtpErrorCode::SamplingFailed, "failed to record draft token");
                    return true;
                }
                if (plan.should_advance_pos()) {
                    ++cur_pos;
                }
                const float* const h_next = llama_get_embeddings_nextn_ith(handles.mtp_ctx, 0);
                if (h_next == nullptr) {
                    return true;
                }
                std::ranges::copy(std::span<const float>{h_next, n_hidden},
                                  scratch.proposal_hidden_.begin());
                return false;
            });
        if (!step_status.has_value()) {
            return std::unexpected(std::move(step_status).error());
        }
        return finalize_draft_proposal(plan, cur_pos, state, scratch, elapsed_us);
    }

    [[nodiscard]] static std::expected<void, MtpFailure>
    reserve_proposal_output(std::size_t draft_limit, MtpScratch& scratch) noexcept {
        try {
            scratch.sampled_tokens_.clear();
            scratch.sampled_tokens_.reserve(draft_limit);
            return {};
        } catch (const std::bad_alloc&) {
            return std::unexpected(MtpFailure::out_of_memory());
        } catch (...) {
            return fail_with(MtpErrorCode::SamplingFailed, "failed to allocate MTP output buffer");
        }
    }

}; // struct MtpEngine

// NOLINTEND(skippy-no-raw-pointer)

} // namespace detail

void MtpScratch::clear() noexcept {
    batch_tokens_.clear();
    prefix_tokens_.clear();
    prefix_hidden_.clear();
    proposal_hidden_.clear();
    sync_next_hidden_.clear();
    sampled_tokens_.clear();
    suppress_mask_.clear();
}

std::expected<skippy::MtpRuntimeCapabilities, MtpFailure>
inspect_mtp_capabilities(const MtpTargetHandles& handles) noexcept {
    if (auto ok = validate_handles(handles); !ok.has_value()) {
        return std::unexpected(std::move(ok).error());
    }
    // NOLINTBEGIN(skippy-no-raw-pointer): borrowed non-owning handles from public llama.h
    const llama_model* const target_model = llama_get_model(handles.target_ctx);
    if (target_model == nullptr) {
        return fail_with(MtpErrorCode::InvalidArgument, "target model is unavailable");
    }
    const auto target_hidden = skippy::MtpHiddenWidth::make(llama_model_n_embd_out(target_model));
    const auto target_input = skippy::MtpHiddenWidth::make(llama_model_n_embd(target_model));

    skippy::MtpRuntimeCapabilities caps{
        .has_mtp_context = handles.mtp_ctx != nullptr,
        .is_terminal_stage = handles.is_terminal_stage,
        .depth = skippy::MtpHeadDepth::single(),
        .is_inkling_arch = false,
        .ctx_other_matches_target = false,
        .target_hidden_width = target_hidden.has_value()
                                   ? std::optional<skippy::MtpHiddenWidth>{*target_hidden}
                                   : std::nullopt,
        .mtp_hidden_width = std::nullopt,
        .target_input_width = target_input.has_value()
                                  ? std::optional<skippy::MtpHiddenWidth>{*target_input}
                                  : std::nullopt,
    };

    if (handles.mtp_ctx != nullptr) {
        const llama_model* const mtp_model = llama_get_model(handles.mtp_ctx);
        if (mtp_model == nullptr) {
            return fail_with(MtpErrorCode::InvalidArgument, "MTP model is unavailable");
        }
        const auto depth = skippy::MtpHeadDepth::from_i32(llama_model_n_layer_nextn(mtp_model));
        if (!depth.has_value()) {
            return map_draft_error(depth.error());
        }
        caps.depth = *depth;
        caps.is_inkling_arch = read_inkling_arch(mtp_model);
        caps.ctx_other_matches_target =
            (llama_get_ctx_other(handles.mtp_ctx) == handles.target_ctx);
        const auto mtp_hidden = skippy::MtpHiddenWidth::make(llama_model_n_embd_out(mtp_model));
        if (mtp_hidden.has_value()) {
            caps.mtp_hidden_width = *mtp_hidden;
        }
    }
    // NOLINTEND(skippy-no-raw-pointer)
    return caps;
}

// NOLINTNEXTLINE(skippy-no-raw-pointer): borrowed non-owning llama_context handle
std::expected<void, MtpFailure> configure_nextn_embeddings(llama_context* ctx, bool enabled,
                                                           MtpNextnMaskMode mask_mode) noexcept {
    if (ctx == nullptr) {
        return fail_with(MtpErrorCode::InvalidArgument, "llama_context is required");
    }
    llama_set_embeddings_nextn(ctx, enabled, mask_mode == MtpNextnMaskMode::MaskedOnly);
    return {};
}

std::expected<bool, MtpFailure>
configure_nextn_device_transfer(const MtpDeviceTransferConfig& config) noexcept {
    if (config.target_ctx == nullptr || config.mtp_ctx == nullptr) {
        return fail_with(MtpErrorCode::InvalidArgument,
                         "target and MTP contexts are required for NextN device transfer");
    }
    if (!config.enabled) {
        (void)llama_set_ctx_state_src(config.mtp_ctx, nullptr);
        (void)llama_set_embeddings_nextn_dev(config.target_ctx, false);
        return false;
    }
    const bool enabled = llama_set_embeddings_nextn_dev(config.target_ctx, true) &&
                         llama_set_ctx_state_src(config.mtp_ctx, config.target_ctx);
    if (!enabled) {
        (void)llama_set_ctx_state_src(config.mtp_ctx, nullptr);
        (void)llama_set_embeddings_nextn_dev(config.target_ctx, false);
    }
    return enabled;
}

// NOLINTNEXTLINE(skippy-no-raw-pointer): borrowed non-owning llama_context handle
std::expected<void, MtpFailure> read_nextn_embeddings_rows(llama_context* ctx,
                                                           MtpNextnRowSlice slice,
                                                           std::span<float> out) noexcept {
    if (ctx == nullptr) {
        return fail_with(MtpErrorCode::InvalidArgument, "llama_context is required");
    }
    if (slice.row0 < 0 || slice.n_rows <= 0) {
        return fail_with(MtpErrorCode::InvalidArgument, "invalid NextN row slice");
    }
    // NOLINTNEXTLINE(skippy-no-raw-pointer): borrowed non-owning llama_model handle
    const llama_model* const model = llama_get_model(ctx);
    const auto width = model != nullptr
                           ? skippy::MtpHiddenWidth::make(llama_model_n_embd_out(model))
                           : std::unexpected(skippy::MtpDraftError::HiddenWidthMismatch);
    if (!width.has_value()) {
        return map_draft_error(width.error());
    }
    const auto n_rows = skippy::narrow<std::size_t>(slice.n_rows);
    const std::optional<std::size_t> required =
        n_rows.has_value() ? skippy::checked_mul<std::size_t>(*n_rows, width->as_size())
                           : std::nullopt;
    if (!required.has_value() || out.size() < *required) {
        return fail_with(MtpErrorCode::InvalidArgument,
                         "NextN row output buffer is smaller than requested slice");
    }
    if (!llama_get_embeddings_nextn_rows(ctx, slice.row0, slice.n_rows, out.data())) {
        return fail_with(MtpErrorCode::HiddenStateUnavailable,
                         "NextN device hidden rows are unavailable");
    }
    return {};
}

// NOLINTNEXTLINE(skippy-no-raw-pointer): borrowed non-owning llama_context handle
std::expected<void, MtpFailure> write_nextn_embeddings_rows(llama_context* ctx,
                                                            MtpNextnRowSlice slice,
                                                            std::span<const float> data) noexcept {
    if (ctx == nullptr) {
        return fail_with(MtpErrorCode::InvalidArgument, "llama_context is required");
    }
    if (slice.row0 < 0 || slice.n_rows <= 0) {
        return fail_with(MtpErrorCode::InvalidArgument, "invalid NextN row slice");
    }
    // NOLINTNEXTLINE(skippy-no-raw-pointer): borrowed non-owning llama_model handle
    const llama_model* const model = llama_get_model(ctx);
    const auto width = model != nullptr
                           ? skippy::MtpHiddenWidth::make(llama_model_n_embd_out(model))
                           : std::unexpected(skippy::MtpDraftError::HiddenWidthMismatch);
    if (!width.has_value()) {
        return map_draft_error(width.error());
    }
    const auto n_rows = skippy::narrow<std::size_t>(slice.n_rows);
    const std::optional<std::size_t> required =
        n_rows.has_value() ? skippy::checked_mul<std::size_t>(*n_rows, width->as_size())
                           : std::nullopt;
    if (!required.has_value() || data.size() < *required) {
        return fail_with(MtpErrorCode::InvalidArgument,
                         "NextN row input buffer is smaller than requested slice");
    }
    if (!llama_set_embeddings_nextn_rows(ctx, slice.row0, slice.n_rows, data.data())) {
        return fail_with(MtpErrorCode::HiddenStateUnavailable,
                         "failed to write NextN device hidden rows");
    }
    return {};
}

// NOLINTBEGIN(skippy-no-raw-pointer): borrowed non-owning llama_model and llama_context handles
std::expected<skippy::Token, MtpFailure> greedy_sample_context(const llama_model* model,
                                                               llama_context* ctx,
                                                               std::int32_t row_index) noexcept {
    std::vector<std::uint8_t> suppress_mask;
    return greedy_sample_with_scratch(model, ctx, row_index, suppress_mask);
}

std::expected<skippy::Token, MtpFailure> greedy_sample_context(const llama_model* model,
                                                               llama_context* ctx,
                                                               std::int32_t row_index,
                                                               MtpScratch& scratch) noexcept {
    return greedy_sample_with_scratch(model, ctx, row_index, scratch.suppress_mask_);
}

bool model_is_inkling(const llama_model* model) noexcept { return read_inkling_arch(model); }
// NOLINTEND(skippy-no-raw-pointer)

void clear_mtp_context_sequence(const MtpTargetHandles& handles) noexcept {
    if (handles.mtp_ctx != nullptr && handles.is_terminal_stage &&
        handles.mtp_ctx != handles.target_ctx) {
        if (const auto valid_seq = skippy::ValidSequenceId::parse(handles.sequence_id)) {
            remove_sequence_range(handles.mtp_ctx, skippy::SequenceTarget::one(*valid_seq),
                                  skippy::PositionRange::all());
        }
    }
}

void clear_mtp_state(const MtpTargetHandles& handles, skippy::SessionPosition session_pos,
                     skippy::MtpPrefixState& state) noexcept {
    state.clear(session_pos);
    clear_mtp_context_sequence(handles);
}

void trim_mtp_state(const MtpTargetHandles& handles, skippy::SessionPosition token_count,
                    skippy::MtpPrefixState& state) noexcept {
    const auto caps = inspect_mtp_capabilities(handles);
    if (!caps.has_value() || !caps->available()) {
        clear_mtp_state(handles, token_count, state);
        return;
    }
    const bool single_head = caps->depth.count() == 1U;
    const bool shares_target_memory = caps->shares_target_memory();
    if (state.apply_trim(token_count, single_head, shares_target_memory) ==
        skippy::MtpTrimDecision::ClearAll) {
        if (handles.mtp_ctx != nullptr && handles.is_terminal_stage) {
            if (const auto valid_seq = skippy::ValidSequenceId::parse(handles.sequence_id)) {
                remove_sequence_range(handles.mtp_ctx, skippy::SequenceTarget::one(*valid_seq),
                                      skippy::PositionRange::all());
            }
        }
        return;
    }
    remove_sequence_from(handles.mtp_ctx, handles.sequence_id, to_i32(token_count));
}

std::expected<void, MtpFailure> sync_target_inputs(const MtpTargetHandles& handles,
                                                   const MtpSyncInput& input,
                                                   skippy::MtpPrefixState& state,
                                                   MtpScratch& scratch) noexcept {
    auto caps = inspect_mtp_capabilities(handles);
    if (!caps.has_value()) {
        return std::unexpected(std::move(caps).error());
    }
    if (!caps->available()) {
        return {};
    }
    MtpSyncInput effective_input = input;
    if (effective_input.token_ids.empty() && effective_input.input_embeddings.empty() &&
        handles.target_ctx != nullptr) {
        // NOLINTBEGIN(skippy-no-raw-pointer): temporary non-owning view owned by target_ctx until call completes
        const float* ext_data = nullptr;
        std::size_t ext_floats = 0;
        if (llama_context_take_external_mtp_embeddings(handles.target_ctx, &ext_data,
                                                       &ext_floats) &&
            ext_data != nullptr && ext_floats > 0U) {
            effective_input.input_embeddings = std::span<const float>{ext_data, ext_floats};
        }
        // NOLINTEND(skippy-no-raw-pointer)
    }
    std::expected<skippy::MtpSyncPlan, skippy::MtpDraftError> plan_res =
        std::unexpected(skippy::MtpDraftError::Unavailable);
    try {
        plan_res = skippy::MtpSyncPlan::make(skippy::MtpSyncSpec{
            .capabilities = *caps,
            .token_start = effective_input.token_start,
            .token_ids = effective_input.token_ids,
            .has_input_embeddings = !effective_input.input_embeddings.empty(),
            .token_count = effective_input.token_count,
            .prefix_valid = state.prefix_valid(),
            .has_pending_hidden = state.has_pending_hidden(),
            .next_pos = state.next_pos(),
            .pending_draft = state.pending_draft(),
        });
    } catch (const std::bad_alloc&) {
        return std::unexpected(MtpFailure::out_of_memory());
    } catch (...) {
        return fail_with(MtpErrorCode::DecodeFailed, "failed to plan MTP sidecar sync");
    }
    if (!plan_res.has_value()) {
        return map_draft_error(plan_res.error());
    }
    const skippy::MtpSyncPlan& plan = *plan_res;
    if (plan.action() == skippy::MtpSyncAction::NoOp) {
        return {};
    }
    if (caps->target_hidden_width != state.hidden_width()) {
        return fail_with(MtpErrorCode::HiddenWidthMismatch,
                         "MTP prefix state hidden width does not match model");
    }
    if (plan.should_prune_memory()) {
        remove_sequence_from(handles.mtp_ctx, handles.sequence_id, to_i32(plan.prune_from_pos()));
    }
    state.clear_pending_draft();

    if (plan.action() == skippy::MtpSyncAction::PrimePendingHidden) {
        if (auto cap = capture_last_and_recent(handles.target_ctx, effective_input.token_count,
                                               effective_input.token_start,
                                               effective_input.target_row_offset, state);
            !cap.has_value()) {
            return std::unexpected(std::move(cap).error());
        }
        state.complete_prime_sync(plan.result_next_pos());
        return {};
    }

    if (plan.should_decode_sidecar()) {
        if (auto sync_res = detail::MtpEngine::execute_sidecar_sync(handles, *caps, effective_input,
                                                                    plan, state, scratch);
            !sync_res.has_value()) {
            return std::unexpected(std::move(sync_res).error());
        }
    }

    if (auto cap = capture_last_and_recent(handles.target_ctx, effective_input.token_count,
                                           effective_input.token_start,
                                           effective_input.target_row_offset, state);
        !cap.has_value()) {
        return std::unexpected(std::move(cap).error());
    }
    state.complete_sync(plan.result_next_pos(), plan.reprime_prefix());
    return {};
}

std::expected<skippy::MtpDraftProposal, MtpFailure>
propose_next_draft(const MtpTargetHandles& handles, const MtpProposeRequest& request,
                   skippy::MtpPrefixState& state, MtpScratch& scratch) noexcept {
    auto caps = inspect_mtp_capabilities(handles);
    if (!caps.has_value()) {
        return std::unexpected(std::move(caps).error());
    }
    const auto plan_res = skippy::MtpProposePlan::make(skippy::MtpProposeSpec{
        .capabilities = *caps,
        .prefix_valid = state.prefix_valid(),
        .has_pending_hidden = state.has_pending_hidden(),
        .pending_hidden_size = state.pending_hidden().size(),
        .predicted_token = request.predicted_token,
        .max_draft_tokens = request.max_draft_tokens,
        .resume_pos = request.session_pos,
    });
    if (!plan_res.has_value()) {
        return map_draft_error(plan_res.error());
    }
    const skippy::MtpProposePlan plan = *plan_res;
    if (plan.mode() == skippy::MtpProposeMode::Skip) {
        return skippy::MtpDraftProposal::unavailable();
    }

    // NOLINTBEGIN(skippy-no-raw-pointer): borrowed non-owning C ABI handles from public llama.h
    const LlamaBatchExtPtr batch{llama_batch_ext_init(handles.mtp_ctx)};
    if (batch == nullptr) {
        return std::unexpected(MtpFailure::out_of_memory());
    }
    if (auto res = detail::MtpEngine::reserve_proposal_output(plan.draft_limit().tokens(), scratch);
        !res.has_value()) {
        return std::unexpected(std::move(res).error());
    }
    if (plan.mode() == skippy::MtpProposeMode::ChainedPrefixRows) {
        return detail::MtpEngine::propose_chained_rows(handles, request, *caps, plan, state,
                                                       scratch, batch.get());
    }
    return detail::MtpEngine::propose_single_row(handles, request, *caps, plan, state, scratch,
                                                 batch.get());
    // NOLINTEND(skippy-no-raw-pointer)
}

std::expected<skippy::MtpDraftProposal, MtpFailure>
propose_after_row(const MtpTargetHandles& handles, const MtpProposeAfterRowRequest& request,
                  skippy::MtpPrefixState& state, MtpScratch& scratch) noexcept {
    auto caps = inspect_mtp_capabilities(handles);
    if (!caps.has_value()) {
        return std::unexpected(std::move(caps).error());
    }
    const auto plan_res = skippy::MtpProposePlan::make_after_row(skippy::MtpProposeAfterRowSpec{
        .base =
            skippy::MtpProposeSpec{
                .capabilities = *caps,
                .prefix_valid = state.prefix_valid(),
                .has_pending_hidden = state.has_pending_hidden(),
                .pending_hidden_size = state.pending_hidden().size(),
                .predicted_token = request.predicted_token,
                .max_draft_tokens = request.max_draft_tokens,
                .resume_pos = request.verified_end,
            },
        .token_start = request.token_start,
        .anchor_row = request.anchor_row,
        .verified_end = request.verified_end,
    });
    if (!plan_res.has_value()) {
        return map_draft_error(plan_res.error());
    }
    const skippy::MtpProposePlan plan = *plan_res;
    if (plan.mode() == skippy::MtpProposeMode::Skip) {
        return skippy::MtpDraftProposal::unavailable();
    }
    if (plan.needs_trim_before_propose()) {
        trim_mtp_state(handles, plan.resume_pos(), state);
        if (!state.has_pending_hidden()) {
            return skippy::MtpDraftProposal::unavailable();
        }
    }
    return propose_next_draft(handles,
                              MtpProposeRequest{
                                  .predicted_token = request.predicted_token,
                                  .max_draft_tokens = request.max_draft_tokens,
                                  .session_pos = plan.resume_pos(),
                              },
                              state, scratch);
}

// NOLINTBEGIN(skippy-no-raw-pointer): borrowed non-owning llama_context handles
llama_context* companion_mtp_context(const llama_context* target_ctx) noexcept {
    return llama_context_mtp_context(target_ctx);
}

std::expected<void, MtpFailure> configure_external_mtp_capture(llama_context* ctx,
                                                               bool enabled) noexcept {
    if (ctx == nullptr) {
        return fail_with(MtpErrorCode::InvalidArgument, "llama_context is required");
    }
    llama_context_set_external_mtp_capture(ctx, enabled);
    return {};
}

std::expected<std::vector<float>, MtpFailure>
take_external_mtp_embeddings(llama_context* ctx) noexcept {
    if (ctx == nullptr) {
        return fail_with(MtpErrorCode::InvalidArgument, "llama_context is required");
    }
    const float* data = nullptr;
    std::size_t floats = 0;
    if (!llama_context_take_external_mtp_embeddings(ctx, &data, &floats) || data == nullptr ||
        floats == 0U) {
        return std::vector<float>{};
    }
    try {
        return std::vector<float>(data, data + floats);
    } catch (const std::bad_alloc&) {
        return std::unexpected(MtpFailure::out_of_memory());
    } catch (...) {
        return fail_with(MtpErrorCode::HiddenStateUnavailable,
                         "failed to copy external MTP embeddings");
    }
}
// NOLINTEND(skippy-no-raw-pointer)

} // namespace skippy::llama
