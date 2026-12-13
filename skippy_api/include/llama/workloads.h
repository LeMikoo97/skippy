#pragma once

// Borrowed-context non-chat workloads (workload_info, embed, rerank,
// encode_prompt) over caller-owned `llama_model` and `llama_context` pointers.
//
// Ownership: all functions borrow caller-owned `llama_model` and
// `llama_context` handles for the duration of the call only; none retains
// pointers or assumes ownership. `BorrowedWorkloadFailure` owns its error
// message string.

#include "../types.h"
#include "../workload.h"
#include "llama.h"

#include <cstddef>
#include <cstdint>
#include <expected>
#include <span>
#include <string>
#include <string_view>

namespace skippy::llama {

/// Why a borrowed-context workload call failed.
enum class BorrowedWorkloadErrorCode : std::uint8_t {
    InvalidArgument,
    Unsupported,
    ModelError,
    RuntimeError,
    BufferTooSmall,
};

/// A borrowed-context workload failure and the message that explains it.
struct BorrowedWorkloadFailure {
    BorrowedWorkloadErrorCode code = BorrowedWorkloadErrorCode::InvalidArgument;
    std::string message;
};

/// Result of scoring a query/document pair with a borrowed reranker context.
struct BorrowedRerankResult {
    float score = 0.0F;
    std::size_t token_count = 0;
};

/// Batch capacity limits for one packed embedding decode (`borrowed_session_embed_batch`).
struct BorrowedEmbedBatchLimits {
    std::size_t max_inputs = 0;
    std::size_t max_tokens = 0;
};

/// Lane sequence and active lane count targeting one packed embedding decode.
struct BorrowedEmbedTarget {
    llama_seq_id seq_id = 0;
    std::uint32_t lane_count = 1;
};

// NOLINTBEGIN(skippy-no-raw-pointer): borrowed non-owning llama_model/llama_context pointers from FFI caller

/// Classifies `model` and `ctx` into a `WorkloadInfo` matching the non-chat
/// workload ABI.
[[nodiscard]] std::expected<WorkloadInfo, BorrowedWorkloadFailure>
borrowed_model_workload_info(const llama_model* model, const llama_context* ctx);

/// Decodes `token_ids` on `ctx` for sequence `seq_id`, L2-normalises the
/// resulting embedding into `output`, and returns the model's output dimension.
[[nodiscard]] std::expected<std::size_t, BorrowedWorkloadFailure>
borrowed_session_embed(const llama_model* model, llama_context* ctx, llama_seq_id seq_id,
                       std::span<const Token> token_ids, std::span<float> output);

/// Reports how many inputs and summed tokens one packed embedding decode admits
/// for a stage configured with `lane_count` lanes.
[[nodiscard]] std::expected<BorrowedEmbedBatchLimits, BorrowedWorkloadFailure>
borrowed_session_embed_batch_capacity(const llama_model* model, const llama_context* ctx,
                                      std::uint32_t lane_count);

/// Decodes `token_counts.size()` packed inputs concatenated in `token_ids` in
/// one native pass, L2-normalising each row into `output`, and returns the
/// per-vector dimension count.
[[nodiscard]] std::expected<std::size_t, BorrowedWorkloadFailure>
borrowed_session_embed_batch(const llama_model* model, llama_context* ctx,
                             BorrowedEmbedTarget target, std::span<const Token> token_ids,
                             std::span<const std::size_t> token_counts, std::span<float> output);

/// Renders and tokenises a rerank prompt for `query` and `document`, decodes
/// it on `ctx` for `seq_id`, and returns the classifier score and token count.
[[nodiscard]] std::expected<BorrowedRerankResult, BorrowedWorkloadFailure>
borrowed_session_rerank(const llama_model* model, llama_context* ctx, llama_seq_id seq_id,
                        std::string_view query, std::string_view document);

/// Encodes `token_ids` on an encoder-decoder `ctx` and returns the decoder's
/// start token (`llama_model_decoder_start_token` falling back to BOS).
[[nodiscard]] std::expected<Token, BorrowedWorkloadFailure>
borrowed_session_encode_prompt(const llama_model* model, llama_context* ctx,
                               std::span<const Token> token_ids);

// NOLINTEND(skippy-no-raw-pointer)

} // namespace skippy::llama
