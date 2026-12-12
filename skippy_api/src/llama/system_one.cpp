#include "llama/system_one.h"

#include "llama/batch_limit.h"
#include "llama/context_capacity.h"
#include "llama/decode_checked.h"
#include "skippy/narrow.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <limits>
#include <ranges>
#include <span>
#include <string>
#include <utility>
#include <vector>

namespace skippy::llama {
namespace {

[[nodiscard]] std::unexpected<SystemOneFailure> fail(SystemOneErrorCode code, std::string message) {
    return std::unexpected(SystemOneFailure{.code = code, .message = std::move(message)});
}

// NOLINTBEGIN(skippy-no-raw-pointer): borrowed llama_model and llama_context pointers restored via RAII on scope exit
class DiffusionResetGuard {
public:
    explicit DiffusionResetGuard(llama_model* model, llama_context* ctx) noexcept
        : model_(model), ctx_(ctx),
          prev_causal_attn_(ctx != nullptr ? llama_get_causal_attn(ctx) : true) {}

    ~DiffusionResetGuard() {
        if (ctx_ != nullptr) {
            llama_synchronize(ctx_);
            llama_set_causal_attn(ctx_, prev_causal_attn_);
        }
        if (model_ != nullptr) {
            llama_diffusion_set_sc(model_, nullptr, 0.0F, 1.0F, false);
            llama_diffusion_set_phase(model_, to_native(DiffusionPhase::Unified), 0, 0);
        }
    }

    DiffusionResetGuard(const DiffusionResetGuard&) = delete;
    DiffusionResetGuard& operator=(const DiffusionResetGuard&) = delete;
    DiffusionResetGuard(DiffusionResetGuard&&) = delete;
    DiffusionResetGuard& operator=(DiffusionResetGuard&&) = delete;

private:
    llama_model* model_;
    llama_context* ctx_;
    bool prev_causal_attn_;
};
// NOLINTEND(skippy-no-raw-pointer)

class LlamaBatchGuard {
public:
    explicit LlamaBatchGuard(std::int32_t capacity) noexcept {
#ifdef __clang__
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
#elifdef __GNUC__
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wdeprecated-declarations"
#endif
        batch_ = llama_batch_init(capacity, 0, 1);
#ifdef __clang__
#pragma clang diagnostic pop
#elifdef __GNUC__
#pragma GCC diagnostic pop
#endif
    }

    ~LlamaBatchGuard() {
#ifdef __clang__
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
#elifdef __GNUC__
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wdeprecated-declarations"
#endif
        llama_batch_free(batch_);
#ifdef __clang__
#pragma clang diagnostic pop
#elifdef __GNUC__
#pragma GCC diagnostic pop
#endif
    }

    LlamaBatchGuard(const LlamaBatchGuard&) = delete;
    LlamaBatchGuard& operator=(const LlamaBatchGuard&) = delete;
    LlamaBatchGuard(LlamaBatchGuard&&) = delete;
    LlamaBatchGuard& operator=(LlamaBatchGuard&&) = delete;

    [[nodiscard]] llama_batch& get() noexcept { return batch_; }

private:
    llama_batch batch_{};
};

// NOLINTBEGIN(skippy-no-raw-pointer): borrowed non-owning llama_model/llama_context pointers and logits views

[[nodiscard]] std::expected<void, DecodeStatus> decode_batch(llama_context* ctx,
                                                             llama_batch& batch) noexcept {
    return decode_checked(ctx, batch);
}

struct PreparedSystemOneRead {
    SystemOneReadPlan plan;
    std::int32_t prompt_count = 0;
    std::int32_t canvas_count = 0;
    std::size_t vocab_size = 0;
    std::size_t capped_ubatch = 0;
    std::int32_t batch_capacity = 0;
};

[[nodiscard]] std::expected<PreparedSystemOneRead, SystemOneFailure>
prepare_system_one_read(const llama_model* model, const llama_context* ctx,
                        std::span<const Token> prompt_tokens, std::span<const Token> canvas_tokens,
                        std::span<const Token> label_token_ids,
                        std::span<const SystemOneSlot> slots) {
    if (model == nullptr || ctx == nullptr || prompt_tokens.empty() || canvas_tokens.empty() ||
        label_token_ids.empty() || slots.empty()) {
        return fail(SystemOneErrorCode::InvalidArgument,
                    "model, ctx, prompt, canvas, labels, and slots are required");
    }
    const auto expected_canvas_len = system_one_canvas_length(model);
    if (!expected_canvas_len) {
        return std::unexpected(expected_canvas_len.error());
    }
    if (canvas_tokens.size() != *expected_canvas_len) {
        return fail(SystemOneErrorCode::InvalidArgument,
                    "canvas token count does not match diffusion.canvas_length");
    }

    const auto prompt_count_i32 = skippy::narrow<std::int32_t>(prompt_tokens.size());
    const auto canvas_count_i32 = skippy::narrow<std::int32_t>(canvas_tokens.size());
    if (!prompt_count_i32 || !canvas_count_i32) {
        return fail(SystemOneErrorCode::InvalidArgument,
                    "prompt or canvas token count exceeds int32_t range");
    }
    const auto total_ctx = static_cast<std::size_t>(ContextCapacity{*ctx}.total_ctx_tokens());
    if (prompt_tokens.size() > total_ctx ||
        canvas_tokens.size() > total_ctx - prompt_tokens.size()) {
        return fail(SystemOneErrorCode::InvalidArgument,
                    "system-one prompt and canvas exceed the native context capacity");
    }

    const std::size_t ubatch_size = std::max<std::size_t>(1, BatchLimit{*ctx}.ubatch());
    if (canvas_tokens.size() > ubatch_size) {
        return fail(SystemOneErrorCode::InvalidArgument,
                    "canvas length exceeds the configured native micro-batch size");
    }

    const llama_vocab* vocab = llama_model_get_vocab(model);
    if (vocab == nullptr) {
        return fail(SystemOneErrorCode::ModelError, "model vocabulary is unavailable");
    }
    const std::int32_t n_vocab = llama_vocab_n_tokens(vocab);
    const auto vocab_size = skippy::narrow<std::size_t>(n_vocab);
    if (!vocab_size || *vocab_size == 0) {
        return fail(SystemOneErrorCode::ModelError, "model vocabulary size is invalid");
    }

    auto plan = SystemOneReadPlan::make(canvas_tokens.size(), label_token_ids, slots, n_vocab);
    if (!plan) {
        return std::unexpected(plan.error());
    }

    const std::size_t max_i32_sz =
        skippy::narrow<std::size_t>(std::numeric_limits<std::int32_t>::max()).value_or(1);
    const std::size_t capped_ubatch = std::min(ubatch_size, max_i32_sz);
    const auto ubatch_i32 = skippy::narrow<std::int32_t>(capped_ubatch);
    if (!ubatch_i32) {
        return fail(SystemOneErrorCode::InvalidArgument, "micro-batch size exceeds int32_t range");
    }
    return PreparedSystemOneRead{
        .plan = std::move(*plan),
        .prompt_count = *prompt_count_i32,
        .canvas_count = *canvas_count_i32,
        .vocab_size = *vocab_size,
        .capped_ubatch = capped_ubatch,
        .batch_capacity = std::max(*ubatch_i32, *canvas_count_i32),
    };
}

[[nodiscard]] std::expected<void, SystemOneFailure>
prefill_prompt_chunks(llama_model* model, llama_context* ctx, llama_seq_id seq_id,
                      llama_batch& batch, const PreparedSystemOneRead& prepared,
                      std::span<const Token> prompt_tokens) {
    const std::size_t chunk_total =
        prompt_tokens.empty() ? 0 : ((prompt_tokens.size() - 1) / prepared.capped_ubatch) + 1;
    for (const std::size_t chunk_idx : std::views::iota(std::size_t{0}, chunk_total)) {
        const std::size_t prompt_offset = chunk_idx * prepared.capped_ubatch;
        const std::size_t chunk_count =
            std::min(prepared.capped_ubatch, prompt_tokens.size() - prompt_offset);
        const auto offset_i32 = skippy::narrow<std::int32_t>(prompt_offset);
        const auto chunk_i32 = skippy::narrow<std::int32_t>(chunk_count);
        if (!offset_i32 || !chunk_i32) {
            return fail(SystemOneErrorCode::InvalidArgument,
                        "prompt chunk offset or count exceeds int32_t range");
        }
        llama_diffusion_set_phase(model, to_native(DiffusionPhase::Prefill), prepared.prompt_count,
                                  *offset_i32);
        batch.n_tokens = *chunk_i32;
        for (const std::size_t idx : std::views::iota(std::size_t{0}, chunk_count)) {
            const auto pos = skippy::narrow<llama_pos>(prompt_offset + idx);
            if (!pos) {
                return fail(SystemOneErrorCode::InvalidArgument,
                            "prompt position exceeds llama_pos range");
            }
            batch.token[idx] = std::to_underlying(prompt_tokens[prompt_offset + idx]);
            batch.pos[idx] = *pos;
            batch.n_seq_id[idx] = 1;
            batch.seq_id[idx][0] = seq_id;
            batch.logits[idx] = (idx + 1 == chunk_count) ? 1 : 0;
        }
        if (const auto decoded = decode_batch(ctx, batch); !decoded.has_value()) {
            return fail(SystemOneErrorCode::RuntimeError,
                        std::string(describe_decode_status(decoded.error())));
        }
    }
    return {};
}

[[nodiscard]] std::expected<void, SystemOneFailure>
run_canvas_read(llama_model* model, llama_context* ctx, llama_seq_id seq_id, llama_batch& batch,
                const PreparedSystemOneRead& prepared, std::span<const Token> canvas_tokens) {
    llama_diffusion_set_phase(model, to_native(DiffusionPhase::Decode), prepared.prompt_count, 0);
    batch.n_tokens = prepared.canvas_count;
    const auto prompt_offset = skippy::narrow<std::size_t>(prepared.prompt_count);
    if (!prompt_offset) {
        return fail(SystemOneErrorCode::InvalidArgument, "prompt count is invalid");
    }
    for (const std::size_t idx : std::views::iota(std::size_t{0}, canvas_tokens.size())) {
        const auto pos = skippy::narrow<llama_pos>(*prompt_offset + idx);
        if (!pos) {
            return fail(SystemOneErrorCode::InvalidArgument,
                        "canvas position exceeds llama_pos range");
        }
        const auto canvas_u32 = skippy::narrow<std::uint32_t>(idx);
        batch.token[idx] = std::to_underlying(canvas_tokens[idx]);
        batch.pos[idx] = *pos;
        batch.n_seq_id[idx] = 1;
        batch.seq_id[idx][0] = seq_id;
        batch.logits[idx] = (canvas_u32 && prepared.plan.is_active_position(*canvas_u32)) ? 1 : 0;
    }
    if (const auto decoded = decode_batch(ctx, batch); !decoded.has_value()) {
        return fail(SystemOneErrorCode::RuntimeError,
                    std::string(describe_decode_status(decoded.error())));
    }
    llama_synchronize(ctx);
    return {};
}

[[nodiscard]] std::expected<std::vector<float>, SystemOneFailure>
score_canvas_slots(llama_context* ctx, const PreparedSystemOneRead& prepared,
                   std::span<const Token> label_token_ids) {
    std::vector<float> probabilities(label_token_ids.size(), 0.0F);
    for (const auto& slot : prepared.plan.slots()) {
        const auto canvas_ith = skippy::narrow<std::int32_t>(slot.canvas_position);
        if (!canvas_ith) {
            return fail(SystemOneErrorCode::InvalidArgument,
                        "canvas position exceeds int32_t range");
        }
        const float* raw_logits = llama_get_logits_ith(ctx, *canvas_ith);
        if (raw_logits == nullptr) {
            return fail(SystemOneErrorCode::RuntimeError,
                        "DiffusionGemma did not return logits for a requested canvas slot");
        }
        const std::span<const float> logits(raw_logits, prepared.vocab_size);
        const auto slot_labels =
            label_token_ids.subspan(slot.label_token_offset, slot.label_token_count);
        const auto slot_output = std::span<float>(probabilities)
                                     .subspan(slot.label_token_offset, slot.label_token_count);
        const auto scored = score_system_one_slot_logits(logits, slot_labels, slot_output);
        if (!scored) {
            return std::unexpected(scored.error());
        }
    }
    return probabilities;
}

// NOLINTEND(skippy-no-raw-pointer)

} // namespace

// NOLINTBEGIN(skippy-no-raw-pointer): borrowed non-owning llama_model/llama_context pointers

std::expected<std::size_t, SystemOneFailure> system_one_canvas_length(const llama_model* model) {
    if (model == nullptr) {
        return fail(SystemOneErrorCode::InvalidArgument, "model is required");
    }
    if (!llama_model_is_diffusion(model)) {
        return fail(SystemOneErrorCode::Unsupported,
                    "system-one reads require a DiffusionGemma model");
    }
    const std::int32_t raw_length = llama_diffusion_canvas_length(model);
    if (raw_length <= 0) {
        return fail(SystemOneErrorCode::ModelError,
                    "DiffusionGemma model does not declare a positive canvas length");
    }
    const auto canvas_length = skippy::narrow<std::size_t>(raw_length);
    if (!canvas_length) {
        return fail(SystemOneErrorCode::ModelError, "DiffusionGemma canvas length is out of range");
    }
    return *canvas_length;
}

std::expected<std::vector<float>, SystemOneFailure>
system_one_read(llama_model* model, llama_context* ctx, llama_seq_id seq_id,
                std::span<const Token> prompt_tokens, std::span<const Token> canvas_tokens,
                std::span<const Token> label_token_ids, std::span<const SystemOneSlot> slots) {
    auto prepared =
        prepare_system_one_read(model, ctx, prompt_tokens, canvas_tokens, label_token_ids, slots);
    if (!prepared) {
        return std::unexpected(prepared.error());
    }

    DiffusionResetGuard reset_guard{model, ctx};
    llama_synchronize(ctx);
    llama_set_causal_attn(ctx, false);
    llama_diffusion_set_sc(model, nullptr, 0.0F, 1.0F, false);

    LlamaBatchGuard batch_guard{prepared->batch_capacity};
    llama_batch& batch = batch_guard.get();
    if (batch.token == nullptr || batch.pos == nullptr || batch.n_seq_id == nullptr ||
        batch.seq_id == nullptr || batch.logits == nullptr) {
        return fail(SystemOneErrorCode::RuntimeError, "failed to allocate llama batch");
    }

    if (const auto prefilled =
            prefill_prompt_chunks(model, ctx, seq_id, batch, *prepared, prompt_tokens);
        !prefilled) {
        return std::unexpected(prefilled.error());
    }
    if (const auto decoded = run_canvas_read(model, ctx, seq_id, batch, *prepared, canvas_tokens);
        !decoded) {
        return std::unexpected(decoded.error());
    }
    return score_canvas_slots(ctx, *prepared, label_token_ids);
}

// NOLINTEND(skippy-no-raw-pointer)

} // namespace skippy::llama
