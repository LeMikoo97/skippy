#pragma once

// DiffusionGemma system-one label reads over borrowed `llama_model` and
// `llama_context` pointers.
//
// Ownership: `system_one_canvas_length` and `system_one_read` borrow caller-owned
// `llama_model` and `llama_context` handles for the duration of the call only;
// neither retains pointers or assumes ownership.

#include "../system_one.h"
#include "../types.h"
#include "llama.h"

#include <cstddef>
#include <cstdint>
#include <expected>
#include <span>
#include <utility>
#include <vector>

namespace skippy::llama {

/// Typed forward phase for DiffusionGemma prompt-KV caching.
enum class DiffusionPhase : std::uint8_t {
    Unified = LLAMA_DIFFUSION_PHASE_UNIFIED,
    Prefill = LLAMA_DIFFUSION_PHASE_PREFILL,
    Decode = LLAMA_DIFFUSION_PHASE_DECODE,
};

[[nodiscard]] constexpr llama_diffusion_phase to_native(DiffusionPhase phase) noexcept {
    switch (phase) {
    case DiffusionPhase::Unified: return LLAMA_DIFFUSION_PHASE_UNIFIED;
    case DiffusionPhase::Prefill: return LLAMA_DIFFUSION_PHASE_PREFILL;
    case DiffusionPhase::Decode: return LLAMA_DIFFUSION_PHASE_DECODE;
    }
    std::unreachable();
}

static_assert(std::to_underlying(DiffusionPhase::Unified) == 0);
static_assert(std::to_underlying(DiffusionPhase::Prefill) == 1);
static_assert(std::to_underlying(DiffusionPhase::Decode) == 2);

// NOLINTBEGIN(skippy-no-raw-pointer): borrowed non-owning llama_model/llama_context pointers from FFI caller

/// Returns `diffusion.canvas_length` for a DiffusionGemma model, or
/// `SystemOneErrorCode::Unsupported` / `SystemOneErrorCode::ModelError`.
[[nodiscard]] std::expected<std::size_t, SystemOneFailure>
system_one_canvas_length(const llama_model* model);

/// Runs a single zero-self-conditioning DiffusionGemma read and returns
/// normalized label probabilities aligned 1-to-1 with `label_token_ids`.
[[nodiscard]] std::expected<std::vector<float>, SystemOneFailure>
system_one_read(llama_model* model, llama_context* ctx, llama_seq_id seq_id,
                std::span<const Token> prompt_tokens, std::span<const Token> canvas_tokens,
                std::span<const Token> label_token_ids, std::span<const SystemOneSlot> slots);

// NOLINTEND(skippy-no-raw-pointer)

} // namespace skippy::llama
