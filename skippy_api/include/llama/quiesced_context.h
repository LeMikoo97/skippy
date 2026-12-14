#pragma once

// Quiesced-context typestate and typed sequence/position wrappers (`C3`, `S6`).
//
// `QuiescedContext` has no public constructor, copy, or move operations: the
// only way to obtain one is `quiesce(llama_context&)`, which calls
// `llama_synchronize(&ctx)` so state exports, memory clears, device sampling,
// and sampler detachment cannot race in-flight backend work.
//
// Ownership: `QuiescedContext` borrows caller-owned `llama_context&` for the
// duration of the token's scope only and retains no owning handle.

#include "llama-state.h"
#include "llama.h"
#include "seq_range.h"
#include "skippy/narrow.h"

#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <type_traits>
#include <utility>
#include <variant>

namespace skippy::llama {

class QuiescedContext;

[[nodiscard]] inline QuiescedContext quiesce(llama_context& ctx) noexcept;

/// Linear token proving `llama_synchronize(&ctx)` ran in the current protocol
/// step before mutating or inspecting context state.
class QuiescedContext {
public:
    QuiescedContext(const QuiescedContext&) = delete;
    QuiescedContext& operator=(const QuiescedContext&) = delete;
    QuiescedContext(QuiescedContext&&) = delete;
    QuiescedContext& operator=(QuiescedContext&&) = delete;

    [[nodiscard]] llama_context& native() const noexcept { return ctx_; }

private:
    friend QuiescedContext quiesce(llama_context& ctx) noexcept;
    explicit constexpr QuiescedContext(llama_context& ctx) noexcept : ctx_(ctx) {}

    llama_context& ctx_;
};

static_assert(!std::is_default_constructible_v<QuiescedContext>);
static_assert(!std::is_copy_constructible_v<QuiescedContext>);
static_assert(!std::is_move_constructible_v<QuiescedContext>);
static_assert(!std::is_constructible_v<QuiescedContext, llama_context&>);

/// Synchronises any pending backend work on `ctx` and returns a typestate
/// token permitting quiesced context operations.
[[nodiscard]] inline QuiescedContext quiesce(llama_context& ctx) noexcept {
    llama_synchronize(&ctx);
    return QuiescedContext{ctx};
}

/// Clears all memory buffers attached to a quiesced context (`llama_memory_clear`).
inline void quiesced_memory_clear(const QuiescedContext& quiesced, bool data) noexcept {
    if (llama_get_memory(&quiesced.native()) != nullptr) {
        // NOLINTNEXTLINE(skippy-preceded-by): QuiescedContext typestate proves llama_synchronize ran in quiesce()
        llama_memory_clear(llama_get_memory(&quiesced.native()), data);
    }
}

/// Copies a sequence's native state bytes from a quiesced context (`llama_state_seq_get_data_ext`).
[[nodiscard]] inline std::size_t quiesced_state_seq_get_data(const QuiescedContext& quiesced,
                                                             std::span<std::byte> dst,
                                                             ValidSequenceId seq_id,
                                                             llama_state_seq_flags flags) noexcept {
    if (dst.empty()) return std::size_t{0};
    return llama_state_seq_get_data_ext(&quiesced.native(),
                                        reinterpret_cast<std::uint8_t*>(dst.data()), dst.size(),
                                        seq_id.raw(), flags);
}

/// Query slice for `quiesced_kv_page_export()`.
struct QuiescedKvPageSlice {
    std::int32_t layer_start = 0;
    std::int32_t layer_end = 0;
    std::uint64_t token_start = 0;
    std::uint64_t token_count = 0;
};

/// Exports or sizes a layer/token KV-page slice from a quiesced context (`llama_kv_page_export`).
[[nodiscard]] inline llama_state_status
quiesced_kv_page_export(const QuiescedContext& quiesced, ValidSequenceId seq_id,
                        QuiescedKvPageSlice slice, llama_kv_page_desc& out_desc,
                        std::span<std::byte> output, std::size_t& out_written,
                        std::span<char> err_buf) noexcept {
    return llama_kv_page_export(
        &quiesced.native(), seq_id.raw(), slice.layer_start, slice.layer_end, slice.token_start,
        slice.token_count, &out_desc, output.empty() ? nullptr : static_cast<void*>(output.data()),
        output.size(), &out_written, err_buf.empty() ? nullptr : err_buf.data(), err_buf.size());
}

/// Exports or sizes one composite KV-page component as a single page
/// (`llama_kv_page_export_component`).
[[nodiscard]] inline llama_state_status
quiesced_kv_page_export_component(const QuiescedContext& quiesced, ValidSequenceId seq_id,
                                  llama_kv_page_component_role role, QuiescedKvPageSlice slice,
                                  llama_kv_page_desc& out_desc, std::span<std::byte> output,
                                  std::size_t& out_written, std::span<char> err_buf) noexcept {
    return llama_kv_page_export_component(
        &quiesced.native(), seq_id.raw(), role, slice.layer_start, slice.layer_end,
        slice.token_start, slice.token_count, &out_desc,
        output.empty() ? nullptr : static_cast<void*>(output.data()), output.size(), &out_written,
        err_buf.empty() ? nullptr : err_buf.data(), err_buf.size());
}

/// Runs device-resident DiffusionGemma sampling after synchronising `ctx`
/// (`llama_diffusion_device_sample`).
[[nodiscard]] inline bool
quiesced_diffusion_device_sample(const QuiescedContext& quiesced, const llama_model& model,
                                 std::span<const float> uniforms, std::span<int> argmax,
                                 std::span<float> entropy, std::span<int> sampled,
                                 float inv_temp) noexcept {
    if (llama_get_model(&quiesced.native()) != &model) {
        return false;
    }
    if (uniforms.empty() || argmax.size() != uniforms.size() || entropy.size() != uniforms.size() ||
        sampled.size() != uniforms.size()) {
        return false;
    }
    const auto n_tokens = skippy::narrow<int>(uniforms.size());
    if (!n_tokens) return false;
    return llama_diffusion_device_sample(&model, uniforms.data(), argmax.data(), entropy.data(),
                                         sampled.data(), *n_tokens, inv_temp);
}

/// Attaches a non-null `llama_sampler` chain to a context sequence (`llama_set_sampler`).
[[nodiscard]] inline bool attach_context_sampler(llama_context& ctx, ValidSequenceId seq_id,
                                                 llama_sampler& sampler) noexcept {
    return llama_set_sampler(&ctx, seq_id.raw(), &sampler);
}

/// Detaches any backend sampler from a quiesced context sequence (`llama_set_sampler(...,
/// nullptr)`).
[[nodiscard]] inline bool detach_context_sampler(const QuiescedContext& quiesced,
                                                 ValidSequenceId seq_id) noexcept {
    return llama_set_sampler(&quiesced.native(), seq_id.raw(), nullptr);
}

/// Converts a tagged `SequenceTarget` into the native `llama_seq_id` (`-1` only at the ABI edge).
[[nodiscard]] constexpr llama_seq_id to_native_seq_id(SequenceTarget target) noexcept {
    if (const auto seq = target.sequence()) {
        return seq->raw();
    }
    return -1;
}

/// Converts a tagged `PositionRange` into native `[p0, p1)` bounds (`-1` only at the ABI edge).
[[nodiscard]] constexpr std::pair<llama_pos, llama_pos>
to_native_pos_range(PositionRange range) noexcept {
    const llama_pos p0 = range.start() ? range.start()->raw() : -1;
    const std::optional<TokenPosition> end = range.end_position();
    const llama_pos p1 = end ? end->raw() : -1;
    return {p0, p1};
}

/// Removes tokens from all memory attached to a quiesced context (`llama_memory_seq_rm`).
/// Contexts with no memory module (encoder-only or diffusion models) succeed as a no-op,
/// matching `llama_memory_seq_rm(nullptr, ...)`.
[[nodiscard]] inline bool quiesced_memory_seq_rm(const QuiescedContext& quiesced,
                                                 SequenceTarget seq, PositionRange range) noexcept {
    if (llama_memory_t const memory = llama_get_memory(&quiesced.native()); memory != nullptr) {
        const auto [p0, p1] = to_native_pos_range(range);
        return llama_memory_seq_rm(memory, to_native_seq_id(seq), p0, p1);
    }
    return true;
}

/// Removes tokens from attention KV memory attached to a quiesced context
/// (`llama_attention_seq_rm`).
[[nodiscard]] inline bool quiesced_attention_seq_rm(const QuiescedContext& quiesced,
                                                    SequenceTarget seq,
                                                    PositionRange range) noexcept {
    const auto [p0, p1] = to_native_pos_range(range);
    return llama_attention_seq_rm(&quiesced.native(), to_native_seq_id(seq), p0, p1);
}

/// Removes tokens from recurrent state memory attached to a quiesced context
/// (`llama_recurrent_seq_rm`).
[[nodiscard]] inline bool quiesced_recurrent_seq_rm(const QuiescedContext& quiesced,
                                                    SequenceTarget seq,
                                                    PositionRange range) noexcept {
    const auto [p0, p1] = to_native_pos_range(range);
    return llama_recurrent_seq_rm(&quiesced.native(), to_native_seq_id(seq), p0, p1);
}

} // namespace skippy::llama
