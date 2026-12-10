#include "llama/receipts_runtime.h"

#include "skippy/narrow.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <new>
#include <optional>
#include <span>
#include <string>
#include <utility>

namespace skippy::llama {
namespace {

constexpr std::size_t kErrBufSize = 512;

[[nodiscard]] constexpr ReceiptNativeErrorCode map_status(llama_receipt_status status) noexcept {
    switch (status) {
    case LLAMA_RECEIPT_INVALID_ARGUMENT: return ReceiptNativeErrorCode::InvalidArgument;
    case LLAMA_RECEIPT_UNSUPPORTED: return ReceiptNativeErrorCode::Unsupported;
    case LLAMA_RECEIPT_OK:
    case LLAMA_RECEIPT_RUNTIME_ERROR: return ReceiptNativeErrorCode::RuntimeError;
    }
    return ReceiptNativeErrorCode::RuntimeError;
}

[[nodiscard]] std::unexpected<ReceiptNativeFailure> make_failure(llama_receipt_status status,
                                                                 std::span<const char> err_buf) {
    const auto nul = std::ranges::find(err_buf, '\0');
    const std::size_t len = std::span<const char>{err_buf.begin(), nul}.size();
    return std::unexpected(ReceiptNativeFailure{
        .code = map_status(status),
        .message = std::string(err_buf.data(), len),
    });
}

template <typename Fn>
[[nodiscard]] auto invoke_void(Fn&& fn) noexcept -> std::expected<void, ReceiptNativeFailure> {
    try {
        std::array<char, kErrBufSize> err_buf{};
        const llama_receipt_status status = std::forward<Fn>(fn)(err_buf.data(), err_buf.size());
        if (status != LLAMA_RECEIPT_OK) {
            return make_failure(status, err_buf);
        }
        return {};
    } catch (const std::bad_alloc&) {
        return std::unexpected(ReceiptNativeFailure{
            .code = ReceiptNativeErrorCode::RuntimeError,
            .message = {},
        });
    } catch (...) {
        return std::unexpected(ReceiptNativeFailure{
            .code = ReceiptNativeErrorCode::RuntimeError,
            .message = {},
        });
    }
}

template <typename T, typename Fn>
[[nodiscard]] auto invoke_value(Fn&& fn) noexcept -> std::expected<T, ReceiptNativeFailure> {
    try {
        std::array<char, kErrBufSize> err_buf{};
        T out{};
        const llama_receipt_status status =
            std::forward<Fn>(fn)(&out, err_buf.data(), err_buf.size());
        if (status != LLAMA_RECEIPT_OK) {
            return make_failure(status, err_buf);
        }
        return out;
    } catch (const std::bad_alloc&) {
        return std::unexpected(ReceiptNativeFailure{
            .code = ReceiptNativeErrorCode::RuntimeError,
            .message = {},
        });
    } catch (...) {
        return std::unexpected(ReceiptNativeFailure{
            .code = ReceiptNativeErrorCode::RuntimeError,
            .message = {},
        });
    }
}

// NOLINTBEGIN(skippy-no-raw-pointer): borrowed C ABI pointers forwarded directly to llama-receipt.h

[[nodiscard]] std::expected<void, ReceiptNativeFailure> fail_message(ReceiptNativeErrorCode code,
                                                                     const char* message) noexcept {
    try {
        return std::unexpected(ReceiptNativeFailure{
            .code = code,
            .message = message != nullptr ? std::string{message} : std::string{},
        });
    } catch (const std::bad_alloc&) {
        return std::unexpected(ReceiptNativeFailure{
            .code = ReceiptNativeErrorCode::RuntimeError,
            .message = {},
        });
    } catch (...) {
        return std::unexpected(ReceiptNativeFailure{
            .code = ReceiptNativeErrorCode::RuntimeError,
            .message = {},
        });
    }
}

using ReplayFn = llama_receipt_status (*)(llama_context*, llama_receipt_scratch*,
                                          const llama_receipt_stage_input*, std::int32_t,
                                          const std::int32_t*, std::size_t,
                                          const llama_receipt_replay_step*, std::size_t,
                                          llama_receipt_ubatch_fn, void*, char*, std::size_t);

[[nodiscard]] std::expected<void, ReceiptNativeFailure>
run_replay(ReplayFn fn, llama_context* stage_ctx, ReceiptScratch& scratch,
           std::optional<llama_receipt_stage_input> stage_input, std::int32_t seq,
           std::span<const std::int32_t> layers, std::span<const llama_receipt_replay_step> steps,
           llama_receipt_ubatch_fn on_capture, void* user_data) noexcept {
    const llama_receipt_stage_input* const input_ptr = stage_input ? &*stage_input : nullptr;
    return invoke_void([&](char* err_buf, std::size_t err_cap) {
        return fn(stage_ctx, scratch.get(), input_ptr, seq, layers.data(), layers.size(),
                  steps.data(), steps.size(), on_capture, user_data, err_buf, err_cap);
    });
}

using EvalOpenedFn = llama_receipt_status (*)(llama_context*, llama_receipt_scratch*,
                                              const llama_receipt_stage_input*,
                                              const llama_receipt_glue_request*,
                                              llama_receipt_ubatch_fn, void*, char*, std::size_t);

[[nodiscard]] std::expected<void, ReceiptNativeFailure>
run_eval_opened(EvalOpenedFn fn, llama_context* stage_ctx, ReceiptScratch& scratch,
                std::optional<llama_receipt_stage_input> stage_input,
                const llama_receipt_glue_request* request, llama_receipt_ubatch_fn on_result,
                void* user_data) noexcept {
    if (request == nullptr) {
        return fail_message(ReceiptNativeErrorCode::InvalidArgument, "a glue request is required");
    }
    const llama_receipt_stage_input* const input_ptr = stage_input ? &*stage_input : nullptr;
    return invoke_void([&](char* err_buf, std::size_t err_cap) {
        return fn(stage_ctx, scratch.get(), input_ptr, request, on_result, user_data, err_buf,
                  err_cap);
    });
}

// NOLINTEND(skippy-no-raw-pointer)

} // namespace

std::expected<ReceiptScratch, ReceiptNativeFailure> ReceiptScratch::create() noexcept {
    // NOLINTNEXTLINE(skippy-no-raw-pointer): adopts ownership from llama_receipt_scratch_new()
    llama_receipt_scratch* const raw = llama_receipt_scratch_new();
    if (raw == nullptr) {
        try {
            return std::unexpected(ReceiptNativeFailure{
                .code = ReceiptNativeErrorCode::RuntimeError,
                .message = "failed to allocate llama receipt scratch",
            });
        } catch (const std::bad_alloc&) {
            return std::unexpected(ReceiptNativeFailure{
                .code = ReceiptNativeErrorCode::RuntimeError,
                .message = {},
            });
        } catch (...) {
            return std::unexpected(ReceiptNativeFailure{
                .code = ReceiptNativeErrorCode::RuntimeError,
                .message = {},
            });
        }
    }
    return ReceiptScratch{raw};
}

void ReceiptScratch::reset() noexcept {
    if (raw_ != nullptr) {
        llama_receipt_scratch_free(std::exchange(raw_, nullptr));
    }
}

// NOLINTBEGIN(skippy-no-raw-pointer): borrowed non-owning llama_context, request, and C ABI callback passthrough pointers

std::expected<void, ReceiptNativeFailure> set_recorder(llama_context* ctx,
                                                       llama_receipt_ubatch_fn on_ubatch,
                                                       llama_receipt_memory_fn on_memory,
                                                       void* user_data) noexcept {
    return invoke_void([&](char* err_buf, std::size_t err_cap) {
        return llama_receipt_set_recorder(ctx, on_ubatch, on_memory, user_data, err_buf, err_cap);
    });
}

std::expected<bool, ReceiptNativeFailure>
set_state_observer(llama_context* ctx, llama_receipt_state_fn on_state, void* user_data) noexcept {
    return invoke_value<bool>([&](bool* out_recurrent, char* err_buf, std::size_t err_cap) {
        return llama_receipt_set_state_observer(ctx, on_state, user_data, out_recurrent, err_buf,
                                                err_cap);
    });
}

std::expected<void, ReceiptNativeFailure> flush_recorder(llama_context* ctx) noexcept {
    return invoke_void([&](char* err_buf, std::size_t err_cap) {
        return llama_receipt_flush_recorder(ctx, err_buf, err_cap);
    });
}

std::expected<void, ReceiptNativeFailure> arm_state(llama_context* ctx, std::int32_t seq) noexcept {
    return invoke_void([&](char* err_buf, std::size_t err_cap) {
        return llama_receipt_arm_state(ctx, seq, err_buf, err_cap);
    });
}

std::expected<void, ReceiptNativeFailure>
replay(llama_context* stage_ctx, ReceiptScratch& scratch,
       std::optional<llama_receipt_stage_input> stage_input, std::int32_t seq,
       std::span<const std::int32_t> layers, std::span<const llama_receipt_replay_step> steps,
       llama_receipt_ubatch_fn on_capture, void* user_data) noexcept {
    return run_replay(&llama_receipt_replay, stage_ctx, scratch, stage_input, seq, layers, steps,
                      on_capture, user_data);
}

std::expected<void, ReceiptNativeFailure>
replay_committed(llama_context* stage_ctx, ReceiptScratch& scratch,
                 std::optional<llama_receipt_stage_input> stage_input, std::int32_t seq,
                 std::span<const std::int32_t> layers,
                 std::span<const llama_receipt_replay_step> steps,
                 llama_receipt_ubatch_fn on_capture, void* user_data) noexcept {
    return run_replay(&llama_receipt_replay_committed, stage_ctx, scratch, stage_input, seq, layers,
                      steps, on_capture, user_data);
}

std::expected<void, ReceiptNativeFailure>
replay_anchored(llama_context* stage_ctx, ReceiptScratch& scratch,
                std::optional<llama_receipt_stage_input> stage_input, std::int32_t seq,
                std::span<const std::int32_t> layers,
                std::span<const llama_receipt_replay_step> steps,
                std::span<const llama_receipt_anchor> anchors, llama_receipt_ubatch_fn on_capture,
                void* user_data) noexcept {
    const llama_receipt_stage_input* const input_ptr = stage_input ? &*stage_input : nullptr;
    return invoke_void([&](char* err_buf, std::size_t err_cap) {
        return llama_receipt_replay_anchored(
            stage_ctx, scratch.get(), input_ptr, seq, layers.data(), layers.size(), steps.data(),
            steps.size(), anchors.data(), anchors.size(), on_capture, user_data, err_buf, err_cap);
    });
}

std::expected<void, ReceiptNativeFailure> seed_replay(llama_context* stage_ctx,
                                                      ReceiptScratch& scratch, std::int32_t seq,
                                                      std::span<const std::uint32_t> cells,
                                                      std::span<const std::int32_t> pos,
                                                      std::uint32_t n_cells) noexcept {
    if (cells.size() != pos.size()) {
        return fail_message(ReceiptNativeErrorCode::InvalidArgument,
                            "a seeded cell needs a position");
    }
    return invoke_void([&](char* err_buf, std::size_t err_cap) {
        return llama_receipt_seed_replay(stage_ctx, scratch.get(), seq, cells.data(), pos.data(),
                                         cells.size(), n_cells, err_buf, err_cap);
    });
}

std::expected<void, ReceiptNativeFailure> seed_state(llama_context* stage_ctx,
                                                     ReceiptScratch& scratch, std::int32_t seq,
                                                     std::span<const std::byte> bytes) noexcept {
    return invoke_void([&](char* err_buf, std::size_t err_cap) {
        return llama_receipt_seed_state(stage_ctx, scratch.get(), seq, bytes.data(), bytes.size(),
                                        err_buf, err_cap);
    });
}

std::expected<void, ReceiptNativeFailure> release_scratch(ReceiptScratch& scratch) noexcept {
    return invoke_void([&](char* err_buf, std::size_t err_cap) {
        return llama_receipt_release_scratch(scratch.get(), err_buf, err_cap);
    });
}

std::expected<void, ReceiptNativeFailure>
// NOLINTNEXTLINE(bugprone-easily-swappable-parameters): layer precedes seq to match llama_receipt_read_rows
read_rows(llama_context* stage_ctx, std::int32_t layer, std::int32_t seq,
          std::span<const std::uint32_t> cells, llama_receipt_ubatch_fn on_rows,
          void* user_data) noexcept {
    return invoke_void([&](char* err_buf, std::size_t err_cap) {
        return llama_receipt_read_rows(stage_ctx, layer, seq, cells.data(), cells.size(), on_rows,
                                       user_data, err_buf, err_cap);
    });
}

std::expected<void, ReceiptNativeFailure>
pin_cells(llama_context* stage_ctx, std::span<const std::uint32_t> cells,
          std::span<const std::int32_t> streams) noexcept {
    if (cells.size() != streams.size()) {
        return fail_message(ReceiptNativeErrorCode::InvalidArgument,
                            "a pinned cell needs its stream");
    }
    return invoke_void([&](char* err_buf, std::size_t err_cap) {
        return llama_receipt_pin_cells(stage_ctx, cells.data(), streams.data(), cells.size(),
                                       err_buf, err_cap);
    });
}

std::expected<std::uint32_t, ReceiptNativeFailure> kv_streams(llama_context* stage_ctx) noexcept {
    return invoke_value<std::uint32_t>(
        [&](std::uint32_t* out_streams, char* err_buf, std::size_t err_cap) {
            return llama_receipt_kv_streams(stage_ctx, out_streams, err_buf, err_cap);
        });
}

std::expected<void, ReceiptNativeFailure>
eval_glue(llama_context* stage_ctx, ReceiptScratch& scratch,
          std::optional<llama_receipt_stage_input> stage_input,
          const llama_receipt_glue_request* request, llama_receipt_ubatch_fn on_result,
          void* user_data) noexcept {
    return run_eval_opened(&llama_receipt_eval_glue, stage_ctx, scratch, stage_input, request,
                           on_result, user_data);
}

std::expected<void, ReceiptNativeFailure>
eval_region(llama_context* stage_ctx, ReceiptScratch& scratch,
            std::optional<llama_receipt_stage_input> stage_input,
            const llama_receipt_glue_request* request, llama_receipt_ubatch_fn on_result,
            void* user_data) noexcept {
    return run_eval_opened(&llama_receipt_eval_region, stage_ctx, scratch, stage_input, request,
                           on_result, user_data);
}

std::expected<void, ReceiptNativeFailure>
// NOLINTNEXTLINE(bugprone-easily-swappable-parameters): tokens precede positions to match llama_receipt_eval_entry
eval_entry(llama_context* stage_ctx, ReceiptScratch& scratch, std::span<const std::int32_t> tokens,
           std::span<const std::int32_t> pos, llama_receipt_ubatch_fn on_result,
           void* user_data) noexcept {
    if (tokens.empty() || tokens.size() != pos.size()) {
        return fail_message(ReceiptNativeErrorCode::InvalidArgument,
                            "an entry evaluation needs a position per token");
    }
    const std::optional<std::int32_t> n_cols = skippy::narrow<std::int32_t>(tokens.size());
    if (!n_cols) {
        return fail_message(ReceiptNativeErrorCode::InvalidArgument,
                            "entry evaluation token count overflows int32_t");
    }
    return invoke_void([&](char* err_buf, std::size_t err_cap) {
        return llama_receipt_eval_entry(stage_ctx, scratch.get(), tokens.data(), pos.data(),
                                        *n_cols, on_result, user_data, err_buf, err_cap);
    });
}

// NOLINTEND(skippy-no-raw-pointer)

} // namespace skippy::llama
