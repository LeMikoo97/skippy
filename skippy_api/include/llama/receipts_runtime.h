#pragma once

// Native llama.cpp receipt runtime wrapper over `include/llama-receipt.h`.
//
// Ownership:
//   ReceiptScratch           move-only RAII owner of `llama_receipt_scratch*`,
//                            freed via `llama_receipt_scratch_free()`
//   set_recorder(), set_state_observer(), flush_recorder(), arm_state(),
//   replay(), replay_committed(), replay_anchored(), seed_replay(),
//   seed_state(), release_scratch(), read_rows(), pin_cells(), kv_streams(),
//   eval_glue(), eval_region(), eval_entry()
//                            borrow caller-owned `llama_context*`,
//                            `ReceiptScratch`, spans, and C ABI callback
//                            pointers/user_data for the call only (or until
//                            `set_recorder(ctx, nullptr, nullptr, nullptr)`
//                            uninstalls an active recorder)
//
// Threading:
//   `ReceiptScratch` has single-threaded owner lifecycle (move/destroy must be
//   serialised); llama.cpp internally synchronises `release_scratch` against
//   active replay/eval calls on the underlying `llama_receipt_scratch*`.

#include "llama-receipt.h"
#include "llama/receipts.h"

#include <cstddef>
#include <cstdint>
#include <expected>
#include <optional>
#include <span>
#include <utility>

namespace skippy::llama {

/// Move-only RAII owner of a native `llama_receipt_scratch*` replay/eval context.
class ReceiptScratch {
public:
    ReceiptScratch() noexcept = default;

    // NOLINTNEXTLINE(skippy-no-raw-pointer): adopts ownership of a C ABI scratch handle
    explicit ReceiptScratch(llama_receipt_scratch* raw) noexcept : raw_(raw) {}

    ~ReceiptScratch() noexcept { reset(); }

    ReceiptScratch(const ReceiptScratch&) = delete;
    ReceiptScratch& operator=(const ReceiptScratch&) = delete;

    ReceiptScratch(ReceiptScratch&& other) noexcept : raw_(std::exchange(other.raw_, nullptr)) {}

    ReceiptScratch& operator=(ReceiptScratch&& other) noexcept {
        if (this != &other) {
            reset();
            raw_ = std::exchange(other.raw_, nullptr);
        }
        return *this;
    }

    /// Allocates a new native receipt scratch context via `llama_receipt_scratch_new()`.
    [[nodiscard]] static std::expected<ReceiptScratch, ReceiptNativeFailure> create() noexcept;

    // NOLINTBEGIN(skippy-no-raw-pointer): non-owning access and ownership release for C ABI handle
    [[nodiscard]] llama_receipt_scratch* get() noexcept { return raw_; }
    [[nodiscard]] const llama_receipt_scratch* get() const noexcept { return raw_; }

    [[nodiscard]] llama_receipt_scratch* release() noexcept { return std::exchange(raw_, nullptr); }
    // NOLINTEND(skippy-no-raw-pointer)

    [[nodiscard]] explicit operator bool() const noexcept { return raw_ != nullptr; }

    /// Releases the owned `llama_receipt_scratch*` if non-null.
    void reset() noexcept;

private:
    // NOLINTNEXTLINE(skippy-no-raw-pointer): owning C ABI cell freed via llama_receipt_scratch_free
    llama_receipt_scratch* raw_ = nullptr;
};

// NOLINTBEGIN(skippy-no-raw-pointer): borrowed non-owning llama_context, request, and C ABI callback passthrough pointers

[[nodiscard]] std::expected<void, ReceiptNativeFailure>
set_recorder(llama_context* ctx, llama_receipt_ubatch_fn on_ubatch,
             llama_receipt_memory_fn on_memory, void* user_data) noexcept;

[[nodiscard]] std::expected<bool, ReceiptNativeFailure>
set_state_observer(llama_context* ctx, llama_receipt_state_fn on_state, void* user_data) noexcept;

[[nodiscard]] std::expected<void, ReceiptNativeFailure> flush_recorder(llama_context* ctx) noexcept;

[[nodiscard]] std::expected<void, ReceiptNativeFailure> arm_state(llama_context* ctx,
                                                                  std::int32_t seq) noexcept;

[[nodiscard]] std::expected<void, ReceiptNativeFailure>
replay(llama_context* stage_ctx, ReceiptScratch& scratch,
       std::optional<llama_receipt_stage_input> stage_input, std::int32_t seq,
       std::span<const std::int32_t> layers, std::span<const llama_receipt_replay_step> steps,
       llama_receipt_ubatch_fn on_capture, void* user_data) noexcept;

[[nodiscard]] std::expected<void, ReceiptNativeFailure>
replay_committed(llama_context* stage_ctx, ReceiptScratch& scratch,
                 std::optional<llama_receipt_stage_input> stage_input, std::int32_t seq,
                 std::span<const std::int32_t> layers,
                 std::span<const llama_receipt_replay_step> steps,
                 llama_receipt_ubatch_fn on_capture, void* user_data) noexcept;

[[nodiscard]] std::expected<void, ReceiptNativeFailure>
replay_anchored(llama_context* stage_ctx, ReceiptScratch& scratch,
                std::optional<llama_receipt_stage_input> stage_input, std::int32_t seq,
                std::span<const std::int32_t> layers,
                std::span<const llama_receipt_replay_step> steps,
                std::span<const llama_receipt_anchor> anchors, llama_receipt_ubatch_fn on_capture,
                void* user_data) noexcept;

[[nodiscard]] std::expected<void, ReceiptNativeFailure>
seed_replay(llama_context* stage_ctx, ReceiptScratch& scratch, std::int32_t seq,
            std::span<const std::uint32_t> cells, std::span<const std::int32_t> pos,
            std::uint32_t n_cells) noexcept;

[[nodiscard]] std::expected<void, ReceiptNativeFailure>
seed_state(llama_context* stage_ctx, ReceiptScratch& scratch, std::int32_t seq,
           std::span<const std::byte> bytes) noexcept;

[[nodiscard]] std::expected<void, ReceiptNativeFailure>
release_scratch(ReceiptScratch& scratch) noexcept;

[[nodiscard]] std::expected<void, ReceiptNativeFailure>
// NOLINTNEXTLINE(bugprone-easily-swappable-parameters): layer precedes seq to match llama_receipt_read_rows
read_rows(llama_context* stage_ctx, std::int32_t layer, std::int32_t seq,
          std::span<const std::uint32_t> cells, llama_receipt_ubatch_fn on_rows,
          void* user_data) noexcept;

[[nodiscard]] std::expected<void, ReceiptNativeFailure>
pin_cells(llama_context* stage_ctx, std::span<const std::uint32_t> cells,
          std::span<const std::int32_t> streams) noexcept;

[[nodiscard]] std::expected<std::uint32_t, ReceiptNativeFailure>
kv_streams(llama_context* stage_ctx) noexcept;

[[nodiscard]] std::expected<void, ReceiptNativeFailure>
eval_glue(llama_context* stage_ctx, ReceiptScratch& scratch,
          std::optional<llama_receipt_stage_input> stage_input,
          const llama_receipt_glue_request* request, llama_receipt_ubatch_fn on_result,
          void* user_data) noexcept;

[[nodiscard]] std::expected<void, ReceiptNativeFailure>
eval_region(llama_context* stage_ctx, ReceiptScratch& scratch,
            std::optional<llama_receipt_stage_input> stage_input,
            const llama_receipt_glue_request* request, llama_receipt_ubatch_fn on_result,
            void* user_data) noexcept;

[[nodiscard]] std::expected<void, ReceiptNativeFailure>
// NOLINTNEXTLINE(bugprone-easily-swappable-parameters): tokens precede positions to match llama_receipt_eval_entry
eval_entry(llama_context* stage_ctx, ReceiptScratch& scratch, std::span<const std::int32_t> tokens,
           std::span<const std::int32_t> pos, llama_receipt_ubatch_fn on_result,
           void* user_data) noexcept;

// NOLINTEND(skippy-no-raw-pointer)

} // namespace skippy::llama
