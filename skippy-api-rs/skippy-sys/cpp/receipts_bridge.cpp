#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <new>
#include <optional>
#include <span>
#include <string_view>
#include <utility>

#if !defined(SKIPPY_SYS_CORE_ONLY)
#include "llama-receipt.h"
#include "llama/receipts.h"
#include "llama/receipts_runtime.h"

static_assert(LLAMA_RECEIPT_STRUCT_ABI_VERSION == 1U);

static_assert(sizeof(llama_receipt_memory_event) == 28U);
static_assert(alignof(llama_receipt_memory_event) == 4U);
static_assert(offsetof(llama_receipt_memory_event, abi_version) == 0U);
static_assert(offsetof(llama_receipt_memory_event, struct_size) == 4U);
static_assert(offsetof(llama_receipt_memory_event, op) == 8U);
static_assert(offsetof(llama_receipt_memory_event, seq) == 12U);
static_assert(offsetof(llama_receipt_memory_event, seq_dst) == 16U);
static_assert(offsetof(llama_receipt_memory_event, p0) == 20U);
static_assert(offsetof(llama_receipt_memory_event, p1) == 24U);

static_assert(sizeof(llama_receipt_stage_input) == 24U);
static_assert(alignof(llama_receipt_stage_input) == 8U);
static_assert(offsetof(llama_receipt_stage_input, abi_version) == 0U);
static_assert(offsetof(llama_receipt_stage_input, struct_size) == 4U);
static_assert(offsetof(llama_receipt_stage_input, ggml_type) == 8U);
static_assert(offsetof(llama_receipt_stage_input, width) == 16U);

static_assert(sizeof(llama_receipt_tensor) == 80U);
static_assert(alignof(llama_receipt_tensor) == 8U);
static_assert(offsetof(llama_receipt_tensor, abi_version) == 0U);
static_assert(offsetof(llama_receipt_tensor, struct_size) == 4U);
static_assert(offsetof(llama_receipt_tensor, layer) == 8U);
static_assert(offsetof(llama_receipt_tensor, kind) == 12U);
static_assert(offsetof(llama_receipt_tensor, index) == 16U);
static_assert(offsetof(llama_receipt_tensor, ggml_type) == 20U);
static_assert(offsetof(llama_receipt_tensor, flags) == 24U);
static_assert(offsetof(llama_receipt_tensor, len) == 32U);
static_assert(offsetof(llama_receipt_tensor, row_bytes) == 40U);
static_assert(offsetof(llama_receipt_tensor, n_cols) == 48U);
static_assert(offsetof(llama_receipt_tensor, values) == 56U);
static_assert(offsetof(llama_receipt_tensor, name) == 64U);
static_assert(offsetof(llama_receipt_tensor, digests) == 72U);

static_assert(sizeof(llama_receipt_glue_value) == 40U);
static_assert(alignof(llama_receipt_glue_value) == 8U);
static_assert(offsetof(llama_receipt_glue_value, abi_version) == 0U);
static_assert(offsetof(llama_receipt_glue_value, struct_size) == 4U);
static_assert(offsetof(llama_receipt_glue_value, kind) == 8U);
static_assert(offsetof(llama_receipt_glue_value, index) == 12U);
static_assert(offsetof(llama_receipt_glue_value, ggml_type) == 16U);
static_assert(offsetof(llama_receipt_glue_value, len) == 24U);
static_assert(offsetof(llama_receipt_glue_value, values) == 32U);

static_assert(sizeof(llama_receipt_glue_request) == 56U);
static_assert(alignof(llama_receipt_glue_request) == 8U);
static_assert(offsetof(llama_receipt_glue_request, abi_version) == 0U);
static_assert(offsetof(llama_receipt_glue_request, struct_size) == 4U);
static_assert(offsetof(llama_receipt_glue_request, layer) == 8U);
static_assert(offsetof(llama_receipt_glue_request, n_cols) == 12U);
static_assert(offsetof(llama_receipt_glue_request, pos) == 16U);
static_assert(offsetof(llama_receipt_glue_request, residual) == 24U);
static_assert(offsetof(llama_receipt_glue_request, residual_len) == 32U);
static_assert(offsetof(llama_receipt_glue_request, n_values) == 40U);
static_assert(offsetof(llama_receipt_glue_request, values) == 48U);

static_assert(sizeof(llama_receipt_anchor) == 56U);
static_assert(alignof(llama_receipt_anchor) == 8U);
static_assert(offsetof(llama_receipt_anchor, abi_version) == 0U);
static_assert(offsetof(llama_receipt_anchor, struct_size) == 4U);
static_assert(offsetof(llama_receipt_anchor, step) == 8U);
static_assert(offsetof(llama_receipt_anchor, seq) == 16U);
static_assert(offsetof(llama_receipt_anchor, pos) == 20U);
static_assert(offsetof(llama_receipt_anchor, layer) == 24U);
static_assert(offsetof(llama_receipt_anchor, kind) == 28U);
static_assert(offsetof(llama_receipt_anchor, index) == 32U);
static_assert(offsetof(llama_receipt_anchor, len) == 40U);
static_assert(offsetof(llama_receipt_anchor, values) == 48U);

static_assert(sizeof(llama_receipt_attention) == 104U);
static_assert(alignof(llama_receipt_attention) == 8U);
static_assert(offsetof(llama_receipt_attention, abi_version) == 0U);
static_assert(offsetof(llama_receipt_attention, struct_size) == 4U);
static_assert(offsetof(llama_receipt_attention, layer) == 8U);
static_assert(offsetof(llama_receipt_attention, error) == 16U);
static_assert(offsetof(llama_receipt_attention, q_input) == 24U);
static_assert(offsetof(llama_receipt_attention, k_store) == 28U);
static_assert(offsetof(llama_receipt_attention, v_store) == 32U);
static_assert(offsetof(llama_receipt_attention, output) == 36U);
static_assert(offsetof(llama_receipt_attention, n_head) == 40U);
static_assert(offsetof(llama_receipt_attention, n_head_kv) == 44U);
static_assert(offsetof(llama_receipt_attention, head_dim_k) == 48U);
static_assert(offsetof(llama_receipt_attention, head_dim_v) == 52U);
static_assert(offsetof(llama_receipt_attention, scale) == 56U);
static_assert(offsetof(llama_receipt_attention, softcap) == 60U);
static_assert(offsetof(llama_receipt_attention, window_kind) == 64U);
static_assert(offsetof(llama_receipt_attention, window) == 68U);
static_assert(offsetof(llama_receipt_attention, sinks) == 72U);
static_assert(offsetof(llama_receipt_attention, output_gate) == 80U);
static_assert(offsetof(llama_receipt_attention, output_rotation_n) == 84U);
static_assert(offsetof(llama_receipt_attention, output_rotation) == 88U);
static_assert(offsetof(llama_receipt_attention, q_rounding) == 96U);

static_assert(LLAMA_RECEIPT_OK == 0);
static_assert(LLAMA_RECEIPT_INVALID_ARGUMENT == 1);
static_assert(LLAMA_RECEIPT_UNSUPPORTED == 2);
static_assert(LLAMA_RECEIPT_RUNTIME_ERROR == 3);
static_assert(LLAMA_RECEIPT_TENSOR_RESIDUAL == 0);
static_assert(LLAMA_RECEIPT_TENSOR_MIXING_INPUT == 1);
static_assert(LLAMA_RECEIPT_TENSOR_MIXING_STORED == 2);
static_assert(LLAMA_RECEIPT_TENSOR_MIXING_OUTPUT == 3);
static_assert(LLAMA_RECEIPT_TENSOR_MATMUL_INPUT == 4);
static_assert(LLAMA_RECEIPT_TENSOR_MATMUL_OUTPUT == 5);
static_assert(LLAMA_RECEIPT_TENSOR_EXPERT_IDS == 6);
static_assert(LLAMA_RECEIPT_TENSOR_SELECTION == 7);
static_assert(LLAMA_RECEIPT_TENSOR_SELECTION_SCORES == 8);
static_assert(LLAMA_RECEIPT_TENSOR_LOGITS == 9);
static_assert(LLAMA_RECEIPT_TENSOR_MIXING_STATE == 10);
static_assert(LLAMA_RECEIPT_TENSOR_MIXING_STATE_OUT == 11);
static_assert(LLAMA_RECEIPT_TENSOR_ROUTER == 1);
static_assert(LLAMA_RECEIPT_ATTENTION_CAUSAL == 0);
static_assert(LLAMA_RECEIPT_ATTENTION_SLIDING == 1);
static_assert(LLAMA_RECEIPT_ATTENTION_CHUNKED == 2);
static_assert(LLAMA_RECEIPT_MEMORY_CLEAR == 0);
static_assert(LLAMA_RECEIPT_MEMORY_SEQ_RM == 1);
static_assert(LLAMA_RECEIPT_MEMORY_SEQ_CP == 2);
static_assert(LLAMA_RECEIPT_MEMORY_SEQ_KEEP == 3);
static_assert(LLAMA_RECEIPT_MEMORY_SEQ_SHIFT == 4);
static_assert(LLAMA_RECEIPT_MEMORY_STATE_READ == 5);
static_assert(LLAMA_RECEIPT_MEMORY_COMPACT == 6);
static_assert(LLAMA_RECEIPT_REPLAY_DECODE == 0);
static_assert(LLAMA_RECEIPT_REPLAY_SEQ_RM == 1);

static_assert(sizeof(llama_receipt_ubatch) == 152U);
static_assert(alignof(llama_receipt_ubatch) == 8U);
static_assert(offsetof(llama_receipt_ubatch, abi_version) == 0U);
static_assert(offsetof(llama_receipt_ubatch, struct_size) == 4U);
static_assert(offsetof(llama_receipt_ubatch, step) == 8U);
static_assert(offsetof(llama_receipt_ubatch, n_tokens) == 16U);
static_assert(offsetof(llama_receipt_ubatch, token) == 24U);
static_assert(offsetof(llama_receipt_ubatch, seq) == 32U);
static_assert(offsetof(llama_receipt_ubatch, pos) == 40U);
static_assert(offsetof(llama_receipt_ubatch, output) == 48U);
static_assert(offsetof(llama_receipt_ubatch, cell) == 56U);
static_assert(offsetof(llama_receipt_ubatch, n_kv) == 64U);
static_assert(offsetof(llama_receipt_ubatch, input) == 72U);
static_assert(offsetof(llama_receipt_ubatch, input_row_bytes) == 80U);
static_assert(offsetof(llama_receipt_ubatch, input_type) == 88U);
static_assert(offsetof(llama_receipt_ubatch, n_tensors) == 96U);
static_assert(offsetof(llama_receipt_ubatch, tensors) == 104U);
static_assert(offsetof(llama_receipt_ubatch, error) == 112U);
static_assert(offsetof(llama_receipt_ubatch, n_unchecked_weights) == 120U);
static_assert(offsetof(llama_receipt_ubatch, unchecked_weights) == 128U);
static_assert(offsetof(llama_receipt_ubatch, n_attention) == 136U);
static_assert(offsetof(llama_receipt_ubatch, attention) == 144U);

static_assert(sizeof(llama_receipt_replay_step) == 96U);
static_assert(alignof(llama_receipt_replay_step) == 8U);
static_assert(offsetof(llama_receipt_replay_step, abi_version) == 0U);
static_assert(offsetof(llama_receipt_replay_step, struct_size) == 4U);
static_assert(offsetof(llama_receipt_replay_step, kind) == 8U);
static_assert(offsetof(llama_receipt_replay_step, n_tokens) == 12U);
static_assert(offsetof(llama_receipt_replay_step, token) == 16U);
static_assert(offsetof(llama_receipt_replay_step, seq) == 24U);
static_assert(offsetof(llama_receipt_replay_step, pos) == 32U);
static_assert(offsetof(llama_receipt_replay_step, output) == 40U);
static_assert(offsetof(llama_receipt_replay_step, cell) == 48U);
static_assert(offsetof(llama_receipt_replay_step, n_kv) == 56U);
static_assert(offsetof(llama_receipt_replay_step, input) == 64U);
static_assert(offsetof(llama_receipt_replay_step, input_row_bytes) == 72U);
static_assert(offsetof(llama_receipt_replay_step, input_type) == 80U);
static_assert(offsetof(llama_receipt_replay_step, p0) == 84U);
static_assert(offsetof(llama_receipt_replay_step, p1) == 88U);
static_assert(offsetof(llama_receipt_replay_step, capture) == 92U);
#else
struct llama_context;
struct llama_receipt_ubatch;
struct llama_receipt_memory_event;
struct llama_receipt_replay_step;
struct llama_receipt_anchor;
struct llama_receipt_glue_request;
struct llama_receipt_stage_input;
using llama_receipt_ubatch_fn = void (*)(void*, const struct llama_receipt_ubatch*);
using llama_receipt_memory_fn = void (*)(void*, const struct llama_receipt_memory_event*);
using llama_receipt_state_fn = void (*)(void*, std::int32_t, const void*, std::size_t);
#endif

struct SkippySysReceiptScratch {
#if !defined(SKIPPY_SYS_CORE_ONLY)
    skippy::llama::ReceiptScratch inner;
#else
    std::uint8_t unused = 0;
#endif
};

namespace {

constexpr std::int32_t kReceiptInvalidArgument = 1;
constexpr std::int32_t kReceiptUnsupported = 2;

void write_err(char* err_buf, std::size_t err_cap, std::string_view message) noexcept {
    if (err_buf == nullptr || err_cap == 0) {
        return;
    }
    const std::size_t copy_len = std::min(message.size(), err_cap - 1);
    if (copy_len > 0 && message.data() != nullptr) {
        std::ranges::copy_n(message.data(), copy_len, err_buf);
    }
    err_buf[copy_len] = '\0';
}

#if !defined(SKIPPY_SYS_CORE_ONLY)
constexpr std::int32_t kReceiptOk = 0;
constexpr std::int32_t kReceiptRuntimeError = 3;

void clear_err(char* err_buf, std::size_t err_cap) noexcept {
    if (err_buf != nullptr && err_cap > 0) {
        err_buf[0] = '\0';
    }
}
[[nodiscard]] constexpr std::int32_t
to_sys_status(skippy::llama::ReceiptNativeErrorCode code) noexcept {
    switch (code) {
    case skippy::llama::ReceiptNativeErrorCode::InvalidArgument: return kReceiptInvalidArgument;
    case skippy::llama::ReceiptNativeErrorCode::Unsupported: return kReceiptUnsupported;
    case skippy::llama::ReceiptNativeErrorCode::RuntimeError: return kReceiptRuntimeError;
    }
    return kReceiptRuntimeError;
}

[[nodiscard]] std::int32_t write_failure(const skippy::llama::ReceiptNativeFailure& failure,
                                         char* err_buf, std::size_t err_cap) noexcept {
    write_err(err_buf, err_cap, failure.message);
    return to_sys_status(failure.code);
}

[[nodiscard]] std::int32_t
finish_void(const std::expected<void, skippy::llama::ReceiptNativeFailure>& result, char* err_buf,
            std::size_t err_cap) noexcept {
    if (!result) {
        return write_failure(result.error(), err_buf, err_cap);
    }
    clear_err(err_buf, err_cap);
    return kReceiptOk;
}

template <typename T>
[[nodiscard]] constexpr bool valid_receipt_wire_header(const T& value) noexcept {
    return value.abi_version == LLAMA_RECEIPT_STRUCT_ABI_VERSION &&
           value.struct_size == static_cast<std::uint32_t>(sizeof(T));
}

// NOLINTBEGIN(skippy-no-raw-pointer): C FFI slice boundary validates non-null before forming std::span
template <typename T>
[[nodiscard]] std::optional<std::span<const T>>
make_span(const T* ptr, std::size_t len, const char* missing_message, char* err_buf,
          std::size_t err_cap) noexcept {
    if (len == 0) {
        return std::span<const T>{};
    }
    if (ptr == nullptr) {
        write_err(err_buf, err_cap, missing_message);
        return std::nullopt;
    }
    return std::span<const T>{ptr, len};
}
// NOLINTEND(skippy-no-raw-pointer)
#else
[[nodiscard]] std::int32_t fail_core_only(char* err_buf, std::size_t err_cap) noexcept {
    write_err(err_buf, err_cap, "native receipt runtime is unavailable in a core-only build");
    return kReceiptUnsupported;
}
#endif

} // namespace

// NOLINTBEGIN(skippy-no-raw-pointer): C FFI boundary between Rust skippy-sys and skippy::llama

extern "C" void skippy_sys_receipt_runtime_source(const char** out_ptr,
                                                  std::size_t* out_len) noexcept {
    if (out_ptr == nullptr || out_len == nullptr) {
        return;
    }
#if defined(SKIPPY_SYS_CORE_ONLY)
    static constexpr std::string_view kUnknown = "unknown";
    *out_ptr = kUnknown.data();
    *out_len = kUnknown.size();
#else
    const std::string_view src = skippy::llama::receipt_runtime_source();
    *out_ptr = src.data();
    *out_len = src.size();
#endif
}

extern "C" std::int32_t skippy_sys_receipt_stored_row_error(
    [[maybe_unused]] std::int32_t ggml_type, [[maybe_unused]] const std::uint8_t* stored,
    [[maybe_unused]] std::size_t stored_len, [[maybe_unused]] const float* computed,
    [[maybe_unused]] std::size_t computed_len, [[maybe_unused]] double* out_stored_error,
    [[maybe_unused]] double* out_rounding_error, [[maybe_unused]] double* out_norm, char* err_buf,
    std::size_t err_cap) noexcept {
#if defined(SKIPPY_SYS_CORE_ONLY)
    return fail_core_only(err_buf, err_cap);
#else
    if (out_stored_error == nullptr || out_rounding_error == nullptr || out_norm == nullptr) {
        write_err(err_buf, err_cap, "stored row error outputs are required");
        return kReceiptInvalidArgument;
    }
    const auto stored_u8 =
        make_span(stored, stored_len, "stored bytes are required", err_buf, err_cap);
    if (!stored_u8) {
        return kReceiptInvalidArgument;
    }
    const auto computed_span =
        make_span(computed, computed_len, "computed values are required", err_buf, err_cap);
    if (!computed_span) {
        return kReceiptInvalidArgument;
    }
    const auto measured = skippy::llama::measure_stored_row_error(
        ggml_type, std::as_bytes(*stored_u8), *computed_span);
    if (!measured) {
        return write_failure(measured.error(), err_buf, err_cap);
    }
    *out_stored_error = measured->stored_error;
    *out_rounding_error = measured->rounding_error;
    *out_norm = measured->norm;
    clear_err(err_buf, err_cap);
    return kReceiptOk;
#endif
}

extern "C" std::int32_t skippy_sys_receipt_scratch_new(SkippySysReceiptScratch** out_scratch,
                                                       char* err_buf,
                                                       std::size_t err_cap) noexcept {
    if (out_scratch == nullptr) {
        write_err(err_buf, err_cap, "scratch output pointer is required");
        return kReceiptInvalidArgument;
    }
    *out_scratch = nullptr;
#if defined(SKIPPY_SYS_CORE_ONLY)
    return fail_core_only(err_buf, err_cap);
#else
    auto created = skippy::llama::ReceiptScratch::create();
    if (!created) {
        return write_failure(created.error(), err_buf, err_cap);
    }
    auto* const holder = new (std::nothrow) SkippySysReceiptScratch{std::move(*created)};
    if (holder == nullptr) {
        write_err(err_buf, err_cap, "failed to allocate receipt scratch holder");
        return kReceiptRuntimeError;
    }
    *out_scratch = holder;
    clear_err(err_buf, err_cap);
    return kReceiptOk;
#endif
}

extern "C" void skippy_sys_receipt_scratch_free(SkippySysReceiptScratch* scratch) noexcept {
    delete scratch;
}

extern "C" std::int32_t skippy_sys_receipt_set_recorder(
    [[maybe_unused]] llama_context* ctx, [[maybe_unused]] llama_receipt_ubatch_fn on_ubatch,
    [[maybe_unused]] llama_receipt_memory_fn on_memory, [[maybe_unused]] void* user_data,
    char* err_buf, std::size_t err_cap) noexcept {
#if defined(SKIPPY_SYS_CORE_ONLY)
    return fail_core_only(err_buf, err_cap);
#else
    return finish_void(skippy::llama::set_recorder(ctx, on_ubatch, on_memory, user_data), err_buf,
                       err_cap);
#endif
}

extern "C" std::int32_t skippy_sys_receipt_set_state_observer(
    [[maybe_unused]] llama_context* ctx, [[maybe_unused]] llama_receipt_state_fn on_state,
    [[maybe_unused]] void* user_data, [[maybe_unused]] bool* out_recurrent, char* err_buf,
    std::size_t err_cap) noexcept {
#if defined(SKIPPY_SYS_CORE_ONLY)
    return fail_core_only(err_buf, err_cap);
#else
    if (out_recurrent == nullptr) {
        write_err(err_buf, err_cap, "out_recurrent is required");
        return kReceiptInvalidArgument;
    }
    const auto res = skippy::llama::set_state_observer(ctx, on_state, user_data);
    if (!res) {
        return write_failure(res.error(), err_buf, err_cap);
    }
    *out_recurrent = *res;
    clear_err(err_buf, err_cap);
    return kReceiptOk;
#endif
}

extern "C" std::int32_t skippy_sys_receipt_flush_recorder([[maybe_unused]] llama_context* ctx,
                                                          char* err_buf,
                                                          std::size_t err_cap) noexcept {
#if defined(SKIPPY_SYS_CORE_ONLY)
    return fail_core_only(err_buf, err_cap);
#else
    return finish_void(skippy::llama::flush_recorder(ctx), err_buf, err_cap);
#endif
}

extern "C" std::int32_t skippy_sys_receipt_arm_state([[maybe_unused]] llama_context* ctx,
                                                     [[maybe_unused]] std::int32_t seq,
                                                     char* err_buf, std::size_t err_cap) noexcept {
#if defined(SKIPPY_SYS_CORE_ONLY)
    return fail_core_only(err_buf, err_cap);
#else
    return finish_void(skippy::llama::arm_state(ctx, seq), err_buf, err_cap);
#endif
}

extern "C" std::int32_t skippy_sys_receipt_replay(
    [[maybe_unused]] llama_context* stage_ctx, [[maybe_unused]] SkippySysReceiptScratch* scratch,
    [[maybe_unused]] const struct llama_receipt_stage_input* stage_input,
    [[maybe_unused]] std::int32_t seq, [[maybe_unused]] const std::int32_t* layers,
    [[maybe_unused]] std::size_t n_layers,
    [[maybe_unused]] const struct llama_receipt_replay_step* steps,
    [[maybe_unused]] std::size_t n_steps, [[maybe_unused]] llama_receipt_ubatch_fn on_capture,
    [[maybe_unused]] void* user_data, char* err_buf, std::size_t err_cap) noexcept {
#if defined(SKIPPY_SYS_CORE_ONLY)
    return fail_core_only(err_buf, err_cap);
#else
    if (stage_input != nullptr && !valid_receipt_wire_header(*stage_input)) {
        write_err(err_buf, err_cap, "invalid stage_input ABI version or struct_size");
        return kReceiptInvalidArgument;
    }
    const auto steps_span =
        make_span(steps, n_steps, "steps pointer is required", err_buf, err_cap);
    if (!steps_span) {
        return kReceiptInvalidArgument;
    }
    if (!std::ranges::all_of(*steps_span, [](const llama_receipt_replay_step& step) noexcept {
            return valid_receipt_wire_header(step);
        })) {
        write_err(err_buf, err_cap, "invalid replay step ABI version or struct_size");
        return kReceiptInvalidArgument;
    }
    if (scratch == nullptr) {
        write_err(err_buf, err_cap, "receipt scratch is required");
        return kReceiptInvalidArgument;
    }
    const auto layers_span =
        make_span(layers, n_layers, "layers pointer is required", err_buf, err_cap);
    if (!layers_span) {
        return kReceiptInvalidArgument;
    }
    const std::optional<llama_receipt_stage_input> opt_input =
        stage_input != nullptr ? std::optional<llama_receipt_stage_input>{*stage_input}
                               : std::nullopt;
    return finish_void(skippy::llama::replay(stage_ctx, scratch->inner, opt_input, seq,
                                             *layers_span, *steps_span, on_capture, user_data),
                       err_buf, err_cap);
#endif
}

extern "C" std::int32_t skippy_sys_receipt_replay_committed(
    [[maybe_unused]] llama_context* stage_ctx, [[maybe_unused]] SkippySysReceiptScratch* scratch,
    [[maybe_unused]] const struct llama_receipt_stage_input* stage_input,
    [[maybe_unused]] std::int32_t seq, [[maybe_unused]] const std::int32_t* layers,
    [[maybe_unused]] std::size_t n_layers,
    [[maybe_unused]] const struct llama_receipt_replay_step* steps,
    [[maybe_unused]] std::size_t n_steps, [[maybe_unused]] llama_receipt_ubatch_fn on_capture,
    [[maybe_unused]] void* user_data, char* err_buf, std::size_t err_cap) noexcept {
#if defined(SKIPPY_SYS_CORE_ONLY)
    return fail_core_only(err_buf, err_cap);
#else
    if (stage_input != nullptr && !valid_receipt_wire_header(*stage_input)) {
        write_err(err_buf, err_cap, "invalid stage_input ABI version or struct_size");
        return kReceiptInvalidArgument;
    }
    const auto steps_span =
        make_span(steps, n_steps, "steps pointer is required", err_buf, err_cap);
    if (!steps_span) {
        return kReceiptInvalidArgument;
    }
    if (!std::ranges::all_of(*steps_span, [](const llama_receipt_replay_step& step) noexcept {
            return valid_receipt_wire_header(step);
        })) {
        write_err(err_buf, err_cap, "invalid replay step ABI version or struct_size");
        return kReceiptInvalidArgument;
    }
    if (scratch == nullptr) {
        write_err(err_buf, err_cap, "receipt scratch is required");
        return kReceiptInvalidArgument;
    }
    const auto layers_span =
        make_span(layers, n_layers, "layers pointer is required", err_buf, err_cap);
    if (!layers_span) {
        return kReceiptInvalidArgument;
    }
    const std::optional<llama_receipt_stage_input> opt_input =
        stage_input != nullptr ? std::optional<llama_receipt_stage_input>{*stage_input}
                               : std::nullopt;
    return finish_void(skippy::llama::replay_committed(stage_ctx, scratch->inner, opt_input, seq,
                                                       *layers_span, *steps_span, on_capture,
                                                       user_data),
                       err_buf, err_cap);
#endif
}

extern "C" std::int32_t skippy_sys_receipt_replay_anchored(
    [[maybe_unused]] llama_context* stage_ctx, [[maybe_unused]] SkippySysReceiptScratch* scratch,
    [[maybe_unused]] const struct llama_receipt_stage_input* stage_input,
    [[maybe_unused]] std::int32_t seq, [[maybe_unused]] const std::int32_t* layers,
    [[maybe_unused]] std::size_t n_layers,
    [[maybe_unused]] const struct llama_receipt_replay_step* steps,
    [[maybe_unused]] std::size_t n_steps,
    [[maybe_unused]] const struct llama_receipt_anchor* anchors,
    [[maybe_unused]] std::size_t n_anchors, [[maybe_unused]] llama_receipt_ubatch_fn on_capture,
    [[maybe_unused]] void* user_data, char* err_buf, std::size_t err_cap) noexcept {
#if defined(SKIPPY_SYS_CORE_ONLY)
    return fail_core_only(err_buf, err_cap);
#else
    if (stage_input != nullptr && !valid_receipt_wire_header(*stage_input)) {
        write_err(err_buf, err_cap, "invalid stage_input ABI version or struct_size");
        return kReceiptInvalidArgument;
    }
    const auto steps_span =
        make_span(steps, n_steps, "steps pointer is required", err_buf, err_cap);
    if (!steps_span) {
        return kReceiptInvalidArgument;
    }
    if (!std::ranges::all_of(*steps_span, [](const llama_receipt_replay_step& step) noexcept {
            return valid_receipt_wire_header(step);
        })) {
        write_err(err_buf, err_cap, "invalid replay step ABI version or struct_size");
        return kReceiptInvalidArgument;
    }
    const auto anchors_span =
        make_span(anchors, n_anchors, "anchors pointer is required", err_buf, err_cap);
    if (!anchors_span) {
        return kReceiptInvalidArgument;
    }
    if (!std::ranges::all_of(*anchors_span, [](const llama_receipt_anchor& anchor) noexcept {
            return valid_receipt_wire_header(anchor);
        })) {
        write_err(err_buf, err_cap, "invalid anchor ABI version or struct_size");
        return kReceiptInvalidArgument;
    }
    if (scratch == nullptr) {
        write_err(err_buf, err_cap, "receipt scratch is required");
        return kReceiptInvalidArgument;
    }
    const auto layers_span =
        make_span(layers, n_layers, "layers pointer is required", err_buf, err_cap);
    if (!layers_span) {
        return kReceiptInvalidArgument;
    }
    const std::optional<llama_receipt_stage_input> opt_input =
        stage_input != nullptr ? std::optional<llama_receipt_stage_input>{*stage_input}
                               : std::nullopt;
    return finish_void(skippy::llama::replay_anchored(stage_ctx, scratch->inner, opt_input, seq,
                                                      *layers_span, *steps_span, *anchors_span,
                                                      on_capture, user_data),
                       err_buf, err_cap);
#endif
}

extern "C" std::int32_t skippy_sys_receipt_seed_replay(
    [[maybe_unused]] llama_context* stage_ctx, [[maybe_unused]] SkippySysReceiptScratch* scratch,
    [[maybe_unused]] std::int32_t seq, [[maybe_unused]] const std::uint32_t* cells,
    [[maybe_unused]] std::size_t n_seeded_cells, [[maybe_unused]] const std::int32_t* pos,
    [[maybe_unused]] std::size_t n_pos, [[maybe_unused]] std::uint32_t n_cells, char* err_buf,
    std::size_t err_cap) noexcept {
#if defined(SKIPPY_SYS_CORE_ONLY)
    return fail_core_only(err_buf, err_cap);
#else
    if (scratch == nullptr) {
        write_err(err_buf, err_cap, "receipt scratch is required");
        return kReceiptInvalidArgument;
    }
    const auto cells_span =
        make_span(cells, n_seeded_cells, "cells pointer is required", err_buf, err_cap);
    if (!cells_span) {
        return kReceiptInvalidArgument;
    }
    const auto pos_span = make_span(pos, n_pos, "positions pointer is required", err_buf, err_cap);
    if (!pos_span) {
        return kReceiptInvalidArgument;
    }
    return finish_void(
        skippy::llama::seed_replay(stage_ctx, scratch->inner, seq, *cells_span, *pos_span, n_cells),
        err_buf, err_cap);
#endif
}

extern "C" std::int32_t skippy_sys_receipt_seed_state(
    [[maybe_unused]] llama_context* stage_ctx, [[maybe_unused]] SkippySysReceiptScratch* scratch,
    [[maybe_unused]] std::int32_t seq, [[maybe_unused]] const std::uint8_t* bytes,
    [[maybe_unused]] std::size_t n_bytes, char* err_buf, std::size_t err_cap) noexcept {
#if defined(SKIPPY_SYS_CORE_ONLY)
    return fail_core_only(err_buf, err_cap);
#else
    if (scratch == nullptr) {
        write_err(err_buf, err_cap, "receipt scratch is required");
        return kReceiptInvalidArgument;
    }
    const auto bytes_span =
        make_span(bytes, n_bytes, "state bytes pointer is required", err_buf, err_cap);
    if (!bytes_span) {
        return kReceiptInvalidArgument;
    }
    return finish_void(
        skippy::llama::seed_state(stage_ctx, scratch->inner, seq, std::as_bytes(*bytes_span)),
        err_buf, err_cap);
#endif
}

extern "C" std::int32_t
skippy_sys_receipt_release_scratch([[maybe_unused]] SkippySysReceiptScratch* scratch, char* err_buf,
                                   std::size_t err_cap) noexcept {
#if defined(SKIPPY_SYS_CORE_ONLY)
    return fail_core_only(err_buf, err_cap);
#else
    if (scratch == nullptr) {
        clear_err(err_buf, err_cap);
        return kReceiptOk;
    }
    return finish_void(skippy::llama::release_scratch(scratch->inner), err_buf, err_cap);
#endif
}

extern "C" std::int32_t skippy_sys_receipt_read_rows(
    [[maybe_unused]] llama_context* stage_ctx, [[maybe_unused]] std::int32_t layer,
    [[maybe_unused]] std::int32_t seq, [[maybe_unused]] const std::uint32_t* cells,
    [[maybe_unused]] std::size_t n_cells, [[maybe_unused]] llama_receipt_ubatch_fn on_rows,
    [[maybe_unused]] void* user_data, char* err_buf, std::size_t err_cap) noexcept {
#if defined(SKIPPY_SYS_CORE_ONLY)
    return fail_core_only(err_buf, err_cap);
#else
    const auto cells_span =
        make_span(cells, n_cells, "cells pointer is required", err_buf, err_cap);
    if (!cells_span) {
        return kReceiptInvalidArgument;
    }
    return finish_void(
        skippy::llama::read_rows(stage_ctx, layer, seq, *cells_span, on_rows, user_data), err_buf,
        err_cap);
#endif
}

extern "C" std::int32_t skippy_sys_receipt_pin_cells([[maybe_unused]] llama_context* stage_ctx,
                                                     [[maybe_unused]] const std::uint32_t* cells,
                                                     [[maybe_unused]] std::size_t n_cells,
                                                     [[maybe_unused]] const std::int32_t* streams,
                                                     [[maybe_unused]] std::size_t n_streams,
                                                     char* err_buf, std::size_t err_cap) noexcept {
#if defined(SKIPPY_SYS_CORE_ONLY)
    return fail_core_only(err_buf, err_cap);
#else
    const auto cells_span =
        make_span(cells, n_cells, "cells pointer is required", err_buf, err_cap);
    if (!cells_span) {
        return kReceiptInvalidArgument;
    }
    const auto streams_span =
        make_span(streams, n_streams, "streams pointer is required", err_buf, err_cap);
    if (!streams_span) {
        return kReceiptInvalidArgument;
    }
    return finish_void(skippy::llama::pin_cells(stage_ctx, *cells_span, *streams_span), err_buf,
                       err_cap);
#endif
}

extern "C" std::int32_t skippy_sys_receipt_kv_streams([[maybe_unused]] llama_context* stage_ctx,
                                                      [[maybe_unused]] std::uint32_t* out_streams,
                                                      char* err_buf, std::size_t err_cap) noexcept {
#if defined(SKIPPY_SYS_CORE_ONLY)
    return fail_core_only(err_buf, err_cap);
#else
    if (out_streams == nullptr) {
        write_err(err_buf, err_cap, "out_streams is required");
        return kReceiptInvalidArgument;
    }
    const auto res = skippy::llama::kv_streams(stage_ctx);
    if (!res) {
        return write_failure(res.error(), err_buf, err_cap);
    }
    *out_streams = *res;
    clear_err(err_buf, err_cap);
    return kReceiptOk;
#endif
}

extern "C" std::int32_t skippy_sys_receipt_eval_glue(
    [[maybe_unused]] llama_context* stage_ctx, [[maybe_unused]] SkippySysReceiptScratch* scratch,
    [[maybe_unused]] const struct llama_receipt_stage_input* stage_input,
    [[maybe_unused]] const struct llama_receipt_glue_request* request,
    [[maybe_unused]] llama_receipt_ubatch_fn on_result, [[maybe_unused]] void* user_data,
    char* err_buf, std::size_t err_cap) noexcept {
#if defined(SKIPPY_SYS_CORE_ONLY)
    return fail_core_only(err_buf, err_cap);
#else
    if (stage_input != nullptr && !valid_receipt_wire_header(*stage_input)) {
        write_err(err_buf, err_cap, "invalid stage_input ABI version or struct_size");
        return kReceiptInvalidArgument;
    }
    if (request == nullptr) {
        write_err(err_buf, err_cap, "a glue request is required");
        return kReceiptInvalidArgument;
    }
    if (!valid_receipt_wire_header(*request)) {
        write_err(err_buf, err_cap, "invalid glue request ABI version or struct_size");
        return kReceiptInvalidArgument;
    }
    const auto values_span = make_span(request->values, request->n_values,
                                       "glue values pointer is required", err_buf, err_cap);
    if (!values_span) {
        return kReceiptInvalidArgument;
    }
    if (!std::ranges::all_of(*values_span, [](const llama_receipt_glue_value& value) noexcept {
            return valid_receipt_wire_header(value);
        })) {
        write_err(err_buf, err_cap, "invalid glue value ABI version or struct_size");
        return kReceiptInvalidArgument;
    }
    if (scratch == nullptr) {
        write_err(err_buf, err_cap, "receipt scratch is required");
        return kReceiptInvalidArgument;
    }
    const std::optional<llama_receipt_stage_input> opt_input =
        stage_input != nullptr ? std::optional<llama_receipt_stage_input>{*stage_input}
                               : std::nullopt;
    return finish_void(skippy::llama::eval_glue(stage_ctx, scratch->inner, opt_input, request,
                                                on_result, user_data),
                       err_buf, err_cap);
#endif
}

extern "C" std::int32_t skippy_sys_receipt_eval_region(
    [[maybe_unused]] llama_context* stage_ctx, [[maybe_unused]] SkippySysReceiptScratch* scratch,
    [[maybe_unused]] const struct llama_receipt_stage_input* stage_input,
    [[maybe_unused]] const struct llama_receipt_glue_request* request,
    [[maybe_unused]] llama_receipt_ubatch_fn on_result, [[maybe_unused]] void* user_data,
    char* err_buf, std::size_t err_cap) noexcept {
#if defined(SKIPPY_SYS_CORE_ONLY)
    return fail_core_only(err_buf, err_cap);
#else
    if (stage_input != nullptr && !valid_receipt_wire_header(*stage_input)) {
        write_err(err_buf, err_cap, "invalid stage_input ABI version or struct_size");
        return kReceiptInvalidArgument;
    }
    if (request == nullptr) {
        write_err(err_buf, err_cap, "a region request is required");
        return kReceiptInvalidArgument;
    }
    if (!valid_receipt_wire_header(*request)) {
        write_err(err_buf, err_cap, "invalid region request ABI version or struct_size");
        return kReceiptInvalidArgument;
    }
    const auto values_span = make_span(request->values, request->n_values,
                                       "region values pointer is required", err_buf, err_cap);
    if (!values_span) {
        return kReceiptInvalidArgument;
    }
    if (!std::ranges::all_of(*values_span, [](const llama_receipt_glue_value& value) noexcept {
            return valid_receipt_wire_header(value);
        })) {
        write_err(err_buf, err_cap, "invalid glue value ABI version or struct_size");
        return kReceiptInvalidArgument;
    }
    if (scratch == nullptr) {
        write_err(err_buf, err_cap, "receipt scratch is required");
        return kReceiptInvalidArgument;
    }
    const std::optional<llama_receipt_stage_input> opt_input =
        stage_input != nullptr ? std::optional<llama_receipt_stage_input>{*stage_input}
                               : std::nullopt;
    return finish_void(skippy::llama::eval_region(stage_ctx, scratch->inner, opt_input, request,
                                                  on_result, user_data),
                       err_buf, err_cap);
#endif
}

extern "C" std::int32_t skippy_sys_receipt_eval_entry(
    [[maybe_unused]] llama_context* stage_ctx, [[maybe_unused]] SkippySysReceiptScratch* scratch,
    [[maybe_unused]] const std::int32_t* tokens, [[maybe_unused]] std::size_t n_tokens,
    [[maybe_unused]] const std::int32_t* pos, [[maybe_unused]] std::size_t n_pos,
    [[maybe_unused]] llama_receipt_ubatch_fn on_result, [[maybe_unused]] void* user_data,
    char* err_buf, std::size_t err_cap) noexcept {
#if defined(SKIPPY_SYS_CORE_ONLY)
    return fail_core_only(err_buf, err_cap);
#else
    if (scratch == nullptr) {
        write_err(err_buf, err_cap, "receipt scratch is required");
        return kReceiptInvalidArgument;
    }
    const auto tokens_span =
        make_span(tokens, n_tokens, "tokens pointer is required", err_buf, err_cap);
    if (!tokens_span) {
        return kReceiptInvalidArgument;
    }
    const auto pos_span = make_span(pos, n_pos, "positions pointer is required", err_buf, err_cap);
    if (!pos_span) {
        return kReceiptInvalidArgument;
    }
    return finish_void(skippy::llama::eval_entry(stage_ctx, scratch->inner, *tokens_span, *pos_span,
                                                 on_result, user_data),
                       err_buf, err_cap);
#endif
}

// NOLINTEND(skippy-no-raw-pointer)
