#pragma once

// Native llama/ggml receipt boundary: host-readable storage inspection,
// device digest proc lookup, ggml tensor -> `ReceiptDigestPlan` adaptation,
// quantized stored-row round-trip L2 error measurement, and prepared runtime
// source identity.
//
// Ownership:
//   ReceiptNativeErrorCode  a value
//   ReceiptNativeFailure    a value owning its diagnostic `message`
//   ReceiptStoredRowError   a value
//   GgmlDigestTarget        borrows caller-owned `const ggml_tensor*` pointers
//                           for the duration of `plan_ggml_digests()` only
//   is_buffer_host_readable(), lookup_receipt_digest_proc(),
//   plan_ggml_digests(), measure_stored_row_error()
//                           borrow caller-owned ggml buffers/backends/tensors
//                           for the duration of the call only and retain no
//                           pointers
//   receipt_runtime_source() returns a view of static-duration build metadata
//
// Threading: all functions here are stateless and thread-safe when callers
// synchronise any shared mutable `ggml_backend_t` / `ggml_backend_buffer_t`.

#include "../receipts_digest.h"
#include "ggml-backend.h"
#include "ggml.h"

#include <cstddef>
#include <cstdint>
#include <expected>
#include <span>
#include <string>
#include <string_view>

namespace skippy::llama {

/// Why a native receipt helper refused or failed an operation.
enum class ReceiptNativeErrorCode : std::uint8_t {
    InvalidArgument,
    Unsupported,
    RuntimeError,
};

/// A native receipt failure and the explanation that accompanies it.
struct ReceiptNativeFailure {
    ReceiptNativeErrorCode code = ReceiptNativeErrorCode::InvalidArgument;
    std::string message;
};

/// L2 distance of a stored cache row vs the computed reference and its
/// re-quantized rounding floor.
struct ReceiptStoredRowError {
    double stored_error = 0.0;
    double rounding_error = 0.0;
    double norm = 0.0;
};

// NOLINTBEGIN(skippy-no-raw-pointer): borrowed non-owning ggml backend/buffer/tensor handles and CUDA digest kernel ABI

/// Signature of the backend-exported `ggml_backend_receipt_digest` entry point.
using ReceiptDigestKernelFn = bool (*)(ggml_backend_t backend, const std::uint64_t* descs,
                                       int n_descs, const std::uint32_t* cells, int n_cells,
                                       std::uint64_t* bases, void* out);

/// Input tensor binding for `plan_ggml_digests`; non-owning.
struct GgmlDigestTarget {
    const ggml_tensor* tensor = nullptr;
    const ggml_tensor* rows = nullptr;
    ReceiptDigestAxis axis = ReceiptDigestAxis::single();
    bool unsigned_zeros = false;
};

/// True when synchronous `tensor_get` reads CPU-accessible storage without a
/// device copy. Does not imply CPU backend compatibility or synchronisation
/// with pending device work.
[[nodiscard]] bool is_buffer_host_readable(ggml_backend_buffer_t buffer) noexcept;

/// Returns the backend's `ggml_backend_receipt_digest` proc, or nullptr when
/// `backend` is null or its registry does not export device digests.
[[nodiscard]] ReceiptDigestKernelFn lookup_receipt_digest_proc(ggml_backend_t backend) noexcept;

/// Adapts ggml graph targets and cell indices into a pure `ReceiptDigestPlan`.
[[nodiscard]] std::expected<ReceiptDigestPlan, ReceiptDigestError>
plan_ggml_digests(std::span<const GgmlDigestTarget> targets, ggml_backend_t compute,
                  std::span<const std::uint32_t> cells);

/// Measures L2 error between `stored` (quantized or F32 row bytes of
/// `ggml_type`) and `computed` F32 values, along with the type's quantize
/// round-trip floor and reference norm.
[[nodiscard]] std::expected<ReceiptStoredRowError, ReceiptNativeFailure>
measure_stored_row_error(std::int32_t ggml_type, std::span<const std::byte> stored,
                         std::span<const float> computed) noexcept;

// NOLINTEND(skippy-no-raw-pointer)

/// Returns the prepared llama.cpp upstream SHA and patch-queue digest recorded
/// at configure time, or `"unknown"` when absent.
[[nodiscard]] std::string_view receipt_runtime_source() noexcept;

} // namespace skippy::llama
