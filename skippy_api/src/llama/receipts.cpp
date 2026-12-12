#include "llama/receipts.h"

#include "llama/sized_type.h"
#include "skippy/narrow.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <expected>
#include <limits>
#include <optional>
#include <ranges>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#ifndef SKIPPY_RECEIPT_SOURCE
#define SKIPPY_RECEIPT_SOURCE "unknown"
#endif

namespace skippy::llama {
namespace {

// NOLINTBEGIN(skippy-no-raw-pointer): borrowed non-owning ggml backend/buffer/tensor handles and type-trait tables

[[nodiscard]] const ggml_tensor* root_of(const ggml_tensor* tensor) noexcept {
    return tensor->view_src != nullptr ? tensor->view_src : tensor;
}

[[nodiscard]] bool is_tensor_on_host(const ggml_tensor* tensor) noexcept {
    if (tensor == nullptr || tensor->data == nullptr) return false;
    ggml_backend_buffer_t buffer = root_of(tensor)->buffer;
    return buffer != nullptr && ggml_backend_buffer_is_host(buffer);
}

[[nodiscard]] bool is_tensor_on_device(const ggml_tensor* tensor, ggml_backend_dev_t dev) noexcept {
    if (tensor == nullptr || tensor->data == nullptr || dev == nullptr) return false;
    ggml_backend_buffer_t buffer = root_of(tensor)->buffer;
    if (buffer == nullptr || ggml_backend_buffer_is_host(buffer)) return false;
    return ggml_backend_buft_get_device(ggml_backend_buffer_get_type(buffer)) == dev;
}

[[nodiscard]] constexpr std::optional<ReceiptDigestConversion>
conversion_of(enum ggml_type type) noexcept {
    switch (type) {
    case GGML_TYPE_F32:
    case GGML_TYPE_I32: return ReceiptDigestConversion::Raw;
    case GGML_TYPE_F16: return ReceiptDigestConversion::F16;
    case GGML_TYPE_BF16: return ReceiptDigestConversion::Bf16;
    default: return std::nullopt;
    }
}

[[nodiscard]] std::expected<ReceiptStoredRowError, ReceiptNativeFailure>
measure_stored_row_error_impl(std::int32_t ggml_type_id, std::span<const std::byte> stored,
                              std::span<const float> computed) {
    const auto type_wire = skippy::narrow<std::uint32_t>(ggml_type_id);
    if (!type_wire.has_value() || *type_wire >= static_cast<std::uint32_t>(GGML_TYPE_COUNT) ||
        computed.empty()) {
        return std::unexpected(ReceiptNativeFailure{
            .code = ReceiptNativeErrorCode::InvalidArgument,
            .message = "a cache type, both rows and the outputs are required",
        });
    }
    const std::optional<std::int64_t> n = skippy::narrow<std::int64_t>(computed.size());
    if (!n.has_value() || *n <= 0) {
        return std::unexpected(ReceiptNativeFailure{
            .code = ReceiptNativeErrorCode::InvalidArgument,
            .message = "stored row length overflows",
        });
    }

    const auto sized_type = SizedGgmlType::parse(*type_wire);
    const enum ggml_type type =
        sized_type.has_value()
            ? sized_type->native()
            : static_cast<enum ggml_type>(*type_wire); // bounded by: *type_wire < GGML_TYPE_COUNT
    const struct ggml_type_traits* const traits = ggml_get_type_traits(type);
    const std::int64_t blck = sized_type.has_value() ? sized_type->block() : 0;
    const std::size_t type_size = sized_type.has_value() ? sized_type->element() : 0U;
    if (!sized_type.has_value() || traits == nullptr ||
        (type != GGML_TYPE_F32 && traits->to_float == nullptr) ||
        ggml_quantize_requires_imatrix(type) || blck <= 0 || type_size == 0 || *n % blck != 0) {
        const char* const raw_name = ggml_type_name(type);
        const std::string_view type_name = raw_name != nullptr ? raw_name : "unknown";
        return std::unexpected(ReceiptNativeFailure{
            .code = ReceiptNativeErrorCode::Unsupported,
            .message = "cannot compare stored rows of type " + std::string{type_name},
        });
    }

    const std::optional<std::uint64_t> n_blocks = skippy::narrow<std::uint64_t>(*n / blck);
    const std::optional<std::uint64_t> n_u64 = skippy::narrow<std::uint64_t>(*n);
    constexpr std::uint64_t kMaxSize = std::numeric_limits<std::size_t>::max();
    if (!n_blocks.has_value() || !n_u64.has_value() || *n_blocks > kMaxSize / type_size ||
        *n_u64 > kMaxSize / sizeof(float)) {
        return std::unexpected(ReceiptNativeFailure{
            .code = ReceiptNativeErrorCode::InvalidArgument,
            .message = "stored row length overflows",
        });
    }

    const std::size_t expected_bytes = ggml_row_size(type, *n);
    if (stored.size() != expected_bytes) {
        const char* const raw_name = ggml_type_name(type);
        const std::string_view type_name = raw_name != nullptr ? raw_name : "unknown";
        return std::unexpected(ReceiptNativeFailure{
            .code = ReceiptNativeErrorCode::InvalidArgument,
            .message = "a stored row of " + std::to_string(*n) + " " + std::string{type_name} +
                       " values has " + std::to_string(expected_bytes) + " bytes, not " +
                       std::to_string(stored.size()),
        });
    }

    const std::size_t count = computed.size();
    std::vector<float> stored_values(count);
    std::vector<float> rounded(count);
    std::vector<std::uint8_t> quantized(expected_bytes);

    if (type == GGML_TYPE_F32) {
        std::ranges::copy(stored, std::as_writable_bytes(std::span{stored_values}).begin());
        std::ranges::copy(computed, rounded.begin());
    } else {
        traits->to_float(stored.data(), stored_values.data(), *n);
        ggml_quantize_chunk(type, computed.data(), quantized.data(), 0, 1, *n, nullptr);
        traits->to_float(quantized.data(), rounded.data(), *n);
    }

    double stored_sum = 0.0;
    double rounding_sum = 0.0;
    double norm_sum = 0.0;
    std::ranges::for_each(std::views::iota(std::size_t{0}, count), [&](std::size_t index) noexcept {
        const auto c = static_cast<double>(computed[index]);
        const double ds = static_cast<double>(stored_values[index]) - c;
        const double dr = static_cast<double>(rounded[index]) - c;
        stored_sum += ds * ds;
        rounding_sum += dr * dr;
        norm_sum += c * c;
    });

    return ReceiptStoredRowError{
        .stored_error = std::sqrt(stored_sum),
        .rounding_error = std::sqrt(rounding_sum),
        .norm = std::sqrt(norm_sum),
    };
}

// NOLINTEND(skippy-no-raw-pointer)

} // namespace

// NOLINTBEGIN(skippy-no-raw-pointer): borrowed non-owning ggml backend/buffer/tensor handles

bool is_buffer_host_readable(ggml_backend_buffer_t buffer) noexcept {
    if (buffer == nullptr) return false;
    if (ggml_backend_buffer_is_host(buffer)) return true;
    ggml_backend_dev_t dev = ggml_backend_buft_get_device(ggml_backend_buffer_get_type(buffer));
    ggml_backend_reg_t reg = dev != nullptr ? ggml_backend_dev_backend_reg(dev) : nullptr;
    if (reg == nullptr) return false;
    using HostReadableFn = bool (*)(ggml_backend_buffer_t);
    auto host_readable = reinterpret_cast<HostReadableFn>(
        ggml_backend_reg_get_proc_address(reg, "ggml_backend_buffer_is_host_readable"));
    return host_readable != nullptr && host_readable(buffer);
}

ReceiptDigestKernelFn lookup_receipt_digest_proc(ggml_backend_t backend) noexcept {
    ggml_backend_dev_t dev = backend != nullptr ? ggml_backend_get_device(backend) : nullptr;
    ggml_backend_reg_t reg = dev != nullptr ? ggml_backend_dev_backend_reg(dev) : nullptr;
    if (reg == nullptr) return nullptr;
    return reinterpret_cast<ReceiptDigestKernelFn>(
        ggml_backend_reg_get_proc_address(reg, "ggml_backend_receipt_digest"));
}

std::expected<ReceiptDigestPlan, ReceiptDigestError>
plan_ggml_digests(std::span<const GgmlDigestTarget> targets, ggml_backend_t compute,
                  std::span<const std::uint32_t> cells) {
    if (targets.empty()) {
        return std::unexpected(ReceiptDigestError::EmptyTargets);
    }
    ggml_backend_dev_t dev = compute != nullptr ? ggml_backend_get_device(compute) : nullptr;
    if (dev == nullptr) {
        return std::unexpected(ReceiptDigestError::DeviceMismatch);
    }

    std::vector<ReceiptDigestTargetSpec> specs;
    specs.reserve(targets.size());
    std::ranges::transform(targets, std::back_inserter(specs), [&](const GgmlDigestTarget& target) {
        ReceiptDigestTargetSpec spec{};
        if (target.rows != nullptr) {
            spec.is_stored_rows = true;
            spec.on_compute_device = is_tensor_on_device(target.rows, dev);
            if (spec.on_compute_device) {
                spec.device_address =
                    static_cast<std::uint64_t>(reinterpret_cast<std::uintptr_t>(target.rows->data));
                spec.row_bytes = ggml_row_size(target.rows->type, target.rows->ne[0]);
                spec.stored_stride = target.rows->nb[1];
            }
            return spec;
        }
        spec.is_stored_rows = false;
        spec.on_host = is_tensor_on_host(target.tensor);
        spec.on_compute_device = is_tensor_on_device(target.tensor, dev);
        spec.axis = target.axis;
        if (target.tensor != nullptr) {
            spec.device_address =
                static_cast<std::uint64_t>(reinterpret_cast<std::uintptr_t>(target.tensor->data));
            spec.conversion = conversion_of(target.tensor->type);
            spec.element_bytes = ggml_type_size(target.tensor->type);
            std::ranges::copy(target.tensor->ne, spec.ne.begin());
            std::ranges::copy(target.tensor->nb, spec.nb.begin());
            spec.unsigned_zeros = target.unsigned_zeros && target.tensor->type != GGML_TYPE_I32;
        }
        return spec;
    });

    return skippy::plan_receipt_digests(specs, cells);
}

std::expected<ReceiptStoredRowError, ReceiptNativeFailure>
measure_stored_row_error(std::int32_t ggml_type, std::span<const std::byte> stored,
                         std::span<const float> computed) noexcept {
    try {
        return measure_stored_row_error_impl(ggml_type, stored, computed);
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

// NOLINTEND(skippy-no-raw-pointer)

std::string_view receipt_runtime_source() noexcept { return SKIPPY_RECEIPT_SOURCE; }

} // namespace skippy::llama
