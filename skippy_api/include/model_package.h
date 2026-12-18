#pragma once

// GGUF model package metadata types and pure classification/math helpers.
//
// Ownership:
//   PackageFailure     value carrying an error code and owned message
//   PackageTensorInfo  value carrying an owned tensor name and parsed attributes
//
// Nothing here depends on llama.cpp.

#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <type_traits>

namespace skippy {

enum class PackageTensorRole : std::uint8_t {
    Unknown = 0,
    Metadata = 1,
    Embedding = 2,
    Layer = 3,
    FinalNorm = 4,
    Output = 5,
};

enum class PackageErrorCode : std::uint8_t {
    InvalidArgument,
    ModelError,
    IoError,
    InternalError,
    Unsupported,
};

struct PackageFailure {
    PackageErrorCode code;
    std::string message;
};

struct PackageTensorInfo {
    std::string name;
    std::optional<std::uint32_t> layer_index;
    PackageTensorRole role = PackageTensorRole::Unknown;
    std::uint32_t ggml_type = 0;
    std::uint64_t byte_size = 0;
    std::uint64_t element_count = 0;
};

static_assert(std::is_nothrow_move_constructible_v<PackageFailure>);
static_assert(std::is_nothrow_move_assignable_v<PackageFailure>);
static_assert(std::is_nothrow_move_constructible_v<PackageTensorInfo>);
static_assert(std::is_nothrow_move_assignable_v<PackageTensorInfo>);

/// Extracts the non-negative layer index from `^blk\.([0-9]+)\.` or
/// `^cache_.*_l([0-9]+)$`, returning `std::nullopt` on mismatch or int32 overflow.
[[nodiscard]] std::optional<std::uint32_t>
parse_package_layer_index(std::string_view name) noexcept;

/// Classifies a tensor's architectural role from its name and parsed layer index.
[[nodiscard]] PackageTensorRole
classify_package_tensor_role(std::string_view name,
                             std::optional<std::uint32_t> layer_index) noexcept;

/// Overflow-checked element product across `dims`; returns 0 if empty, any
/// dimension is <= 0, or the product overflows `std::uint64_t`.
[[nodiscard]] std::uint64_t
checked_package_element_count(std::span<const std::int64_t> dims) noexcept;

/// Aligns `value` up to a multiple of `alignment` (`0` returns `value` unchanged).
// NOLINTNEXTLINE(bugprone-easily-swappable-parameters): alignment follows the value being aligned
[[nodiscard]] constexpr std::size_t package_align_up(std::size_t value,
                                                     std::size_t alignment) noexcept {
    return alignment == 0 ? value : ((value + alignment - 1) / alignment) * alignment;
}

} // namespace skippy
