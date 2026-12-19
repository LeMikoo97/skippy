#pragma once

// Pure C++23 receipt value layout, column gather/conversion, negative-zero
// canonicalisation, KV row-copy coalescing, and L2 row-distance evaluation.
//
// Ownership:
//   ReceiptScalarType         a value
//   ReceiptValueError         a value
//   ReceiptAttentionWindowKind a value
//   ReceiptTokenAxis          a value: tracked axis 0..3 or Single (4), proven by make()
//   ReceiptBlockSize          a value: positive element block width, proven by make()
//   ReceiptTensorLayout       a value: validated 4D shape/strides/offset with overflow-safe
//                             element_count() and byte_size(), proven by make()
//   ReceiptCopyRange          a value: source/destination byte offsets and extent
//   ReceiptRowCopySpec        a value: parameter bundle for coalesce_row_copies
//   ReceiptColumnTargetFlags  a value: target flags for needs_column_conversion
//   ReceiptRowDistanceInputs  a value: non-owning spans for compute_receipt_row_distance
//   ReceiptRowDistance        a value: L2 distance metrics
//
// Threading: all types are immutable value types or non-owning parameter
// bundles; functions operate solely on caller-provided spans and scratch
// buffers with no internal state or synchronisation.
//
// Nothing here depends on llama.cpp.

#include "skippy/narrow.h"

#include <algorithm>
#include <array>
#include <bit>
#include <compare>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <limits>
#include <optional>
#include <span>
#include <type_traits>
#include <vector>

namespace skippy {

/// Scalar element representation tracked by receipt value readback.
enum class ReceiptScalarType : std::uint8_t {
    F32,
    F16,
    Bf16,
    I32,
    Other,
};

/// Why a receipt value layout or readback operation was refused.
enum class ReceiptValueError : std::uint8_t {
    InvalidAxis,
    NegativeExtent,
    ZeroBlockSize,
    MissingElementSize,
    ElementSizeMismatch,
    InvalidBlockExtent,
    Overflow,
    TruncatedBuffer,
    MismatchedLengths,
    UnsupportedScalarType,
};

/// Which positions an attention op's queries attend to.
enum class ReceiptAttentionWindowKind : std::uint8_t {
    Causal = 0,
    Sliding = 1,
    Chunked = 2,
    Unsupported = 255,
};

/// Axis along which a tensor holds one column per token (`0..3`), or `Single` (`4`)
/// when the whole tensor represents one column.
class ReceiptTokenAxis {
public:
    static constexpr std::int32_t kMaxTrackedAxis = 3;
    static constexpr std::int32_t kSingleAxis = 4;

    [[nodiscard]] static constexpr std::expected<ReceiptTokenAxis, ReceiptValueError>
    make(std::int32_t axis) noexcept {
        if (axis < 0 || axis > kSingleAxis) {
            return std::unexpected(ReceiptValueError::InvalidAxis);
        }
        return ReceiptTokenAxis{axis};
    }

    [[nodiscard]] static constexpr ReceiptTokenAxis single() noexcept {
        return ReceiptTokenAxis{kSingleAxis};
    }

    [[nodiscard]] constexpr bool is_tracked() const noexcept {
        return axis_ >= 0 && axis_ <= kMaxTrackedAxis;
    }

    [[nodiscard]] constexpr bool is_single() const noexcept { return axis_ == kSingleAxis; }

    [[nodiscard]] constexpr std::optional<std::size_t> axis_index() const noexcept {
        if (!is_tracked()) return std::nullopt;
        return static_cast<std::size_t>(axis_); // bounded by: is_tracked() ensures 0 <= axis_ <= 3
    }

    [[nodiscard]] constexpr std::int32_t raw_axis() const noexcept { return axis_; }

    friend constexpr bool operator==(ReceiptTokenAxis, ReceiptTokenAxis) = default;
    friend constexpr auto operator<=>(ReceiptTokenAxis, ReceiptTokenAxis) = default;

private:
    explicit constexpr ReceiptTokenAxis(std::int32_t axis) noexcept : axis_(axis) {}
    std::int32_t axis_;
};

static_assert(!std::is_default_constructible_v<ReceiptTokenAxis>);
static_assert(!std::is_constructible_v<ReceiptTokenAxis, std::int32_t>);
static_assert(std::is_trivially_copyable_v<ReceiptTokenAxis>);

/// Positive block element count (`1` for unblocked scalars, `> 1` for quantized blocks).
class ReceiptBlockSize {
public:
    [[nodiscard]] static constexpr std::expected<ReceiptBlockSize, ReceiptValueError>
    make(std::size_t block_size) noexcept {
        if (block_size == 0) {
            return std::unexpected(ReceiptValueError::ZeroBlockSize);
        }
        return ReceiptBlockSize{block_size};
    }

    [[nodiscard]] static constexpr ReceiptBlockSize one() noexcept { return ReceiptBlockSize{1}; }

    [[nodiscard]] constexpr std::size_t elements() const noexcept { return value_; }

    friend constexpr bool operator==(ReceiptBlockSize, ReceiptBlockSize) = default;
    friend constexpr auto operator<=>(ReceiptBlockSize, ReceiptBlockSize) = default;

private:
    explicit constexpr ReceiptBlockSize(std::size_t value) noexcept : value_(value) {}
    std::size_t value_;
};

static_assert(!std::is_default_constructible_v<ReceiptBlockSize>);
static_assert(!std::is_constructible_v<ReceiptBlockSize, std::size_t>);
static_assert(std::is_trivially_copyable_v<ReceiptBlockSize>);

/// Validated 4D tensor shape, byte strides, element size, and view offset in its root buffer.
class ReceiptTensorLayout {
public:
    [[nodiscard]] static constexpr std::expected<ReceiptTensorLayout, ReceiptValueError>
    make(ReceiptScalarType type, std::size_t element_bytes, std::array<std::int64_t, 4> ne,
         std::array<std::size_t, 4> nb, std::size_t view_offset = 0,
         ReceiptBlockSize block_size = ReceiptBlockSize::one()) noexcept;

    [[nodiscard]] static constexpr std::expected<ReceiptTensorLayout, ReceiptValueError>
    make_contiguous(ReceiptScalarType type, std::size_t element_bytes,
                    std::array<std::int64_t, 4> ne, std::size_t view_offset = 0) noexcept;

    [[nodiscard]] constexpr ReceiptScalarType scalar_type() const noexcept { return type_; }
    [[nodiscard]] constexpr std::size_t element_bytes() const noexcept { return element_bytes_; }
    [[nodiscard]] constexpr ReceiptBlockSize block_size() const noexcept { return block_size_; }
    [[nodiscard]] constexpr std::array<std::int64_t, 4> ne() const noexcept { return ne_; }
    [[nodiscard]] constexpr std::array<std::size_t, 4> nb() const noexcept { return nb_; }
    [[nodiscard]] constexpr std::size_t view_offset() const noexcept { return view_offset_; }
    [[nodiscard]] constexpr std::size_t element_count() const noexcept { return element_count_; }
    [[nodiscard]] constexpr std::size_t byte_size() const noexcept { return byte_size_; }
    [[nodiscard]] constexpr bool is_empty() const noexcept { return element_count_ == 0; }

    [[nodiscard]] constexpr bool is_contiguous() const noexcept {
        std::size_t next_nb = element_bytes_;
        const auto ne0 = static_cast<std::size_t>(ne_[0]); // bounded by: make() ensures ne_[0] >= 0
        if (ne0 != block_size_.elements() && nb_[0] != next_nb) {
            return false;
        }
        next_nb *= ne0 / block_size_.elements();
        constexpr std::array<std::size_t, 3> kOuterDims = {1, 2, 3};
        return std::ranges::all_of(kOuterDims, [&ne = ne_, &nb = nb_, &next_nb](std::size_t dim) {
            if (ne[dim] != 1 && nb[dim] != next_nb) {
                return false;
            }
            next_nb *=
                static_cast<std::size_t>(ne[dim]); // bounded by: make() ensures ne_[dim] >= 0
            return true;
        });
    }

    [[nodiscard]] constexpr bool same_shape(const ReceiptTensorLayout& other) const noexcept {
        return ne_ == other.ne_;
    }

    friend constexpr bool operator==(const ReceiptTensorLayout&,
                                     const ReceiptTensorLayout&) = default;

private:
    struct Spec {
        ReceiptScalarType type;
        std::size_t element_bytes;
        ReceiptBlockSize block_size;
        std::array<std::int64_t, 4> ne;
        std::array<std::size_t, 4> nb;
        std::size_t view_offset;
        std::size_t element_count;
        std::size_t byte_size;
    };

    explicit constexpr ReceiptTensorLayout(Spec spec) noexcept
        : type_(spec.type), element_bytes_(spec.element_bytes), block_size_(spec.block_size),
          ne_(spec.ne), nb_(spec.nb), view_offset_(spec.view_offset),
          element_count_(spec.element_count), byte_size_(spec.byte_size) {}

    ReceiptScalarType type_;
    std::size_t element_bytes_;
    ReceiptBlockSize block_size_;
    std::array<std::int64_t, 4> ne_;
    std::array<std::size_t, 4> nb_;
    std::size_t view_offset_;
    std::size_t element_count_;
    std::size_t byte_size_;
};

static_assert(!std::is_default_constructible_v<ReceiptTensorLayout>);
static_assert(
    !std::is_constructible_v<ReceiptTensorLayout, ReceiptScalarType, std::size_t,
                             std::array<std::int64_t, 4>, std::array<std::size_t, 4>, std::size_t>);
static_assert(std::is_trivially_copyable_v<ReceiptTensorLayout>);

namespace detail {

[[nodiscard]] constexpr std::expected<void, ReceiptValueError>
validate_layout_scalar(ReceiptScalarType type, std::size_t element_bytes,
                       ReceiptBlockSize block_size) noexcept {
    if (type == ReceiptScalarType::Other) return {};
    if (element_bytes == 0) return std::unexpected(ReceiptValueError::MissingElementSize);
    if (block_size.elements() != 1) return std::unexpected(ReceiptValueError::InvalidBlockExtent);
    const std::size_t expected =
        (type == ReceiptScalarType::F16 || type == ReceiptScalarType::Bf16) ? 2U : 4U;
    if (element_bytes != expected) return std::unexpected(ReceiptValueError::ElementSizeMismatch);
    return {};
}

[[nodiscard]] constexpr std::expected<std::size_t, ReceiptValueError>
compute_layout_element_count(std::array<std::int64_t, 4> ne) noexcept {
    if (std::ranges::any_of(ne, [](std::int64_t extent) { return extent == 0; })) {
        return std::size_t{0};
    }
    std::optional<std::uint64_t> product = std::uint64_t{1};
    std::ranges::for_each(ne, [&](std::int64_t extent) {
        if (!product) return;
        const auto u = narrow<std::uint64_t>(extent);
        product = u ? checked_mul(*product, *u) : std::nullopt;
    });
    if (!product || !narrow<std::int64_t>(*product)) {
        return std::unexpected(ReceiptValueError::Overflow);
    }
    const auto count_sz = narrow<std::size_t>(*product);
    if (!count_sz) return std::unexpected(ReceiptValueError::Overflow);
    return *count_sz;
}

[[nodiscard]] constexpr std::expected<std::size_t, ReceiptValueError>
add_outer_dim_spans(std::size_t initial_bytes, std::array<std::int64_t, 4> ne,
                    std::array<std::size_t, 4> nb, std::span<const std::size_t> dims) noexcept {
    std::optional<std::size_t> bytes = initial_bytes;
    std::ranges::for_each(dims, [&](std::size_t dim) {
        if (!bytes) return;
        const auto span_count = narrow<std::size_t>(ne[dim] - 1);
        const auto dim_bytes = span_count ? checked_mul(*span_count, nb[dim]) : std::nullopt;
        bytes = dim_bytes ? checked_add(*bytes, *dim_bytes) : std::nullopt;
    });
    if (!bytes) return std::unexpected(ReceiptValueError::Overflow);
    return *bytes;
}

[[nodiscard]] constexpr std::expected<std::size_t, ReceiptValueError>
compute_layout_byte_size(std::size_t element_bytes, ReceiptBlockSize block_size,
                         std::array<std::int64_t, 4> ne, std::array<std::size_t, 4> nb) noexcept {
    if (block_size.elements() == 1) {
        constexpr std::array<std::size_t, 4> kAllDims = {0, 1, 2, 3};
        return add_outer_dim_spans(element_bytes, ne, nb, kAllDims);
    }
    const auto ne0_sz = narrow<std::size_t>(ne[0]);
    if (!ne0_sz) return std::unexpected(ReceiptValueError::Overflow);
    const auto initial = checked_mul(*ne0_sz / block_size.elements(), nb[0]);
    if (!initial) return std::unexpected(ReceiptValueError::Overflow);
    constexpr std::array<std::size_t, 3> kOuterDims = {1, 2, 3};
    return add_outer_dim_spans(*initial, ne, nb, kOuterDims);
}

} // namespace detail

constexpr std::expected<ReceiptTensorLayout, ReceiptValueError>
ReceiptTensorLayout::make(ReceiptScalarType type, std::size_t element_bytes,
                          std::array<std::int64_t, 4> ne, std::array<std::size_t, 4> nb,
                          std::size_t view_offset, ReceiptBlockSize block_size) noexcept {
    if (std::ranges::any_of(ne, [](std::int64_t extent) { return extent < 0; })) {
        return std::unexpected(ReceiptValueError::NegativeExtent);
    }
    if (const auto ok = detail::validate_layout_scalar(type, element_bytes, block_size); !ok) {
        return std::unexpected(ok.error());
    }
    const auto ne0_sz = narrow<std::size_t>(ne[0]);
    if (!ne0_sz) return std::unexpected(ReceiptValueError::Overflow);
    if (block_size.elements() > 1 && *ne0_sz > 0 && (*ne0_sz % block_size.elements()) != 0) {
        return std::unexpected(ReceiptValueError::InvalidBlockExtent);
    }
    const auto element_count = detail::compute_layout_element_count(ne);
    if (!element_count) return std::unexpected(element_count.error());

    std::size_t byte_size = 0;
    if (*element_count > 0) {
        const auto bytes = detail::compute_layout_byte_size(element_bytes, block_size, ne, nb);
        if (!bytes) return std::unexpected(bytes.error());
        byte_size = *bytes;
    }
    if (!checked_add(view_offset, byte_size)) {
        return std::unexpected(ReceiptValueError::Overflow);
    }
    return ReceiptTensorLayout{Spec{
        .type = type,
        .element_bytes = element_bytes,
        .block_size = block_size,
        .ne = ne,
        .nb = nb,
        .view_offset = view_offset,
        .element_count = *element_count,
        .byte_size = byte_size,
    }};
}

constexpr std::expected<ReceiptTensorLayout, ReceiptValueError>
ReceiptTensorLayout::make_contiguous(ReceiptScalarType type, std::size_t element_bytes,
                                     std::array<std::int64_t, 4> ne,
                                     std::size_t view_offset) noexcept {
    if (std::ranges::any_of(ne, [](std::int64_t extent) { return extent < 0; })) {
        return std::unexpected(ReceiptValueError::NegativeExtent);
    }
    const auto ne0 = narrow<std::size_t>(ne[0]);
    const auto ne1 = narrow<std::size_t>(ne[1]);
    const auto ne2 = narrow<std::size_t>(ne[2]);
    if (!ne0 || !ne1 || !ne2) return std::unexpected(ReceiptValueError::Overflow);

    const auto nb1 = checked_mul(element_bytes, *ne0);
    if (!nb1) return std::unexpected(ReceiptValueError::Overflow);
    const auto nb2 = checked_mul(*nb1, *ne1);
    if (!nb2) return std::unexpected(ReceiptValueError::Overflow);
    const auto nb3 = checked_mul(*nb2, *ne2);
    if (!nb3) return std::unexpected(ReceiptValueError::Overflow);

    return make(type, element_bytes, ne, {element_bytes, *nb1, *nb2, *nb3}, view_offset);
}

/// Target flags determining whether a receipt tensor requires host column gathering/conversion.
struct ReceiptColumnTargetFlags {
    bool stored_rows = false;
    bool digested = false;
};

/// One contiguous byte copy planned from stored cache rows to a packed host buffer.
struct ReceiptCopyRange {
    std::size_t src_offset = 0;
    std::size_t dst_offset = 0;
    std::size_t size_bytes = 0;

    friend constexpr bool operator==(const ReceiptCopyRange&, const ReceiptCopyRange&) = default;
};

/// Row layout and destination offset inputs for `coalesce_row_copies`.
struct ReceiptRowCopySpec {
    std::size_t base_offset = 0;
    std::size_t row_bytes = 0;
    std::size_t row_stride = 0;
    std::size_t dst_offset = 0;
};

/// Non-owning float spans compared by `compute_receipt_row_distance`.
struct ReceiptRowDistanceInputs {
    std::span<const float> stored_dequantized;
    std::span<const float> rounded_reference;
    std::span<const float> computed_reference;
};

/// L2 distances between a stored row, its rounded reference, and the unquantised reference.
struct ReceiptRowDistance {
    double stored_l2 = 0.0;
    double rounding_l2 = 0.0;
    double reference_norm = 0.0;

    friend constexpr bool operator==(const ReceiptRowDistance&,
                                     const ReceiptRowDistance&) = default;
};

/// Number of token columns represented by `layout` along `axis` (`0` when empty).
[[nodiscard]] constexpr std::int64_t columns_of(const ReceiptTensorLayout& layout,
                                                ReceiptTokenAxis axis) noexcept {
    if (layout.is_empty()) return 0;
    if (const auto dim = axis.axis_index()) return layout.ne()[*dim];
    return 1;
}

/// Elements per column along `axis`, or `std::nullopt` on `int64_t` overflow.
[[nodiscard]] constexpr std::optional<std::int64_t> column_length(const ReceiptTensorLayout& layout,
                                                                  ReceiptTokenAxis axis) noexcept {
    const std::optional<std::size_t> tracked_dim = axis.axis_index();
    std::optional<std::uint64_t> len = std::uint64_t{1};
    std::ranges::for_each(std::array<std::size_t, 4>{0, 1, 2, 3}, [&](std::size_t dim) {
        if (!len) return;
        if (tracked_dim && dim == *tracked_dim) return;
        const auto extent = narrow<std::uint64_t>(layout.ne()[dim]);
        if (!extent) {
            len = std::nullopt;
            return;
        }
        len = checked_mul(*len, *extent);
    });
    if (!len) return std::nullopt;
    return narrow<std::int64_t>(*len);
}

/// True iff columns along `axis` lie contiguously in memory starting at `layout.view_offset()`.
[[nodiscard]] constexpr bool contiguous_columns(const ReceiptTensorLayout& layout,
                                                ReceiptTokenAxis axis) noexcept {
    if (!layout.is_contiguous()) return false;
    const std::optional<std::size_t> dim = axis.axis_index();
    if (!dim) return true;
    constexpr std::array<std::size_t, 4> kDims = {0, 1, 2, 3};
    return std::ranges::all_of(kDims,
                               [&](std::size_t k) { return k <= *dim || layout.ne()[k] == 1; });
}

/// Scalar type reported for unpacked receipt values (`I32` stays `I32`; floats report as `F32`).
[[nodiscard]] constexpr ReceiptScalarType reported_scalar_type(ReceiptScalarType type) noexcept {
    return type == ReceiptScalarType::I32 ? ReceiptScalarType::I32 : ReceiptScalarType::F32;
}

/// True when a graph value must be gathered or converted to `F32`/`I32` before reporting.
[[nodiscard]] constexpr bool needs_column_conversion(const ReceiptTensorLayout& layout,
                                                     ReceiptTokenAxis axis,
                                                     ReceiptColumnTargetFlags flags) noexcept {
    return !flags.stored_rows && !flags.digested &&
           (layout.scalar_type() != reported_scalar_type(layout.scalar_type()) ||
            !contiguous_columns(layout, axis));
}

/// Converts IEEE-754 binary16 bits to IEEE-754 binary32 (exact match to ggml).
[[nodiscard]] constexpr float f16_bits_to_f32(std::uint16_t bits) noexcept {
    const std::uint32_t w = static_cast<std::uint32_t>(bits) << 16U;
    const std::uint32_t sign = w & 0x8000'0000U;
    const std::uint32_t two_w = w + w;

    constexpr std::uint32_t kExpOffset = std::uint32_t{0xE0} << 23U;
    constexpr float kExpScale = 0x1.0p-112F;
    const float normalized_value = std::bit_cast<float>((two_w >> 4U) + kExpOffset) * kExpScale;

    constexpr std::uint32_t kMagicMask = std::uint32_t{126} << 23U;
    constexpr float kMagicBias = 0.5F;
    const float denormalized_value = std::bit_cast<float>((two_w >> 17U) | kMagicMask) - kMagicBias;

    constexpr std::uint32_t kDenormalizedCutoff = std::uint32_t{1} << 27U;
    const std::uint32_t result =
        sign | (two_w < kDenormalizedCutoff ? std::bit_cast<std::uint32_t>(denormalized_value)
                                            : std::bit_cast<std::uint32_t>(normalized_value));
    return std::bit_cast<float>(result);
}

/// Converts bfloat16 bits to IEEE-754 binary32 (exact match to ggml).
[[nodiscard]] constexpr float bf16_bits_to_f32(std::uint16_t bits) noexcept {
    return std::bit_cast<float>(static_cast<std::uint32_t>(bits) << 16U);
}

/// Canonicalises `-0.0F` (`0x80000000`) to `+0.0F` (`0x00000000`) in place over `bytes`.
[[nodiscard]] std::expected<void, ReceiptValueError>
clear_negative_zeros_f32(std::span<std::byte> bytes) noexcept;

/// Returns column-major `F32` or `I32` bytes for `layout` from `root_bytes`.
/// Zero-copy into `root_bytes` when already contiguous in reported type; otherwise gathers/converts
/// into `scratch` and returns a view into `scratch`.
[[nodiscard]] std::expected<std::span<const std::byte>, ReceiptValueError>
read_columns_to_host(std::span<const std::byte> root_bytes, const ReceiptTensorLayout& layout,
                     ReceiptTokenAxis axis, std::vector<std::byte>& scratch);

/// Plans host readback ranges for `cells`, coalescing contiguous cell runs when `row_stride ==
/// row_bytes`.
[[nodiscard]] std::expected<std::vector<ReceiptCopyRange>, ReceiptValueError>
coalesce_row_copies(std::span<const std::uint32_t> cells, ReceiptRowCopySpec spec);

/// Computes L2 distances between `stored_dequantized`, `rounded_reference`, and
/// `computed_reference`.
[[nodiscard]] std::expected<ReceiptRowDistance, ReceiptValueError>
compute_receipt_row_distance(ReceiptRowDistanceInputs inputs) noexcept;

} // namespace skippy
