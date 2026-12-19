#pragma once

// Pure C++23 device receipt-digest descriptor planner: validates tensor shapes,
// strides, scalar conversions, and cell indices into 8-word (64-byte)
// device-digest descriptors and a move-only `ReceiptDigestPlan`.
//
// Ownership:
//   ReceiptDigestConversion  a value
//   ReceiptDigestFlags       a value
//   ReceiptDigestError       a value
//   ReceiptDigestAxis        a value: tracked axis `0..3` or `Single` (`4`),
//                            proven at construction by `make()` / `single()`
//   ReceiptDigestDescriptor  a value: 64-byte ABI descriptor words
//   ReceiptDigestTargetSpec  a value: pure host/device target geometry
//   ReceiptDigestPlan        move-only owner of `descriptors_`, `first_digests_`,
//                            `cells_`, and `bases_`; borrows nothing.
//                            `descriptors()`, `first_digests()`, `cells()`, and
//                            `bases()` return views into owned storage, valid
//                            until the next mutating call or destruction.
//
// Threading: `ReceiptDigestPlan` is *not thread-affine; serialise calls*: it
// may move to another thread, and its owner serialises every call on it and
// keeps it alive and unchanged while device digest work reads its buffers.
//
// Nothing here depends on llama.cpp.

#include "skippy/poison.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <limits>
#include <optional>
#include <span>
#include <type_traits>
#include <vector>

namespace skippy {

/// Element conversion performed on the device while computing column digests.
enum class ReceiptDigestConversion : std::uint8_t {
    Raw = 0,
    F16 = 1,
    Bf16 = 2,
};

/// Descriptor bit flags encoded in word 6 of `ReceiptDigestDescriptor`.
enum class ReceiptDigestFlags : std::uint64_t {
    None = 0,
    CellIndexed = 1ULL << 8U,
    UnsignedZero = 1ULL << 9U,
};

/// Why planning a receipt digest descriptor or plan was refused.
enum class ReceiptDigestError : std::uint8_t {
    EmptyTargets,
    HostOnlyTargets,
    AxisZeroUnsupported,
    NonContiguousDim0,
    UnsupportedScalarType,
    NonUniformSegmentStrides,
    InvalidExtents,
    Overflow,
    DeviceMismatch,
};

/// Validated token axis (`0..3` tracked, or `4` single/untracked).
class ReceiptDigestAxis {
public:
    static constexpr std::int32_t kSingleValue = 4;

    /// Returns `InvalidExtents` when `axis` is outside `[0, 4]`.
    [[nodiscard]] static constexpr std::expected<ReceiptDigestAxis, ReceiptDigestError>
    make(std::int32_t axis) noexcept {
        if (axis < 0 || axis > kSingleValue) {
            return std::unexpected(ReceiptDigestError::InvalidExtents);
        }
        return ReceiptDigestAxis{axis};
    }

    [[nodiscard]] static constexpr ReceiptDigestAxis single() noexcept {
        return ReceiptDigestAxis{kSingleValue};
    }

    [[nodiscard]] constexpr bool is_tracked() const noexcept {
        return axis_ >= 0 && axis_ < kSingleValue;
    }

    [[nodiscard]] constexpr bool is_single() const noexcept { return axis_ == kSingleValue; }

    [[nodiscard]] constexpr std::optional<std::size_t> axis_index() const noexcept {
        if (!is_tracked()) return std::nullopt;
        return static_cast<std::size_t>(axis_); // bounded by: is_tracked() checks 0 <= axis_ < 4
    }

    [[nodiscard]] constexpr std::int32_t value() const noexcept { return axis_; }

    friend constexpr bool operator==(ReceiptDigestAxis, ReceiptDigestAxis) = default;

private:
    explicit constexpr ReceiptDigestAxis(std::int32_t axis) noexcept : axis_{axis} {}
    std::int32_t axis_;
};

static_assert(!std::is_default_constructible_v<ReceiptDigestAxis>);
static_assert(!std::is_constructible_v<ReceiptDigestAxis, std::int32_t>);
static_assert(std::is_trivially_copyable_v<ReceiptDigestAxis>);

/// 8-word (64-byte) descriptor consumed by device digest kernels.
struct ReceiptDigestDescriptor {
    std::array<std::uint64_t, 8> words{};

    [[nodiscard]] constexpr std::uint64_t device_address() const noexcept { return words[0]; }
    [[nodiscard]] constexpr std::uint64_t segment_bytes() const noexcept { return words[1]; }
    [[nodiscard]] constexpr std::uint64_t segment_stride() const noexcept { return words[2]; }
    [[nodiscard]] constexpr std::uint64_t segment_count() const noexcept { return words[3]; }
    [[nodiscard]] constexpr std::uint64_t column_stride() const noexcept { return words[4]; }
    [[nodiscard]] constexpr std::uint64_t column_count() const noexcept { return words[5]; }
    [[nodiscard]] constexpr std::uint64_t flags() const noexcept { return words[6]; }
    [[nodiscard]] constexpr std::uint64_t reserved() const noexcept { return words[7]; }

    friend constexpr bool operator==(const ReceiptDigestDescriptor&,
                                     const ReceiptDigestDescriptor&) = default;
};

static_assert(sizeof(ReceiptDigestDescriptor) == 64);
static_assert(alignof(ReceiptDigestDescriptor) == alignof(std::uint64_t));
static_assert(std::is_trivially_copyable_v<ReceiptDigestDescriptor>);
static_assert(std::is_standard_layout_v<ReceiptDigestDescriptor>);

/// Pure tensor/cache target specification for digest descriptor planning.
struct ReceiptDigestTargetSpec {
    std::uint64_t device_address = 0;
    std::optional<ReceiptDigestConversion> conversion = ReceiptDigestConversion::Raw;
    std::size_t element_bytes = 0;
    std::array<std::int64_t, 4> ne{};
    std::array<std::size_t, 4> nb{};
    ReceiptDigestAxis axis = ReceiptDigestAxis::single();
    bool is_stored_rows = false;
    bool unsigned_zeros = false;
    bool on_host = false;
    bool on_compute_device = false;
    std::size_t row_bytes = 0;
    std::size_t stored_stride = 0;
};

/// Move-only owner of planned device digest descriptors, per-target offsets,
/// cell indices, and kernel scratch bases.
class ReceiptDigestPlan {
public:
    static constexpr std::uint64_t kOnHost = std::numeric_limits<std::uint64_t>::max();

    ReceiptDigestPlan() noexcept = default;
    ReceiptDigestPlan(const ReceiptDigestPlan&) = delete;
    ReceiptDigestPlan& operator=(const ReceiptDigestPlan&) = delete;
    ReceiptDigestPlan(ReceiptDigestPlan&& other) noexcept;
    ReceiptDigestPlan& operator=(ReceiptDigestPlan&& other) noexcept;
    ~ReceiptDigestPlan() = default;

    /// View into `descriptors_`.
    [[nodiscard]] std::span<const ReceiptDigestDescriptor> descriptors() const& noexcept {
        return descriptors_;
    }
    [[nodiscard]] std::span<const ReceiptDigestDescriptor> descriptors() const&& SKIPPY_DELETE(
        "a temporary cannot hand out descriptors it borrows; name the digest plan first");

    /// View into `first_digests_`.
    [[nodiscard]] std::span<const std::uint64_t> first_digests() const& noexcept {
        return first_digests_;
    }
    [[nodiscard]] std::span<const std::uint64_t> first_digests() const&& SKIPPY_DELETE(
        "a temporary cannot hand out digest offsets it borrows; name the digest plan first");

    /// View into `cells_`.
    [[nodiscard]] std::span<const std::uint32_t> cells() const& noexcept { return cells_; }
    [[nodiscard]] std::span<const std::uint32_t> cells() const&& SKIPPY_DELETE(
        "a temporary cannot hand out cells it borrows; name the digest plan first");

    /// View into `bases_`.
    [[nodiscard]] std::span<const std::uint64_t> bases() const& noexcept { return bases_; }
    [[nodiscard]] std::span<const std::uint64_t> bases() const&& SKIPPY_DELETE(
        "a temporary cannot hand out bases it borrows; name the digest plan first");

    /// Mutable scratch view into `bases_` for device digest execution.
    [[nodiscard]] std::span<std::uint64_t> mutable_bases() & noexcept { return bases_; }
    [[nodiscard]] std::span<std::uint64_t> mutable_bases() &&
        SKIPPY_DELETE(
            "a temporary cannot hand out mutable bases it borrows; name the digest plan first");

    [[nodiscard]] std::uint64_t total_digests() const noexcept { return total_digests_; }
    [[nodiscard]] bool empty() const noexcept { return descriptors_.empty(); }

private:
    friend std::expected<ReceiptDigestPlan, ReceiptDigestError>
    plan_receipt_digests(std::span<const ReceiptDigestTargetSpec> targets,
                         std::span<const std::uint32_t> cells);

    ReceiptDigestPlan(std::vector<ReceiptDigestDescriptor> descriptors,
                      std::vector<std::uint64_t> first_digests, std::vector<std::uint32_t> cells,
                      std::vector<std::uint64_t> bases, std::uint64_t total_digests) noexcept;

    std::vector<ReceiptDigestDescriptor> descriptors_;
    std::vector<std::uint64_t> first_digests_;
    std::vector<std::uint32_t> cells_;
    std::vector<std::uint64_t> bases_;
    std::uint64_t total_digests_ = 0;
};

static_assert(std::is_nothrow_default_constructible_v<ReceiptDigestPlan>);
static_assert(!std::is_copy_constructible_v<ReceiptDigestPlan>);
static_assert(!std::is_copy_assignable_v<ReceiptDigestPlan>);
static_assert(std::is_nothrow_move_constructible_v<ReceiptDigestPlan>);
static_assert(std::is_nothrow_move_assignable_v<ReceiptDigestPlan>);
static_assert(std::is_nothrow_destructible_v<ReceiptDigestPlan>);

/// Builds the 8-word digest descriptor for a graph value tensor.
[[nodiscard]] std::expected<ReceiptDigestDescriptor, ReceiptDigestError>
plan_value_digest_descriptor(const ReceiptDigestTargetSpec& spec) noexcept;

/// Builds the 8-word digest descriptor for cell-indexed stored cache rows.
[[nodiscard]] std::expected<ReceiptDigestDescriptor, ReceiptDigestError>
plan_stored_rows_digest_descriptor(const ReceiptDigestTargetSpec& spec,
                                   std::size_t n_cells) noexcept;

/// Plans device digest descriptors across all `targets` and `cells`.
/// Refuses empty target spans, host-only target sets, off-device targets, or
/// non-uniform tensor strides.
[[nodiscard]] std::expected<ReceiptDigestPlan, ReceiptDigestError>
plan_receipt_digests(std::span<const ReceiptDigestTargetSpec> targets,
                     std::span<const std::uint32_t> cells);

} // namespace skippy
