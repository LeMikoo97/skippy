#pragma once

// Pure C++23 activation frame layout, boundary contract, and batch validation:
// validated part geometry, packed byte strides, input-frame structural/packing
// checks, output-frame planning, and batch token-offset sizing.
//
// Ownership:
//   ActivationLayoutError            a value
//   ActivationIdentity               a value: 32-byte planner identity; `as_bytes()` borrows `this`
//   ActivationPartRank               a value: validated rank in [1, kMaxActivationDims]
//   TokenAxis                        a value: validated axis in [0, rank)
//   ActivationBlockSpec              a value: positive block_size and type_bytes proven by make()
//   ActivationPartSpec / Descriptor  values
//   PackedPartLayout / ResolvedPart  values
//   ActivationBoundarySpec           owns `parts_`; `parts()` returns a view into `parts_`
//   ActivationFrameDescriptor        owns `parts_`; `parts()` returns a view into `parts_`
//   ActivationInputValidationRequest non-owning view bundle over caller-owned boundary/frame
//   OutputFramePlanRequest           non-owning view bundle over caller-owned boundary/frame/parts
//
// Threading: all descriptor/spec classes hold value semantics with no internal
// synchronisation (`immutable after construction` when shared read-only); all
// validation and planning functions are pure and safe to call concurrently.
//
// Nothing here depends on llama.cpp.

#include "skippy/narrow.h"
#include "skippy/poison.h"

#include <algorithm>
#include <array>
#include <compare>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <functional>
#include <optional>
#include <span>
#include <type_traits>
#include <utility>
#include <vector>

namespace skippy {

inline constexpr std::uint32_t kActivationFrameVersion = 2;
inline constexpr std::uint32_t kActivationBoundaryDescVersion = 2;
inline constexpr std::size_t kActivationIdentityBytes = 32;
inline constexpr std::size_t kMaxActivationDims = 4;
inline constexpr std::size_t kMaxActivationParts = 16;

/// Why an activation boundary spec, frame descriptor, layout calculation, or batch failed.
enum class ActivationLayoutError : std::uint8_t {
    EmptyFrontier,
    TooManyParts,
    DuplicateIdentity,
    InvalidRank,
    InvalidTokenAxis,
    InvalidBlockSpec,
    UnalignedWidth,
    DimensionMismatch,
    StrideMismatch,
    ByteCountOverflow,
    UnplannedRequiredPart,
    MissingRequiredPart,
    PayloadRangeError,
    PayloadOverlapOrGap,
    ExpectedTokenInput,
    MissingActivationInput,
    SequenceCountMismatch,
    TokenCountMismatch,
    StageLayerMismatch,
    FrontierIdentityMismatch,
    InvalidDescriptorVersion,
    BufferTooSmall,
    UnresolvedDynamicDimension,
};

/// 32-byte planner identity for a frontier or activation part.
class ActivationIdentity {
public:
    [[nodiscard]] static constexpr ActivationIdentity zero() noexcept {
        return ActivationIdentity{std::array<std::uint8_t, kActivationIdentityBytes>{}};
    }

    [[nodiscard]] static constexpr std::expected<ActivationIdentity, ActivationLayoutError>
    from_bytes(std::span<const std::uint8_t> bytes) noexcept {
        if (bytes.size() != kActivationIdentityBytes) {
            return std::unexpected(ActivationLayoutError::FrontierIdentityMismatch);
        }
        std::array<std::uint8_t, kActivationIdentityBytes> copied{};
        std::ranges::copy(bytes, copied.begin());
        return ActivationIdentity{copied};
    }

    /// View into `bytes_`.
    [[nodiscard]] constexpr std::span<const std::uint8_t, kActivationIdentityBytes>
    as_bytes() const& noexcept {
        return bytes_;
    }
    [[nodiscard]] std::span<const std::uint8_t, kActivationIdentityBytes>
    as_bytes() const&& SKIPPY_DELETE(
        "a temporary cannot hand out identity bytes it borrows; name the identity first");

    friend constexpr bool operator==(const ActivationIdentity&,
                                     const ActivationIdentity&) = default;
    friend constexpr auto operator<=>(const ActivationIdentity&,
                                      const ActivationIdentity&) = default;

private:
    explicit constexpr ActivationIdentity(
        std::array<std::uint8_t, kActivationIdentityBytes> bytes) noexcept
        : bytes_(bytes) {}

    std::array<std::uint8_t, kActivationIdentityBytes> bytes_;
};

static_assert(!std::is_default_constructible_v<ActivationIdentity>);
static_assert(!std::is_constructible_v<ActivationIdentity,
                                       std::array<std::uint8_t, kActivationIdentityBytes>>);
static_assert(!std::is_constructible_v<ActivationIdentity, std::span<const std::uint8_t>>);
static_assert(std::is_trivially_copyable_v<ActivationIdentity>);

/// Validated tensor rank in `[1, kMaxActivationDims]`.
class ActivationPartRank {
public:
    [[nodiscard]] static constexpr std::expected<ActivationPartRank, ActivationLayoutError>
    make(std::uint32_t rank) noexcept {
        if (rank == 0 || rank > kMaxActivationDims) {
            return std::unexpected(ActivationLayoutError::InvalidRank);
        }
        return ActivationPartRank{rank};
    }

    [[nodiscard]] constexpr std::uint32_t value() const noexcept { return rank_; }
    [[nodiscard]] constexpr std::uint32_t as_u32() const noexcept { return rank_; }
    [[nodiscard]] constexpr std::size_t as_index() const noexcept {
        return static_cast<std::size_t>(rank_);
    }

    friend constexpr bool operator==(ActivationPartRank, ActivationPartRank) = default;
    friend constexpr auto operator<=>(ActivationPartRank, ActivationPartRank) = default;

private:
    explicit constexpr ActivationPartRank(std::uint32_t rank) noexcept : rank_(rank) {}
    std::uint32_t rank_;
};

static_assert(!std::is_default_constructible_v<ActivationPartRank>);
static_assert(!std::is_constructible_v<ActivationPartRank, std::uint32_t>);
static_assert(std::is_trivially_copyable_v<ActivationPartRank>);

/// Validated token axis index in `[0, rank)`.
class TokenAxis {
public:
    [[nodiscard]] static constexpr std::expected<TokenAxis, ActivationLayoutError>
    make(std::int32_t axis, ActivationPartRank rank) noexcept {
        if (axis < 0 || std::cmp_greater_equal(axis, rank.as_index())) {
            return std::unexpected(ActivationLayoutError::InvalidTokenAxis);
        }
        return TokenAxis{axis};
    }

    [[nodiscard]] constexpr std::int32_t value() const noexcept { return axis_; }
    [[nodiscard]] constexpr std::int32_t as_i32() const noexcept { return axis_; }
    [[nodiscard]] constexpr std::size_t as_index() const noexcept {
        return static_cast<std::size_t>(axis_); // bounded by: make() ensures 0 <= axis_ < rank
    }

    friend constexpr bool operator==(TokenAxis, TokenAxis) = default;
    friend constexpr auto operator<=>(TokenAxis, TokenAxis) = default;

private:
    explicit constexpr TokenAxis(std::int32_t axis) noexcept : axis_(axis) {}
    std::int32_t axis_;
};

static_assert(!std::is_default_constructible_v<TokenAxis>);
static_assert(!std::is_constructible_v<TokenAxis, std::int32_t>);
static_assert(!std::is_constructible_v<TokenAxis, std::int32_t, ActivationPartRank>);
static_assert(std::is_trivially_copyable_v<TokenAxis>);

/// Validated element/block geometry for an activation tensor type.
class ActivationBlockSpec {
public:
    // NOLINTNEXTLINE(bugprone-easily-swappable-parameters): prescribed (ggml_type_id, block_size, type_bytes) order matches ggml_blck_size/ggml_type_size
    [[nodiscard]] static constexpr std::expected<ActivationBlockSpec, ActivationLayoutError>
    make(std::uint32_t ggml_type_id, std::uint64_t block_size, std::uint64_t type_bytes) noexcept {
        if (block_size == 0 || type_bytes == 0) {
            return std::unexpected(ActivationLayoutError::InvalidBlockSpec);
        }
        return ActivationBlockSpec{ggml_type_id, block_size, type_bytes};
    }

    [[nodiscard]] constexpr std::uint32_t ggml_type_id() const noexcept { return ggml_type_id_; }
    [[nodiscard]] constexpr std::uint64_t block_size() const noexcept { return block_size_; }
    [[nodiscard]] constexpr std::uint64_t type_bytes() const noexcept { return type_bytes_; }

    /// Computes packed row byte width for `width` elements, rejecting non-positive, unaligned,
    /// or overflowing extents without multiplying before dividing.
    [[nodiscard]] constexpr std::expected<std::uint64_t, ActivationLayoutError>
    row_bytes(std::int64_t width) const noexcept {
        if (width <= 0) {
            return std::unexpected(ActivationLayoutError::DimensionMismatch);
        }
        const auto unsigned_width =
            static_cast<std::uint64_t>(width); // bounded by: width > 0 checked above
        if (unsigned_width % block_size_ != 0) {
            return std::unexpected(ActivationLayoutError::UnalignedWidth);
        }
        const std::uint64_t blocks = unsigned_width / block_size_;
        const std::optional<std::uint64_t> bytes = checked_mul<std::uint64_t>(blocks, type_bytes_);
        if (!bytes.has_value()) {
            return std::unexpected(ActivationLayoutError::ByteCountOverflow);
        }
        return *bytes;
    }

    friend constexpr bool operator==(ActivationBlockSpec, ActivationBlockSpec) = default;

private:
    // NOLINTNEXTLINE(bugprone-easily-swappable-parameters): private constructor called solely by make() after validating block_size and type_bytes
    constexpr ActivationBlockSpec(std::uint32_t ggml_type_id, std::uint64_t block_size,
                                  std::uint64_t type_bytes) noexcept
        : ggml_type_id_(ggml_type_id), block_size_(block_size), type_bytes_(type_bytes) {}

    std::uint32_t ggml_type_id_;
    std::uint64_t block_size_;
    std::uint64_t type_bytes_;
};

static_assert(!std::is_default_constructible_v<ActivationBlockSpec>);
static_assert(
    !std::is_constructible_v<ActivationBlockSpec, std::uint32_t, std::uint64_t, std::uint64_t>);
static_assert(std::is_trivially_copyable_v<ActivationBlockSpec>);

/// Planned contract for one part at a stage boundary; negative dimensions mark dynamic axes.
class ActivationPartSpec {
public:
    struct Spec {
        ActivationIdentity identity = ActivationIdentity::zero();
        ActivationBlockSpec block_spec;
        ActivationPartRank rank;
        TokenAxis token_axis;
        bool optional = false;
        std::array<std::int64_t, kMaxActivationDims> dimensions{};
    };

    [[nodiscard]] static constexpr std::expected<ActivationPartSpec, ActivationLayoutError>
    make(Spec spec) noexcept {
        if (spec.token_axis.as_index() >= spec.rank.as_index()) {
            return std::unexpected(ActivationLayoutError::InvalidTokenAxis);
        }
        return ActivationPartSpec{spec};
    }

    [[nodiscard]] constexpr ActivationIdentity identity() const noexcept { return identity_; }
    [[nodiscard]] constexpr ActivationBlockSpec block_spec() const noexcept { return block_spec_; }
    [[nodiscard]] constexpr ActivationPartRank rank() const noexcept { return rank_; }
    [[nodiscard]] constexpr TokenAxis token_axis() const noexcept { return token_axis_; }
    [[nodiscard]] constexpr bool optional() const noexcept { return optional_; }
    [[nodiscard]] constexpr std::array<std::int64_t, kMaxActivationDims>
    dimensions() const noexcept {
        return dimensions_;
    }

    friend constexpr bool operator==(const ActivationPartSpec&,
                                     const ActivationPartSpec&) = default;

private:
    explicit constexpr ActivationPartSpec(Spec spec) noexcept
        : identity_(spec.identity), block_spec_(spec.block_spec), rank_(spec.rank),
          token_axis_(spec.token_axis), optional_(spec.optional), dimensions_(spec.dimensions) {}

    ActivationIdentity identity_;
    ActivationBlockSpec block_spec_;
    ActivationPartRank rank_;
    TokenAxis token_axis_;
    bool optional_;
    std::array<std::int64_t, kMaxActivationDims> dimensions_;
};

static_assert(!std::is_default_constructible_v<ActivationPartSpec>);
static_assert(!std::is_constructible_v<ActivationPartSpec, ActivationPartSpec::Spec>);
static_assert(std::is_trivially_copyable_v<ActivationPartSpec>);

/// Concrete typed tensor directory entry in an activation frame.
struct ActivationPartDescriptor {
    ActivationIdentity identity;
    ActivationBlockSpec block_spec;
    ActivationPartRank rank;
    TokenAxis token_axis;
    bool optional = false;
    std::array<std::int64_t, kMaxActivationDims> dimensions{};
    std::array<std::uint64_t, kMaxActivationDims> byte_strides{};
    std::uint64_t payload_offset = 0;
    std::uint64_t payload_bytes = 0;

    friend constexpr bool operator==(const ActivationPartDescriptor&,
                                     const ActivationPartDescriptor&) = default;
};

static_assert(std::is_trivially_copyable_v<ActivationPartDescriptor>);

/// Validated multipart contract at one stage frontier.
class ActivationBoundarySpec {
public:
    [[nodiscard]] static std::expected<ActivationBoundarySpec, ActivationLayoutError>
    make(std::uint32_t version, ActivationIdentity frontier_identity,
         std::span<const ActivationPartSpec> parts);

    ActivationBoundarySpec(const ActivationBoundarySpec&) = default;
    ActivationBoundarySpec& operator=(const ActivationBoundarySpec&) = default;
    ActivationBoundarySpec(ActivationBoundarySpec&& other) noexcept;
    ActivationBoundarySpec& operator=(ActivationBoundarySpec&& other) noexcept;
    ~ActivationBoundarySpec() = default;

    [[nodiscard]] std::uint32_t version() const noexcept { return version_; }
    [[nodiscard]] ActivationIdentity frontier_identity() const noexcept {
        return frontier_identity_;
    }

    /// View into `parts_`.
    [[nodiscard]] std::span<const ActivationPartSpec> parts() const& noexcept { return parts_; }
    [[nodiscard]] std::span<const ActivationPartSpec> parts() const&& SKIPPY_DELETE(
        "a temporary cannot hand out boundary parts it borrows; name the boundary spec first");

    friend bool operator==(const ActivationBoundarySpec&, const ActivationBoundarySpec&) = default;

private:
    ActivationBoundarySpec(std::uint32_t version, ActivationIdentity frontier_identity,
                           std::vector<ActivationPartSpec> parts) noexcept
        : version_(version), frontier_identity_(frontier_identity), parts_(std::move(parts)) {}

    std::uint32_t version_;
    ActivationIdentity frontier_identity_;
    std::vector<ActivationPartSpec> parts_;
};

static_assert(!std::is_default_constructible_v<ActivationBoundarySpec>);
static_assert(std::is_nothrow_move_constructible_v<ActivationBoundarySpec>);
static_assert(std::is_nothrow_move_assignable_v<ActivationBoundarySpec>);
static_assert(std::is_nothrow_destructible_v<ActivationBoundarySpec>);

/// Directory metadata for one activation payload exchanged between stages.
class ActivationFrameDescriptor {
public:
    struct Spec {
        std::uint32_t version = kActivationFrameVersion;
        std::int32_t layer_start = 0;
        std::int32_t layer_end = 0;
        std::uint32_t token_count = 0;
        std::uint32_t sequence_count = 0;
        ActivationIdentity frontier_identity = ActivationIdentity::zero();
        std::vector<ActivationPartDescriptor> parts;
        std::uint64_t payload_bytes = 0;
    };

    ActivationFrameDescriptor() noexcept = default;
    explicit ActivationFrameDescriptor(Spec spec) noexcept;
    [[nodiscard]] static ActivationFrameDescriptor from_spec(Spec spec) noexcept;

    ActivationFrameDescriptor(const ActivationFrameDescriptor&) = default;
    ActivationFrameDescriptor& operator=(const ActivationFrameDescriptor&) = default;
    ActivationFrameDescriptor(ActivationFrameDescriptor&& other) noexcept;
    ActivationFrameDescriptor& operator=(ActivationFrameDescriptor&& other) noexcept;
    ~ActivationFrameDescriptor() = default;

    [[nodiscard]] std::uint32_t version() const noexcept { return version_; }
    [[nodiscard]] std::int32_t layer_start() const noexcept { return layer_start_; }
    [[nodiscard]] std::int32_t layer_end() const noexcept { return layer_end_; }
    [[nodiscard]] std::uint32_t token_count() const noexcept { return token_count_; }
    [[nodiscard]] std::uint32_t sequence_count() const noexcept { return sequence_count_; }
    [[nodiscard]] ActivationIdentity frontier_identity() const noexcept {
        return frontier_identity_;
    }
    [[nodiscard]] std::uint64_t payload_bytes() const noexcept { return payload_bytes_; }

    /// View into `parts_`.
    [[nodiscard]] std::span<const ActivationPartDescriptor> parts() const& noexcept {
        return parts_;
    }
    [[nodiscard]] std::span<const ActivationPartDescriptor> parts() const&& SKIPPY_DELETE(
        "a temporary cannot hand out frame parts it borrows; name the frame descriptor first");

    friend bool operator==(const ActivationFrameDescriptor&,
                           const ActivationFrameDescriptor&) = default;

private:
    std::uint32_t version_ = kActivationFrameVersion;
    std::int32_t layer_start_ = 0;
    std::int32_t layer_end_ = 0;
    std::uint32_t token_count_ = 0;
    std::uint32_t sequence_count_ = 0;
    ActivationIdentity frontier_identity_ = ActivationIdentity::zero();
    std::vector<ActivationPartDescriptor> parts_;
    std::uint64_t payload_bytes_ = 0;
};

static_assert(std::is_nothrow_move_constructible_v<ActivationFrameDescriptor>);
static_assert(std::is_nothrow_move_assignable_v<ActivationFrameDescriptor>);
static_assert(std::is_nothrow_destructible_v<ActivationFrameDescriptor>);

/// Packed byte strides and total payload byte size for one activation part.
struct PackedPartLayout {
    std::array<std::uint64_t, kMaxActivationDims> byte_strides{};
    std::uint64_t payload_bytes = 0;

    friend constexpr bool operator==(const PackedPartLayout&, const PackedPartLayout&) = default;
};

/// Inputs for validating an incoming activation frame against a stage boundary.
struct ActivationInputValidationRequest {
    std::optional<std::reference_wrapper<const ActivationBoundarySpec>> boundary = std::nullopt;
    bool is_source_stage = false;
    std::int32_t stage_layer_start = 0;
    std::size_t expected_token_count = 0;
    std::uint32_t expected_sequence_count = 1;
    std::optional<std::reference_wrapper<const ActivationFrameDescriptor>> input_desc =
        std::nullopt;
    std::span<const std::uint8_t> input_payload;
};

/// Graph-resolved concrete dimensions for a boundary export part.
struct ActivationResolvedPart {
    ActivationIdentity identity;
    ActivationBlockSpec block_spec;
    TokenAxis token_axis;
    std::array<std::int64_t, kMaxActivationDims> dimensions{};
};

/// Inputs for planning an output activation frame descriptor.
struct OutputFramePlanRequest {
    std::optional<std::reference_wrapper<const ActivationBoundarySpec>> output_boundary =
        std::nullopt;
    bool emits_activation_frame = false;
    std::int32_t layer_start = 0;
    std::int32_t layer_end = 0;
    std::size_t token_count = 0;
    std::optional<std::uint32_t> sequence_count = std::nullopt;
    std::optional<std::reference_wrapper<const ActivationFrameDescriptor>> input_desc =
        std::nullopt;
    std::span<const ActivationResolvedPart> resolved_parts;
    std::span<const ActivationPartDescriptor> pending_optional_parts;
    std::optional<std::size_t> output_capacity = std::nullopt;
};

/// Computes packed byte strides and total payload byte size for `dimensions[0..rank)`.
[[nodiscard]] std::expected<PackedPartLayout, ActivationLayoutError>
compute_packed_part_layout(ActivationBlockSpec block, ActivationPartRank rank,
                           std::span<const std::int64_t, kMaxActivationDims> dimensions) noexcept;

/// Computes packed byte strides for `dimensions[0..rank)`.
[[nodiscard]] std::expected<std::array<std::uint64_t, kMaxActivationDims>, ActivationLayoutError>
compute_packed_part_strides(ActivationBlockSpec block, ActivationPartRank rank,
                            std::span<const std::int64_t, kMaxActivationDims> dimensions) noexcept;

/// Validates an incoming activation frame against stage boundary, geometry, and range packing.
[[nodiscard]] std::expected<void, ActivationLayoutError>
validate_activation_frame_input(const ActivationInputValidationRequest& req) noexcept;

/// Plans an output activation frame descriptor, resolving dynamic extents and optional parts.
[[nodiscard]] std::expected<ActivationFrameDescriptor, ActivationLayoutError>
plan_output_activation_frame(const OutputFramePlanRequest& req);

/// Returns the index of the part matching `identity`, or `std::nullopt` if absent.
[[nodiscard]] std::optional<std::size_t>
find_activation_part(std::span<const ActivationPartDescriptor> parts,
                     const ActivationIdentity& identity) noexcept;

/// Returns a bounded byte view into `payload` for `part`, or `PayloadRangeError`.
[[nodiscard]] std::expected<std::span<const std::uint8_t>, ActivationLayoutError>
activation_part_payload(const ActivationFrameDescriptor& desc,
                        std::span<const std::uint8_t> payload,
                        const ActivationPartDescriptor& part) noexcept;

/// Returns true iff `lhs` and `rhs` can be batched along their shared token axis.
[[nodiscard]] bool batch_parts_compatible(const ActivationPartDescriptor& lhs,
                                          const ActivationPartDescriptor& rhs) noexcept;

/// Computes exclusive prefix-sum token offsets `[0, ..., total]` for a non-empty batch.
[[nodiscard]] std::expected<std::vector<std::size_t>, ActivationLayoutError>
compute_batch_token_offsets(std::span<const std::size_t> token_counts);

} // namespace skippy
