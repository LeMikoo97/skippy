#include "activation_layout.h"

#include "skippy/narrow.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <iterator>
#include <limits>
#include <optional>
#include <ranges>
#include <span>
#include <utility>
#include <vector>

namespace skippy {
namespace {

[[nodiscard]] bool has_duplicate_part_identity(std::span<const ActivationPartSpec> parts) noexcept {
    return std::ranges::any_of(std::views::iota(std::size_t{0}, parts.size()), [&](std::size_t i) {
        return std::ranges::any_of(parts.first(i), [&](const ActivationPartSpec& prior) noexcept {
            return prior.identity() == parts[i].identity();
        });
    });
}

[[nodiscard]] std::expected<void, ActivationLayoutError>
validate_non_source_header(const ActivationInputValidationRequest& req) noexcept {
    if (!req.input_desc.has_value() || req.input_payload.empty() ||
        req.input_desc->get().payload_bytes() == 0) {
        return std::unexpected(ActivationLayoutError::MissingActivationInput);
    }
    const ActivationFrameDescriptor& desc = req.input_desc->get();
    if (desc.version() != kActivationFrameVersion) {
        return std::unexpected(ActivationLayoutError::InvalidDescriptorVersion);
    }
    const std::span<const ActivationPartDescriptor> parts = desc.parts();
    if (parts.empty()) return std::unexpected(ActivationLayoutError::EmptyFrontier);
    if (parts.size() > kMaxActivationParts) {
        return std::unexpected(ActivationLayoutError::TooManyParts);
    }
    if (desc.sequence_count() != req.expected_sequence_count) {
        return std::unexpected(ActivationLayoutError::SequenceCountMismatch);
    }
    if (std::cmp_not_equal(desc.token_count(), req.expected_token_count)) {
        return std::unexpected(ActivationLayoutError::TokenCountMismatch);
    }
    if (desc.layer_end() != req.stage_layer_start) {
        return std::unexpected(ActivationLayoutError::StageLayerMismatch);
    }
    if (!req.boundary.has_value()) {
        return std::unexpected(ActivationLayoutError::FrontierIdentityMismatch);
    }
    const ActivationBoundarySpec& boundary = req.boundary->get();
    if (boundary.version() != kActivationBoundaryDescVersion) {
        return std::unexpected(ActivationLayoutError::InvalidDescriptorVersion);
    }
    if (boundary.frontier_identity() != desc.frontier_identity()) {
        return std::unexpected(ActivationLayoutError::FrontierIdentityMismatch);
    }
    return {};
}

[[nodiscard]] std::expected<void, ActivationLayoutError>
validate_actual_part(const ActivationInputValidationRequest& req,
                     const ActivationFrameDescriptor& desc, const ActivationBoundarySpec& boundary,
                     std::size_t index) noexcept {
    const std::span<const ActivationPartDescriptor> parts = desc.parts();
    const ActivationPartDescriptor& actual = parts[index];
    const bool duplicate = std::ranges::any_of(parts.first(index),
                                               [&](const ActivationPartDescriptor& prior) noexcept {
                                                   return prior.identity == actual.identity;
                                               });
    if (duplicate) return std::unexpected(ActivationLayoutError::DuplicateIdentity);

    const std::size_t rank_dims = actual.rank.as_index();
    if (actual.token_axis.as_index() >= rank_dims) {
        return std::unexpected(ActivationLayoutError::InvalidTokenAxis);
    }
    const bool positive_dims =
        std::ranges::all_of(std::views::iota(std::size_t{0}, rank_dims),
                            [&](std::size_t d) noexcept { return actual.dimensions[d] > 0; });
    if (!positive_dims || std::cmp_not_equal(actual.dimensions[actual.token_axis.as_index()],
                                             req.expected_token_count)) {
        return std::unexpected(ActivationLayoutError::DimensionMismatch);
    }

    const std::expected<PackedPartLayout, ActivationLayoutError> layout =
        compute_packed_part_layout(actual.block_spec, actual.rank, actual.dimensions);
    if (!layout.has_value()) return std::unexpected(layout.error());

    const bool strides_match = std::ranges::all_of(
        std::views::iota(std::size_t{0}, rank_dims),
        [&](std::size_t d) noexcept { return actual.byte_strides[d] == layout->byte_strides[d]; });
    if (!strides_match) return std::unexpected(ActivationLayoutError::StrideMismatch);
    if (actual.payload_bytes != layout->payload_bytes) {
        return std::unexpected(ActivationLayoutError::PayloadRangeError);
    }

    const bool planned =
        std::ranges::any_of(boundary.parts(), [&](const ActivationPartSpec& spec) noexcept {
            return spec.identity() == actual.identity;
        });
    if (!planned && !actual.optional) {
        return std::unexpected(ActivationLayoutError::UnplannedRequiredPart);
    }
    return activation_part_payload(desc, req.input_payload, actual)
        .transform([](std::span<const std::uint8_t>) noexcept {});
}

[[nodiscard]] std::expected<void, ActivationLayoutError>
validate_planned_part(const ActivationInputValidationRequest& req,
                      const ActivationFrameDescriptor& desc,
                      const ActivationPartSpec& expected) noexcept {
    const std::optional<std::size_t> found =
        find_activation_part(desc.parts(), expected.identity());
    if (!found.has_value()) {
        return expected.optional() ? std::expected<void, ActivationLayoutError>{}
                                   : std::unexpected(ActivationLayoutError::MissingRequiredPart);
    }
    const ActivationPartDescriptor& actual = desc.parts()[*found];
    if (actual.block_spec != expected.block_spec()) {
        return std::unexpected(ActivationLayoutError::InvalidBlockSpec);
    }
    if (actual.rank != expected.rank()) {
        return std::unexpected(ActivationLayoutError::InvalidRank);
    }
    if (actual.token_axis != expected.token_axis()) {
        return std::unexpected(ActivationLayoutError::InvalidTokenAxis);
    }
    const std::size_t rank_dims = actual.rank.as_index();
    const std::size_t token_axis = actual.token_axis.as_index();
    const std::array<std::int64_t, kMaxActivationDims> expected_dims = expected.dimensions();
    const bool dims_match = std::ranges::all_of(
        std::views::iota(std::size_t{0}, rank_dims), [&](std::size_t d) noexcept {
            const std::int64_t val = actual.dimensions[d];
            if (val <= 0) return false;
            if (d == token_axis && std::cmp_not_equal(val, req.expected_token_count)) return false;
            if (expected_dims[d] > 0 && val != expected_dims[d]) return false;
            return true;
        });
    if (!dims_match) return std::unexpected(ActivationLayoutError::DimensionMismatch);
    return activation_part_payload(desc, req.input_payload, actual)
        .transform([](std::span<const std::uint8_t>) noexcept {});
}

[[nodiscard]] std::expected<void, ActivationLayoutError>
validate_packed_ranges(const ActivationFrameDescriptor& desc) noexcept {
    const std::span<const ActivationPartDescriptor> parts = desc.parts();
    if (parts.size() > kMaxActivationParts) {
        return std::unexpected(ActivationLayoutError::TooManyParts);
    }
    std::array<std::pair<std::uint64_t, std::uint64_t>, kMaxActivationParts> storage{};
    const std::span<std::pair<std::uint64_t, std::uint64_t>> ranges =
        std::span{storage}.first(parts.size());

    std::expected<void, ActivationLayoutError> range_status{};
    (void)std::ranges::find_if(
        std::views::iota(std::size_t{0}, parts.size()), [&](std::size_t i) noexcept {
            const std::optional<std::uint64_t> end =
                checked_add<std::uint64_t>(parts[i].payload_offset, parts[i].payload_bytes);
            if (!end.has_value()) {
                range_status = std::unexpected(ActivationLayoutError::PayloadRangeError);
                return true;
            }
            ranges[i] = {parts[i].payload_offset, *end};
            return false;
        });
    if (!range_status.has_value()) return range_status;

    std::ranges::sort(ranges);
    std::uint64_t cursor = 0;
    const bool contiguous = std::ranges::all_of(ranges, [&](const auto& range) noexcept {
        if (range.first != cursor || range.second < range.first) return false;
        cursor = range.second;
        return true;
    });
    if (!contiguous || cursor != desc.payload_bytes()) {
        return std::unexpected(ActivationLayoutError::PayloadOverlapOrGap);
    }
    return {};
}

[[nodiscard]] std::expected<std::int64_t, ActivationLayoutError>
resolve_dynamic_dimension(const OutputFramePlanRequest& req, const ActivationPartSpec& spec,
                          std::size_t dim) noexcept {
    if (req.input_desc.has_value()) {
        const std::span<const ActivationPartDescriptor> input_parts = req.input_desc->get().parts();
        if (const std::optional<std::size_t> idx =
                find_activation_part(input_parts, spec.identity());
            idx.has_value() && input_parts[*idx].dimensions[dim] > 0) {
            return input_parts[*idx].dimensions[dim];
        }
    }
    const auto found = std::ranges::find_if(
        req.resolved_parts, [&](const ActivationResolvedPart& resolved) noexcept {
            return resolved.identity == spec.identity() &&
                   resolved.block_spec == spec.block_spec() &&
                   resolved.token_axis == spec.token_axis() && resolved.dimensions[dim] > 0;
        });
    if (found != req.resolved_parts.end()) return found->dimensions[dim];
    return std::unexpected(ActivationLayoutError::UnresolvedDynamicDimension);
}

[[nodiscard]] std::expected<ActivationPartDescriptor, ActivationLayoutError>
plan_boundary_part(const OutputFramePlanRequest& req, const ActivationPartSpec& spec,
                   std::uint32_t token_count, std::uint64_t& offset) noexcept {
    std::array<std::int64_t, kMaxActivationDims> dims = spec.dimensions();
    dims[spec.token_axis().as_index()] = static_cast<std::int64_t>(token_count);

    std::expected<void, ActivationLayoutError> resolve_status{};
    (void)std::ranges::find_if(
        std::views::iota(std::size_t{0}, spec.rank().as_index()), [&](std::size_t dim) noexcept {
            if (dims[dim] >= 0) return false;
            const std::expected<std::int64_t, ActivationLayoutError> resolved =
                resolve_dynamic_dimension(req, spec, dim);
            if (!resolved.has_value()) {
                resolve_status = std::unexpected(resolved.error());
                return true;
            }
            dims[dim] = *resolved;
            return false;
        });
    if (!resolve_status.has_value()) return std::unexpected(resolve_status.error());

    const std::expected<PackedPartLayout, ActivationLayoutError> layout =
        compute_packed_part_layout(spec.block_spec(), spec.rank(), dims);
    if (!layout.has_value()) return std::unexpected(layout.error());

    const std::optional<std::uint64_t> next_offset =
        checked_add<std::uint64_t>(offset, layout->payload_bytes);
    if (!next_offset.has_value()) {
        return std::unexpected(ActivationLayoutError::ByteCountOverflow);
    }

    ActivationPartDescriptor desc{
        .identity = spec.identity(),
        .block_spec = spec.block_spec(),
        .rank = spec.rank(),
        .token_axis = spec.token_axis(),
        .optional = spec.optional(),
        .dimensions = dims,
        .byte_strides = layout->byte_strides,
        .payload_offset = offset,
        .payload_bytes = layout->payload_bytes,
    };
    offset = *next_offset;
    return desc;
}

[[nodiscard]] std::expected<void, ActivationLayoutError>
append_optional_part(std::vector<ActivationPartDescriptor>& parts, std::uint64_t& offset,
                     const ActivationPartDescriptor& source) {
    if (!source.optional) return {};
    if (find_activation_part(parts, source.identity).has_value()) return {};
    if (parts.size() >= kMaxActivationParts) {
        return std::unexpected(ActivationLayoutError::TooManyParts);
    }
    const std::optional<std::uint64_t> next_offset =
        checked_add<std::uint64_t>(offset, source.payload_bytes);
    if (!next_offset.has_value()) {
        return std::unexpected(ActivationLayoutError::ByteCountOverflow);
    }
    ActivationPartDescriptor appended = source;
    appended.payload_offset = offset;
    parts.push_back(appended);
    offset = *next_offset;
    return {};
}

} // namespace

std::expected<ActivationBoundarySpec, ActivationLayoutError>
ActivationBoundarySpec::make(std::uint32_t version, ActivationIdentity frontier_identity,
                             std::span<const ActivationPartSpec> parts) {
    if (version != kActivationBoundaryDescVersion) {
        return std::unexpected(ActivationLayoutError::InvalidDescriptorVersion);
    }
    if (parts.empty()) return std::unexpected(ActivationLayoutError::EmptyFrontier);
    if (parts.size() > kMaxActivationParts) {
        return std::unexpected(ActivationLayoutError::TooManyParts);
    }
    const bool invalid_token_axis =
        std::ranges::any_of(parts, [](const ActivationPartSpec& part) noexcept {
            return part.token_axis().as_index() >= part.rank().as_index();
        });
    if (invalid_token_axis) {
        return std::unexpected(ActivationLayoutError::InvalidTokenAxis);
    }
    if (has_duplicate_part_identity(parts)) {
        return std::unexpected(ActivationLayoutError::DuplicateIdentity);
    }
    return ActivationBoundarySpec{version, frontier_identity,
                                  std::vector<ActivationPartSpec>(parts.begin(), parts.end())};
}

ActivationBoundarySpec::ActivationBoundarySpec(ActivationBoundarySpec&& other) noexcept
    : version_(std::exchange(other.version_, 0U)),
      frontier_identity_(std::exchange(other.frontier_identity_, ActivationIdentity::zero())),
      parts_(std::exchange(other.parts_, {})) {}

ActivationBoundarySpec& ActivationBoundarySpec::operator=(ActivationBoundarySpec&& other) noexcept {
    if (this == &other) return *this;
    version_ = std::exchange(other.version_, 0U);
    frontier_identity_ = std::exchange(other.frontier_identity_, ActivationIdentity::zero());
    parts_ = std::exchange(other.parts_, {});
    return *this;
}

ActivationFrameDescriptor::ActivationFrameDescriptor(Spec spec) noexcept
    : version_(spec.version), layer_start_(spec.layer_start), layer_end_(spec.layer_end),
      token_count_(spec.token_count), sequence_count_(spec.sequence_count),
      frontier_identity_(spec.frontier_identity), parts_(std::move(spec.parts)),
      payload_bytes_(spec.payload_bytes) {}

ActivationFrameDescriptor ActivationFrameDescriptor::from_spec(Spec spec) noexcept {
    return ActivationFrameDescriptor{std::move(spec)};
}

ActivationFrameDescriptor::ActivationFrameDescriptor(ActivationFrameDescriptor&& other) noexcept
    : version_(std::exchange(other.version_, kActivationFrameVersion)),
      layer_start_(std::exchange(other.layer_start_, 0)),
      layer_end_(std::exchange(other.layer_end_, 0)),
      token_count_(std::exchange(other.token_count_, 0U)),
      sequence_count_(std::exchange(other.sequence_count_, 0U)),
      frontier_identity_(std::exchange(other.frontier_identity_, ActivationIdentity::zero())),
      parts_(std::exchange(other.parts_, {})),
      payload_bytes_(std::exchange(other.payload_bytes_, std::uint64_t{0})) {}

ActivationFrameDescriptor&
ActivationFrameDescriptor::operator=(ActivationFrameDescriptor&& other) noexcept {
    if (this == &other) return *this;
    version_ = std::exchange(other.version_, kActivationFrameVersion);
    layer_start_ = std::exchange(other.layer_start_, 0);
    layer_end_ = std::exchange(other.layer_end_, 0);
    token_count_ = std::exchange(other.token_count_, 0U);
    sequence_count_ = std::exchange(other.sequence_count_, 0U);
    frontier_identity_ = std::exchange(other.frontier_identity_, ActivationIdentity::zero());
    parts_ = std::exchange(other.parts_, {});
    payload_bytes_ = std::exchange(other.payload_bytes_, std::uint64_t{0});
    return *this;
}

std::expected<PackedPartLayout, ActivationLayoutError>
compute_packed_part_layout(ActivationBlockSpec block, ActivationPartRank rank,
                           std::span<const std::int64_t, kMaxActivationDims> dimensions) noexcept {
    const std::size_t rank_dims = rank.as_index();
    const bool all_positive =
        std::ranges::all_of(std::views::iota(std::size_t{0}, rank_dims),
                            [&](std::size_t d) noexcept { return dimensions[d] > 0; });
    if (!all_positive) return std::unexpected(ActivationLayoutError::DimensionMismatch);

    const std::expected<std::uint64_t, ActivationLayoutError> first_row =
        block.row_bytes(dimensions[0]);
    if (!first_row.has_value()) return std::unexpected(first_row.error());

    PackedPartLayout layout{};
    layout.byte_strides[0] = block.type_bytes();
    std::uint64_t running = *first_row;

    std::expected<void, ActivationLayoutError> step_status{};
    (void)std::ranges::find_if(
        std::views::iota(std::size_t{1}, rank_dims), [&](std::size_t dim) noexcept {
            layout.byte_strides[dim] = running;
            const auto extent = static_cast<std::uint64_t>(
                dimensions[dim]); // bounded by: dimensions[dim] > 0 checked above
            const std::optional<std::uint64_t> next = checked_mul<std::uint64_t>(running, extent);
            if (!next.has_value()) {
                step_status = std::unexpected(ActivationLayoutError::ByteCountOverflow);
                return true;
            }
            running = *next;
            return false;
        });
    if (!step_status.has_value()) return std::unexpected(step_status.error());

    layout.payload_bytes = running;
    return layout;
}

std::expected<std::array<std::uint64_t, kMaxActivationDims>, ActivationLayoutError>
compute_packed_part_strides(ActivationBlockSpec block, ActivationPartRank rank,
                            std::span<const std::int64_t, kMaxActivationDims> dimensions) noexcept {
    return compute_packed_part_layout(block, rank, dimensions)
        .transform([](const PackedPartLayout& layout) noexcept { return layout.byte_strides; });
}

std::expected<void, ActivationLayoutError>
validate_activation_frame_input(const ActivationInputValidationRequest& req) noexcept {
    if (req.is_source_stage) {
        if (req.input_desc.has_value() && req.input_desc->get().payload_bytes() > 0 &&
            !req.input_payload.empty()) {
            return std::unexpected(ActivationLayoutError::ExpectedTokenInput);
        }
        return {};
    }

    return validate_non_source_header(req).and_then([&] noexcept {
        const ActivationFrameDescriptor& desc = req.input_desc->get();
        const ActivationBoundarySpec& boundary = req.boundary->get();

        std::expected<void, ActivationLayoutError> status{};
        (void)std::ranges::find_if(std::views::iota(std::size_t{0}, desc.parts().size()),
                                   [&](std::size_t idx) noexcept {
                                       status = validate_actual_part(req, desc, boundary, idx);
                                       return !status.has_value();
                                   });
        if (!status.has_value()) return status;

        (void)std::ranges::find_if(boundary.parts(),
                                   [&](const ActivationPartSpec& expected) noexcept {
                                       status = validate_planned_part(req, desc, expected);
                                       return !status.has_value();
                                   });
        if (!status.has_value()) return status;

        return validate_packed_ranges(desc);
    });
}

std::expected<ActivationFrameDescriptor, ActivationLayoutError>
plan_output_activation_frame(const OutputFramePlanRequest& req) {
    const std::optional<std::uint32_t> token_u32 = narrow<std::uint32_t>(req.token_count);
    if (!token_u32.has_value()) {
        return std::unexpected(ActivationLayoutError::TokenCountMismatch);
    }

    if (!req.emits_activation_frame) {
        const std::uint32_t seq_count =
            req.sequence_count.value_or(req.token_count > 0 ? std::uint32_t{1} : std::uint32_t{0});
        return ActivationFrameDescriptor::from_spec({
            .version = kActivationFrameVersion,
            .layer_start = req.layer_start,
            .layer_end = req.layer_end,
            .token_count = *token_u32,
            .sequence_count = seq_count,
            .frontier_identity = ActivationIdentity::zero(),
            .parts = {},
            .payload_bytes = 0,
        });
    }

    if (*token_u32 == 0) return std::unexpected(ActivationLayoutError::TokenCountMismatch);
    const std::uint32_t seq_count = req.sequence_count.value_or(std::uint32_t{1});
    if (seq_count == 0) return std::unexpected(ActivationLayoutError::SequenceCountMismatch);
    if (!req.output_boundary.has_value()) {
        return std::unexpected(ActivationLayoutError::EmptyFrontier);
    }
    const ActivationBoundarySpec& boundary = req.output_boundary->get();
    if (boundary.version() != kActivationBoundaryDescVersion) {
        return std::unexpected(ActivationLayoutError::InvalidDescriptorVersion);
    }
    const std::span<const ActivationPartSpec> boundary_parts = boundary.parts();
    if (boundary_parts.empty()) return std::unexpected(ActivationLayoutError::EmptyFrontier);
    if (boundary_parts.size() > kMaxActivationParts) {
        return std::unexpected(ActivationLayoutError::TooManyParts);
    }

    std::vector<ActivationPartDescriptor> parts;
    parts.reserve(kMaxActivationParts);
    std::uint64_t offset = 0;

    std::expected<void, ActivationLayoutError> plan_status{};
    (void)std::ranges::find_if(boundary_parts, [&](const ActivationPartSpec& spec) {
        const std::expected<ActivationPartDescriptor, ActivationLayoutError> planned =
            plan_boundary_part(req, spec, *token_u32, offset);
        if (!planned.has_value()) {
            plan_status = std::unexpected(planned.error());
            return true;
        }
        parts.push_back(*planned);
        return false;
    });
    if (!plan_status.has_value()) return std::unexpected(plan_status.error());

    if (req.input_desc.has_value()) {
        (void)std::ranges::find_if(req.input_desc->get().parts(),
                                   [&](const ActivationPartDescriptor& src) {
                                       plan_status = append_optional_part(parts, offset, src);
                                       return !plan_status.has_value();
                                   });
        if (!plan_status.has_value()) return std::unexpected(plan_status.error());
    }

    (void)std::ranges::find_if(req.pending_optional_parts,
                               [&](const ActivationPartDescriptor& src) {
                                   plan_status = append_optional_part(parts, offset, src);
                                   return !plan_status.has_value();
                               });
    if (!plan_status.has_value()) return std::unexpected(plan_status.error());

    if (!narrow<std::size_t>(offset).has_value()) {
        return std::unexpected(ActivationLayoutError::ByteCountOverflow);
    }
    if (offset > 0 && req.output_capacity.has_value() &&
        std::cmp_greater(offset, *req.output_capacity)) {
        return std::unexpected(ActivationLayoutError::BufferTooSmall);
    }

    return ActivationFrameDescriptor::from_spec({
        .version = kActivationFrameVersion,
        .layer_start = req.layer_start,
        .layer_end = req.layer_end,
        .token_count = *token_u32,
        .sequence_count = seq_count,
        .frontier_identity = boundary.frontier_identity(),
        .parts = std::move(parts),
        .payload_bytes = offset,
    });
}

std::optional<std::size_t> find_activation_part(std::span<const ActivationPartDescriptor> parts,
                                                const ActivationIdentity& identity) noexcept {
    const auto found =
        std::ranges::find_if(parts, [&](const ActivationPartDescriptor& part) noexcept {
            return part.identity == identity;
        });
    if (found == parts.end()) return std::nullopt;
    return static_cast<std::size_t>(
        std::distance(parts.begin(), found)); // bounded by: found in [begin, end)
}

std::expected<std::span<const std::uint8_t>, ActivationLayoutError>
activation_part_payload(const ActivationFrameDescriptor& desc,
                        std::span<const std::uint8_t> payload,
                        const ActivationPartDescriptor& part) noexcept {
    if (part.payload_offset > desc.payload_bytes() ||
        part.payload_bytes > desc.payload_bytes() - part.payload_offset) {
        return std::unexpected(ActivationLayoutError::PayloadRangeError);
    }
    const std::optional<std::size_t> offset = narrow<std::size_t>(part.payload_offset);
    const std::optional<std::size_t> count = narrow<std::size_t>(part.payload_bytes);
    if (!offset.has_value() || !count.has_value() || *offset > payload.size() ||
        *count > payload.size() - *offset) {
        return std::unexpected(ActivationLayoutError::PayloadRangeError);
    }
    return payload.subspan(*offset, *count);
}

// NOLINTNEXTLINE(bugprone-easily-swappable-parameters): symmetric compatibility predicate over two part descriptors
bool batch_parts_compatible(const ActivationPartDescriptor& lhs,
                            const ActivationPartDescriptor& rhs) noexcept {
    if (lhs.identity != rhs.identity || lhs.block_spec != rhs.block_spec || lhs.rank != rhs.rank ||
        lhs.token_axis != rhs.token_axis || lhs.optional != rhs.optional) {
        return false;
    }
    const std::size_t rank_dims = lhs.rank.as_index();
    const std::size_t token_axis = lhs.token_axis.as_index();
    if (token_axis >= rank_dims) return false;
    return std::ranges::all_of(
        std::views::iota(std::size_t{0}, rank_dims), [&](std::size_t dim) noexcept {
            return dim == token_axis || lhs.dimensions[dim] == rhs.dimensions[dim];
        });
}

std::expected<std::vector<std::size_t>, ActivationLayoutError>
compute_batch_token_offsets(std::span<const std::size_t> token_counts) {
    if (token_counts.empty()) {
        return std::unexpected(ActivationLayoutError::TokenCountMismatch);
    }
    constexpr auto kMaxBatchTokens =
        static_cast<std::size_t>(std::numeric_limits<std::int32_t>::max());
    std::vector<std::size_t> offsets;
    offsets.reserve(token_counts.size() + 1);
    offsets.push_back(0);

    std::size_t total = 0;
    const bool valid = std::ranges::all_of(token_counts, [&](std::size_t count) {
        if (count == 0 || count > kMaxBatchTokens - total) return false;
        total += count;
        offsets.push_back(total);
        return true;
    });
    if (!valid) return std::unexpected(ActivationLayoutError::TokenCountMismatch);
    return offsets;
}

} // namespace skippy
