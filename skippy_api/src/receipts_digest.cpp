#include "receipts_digest.h"

#include "skippy/narrow.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <optional>
#include <ranges>
#include <span>
#include <utility>
#include <vector>

namespace skippy {
namespace {

[[nodiscard]] constexpr std::uint64_t flag_bits(ReceiptDigestFlags flag) noexcept {
    return std::to_underlying(flag);
}

[[nodiscard]] constexpr std::uint64_t conversion_bits(ReceiptDigestConversion conversion) noexcept {
    return static_cast<std::uint64_t>(std::to_underlying(conversion));
}

[[nodiscard]] std::expected<std::uint64_t, ReceiptDigestError>
columns_of_value(const ReceiptDigestTargetSpec& spec) noexcept {
    if (std::ranges::any_of(spec.ne, [](std::int64_t extent) noexcept { return extent == 0; })) {
        return std::uint64_t{0};
    }
    const std::optional<std::size_t> tracked = spec.axis.axis_index();
    if (!tracked.has_value()) {
        return std::uint64_t{1};
    }
    const std::optional<std::uint64_t> cols = skippy::narrow<std::uint64_t>(spec.ne[*tracked]);
    if (!cols.has_value()) {
        return std::unexpected(ReceiptDigestError::InvalidExtents);
    }
    return *cols;
}

struct OuterSegmentState {
    std::uint64_t n_segs = 1;
    std::uint64_t seg_stride = 0;
    bool first = true;
};

[[nodiscard]] std::expected<OuterSegmentState, ReceiptDigestError>
step_outer_segment(const ReceiptDigestTargetSpec& spec, std::optional<std::size_t> tracked_axis,
                   OuterSegmentState state, std::size_t dim) noexcept {
    if ((tracked_axis.has_value() && dim == *tracked_axis) || spec.ne[dim] == 1) {
        return state;
    }
    const std::optional<std::uint64_t> nb_dim = skippy::narrow<std::uint64_t>(spec.nb[dim]);
    const std::optional<std::uint64_t> ne_dim = skippy::narrow<std::uint64_t>(spec.ne[dim]);
    if (!nb_dim.has_value() || !ne_dim.has_value()) {
        return std::unexpected(ReceiptDigestError::Overflow);
    }
    if (state.first) {
        state.seg_stride = *nb_dim;
        state.first = false;
    } else {
        const std::optional<std::uint64_t> expected_stride =
            skippy::checked_mul(state.seg_stride, state.n_segs);
        if (!expected_stride.has_value()) {
            return std::unexpected(ReceiptDigestError::Overflow);
        }
        if (*nb_dim != *expected_stride) {
            return std::unexpected(ReceiptDigestError::NonUniformSegmentStrides);
        }
    }
    const std::optional<std::uint64_t> next_segs = skippy::checked_mul(state.n_segs, *ne_dim);
    if (!next_segs.has_value()) {
        return std::unexpected(ReceiptDigestError::Overflow);
    }
    state.n_segs = *next_segs;
    return state;
}

[[nodiscard]] std::expected<OuterSegmentState, ReceiptDigestError>
compute_outer_segments(const ReceiptDigestTargetSpec& spec, std::optional<std::size_t> tracked_axis,
                       std::uint64_t seg_bytes) noexcept {
    constexpr std::array<std::size_t, 3> kOuterDims{1, 2, 3};
    return std::ranges::fold_left(
        kOuterDims,
        std::expected<OuterSegmentState, ReceiptDigestError>{
            OuterSegmentState{.n_segs = 1, .seg_stride = seg_bytes, .first = true}},
        [&](std::expected<OuterSegmentState, ReceiptDigestError> acc,
            std::size_t dim) noexcept -> std::expected<OuterSegmentState, ReceiptDigestError> {
            return acc.and_then([&](OuterSegmentState state) noexcept {
                return step_outer_segment(spec, tracked_axis, state, dim);
            });
        });
}

[[nodiscard]] std::expected<std::optional<ReceiptDigestDescriptor>, ReceiptDigestError>
plan_target_descriptor(const ReceiptDigestTargetSpec& target, std::size_t n_cells) noexcept {
    if (target.is_stored_rows) {
        if (!target.on_compute_device) {
            return std::unexpected(ReceiptDigestError::DeviceMismatch);
        }
        return plan_stored_rows_digest_descriptor(target, n_cells)
            .transform([](ReceiptDigestDescriptor desc) {
                return std::optional<ReceiptDigestDescriptor>{desc};
            });
    }
    if (target.on_host) {
        return std::optional<ReceiptDigestDescriptor>{std::nullopt};
    }
    if (!target.on_compute_device) {
        return std::unexpected(ReceiptDigestError::DeviceMismatch);
    }
    return plan_value_digest_descriptor(target).transform(
        [](ReceiptDigestDescriptor desc) { return std::optional<ReceiptDigestDescriptor>{desc}; });
}

} // namespace

ReceiptDigestPlan::ReceiptDigestPlan(ReceiptDigestPlan&& other) noexcept
    : descriptors_(std::exchange(other.descriptors_, {})),
      first_digests_(std::exchange(other.first_digests_, {})),
      cells_(std::exchange(other.cells_, {})), bases_(std::exchange(other.bases_, {})),
      total_digests_(std::exchange(other.total_digests_, std::uint64_t{0})) {}

ReceiptDigestPlan& ReceiptDigestPlan::operator=(ReceiptDigestPlan&& other) noexcept {
    if (this == &other) return *this;
    descriptors_ = std::exchange(other.descriptors_, {});
    first_digests_ = std::exchange(other.first_digests_, {});
    cells_ = std::exchange(other.cells_, {});
    bases_ = std::exchange(other.bases_, {});
    total_digests_ = std::exchange(other.total_digests_, std::uint64_t{0});
    return *this;
}

ReceiptDigestPlan::ReceiptDigestPlan(std::vector<ReceiptDigestDescriptor> descriptors,
                                     std::vector<std::uint64_t> first_digests,
                                     std::vector<std::uint32_t> cells,
                                     std::vector<std::uint64_t> bases,
                                     std::uint64_t total_digests) noexcept
    : descriptors_(std::move(descriptors)), first_digests_(std::move(first_digests)),
      cells_(std::move(cells)), bases_(std::move(bases)), total_digests_(total_digests) {}

std::expected<ReceiptDigestDescriptor, ReceiptDigestError>
plan_value_digest_descriptor(const ReceiptDigestTargetSpec& spec) noexcept {
    if (!spec.conversion.has_value() || spec.element_bytes == 0) {
        return std::unexpected(ReceiptDigestError::UnsupportedScalarType);
    }
    const std::optional<std::size_t> tracked_axis = spec.axis.axis_index();
    if (tracked_axis.has_value() && *tracked_axis == 0) {
        return std::unexpected(ReceiptDigestError::AxisZeroUnsupported);
    }
    if (std::ranges::any_of(spec.ne, [](std::int64_t extent) noexcept { return extent < 0; })) {
        return std::unexpected(ReceiptDigestError::InvalidExtents);
    }
    if (spec.nb[0] != spec.element_bytes) {
        return std::unexpected(ReceiptDigestError::NonContiguousDim0);
    }
    const std::optional<std::uint64_t> ne0 = skippy::narrow<std::uint64_t>(spec.ne[0]);
    const std::optional<std::uint64_t> elem_bytes =
        skippy::narrow<std::uint64_t>(spec.element_bytes);
    if (!ne0.has_value() || !elem_bytes.has_value()) {
        return std::unexpected(ReceiptDigestError::Overflow);
    }
    const std::optional<std::uint64_t> seg_bytes = skippy::checked_mul(*ne0, *elem_bytes);
    if (!seg_bytes.has_value()) {
        return std::unexpected(ReceiptDigestError::Overflow);
    }

    const std::expected<OuterSegmentState, ReceiptDigestError> segments =
        compute_outer_segments(spec, tracked_axis, *seg_bytes);
    if (!segments.has_value()) {
        return std::unexpected(segments.error());
    }
    const std::expected<std::uint64_t, ReceiptDigestError> n_cols = columns_of_value(spec);
    if (!n_cols.has_value()) {
        return std::unexpected(n_cols.error());
    }
    const std::optional<std::uint64_t> col_stride =
        tracked_axis.has_value() ? skippy::narrow<std::uint64_t>(spec.nb[*tracked_axis])
                                 : std::optional<std::uint64_t>{0};
    if (!col_stride.has_value()) {
        return std::unexpected(ReceiptDigestError::Overflow);
    }

    std::uint64_t flags = conversion_bits(*spec.conversion);
    if (spec.unsigned_zeros) {
        flags |= flag_bits(ReceiptDigestFlags::UnsignedZero);
    }

    return ReceiptDigestDescriptor{
        .words =
            {
                spec.device_address,
                *seg_bytes,
                segments->seg_stride,
                segments->n_segs,
                *col_stride,
                *n_cols,
                flags,
                0,
            },
    };
}

std::expected<ReceiptDigestDescriptor, ReceiptDigestError>
plan_stored_rows_digest_descriptor(const ReceiptDigestTargetSpec& spec,
                                   std::size_t n_cells) noexcept {
    if (spec.row_bytes == 0) {
        return std::unexpected(ReceiptDigestError::InvalidExtents);
    }
    const std::optional<std::uint64_t> row_bytes = skippy::narrow<std::uint64_t>(spec.row_bytes);
    const std::optional<std::uint64_t> col_stride =
        skippy::narrow<std::uint64_t>(spec.stored_stride);
    const std::optional<std::uint64_t> n_cols = skippy::narrow<std::uint64_t>(n_cells);
    if (!row_bytes.has_value() || !col_stride.has_value() || !n_cols.has_value()) {
        return std::unexpected(ReceiptDigestError::Overflow);
    }

    const std::uint64_t flags =
        conversion_bits(ReceiptDigestConversion::Raw) | flag_bits(ReceiptDigestFlags::CellIndexed);
    return ReceiptDigestDescriptor{
        .words =
            {
                spec.device_address,
                *row_bytes,
                *row_bytes,
                1,
                *col_stride,
                *n_cols,
                flags,
                0,
            },
    };
}

std::expected<ReceiptDigestPlan, ReceiptDigestError>
plan_receipt_digests(std::span<const ReceiptDigestTargetSpec> targets,
                     std::span<const std::uint32_t> cells) {
    if (targets.empty()) {
        return std::unexpected(ReceiptDigestError::EmptyTargets);
    }

    std::vector<ReceiptDigestDescriptor> descriptors;
    std::vector<std::uint64_t> first_digests(targets.size(), ReceiptDigestPlan::kOnHost);
    std::vector<std::uint32_t> owned_cells(cells.begin(), cells.end());
    std::uint64_t total_digests = 0;
    std::expected<void, ReceiptDigestError> plan_status;

    (void)std::ranges::find_if(
        std::views::iota(std::size_t{0}, targets.size()), [&](std::size_t index) {
            const auto planned = plan_target_descriptor(targets[index], cells.size());
            if (!planned.has_value()) {
                plan_status = std::unexpected(planned.error());
                return true;
            }
            if (!planned->has_value()) {
                return false;
            }
            const ReceiptDigestDescriptor& desc = **planned;
            const std::optional<std::uint64_t> next_total =
                skippy::checked_add(total_digests, desc.column_count());
            if (!next_total.has_value()) {
                plan_status = std::unexpected(ReceiptDigestError::Overflow);
                return true;
            }
            descriptors.push_back(desc);
            first_digests[index] = total_digests;
            total_digests = *next_total;
            return false;
        });

    if (!plan_status.has_value()) {
        return std::unexpected(plan_status.error());
    }
    if (descriptors.empty()) {
        return std::unexpected(ReceiptDigestError::HostOnlyTargets);
    }

    const std::optional<std::size_t> plus_one =
        skippy::checked_add(descriptors.size(), std::size_t{1});
    const std::optional<std::size_t> bases_count =
        plus_one.has_value() ? skippy::checked_mul(std::size_t{2}, *plus_one) : std::nullopt;
    if (!bases_count.has_value()) {
        return std::unexpected(ReceiptDigestError::Overflow);
    }

    std::vector<std::uint64_t> bases(*bases_count, 0);
    return ReceiptDigestPlan{std::move(descriptors), std::move(first_digests),
                             std::move(owned_cells), std::move(bases), total_digests};
}

} // namespace skippy
