#include "receipts_values.h"

#include "skippy/narrow.h"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <optional>
#include <ranges>
#include <span>
#include <vector>

namespace skippy {
namespace {

constexpr float read_element_as_f32(ReceiptScalarType type,
                                    std::span<const std::byte> bytes) noexcept {
    switch (type) {
    case ReceiptScalarType::F16: {
        std::array<std::byte, 2> raw{};
        std::ranges::copy(bytes.first(2), raw.begin());
        return f16_bits_to_f32(std::bit_cast<std::uint16_t>(raw));
    }
    case ReceiptScalarType::Bf16: {
        std::array<std::byte, 2> raw{};
        std::ranges::copy(bytes.first(2), raw.begin());
        return bf16_bits_to_f32(std::bit_cast<std::uint16_t>(raw));
    }
    case ReceiptScalarType::F32:
    case ReceiptScalarType::I32:
    case ReceiptScalarType::Other: {
        std::array<std::byte, 4> raw{};
        std::ranges::copy(bytes.first(4), raw.begin());
        return std::bit_cast<float>(raw);
    }
    }
    return 0.0F;
}

struct CopyRun {
    std::size_t start_cell = 0;
    std::size_t start_index = 0;
    std::size_t len = 0;
};

std::expected<void, ReceiptValueError> emit_copy_range(std::vector<ReceiptCopyRange>& out,
                                                       ReceiptRowCopySpec spec, CopyRun run) {
    const auto src_delta = checked_mul(run.start_cell, spec.row_stride);
    const auto size_bytes = checked_mul(spec.row_bytes, run.len);
    const auto dst_delta = checked_mul(run.start_index, spec.row_bytes);
    if (!src_delta || !size_bytes || !dst_delta) {
        return std::unexpected(ReceiptValueError::Overflow);
    }
    const auto src_offset = checked_add(spec.base_offset, *src_delta);
    const auto dst_offset = checked_add(spec.dst_offset, *dst_delta);
    if (!src_offset || !dst_offset || !checked_add(*src_offset, *size_bytes) ||
        !checked_add(*dst_offset, *size_bytes)) {
        return std::unexpected(ReceiptValueError::Overflow);
    }
    out.push_back(ReceiptCopyRange{
        .src_offset = *src_offset,
        .dst_offset = *dst_offset,
        .size_bytes = *size_bytes,
    });
    return {};
}

} // namespace

std::expected<void, ReceiptValueError>
clear_negative_zeros_f32(std::span<std::byte> bytes) noexcept {
    if (bytes.size() % 4U != 0U) {
        return std::unexpected(ReceiptValueError::MismatchedLengths);
    }
    const std::size_t count = bytes.size() / 4U;
    std::ranges::for_each(std::views::iota(std::size_t{0}, count), [&](std::size_t idx) {
        const auto elem = bytes.subspan(idx * 4U, 4U);
        std::array<std::byte, 4> raw{};
        std::ranges::copy(elem, raw.begin());
        if (std::bit_cast<std::uint32_t>(raw) == 0x8000'0000U) {
            std::ranges::fill(elem, std::byte{0});
        }
    });
    return {};
}

std::expected<std::span<const std::byte>, ReceiptValueError>
read_columns_to_host(std::span<const std::byte> root_bytes, const ReceiptTensorLayout& layout,
                     ReceiptTokenAxis axis, std::vector<std::byte>& scratch) {
    if (layout.scalar_type() == ReceiptScalarType::Other) {
        return std::unexpected(ReceiptValueError::UnsupportedScalarType);
    }
    if (layout.view_offset() > root_bytes.size() ||
        layout.byte_size() > root_bytes.size() - layout.view_offset()) {
        return std::unexpected(ReceiptValueError::TruncatedBuffer);
    }

    const ReceiptScalarType out_type = reported_scalar_type(layout.scalar_type());
    if (layout.scalar_type() == out_type && contiguous_columns(layout, axis)) {
        return root_bytes.subspan(layout.view_offset(), layout.byte_size());
    }

    const std::optional<std::size_t> total_bytes =
        checked_mul(layout.element_count(), std::size_t{4});
    if (!total_bytes) return std::unexpected(ReceiptValueError::Overflow);
    scratch.resize(*total_bytes);
    if (layout.is_empty()) {
        return std::span<const std::byte>{scratch};
    }

    const std::int64_t n_cols_signed = columns_of(layout, axis);
    const std::optional<std::int64_t> col_len_signed = column_length(layout, axis);
    if (!col_len_signed) return std::unexpected(ReceiptValueError::Overflow);

    const auto n_cols =
        static_cast<std::size_t>(n_cols_signed); // bounded by: non-empty layout ne >= 0
    const auto col_len =
        static_cast<std::size_t>(*col_len_signed); // bounded by: non-empty layout ne >= 0
    const std::array<std::int64_t, 4> raw_ne = layout.ne();
    const std::array<std::size_t, 4> nb = layout.nb();
    const std::optional<std::size_t> tracked_dim = axis.axis_index();
    std::array<std::size_t, 4> col_ne{
        static_cast<std::size_t>(raw_ne[0]), // bounded by: ReceiptTensorLayout invariant ne >= 0
        static_cast<std::size_t>(raw_ne[1]), // bounded by: ReceiptTensorLayout invariant ne >= 0
        static_cast<std::size_t>(raw_ne[2]), // bounded by: ReceiptTensorLayout invariant ne >= 0
        static_cast<std::size_t>(raw_ne[3]), // bounded by: ReceiptTensorLayout invariant ne >= 0
    };
    if (tracked_dim) {
        col_ne[*tracked_dim] = 1U;
    }

    const std::size_t base = layout.view_offset();
    const std::span<std::byte> dst_all{scratch};

    if (layout.scalar_type() == out_type && nb[0] == 4U && tracked_dim != std::size_t{0}) {
        const std::size_t row_bytes = col_ne[0] * 4U;
        std::ranges::for_each(std::views::iota(std::size_t{0}, n_cols), [&](std::size_t col) {
            const std::size_t col_dst_base = col * col_len * 4U;
            const std::size_t col_src_base = base + (tracked_dim ? col * nb[*tracked_dim] : 0U);
            std::size_t dst_cursor = col_dst_base;
            std::ranges::for_each(std::views::iota(std::size_t{0}, col_ne[3]), [&](std::size_t i3) {
                std::ranges::for_each(
                    std::views::iota(std::size_t{0}, col_ne[2]), [&](std::size_t i2) {
                        std::ranges::for_each(
                            std::views::iota(std::size_t{0}, col_ne[1]), [&](std::size_t i1) {
                                const std::size_t src_off =
                                    col_src_base + (i3 * nb[3]) + (i2 * nb[2]) + (i1 * nb[1]);
                                std::ranges::copy(root_bytes.subspan(src_off, row_bytes),
                                                  dst_all.subspan(dst_cursor, row_bytes).begin());
                                dst_cursor += row_bytes;
                            });
                    });
            });
        });
        return std::span<const std::byte>{scratch};
    }

    const std::size_t elem_bytes = layout.element_bytes();
    const ReceiptScalarType src_type = layout.scalar_type();
    std::ranges::for_each(std::views::iota(std::size_t{0}, n_cols), [&](std::size_t col) {
        const std::size_t col_dst_base = col * col_len * 4U;
        const std::size_t col_src_base = base + (tracked_dim ? col * nb[*tracked_dim] : 0U);
        std::size_t elem_idx = 0U;
        std::ranges::for_each(std::views::iota(std::size_t{0}, col_ne[3]), [&](std::size_t i3) {
            std::ranges::for_each(std::views::iota(std::size_t{0}, col_ne[2]), [&](std::size_t i2) {
                std::ranges::for_each(
                    std::views::iota(std::size_t{0}, col_ne[1]), [&](std::size_t i1) {
                        const std::size_t row_off =
                            col_src_base + (i3 * nb[3]) + (i2 * nb[2]) + (i1 * nb[1]);
                        std::ranges::for_each(
                            std::views::iota(std::size_t{0}, col_ne[0]), [&](std::size_t i0) {
                                const std::size_t src_off = row_off + (i0 * nb[0]);
                                const auto dst_slot =
                                    dst_all.subspan(col_dst_base + (elem_idx * 4U), 4U);
                                if (out_type == ReceiptScalarType::I32) {
                                    std::ranges::copy(root_bytes.subspan(src_off, 4U),
                                                      dst_slot.begin());
                                } else {
                                    const float val = read_element_as_f32(
                                        src_type, root_bytes.subspan(src_off, elem_bytes));
                                    const auto raw = std::bit_cast<std::array<std::byte, 4>>(val);
                                    std::ranges::copy(raw, dst_slot.begin());
                                }
                                ++elem_idx;
                            });
                    });
            });
        });
    });

    return std::span<const std::byte>{scratch};
}

std::expected<std::vector<ReceiptCopyRange>, ReceiptValueError>
coalesce_row_copies(std::span<const std::uint32_t> cells, ReceiptRowCopySpec spec) {
    std::vector<ReceiptCopyRange> out;
    if (cells.empty()) return out;

    if (spec.row_stride != spec.row_bytes) {
        out.reserve(cells.size());
        std::expected<void, ReceiptValueError> status;
        std::ranges::for_each(std::views::iota(std::size_t{0}, cells.size()), [&](std::size_t idx) {
            if (!status) return;
            status = emit_copy_range(out, spec,
                                     CopyRun{
                                         .start_cell = static_cast<std::size_t>(cells[idx]),
                                         .start_index = idx,
                                         .len = 1U,
                                     });
        });
        if (!status) return std::unexpected(status.error());
        return out;
    }

    std::size_t run_start_idx = 0;
    std::uint32_t run_start_cell = cells[0];
    std::uint32_t prev_cell = cells[0];
    std::size_t run_len = 1;
    std::expected<void, ReceiptValueError> status;

    std::ranges::for_each(std::views::iota(std::size_t{1}, cells.size()), [&](std::size_t idx) {
        if (!status) return;
        const std::uint32_t cell = cells[idx];
        if (static_cast<std::uint64_t>(cell) == static_cast<std::uint64_t>(prev_cell) + 1ULL) {
            prev_cell = cell;
            ++run_len;
            return;
        }
        status = emit_copy_range(out, spec,
                                 CopyRun{
                                     .start_cell = static_cast<std::size_t>(run_start_cell),
                                     .start_index = run_start_idx,
                                     .len = run_len,
                                 });
        if (!status) return;
        run_start_idx = idx;
        run_start_cell = cell;
        prev_cell = cell;
        run_len = 1;
    });

    if (!status) return std::unexpected(status.error());
    status = emit_copy_range(out, spec,
                             CopyRun{
                                 .start_cell = static_cast<std::size_t>(run_start_cell),
                                 .start_index = run_start_idx,
                                 .len = run_len,
                             });
    if (!status) return std::unexpected(status.error());
    return out;
}

std::expected<ReceiptRowDistance, ReceiptValueError>
compute_receipt_row_distance(ReceiptRowDistanceInputs inputs) noexcept {
    const std::size_t n = inputs.computed_reference.size();
    if (inputs.stored_dequantized.size() != n || inputs.rounded_reference.size() != n) {
        return std::unexpected(ReceiptValueError::MismatchedLengths);
    }
    struct Sums {
        double stored = 0.0;
        double rounding = 0.0;
        double norm = 0.0;
    };
    const Sums sums = std::ranges::fold_left(
        std::views::iota(std::size_t{0}, n), Sums(), [&](Sums acc, std::size_t idx) {
            const auto c = static_cast<double>(inputs.computed_reference[idx]);
            const double d_stored = static_cast<double>(inputs.stored_dequantized[idx]) - c;
            const double d_round = static_cast<double>(inputs.rounded_reference[idx]) - c;
            acc.stored += d_stored * d_stored;
            acc.rounding += d_round * d_round;
            acc.norm += c * c;
            return acc;
        });
    return ReceiptRowDistance{
        .stored_l2 = std::sqrt(sums.stored),
        .rounding_l2 = std::sqrt(sums.rounding),
        .reference_norm = std::sqrt(sums.norm),
    };
}

} // namespace skippy
