#include "receipts_replay.h"

#include "skippy/narrow.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <functional>
#include <iterator>
#include <limits>
#include <optional>
#include <ranges>
#include <span>
#include <utility>
#include <variant>
#include <vector>

namespace skippy {
namespace {

constexpr std::uint64_t kReplayCellPadding = 256;

[[nodiscard]] std::optional<std::reference_wrapper<const ReceiptReplayDecodeStep>>
as_decode_step(const ReceiptReplayStep& step) noexcept {
    if (!std::holds_alternative<ReceiptReplayDecodeStep>(step)) return std::nullopt;
    return std::cref(*std::get_if<ReceiptReplayDecodeStep>(&step));
}

[[nodiscard]] std::expected<void, ReceiptReplayError>
validate_decode_step(const ReceiptReplayDecodeStep& step,
                     const ReceiptReplayBatchConfig& config) noexcept {
    const std::size_t n_tokens = step.tokens.size();
    if (n_tokens == 0 || step.sequences.size() != n_tokens || step.positions.size() != n_tokens ||
        step.outputs.size() != n_tokens || step.cells.size() != n_tokens) {
        return std::unexpected(ReceiptReplayError::MalformedStep);
    }
    if (n_tokens > std::size_t{config.n_batch}) {
        return std::unexpected(ReceiptReplayError::BatchTooLarge);
    }
    const bool all_seq_valid = std::ranges::all_of(step.sequences, [&](SequenceId seq) {
        const std::int32_t raw = std::to_underlying(seq);
        return std::cmp_greater_equal(raw, 0) && std::cmp_less(raw, config.n_seq_max);
    });
    if (!all_seq_valid) {
        return std::unexpected(ReceiptReplayError::SequenceOutOfRange);
    }
    if (step.n_kv > config.n_cells) {
        return std::unexpected(ReceiptReplayError::KvCellsExceedContext);
    }
    const bool all_cells_valid = std::ranges::all_of(step.cells, [&](ReceiptCellId cell) {
        // NOLINTNEXTLINE(skippy-no-throwing-accessor): ReceiptCellId::value() is constexpr noexcept, not std::expected::value()
        return cell.value() < config.n_cells;
    });
    if (!all_cells_valid) {
        return std::unexpected(ReceiptReplayError::CellOutOfRange);
    }
    return {};
}

} // namespace

ReceiptTurnStateTracker::ReceiptTurnStateTracker(ReceiptTurnStateTracker&& other) noexcept
    : reported_(std::exchange(other.reported_, {})) {}

ReceiptTurnStateTracker&
ReceiptTurnStateTracker::operator=(ReceiptTurnStateTracker&& other) noexcept {
    if (this == &other) return *this;
    reported_ = std::exchange(other.reported_, {});
    return *this;
}

std::vector<SequenceId>
ReceiptTurnStateTracker::begin_batch(std::span<const SequenceId> batch_sequences) {
    std::vector<SequenceId> starting;
    std::ranges::for_each(batch_sequences, [&reported = reported_, &starting](SequenceId seq) {
        if (!std::ranges::any_of(reported, [seq](SequenceId id) { return id == seq; })) {
            reported.push_back(seq);
            std::ranges::sort(reported);
            starting.push_back(seq);
        }
    });
    return starting;
}

void ReceiptTurnStateTracker::apply_memory_event(const ReceiptMemoryEvent& event) noexcept {
    const bool whole = event.p0 <= 0 && event.p1 < 0;
    switch (event.op) {
    case ReceiptMemoryOp::Clear: reported_.clear(); break;
    case ReceiptMemoryOp::SeqRm:
        if (!whole) break;
        if (event.seq.has_value() && std::to_underlying(*event.seq) >= 0) {
            std::erase(reported_, *event.seq);
        } else {
            reported_.clear();
        }
        break;
    case ReceiptMemoryOp::SeqCp:
        if (event.seq_dst.has_value() && std::to_underlying(*event.seq_dst) >= 0) {
            std::erase(reported_, *event.seq_dst);
        }
        break;
    case ReceiptMemoryOp::StateRead:
        if (event.seq.has_value() && std::to_underlying(*event.seq) >= 0) {
            std::erase(reported_, *event.seq);
        } else {
            reported_.clear();
        }
        break;
    case ReceiptMemoryOp::SeqKeep:
        std::erase_if(reported_,
                      [&](SequenceId seq) { return !event.seq.has_value() || seq != *event.seq; });
        break;
    case ReceiptMemoryOp::SeqShift:
    case ReceiptMemoryOp::Compact: break;
    }
}

void ReceiptTurnStateTracker::arm_sequence(SequenceId seq) noexcept {
    if (std::to_underlying(seq) < 0) return;
    std::erase(reported_, seq);
}

void ReceiptTurnStateTracker::reset() noexcept { reported_.clear(); }

std::expected<std::vector<ReceiptPosition>, ReceiptReplayError>
expand_receipt_batch_positions(std::span<const ReceiptPosition> positions,
                               std::uint32_t n_pos_per_embd) {
    const std::uint32_t n_sections = std::max<std::uint32_t>(n_pos_per_embd, 1);
    const std::optional<std::size_t> total =
        checked_mul<std::size_t>(positions.size(), std::size_t{n_sections});
    if (!total.has_value()) {
        return std::unexpected(ReceiptReplayError::PositionCountOverflow);
    }

    std::vector<ReceiptPosition> expanded;
    expanded.reserve(*total);
    std::ranges::for_each(std::views::iota(std::uint32_t{0}, n_sections), [&](std::uint32_t s) {
        std::ranges::transform(positions, std::back_inserter(expanded), [s](ReceiptPosition pos) {
            return s < 3 ? pos : ReceiptPosition::zero();
        });
    });
    return expanded;
}

std::expected<void, ReceiptReplayError>
validate_replay_layers(std::span<const ReceiptLayerId> layers) noexcept {
    if (layers.empty()) return std::unexpected(ReceiptReplayError::EmptyLayers);
    const bool bad = std::ranges::adjacent_find(layers, [](ReceiptLayerId a, ReceiptLayerId b) {
                         return a >= b;
                     }) != layers.end();
    if (bad) return std::unexpected(ReceiptReplayError::UnsortedOrDuplicateLayers);
    return {};
}

std::uint32_t required_replay_cells(std::span<const ReceiptReplayStep> steps) noexcept {
    return std::ranges::fold_left(
        steps, std::uint32_t{0}, [](std::uint32_t acc, const ReceiptReplayStep& step) {
            const auto decode = as_decode_step(step);
            return decode.has_value() ? std::max(acc, decode->get().n_kv) : acc;
        });
}

std::expected<std::uint32_t, ReceiptReplayError>
pad_replay_context_cells(std::uint32_t wanted_cells,
                         const ReceiptReplayContextConfig& config) noexcept {
    const auto wanted = std::max<std::uint64_t>({wanted_cells, config.n_batch, config.n_ubatch});
    const std::uint64_t padded =
        ((wanted + kReplayCellPadding - 1) / kReplayCellPadding) * kReplayCellPadding;
    const std::uint64_t streams =
        config.kv_unified ? std::uint64_t{1} : std::max<std::uint64_t>(config.n_seq_max, 1);
    if (padded > std::uint64_t{std::numeric_limits<std::uint32_t>::max()} / streams) {
        return std::unexpected(ReceiptReplayError::ContextSizeOverflow);
    }
    return static_cast<std::uint32_t>(padded *
                                      streams); // bounded by: padded <= UINT32_MAX / streams
}

std::expected<void, ReceiptReplayError>
validate_replay_steps(SequenceId target_seq, std::span<const ReceiptReplayStep> steps,
                      const ReceiptReplayBatchConfig& config) noexcept {
    const std::int32_t raw_target = std::to_underlying(target_seq);
    if (std::cmp_less(raw_target, 0) || std::cmp_greater_equal(raw_target, config.n_seq_max)) {
        return std::unexpected(ReceiptReplayError::SequenceOutOfRange);
    }
    std::expected<void, ReceiptReplayError> status{};
    (void)std::ranges::find_if(steps, [&](const ReceiptReplayStep& step) {
        const auto decode = as_decode_step(step);
        status = decode.has_value() ? validate_decode_step(decode->get(), config)
                                    : std::expected<void, ReceiptReplayError>{};
        return !status.has_value();
    });
    return status;
}

std::expected<void, ReceiptReplayError>
validate_replay_anchors(std::span<const ReceiptLayerId> sorted_layers,
                        std::span<const ReceiptReplayStep> steps,
                        std::span<const ReceiptReplayAnchor> anchors) noexcept {
    if (anchors.empty()) return {};
    if (const auto layers_ok = validate_replay_layers(sorted_layers); !layers_ok.has_value()) {
        return layers_ok;
    }
    const bool all_valid = std::ranges::all_of(anchors, [&](const ReceiptReplayAnchor& a) {
        const bool valid_kind =
            a.kind == ReceiptTensorKind::Residual || a.kind == ReceiptTensorKind::MixingOutput;
        // NOLINTNEXTLINE(skippy-no-throwing-accessor): ReceiptStepIndex::value() is constexpr noexcept, not std::expected::value()
        const std::size_t step_idx = a.step.value();
        return valid_kind && !a.values.empty() && step_idx < steps.size() &&
               std::holds_alternative<ReceiptReplayDecodeStep>(steps[step_idx]) &&
               std::ranges::binary_search(sorted_layers, a.layer);
    });
    if (!all_valid) return std::unexpected(ReceiptReplayError::InvalidAnchor);
    return {};
}

std::optional<std::int32_t> validate_selection_ids_in_bounds(std::span<const std::int32_t> ids,
                                                             std::int64_t limit) noexcept {
    const auto bad = std::ranges::find_if(
        ids, [limit](std::int32_t id) { return id < 0 || std::int64_t{id} >= limit; });
    return bad == ids.end() ? std::nullopt : std::optional<std::int32_t>{*bad};
}

std::expected<void, ReceiptReplayError>
validate_glue_positions(std::span<const std::int32_t> positions, ReceiptGlueEvalKind kind,
                        ReceiptGlueColumnBounds bounds) noexcept {
    if (bounds.max_cols <= 0 || positions.empty() ||
        positions.size() >
            static_cast<std::size_t>(bounds.max_cols)) { // bounded by: bounds.max_cols > 0
        return std::unexpected(ReceiptReplayError::ColumnCountOutOfRange);
    }

    const auto indices = std::views::iota(std::size_t{0}, positions.size());
    ReceiptReplayError error{};
    const auto bad = std::ranges::find_if(indices, [&](std::size_t j) {
        const std::int32_t pos = positions[j];
        if (pos < 0 || std::int64_t{pos} >= bounds.max_pos) {
            error = ReceiptReplayError::PositionOutOfRange;
            return true;
        }
        if (kind == ReceiptGlueEvalKind::Region && j > 0 &&
            std::int64_t{pos} - 1 != std::int64_t{positions[j - 1]}) {
            error = ReceiptReplayError::NonConsecutiveRegionPositions;
            return true;
        }
        return false;
    });
    if (bad != indices.end()) return std::unexpected(error);
    return {};
}

std::expected<void, ReceiptReplayError>
validate_glue_values(std::span<const ReceiptGlueValueSpec> values,
                     ReceiptGlueEvalKind kind) noexcept {
    const bool all_valid = std::ranges::all_of(values, [kind](const ReceiptGlueValueSpec& v) {
        const bool glue = v.kind == ReceiptTensorKind::MatmulOutput ||
                          v.kind == ReceiptTensorKind::MixingOutput ||
                          v.kind == ReceiptTensorKind::Selection;
        const bool region =
            v.kind == ReceiptTensorKind::MixingInput || v.kind == ReceiptTensorKind::MixingState;
        const ReceiptGlueScalarType expected_type = v.kind == ReceiptTensorKind::Selection
                                                        ? ReceiptGlueScalarType::I32
                                                        : ReceiptGlueScalarType::F32;
        return (glue || (kind == ReceiptGlueEvalKind::Region && region)) && v.index >= 0 &&
               v.len >= 0 && v.scalar_type == expected_type;
    });
    if (!all_valid) return std::unexpected(ReceiptReplayError::InvalidGlueValue);
    return {};
}

} // namespace skippy
