#include "system_one.h"
#include "range_collect.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <limits>
#include <ranges>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace skippy {
namespace {

struct LabelRange {
    std::size_t offset = 0;
    std::size_t count = 0;
};

struct MaxScan {
    float maximum = -std::numeric_limits<float>::infinity();
    bool has_nan = false;
};

[[nodiscard]] SystemOneFailure invalid_arg(std::string message) {
    return SystemOneFailure{
        .code = SystemOneErrorCode::InvalidArgument,
        .message = std::move(message),
    };
}

[[nodiscard]] SystemOneFailure failure_noexcept(SystemOneErrorCode code,
                                                std::string_view message) noexcept {
    try {
        return SystemOneFailure{.code = code, .message = std::string{message}};
    } catch (...) {
        return SystemOneFailure{.code = code, .message = {}};
    }
}

[[nodiscard]] constexpr bool slot_in_bounds(const SystemOneSlot& slot,
                                            std::size_t canvas_token_count,
                                            std::size_t total_labels) noexcept {
    return std::cmp_less(slot.canvas_position, canvas_token_count) && slot.label_token_count > 0 &&
           slot.label_token_offset <= total_labels &&
           slot.label_token_count <= total_labels - slot.label_token_offset;
}

[[nodiscard]] constexpr bool token_in_logits(Token token, std::size_t logit_count) noexcept {
    const auto raw = std::to_underlying(token);
    return raw >= 0 && std::cmp_less(raw, logit_count);
}

[[nodiscard]] constexpr std::size_t token_index(Token token) noexcept {
    const auto raw = std::to_underlying(token);
    return static_cast<std::size_t>(raw); // bounded by: checked >= 0 before indexing
}

} // namespace

std::expected<SystemOneReadPlan, SystemOneFailure>
SystemOneReadPlan::make(std::size_t canvas_token_count, std::span<const Token> label_token_ids,
                        std::span<const SystemOneSlot> slots, std::int32_t n_vocab) {
    if (canvas_token_count == 0 || label_token_ids.empty() || slots.empty() || n_vocab <= 0) {
        return std::unexpected(
            invalid_arg("system-one canvas, labels, slots, and vocabulary size must be non-empty"));
    }

    const bool all_slots_in_bounds =
        std::ranges::all_of(slots, [&](const SystemOneSlot& slot) noexcept {
            return slot_in_bounds(slot, canvas_token_count, label_token_ids.size());
        });
    if (!all_slots_in_bounds) {
        return std::unexpected(
            invalid_arg("system-one slot is outside the canvas or flattened label-token array"));
    }

    const bool all_tokens_in_vocab =
        std::ranges::all_of(label_token_ids, [n_vocab](Token token) noexcept {
            const auto raw = std::to_underlying(token);
            return raw >= 0 && raw < n_vocab;
        });
    if (!all_tokens_in_vocab) {
        return std::unexpected(
            invalid_arg("system-one label token is outside the model vocabulary"));
    }

    if (slots.size() > canvas_token_count) {
        return std::unexpected(invalid_arg("system-one canvas positions must be unique"));
    }
    if (slots.size() > label_token_ids.size()) {
        return std::unexpected(invalid_arg("system-one label ranges must not overlap"));
    }

    auto ranges =
        skippy::to_vector(slots | std::views::transform([](const SystemOneSlot& slot) noexcept {
                              return LabelRange{
                                  .offset = slot.label_token_offset,
                                  .count = slot.label_token_count,
                              };
                          }));
    std::ranges::sort(ranges, {}, &LabelRange::offset);

    std::size_t cursor = 0;
    for (const LabelRange& range : ranges) {
        if (range.offset < cursor) {
            return std::unexpected(invalid_arg("system-one label ranges must not overlap"));
        }
        if (range.offset > cursor) {
            return std::unexpected(invalid_arg(
                "system-one label ranges must cover the flattened label-token array exactly"));
        }
        cursor += range.count;
    }
    if (cursor != label_token_ids.size()) {
        return std::unexpected(invalid_arg(
            "system-one label ranges must cover the flattened label-token array exactly"));
    }

    std::vector<std::uint8_t> active_canvas_positions(canvas_token_count, 0);
    for (const SystemOneSlot& slot : slots) {
        auto& seen = active_canvas_positions[std::size_t{slot.canvas_position}];
        if (seen != 0) {
            return std::unexpected(invalid_arg("system-one canvas positions must be unique"));
        }
        seen = 1;
    }

    std::vector<SystemOneSlot> owned_slots(slots.begin(), slots.end());
    return SystemOneReadPlan{
        std::move(active_canvas_positions),
        std::move(owned_slots),
        label_token_ids.size(),
    };
}

std::expected<void, SystemOneFailure>
score_system_one_slot_logits(std::span<const float> logits, std::span<const Token> slot_labels,
                             std::span<float> out_probabilities) noexcept {
    if (logits.empty() || slot_labels.empty()) {
        return std::unexpected(
            failure_noexcept(SystemOneErrorCode::InvalidArgument,
                             "system-one slot logits and label tokens must not be empty"));
    }
    if (out_probabilities.size() < slot_labels.size()) {
        return std::unexpected(
            failure_noexcept(SystemOneErrorCode::BufferTooSmall,
                             "system-one probability output buffer is too small"));
    }
    const bool all_labels_in_range = std::ranges::all_of(
        slot_labels, [&](Token token) noexcept { return token_in_logits(token, logits.size()); });
    if (!all_labels_in_range) {
        return std::unexpected(
            failure_noexcept(SystemOneErrorCode::InvalidArgument,
                             "system-one label token is outside the model vocabulary"));
    }

    constexpr MaxScan kInitialScan;
    const MaxScan scan = std::ranges::fold_left(
        slot_labels, kInitialScan, [logits](MaxScan state, Token token) noexcept {
            const float logit = logits[token_index(token)];
            return MaxScan{
                .maximum = std::max(state.maximum, logit),
                .has_nan = state.has_nan || std::isnan(logit),
            };
        });
    if (scan.has_nan || !std::isfinite(scan.maximum)) {
        return std::unexpected(
            failure_noexcept(SystemOneErrorCode::RuntimeError,
                             "DiffusionGemma returned a non-finite label distribution"));
    }

    const auto max_d = static_cast<double>(scan.maximum);
    const double denominator = std::ranges::fold_left(
        slot_labels, 0.0, [logits, max_d](double total, Token token) noexcept {
            return total + std::exp(static_cast<double>(logits[token_index(token)]) - max_d);
        });
    if (!(denominator > 0.0) || !std::isfinite(denominator)) {
        return std::unexpected(
            failure_noexcept(SystemOneErrorCode::RuntimeError,
                             "DiffusionGemma returned a non-finite label distribution"));
    }

    std::ranges::transform(
        slot_labels, out_probabilities.begin(), [logits, max_d, denominator](Token token) noexcept {
            const double weight = std::exp(static_cast<double>(logits[token_index(token)]) - max_d);
            return static_cast<float>(weight / denominator);
        });
    return {};
}

} // namespace skippy
