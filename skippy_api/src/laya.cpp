#include "laya.h"
#include "range_collect.h"
#include "skippy/narrow.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <iterator>
#include <ranges>
#include <span>
#include <string>
#include <utility>
#include <vector>

namespace skippy {
namespace {

struct LayaReadInputs {
    std::span<const std::int32_t> tokens;
    std::span<const std::int32_t> marker_positions;
};

struct PassRange {
    std::size_t first = 0;
    std::size_t count = 0;
    std::size_t token_count = 0;
};

[[nodiscard]] LayaFailure invalid_arg(std::string message) {
    return LayaFailure{.code = LayaErrorCode::InvalidArgument, .message = std::move(message)};
}

[[nodiscard]] constexpr std::int32_t to_pass_i32(std::size_t value) noexcept {
    return static_cast<std::int32_t>(value); // bounded by kLayaMaxSequenceTokens
}

[[nodiscard]] std::expected<void, LayaFailure> validate_sequence(std::size_t index,
                                                                 const LayaSequenceSpec& seq,
                                                                 std::size_t max_len,
                                                                 const LayaReadInputs& inputs) {
    if (seq.token_count == 0 || seq.token_count > max_len ||
        seq.token_offset > inputs.tokens.size() ||
        seq.token_count > inputs.tokens.size() - seq.token_offset) {
        return std::unexpected(
            invalid_arg("laya sequence " + std::to_string(index) + " has an invalid token range"));
    }
    if (!laya_question_type_from_raw(std::to_underlying(seq.qtype)).has_value()) {
        return std::unexpected(invalid_arg("laya sequence " + std::to_string(index) +
                                           " has an unknown question type"));
    }
    if (seq.marker_count == 0 || seq.marker_count > kLayaMaxMarkers ||
        seq.marker_offset > inputs.marker_positions.size() ||
        seq.marker_count > inputs.marker_positions.size() - seq.marker_offset) {
        return std::unexpected(
            invalid_arg("laya sequence " + std::to_string(index) + " has an invalid marker range"));
    }
    const auto seq_markers = inputs.marker_positions.subspan(seq.marker_offset, seq.marker_count);
    const bool all_markers_in_range = std::ranges::all_of(seq_markers, [&](std::int32_t position) {
        return position >= 0 && std::cmp_less(position, seq.token_count);
    });
    if (!all_markers_in_range) {
        return std::unexpected(invalid_arg("laya sequence " + std::to_string(index) +
                                           " has a marker outside its tokens"));
    }
    return {};
}

[[nodiscard]] std::vector<PassRange> group_passes(std::span<const LayaSequenceSpec> sequences,
                                                  std::size_t pass_budget) {
    std::vector<PassRange> ranges;
    std::ranges::for_each(std::views::iota(std::size_t{0}, sequences.size()), [&](std::size_t idx) {
        const std::size_t len = sequences[idx].token_count;
        if (!ranges.empty() && len <= pass_budget - ranges.back().token_count) {
            ++ranges.back().count;
            ranges.back().token_count += len;
        } else {
            ranges.push_back(PassRange{.first = idx, .count = 1, .token_count = len});
        }
    });
    return ranges;
}

[[nodiscard]] LayaPackedPass pack_pass(const PassRange& range, const LayaReadInputs& inputs,
                                       std::span<const LayaSequenceSpec> sequences) {
    LayaPackedPass pass;
    pass.first_sequence = range.first;
    pass.sequence_count = range.count;
    pass.tokens.reserve(range.token_count);
    pass.positions.reserve(range.token_count);
    pass.seq_id.reserve(range.token_count);
    pass.qtype.reserve(range.token_count);
    pass.marker_pos.assign(kLayaMaxMarkers * range.count, 0);
    pass.marker_mask.assign(kLayaMaxMarkers * range.count, 0);
    pass.seq_start.resize(range.count);

    std::ranges::for_each(std::views::iota(std::size_t{0}, range.count), [&](std::size_t s) {
        const LayaSequenceSpec& seq = sequences[range.first + s];
        const std::int32_t start = to_pass_i32(pass.tokens.size());
        pass.seq_start[s] = start;

        const auto seq_tokens = inputs.tokens.subspan(seq.token_offset, seq.token_count);
        pass.tokens.insert(pass.tokens.end(), seq_tokens.begin(), seq_tokens.end());

        std::ranges::transform(std::views::iota(std::size_t{0}, seq.token_count),
                               std::back_inserter(pass.positions), to_pass_i32);

        pass.seq_id.insert(pass.seq_id.end(), seq.token_count, to_pass_i32(s));
        pass.qtype.insert(pass.qtype.end(), seq.token_count, std::to_underlying(seq.qtype));

        const auto seq_markers =
            inputs.marker_positions.subspan(seq.marker_offset, seq.marker_count);
        std::ranges::for_each(std::views::iota(std::size_t{0}, seq.marker_count),
                              [&](std::size_t m) {
                                  const std::size_t slot = m + (kLayaMaxMarkers * s);
                                  pass.marker_pos[slot] = start + seq_markers[m];
                                  pass.marker_mask[slot] = 1;
                              });
    });
    return pass;
}

} // namespace

std::expected<LayaSequenceBudget, LayaFailure>
// NOLINTNEXTLINE(bugprone-easily-swappable-parameters): bounded value's single factory validates all three dimensions together
LayaSequenceBudget::make(std::int32_t raw_max_len, std::int32_t raw_head_max_len,
                         std::int32_t raw_action_classes) {
    const std::int32_t max_len = raw_max_len > 0 ? raw_max_len : kLayaDefaultMaxLen;
    const std::int32_t head_max_len =
        raw_head_max_len > 0 ? raw_head_max_len : kLayaDefaultHeadMaxLen;
    if (max_len > kLayaMaxSequenceTokens) {
        return std::unexpected(LayaFailure{
            .code = LayaErrorCode::ModelError,
            .message = "laya.max_len " + std::to_string(max_len) + " exceeds the supported " +
                       std::to_string(kLayaMaxSequenceTokens) + " tokens",
        });
    }
    if (head_max_len > max_len) {
        return std::unexpected(LayaFailure{
            .code = LayaErrorCode::ModelError,
            .message = "laya.head_max_len " + std::to_string(head_max_len) +
                       " exceeds laya.max_len " + std::to_string(max_len),
        });
    }
    if (raw_action_classes <= 0) {
        return std::unexpected(LayaFailure{
            .code = LayaErrorCode::ModelError,
            .message = "laya model declares no action classes",
        });
    }
    return LayaSequenceBudget{max_len, head_max_len, raw_action_classes};
}

std::optional<std::string_view>
laya_validate_c_encode_batch(const LayaEncodeBounds& bounds, const laya_batch& batch,
                             bool has_out_logits, std::size_t logits_cap, bool has_out_act_logits,
                             std::size_t act_logits_cap) noexcept {
    if (bounds.n_vocab <= 0 || bounds.n_qtype <= 0 || bounds.n_act <= 0 || bounds.max_len <= 0 ||
        bounds.max_len > kLayaMaxModelLenCap) {
        return "invalid laya model hyperparameters";
    }
    if (batch.n_tokens <= 0) {
        return "laya batch.n_tokens must be positive";
    }
    if (batch.n_tokens > bounds.max_len) {
        return "laya batch.n_tokens exceeds model max_len";
    }
    if (batch.n_seqs <= 0) {
        return "laya batch.n_seqs must be positive";
    }

    struct NullFieldCheck {
        bool is_null = false;
        std::string_view error;
    };
    const auto ptr_checks = std::to_array<NullFieldCheck>({
        {.is_null = batch.tokens == nullptr, .error = "laya batch.tokens must not be null"},
        {.is_null = batch.positions == nullptr, .error = "laya batch.positions must not be null"},
        {.is_null = batch.seq_id == nullptr, .error = "laya batch.seq_id must not be null"},
        {.is_null = batch.qtype == nullptr, .error = "laya batch.qtype must not be null"},
        {.is_null = batch.marker_pos == nullptr, .error = "laya batch.marker_pos must not be null"},
        {
            .is_null = batch.marker_mask == nullptr,
            .error = "laya batch.marker_mask must not be null",
        },
        {.is_null = batch.seq_start == nullptr, .error = "laya batch.seq_start must not be null"},
    });
    for (const auto& check : ptr_checks) {
        if (check.is_null) {
            return check.error;
        }
    }

    const auto n_seqs =
        static_cast<std::size_t>(batch.n_seqs); // bounded by validated batch.n_seqs > 0
    const auto n_act =
        static_cast<std::size_t>(bounds.n_act); // bounded by validated bounds.n_act > 0
    if (!has_out_logits) {
        return "laya out_logits must not be null";
    }
    if (n_act > 0 && !has_out_act_logits) {
        return "laya out_act_logits must not be null";
    }
    if (logits_cap / LAYA_MAX_MARKERS < n_seqs || (n_act > 0 && act_logits_cap / n_act < n_seqs)) {
        return "laya output buffers are too small";
    }
    return std::nullopt;
}

std::optional<std::string_view>
laya_validate_encode_batch_payloads(const LayaEncodeBounds& bounds,
                                    const laya_batch& batch) noexcept {
    const auto n_tokens =
        static_cast<std::size_t>(batch.n_tokens); // bounded by validated batch.n_tokens > 0
    const auto n_seqs =
        static_cast<std::size_t>(batch.n_seqs); // bounded by validated batch.n_seqs > 0
    const auto total_markers =
        skippy::checked_mul(static_cast<std::size_t>(LAYA_MAX_MARKERS), n_seqs);
    if (!total_markers) {
        return "laya marker buffer size overflow";
    }

    const auto out_of_range = [](std::span<const std::int32_t> values,
                                 std::int32_t upper) noexcept {
        return std::ranges::any_of(
            values, [upper](std::int32_t value) noexcept { return value < 0 || value >= upper; });
    };

    struct BoundCheck {
        std::span<const std::int32_t> values;
        std::int32_t upper;
        std::string_view error;
    };
    const auto checks = std::to_array<BoundCheck>({
        {
            .values = std::span{batch.tokens, n_tokens},
            .upper = bounds.n_vocab,
            .error = "laya batch.tokens contains out-of-range token id",
        },
        {
            .values = std::span{batch.positions, n_tokens},
            .upper = bounds.max_len,
            .error = "laya batch.positions contains out-of-range position",
        },
        {
            .values = std::span{batch.seq_id, n_tokens},
            .upper = batch.n_seqs,
            .error = "laya batch.seq_id contains out-of-range sequence id",
        },
        {
            .values = std::span{batch.qtype, n_tokens},
            .upper = bounds.n_qtype,
            .error = "laya batch.qtype contains out-of-range qtype id",
        },
        {
            .values = std::span{batch.marker_pos, *total_markers},
            .upper = batch.n_tokens,
            .error = "laya batch.marker_pos contains out-of-range token index",
        },
        {
            .values = std::span{batch.marker_mask, *total_markers},
            .upper = 2,
            .error = "laya batch.marker_mask entries must be 0 or 1",
        },
        {
            .values = std::span{batch.seq_start, n_seqs},
            .upper = batch.n_tokens,
            .error = "laya batch.seq_start contains out-of-range token index",
        },
    });
    for (const auto& check : checks) {
        if (out_of_range(check.values, check.upper)) {
            return check.error;
        }
    }
    return std::nullopt;
}

std::expected<std::vector<LayaPackedPass>, LayaFailure>
laya_plan_read_passes(const LayaSequenceBudget& budget, std::span<const std::int32_t> tokens,
                      std::span<const std::int32_t> marker_positions,
                      std::span<const LayaSequenceSpec> sequences) {
    if (sequences.empty()) {
        return std::unexpected(invalid_arg("laya sequences must not be empty"));
    }
    const auto max_len = static_cast<std::size_t>(budget.max_len()); // bounded by make() > 0
    const LayaReadInputs inputs{.tokens = tokens, .marker_positions = marker_positions};
    for (const std::size_t index : std::views::iota(std::size_t{0}, sequences.size())) {
        if (auto valid = validate_sequence(index, sequences[index], max_len, inputs); !valid) {
            return std::unexpected(std::move(valid).error());
        }
    }

    return skippy::to_vector(group_passes(sequences, max_len) |
                             std::views::transform([&](const PassRange& range) {
                                 return pack_pass(range, inputs, sequences);
                             }));
}

} // namespace skippy
