#ifndef SKIPPY_API_LAYA_H
#define SKIPPY_API_LAYA_H

// Laya decision reads, the llama-free half: bounded sequence budgets, model
// and memory descriptors, question types, and the pure greedy pass packer.
// Opening a model, tokenising text and running a forward pass need the native
// half.
//
// Ownership: `LayaFailure`, `LayaSequenceBudget`, `LayaModelInfo`,
// `LayaMemoryInfo`, `LayaSequenceSpec` and `LayaPackedPass` are values. None
// holds a handle; each owns the strings and vectors it is made of, and
// cleanup is ordinary destruction.
//
// Nothing here depends on llama.cpp.

#include "laya_c.h"
#include "types.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>
#include <vector>

namespace skippy {

inline constexpr std::size_t kLayaQuestionTypeCount = 3;
inline constexpr std::size_t kLayaMaxMarkers = 16;
inline constexpr std::int32_t kLayaMaxSequenceTokens = 4096;
inline constexpr std::int32_t kLayaMaxModelLenCap = 32768;
inline constexpr std::int32_t kLayaDefaultMaxLen = 1024;
inline constexpr std::int32_t kLayaDefaultHeadMaxLen = 256;

/// Question types, in the order the Laya decision head was trained with.
enum class LayaQuestionType : std::int32_t {
    Choice = 0,
    Score = 1,
    Noul = 2,
};

[[nodiscard]] constexpr std::optional<LayaQuestionType>
laya_question_type_from_raw(std::int32_t raw) noexcept {
    switch (raw) {
    case std::to_underlying(LayaQuestionType::Choice): return LayaQuestionType::Choice;
    case std::to_underlying(LayaQuestionType::Score): return LayaQuestionType::Score;
    case std::to_underlying(LayaQuestionType::Noul): return LayaQuestionType::Noul;
    default: return std::nullopt;
    }
}

/// Why a Laya call failed, ordered by where in a call it is detected.
enum class LayaErrorCode : std::uint8_t {
    InvalidArgument,
    ModelError,
    RuntimeError,
    Unsupported,
};

/// A failure and the text that explains it.
struct LayaFailure {
    LayaErrorCode code;
    std::string message;
};

/// Validated sequence and head budgets of a Laya model. Only `make()` can
/// construct one, guaranteeing `1 <= head_max_len() <= max_len() <=
/// kLayaMaxSequenceTokens` and `action_classes() > 0`.
class LayaSequenceBudget {
public:
    [[nodiscard]] static std::expected<LayaSequenceBudget, LayaFailure>
    make(std::int32_t raw_max_len, std::int32_t raw_head_max_len, std::int32_t raw_action_classes);

    [[nodiscard]] constexpr std::int32_t max_len() const noexcept { return max_len_; }
    [[nodiscard]] constexpr std::int32_t head_max_len() const noexcept { return head_max_len_; }
    [[nodiscard]] constexpr std::int32_t action_classes() const noexcept { return action_classes_; }

private:
    // NOLINTNEXTLINE(bugprone-easily-swappable-parameters): private constructor called solely by make() after validating all three bounds
    constexpr LayaSequenceBudget(std::int32_t max_len, std::int32_t head_max_len,
                                 std::int32_t action_classes) noexcept
        : max_len_(max_len), head_max_len_(head_max_len), action_classes_(action_classes) {}

    std::int32_t max_len_;
    std::int32_t head_max_len_;
    std::int32_t action_classes_;
};

static_assert(!std::is_default_constructible_v<LayaSequenceBudget>);
static_assert(!std::is_constructible_v<LayaSequenceBudget, int, int, int>);
static_assert(std::is_trivially_copyable_v<LayaSequenceBudget>);

/// Sequence budgets, special tokens, dimensions and temperatures of an opened Laya model.
struct LayaModelInfo {
    LayaSequenceBudget budget;
    std::int32_t max_markers = 0;
    Token cls_token_id{};
    Token sep_token_id{};
    Token mask_token_id{};
    std::int32_t embedding_size = 0;
    std::int32_t layer_count = 0;
    std::int64_t parameter_count = 0;
    std::array<float, kLayaQuestionTypeCount> temperature{};
};

/// Measured memory of an opened Laya model at its largest read.
struct LayaMemoryInfo {
    std::uint64_t weights_bytes = 0;
    std::uint64_t compute_bytes = 0;
    std::uint64_t host_scratch_bytes = 0;
    bool on_accelerator = false;

    /// Two dense `f32 [max_len, max_len]` attention masks built on the host per pass.
    [[nodiscard]] static constexpr std::uint64_t
    host_scratch_bytes_for(std::size_t max_len) noexcept {
        const auto len = static_cast<std::uint64_t>(max_len);
        return std::uint64_t{2} * len * len * static_cast<std::uint64_t>(sizeof(float));
    }
};

/// One question sequence inside a packed read request.
struct LayaSequenceSpec {
    std::size_t token_offset = 0;
    std::size_t token_count = 0;
    LayaQuestionType qtype = LayaQuestionType::Choice;
    std::size_t marker_offset = 0;
    std::size_t marker_count = 0;
};

/// One packed forward pass of consecutive sequences fitting within `budget.max_len()`.
struct LayaPackedPass {
    std::size_t first_sequence = 0;
    std::size_t sequence_count = 0;
    std::vector<std::int32_t> tokens;
    std::vector<std::int32_t> positions;
    std::vector<std::int32_t> seq_id;
    std::vector<std::int32_t> qtype;
    std::vector<std::int32_t> marker_pos;
    std::vector<std::int32_t> marker_mask;
    std::vector<std::int32_t> seq_start;
};

/// Pure model hyperparameter bounds required to validate a C-ABI encode batch.
struct LayaEncodeBounds {
    std::int32_t n_vocab = 0;
    std::int32_t n_qtype = 0;
    std::int32_t n_act = 0;
    std::int32_t max_len = 0;
};

/// Validates C-ABI batch dimensions, interior buffer pointers, and output
/// buffer capacities without touching ggml or llama.cpp.
[[nodiscard]] std::optional<std::string_view>
laya_validate_c_encode_batch(const LayaEncodeBounds& bounds, const laya_batch& batch,
                             bool has_out_logits, std::size_t logits_cap, bool has_out_act_logits,
                             std::size_t act_logits_cap) noexcept;

/// Validates all token, position, sequence, question-type, and marker payload
/// indices in a C-ABI `laya_batch` against `bounds`.
[[nodiscard]] std::optional<std::string_view>
laya_validate_encode_batch_payloads(const LayaEncodeBounds& bounds,
                                    const laya_batch& batch) noexcept;

/// Validates all sequences and greedily packs consecutive sequences into passes
/// of at most `budget.max_len()` tokens.
[[nodiscard]] std::expected<std::vector<LayaPackedPass>, LayaFailure>
laya_plan_read_passes(const LayaSequenceBudget& budget, std::span<const std::int32_t> tokens,
                      std::span<const std::int32_t> marker_positions,
                      std::span<const LayaSequenceSpec> sequences);

} // namespace skippy

#endif // SKIPPY_API_LAYA_H
