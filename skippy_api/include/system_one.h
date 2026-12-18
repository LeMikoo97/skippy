#ifndef SKIPPY_API_SYSTEM_ONE_H
#define SKIPPY_API_SYSTEM_ONE_H

// System One slot validation and label softmax, the llama-free half:
// validated read plans (`SystemOneReadPlan`) and numerically stable
// per-slot label softmax (`score_system_one_slot_logits`). Running a
// DiffusionGemma canvas pass needs the native half.
//
// Ownership: `SystemOneErrorCode` and `SystemOneSlot` are values.
// `SystemOneFailure` owns its error message string. `SystemOneReadPlan` is a
// move-only owner of its active canvas position mask and validated slot table;
// `active_canvas_positions()` and `slots()` return views into that storage,
// valid for as long as the plan lives.
//
// Threading: `SystemOneReadPlan` is *immutable after construction*.
//
// Nothing here depends on llama.cpp.

#include "skippy/poison.h"
#include "types.h"

#include <cstddef>
#include <cstdint>
#include <expected>
#include <span>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

namespace skippy {

/// Why a System One call failed, ordered by where in a call it is detected.
enum class SystemOneErrorCode : std::uint8_t {
    InvalidArgument,
    Unsupported,
    ModelError,
    RuntimeError,
    BufferTooSmall,
};

/// A failure and the text that explains it.
struct SystemOneFailure {
    SystemOneErrorCode code = SystemOneErrorCode::InvalidArgument;
    std::string message;
};

/// One candidate-label slot on a DiffusionGemma canvas.
struct SystemOneSlot {
    std::uint32_t canvas_position = 0;
    std::size_t label_token_offset = 0;
    std::size_t label_token_count = 0;
};

/// Validated layout of a System One read across canvas slots and label tokens.
/// Only `make()` can construct one, guaranteeing unique in-bounds canvas
/// positions, a complete non-overlapping partition of `label_token_ids`, and
/// every label token within `[0, n_vocab)`.
class SystemOneReadPlan {
public:
    [[nodiscard]] static std::expected<SystemOneReadPlan, SystemOneFailure>
    make(std::size_t canvas_token_count, std::span<const Token> label_token_ids,
         std::span<const SystemOneSlot> slots, std::int32_t n_vocab);

    SystemOneReadPlan(const SystemOneReadPlan&) = delete;
    SystemOneReadPlan& operator=(const SystemOneReadPlan&) = delete;
    SystemOneReadPlan(SystemOneReadPlan&& other) noexcept
        : active_canvas_positions_(std::move(other.active_canvas_positions_)),
          slots_(std::move(other.slots_)),
          label_count_(std::exchange(other.label_count_, std::size_t{0})) {}
    SystemOneReadPlan& operator=(SystemOneReadPlan&& other) noexcept {
        if (this == &other) return *this;
        active_canvas_positions_ = std::move(other.active_canvas_positions_);
        slots_ = std::move(other.slots_);
        label_count_ = std::exchange(other.label_count_, std::size_t{0});
        return *this;
    }
    ~SystemOneReadPlan() = default;

    /// View into `active_canvas_positions_`.
    [[nodiscard]] std::span<const std::uint8_t> active_canvas_positions() const& noexcept {
        return active_canvas_positions_;
    }
    [[nodiscard]] std::span<const std::uint8_t> active_canvas_positions() const&& SKIPPY_DELETE(
        "a temporary cannot hand out the active canvas positions it borrows; name the plan first");

    /// View into `slots_`.
    [[nodiscard]] std::span<const SystemOneSlot> slots() const& noexcept { return slots_; }
    [[nodiscard]] std::span<const SystemOneSlot> slots() const&& SKIPPY_DELETE(
        "a temporary cannot hand out the slots it borrows; name the plan first");

    [[nodiscard]] bool is_active_position(std::size_t pos) const noexcept {
        return pos < active_canvas_positions_.size() && active_canvas_positions_[pos] != 0;
    }

    [[nodiscard]] std::size_t label_count() const noexcept { return label_count_; }

private:
    SystemOneReadPlan(std::vector<std::uint8_t> active_canvas_positions,
                      std::vector<SystemOneSlot> slots, std::size_t label_count) noexcept
        : active_canvas_positions_(std::move(active_canvas_positions)), slots_(std::move(slots)),
          label_count_(label_count) {}

    std::vector<std::uint8_t> active_canvas_positions_;
    std::vector<SystemOneSlot> slots_;
    std::size_t label_count_ = 0;
};

static_assert(!std::is_default_constructible_v<SystemOneReadPlan>);

/// Computes numerically stable softmax probabilities over `slot_labels` from
/// `logits` and writes `slot_labels.size()` normalized floats into
/// `out_probabilities`. On failure `out_probabilities` is left untouched.
[[nodiscard]] std::expected<void, SystemOneFailure>
score_system_one_slot_logits(std::span<const float> logits, std::span<const Token> slot_labels,
                             std::span<float> out_probabilities) noexcept;

} // namespace skippy

#endif // SKIPPY_API_SYSTEM_ONE_H
