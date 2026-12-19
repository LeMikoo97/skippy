#pragma once

// Llama-backed Laya decision model: opens a standalone Laya GGUF via the
// standalone ggml laya_c C ABI (include/laya_c.h), warms and reports memory,
// tokenises with the bundled mmBERT Metaspace+BPE vocabulary, and evaluates
// packed decision reads.
//
// Ownership: `LayaModel` is a move-only single owner of its `laya_model`
// (`laya_c_model_free`) and `laya_context` (`laya_c_free`); `context_` is
// declared after `model_` so it is destroyed first.
//
// Threading: *not thread-affine; serialise calls*. `LayaModel` carries no
// `std::mutex`; callers sharing one model across threads serialise access
// externally.

#include "../laya.h"
#include "skippy/poison.h"

#include <cstddef>
#include <cstdint>
#include <expected>
#include <filesystem>
#include <memory>
#include <span>
#include <string_view>
#include <type_traits>
#include <vector>

struct laya_context;
struct laya_model;

namespace skippy::llama {

struct LayaModelDeleter {
    // NOLINTNEXTLINE(skippy-no-raw-pointer): std::unique_ptr hands its deleter the pointer it owns
    void operator()(laya_model* model) const noexcept;
};

struct LayaContextDeleter {
    // NOLINTNEXTLINE(skippy-no-raw-pointer): std::unique_ptr hands its deleter the pointer it owns
    void operator()(laya_context* ctx) const noexcept;
};

using LayaModelPtr = std::unique_ptr<laya_model, LayaModelDeleter>;
using LayaContextPtr = std::unique_ptr<laya_context, LayaContextDeleter>;

/// Row-major logits returned by `LayaModel::read`.
struct LayaReadResult {
    /// `sequence_count * kLayaMaxMarkers` scorer logits (unused markers are 0.0f).
    std::vector<float> logits;
    /// `sequence_count * info().budget.action_classes()` action-head logits.
    std::vector<float> act_logits;
};

class LayaModel {
public:
    [[nodiscard]] static std::expected<LayaModel, LayaFailure>
    open(const std::filesystem::path& path, std::int32_t n_threads, std::string_view device);

    LayaModel(const LayaModel&) = delete;
    LayaModel& operator=(const LayaModel&) = delete;
    LayaModel(LayaModel&&) noexcept;
    LayaModel& operator=(LayaModel&&) noexcept;
    ~LayaModel();

    [[nodiscard]] const LayaModelInfo& info() const& noexcept { return info_; }
    [[nodiscard]] const LayaModelInfo&
    info() const&& SKIPPY_DELETE("LayaModelInfo borrows LayaModel; keep the model alive");

    [[nodiscard]] std::expected<LayaMemoryInfo, LayaFailure> memory();

    [[nodiscard]] std::expected<std::vector<std::int32_t>, LayaFailure>
    tokenize(std::string_view text) const;

    [[nodiscard]] std::expected<LayaReadResult, LayaFailure>
    read(std::span<const std::int32_t> tokens, std::span<const std::int32_t> marker_positions,
         std::span<const LayaSequenceSpec> sequences);

private:
    LayaModel(LayaModelPtr model, LayaContextPtr context, LayaModelInfo info) noexcept;

    // Declaration order pins destruction order: `context_` before `model_`.
    LayaModelPtr model_;
    LayaContextPtr context_;
    LayaModelInfo info_;
    bool warmed_up_ = false;
};

static_assert(!std::is_copy_constructible_v<LayaModel>);
static_assert(!std::is_copy_assignable_v<LayaModel>);
static_assert(std::is_nothrow_move_constructible_v<LayaModel>);
static_assert(std::is_nothrow_move_assignable_v<LayaModel>);
static_assert(std::is_nothrow_destructible_v<LayaModel>);

} // namespace skippy::llama
