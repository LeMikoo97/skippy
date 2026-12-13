#pragma once

// Llama-backed Clef decision model: loads a Clef GGUF and compiles its
// `"systemone"` Jinja template once at open, plans token sequences and
// per-token decision orders, and evaluates joint decision reads in one batch.
//
// Ownership: `ClefModel` is a move-only single owner of its `llama_model`,
// `llama_context`, and compiled Jinja template (`context_` is declared after
// `model_` so it is destroyed first).
//
// Threading: `info()` and `plan()` only read immutable model/vocab/template
// state and are safe for concurrent callers on an open `ClefModel`; `read()`
// mutates the owned `llama_context` (`&`-qualified; rvalue receivers deleted)
// and is not thread-safe across concurrent callers on the same `ClefModel`
// (concurrent callers must serialise externally). No `std::mutex` lives here.

#include "../clef.h"
#include "llama-cpp.h"
#include "llama.h"
#include "skippy/poison.h"

#include <cstdint>
#include <expected>
#include <functional>
#include <memory>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace skippy::llama {

static_assert(std::to_underlying(ClefOrder::None) == LLAMA_DECISION_ORDER_NONE);
static_assert(std::to_underlying(ClefOrder::QuestionNoul) == LLAMA_DECISION_ORDER_QUESTION_NOUL);
static_assert(std::to_underlying(ClefOrder::QuestionChoice) ==
              LLAMA_DECISION_ORDER_QUESTION_CHOICE);
static_assert(std::to_underlying(ClefOrder::QuestionScore) == LLAMA_DECISION_ORDER_QUESTION_SCORE);
static_assert(std::to_underlying(ClefOrder::Option) == LLAMA_DECISION_ORDER_OPTION);

struct ClefOpenOptions {
    std::uint32_t context_tokens = 0;
    std::int32_t threads = 1;
    std::int32_t gpu_layers = -1;
};

struct CompiledClefTemplate;

struct CompiledClefTemplateDeleter {
    // NOLINTNEXTLINE(skippy-no-raw-pointer): std::unique_ptr hands its deleter the pointer it owns (TYPE-RULES.md §4)
    void operator()(CompiledClefTemplate* ptr) const noexcept;
};

using CompiledClefTemplatePtr = std::unique_ptr<CompiledClefTemplate, CompiledClefTemplateDeleter>;

class ClefModel {
public:
    [[nodiscard]] static std::expected<ClefModel, ClefFailure> open(std::string_view model_path,
                                                                    ClefOpenOptions options);

    ClefModel(const ClefModel&) = delete;
    ClefModel& operator=(const ClefModel&) = delete;
    ClefModel(ClefModel&&) noexcept;
    ClefModel& operator=(ClefModel&&) noexcept;
    ~ClefModel();

    [[nodiscard]] const ClefModelInfo& info() const& noexcept { return info_; }
    [[nodiscard]] const ClefModelInfo&
    info() const&& SKIPPY_DELETE("ClefModelInfo borrows ClefModel; keep the model alive");

    [[nodiscard]] std::expected<ClefPlan, ClefFailure> plan(std::string_view request_json) const;

    [[nodiscard]] std::expected<std::vector<float>, ClefFailure>
    read(std::string_view request_json) &;
    [[nodiscard]] std::expected<std::vector<float>, ClefFailure> read(std::string_view) &&
        SKIPPY_DELETE("read evaluates on the lvalue ClefModel; call it on a named model");

private:
    ClefModel(llama_model_ptr model, llama_context_ptr context,
              std::reference_wrapper<const llama_vocab> vocab,
              CompiledClefTemplatePtr compiled_template, ClefModelInfo info) noexcept;

    // Declaration order pins destruction order: `context_` before `model_`.
    llama_model_ptr model_;
    llama_context_ptr context_;
    std::reference_wrapper<const llama_vocab> vocab_;
    CompiledClefTemplatePtr compiled_template_;
    ClefModelInfo info_;
};

} // namespace skippy::llama
