#ifndef SKIPPY_API_CLEF_H
#define SKIPPY_API_CLEF_H

// Clef decision reads, the llama-free half: the decision order of a prompt
// token, the failure a call reports, the facts a read needs about its model,
// and the prompt planner's pure steps. A Clef model scores every option of
// every question of a request in one forward pass: the request is rendered
// through the model's `systemone` template, the prompt is split on the
// separator, and every piece carries the order the head reads it with.
// Opening the model, tokenizing the pieces and the read itself need the
// native half.
//
// Ownership: `ClefFailure`, `ClefMetadataEntry`, `ClefModelInfo`, `ClefPiece`
// and `ClefPlan` are values. None holds a handle; each owns the strings and
// vectors it is made of, and cleanup is ordinary destruction. `ClefFailure`
// is a value whose detail travels with its code.
//
// Nothing here depends on llama.cpp.

#include "types.h"

#include <cstddef>
#include <cstdint>
#include <expected>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace skippy {

// The marker every separator and mark below begins with. Caller text cannot
// carry it: `clef_escape_marker` rewrites it before the request is rendered.
inline constexpr std::string_view kClefMarker = "<<clef:";
inline constexpr std::string_view kClefMarkerEscaped = "<<clef ";

// What the template writes into the rendered prompt: between the pieces, at
// the start of a question's piece, and at the start of an option's piece.
inline constexpr std::string_view kClefSep = "<<clef:sep>>";
inline constexpr std::string_view kClefMarkQuestion = "<<clef:question>>";
inline constexpr std::string_view kClefMarkOption = "<<clef:option>>";

// Decision order of a prompt token, as the head reads it. The values are the
// native `skippy_clef_order`; the backend converts at its boundary.
enum class ClefOrder : std::int32_t {
    None = 0,           // a piece that is neither a question's nor an option's
    QuestionNoul = 1,   // a question of type "noul"
    QuestionChoice = 2, // a question of type "choice"
    QuestionScore = 3,  // a question of type "score"
    Option = 4,         // an option of the question before it
};

// Why a Clef call failed, ordered by where in a call it is detected.
enum class ClefErrorCode : std::uint8_t {
    InvalidArgument, // the request, a question or its options
    ModelError,      // the file is not a model a Clef read can open
    ContextOverflow, // the prompt exceeds the context one read may span
    RuntimeError,    // the prompt does not match the request, or a native call failed
};

// A failure and the text that explains it. The detail travels in the value,
// from the code that saw the failure to the caller that reports it.
struct ClefFailure {
    ClefErrorCode code;
    std::string detail;
};

// One `<arch>.decision.*` GGUF metadata entry. The key is the suffix after
// `<arch>.decision.`, such as `temperature.choice.3_5`.
struct ClefMetadataEntry {
    std::string key;
    std::string value;
};

// Sizes and decision metadata of an opened Clef model.
struct ClefModelInfo {
    // Tokens one read may span: the smallest of the context, the batch and
    // the micro-batch.
    std::uint32_t context_tokens = 0;
    std::uint32_t embedding_size = 0;
    std::uint32_t layer_count = 0;
    std::uint32_t vocab_size = 0;
    std::uint64_t parameter_count = 0;
    // Weight bytes as loaded.
    std::uint64_t model_bytes = 0;
    // `<arch>.decision.type`; "clef" for a decision model.
    std::string decision_type;
    // The `<arch>.decision.*` entries, in GGUF order.
    std::vector<ClefMetadataEntry> decision_metadata;
};

// One piece of a rendered prompt, between separators, with its mark stripped
// and the order its tokens carry.
struct ClefPiece {
    std::string text;
    ClefOrder order;
};

// The token plan of one request: every token with its decision order, and
// the number of options the head scores.
struct ClefPlan {
    std::vector<Token> tokens;
    std::vector<ClefOrder> orders;
    std::size_t option_count = 0;
};

// Returns `input` with every `kClefMarker` rewritten to `kClefMarkerEscaped`,
// left to right without overlaps, so caller text cannot forge a separator or
// a mark.
[[nodiscard]] std::string clef_escape_marker(std::string_view input);

// The decision order of a question type: "noul", "choice" or "score". Any
// other name is an InvalidArgument.
[[nodiscard]] std::expected<ClefOrder, ClefFailure>
clef_parse_question_order(std::string_view type_name);

// Splits `rendered` on `kClefSep` and gives every piece its decision order,
// with the mark stripped. A piece that begins with `kClefMarkQuestion` takes
// the next entry of `question_orders`, in prompt order; one that begins with
// `kClefMarkOption` is an option; any other piece is `ClefOrder::None`. A
// prompt with a question past `question_orders`, with a requested question or
// an option count it does not carry, is a RuntimeError.
[[nodiscard]] std::expected<std::vector<ClefPiece>, ClefFailure>
clef_split_rendered_prompt(std::string_view rendered, std::span<const ClefOrder> question_orders,
                           std::size_t expected_options);

} // namespace skippy

#endif // SKIPPY_API_CLEF_H
