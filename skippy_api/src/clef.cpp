#include "clef.h"
#include "range_collect.h"

#include <algorithm>
#include <cstddef>
#include <expected>
#include <ranges>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace skippy {
namespace {

// Which mark a piece of the rendered prompt begins with.
enum class PieceMark { None, Question, Option };

// One piece between separators: its text with the mark stripped, and the mark
// it carried. Borrows `rendered`; it becomes an owned `ClefPiece` below.
struct Segment {
    std::string_view text;
    PieceMark mark;
};

[[nodiscard]] ClefFailure unexpected_layout() {
    return ClefFailure{
        .code = ClefErrorCode::RuntimeError,
        .detail = "unexpected layout of the decision prompt",
    };
}

// The pieces between separators, cut as the native `split_on` cuts them: every
// separator ends a piece, so a leading, adjacent or trailing one leaves an
// empty piece, and an empty prompt is one empty piece. `views::split` yields
// nothing for an empty prompt, hence the first arm.
[[nodiscard]] std::vector<std::string_view> split_pieces(std::string_view rendered) {
    if (rendered.empty()) return {std::string_view{}};
    return skippy::to_vector(std::views::split(rendered, kClefSep) |
                             std::views::transform([](const auto& piece) {
                                 return std::string_view{piece.begin(), piece.end()};
                             }));
}

[[nodiscard]] Segment strip_mark(std::string_view piece) {
    if (piece.starts_with(kClefMarkQuestion)) {
        return Segment{.text = piece.substr(kClefMarkQuestion.size()), .mark = PieceMark::Question};
    }
    if (piece.starts_with(kClefMarkOption)) {
        return Segment{.text = piece.substr(kClefMarkOption.size()), .mark = PieceMark::Option};
    }
    return Segment{.text = piece, .mark = PieceMark::None};
}

// The order a segment's tokens carry. `i_question` is the next entry of
// `question_orders` a question takes.
[[nodiscard]] ClefOrder order_of(const Segment& segment, std::span<const ClefOrder> question_orders,
                                 std::size_t& i_question) {
    if (segment.mark == PieceMark::Option) return ClefOrder::Option;
    // Bounded by: the pieces hold exactly question_orders.size() questions, checked before.
    if (segment.mark == PieceMark::Question) return question_orders[i_question++];
    return ClefOrder::None;
}

} // namespace

std::string clef_escape_marker(std::string_view input) {
    return skippy::to_string(input | std::views::split(kClefMarker) |
                             std::views::join_with(kClefMarkerEscaped));
}

std::expected<ClefOrder, ClefFailure> clef_parse_question_order(std::string_view type_name) {
    if (type_name == "noul") return ClefOrder::QuestionNoul;
    if (type_name == "choice") return ClefOrder::QuestionChoice;
    if (type_name == "score") return ClefOrder::QuestionScore;
    return std::unexpected(ClefFailure{
        .code = ClefErrorCode::InvalidArgument,
        .detail = "clef question type must be noul, choice or score",
    });
}

std::expected<std::vector<ClefPiece>, ClefFailure>
clef_split_rendered_prompt(std::string_view rendered, std::span<const ClefOrder> question_orders,
                           std::size_t expected_options) {
    const std::vector<Segment> segments =
        skippy::to_vector(split_pieces(rendered) | std::views::transform(strip_mark));

    // The marks must account for the whole request: every requested order is
    // taken by one question, which also bounds order_of's reads, and the
    // options number exactly what was asked for.
    const bool questions_accounted = std::cmp_equal(
        std::ranges::count(segments, PieceMark::Question, &Segment::mark), question_orders.size());
    const bool options_accounted = std::cmp_equal(
        std::ranges::count(segments, PieceMark::Option, &Segment::mark), expected_options);
    if (!questions_accounted || !options_accounted) return std::unexpected(unexpected_layout());

    std::size_t i_question = 0;
    return skippy::to_vector(segments | std::views::transform([&](const Segment& segment) {
                                 return ClefPiece{
                                     .text = std::string{segment.text},
                                     .order = order_of(segment, question_orders, i_question),
                                 };
                             }));
}

} // namespace skippy
