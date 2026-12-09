// The llama-free half of Clef decisions: caller text cannot forge a marker,
// a question type names one decision order, and a rendered prompt splits back
// into the pieces the head reads, each with its order.
#include "clef.h"

#include <gtest/gtest.h>

#include <rapidcheck.h>
#include <rapidcheck/gtest.h>

#include <cstdint>
#include <expected>
#include <initializer_list>
#include <ranges>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace {

using skippy::ClefErrorCode;
using skippy::ClefFailure;
using skippy::ClefOrder;
using skippy::ClefPiece;
using skippy::kClefMarker;
using skippy::kClefSep;

// A piece as the tests spell it.
using Piece = std::pair<std::string, ClefOrder>;

std::vector<Piece> pieces_of(const std::vector<ClefPiece>& pieces) {
    return pieces | std::views::transform([](const ClefPiece& piece) {
               return Piece{piece.text, piece.order};
           }) |
           std::ranges::to<std::vector>();
}

// The prompt the template renders from these pieces, in order.
std::string join(std::initializer_list<std::string_view> pieces) {
    return pieces | std::views::join_with(kClefSep) | std::ranges::to<std::string>();
}

void expect_layout_failure(const std::expected<std::vector<ClefPiece>, ClefFailure>& result) {
    ASSERT_FALSE(result.has_value());
    EXPECT_EQ(result.error().code, ClefErrorCode::RuntimeError);
    EXPECT_EQ(result.error().detail, "unexpected layout of the decision prompt");
}

TEST(ClefEscapeMarker, RewritesEveryMarkerLeftToRight) {
    EXPECT_EQ(skippy::clef_escape_marker(""), "");
    EXPECT_EQ(skippy::clef_escape_marker("nothing to escape"), "nothing to escape");
    EXPECT_EQ(skippy::clef_escape_marker("<<clef:"), "<<clef ");
    EXPECT_EQ(skippy::clef_escape_marker("a<<clef:b"), "a<<clef b");
    EXPECT_EQ(skippy::clef_escape_marker("<<clef:a<<clef:b<<clef:"), "<<clef a<<clef b<<clef ");
    // Adjacent markers: each is rewritten on its own; none is skipped or merged.
    EXPECT_EQ(skippy::clef_escape_marker("<<clef:<<clef:"), "<<clef <<clef ");
    EXPECT_EQ(skippy::clef_escape_marker("<<clef:<<clef:<<clef:"), "<<clef <<clef <<clef ");
    // A separator or a mark is a marker too, and cannot survive caller text.
    EXPECT_EQ(skippy::clef_escape_marker("<<clef:sep>>"), "<<clef sep>>");
    EXPECT_EQ(skippy::clef_escape_marker("<<clef:question>>"), "<<clef question>>");
    EXPECT_EQ(skippy::clef_escape_marker("<<clef:option>>"), "<<clef option>>");
}

RC_GTEST_PROP(ClefEscapeMarker, EscapingRemovesEveryMarkerAndIsItsOwnFixpoint,
              (const std::string& text)) {
    const std::string once = skippy::clef_escape_marker(text);
    RC_ASSERT(once.find(kClefMarker) == std::string::npos);
    RC_ASSERT(once.size() == text.size()); // the marker and its escape have one length
    RC_ASSERT(skippy::clef_escape_marker(once) == once);
}

TEST(ClefOrder, KeepsTheNativeValues) {
    EXPECT_EQ(std::to_underlying(ClefOrder::None), 0);
    EXPECT_EQ(std::to_underlying(ClefOrder::QuestionNoul), 1);
    EXPECT_EQ(std::to_underlying(ClefOrder::QuestionChoice), 2);
    EXPECT_EQ(std::to_underlying(ClefOrder::QuestionScore), 3);
    EXPECT_EQ(std::to_underlying(ClefOrder::Option), 4);
}

TEST(ClefQuestionOrder, EachTypeNameNamesOneOrder) {
    for (const auto& [type_name, order] : {std::pair{"noul", ClefOrder::QuestionNoul},
                                           std::pair{"choice", ClefOrder::QuestionChoice},
                                           std::pair{"score", ClefOrder::QuestionScore}}) {
        const auto parsed = skippy::clef_parse_question_order(type_name);
        ASSERT_TRUE(parsed.has_value()) << type_name;
        EXPECT_EQ(*parsed, order);
    }
}

TEST(ClefQuestionOrder, AnyOtherNameIsAnInvalidArgument) {
    for (const std::string_view type_name :
         {"", "NOUL", "Noul", "noul ", " noul", "chance", "points", "option"}) {
        const auto parsed = skippy::clef_parse_question_order(type_name);
        ASSERT_FALSE(parsed.has_value()) << type_name;
        EXPECT_EQ(parsed.error().code, ClefErrorCode::InvalidArgument);
        EXPECT_FALSE(parsed.error().detail.empty());
    }
}

TEST(ClefSplit, GivesTheMarkedPiecesTheirOrdersAndLeavesTheOthersAlone) {
    const ClefOrder orders[]{ClefOrder::QuestionNoul, ClefOrder::QuestionChoice,
                             ClefOrder::QuestionScore};
    // The state before the questions and a trailer after them carry no mark.
    const std::string rendered = join({
        "You are deciding.",
        "<<clef:question>>Pick a color.",
        "<<clef:option>>red",
        "<<clef:option>>blue",
        "<<clef:question>>Rate each color.",
        "<<clef:option>>red",
        "<<clef:question>>How many colors are there?",
        "<<clef:option>>one",
        "<<clef:option>>two",
        "Answer now.",
    });

    const auto pieces = skippy::clef_split_rendered_prompt(rendered, orders, 5);

    ASSERT_TRUE(pieces.has_value());
    EXPECT_EQ(pieces_of(*pieces), (std::vector<Piece>{
                                      {"You are deciding.", ClefOrder::None},
                                      {"Pick a color.", ClefOrder::QuestionNoul},
                                      {"red", ClefOrder::Option},
                                      {"blue", ClefOrder::Option},
                                      {"Rate each color.", ClefOrder::QuestionChoice},
                                      {"red", ClefOrder::Option},
                                      {"How many colors are there?", ClefOrder::QuestionScore},
                                      {"one", ClefOrder::Option},
                                      {"two", ClefOrder::Option},
                                      {"Answer now.", ClefOrder::None},
                                  }));
}

TEST(ClefSplit, KeepsEveryEmptyPieceLikeTheNativeSplit) {
    // A leading, an adjacent and a trailing separator each leave an empty
    // piece, as does a mark with nothing after it.
    const std::string rendered = join({"", "<<clef:option>>", "", "<<clef:option>>red", ""});

    const auto pieces = skippy::clef_split_rendered_prompt(rendered, {}, 2);

    ASSERT_TRUE(pieces.has_value());
    EXPECT_EQ(pieces_of(*pieces), (std::vector<Piece>{
                                      {"", ClefOrder::None},
                                      {"", ClefOrder::Option},
                                      {"", ClefOrder::None},
                                      {"red", ClefOrder::Option},
                                      {"", ClefOrder::None},
                                  }));
}

TEST(ClefSplit, AnEmptyPromptIsOneEmptyPiece) {
    const auto pieces = skippy::clef_split_rendered_prompt("", {}, 0);

    ASSERT_TRUE(pieces.has_value());
    EXPECT_EQ(pieces_of(*pieces), (std::vector<Piece>{{"", ClefOrder::None}}));
}

TEST(ClefSplit, AMarkInsideAPieceIsNotAMark) {
    // Only the first bytes of a piece can carry a mark; caller text between
    // separators is escaped, so this is what a stray spelling reads as.
    const auto pieces = skippy::clef_split_rendered_prompt("x<<clef:question>>Q", {}, 0);

    ASSERT_TRUE(pieces.has_value());
    EXPECT_EQ(pieces_of(*pieces), (std::vector<Piece>{{"x<<clef:question>>Q", ClefOrder::None}}));
}

TEST(ClefSplit, RejectsAQuestionTheRequestDidNotAskFor) {
    const ClefOrder one[]{ClefOrder::QuestionNoul};
    expect_layout_failure(skippy::clef_split_rendered_prompt(
        join({"<<clef:question>>one", "<<clef:question>>two"}), one, 0));
    // With no requested order, the first question is already one too many.
    expect_layout_failure(skippy::clef_split_rendered_prompt("<<clef:question>>one", {}, 0));
}

TEST(ClefSplit, RejectsARequestedQuestionThePromptDoesNotCarry) {
    const ClefOrder two[]{ClefOrder::QuestionNoul, ClefOrder::QuestionChoice};
    expect_layout_failure(skippy::clef_split_rendered_prompt(
        join({"<<clef:question>>one", "<<clef:option>>a"}), two, 1));
    expect_layout_failure(
        skippy::clef_split_rendered_prompt(join({"<<clef:option>>a", "<<clef:option>>b"}), two, 2));
}

TEST(ClefSplit, RejectsAnOptionCountOtherThanTheRequestedOne) {
    const ClefOrder one[]{ClefOrder::QuestionChoice};
    const std::string rendered =
        join({"<<clef:question>>one", "<<clef:option>>a", "<<clef:option>>b"});

    expect_layout_failure(skippy::clef_split_rendered_prompt(rendered, one, 1));
    expect_layout_failure(skippy::clef_split_rendered_prompt(rendered, one, 3));
    // The questions are checked against the request just as the options are.
    expect_layout_failure(skippy::clef_split_rendered_prompt(rendered, {}, 2));
}

// Escaping is what keeps arbitrary text from being read as a layout: whatever
// the caller writes, the render splits back into exactly those pieces.
RC_GTEST_PROP(ClefSplit, EscapedPiecesSplitBackOutTextAndUnmarked,
              (std::vector<std::string> texts)) {
    RC_PRE(!texts.empty());
    const auto escaped =
        texts | std::views::transform(skippy::clef_escape_marker) | std::ranges::to<std::vector>();
    const std::string rendered =
        escaped | std::views::join_with(kClefSep) | std::ranges::to<std::string>();

    const auto pieces = skippy::clef_split_rendered_prompt(rendered, {}, 0);

    RC_ASSERT(pieces.has_value());
    const auto split = pieces_of(*pieces);
    RC_ASSERT(split.size() == escaped.size());
    for (const auto& [piece, text] : std::views::zip(split, escaped)) {
        RC_ASSERT(piece.first == text);
        RC_ASSERT(piece.second == ClefOrder::None);
    }
}

} // namespace
