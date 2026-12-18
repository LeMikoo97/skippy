#include "chat_parser_registry.h"

#include <gtest/gtest.h>

#include <array>
#include <expected>
#include <string>
#include <string_view>
#include <type_traits>

namespace skippy {
namespace {

static_assert(!std::is_default_constructible_v<ChatFormatId>);
static_assert(!std::is_constructible_v<ChatFormatId, std::string>);
static_assert(!std::is_copy_constructible_v<ChatParserRegistry>);
static_assert(!std::is_copy_assignable_v<ChatParserRegistry>);
static_assert(std::is_nothrow_move_constructible_v<ChatParserRegistry>);
static_assert(std::is_nothrow_move_assignable_v<ChatParserRegistry>);
static_assert(std::is_nothrow_destructible_v<ChatParserRegistry>);

template <typename T>
concept FormatViewOfTemporary = requires(T id) { std::move(id).view(); };
static_assert(!FormatViewOfTemporary<ChatFormatId>);

TEST(ChatParserRegistryTest, RejectsInvalidFormatId) {
    const auto empty = ChatFormatId::make("");
    ASSERT_FALSE(empty.has_value());
    EXPECT_EQ(empty.error().code, ChatParserError::InvalidArgument);

    const auto with_space = ChatFormatId::make("bad id");
    ASSERT_FALSE(with_space.has_value());
    EXPECT_EQ(with_space.error().code, ChatParserError::InvalidArgument);

    const auto valid = ChatFormatId::make("inkling-v1");
    ASSERT_TRUE(valid.has_value());
    EXPECT_EQ(valid->view(), "inkling-v1");
}

TEST(ChatParserRegistryTest, RejectsMissingCallbacksAndDuplicates) {
    const auto id = ChatFormatId::make("custom-fmt");
    ASSERT_TRUE(id.has_value());

    ChatParserRegistry registry;
    const auto missing_render = registry.register_parser(ChatParserHandler{
        .format_id = *id,
        .matches_template = {},
        .render = {},
        .parse = [](const ChatParseRequest&) { return ChatParsedMessage{}; },
    });
    ASSERT_FALSE(missing_render.has_value());
    EXPECT_EQ(missing_render.error().code, ChatParserError::InvalidArgument);

    const auto missing_parse = registry.register_parser(ChatParserHandler{
        .format_id = *id,
        .matches_template = {},
        .render = [](const ChatRenderRequest&) { return ChatRenderResult{}; },
        .parse = {},
    });
    ASSERT_FALSE(missing_parse.has_value());
    EXPECT_EQ(missing_parse.error().code, ChatParserError::InvalidArgument);

    const auto ok = registry.register_parser(ChatParserHandler{
        .format_id = *id,
        .matches_template = {},
        .render =
            [](const ChatRenderRequest&) {
                return ChatRenderResult{.prompt = "hi", .parser_metadata = {}};
            },
        .parse =
            [](const ChatParseRequest&) {
                return ChatParsedMessage{
                    .role = "assistant",
                    .content = "ok",
                    .reasoning_content = {},
                    .tool_calls = {},
                };
            },
    });
    ASSERT_TRUE(ok.has_value());
    EXPECT_EQ(registry.size(), 1U);
    EXPECT_TRUE(registry.contains(*id));

    const auto dup = registry.register_parser(ChatParserHandler{
        .format_id = *id,
        .matches_template = {},
        .render = [](const ChatRenderRequest&) { return ChatRenderResult{}; },
        .parse = [](const ChatParseRequest&) { return ChatParsedMessage{}; },
    });
    ASSERT_FALSE(dup.has_value());
    EXPECT_EQ(dup.error().code, ChatParserError::DuplicateFormat);
}

TEST(ChatParserRegistryTest, RendersMatchesAndParsesIsolatedPerInstance) {
    const auto id = ChatFormatId::make("synthetic-chat");
    ASSERT_TRUE(id.has_value());

    ChatParserRegistry registry;
    ChatParserRegistry isolated_other;

    const auto reg = registry.register_parser(ChatParserHandler{
        .format_id = *id,
        .matches_template =
            [](std::string_view tmpl) {
                return tmpl.find("<|syn_turn|>") != std::string_view::npos;
            },
        .render =
            [](const ChatRenderRequest& req) -> std::expected<ChatRenderResult, ChatParserFailure> {
            std::string prompt;
            if (!req.messages.empty()) {
                prompt = "<|syn_turn|>" + std::string{req.messages.front().content};
            }
            if (req.add_generation_prompt) {
                prompt += "<|syn_assistant|>";
            }
            return ChatRenderResult{.prompt = std::move(prompt), .parser_metadata = "v1"};
        },
        .parse =
            [](const ChatParseRequest& req) -> std::expected<ChatParsedMessage, ChatParserFailure> {
            ChatParsedMessage msg;
            constexpr std::string_view kThinkTag = "<think>";
            constexpr std::string_view kThinkEnd = "</think>";
            const std::size_t start = req.generated_text.find(kThinkTag);
            const std::size_t end = req.generated_text.find(kThinkEnd);
            if (start != std::string_view::npos && end != std::string_view::npos &&
                end > start + kThinkTag.size()) {
                msg.reasoning_content = std::string{req.generated_text.substr(
                    start + kThinkTag.size(), end - (start + kThinkTag.size()))};
                msg.content = std::string{req.generated_text.substr(end + kThinkEnd.size())};
            } else {
                msg.content = std::string{req.generated_text};
            }
            return msg;
        },
    });
    ASSERT_TRUE(reg.has_value());

    // Separate instance remains empty (no process-wide mutable state).
    EXPECT_EQ(isolated_other.size(), 0U);
    EXPECT_FALSE(isolated_other.contains(*id));

    const std::array<ChatMessageInput, 1> msgs{
        ChatMessageInput{.role = "user", .content = "hello", .tool_call_id = {}},
    };
    const auto rendered = registry.render(*id, ChatRenderRequest{.template_source = "",
                                                                 .messages = msgs,
                                                                 .add_generation_prompt = true,
                                                                 .enable_thinking = false});
    ASSERT_TRUE(rendered.has_value());
    EXPECT_EQ(rendered->prompt, "<|syn_turn|>hello<|syn_assistant|>");
    EXPECT_EQ(rendered->parser_metadata, "v1");

    const auto parsed =
        registry.parse_for_template("{{bos}}<|syn_turn|>{{content}}",
                                    ChatParseRequest{.generated_text = "<think>plan</think>answer",
                                                     .parser_metadata = rendered->parser_metadata,
                                                     .is_partial = false});
    ASSERT_TRUE(parsed.has_value());
    EXPECT_EQ(parsed->reasoning_content, "plan");
    EXPECT_EQ(parsed->content, "answer");

    const auto unmatched = registry.parse_for_template(
        "plain jinja",
        ChatParseRequest{.generated_text = "x", .parser_metadata = {}, .is_partial = false});
    ASSERT_FALSE(unmatched.has_value());
    EXPECT_EQ(unmatched.error().code, ChatParserError::NoMatchingTemplate);

    EXPECT_TRUE(registry.unregister_parser(*id));
    EXPECT_FALSE(registry.unregister_parser(*id));
    EXPECT_EQ(registry.size(), 0U);

    const auto after_unreg = registry.parse(
        *id, ChatParseRequest{.generated_text = "x", .parser_metadata = {}, .is_partial = false});
    ASSERT_FALSE(after_unreg.has_value());
    EXPECT_EQ(after_unreg.error().code, ChatParserError::UnknownFormat);
}

} // namespace
} // namespace skippy
