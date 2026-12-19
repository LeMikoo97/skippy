#pragma once

// Instance-owned chat template / output parser registry: host-side Tier 2b SPI
// decoupling custom model chat formats and parsers from `llama.cpp/common/chat.cpp`.
//
// Ownership:
//   ChatParserError     value (`uint8_t`)
//   ChatParserFailure   value owning its detail string
//   ChatFormatId        validated non-empty format identifier (value)
//   ChatToolCall        value owning name/arguments/id strings
//   ChatParsedMessage   value owning role/content/reasoning/tool_calls
//   ChatMessageInput    value borrowing role/content/tool_call_id views
//   ChatRenderRequest   value borrowing template source & message inputs
//   ChatRenderResult    value owning rendered prompt & parser metadata
//   ChatParseRequest    value borrowing generated output & parser metadata
//   ChatParserHandler   value owning format id and matcher/render/parse callbacks
//   ChatParserRegistry  move-only Owner holding registered handlers per instance
//
// Threading: `ChatParserRegistry` is *not thread-affine; serialise calls*: owners
// serialise mutating and lookup calls per registry instance. No process-wide
// mutable state and no internal locks.
//
// Nothing here depends on llama.cpp.

#include "skippy/poison.h"

#include <cstddef>
#include <cstdint>
#include <expected>
#include <functional>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace skippy {

enum class ChatParserError : std::uint8_t {
    InvalidArgument,
    DuplicateFormat,
    UnknownFormat,
    NoMatchingTemplate,
    RenderFailed,
    ParseFailed,
};

struct ChatParserFailure {
    ChatParserError code = ChatParserError::InvalidArgument;
    std::string message;
};

/// Validated non-empty chat parser format identifier (e.g. "inkling-v1").
class ChatFormatId {
public:
    [[nodiscard]] static std::expected<ChatFormatId, ChatParserFailure> make(std::string_view raw);

    [[nodiscard]] std::string_view view() const& noexcept { return value_; }
    [[nodiscard]] std::string_view view() const&& SKIPPY_DELETE(
        "a temporary ChatFormatId cannot hand out a view into its string; name it first");

    friend bool operator==(const ChatFormatId&, const ChatFormatId&) = default;

private:
    explicit ChatFormatId(std::string value) noexcept : value_(std::move(value)) {}
    std::string value_;
};

struct ChatToolCall {
    std::string name;
    std::string arguments;
    std::string id;

    friend bool operator==(const ChatToolCall&, const ChatToolCall&) = default;
};

struct ChatParsedMessage {
    std::string role = "assistant";
    std::string content;
    std::string reasoning_content;
    std::vector<ChatToolCall> tool_calls;

    friend bool operator==(const ChatParsedMessage&, const ChatParsedMessage&) = default;
};

struct ChatMessageInput {
    std::string_view role;
    std::string_view content;
    std::string_view tool_call_id;
};

struct ChatRenderRequest {
    std::string_view template_source;
    std::span<const ChatMessageInput> messages;
    bool add_generation_prompt = true;
    bool enable_thinking = false;
};

struct ChatRenderResult {
    std::string prompt;
    std::string parser_metadata;
};

struct ChatParseRequest {
    std::string_view generated_text;
    std::string_view parser_metadata;
    bool is_partial = false;
};

struct ChatParserHandler {
    ChatFormatId format_id;
    std::function<bool(std::string_view template_source)> matches_template;
    std::function<std::expected<ChatRenderResult, ChatParserFailure>(const ChatRenderRequest&)>
        render;
    std::function<std::expected<ChatParsedMessage, ChatParserFailure>(const ChatParseRequest&)>
        parse;
};

/// Move-only, instance-owned registry mapping format ids and template matchers
/// to host-side chat renderers and output parsers.
class ChatParserRegistry {
public:
    ChatParserRegistry() = default;
    ChatParserRegistry(const ChatParserRegistry&) = delete;
    ChatParserRegistry& operator=(const ChatParserRegistry&) = delete;
    ChatParserRegistry(ChatParserRegistry&&) noexcept = default;
    ChatParserRegistry& operator=(ChatParserRegistry&&) noexcept = default;
    ~ChatParserRegistry() = default;

    [[nodiscard]] std::expected<void, ChatParserFailure> register_parser(ChatParserHandler handler);

    [[nodiscard]] bool unregister_parser(const ChatFormatId& format_id) noexcept;

    [[nodiscard]] bool contains(const ChatFormatId& format_id) const noexcept;

    [[nodiscard]] std::size_t size() const noexcept { return handlers_.size(); }

    [[nodiscard]] std::optional<ChatFormatId>
    match_template(std::string_view template_source) const;

    [[nodiscard]] std::expected<ChatRenderResult, ChatParserFailure>
    render(const ChatFormatId& format_id, const ChatRenderRequest& request) const;

    [[nodiscard]] std::expected<ChatParsedMessage, ChatParserFailure>
    parse(const ChatFormatId& format_id, const ChatParseRequest& request) const;

    [[nodiscard]] std::expected<ChatParsedMessage, ChatParserFailure>
    parse_for_template(std::string_view template_source, const ChatParseRequest& request) const;

private:
    std::vector<ChatParserHandler> handlers_;
};

} // namespace skippy
