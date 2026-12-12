#include "chat_parser_registry.h"

#include <algorithm>
#include <cctype>
#include <expected>
#include <optional>
#include <ranges>
#include <string>
#include <string_view>
#include <utility>

namespace skippy {
namespace {

[[nodiscard]] std::unexpected<ChatParserFailure> fail(ChatParserError code, std::string message) {
    return std::unexpected(ChatParserFailure{.code = code, .message = std::move(message)});
}

} // namespace

std::expected<ChatFormatId, ChatParserFailure> ChatFormatId::make(std::string_view raw) {
    if (raw.empty()) {
        return fail(ChatParserError::InvalidArgument, "chat format id must not be empty");
    }
    const bool has_control = std::ranges::any_of(
        raw, [](unsigned char ch) { return std::iscntrl(ch) != 0 || std::isspace(ch) != 0; });
    if (has_control) {
        return fail(ChatParserError::InvalidArgument,
                    "chat format id must not contain whitespace or control characters");
    }
    return ChatFormatId{std::string{raw}};
}

std::expected<void, ChatParserFailure>
ChatParserRegistry::register_parser(ChatParserHandler handler) {
    if (!handler.render) {
        return fail(ChatParserError::InvalidArgument,
                    "chat parser handler must provide a render callback");
    }
    if (!handler.parse) {
        return fail(ChatParserError::InvalidArgument,
                    "chat parser handler must provide a parse callback");
    }
    if (contains(handler.format_id)) {
        return fail(ChatParserError::DuplicateFormat, "chat parser format already registered: " +
                                                          std::string{handler.format_id.view()});
    }
    handlers_.push_back(std::move(handler));
    return {};
}

bool ChatParserRegistry::unregister_parser(const ChatFormatId& format_id) noexcept {
    const auto it = std::ranges::find_if(handlers_, [&format_id](const ChatParserHandler& entry) {
        return entry.format_id == format_id;
    });
    if (it == handlers_.end()) return false;
    handlers_.erase(it);
    return true;
}

bool ChatParserRegistry::contains(const ChatFormatId& format_id) const noexcept {
    return std::ranges::any_of(handlers_, [&format_id](const ChatParserHandler& entry) {
        return entry.format_id == format_id;
    });
}

std::optional<ChatFormatId>
ChatParserRegistry::match_template(std::string_view template_source) const {
    const auto it =
        std::ranges::find_if(handlers_, [template_source](const ChatParserHandler& entry) {
            return entry.matches_template && entry.matches_template(template_source);
        });
    if (it == handlers_.end()) return std::nullopt;
    return it->format_id;
}

std::expected<ChatRenderResult, ChatParserFailure>
ChatParserRegistry::render(const ChatFormatId& format_id, const ChatRenderRequest& request) const {
    const auto it = std::ranges::find_if(handlers_, [&format_id](const ChatParserHandler& entry) {
        return entry.format_id == format_id;
    });
    if (it == handlers_.end()) {
        return fail(ChatParserError::UnknownFormat,
                    "unknown chat parser format: " + std::string{format_id.view()});
    }
    return it->render(request);
}

std::expected<ChatParsedMessage, ChatParserFailure>
ChatParserRegistry::parse(const ChatFormatId& format_id, const ChatParseRequest& request) const {
    const auto it = std::ranges::find_if(handlers_, [&format_id](const ChatParserHandler& entry) {
        return entry.format_id == format_id;
    });
    if (it == handlers_.end()) {
        return fail(ChatParserError::UnknownFormat,
                    "unknown chat parser format: " + std::string{format_id.view()});
    }
    return it->parse(request);
}

std::expected<ChatParsedMessage, ChatParserFailure>
ChatParserRegistry::parse_for_template(std::string_view template_source,
                                       const ChatParseRequest& request) const {
    const auto it =
        std::ranges::find_if(handlers_, [template_source](const ChatParserHandler& entry) {
            return entry.matches_template && entry.matches_template(template_source);
        });
    if (it == handlers_.end()) {
        return fail(ChatParserError::NoMatchingTemplate,
                    "no registered chat parser matched template source");
    }
    return it->parse(request);
}

} // namespace skippy
