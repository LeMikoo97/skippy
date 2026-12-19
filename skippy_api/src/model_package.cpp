#include "model_package.h"

#include "skippy/narrow.h"

#include <algorithm>
#include <charconv>
#include <cstdint>
#include <optional>
#include <span>
#include <string_view>
#include <system_error>

namespace skippy {
namespace {

constexpr std::string_view kBlkPrefix = "blk.";
constexpr std::string_view kCachePrefix = "cache_";
constexpr std::string_view kCacheLayerMarker = "_l";

[[nodiscard]] constexpr bool is_ascii_digit(char ch) noexcept { return ch >= '0' && ch <= '9'; }

[[nodiscard]] std::optional<std::uint32_t>
parse_non_negative_digits(std::string_view digits) noexcept {
    if (digits.empty() || !std::ranges::all_of(digits, is_ascii_digit)) {
        return std::nullopt;
    }
    std::int32_t parsed = 0;
    const auto result = std::from_chars(digits.data(), digits.data() + digits.size(), parsed);
    if (result.ec != std::errc{} || result.ptr != digits.data() + digits.size()) {
        return std::nullopt;
    }
    return skippy::narrow<std::uint32_t>(parsed);
}

} // namespace

std::optional<std::uint32_t> parse_package_layer_index(std::string_view name) noexcept {
    if (name.starts_with(kBlkPrefix)) {
        std::string_view rest = name;
        rest.remove_prefix(kBlkPrefix.size());
        const auto dot = rest.find('.');
        if (dot == std::string_view::npos) {
            return std::nullopt;
        }
        rest.remove_suffix(rest.size() - dot);
        return parse_non_negative_digits(rest);
    }

    if (name.starts_with(kCachePrefix)) {
        std::string_view suffix = name;
        suffix.remove_prefix(kCachePrefix.size());
        const auto marker = suffix.rfind(kCacheLayerMarker);
        if (marker == std::string_view::npos) {
            return std::nullopt;
        }
        suffix.remove_prefix(marker + kCacheLayerMarker.size());
        return parse_non_negative_digits(suffix);
    }

    return std::nullopt;
}

PackageTensorRole classify_package_tensor_role(std::string_view name,
                                               std::optional<std::uint32_t> layer_index) noexcept {
    if (layer_index.has_value()) {
        return PackageTensorRole::Layer;
    }
    if (name == "token_embd.weight" || name == "per_layer_token_embd.weight") {
        return PackageTensorRole::Embedding;
    }
    if (name == "output.weight" || name == "output.bias") {
        return PackageTensorRole::Output;
    }
    if (name == "output_norm.weight" || name == "output_norm.bias") {
        return PackageTensorRole::FinalNorm;
    }
    return PackageTensorRole::Metadata;
}

std::uint64_t checked_package_element_count(std::span<const std::int64_t> dims) noexcept {
    if (dims.empty()) {
        return 0;
    }
    return std::ranges::fold_left(dims, std::optional<std::uint64_t>{1},
                                  [](std::optional<std::uint64_t> acc,
                                     std::int64_t dim) noexcept -> std::optional<std::uint64_t> {
                                      if (!acc) {
                                          return std::nullopt;
                                      }
                                      const auto positive = skippy::narrow<std::uint64_t>(dim);
                                      if (!positive || *positive == 0) {
                                          return std::nullopt;
                                      }
                                      return skippy::checked_mul(*acc, *positive);
                                  })
        .value_or(0);
}

} // namespace skippy
