#pragma once

#include <algorithm>
#include <ranges>
#include <string>
#include <utility>
#include <vector>
#include <version>

namespace skippy {

template <std::ranges::input_range R> [[nodiscard]] auto to_vector(R&& range) {
#if defined(__cpp_lib_ranges_to_container) && __cpp_lib_ranges_to_container >= 202202L &&          \
    !defined(SKIPPY_TEST_RANGES_TO_FALLBACK)
    return std::forward<R>(range) | std::ranges::to<std::vector>();
#else
    using Value = std::ranges::range_value_t<R>;
    std::vector<Value> out;
    if constexpr (std::ranges::sized_range<R>) {
        out.reserve(std::ranges::size(range));
    }
    std::ranges::for_each(
        range, [&](auto&& value) { out.emplace_back(std::forward<decltype(value)>(value)); });
    return out;
#endif
}

template <std::ranges::input_range R> [[nodiscard]] std::string to_string(R&& range) {
#if defined(__cpp_lib_ranges_to_container) && __cpp_lib_ranges_to_container >= 202202L &&          \
    !defined(SKIPPY_TEST_RANGES_TO_FALLBACK)
    return std::forward<R>(range) | std::ranges::to<std::string>();
#else
    std::string out;
    if constexpr (std::ranges::sized_range<R>) {
        out.reserve(std::ranges::size(range));
    }
    std::ranges::for_each(range, [&](char ch) { out.push_back(ch); });
    return out;
#endif
}

} // namespace skippy
