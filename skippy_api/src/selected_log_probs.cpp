#include "selected_log_probs.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <optional>

namespace skippy::detail {

bool selected_log_probabilities(std::span<const float> logits, std::span<const Token> selected,
                                std::span<float> output) noexcept {
    if (logits.empty() || selected.empty() || output.size() < selected.size() ||
        selected.size() > max_selected_tokens) {
        return false;
    }
    // Pass one, in four independent lanes so the compiler has a vectorisable
    // maximum to build from. NaN and +inf are flagged on the float before it
    // widens; -inf is a masked entry and stays valid.
    const auto unusable = [](const float logit) noexcept {
        return std::isnan(logit) || logit == std::numeric_limits<float>::infinity();
    };
    const double negative_infinity = -std::numeric_limits<double>::infinity();
    double max0 = negative_infinity;
    double max1 = negative_infinity;
    double max2 = negative_infinity;
    double max3 = negative_infinity;
    bool invalid = false;
    std::size_t index = 0;
    const std::size_t end = logits.size() - (logits.size() % 4);
    // NOLINTNEXTLINE(skippy-no-raw-loops): four strided lanes, the normalize.cpp idiom the SLP vectoriser packs
    for (; index < end; index += 4) {
        const float a = logits[index];
        const float b = logits[index + 1];
        const float c = logits[index + 2];
        const float d = logits[index + 3];
        max0 = std::max(max0, static_cast<double>(a));
        max1 = std::max(max1, static_cast<double>(b));
        max2 = std::max(max2, static_cast<double>(c));
        max3 = std::max(max3, static_cast<double>(d));
        invalid = invalid || unusable(a) || unusable(b) || unusable(c) || unusable(d);
    }
    // NOLINTNEXTLINE(skippy-no-raw-loops): the remainder of the four-lane stride
    for (; index < logits.size(); ++index) {
        const float logit = logits[index];
        max0 = std::max(max0, static_cast<double>(logit));
        invalid = invalid || unusable(logit);
    }
    const double maximum = std::max({max0, max1, max2, max3});
    if (invalid || !std::isfinite(maximum)) return false;
    double sum = 0;
    for (const float logit : logits) {
        sum += std::exp(static_cast<double>(logit) - maximum);
    }
    const double normalizer = std::log(sum);
    std::array<float, max_selected_tokens> scores{};
    const auto out_scores = std::span{scores}.first(selected.size());
    bool ok = true;
    std::ranges::transform(selected, out_scores.begin(), [&](const Token selected_token) noexcept {
        const auto token = static_cast<std::int32_t>(selected_token);
        if (token < 0 || static_cast<std::size_t>(token) >= logits.size()) {
            ok = false;
            return 0.0F;
        }
        const double value = (static_cast<double>(logits[token]) - maximum) - normalizer;
        const auto score = static_cast<float>(value);
        if (!std::isfinite(score)) ok = false;
        return score;
    });
    if (!ok) return false;
    std::ranges::copy(out_scores, output.begin());
    return true;
}

} // namespace skippy::detail
