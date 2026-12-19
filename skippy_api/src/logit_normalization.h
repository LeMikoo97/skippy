#pragma once

#include "logit_math.h"

#include <optional>
#include <span>

namespace skippy::detail {

// Adding log_sum to a large maximum can round away the entire correction.
// Only callers requesting the absolute log-sum-exp need that addition.
struct LogitNormalization {
    double row_max;
    double log_sum;

    [[nodiscard]] double log_probability(float logit) const noexcept {
        return (static_cast<double>(logit) - row_max) - log_sum;
    }

    [[nodiscard]] double log_sum_exp() const noexcept { return row_max + log_sum; }
};

struct NormalizedEntropy {
    LogitNormalization normalization;
    double entropy;

    [[nodiscard]] LogitEntropy summary() const noexcept {
        return {.log_sum_exp = normalization.log_sum_exp(), .entropy = entropy};
    }
};

[[nodiscard]] std::optional<LogitNormalization>
logit_normalization(std::span<const float> logits) noexcept;
[[nodiscard]] std::optional<NormalizedEntropy>
normalized_entropy(std::span<const float> logits) noexcept;

} // namespace skippy::detail
