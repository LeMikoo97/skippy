#include "normalize.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <ranges>
#include <span>

namespace skippy::detail {

void normalize_embedding(std::span<const float> source, std::span<float> output) noexcept {
    // Four independent accumulators so the compiler has lanes to vectorise with;
    // not every compiler does this from a single accumulator. Native SIMD is
    // deliberately deferred: normalisation is ~0.005% of an embed call, so this
    // is written for clarity, not for the last nanosecond. See
    // benchmarks/embedding_benchmark.cpp for the comparison against the
    // single-accumulator original.
    const std::size_t dimensions = std::min(source.size(), output.size());
    double sum0 = 0.0;
    double sum1 = 0.0;
    double sum2 = 0.0;
    double sum3 = 0.0;

    const std::size_t lane_count = dimensions / 4U;
    const std::size_t end = lane_count * 4U;

    std::ranges::for_each(std::views::iota(std::size_t{0}, lane_count),
                          [&](std::size_t lane) noexcept {
                              const std::size_t i = lane * 4U;
                              const double a = source[i];
                              const double b = source[i + 1U];
                              const double c = source[i + 2U];
                              const double d = source[i + 3U];

                              sum0 += a * a;
                              sum1 += b * b;
                              sum2 += c * c;
                              sum3 += d * d;
                          });

    double squared_norm = (sum0 + sum1) + (sum2 + sum3);

    std::ranges::for_each(source.subspan(end, dimensions - end), [&](float value) noexcept {
        const double wide = value;
        squared_norm += wide * wide;
    });

    const float scale =
        squared_norm > 0.0 ? static_cast<float>(1.0 / std::sqrt(squared_norm)) : 1.0F;

    std::ranges::transform(source.first(dimensions), output.begin(),
                           [scale](float value) noexcept { return value * scale; });
}

} // namespace skippy::detail
