#include "logit_math.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <concepts>
#include <cstddef>
#include <functional>
#include <iterator>
#include <limits>
#include <optional>
#include <ranges>
#include <span>
#include <tuple>

#ifdef __APPLE__
#include <Accelerate/Accelerate.h>
#endif

namespace skippy {
namespace {

constexpr float kMasked = -std::numeric_limits<float>::infinity();
constexpr float kPositiveInfinity = std::numeric_limits<float>::infinity();
constexpr std::size_t kLanes = 8;
constexpr std::size_t kTileFloats = 4096;
constexpr std::size_t kAccumulators = 4;
// float32 exp(-104) underflows to exactly zero, so a masked logit adds
// 0 * -104 = -0 to the weighted sum instead of 0 * -inf = NaN.
constexpr float kShiftFloor = -104.0F;

struct Moments {
    double sum_exp = 0.0;
    double weighted_sum = 0.0;
};

// One L1-resident tile: the shifted logits and their exponentials.
struct Tile {
    std::array<float, kTileFloats> shifted{};
    std::array<float, kTileFloats> exp{};
};

// Pass 1: the row maximum, or nullopt for an empty row, a NaN or +inf entry
// (neither is below +inf) or an all-masked row (the maximum is not finite).
// Eight independent lanes keep the maximum branchless; the tail folds after.
std::optional<float> row_maximum(std::span<const float> logits) noexcept {
    if (logits.empty()) return std::nullopt;
    std::array<float, kLanes> lanes{};
    lanes.fill(kMasked);
    std::ptrdiff_t rejected = 0;
    std::ranges::for_each(
        std::views::iota(std::size_t{0}, logits.size() / kLanes), [&](std::size_t block) {
            const std::span<const float, kLanes> chunk =
                logits.subspan(block * kLanes).first<kLanes>();
            std::ranges::transform(chunk, lanes, lanes.begin(),
                                   [](float value, float lane) { return std::max(lane, value); });
            rejected += std::ranges::fold_left(
                chunk, std::ptrdiff_t{0}, [](std::ptrdiff_t count, float value) {
                    return count + (value < kPositiveInfinity ? 0 : 1);
                });
        });
    const std::span<const float> tail = logits.last(logits.size() % kLanes);
    float maximum = std::ranges::fold_left(
        lanes, kMasked, [](float best, float lane) { return std::max(best, lane); });
    maximum = std::ranges::fold_left(tail, maximum,
                                     [](float best, float value) { return std::max(best, value); });
    rejected +=
        std::ranges::count_if(tail, [](float value) { return !(value < kPositiveInfinity); });
    if (rejected != 0 || !std::isfinite(maximum)) return std::nullopt;
    return maximum;
}

// Double accumulators over four contiguous quarters of the tile: a float32
// tile sum rounds a peaked tail away against the maximum's 1.0 and breaches
// the 1e-6 agreement with the double reference.
template <bool WithEntropy> Moments reduce_tile(const Tile& tile, std::size_t count) noexcept {
    constexpr std::size_t quarter = kTileFloats / kAccumulators;
    const std::span<const float> exps = std::span(tile.exp).first(count);
    return std::ranges::fold_left(
        std::views::iota(std::size_t{0}, kAccumulators), Moments(),
        [&](Moments total, std::size_t accumulator) {
            const std::size_t begin = std::min(accumulator * quarter, count);
            const std::span<const float> part =
                exps.subspan(begin, std::min(quarter, count - begin));
            total.sum_exp += std::ranges::fold_left(part, 0.0, std::plus<>{});
            if constexpr (WithEntropy) {
                const std::span<const float> shifts = std::span(tile.shifted).first(count);
                total.weighted_sum += std::ranges::fold_left(
                    std::views::zip(part, shifts.subspan(begin, part.size())), 0.0,
                    [](double sum, const auto& pair) {
                        return sum + (static_cast<double>(std::get<0>(pair)) * std::get<1>(pair));
                    });
            }
            return total;
        });
}

// A tile kernel fills a tile for `values`; `fill` is the drop-in point for a
// SIMD exp.
template <typename Kernel>
concept TileKernel = requires(std::span<const float> values, float row_max, Tile& tile) {
    { Kernel::fill(values, row_max, tile) } -> std::same_as<void>;
};

// Pass 2: the row's sum of exp(max(v - row_max, kShiftFloor)) and, for the
// entropy, its dot product with the shifted logits; tiles accumulate in double.
template <TileKernel Kernel, bool WithEntropy>
Moments tiled_moments(std::span<const float> logits, float row_max) noexcept {
    Tile tile{};
    const std::size_t tiles = (logits.size() + kTileFloats - 1) / kTileFloats;
    return std::ranges::fold_left(
        std::views::iota(std::size_t{0}, tiles), Moments(), [&](Moments total, std::size_t index) {
            const std::size_t begin = index * kTileFloats;
            const std::span<const float> values =
                logits.subspan(begin, std::min(kTileFloats, logits.size() - begin));
            Kernel::fill(values, row_max, tile);
            const Moments part = reduce_tile<WithEntropy>(tile, values.size());
            total.sum_exp += part.sum_exp;
            total.weighted_sum += part.weighted_sum;
            return total;
        });
}

struct PortableKernel {
    static void fill(std::span<const float> values, float row_max, Tile& tile) noexcept {
        const std::span<float> shifted = std::span(tile.shifted).first(values.size());
        std::ranges::transform(values, shifted.begin(), [row_max](float value) {
            return std::max(value - row_max, kShiftFloor);
        });
        std::ranges::transform(shifted, tile.exp.begin(),
                               [](float value) { return std::exp(value); });
    }
};

#ifdef __APPLE__
// The float32 shift is the precision floor: ~1.5e-6 against the double
// reference in the adversarial worst case (opposite-sign cancellation over
// 256k logits); standard and peaked rows stay below 1e-6.
struct AccelerateKernel {
    static void fill(std::span<const float> values, float row_max, Tile& tile) noexcept {
        const float neg_max = -row_max;
        const auto count = static_cast<vDSP_Length>(values.size()); // bounded by kTileFloats
        vDSP_vsadd(values.data(), 1, &neg_max, tile.shifted.data(), 1, count);
        vDSP_vthr(tile.shifted.data(), 1, &kShiftFloor, tile.shifted.data(), 1, count);
        const auto count_i32 = static_cast<int>(count); // bounded by kTileFloats
        vvexpf(tile.exp.data(), tile.shifted.data(), &count_i32);
    }
};
using ActiveKernel = AccelerateKernel;
#else
using ActiveKernel = PortableKernel;
#endif

template <TileKernel Kernel>
std::optional<double> tiled_log_sum_exp(std::span<const float> logits) noexcept {
    const std::optional<float> maximum = row_maximum(logits);
    if (!maximum) return std::nullopt;
    const Moments moments = tiled_moments<Kernel, false>(logits, *maximum);
    return static_cast<double>(*maximum) + std::log(moments.sum_exp);
}

template <TileKernel Kernel>
std::optional<LogitEntropy> tiled_entropy(std::span<const float> logits) noexcept {
    const std::optional<float> maximum = row_maximum(logits);
    if (!maximum) return std::nullopt;
    const Moments moments = tiled_moments<Kernel, true>(logits, *maximum);
    const double log_z = std::log(moments.sum_exp);
    LogitEntropy result{.log_sum_exp = static_cast<double>(*maximum) + log_z};
    result.entropy = std::max(0.0, log_z - (moments.weighted_sum / moments.sum_exp));
    return result;
}

} // namespace

std::optional<double> log_sum_exp_scalar(std::span<const float> logits) noexcept {
    const std::optional<float> maximum = row_maximum(logits);
    if (!maximum) return std::nullopt;
    const double sum =
        std::ranges::fold_left(logits, 0.0, [row_max = *maximum](double total, float value) {
            return total + std::exp(static_cast<double>(value) - row_max);
        });
    return static_cast<double>(*maximum) + std::log(sum);
}

std::optional<LogitEntropy> logit_entropy_scalar(std::span<const float> logits) noexcept {
    const std::optional<double> lse = log_sum_exp_scalar(logits);
    if (!lse) return std::nullopt;
    const double entropy =
        std::ranges::fold_left(logits, 0.0, [lse = *lse](double total, float value) {
            const double shifted = static_cast<double>(value) - lse;
            const double probability = std::exp(shifted);
            if (probability == 0.0) return total;
            return total - (probability * shifted);
        });
    return LogitEntropy{.log_sum_exp = *lse, .entropy = std::max(0.0, entropy)};
}

std::optional<double> log_sum_exp(std::span<const float> logits) noexcept {
    return tiled_log_sum_exp<ActiveKernel>(logits);
}

std::optional<LogitEntropy> logit_entropy(std::span<const float> logits) noexcept {
    return tiled_entropy<ActiveKernel>(logits);
}

namespace detail {

std::optional<double> log_sum_exp_portable(std::span<const float> logits) noexcept {
    return tiled_log_sum_exp<PortableKernel>(logits);
}

std::optional<LogitEntropy> logit_entropy_portable(std::span<const float> logits) noexcept {
    return tiled_entropy<PortableKernel>(logits);
}

} // namespace detail
} // namespace skippy
