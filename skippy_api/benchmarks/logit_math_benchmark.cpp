// Log-sum-exp and entropy of one N(0, 1) logits row: the double two-pass
// reference against the tiled single-pass path. Each case is gated on < 1e-6
// agreement with the scalar reference before and after the timed loop.

#include "logit_math.h"

#include <benchmark/benchmark.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <random>
#include <span>
#include <vector>

namespace {

constexpr double kTolerance = 1e-6;
constexpr std::int64_t kSizes[] = {128256, 256000};

std::span<const float> logits(std::int64_t n) {
    static const std::vector<float> row = [] {
        std::vector<float> values(static_cast<std::size_t>(kSizes[1]), 0.0F);
        std::mt19937 generator(42);
        std::normal_distribution<float> normal(0.0F, 1.0F);
        std::ranges::generate(values, [&] { return normal(generator); });
        return values;
    }();
    return std::span(row).first(static_cast<std::size_t>(n));
}

bool agrees(const std::optional<double>& value, const std::optional<double>& reference) {
    return value.has_value() && reference.has_value() && std::abs(*value - *reference) < kTolerance;
}

bool agrees(const std::optional<skippy::LogitEntropy>& value,
            const std::optional<skippy::LogitEntropy>& reference) {
    return value.has_value() && reference.has_value() &&
           agrees(std::optional<double>{value->log_sum_exp},
                  std::optional<double>{reference->log_sum_exp}) &&
           agrees(std::optional<double>{value->entropy}, std::optional<double>{reference->entropy});
}

template <typename Result>
void measure(benchmark::State& state, std::optional<Result> (*arm)(std::span<const float>) noexcept,
             std::optional<Result> (*reference)(std::span<const float>) noexcept) {
    const std::span<const float> row = logits(state.range(0));
    if (!agrees(arm(row), reference(row))) {
        state.SkipWithError("arm disagrees with the scalar reference");
        return;
    }
    std::optional<Result> result;
    for (auto _ : state) {
        result = arm(row);
        benchmark::DoNotOptimize(result);
    }
    if (!agrees(result, reference(row))) {
        state.SkipWithError("arm diverged from the scalar reference during the run");
    }
    state.SetItemsProcessed(state.iterations() * static_cast<std::int64_t>(row.size()));
}

void scalar_lse(benchmark::State& state) {
    measure(state, skippy::log_sum_exp_scalar, skippy::log_sum_exp_scalar);
}

void tiled_lse(benchmark::State& state) {
    measure(state, skippy::log_sum_exp, skippy::log_sum_exp_scalar);
}

void scalar_entropy(benchmark::State& state) {
    measure(state, skippy::logit_entropy_scalar, skippy::logit_entropy_scalar);
}

void tiled_entropy(benchmark::State& state) {
    measure(state, skippy::logit_entropy, skippy::logit_entropy_scalar);
}

} // namespace

BENCHMARK(scalar_lse)->Name("LogSumExp/Scalar")->Arg(kSizes[0])->Arg(kSizes[1]);
BENCHMARK(tiled_lse)->Name("LogSumExp/Tiled")->Arg(kSizes[0])->Arg(kSizes[1]);
BENCHMARK(scalar_entropy)->Name("LogitEntropy/TwoPassScalar")->Arg(kSizes[0])->Arg(kSizes[1]);
BENCHMARK(tiled_entropy)->Name("LogitEntropy/TiledSinglePass")->Arg(kSizes[0])->Arg(kSizes[1]);
