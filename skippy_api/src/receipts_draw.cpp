#include "receipts_draw.h"

#include "skippy/narrow.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <functional>
#include <iterator>
#include <limits>
#include <numeric>
#include <optional>
#include <ranges>
#include <span>
#include <utility>
#include <vector>

namespace skippy {
namespace {

// Up to this many candidates are ordered by a sort; more use a direct token-id
// table, which costs the same whatever order the candidates arrive in.
constexpr std::size_t kSortedMax = 4096;
constexpr std::size_t kMaxTableSlots = std::size_t{1} << 22U;

struct BestLogit {
    float value;
};

// Softmax weight against `best`. Masked (-infinity) candidates weigh 0.
[[nodiscard]] double candidate_weight(float logit, BestLogit best) noexcept {
    const double w = std::exp(static_cast<double>(logit) - static_cast<double>(best.value));
    return std::isfinite(w) ? w : 0.0;
}

// Returns candidate indices in ascending `Token` id order.
[[nodiscard]] std::vector<std::uint32_t>
indices_by_token_id(std::span<const ReceiptTokenCandidate> candidates) {
    std::vector<std::uint32_t> order(candidates.size());
    std::ranges::iota(order, std::uint32_t{0});

    const bool strictly_ascending =
        std::ranges::adjacent_find(
            candidates, [](const ReceiptTokenCandidate& a, const ReceiptTokenCandidate& b) {
                return std::to_underlying(a.id) >= std::to_underlying(b.id);
            }) == candidates.end();
    if (strictly_ascending) return order;

    const auto max_it = std::ranges::max_element(
        candidates, {}, [](const ReceiptTokenCandidate& c) { return std::to_underlying(c.id); });
    const auto min_it = std::ranges::min_element(
        candidates, {}, [](const ReceiptTokenCandidate& c) { return std::to_underlying(c.id); });
    const std::optional<std::size_t> top_size = narrow<std::size_t>(std::to_underlying(max_it->id));
    const bool all_non_negative = std::to_underlying(min_it->id) >= 0;

    constexpr std::uint32_t kEmptySlot = std::numeric_limits<std::uint32_t>::max();
    const bool use_sort =
        candidates.size() <= kSortedMax || candidates.size() >= kEmptySlot || !all_non_negative ||
        !top_size.has_value() || *top_size >= kMaxTableSlots ||
        *top_size > (candidates.size() <= std::numeric_limits<std::size_t>::max() / 4
                         ? candidates.size() * 4
                         : std::numeric_limits<std::size_t>::max());
    if (use_sort) {
        std::ranges::sort(
            order, {}, [&](std::uint32_t idx) { return std::to_underlying(candidates[idx].id); });
        return order;
    }

    std::vector<std::uint32_t> slots(*top_size + 1, kEmptySlot);
    std::ranges::for_each(
        std::views::iota(std::size_t{0}, candidates.size()), [&](std::size_t idx) {
            const auto slot_idx = static_cast<std::size_t>(
                std::to_underlying(candidates[idx].id)); // bounded by: all_non_negative
            const auto u_idx =
                static_cast<std::uint32_t>(idx); // bounded by: candidates.size() < kEmptySlot
            slots[slot_idx] = u_idx;
        });
    order.clear();
    std::ranges::copy(slots |
                          std::views::filter([](std::uint32_t slot) { return slot != kEmptySlot; }),
                      std::back_inserter(order));
    return order;
}

} // namespace

ReceiptDrawUniform receipt_draw_uniform(ReceiptDrawSeed seed, ReceiptDrawIndex index) noexcept {
    // NOLINTNEXTLINE(skippy-no-throwing-accessor): ReceiptDrawSeed::value() is constexpr noexcept, not std::expected::value()
    const std::uint64_t seed_bits = static_cast<std::uint64_t>(seed.value()) << 32U;
    // NOLINTNEXTLINE(skippy-no-throwing-accessor): ReceiptDrawIndex::value() is constexpr noexcept, not std::expected::value()
    const std::uint64_t index_bits = index.value() & 0xFFFF'FFFFULL;
    std::uint64_t x = seed_bits | index_bits;
    x += 0x9E37'79B9'7F4A'7C15ULL;
    x = (x ^ (x >> 30U)) * 0xBF58'476D'1CE4'E5B9ULL;
    x = (x ^ (x >> 27U)) * 0x94D0'49BB'1331'11EBULL;
    x ^= x >> 31U;
    return ReceiptDrawUniform::from_u53_bits(x >> 11U);
}

std::expected<std::size_t, ReceiptDrawError>
receipt_draw_pick(std::span<ReceiptTokenCandidate> candidates, ReceiptDrawUniform uniform) {
    if (candidates.empty()) return std::unexpected(ReceiptDrawError::EmptyCandidates);

    constexpr float kNegInf = -std::numeric_limits<float>::infinity();
    const float best = std::ranges::fold_left(
        candidates, kNegInf, [](float cur_best, const ReceiptTokenCandidate& candidate) {
            return (std::isfinite(candidate.logit) && candidate.logit > cur_best) ? candidate.logit
                                                                                  : cur_best;
        });

    std::vector<double> weights(candidates.size());
    std::ranges::transform(candidates, weights.begin(),
                           [best = BestLogit{best}](const ReceiptTokenCandidate& candidate) {
                               return candidate_weight(candidate.logit, best);
                           });
    const double total = std::ranges::fold_left(weights, 0.0, std::plus<>{});
    std::ranges::for_each(std::views::zip(candidates, weights), [total](auto&& pair) {
        auto&& [candidate, w] = pair;
        candidate.p = total > 0.0 ? static_cast<float>(w / total) : 0.0F;
    });

    const std::vector<std::uint32_t> order = indices_by_token_id(candidates);
    // NOLINTNEXTLINE(skippy-no-throwing-accessor): ReceiptDrawUniform::value() is constexpr noexcept, not std::expected::value()
    const double target = uniform.value() * total;
    double running = 0.0;
    const auto picked = std::ranges::find_if(order, [&](std::uint32_t idx) {
        running += weights[idx];
        return running > target;
    });
    return picked != order.end() ? std::size_t{*picked} : std::size_t{order.back()};
}

} // namespace skippy
