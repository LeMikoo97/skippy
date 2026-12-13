#include "logprobs.h"

#include "logit_math.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <functional>
#include <limits>
#include <optional>
#include <ranges>
#include <span>
#include <utility>

namespace skippy {
namespace {

// The widest row whose entries a Token can name.
constexpr std::size_t kTokenRange =
    static_cast<std::size_t>(std::numeric_limits<std::int32_t>::max());

// One candidate while the pass runs. Its logit travels with it, so the
// native comparison against `logits[top[at - 1].token]` never re-reads the
// row.
struct Candidate {
    float logit;
    std::size_t index;
};

// The native bounded insertion (src/skippy/logprobs.cpp): `top.first(count)`
// is sorted, most likely first, and a logit no better than the k-th best is
// skipped, as almost every logit is. An equal logit goes after the ones
// already listed, so the smaller token id keeps the lower slot.
void insert_candidate(std::span<Candidate> top, std::size_t& count, Candidate candidate) noexcept {
    if (count == top.size() && candidate.logit <= top[count - 1].logit) return;
    const std::size_t slot = count < top.size() ? count++ : top.size() - 1;
    const std::span<Candidate> sorted = top.first(slot);
    // First entry strictly below the candidate: one with an equal logit stays ahead.
    const std::size_t at = static_cast<std::size_t>( // bounded by kMaxTopLogprobs
        std::ranges::upper_bound(sorted, candidate.logit, std::ranges::greater{},
                                 &Candidate::logit) -
        sorted.begin());
    // [at, slot) moves one slot right; the evicted k-th best is overwritten.
    std::ranges::move_backward(
        top.subspan(at, slot - at),
        top.begin() + static_cast<std::ptrdiff_t>(slot + 1)); // bounded by kMaxTopLogprobs
    top[at] = candidate;
}

// log P(token) under the row's raw distribution: its logit against the normaliser.
[[nodiscard]] float log_probability(float logit, double normalizer) noexcept {
    return static_cast<float>(static_cast<double>(logit) - normalizer);
}

// One pass over the row for the `wanted` most likely tokens, then their log
// probabilities. A row with fewer unmasked entries than `wanted` lists masked
// tokens too, at -infinity, as the native recording does.
void record_top(std::span<const float> logits, std::uint32_t wanted, TokenLogprobs& entry,
                double normalizer) noexcept {
    std::array<Candidate, kMaxTopLogprobs> candidates{};
    std::size_t count = 0;
    const std::span<Candidate> window = std::span<Candidate>{candidates}.first(wanted);
    std::ranges::for_each(std::views::iota(std::size_t{0}, logits.size()), [&](std::size_t index) {
        insert_candidate(window, count, Candidate{.logit = logits[index], .index = index});
    });
    entry.top_count = static_cast<std::uint32_t>(count); // bounded by kMaxTopLogprobs
    std::ranges::transform(std::span<const Candidate>{candidates}.first(count), entry.top.begin(),
                           [&](const Candidate& candidate) {
                               // bounded by kTokenRange
                               const auto id = static_cast<std::int32_t>(
                                   candidate.index); // bounded by kTokenRange
                               return TokenLogprob{
                                   .token = Token{id},
                                   .logprob = log_probability(candidate.logit, normalizer),
                               };
                           });
}

} // namespace

std::expected<TokenLogprobs, LogprobError>
compute_token_logprobs(std::span<const float> logits, Token sampled,
                       TopLogprobCount top_count) noexcept {
    const std::int32_t token = std::to_underlying(sampled);
    if (logits.empty()) return std::unexpected(LogprobError::EmptyLogits);
    // A row wider than a Token can address has entries no token id names; the
    // check also bounds every index the alternatives record below.
    if (token < 0 || logits.size() > kTokenRange) {
        return std::unexpected(LogprobError::TokenOutOfRange);
    }
    const auto token_index = static_cast<std::size_t>(token); // bounded by token >= 0
    if (token_index >= logits.size()) {
        return std::unexpected(LogprobError::TokenOutOfRange);
    }
    const std::optional<double> normalizer = log_sum_exp(logits);
    if (!normalizer) return std::unexpected(LogprobError::NonFiniteLogits);

    TokenLogprobs entry;
    entry.token = sampled;
    entry.logprob = log_probability(logits[token_index], *normalizer);
    // NOLINTNEXTLINE(skippy-no-throwing-accessor): TopLogprobCount::value() is constexpr noexcept, not std::expected::value()
    const std::uint32_t wanted = top_count.value();
    if (wanted > 0) record_top(logits, wanted, entry, *normalizer);
    return entry;
}

} // namespace skippy
