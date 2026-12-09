#pragma once

// Per-token log probabilities from one full-vocabulary logits row: the pure
// half of the native per-token logprobs recording (model_support/0010,
// src/skippy/logprobs.cpp). `compute_token_logprobs` is the row arithmetic
// `skippy_record_token_logprobs` performs after a decode, over the model's
// raw distribution: softmax of the logits at temperature 1, before penalties,
// truncation or temperature.
//
// The normaliser is `logit_math.h`'s tiled log-sum-exp (Accelerate on Apple
// platforms, portable tiles elsewhere), so a 248k row streams through L1
// instead of two scalar passes. Masked (-infinity) logits are valid row
// entries and keep the native meaning: a masked token, sampled or listed
// among the alternatives, records -infinity. A NaN, +infinity or an entirely
// masked row is rejected instead, and nothing is recorded for it.
//
// Value types only: nothing here owns or borrows. `TokenLogprobs` holds its
// alternatives inline (`kMaxTopLogprobs` at most), so a result crosses the
// bridge as a plain struct. Every function is a pure function of its
// arguments and may be called from any thread.
//
// No dependency on any native library.

#include "types.h"

#include "skippy/poison.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <span>
#include <type_traits>

namespace skippy {

/// Most alternatives recorded per token (OpenAI's top_logprobs limit, and the
/// native SKIPPY_MAX_TOP_LOGPROBS).
inline constexpr std::uint32_t kMaxTopLogprobs = 20;

/// Why a logits row yielded no log probabilities.
enum class LogprobError : std::uint8_t {
    /// The row is empty: there is no distribution to normalise.
    EmptyLogits,
    /// The sampled token is negative, is not in the row, or the row is wider
    /// than a `Token` can address.
    TokenOutOfRange,
    /// More alternatives were requested than `kMaxTopLogprobs`.
    TopCountTooLarge,
    /// The row holds a NaN or +infinity entry, or every entry is masked.
    NonFiniteLogits,
};

/// How many alternatives to record with a token's log probability: none (0)
/// up to `kMaxTopLogprobs`. The bound is proven by `make`, so a request the
/// row cannot honour is refused where it enters, not clamped or wrapped.
class TopLogprobCount {
public:
    /// `count` alternatives, or `TopCountTooLarge` past `kMaxTopLogprobs`.
    [[nodiscard]] static constexpr std::expected<TopLogprobCount, LogprobError>
    make(std::uint32_t count) noexcept {
        if (count > kMaxTopLogprobs) return std::unexpected(LogprobError::TopCountTooLarge);
        return TopLogprobCount{count};
    }

    [[nodiscard]] constexpr std::uint32_t value() const noexcept { return count_; }

    [[nodiscard]] friend constexpr bool operator==(const TopLogprobCount& lhs,
                                                   const TopLogprobCount& rhs) noexcept {
        return lhs.count_ == rhs.count_;
    }

private:
    explicit constexpr TopLogprobCount(std::uint32_t count) noexcept : count_{count} {}
    std::uint32_t count_;
};

static_assert(!std::is_default_constructible_v<TopLogprobCount>);
static_assert(!std::is_constructible_v<TopLogprobCount, std::uint32_t>);
static_assert(std::is_trivially_copyable_v<TopLogprobCount>); // a Value (TYPE-RULES.md 3.1)

/// One alternative token and its log probability.
struct TokenLogprob {
    Token token;
    float logprob;
};

/// The log probabilities recorded for one sampled token.
struct TokenLogprobs {
    /// The sampled token.
    Token token{0};
    /// Its log probability under the row's raw distribution; -infinity when
    /// the token was masked.
    float logprob = 0.0F;
    /// The most likely alternatives, best first; the first `top_count` are
    /// valid. Ties keep the smaller token id first.
    std::array<TokenLogprob, kMaxTopLogprobs> top{};
    std::uint32_t top_count = 0;

    /// View into `top`.
    [[nodiscard]] std::span<const TokenLogprob> top_entries() const& noexcept {
        return std::span<const TokenLogprob>{top}.first(
            std::min<std::size_t>(top_count, top.size()));
    }
    [[nodiscard]] std::span<const TokenLogprob> top_entries() const&& SKIPPY_DELETE(
        "a temporary cannot hand out the top entries it borrows; name the result first");
};

static_assert(std::is_trivially_copyable_v<TokenLogprob>);  // a Value (TYPE-RULES.md 3.1)
static_assert(std::is_trivially_copyable_v<TokenLogprobs>); // a Value (TYPE-RULES.md 3.1)

/// log P(`sampled`) under `logits`, with the `top_count` most likely
/// alternatives. The alternatives are ordered by logit, most likely first,
/// and an equal logit keeps the smaller token id first, as the native
/// recording orders them. Rejections leave nothing to read: an empty row, a
/// `sampled` token outside the row, and a NaN, +infinity or entirely masked
/// row, which `log_sum_exp` refuses.
[[nodiscard]] std::expected<TokenLogprobs, LogprobError>
compute_token_logprobs(std::span<const float> logits, Token sampled,
                       TopLogprobCount top_count) noexcept;

} // namespace skippy
