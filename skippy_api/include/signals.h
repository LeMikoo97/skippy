#pragma once

// Per-token generation uncertainty and rolling-window summary signals: the pure
// half of the native signal computation (src/skippy/sampling.cpp and
// src/skippy/session.cpp). `compute_token_signal` delegates softmax entropy
// and log-sum-exp normalisation to `logit_math.h`'s L1-tiled path (Accelerate
// on Apple platforms, portable tiles elsewhere) and records the top-1 and
// top-2 tokens with the legacy smaller-token-id tie-break.
//
// Value types only: nothing here owns or borrows. Every function is a pure
// function of its arguments and may be called from any thread.
//
// No dependency on any native library.

#include "types.h"

#include <cstdint>
#include <expected>
#include <span>
#include <type_traits>

namespace skippy {

/// Entropy threshold (in nats) above which a token counts as high-entropy in
/// `summarize_signal_window`.
inline constexpr float kHighEntropyThreshold = 4.0F;

/// Why a logits row or signal history yielded no signal.
enum class SignalError : std::uint8_t {
    /// The logits row is empty or wider than a `Token` can address.
    EmptyLogits,
    /// The logits row holds a NaN or +infinity entry, or every entry is masked.
    NonFiniteLogits,
    /// The requested rolling window size is zero.
    ZeroWindowSize,
    /// The token signal history is empty.
    EmptyHistory,
};

/// Non-zero trailing window size in tokens. Proven by `make`, so downstream
/// aggregation never divides by zero or clamps a zero request.
class SignalWindowSize {
public:
    /// Returns `ZeroWindowSize` when `count == 0`.
    [[nodiscard]] static constexpr std::expected<SignalWindowSize, SignalError>
    make(std::uint32_t count) noexcept {
        if (count == 0) return std::unexpected(SignalError::ZeroWindowSize);
        return SignalWindowSize{count};
    }

    [[nodiscard]] constexpr std::uint32_t value() const noexcept { return count_; }

    [[nodiscard]] friend constexpr bool operator==(const SignalWindowSize& lhs,
                                                   const SignalWindowSize& rhs) noexcept {
        return lhs.count_ == rhs.count_;
    }

private:
    explicit constexpr SignalWindowSize(std::uint32_t count) noexcept : count_{count} {}
    std::uint32_t count_;
};

static_assert(!std::is_default_constructible_v<SignalWindowSize>);
static_assert(!std::is_constructible_v<SignalWindowSize, std::uint32_t>);
static_assert(std::is_trivially_copyable_v<SignalWindowSize>); // a Value (TYPE-RULES.md 3.1)

/// Uncertainty and top-2 probability margin for one decoded logits row.
struct TokenSignal {
    float entropy = 0.0F;
    float top_logprob = 0.0F;
    float second_logprob = 0.0F;
    float margin = 0.0F;
    Token top_token{0};
    Token second_token{0};
};

static_assert(std::is_trivially_copyable_v<TokenSignal>); // a Value (TYPE-RULES.md 3.1)

/// Aggregated uncertainty and repetition statistics over a trailing window.
struct GenerationSignalWindow {
    std::uint32_t token_count = 0;
    float mean_entropy = 0.0F;
    float max_entropy = 0.0F;
    float mean_margin = 0.0F;
    float min_margin = 0.0F;
    std::uint32_t high_entropy_count = 0;
    std::uint32_t repetition_count = 0;
};

static_assert(std::is_trivially_copyable_v<GenerationSignalWindow>); // a Value (TYPE-RULES.md 3.1)

/// Computes Shannon entropy (nats), top-2 log probabilities, margin, and
/// top-2 token ids for one raw vocabulary `logits` row. Ties break toward the
/// smaller token id; 1-token or single-unmasked-token rows yield `second_logprob`
/// of `-infinity` and `margin` of `+infinity`.
[[nodiscard]] std::expected<TokenSignal, SignalError>
compute_token_signal(std::span<const float> logits) noexcept;

/// Aggregates uncertainty over the trailing `min(window.value(), signals.size())`
/// signals and counts adjacent equal tokens over the trailing
/// `min(window.value(), recent_tokens.size())` tokens.
[[nodiscard]] std::expected<GenerationSignalWindow, SignalError>
summarize_signal_window(std::span<const TokenSignal> signals, std::span<const Token> recent_tokens,
                        SignalWindowSize window) noexcept;

} // namespace skippy
