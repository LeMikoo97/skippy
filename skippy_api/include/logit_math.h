#pragma once

// Log-sum-exp and softmax entropy of one full-vocabulary logits row. The
// scalar functions are the double-precision two-pass reference; the tiled
// functions stream the row through 4,096-float stack tiles with no heap
// allocation (Accelerate on Apple platforms, portable C++23 elsewhere).
// Masked (-infinity) logits are valid row entries; an empty row, a NaN,
// +infinity or an entirely masked row yields nullopt.
//
// The tiled shift (logit - max) is float32: that holds the tiled functions
// to ~1.5e-6 of the reference in the adversarial worst case (opposite-sign
// cancellation over 256k logits) and below 1e-6 on standard and peaked rows.
//
// No dependency on any native library.

#include <cstddef>
#include <optional>
#include <span>

namespace skippy {

/// Natural-log normaliser of the row and the Shannon entropy, in nats, of
/// the softmax it induces (zero for a single unmasked logit).
struct LogitEntropy {
    double log_sum_exp = 0.0;
    double entropy = 0.0;
};

/// Double-precision two-pass reference, the oracle the tiled paths are held to.
[[nodiscard]] std::optional<double> log_sum_exp_scalar(std::span<const float> logits) noexcept;
[[nodiscard]] std::optional<LogitEntropy>
logit_entropy_scalar(std::span<const float> logits) noexcept;

/// The platform's tiled path: Accelerate (vDSP + vvexpf) on Apple platforms,
/// the portable tiles elsewhere.
[[nodiscard]] std::optional<double> log_sum_exp(std::span<const float> logits) noexcept;
[[nodiscard]] std::optional<LogitEntropy> logit_entropy(std::span<const float> logits) noexcept;

namespace detail {

/// The portable 4,096-float stack tiles, on every platform: the reference
/// the build-selected kernel (src/platform/) is held to, and the spelling a
/// future SIMD exp on another platform must agree with.
[[nodiscard]] std::optional<double> log_sum_exp_portable(std::span<const float> logits) noexcept;
[[nodiscard]] std::optional<LogitEntropy>
logit_entropy_portable(std::span<const float> logits) noexcept;

} // namespace detail
} // namespace skippy
