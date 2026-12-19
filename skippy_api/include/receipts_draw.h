#pragma once

// Pure C++23 replayable indexed draw for verifiable inference receipts:
// deterministic 53-bit SplitMix64 uniform over `(seed, index)` and
// softmax-normalized candidate selection walked in `Token` id order.
//
// Ownership:
//   ReceiptDrawError       a value
//   ReceiptDrawSeed        a value: 32-bit draw seed
//   ReceiptDrawIndex       a value: 64-bit draw index (low 32 bits enter the PRNG)
//   ReceiptDrawUniform     a value: finite double in `[0.0, 1.0)`
//   ReceiptTokenCandidate  a value: token id, logit, and normalized probability
//   Nothing here owns heap memory or borrows across calls; `receipt_draw_pick`
//   mutates the caller's `candidates` span in place to write `.p`.
//
// Threading: pure value operations; safe to call concurrently from any thread
// when callers supply disjoint `candidates` spans.
//
// Nothing here depends on llama.cpp.

#include "types.h"

#include <cmath>
#include <compare>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <span>
#include <type_traits>

namespace skippy {

/// Why an indexed receipt draw or uniform construction was refused.
enum class ReceiptDrawError : std::uint8_t {
    EmptyCandidates,
    InvalidUniform,
};

/// 32-bit seed for an indexed receipt draw.
class ReceiptDrawSeed {
public:
    [[nodiscard]] static constexpr ReceiptDrawSeed from_u32(std::uint32_t seed) noexcept {
        return ReceiptDrawSeed{seed};
    }

    [[nodiscard]] static constexpr ReceiptDrawSeed zero() noexcept { return ReceiptDrawSeed{0}; }

    [[nodiscard]] constexpr std::uint32_t value() const noexcept { return seed_; }

    friend constexpr bool operator==(ReceiptDrawSeed, ReceiptDrawSeed) = default;

private:
    explicit constexpr ReceiptDrawSeed(std::uint32_t seed) noexcept : seed_{seed} {}
    std::uint32_t seed_;
};

static_assert(!std::is_default_constructible_v<ReceiptDrawSeed>);
static_assert(!std::is_constructible_v<ReceiptDrawSeed, std::uint32_t>);
static_assert(std::is_trivially_copyable_v<ReceiptDrawSeed>);

/// 64-bit token position index for an indexed receipt draw (masked to 32 bits in PRNG).
class ReceiptDrawIndex {
public:
    [[nodiscard]] static constexpr ReceiptDrawIndex from_u64(std::uint64_t index) noexcept {
        return ReceiptDrawIndex{index};
    }

    [[nodiscard]] static constexpr ReceiptDrawIndex zero() noexcept { return ReceiptDrawIndex{0}; }

    [[nodiscard]] constexpr std::uint64_t value() const noexcept { return index_; }

    friend constexpr bool operator==(ReceiptDrawIndex, ReceiptDrawIndex) = default;
    friend constexpr auto operator<=>(ReceiptDrawIndex, ReceiptDrawIndex) = default;

private:
    explicit constexpr ReceiptDrawIndex(std::uint64_t index) noexcept : index_{index} {}
    std::uint64_t index_;
};

static_assert(!std::is_default_constructible_v<ReceiptDrawIndex>);
static_assert(!std::is_constructible_v<ReceiptDrawIndex, std::uint64_t>);
static_assert(std::is_trivially_copyable_v<ReceiptDrawIndex>);

/// Validated finite uniform draw value in `[0.0, 1.0)`.
class ReceiptDrawUniform {
public:
    /// Returns `InvalidUniform` when `u` is non-finite, `< 0.0`, or `>= 1.0`.
    [[nodiscard]] static std::expected<ReceiptDrawUniform, ReceiptDrawError>
    make(double u) noexcept {
        if (!std::isfinite(u) || u < 0.0 || u >= 1.0) {
            return std::unexpected(ReceiptDrawError::InvalidUniform);
        }
        return ReceiptDrawUniform{u == 0.0 ? 0.0 : u};
    }

    /// Constructs a uniform from the low 53 bits of `bits` scaled by `2^-53`.
    [[nodiscard]] static constexpr ReceiptDrawUniform from_u53_bits(std::uint64_t bits) noexcept {
        constexpr std::uint64_t kMask53 = (std::uint64_t{1} << 53U) - 1;
        return ReceiptDrawUniform{static_cast<double>(bits & kMask53) * 0x1.0p-53};
    }

    [[nodiscard]] constexpr double value() const noexcept { return value_; }

    friend constexpr bool operator==(ReceiptDrawUniform, ReceiptDrawUniform) = default;
    friend constexpr auto operator<=>(ReceiptDrawUniform, ReceiptDrawUniform) = default;

private:
    explicit constexpr ReceiptDrawUniform(double u) noexcept : value_{u} {}
    double value_;
};

static_assert(!std::is_default_constructible_v<ReceiptDrawUniform>);
static_assert(!std::is_constructible_v<ReceiptDrawUniform, double>);
static_assert(std::is_trivially_copyable_v<ReceiptDrawUniform>);

/// One candidate token with its logit and normalized probability.
struct ReceiptTokenCandidate {
    Token id{0};
    float logit = 0.0F;
    float p = 0.0F;
};

static_assert(std::is_trivially_copyable_v<ReceiptTokenCandidate>);

/// Computes the 53-bit SplitMix64 uniform in `[0, 1)` for `(seed, index)` (low 32 bits of `index`).
[[nodiscard]] ReceiptDrawUniform receipt_draw_uniform(ReceiptDrawSeed seed,
                                                      ReceiptDrawIndex index) noexcept;

/// Picks the index in `candidates` whose running softmax weight in `Token` id order first passes
/// `uniform * total` (or the highest token id if none), normalizing `.p` in place.
[[nodiscard]] std::expected<std::size_t, ReceiptDrawError>
receipt_draw_pick(std::span<ReceiptTokenCandidate> candidates, ReceiptDrawUniform uniform);

} // namespace skippy
