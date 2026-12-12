#pragma once

// Strong typed sequence and position-range selectors that ban raw `-1`
// sentinels above the llama.cpp C ABI (`C3` in LLAMA-UPGRADE-PATH.md).
//
// Ownership: pure value types (`std::is_trivially_copyable_v`); no pointers,
// no allocations, and no dependency on llama.cpp.

#include "types.h"

#include <compare>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <type_traits>
#include <utility>
#include <variant>

namespace skippy {

/// Non-negative sequence identifier (`>= 0`), proven at construction by `parse()`.
class ValidSequenceId {
public:
    [[nodiscard]] static constexpr std::optional<ValidSequenceId> parse(std::int32_t raw) noexcept {
        if (raw < 0) return std::nullopt;
        return ValidSequenceId{raw};
    }

    [[nodiscard]] static constexpr std::optional<ValidSequenceId> parse(SequenceId id) noexcept {
        return parse(std::to_underlying(id));
    }

    [[nodiscard]] static constexpr ValidSequenceId zero() noexcept { return ValidSequenceId{0}; }

    [[nodiscard]] constexpr std::int32_t raw() const noexcept { return id_; }
    [[nodiscard]] constexpr SequenceId as_sequence_id() const noexcept { return SequenceId{id_}; }

    friend constexpr bool operator==(ValidSequenceId, ValidSequenceId) = default;
    friend constexpr auto operator<=>(ValidSequenceId, ValidSequenceId) = default;

private:
    explicit constexpr ValidSequenceId(std::int32_t id) noexcept : id_(id) {}
    std::int32_t id_;
};

static_assert(!std::is_default_constructible_v<ValidSequenceId>);
static_assert(!std::is_constructible_v<ValidSequenceId, std::int32_t>);
static_assert(!std::is_constructible_v<ValidSequenceId, SequenceId>);
static_assert(std::is_trivially_copyable_v<ValidSequenceId>);

/// Explicit tag denoting every sequence in a context (replaces `-1` at the ABI).
struct AllSequences {
    friend constexpr bool operator==(AllSequences, AllSequences) = default;
};

/// Explicit tagged selector: either one validated sequence or `AllSequences`.
class SequenceTarget {
public:
    [[nodiscard]] static constexpr SequenceTarget one(ValidSequenceId seq) noexcept {
        return SequenceTarget{seq};
    }

    [[nodiscard]] static constexpr SequenceTarget all() noexcept {
        return SequenceTarget{AllSequences{}};
    }

    [[nodiscard]] constexpr bool is_all() const noexcept {
        return std::holds_alternative<AllSequences>(value_);
    }

    [[nodiscard]] constexpr std::optional<ValidSequenceId> sequence() const noexcept {
        if (is_all()) return std::nullopt;
        return *std::get_if<ValidSequenceId>(&value_);
    }

    friend constexpr bool operator==(SequenceTarget, SequenceTarget) = default;

private:
    explicit constexpr SequenceTarget(std::variant<ValidSequenceId, AllSequences> value) noexcept
        : value_(value) {}

    std::variant<ValidSequenceId, AllSequences> value_;
};

static_assert(!std::is_default_constructible_v<SequenceTarget>);
static_assert(!std::is_constructible_v<SequenceTarget, std::int32_t>);
static_assert(std::is_trivially_copyable_v<SequenceTarget>);

/// Non-negative token position (`>= 0`), proven at construction by `parse()`.
class TokenPosition {
public:
    [[nodiscard]] static constexpr std::optional<TokenPosition> parse(std::int32_t raw) noexcept {
        if (raw < 0) return std::nullopt;
        return TokenPosition{raw};
    }

    [[nodiscard]] static constexpr TokenPosition zero() noexcept { return TokenPosition{0}; }

    [[nodiscard]] constexpr std::int32_t raw() const noexcept { return pos_; }
    [[nodiscard]] constexpr std::size_t as_size() const noexcept {
        return static_cast<std::size_t>(pos_); // bounded by: TokenPosition invariant pos_ >= 0
    }

    friend constexpr bool operator==(TokenPosition, TokenPosition) = default;
    friend constexpr auto operator<=>(TokenPosition, TokenPosition) = default;

private:
    explicit constexpr TokenPosition(std::int32_t pos) noexcept : pos_(pos) {}
    std::int32_t pos_;
};

static_assert(!std::is_default_constructible_v<TokenPosition>);
static_assert(!std::is_constructible_v<TokenPosition, std::int32_t>);
static_assert(std::is_trivially_copyable_v<TokenPosition>);

/// Explicit tag denoting an unbounded interval upper bound (replaces `-1` at the ABI).
struct UnboundedEnd {
    friend constexpr bool operator==(UnboundedEnd, UnboundedEnd) = default;
};

/// Half-open token position range `[start, end)` or unbounded tail `[start, inf)` or `all()`.
class PositionRange {
public:
    using EndBound = std::variant<TokenPosition, UnboundedEnd>;

    [[nodiscard]] static constexpr PositionRange all() noexcept {
        return PositionRange{std::nullopt, UnboundedEnd{}};
    }

    [[nodiscard]] static constexpr PositionRange from(TokenPosition start) noexcept {
        return PositionRange{start, UnboundedEnd{}};
    }

    [[nodiscard]] static constexpr std::optional<PositionRange>
    between(TokenPosition start, TokenPosition end) noexcept {
        if (end < start) return std::nullopt;
        return PositionRange{start, end};
    }

    [[nodiscard]] constexpr std::optional<TokenPosition> start() const noexcept { return start_; }
    [[nodiscard]] constexpr EndBound end() const noexcept { return end_; }
    [[nodiscard]] constexpr std::optional<TokenPosition> end_position() const noexcept {
        if (std::holds_alternative<UnboundedEnd>(end_)) return std::nullopt;
        return *std::get_if<TokenPosition>(&end_);
    }

    friend constexpr bool operator==(PositionRange, PositionRange) = default;

private:
    constexpr PositionRange(std::optional<TokenPosition> start, EndBound end) noexcept
        : start_(start), end_(end) {}

    std::optional<TokenPosition> start_;
    EndBound end_;
};

static_assert(!std::is_default_constructible_v<PositionRange>);
static_assert(!std::is_constructible_v<PositionRange, std::int32_t, std::int32_t>);
static_assert(std::is_trivially_copyable_v<PositionRange>);

} // namespace skippy
