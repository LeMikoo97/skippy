#pragma once

// The cache-based N-gram proposer of llama.cpp's `common/ngram-cache.cpp`, in
// the shape the staged runtime's `skippy_ngram_cache_*` entry points ran it:
// one count table over the committed history (the legacy `context`), with the
// `dynamic` and `static` tables left empty. Drafting therefore takes the lax
// thresholds, validates nothing against a static table, and breaks a tie
// between equally frequent successors by whichever token the count table
// visits first - the legacy order, kept by keeping the legacy key, hash and
// container as they are.
//
// Ownership:
//   NgramWindow  a value: the match window, both ends in [kNgramMin, kNgramMax]
//   NgramCache   owns the committed history and the count table derived from
//                it; borrows nothing
//
// Threading: `NgramCache` is *not thread-affine; serialise calls*: it may move
// to another thread, and its owner serialises every call on it.
//
// Nothing here depends on llama.cpp.

#include "types.h"

#include <algorithm>
#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <functional>
#include <limits>
#include <optional>
#include <span>
#include <type_traits>
#include <unordered_map>
#include <utility>
#include <vector>

namespace skippy {

inline constexpr std::uint16_t kNgramMin = 1;
inline constexpr std::uint16_t kNgramMax = 4;

/// A history shorter than this, continuation prefix included, drafts nothing.
inline constexpr std::size_t kNgramStaticMinHistory = 2;

enum class NgramError : std::uint8_t { InvalidWindow, HistoryOverflow };

/// The n-gram sizes an N-gram cache matches: `min()..=max()` tokens.
class NgramWindow {
public:
    // NOLINTNEXTLINE(bugprone-easily-swappable-parameters): the bounded value's one entrance spells its two bounds in order; every other place holds the value
    [[nodiscard]] static std::expected<NgramWindow, NgramError>
    make(std::uint16_t min_len, std::uint16_t max_len) noexcept;

    [[nodiscard]] constexpr std::uint16_t min() const noexcept { return min_; }
    [[nodiscard]] constexpr std::uint16_t max() const noexcept { return max_; }

private:
    // NOLINTNEXTLINE(bugprone-easily-swappable-parameters): private constructor called solely by NgramWindow::make in validated (min, max) order
    constexpr NgramWindow(std::uint16_t min_len, std::uint16_t max_len) noexcept
        : min_(min_len), max_(max_len) {}

    std::uint16_t min_;
    std::uint16_t max_;
};

// Pins (TYPE-RULES.md §3.4): a window is a value that is only ever made
// through `make`, so an unchecked pair of bounds cannot be spelled.
static_assert(!std::is_default_constructible_v<NgramWindow>);
static_assert(!std::is_constructible_v<NgramWindow, std::uint16_t, std::uint16_t>);
static_assert(std::is_trivially_copyable_v<NgramWindow>);

namespace detail {

/// The pad behind an n-gram shorter than `kNgramMax`; never a vocabulary
/// token. A history that held one anyway would share keys with the pad, as it
/// did in the legacy table.
inline constexpr std::int32_t kNullToken = -1;

/// An n-gram key: `kNgramMax` token slots, padded with `kNullToken`.
using Ngram = std::array<std::int32_t, kNgramMax>;

/// The legacy key hash, bit for bit: `token * 11400714819323198485llu` per
/// slot, XOR-folded. The token reaches the multiply sign-extended, exactly as
/// the integer promotion did it; XOR does not care about the fold's order.
constexpr std::size_t hash_slot(std::int32_t token) noexcept {
    constexpr std::uint64_t kFibonacci = 11400714819323198485ULL;
    return std::bit_cast<std::uint64_t>(static_cast<std::int64_t>(token)) * kFibonacci;
}

struct NgramHash {
    [[nodiscard]] constexpr std::size_t operator()(const Ngram& ngram) const noexcept {
        return std::ranges::fold_left(
            ngram, std::size_t{0},
            [](std::size_t hash, std::int32_t slot) { return hash ^ hash_slot(slot); });
    }
};

/// The legacy successor table hashed its `int32_t` token with `std::hash`;
/// the same buckets keep the same visiting order.
struct TokenHash {
    [[nodiscard]] std::size_t operator()(Token token) const noexcept {
        return std::hash<std::int32_t>{}(std::to_underlying(token));
    }
};

/// How often each token followed one n-gram.
using SuccessorCounts = std::unordered_map<Token, std::int32_t, TokenHash>;
using NgramCounts = std::unordered_map<Ngram, SuccessorCounts, NgramHash>;

/// The legacy guard on both `reset` and `append`: the count table indexes the
/// history with a 32-bit int, so a history that would outgrow one is refused.
[[nodiscard]] constexpr bool ngram_history_fits(std::size_t held, std::size_t added) noexcept {
    constexpr auto kMostIndexed =
        static_cast<std::size_t>(std::numeric_limits<std::int32_t>::max());
    return added <= kMostIndexed && held <= kMostIndexed - added;
}

} // namespace detail

/// Drafts continuations of a committed token history from the history's own
/// n-grams: the most frequent successor of the longest n-gram that matches,
/// when it clears llama.cpp's threshold for that n-gram's size.
class NgramCache {
public:
    explicit NgramCache(NgramWindow window) noexcept;

    NgramCache(const NgramCache&) = delete;
    NgramCache& operator=(const NgramCache&) = delete;
    NgramCache(NgramCache&&) noexcept = default;
    NgramCache& operator=(NgramCache&&) noexcept = default;
    ~NgramCache() = default;

    /// Forgets everything and counts the n-grams of `history`.
    [[nodiscard]] std::expected<void, NgramError> reset(std::span<const Token> history);

    /// Counts the n-grams that end in `committed`, extending the history:
    /// every count a `reset` on the extended history would have is in place.
    [[nodiscard]] std::expected<void, NgramError> append(std::span<const Token> committed);

    /// Writes up to `out_draft.size()` tokens that continue
    /// `history ++ continuation_prefix` into `out_draft`, and returns how
    /// many: each drafted token extends the sequence the next is drafted
    /// from. Nothing is copied - the history, the prefix and the draft
    /// written so far are read where they lie - and nothing is allocated.
    /// An empty draft or history, or fewer than `kNgramStaticMinHistory`
    /// tokens of history and prefix together, draft nothing.
    [[nodiscard]] std::size_t draft_after(std::span<const Token> continuation_prefix,
                                          std::span<Token> out_draft) const noexcept;

    /// The same draft, at most `max_draft` tokens, in a vector of its own.
    [[nodiscard]] std::vector<Token> draft_after(std::span<const Token> continuation_prefix,
                                                 std::uint16_t max_draft) const;

private:
    /// The sequence a draft continues: the history, then the caller's
    /// provisional prefix, then the tokens drafted so far. The legacy read it
    /// through one concatenated copy (`get_token(inp, draft, i)`); this reads
    /// each part where it lies.
    struct Continuation {
        std::span<const Token> history;
        std::span<const Token> continuation_prefix;
        std::span<const Token> drafted;

        /// Token `index` of the sequence. Callers pass an index below the
        /// sequence's length; every caller computes one.
        [[nodiscard]] constexpr Token at(std::size_t index) const noexcept {
            if (index < history.size()) return history[index];
            index -= history.size();
            if (index < continuation_prefix.size()) return continuation_prefix[index];
            return drafted[index - continuation_prefix.size()];
        }

        /// The n-gram of `size` tokens starting at `start`, in `key`.
        void write_key(std::size_t start, std::size_t size, detail::Ngram& key) const noexcept;
    };

    /// The legacy `skippy_ngram_cache_update`, behind both `reset` (`replace`)
    /// and `append`.
    [[nodiscard]] std::expected<void, NgramError> update(std::span<const Token> tokens,
                                                         bool replace);
    void clear() noexcept;
    /// The legacy `common_ngram_cache_update`: counts the n-grams that end in
    /// the last `added` tokens of the history.
    void count_recent(std::size_t added);
    /// The legacy `try_draft` over the context table alone: what follows the
    /// `end` tokens of `sequence`, if an n-gram that ends there clears its
    /// threshold. The longest n-gram is asked first.
    [[nodiscard]] std::optional<Token> next_after(const Continuation& sequence,
                                                  std::size_t end) const noexcept;

    NgramWindow window_;
    std::vector<Token> history_;
    detail::NgramCounts context_;
};

// Pins (TYPE-RULES.md §3.4): the cache is an owner - it moves without
// throwing, cannot be copied, and releases without failing - and its hot path
// cannot throw, so it allocates nothing.
static_assert(std::is_nothrow_move_constructible_v<NgramCache>);
static_assert(std::is_nothrow_move_assignable_v<NgramCache>);
static_assert(!std::is_copy_constructible_v<NgramCache>);
static_assert(std::is_nothrow_destructible_v<NgramCache>);
static_assert(noexcept(std::declval<const NgramCache&>().draft_after(std::span<const Token>{},
                                                                     std::span<Token>{})));

} // namespace skippy
