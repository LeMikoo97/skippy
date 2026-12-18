#include "ngram_cache.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <ranges>
#include <span>
#include <utility>
#include <vector>

namespace skippy {
namespace {

// `common_ngram_cache_draft`'s lax thresholds, the only ones the staged
// runtime reached (its `dynamic` and `static` tables were empty): per n-gram
// size, how many observations an n-gram needs before it drafts at all, and
// what share of them - in percent - the leading successor needs.
constexpr std::array<std::int64_t, kNgramMax> kDraftMinSampleSizeLax = {2, 2, 1, 1};
constexpr std::array<std::int64_t, kNgramMax> kDraftMinPercentLax = {66, 50, 50, 50};

/// The leading successor of one n-gram: the token the count table visits
/// first among its most frequent ones - the legacy's strict `>` over a static
/// count of 1 - and the two counts its threshold reads.
struct Leader {
    Token token;
    std::int64_t count;
    std::int64_t total;
};

[[nodiscard]] Leader leader_of(const detail::SuccessorCounts& counts) noexcept {
    Leader leader{.token = Token{detail::kNullToken}, .count = 0, .total = 0};
    for (const auto& [token, count] : counts) {
        if (count > leader.count) {
            leader.token = token;
            leader.count = count;
        }
        leader.total += count;
    }
    return leader;
}

} // namespace

std::expected<NgramWindow, NgramError> NgramWindow::make(std::uint16_t min_len,
                                                         std::uint16_t max_len) noexcept {
    if (min_len < kNgramMin || max_len > kNgramMax || min_len > max_len) {
        return std::unexpected(NgramError::InvalidWindow);
    }
    return NgramWindow{min_len, max_len};
}

NgramCache::NgramCache(NgramWindow window) noexcept : window_(window) {}

void NgramCache::Continuation::write_key(std::size_t start, std::size_t size,
                                         detail::Ngram& key) const noexcept {
    key.fill(detail::kNullToken);
    const auto tokens =
        std::views::iota(start, start + size) |
        std::views::transform([this](std::size_t index) { return std::to_underlying(at(index)); });
    std::ranges::copy(tokens, key.begin());
}

std::expected<void, NgramError> NgramCache::update(std::span<const Token> tokens, bool replace) {
    if (!detail::ngram_history_fits(history_.size(), tokens.size())) {
        return std::unexpected(NgramError::HistoryOverflow);
    }
    if (tokens.empty()) {
        if (replace) clear();
        return {};
    }
    try {
        if (replace) {
            clear();
            history_.assign(tokens.begin(), tokens.end());
        } else {
            history_.insert(history_.end(), tokens.begin(), tokens.end());
        }
        count_recent(tokens.size());
    } catch (...) {
        // Half a count table describes no history: the cache is left as a
        // reset with none, and the failure travels on to the caller.
        clear();
        throw;
    }
    return {};
}

std::expected<void, NgramError> NgramCache::reset(std::span<const Token> history) {
    return update(history, true);
}

std::expected<void, NgramError> NgramCache::append(std::span<const Token> committed) {
    return update(committed, false);
}

void NgramCache::clear() noexcept {
    history_.clear();
    context_.clear();
}

void NgramCache::count_recent(std::size_t added) {
    const std::size_t input_size = history_.size();
    const auto sizes = std::views::iota(std::size_t{window_.min()}, std::size_t{window_.max()} + 1);
    std::ranges::for_each(sizes, [&](std::size_t size) {
        // An n-gram of this size can end at no position before `size`, and
        // the positions before `input_size - added` were counted by an
        // earlier call. A history shorter than the n-gram has none at all.
        const std::size_t first = std::min(std::max(input_size - added, size), input_size);
        std::ranges::for_each(std::views::iota(first, input_size), [&](std::size_t position) {
            detail::Ngram key;
            key.fill(detail::kNullToken);
            const auto ngram_tokens =
                history_ | std::views::drop(position - size) | std::views::take(size);
            std::ranges::transform(ngram_tokens, key.begin(),
                                   [](Token token) { return std::to_underlying(token); });
            ++context_[key][history_[position]];
        });
    });
}

std::size_t NgramCache::draft_after(std::span<const Token> continuation_prefix,
                                    std::span<Token> out_draft) const noexcept {
    const std::size_t input_size = history_.size() + continuation_prefix.size();
    if (out_draft.empty() || history_.empty() || input_size < kNgramStaticMinHistory) return 0;

    std::size_t drafted = 0;
    // NOLINTNEXTLINE(skippy-no-raw-loops): each pass appends the token the next pass reads
    while (drafted < out_draft.size()) {
        const Continuation sequence{
            .history = history_,
            .continuation_prefix = continuation_prefix,
            .drafted = out_draft.first(drafted),
        };
        const std::optional<Token> next = next_after(sequence, input_size + drafted);
        if (!next.has_value()) break;
        out_draft[drafted] = *next;
        ++drafted;
    }
    return drafted;
}

std::optional<Token> NgramCache::next_after(const Continuation& sequence,
                                            std::size_t end) const noexcept {
    const auto sizes =
        std::views::iota(std::size_t{window_.min()}, std::size_t{window_.max()} + 1) |
        std::views::reverse;
    for (const std::size_t size : sizes) {
        // An n-gram longer than the sequence so far has no start. (The
        // legacy read before its buffer here.)
        if (size > end) continue;
        detail::Ngram key;
        sequence.write_key(end - size, size, key);
        const auto found = context_.find(key);
        if (found == context_.end()) continue;
        const Leader leader = leader_of(found->second);
        // The thresholds are indexed by n-gram size, counted from one.
        const std::size_t row = size - 1;
        if (leader.total < kDraftMinSampleSizeLax[row] ||
            std::int64_t{100} * leader.count < kDraftMinPercentLax[row] * leader.total) {
            continue;
        }
        // A null successor is no successor: the legacy went on to the
        // shorter n-gram.
        if (leader.token != Token{detail::kNullToken}) return leader.token;
    }
    return std::nullopt;
}

std::vector<Token> NgramCache::draft_after(std::span<const Token> continuation_prefix,
                                           std::uint16_t max_draft) const {
    std::vector<Token> draft(max_draft);
    draft.resize(draft_after(continuation_prefix, draft));
    return draft;
}

} // namespace skippy
