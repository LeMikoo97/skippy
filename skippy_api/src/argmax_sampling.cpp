#include "argmax_sampling.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <ranges>

namespace skippy {
namespace {

constexpr float kNegInf = -std::numeric_limits<float>::infinity();

/// The row is swept in tiles of this many floats: small enough that a tile is
/// still in L1D when its hits are counted, so the row crosses L2 only once.
constexpr std::size_t kTileFloats = 1024;

/// Mirrors the native per-sampler preserves-argmax rule exactly; a sampler
/// kind outside the domain preserves nothing.
[[nodiscard]] bool sampler_preserves_argmax(SamplerKind kind, const ArgmaxEligibility& knobs,
                                            bool default_order) noexcept {
    switch (kind) {
    case SamplerKind::penalties: {
        // The chain maps a zero window to -1, which disables the penalties
        // sampler; a zero repeat penalty maps to the neutral 1.0.
        const float repeat_penalty = knobs.repeat_penalty == 0.0F ? 1.0F : knobs.repeat_penalty;
        return knobs.penalty_last_n <= 0 ||
               (repeat_penalty == 1.0F && knobs.frequency_penalty == 0.0F &&
                knobs.presence_penalty == 0.0F);
    }
    case SamplerKind::dry:
        return knobs.dry_multiplier == 0.0F || knobs.dry_base < 1.0F ||
               knobs.dry_penalty_last_n <= 0;
    case SamplerKind::typical_p:
        // Typical sampling can drop the top token; the default order skips
        // it outside (0, 1).
        return knobs.typical_p >= 1.0F || (default_order && !(knobs.typical_p > 0.0F));
    case SamplerKind::xtc:
        // XTC removes top tokens unless it returns early.
        return knobs.xtc_probability <= 0.0F || knobs.xtc_threshold > 0.5F;
    case SamplerKind::top_n_sigma:
    case SamplerKind::top_k:
    case SamplerKind::top_p:
    case SamplerKind::min_p:
    case SamplerKind::temperature: return true;
    }
    return false;
}

[[nodiscard]] bool in_vocab(const Token token, const std::int32_t n_vocab) noexcept {
    return token >= Token{0} && token < Token{n_vocab};
}

/// Every `Biased` entry was built from an in-vocabulary token, so its index
/// is non-negative and `row` holds it.
[[nodiscard]] constexpr std::size_t index_of(const Token token) noexcept {
    return static_cast<std::size_t>(token); // bounded by: see above
}

/// `row` is `n_vocab_` wide and `n_vocab_` is an int32, so every index fits.
[[nodiscard]] constexpr Token token_at(const std::size_t index) noexcept {
    return Token{static_cast<std::int32_t>(index)}; // bounded by: see above
}

/// The reference argmax over the `consider`ed candidates: the unique maximum,
/// or nullopt for a tie, a NaN, or a non-finite winner.
struct MaxTracker {
    float best = kNegInf;
    Token token{0};
    bool have_best = false;
    bool tied = false;
    bool has_nan = false;

    void consider(const Token candidate, const float value) noexcept {
        if (std::isnan(value)) {
            has_nan = true;
        } else if (!have_best || value > best) {
            best = value;
            token = candidate;
            have_best = true;
            tied = false;
        } else if (value == best) {
            tied = true;
        }
    }

    [[nodiscard]] std::optional<Token> unique() const noexcept {
        if (has_nan || tied || !have_best || !std::isfinite(best)) return std::nullopt;
        return token;
    }
};

struct RawRowSummary {
    float max = kNegInf;
    std::uint32_t hits = 0;
    std::size_t last_hit = 0;
    std::uint32_t nan_count = 0;
};

[[nodiscard]] RawRowSummary sweep_raw_row(const std::span<const float> row) noexcept {
    // One sweep over the row in L1D-resident tiles: each tile's maximum and
    // NaN count stream in from L2, and only a tile that can hold the row's
    // maximum is read again for its hits while it is still in L1D. A lone fmax
    // accumulator is the shape the vectoriser reduces across lanes, but only
    // over an index: a plain range-for over the span stays scalar, and fmax
    // fused with an integer reduction does not vectorise.
    RawRowSummary summary;
    // NOLINTNEXTLINE(skippy-no-raw-loops): the tile stride is the point; it keeps every re-read in L1D
    for (std::size_t offset = 0; offset < row.size(); offset += kTileFloats) {
        const std::span<const float> tile =
            row.subspan(offset, std::min(kTileFloats, row.size() - offset));
        const auto lanes = std::views::iota(std::size_t{0}, tile.size());
        float tile_max = kNegInf;
        for (const std::size_t index : lanes)
            tile_max = std::fmax(tile_max, tile[index]);
        for (const std::size_t index : lanes) {
            summary.nan_count += static_cast<std::uint32_t>(tile[index] != tile[index]);
        }
        if (tile_max > summary.max) {
            summary.max = tile_max;
            summary.hits = 0;
            summary.last_hit = 0;
        }
        // A non-finite tile maximum (a +inf logit, or a fully masked tile) has
        // no hits worth counting: the row ends in nullopt either way.
        if (!std::isfinite(tile_max) || tile_max != summary.max) continue;
        std::uint32_t tile_hits = 0;
        std::size_t tile_last = 0;
        for (const std::size_t index : lanes) {
            const bool hit = tile[index] == summary.max;
            tile_hits += static_cast<std::uint32_t>(hit);
            tile_last = std::max(tile_last, hit ? index : std::size_t{0});
        }
        summary.hits += tile_hits;
        summary.last_hit = std::max(summary.last_hit, offset + tile_last);
    }
    return summary;
}

} // namespace

bool selects_argmax(const ArgmaxEligibility& knobs, std::span<const SamplerKind> order) noexcept {
    if (!(knobs.temperature <= 0.0F) || knobs.dynatemp_range > 0.0F || knobs.mirostat_mode == 1 ||
        knobs.mirostat_mode == 2) {
        return false;
    }
    const std::span<const SamplerKind> chain =
        order.empty() ? std::span<const SamplerKind>{default_sampler_order} : order;
    bool has_temperature = false;
    for (const SamplerKind kind : chain) {
        if (!sampler_preserves_argmax(kind, knobs, order.empty())) {
            return false;
        }
        has_temperature = has_temperature || kind == SamplerKind::temperature;
    }
    // Without the temperature sampler the draw spans the distribution.
    return has_temperature;
}

ArgmaxPlan::ArgmaxPlan(const std::span<const LogitBias> biases, const std::int32_t n_vocab)
    : n_vocab_(n_vocab > 0 ? n_vocab : 0) {
    if (biases.empty() || n_vocab_ == 0) {
        return;
    }
    // Only a bias set spanning more than kSparseBiasLimit distinct tokens pays
    // for the per-token mask and slot table; the distinct tokens are counted
    // on the stack first.
    std::array<Token, kSparseBiasLimit> unique{};
    std::size_t distinct = 0;
    for (const LogitBias& bias : biases) {
        if (!in_vocab(bias.token, n_vocab_)) continue;
        const std::span<const Token> known = std::span<const Token>{unique}.first(distinct);
        if (std::ranges::find(known, bias.token) != known.end()) continue;
        if (distinct == unique.size()) {
            build_dense(biases);
            return;
        }
        unique[distinct++] = bias.token;
    }
    build_sparse(biases, std::span<const Token>{unique}.first(distinct));
}

void ArgmaxPlan::build_dense(const std::span<const LogitBias> biases) {
    const auto vocab = static_cast<std::size_t>(n_vocab_);
    biased_.assign(vocab, 0);
    std::vector<std::int32_t> slot(vocab, -1);
    // Pass one groups repeated biases per token; pass two lays each token's
    // values contiguously in the arena, because interleaved pushes would
    // leave a token's values non-adjacent.
    for (const LogitBias& bias : biases) {
        if (!in_vocab(bias.token, n_vocab_)) continue;
        const auto token = static_cast<std::size_t>(bias.token);
        if (slot[token] < 0) {
            slot[token] = static_cast<std::int32_t>(tokens_.size());
            biased_[token] = 1;
            tokens_.push_back(Biased{.token = bias.token, .first = 0, .count = 0});
        }
        tokens_[static_cast<std::size_t>(slot[token])].count += 1;
    }
    std::uint32_t cursor = 0;
    for (Biased& entry : tokens_) {
        entry.first = cursor;
        cursor += entry.count;
    }
    values_.assign(cursor, 0.0F);
    std::vector<std::uint32_t> filled(tokens_.size(), 0);
    for (const LogitBias& bias : biases) {
        if (!in_vocab(bias.token, n_vocab_)) continue;
        const auto index = static_cast<std::size_t>(slot[static_cast<std::size_t>(bias.token)]);
        values_[tokens_[index].first + filled[index]] = bias.bias;
        filled[index] += 1;
    }
}

void ArgmaxPlan::build_sparse(const std::span<const LogitBias> biases,
                              const std::span<const Token> unique) {
    tokens_.reserve(unique.size());
    for (const Token token : unique) {
        tokens_.push_back(Biased{.token = token, .first = 0, .count = 0});
    }
    std::ranges::sort(tokens_, {}, &Biased::token);
    for (const LogitBias& bias : biases) {
        if (!in_vocab(bias.token, n_vocab_)) continue;
        // The caller collected every in-range token into tokens_ before this.
        ++std::ranges::find(tokens_, bias.token, &Biased::token)->count;
    }
    std::uint32_t cursor = 0;
    for (Biased& entry : tokens_) {
        entry.first = cursor;
        cursor += entry.count;
    }
    values_.assign(cursor, 0.0F);
    for (const Biased& entry : tokens_) {
        std::uint32_t next = entry.first;
        for (const LogitBias& bias : biases) {
            if (bias.token == entry.token) values_[next++] = bias.bias;
        }
    }
}

std::optional<Token> ArgmaxPlan::select_unique(const std::span<const float> logits) const noexcept {
    if (logits.empty() || n_vocab_ <= 0 || logits.size() < static_cast<std::size_t>(n_vocab_)) {
        return std::nullopt;
    }
    const std::span<const float> row = logits.first(static_cast<std::size_t>(n_vocab_));
    return biased_.empty() ? select_sparse(row) : select_dense(row);
}

std::optional<Token> ArgmaxPlan::select_dense(const std::span<const float> row) const noexcept {
    MaxTracker tracker;
    // NOLINTNEXTLINE(skippy-no-raw-loops): the mask pairs each index with its byte; a range-for would lose the index
    for (std::size_t index = 0; index < row.size(); ++index) {
        if (biased_[index] == 0) tracker.consider(token_at(index), row[index]);
    }
    for (const Biased& entry : tokens_) {
        float value = row[index_of(entry.token)];
        // NOLINTNEXTLINE(skippy-no-raw-loops): biases add in sequence; the IEEE-754 order is the contract
        for (std::uint32_t bias = 0; bias < entry.count; ++bias) {
            value += values_[entry.first + bias];
        }
        tracker.consider(entry.token, value);
    }
    return tracker.unique();
}

std::optional<Token> ArgmaxPlan::select_sparse(const std::span<const float> row) const noexcept {
    const RawRowSummary summary = sweep_raw_row(row);
    if (summary.nan_count != 0) return std::nullopt;

    // The biased entries in sequence: float addition in bias order, their own
    // unique-maximum tracker, and whether an entry held the raw maximum and
    // lost it — the one case raw_max cannot stand in for the unbiased maximum.
    std::array<float, kSparseBiasLimit> scores{};
    MaxTracker biased;
    bool masked = false;
    for (auto&& [score, entry] : std::views::zip(scores, tokens_)) {
        const float raw = row[index_of(entry.token)];
        float value = raw;
        // NOLINTNEXTLINE(skippy-no-raw-loops): biases add in sequence; the IEEE-754 order is the contract
        for (std::uint32_t bias = 0; bias < entry.count; ++bias) {
            value += values_[entry.first + bias];
        }
        score = value;
        biased.consider(entry.token, value);
        masked = masked || (raw == summary.max && value < summary.max);
    }
    if (biased.has_nan) return std::nullopt;

    // A biased entry above the raw maximum cannot be reached from below, so no
    // unbiased scan is needed even when the raw peak was masked down.
    if (biased.best > summary.max) {
        if (!std::isfinite(biased.best) || biased.tied) return std::nullopt;
        return biased.token;
    }
    if (masked) return select_skipping(row, scores);
    if (!std::isfinite(summary.max)) return std::nullopt;

    // An entry holding the raw maximum kept it exactly (it was not masked), so
    // each such raw hit is swapped for the entry's biased score.
    std::uint32_t total = summary.hits;
    bool biased_hit = false;
    Token winner{0};
    for (auto&& [score, entry] : std::views::zip(scores, tokens_)) {
        if (row[index_of(entry.token)] == summary.max) --total;
        if (score == summary.max) {
            ++total;
            winner = entry.token;
            biased_hit = true;
        }
    }
    if (total != 1) return std::nullopt;
    return biased_hit ? winner : token_at(summary.last_hit);
}

std::optional<Token>
ArgmaxPlan::select_skipping(const std::span<const float> row,
                            const std::array<float, kSparseBiasLimit>& scores) const noexcept {
    // tokens_ is sorted, so one forward cursor names the biased entries as
    // the scan reaches them.
    MaxTracker tracker;
    std::size_t cursor = 0;
    // NOLINTNEXTLINE(skippy-no-raw-loops): the merge cursor pairs each index with the sorted biased tokens
    for (std::size_t index = 0; index < row.size(); ++index) {
        const Token token = token_at(index);
        if (cursor < tokens_.size() && tokens_[cursor].token == token) {
            ++cursor;
            continue;
        }
        tracker.consider(token, row[index]);
    }
    for (auto&& [score, entry] : std::views::zip(scores, tokens_)) {
        tracker.consider(entry.token, score);
    }
    return tracker.unique();
}

} // namespace skippy
