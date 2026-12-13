// A/B benchmark for N-gram cache drafting: legacy full-history copy per call
// (llama.cpp `skippy_ngram_cache_draft` + `common_ngram_cache_draft` algorithm)
// vs zero-copy `skippy::NgramCache::draft_after` over 4,096-token and
// 16,384-token histories. Pure computation: no model, deterministic tokens,
// gated on non-empty byte-identical drafts before and after the timed loop.

#include "ngram_cache.h"

#include "types.h"

#include <benchmark/benchmark.h>

#include <algorithm>
#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <span>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace {

constexpr std::int32_t kNullToken = -1;
constexpr std::uint16_t kMaxDraft = 8;
constexpr std::int32_t kMotifLength = 64;
constexpr std::array<std::int64_t, skippy::kNgramMax> kLegacyMinSamples = {2, 2, 1, 1};
constexpr std::array<std::int64_t, skippy::kNgramMax> kLegacyMinPercent = {66, 50, 50, 50};

struct LegacyNgram {
    std::array<std::int32_t, skippy::kNgramMax> tokens{};

    LegacyNgram() { tokens.fill(kNullToken); }

    LegacyNgram(const std::int32_t* input, std::size_t ngram_size) {
        for (std::size_t i = 0; i < skippy::kNgramMax; ++i) {
            tokens[i] = i < ngram_size ? input[i] : kNullToken;
        }
    }

    bool operator==(const LegacyNgram& other) const = default;
};

struct LegacyTokenHash {
    std::size_t operator()(std::int32_t token) const noexcept {
        constexpr std::uint64_t kFibonacci = 11400714819323198485ULL;
        return std::bit_cast<std::uint64_t>(static_cast<std::int64_t>(token)) * kFibonacci;
    }
};

struct LegacyNgramHash {
    std::size_t operator()(const LegacyNgram& ngram) const noexcept {
        std::size_t hash = LegacyTokenHash{}(ngram.tokens[0]);
        for (std::size_t i = 1; i < skippy::kNgramMax; ++i) {
            hash ^= LegacyTokenHash{}(ngram.tokens[i]);
        }
        return hash;
    }
};

using LegacyCachePart = std::unordered_map<std::int32_t, std::int32_t>;
using LegacyNgramMap = std::unordered_map<LegacyNgram, LegacyCachePart, LegacyNgramHash>;

struct LegacyNgramCache {
    std::uint16_t ngram_min = skippy::kNgramMin;
    std::uint16_t ngram_max = skippy::kNgramMax;
    std::vector<std::int32_t> history;
    LegacyNgramMap context;
    LegacyNgramMap dynamic;
    LegacyNgramMap static_cache;
};

void legacy_ngram_cache_reset(LegacyNgramCache& cache, std::span<const std::int32_t> tokens) {
    cache.history.assign(tokens.begin(), tokens.end());
    cache.context.clear();
    cache.dynamic.clear();
    cache.static_cache.clear();
    const std::size_t inp_size = cache.history.size();
    for (std::size_t ngram_size = cache.ngram_min; ngram_size <= cache.ngram_max; ++ngram_size) {
        for (std::size_t i = ngram_size; i < inp_size; ++i) {
            const LegacyNgram ngram(&cache.history[i - ngram_size], ngram_size);
            ++cache.context[ngram][cache.history[i]];
        }
    }
}

std::int32_t legacy_get_token(const std::vector<std::int32_t>& inp,
                              const std::vector<std::int32_t>& draft, std::size_t i) {
    return i < inp.size() ? inp[i] : draft[1 + i - inp.size()];
}

std::int32_t legacy_try_draft(const LegacyNgramMap& primary,
                              const std::vector<LegacyNgram>& ngrams_primary,
                              const LegacyCachePart& part_static, std::uint16_t ngram_min) {
    std::int32_t drafted_token = kNullToken;
    for (std::int64_t i = static_cast<std::int64_t>(ngrams_primary.size()) - 1;
         i >= 0 && drafted_token == kNullToken; --i) {
        const auto& ngram_primary = ngrams_primary[static_cast<std::size_t>(i)];
        const auto threshold_index =
            static_cast<std::size_t>(ngram_min) + static_cast<std::size_t>(i) - 1;
        const auto part_it = primary.find(ngram_primary);
        if (part_it == primary.end()) continue;

        std::int32_t max_count_primary = 0;
        std::int32_t max_count_static = 0;
        std::int32_t sum_count_primary = 0;
        std::int32_t max_token = kNullToken;
        for (const auto& [token, count_primary] : part_it->second) {
            const auto static_it = part_static.find(token);
            const std::int32_t count_static =
                static_it != part_static.end() ? 100 * static_it->second : 1;
            if (static_cast<std::int64_t>(count_primary) * count_static >
                static_cast<std::int64_t>(max_count_primary) * max_count_static) {
                max_token = token;
                max_count_primary = count_primary;
                max_count_static = count_static;
            }
            sum_count_primary += count_primary;
        }
        if (sum_count_primary < kLegacyMinSamples[threshold_index]) continue;
        if (static_cast<std::int64_t>(100) * max_count_primary <
            kLegacyMinPercent[threshold_index] * sum_count_primary) {
            continue;
        }
        drafted_token = max_token;
    }
    return drafted_token;
}

// Mirrors `skippy_ngram_cache_draft` + `common_ngram_cache_draft` verbatim:
// copies `cache.history` per call, appends `prefix`, and materialises one
// `std::vector<LegacyNgram>` per draft step.
void legacy_ngram_cache_draft(const LegacyNgramCache& cache, std::span<const std::int32_t> prefix,
                              std::uint16_t max_draft, std::vector<std::int32_t>& out) {
    out.clear();
    if (max_draft == 0 || cache.history.empty()) return;

    std::vector<std::int32_t> input = cache.history;
    std::vector<std::int32_t> draft;
    if (prefix.empty()) {
        draft.push_back(input.back());
    } else {
        input.insert(input.end(), prefix.begin(), prefix.end());
        draft.push_back(prefix.back());
    }

    const std::size_t inp_size = input.size();
    if (inp_size < skippy::kNgramStaticMinHistory) return;

    static const LegacyCachePart kEmptyStatic;
    while (draft.size() - 1 < max_draft) {
        const std::size_t draft_len = draft.size() - 1;
        const auto static_it = [&] {
            LegacyNgram ngram_static;
            const std::size_t start = inp_size - skippy::kNgramStaticMinHistory + draft_len;
            for (std::size_t j = start; j < start + skippy::kNgramStaticMinHistory; ++j) {
                ngram_static.tokens[j - start] = legacy_get_token(input, draft, j);
            }
            return cache.static_cache.find(ngram_static);
        }();
        const LegacyCachePart& part_static =
            static_it != cache.static_cache.end() ? static_it->second : kEmptyStatic;

        std::vector<LegacyNgram> ngrams_cd;
        ngrams_cd.reserve(cache.ngram_max - cache.ngram_min + 1);
        for (std::uint16_t size = cache.ngram_min; size <= cache.ngram_max; ++size) {
            LegacyNgram ngram_cd;
            if (inp_size + draft_len >= size) {
                const std::size_t start = inp_size + draft_len - size;
                for (std::size_t j = start; j < start + size; ++j) {
                    ngram_cd.tokens[j - start] = legacy_get_token(input, draft, j);
                }
            }
            ngrams_cd.push_back(ngram_cd);
        }

        const std::int32_t drafted_token =
            legacy_try_draft(cache.context, ngrams_cd, part_static, cache.ngram_min);
        if (drafted_token == kNullToken) break;
        draft.push_back(drafted_token);
    }

    if (draft.size() > 1) {
        out.assign(draft.begin() + 1, draft.end());
    }
}

std::vector<std::int32_t> build_raw_history(std::size_t count) {
    std::vector<std::int32_t> history(count);
    for (std::size_t i = 0; i < count; ++i) {
        history[i] = 100 + static_cast<std::int32_t>(i % static_cast<std::size_t>(kMotifLength));
    }
    return history;
}

std::vector<skippy::Token> to_tokens(std::span<const std::int32_t> raw) {
    std::vector<skippy::Token> out;
    out.reserve(raw.size());
    std::ranges::transform(raw, std::back_inserter(out),
                           [](std::int32_t id) { return skippy::Token{id}; });
    return out;
}

bool drafts_agree(std::span<const std::int32_t> legacy_draft,
                  std::span<const skippy::Token> api_draft) {
    if (legacy_draft.empty() || legacy_draft.size() != api_draft.size()) return false;
    for (std::size_t i = 0; i < legacy_draft.size(); ++i) {
        if (legacy_draft[i] != std::to_underlying(api_draft[i])) return false;
    }
    return true;
}

template <bool UseLegacy> void NgramCacheDraft(benchmark::State& state) {
    const auto history_len = static_cast<std::size_t>(state.range(0));
    const std::vector<std::int32_t> raw_history = build_raw_history(history_len);
    const std::array<std::int32_t, 2> raw_prefix{100, 101};
    const std::vector<skippy::Token> api_history = to_tokens(raw_history);
    const std::array<skippy::Token, 2> api_prefix{skippy::Token{100}, skippy::Token{101}};

    LegacyNgramCache legacy_cache;
    legacy_ngram_cache_reset(legacy_cache, raw_history);

    const auto window = skippy::NgramWindow::make(skippy::kNgramMin, skippy::kNgramMax);
    if (!window) {
        state.SkipWithError("invalid n-gram window");
        return;
    }
    skippy::NgramCache api_cache{*window};
    if (!api_cache.reset(api_history)) {
        state.SkipWithError("api_cache.reset failed");
        return;
    }

    std::vector<std::int32_t> legacy_out;
    std::array<skippy::Token, kMaxDraft> api_out{};
    legacy_ngram_cache_draft(legacy_cache, raw_prefix, kMaxDraft, legacy_out);
    const std::size_t pre_count = api_cache.draft_after(api_prefix, api_out);
    if (!drafts_agree(legacy_out, std::span<const skippy::Token>{api_out}.first(pre_count))) {
        state.SkipWithError("legacy and api n-gram drafts disagree before loop");
        return;
    }

    std::size_t last_count = pre_count;
    for (auto _ : state) {
        if constexpr (UseLegacy) {
            legacy_ngram_cache_draft(legacy_cache, raw_prefix, kMaxDraft, legacy_out);
            last_count = legacy_out.size();
            benchmark::DoNotOptimize(legacy_out.data());
        } else {
            last_count = api_cache.draft_after(api_prefix, api_out);
            benchmark::DoNotOptimize(api_out.data());
        }
        benchmark::DoNotOptimize(last_count);
        benchmark::ClobberMemory();
    }

    // Re-check equivalence after the timed loop as well.
    std::vector<std::int32_t> post_legacy;
    std::array<skippy::Token, kMaxDraft> post_api{};
    legacy_ngram_cache_draft(legacy_cache, raw_prefix, kMaxDraft, post_legacy);
    const std::size_t post_count = api_cache.draft_after(api_prefix, post_api);
    if (last_count != post_count ||
        !drafts_agree(post_legacy, std::span<const skippy::Token>{post_api}.first(post_count))) {
        state.SkipWithError("legacy and api n-gram drafts diverged during run");
        return;
    }

    state.SetItemsProcessed(state.iterations() * static_cast<std::int64_t>(post_count));
    state.SetLabel(std::to_string(history_len) + " history tokens");
}

} // namespace

BENCHMARK_TEMPLATE(NgramCacheDraft, true)
    ->Name("ngram_cache_draft/FFI")
    ->Arg(4096)
    ->Arg(16384)
    ->UseRealTime();
BENCHMARK_TEMPLATE(NgramCacheDraft, false)
    ->Name("ngram_cache_draft/API")
    ->Arg(4096)
    ->Arg(16384)
    ->UseRealTime();
