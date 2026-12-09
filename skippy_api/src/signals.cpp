#include "signals.h"

#include "logit_math.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <limits>
#include <optional>
#include <ranges>
#include <span>

namespace skippy {
namespace {

constexpr std::size_t kMaxVocabSize =
    static_cast<std::size_t>(std::numeric_limits<std::int32_t>::max());

[[nodiscard]] constexpr Token to_token(std::size_t index) noexcept {
    return Token{static_cast<std::int32_t>(index)}; // bounded by kMaxVocabSize
}

} // namespace

std::expected<TokenSignal, SignalError>
compute_token_signal(std::span<const float> logits) noexcept {
    if (logits.empty() || logits.size() > kMaxVocabSize) {
        return std::unexpected(SignalError::EmptyLogits);
    }
    const std::optional<LogitEntropy> le = logit_entropy(logits);
    if (!le) return std::unexpected(SignalError::NonFiniteLogits);

    struct TopTwo {
        std::size_t top_index = 0;
        std::size_t second_index = 0;
        float top_logit = -std::numeric_limits<float>::infinity();
        float second_logit = -std::numeric_limits<float>::infinity();
    };
    TopTwo top{};
    std::ranges::for_each(std::views::iota(std::size_t{0}, logits.size()), [&](std::size_t index) {
        const float logit = logits[index];
        if (logit > top.top_logit) {
            top.second_logit = top.top_logit;
            top.second_index = top.top_index;
            top.top_logit = logit;
            top.top_index = index;
        } else if (logit > top.second_logit) {
            top.second_logit = logit;
            top.second_index = index;
        }
    });

    const auto top_logprob =
        static_cast<float>(static_cast<double>(top.top_logit) - le->log_sum_exp);
    const auto second_logprob =
        static_cast<float>(static_cast<double>(top.second_logit) - le->log_sum_exp);
    return TokenSignal{
        .entropy = static_cast<float>(le->entropy),
        .top_logprob = top_logprob,
        .second_logprob = second_logprob,
        .margin = top_logprob - second_logprob,
        .top_token = to_token(top.top_index),
        .second_token = to_token(top.second_index),
    };
}

std::expected<GenerationSignalWindow, SignalError>
summarize_signal_window(std::span<const TokenSignal> signals, std::span<const Token> recent_tokens,
                        SignalWindowSize window) noexcept {
    if (signals.empty()) return std::unexpected(SignalError::EmptyHistory);

    // NOLINTNEXTLINE(skippy-no-throwing-accessor): SignalWindowSize::value() is constexpr noexcept, not std::expected::value()
    const std::uint32_t window_tokens = window.value();
    const std::size_t count = std::min<std::size_t>(window_tokens, signals.size());
    const std::span<const TokenSignal> tail_signals = signals.last(count);

    struct SignalAccumulator {
        double entropy_sum = 0.0;
        double margin_sum = 0.0;
        float max_entropy = 0.0F;
        float min_margin = std::numeric_limits<float>::infinity();
        std::uint32_t high_entropy_count = 0;
    };
    const SignalAccumulator acc = std::ranges::fold_left(
        tail_signals, SignalAccumulator(), [](SignalAccumulator total, const TokenSignal& signal) {
            total.entropy_sum += static_cast<double>(signal.entropy);
            total.margin_sum += static_cast<double>(signal.margin);
            total.max_entropy = std::max(total.max_entropy, signal.entropy);
            total.min_margin = std::min(total.min_margin, signal.margin);
            if (signal.entropy > kHighEntropyThreshold) ++total.high_entropy_count;
            return total;
        });

    std::uint32_t repetition_count = 0;
    if (recent_tokens.size() > 1 && window_tokens > 1) {
        const std::size_t token_count = std::min<std::size_t>(window_tokens, recent_tokens.size());
        const std::span<const Token> tail_tokens = recent_tokens.last(token_count);
        const auto matches = std::ranges::count_if(
            std::views::iota(std::size_t{1}, tail_tokens.size()), [tail_tokens](std::size_t index) {
                return tail_tokens[index] == tail_tokens[index - 1];
            });
        repetition_count = static_cast<std::uint32_t>(matches); // bounded by window.value()
    }

    const auto token_count = static_cast<std::uint32_t>(count); // bounded by window.value()
    const auto denom = static_cast<double>(count);
    return GenerationSignalWindow{
        .token_count = token_count,
        .mean_entropy = static_cast<float>(acc.entropy_sum / denom),
        .max_entropy = acc.max_entropy,
        .mean_margin = static_cast<float>(acc.margin_sum / denom),
        .min_margin = acc.min_margin,
        .high_entropy_count = acc.high_entropy_count,
        .repetition_count = repetition_count,
    };
}

} // namespace skippy
