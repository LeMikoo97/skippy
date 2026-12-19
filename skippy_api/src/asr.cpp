#include "asr.h"

#include <algorithm>
#include <array>
#include <cstdint>
#include <utility>

namespace skippy {

bool is_supported_audio_container(std::span<const std::uint8_t> bytes) noexcept {
    // The last magic this reads ends at byte 12.
    if (bytes.size() < 12) return false;
    constexpr std::array<std::uint8_t, 4> riff{'R', 'I', 'F', 'F'};
    constexpr std::array<std::uint8_t, 4> wave{'W', 'A', 'V', 'E'};
    constexpr std::array<std::uint8_t, 3> id3{'I', 'D', '3'};
    constexpr std::array<std::uint8_t, 4> flac{'f', 'L', 'a', 'C'};
    const bool has_riff = std::ranges::equal(bytes.subspan(0, 4), riff);
    const bool has_wave = std::ranges::equal(bytes.subspan(8, 4), wave);
    const bool has_id3 = std::ranges::equal(bytes.subspan(0, 3), id3);
    const bool has_flac = std::ranges::equal(bytes.subspan(0, 4), flac);
    // An MPEG audio frame starts with eleven set bits.
    const bool has_mpeg_sync =
        bytes[0] == 0xFF && (static_cast<unsigned>(bytes[1]) & 0xE0U) == 0xE0U;
    return (has_riff && has_wave) || has_id3 || has_mpeg_sync || has_flac;
}

// NOLINTNEXTLINE(bugprone-easily-swappable-parameters): a signed request, where zero or less means "default", against an unsigned hardware count; the names say which is which
std::int32_t clamp_asr_threads(std::int32_t requested, unsigned hardware_concurrency) noexcept {
    const unsigned hardware = std::max(1U, hardware_concurrency);
    if (requested <= 0) {
        return static_cast<std::int32_t>(std::min(4U, hardware)); // bounded by: at most 4
    }
    if (std::cmp_greater_equal(requested, hardware)) {
        return static_cast<std::int32_t>(hardware); // bounded by: by `requested` here, an int32
    }
    return requested;
}

std::expected<void, AsrError> validate_asr_sample_count(std::size_t count) {
    if (count >= 1 && count <= kAsrMaxSamples) return {};
    return std::unexpected(AsrError{
        .kind = AsrErrorKind::InvalidArgument,
        .message = "sample_count must be between 1 and kAsrMaxSamples "
                   "(30 minutes)",
    });
}

std::expected<std::string, AsrError> resolve_asr_language(std::string_view language, bool translate,
                                                          bool multilingual) {
    std::string resolved = language.empty() ? "auto" : std::string{language};
    const bool another_language = resolved != "auto" && resolved != "en";
    if (multilingual || (!translate && !another_language)) return resolved;
    return std::unexpected(AsrError{
        .kind = AsrErrorKind::InvalidArgument,
        .message = "this Whisper model is English-only; it cannot translate or transcribe '" +
                   resolved + "'",
    });
}

} // namespace skippy
