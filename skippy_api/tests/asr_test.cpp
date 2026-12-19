// The llama-free half of speech recognition: what an upload may look like,
// how many threads a transcription may take, and which sample counts and
// languages are admitted before any decoder is asked.
#include "asr.h"

#include <gtest/gtest.h>

#include <rapidcheck.h>
#include <rapidcheck/gtest.h>

#include <algorithm>
#include <cstdint>
#include <limits>
#include <span>
#include <string>
#include <utility>
#include <vector>

namespace {

using skippy::AsrErrorKind;
using skippy::kAsrMaxSamples;
using skippy::kAsrSampleRate;

constexpr std::size_t kHeaderBytes = 12;

std::vector<std::uint8_t> upload(std::initializer_list<std::uint8_t> bytes) {
    return {bytes.begin(), bytes.end()};
}

// `RIFF`, a four-byte size, then `kind` and enough payload to reach 12 bytes.
std::vector<std::uint8_t> riff(std::initializer_list<std::uint8_t> kind) {
    std::vector<std::uint8_t> bytes{'R', 'I', 'F', 'F', 0x10, 0x00, 0x00, 0x00};
    bytes.insert(bytes.end(), kind.begin(), kind.end());
    bytes.resize(24, 0x00);
    return bytes;
}

TEST(AsrContainer, AcceptsWavMp3AndFlac) {
    EXPECT_TRUE(skippy::is_supported_audio_container(riff({'W', 'A', 'V', 'E'})));

    // An ID3 tag: accepted once the twelve bytes the sniff reads are there.
    auto id3 = upload({0x49, 0x44, 0x33, 0x03, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00});
    EXPECT_FALSE(skippy::is_supported_audio_container(id3));
    id3.resize(kHeaderBytes);
    EXPECT_TRUE(skippy::is_supported_audio_container(id3));

    // An MPEG audio frame sync: eleven set bits, then the version and layer.
    EXPECT_TRUE(skippy::is_supported_audio_container(
        upload({0xFF, 0xFB, 0x90, 0x64, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00})));
    EXPECT_TRUE(skippy::is_supported_audio_container(
        upload({0xFF, 0xF3, 0x80, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00})));
    EXPECT_TRUE(skippy::is_supported_audio_container(
        upload({'f', 'L', 'a', 'C', 0x00, 0x00, 0x00, 0x22, 0x00, 0x00, 0x00, 0x00})));
}

TEST(AsrContainer, RejectsOtherContainersAndBrokenMagics) {
    EXPECT_FALSE(skippy::is_supported_audio_container(riff({'W', 'A', 'V', 'X'})));
    EXPECT_FALSE(skippy::is_supported_audio_container(riff({'R', 'I', 'F', 'F'})));
    // RIFF, but WAVE is not where the header says it is.
    EXPECT_FALSE(skippy::is_supported_audio_container(
        upload({'R', 'I', 'F', 'F', 0x10, 0x00, 0x00, 0x00, 0x00, 'W', 'A', 'V', 'E'})));
    // The first eleven bits are not all set.
    EXPECT_FALSE(skippy::is_supported_audio_container(
        upload({0xFE, 0xFF, 0x90, 0x64, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00})));
    EXPECT_FALSE(skippy::is_supported_audio_container(
        upload({0xFF, 0x7F, 0x90, 0x64, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00})));
    // A lowercase or re-spelled FLAC magic is another file.
    EXPECT_FALSE(skippy::is_supported_audio_container(
        upload({'f', 'L', 'a', 'c', 0x00, 0x00, 0x00, 0x22, 0x00, 0x00, 0x00, 0x00})));

    for (const char* other : {"OggS", "fLaX",
                              "\x1a"
                              "E\xdf\xa3",
                              "MAC ", "TTA0", "wvpk"}) {
        std::vector<std::uint8_t> bytes{other, other + 4};
        bytes.resize(64, 0x55);
        EXPECT_FALSE(skippy::is_supported_audio_container(bytes)) << other;
    }
    EXPECT_FALSE(skippy::is_supported_audio_container({}));
    EXPECT_FALSE(skippy::is_supported_audio_container(std::vector<std::uint8_t>(4096, 0x00)));
    EXPECT_FALSE(skippy::is_supported_audio_container(std::vector<std::uint8_t>(4096, 0x0F)));
}

TEST(AsrContainer, RejectsEveryUploadShorterThanTwelveBytes) {
    const std::vector<std::uint8_t> wav = riff({'W', 'A', 'V', 'E'});
    const std::span<const std::uint8_t> bytes{wav};
    for (std::size_t length = 0; length < kHeaderBytes; ++length) {
        EXPECT_FALSE(skippy::is_supported_audio_container(bytes.subspan(0, length))) << length;
    }
    EXPECT_TRUE(skippy::is_supported_audio_container(bytes.subspan(0, kHeaderBytes)));
}

RC_GTEST_PROP(AsrContainer, ReadsOnlyTheFirstTwelveBytes,
              (std::vector<std::uint8_t> head, std::vector<std::uint8_t> tail)) {
    if (head.size() < kHeaderBytes) {
        RC_ASSERT(!skippy::is_supported_audio_container(head));
        return;
    }
    const std::span<const std::uint8_t> all{head};
    const std::span<const std::uint8_t> prefix = all.subspan(0, kHeaderBytes);
    const bool by_prefix = skippy::is_supported_audio_container(prefix);
    RC_ASSERT(skippy::is_supported_audio_container(all) == by_prefix);

    std::vector<std::uint8_t> joined{prefix.begin(), prefix.end()};
    joined.insert(joined.end(), tail.begin(), tail.end());
    RC_ASSERT(skippy::is_supported_audio_container(joined) == by_prefix);
}

TEST(AsrThreads, ZeroOrLessSelectsAtMostFourAndNeverMoreThanTheHardware) {
    EXPECT_EQ(skippy::clamp_asr_threads(0, 16), 4);
    EXPECT_EQ(skippy::clamp_asr_threads(-1, 16), 4);
    EXPECT_EQ(skippy::clamp_asr_threads(std::numeric_limits<std::int32_t>::min(), 16), 4);
    EXPECT_EQ(skippy::clamp_asr_threads(0, 4), 4);
    EXPECT_EQ(skippy::clamp_asr_threads(0, 2), 2);
    EXPECT_EQ(skippy::clamp_asr_threads(-8, 1), 1);
    EXPECT_EQ(skippy::clamp_asr_threads(0, 0), 1);
}

TEST(AsrThreads, APositiveCountIsCappedByTheHardwareAndNeverBelowOne) {
    EXPECT_EQ(skippy::clamp_asr_threads(1, 16), 1);
    EXPECT_EQ(skippy::clamp_asr_threads(7, 16), 7);
    EXPECT_EQ(skippy::clamp_asr_threads(16, 16), 16);
    EXPECT_EQ(skippy::clamp_asr_threads(17, 16), 16);
    EXPECT_EQ(skippy::clamp_asr_threads(std::numeric_limits<std::int32_t>::max(), 16), 16);
    EXPECT_EQ(skippy::clamp_asr_threads(4, 0), 1);
    EXPECT_EQ(skippy::clamp_asr_threads(4, 1), 1);
    EXPECT_EQ(skippy::clamp_asr_threads(std::numeric_limits<std::int32_t>::max(),
                                        std::numeric_limits<unsigned>::max()),
              std::numeric_limits<std::int32_t>::max());
}

RC_GTEST_PROP(AsrThreads, ResultIsPositiveWithinTheHardwareAndTheRequest,
              (std::int32_t requested, unsigned hardware)) {
    const std::int32_t threads = skippy::clamp_asr_threads(requested, hardware);
    RC_ASSERT(threads >= 1);
    RC_ASSERT(std::cmp_less_equal(threads, std::max(1u, hardware)));
    RC_ASSERT(std::cmp_less_equal(threads, requested > 0 ? requested : 4));
}

TEST(AsrSampleCount, OneToThirtyMinutesIsAdmittedAndTheRestIsAnInvalidArgument) {
    EXPECT_TRUE(skippy::validate_asr_sample_count(1).has_value());
    EXPECT_TRUE(skippy::validate_asr_sample_count(kAsrSampleRate).has_value());
    EXPECT_TRUE(skippy::validate_asr_sample_count(kAsrMaxSamples).has_value());
    EXPECT_EQ(kAsrMaxSamples, 28'800'000u);

    for (const std::size_t rejected :
         {std::size_t{0}, kAsrMaxSamples + 1, std::numeric_limits<std::size_t>::max()}) {
        const auto failure = skippy::validate_asr_sample_count(rejected);
        ASSERT_FALSE(failure.has_value()) << rejected;
        EXPECT_EQ(failure.error().kind, AsrErrorKind::InvalidArgument);
        EXPECT_FALSE(failure.error().message.empty());
    }
}

TEST(AsrLanguage, EmptyMeansAutoAndAMultilingualModelTakesAnyLanguage) {
    EXPECT_EQ(skippy::resolve_asr_language("", false, true), std::string("auto"));
    EXPECT_EQ(skippy::resolve_asr_language("auto", false, true), std::string("auto"));
    EXPECT_EQ(skippy::resolve_asr_language("en", false, true), std::string("en"));
    EXPECT_EQ(skippy::resolve_asr_language("de", false, true), std::string("de"));
    EXPECT_EQ(skippy::resolve_asr_language("de", true, true), std::string("de"));
    EXPECT_EQ(skippy::resolve_asr_language("", true, true), std::string("auto"));
}

TEST(AsrLanguage, AnEnglishOnlyModelNeitherTranslatesNorHearsAnotherLanguage) {
    EXPECT_EQ(skippy::resolve_asr_language("", false, false), std::string("auto"));
    EXPECT_EQ(skippy::resolve_asr_language("auto", false, false), std::string("auto"));
    EXPECT_EQ(skippy::resolve_asr_language("en", false, false), std::string("en"));

    for (const auto& [language, translate] : {std::pair{"", true}, std::pair{"en", true},
                                              std::pair{"de", false}, std::pair{"de", true}}) {
        const auto failure = skippy::resolve_asr_language(language, translate, false);
        ASSERT_FALSE(failure.has_value()) << language << " translate=" << translate;
        EXPECT_EQ(failure.error().kind, AsrErrorKind::InvalidArgument);
        EXPECT_NE(failure.error().message.find(language[0] == '\0' ? "auto" : language),
                  std::string::npos)
            << failure.error().message;
    }
}

} // namespace
