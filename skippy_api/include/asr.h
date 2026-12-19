#ifndef SKIPPY_API_ASR_H
#define SKIPPY_API_ASR_H

// Speech recognition, the llama-free half: the value types an ASR call
// carries, the sample bounds, and the input rules that need no decoder to
// check. Opening a model, decoding an upload and transcribing need the native
// half, `llama/asr.h`.
//
// Ownership: `AsrModelInfo`, `TranscribeOptions`, `TranscriptSegment` and
// `Transcription` are values. None holds a handle; each owns the strings and
// vectors it is made of, and cleanup is ordinary destruction. `AsrError` is a
// value whose message travels with its code.
//
// Nothing here depends on llama.cpp, whisper.cpp or miniaudio.

#include <cstdint>
#include <expected>
#include <span>
#include <string>
#include <string_view>
#include <type_traits>
#include <vector>

namespace skippy {

/// Sample rate of the PCM that `llama::decode_audio` returns and that
/// transcription takes.
inline constexpr std::uint32_t kAsrSampleRate = 16000;

/// Longest audio decoded or transcribed in one call: 30 minutes. A compressed
/// upload expands far beyond its size, so the bound is on decoded samples.
inline constexpr std::size_t kAsrMaxSamples = std::size_t{kAsrSampleRate} * 60 * 30;
static_assert(kAsrMaxSamples == 28'800'000);

/// Why a speech-recognition call failed, ordered by where in a call it is
/// detected.
enum class AsrErrorKind {
    Unsupported,     // this build has no speech recognition
    InvalidArgument, // the upload, the options or the sample count
    ModelError,      // the file is not a model the decoder can open
    Cancelled,       // the abort callback asked to stop
    RuntimeError,    // a native call failed
};

/// A failure and the text that explains it. The message travels in the value,
/// from the code that saw the failure to the caller that reports it.
struct AsrError {
    AsrErrorKind kind = AsrErrorKind::RuntimeError;
    std::string message;
};

/// Shape and weight memory of an opened ASR model.
struct AsrModelInfo {
    /// False for English-only (`.en`) models.
    bool multilingual = false;
    std::uint32_t vocab_size = 0;
    std::uint32_t audio_layer_count = 0;
    std::uint32_t text_layer_count = 0;
    std::uint32_t mel_count = 0;
    /// Size of the model file, which is almost all tensor data.
    std::uint64_t weights_bytes = 0;
    /// Weights live on a non-CPU device.
    bool on_accelerator = false;
};

static_assert(std::is_trivially_copyable_v<AsrModelInfo>);

/// Options for one transcription.
struct TranscribeOptions {
    /// ISO 639-1 code such as "en"; empty detects the language.
    std::string language;
    /// Translate the speech into English instead of transcribing it.
    bool translate = false;
    /// Text that conditions the first window, such as expected vocabulary.
    std::string prompt;
    /// 0 decodes greedily; above 0 samples, with fallback on low confidence.
    float temperature = 0.0F;
    /// CPU threads for the parts that run on the CPU. 0 picks at most four,
    /// and every count is clamped to the hardware.
    std::int32_t n_threads = 0;
};

/// One timed segment of a transcription.
struct TranscriptSegment {
    std::int64_t start_ms = 0;
    std::int64_t end_ms = 0;
    std::string text;
    /// Probability that the segment holds no speech.
    float no_speech_prob = 0.0F;
};

/// The segments of one transcription, and the language it was spoken in.
struct Transcription {
    std::vector<TranscriptSegment> segments;
    /// ISO 639-1 code of the spoken language; empty when it is unknown.
    std::string language;
    /// Seconds of audio the transcription covers.
    double duration_seconds = 0.0;
};

/// Whether `bytes` begins like a WAV, MP3 or FLAC file: the containers
/// `llama::decode_audio` accepts. Only the first 12 bytes are read.
[[nodiscard]] bool is_supported_audio_container(std::span<const std::uint8_t> bytes) noexcept;

/// CPU threads one transcription may use. `requested` of zero or less selects
/// at most four; a positive count is kept unless the hardware has fewer, and
/// the result is never below one.
[[nodiscard]] std::int32_t clamp_asr_threads(std::int32_t requested,
                                             unsigned hardware_concurrency) noexcept;

/// Rejects a sample count outside 1..=kAsrMaxSamples.
[[nodiscard]] std::expected<void, AsrError> validate_asr_sample_count(std::size_t count);

/// The language whisper.cpp is given: empty means "auto". An English-only
/// model cannot translate, and understands only "en" and "auto".
[[nodiscard]] std::expected<std::string, AsrError>
resolve_asr_language(std::string_view language, bool translate, bool multilingual);

} // namespace skippy

#endif // SKIPPY_API_ASR_H
