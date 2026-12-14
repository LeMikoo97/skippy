#ifndef SKIPPY_API_LLAMA_ASR_H
#define SKIPPY_API_LLAMA_ASR_H

/// Speech recognition: Whisper models over the runtime's ggml backends.
///
/// This is a second model type, like `StagedModel`: an ASR model does not load
/// through the llama model loader. It owns its whisper.cpp model file and
/// transcribes on a decoder state that every call allocates for itself.
///
/// Ownership, top down:
///   AsrModel          owns  its whisper_context        (unique_ptr, stationary)
///   transcribe()      owns  the whisper_state it ran on (unique_ptr, per call)
///
/// Cleanup is RAII only. A destructor releases through whisper.cpp and cannot
/// fail. There is no fallible close().
///
/// Threading: `AsrModel` is *immutable after construction*. It may be used
/// from any thread and from several at once: each `transcribe` allocates its
/// own decoder state, and whisper.cpp reads the context only.
///
/// Build: every entry point here is defined whether or not the build had
/// whisper.cpp. Without it `asr_supported()` is false and every other call
/// fails with `AsrErrorKind::Unsupported`.

// This header and the llama-free half share a basename, so a plain "asr.h"
// from here would find this file again (the includer's directory is searched
// first); the path is spelled out instead.
#include "../asr.h"

#include <expected>
#include <memory>
#include <span>
#include <string_view>
#include <type_traits>
#include <vector>

// Declared by whisper.h, which only src/llama/asr.cpp includes; named here so
// the owner below is complete without that header.
struct whisper_context;
struct whisper_state;

namespace skippy::llama {

/// Whether this build carries whisper.cpp.
[[nodiscard]] bool asr_supported() noexcept;

/// Decodes a WAV, MP3 or FLAC upload to 16 kHz mono float PCM, the format
/// `AsrModel::transcribe` takes. Audio longer than `kAsrMaxSamples` is refused
/// while decoding, never materialised first.
[[nodiscard]] std::expected<std::vector<float>, AsrError>
decode_audio(std::span<const std::uint8_t> bytes);

/// Polled between decoder steps; returning true cancels the call.
// NOLINTNEXTLINE(skippy-no-raw-pointer): whisper.cpp's callback takes an opaque context pointer
using AsrAbortCallback = bool (*)(void*);

/// Releases a whisper.cpp context through whisper.cpp.
struct WhisperContextDeleter {
    // NOLINTNEXTLINE(skippy-no-raw-pointer): the unique_ptr's own cell hands its deleter the pointer it owns (TYPE-RULES.md §4)
    void operator()(whisper_context* context) const noexcept;
};

/// Releases a whisper.cpp decoder state, as `WhisperContextDeleter` does.
struct WhisperStateDeleter {
    // NOLINTNEXTLINE(skippy-no-raw-pointer): the unique_ptr's own cell hands its deleter the pointer it owns (TYPE-RULES.md §4)
    void operator()(whisper_state* state) const noexcept;
};

/// Owns one Whisper model.
class AsrModel {
public:
    AsrModel() = delete;
    AsrModel(AsrModel&&) noexcept = default;
    AsrModel& operator=(AsrModel&&) = delete;
    AsrModel(const AsrModel&) = delete;
    AsrModel& operator=(const AsrModel&) = delete;

    /// Opens a whisper.cpp model file. `device` follows the staged models:
    /// empty is the CPU backend, "auto" the first GPU device when one exists,
    /// and any other value names a ggml backend device such as "CUDA0" or
    /// "MTL0".
    [[nodiscard]] static std::expected<AsrModel, AsrError> open(std::string_view path,
                                                                std::string_view device);

    /// The model's shape and weight memory.
    [[nodiscard]] AsrModelInfo info() const noexcept { return info_; }

    /// Transcribes `samples`, 1..=kAsrMaxSamples frames of 16 kHz mono PCM.
    /// `abort` may be null; a call it cancels fails with
    /// `AsrErrorKind::Cancelled` and returns no result.
    [[nodiscard]] std::expected<Transcription, AsrError> transcribe(
        std::span<const float> samples, const TranscribeOptions& options, AsrAbortCallback abort,
        // NOLINTNEXTLINE(skippy-no-raw-pointer): whisper.cpp's callback context, passed unread
        void* abort_user_data) const;

private:
    AsrModel(std::unique_ptr<whisper_context, WhisperContextDeleter> context,
             AsrModelInfo info) noexcept
        : context_(std::move(context)), info_(info) {}

    std::unique_ptr<whisper_context, WhisperContextDeleter> context_;
    AsrModelInfo info_{};
};

// Pins (TYPE-RULES.md §3.4): an owner moves without throwing, cannot be
// copied, and releases without failing.
static_assert(std::is_nothrow_move_constructible_v<AsrModel>);
static_assert(!std::is_copy_constructible_v<AsrModel>);
static_assert(!std::is_move_assignable_v<AsrModel>);
static_assert(std::is_nothrow_destructible_v<AsrModel>);
static_assert(!std::is_default_constructible_v<AsrModel>);

} // namespace skippy::llama

#endif // SKIPPY_API_LLAMA_ASR_H
