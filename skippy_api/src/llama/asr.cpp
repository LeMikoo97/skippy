#include "llama/asr.h"

#include "skippy/narrow.h"

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <span>
#include <string>
#include <thread>
#include <type_traits>
#include <utility>
#include <vector>

#ifdef SKIPPY_HAS_WHISPER
// miniaudio includes windows.h, whose min/max macros would rewrite std::max below.
#if defined(_WIN32) && !defined(NOMINMAX)
#define NOMINMAX
#endif
#include "ggml-backend.h"
#include "whisper.h"

// Decoders only, with every symbol file-local so they cannot collide with the
// miniaudio copy that mtmd-helper compiles the same way. MA_API does not reach
// miniaudio's one global, so rename it.
#define ma_atomic_global_lock skippy_api_asr_ma_atomic_global_lock
#define MINIAUDIO_IMPLEMENTATION
#define MA_NO_ENCODING
#define MA_NO_DEVICE_IO
#define MA_NO_RESOURCE_MANAGER
#define MA_NO_NODE_GRAPH
#define MA_NO_ENGINE
#define MA_NO_GENERATION
#define MA_API static
#include "miniaudio/miniaudio.h"
#endif

namespace skippy::llama {

bool asr_supported() noexcept {
#ifdef SKIPPY_HAS_WHISPER
    return true;
#else
    return false;
#endif
}

// The abort callback a caller hands to transcribe() already has whisper.cpp's own type, so the
// hand-off there needs no cast.
#ifdef SKIPPY_HAS_WHISPER
static_assert(std::is_same_v<AsrAbortCallback, ggml_abort_callback>);
#endif

// NOLINTNEXTLINE(skippy-no-raw-pointer): the unique_ptr's own cell hands its deleter the pointer it owns (TYPE-RULES.md §4)
void WhisperContextDeleter::operator()(whisper_context* context) const noexcept {
#ifdef SKIPPY_HAS_WHISPER
    if (context != nullptr) whisper_free(context);
#else
    // Nothing can be opened without whisper.cpp, so no context ever reaches this deleter.
    (void)context;
#endif
}

// NOLINTNEXTLINE(skippy-no-raw-pointer): the unique_ptr's own cell hands its deleter the pointer it owns (TYPE-RULES.md §4)
void WhisperStateDeleter::operator()(whisper_state* state) const noexcept {
#ifdef SKIPPY_HAS_WHISPER
    if (state != nullptr) whisper_free_state(state);
#else
    // As above: no state exists to release.
    (void)state;
#endif
}

#ifdef SKIPPY_HAS_WHISPER
namespace {

// whisper.cpp installs its own ggml logger while it opens backends. Point it
// at whichever sink the runtime already gave ggml, so ASR logs land beside
// llama's instead of replacing them.
void route_whisper_logs() noexcept {
    // Serialises concurrent openers' two-word hand-off. It is process-wide
    // because whisper.cpp's log state is; nothing else is protected.
    // NOLINTNEXTLINE(skippy-no-process-wide-state): forced by whisper.cpp's process-wide log sink
    static std::atomic_flag log_lock = ATOMIC_FLAG_INIT;
    // NOLINTNEXTLINE(skippy-no-raw-loops): a spin acquire; the failed exchange is the whole body
    while (log_lock.test_and_set(std::memory_order_acquire)) {
    }
    ggml_log_callback callback = nullptr;
    // NOLINTNEXTLINE(skippy-no-raw-pointer): ggml's opaque log context, handed on unread
    void* user_data = nullptr;
    ggml_log_get(&callback, &user_data);
    whisper_log_set(callback, user_data);
    log_lock.clear(std::memory_order_release);
}

// whisper.cpp selects a GPU by its position among the GPU devices, so a
// device name becomes that ordinal.
struct DeviceChoice {
    bool use_gpu = false;
    int gpu_device = 0; // whisper.cpp's width
    bool on_accelerator = false;
};

// NOLINTNEXTLINE(skippy-no-raw-pointer): ggml hands its devices out as opaque pointers
bool is_accelerator(ggml_backend_dev_t device) noexcept {
    const enum ggml_backend_dev_type type = ggml_backend_dev_type(device);
    return type == GGML_BACKEND_DEVICE_TYPE_GPU || type == GGML_BACKEND_DEVICE_TYPE_IGPU;
}

// `device` is empty for the CPU backend, "auto" for the first GPU, or a ggml
// backend device name such as "CUDA0" or "MTL0".
std::expected<DeviceChoice, AsrError> choose_device(std::string_view device) {
    DeviceChoice choice;
    if (device.empty()) return choice;
    int ordinal = 0;
    // NOLINTNEXTLINE(skippy-no-raw-loops): ggml's device table is index-based
    for (std::size_t index = 0; index < ggml_backend_dev_count(); ++index) {
        const bool accelerator = is_accelerator(ggml_backend_dev_get(index));
        const std::string_view name = ggml_backend_dev_name(ggml_backend_dev_get(index));
        if (!accelerator) {
            if (device == name) return choice;
            continue;
        }
        if (device == "auto" || device == name) {
            return DeviceChoice{.use_gpu = true, .gpu_device = ordinal, .on_accelerator = true};
        }
        ++ordinal;
    }
    // "auto" on a machine without a GPU stays on the CPU.
    if (device == "auto") return choice;
    return std::unexpected(AsrError{
        .kind = AsrErrorKind::InvalidArgument,
        .message = "unknown ggml backend device '" + std::string(device) + "'",
    });
}

// The model file's size, or zero when it cannot be read: the figure is
// informational, never a bound.
std::uint64_t file_bytes(const std::string& path) {
    std::error_code error;
    const std::uintmax_t size = std::filesystem::file_size(path, error);
    return error ? 0U : size;
}

// The model's shape as whisper.cpp reports it; a count whisper.cpp does not
// have reads as zero.
AsrModelInfo describe(whisper_context& context, std::uint64_t weights_bytes,
                      bool on_accelerator) noexcept {
    const auto count = [](int native) noexcept {
        return skippy::narrow<std::uint32_t>(native).value_or(0);
    };
    return AsrModelInfo{
        .multilingual = whisper_is_multilingual(&context) != 0,
        .vocab_size = count(whisper_model_n_vocab(&context)),
        .audio_layer_count = count(whisper_model_n_audio_layer(&context)),
        .text_layer_count = count(whisper_model_n_text_layer(&context)),
        .mel_count = count(whisper_model_n_mels(&context)),
        .weights_bytes = weights_bytes,
        .on_accelerator = on_accelerator,
    };
}

enum class DecodeOutcome { Ok, Failed, TooLong };

// Owns a miniaudio decoder for one decode: miniaudio's handle is plain
// storage that `ma_decoder_uninit` releases.
class PcmDecoder {
public:
    PcmDecoder(std::span<const std::uint8_t> bytes, const ma_decoder_config& config) noexcept
        : ready_(ma_decoder_init_memory(bytes.data(), bytes.size(), &config, &decoder_) ==
                 MA_SUCCESS) {}
    PcmDecoder(const PcmDecoder&) = delete;
    PcmDecoder& operator=(const PcmDecoder&) = delete;
    ~PcmDecoder() {
        if (ready_) ma_decoder_uninit(&decoder_);
    }

    [[nodiscard]] bool ready() const noexcept { return ready_; }
    [[nodiscard]] ma_decoder& get() noexcept { return decoder_; }

private:
    ma_decoder decoder_{};
    bool ready_ = false;
};

// Reads one second at a time: VBR MP3 cannot always report its length up
// front, so the 30-minute cap is enforced while decoding, never after it.
DecodeOutcome read_pcm(ma_decoder& decoder, std::vector<float>& samples) {
    constexpr ma_uint64 chunk = kAsrSampleRate;
    // NOLINTNEXTLINE(skippy-no-raw-loops): a pull loop; the decoder reports its end by a short read
    for (;;) {
        if (samples.size() >= kAsrMaxSamples) return DecodeOutcome::TooLong;
        const std::size_t offset = samples.size();
        samples.resize(offset + chunk);
        ma_uint64 read = 0;
        const ma_result result =
            ma_decoder_read_pcm_frames(&decoder, samples.data() + offset, chunk, &read);
        samples.resize(offset + read);
        if (result == MA_AT_END || (result == MA_SUCCESS && read < chunk)) return DecodeOutcome::Ok;
        if (result != MA_SUCCESS) return DecodeOutcome::Failed;
    }
}

// The language whisper.cpp is given: checked against the model here and
// against whisper.cpp's own table.
struct DecoderLanguage {
    bool multilingual = false;
    std::string language;
};

std::expected<DecoderLanguage, AsrError> language_for(whisper_context& context,
                                                      const TranscribeOptions& options) {
    DecoderLanguage decoded{.multilingual = whisper_is_multilingual(&context) != 0, .language = {}};
    auto language = resolve_asr_language(options.language, options.translate, decoded.multilingual);
    if (!language) return std::unexpected(language.error());
    if (*language != "auto" && whisper_lang_id(language->c_str()) < 0) {
        return std::unexpected(AsrError{
            .kind = AsrErrorKind::InvalidArgument,
            .message = "unknown language '" + *language + "'",
        });
    }
    decoded.language = std::move(*language);
    return decoded;
}

// whisper.cpp's defaults plus what the caller asked for. The returned
// parameters borrow `decoded.language`, which must outlive them.
//
// The cancellation poll rides on the parameters: whisper.cpp polls it
// between encoder and decoder steps and hands it to each backend, so a poll
// consulted only after the run would let a cancelled call run to its end.
whisper_full_params full_params(
    const TranscribeOptions& options, const DecoderLanguage& decoded, AsrAbortCallback abort,
    // NOLINTNEXTLINE(skippy-no-raw-pointer): whisper.cpp's opaque callback context, handed on unread
    void* abort_user_data) {
    whisper_full_params full = whisper_full_default_params(WHISPER_SAMPLING_GREEDY);
    full.n_threads = clamp_asr_threads(options.n_threads, std::thread::hardware_concurrency());
    full.translate = options.translate;
    // An English-only model decodes as English whatever was asked for.
    full.language = decoded.multilingual ? decoded.language.c_str() : "en";
    full.detect_language = false;
    full.initial_prompt = options.prompt.empty() ? nullptr : options.prompt.c_str();
    full.temperature = std::max(0.0F, options.temperature);
    full.print_progress = false;
    full.print_realtime = false;
    full.print_special = false;
    full.print_timestamps = false;
    full.abort_callback = abort;
    full.abort_callback_user_data = abort_user_data;
    return full;
}

// `whisper_lang_str` answers null for an id outside its table, which no
// string_view may hold; that one pointer passes through here.
std::string language_name(int id) {
    if (id < 0 || whisper_lang_str(id) == nullptr) return {};
    return whisper_lang_str(id);
}

// Copies whisper.cpp's result table out of the state one call ran on. An
// undetected language falls back to the one that was asked for.
Transcription collect(whisper_state& state, const DecoderLanguage& decoded, std::size_t frames) {
    Transcription result;
    const int segment_count = whisper_full_n_segments_from_state(&state);
    // A negative count, which whisper.cpp never reports, reserves nothing.
    result.segments.reserve(skippy::narrow<std::size_t>(segment_count).value_or(0));
    // NOLINTNEXTLINE(skippy-no-raw-loops): whisper.cpp's result table is index-based
    for (int index = 0; index < segment_count; ++index) {
        // whisper.cpp reports segment bounds in 10 ms ticks.
        TranscriptSegment& segment = result.segments.emplace_back();
        segment.start_ms = whisper_full_get_segment_t0_from_state(&state, index) * 10;
        segment.end_ms = whisper_full_get_segment_t1_from_state(&state, index) * 10;
        segment.text = whisper_full_get_segment_text_from_state(&state, index);
        segment.no_speech_prob = whisper_full_get_segment_no_speech_prob_from_state(&state, index);
    }
    result.language = language_name(whisper_full_lang_id_from_state(&state));
    if (result.language.empty() && decoded.language != "auto") result.language = decoded.language;
    result.duration_seconds = static_cast<double>(frames) / static_cast<double>(kAsrSampleRate);
    return result;
}

} // namespace
#else
namespace {

// The one failure of a build without whisper.cpp.
AsrError unsupported() {
    return AsrError{.kind = AsrErrorKind::Unsupported,
                    .message = "this runtime was built without speech recognition"};
}

} // namespace
#endif

std::expected<std::vector<float>, AsrError> decode_audio(std::span<const std::uint8_t> bytes) {
#ifdef SKIPPY_HAS_WHISPER
    if (!is_supported_audio_container(bytes)) {
        return std::unexpected(AsrError{
            .kind = AsrErrorKind::InvalidArgument,
            .message = "unsupported audio format; send WAV, MP3, or FLAC",
        });
    }
    // The linear resampler low-passes before it decimates; the steepest filter
    // keeps 44.1/48 kHz content above 8 kHz out of the speech band.
    ma_decoder_config config = ma_decoder_config_init(ma_format_f32, 1, kAsrSampleRate);
    config.resampling.linear.lpfOrder = MA_MAX_FILTER_ORDER;
    PcmDecoder decoder(bytes, config);
    if (!decoder.ready()) {
        return std::unexpected(AsrError{
            .kind = AsrErrorKind::InvalidArgument,
            .message = "failed to decode the audio upload",
        });
    }
    std::vector<float> samples;
    switch (read_pcm(decoder.get(), samples)) {
    case DecodeOutcome::Ok: break;
    case DecodeOutcome::TooLong:
        return std::unexpected(AsrError{
            .kind = AsrErrorKind::InvalidArgument,
            .message = "the audio upload is longer than 30 minutes",
        });
    case DecodeOutcome::Failed:
        return std::unexpected(AsrError{
            .kind = AsrErrorKind::InvalidArgument,
            .message = "failed to decode the audio upload",
        });
    }
    if (samples.empty()) {
        return std::unexpected(AsrError{
            .kind = AsrErrorKind::InvalidArgument,
            .message = "the audio upload holds no samples",
        });
    }
    return samples;
#else
    (void)bytes;
    return std::unexpected(unsupported());
#endif
}

// NOLINTNEXTLINE(bugprone-easily-swappable-parameters): the path names the file and the device the backend it runs on; both are names
std::expected<AsrModel, AsrError> AsrModel::open(std::string_view path, std::string_view device) {
#ifdef SKIPPY_HAS_WHISPER
    auto choice = choose_device(device);
    if (!choice) return std::unexpected(choice.error());
    // whisper.cpp takes a NUL-terminated path; the view is only borrowed.
    const std::string model_path(path);
    whisper_context_params params = whisper_context_default_params();
    params.use_gpu = choice->use_gpu;
    params.gpu_device = choice->gpu_device;
    params.flash_attn = true;
    route_whisper_logs();
    std::unique_ptr<whisper_context, WhisperContextDeleter> context{
        whisper_init_from_file_with_params_no_state(model_path.c_str(), params)};
    if (!context) {
        return std::unexpected(AsrError{
            .kind = AsrErrorKind::ModelError,
            .message = "failed to load Whisper model from " + model_path,
        });
    }
    // Read before the context is moved into the model below.
    const AsrModelInfo info = describe(*context, file_bytes(model_path), choice->on_accelerator);
    return AsrModel{std::move(context), info};
#else
    (void)path;
    (void)device;
    return std::unexpected(unsupported());
#endif
}

std::expected<Transcription, AsrError> AsrModel::transcribe(
    std::span<const float> samples, const TranscribeOptions& options, AsrAbortCallback abort,
    // NOLINTNEXTLINE(skippy-no-raw-pointer): whisper.cpp's opaque callback context, passed unread
    void* abort_user_data) const {
#ifdef SKIPPY_HAS_WHISPER
    if (context_ == nullptr) {
        return std::unexpected(AsrError{
            .kind = AsrErrorKind::InvalidArgument,
            .message = "this ASR model was moved from; it holds no context",
        });
    }
    if (auto admitted = validate_asr_sample_count(samples.size()); !admitted) {
        return std::unexpected(admitted.error());
    }
    // whisper.cpp's ABI spells the context non-const. Every call below reads
    // it and writes only the state this call owns.
    whisper_context& context = *context_;
    auto decoded = language_for(context, options);
    if (!decoded) return std::unexpected(decoded.error());
    const whisper_full_params full = full_params(options, *decoded, abort, abort_user_data);
    // A decoder state of its own per call is what lets one model serve several threads.
    std::unique_ptr<whisper_state, WhisperStateDeleter> state(whisper_init_state(&context));
    if (!state) {
        return std::unexpected(AsrError{
            .kind = AsrErrorKind::RuntimeError,
            .message = "failed to allocate Whisper decoder state",
        });
    }
    const int frame_count = static_cast<int>(samples.size()); // bounded by: admitted above
    // `full` carries the poll, so whisper.cpp stops between decoder steps once
    // it asks to cancel.
    const int rc =
        whisper_full_with_state(&context, state.get(), full, samples.data(), frame_count);
    // whisper.cpp reports a cancelled run as a failure too; the caller's own
    // poll says which of the two it was.
    if (abort != nullptr && abort(abort_user_data)) {
        return std::unexpected(AsrError{
            .kind = AsrErrorKind::Cancelled,
            .message = "transcription cancelled",
        });
    }
    if (rc != 0) {
        return std::unexpected(AsrError{
            .kind = AsrErrorKind::RuntimeError,
            .message = "Whisper transcription failed with code " + std::to_string(rc),
        });
    }
    return collect(*state, *decoded, samples.size());
#else
    (void)samples;
    (void)options;
    (void)abort;
    (void)abort_user_data;
    return std::unexpected(unsupported());
#endif
}

} // namespace skippy::llama
