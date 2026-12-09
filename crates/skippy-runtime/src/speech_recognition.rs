use std::path::Path;

use anyhow::{Context, Result, anyhow};

use crate::logging::write_native_log_note;
use crate::native_timing::timed;

/// Sample rate of the PCM [`decode_audio`] returns and transcription expects.
pub const SPEECH_SAMPLE_RATE: u32 = skippy::ASR_SAMPLE_RATE;
/// Longest audio decoded or transcribed in one call: 30 minutes.
pub const MAX_SPEECH_SAMPLES: usize = skippy::ASR_MAX_SAMPLES;

/// Shape and weight memory of a loaded speech-recognition model.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SpeechRecognitionModelInfo {
    /// False for English-only (`.en`) Whisper models.
    pub multilingual: bool,
    pub vocab_size: u32,
    pub audio_layer_count: u32,
    pub text_layer_count: u32,
    pub mel_count: u32,
    pub weights_bytes: u64,
    pub on_accelerator: bool,
}

impl From<skippy::AsrModelInfo> for SpeechRecognitionModelInfo {
    fn from(info: skippy::AsrModelInfo) -> Self {
        Self {
            multilingual: info.multilingual,
            vocab_size: info.vocab_size,
            audio_layer_count: info.audio_layer_count,
            text_layer_count: info.text_layer_count,
            mel_count: info.mel_count,
            weights_bytes: info.weights_bytes,
            on_accelerator: info.on_accelerator,
        }
    }
}

/// Options for one transcription.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct TranscriptionOptions {
    /// ISO 639-1 code such as `"en"`; `None` detects the language.
    pub language: Option<String>,
    /// Translate the speech into English instead of transcribing it.
    pub translate: bool,
    /// Text that conditions the first window, such as expected vocabulary.
    pub prompt: Option<String>,
    /// `0.0` decodes greedily; above it samples, with fallback on low confidence.
    pub temperature: f32,
    /// CPU threads for the parts that run on the CPU; `0` picks a default.
    /// Values above the available parallelism are clamped to it.
    pub threads: usize,
}

/// One timed segment of a transcription.
#[derive(Debug, Clone, PartialEq)]
pub struct TranscriptSegment {
    pub start_ms: i64,
    pub end_ms: i64,
    pub text: String,
    /// Probability that the segment holds no speech.
    pub no_speech_prob: f32,
}

impl From<skippy::TranscriptSegment> for TranscriptSegment {
    fn from(segment: skippy::TranscriptSegment) -> Self {
        Self {
            start_ms: segment.start_ms,
            end_ms: segment.end_ms,
            text: segment.text,
            no_speech_prob: segment.no_speech_prob,
        }
    }
}

/// The segments and detected language of one transcription.
#[derive(Debug, Clone, PartialEq)]
pub struct Transcription {
    pub segments: Vec<TranscriptSegment>,
    /// ISO 639-1 code of the spoken language; empty when it is unknown.
    pub language: String,
    pub duration_seconds: f64,
}

impl From<skippy::Transcription> for Transcription {
    fn from(transcription: skippy::Transcription) -> Self {
        Self {
            segments: transcription
                .segments
                .into_iter()
                .map(TranscriptSegment::from)
                .collect(),
            language: transcription.language,
            duration_seconds: transcription.duration_seconds,
        }
    }
}

impl Transcription {
    /// The segments joined into one transcript with surrounding space trimmed.
    pub fn text(&self) -> String {
        self.segments
            .iter()
            .map(|segment| segment.text.as_str())
            .collect::<String>()
            .trim()
            .to_string()
    }
}

/// A loaded Whisper model.
///
/// Speech recognition does not load through `skippy_model_open`: it owns its
/// whisper.cpp model file and runs on the runtime's ggml backends.
pub struct SpeechRecognitionModel {
    model: skippy::AsrModel,
    info: SpeechRecognitionModelInfo,
}

impl SpeechRecognitionModel {
    /// Opens a whisper.cpp model file. `device` is `None` for the CPU backend,
    /// `"auto"` for the first GPU device, or a ggml backend device name such
    /// as `"MTL0"`.
    pub fn open(path: impl AsRef<Path>, device: Option<&str>) -> Result<Self> {
        ensure_speech_recognition_supported()?;
        let path = path.as_ref();
        let model_path = model_path(path)?;
        write_native_log_note(format!("asr_model_open begin path={}", path.display()));
        let model = timed("asr_model_open", || {
            skippy::AsrModel::open(model_path, device)
        })
        .with_context(|| format!("open speech model {}", path.display()))?;
        let info = SpeechRecognitionModelInfo::from(model.info());
        write_native_log_note(format!(
            "asr_model_open done path={} multilingual={} on_accelerator={}",
            path.display(),
            info.multilingual,
            info.on_accelerator
        ));
        Ok(Self { model, info })
    }

    pub fn info(&self) -> &SpeechRecognitionModelInfo {
        &self.info
    }

    /// Transcribes 16 kHz mono PCM, at most [`MAX_SPEECH_SAMPLES`].
    /// `cancelled` is polled between decoder steps; once it returns true the
    /// call fails instead of finishing. Backends poll it on the calling
    /// thread today; the `Sync` bound keeps it sound if one ever polls from
    /// a worker.
    pub fn transcribe<F>(
        &self,
        samples: &[f32],
        options: &TranscriptionOptions,
        cancelled: F,
    ) -> Result<Transcription>
    where
        F: Fn() -> bool + Sync,
    {
        // Both reach whisper.cpp as NUL-terminated strings, where an embedded
        // NUL would silently cut the text short.
        for (name, text) in [("language", &options.language), ("prompt", &options.prompt)] {
            if text.as_deref().is_some_and(|text| text.contains('\0')) {
                return Err(anyhow!("{name} contains a NUL byte"));
            }
        }
        let native = skippy::TranscribeOptions {
            language: options.language.clone().unwrap_or_default(),
            translate: options.translate,
            prompt: options.prompt.clone().unwrap_or_default(),
            temperature: options.temperature,
            n_threads: clamp_threads(options.threads),
        };
        timed("asr_transcribe", || {
            self.model.transcribe(samples, &native, cancelled)
        })
        .map(Transcription::from)
        .context("transcribe audio")
    }
}

/// The model path as the facade takes it: whisper.cpp opens it through a
/// NUL-terminated C string, so an interior NUL is refused rather than
/// truncating the name, and the bridge carries only UTF-8.
fn model_path(path: &Path) -> Result<&str> {
    let text = path.to_str().with_context(|| {
        format!(
            "open speech model {}: the path is not valid UTF-8",
            path.display()
        )
    })?;
    if text.contains('\0') {
        return Err(anyhow!("speech model path contains an interior NUL byte"));
    }
    Ok(text)
}

/// Decodes a WAV, MP3, or FLAC upload to 16 kHz mono PCM. Audio longer than
/// [`MAX_SPEECH_SAMPLES`] is refused while decoding.
pub fn decode_audio(bytes: &[u8]) -> Result<Vec<f32>> {
    ensure_speech_recognition_supported()?;
    timed("asr_decode_audio", || skippy::asr_decode_audio(bytes)).context("decode audio upload")
}

/// The shape a whisper.cpp model file declares in its header.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SpeechModelHeader {
    pub vocab_size: u32,
    pub audio_ctx: u32,
    pub audio_state: u32,
    pub audio_layer_count: u32,
    pub text_ctx: u32,
    pub text_state: u32,
    pub text_layer_count: u32,
    pub mel_count: u32,
}

/// Compute buffers one transcription allocates beyond its KV caches, sized
/// for the largest Whisper models.
const DECODER_COMPUTE_BYTES: u64 = 256 << 20;

impl SpeechModelHeader {
    /// Reads the header of a whisper.cpp model file: the `ggml` magic followed
    /// by Whisper's audio-context and mel-bin layout.
    ///
    /// Returns `Ok(None)` for files without the `ggml` magic (GGUF and the
    /// rest) or too short to hold a header. A file with the magic but another
    /// layout, such as a legacy llama.cpp `ggml` model, is an
    /// `InvalidData` error rather than silently "not Whisper", and so are I/O
    /// failures such as permissions. The layout check accepts the vocabulary
    /// sizes Whisper has shipped (51864 English-only, 51865, 51866 for
    /// large-v3); a future vocabulary would need adding here.
    pub fn read(path: impl AsRef<Path>) -> std::io::Result<Option<Self>> {
        use std::io::Read;

        const GGML_MAGIC: u32 = 0x6767_6d6c;
        /// Encoder positions every Whisper size uses: 30 s of audio at 50 Hz.
        const WHISPER_AUDIO_CTX: u32 = 1500;
        let mut bytes = [0u8; 44];
        match std::fs::File::open(path).and_then(|mut file| file.read_exact(&mut bytes)) {
            Ok(()) => {}
            Err(error) if error.kind() == std::io::ErrorKind::UnexpectedEof => return Ok(None),
            Err(error) => return Err(error),
        }
        let word = |index: usize| {
            u32::from_le_bytes([
                bytes[index * 4],
                bytes[index * 4 + 1],
                bytes[index * 4 + 2],
                bytes[index * 4 + 3],
            ])
        };
        let header = Self {
            vocab_size: word(1),
            audio_ctx: word(2),
            audio_state: word(3),
            audio_layer_count: word(5),
            text_ctx: word(6),
            text_state: word(7),
            text_layer_count: word(9),
            mel_count: word(10),
        };
        if word(0) != GGML_MAGIC {
            return Ok(None);
        }
        if (51_864..=51_866).contains(&header.vocab_size)
            && header.audio_ctx == WHISPER_AUDIO_CTX
            && matches!(header.mel_count, 80 | 128)
        {
            return Ok(Some(header));
        }
        Err(std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            format!(
                "ggml model file is not a Whisper layout (vocabulary {}, audio context {}, mel bins {})",
                header.vocab_size, header.audio_ctx, header.mel_count
            ),
        ))
    }

    /// Bytes one transcription's decoder state holds: f16 self- and
    /// cross-attention KV caches over every text layer, plus compute buffers.
    pub fn decoder_state_bytes(&self) -> u64 {
        let positions = u64::from(self.audio_ctx) + u64::from(self.text_ctx);
        let kv = 2 * 2 * positions * u64::from(self.text_layer_count) * u64::from(self.text_state);
        kv + DECODER_COMPUTE_BYTES
    }
}

/// Whether `path` holds a whisper.cpp model; see [`SpeechModelHeader::read`].
pub fn is_speech_recognition_model_file(path: impl AsRef<Path>) -> bool {
    matches!(SpeechModelHeader::read(path), Ok(Some(_)))
}

/// Whether the loaded native runtime can transcribe speech. A static build
/// answers for the whisper.cpp it was linked with; a dynamic one only once a
/// bundle that carries it is loaded.
pub fn speech_recognition_supported() -> bool {
    crate::native_runtime_loaded() && skippy::asr_supported()
}

fn ensure_speech_recognition_supported() -> Result<()> {
    if !speech_recognition_supported() {
        return Err(anyhow!(
            "native runtime was built without speech recognition"
        ));
    }
    Ok(())
}

/// Explicit thread counts are clamped to the available parallelism; zero
/// leaves the choice to the runtime.
fn clamp_threads(requested: usize) -> i32 {
    if requested == 0 {
        return 0;
    }
    let available = std::thread::available_parallelism().map_or(1, usize::from);
    i32::try_from(requested.min(available)).unwrap_or(i32::MAX)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn transcript_text_joins_segments_and_trims() {
        let transcription = Transcription {
            segments: vec![
                TranscriptSegment {
                    start_ms: 0,
                    end_ms: 1_000,
                    text: " Hello".into(),
                    no_speech_prob: 0.0,
                },
                TranscriptSegment {
                    start_ms: 1_000,
                    end_ms: 2_000,
                    text: " world. ".into(),
                    no_speech_prob: 0.0,
                },
            ],
            language: "en".into(),
            duration_seconds: 2.0,
        };
        assert_eq!(transcription.text(), "Hello world.");
    }

    #[test]
    fn whisper_headers_are_told_apart_from_other_ggml_files() {
        let dir = tempfile::tempdir().unwrap();
        let write = |name: &str, words: &[i32]| {
            let path = dir.path().join(name);
            let bytes = words
                .iter()
                .flat_map(|word| word.to_le_bytes())
                .collect::<Vec<_>>();
            std::fs::write(&path, bytes).unwrap();
            path
        };
        let magic = 0x6767_6d6c;
        // magic, n_vocab, n_audio_ctx, n_audio_state, n_audio_head,
        // n_audio_layer, n_text_ctx, n_text_state, n_text_head, n_text_layer,
        // n_mels
        let base_en = [magic, 51_864, 1500, 512, 8, 6, 448, 512, 8, 6, 80];
        let large_v3 = [magic, 51_866, 1500, 1280, 20, 32, 448, 1280, 20, 4, 128];
        let llama = [magic, 32_000, 4096, 256, 32, 32, 128, 1, 0, 0, 0];
        assert!(is_speech_recognition_model_file(write(
            "base.bin", &base_en
        )));
        let v3 = SpeechModelHeader::read(write("v3.bin", &large_v3))
            .unwrap()
            .unwrap();
        assert_eq!(v3.text_layer_count, 4);
        assert_eq!(v3.mel_count, 128);
        // (1500 + 448) positions x 4 layers x 1280 wide, K and V in f16.
        assert_eq!(
            v3.decoder_state_bytes(),
            4 * 1948 * 4 * 1280 + DECODER_COMPUTE_BYTES
        );
        assert!(!is_speech_recognition_model_file(write(
            "llama.bin",
            &llama
        )));
        assert!(!is_speech_recognition_model_file(write(
            "short.bin",
            &[magic]
        )));
        assert!(!is_speech_recognition_model_file(
            dir.path().join("missing")
        ));
        // Not ggml at all (GGUF), too short, and a ggml file of another
        // layout are told apart.
        let gguf = dir.path().join("model.gguf");
        std::fs::write(
            &gguf,
            b"GGUF\x03\x00\x00\x00 and more than forty-four bytes of header",
        )
        .unwrap();
        assert!(matches!(SpeechModelHeader::read(&gguf), Ok(None)));
        assert!(matches!(
            SpeechModelHeader::read(write("tiny.bin", &[magic])),
            Ok(None)
        ));
        let error = SpeechModelHeader::read(write("llama2.bin", &llama)).unwrap_err();
        assert_eq!(error.kind(), std::io::ErrorKind::InvalidData);
        assert!(SpeechModelHeader::read(dir.path().join("missing")).is_err());
    }

    #[test]
    fn explicit_thread_counts_never_exceed_the_hardware() {
        let available = std::thread::available_parallelism().map_or(1, usize::from);
        assert_eq!(clamp_threads(0), 0);
        assert_eq!(clamp_threads(1), 1);
        assert_eq!(clamp_threads(usize::MAX), available as i32);
    }

    /// The model and clip named by `SKIPPY_ASR_TEST_MODEL` and
    /// `SKIPPY_ASR_TEST_AUDIO` (WAV/MP3/FLAC).
    fn real_model_and_clip() -> (SpeechRecognitionModel, Vec<f32>) {
        let model = std::env::var_os("SKIPPY_ASR_TEST_MODEL").expect("set SKIPPY_ASR_TEST_MODEL");
        let audio = std::env::var_os("SKIPPY_ASR_TEST_AUDIO").expect("set SKIPPY_ASR_TEST_AUDIO");
        let device = std::env::var("SKIPPY_ASR_TEST_DEVICE").ok();
        let model = SpeechRecognitionModel::open(model, device.as_deref()).unwrap();
        let samples = decode_audio(&std::fs::read(audio).unwrap()).unwrap();
        (model, samples)
    }

    /// One model serves concurrent transcriptions, each with its own decoder
    /// state, and they agree with each other.
    #[test]
    #[ignore = "needs SKIPPY_ASR_TEST_MODEL and SKIPPY_ASR_TEST_AUDIO"]
    fn concurrent_transcriptions_share_one_model() {
        let (model, samples) = real_model_and_clip();
        let texts = std::thread::scope(|scope| {
            let workers = (0..2)
                .map(|_| {
                    scope.spawn(|| {
                        model
                            .transcribe(&samples, &TranscriptionOptions::default(), || false)
                            .unwrap()
                            .text()
                    })
                })
                .collect::<Vec<_>>();
            workers
                .into_iter()
                .map(|worker| worker.join().unwrap())
                .collect::<Vec<_>>()
        });
        assert!(!texts[0].is_empty());
        assert_eq!(texts[0], texts[1]);
    }

    #[test]
    #[ignore = "needs SKIPPY_ASR_TEST_MODEL and SKIPPY_ASR_TEST_AUDIO"]
    fn transcribes_a_real_clip() {
        let (model, samples) = real_model_and_clip();
        let transcription = model
            .transcribe(&samples, &TranscriptionOptions::default(), || false)
            .unwrap();
        assert!(!transcription.text().is_empty());
        assert!(transcription.duration_seconds > 0.0);
        let cancelled = model.transcribe(&samples, &TranscriptionOptions::default(), || true);
        assert!(cancelled.is_err());
    }
}
