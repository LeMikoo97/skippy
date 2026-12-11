use crate::native_timing::native_call;
use std::ffi::{CStr, CString};
use std::ptr;

use anyhow::{Context, Result, anyhow};

use crate::native::StageModel;
use crate::path_cstring::path_to_cstring;
use crate::session::StageSession;
use crate::{
    ActivationFrame, MediaInput, MediaPrefill, MediaPrefillChunkFrame, MediaPrefillFrame,
    SamplingConfig,
};

/// Audio encoding returned by the native speech generator.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SpeechOutputFormat {
    Wav,
    PcmS16Le,
}

/// Full-model speech inputs and deterministic sampling controls.
#[derive(Debug, Clone, PartialEq)]
pub struct SpeechSynthesisConfig {
    pub prompt: String,
    pub language: Option<String>,
    pub top_k: i32,
    pub top_p: f32,
    pub seed: u32,
    pub output_format: SpeechOutputFormat,
    pub max_frames: usize,
}

/// Complete generated audio and its native frame count. Raw PCM is mono;
/// multichannel generators are downmixed, while WAV retains its own channel header.
/// Reaching the configured
/// frame limit returns an error instead of this response.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SpeechAudio {
    pub bytes: Vec<u8>,
    pub sample_rate: u32,
    pub sample_count: u64,
    pub generated_frames: usize,
}

struct AudioGenerator(*mut skippy_ffi::MtmdHelperGenAudio);

impl Drop for AudioGenerator {
    /// Release the native generator without taking ownership of its contexts.
    fn drop(&mut self) {
        if !self.0.is_null() {
            unsafe { skippy_ffi::mtmd_helper_gen_audio_free(self.0) };
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn generate_speech_audio_inner(
    projector: &MediaProjector,
    session: &mut StageSession,
    lctx: *mut skippy_ffi::Opaque,
    config: &SpeechSynthesisConfig,
    info_n_channels: i32,
    prompt: &CString,
    language: Option<&CString>,
    cancellation_requested: impl Fn() -> bool,
) -> Result<SpeechAudio> {
    let generator = AudioGenerator(unsafe {
        native_call!(mtmd_helper_gen_audio_init(lctx, projector.raw))
    });
    if generator.0.is_null() {
        return Err(anyhow!("failed to initialize speech synthesis pipeline"));
    }
    let output_type = match config.output_format {
        SpeechOutputFormat::Wav => skippy_ffi::MtmdHelperGenAudioOutputType::Wav,
        SpeechOutputFormat::PcmS16Le => skippy_ffi::MtmdHelperGenAudioOutputType::Pcm,
    };
    let mut input = unsafe { skippy_ffi::mtmd_helper_gen_audio_inp_default() };
    input.seq_id = session.native_sequence_id()?;
    input.prompt = prompt.as_ptr();
    input.prompt_len = config.prompt.len();
    input.speaker_ref = ptr::null_mut();
    input.lang = language.map_or(ptr::null(), |value| value.as_ptr());
    input.top_k = config.top_k;
    input.top_p = config.top_p;
    input.seed = config.seed;
    input.out_type = output_type;
    if unsafe { native_call!(mtmd_helper_gen_audio_set_input(generator.0, &input)) } != 0 {
        return Err(anyhow!("speech synthesis rejected the input"));
    }
    let batch_size =
        i32::try_from(session.batch_size()?).context("speech batch size exceeds i32")?;
    loop {
        if cancellation_requested() {
            return Err(anyhow!("speech synthesis cancelled"));
        }
        let remaining =
            unsafe { native_call!(mtmd_helper_gen_audio_step_prompt(generator.0, batch_size)) };
        if remaining < 0 {
            return Err(anyhow!("speech prompt evaluation failed"));
        }
        if remaining == 0 {
            break;
        }
    }

    let sampling = SamplingConfig {
        enabled: true,
        seed: config.seed,
        top_k: config.top_k,
        top_p: config.top_p,
        ..SamplingConfig::default()
    };
    let mut sampled = session.sample_current(Some(&sampling))?;
    let mut hidden_state =
        unsafe { skippy_ffi::llama_get_embeddings_ith(lctx, -1) }.cast_const();
    if hidden_state.is_null() {
        return Err(anyhow!("speech backbone did not produce a hidden state"));
    }
    let mut generated_frames = 0usize;
    let mut stopped = false;
    while generated_frames < config.max_frames {
        if cancellation_requested() {
            return Err(anyhow!("speech synthesis cancelled"));
        }
        let mut next_hidden_state = ptr::null();
        let mut stop = false;
        let step = unsafe {
            native_call!(mtmd_helper_gen_audio_step_gen(
                generator.0,
                sampled,
                hidden_state,
                &mut next_hidden_state,
                &mut stop,
            ))
        };
        if step != 0 {
            return Err(anyhow!(
                "speech synthesis failed at frame {generated_frames}"
            ));
        }
        if stop || next_hidden_state.is_null() {
            stopped = true;
            break;
        }
        generated_frames += 1;
        hidden_state = next_hidden_state;
        // Only a further iteration consumes a sample: once the cap is
        // reached the frame is never generated and the loop fails below.
        if generated_frames < config.max_frames {
            sampled = session.sample_current(Some(&sampling))?;
        }
    }
    if !stopped {
        return Err(anyhow!(
            "speech synthesis exceeded the configured {} frame limit",
            config.max_frames
        ));
    }

    let mut sample_rate = 0_i32;
    let mut data = ptr::null();
    let mut data_len = 0usize;
    let mut sample_count = 0_i64;
    let output_status = unsafe {
        native_call!(mtmd_helper_gen_audio_get_output(
            generator.0,
            &mut sample_rate,
            &mut data,
            &mut data_len,
            &mut sample_count,
        ))
    };
    if output_status != 0 || data.is_null() || data_len == 0 {
        return Err(anyhow!("speech synthesis produced no audio"));
    }
    let native_bytes = unsafe { std::slice::from_raw_parts(data.cast::<u8>(), data_len) };
    let metadata = validated_speech_metadata(
        config.output_format,
        NativeSpeechMetadata {
            sample_rate,
            sample_count,
            channels: info_n_channels,
        },
        data_len,
    )?;
    let bytes = match config.output_format {
        SpeechOutputFormat::Wav => native_bytes.to_vec(),
        SpeechOutputFormat::PcmS16Le => pcm_f32_to_s16le(native_bytes, metadata.channels)?,
    };
    Ok(SpeechAudio {
        bytes,
        sample_rate: metadata.sample_rate,
        sample_count: metadata.sample_count,
        generated_frames,
    })
}

pub(crate) struct MediaProjector {
    pub(crate) raw: *mut skippy_ffi::MtmdContext,
    marker: String,
}

type MediaFrameEval = (
    usize,
    u64,
    Vec<i32>,
    ActivationFrame,
    Vec<MediaPrefillChunkFrame>,
);

mod chunk_aggregation;
mod chunk_capture;
mod declared_size;
mod decoded_budget;
mod rejected;
mod speech_output;
use chunk_aggregation::aggregate_media_chunk_outputs;
use chunk_capture::{ChunkCapture, capture_microbatch, split_chunk_frames};
use declared_size::check_declared_media_size;
use decoded_budget::DecodedMediaBudget;
pub use rejected::MediaRejected;
use speech_output::{
    NativeSpeechMetadata, pcm_f32_to_s16le, supports_one_shot_speech, validated_speech_metadata,
};

// The experimental C ABI owns synchronization internally for model/session use.
// Rust stage-server access is additionally serialized behind a Mutex.
unsafe impl Send for MediaProjector {}

/// Resolve the projector image token floor against the decode cap.
///
/// The decode budget exposes only the effective maximum, so an unset floor
/// (`-1`) cannot be read back here: native loading would fall back to the
/// projector's own default floor, which can sit above the capped maximum and
/// make a small image resolve to more tokens than one decode microbatch. Give
/// an unset floor the smallest positive value so the cap bounds every floor.
fn clamp_image_min_tokens(min: i32, decode_batch: i32) -> i32 {
    min.max(1).min(decode_batch)
}

impl MediaProjector {
    pub(crate) fn open(
        path: &str,
        staged: &skippy::StagedModel<'static>,
        config: &crate::RuntimeConfig,
    ) -> Result<Self> {
        let path = path_to_cstring(std::path::Path::new(path), "projector path")?;
        let raw_model: *const skippy_ffi::Opaque = staged.llama_model().cast();
        if raw_model.is_null() {
            return Err(anyhow!("model did not expose a llama_model handle"));
        }
        let mut params = unsafe { skippy_ffi::mtmd_context_params_default() };
        if let Some(use_gpu) = config.projector_use_gpu {
            params.use_gpu = use_gpu;
        }
        let marker = config
            .media_marker
            .as_deref()
            .map(CString::new)
            .transpose()
            .context("media_marker contains an interior NUL byte")?;
        if let Some(marker) = marker.as_ref() {
            params.media_marker = marker.as_ptr();
        }
        if let Some(value) = config.image_min_tokens {
            params.image_min_tokens =
                i32::try_from(value).context("image_min_tokens exceeds i32")?;
        }
        if let Some(value) = config.image_max_tokens {
            params.image_max_tokens =
                i32::try_from(value).context("image_max_tokens exceeds i32")?;
        }
        if let Some(value) = config.batch_max_tokens {
            params.batch_max_tokens =
                i32::try_from(value).context("batch_max_tokens exceeds i32")?;
        }
        // A projector that decodes images with non-causal attention must decode
        // each image in one batch and one microbatch; the decode helper rejects
        // a split image. Mirror llama-server's load-time cap and clamp the
        // vision token budget to the stage context's decode microbatch,
        // resolved the same way native context creation resolves it. Embedding
        // workloads grow the native microbatch to n_batch, so this estimate
        // never exceeds the real one.
        let decode_batch = i32::try_from(config.projector_decode_batch())
            .context("decode batch size exceeds i32")?;
        let budget = unsafe { skippy_ffi::mtmd_helper_get_decode_budget(path.as_ptr(), params) };
        if budget.use_non_causal && budget.image_max_tokens > decode_batch {
            crate::logging::write_native_log_note(format!(
                "capped projector image tokens from {} to {} so one non-causal image fits the {}-token decode microbatch",
                budget.image_max_tokens, decode_batch, decode_batch
            ));
            params.image_max_tokens = decode_batch;
            params.image_min_tokens = clamp_image_min_tokens(params.image_min_tokens, decode_batch);
        }
        let raw = unsafe { native_call!(mtmd_init_from_file(path.as_ptr(), raw_model, params)) };
        if raw.is_null() {
            return Err(anyhow!("failed to load multimodal projector {path:?}"));
        }
        Ok(Self {
            raw,
            marker: config.media_marker.clone().unwrap_or_else(Self::marker),
        })
    }

    fn marker() -> String {
        let marker = unsafe { skippy_ffi::mtmd_default_marker() };
        if marker.is_null() {
            "<__media__>".to_string()
        } else {
            unsafe { CStr::from_ptr(marker) }
                .to_string_lossy()
                .into_owned()
        }
    }
}

impl Drop for MediaProjector {
    fn drop(&mut self) {
        if !self.raw.is_null() {
            unsafe {
                native_call!(mtmd_free(self.raw));
            }
        }
    }
}

impl StageModel {
    pub fn media_marker(&self) -> String {
        self.media
            .as_ref()
            .map(|projector| projector.marker.clone())
            .unwrap_or_else(MediaProjector::marker)
    }

    pub fn has_media_projector(&self) -> bool {
        self.media.is_some()
    }

    /// Report whether the configured projector supports native audio generation.
    pub fn supports_speech_synthesis(&self) -> bool {
        self.media.as_ref().is_some_and(|projector| {
            let info = unsafe { skippy_ffi::mtmd_gen_audio_get_info(projector.raw) };
            supports_one_shot_speech(info.type_)
        })
    }

    /// Generate bounded audio while restoring the session's normal decode mode
    /// on success, cancellation, and native failure. Sessions remain exclusive.
    pub fn synthesize_speech(
        &self,
        session: &mut StageSession,
        config: &SpeechSynthesisConfig,
        cancellation_requested: impl Fn() -> bool,
    ) -> Result<SpeechAudio> {
        let projector = self
            .media
            .as_ref()
            .ok_or_else(|| anyhow!("speech synthesis requires a configured projector"))?;
        let info = unsafe { skippy_ffi::mtmd_gen_audio_get_info(projector.raw) };
        if !supports_one_shot_speech(info.type_) {
            return Err(anyhow!(
                "configured projector does not support one-shot speech synthesis"
            ));
        }
        if config.prompt.is_empty() || config.max_frames == 0 {
            return Err(anyhow!(
                "speech prompt and max_frames must not be empty or zero"
            ));
        }
        let prompt = CString::new(config.prompt.as_bytes())
            .context("speech prompt contains an interior NUL byte")?;
        let language = config
            .language
            .as_deref()
            .map(CString::new)
            .transpose()
            .context("speech language contains an interior NUL byte")?;
        let lctx = session.llama_context_ptr()?;

        session.reset()?;
        unsafe { skippy_ffi::llama_set_embeddings(lctx, true) };
        let run_result = (|| -> Result<SpeechAudio> {
            session.begin_external_decode()?;
            let inner = generate_speech_audio_inner(
                projector,
                session,
                lctx,
                config,
                info.n_channels,
                &prompt,
                language.as_ref(),
                cancellation_requested,
            );
            let end_res = session
                .end_external_decode()
                .context("end speech external-decode scope");
            let audio = inner?;
            end_res?;
            Ok(audio)
        })();
        // Restore logits output even when speech setup or generation exits with an error.
        unsafe { skippy_ffi::llama_set_embeddings(lctx, false) };
        match run_result {
            Ok(audio) => {
                session
                    .begin_external_decode()
                    .context("refresh stage program after speech synthesis")?;
                session
                    .end_external_decode()
                    .context("end stage-program refresh after speech synthesis")?;
                Ok(audio)
            }
            Err(err) => {
                if session.begin_external_decode().is_ok() {
                    let _ = session.end_external_decode();
                }
                Err(err)
            }
        }
    }

    fn eval_media(
        &self,
        session: &mut StageSession,
        prompt: &str,
        media: &[MediaInput],
    ) -> Result<(usize, u64)> {
        let projector = self
            .media
            .as_ref()
            .ok_or_else(|| anyhow!("model was not loaded with a multimodal projector"))?;
        if media.is_empty() {
            return Err(anyhow!("media prefill requires at least one media item"));
        }
        if prompt.is_empty() {
            return Err(anyhow!("media prompt must not be empty"));
        }

        struct Bitmap {
            raw: *mut skippy_ffi::MtmdBitmap,
            video: *mut skippy_ffi::MtmdHelperVideo,
        }
        impl Drop for Bitmap {
            fn drop(&mut self) {
                if !self.raw.is_null() {
                    unsafe {
                        skippy_ffi::mtmd_bitmap_free(self.raw);
                    }
                }
                if !self.video.is_null() {
                    unsafe {
                        skippy_ffi::mtmd_helper_video_free(self.video);
                    }
                }
            }
        }
        struct Chunks {
            raw: *mut skippy_ffi::MtmdInputChunks,
        }
        impl Drop for Chunks {
            fn drop(&mut self) {
                if !self.raw.is_null() {
                    unsafe {
                        skippy_ffi::mtmd_input_chunks_free(self.raw);
                    }
                }
            }
        }

        let mut bitmaps = Vec::with_capacity(media.len());
        let mut decoded = DecodedMediaBudget::default();
        for item in media {
            if item.bytes.is_empty() {
                return Err(anyhow!("media item must not be empty"));
            }
            check_declared_media_size(&item.bytes)?;
            let wrapper = unsafe {
                native_call!(mtmd_helper_bitmap_init_from_buf(
                    projector.raw,
                    item.bytes.as_ptr(),
                    item.bytes.len(),
                    false,
                    skippy_ffi::mtmd_helper_init_opt_default(),
                ))
            };
            // Take ownership before the null check: on a partial failure the
            // wrapper can still carry a video context that has to be freed.
            let bitmap = Bitmap {
                raw: wrapper.bitmap,
                video: wrapper.video_ctx,
            };
            if bitmap.raw.is_null() {
                return Err(anyhow!("failed to decode media item for projector"));
            }
            decoded.charge(unsafe { skippy_ffi::mtmd_bitmap_get_n_bytes(bitmap.raw) })?;
            bitmaps.push(bitmap);
        }

        let chunks = Chunks {
            raw: unsafe { skippy_ffi::mtmd_input_chunks_init() },
        };
        if chunks.raw.is_null() {
            return Err(anyhow!("failed to allocate multimodal input chunks"));
        }
        let prompt = CString::new(prompt.as_bytes())
            .context("multimodal prompt contains an interior NUL byte")?;
        let input_text = skippy_ffi::MtmdInputText {
            text: prompt.as_ptr(),
            text_len: prompt.as_bytes().len(),
            add_special: true,
            parse_special: true,
        };
        let bitmap_ptrs = bitmaps
            .iter()
            .map(|bitmap| bitmap.raw.cast_const())
            .collect::<Vec<_>>();
        let tokenize_status = unsafe {
            native_call!(mtmd_tokenize(
                projector.raw,
                chunks.raw,
                &input_text,
                bitmap_ptrs.as_ptr(),
                bitmap_ptrs.len(),
            ))
        };
        if tokenize_status != 0 {
            return Err(anyhow!(
                "multimodal tokenization failed with status {tokenize_status}"
            ));
        }

        let token_count = unsafe { skippy_ffi::mtmd_helper_get_n_tokens(chunks.raw) };
        if token_count == 0 {
            return Err(anyhow!("multimodal prompt produced no tokens"));
        }
        let n_past = session.staged()?.position();
        if n_past < 0 {
            return Err(anyhow!("skippy session is not initialized"));
        }
        let seq_id = session.native_sequence_id()?;
        let n_batch =
            i32::try_from(session.batch_size()?).context("session batch size exceeds i32")?;
        let lctx = session.llama_context_ptr()?;

        let (eval_status, new_n_past) = session.with_external_decode(|_session| {
            let mut new_n_past = 0_i32;
            let eval_status = unsafe {
                native_call!(mtmd_helper_eval_chunks(
                    projector.raw,
                    lctx,
                    chunks.raw,
                    n_past,
                    seq_id,
                    n_batch,
                    true,
                    &mut new_n_past,
                ))
            };
            Ok((eval_status, new_n_past))
        })?;
        if eval_status != 0 {
            return Err(anyhow!(
                "multimodal prompt evaluation failed with status {eval_status}"
            ));
        }

        session
            .staged_mut()?
            .set_position(new_n_past)
            .map_err(crate::error::stage_error)?;
        session.token_count =
            u64::try_from(new_n_past).context("multimodal position is negative")?;
        session.sync_state_position(session.token_count);

        Ok((token_count, session.token_count))
    }

    fn eval_media_frame(
        &self,
        session: &mut StageSession,
        prompt: &str,
        media: &[MediaInput],
    ) -> Result<MediaFrameEval> {
        let projector = self
            .media
            .as_ref()
            .ok_or_else(|| anyhow!("model was not loaded with a multimodal projector"))?;
        if media.is_empty() {
            return Err(anyhow!("media prefill requires at least one media item"));
        }
        if prompt.is_empty() {
            return Err(anyhow!("media prompt must not be empty"));
        }

        struct Bitmap {
            raw: *mut skippy_ffi::MtmdBitmap,
            video: *mut skippy_ffi::MtmdHelperVideo,
        }
        impl Drop for Bitmap {
            fn drop(&mut self) {
                if !self.raw.is_null() {
                    unsafe {
                        skippy_ffi::mtmd_bitmap_free(self.raw);
                    }
                }
                if !self.video.is_null() {
                    unsafe {
                        skippy_ffi::mtmd_helper_video_free(self.video);
                    }
                }
            }
        }
        struct Chunks {
            raw: *mut skippy_ffi::MtmdInputChunks,
        }
        impl Drop for Chunks {
            fn drop(&mut self) {
                if !self.raw.is_null() {
                    unsafe {
                        skippy_ffi::mtmd_input_chunks_free(self.raw);
                    }
                }
            }
        }

        let mut bitmaps = Vec::with_capacity(media.len());
        let mut decoded = DecodedMediaBudget::default();
        for item in media {
            if item.bytes.is_empty() {
                return Err(anyhow!("media item must not be empty"));
            }
            check_declared_media_size(&item.bytes)?;
            let wrapper = unsafe {
                native_call!(mtmd_helper_bitmap_init_from_buf(
                    projector.raw,
                    item.bytes.as_ptr(),
                    item.bytes.len(),
                    false,
                    skippy_ffi::mtmd_helper_init_opt_default(),
                ))
            };
            // Take ownership before the null check: on a partial failure the
            // wrapper can still carry a video context that has to be freed.
            let bitmap = Bitmap {
                raw: wrapper.bitmap,
                video: wrapper.video_ctx,
            };
            if bitmap.raw.is_null() {
                return Err(anyhow!("failed to decode media item for projector"));
            }
            decoded.charge(unsafe { skippy_ffi::mtmd_bitmap_get_n_bytes(bitmap.raw) })?;
            bitmaps.push(bitmap);
        }

        let chunks = Chunks {
            raw: unsafe { skippy_ffi::mtmd_input_chunks_init() },
        };
        if chunks.raw.is_null() {
            return Err(anyhow!("failed to allocate multimodal input chunks"));
        }
        let prompt = CString::new(prompt.as_bytes())
            .context("multimodal prompt contains an interior NUL byte")?;
        let input_text = skippy_ffi::MtmdInputText {
            text: prompt.as_ptr(),
            text_len: prompt.as_bytes().len(),
            add_special: true,
            parse_special: true,
        };
        let bitmap_ptrs = bitmaps
            .iter()
            .map(|bitmap| bitmap.raw.cast_const())
            .collect::<Vec<_>>();
        let tokenize_status = unsafe {
            native_call!(mtmd_tokenize(
                projector.raw,
                chunks.raw,
                &input_text,
                bitmap_ptrs.as_ptr(),
                bitmap_ptrs.len(),
            ))
        };
        if tokenize_status != 0 {
            return Err(anyhow!(
                "multimodal tokenization failed with status {tokenize_status}"
            ));
        }

        let token_count = unsafe { skippy_ffi::mtmd_helper_get_n_tokens(chunks.raw) };
        if token_count == 0 {
            return Err(anyhow!("multimodal prompt produced no tokens"));
        }
        let mut n_past = session.staged()?.position();
        if n_past < 0 {
            return Err(anyhow!("skippy session is not initialized"));
        }
        let seq_id = session.native_sequence_id()?;
        let n_batch =
            i32::try_from(session.batch_size()?).context("session batch size exceeds i32")?;
        let lctx = session.llama_context_ptr()?;

        let use_mrope = unsafe { skippy_ffi::mtmd_decode_use_mrope(projector.raw) };
        let (token_positions, chunk_frames, copied_tokens, n_past) =
            session.with_external_decode(|session| {
                let chunk_count = unsafe { skippy_ffi::mtmd_input_chunks_size(chunks.raw) };
                let mut token_positions = Vec::<[i32; 4]>::new();
                let mut chunk_frames = Vec::new();
                let mut copied_tokens = 0usize;
                for index in 0..chunk_count {
                    let chunk = unsafe { skippy_ffi::mtmd_input_chunks_get(chunks.raw, index) };
                    if chunk.is_null() {
                        return Err(anyhow!("multimodal chunk {index} is null"));
                    }
                    let chunk_type = unsafe { skippy_ffi::mtmd_input_chunk_get_type(chunk) };
                    let chunk_tokens = unsafe { skippy_ffi::mtmd_input_chunk_get_n_tokens(chunk) };
                    if chunk_tokens == 0 {
                        continue;
                    }
                    let chunk_token_ids = if chunk_type == skippy_ffi::MtmdInputChunkType::Text {
                        let mut text_token_count = 0usize;
                        let text_tokens = unsafe {
                            skippy_ffi::mtmd_input_chunk_get_tokens_text(
                                chunk,
                                &mut text_token_count,
                            )
                        };
                        if text_tokens.is_null() || text_token_count != chunk_tokens {
                            return Err(anyhow!(
                                "multimodal text chunk {index} token view did not match its declared token count"
                            ));
                        }
                        unsafe { std::slice::from_raw_parts(text_tokens, text_token_count) }
                            .to_vec()
                    } else {
                        Vec::new()
                    };
                    let chunk_positions = if use_mrope {
                        let chunk_positions = match chunk_type {
                            skippy_ffi::MtmdInputChunkType::Image => {
                                let image_tokens = unsafe {
                                    skippy_ffi::mtmd_input_chunk_get_tokens_image(chunk)
                                };
                                if image_tokens.is_null() {
                                    return Err(anyhow!(
                                        "multimodal image chunk {index} has no image tokens"
                                    ));
                                }
                                let mut positions = vec![
                                    skippy_ffi::MtmdDecoderPos {
                                        t: 0,
                                        x: 0,
                                        y: 0,
                                        z: 0,
                                    };
                                    chunk_tokens
                                ];
                                unsafe {
                                    skippy_ffi::mtmd_helper_image_get_decoder_pos(
                                        image_tokens,
                                        n_past,
                                        positions.as_mut_ptr(),
                                    );
                                }
                                positions
                                    .into_iter()
                                    .map(|position| {
                                        [
                                            i32::try_from(position.t).unwrap_or(i32::MAX),
                                            i32::try_from(position.y).unwrap_or(i32::MAX),
                                            i32::try_from(position.x).unwrap_or(i32::MAX),
                                            i32::try_from(position.z).unwrap_or(i32::MAX),
                                        ]
                                    })
                                    .collect::<Vec<_>>()
                            }
                            _ => (0..chunk_tokens)
                                .map(|offset| {
                                    let position = n_past.saturating_add(offset as i32);
                                    [position, position, position, 0]
                                })
                                .collect::<Vec<_>>(),
                        };
                        token_positions.extend(chunk_positions.iter().copied());
                        let mut flattened = Vec::with_capacity(chunk_tokens * 4);
                        for dim in 0..4 {
                            flattened.extend(chunk_positions.iter().map(|position| position[dim]));
                        }
                        flattened
                    } else {
                        Vec::new()
                    };
                    let mut new_n_past = n_past;
                    let mut capture = ChunkCapture::new(session);
                    let eval_status = unsafe {
                        native_call!(mtmd_helper_eval_chunk_single_with_callback(
                            projector.raw,
                            lctx,
                            chunk,
                            n_past,
                            seq_id,
                            n_batch,
                            false,
                            &mut new_n_past,
                            Some(capture_microbatch),
                            (&mut capture as *mut ChunkCapture<'_>).cast(),
                        ))
                    };
                    let frames = capture
                        .finish(eval_status)
                        .with_context(|| format!("capture multimodal chunk {index}"))?;
                    copied_tokens = copied_tokens
                        .checked_add(chunk_tokens)
                        .context("multimodal activation token count overflow")?;
                    chunk_frames.extend(split_chunk_frames(
                        frames,
                        &chunk_token_ids,
                        &chunk_positions,
                        chunk_tokens,
                    )?);
                    n_past = new_n_past;
                }
                Ok((token_positions, chunk_frames, copied_tokens, n_past))
            })?;

        session
            .staged_mut()?
            .set_position(n_past)
            .map_err(crate::error::stage_error)?;
        session.token_count = u64::try_from(n_past).context("multimodal position is negative")?;
        session.sync_state_position(session.token_count);

        if copied_tokens != token_count {
            return Err(anyhow!(
                "multimodal activation tokens copied {copied_tokens} did not match prompt tokens {token_count}"
            ));
        }
        let output = aggregate_media_chunk_outputs(&chunk_frames)?;
        let positions = if use_mrope {
            let mut positions = Vec::with_capacity(copied_tokens * 4);
            for dim in 0..4 {
                positions.extend(token_positions.iter().map(|position| position[dim]));
            }
            positions
        } else {
            Vec::new()
        };
        Ok((
            token_count,
            session.token_count,
            positions,
            output,
            chunk_frames,
        ))
    }

    pub fn prefill_media(
        &self,
        session: &mut StageSession,
        prompt: &str,
        media: &[MediaInput],
        sampling: Option<&SamplingConfig>,
    ) -> Result<MediaPrefill> {
        let (token_count, position) = self.eval_media(session, prompt, media)?;

        let first_token = session.sample_current(sampling)?;

        Ok(MediaPrefill {
            token_count,
            position,
            first_token,
        })
    }

    pub fn prefill_media_frame(
        &self,
        session: &mut StageSession,
        prompt: &str,
        media: &[MediaInput],
    ) -> Result<MediaPrefillFrame> {
        let (token_count, position, positions, output, chunks) =
            self.eval_media_frame(session, prompt, media)?;
        Ok(MediaPrefillFrame {
            token_count,
            position,
            positions,
            output,
            chunks,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::clamp_image_min_tokens;

    #[test]
    /// An unset image token floor must resolve inside the decode cap: the
    /// projector's hidden default floor can exceed one decode microbatch.
    fn image_min_tokens_unset_resolves_inside_the_decode_cap() {
        // A projector default floor of 64 exceeds the 32-token microbatch.
        let resolved = clamp_image_min_tokens(-1, 32);
        assert!(resolved >= 1, "floor stays positive: {resolved}");
        assert!(resolved <= 32, "floor stays inside the cap: {resolved}");
    }

    #[test]
    /// Configured floors are preserved up to the decode cap.
    fn image_min_tokens_configured_floor_follows_the_decode_cap() {
        assert_eq!(clamp_image_min_tokens(64, 128), 64);
        assert_eq!(clamp_image_min_tokens(64, 32), 32);
    }
}

#[cfg(test)]
#[path = "media/speech_session_tests.rs"]
mod speech_session_tests;
