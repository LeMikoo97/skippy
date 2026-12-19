//! Route native Whisper candidates through bounded original-decoder review.

use super::{
    CpuRetry, Generation, Session, Transcription, Whisper, audio, check_cancel, review_scores,
    service::{self, Outcome},
};
use crate::execution::packed_sequence::Review;
use anyhow::Result;
use ort::value::DynValue;
use std::sync::atomic::AtomicBool;

pub(super) struct Candidate {
    tokens: Vec<u32>,
    language: String,
    reason: Review,
}

pub(super) struct Pending {
    pub features: Vec<f32>,
    pub candidate: Option<Candidate>,
    pub uncertain_opening: bool,
}

pub(super) enum Attempt {
    Complete(Transcription),
    Pending(Pending),
}

impl Whisper {
    pub(super) fn run_native(
        &self,
        features: Vec<f32>,
        samples: usize,
        language: &str,
        max_output_tokens: usize,
        cancel: &AtomicBool,
    ) -> Result<Attempt> {
        let Some(worker) = self
            .native
            .as_ref()
            .filter(|worker| language != "auto" || worker.supports_selection())
        else {
            return Ok(Attempt::Pending(Pending {
                features,
                candidate: None,
                uncertain_opening: false,
            }));
        };
        let automatic = language == "auto";
        let prefix = if automatic {
            self.generation.prefix_tokens(self.generation.start)
        } else {
            self.generation.prefix(language)?
        };
        // Ask the original decoder to check an exceptionally sparse result
        // within the caller's token limit.
        let seconds = samples / audio::SAMPLE_RATE;
        let minimum_completion = if seconds >= 4 {
            seconds.min(max_output_tokens)
        } else {
            0
        };
        let (features, candidate, uncertain_opening) = match worker.run(
            features,
            &prefix,
            automatic,
            max_output_tokens,
            minimum_completion,
            cancel,
        )? {
            Outcome::Tokens(result) => {
                let detected = self.detected_language(result.selected, language)?;
                return self
                    .finish(result.tokens, detected, cancel)
                    .map(Attempt::Complete);
            }
            Outcome::Review {
                candidate,
                features,
            } => {
                let language = self.detected_language(candidate.selected, language)?;
                (
                    features,
                    Some(Candidate {
                        tokens: candidate.tokens,
                        language,
                        reason: candidate.review,
                    }),
                    false,
                )
            }
            Outcome::Uncertain(features) => (features, None, true),
            Outcome::Fallback(features) => (features, None, false),
        };
        Ok(Attempt::Pending(Pending {
            features,
            candidate,
            uncertain_opening,
        }))
    }

    fn detected_language(&self, selected: Option<i64>, language: &str) -> Result<String> {
        match selected {
            Some(token) => Ok(self.generation.language_name(token)?.to_owned()),
            None => Ok(language.to_owned()),
        }
    }

    pub(super) fn reference_tokens(
        &self,
        features: &[f32],
        candidate: Option<&Candidate>,
        max_output_tokens: usize,
        cancel: &AtomicBool,
    ) -> Result<Option<Vec<u32>>> {
        let (Some(worker), Some(candidate)) = (&self.reference_review, candidate) else {
            return Ok(None);
        };
        if candidate.reason == Review::Completion || candidate.tokens.len() >= max_output_tokens {
            return Ok(None);
        }
        let prefix = self.generation.prefix(&candidate.language)?;
        match worker.run(
            features.to_vec(),
            &prefix,
            false,
            max_output_tokens,
            0,
            cancel,
        )? {
            Outcome::Tokens(result) if result.tokens.len() < max_output_tokens => {
                Ok(Some(result.tokens))
            }
            _ => Ok(None),
        }
    }
}

pub(super) fn sessions<'a>(
    fallback: (&'a mut Session, &'a mut Session),
    cpu_retry: Option<&'a mut CpuRetry>,
    needs_review: bool,
    uncertain_opening: bool,
) -> ((&'a mut Session, &'a mut Session), bool) {
    let Some(cpu) = cpu_retry.filter(|_| needs_review || uncertain_opening) else {
        return (fallback, false);
    };
    match cpu.sessions() {
        Ok(sessions) => {
            trace_retry(uncertain_opening);
            (sessions, true)
        }
        Err(error) => {
            tracing::debug!(target: "skippy_onnx::adapters::whisper", %error, "CPU review graphs unavailable");
            (fallback, false)
        }
    }
}

fn trace_retry(uncertain_opening: bool) {
    if uncertain_opening {
        tracing::trace!(target: "mesh_onnx::execution::packed_sequence::service",
            "uncertain opening retried with original CPU graphs");
    } else {
        tracing::trace!(target: "mesh_onnx::execution::packed_sequence::service",
            "review retry uses original CPU graphs");
    }
}

pub(super) struct OriginalDecoder<'a> {
    pub generation: &'a Generation,
    pub hidden: &'a DynValue,
    pub requested_language: &'a str,
    pub max_output_tokens: usize,
    pub cancel: &'a AtomicBool,
    pub available: bool,
}

impl OriginalDecoder<'_> {
    pub(super) fn resume(
        &self,
        decoder: &mut Session,
        candidate: Option<&Candidate>,
    ) -> Result<Option<review_scores::VerifiedPrefix>> {
        let Some(candidate) = candidate
            .filter(|candidate| self.available && candidate.tokens.len() < self.max_output_tokens)
        else {
            return Ok(None);
        };
        match review_scores::resume_greedy(
            decoder,
            self.generation,
            self.hidden,
            self.requested_language,
            &candidate.tokens,
            &candidate.language,
            self.cancel,
        ) {
            Ok(result) => Ok(result),
            Err(error) => {
                check_cancel(self.cancel)?;
                tracing::debug!(target: "skippy_onnx::adapters::whisper", %error, "CPU review could not verify the transcript prefix");
                Ok(None)
            }
        }
    }

    pub(super) fn choose(
        &self,
        decoder: &mut Session,
        candidate: Option<Candidate>,
        reference: Option<Vec<u32>>,
        language: &str,
        text_tokens: &mut Vec<u32>,
    ) -> Result<()> {
        let Some(candidate) = candidate.filter(|candidate| candidate.language == language) else {
            return Ok(());
        };
        self.choose_native(decoder, candidate, language, text_tokens);
        if let Some(reference) = reference.filter(|reference| {
            self.available
                && text_tokens.len() < self.max_output_tokens
                && reference.len() * 4 >= text_tokens.len() * 3
        }) {
            self.choose_reference(decoder, reference, language, text_tokens)?;
        }
        Ok(())
    }

    fn choose_native(
        &self,
        decoder: &mut Session,
        candidate: Candidate,
        language: &str,
        text_tokens: &mut Vec<u32>,
    ) {
        if service::prefer_complete_candidate(&candidate.tokens, text_tokens) {
            tracing::trace!(target: "mesh_onnx::execution::packed_sequence::service", "using complete native transcript after a shorter retry");
            *text_tokens = candidate.tokens;
            return;
        }
        if self.available
            && candidate.reason != Review::Completion
            && candidate.tokens.len() < self.max_output_tokens
            && text_tokens.len() < self.max_output_tokens
            && self.original_prefers_native(decoder, &candidate, language, text_tokens)
        {
            tracing::trace!(target: "mesh_onnx::execution::packed_sequence::service", "original decoder preferred the complete native transcript");
            *text_tokens = candidate.tokens;
        }
    }

    fn original_prefers_native(
        &self,
        decoder: &mut Session,
        candidate: &Candidate,
        language: &str,
        text_tokens: &[u32],
    ) -> bool {
        match review_scores::prefer_native(
            decoder,
            self.generation,
            self.hidden,
            language,
            (&candidate.tokens, text_tokens),
            candidate.reason,
            self.cancel,
        ) {
            Ok(preferred) => preferred,
            Err(error) => {
                tracing::debug!(target: "skippy_onnx::adapters::whisper", %error, "review transcript scoring unavailable");
                false
            }
        }
    }

    fn choose_reference(
        &self,
        decoder: &mut Session,
        reference: Vec<u32>,
        language: &str,
        text_tokens: &mut Vec<u32>,
    ) -> Result<()> {
        match review_scores::reference_breaks_local_tie(
            decoder,
            self.generation,
            self.hidden,
            language,
            (&reference, text_tokens),
            self.cancel,
        ) {
            Ok(true) => {
                tracing::trace!(target: "mesh_onnx::execution::packed_sequence::service", "using packed CPU transcript after an original-decoder near tie");
                *text_tokens = reference;
            }
            Ok(false) => {}
            Err(error) => {
                check_cancel(self.cancel)?;
                tracing::debug!(target: "skippy_onnx::adapters::whisper", %error, "packed CPU transcript comparison unavailable");
            }
        }
        Ok(())
    }
}
