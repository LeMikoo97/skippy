//! Dispatch an ANE encoder and prefill followed by a fixed-capacity CPU decoder.

use std::{
    path::Path,
    sync::atomic::{AtomicBool, Ordering},
};

use anyhow::{Context, Result, ensure};
use half::f16;
use objc2_core_ml::MLMultiArrayDataType as DType;

use super::{compact_decoder::cached_step::packed, coreml_program::cpu, direct_ane};

#[cfg(target_arch = "aarch64")]
mod compile;
#[cfg(target_arch = "aarch64")]
mod control_token;
mod decode;
use decode::{
    ContinuationOutput, DecodeTurn, PromptChoice, review_continuation, run_continuation,
    trace_stage_timings,
};
#[cfg(target_arch = "aarch64")]
pub(crate) mod service;
#[cfg(target_arch = "aarch64")]
use compile::{Compiled, Spec};

#[derive(Clone, Copy)]
pub enum PromptInput {
    EncoderOutput(usize),
    AttentionBias,
    TokenEmbeddings,
}

pub enum CacheSource {
    PromptOutput(usize),
    Constant(Box<[u16]>),
}

pub struct CachePort {
    pub name: String,
    pub shape: [usize; 4],
    pub grows: bool,
    pub source: CacheSource,
}

pub struct Layout {
    pub prompt_inputs: Vec<PromptInput>,
    pub logits: usize,
    pub cache: Vec<CachePort>,
    pub prompt_length: usize,
    pub capacity: usize,
    pub cross_width: usize,
    pub vocabulary: usize,
}

pub struct TokenPolicy<'a> {
    pub allowed_at_start: &'a [i32],
    pub allowed: &'a [i32],
    pub eos: i32,
    pub limit: usize,
}

pub(crate) struct InitialChoice<'a> {
    pub classes: &'a [u32],
    pub minimum_gap: f32,
    pub continuation_gap: f32,
    pub late_tie_gap: Option<f32>,
    pub compact_lexical: Option<&'a [bool]>,
    pub keep_complete_candidate: bool,
}

fn lexical_choice_gap() -> f32 {
    1.5f32.ln()
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum Review {
    None,
    Context,
    Cpu,
    Completion,
}

#[derive(Debug)]
struct UncertainOpening;

impl std::fmt::Display for UncertainOpening {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter.write_str("the native decoder could not confirm its opening choice")
    }
}

impl std::error::Error for UncertainOpening {}

impl InitialChoice<'_> {
    fn alternative(
        &self,
        logits: &[u16],
        allowed: &[i32],
        selected: usize,
        best: f32,
    ) -> Result<Option<(usize, f32)>> {
        let class = self
            .classes
            .get(selected)
            .copied()
            .context("missing initial token class")?;
        let maximum_gap = if self.compact_lexical.is_some() {
            self.minimum_gap.max(lexical_choice_gap())
        } else {
            self.minimum_gap
        };
        let minimum = minimum_score(best, maximum_gap);
        Ok(logits
            .iter()
            .zip(allowed)
            .enumerate()
            .filter(|(id, (value, allowed))| {
                ordered_score(**value) >= minimum
                    && **allowed != 0
                    && *id != selected
                    && self.classes.get(*id).is_none_or(|&other| other != class)
            })
            .max_by_key(|(_, (value, _))| ordered_score(**value))
            .map(|(id, (&value, _))| (id, best - f16::from_bits(value).to_f32())))
    }

    fn remaining_is_uncertain(&self, gap: Option<f32>) -> bool {
        gap.is_none_or(|gap| gap.is_nan() || gap <= self.continuation_gap)
    }
}

pub struct Program {
    encoder: Option<direct_ane::Program>,
    prompt: direct_ane::Program,
    joined_hidden: Option<usize>,
    decoder: Decoder,
    #[cfg(target_arch = "aarch64")]
    verified: Option<packed::block::Continuation>,
    layout: Layout,
    bias_half: Vec<u16>,
    output_tokens: Vec<i32>,
}

struct Decoded {
    tokens: Vec<u32>,
    review: Review,
    opening_alternative: Option<u32>,
}

enum Decoder {
    CoreMl(cpu::Program),
    Native {
        program: packed::Program,
        padded: Vec<Vec<u16>>,
    },
}

impl Layout {
    fn validate(&self) -> Result<()> {
        ensure!(
            self.prompt_length > 0
                && self.prompt_length < self.capacity
                && self.capacity <= i32::MAX as usize
                && self.cross_width > 0
                && self.vocabulary > 0
                && self.vocabulary <= i32::MAX as usize,
            "incompatible packed decoder dimensions"
        );
        ensure!(
            self.cache.iter().any(|port| port.grows),
            "decoder layout has no growing cache"
        );
        for port in &self.cache {
            let [batch, heads, width, channels] = port.shape;
            let expected = if port.grows {
                self.capacity
            } else {
                self.cross_width
            };
            ensure!(
                batch == 1 && heads > 0 && channels > 0 && width == expected,
                "incompatible decoder cache shape at {}",
                port.name
            );
        }
        Ok(())
    }
}

impl Program {
    pub fn load(
        encoder: direct_ane::Program,
        prompt: direct_ane::Program,
        decoder_package: &Path,
        layout: Layout,
    ) -> Result<Self> {
        layout.validate()?;
        let cross_bias = [1, 1, layout.cross_width];
        let allowed = [1, 1, layout.vocabulary];
        let mut ports = vec![
            cpu::Port {
                name: "input_token",
                shape: &[1],
                data_type: DType::Int32,
            },
            cpu::Port {
                name: "past_length",
                shape: &[1],
                data_type: DType::Int32,
            },
            cpu::Port {
                name: "end_token",
                shape: &[1],
                data_type: DType::Int32,
            },
            cpu::Port {
                name: "allowed",
                shape: &allowed,
                data_type: DType::Int32,
            },
            cpu::Port {
                name: "cross_bias",
                shape: &cross_bias,
                data_type: DType::Float32,
            },
        ];
        for port in &layout.cache {
            ports.push(cpu::Port {
                name: &port.name,
                shape: &port.shape,
                data_type: DType::Float16,
            });
        }
        let decoder = cpu::Program::load(decoder_package, &ports)?;
        Ok(Self::new(
            Some(encoder),
            prompt,
            None,
            Decoder::CoreMl(decoder),
            layout,
        ))
    }

    pub fn load_native(
        encoder: direct_ane::Program,
        prompt: direct_ane::Program,
        decoder: packed::Program,
        layout: Layout,
    ) -> Result<Self> {
        Self::load_native_stage(Some(encoder), prompt, None, decoder, layout)
    }

    fn load_native_stage(
        encoder: Option<direct_ane::Program>,
        prompt: direct_ane::Program,
        joined_hidden: Option<usize>,
        decoder: packed::Program,
        layout: Layout,
    ) -> Result<Self> {
        layout.validate()?;
        ensure!(
            encoder.is_some() != joined_hidden.is_some()
                && (encoder.is_some() || layout.prompt_inputs.is_empty()),
            "invalid joined prompt layout"
        );
        ensure!(
            decoder.cache_ports().len() == layout.cache.len()
                && decoder
                    .cache_ports()
                    .iter()
                    .zip(&layout.cache)
                    .all(|(a, b)| { a.name == b.name && a.shape == b.shape && a.grows == b.grows }),
            "native decoder cache signature mismatch"
        );
        let padded = layout
            .cache
            .iter()
            .map(|port| {
                if !port.grows {
                    return Ok(Vec::new());
                }
                let elements = port
                    .shape
                    .iter()
                    .try_fold(1usize, |n, &extent| n.checked_mul(extent))
                    .context("oversized native cache")?;
                Ok(vec![0; elements])
            })
            .collect::<Result<_>>()?;
        Ok(Self::new(
            encoder,
            prompt,
            joined_hidden,
            Decoder::Native {
                program: decoder,
                padded,
            },
            layout,
        ))
    }

    fn new(
        encoder: Option<direct_ane::Program>,
        prompt: direct_ane::Program,
        joined_hidden: Option<usize>,
        decoder: Decoder,
        layout: Layout,
    ) -> Self {
        Self {
            encoder,
            prompt,
            joined_hidden,
            decoder,
            #[cfg(target_arch = "aarch64")]
            verified: None,
            output_tokens: vec![-1; layout.capacity],
            bias_half: vec![0; layout.cross_width],
            layout,
        }
    }

    #[cfg(target_arch = "aarch64")]
    fn has_verified(&self) -> bool {
        self.verified.is_some()
    }

    #[cfg(target_arch = "aarch64")]
    fn with_verified(mut self, continuation: packed::block::Continuation) -> Self {
        self.verified = Some(continuation);
        self
    }

    /// Return generated text IDs for a complete request or an error so the
    /// caller can restart using the original graph and fresh request state.
    pub fn run(
        &mut self,
        encoder_inputs: &[&[u16]],
        attention_bias: &[f32],
        policy: &TokenPolicy<'_>,
        cancel: &AtomicBool,
    ) -> Result<Vec<u32>> {
        Ok(self
            .run_with_prefix(
                encoder_inputs,
                attention_bias,
                policy,
                cancel,
                None,
                |_, _| Ok(None),
            )?
            .tokens)
    }

    fn run_with_prefix<'prefix>(
        &mut self,
        encoder_inputs: &[&[u16]],
        attention_bias: &[f32],
        policy: &TokenPolicy<'_>,
        cancel: &AtomicBool,
        initial: Option<&InitialChoice<'_>>,
        prefix: impl FnOnce(&direct_ane::Outputs<'_>, &[u16]) -> Result<Option<&'prefix [u16]>>,
    ) -> Result<Decoded> {
        let layout = &self.layout;
        ensure!(
            policy.limit > 0
                && policy.allowed.len() == layout.vocabulary
                && policy.allowed_at_start.len() == layout.vocabulary
                && is_allowed(policy.allowed, policy.eos),
            "invalid packed decoder token policy"
        );
        ensure!(
            attention_bias.len() == layout.cross_width,
            "incorrect attention bias width"
        );
        for (output, &value) in self.bias_half.iter_mut().zip(attention_bias) {
            *output = f16::from_f32(value).to_bits();
        }
        ensure!(finite(&self.bias_half), "nonfinite packed attention bias");
        check_cancel(cancel)?;
        let stage_start =
            tracing::enabled!(target: "mesh_onnx::sequence_timing", tracing::Level::TRACE)
                .then(std::time::Instant::now);
        #[cfg(target_arch = "aarch64")]
        let use_resident = self.verified.is_some();
        #[cfg(not(target_arch = "aarch64"))]
        let use_resident = false;
        let (prompt, encoded_at) = if let Some(encoder) = &mut self.encoder {
            let encoded = encoder.run_with_outputs(encoder_inputs, use_resident)?;
            let encoded_at = stage_start.map(|_| std::time::Instant::now());
            check_cancel(cancel)?;
            let prefix = prefix(&encoded, &self.bias_half)?;
            check_cancel(cancel)?;
            let prompt_inputs = layout
                .prompt_inputs
                .iter()
                .map(|input| match *input {
                    PromptInput::EncoderOutput(slot) => {
                        let value = encoded.get(slot).context("missing encoder output slot")?;
                        ensure!(finite(value), "nonfinite packed encoder output");
                        Ok(value)
                    }
                    PromptInput::AttentionBias => Ok(self.bias_half.as_slice()),
                    PromptInput::TokenEmbeddings => prefix.context("missing runtime prefix rows"),
                })
                .collect::<Result<Vec<_>>>()?;
            (
                self.prompt.run_with_outputs(&prompt_inputs, use_resident)?,
                encoded_at,
            )
        } else {
            let prompt = self.prompt.run_with_outputs(encoder_inputs, use_resident)?;
            (prompt, stage_start.map(|_| std::time::Instant::now()))
        };
        let prompted_at = stage_start.map(|_| std::time::Instant::now());
        check_cancel(cancel)?;
        if let Some(slot) = self.joined_hidden {
            ensure!(finite(prompt.get(slot)?), "nonfinite packed encoder output");
        }
        let traces_scores = matches!(&self.decoder, Decoder::Native { program, .. } if program.traces_scores())
            && tracing::enabled!(target: "mesh_onnx::score_trace", tracing::Level::TRACE);
        let opening = PromptChoice::select(
            prompt.get(layout.logits).context("missing prompt logits")?,
            layout,
            policy,
            initial,
            traces_scores,
        )?;
        if let Some(done) = opening.terminal(policy)? {
            return Ok(done);
        }
        let mut caches = Vec::with_capacity(layout.cache.len());
        for port in &layout.cache {
            let values = match &port.source {
                CacheSource::PromptOutput(slot) => {
                    prompt.get(*slot).context("missing prompt cache output")?
                }
                CacheSource::Constant(values) => values,
            };
            ensure!(finite(values), "nonfinite packed prompt cache");
            caches.push(values);
        }
        let ContinuationOutput {
            cursor,
            health,
            score_margins,
            branch_window,
        } = run_continuation(
            &mut self.decoder,
            &mut self.output_tokens,
            layout,
            caches,
            DecodeTurn {
                first: opening.first,
                attention_bias,
                policy,
                cancel,
                #[cfg(target_arch = "aarch64")]
                initial,
            },
            #[cfg(target_arch = "aarch64")]
            self.verified.as_mut(),
        )?;
        trace_stage_timings(stage_start, encoded_at, prompted_at);
        check_cancel(cancel)?;
        ensure!(health == 1, "packed decoder cache health check failed");
        let remaining = usize::try_from(cursor)?
            .checked_sub(layout.prompt_length)
            .context("packed decoder cursor precedes the initial prompt")?;
        ensure!(
            remaining <= layout.capacity - layout.prompt_length,
            "packed decoder cursor exceeds cache capacity"
        );
        opening.check_continuation(initial, remaining, score_margins.as_deref())?;
        let tokens = &self.output_tokens[..remaining];
        let review = review_continuation(
            initial,
            policy,
            tokens,
            score_margins.as_deref(),
            branch_window.as_ref(),
        )?;
        opening.trace(tokens, score_margins.as_deref());
        Ok(Decoded {
            tokens: finish(opening.first, tokens, policy)?,
            review,
            opening_alternative: opening.opening_alternative,
        })
    }
}

pub(super) fn finite(values: &[u16]) -> bool {
    let (blocks, tail) = values.as_chunks::<32>();
    // Check the exponent bits in fixed groups so the compiler can batch the
    // validation, while still stopping at the first group with an infinity or NaN.
    blocks.iter().all(|block| {
        !block
            .iter()
            .fold(false, |bad, bits| bad | (bits & 0x7c00 == 0x7c00))
    }) && tail.iter().all(|bits| bits & 0x7c00 != 0x7c00)
}

fn ordered_score(bits: u16) -> u16 {
    bits ^ (0x8000 | ((bits as i16 >> 15) as u16))
}

fn minimum_score(best: f32, gap: f32) -> u16 {
    // Search the finite half-precision scores using the original FP32 gap
    // test, so rounding the cutoff cannot change which competitors qualify.
    let mut first = 0x0400;
    let mut last = 0xfc00;
    while first < last {
        let middle = first + (last - first) / 2;
        let bits = middle ^ if middle & 0x8000 == 0 { 0xffff } else { 0x8000 };
        if best - f16::from_bits(bits).to_f32() <= gap {
            last = middle;
        } else {
            first = middle + 1;
        }
    }
    first
}

fn is_allowed(mask: &[i32], token: i32) -> bool {
    usize::try_from(token)
        .ok()
        .and_then(|token| mask.get(token))
        .is_some_and(|&flag| flag != 0)
}

fn check_cancel(cancel: &AtomicBool) -> Result<()> {
    ensure!(!cancel.load(Ordering::Relaxed), "transcription cancelled");
    Ok(())
}

fn finish(first: i32, tail: &[i32], policy: &TokenPolicy<'_>) -> Result<Vec<u32>> {
    ensure!(
        tail.iter().all(|&token| is_allowed(policy.allowed, token)),
        "invalid packed decoder token"
    );
    let eos = tail.last() == Some(&policy.eos);
    let text = &tail[..tail.len() - usize::from(eos)];
    ensure!(
        !text.contains(&policy.eos),
        "packed decoder produced tokens after EOS"
    );
    ensure!(
        eos || text.len() >= policy.limit - 1,
        "packed decoder cache filled before EOS"
    );
    std::iter::once(first)
        .chain(text.iter().copied())
        .take(policy.limit)
        .map(|token| u32::try_from(token).context("invalid text token"))
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn packed_prefill_scan_matches_scalar_score_and_finiteness() {
        let best_and_gap = [(0.0, 0.0), (0.3, 0.3), (-1.0, 0.01), (25.0, 1.35f32.ln())];
        for (best, gap) in best_and_gap {
            let minimum = minimum_score(best, gap);
            for bits in 0..=u16::MAX {
                let score = f16::from_bits(bits);
                if score.is_finite() {
                    assert_eq!(ordered_score(bits) >= minimum, best - score.to_f32() <= gap);
                }
            }
        }
        assert!(ordered_score(0x8000) < ordered_score(0x0000));
        let mut values = [0u16; 65];
        for index in 0..values.len() {
            values[index] = 0xfc00;
            assert!(!finite(&values));
            values[index] = 0x7e01;
            assert!(!finite(&values));
            values[index] = 0;
        }
        assert!(finite(&values));
    }

    #[test]
    fn initial_choice_allows_close_equivalent_and_suppressed_tokens() {
        let initial = InitialChoice {
            classes: &[0, 0, 2, 3],
            minimum_gap: 0.3,
            continuation_gap: 1.4,
            late_tie_gap: None,
            compact_lexical: None,
            keep_complete_candidate: false,
        };
        let scores = [2.0, 1.99, 1.77, 1.5].map(|score| f16::from_f32(score).to_bits());
        assert_eq!(
            initial.alternative(&scores, &[1, 1, 0, 1], 0, 2.0).unwrap(),
            None
        );
        assert_eq!(
            initial
                .alternative(&scores, &[1, 1, 1, 1], 0, 2.0)
                .unwrap()
                .map(|(id, _)| id),
            Some(2)
        );
        assert!(initial.remaining_is_uncertain(Some(1.0)));
        assert!(!initial.remaining_is_uncertain(Some(3.0)));
    }

    #[test]
    fn only_returns_tokens_for_a_complete_or_truncated_sequence() -> Result<()> {
        let mut policy = TokenPolicy {
            allowed_at_start: &[1, 1, 0, 1],
            allowed: &[1, 1, 0, 1],
            eos: 3,
            limit: 4,
        };
        assert_eq!(finish(1, &[0, 3], &policy)?, [1, 0]);
        for invalid in [vec![0, -1], vec![0, 2, 3], vec![3, 1], vec![0, 0]] {
            assert!(finish(1, &invalid, &policy).is_err());
        }
        policy.limit = 2;
        assert_eq!(finish(1, &[0, 1], &policy)?, [1, 0]);
        Ok(())
    }
}
