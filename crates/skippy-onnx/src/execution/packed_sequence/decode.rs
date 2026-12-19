use super::*;

pub(super) struct PromptChoice {
    pub(super) first: i32,
    pub(super) close_initial: Option<usize>,
    pub(super) opening_alternative: Option<u32>,
    pub(super) first_choice: Option<(f32, Option<usize>)>,
}

impl PromptChoice {
    pub(super) fn select(
        logits: &[u16],
        layout: &Layout,
        policy: &TokenPolicy<'_>,
        initial: Option<&InitialChoice<'_>>,
        traces_scores: bool,
    ) -> Result<Self> {
        ensure!(
            logits.len() == layout.vocabulary && finite(logits),
            "invalid packed prompt logits"
        );
        let (first, best) = logits
            .iter()
            .zip(policy.allowed_at_start)
            .enumerate()
            .filter(|(_, (_, allowed))| **allowed != 0)
            .max_by_key(|(_, (bits, _))| ordered_score(**bits))
            .map(|(index, (&bits, _))| (index, f16::from_bits(bits).to_f32()))
            .context("packed prompt has no allowed token")?;
        let first_alternative = initial
            .map(|guard| guard.alternative(logits, policy.allowed_at_start, first, best))
            .transpose()?
            .flatten();
        let close_initial = first_alternative
            .filter(|(_, gap)| initial.is_some_and(|guard| *gap <= guard.minimum_gap))
            .map(|(id, _)| id);
        let opening_alternative = first_alternative
            .filter(|(_, gap)| *gap <= lexical_choice_gap())
            .and_then(|(id, _)| u32::try_from(id).ok());
        let first_choice = traces_scores.then(|| {
            let runner_up = logits
                .iter()
                .zip(policy.allowed_at_start)
                .enumerate()
                .filter(|(index, (_, allowed))| *index != first && **allowed != 0)
                .map(|(index, (&value, _))| (index, f16::from_bits(value).to_f32()))
                .max_by(|a, b| a.1.total_cmp(&b.1));
            let margin = best - runner_up.map_or(f32::NEG_INFINITY, |(_, score)| score);
            (margin, runner_up.map(|(index, _)| index))
        });
        let first = i32::try_from(first)?;
        Ok(Self {
            first,
            close_initial,
            opening_alternative,
            first_choice,
        })
    }

    pub(super) fn terminal(&self, policy: &TokenPolicy<'_>) -> Result<Option<Decoded>> {
        let first = self.first;
        let eos = first == policy.eos;
        if !eos && policy.limit != 1 {
            return Ok(None);
        }
        if let Some(alternative) = self.close_initial {
            tracing::trace!(target: "skippy_onnx::execution::packed_sequence",
                first, alternative, "native first-token-only decision declined");
            anyhow::bail!(UncertainOpening);
        }
        self.trace_terminal(eos);
        Ok(Some(Decoded {
            tokens: if eos {
                Vec::new()
            } else {
                vec![u32::try_from(first)?]
            },
            review: Review::None,
            opening_alternative: None,
        }))
    }

    fn trace_terminal(&self, eos: bool) {
        if let Some((first_margin, runner_up)) = self.first_choice {
            let first = self.first;
            let message = if eos {
                "end in prefill"
            } else {
                "truncated in prefill"
            };
            tracing::trace!(target: "mesh_onnx::score_trace", first, first_margin, ?runner_up, "{message}");
        }
    }

    pub(super) fn check_continuation(
        &self,
        initial: Option<&InitialChoice<'_>>,
        remaining: usize,
        score_margins: Option<&[f32]>,
    ) -> Result<()> {
        let first = self.first;
        let close_initial = self.close_initial;
        if let (Some(guard), Some(alternative)) = (initial, close_initial) {
            let gap = score_margins
                .and_then(|margins| margins.first().copied())
                .filter(|_| remaining > 0);
            if guard.remaining_is_uncertain(gap) {
                tracing::trace!(target: "skippy_onnx::execution::packed_sequence", first, alternative, continuation_gap = ?gap, "native opening choices declined");
                anyhow::bail!(UncertainOpening);
            }
        }
        Ok(())
    }

    pub(super) fn trace(&self, tokens: &[i32], score_margins: Option<&[f32]>) {
        let first = self.first;
        if let (Some((first_margin, runner_up)), Some(margins)) = (self.first_choice, score_margins)
        {
            tracing::trace!(target: "mesh_onnx::score_trace", first, first_margin,
                tokens = ?tokens, gaps = ?&margins[..tokens.len()], ?runner_up, "packed choices");
        }
    }
}

pub(super) struct DecodeTurn<'a> {
    pub(super) first: i32,
    pub(super) attention_bias: &'a [f32],
    pub(super) policy: &'a TokenPolicy<'a>,
    pub(super) cancel: &'a AtomicBool,
    #[cfg(target_arch = "aarch64")]
    pub(super) initial: Option<&'a InitialChoice<'a>>,
}

pub(super) struct ContinuationOutput {
    pub(super) cursor: i32,
    pub(super) health: i32,
    pub(super) score_margins: Option<Vec<f32>>,
    pub(super) branch_window: Option<std::ops::Range<usize>>,
}

pub(super) fn run_continuation(
    decoder: &mut Decoder,
    output_tokens: &mut Vec<i32>,
    layout: &Layout,
    caches: Vec<&[u16]>,
    turn: DecodeTurn<'_>,
    #[cfg(target_arch = "aarch64")] verified: Option<&mut packed::block::Continuation>,
) -> Result<ContinuationOutput> {
    let DecodeTurn {
        first,
        attention_bias,
        policy,
        cancel,
        ..
    } = turn;
    let past = i32::try_from(layout.prompt_length)?;
    let mut score_margins = None;
    let mut branch_window = None;
    let (cursor, health) = match decoder {
        Decoder::CoreMl(program) => {
            let token = [first];
            let past_length = [past];
            let eos = [policy.eos];
            let mut inputs = vec![
                cpu::Input::I32(&token),
                cpu::Input::I32(&past_length),
                cpu::Input::I32(&eos),
                cpu::Input::I32(policy.allowed),
                cpu::Input::Fp32(attention_bias),
            ];
            inputs.extend(layout.cache.iter().zip(caches).map(|(port, values)| {
                if port.grows {
                    cpu::Input::PaddedCache {
                        values,
                        length: layout.prompt_length,
                    }
                } else {
                    cpu::Input::Fp16(values)
                }
            }));
            let mut cursor = [0];
            let mut health = [0];
            program.predict_i32(
                &inputs,
                &mut [
                    (objc2_foundation::ns_string!("tokens"), output_tokens),
                    (objc2_foundation::ns_string!("final_length"), &mut cursor),
                    (objc2_foundation::ns_string!("cache_health"), &mut health),
                ],
            )?;
            (cursor[0], health[0])
        }
        Decoder::Native { program, padded } => {
            let mut inputs = Vec::with_capacity(caches.len());
            for ((port, source), target) in layout.cache.iter().zip(caches).zip(padded) {
                if port.grows {
                    let [_, heads, capacity, channels] = port.shape;
                    let source_stride = layout.prompt_length * channels;
                    let target_stride = capacity * channels;
                    ensure!(
                        source.len() == heads * source_stride,
                        "invalid native prompt cache size"
                    );
                    for (row, destination) in source
                        .chunks_exact(source_stride)
                        .zip(target.chunks_exact_mut(target_stride))
                    {
                        let (content, spare) = destination.split_at_mut(source_stride);
                        content.copy_from_slice(row);
                        spare.fill(0);
                    }
                    inputs.push(target.as_slice());
                } else {
                    inputs.push(source);
                }
            }
            let request = packed::Request {
                first,
                past_length: past,
                eos: policy.eos,
                allowed: policy.allowed,
                attention_bias,
                cache: &inputs,
            };
            #[cfg(target_arch = "aarch64")]
            let generated = verified.and_then(|decoder| run_verified(decoder, &request, &turn));
            #[cfg(not(target_arch = "aarch64"))]
            let generated = None;
            check_cancel(cancel)?;
            let result = match generated {
                Some(generated) => generated,
                None => program.run(request)?,
            };
            ensure!(
                result.tokens.len() == output_tokens.len(),
                "invalid native decoder output length"
            );
            *output_tokens = result.tokens;
            score_margins = result.score_margins;
            branch_window = result.branch_window;
            (result.final_length, result.cache_health)
        }
    };
    Ok(ContinuationOutput {
        cursor,
        health,
        score_margins,
        branch_window,
    })
}

#[cfg(target_arch = "aarch64")]
fn run_verified(
    decoder: &mut packed::block::Continuation,
    request: &packed::Request<'_>,
    turn: &DecodeTurn<'_>,
) -> Option<packed::Output> {
    let branch = turn.initial.and_then(|guard| {
        guard
            .compact_lexical
            .map(|lexical| packed::block::BranchPolicy {
                lexical,
                classes: guard.classes,
            })
    });
    match decoder.run(request, turn.policy.limit, turn.cancel, branch) {
        Ok(generated) => {
            tracing::trace!(target: "mesh_onnx::device_block", source = "onnx", "native device block completed");
            Some(generated)
        }
        Err(error) => {
            tracing::debug!(target: "mesh_onnx::device_block", source = "onnx", %error, "native device block fell back to CPU continuation");
            None
        }
    }
}

pub(super) fn trace_stage_timings(
    stage_start: Option<std::time::Instant>,
    encoded_at: Option<std::time::Instant>,
    prompted_at: Option<std::time::Instant>,
) {
    if let (Some(start), Some(encoded_at), Some(prompted_at)) =
        (stage_start, encoded_at, prompted_at)
    {
        tracing::trace!(target: "mesh_onnx::sequence_timing",
            encode_ns = (encoded_at - start).as_nanos() as u64,
            prompt_ns = (prompted_at - encoded_at).as_nanos() as u64,
            continuation_ns = prompted_at.elapsed().as_nanos() as u64,
            "packed sequence stage timings");
    }
}

pub(super) fn review_continuation(
    initial: Option<&InitialChoice<'_>>,
    policy: &TokenPolicy<'_>,
    tokens: &[i32],
    score_margins: Option<&[f32]>,
    branch_window: Option<&std::ops::Range<usize>>,
) -> Result<Review> {
    let Some((guard, minimum_gap)) =
        initial.and_then(|guard| guard.late_tie_gap.map(|gap| (guard, gap)))
    else {
        return Ok(Review::None);
    };
    let examined = tokens.len().min(policy.limit - 1);
    let margins = score_margins
        .and_then(|margins| margins.get(..examined))
        .context("missing continuation score gaps")?;
    if let Some((step, &gap)) = margins.iter().enumerate().find(|(step, gap)| {
        gap.is_nan()
            || (**gap <= minimum_gap && !branch_window.is_some_and(|window| window.contains(step)))
    }) {
        tracing::trace!(target: "skippy_onnx::execution::packed_sequence", step, gap, "native continuation choice declined");
        ensure!(
            guard.keep_complete_candidate,
            "close alternatives in the generated text"
        );
        return Ok(if guard.compact_lexical.is_some() {
            Review::Context
        } else {
            Review::Cpu
        });
    }
    if let (None, Some(lexical)) = (branch_window, guard.compact_lexical) {
        return Ok(review_lexical(&tokens[..examined], margins, lexical));
    }
    Ok(Review::None)
}

fn review_lexical(tokens: &[i32], margins: &[f32], lexical: &[bool]) -> Review {
    // Check word-bearing choices when a competitor has at least two thirds of
    // the winner's probability on the compact route.
    let lexical_gap = lexical_choice_gap();
    let choice = tokens
        .iter()
        .zip(margins)
        .enumerate()
        .find(|(_, (token, gap))| {
            **gap <= lexical_gap
                && usize::try_from(**token)
                    .ok()
                    .and_then(|id| lexical.get(id))
                    .copied()
                    .unwrap_or(true)
        });
    if let Some((step, (_, gap))) = choice {
        tracing::trace!(target: "skippy_onnx::execution::packed_sequence",
            step,
            gap,
            "compact sequence lexical choice requires CPU review"
        );
        Review::Cpu
    } else {
        Review::None
    }
}
