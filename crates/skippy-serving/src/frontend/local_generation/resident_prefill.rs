use super::cache_deadline::PrefillDeadline;
use crate::frontend::generation::StageOpenAiBackend;
use crate::frontend::iteration_scheduler::DirectSession;
use crate::frontend::iteration_scheduler::iteration_work::{
    CheckpointTarget, IterationWork, PromptStart, StepRequestMeta,
};
use skippy_inference_api::{CancellationToken, InferenceError, InferenceResult};
use skippy_protocol::{BatchConfig, PrefillChunk};
use skippy_runtime::SamplingConfig;
use skippy_scheduler::step_plan::PrefixKey;
use std::num::{NonZeroU32, NonZeroUsize};
use std::time::Instant;

const MAX_NATIVE_ITERATION_TOKENS: usize = 2_048;

/// How many of a prompt's tokens each step of its prefill takes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum PrefillChunking {
    /// The same count every step.
    Fixed(NonZeroUsize),
    /// A whole step while no other request is generating tokens. While some
    /// are, `shared` tokens less one for each of them, whose next tokens join
    /// the step: the prompt then holds them up by one shared step at a time.
    Adaptive {
        alone: NonZeroUsize,
        shared: NonZeroUsize,
    },
}

impl PrefillChunking {
    /// `step_tokens` is the most one direct iteration may carry. The
    /// scheduler refused an explicit shared count above it when it started.
    fn resolve(batch: &BatchConfig, n_ubatch: Option<u32>, step_tokens: usize) -> Self {
        let microbatch = usize::try_from(n_ubatch.unwrap_or(256))
            .unwrap_or(MAX_NATIVE_ITERATION_TOKENS)
            .clamp(1, MAX_NATIVE_ITERATION_TOKENS);
        let step = step_tokens.clamp(1, MAX_NATIVE_ITERATION_TOKENS);
        let tokens = |count: usize| NonZeroUsize::new(count).unwrap_or(NonZeroUsize::MIN);
        match batch.prefill_chunk.unwrap_or(PrefillChunk::Microbatch) {
            PrefillChunk::Microbatch => Self::Fixed(tokens(microbatch.min(step))),
            PrefillChunk::Adaptive { shared_tokens } => Self::Adaptive {
                alone: tokens(step),
                shared: tokens(
                    shared_tokens
                        .and_then(|shared| usize::try_from(shared.get()).ok())
                        .unwrap_or(microbatch)
                        .min(step),
                ),
            },
        }
    }

    /// The tokens the next step takes of the `remaining` ones while
    /// `generating` other sessions generate tokens. At least one while any
    /// remain.
    fn next(self, remaining: usize, generating: usize) -> usize {
        let tokens = match self {
            Self::Fixed(tokens) => tokens.get(),
            Self::Adaptive { alone, .. } if generating == 0 => alone.get(),
            Self::Adaptive { shared, .. } => shared.get().saturating_sub(generating).max(1),
        };
        tokens.min(remaining)
    }
}

/// One prompt's cooperative prefill: what all of its segments and chunks
/// share. Begun once per prompt, so a checkpoint boundary cannot send the rest
/// of the prompt behind prompts that began later.
pub(super) struct PromptPrefill<'a> {
    session_id: &'a str,
    start: PromptStart,
    started_at: Instant,
    total_prompt_tokens: usize,
    output_bound: Option<NonZeroU32>,
    restored_prefix_tokens: usize,
    captured_prefix_key: Option<PrefixKey>,
    deadline: PrefillDeadline,
    cancellation: Option<&'a CancellationToken>,
    /// Counts the prompt among the sessions the scheduler waits for, across
    /// its checkpoint boundaries too.
    _prefilling: DirectSession,
    session_batch_size: Option<usize>,
}

impl<'a> PromptPrefill<'a> {
    pub(super) fn begin(
        session_id: &'a str,
        total_prompt_tokens: usize,
        output_bound: Option<NonZeroU32>,
        restored_prefix_tokens: usize,
        deadline: PrefillDeadline,
        cancellation: Option<&'a CancellationToken>,
        prefilling: DirectSession,
    ) -> Self {
        Self {
            session_id,
            start: PromptStart::next(),
            started_at: Instant::now(),
            total_prompt_tokens,
            output_bound,
            restored_prefix_tokens,
            captured_prefix_key: None,
            deadline,
            cancellation,
            _prefilling: prefilling,
            session_batch_size: None,
        }
    }

    pub(super) fn with_session_batch_size(mut self, session_batch_size: usize) -> Self {
        self.session_batch_size = Some(session_batch_size);
        self
    }

    pub(super) fn note_captured_prefix(&mut self, key: PrefixKey, tokens: usize) {
        self.captured_prefix_key = Some(key);
        self.restored_prefix_tokens = tokens;
    }

    fn ensure_active(&self) -> InferenceResult<()> {
        if self
            .cancellation
            .is_some_and(CancellationToken::is_cancelled)
        {
            return Err(InferenceError::cancelled(
                "request cancelled during deferred suffix prefill",
            ));
        }
        if self.deadline.is_expired_at(Instant::now()) {
            return Err(InferenceError::timeout(
                "generation deadline exceeded during prompt prefill",
            ));
        }
        Ok(())
    }
}

pub(in crate::frontend) struct SuffixPrefillOutcome {
    pub(in crate::frontend) predicted: Option<i32>,
    pub(in crate::frontend) chunk_count: usize,
    pub(in crate::frontend) max_batch_size: usize,
    pub(in crate::frontend) runtime_lock_wait_ms: f64,
    pub(in crate::frontend) runtime_lock_hold_ms: f64,
}

impl StageOpenAiBackend {
    /// Submit deferred suffix chunks as first-class native iterations.
    /// Concurrent requests can therefore share a mixed batch instead of each
    /// cache-aware restore closure monopolizing the runtime through its whole
    /// suffix. Sampling is deliberately restricted to the final chunk. Every
    /// chunk carries the prompt's start, so the batch policy keeps the
    /// prompt's place between chunks. Each chunk is sized when it is sent, from
    /// the sessions generating tokens then.
    pub(super) fn prefill_suffix(
        &self,
        prompt: &PromptPrefill<'_>,
        segment_start: usize,
        checkpoint: Option<CheckpointTarget>,
        suffix: &[i32],
        sampling: Option<&SamplingConfig>,
        sample_last: bool,
    ) -> InferenceResult<SuffixPrefillOutcome> {
        if suffix.is_empty() {
            return Err(InferenceError::backend(
                "deferred suffix prefill requires at least one token",
            ));
        }
        let step_tokens = prompt.session_batch_size.map_or_else(
            || self.iteration_scheduler.max_iteration_tokens(),
            |batch_size| batch_size.min(self.iteration_scheduler.max_iteration_tokens()),
        );
        let planned_offer = self.iteration_scheduler.uses_step_planner()
            && self.config.batch.prefill_chunk.is_none();
        let chunking =
            PrefillChunking::resolve(&self.config.batch, self.config.n_ubatch, step_tokens);
        let channel = self.iteration_scheduler.direct_iteration_channel();
        let mut predicted = None;
        let mut chunk_count = 0usize;
        let mut max_batch_size = 0usize;
        let mut runtime_lock_wait_ms = 0.0;
        let mut runtime_lock_hold_ms = 0.0;
        let mut done = segment_start;
        let mut rest = suffix;
        while !rest.is_empty() {
            prompt.ensure_active()?;
            let offer_len = if planned_offer {
                rest.len().min(step_tokens).max(1)
            } else {
                let generating = self.iteration_scheduler.generating_sessions();
                chunking.next(rest.len(), generating)
            };
            let (chunk, tail) = rest.split_at(offer_len);
            let should_sample = sample_last && tail.is_empty();
            let remaining_prompt_tokens = prompt
                .total_prompt_tokens
                .saturating_sub(done)
                .max(rest.len());
            let next_checkpoint =
                checkpoint.and_then(|cp| NonZeroUsize::new(cp.boundary.saturating_sub(done)));
            let prefix_key = checkpoint.map(|cp| cp.key).or(prompt.captured_prefix_key);
            let restored_prefix_tokens = prompt.restored_prefix_tokens;
            let step_meta = StepRequestMeta {
                done_tokens: done,
                remaining_prompt_tokens: Some(remaining_prompt_tokens),
                prompt_started_at: Some(prompt.started_at),
                splittable: planned_offer,
                next_checkpoint,
                prefix_key,
                restored_prefix_tokens,
                produced_tokens: 0,
                context_tokens: done.saturating_add(chunk.len()),
                output_bound: prompt.output_bound,
            };
            let outcome = self.iteration_scheduler.execute_iteration_with_meta(
                &channel,
                prompt.session_id,
                chunk,
                &[],
                sampling,
                should_sample,
                IterationWork::Prompt(prompt.start),
                step_meta,
                Some(prompt.deadline.next_chunk(chunk.len())),
                prompt.cancellation,
            )?;
            let taken = outcome.consumed_tokens.clamp(1, chunk.len());
            chunk_count = chunk_count.saturating_add(1);
            max_batch_size = max_batch_size.max(outcome.batch_size);
            runtime_lock_wait_ms += outcome.runtime_lock_wait_ms;
            runtime_lock_hold_ms += outcome.runtime_lock_hold_ms;
            if should_sample && taken == chunk.len() {
                predicted = Some(outcome.predicted);
            }
            done = done.saturating_add(taken);
            rest = &rest[taken..];
        }
        Ok(SuffixPrefillOutcome {
            predicted,
            chunk_count,
            max_batch_size,
            runtime_lock_wait_ms,
            runtime_lock_hold_ms,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::PrefillChunking;
    use skippy_protocol::{BatchConfig, PrefillChunk};
    use std::num::NonZeroU32;

    fn adaptive(shared: Option<u32>) -> BatchConfig {
        BatchConfig {
            prefill_chunk: Some(PrefillChunk::Adaptive {
                shared_tokens: shared.and_then(NonZeroU32::new),
            }),
            ..BatchConfig::default()
        }
    }

    #[test]
    fn microbatch_chunks_do_not_follow_load() {
        let chunking = PrefillChunking::resolve(&BatchConfig::default(), Some(512), 2048);
        assert_eq!(chunking.next(4620, 0), 512);
        assert_eq!(chunking.next(4620, 3), 512);
        assert_eq!(chunking.next(7, 0), 7);
    }

    #[test]
    fn an_adaptive_prompt_takes_a_whole_step_alone_and_leaves_room_for_generated_tokens() {
        let chunking = PrefillChunking::resolve(&adaptive(None), Some(512), 2048);
        assert_eq!(chunking.next(4620, 0), 2048);
        assert_eq!(chunking.next(4620, 3), 509);
        assert_eq!(chunking.next(100, 3), 100);
        assert_eq!(chunking.next(4620, 600), 1);
    }

    #[test]
    fn an_explicit_shared_budget_is_taken_as_given() {
        let chunking = PrefillChunking::resolve(&adaptive(Some(1024)), Some(512), 2048);
        assert_eq!(chunking.next(4620, 0), 2048);
        assert_eq!(chunking.next(4620, 1), 1023);
    }

    #[test]
    fn the_default_shared_budget_never_exceeds_one_step() {
        let chunking = PrefillChunking::resolve(&adaptive(None), Some(1024), 512);
        assert_eq!(chunking.next(4620, 0), 512);
        assert_eq!(chunking.next(4620, 1), 511);
    }

    #[test]
    fn session_batch_step_bounds_microbatch_and_explicit_shared_budget() {
        let microbatch = PrefillChunking::resolve(&BatchConfig::default(), Some(512), 256);
        assert_eq!(microbatch.next(1024, 0), 256);
        assert_eq!(microbatch.next(1024, 3), 256);

        let shared = PrefillChunking::resolve(&adaptive(Some(1024)), Some(512), 384);
        assert_eq!(shared.next(2048, 0), 384);
        assert_eq!(shared.next(2048, 1), 383);
    }
}
