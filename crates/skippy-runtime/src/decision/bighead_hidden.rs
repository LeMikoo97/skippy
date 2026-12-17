//! BigHead hidden-state provider over a llama context.
//!
//! [`HiddenStateProvider`](super::bighead_serve::HiddenStateProvider) needs one
//! hidden state per option line's final token plus one for the `<answer>`
//! marker. Per-token final hidden states come from a prefill pass:
//! `llama_set_embeddings(ctx, true)`, decode the prompt in batch-sized chunks,
//! and read rows of the last decoded batch with `llama_get_embeddings_ith`
//! (the pattern `media.rs` uses for speech synthesis). Rows are `n_embd` wide
//! via `llama_model_n_embd`.
//!
//! The seam stays testable without a loaded model: row access is a
//! [`EmbeddingsSource`] trait, chunk prefill is an injected closure, and
//! token-piece lookup is an injected closure, so the position-resolution and
//! batching math run against synthetic callbacks in tests.

use std::collections::HashMap;
use std::collections::hash_map::Entry;
use std::ops::Range;

use super::DecisionError;
use super::bighead_serve::{ANSWER_MARKER, HiddenStateProvider, RenderedQuestion};
use crate::native;
use crate::{StageModel, StageSession};

/// Token indices of the hidden states one question reads.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct QuestionPositions {
    /// Token index of the `<answer>` marker's final token (the query side).
    pub answer: usize,
    /// Token index of the final token of each option's line, in option order.
    pub options: Vec<usize>,
}

/// Per-row hidden states of the last decoded batch
/// (`llama_get_embeddings_ith` semantics).
pub trait EmbeddingsSource {
    fn n_embd(&self) -> Result<usize, DecisionError>;
    /// Row `index` of the last decoded batch; `index` follows
    /// `llama_get_embeddings_ith` (negative counts from the batch end, though
    /// this provider only uses non-negative indices).
    fn row(&self, index: i32) -> Result<Vec<f32>, DecisionError>;
}

/// Maps the rendered option spans to tokens in the exact sequence passed to
/// prefill. Match raw token pieces backwards from the end of the prompt, so
/// repeated option text in the state or instructions cannot affect the match.
fn resolve_positions(
    question: &RenderedQuestion,
    full: &[i32],
    plain: &[i32],
    mut token_piece: impl FnMut(i32) -> Result<Vec<u8>, DecisionError>,
    pieces: &mut HashMap<i32, Vec<u8>>,
) -> Result<QuestionPositions, DecisionError> {
    if !question.prompt.ends_with(ANSWER_MARKER) {
        return Err(DecisionError::Backend(anyhow::anyhow!(
            "rendered BigHead prompt is missing the {ANSWER_MARKER} marker"
        )));
    }
    let content = prompt_token_range(full, plain).ok_or_else(|| {
        DecisionError::InvalidRequest("tokenizer could not locate BigHead prompt tokens".into())
    })?;
    let answer = content.end - 1;
    let mut options = Vec::with_capacity(question.option_spans.len());
    let mut spans = question.option_spans.iter().rev().peekable();
    let mut remaining_prompt = question.prompt.as_bytes();
    for (index, &token) in full
        .iter()
        .enumerate()
        .take(content.end)
        .skip(content.start)
        .rev()
    {
        let Some(span) = spans.peek() else {
            break;
        };
        let piece = match pieces.entry(token) {
            Entry::Occupied(entry) => entry.into_mut(),
            Entry::Vacant(entry) => entry.insert(token_piece(token)?),
        };
        let end = remaining_prompt.len();
        remaining_prompt = remaining_prompt
            .strip_suffix(piece.as_slice())
            .ok_or_else(|| {
                DecisionError::InvalidRequest(format!(
                    "tokenizer could not align the BigHead options for question {:?}",
                    question.key
                ))
            })?;
        if !piece.is_empty() && remaining_prompt.len() >= span.start && end <= span.end {
            options.push(index);
            spans.next();
        } else if end <= span.start {
            break;
        }
    }
    if let Some(span) = spans.next() {
        return Err(DecisionError::InvalidRequest(format!(
            "tokenizer produced no token inside the BigHead option at bytes {}..{} for question {:?}",
            span.start, span.end, question.key
        )));
    }
    options.reverse();
    Ok(QuestionPositions { answer, options })
}

/// llama.cpp can add one beginning token and one ending token. The final
/// content token belongs to the answer marker even if it merges with the
/// preceding newline in context.
fn prompt_token_range(full: &[i32], plain: &[i32]) -> Option<Range<usize>> {
    if plain.is_empty() || full.len().checked_sub(plain.len())? > 2 {
        return None;
    }
    let mut matches = (0..=1).filter_map(|start| {
        let end = start + plain.len();
        (full.get(start..end) == Some(plain) && full.len() - end <= 1).then_some(start..end)
    });
    let range = matches.next()?;
    matches.next().is_none().then_some(range)
}

/// Prefills `prompt_tokens` in `batch_size` chunks and reads the hidden-state
/// rows at `positions`, returning them as `[options..., answer]`.
///
/// Rows are read after each chunk decode (llama keeps only the last batch's
/// embeddings), so every target token is captured however the prompt spans
/// batches. `prefill_chunk` is injected (one session chunk decode in
/// production, a recorder in tests).
pub fn collect_hidden_states(
    source: &dyn EmbeddingsSource,
    prompt_tokens: &[i32],
    positions: &QuestionPositions,
    batch_size: usize,
    mut prefill_chunk: impl FnMut(&[i32]) -> Result<(), DecisionError>,
) -> Result<Vec<Vec<f32>>, DecisionError> {
    let n_embd = source.n_embd()?;
    let batch_size = batch_size.max(1);
    let mut targets: Vec<usize> = positions
        .options
        .iter()
        .copied()
        .chain([positions.answer])
        .collect();
    // Read rows in ascending token order as chunks decode; `order` maps the
    // sorted read order back to the caller's [options..., answer] order.
    let mut order: Vec<usize> = (0..targets.len()).collect();
    order.sort_by_key(|&index| targets[index]);
    targets.sort_unstable();

    let mut rows: Vec<Option<Vec<f32>>> = vec![None; targets.len()];
    let mut next_target = 0usize;
    let mut offset = 0usize;
    for chunk in prompt_tokens.chunks(batch_size) {
        prefill_chunk(chunk)?;
        while next_target < targets.len() && targets[next_target] < offset + chunk.len() {
            let position = targets[next_target];
            // Positions are sorted, so anything before `offset` was consumed
            // by an earlier chunk; a position at or past the prompt length is
            // caught by the unfinished-targets check below.
            let row_index = i32::try_from(position - offset).map_err(|_| {
                DecisionError::Backend(anyhow::anyhow!("token position overflows i32"))
            })?;
            let row = source.row(row_index)?;
            if row.len() != n_embd {
                return Err(DecisionError::Backend(anyhow::anyhow!(
                    "hidden state row has {} floats, expected n_embd {n_embd}",
                    row.len()
                )));
            }
            rows[order[next_target]] = Some(row);
            next_target += 1;
        }
        offset += chunk.len();
    }
    let Some(position) = targets.get(next_target) else {
        return Ok(rows
            .into_iter()
            .map(|row| row.expect("every target row was read"))
            .collect());
    };
    Err(DecisionError::Backend(anyhow::anyhow!(
        "BigHead hidden-state target at token {position} was never prefilled \
         (prompt has {} tokens)",
        prompt_tokens.len()
    )))
}

/// [`EmbeddingsSource`] over a live llama context, matching the media.rs
/// speech pattern: `llama_get_embeddings_ith` rows read as `n_embd` floats.
struct LlamaEmbeddingsSource {
    context: *mut skippy_ffi::Opaque,
    n_embd: usize,
}

impl EmbeddingsSource for LlamaEmbeddingsSource {
    fn n_embd(&self) -> Result<usize, DecisionError> {
        Ok(self.n_embd)
    }

    fn row(&self, index: i32) -> Result<Vec<f32>, DecisionError> {
        // SAFETY: `context` is borrowed from the session held exclusively by
        // the caller of `LlamaHiddenStateProvider::hidden_states`; the row
        // pointer is owned by the context and copied out immediately.
        let pointer =
            unsafe { skippy_ffi::llama_get_embeddings_ith(self.context, index) }.cast_const();
        if pointer.is_null() {
            return Err(DecisionError::Backend(anyhow::anyhow!(
                "llama context returned no hidden state for row {index} (is embeddings mode on?)"
            )));
        }
        // SAFETY: llama.cpp keeps the embeddings buffer alive on the context
        // until the next decode; `n_embd` matches the model's embedding width.
        Ok(unsafe { std::slice::from_raw_parts(pointer, self.n_embd) }.to_vec())
    }
}

/// Restores logits output after hidden-state reads on every exit path.
struct EmbeddingsGuard {
    context: *mut skippy_ffi::Opaque,
}

impl Drop for EmbeddingsGuard {
    fn drop(&mut self) {
        // SAFETY: the borrowed session outlives the guard and owns the context.
        unsafe { skippy_ffi::llama_set_embeddings(self.context, false) };
    }
}

/// Hidden-state provider over a loaded model's llama context.
///
/// Captures the native handles for the duration of one serving call and reads
/// per-token hidden states after a chunked prefill. Construction validates
/// that the session exposes a llama context and the model a positive embedding
/// width, so a mismatched runtime fails at attach time rather than mid-read.
pub struct LlamaHiddenStateProvider<'a> {
    model: &'a StageModel,
    session: &'a mut StageSession,
    context: *mut skippy_ffi::Opaque,
    n_embd: usize,
    cancellation: super::DecisionCancellation<'a>,
}

impl<'a> LlamaHiddenStateProvider<'a> {
    /// Borrows the model and exclusively borrows the session for the lifetime
    /// of the provider, tying every native handle to its owner.
    pub fn capture(
        model: &'a StageModel,
        session: &'a mut StageSession,
        expected_hidden_size: usize,
    ) -> Result<Self, DecisionError> {
        // A session from another model shares neither this model's tokenizer
        // nor the adapter's model, and an equal embedding width would not
        // reveal the mismatch.
        if !model.owns_session(session) {
            return Err(DecisionError::Backend(anyhow::anyhow!(
                "BigHead hidden-state session was not created from the given model"
            )));
        }
        // SAFETY: the borrowed session owns its raw handle until this provider
        // is dropped; the lifetime ties the context to that borrow.
        let context: *mut skippy_ffi::Opaque =
            unsafe { skippy_ffi::skippy_session_llama_context(session.raw).cast() };
        if context.is_null() {
            return Err(DecisionError::Backend(anyhow::anyhow!(
                "session did not expose a llama context for BigHead hidden states"
            )));
        }
        // SAFETY: `model` is borrowed and alive; skippy_model_llama_model only
        // reads the wrapper's inner pointer.
        let llama_model: *const skippy_ffi::Opaque =
            unsafe { skippy_ffi::skippy_model_llama_model(model.raw_model()).cast() };
        if llama_model.is_null() {
            return Err(DecisionError::Backend(anyhow::anyhow!(
                "model did not expose a llama model for BigHead hidden states"
            )));
        }
        // SAFETY: `llama_model` is non-null and owned by the borrowed model.
        let n_embd_fn = skippy_ffi::llama_model_n_embd_fn().ok_or_else(|| {
            DecisionError::Backend(anyhow::anyhow!(
                "loaded native runtime does not report the model embedding width"
            ))
        })?;
        let n_embd = unsafe { n_embd_fn(llama_model) };
        if n_embd <= 0 {
            return Err(DecisionError::Backend(anyhow::anyhow!(
                "llama model reported a non-positive embedding width: {n_embd}"
            )));
        }
        if n_embd as usize != expected_hidden_size {
            return Err(DecisionError::Backend(anyhow::anyhow!(
                "BigHead hidden size {} does not match model embedding width {n_embd}",
                expected_hidden_size
            )));
        }
        model
            .apply_bighead_lora(session)
            .map_err(DecisionError::Backend)?;
        Ok(Self {
            model,
            session,
            context,
            n_embd: n_embd as usize,
            cancellation: super::DecisionCancellation::default(),
        })
    }

    pub(super) fn with_cancellation(
        mut self,
        cancellation: super::DecisionCancellation<'a>,
    ) -> Self {
        self.cancellation = cancellation;
        self
    }
}

impl Drop for LlamaHiddenStateProvider<'_> {
    /// Takes the BigHead adapter back off the context on every exit path.
    ///
    /// Sessions share the model's llama context, so an adapter left set there
    /// would also apply to chat decodes served afterwards by the same process.
    /// Clearing needs no model access beyond the session's context.
    fn drop(&mut self) {
        if let Err(error) = self.model.clear_bighead_lora(self.session) {
            crate::logging::write_native_log_note(format!(
                "BigHead LoRA adapter stayed on the context after a decision read: {error:#}"
            ));
        }
    }
}

impl HiddenStateProvider for LlamaHiddenStateProvider<'_> {
    fn hidden_states(
        &mut self,
        rendered: &mut [RenderedQuestion],
    ) -> Result<Vec<Vec<Vec<f32>>>, DecisionError> {
        if rendered.is_empty() {
            return Ok(Vec::new());
        }
        let batch_size = self.session.batch_size().map_err(DecisionError::Backend)?;
        self.session.reset().map_err(DecisionError::Backend)?;
        // SAFETY: `context` belongs to the session exclusively borrowed by self.
        unsafe { skippy_ffi::llama_set_embeddings(self.context, true) };
        let _guard = EmbeddingsGuard {
            context: self.context,
        };

        let model = self.model;
        let raw_model = model.raw_model();
        let tokenize = |text: &str, add_special: bool| {
            native::tokenize(raw_model, text, add_special).map_err(DecisionError::Backend)
        };
        let source = LlamaEmbeddingsSource {
            context: self.context,
            n_embd: self.n_embd,
        };
        let mut states = Vec::with_capacity(rendered.len());
        let mut pieces = HashMap::new();
        let cancellation = self.cancellation;
        for question in rendered {
            cancellation.checkpoint()?;
            let prompt_tokens = tokenize(&question.prompt, true)?;
            let plain = tokenize(&question.prompt, false)?;
            let positions = resolve_positions(
                question,
                &prompt_tokens,
                &plain,
                |token| {
                    model
                        .detokenize_bytes(&[token])
                        .map_err(DecisionError::Backend)
                },
                &mut pieces,
            )?;
            // Each question prefills independently: reset clears the previous
            // question's KV so its hidden states never bleed into this read.
            self.session.reset().map_err(DecisionError::Backend)?;
            question.prompt_token_count = prompt_tokens.len();
            states.push(collect_hidden_states(
                &source,
                &prompt_tokens,
                &positions,
                batch_size,
                |chunk| {
                    cancellation.checkpoint()?;
                    self.session
                        .prefill_chunk(chunk)
                        .map_err(DecisionError::Backend)
                },
            )?);
            question.answer_pos = positions.answer;
            question.option_positions = positions.options;
        }
        Ok(states)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// One hidden state per absolute token position, deterministic: row p is
    /// `vec![p as f32; n_embd]`, so tests can verify which positions were read.
    struct SyntheticSource {
        n_embd: usize,
    }

    impl EmbeddingsSource for SyntheticSource {
        fn n_embd(&self) -> Result<usize, DecisionError> {
            Ok(self.n_embd)
        }

        fn row(&self, index: i32) -> Result<Vec<f32>, DecisionError> {
            Ok(vec![index as f32; self.n_embd])
        }
    }

    fn question(prompt: &str, option_lines: &[&str]) -> RenderedQuestion {
        RenderedQuestion::from_prompt(
            "test".into(),
            prompt.into(),
            "choice".into(),
            option_lines.iter().map(|line| (*line).into()).collect(),
        )
        .unwrap()
    }

    #[test]
    fn resolves_options_from_the_rendered_block_even_when_the_state_quotes_them() {
        let q = question(
            "<state>\n1. a — alpha\n</state>\n<question type=\"choice\">\n\
             1. a — alpha\n<options>\n1. a — alpha\n2. b\n</options>\n</question>\n<answer>",
            &["1. a — alpha", "2. b"],
        );
        let vocab: &[&[u8]] = &[
            b"<state>\n",
            "1. a — alpha\n".as_bytes(),
            b"</state>\n<question type=\"choice\">\n",
            b"<options>\n",
            b"2. b",
            b"\n",
            b"</options>\n</question>",
            b"\n<answer>",
        ];
        let plain = [0, 1, 2, 1, 3, 1, 4, 5, 6, 7];
        let positions = resolve_positions(
            &q,
            &plain,
            &plain,
            |id| Ok(vocab[id as usize].to_vec()),
            &mut HashMap::new(),
        )
        .unwrap();
        assert_eq!(positions.options, [5, 7]);
        assert_eq!(positions.answer, 9);
    }

    #[test]
    fn uses_in_context_tokens_with_or_without_bos_and_eos() {
        let q = question(
            "<options>\n1. a\n2. b\n</options>\n</question>\n<answer>",
            &["1. a", "2. b"],
        );
        let vocab: &[&[u8]] = &[
            b"<options>\n1.",
            b" a\n",
            b"2. b",
            b"\n</options>\n</question>",
            b"\n<answer>",
        ];
        let plain = [0, 1, 2, 3, 4];
        for (bos, eos) in [(false, false), (true, false), (false, true), (true, true)] {
            let full: Vec<_> = bos
                .then_some(-1)
                .into_iter()
                .chain(plain)
                .chain(eos.then_some(-2))
                .collect();
            let positions = resolve_positions(
                &q,
                &full,
                &plain,
                |id| Ok(vocab[id as usize].to_vec()),
                &mut HashMap::new(),
            )
            .unwrap();
            let shift = usize::from(bos);
            assert_eq!(positions.options, [1 + shift, 2 + shift]);
            assert_eq!(positions.answer, 4 + shift);
        }
    }

    #[test]
    fn rejects_options_without_a_matching_token() {
        let q = question(
            "<options>\n1. a\n</options>\n</question>\n<answer>",
            &["1. a"],
        );
        let tokens = [0, 1];
        let vocab: &[&[u8]] = &[b"<options>\n1. a\n</options>", b"\n</question>\n<answer>"];
        let error = resolve_positions(
            &q,
            &tokens,
            &tokens,
            |id| Ok(vocab[id as usize].to_vec()),
            &mut HashMap::new(),
        )
        .unwrap_err();
        assert!(matches!(error, DecisionError::InvalidRequest(_)));
    }

    #[test]
    fn collect_reads_rows_across_batches_in_caller_order() {
        let source = SyntheticSource { n_embd: 3 };
        let positions = QuestionPositions {
            answer: 9,
            options: vec![1, 6],
        };
        let mut prefilled: Vec<Vec<i32>> = Vec::new();
        let states = collect_hidden_states(
            &source,
            &[10, 11, 12, 13, 14, 15, 16, 17, 18, 19],
            &positions,
            4,
            |chunk| {
                prefilled.push(chunk.to_vec());
                Ok(())
            },
        )
        .unwrap();
        // Chunks of four over ten tokens: [0..4), [4..8), [8..10).
        assert_eq!(prefilled.len(), 3);
        assert_eq!(prefilled[2], vec![18, 19]);
        // [options..., answer]: row values are chunk-relative indices, so the
        // observed absolute positions are recoverable and correct.
        assert_eq!(states.len(), 3);
        assert_eq!(states[0], vec![1.0, 1.0, 1.0]); // option 0 at token 1, chunk 0 row 1
        assert_eq!(states[1], vec![2.0, 2.0, 2.0]); // option 1 at token 6, chunk 1 row 2
        assert_eq!(states[2], vec![1.0, 1.0, 1.0]); // answer at token 9, chunk 2 row 1
    }

    #[test]
    fn collect_fails_when_a_target_is_never_prefilled() {
        let source = SyntheticSource { n_embd: 3 };
        let positions = QuestionPositions {
            answer: 12, // past the end of the ten-token prompt
            options: vec![],
        };
        let error = collect_hidden_states(
            &source,
            &[0, 1, 2, 3, 4, 5, 6, 7, 8, 9],
            &positions,
            4,
            |_| Ok(()),
        )
        .unwrap_err();
        assert!(matches!(error, DecisionError::Backend(_)));
    }

    #[test]
    fn collect_rejects_wrong_width_rows() {
        struct WrongWidth;
        impl EmbeddingsSource for WrongWidth {
            fn n_embd(&self) -> Result<usize, DecisionError> {
                Ok(3)
            }
            fn row(&self, _index: i32) -> Result<Vec<f32>, DecisionError> {
                Ok(vec![0.0; 2])
            }
        }
        let positions = QuestionPositions {
            answer: 0,
            options: vec![],
        };
        let error =
            collect_hidden_states(&WrongWidth, &[0], &positions, 4, |_| Ok(())).unwrap_err();
        assert!(matches!(error, DecisionError::Backend(_)));
    }
}
