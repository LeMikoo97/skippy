//! BigHead serving model: the trained pointer-head backend plugged into skippy's
//! `DecisionModel` dispatch, alongside causal, laya, and diffusion.
//!
//! The scoring math lives in [`super::bighead`]; this module is the serving
//! seam: it renders the BigHead prompt layout, obtains per-token hidden states
//! from the torso, and assembles a [`DecisionOutput`].
//!
//! ## Hidden-state source
//!
//! Per-token final hidden states come from a scoped llama session. The runtime
//! loader attaches a BigHead artifact to `StageModel`; its decision dispatch
//! creates the session and provides the hidden-state reader for one call.

use std::ops::Range;

use super::bighead::{BigHeadConfig, BigHeadWeights, kind_probabilities, pointer_logits};
use super::bighead_choice::ChoiceReadout;
use super::bighead_score::ScoreReadout;
use super::{DecisionError, DecisionModel, DecisionOutput, DecisionRequest};

pub(super) const ANSWER_MARKER: &str = "<answer>";
const OPTIONS_OPEN: &str = "<options>\n";
const OPTIONS_CLOSE: &str = "</options>\n</question>\n";

/// Renders one question's prompt and records where hidden states are read.
pub struct RenderedQuestion {
    /// Key of the request question this prompt renders.
    pub key: String,
    /// Prompt text forwarded to the torso.
    pub prompt: String,
    /// Token index of the `<answer>` position (query side).
    pub answer_pos: usize,
    /// Token index of the last token of each option's line, in option order.
    pub option_positions: Vec<usize>,
    /// Token count with model-added special tokens, filled by the provider.
    pub prompt_token_count: usize,
    /// Question kind ("noul" | "choice" | "score").
    pub kind: String,
    /// Exact option lines, including labels and descriptions from training.
    pub option_lines: Vec<String>,
    /// Byte ranges in `prompt`, including each option's terminating newline.
    pub(super) option_spans: Vec<Range<usize>>,
    /// Number of offered options.
    pub n_options: usize,
}

impl RenderedQuestion {
    /// Recovers the option spans of a pre-rendered training prompt without
    /// changing its text. The supplied lines must match its final options block.
    pub fn from_prompt(
        key: String,
        prompt: String,
        kind: String,
        option_lines: Vec<String>,
    ) -> Result<Self, DecisionError> {
        let invalid_options = || {
            DecisionError::InvalidRequest(format!(
                "BigHead prompt for {key:?} does not end with its declared option lines"
            ))
        };
        let mut prefix = prompt
            .strip_suffix(ANSWER_MARKER)
            .and_then(|prefix| prefix.strip_suffix(OPTIONS_CLOSE))
            .ok_or_else(invalid_options)?;
        let mut option_spans = Vec::with_capacity(option_lines.len());
        for line in option_lines.iter().rev() {
            let end = prefix.len();
            prefix = prefix
                .strip_suffix('\n')
                .and_then(|prefix| prefix.strip_suffix(line))
                .ok_or_else(invalid_options)?;
            option_spans.push(prefix.len()..end);
        }
        if !prefix.ends_with(OPTIONS_OPEN) {
            return Err(invalid_options());
        }
        option_spans.reverse();
        Ok(Self::with_spans(
            key,
            prompt,
            kind,
            option_lines,
            option_spans,
        ))
    }

    fn with_spans(
        key: String,
        prompt: String,
        kind: String,
        option_lines: Vec<String>,
        option_spans: Vec<Range<usize>>,
    ) -> Self {
        let n_options = option_spans.len();
        Self {
            key,
            prompt,
            answer_pos: usize::MAX,
            option_positions: vec![usize::MAX; n_options],
            prompt_token_count: 0,
            kind,
            option_lines,
            option_spans,
            n_options,
        }
    }
}

/// Renders the reference implementation's state/question/options layout so the
/// hidden states are read at the same token positions used during training.
pub fn render(
    request: &DecisionRequest,
    answer_marker: &str,
) -> Result<Vec<RenderedQuestion>, DecisionError> {
    let state = format!("<state>\n{}\n</state>\n", render_content(&request.state));
    let mut out = Vec::new();
    for question in &request.questions {
        let (kind, header, options) = match &question.kind {
            super::DecisionQuestionKind::Noul {
                when_true,
                when_false,
            } => (
                "noul",
                "Decide whether the statement is true of the state.",
                vec![
                    (
                        "false".to_string(),
                        when_false.as_ref().map_or_else(
                            || "the statement does not hold for this state".to_string(),
                            render_content,
                        ),
                    ),
                    (
                        "true".to_string(),
                        when_true.as_ref().map_or_else(
                            || "the statement holds for this state".to_string(),
                            render_content,
                        ),
                    ),
                ],
            ),
            super::DecisionQuestionKind::Choice { options } => (
                "choice",
                "Select exactly one option.",
                options
                    .iter()
                    .map(|(name, description)| (name.clone(), render_content(description)))
                    .collect(),
            ),
            super::DecisionQuestionKind::Score { levels } => (
                "score",
                "Rate the state against the ordered levels below (lowest first).",
                levels
                    .iter()
                    .enumerate()
                    .map(|(index, description)| (index.to_string(), render_content(description)))
                    .collect(),
            ),
        };
        let instructions = question
            .instructions
            .as_ref()
            .map_or_else(String::new, render_content);
        let mut prompt =
            format!("{state}<question type=\"{kind}\">\n{header}\n{instructions}\n{OPTIONS_OPEN}");
        let mut option_lines = Vec::with_capacity(options.len());
        let mut option_spans = Vec::with_capacity(options.len());
        for (index, (name, description)) in options.iter().enumerate() {
            let description = description.split_whitespace().collect::<Vec<_>>().join(" ");
            let line = if description.is_empty() {
                format!("{}. {name}", index + 1)
            } else {
                format!("{}. {name} — {description}", index + 1)
            };
            let start = prompt.len();
            prompt.push_str(&line);
            prompt.push('\n');
            option_spans.push(start..prompt.len());
            option_lines.push(line);
        }
        prompt.push_str(OPTIONS_CLOSE);
        prompt.push_str(answer_marker);
        out.push(RenderedQuestion::with_spans(
            question.key.clone(),
            prompt,
            kind.to_string(),
            option_lines,
            option_spans,
        ));
    }
    Ok(out)
}

/// A distribution the answer is selected from has to be probabilities. A
/// non-finite or negative entry, or a sum away from one, means a readout or a
/// calibration table produced something the request must not be answered from.
fn check_distribution(kind: &str, key: &str, distribution: &[f32]) -> Result<(), DecisionError> {
    let sum: f32 = distribution.iter().sum();
    if distribution.iter().any(|p| !p.is_finite() || *p < 0.0) || (sum - 1.0).abs() > 1e-3 {
        return Err(DecisionError::Backend(anyhow::anyhow!(
            "BigHead returned an invalid probability distribution for the {kind} question {key:?}"
        )));
    }
    Ok(())
}

fn render_content(value: &super::DecisionValue) -> String {
    match value {
        super::DecisionValue::Null => String::new(),
        super::DecisionValue::String(text) => text.trim().to_string(),
        _ => render_json(value, 0),
    }
}

fn render_json(value: &super::DecisionValue, depth: usize) -> String {
    let indent = |level: usize| " ".repeat(level * 2);
    match value {
        super::DecisionValue::Object(entries) if !entries.is_empty() => {
            let rendered = entries
                .iter()
                .map(|(key, value)| {
                    format!(
                        "{}{}: {}",
                        indent(depth + 1),
                        serde_json::to_string(key).unwrap_or_default(),
                        render_json(value, depth + 1)
                    )
                })
                .collect::<Vec<_>>();
            format!("{{\n{}\n{}}}", rendered.join(",\n"), indent(depth))
        }
        super::DecisionValue::Array(values) if !values.is_empty() => {
            let rendered = values
                .iter()
                .map(|value| format!("{}{}", indent(depth + 1), render_json(value, depth + 1)))
                .collect::<Vec<_>>();
            format!("[\n{}\n{}]", rendered.join(",\n"), indent(depth))
        }
        super::DecisionValue::Object(_) => "{}".into(),
        super::DecisionValue::Array(_) => "[]".into(),
        super::DecisionValue::Null => "null".into(),
        super::DecisionValue::Bool(value) => value.to_string(),
        super::DecisionValue::Number(value) => value.to_string(),
        super::DecisionValue::String(value) => serde_json::to_string(value).unwrap_or_default(),
    }
}

/// Supplies hidden states for a rendered prompt. Implementations tokenize,
/// prefill, and read per-token states (llama_get_embeddings_ith). Positions in
/// [`RenderedQuestion`] are filled from this side.
pub trait HiddenStateProvider {
    fn hidden_states(
        &mut self,
        rendered: &mut [RenderedQuestion],
    ) -> Result<Vec<Vec<Vec<f32>>>, DecisionError>;
}

impl HiddenStateProvider
    for fn(&mut [RenderedQuestion]) -> Result<Vec<Vec<Vec<f32>>>, DecisionError>
{
    fn hidden_states(
        &mut self,
        rendered: &mut [RenderedQuestion],
    ) -> Result<Vec<Vec<Vec<f32>>>, DecisionError> {
        (*self)(rendered)
    }
}

/// A loaded BigHead ready to serve.
pub struct BigHeadModel {
    config: BigHeadConfig,
    weights: BigHeadWeights,
    score_readout: Option<ScoreReadout>,
    choice_readout: Option<ChoiceReadout>,
    states: Option<std::sync::Mutex<Box<dyn HiddenStateProvider + Send>>>,
    /// Probability mass semantics reported alongside readouts.
    pub semantics: &'static str,
}

impl BigHeadModel {
    pub const SEMANTICS: &'static str = "trained_pointer_head_probability_measure_v1";

    pub fn new(config: BigHeadConfig, weights: BigHeadWeights) -> Self {
        Self {
            config,
            weights,
            score_readout: None,
            choice_readout: None,
            states: None,
            semantics: Self::SEMANTICS,
        }
    }

    pub(super) fn with_score_readout(mut self, score_readout: ScoreReadout) -> Self {
        self.score_readout = Some(score_readout);
        self.semantics = "trained_routed_token_readout_probability_measure_v1";
        self
    }

    pub(super) fn with_choice_readout(mut self, readout: ChoiceReadout) -> Self {
        self.choice_readout = Some(readout);
        self
    }

    pub fn with_provider(mut self, provider: Box<dyn HiddenStateProvider + Send>) -> Self {
        self.states = Some(std::sync::Mutex::new(provider));
        self
    }

    pub fn hidden_size(&self) -> usize {
        self.config.hidden_size
    }

    pub fn lora_required(&self) -> bool {
        self.config.lora_required
    }

    /// Scores the request with a provider whose model/session borrow is scoped
    /// to this call. Production uses this path so raw llama handles cannot
    /// outlive their owning `StageModel` or `StageSession`.
    pub fn decide_with_provider(
        &self,
        request: &DecisionRequest,
        provider: &mut dyn HiddenStateProvider,
    ) -> Result<DecisionOutput, DecisionError> {
        self.decide_with_provider_cancellable(
            request,
            provider,
            super::DecisionCancellation::default(),
        )
    }

    pub(super) fn decide_with_provider_cancellable(
        &self,
        request: &DecisionRequest,
        provider: &mut dyn HiddenStateProvider,
        cancellation: super::DecisionCancellation<'_>,
    ) -> Result<DecisionOutput, DecisionError> {
        cancellation.checkpoint()?;
        let mut rendered = render(request, ANSWER_MARKER)?;
        let score_route = self.score_readout.as_ref().and_then(|readout| {
            rendered
                .iter()
                .any(|q| q.kind == "score")
                .then(|| (readout, super::bighead_score::route(&request.state)))
        });
        let states = provider.hidden_states(&mut rendered)?;
        let mut probabilities = Vec::with_capacity(rendered.len());
        let mut input_tokens = 0;
        for (q, hidden) in rendered.iter().zip(states) {
            cancellation.checkpoint()?;
            if hidden.len() != q.n_options + 1 {
                return Err(DecisionError::Backend(anyhow::anyhow!(
                    "BigHead expected {} option states + 1 answer state, got {}",
                    q.n_options,
                    hidden.len()
                )));
            }
            let (answer, options) = hidden.split_last().expect("checked above");
            // The provider is an arbitrary implementation; a row of another
            // width would read past its end inside the projection.
            let width = self.config.hidden_size;
            if answer.len() != width || options.iter().any(|row| row.len() != width) {
                return Err(DecisionError::Backend(anyhow::anyhow!(
                    "BigHead hidden states for a {} question are not all {width} wide",
                    q.kind
                )));
            }
            let option_refs: Vec<&[f32]> = options.iter().map(|v| v.as_slice()).collect();
            let logits = pointer_logits(&self.config, &self.weights, answer, &option_refs);
            let routed = score_route
                .filter(|_| q.kind == "score")
                .and_then(|(readout, route)| readout.probabilities(route, answer, &logits));
            let mut distribution = if let Some(readout) =
                self.choice_readout.as_ref().filter(|_| q.kind == "choice")
            {
                readout
                    .probabilities(
                        answer,
                        &logits,
                        self.config.temperature("choice"),
                        q.prompt_token_count,
                    )
                    .map_err(DecisionError::Backend)?
            } else {
                routed.unwrap_or_else(|| kind_probabilities(&self.config, &q.kind, &logits))
            };
            if q.kind == "noul" {
                // The training prompt renders false first, while the decision API returns true first.
                distribution.swap(0, 1);
            }
            check_distribution(&q.kind, &q.key, &distribution)?;
            probabilities.push(distribution);
            input_tokens += q.prompt_token_count;
        }
        super::check_output(request, &probabilities)?;
        Ok(DecisionOutput {
            probabilities,
            input_tokens,
        })
    }

    /// Serving without a hidden-state provider (the llama plumbing is the
    /// remaining seam): construct the description of what is missing.
    pub fn unavailable(&self) -> DecisionError {
        DecisionError::Unsupported(
            "a standalone BigHead model needs the hidden-state provider supplied by a loaded StageModel"
                .into(),
        )
    }
}

impl DecisionModel for BigHeadModel {
    fn decide(&self, request: &DecisionRequest) -> Result<DecisionOutput, DecisionError> {
        self.decide_cancellable(request, super::DecisionCancellation::default())
    }

    fn decide_cancellable(
        &self,
        request: &DecisionRequest,
        cancellation: super::DecisionCancellation<'_>,
    ) -> Result<DecisionOutput, DecisionError> {
        cancellation.checkpoint()?;
        let state = self.states.as_ref().ok_or_else(|| self.unavailable())?;
        let mut provider = state.lock().map_err(|_| {
            DecisionError::Backend(anyhow::anyhow!("BigHead provider lock poisoned"))
        })?;
        self.decide_with_provider_cancellable(request, provider.as_mut(), cancellation)
    }
}

#[cfg(test)]
mod tests {
    use super::super::bighead::{BigHeadConfig, BigHeadWeights};
    use super::*;

    fn synthetic_states(
        rendered: &mut [RenderedQuestion],
    ) -> Result<Vec<Vec<Vec<f32>>>, DecisionError> {
        // One hidden state per option + the answer, deterministic: option k's
        // state has a 1 in component k, the answer state matches the first option. This keeps
        // the first and second logits distinct for the output-order assertion.
        Ok(rendered
            .iter_mut()
            .map(|q| {
                q.prompt_token_count = q.prompt.split_whitespace().count();
                let mut rows: Vec<Vec<f32>> = (0..q.n_options)
                    .map(|k| {
                        let mut v = vec![0.0f32; 4];
                        v[k % 4] = 1.0;
                        v
                    })
                    .collect();
                rows.push(vec![1.0, 0.0, 0.0, 0.0]);
                rows
            })
            .collect())
    }

    fn model() -> BigHeadModel {
        let h = 4;
        let d = 2;
        let mut q = vec![0.0; d * h];
        let mut k = vec![0.0; d * h];
        for i in 0..d {
            q[i * h + i] = 1.0;
            k[i * h + i] = 1.0;
        }
        BigHeadModel::new(
            BigHeadConfig {
                schema_version: Some("1".into()),
                hidden_size: h,
                pointer_dim: d,
                lora_required: false,
                kinds: Default::default(),
            },
            BigHeadWeights {
                norm_weight: vec![1.0; h],
                norm_bias: vec![0.0; h],
                q,
                k,
                q_bias: None,
                k_bias: None,
            },
        )
        .with_provider(Box::new(
            synthetic_states
                as fn(&mut [RenderedQuestion]) -> Result<Vec<Vec<Vec<f32>>>, DecisionError>,
        ))
    }

    #[test]
    fn render_matches_training_prompt_and_keeps_option_descriptions() {
        let dv = |value: &str| super::super::DecisionValue::String(value.into());
        let request = super::super::DecisionRequest {
            state: dv("the state"),
            questions: vec![super::super::DecisionQuestion {
                key: "choice".into(),
                instructions: Some(dv("Pick one")),
                kind: super::super::DecisionQuestionKind::Choice {
                    options: vec![
                        ("a".into(), dv("first option")),
                        ("b".into(), dv("second option")),
                    ],
                },
            }],
            seed: [0; 32],
        };
        let rendered = render(&request, "<answer>").unwrap();
        assert_eq!(
            rendered[0].prompt,
            "<state>\nthe state\n</state>\n<question type=\"choice\">\nSelect exactly one option.\nPick one\n<options>\n1. a — first option\n2. b — second option\n</options>\n</question>\n<answer>"
        );
        assert_eq!(
            rendered[0].option_lines,
            ["1. a — first option", "2. b — second option"]
        );
        let question = &rendered[0];
        let exported = RenderedQuestion::from_prompt(
            question.key.clone(),
            question.prompt.clone(),
            question.kind.clone(),
            question.option_lines.clone(),
        )
        .unwrap();
        assert_eq!(question.option_spans, exported.option_spans);
        assert_eq!(
            &question.prompt[question.option_spans[0].clone()],
            "1. a — first option\n"
        );
        assert_eq!(
            &question.prompt[question.option_spans[1].clone()],
            "2. b — second option\n"
        );
    }

    #[test]
    fn serves_all_question_kinds() {
        let dv = |s: &str| super::super::DecisionValue::String(s.into());
        let request = super::super::DecisionRequest {
            state: dv("the sky is blue"),
            questions: vec![
                super::super::DecisionQuestion {
                    key: "yes".into(),
                    instructions: Some(dv("Is it blue?")),
                    kind: super::super::DecisionQuestionKind::Noul {
                        when_true: None,
                        when_false: None,
                    },
                },
                super::super::DecisionQuestion {
                    key: "team".into(),
                    instructions: Some(dv("Which team?")),
                    kind: super::super::DecisionQuestionKind::Choice {
                        options: vec![("a".into(), dv("alpha")), ("b".into(), dv("beta"))],
                    },
                },
                super::super::DecisionQuestion {
                    key: "rate".into(),
                    instructions: Some(dv("How much?")),
                    kind: super::super::DecisionQuestionKind::Score {
                        levels: vec![dv("low"), dv("high"), dv("max")],
                    },
                },
            ],
            seed: [0u8; 32],
        };
        let out = model().decide(&request).unwrap();
        assert_eq!(out.probabilities.len(), 3);
        let choice = &out.probabilities[1];
        assert!(choice[0] > choice[1]);
        assert_eq!(out.probabilities[0], [choice[1], choice[0]]);
        let expected_tokens = render(&request, "<answer>")
            .unwrap()
            .iter()
            .map(|q| q.prompt.split_whitespace().count())
            .sum::<usize>();
        assert_eq!(out.input_tokens, expected_tokens);
        for (dist, n) in out.probabilities.iter().zip([2, 2, 3]) {
            assert_eq!(dist.len(), n);
            assert!((dist.iter().sum::<f32>() - 1.0).abs() < 1e-5);
        }
    }

    /// One fixed row set per question.
    struct FixedStates(Vec<Vec<Vec<f32>>>);

    impl HiddenStateProvider for FixedStates {
        fn hidden_states(
            &mut self,
            rendered: &mut [RenderedQuestion],
        ) -> Result<Vec<Vec<Vec<f32>>>, DecisionError> {
            for question in rendered {
                question.prompt_token_count = 1;
            }
            Ok(std::mem::take(&mut self.0))
        }
    }

    /// A provider is an arbitrary implementation: a row of another width and a
    /// distribution that is not probabilities are backend errors, never answers.
    #[test]
    fn rejects_rows_of_another_width_and_distributions_that_are_not_probabilities() {
        let dv = |s: &str| super::super::DecisionValue::String(s.into());
        let request = super::super::DecisionRequest {
            state: dv("s"),
            questions: vec![super::super::DecisionQuestion {
                key: "q".into(),
                instructions: None,
                kind: super::super::DecisionQuestionKind::Choice {
                    options: vec![("a".into(), dv("alpha")), ("b".into(), dv("beta"))],
                },
            }],
            seed: [0u8; 32],
        };
        let mut wide = FixedStates(vec![vec![
            vec![1.0, 0.0, 0.0, 0.0],
            vec![0.0; 5],
            vec![1.0, 0.0, 0.0, 0.0],
        ]]);
        assert!(matches!(
            model().decide_with_provider(&request, &mut wide),
            Err(DecisionError::Backend(_))
        ));
        let mut nan = FixedStates(vec![vec![
            vec![f32::NAN; 4],
            vec![0.0, 1.0, 0.0, 0.0],
            vec![1.0, 0.0, 0.0, 0.0],
        ]]);
        let error = model()
            .decide_with_provider(&request, &mut nan)
            .unwrap_err();
        // A request can hold several questions of one kind; the key says which.
        assert!(
            error.to_string().contains("choice question \"q\""),
            "{error}"
        );
        let mut sound = FixedStates(vec![vec![
            vec![1.0, 0.0, 0.0, 0.0],
            vec![0.0, 1.0, 0.0, 0.0],
            vec![1.0, 0.0, 0.0, 0.0],
        ]]);
        assert!(model().decide_with_provider(&request, &mut sound).is_ok());
    }

    #[test]
    fn fails_closed_without_provider() {
        let request = super::super::DecisionRequest {
            state: super::super::DecisionValue::String("s".into()),
            questions: vec![super::super::DecisionQuestion {
                key: "q".into(),
                instructions: Some(super::super::DecisionValue::String("i?".into())),
                kind: super::super::DecisionQuestionKind::Noul {
                    when_true: None,
                    when_false: None,
                },
            }],
            seed: [0u8; 32],
        };
        let bare = BigHeadModel::new(
            BigHeadConfig {
                schema_version: None,
                hidden_size: 4,
                pointer_dim: 2,
                lora_required: false,
                kinds: Default::default(),
            },
            BigHeadWeights {
                norm_weight: vec![1.0; 4],
                norm_bias: vec![0.0; 4],
                q: vec![0.0; 8],
                k: vec![0.0; 8],
                q_bias: None,
                k_bias: None,
            },
        );
        assert!(bare.decide(&request).is_err());
    }
}
