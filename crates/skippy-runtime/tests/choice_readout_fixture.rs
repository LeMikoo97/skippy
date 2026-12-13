use std::path::PathBuf;

use serde::Deserialize;
use skippy_runtime::decision::bighead_gguf::load_bighead_backend;
use skippy_runtime::decision::bighead_serve::{HiddenStateProvider, RenderedQuestion};
use skippy_runtime::decision::{
    DecisionError, DecisionQuestion, DecisionQuestionKind, DecisionRequest, DecisionValue,
};

#[derive(Deserialize)]
struct Case {
    kind: String,
    width: usize,
    state: DecisionValue,
    tokens: usize,
    hidden: Vec<Vec<f32>>,
    probabilities: Vec<f32>,
    pointer: Option<Vec<f32>>,
    changed: bool,
}

struct FixedHidden<'a>(&'a Case);

impl HiddenStateProvider for FixedHidden<'_> {
    fn hidden_states(
        &mut self,
        questions: &mut [RenderedQuestion],
    ) -> Result<Vec<Vec<Vec<f32>>>, DecisionError> {
        assert_eq!(questions.len(), 1);
        assert_eq!(questions[0].n_options + 1, self.0.hidden.len());
        questions[0].prompt_token_count = self.0.tokens;
        Ok(vec![self.0.hidden.clone()])
    }
}

fn top(values: &[f32]) -> usize {
    let mut best = 0;
    for (i, &p) in values.iter().enumerate().skip(1) {
        if p > values[best] {
            best = i;
        }
    }
    best
}

fn difference(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    a.iter()
        .zip(b)
        .map(|(x, y)| (x - y).abs())
        .fold(0.0, f32::max)
}

#[test]
#[ignore = "requires the independently generated archived-state fixture"]
fn packaged_choice_route_preserves_the_other_routes() {
    let dir = PathBuf::from(std::env::var_os("BIGHEAD_CHOICE_FIXTURE").unwrap());
    let old_path = PathBuf::from(std::env::var_os("BIGHEAD_CHOICE_BASE_FIXTURE").unwrap());
    let candidate = load_bighead_backend(&dir.join("fixture-schema-eight.gguf"))
        .unwrap()
        .unwrap();
    let incumbent = load_bighead_backend(&old_path).unwrap().unwrap();
    let broken = load_bighead_backend(&dir.join("fixture-missing-choice-metadata.gguf"));
    assert!(broken.is_err());
    let data = std::fs::read(dir.join("choice-fixture.json")).unwrap();
    let cases: Vec<Case> = serde_json::from_slice(&data).unwrap();
    let mut coverage = std::collections::BTreeMap::new();
    let mut changes = 0;
    for case in cases {
        let options = (1..=case.width).map(|n| DecisionValue::String(format!("Option {n}")));
        let kind = match case.kind.as_str() {
            "score" => DecisionQuestionKind::Score {
                levels: options.collect(),
            },
            "choice" => DecisionQuestionKind::Choice {
                options: options
                    .enumerate()
                    .map(|(i, v)| (format!("Choice {i}"), v))
                    .collect(),
            },
            "noul" => DecisionQuestionKind::Noul {
                when_true: None,
                when_false: None,
            },
            other => panic!("unsupported fixture kind {other:?}"),
        };
        let request = DecisionRequest {
            state: case.state.clone(),
            seed: [0; 32],
            questions: vec![DecisionQuestion {
                key: "choice-fixture".into(),
                instructions: None,
                kind,
            }],
        };
        let output = candidate
            .decide_with_provider(&request, &mut FixedHidden(&case))
            .unwrap();
        let old = incumbent
            .decide_with_provider(&request, &mut FixedHidden(&case))
            .unwrap();
        assert_eq!(output.input_tokens, case.tokens);
        let p = &output.probabilities[0];
        let base = &old.probabilities[0];
        let mut expected = case.probabilities.clone();
        if case.kind == "noul" {
            expected.swap(0, 1);
        }
        let error = difference(p, &expected);
        assert!(
            error <= 5e-6,
            "kind {} width {} tokens {} error {error}",
            case.kind,
            case.width,
            case.tokens
        );
        assert_eq!(top(p), top(&expected));
        if let Some(pointer) = case.pointer {
            assert!(difference(base, &pointer) <= 5e-6);
            assert_eq!(top(base) != top(p), case.changed);
            changes += usize::from(case.changed);
        } else {
            assert_eq!(base, p);
        }
        let entry = coverage
            .entry((case.kind, case.width, case.tokens >= 1024))
            .or_insert((0, 0.0_f32));
        entry.0 += 1;
        entry.1 = entry.1.max(error);
    }
    assert!(changes > 0);
    println!("choice replay parity by kind, width, and long context: {coverage:?}");
    println!("verified changed picks: {changes}");
}
