use super::DecisionValue;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum ScoreRoute {
    Pairwise,
    Pointwise,
    QuestionAnswer,
    Pointer,
}

#[derive(Debug)]
pub(super) struct ScoreReadout {
    pub pairwise: ScoreTable,
    pub pointwise: ScoreTable,
    pub grade_temperature: f64,
    pub qa_temperature: f64,
    pub qa_post_temperature: f64,
    pub confidence_intercept: f64,
    pub confidence_slope: f64,
}

#[derive(Debug)]
pub(super) struct ScoreTable {
    pub weights: std::collections::BTreeMap<usize, Vec<f32>>,
    pub pointer_gain: f64,
    pub temperature: f64,
}

pub(super) fn route(state: &DecisionValue) -> ScoreRoute {
    match state {
        // String states are rendered verbatim. Match a JSON reader's
        // interpretation of that rendered text, including JSON encoded in a string.
        DecisionValue::String(text) => {
            let text = text.trim();
            let text = text
                .split_once("\n</state>\n")
                .map_or(text, |(first, _)| first);
            match serde_json::from_str::<serde_json::Value>(text) {
                Err(_) => ScoreRoute::Pointwise,
                Ok(serde_json::Value::String(_)) => ScoreRoute::Pointwise,
                Ok(value) => structured_route(&DecisionValue::from(value)),
            }
        }
        // Null renders as empty text, the same pointwise case as an empty string.
        DecisionValue::Null => ScoreRoute::Pointwise,
        value => structured_route(value),
    }
}

fn structured_route(state: &DecisionValue) -> ScoreRoute {
    let DecisionValue::Object(entries) = state else {
        return ScoreRoute::Pointer;
    };
    let get = |name: &str| {
        entries
            .iter()
            .find(|(key, _)| key == name)
            .map(|(_, value)| value)
    };
    let nonempty =
        |name| matches!(get(name), Some(DecisionValue::String(s)) if !s.trim().is_empty());
    match entries.len() {
        2 if get("question").is_some() && get("proposed_answer").is_some() => {
            ScoreRoute::QuestionAnswer
        }
        3 if matches!(get("conversation"), Some(DecisionValue::Array(_)))
            && nonempty("response_1")
            && nonempty("response_2") =>
        {
            ScoreRoute::Pairwise
        }
        3 if ["request", "response_a", "response_b"]
            .into_iter()
            .all(nonempty) =>
        {
            ScoreRoute::Pairwise
        }
        _ => ScoreRoute::Pointer,
    }
}

impl ScoreReadout {
    pub(super) fn probabilities(
        &self,
        route: ScoreRoute,
        answer: &[f32],
        pointer: &[f32],
    ) -> Option<Vec<f32>> {
        let table = match route {
            ScoreRoute::Pairwise => &self.pairwise,
            ScoreRoute::Pointwise | ScoreRoute::QuestionAnswer => &self.pointwise,
            ScoreRoute::Pointer => return None,
        };
        let weights = table.weights.get(&pointer.len())?;
        let mut temperature = table.temperature;
        let logits: Vec<f64> = weights
            .chunks_exact(answer.len())
            .zip(pointer)
            .map(|(row, &logit)| {
                let task_logit: f64 = row
                    .iter()
                    .zip(answer)
                    .map(|(&weight, &hidden)| f64::from(weight) * f64::from(hidden))
                    .sum();
                f64::from((task_logit + f64::from(logit) * table.pointer_gain) as f32)
            })
            .collect();
        if route != ScoreRoute::Pairwise {
            let width_four_qa = route == ScoreRoute::QuestionAnswer && pointer.len() == 4;
            temperature *= if width_four_qa {
                self.qa_temperature
            } else {
                self.grade_temperature
            };
            let mode = logits.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            let confidence = (1.0 / normalizer(&logits, mode, temperature)).clamp(1e-9, 1.0 - 1e-9);
            let coordinate = ((confidence / (1.0 - confidence)).ln() / 3.0).clamp(-1.0, 1.0);
            temperature *= (self.confidence_intercept + self.confidence_slope * coordinate).exp();
            if width_four_qa {
                temperature *= self.qa_post_temperature;
            }
        }
        let mode = logits.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let z = normalizer(&logits, mode, temperature);
        Some(
            logits
                .iter()
                .map(|logit| (((logit - mode) / temperature).exp() / z) as f32)
                .collect(),
        )
    }
}

fn normalizer(logits: &[f64], max: f64, temperature: f64) -> f64 {
    logits
        .iter()
        .map(|logit| ((logit - max) / temperature).exp())
        .sum()
}
