use std::collections::HashSet;

use anyhow::{Context, Result, bail};
use reqwest::blocking::Client;
use serde::{Deserialize, Serialize};
use serde_json::Value;

use super::{PromptInput, PromptLine, console};

// Match the choice limit of POST /v1/decisions.
const MAX_DECISION_CHOICES: usize = 26;

#[derive(Serialize)]
#[serde(tag = "type", rename_all = "lowercase")]
pub(super) enum DecisionQuestion {
    Predicate {
        instructions: String,
    },
    Choice {
        instructions: String,
        choices: Vec<Choice>,
    },
}

#[derive(Serialize)]
pub(super) struct Choice {
    value: String,
}

pub(super) enum DecisionSetup {
    Ready(DecisionQuestion),
    Cancelled,
    Eof,
}

impl DecisionQuestion {
    pub(super) fn configure(input: &mut PromptInput<'_>) -> Result<DecisionSetup> {
        let instructions = match input.read_line("Question (blank to cancel)> ")? {
            PromptLine::Text(line) if !line.trim().is_empty() => line,
            PromptLine::Eof => return Ok(DecisionSetup::Eof),
            _ => return Ok(DecisionSetup::Cancelled),
        };
        loop {
            match input.read_line("Choices (comma-separated, blank for yes/no)> ")? {
                PromptLine::Text(line) => match parse_question(instructions.trim(), &line) {
                    Ok(question) => return Ok(DecisionSetup::Ready(question)),
                    Err(error) => console::write_status(&error.to_string())?,
                },
                PromptLine::Interrupted => return Ok(DecisionSetup::Cancelled),
                PromptLine::Eof => return Ok(DecisionSetup::Eof),
            }
        }
    }

    pub(super) fn evaluate(
        &self,
        client: &Client,
        endpoint: &str,
        model: &str,
        input: &str,
    ) -> Result<String> {
        let request = DecisionRequest {
            model,
            input,
            questions: [self],
        };
        let response = client
            .post(format!("{endpoint}/decisions"))
            .json(&request)
            .send()
            .context("request /decisions")?;
        let status = response.status();
        if !status.is_success() {
            let body = response.text().context("read /decisions error")?;
            let error = serde_json::from_str::<Value>(&body).ok();
            let detail = error
                .as_ref()
                .and_then(|body| body["error"]["message"].as_str())
                .unwrap_or(body.trim());
            bail!("/decisions returned {status}: {detail}");
        }
        let response: DecisionResponse = response.json().context("read /decisions answer")?;
        self.answer_text(response)
    }

    /// The line the prompt prints for the answer to this question.
    fn answer_text(&self, response: DecisionResponse) -> Result<String> {
        let [answer] = response.answers;
        match (self, answer) {
            (Self::Predicate { .. }, DecisionAnswer::Predicate { probability }) => {
                Ok(format!("{} yes", percentage(probability)))
            }
            (Self::Choice { .. }, DecisionAnswer::Choice { mut probabilities }) => {
                probabilities.sort_by(|left, right| right.probability.total_cmp(&left.probability));
                Ok(probabilities
                    .into_iter()
                    .map(|option| format!("{} {}", option.value, percentage(option.probability)))
                    .collect::<Vec<_>>()
                    .join(" · "))
            }
            _ => bail!("/decisions returned an answer of the wrong type"),
        }
    }
}

fn parse_question(instructions: &str, line: &str) -> Result<DecisionQuestion> {
    if line.trim().is_empty() {
        return Ok(DecisionQuestion::Predicate {
            instructions: instructions.to_owned(),
        });
    }
    let mut seen = HashSet::new();
    let mut choices = Vec::new();
    for choice in line.split(',').map(str::trim) {
        if choice.is_empty() || !seen.insert(choice) {
            bail!("Enter distinct, nonempty choices separated by commas.");
        }
        choices.push(Choice {
            value: choice.to_owned(),
        });
    }
    if choices.len() < 2 {
        bail!("Enter at least two choices, or leave choices blank for yes/no.");
    }
    if choices.len() > MAX_DECISION_CHOICES {
        bail!("Enter at most {MAX_DECISION_CHOICES} choices.");
    }
    Ok(DecisionQuestion::Choice {
        instructions: instructions.to_owned(),
        choices,
    })
}

fn percentage(probability: f64) -> String {
    let number = format!("{:.1}", probability * 100.0);
    format!("{}%", number.trim_end_matches(".0"))
}

#[derive(Serialize)]
struct DecisionRequest<'a> {
    model: &'a str,
    input: &'a str,
    questions: [&'a DecisionQuestion; 1],
}

#[derive(Deserialize)]
struct DecisionResponse {
    answers: [DecisionAnswer; 1],
}

#[derive(Deserialize)]
#[serde(tag = "type", rename_all = "lowercase")]
enum DecisionAnswer {
    Predicate {
        probability: f64,
    },
    Choice {
        probabilities: Vec<ChoiceProbability>,
    },
}

#[derive(Deserialize)]
struct ChoiceProbability {
    value: String,
    probability: f64,
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;

    #[test]
    fn guided_setup_sends_one_question_for_each_example() {
        let predicate = parse_question("Does this need action today?", "  ").unwrap();
        let choice = parse_question("Which team?", "billing, technical, account").unwrap();
        let cases = [
            (
                predicate,
                json!({"type": "predicate", "instructions": "Does this need action today?"}),
            ),
            (
                choice,
                json!({"type": "choice", "instructions": "Which team?", "choices": [
                    {"value": "billing"}, {"value": "technical"}, {"value": "account"}
                ]}),
            ),
        ];
        for (question, expected) in cases {
            let request = DecisionRequest {
                model: "support-router",
                input: "I was charged twice.",
                questions: [&question],
            };
            assert_eq!(
                serde_json::to_value(request).unwrap(),
                json!({
                    "model": "support-router",
                    "input": "I was charged twice.",
                    "questions": [expected],
                })
            );
        }
    }

    #[test]
    fn guided_setup_rejects_single_duplicate_or_empty_choices() {
        for choices in ["billing", "billing, billing", "billing,,technical"] {
            assert!(
                parse_question("Which team?", choices).is_err(),
                "{choices:?}"
            );
        }
    }

    #[test]
    fn guided_setup_accepts_26_choices_and_rejects_27() {
        let choices = (1..=26)
            .map(|number| format!("team {number}"))
            .collect::<Vec<_>>()
            .join(", ");
        assert!(matches!(
            parse_question("Which team?", &choices),
            Ok(DecisionQuestion::Choice { choices, .. }) if choices.len() == 26
        ));
        assert!(parse_question("Which team?", &format!("{choices}, team 27")).is_err());
    }

    #[test]
    fn answers_show_the_yes_share_or_each_choice_most_likely_first() {
        let read = |answer: Value| -> DecisionResponse {
            serde_json::from_value(json!({"answers": [answer]})).unwrap()
        };
        let predicate = parse_question("Does this need action today?", "").unwrap();
        let choice = parse_question("Which team?", "billing, technical, account").unwrap();
        // Answers carry every field POST /v1/decisions sends for them.
        let yes = json!({"type": "predicate", "name": null, "probability": 0.875});
        let team = json!({
            "type": "choice",
            "name": null,
            "choice": "technical",
            "probabilities": [
                {"value": "billing", "probability": 0.25},
                {"value": "technical", "probability": 0.625},
                {"value": "account", "probability": 0.125},
            ],
            "confidence": 0.625,
        });
        assert_eq!(
            predicate.answer_text(read(yes.clone())).unwrap(),
            "87.5% yes"
        );
        assert_eq!(
            choice.answer_text(read(team.clone())).unwrap(),
            "technical 62.5% · billing 25% · account 12.5%"
        );
        assert!(predicate.answer_text(read(team)).is_err());
        assert!(choice.answer_text(read(yes)).is_err());
    }
}
