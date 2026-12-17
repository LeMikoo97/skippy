use anyhow::{Context, Result};
use reqwest::blocking::Client;
use serde::Deserialize;

use super::console;

pub(super) fn selection(input: &str) -> Option<&str> {
    let arg = input.strip_prefix(":model")?;
    (arg.is_empty() || arg.starts_with(char::is_whitespace)).then(|| arg.trim())
}

/// Lists the served models, or selects `target` when it names one. A failed
/// listing and an unknown ID are errors: the caller decides whether the session
/// can carry on with the model it already had.
pub(super) fn select(
    client: &Client,
    endpoint: &str,
    selected: &mut String,
    target: &str,
) -> Result<()> {
    let models = list(client, endpoint)?;
    if target.is_empty() {
        for model in models {
            let marker = if model.id == *selected { "*" } else { " " };
            console::write_line(&format!("  {marker} {}", model.id))?;
        }
        return Ok(());
    }
    *selected = served(&models, target)?.to_owned();
    console::write_status(&format!("Using {selected}."))?;
    Ok(())
}

fn served<'a>(models: &'a [Model], target: &str) -> Result<&'a str> {
    models
        .iter()
        .map(|model| model.id.as_str())
        .find(|id| *id == target)
        .with_context(|| format!("no served model named {target:?}; type :model to list models"))
}

pub(super) fn first(client: &Client, endpoint: &str) -> Result<String> {
    list(client, endpoint)?
        .into_iter()
        .next()
        .map(|model| model.id)
        .context("/models returned no model ID; pass --model")
}

fn list(client: &Client, endpoint: &str) -> Result<Vec<Model>> {
    let response = client
        .get(format!("{endpoint}/models"))
        .send()
        .context("list models")?
        .error_for_status()
        .context("list models")?;
    let body: ModelList = response.json().context("parse model list")?;
    Ok(body.data)
}

#[derive(Deserialize)]
struct ModelList {
    data: Vec<Model>,
}

#[derive(Deserialize)]
struct Model {
    id: String,
}

#[cfg(test)]
mod tests {
    use super::{Model, selection, served};

    #[test]
    fn model_command_preserves_exact_model_ids() {
        assert_eq!(selection(":model"), Some(""));
        assert_eq!(
            selection(":model\tQwen/Qwen3-0.6B-GGUF:Q8_0"),
            Some("Qwen/Qwen3-0.6B-GGUF:Q8_0")
        );
        assert_eq!(selection(":models"), None);
    }

    #[test]
    fn selecting_a_model_needs_an_exact_served_id() {
        let models = ["qwen", "clef"].map(|id| Model { id: id.to_owned() });
        assert_eq!(served(&models, "clef").unwrap(), "clef");
        let error = served(&models, "Clef").unwrap_err();
        assert!(error.to_string().contains("no served model named \"Clef\""));
    }
}
