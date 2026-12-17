//! Anthropic-shaped model discovery for `GET /v1/models` and `GET /v1/models/{id}`.
//!
//! Anthropic clients always send `anthropic-version`; OpenAI clients never do.
//! The same routes therefore serve the Anthropic list shape (`type: "model"`,
//! `display_name`, RFC 3339 `created_at`, `has_more` cursor fields) only when
//! that header is present.

use axum::http::HeaderMap;
use serde::Deserialize;
use serde_json::{Value, json};

use crate::models::ModelObject;

/// Reference-API page size when the request names no `limit`, and its cap.
const DEFAULT_PAGE_LIMIT: usize = 20;
const MAX_PAGE_LIMIT: usize = 1000;

pub(crate) fn wants_anthropic_shape(headers: &HeaderMap) -> bool {
    headers.contains_key("anthropic-version")
}

pub(crate) fn model_value(model: &ModelObject) -> Value {
    json!({
        "type": "model",
        "id": model.id,
        "display_name": model.id,
        "created_at": rfc3339_utc(model.created),
    })
}

/// Cursor pagination for `GET /v1/models`, matching the reference API:
/// `limit` (1..=1000, default 20), `after_id` and `before_id` both name a
/// model id that acts as an exclusive cursor.
#[derive(Debug, Default, Deserialize)]
pub(crate) struct ListQuery {
    #[serde(default)]
    limit: Option<usize>,
    #[serde(default)]
    after_id: Option<String>,
    #[serde(default)]
    before_id: Option<String>,
}

/// Why a pagination request cannot be answered from this model list.
#[derive(Debug, PartialEq, Eq)]
pub(crate) enum PageError {
    InvalidRequest(String),
    UnknownCursor(String),
}

/// Selects one page out of `models`, in the order the backend returned them.
///
/// `after_id` bounds the page from the front, `before_id` from the back. A
/// `before_id` page keeps the models immediately before the cursor, so
/// `first_id` is the cursor for the next backward request; otherwise the page
/// starts at the front of the range.
pub(crate) fn page<'a>(
    models: &'a [ModelObject],
    query: &ListQuery,
) -> Result<(Vec<&'a ModelObject>, bool), PageError> {
    let limit = query.limit.unwrap_or(DEFAULT_PAGE_LIMIT);
    if !(1..=MAX_PAGE_LIMIT).contains(&limit) {
        return Err(PageError::InvalidRequest(format!(
            "limit must be between 1 and {MAX_PAGE_LIMIT}"
        )));
    }
    let start = match &query.after_id {
        Some(id) => cursor_index(models, id)? + 1,
        None => 0,
    };
    let end = match &query.before_id {
        Some(id) => cursor_index(models, id)?,
        None => models.len(),
    };
    let range = &models[start.min(end)..end];
    let selected = if query.before_id.is_some() && range.len() > limit {
        &range[range.len() - limit..]
    } else {
        &range[..range.len().min(limit)]
    };
    Ok((selected.iter().collect(), range.len() > selected.len()))
}

fn cursor_index(models: &[ModelObject], id: &str) -> Result<usize, PageError> {
    models
        .iter()
        .position(|model| model.id == id)
        .ok_or_else(|| PageError::UnknownCursor(id.to_string()))
}

pub(crate) fn list_value(models: &[&ModelObject], has_more: bool) -> Value {
    json!({
        "data": models.iter().map(|model| model_value(model)).collect::<Vec<_>>(),
        "has_more": has_more,
        "first_id": models.first().map(|model| model.id.as_str()),
        "last_id": models.last().map(|model| model.id.as_str()),
    })
}

/// Format Unix seconds as `YYYY-MM-DDTHH:MM:SSZ` (proleptic Gregorian, UTC).
fn rfc3339_utc(secs: u64) -> String {
    let days = (secs / 86_400) as i64;
    let rem = secs % 86_400;
    // Howard Hinnant's civil_from_days.
    let z = days + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z.rem_euclid(146_097);
    let yoe = (doe - doe / 1_460 + doe / 36_524 - doe / 146_096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let day = doy - (153 * mp + 2) / 5 + 1;
    let month = if mp < 10 { mp + 3 } else { mp - 9 };
    let year = yoe + era * 400 + i64::from(month <= 2);
    format!(
        "{year:04}-{month:02}-{day:02}T{:02}:{:02}:{:02}Z",
        rem / 3_600,
        rem % 3_600 / 60,
        rem % 60
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    fn models(ids: &[&str]) -> Vec<ModelObject> {
        ids.iter().map(|id| ModelObject::new(*id)).collect()
    }

    fn ids<'a>(models: &[&'a ModelObject]) -> Vec<&'a str> {
        models.iter().map(|model| model.id.as_str()).collect()
    }

    #[test]
    fn formats_unix_seconds_as_rfc3339() {
        assert_eq!(rfc3339_utc(0), "1970-01-01T00:00:00Z");
        assert_eq!(rfc3339_utc(951_782_400), "2000-02-29T00:00:00Z");
        assert_eq!(rfc3339_utc(1_797_035_409), "2026-12-12T00:30:09Z");
    }

    #[test]
    fn default_page_uses_the_reference_page_size() {
        let all: Vec<String> = (0..25).map(|index| format!("model-{index}")).collect();
        let all: Vec<&str> = all.iter().map(String::as_str).collect();
        let all = models(&all);
        let (selected, has_more) = page(&all, &ListQuery::default()).expect("pages");
        assert_eq!(selected.len(), DEFAULT_PAGE_LIMIT);
        assert_eq!(ids(&selected).first(), Some(&"model-0"));
        assert_eq!(ids(&selected).last(), Some(&"model-19"));
        assert!(has_more);
    }

    #[test]
    fn after_id_is_an_exclusive_cursor() {
        let all = models(&["one", "two", "three"]);
        let query = ListQuery {
            limit: Some(1),
            after_id: Some("one".to_string()),
            before_id: None,
        };
        let (selected, has_more) = page(&all, &query).expect("pages");
        assert_eq!(ids(&selected), ["two"]);
        assert!(has_more, "three remains after the page");
    }

    #[test]
    fn before_id_returns_the_models_immediately_before_the_cursor() {
        let all = models(&["one", "two", "three"]);
        let query = ListQuery {
            limit: Some(1),
            after_id: None,
            before_id: Some("three".to_string()),
        };
        let (selected, has_more) = page(&all, &query).expect("pages");
        assert_eq!(
            ids(&selected),
            ["two"],
            "the page ends just before the cursor"
        );
        assert!(has_more, "one remains before the page");

        let (selected, has_more) = page(
            &all,
            &ListQuery {
                limit: Some(2),
                after_id: None,
                before_id: Some("three".to_string()),
            },
        )
        .expect("pages");
        assert_eq!(ids(&selected), ["one", "two"]);
        assert!(!has_more);
    }

    #[test]
    fn both_cursors_bound_the_page() {
        let all = models(&["one", "two", "three", "four"]);
        let query = ListQuery {
            limit: None,
            after_id: Some("one".to_string()),
            before_id: Some("four".to_string()),
        };
        let (selected, has_more) = page(&all, &query).expect("pages");
        assert_eq!(ids(&selected), ["two", "three"]);
        assert!(!has_more);

        let crossed = ListQuery {
            limit: None,
            after_id: Some("four".to_string()),
            before_id: Some("one".to_string()),
        };
        let (selected, has_more) = page(&all, &crossed).expect("pages");
        assert!(selected.is_empty());
        assert!(!has_more);
    }

    #[test]
    fn limit_outside_the_reference_range_is_rejected() {
        let all = models(&["one"]);
        for limit in [0, MAX_PAGE_LIMIT + 1] {
            let query = ListQuery {
                limit: Some(limit),
                after_id: None,
                before_id: None,
            };
            assert!(
                matches!(page(&all, &query), Err(PageError::InvalidRequest(_))),
                "limit {limit}"
            );
        }
    }

    #[test]
    fn an_unknown_cursor_is_rejected() {
        let all = models(&["one"]);
        let query = ListQuery {
            limit: None,
            after_id: Some("missing".to_string()),
            before_id: None,
        };
        assert_eq!(
            page(&all, &query).unwrap_err(),
            PageError::UnknownCursor("missing".to_string())
        );
    }

    #[test]
    fn empty_page_has_no_cursors() {
        let value = list_value(&[], false);
        assert_eq!(value["has_more"], json!(false));
        assert_eq!(value["first_id"], Value::Null);
        assert_eq!(value["last_id"], Value::Null);
    }
}
