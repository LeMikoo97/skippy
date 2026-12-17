use std::path::Path;
use std::sync::{Arc, Mutex};

use tokio::io::AsyncWriteExt;

use super::content_range_matches;
use crate::cache::storage as cache;
use crate::test_support::read_request_head;
use crate::{HFClientBuilder, HFError};

const TEST_COMMIT: &str = "0123456789012345678901234567890123456789";
const TEST_ETAG: &str = "etag-http";

#[test]
fn content_range_validation_accepts_expected_range() {
    let mut headers = reqwest::header::HeaderMap::new();
    headers.insert(
        reqwest::header::CONTENT_RANGE,
        reqwest::header::HeaderValue::from_static("bytes 4-9/10"),
    );
    assert!(content_range_matches(&headers, 4, 10));
}

#[test]
fn content_range_validation_rejects_wrong_start() {
    let mut headers = reqwest::header::HeaderMap::new();
    headers.insert(
        reqwest::header::CONTENT_RANGE,
        reqwest::header::HeaderValue::from_static("bytes 0-5/10"),
    );
    assert!(!content_range_matches(&headers, 4, 10));
}

#[tokio::test]
async fn cache_download_resumes_http_incomplete_blob() {
    let body = Arc::new(b"abcdefghij".to_vec());
    let ranges = Arc::new(Mutex::new(Vec::new()));
    let endpoint = start_http_resume_server(
        Arc::clone(&body),
        Arc::clone(&ranges),
        ResumeResponse::Valid,
    )
    .await;

    let dir = tempfile::tempdir().unwrap();
    write_incomplete_blob(dir.path(), b"abcd");

    let client = HFClientBuilder::new()
        .endpoint(endpoint)
        .cache_dir(dir.path())
        .build()
        .unwrap();
    let path = client
        .model("owner", "repo")
        .download_file()
        .filename("model.bin")
        .revision("main")
        .send()
        .await
        .unwrap();

    assert_eq!(std::fs::read(path).unwrap(), body.as_slice());
    assert!(
        ranges
            .lock()
            .unwrap()
            .iter()
            .any(|range| range.as_deref() == Some("bytes=4-"))
    );
}

#[tokio::test]
async fn cache_download_restarts_when_partial_response_is_invalid() {
    let body = Arc::new(b"abcdefghij".to_vec());
    let ranges = Arc::new(Mutex::new(Vec::new()));
    let endpoint = start_http_resume_server(
        Arc::clone(&body),
        Arc::clone(&ranges),
        ResumeResponse::InvalidRange,
    )
    .await;

    let dir = tempfile::tempdir().unwrap();
    write_incomplete_blob(dir.path(), b"abcd");

    let client = HFClientBuilder::new()
        .endpoint(endpoint)
        .cache_dir(dir.path())
        .build()
        .unwrap();
    let path = client
        .model("owner", "repo")
        .download_file()
        .filename("model.bin")
        .revision("main")
        .send()
        .await
        .unwrap();

    assert_eq!(std::fs::read(path).unwrap(), body.as_slice());
    let ranges = ranges.lock().unwrap();
    assert!(
        ranges
            .iter()
            .any(|range| range.as_deref() == Some("bytes=4-"))
    );
    assert!(ranges.iter().any(Option::is_none));
}

#[tokio::test]
async fn local_dir_keeps_failed_transfer_offline_until_resumed() {
    let body = Arc::new(b"abcdefghij".to_vec());
    let ranges = Arc::new(Mutex::new(Vec::new()));
    let endpoint = start_http_resume_server(
        Arc::clone(&body),
        Arc::clone(&ranges),
        ResumeResponse::ShortFirstGet,
    )
    .await;

    let local_dir = tempfile::tempdir().unwrap();
    let client = HFClientBuilder::new()
        .endpoint(endpoint)
        .cache_enabled(false)
        .retry_max_attempts(0)
        .build()
        .unwrap();
    let repo = client.model("owner", "repo");
    let download = || {
        repo.download_file()
            .filename("model.bin")
            .local_dir(local_dir.path())
    };

    assert!(download().send().await.is_err());
    assert!(!local_dir.path().join("model.bin").exists());
    assert!(matches!(
        download().local_files_only(true).send().await,
        Err(HFError::LocalEntryNotFound { .. })
    ));
    let path = download().send().await.unwrap();
    assert_eq!(std::fs::read(&path).unwrap(), body.as_slice());
    assert_eq!(
        download().local_files_only(true).send().await.unwrap(),
        path
    );
    assert_eq!(
        *ranges.lock().unwrap(),
        [None, Some("bytes=4-".to_string())]
    );
}

fn write_incomplete_blob(cache_dir: &Path, bytes: &[u8]) {
    let blob = cache::blob_path(cache_dir, "models--owner--repo", TEST_ETAG);
    let incomplete = cache::incomplete_path(&blob);
    std::fs::create_dir_all(incomplete.parent().unwrap()).unwrap();
    std::fs::write(incomplete, bytes).unwrap();
}

#[derive(Clone, Copy)]
enum ResumeResponse {
    Valid,
    InvalidRange,
    ShortFirstGet,
}

async fn start_http_resume_server(
    body: Arc<Vec<u8>>,
    ranges: Arc<Mutex<Vec<Option<String>>>>,
    mode: ResumeResponse,
) -> String {
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    tokio::spawn(async move {
        loop {
            let Ok((mut socket, _)) = listener.accept().await else {
                return;
            };
            let body = Arc::clone(&body);
            let ranges = Arc::clone(&ranges);
            tokio::spawn(async move {
                let Some(request) = read_request_head(&mut socket).await else {
                    return;
                };
                let range = request
                    .lines()
                    .find_map(|line| {
                        line.strip_prefix("range: ")
                            .or_else(|| line.strip_prefix("Range: "))
                    })
                    .map(str::to_string);
                let is_head = request.starts_with("HEAD ");
                let response = if is_head {
                    response_bytes("200 OK", body.len(), None, &[])
                } else {
                    let first_get = {
                        let mut ranges = ranges.lock().unwrap();
                        ranges.push(range.clone());
                        ranges.len() == 1
                    };
                    if first_get && matches!(mode, ResumeResponse::ShortFirstGet) {
                        response_bytes("200 OK", 4, None, &body[..4])
                    } else {
                        http_response(&body, range.as_deref(), mode)
                    }
                };
                let _ = socket.write_all(&response).await;
            });
        }
    });
    format!("http://{addr}")
}

fn http_response(body: &[u8], range: Option<&str>, mode: ResumeResponse) -> Vec<u8> {
    if range == Some("bytes=4-") && !matches!(mode, ResumeResponse::InvalidRange) {
        return response_bytes(
            "206 Partial Content",
            body.len() - 4,
            Some("bytes 4-9/10"),
            &body[4..],
        );
    }
    if range == Some("bytes=4-") {
        return response_bytes("206 Partial Content", 6, Some("bytes 0-5/10"), b"xxxxxx");
    }
    response_bytes("200 OK", body.len(), None, body)
}

fn response_bytes(
    status: &str,
    content_length: usize,
    content_range: Option<&str>,
    body: &[u8],
) -> Vec<u8> {
    let content_range = content_range
        .map(|value| format!("Content-Range: {value}\r\n"))
        .unwrap_or_default();
    format!(
        "HTTP/1.1 {status}\r\n\
         ETag: \"{TEST_ETAG}\"\r\n\
         X-Repo-Commit: {TEST_COMMIT}\r\n\
         Content-Length: {content_length}\r\n\
         {content_range}\
         Connection: close\r\n\
         \r\n"
    )
    .into_bytes()
    .into_iter()
    .chain(body.iter().copied())
    .collect()
}
