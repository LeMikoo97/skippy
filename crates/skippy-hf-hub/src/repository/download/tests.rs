use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

use tokio::io::AsyncWriteExt;

use crate::HFError;
use crate::cache::storage as cache;
use crate::test_support::{counted_mock_hub, fixture_client_builder, mock_hub, read_request_head};

const TEST_COMMIT: &str = "0123456789012345678901234567890123456789";
const OLD_COMMIT: &str = "1111111111111111111111111111111111111111";
const TEST_ETAG: &str = "etag-http";

#[cfg(not(windows))]
#[test]
fn bytes_to_fetch_counts_only_the_rest_of_a_resumable_blob() {
    let dir = tempfile::tempdir().unwrap();
    let repo = fixture_client_builder("http://127.0.0.1")
        .cache_dir(dir.path())
        .build()
        .unwrap()
        .model("owner", "repo");
    assert_eq!(
        repo.cached_bytes_to_fetch(TEST_COMMIT, "model.bin", TEST_ETAG, 10)
            .unwrap(),
        10
    );
    let blob = cache::blob_path(dir.path(), "models--owner--repo", TEST_ETAG);
    std::fs::create_dir_all(blob.parent().unwrap()).unwrap();
    std::fs::write(cache::incomplete_path(&blob), b"abcdefg").unwrap();
    assert_eq!(
        repo.cached_bytes_to_fetch(TEST_COMMIT, "model.bin", TEST_ETAG, 10)
            .unwrap(),
        3
    );
    // A partial longer than the file is restarted, so it is all to fetch.
    assert_eq!(
        repo.cached_bytes_to_fetch(TEST_COMMIT, "model.bin", TEST_ETAG, 5)
            .unwrap(),
        5
    );
}

#[test]
fn bytes_to_fetch_is_zero_for_a_blob_cached_by_another_revision() {
    let dir = tempfile::tempdir().unwrap();
    let blob = cache::blob_path(dir.path(), "models--owner--repo", TEST_ETAG);
    std::fs::create_dir_all(blob.parent().unwrap()).unwrap();
    std::fs::write(&blob, b"abcdefghij").unwrap();
    let repo = fixture_client_builder("http://127.0.0.1")
        .cache_dir(dir.path())
        .build()
        .unwrap()
        .model("owner", "repo");
    // No snapshot pointer for this commit, but the blob is there: only
    // the pointer is left to create.
    assert_eq!(
        repo.cached_bytes_to_fetch(TEST_COMMIT, "model.bin", TEST_ETAG, 10)
            .unwrap(),
        0
    );
    for (commit, filename, etag) in [
        ("../escape", "model.bin", TEST_ETAG),
        (TEST_COMMIT, "../escape", TEST_ETAG),
        (TEST_COMMIT, "model.bin", "../escape"),
    ] {
        assert!(
            repo.cached_bytes_to_fetch(commit, filename, etag, 10)
                .is_err()
        );
    }
}

#[cfg(not(windows))]
#[tokio::test]
async fn not_modified_uses_response_commit_and_updates_ref() {
    let saw_conditional_header = Arc::new(AtomicBool::new(false));
    let endpoint = start_not_modified_server(Arc::clone(&saw_conditional_header)).await;

    let dir = tempfile::tempdir().unwrap();
    let repo_folder = "models--owner--repo";
    let blob = cache::blob_path(dir.path(), repo_folder, TEST_ETAG);
    std::fs::create_dir_all(blob.parent().unwrap()).unwrap();
    std::fs::write(&blob, b"unchanged content").unwrap();
    let lock = cache::acquire_lock(dir.path(), repo_folder, TEST_ETAG)
        .await
        .unwrap();
    cache::create_pointer_symlink(
        &lock,
        dir.path(),
        repo_folder,
        OLD_COMMIT,
        "model.bin",
        TEST_ETAG,
        false,
    )
    .await
    .unwrap();
    drop(lock);
    cache::write_ref(dir.path(), repo_folder, "main", OLD_COMMIT)
        .await
        .unwrap();

    let client = fixture_client_builder(endpoint)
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

    assert_eq!(
        path,
        cache::snapshot_path(dir.path(), repo_folder, TEST_COMMIT, "model.bin")
    );
    assert_eq!(std::fs::read(path).unwrap(), b"unchanged content");
    assert_eq!(
        cache::read_ref(dir.path(), repo_folder, "main")
            .await
            .unwrap()
            .as_deref(),
        Some(TEST_COMMIT)
    );
    assert!(saw_conditional_header.load(Ordering::Relaxed));
}

#[cfg(not(windows))]
#[tokio::test]
async fn conditional_hit_recovers_a_missing_blob_and_preserves_a_newer_ref() {
    const NEWER: &str = "2222222222222222222222222222222222222222";
    let repo_folder = "models--owner--repo";
    for missing in [false, true] {
        let dir = tempfile::tempdir().unwrap();
        let blob = cache::blob_path(dir.path(), repo_folder, TEST_ETAG);
        std::fs::create_dir_all(blob.parent().unwrap()).unwrap();
        std::fs::write(&blob, b"old").unwrap();
        let lock = cache::acquire_lock(dir.path(), repo_folder, TEST_ETAG)
            .await
            .unwrap();
        cache::create_pointer_symlink(
            &lock,
            dir.path(),
            repo_folder,
            OLD_COMMIT,
            "model.bin",
            TEST_ETAG,
            false,
        )
        .await
        .unwrap();
        drop(lock);
        cache::write_ref(dir.path(), repo_folder, "main", OLD_COMMIT)
            .await
            .unwrap();
        if missing {
            std::fs::remove_file(&blob).unwrap();
        }

        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let endpoint = format!("http://{}", listener.local_addr().unwrap());
        let cache_dir = dir.path().to_path_buf();
        let server = tokio::spawn(async move {
            let (mut socket, _) = listener.accept().await.unwrap();
            let request = read_request_head(&mut socket)
                .await
                .unwrap()
                .to_ascii_lowercase();
            assert!(request.contains("if-none-match:"));
            if !missing {
                cache::write_ref(&cache_dir, repo_folder, "main", NEWER)
                    .await
                    .unwrap();
            }
            let response = format!(
                "HTTP/1.1 304 Not Modified\r\nX-Repo-Commit: {TEST_COMMIT}\r\nConnection: close\r\n\r\n"
            );
            socket.write_all(response.as_bytes()).await.unwrap();
            drop(socket);
            if missing {
                for (method, body) in [("HEAD", ""), ("GET", "new")] {
                    let (mut socket, _) = listener.accept().await.unwrap();
                    let request = read_request_head(&mut socket).await.unwrap();
                    assert!(request.starts_with(method));
                    assert!(!request.to_ascii_lowercase().contains("if-none-match:"));
                    let response = format!(
                        "HTTP/1.1 200 OK\r\nETag: \"new-etag\"\r\nX-Repo-Commit: {TEST_COMMIT}\r\nContent-Length: 3\r\nConnection: close\r\n\r\n{body}"
                    );
                    socket.write_all(response.as_bytes()).await.unwrap();
                }
            }
        });
        let client = fixture_client_builder(endpoint)
            .cache_dir(dir.path())
            .build()
            .unwrap();
        let path = client
            .model("owner", "repo")
            .download_file()
            .filename("model.bin")
            .send()
            .await
            .unwrap();
        finish_fixture(server).await;
        assert_eq!(
            std::fs::read(path).unwrap(),
            if missing { b"new" } else { b"old" }
        );
        let current = cache::read_ref(dir.path(), repo_folder, "main")
            .await
            .unwrap();
        assert_eq!(
            current.as_deref(),
            Some(if missing { TEST_COMMIT } else { NEWER })
        );
    }
}

#[tokio::test]
async fn cache_download_reuses_regular_snapshot_and_updates_ref() {
    let get_count = Arc::new(AtomicUsize::new(0));
    let endpoint = start_metadata_server(Arc::clone(&get_count)).await;

    let dir = tempfile::tempdir().unwrap();
    let snapshot =
        cache::snapshot_path(dir.path(), "models--owner--repo", TEST_COMMIT, "model.bin");
    std::fs::create_dir_all(snapshot.parent().unwrap()).unwrap();
    std::fs::write(&snapshot, b"cached without symlink").unwrap();

    let client = fixture_client_builder(endpoint)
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

    assert_eq!(path, snapshot);
    assert_eq!(std::fs::read(path).unwrap(), b"cached without symlink");
    assert_eq!(get_count.load(Ordering::Relaxed), 0);

    let offline_path = client
        .model("owner", "repo")
        .download_file()
        .filename("model.bin")
        .revision("main")
        .local_files_only(true)
        .send()
        .await
        .unwrap();

    assert_eq!(offline_path, snapshot);
}

#[tokio::test]
async fn file_download_preserves_ref_updated_during_head() {
    #[derive(Clone, Copy)]
    enum Outcome {
        Snapshot,
        HttpBlob,
        XetBlob,
        Transfer,
        NotFound,
    }

    const NEWER_COMMIT: &str = "2222222222222222222222222222222222222222";
    for outcome in [
        Outcome::Snapshot,
        Outcome::HttpBlob,
        Outcome::XetBlob,
        Outcome::Transfer,
        Outcome::NotFound,
    ] {
        let dir = tempfile::tempdir().unwrap();
        let repo_folder = "models--owner--repo";
        let snapshot = cache::snapshot_path(dir.path(), repo_folder, TEST_COMMIT, "model.bin");
        let blob = cache::blob_path(dir.path(), repo_folder, TEST_ETAG);
        let content = b"cached";
        let existing = match outcome {
            Outcome::Snapshot => Some(&snapshot),
            Outcome::HttpBlob | Outcome::XetBlob => Some(&blob),
            Outcome::Transfer | Outcome::NotFound => None,
        };
        if let Some(path) = existing {
            std::fs::create_dir_all(path.parent().unwrap()).unwrap();
            std::fs::write(path, content).unwrap();
        }
        if matches!(outcome, Outcome::Transfer) {
            let reference = cache::ref_path(dir.path(), repo_folder, "main");
            std::fs::create_dir_all(reference.parent().unwrap()).unwrap();
            std::fs::write(reference, [b'a'; 256]).unwrap();
        } else {
            cache::write_ref(dir.path(), repo_folder, "main", OLD_COMMIT)
                .await
                .unwrap();
        }

        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let endpoint = format!("http://{}", listener.local_addr().unwrap());
        let cache_dir = dir.path().to_path_buf();
        let server = tokio::spawn(async move {
            let (mut socket, _) = listener.accept().await.unwrap();
            let request = read_request_head(&mut socket).await.unwrap();
            assert!(request.starts_with("HEAD /owner/repo/resolve/main/model.bin "));
            cache::write_ref(&cache_dir, repo_folder, "main", NEWER_COMMIT)
                .await
                .unwrap();
            let head = match outcome {
                Outcome::NotFound => format!(
                    "HTTP/1.1 404 Not Found\r\nX-Repo-Commit: {TEST_COMMIT}\r\nContent-Length: 0\r\nConnection: close\r\n\r\n"
                ),
                Outcome::XetBlob => format!(
                    "HTTP/1.1 200 OK\r\nETag: \"{TEST_ETAG}\"\r\nX-Repo-Commit: {TEST_COMMIT}\r\nX-Xet-Hash: abc123\r\nX-Linked-Size: 6\r\nContent-Length: 0\r\nConnection: close\r\n\r\n"
                ),
                _ => {
                    let response = response_bytes(content);
                    String::from_utf8(response[..response.len() - content.len()].to_vec()).unwrap()
                }
            };
            socket.write_all(head.as_bytes()).await.unwrap();
            drop(socket);
            if matches!(outcome, Outcome::Transfer) {
                let (mut socket, _) = listener.accept().await.unwrap();
                let request = read_request_head(&mut socket).await.unwrap();
                assert!(
                    request
                        .starts_with(&format!("GET /owner/repo/resolve/{TEST_COMMIT}/model.bin "))
                );
                socket.write_all(&response_bytes(content)).await.unwrap();
            }
        });

        let client = fixture_client_builder(endpoint)
            .cache_dir(dir.path())
            .build()
            .unwrap();
        let result = client
            .model("owner", "repo")
            .download_file()
            .filename("model.bin")
            .send()
            .await;
        finish_fixture(server).await;

        if matches!(outcome, Outcome::NotFound) {
            assert!(matches!(result, Err(HFError::EntryNotFound { .. })));
            assert!(
                cache::no_exist_path(dir.path(), repo_folder, TEST_COMMIT, "model.bin").is_file()
            );
        } else {
            assert_eq!(result.unwrap(), snapshot);
            assert_eq!(std::fs::read(snapshot).unwrap(), content);
        }
        assert_eq!(
            cache::read_ref_sync(dir.path(), repo_folder, "main")
                .unwrap()
                .as_deref(),
            Some(NEWER_COMMIT)
        );
    }
}

#[tokio::test]
async fn cache_download_repairs_unchanged_oversized_ref() {
    let head = format!(
        "HTTP/1.1 200 OK\r\nETag: \"{TEST_ETAG}\"\r\nX-Repo-Commit: {TEST_COMMIT}\r\nContent-Length: 6\r\nConnection: close\r\n\r\n"
    );
    let (hub, server, requests) =
        counted_mock_hub(&[("HEAD /owner/repo/resolve/main/model.bin HTTP/1.1", &head)]).await;
    let dir = tempfile::tempdir().unwrap();
    let repo_folder = "models--owner--repo";
    let reference = cache::ref_path(dir.path(), repo_folder, "main");
    std::fs::create_dir_all(reference.parent().unwrap()).unwrap();
    std::fs::write(reference, [b'a'; 256]).unwrap();
    let blob = cache::blob_path(dir.path(), repo_folder, TEST_ETAG);
    std::fs::create_dir_all(blob.parent().unwrap()).unwrap();
    std::fs::write(blob, b"cached").unwrap();

    let client = fixture_client_builder(hub.endpoint())
        .cache_dir(dir.path())
        .build()
        .unwrap();
    let result = client
        .model("owner", "repo")
        .download_file()
        .filename("model.bin")
        .send()
        .await;
    server.abort();

    assert_eq!(std::fs::read(result.unwrap()).unwrap(), b"cached");
    assert_eq!(requests.load(Ordering::Relaxed), 1);
    assert_eq!(
        cache::read_ref_sync(dir.path(), repo_folder, "main")
            .unwrap()
            .as_deref(),
        Some(TEST_COMMIT)
    );
}

#[tokio::test]
async fn concurrent_cache_downloads_recheck_after_lock() {
    let get_count = Arc::new(AtomicUsize::new(0));
    let endpoint = start_metadata_server(Arc::clone(&get_count)).await;
    let dir = tempfile::tempdir().unwrap();
    let client = fixture_client_builder(endpoint)
        .cache_dir(dir.path())
        .build()
        .unwrap();

    let mut handles = Vec::new();
    for _ in 0..4 {
        let client = client.clone();
        handles.push(tokio::spawn(async move {
            client
                .model("owner", "repo")
                .download_file()
                .filename("model.bin")
                .send()
                .await
        }));
    }

    let mut paths = Vec::new();
    for handle in handles {
        paths.push(handle.await.unwrap().unwrap());
    }

    assert!(paths.iter().all(|path| path == &paths[0]));
    assert_eq!(std::fs::read(&paths[0]).unwrap(), b"downloaded");
    assert_eq!(get_count.load(Ordering::Relaxed), 1);
}

#[test]
fn relative_repo_paths_are_accepted() {
    for path in [
        "config.json",
        "onnx/model.onnx",
        "a/b/c/weights.safetensors",
        "./config.json",
        "dir/./file",
        "dir/..hidden/file..txt",
        "weights:v2/model.bin",
        ":leading-colon.txt",
    ] {
        assert!(super::ensure_relative_repo_path(path).is_ok(), "{path}");
    }
}

#[test]
fn paths_that_leave_the_target_directory_are_rejected() {
    for path in [
        "",
        ".",
        "..",
        "../escape.txt",
        "a/../../escape.txt",
        "a/..",
        "/etc/passwd",
    ] {
        assert!(super::ensure_relative_repo_path(path).is_err(), "{path}");
    }
}

#[test]
fn windows_style_paths_are_rejected_on_every_platform() {
    for path in [
        r"..\escape.txt",
        r"a\..\..\escape.txt",
        r"C:\escape.txt",
        "C:escape.txt",
        "a/C:escape.txt",
        "1:escape.txt",
        "::escape.txt",
        "\u{e9}:escape.txt",
        r"\escape.txt",
        r"\server\share\x",
        r"a/\server\share\x",
    ] {
        assert!(super::ensure_relative_repo_path(path).is_err(), "{path}");
    }
}

#[tokio::test]
async fn download_file_rejects_traversal_before_any_request() {
    let (client, server, requests) = counted_mock_hub(&[]).await;
    let sandbox = tempfile::tempdir().unwrap();
    let local_dir = sandbox.path().join("local_dir");
    let result = client
        .model("owner", "repo")
        .download_file()
        .filename("../escape.txt")
        .local_dir(local_dir.clone())
        .send()
        .await;
    server.abort();

    assert!(
        matches!(&result, Err(HFError::InvalidParameter(msg)) if msg.contains("../escape.txt")),
        "{result:?}"
    );
    assert_eq!(requests.load(Ordering::Relaxed), 0);
    assert!(!sandbox.path().join("escape.txt").exists());
    assert!(!local_dir.exists());
}

#[tokio::test]
async fn snapshot_download_rejects_traversal_in_the_repo_listing() {
    let listing = r#"[{"type":"file","oid":"x","size":3,"path":"config.json"},{"type":"file","oid":"y","size":3,"path":"../escape.txt"}]"#;
    let response = format!(
        "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{listing}",
        listing.len()
    );
    let request = format!("GET /api/models/owner/repo/tree/{TEST_COMMIT}?recursive=true HTTP/1.1");
    let (client, server) = mock_hub(&[(request.as_str(), response.as_str())]).await;
    let sandbox = tempfile::tempdir().unwrap();
    let local_dir = sandbox.path().join("local_dir");
    let result = client
        .model("owner", "repo")
        .snapshot_download()
        .revision(TEST_COMMIT)
        .local_dir(local_dir.clone())
        .send()
        .await;
    server.abort();

    assert!(
        matches!(&result, Err(HFError::MalformedResponse { what, .. }) if what.contains("../escape.txt")),
        "{result:?}"
    );
    assert!(!sandbox.path().join("escape.txt").exists());
}

#[tokio::test]
async fn cache_download_does_not_store_failed_get_body() {
    let redirect = format!(
        "HTTP/1.1 302 Found\r\nLocation: {{endpoint}}/cdn/model.bin\r\nX-Repo-Commit: {TEST_COMMIT}\r\nX-Linked-Etag: \"{TEST_ETAG}\"\r\nX-Linked-Size: 10\r\nContent-Length: 0\r\nConnection: close\r\n\r\n"
    );
    let (hub, server) = mock_hub(&[
        ("HEAD /owner/repo/resolve/main/model.bin HTTP/1.1", &redirect),
        (&format!("GET /owner/repo/resolve/{TEST_COMMIT}/model.bin HTTP/1.1"), &redirect),
        (
            "GET /cdn/model.bin HTTP/1.1",
            "HTTP/1.1 403 Forbidden\r\nContent-Length: 13\r\nConnection: close\r\n\r\nAccess Denied",
        ),
    ])
    .await;
    let dir = tempfile::tempdir().unwrap();
    let client = fixture_client_builder(hub.endpoint())
        .cache_dir(dir.path())
        .build()
        .unwrap();

    let result = client
        .model("owner", "repo")
        .download_file()
        .filename("model.bin")
        .send()
        .await;
    server.abort();

    assert!(
        matches!(result, Err(HFError::Forbidden { .. })),
        "unexpected result: {result:?}"
    );
    let repo_folder = "models--owner--repo";
    assert!(!cache::blob_path(dir.path(), repo_folder, TEST_ETAG).exists());
    assert!(!cache::snapshot_path(dir.path(), repo_folder, TEST_COMMIT, "model.bin").exists());
}

#[tokio::test]
async fn cache_resume_uses_the_commit_returned_by_head() {
    let head = format!(
        "HTTP/1.1 200 OK\r\nETag: \"{TEST_ETAG}\"\r\nX-Repo-Commit: {TEST_COMMIT}\r\nContent-Length: 10\r\nConnection: close\r\n\r\n"
    );
    let pinned_get = format!("GET /owner/repo/resolve/{TEST_COMMIT}/model.bin HTTP/1.1");
    let (hub, server) = mock_hub(&[
        ("HEAD /owner/repo/resolve/main/model.bin HTTP/1.1", &head),
        (&pinned_get, "HTTP/1.1 206 Partial Content\r\nContent-Range: bytes 4-9/10\r\nContent-Length: 6\r\nConnection: close\r\n\r\nefghij"),
    ]).await;
    let dir = tempfile::tempdir().unwrap();
    let blob = cache::blob_path(dir.path(), "models--owner--repo", TEST_ETAG);
    std::fs::create_dir_all(blob.parent().unwrap()).unwrap();
    std::fs::write(cache::incomplete_path(&blob), b"abcd").unwrap();
    let client = fixture_client_builder(hub.endpoint())
        .cache_dir(dir.path())
        .build()
        .unwrap();
    let path = client
        .model("owner", "repo")
        .download_file()
        .filename("model.bin")
        .send()
        .await
        .unwrap();
    server.abort();
    assert_eq!(std::fs::read(path).unwrap(), b"abcdefghij");
}

#[tokio::test]
async fn local_resume_restarts_when_the_server_returns_a_different_validator() {
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let endpoint = format!("http://{}", listener.local_addr().unwrap());
    let server = tokio::spawn(async move {
        for (index, (method, response)) in [
            ("HEAD", "HTTP/1.1 200 OK\r\nETag: \"old\"\r\nContent-Length: 10\r\nConnection: close\r\n\r\n"),
            ("GET", "HTTP/1.1 206 Partial Content\r\nETag: \"new\"\r\nContent-Range: bytes 4-9/10\r\nContent-Length: 6\r\nConnection: close\r\n\r\n456789"),
            ("GET", "HTTP/1.1 200 OK\r\nETag: \"new\"\r\nContent-Length: 10\r\nConnection: close\r\n\r\n0123456789"),
        ].into_iter().enumerate() {
            let (mut socket, _) = listener.accept().await.unwrap();
            let request = read_request_head(&mut socket).await.unwrap().to_ascii_lowercase();
            assert!(request.starts_with(&method.to_ascii_lowercase()));
            assert_eq!(request.contains("range: bytes=4-"), index == 1);
            assert_eq!(request.contains("if-range: \"old\""), index == 1);
            socket.write_all(response.as_bytes()).await.unwrap();
        }
    });
    let dir = tempfile::tempdir().unwrap();
    let url = format!("{endpoint}/owner/repo/resolve/main/model.bin");
    let local = super::LocalDownload::prepare(dir.path(), "model.bin", &url, "\"old\"")
        .await
        .unwrap();
    let partial = cache::incomplete_path(&local.staged);
    std::fs::write(&partial, b"abcd").unwrap();
    drop(local);
    let client = fixture_client_builder(endpoint).build().unwrap();
    let path = client
        .model("owner", "repo")
        .download_file()
        .filename("model.bin")
        .local_dir(dir.path())
        .send()
        .await
        .unwrap();
    finish_fixture(server).await;
    assert_eq!(std::fs::read(path).unwrap(), b"0123456789");
    assert_eq!(std::fs::read(partial).unwrap(), b"abcd");
}

#[cfg(not(windows))]
#[tokio::test]
async fn headerless_304_revalidates_after_a_concurrent_ref_update() {
    let dir = tempfile::tempdir().unwrap();
    let repo_folder = "models--owner--repo";
    let blob = cache::blob_path(dir.path(), repo_folder, TEST_ETAG);
    std::fs::create_dir_all(blob.parent().unwrap()).unwrap();
    std::fs::write(&blob, b"old content").unwrap();
    let lock = cache::acquire_lock(dir.path(), repo_folder, TEST_ETAG)
        .await
        .unwrap();
    cache::create_pointer_symlink(
        &lock,
        dir.path(),
        repo_folder,
        OLD_COMMIT,
        "model.bin",
        TEST_ETAG,
        false,
    )
    .await
    .unwrap();
    drop(lock);
    cache::write_ref(dir.path(), repo_folder, "main", OLD_COMMIT)
        .await
        .unwrap();

    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let endpoint = format!("http://{}", listener.local_addr().unwrap());
    let cache_dir = dir.path().to_path_buf();
    let server = tokio::spawn(async move {
        let (mut socket, _) = listener.accept().await.unwrap();
        let head = read_request_head(&mut socket)
            .await
            .unwrap()
            .to_ascii_lowercase();
        assert!(head.starts_with("head "));
        assert!(head.contains(&format!("if-none-match: \"{TEST_ETAG}\"")));
        cache::write_ref(&cache_dir, repo_folder, "main", TEST_COMMIT)
            .await
            .unwrap();
        socket
            .write_all(b"HTTP/1.1 304 Not Modified\r\nConnection: close\r\n\r\n")
            .await
            .unwrap();
        drop(socket);

        for method in ["HEAD ", "GET "] {
            let (mut socket, _) = listener.accept().await.unwrap();
            let head = read_request_head(&mut socket).await.unwrap();
            assert!(head.starts_with(method));
            assert!(!head.to_ascii_lowercase().contains("if-none-match:"));
            let mut response = format!(
                "HTTP/1.1 200 OK\r\nETag: \"new-etag\"\r\nX-Repo-Commit: {TEST_COMMIT}\r\nContent-Length: 11\r\nConnection: close\r\n\r\n"
            );
            if method == "GET " {
                response.push_str("new content");
            }
            socket.write_all(response.as_bytes()).await.unwrap();
        }
    });
    let client = fixture_client_builder(endpoint)
        .cache_dir(dir.path())
        .build()
        .unwrap();
    let path = client
        .model("owner", "repo")
        .download_file()
        .filename("model.bin")
        .send()
        .await
        .unwrap();

    finish_fixture(server).await;
    assert_eq!(
        path,
        cache::snapshot_path(dir.path(), repo_folder, TEST_COMMIT, "model.bin")
    );
    assert_eq!(std::fs::read(path).unwrap(), b"new content");
    assert_eq!(std::fs::read(blob).unwrap(), b"old content");
}

async fn finish_fixture(mut server: tokio::task::JoinHandle<()>) {
    match tokio::time::timeout(std::time::Duration::from_secs(5), &mut server).await {
        Ok(result) => result.unwrap(),
        Err(_) => {
            server.abort();
            panic!("fixture did not finish");
        }
    }
}

async fn start_metadata_server(get_count: Arc<AtomicUsize>) -> String {
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    tokio::spawn(async move {
        loop {
            let Ok((mut socket, _)) = listener.accept().await else {
                return;
            };
            let get_count = Arc::clone(&get_count);
            tokio::spawn(async move {
                let Some(request) = read_request_head(&mut socket).await else {
                    return;
                };
                let is_get = request.starts_with("GET ");
                if is_get {
                    get_count.fetch_add(1, Ordering::Relaxed);
                }
                let body = if is_get {
                    b"downloaded".as_slice()
                } else {
                    b"".as_slice()
                };
                if is_get {
                    tokio::time::sleep(std::time::Duration::from_millis(50)).await;
                }
                let response = response_bytes(body);
                let _ = socket.write_all(&response).await;
            });
        }
    });
    format!("http://{addr}")
}

#[cfg(not(windows))]
async fn start_not_modified_server(saw_conditional_header: Arc<AtomicBool>) -> String {
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    tokio::spawn(async move {
        let Ok((mut socket, _)) = listener.accept().await else {
            return;
        };
        let Some(request) = read_request_head(&mut socket).await else {
            return;
        };
        let request = request.to_ascii_lowercase();
        saw_conditional_header.store(
            request.contains(&format!("if-none-match: \"{TEST_ETAG}\"")),
            Ordering::Relaxed,
        );
        let response = format!(
            "HTTP/1.1 304 Not Modified\r\n\
             X-Repo-Commit: {TEST_COMMIT}\r\n\
             Connection: close\r\n\
             \r\n"
        );
        let _ = socket.write_all(response.as_bytes()).await;
    });
    format!("http://{addr}")
}

fn response_bytes(body: &[u8]) -> Vec<u8> {
    format!(
        "HTTP/1.1 200 OK\r\n\
         ETag: \"{TEST_ETAG}\"\r\n\
         X-Repo-Commit: {TEST_COMMIT}\r\n\
         Content-Length: {}\r\n\
         Connection: close\r\n\
         \r\n",
        body.len()
    )
    .into_bytes()
    .into_iter()
    .chain(body.iter().copied())
    .collect()
}

#[tokio::test]
async fn stream_metadata_preserves_xet_headers_on_redirects() {
    let xet_redirect = "HTTP/1.1 302 Found\r\nLocation: {endpoint}/cdn\r\nX-Xet-Hash: abc123\r\nX-Linked-Size: 42\r\nContent-Length: 123\r\nConnection: close\r\n\r\n";
    for initial_response in [
        xet_redirect,
        "HTTP/1.1 307 Temporary Redirect\r\nLocation: /renamed/repo/resolve/main/model.bin\r\nContent-Length: 0\r\nConnection: close\r\n\r\n",
    ] {
        let (client, server) = mock_hub(&[
            (
                "HEAD /owner/repo/resolve/main/model.bin HTTP/1.1",
                initial_response,
            ),
            (
                "HEAD /renamed/repo/resolve/main/model.bin HTTP/1.1",
                xet_redirect,
            ),
            (
                "HEAD /cdn HTTP/1.1",
                "HTTP/1.1 200 OK\r\nContent-Length: 42\r\nConnection: close\r\n\r\n",
            ),
        ])
        .await;
        let result = client
            .model("owner", "repo")
            .resolve_xet_hash_and_size("main", "model.bin")
            .await;
        server.abort();
        assert_eq!(result.unwrap(), (Some("abc123".to_string()), Some(42)));
    }
}

#[tokio::test]
async fn stream_requests_xet_token_after_metadata_redirect() {
    let (client, server) = mock_hub(&[
        (
            "HEAD /owner/repo/resolve/main/model.bin HTTP/1.1",
            "HTTP/1.1 302 Found\r\nLocation: {endpoint}/cdn\r\nX-Xet-Hash: abc123\r\nX-Linked-Size: 42\r\nContent-Length: 0\r\nConnection: close\r\n\r\n",
        ),
        ("HEAD /cdn HTTP/1.1", "HTTP/1.1 200 OK\r\nContent-Length: 42\r\nConnection: close\r\n\r\n"),
        (
            "GET /api/models/owner/repo/xet-read-token/main HTTP/1.1",
            "HTTP/1.1 401 Unauthorized\r\nContent-Length: 0\r\nConnection: close\r\n\r\n",
        ),
    ])
    .await;
    let result = client
        .model("owner", "repo")
        .download_file_stream()
        .filename("model.bin")
        .send()
        .await;
    server.abort();
    assert!(
        matches!(result, Err(HFError::AuthRequired { context }) if context.url.ends_with("/xet-read-token/main"))
    );
}

#[tokio::test]
async fn local_dir_download_requests_xet_token_after_metadata_redirect() {
    let xet_redirect = format!(
        "HTTP/1.1 302 Found\r\nLocation: {{endpoint}}/cdn\r\nX-Repo-Commit: {TEST_COMMIT}\r\nX-Linked-Etag: \"{TEST_ETAG}\"\r\nX-Xet-Hash: abc123\r\nX-Linked-Size: 2\r\nContent-Length: 0\r\nConnection: close\r\n\r\n"
    );
    let (client, server) = mock_hub(&[
        (
            "HEAD /owner/repo/resolve/main/model.bin HTTP/1.1",
            &xet_redirect,
        ),
        (
            "GET /owner/repo/resolve/main/model.bin HTTP/1.1",
            &xet_redirect,
        ),
        (
            "HEAD /cdn HTTP/1.1",
            "HTTP/1.1 200 OK\r\nContent-Length: 2\r\nConnection: close\r\n\r\n",
        ),
        (
            "GET /cdn HTTP/1.1",
            "HTTP/1.1 200 OK\r\nContent-Length: 2\r\nConnection: close\r\n\r\n{}",
        ),
        (
            "GET /api/models/owner/repo/xet-read-token/main HTTP/1.1",
            "HTTP/1.1 401 Unauthorized\r\nContent-Length: 0\r\nConnection: close\r\n\r\n",
        ),
    ])
    .await;
    let dir = tempfile::tempdir().unwrap();
    let result = client
        .model("owner", "repo")
        .download_file()
        .filename("model.bin")
        .local_dir(dir.path())
        .send()
        .await;
    server.abort();
    assert!(
        matches!(result, Err(HFError::AuthRequired { ref context }) if context.url.ends_with("/xet-read-token/main")),
        "unexpected result: {result:?}"
    );
}

#[tokio::test]
async fn local_dir_download_with_local_files_only_skips_network() {
    let (client, server, requests) = counted_mock_hub(&[]).await;
    let dir = tempfile::tempdir().unwrap();
    std::fs::write(dir.path().join("config.json"), b"{}").unwrap();
    let repo = client.model("owner", "repo");

    let hit = repo
        .download_file()
        .filename("config.json")
        .local_dir(dir.path())
        .local_files_only(true)
        .send()
        .await;
    assert_eq!(requests.load(Ordering::Relaxed), 0);
    let miss = repo
        .download_file()
        .filename("missing.json")
        .local_dir(dir.path())
        .local_files_only(true)
        .send()
        .await;
    server.abort();
    assert_eq!(requests.load(Ordering::Relaxed), 0);

    assert_eq!(hit.unwrap(), dir.path().join("config.json"));
    assert!(
        matches!(miss, Err(HFError::LocalEntryNotFound { .. })),
        "unexpected result: {miss:?}"
    );
}

#[tokio::test]
async fn stream_rejects_xet_file_without_linked_size() {
    let (client, server) = mock_hub(&[(
        "HEAD /owner/repo/resolve/main/model.bin HTTP/1.1",
        "HTTP/1.1 302 Found\r\nLocation: {endpoint}/cdn\r\nX-Xet-Hash: abc123\r\nContent-Length: 0\r\nConnection: close\r\n\r\n",
    )])
    .await;
    let result = client
        .model("owner", "repo")
        .download_file_stream()
        .filename("model.bin")
        .send()
        .await
        .map(|(content_length, _)| content_length);
    server.abort();
    assert!(
        matches!(&result, Err(HFError::MalformedResponse { what, .. }) if what.contains("X-Linked-Size") && what.contains("model.bin")),
        "unexpected result: {result:?}"
    );
}

#[tokio::test]
async fn cache_download_reports_http_error_before_missing_xet_size() {
    let (client, server) = mock_hub(&[(
        "HEAD /owner/repo/resolve/main/model.bin HTTP/1.1",
        "HTTP/1.1 500 Internal Server Error\r\nX-Xet-Hash: abc123\r\nX-Linked-Size: invalid\r\nContent-Length: 0\r\nConnection: close\r\n\r\n",
    )])
    .await;
    let dir = tempfile::tempdir().unwrap();
    let client = fixture_client_builder(client.endpoint())
        .cache_dir(dir.path())
        .build()
        .unwrap();
    let result = client
        .model("owner", "repo")
        .download_file()
        .filename("model.bin")
        .send()
        .await;
    server.abort();
    assert!(
        matches!(&result, Err(HFError::Http { context }) if context.status == reqwest::StatusCode::INTERNAL_SERVER_ERROR),
        "unexpected result: {result:?}"
    );
}

#[tokio::test]
async fn cache_download_returns_cached_xet_file_without_linked_size() {
    let xet_redirect = format!(
        "HTTP/1.1 302 Found\r\nLocation: {{endpoint}}/cdn\r\nX-Repo-Commit: {TEST_COMMIT}\r\nX-Linked-Etag: \"{TEST_ETAG}\"\r\nX-Xet-Hash: abc123\r\nContent-Length: 0\r\nConnection: close\r\n\r\n"
    );
    let (client, server) = mock_hub(&[(
        "HEAD /owner/repo/resolve/main/model.bin HTTP/1.1",
        &xet_redirect,
    )])
    .await;
    let dir = tempfile::tempdir().unwrap();
    let snapshot =
        cache::snapshot_path(dir.path(), "models--owner--repo", TEST_COMMIT, "model.bin");
    std::fs::create_dir_all(snapshot.parent().unwrap()).unwrap();
    std::fs::write(&snapshot, b"cached xet content").unwrap();
    let client = fixture_client_builder(client.endpoint())
        .cache_dir(dir.path())
        .build()
        .unwrap();
    let result = client
        .model("owner", "repo")
        .download_file()
        .filename("model.bin")
        .send()
        .await;
    server.abort();
    assert_eq!(result.unwrap(), snapshot);
}

#[tokio::test]
async fn non_xet_download_enforces_content_length_when_linked_size_is_invalid() {
    let (client, server) = mock_hub(&[
        (
            "HEAD /owner/repo/resolve/main/model.bin HTTP/1.1",
            "HTTP/1.1 200 OK\r\nX-Linked-Size: invalid\r\nContent-Length: 10\r\nConnection: close\r\n\r\n",
        ),
        (
            "GET /owner/repo/resolve/main/model.bin HTTP/1.1",
            "HTTP/1.1 200 OK\r\nContent-Length: 4\r\nConnection: close\r\n\r\nabcd",
        ),
    ])
    .await;
    let dir = tempfile::tempdir().unwrap();
    let result = client
        .model("owner", "repo")
        .download_file()
        .filename("model.bin")
        .local_dir(dir.path())
        .send()
        .await;
    server.abort();
    assert!(
        matches!(result, Err(HFError::Other(message)) if message.contains("expected 10 bytes"))
    );
    assert!(!dir.path().join("model.bin").exists());
}

#[tokio::test]
async fn local_dir_download_rejects_xet_file_without_linked_size() {
    let xet_redirect = format!(
        "HTTP/1.1 302 Found\r\nLocation: {{endpoint}}/cdn\r\nX-Repo-Commit: {TEST_COMMIT}\r\nX-Linked-Etag: \"{TEST_ETAG}\"\r\nX-Xet-Hash: abc123\r\nContent-Length: 0\r\nConnection: close\r\n\r\n"
    );
    let (client, server) = mock_hub(&[(
        "HEAD /owner/repo/resolve/main/model.bin HTTP/1.1",
        &xet_redirect,
    )])
    .await;
    let dir = tempfile::tempdir().unwrap();
    let result = client
        .model("owner", "repo")
        .download_file()
        .filename("model.bin")
        .local_dir(dir.path())
        .send()
        .await;
    server.abort();
    assert!(
        matches!(&result, Err(HFError::MalformedResponse { what, .. }) if what.contains("X-Linked-Size") && what.contains("model.bin")),
        "unexpected result: {result:?}"
    );
}

fn snapshot_listing_route(paths: &[&str]) -> (String, String) {
    let entries: Vec<String> = paths
        .iter()
        .map(|path| format!(r#"{{"type":"file","oid":"x","size":2,"path":"{path}"}}"#))
        .collect();
    let listing = format!("[{}]", entries.join(","));
    let response = format!(
        "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{listing}",
        listing.len()
    );
    let request = format!("GET /api/models/owner/repo/tree/{TEST_COMMIT}?recursive=true HTTP/1.1");
    (request, response)
}

fn sizeless_xet_redirect() -> String {
    format!(
        "HTTP/1.1 302 Found\r\nLocation: {{endpoint}}/cdn\r\nX-Repo-Commit: {TEST_COMMIT}\r\nX-Linked-Etag: \"{TEST_ETAG}\"\r\nX-Xet-Hash: abc123\r\nContent-Length: 0\r\nConnection: close\r\n\r\n"
    )
}

#[test]
fn xet_group_selects_usable_size_and_rejects_conflicts() {
    let mut metas = [
        super::FileMetadataInfo {
            filename: "unknown.bin".to_string(),
            etag: TEST_ETAG.to_string(),
            commit_hash: TEST_COMMIT.to_string(),
            xet_hash: Some("abc123".to_string()),
            file_size: 0,
            location: None,
        },
        super::FileMetadataInfo {
            filename: "known.bin".to_string(),
            etag: TEST_ETAG.to_string(),
            commit_hash: TEST_COMMIT.to_string(),
            xet_hash: Some("abc123".to_string()),
            file_size: 42,
            location: None,
        },
    ];
    let mut errors = std::collections::HashMap::from([(
        metas[0].filename.clone(),
        HFError::malformed_response("missing or invalid X-Linked-Size"),
    )]);
    for _ in 0..2 {
        let chosen = super::select_xet_group_metadata(&metas, &mut errors).unwrap();
        assert_eq!(chosen.file_size, 42);
        metas.swap(0, 1);
    }
    metas[0].xet_hash = Some("different".to_string());
    assert!(matches!(
        super::select_xet_group_metadata(&metas, &mut errors),
        Err(HFError::MalformedResponse { what, .. }) if what.contains("conflicting Xet hashes")
    ));
    metas[0].xet_hash = metas[1].xet_hash.clone();
    errors.clear();
    assert!(matches!(
        super::select_xet_group_metadata(&metas, &mut errors),
        Err(HFError::MalformedResponse { what, .. }) if what.contains("conflicting Xet file sizes")
    ));
}

#[tokio::test]
async fn snapshot_download_rejects_uncached_xet_file_without_linked_size() {
    let (listing_request, listing_response) = snapshot_listing_route(&["config.json", "model.bin"]);
    let config_response = format!(
        "HTTP/1.1 200 OK\r\nETag: \"etag-config\"\r\nX-Repo-Commit: {TEST_COMMIT}\r\nContent-Length: 2\r\nConnection: close\r\n\r\n"
    );
    let config_get_response = format!("{config_response}{{}}");
    let config_head = format!("HEAD /owner/repo/resolve/{TEST_COMMIT}/config.json HTTP/1.1");
    let config_get = format!("GET /owner/repo/resolve/{TEST_COMMIT}/config.json HTTP/1.1");
    let model_head = format!("HEAD /owner/repo/resolve/{TEST_COMMIT}/model.bin HTTP/1.1");
    let xet_redirect = sizeless_xet_redirect();
    let (hub, server) = mock_hub(&[
        (&listing_request, &listing_response),
        (&config_head, &config_response),
        (&config_get, &config_get_response),
        (&model_head, &xet_redirect),
    ])
    .await;
    let dir = tempfile::tempdir().unwrap();
    let client = fixture_client_builder(hub.endpoint())
        .cache_dir(dir.path())
        .build()
        .unwrap();
    let result = client
        .model("owner", "repo")
        .snapshot_download()
        .revision(TEST_COMMIT)
        .send()
        .await;
    server.abort();
    assert!(
        matches!(&result, Err(HFError::MalformedResponse { what, .. }) if what.contains("X-Linked-Size") && what.contains("model.bin")),
        "unexpected result: {result:?}"
    );
}

#[tokio::test]
async fn snapshot_download_reuses_cached_xet_blob_without_linked_size() {
    let (listing_request, listing_response) = snapshot_listing_route(&["model.bin"]);
    let model_head = format!("HEAD /owner/repo/resolve/{TEST_COMMIT}/model.bin HTTP/1.1");
    let xet_redirect = sizeless_xet_redirect();
    let (hub, server) = mock_hub(&[
        (&listing_request, &listing_response),
        (&model_head, &xet_redirect),
    ])
    .await;
    let dir = tempfile::tempdir().unwrap();
    let repo_folder = "models--owner--repo";
    let blob = cache::blob_path(dir.path(), repo_folder, TEST_ETAG);
    std::fs::create_dir_all(blob.parent().unwrap()).unwrap();
    std::fs::write(&blob, b"cached xet content").unwrap();
    let client = fixture_client_builder(hub.endpoint())
        .cache_dir(dir.path())
        .build()
        .unwrap();
    let result = client
        .model("owner", "repo")
        .snapshot_download()
        .revision(TEST_COMMIT)
        .send()
        .await;
    server.abort();
    assert!(result.is_ok(), "unexpected result: {result:?}");
    let snapshot_dir = result.unwrap();
    assert_eq!(
        snapshot_dir,
        dir.path()
            .join(repo_folder)
            .join("snapshots")
            .join(TEST_COMMIT)
    );
    assert_eq!(
        std::fs::read(snapshot_dir.join("model.bin")).unwrap(),
        b"cached xet content"
    );
}

#[tokio::test]
async fn snapshot_download_reports_xet_pointer_created_before_lock() {
    use crate::progress::{DownloadEvent, FileStatus, ProgressEvent, ProgressHandler};

    struct PublishCachedModel {
        pointer: std::path::PathBuf,
        completed: AtomicBool,
    }

    impl ProgressHandler for PublishCachedModel {
        fn on_progress(&self, event: &ProgressEvent) {
            if let ProgressEvent::Download(DownloadEvent::Progress { files }) = event {
                for file in files {
                    if file.filename == "config.json" {
                        // Cache planning just finished. Simulate a peer publishing the model
                        // before the Xet batch rechecks the pointer under its ETag lock.
                        std::fs::write(&self.pointer, b"model").unwrap();
                    } else if file.filename == "model.bin" && file.status == FileStatus::Complete {
                        assert_eq!(file.bytes_completed, 5);
                        self.completed.store(true, Ordering::Relaxed);
                    }
                }
            }
        }
    }

    let (listing_request, listing_response) = snapshot_listing_route(&["config.json", "model.bin"]);
    let config_head = format!("HEAD /owner/repo/resolve/{TEST_COMMIT}/config.json HTTP/1.1");
    let config_response = "HTTP/1.1 200 OK\r\nETag: \"config-etag\"\r\nContent-Length: 2\r\nConnection: close\r\n\r\n";
    let model_head = format!("HEAD /owner/repo/resolve/{TEST_COMMIT}/model.bin HTTP/1.1");
    let xet_redirect =
        sizeless_xet_redirect().replace("X-Xet-Hash:", "X-Linked-Size: 5\r\nX-Xet-Hash:");
    let (hub, server) = mock_hub(&[
        (&listing_request, &listing_response),
        (&config_head, config_response),
        (&model_head, &xet_redirect),
    ])
    .await;
    let dir = tempfile::tempdir().unwrap();
    let repo_folder = "models--owner--repo";
    let config_blob = cache::blob_path(dir.path(), repo_folder, "config-etag");
    std::fs::create_dir_all(config_blob.parent().unwrap()).unwrap();
    std::fs::write(&config_blob, b"{}").unwrap();
    let progress = Arc::new(PublishCachedModel {
        pointer: cache::snapshot_path(dir.path(), repo_folder, TEST_COMMIT, "model.bin"),
        completed: AtomicBool::new(false),
    });

    let client = fixture_client_builder(hub.endpoint())
        .cache_dir(dir.path())
        .build()
        .unwrap();
    client
        .model("owner", "repo")
        .snapshot_download()
        .revision(TEST_COMMIT)
        .progress(Arc::clone(&progress))
        .send()
        .await
        .unwrap();
    server.abort();
    assert!(progress.completed.load(Ordering::Relaxed));
}

#[tokio::test]
async fn snapshot_download_skips_existing_local_xet_file_without_linked_size() {
    let (listing_request, listing_response) = snapshot_listing_route(&["model.bin"]);
    let model_head = format!("HEAD /owner/repo/resolve/{TEST_COMMIT}/model.bin HTTP/1.1");
    let xet_redirect = sizeless_xet_redirect();
    let (client, server) = mock_hub(&[
        (&listing_request, &listing_response),
        (&model_head, &xet_redirect),
    ])
    .await;
    let dir = tempfile::tempdir().unwrap();
    std::fs::write(dir.path().join("model.bin"), b"local xet content").unwrap();
    let result = client
        .model("owner", "repo")
        .snapshot_download()
        .revision(TEST_COMMIT)
        .local_dir(dir.path())
        .send()
        .await;
    server.abort();
    assert!(result.is_ok(), "unexpected result: {result:?}");
    assert_eq!(result.unwrap(), dir.path());
    assert_eq!(
        std::fs::read(dir.path().join("model.bin")).unwrap(),
        b"local xet content"
    );
}

#[tokio::test]
async fn stream_downloads_plain_http_files() {
    let (client, server) = mock_hub(&[
        (
            "HEAD /owner/repo/resolve/main/config.json HTTP/1.1",
            "HTTP/1.1 200 OK\r\nContent-Length: 2\r\nConnection: close\r\n\r\n",
        ),
        (
            "GET /owner/repo/resolve/main/config.json HTTP/1.1",
            "HTTP/1.1 200 OK\r\nContent-Length: 2\r\nConnection: close\r\n\r\n{}",
        ),
    ])
    .await;
    let result = client
        .model("owner", "repo")
        .download_file_to_bytes()
        .filename("config.json")
        .send()
        .await;
    server.abort();
    assert_eq!(result.unwrap().as_ref(), b"{}");
}

#[tokio::test]
async fn stream_metadata_preserves_missing_file_errors() {
    let (client, server) = mock_hub(&[]).await;
    let result = client
        .model("owner", "repo")
        .resolve_xet_hash_and_size("main", "missing.bin")
        .await;
    server.abort();
    assert!(
        matches!(result, Err(HFError::EntryNotFound { repo_id, path, .. }) if repo_id == "owner/repo" && path == "missing.bin")
    );
}
