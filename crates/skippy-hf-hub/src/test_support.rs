//! Test-only helpers shared across unit test modules.

use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Duration;

use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader};
use tokio::net::{TcpListener, TcpStream};
use tokio::task::JoinHandle;

use crate::{HFClient, HFClientBuilder};

pub(crate) fn fixture_client_builder(endpoint: impl Into<String>) -> HFClientBuilder {
    HFClient::builder()
        .endpoint(endpoint)
        .client_builder(|| {
            reqwest::Client::builder()
                .no_proxy()
                .timeout(Duration::from_secs(5))
        })
        .token("test-token")
        .retry_max_attempts(0)
}

/// Read a complete HTTP request head. An early hangup is an incomplete request.
pub(crate) async fn read_request_head(socket: &mut TcpStream) -> Option<String> {
    let mut reader = BufReader::new(socket);
    let mut request = String::new();
    loop {
        let start = request.len();
        match reader.read_line(&mut request).await {
            Ok(0) | Err(_) => return None,
            Ok(_) if &request[start..] == "\r\n" => return Some(request),
            Ok(_) => {}
        }
    }
}

/// Loopback HTTP server matching exact request lines, plus an [`HFClient`] pointed at it.
///
/// Routes are `("<METHOD> <path> HTTP/1.1", "<raw response>")`; anything else gets a 404.
/// `{endpoint}` in a response expands to the server's base URL, so routes can redirect to
/// each other. Abort the returned handle when the test is done.
pub(crate) async fn mock_hub(routes: &[(&str, &str)]) -> (HFClient, JoinHandle<()>) {
    let (client, server, _) = counted_mock_hub(routes).await;
    (client, server)
}

pub(crate) async fn counted_mock_hub(
    routes: &[(&str, &str)],
) -> (HFClient, JoinHandle<()>, Arc<AtomicUsize>) {
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let endpoint = format!("http://{}", listener.local_addr().unwrap());
    let routes: Vec<_> = routes
        .iter()
        .map(|(request, response)| {
            (
                request.to_string(),
                response.replace("{endpoint}", &endpoint),
            )
        })
        .collect();
    let requests = Arc::new(AtomicUsize::new(0));
    let server_requests = Arc::clone(&requests);
    let server = tokio::spawn(async move {
        loop {
            let (mut socket, _) = listener.accept().await.unwrap();
            let Some(request) = read_request_head(&mut socket).await else {
                continue;
            };
            server_requests.fetch_add(1, Ordering::Relaxed);
            let Some(request_line) = request.lines().next() else {
                continue;
            };
            let response = routes
                .iter()
                .find(|(expected, _)| request_line == expected)
                .map(|(_, response)| response.as_str())
                .unwrap_or(
                    "HTTP/1.1 404 Not Found\r\nContent-Length: 0\r\nConnection: close\r\n\r\n",
                );
            let _ = socket.write_all(response.as_bytes()).await;
        }
    });
    let client = fixture_client_builder(endpoint).build().unwrap();
    (client, server, requests)
}
