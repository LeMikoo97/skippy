//! Xet component: crate-internal token fetching and all transfer plumbing
//! (session management, upload/download groups, progress pollers) used by
//! repositories and buckets for high-performance Xet transfers.
//!
//! On `wasm32-unknown-unknown`, progress polling is omitted — no in-flight
//! progress events. See per-item `#[cfg]` attributes.

#[cfg(not(target_family = "wasm"))]
use std::{
    io::Write,
    path::PathBuf,
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
    },
};

#[cfg(not(target_family = "wasm"))]
use futures::StreamExt;
use serde::Deserialize;
#[cfg(test)]
use xet::error::XetError;
use xet::xet_session::XetFileInfo;
#[cfg(not(target_family = "wasm"))]
use xet::xet_session::{XetFileDownload, XetFileDownloadGroup};

use crate::client::HFClient;
use crate::error::{HFError, HFResult, XetOperation};
use crate::repository::{HFRepository, RepoType};
use crate::retry;
#[cfg(not(target_family = "wasm"))]
use crate::{
    cache::storage as cache,
    progress::{DownloadEvent, EmitEvent, FileProgress, FileStatus, Progress},
};

#[cfg(not(target_family = "wasm"))]
mod native_upload;
#[cfg(not(target_family = "wasm"))]
use native_upload::xet_upload_inner;

#[cfg(not(target_family = "wasm"))]
fn emit_xet_file_progress(
    progress: &Option<Progress>,
    filename: &str,
    bytes_completed: u64,
    total_bytes: u64,
    status: FileStatus,
) {
    progress.emit(DownloadEvent::Progress {
        files: vec![FileProgress {
            filename: filename.to_string(),
            bytes_completed,
            total_bytes,
            status,
        }],
    });
}

#[cfg(not(target_family = "wasm"))]
fn emit_xet_file_complete(progress: &Option<Progress>, filename: &str, file_size: u64) {
    emit_xet_file_progress(
        progress,
        filename,
        file_size,
        file_size,
        FileStatus::Complete,
    );
}

#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase")]
struct XetTokenResponse {
    access_token: String,
    exp: u64,
    cas_url: String,
}

#[derive(Default)]
pub(crate) struct XetState {
    pub(crate) session: Option<xet::xet_session::XetSession>,
    pub(crate) generation: u64,
}

pub(crate) struct XetConnectionInfo {
    pub(crate) endpoint: String,
    pub(crate) access_token: String,
    pub(crate) expiration_unix_epoch: u64,
}

async fn fetch_xet_connection_info(
    client: &HFClient,
    token_url: &str,
    not_found_id: Option<&str>,
    not_found_ctx: crate::error::NotFoundContext,
) -> HFResult<XetConnectionInfo> {
    let headers = client.auth_headers();
    let response = retry::retry(client.retry_config(), || {
        client
            .http_client()
            .get(token_url)
            .headers(headers.clone())
            .send()
    })
    .await?;

    let response = client
        .check_response(response, not_found_id, not_found_ctx)
        .await?;

    let token_resp: XetTokenResponse = response.json().await?;
    Ok(XetConnectionInfo {
        endpoint: token_resp.cas_url,
        access_token: token_resp.access_token,
        expiration_unix_epoch: token_resp.exp,
    })
}

fn repo_xet_token_url(
    client: &HFClient,
    token_type: &str,
    repo_id: &str,
    api_segment: &str,
    revision: &str,
) -> String {
    format!(
        "{}/api/{}/{}/xet-{}-token/{}",
        client.endpoint(),
        api_segment,
        repo_id,
        token_type,
        crate::client::encode_ref(revision)
    )
}

pub(crate) fn bucket_xet_token_url(client: &HFClient, token_type: &str, bucket_id: &str) -> String {
    format!(
        "{}/api/buckets/{}/xet-{}-token",
        client.endpoint(),
        bucket_id,
        token_type
    )
}

/// Returns `true` if the error indicates the XetSession is permanently
/// poisoned and must be replaced before retrying.
#[cfg(test)]
fn is_session_poisoned(err: &XetError) -> bool {
    matches!(
        err,
        XetError::UserCancelled(_)
            | XetError::AlreadyCompleted
            | XetError::PreviousTaskError(_)
            | XetError::KeyboardInterrupt
    )
}

#[cfg(not(target_family = "wasm"))]
pub(crate) struct TrackedDownload {
    pub handle: XetFileDownload,
    pub filename: String,
    pub file_size: u64,
    pub complete_emitted: AtomicBool,
}

#[cfg(not(target_family = "wasm"))]
fn emit_remaining_completes(progress: &Option<Progress>, tracked: &[TrackedDownload]) {
    let files: Vec<FileProgress> = tracked
        .iter()
        .filter(|t| !t.complete_emitted.swap(true, Ordering::Relaxed))
        .map(|t| FileProgress {
            filename: t.filename.clone(),
            bytes_completed: t.file_size,
            total_bytes: t.file_size,
            status: FileStatus::Complete,
        })
        .collect();
    if !files.is_empty() {
        progress.emit(DownloadEvent::Progress { files });
    }
}

/// Owns a spawned task's [`JoinHandle`](tokio::task::JoinHandle) and aborts it on drop.
///
/// Used to tie a detached poller task's lifetime to a local variable: if the enclosing future
/// (e.g. a download or upload call) is dropped, aborted, or returns early before it explicitly
/// tears the poller down, this guard's `Drop` still runs and cancels the task, so the poller
/// cannot outlive the transfer it reports on.
///
/// Holds `None` when no task was spawned (no progress handler), so callers can tear the poller
/// down unconditionally with [`AbortOnDrop::abort`].
#[cfg(not(target_family = "wasm"))]
struct AbortOnDrop(Option<tokio::task::JoinHandle<()>>);

#[cfg(not(target_family = "wasm"))]
impl AbortOnDrop {
    /// Aborts the task now, instead of waiting for the guard to go out of scope.
    fn abort(self) {
        drop(self);
    }
}

#[cfg(not(target_family = "wasm"))]
impl Drop for AbortOnDrop {
    fn drop(&mut self) {
        if let Some(handle) = &self.0 {
            handle.abort();
        }
    }
}

#[cfg(not(target_family = "wasm"))]
fn spawn_download_progress_poller(
    progress: &Option<Progress>,
    group: &xet::xet_session::XetFileDownloadGroup,
    tracked: Arc<Vec<TrackedDownload>>,
) -> AbortOnDrop {
    let Some(handler) = progress.as_ref().cloned() else {
        return AbortOnDrop(None);
    };
    let group = group.clone();
    AbortOnDrop(Some(tokio::spawn(async move {
        loop {
            tokio::time::sleep(std::time::Duration::from_millis(100)).await;

            let report = group.progress();
            handler.emit(DownloadEvent::AggregateProgress {
                bytes_completed: report.total_bytes_completed,
                total_bytes: report.total_bytes,
                bytes_per_sec: report.total_bytes_completion_rate,
            });

            let mut files = Vec::new();

            for t in tracked.iter() {
                if t.complete_emitted.load(Ordering::Relaxed) {
                    continue;
                }
                if t.handle.result().is_some() {
                    if !t.complete_emitted.swap(true, Ordering::Relaxed) {
                        files.push(FileProgress {
                            filename: t.filename.clone(),
                            bytes_completed: t.file_size,
                            total_bytes: t.file_size,
                            status: FileStatus::Complete,
                        });
                    }
                    continue;
                }
                if let Some(item) = t.handle.progress() {
                    let total = item.total_bytes.max(t.file_size);
                    if item.bytes_completed >= total && total > 0 {
                        if !t.complete_emitted.swap(true, Ordering::Relaxed) {
                            files.push(FileProgress {
                                filename: t.filename.clone(),
                                bytes_completed: total,
                                total_bytes: total,
                                status: FileStatus::Complete,
                            });
                        }
                    } else {
                        let status = if item.bytes_completed > 0 {
                            FileStatus::InProgress
                        } else {
                            FileStatus::Started
                        };
                        files.push(FileProgress {
                            filename: t.filename.clone(),
                            bytes_completed: item.bytes_completed,
                            total_bytes: total,
                            status,
                        });
                    }
                }
            }

            if !files.is_empty() {
                handler.emit(DownloadEvent::Progress { files });
            }
        }
    })))
}

#[cfg(not(target_family = "wasm"))]
pub(crate) struct XetBatchFile {
    pub hash: String,
    pub file_size: u64,
    pub path: PathBuf,
    pub filename: String,
}

/// Wasm counterpart of the native upload flow: no filesystem sources
/// and no progress tracking, but the same cached `XetSession` on `HFClient`.
#[cfg(target_family = "wasm")]
async fn xet_upload_inner(
    hf_client: &HFClient,
    files: &[(String, crate::repository::AddSource)],
    token_url: String,
    owner_id: &str,
    not_found_ctx: crate::error::NotFoundContext,
    owner_kind: &'static str,
    _progress: &Option<crate::progress::Progress>,
) -> HFResult<Vec<XetFileInfo>> {
    use xet::xet_session::Sha256Policy;

    tracing::info!(
        owner_kind,
        owner = owner_id,
        "fetching xet write token (wasm)"
    );
    let conn =
        fetch_xet_connection_info(hf_client, &token_url, Some(owner_id), not_found_ctx).await?;
    tracing::info!(
        endpoint = conn.endpoint.as_str(),
        "xet write token obtained, building session (wasm)"
    );

    tracing::info!("building xet upload commit (wasm)");
    let (session, generation) = hf_client.xet_session()?;
    let commit = match session.new_upload_commit() {
        Ok(b) => b,
        Err(e) => {
            hf_client.replace_xet_session(generation, &e);
            hf_client
                .xet_session()?
                .0
                .new_upload_commit()
                .map_err(|e| HFError::xet(XetOperation::Upload, e))?
        }
    }
    .with_endpoint(conn.endpoint.clone())
    .with_token_info(conn.access_token.clone(), conn.expiration_unix_epoch)
    .with_token_refresh_url(token_url, hf_client.auth_headers())
    .build()
    .await
    .map_err(|e| HFError::xet(XetOperation::Upload, e))?;

    tracing::info!("xet upload commit built, streaming file uploads (wasm)");

    // Use `upload_stream` instead of `upload_bytes` so xet's per-write path
    // is `add_data_from_bytes(Bytes)`, which slices through to the chunker
    // without `Bytes::copy_from_slice`. For `AddSource::Stream`, this also
    // means we only ever hold a single chunk in wasm linear memory at a
    // time — the source itself never has to be materialized in full.
    let mut xet_file_infos = Vec::with_capacity(files.len());

    for (target_path, source) in files {
        tracing::info!(path = target_path.as_str(), "streaming xet upload (wasm)");
        let stream_handle = commit
            .upload_stream(Some(target_path.clone()), Sha256Policy::Compute)
            .await
            .map_err(|e| HFError::xet(XetOperation::Upload, e))?;

        match source {
            crate::repository::AddSource::Bytes(bytes) => {
                stream_handle
                    .write(bytes.clone())
                    .await
                    .map_err(|e| HFError::xet(XetOperation::Upload, e))?;
            }
            crate::repository::AddSource::Stream(s) => {
                let mut byte_stream = s.open();
                while let Some(chunk) = futures::StreamExt::next(&mut byte_stream).await {
                    let chunk = chunk?;
                    stream_handle
                        .write(chunk)
                        .await
                        .map_err(|e| HFError::xet(XetOperation::Upload, e))?;
                }
            }
        }

        let metadata = stream_handle
            .finish()
            .await
            .map_err(|e| HFError::xet(XetOperation::Upload, e))?;
        xet_file_infos.push(metadata.xet_info.clone());
    }

    tracing::info!(file_count = files.len(), "committing xet uploads (wasm)");
    commit
        .commit()
        .await
        .map_err(|e| HFError::xet(XetOperation::Upload, e))?;
    tracing::info!("xet upload commit complete (wasm)");

    Ok(xet_file_infos)
}

#[cfg(not(target_family = "wasm"))]
pub(crate) struct XetFileTarget<'a> {
    pub(crate) filename: &'a str,
    pub(crate) file_hash: &'a str,
    pub(crate) file_size: u64,
    pub(crate) path: &'a std::path::Path,
    pub(crate) force_download: bool,
}

#[cfg(not(target_family = "wasm"))]
struct XetResumeFile<'a> {
    revision: &'a str,
    file_hash: &'a str,
    file_size: u64,
    path: &'a std::path::Path,
    filename: &'a str,
    offset: u64,
}

#[cfg(not(target_family = "wasm"))]
impl<T: RepoType> HFRepository<T> {
    pub(crate) async fn xet_download_to_path(
        &self,
        revision: &str,
        file: XetFileTarget<'_>,
        progress: &Option<Progress>,
    ) -> HFResult<()> {
        let repo_path = self.repo_path();
        let api_segment = self.repo_type.plural();
        let token_url =
            repo_xet_token_url(&self.hf_client, "read", &repo_path, api_segment, revision);
        let conn = fetch_xet_connection_info(
            &self.hf_client,
            &token_url,
            Some(&repo_path),
            crate::error::NotFoundContext::Repo,
        )
        .await?;

        if let Some(parent) = file.path.parent() {
            std::fs::create_dir_all(parent)?;
        }

        let incomplete_path = cache::incomplete_path(file.path);
        match cache::partial_download_state(&incomplete_path, file.file_size, file.force_download)?
        {
            cache::PartialDownloadState::Complete => {
                std::fs::rename(&incomplete_path, file.path)?;
                emit_xet_file_complete(progress, file.filename, file.file_size);
                return Ok(());
            }
            cache::PartialDownloadState::Resume(offset) => {
                self.resume_xet_file_to_path(
                    XetResumeFile {
                        revision,
                        file_hash: file.file_hash,
                        file_size: file.file_size,
                        path: &incomplete_path,
                        filename: file.filename,
                        offset,
                    },
                    progress,
                )
                .await?;
                std::fs::rename(&incomplete_path, file.path)?;
                emit_xet_file_complete(progress, file.filename, file.file_size);
                return Ok(());
            }
            cache::PartialDownloadState::Restart => {}
        }

        let (session, generation) = self.hf_client.xet_session()?;
        let group = match session.new_file_download_group() {
            Ok(b) => b,
            Err(e) => {
                self.hf_client.replace_xet_session(generation, &e);
                self.hf_client
                    .xet_session()?
                    .0
                    .new_file_download_group()
                    .map_err(|e| HFError::xet(XetOperation::Download, e))?
            }
        }
        .with_endpoint(conn.endpoint.clone())
        .with_token_info(conn.access_token.clone(), conn.expiration_unix_epoch)
        .with_token_refresh_url(token_url, self.hf_client.auth_headers())
        .build()
        .await
        .map_err(|e| HFError::xet(XetOperation::Download, e))?;

        let file_info = XetFileInfo::new(file.file_hash.to_string(), file.file_size);

        let handle = group
            .download_file_to_path(file_info, incomplete_path.clone())
            .await
            .map_err(|e| HFError::xet(XetOperation::Download, e))?;

        let tracked = Arc::new(vec![TrackedDownload {
            handle,
            filename: file.filename.to_string(),
            file_size: file.file_size,
            complete_emitted: AtomicBool::new(false),
        }]);
        let poll_handle = spawn_download_progress_poller(progress, &group, Arc::clone(&tracked));

        let result = group.finish().await;
        poll_handle.abort();
        result.map_err(|e| HFError::xet(XetOperation::Download, e))?;
        emit_remaining_completes(progress, &tracked);

        std::fs::rename(&incomplete_path, file.path)?;
        Ok(())
    }

    pub(crate) async fn xet_download_batch(
        &self,
        revision: &str,
        files: &[XetBatchFile],
        force_download: bool,
        progress: &Option<Progress>,
    ) -> HFResult<()> {
        if files.is_empty() {
            return Ok(());
        }

        let repo_path = self.repo_path();
        let api_segment = self.repo_type.plural();
        let token_url =
            repo_xet_token_url(&self.hf_client, "read", &repo_path, api_segment, revision);
        let conn = fetch_xet_connection_info(
            &self.hf_client,
            &token_url,
            Some(&repo_path),
            crate::error::NotFoundContext::Repo,
        )
        .await?;

        let group = build_xet_download_group(
            &self.hf_client,
            conn,
            token_url,
            XetOperation::BatchDownload,
        )
        .await?;

        let mut tracked_vec = Vec::with_capacity(files.len());
        let mut incomplete_paths = Vec::with_capacity(files.len());
        for file in files {
            if let Some(parent) = file.path.parent() {
                std::fs::create_dir_all(parent)?;
            }

            let incomplete = cache::incomplete_path(&file.path);

            match cache::partial_download_state(&incomplete, file.file_size, force_download)? {
                cache::PartialDownloadState::Complete => {
                    std::fs::rename(&incomplete, &file.path)?;
                    emit_xet_file_complete(progress, &file.filename, file.file_size);
                    continue;
                }
                cache::PartialDownloadState::Resume(offset) => {
                    self.resume_xet_file_to_path(
                        XetResumeFile {
                            revision,
                            file_hash: &file.hash,
                            file_size: file.file_size,
                            path: &incomplete,
                            filename: &file.filename,
                            offset,
                        },
                        progress,
                    )
                    .await?;
                    std::fs::rename(&incomplete, &file.path)?;
                    emit_xet_file_complete(progress, &file.filename, file.file_size);
                    continue;
                }
                cache::PartialDownloadState::Restart => {}
            }

            let file_info = XetFileInfo::new(file.hash.clone(), file.file_size);

            let handle = group
                .download_file_to_path(file_info, incomplete.clone())
                .await
                .map_err(|e| HFError::xet(XetOperation::BatchDownload, e))?;

            tracked_vec.push(TrackedDownload {
                handle,
                filename: file.filename.clone(),
                file_size: file.file_size,
                complete_emitted: AtomicBool::new(false),
            });
            incomplete_paths.push((incomplete, file.path.clone()));
        }

        let tracked = Arc::new(tracked_vec);
        if tracked.is_empty() {
            return Ok(());
        }
        let poll_handle = spawn_download_progress_poller(progress, &group, Arc::clone(&tracked));

        let result = group.finish().await;
        poll_handle.abort();
        result.map_err(|e| HFError::xet(XetOperation::BatchDownload, e))?;
        emit_remaining_completes(progress, &tracked);

        for (incomplete, final_path) in &incomplete_paths {
            std::fs::rename(incomplete, final_path)?;
        }

        Ok(())
    }

    async fn resume_xet_file_to_path(
        &self,
        file: XetResumeFile<'_>,
        progress: &Option<Progress>,
    ) -> HFResult<()> {
        let stream = self
            .xet_download_stream(
                file.revision,
                file.file_hash,
                file.file_size,
                Some(file.offset..file.file_size),
            )
            .await?;
        append_xet_resume_stream_to_path(
            stream,
            file.path,
            file.filename,
            file.offset,
            file.file_size,
            progress,
        )
        .await
    }
}

impl<T: RepoType> HFRepository<T> {
    /// Upload files using the xet protocol.
    /// Fetches a write token and uses xet-session's UploadCommit.
    /// Returns the XetFileInfo (hash + size) for each uploaded file.
    pub(crate) async fn xet_upload(
        &self,
        files: &[(String, crate::repository::AddSource)],
        revision: &str,
        create_pr: bool,
        progress: &Option<crate::progress::Progress>,
    ) -> HFResult<Vec<XetFileInfo>> {
        let repo_path = self.repo_path();
        // with create_pr=1, the Hub resolves the destination to a new refs/pr/N ref.
        let token_revision = if create_pr { "None" } else { revision };
        let mut token_url = repo_xet_token_url(
            &self.hf_client,
            "write",
            &repo_path,
            self.repo_type.plural(),
            token_revision,
        );
        if create_pr {
            token_url.push_str("?create_pr=1");
        }
        xet_upload_inner(
            &self.hf_client,
            files,
            token_url,
            &repo_path,
            crate::error::NotFoundContext::Repo,
            "repo",
            progress,
        )
        .await
    }
}

impl crate::buckets::HFBucket {
    pub(crate) async fn xet_upload(
        &self,
        files: &[(String, crate::repository::AddSource)],
        progress: &Option<crate::progress::Progress>,
    ) -> HFResult<Vec<XetFileInfo>> {
        let bucket_id = self.bucket_id();
        let token_url = bucket_xet_token_url(&self.hf_client, "write", &bucket_id);
        xet_upload_inner(
            &self.hf_client,
            files,
            token_url,
            &bucket_id,
            crate::error::NotFoundContext::Bucket,
            "bucket",
            progress,
        )
        .await
    }
}

#[cfg(not(target_family = "wasm"))]
impl crate::buckets::HFBucket {
    pub(crate) async fn xet_download_batch(
        &self,
        files: &[XetBatchFile],
        progress: &Option<Progress>,
    ) -> HFResult<()> {
        if files.is_empty() {
            return Ok(());
        }

        let group = self.build_bucket_download_group(files.len()).await?;

        let mut tracked_vec = Vec::with_capacity(files.len());
        let mut incomplete_paths = Vec::with_capacity(files.len());
        for file in files {
            if let Some(parent) = file.path.parent() {
                std::fs::create_dir_all(parent)?;
            }

            let incomplete = PathBuf::from(format!("{}.incomplete", file.path.display()));

            let file_info = XetFileInfo::new(file.hash.clone(), file.file_size);

            let handle = group
                .download_file_to_path(file_info, incomplete.clone())
                .await
                .map_err(|e| HFError::xet(XetOperation::BucketBatchDownload, e))?;

            tracked_vec.push(TrackedDownload {
                handle,
                filename: file.filename.clone(),
                file_size: file.file_size,
                complete_emitted: AtomicBool::new(false),
            });
            incomplete_paths.push((incomplete, file.path.clone()));
        }

        let tracked = Arc::new(tracked_vec);
        let poll_handle = spawn_download_progress_poller(progress, &group, Arc::clone(&tracked));

        let result = group.finish().await;
        poll_handle.abort();
        result.map_err(|e| HFError::xet(XetOperation::BucketBatchDownload, e))?;
        emit_remaining_completes(progress, &tracked);

        for (incomplete, final_path) in &incomplete_paths {
            std::fs::rename(incomplete, final_path)?;
        }

        Ok(())
    }

    async fn build_bucket_download_group(
        &self,
        file_count: usize,
    ) -> HFResult<XetFileDownloadGroup> {
        let bucket_id = self.bucket_id();
        tracing::info!(
            bucket = bucket_id.as_str(),
            file_count,
            "fetching xet read token"
        );
        let token_url = bucket_xet_token_url(&self.hf_client, "read", &bucket_id);
        let conn = fetch_xet_connection_info(
            &self.hf_client,
            &token_url,
            Some(&bucket_id),
            crate::error::NotFoundContext::Bucket,
        )
        .await?;
        tracing::info!(
            endpoint = conn.endpoint.as_str(),
            "xet download session ready, queuing files"
        );

        build_xet_download_group(
            &self.hf_client,
            conn,
            token_url,
            XetOperation::BucketBatchDownload,
        )
        .await
    }
}

#[cfg(not(target_family = "wasm"))]
async fn build_xet_download_group(
    hf_client: &HFClient,
    conn: XetConnectionInfo,
    token_url: String,
    operation: XetOperation,
) -> HFResult<XetFileDownloadGroup> {
    let (session, generation) = hf_client.xet_session()?;
    match session.new_file_download_group() {
        Ok(b) => b,
        Err(e) => {
            hf_client.replace_xet_session(generation, &e);
            hf_client
                .xet_session()?
                .0
                .new_file_download_group()
                .map_err(|e| HFError::xet(operation, e))?
        }
    }
    .with_endpoint(conn.endpoint.clone())
    .with_token_info(conn.access_token.clone(), conn.expiration_unix_epoch)
    .with_token_refresh_url(token_url, hf_client.auth_headers())
    .build()
    .await
    .map_err(|e| HFError::xet(operation, e))
}

impl crate::buckets::HFBucket {
    /// Download a single bucket file via xet and return a byte stream.
    ///
    /// Wasm-compatible parallel of [`HFRepository::xet_download_stream`]. Uses the bucket's
    /// xet read-token endpoint instead of the repo one, and operates without a revision since
    /// buckets are revisionless.
    pub(crate) async fn xet_download_stream(
        &self,
        file_hash: &str,
        file_size: u64,
    ) -> HFResult<impl futures::Stream<Item = HFResult<bytes::Bytes>> + use<>> {
        let bucket_id = self.bucket_id();
        let token_url = bucket_xet_token_url(&self.hf_client, "read", &bucket_id);
        let conn = fetch_xet_connection_info(
            &self.hf_client,
            &token_url,
            Some(&bucket_id),
            crate::error::NotFoundContext::Bucket,
        )
        .await?;

        let group = self
            .new_download_stream_group_builder()?
            .with_endpoint(conn.endpoint.clone())
            .with_token_info(conn.access_token.clone(), conn.expiration_unix_epoch)
            .with_token_refresh_url(token_url, self.hf_client.auth_headers())
            .build()
            .await
            .map_err(|e| HFError::xet(XetOperation::StreamDownload, e))?;

        let file_info = XetFileInfo::new(file_hash.to_string(), file_size);

        let mut stream = group
            .download_stream(file_info, None)
            .await
            .map_err(|e| HFError::xet(XetOperation::StreamDownload, e))?;

        stream.start();

        Ok(futures::stream::unfold(stream, |mut stream| async move {
            match stream.next().await {
                Ok(Some(bytes)) => Some((Ok(bytes), stream)),
                Ok(None) => None,
                Err(e) => Some((Err(HFError::xet(XetOperation::StreamDownload, e)), stream)),
            }
        }))
    }

    fn new_download_stream_group_builder(
        &self,
    ) -> HFResult<xet::xet_session::XetDownloadStreamGroupBuilder> {
        let (session, generation) = self.hf_client.xet_session()?;
        match session.new_download_stream_group() {
            Ok(b) => Ok(b),
            Err(e) => {
                self.hf_client.replace_xet_session(generation, &e);
                self.hf_client
                    .xet_session()?
                    .0
                    .new_download_stream_group()
                    .map_err(|e| HFError::xet(XetOperation::StreamDownload, e))
            }
        }
    }
}

impl<T: RepoType> HFRepository<T> {
    /// Download a file (or byte range) via xet and return a byte stream.
    ///
    /// Uses `XetDownloadStreamGroup` which supports `Option<Range<u64>>` for partial downloads.
    pub(crate) async fn xet_download_stream(
        &self,
        revision: &str,
        file_hash: &str,
        file_size: u64,
        range: Option<std::ops::Range<u64>>,
    ) -> HFResult<impl futures::Stream<Item = HFResult<bytes::Bytes>> + use<T>> {
        let repo_path = self.repo_path();
        let api_segment = self.repo_type.plural();
        let token_url =
            repo_xet_token_url(&self.hf_client, "read", &repo_path, api_segment, revision);
        let conn = fetch_xet_connection_info(
            &self.hf_client,
            &token_url,
            Some(&repo_path),
            crate::error::NotFoundContext::Repo,
        )
        .await?;

        let group = self
            .new_download_stream_group_builder()?
            .with_endpoint(conn.endpoint.clone())
            .with_token_info(conn.access_token.clone(), conn.expiration_unix_epoch)
            .with_token_refresh_url(token_url, self.hf_client.auth_headers())
            .build()
            .await
            .map_err(|e| HFError::xet(XetOperation::StreamDownload, e))?;

        let file_info = XetFileInfo::new(file_hash.to_string(), file_size);

        let mut stream = group
            .download_stream(file_info, range)
            .await
            .map_err(|e| HFError::xet(XetOperation::StreamDownload, e))?;

        stream.start();

        Ok(futures::stream::unfold(stream, |mut stream| async move {
            match stream.next().await {
                Ok(Some(bytes)) => Some((Ok(bytes), stream)),
                Ok(None) => None,
                Err(e) => Some((Err(HFError::xet(XetOperation::StreamDownload, e)), stream)),
            }
        }))
    }

    /// Obtain a stream-download group builder from the cached `XetSession`,
    /// replacing the session on poison.
    fn new_download_stream_group_builder(
        &self,
    ) -> HFResult<xet::xet_session::XetDownloadStreamGroupBuilder> {
        let (session, generation) = self.hf_client.xet_session()?;
        match session.new_download_stream_group() {
            Ok(b) => Ok(b),
            Err(e) => {
                self.hf_client.replace_xet_session(generation, &e);
                self.hf_client
                    .xet_session()?
                    .0
                    .new_download_stream_group()
                    .map_err(|e| HFError::xet(XetOperation::StreamDownload, e))
            }
        }
    }
}

#[cfg(not(target_family = "wasm"))]
async fn append_xet_resume_stream_to_path<S>(
    stream: S,
    path: &std::path::Path,
    filename: &str,
    offset: u64,
    file_size: u64,
    progress: &Option<Progress>,
) -> HFResult<()>
where
    S: futures::Stream<Item = HFResult<bytes::Bytes>>,
{
    let mut stream = Box::pin(stream);
    let mut output = std::fs::OpenOptions::new()
        .append(true)
        .create(true)
        .open(path)?;
    let mut completed = offset;
    emit_xet_file_progress(
        progress,
        filename,
        completed,
        file_size,
        FileStatus::Started,
    );
    while let Some(chunk) = stream.next().await {
        let chunk = chunk?;
        output.write_all(&chunk)?;
        completed += chunk.len() as u64;
        emit_xet_file_progress(
            progress,
            filename,
            completed,
            file_size,
            FileStatus::InProgress,
        );
    }
    output.flush()?;
    if completed != file_size {
        return Err(HFError::Other(format!(
            "downloaded {} bytes but expected {} bytes for {}",
            completed, file_size, filename
        )));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use xet::error::XetError;

    use super::*;

    #[test]
    fn test_session_poisoned_positive() {
        assert!(is_session_poisoned(&XetError::UserCancelled("test".into())));
        assert!(is_session_poisoned(&XetError::AlreadyCompleted));
        assert!(is_session_poisoned(&XetError::PreviousTaskError(
            "err".into()
        )));
        assert!(is_session_poisoned(&XetError::KeyboardInterrupt));
    }

    #[test]
    fn test_session_poisoned_negative() {
        let non_poisoned = [
            XetError::Network("timeout".into()),
            XetError::Authentication("bad token".into()),
            XetError::Io("disk full".into()),
            XetError::Internal("bug".into()),
            XetError::Timeout("slow".into()),
            XetError::NotFound("missing".into()),
            XetError::DataIntegrity("corrupt".into()),
            XetError::Configuration("bad config".into()),
            XetError::Cancelled("cancelled".into()),
            XetError::WrongRuntimeMode("wrong mode".into()),
            XetError::TaskError("task failed".into()),
        ];
        for err in &non_poisoned {
            assert!(
                !is_session_poisoned(err),
                "{err:?} should NOT be classified as poisoned"
            );
        }
    }

    #[test]
    fn test_xet_error_message_preserved_in_hferror() {
        let xet_err = XetError::Network("connection reset by peer".into());
        let hf_err = HFError::xet(XetOperation::Download, xet_err);
        let msg = hf_err.to_string();
        assert!(msg.contains("Xet download failed"), "missing prefix: {msg}");
        assert!(
            msg.contains("connection reset by peer"),
            "missing original message: {msg}"
        );

        // Variant + operation are observable to callers without parsing the message.
        match hf_err {
            HFError::Xet { operation, .. } => assert_eq!(operation, XetOperation::Download),
            other => panic!("expected HFError::Xet, got {other:?}"),
        }
    }

    /// Spawns a task that never finishes on its own, guarded so that tearing its future down
    /// closes the returned channel.
    #[cfg(not(target_family = "wasm"))]
    fn spawn_never_ending_task() -> (AbortOnDrop, tokio::sync::oneshot::Receiver<()>) {
        let (tx, rx) = tokio::sync::oneshot::channel::<()>();
        let handle = tokio::spawn(async move {
            let _tx = tx; // dropped only when this task's future is torn down.
            loop {
                tokio::time::sleep(std::time::Duration::from_secs(3600)).await;
            }
        });
        (AbortOnDrop(Some(handle)), rx)
    }

    /// Tearing down the task's future drops the sender, closing the channel; `rx` resolves (with a
    /// `RecvError`, since nothing was ever sent) as soon as that happens. If the guard failed to
    /// abort the task, this would hang until the timeout fires instead.
    #[cfg(not(target_family = "wasm"))]
    async fn assert_task_torn_down(rx: tokio::sync::oneshot::Receiver<()>) {
        let _ = tokio::time::timeout(std::time::Duration::from_secs(2), rx)
            .await
            .expect("task should have been aborted shortly after the guard was torn down");
    }

    #[cfg(not(target_family = "wasm"))]
    #[tokio::test]
    async fn test_abort_on_drop_aborts_task_when_dropped() {
        let (guard, rx) = spawn_never_ending_task();
        drop(guard);
        assert_task_torn_down(rx).await;
    }

    #[cfg(not(target_family = "wasm"))]
    #[tokio::test]
    async fn test_abort_on_drop_aborts_task_on_explicit_abort() {
        let (guard, rx) = spawn_never_ending_task();
        guard.abort();
        assert_task_torn_down(rx).await;
    }

    #[cfg(not(target_family = "wasm"))]
    #[tokio::test]
    async fn test_abort_on_drop_without_task_is_inert() {
        AbortOnDrop(None).abort();
    }
}

#[cfg(all(test, not(target_family = "wasm")))]
mod resume_tests {
    use super::append_xet_resume_stream_to_path;
    use bytes::Bytes;
    #[tokio::test]
    async fn xet_resume_stream_appends_remaining_bytes() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("model.gguf.incomplete");
        std::fs::write(&path, b"abc").unwrap();
        let chunks =
            futures::stream::iter([Ok(Bytes::from_static(b"de")), Ok(Bytes::from_static(b"f"))]);

        append_xet_resume_stream_to_path(chunks, &path, "model.gguf", 3, 6, &None)
            .await
            .unwrap();

        assert_eq!(std::fs::read(&path).unwrap(), b"abcdef");
    }

    #[tokio::test]
    async fn xet_resume_stream_rejects_short_download() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("model.gguf.incomplete");
        std::fs::write(&path, b"abc").unwrap();
        let chunks = futures::stream::iter([Ok(Bytes::from_static(b"de"))]);

        let err = append_xet_resume_stream_to_path(chunks, &path, "model.gguf", 3, 6, &None)
            .await
            .unwrap_err();

        assert!(
            err.to_string()
                .contains("downloaded 5 bytes but expected 6 bytes")
        );
    }
}
