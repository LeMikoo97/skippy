//! Queue uploads, drive streaming sources and report progress on native targets.

use std::{collections::HashMap, path::Path, sync::Arc};

use xet::xet_session::{
    Sha256Policy, XetCommitReport, XetFileInfo, XetFileMetadata, XetFileUpload, XetStreamUpload,
    XetUploadCommit,
};

use super::{AbortOnDrop, XetConnectionInfo, fetch_xet_connection_info};
use crate::{
    client::HFClient,
    error::{HFError, HFResult, XetOperation},
    progress::{EmitEvent, FileProgress, FileStatus, Progress, UploadEvent},
    repository::AddSource,
};

/// Per-file handle for the native xet upload loop. `File` and `Bytes`
/// dispatch into xet's queued upload pipeline and yield an
/// [`XetFileUpload`]; `Stream` dispatches into `upload_stream` and yields
/// an [`XetStreamUpload`], which the loop drives chunk-by-chunk from a
/// spawned task. Wrapping both in one enum lets the progress-polling
/// closure iterate a single homogeneous collection.
enum NativeAnyHandle {
    File(XetFileUpload),
    Stream(XetStreamUpload),
}

impl NativeAnyHandle {
    fn progress(&self) -> Option<xet::xet_session::ItemProgressReport> {
        match self {
            Self::File(h) => h.progress(),
            Self::Stream(h) => h.progress(),
        }
    }
}

/// Shared xet upload flow for both repositories and buckets.
///
/// Callers build the xet write-token URL with the appropriate variant
/// (repo + revision, or bucket id) and pass the corresponding `owner_id`
/// and `NotFoundContext`. `owner_kind` is used as a structured tracing
/// field value (`"repo"` or `"bucket"`).
///
pub(super) async fn xet_upload_inner(
    hf_client: &HFClient,
    files: &[(String, AddSource)],
    token_url: String,
    owner_id: &str,
    not_found_ctx: crate::error::NotFoundContext,
    owner_kind: &'static str,
    progress: &Option<Progress>,
) -> HFResult<Vec<XetFileInfo>> {
    let commit =
        prepare_upload_commit(hf_client, token_url, owner_id, not_found_ctx, owner_kind).await?;
    let QueuedUploads {
        keys,
        handles,
        target_paths,
        stream_tasks,
    } = queue_native_uploads(&commit, files).await?;

    tracing::info!(file_count = files.len(), "committing xet uploads");
    let shared_handles = Arc::new(handles);
    let shared_name_map = Arc::new(target_paths);
    let poll_handle =
        spawn_upload_progress_poller(progress, &commit, &shared_handles, &shared_name_map);
    // For streams, we need each `finish()` to land before `commit.commit()`
    // — otherwise the commit waits indefinitely on the in-flight cleaners.
    // For File/Bytes, the tasks are already queued in xet's runtime and run
    // concurrently with these awaits and with the polling closure above.
    let mut stream_xet_infos: HashMap<usize, XetFileInfo> =
        HashMap::with_capacity(stream_tasks.len());
    for (i, jh) in stream_tasks {
        let info = jh
            .await
            .map_err(|e| HFError::Other(format!("xet stream upload task panicked: {e}")))??;
        stream_xet_infos.insert(i, info);
    }

    let results = commit
        .commit()
        .await
        .map_err(|e| HFError::xet(XetOperation::Upload, e))?;
    poll_handle.abort();
    tracing::info!("xet upload commit complete");

    let final_files: Vec<FileProgress> = files
        .iter()
        .map(|(target_path, source)| {
            let size = match source {
                AddSource::Bytes(b) => b.len() as u64,
                AddSource::Stream(s) => s.size(),
                AddSource::File(p) => std::fs::metadata(p).map(|m| m.len()).unwrap_or(0),
            };
            FileProgress {
                filename: target_path.clone(),
                bytes_completed: size,
                total_bytes: size,
                status: FileStatus::Complete,
            }
        })
        .collect();

    progress.emit(UploadEvent::Progress {
        bytes_completed: results.progress.total_bytes_completed,
        total_bytes: results.progress.total_bytes,
        bytes_per_sec: results.progress.total_bytes_completion_rate,
        transfer_bytes_completed: results.progress.total_transfer_bytes_completed,
        transfer_bytes: results.progress.total_transfer_bytes,
        transfer_bytes_per_sec: results.progress.total_transfer_bytes_completion_rate,
        files: final_files,
    });
    collect_uploaded_files(&keys, &results, stream_xet_infos)
}

fn collect_uploaded_files(
    keys: &[TaskKey],
    results: &XetCommitReport,
    mut stream_xet_infos: HashMap<usize, XetFileInfo>,
) -> HFResult<Vec<XetFileInfo>> {
    let mut xet_file_infos = Vec::with_capacity(keys.len());
    for (i, key) in keys.iter().enumerate() {
        let info = match key {
            TaskKey::Id(task_id) => {
                let metadata: &XetFileMetadata = results.uploads.get(task_id).ok_or_else(|| {
                    HFError::Other("Missing xet upload result for task".to_string())
                })?;
                metadata.xet_info.clone()
            }
            TaskKey::Stream => stream_xet_infos.remove(&i).ok_or_else(|| {
                HFError::Other(format!("missing xet stream upload result for index {i}"))
            })?,
        };
        xet_file_infos.push(info);
    }

    Ok(xet_file_infos)
}

async fn prepare_upload_commit(
    hf_client: &HFClient,
    token_url: String,
    owner_id: &str,
    not_found_ctx: crate::error::NotFoundContext,
    owner_kind: &'static str,
) -> HFResult<XetUploadCommit> {
    let conn =
        upload_connection_info(hf_client, &token_url, owner_id, not_found_ctx, owner_kind).await?;

    tracing::info!("building xet upload commit");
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
    tracing::info!("xet upload commit built, queuing file uploads");
    Ok(commit)
}

async fn upload_connection_info(
    hf_client: &HFClient,
    token_url: &str,
    owner_id: &str,
    not_found_ctx: crate::error::NotFoundContext,
    owner_kind: &'static str,
) -> HFResult<XetConnectionInfo> {
    tracing::info!(owner_kind, owner = owner_id, "fetching xet write token");
    let conn =
        fetch_xet_connection_info(hf_client, token_url, Some(owner_id), not_found_ctx).await?;
    tracing::info!(
        endpoint = conn.endpoint.as_str(),
        "xet write token obtained, building session"
    );

    Ok(conn)
}

enum TaskKey {
    Id(xet::xet_session::UniqueId),
    Stream,
}

struct QueuedUploads {
    keys: Vec<TaskKey>,
    handles: Vec<NativeAnyHandle>,
    target_paths: HashMap<String, String>,
    stream_tasks: Vec<(usize, tokio::task::JoinHandle<HFResult<XetFileInfo>>)>,
}

/// Queue file/byte uploads in Xet and start the tasks that feed stream uploads.
/// Keys retain input order for the results; the stream tasks must finish before
/// the commit, while the file/byte uploads already run in Xet's task pipeline.
async fn queue_native_uploads(
    commit: &XetUploadCommit,
    files: &[(String, AddSource)],
) -> HFResult<QueuedUploads> {
    let mut keys: Vec<TaskKey> = Vec::with_capacity(files.len());
    let mut handles: Vec<NativeAnyHandle> = Vec::with_capacity(files.len());
    let mut item_name_to_target_path: HashMap<String, String> = HashMap::with_capacity(files.len());
    let mut stream_tasks: Vec<(usize, tokio::task::JoinHandle<HFResult<XetFileInfo>>)> = Vec::new();

    for (i, (target_path, source)) in files.iter().enumerate() {
        tracing::info!(path = target_path.as_str(), "queuing xet upload");
        match source {
            AddSource::File(path) => {
                if let Some(item_name) = upload_path_progress_name(path) {
                    item_name_to_target_path.insert(item_name, target_path.clone());
                }
                let h = commit
                    .upload_from_path(path.clone(), Sha256Policy::Compute)
                    .await
                    .map_err(|e| HFError::xet(XetOperation::Upload, e))?;
                keys.push(TaskKey::Id(h.task_id()));
                handles.push(NativeAnyHandle::File(h));
            }
            AddSource::Bytes(bytes) => {
                item_name_to_target_path.insert(target_path.clone(), target_path.clone());
                // upload_bytes yields the per-file XetFileUpload handle needed by
                // the progress-polling loop below; its signature wants `Vec<u8>`,
                // so we pay a one-shot copy here.
                let h = commit
                    .upload_bytes(
                        bytes.to_vec(),
                        Sha256Policy::Compute,
                        Some(target_path.clone()),
                    )
                    .await
                    .map_err(|e| HFError::xet(XetOperation::Upload, e))?;
                keys.push(TaskKey::Id(h.task_id()));
                handles.push(NativeAnyHandle::File(h));
            }
            AddSource::Stream(s) => {
                item_name_to_target_path.insert(target_path.clone(), target_path.clone());
                // True streaming on native: drive `upload_stream` chunk by
                // chunk from a spawned task. Polling sees the file via the
                // cloned XetStreamUpload handle in `handles`; we await each
                // task's finish() before commit.commit() to avoid hanging.
                let stream_handle = commit
                    .upload_stream(Some(target_path.clone()), Sha256Policy::Compute)
                    .await
                    .map_err(|e| HFError::xet(XetOperation::Upload, e))?;
                let stream_handle_for_task = stream_handle.clone();
                let source_for_task = s.clone();
                stream_tasks.push((
                    i,
                    tokio::spawn(async move {
                        let mut byte_stream = source_for_task.open();
                        while let Some(chunk) = futures::StreamExt::next(&mut byte_stream).await {
                            stream_handle_for_task
                                .write(chunk?)
                                .await
                                .map_err(|e| HFError::xet(XetOperation::Upload, e))?;
                        }
                        let meta = stream_handle_for_task
                            .finish()
                            .await
                            .map_err(|e| HFError::xet(XetOperation::Upload, e))?;
                        Ok::<_, HFError>(meta.xet_info)
                    }),
                ));
                keys.push(TaskKey::Stream);
                handles.push(NativeAnyHandle::Stream(stream_handle));
            }
        }
    }
    Ok(QueuedUploads {
        keys,
        handles,
        target_paths: item_name_to_target_path,
        stream_tasks,
    })
}

fn upload_path_progress_name(path: &Path) -> Option<String> {
    // Xet uses the absolute path as the item name in ItemProgressReport.
    let absolute = std::path::absolute(path).ok()?;
    if let Some(name) = absolute.to_str() {
        Some(name.to_owned())
    } else {
        tracing::warn!(path = ?absolute, "non-UTF-8 path; per-file progress unavailable");
        None
    }
}

fn spawn_upload_progress_poller(
    progress: &Option<Progress>,
    commit: &XetUploadCommit,
    shared_handles: &Arc<Vec<NativeAnyHandle>>,
    shared_name_map: &Arc<HashMap<String, String>>,
) -> AbortOnDrop {
    AbortOnDrop(progress.as_ref().map(|handler| {
        let handler = handler.clone();
        let commit = commit.clone();
        let poll_handles = Arc::clone(shared_handles);
        let poll_name_map = Arc::clone(shared_name_map);
        tokio::spawn(async move {
            loop {
                tokio::time::sleep(std::time::Duration::from_millis(100)).await;
                let report = commit.progress();
                let file_progress: Vec<FileProgress> = poll_handles
                    .iter()
                    .filter_map(|h| {
                        let item = h.progress()?;
                        let target_path = poll_name_map.get(&item.item_name)?;
                        let status =
                            if item.bytes_completed >= item.total_bytes && item.total_bytes > 0 {
                                FileStatus::Complete
                            } else if item.bytes_completed > 0 {
                                FileStatus::InProgress
                            } else {
                                FileStatus::Started
                            };
                        Some(FileProgress {
                            filename: target_path.clone(),
                            bytes_completed: item.bytes_completed,
                            total_bytes: item.total_bytes,
                            status,
                        })
                    })
                    .collect();
                handler.emit(UploadEvent::Progress {
                    bytes_completed: report.total_bytes_completed,
                    total_bytes: report.total_bytes,
                    bytes_per_sec: report.total_bytes_completion_rate,
                    transfer_bytes_completed: report.total_transfer_bytes_completed,
                    transfer_bytes: report.total_transfer_bytes,
                    transfer_bytes_per_sec: report.total_transfer_bytes_completion_rate,
                    files: file_progress,
                });
            }
        })
    }))
}
