//! Discover and download a repository snapshot to the cache or a local directory.

use std::{
    collections::HashMap,
    path::{Path, PathBuf},
};

use futures::{StreamExt, TryFutureExt, TryStreamExt};
use serde::Deserialize;

use super::{
    DownloadFileParams, HFError, HFRepository, HFResult, RepoTreeEntry, RepoType,
    SnapshotDownloadParams, cache, constants, ensure_relative_repo_path,
    local::{LocalDownload, ensure_local_repo_path},
};
use crate::progress::{DownloadEvent, EmitEvent, FileProgress, FileStatus, Progress};
use crate::repository::{
    FileMetadataInfo,
    files::{
        admit_commit, admit_etag, extract_commit_hash, extract_etag, extract_file_size,
        extract_xet_file_size, extract_xet_hash, matches_any_glob,
    },
};

impl<T: RepoType> HFRepository<T> {
    async fn resolve_commit_hash(&self, revision: &str) -> HFResult<String> {
        if cache::is_commit_hash(revision) {
            return Ok(revision.to_string());
        }
        #[derive(Deserialize)]
        struct ShaOnly {
            sha: Option<String>,
        }
        let repo_path = self.repo_path();
        let info: ShaOnly = self
            .fetch_repo_info(Some(revision.to_string()), None)
            .await?;
        let commit = info.sha.ok_or_else(|| {
            HFError::malformed_response(format!(
                "repo info for {}@{} returned no commit sha",
                repo_path, revision
            ))
        })?;
        admit_commit(&commit, revision)
    }

    async fn list_filtered_files(
        &self,
        revision: &str,
        allow_patterns: Option<&Vec<String>>,
        ignore_patterns: Option<&Vec<String>>,
    ) -> HFResult<Vec<String>> {
        let stream = self
            .list_tree()
            .revision(revision.to_string())
            .recursive(true)
            .send()?;
        futures::pin_mut!(stream);

        let mut filenames: Vec<String> = Vec::new();
        while let Some(entry) = stream.next().await {
            let entry = entry?;
            if let RepoTreeEntry::File { path, .. } = entry {
                filenames.push(path);
            }
        }

        if let Some(allow) = allow_patterns {
            filenames.retain(|f| matches_any_glob(allow, f));
        }
        if let Some(ignore) = ignore_patterns {
            filenames.retain(|f| !matches_any_glob(ignore, f));
        }

        Ok(filenames)
    }

    pub(super) async fn snapshot_download_impl(
        &self,
        params: SnapshotDownloadParams,
    ) -> HFResult<PathBuf> {
        if params.local_dir.is_none() && !self.hf_client.cache_enabled() {
            return Err(HFError::CacheNotEnabled);
        }
        let revision = params
            .revision
            .as_deref()
            .unwrap_or(constants::DEFAULT_REVISION);
        let max_workers = params.max_workers.unwrap_or(8);
        let repo_folder = cache::repo_folder_name(&self.repo_path(), self.repo_type.plural());
        let cache_dir = self.hf_client.cache_dir();

        if params.local_files_only {
            return cached_snapshot_dir(cache_dir, &repo_folder, revision).await;
        }

        let commit_hash = self.resolve_commit_hash(revision).await?;

        let mut filenames = self
            .list_filtered_files(
                &commit_hash,
                params.allow_patterns.as_ref(),
                params.ignore_patterns.as_ref(),
            )
            .await?;
        // The listing comes from the server: a path that would land outside `local_dir` or the
        // snapshot folder fails the whole snapshot before anything is written.
        for filename in &filenames {
            ensure_relative_repo_path(filename).map_err(HFError::malformed_response)?;
            if params.local_dir.is_some() {
                ensure_local_repo_path(filename).map_err(HFError::malformed_response)?;
            }
        }

        let total_files = filenames.len();
        let force = params.force_download;

        let mut cached_filenames = Vec::new();
        if !force && params.local_dir.is_none() {
            filenames.retain(|f| {
                if cache::snapshot_path(cache_dir, &repo_folder, &commit_hash, f).exists() {
                    cached_filenames.push(f.clone());
                    false
                } else {
                    true
                }
            });
        }

        let repo_path = self.repo_path();
        let target = SnapshotTarget {
            cache_dir,
            repo_folder: &repo_folder,
            repo_path: &repo_path,
            commit_hash: &commit_hash,
        };
        let (file_metas, xet_size_errors) = self
            .snapshot_download_metadata(&filenames, &target, max_workers)
            .await?;

        let total_bytes: u64 = file_metas.iter().map(|m| m.file_size).sum();
        params.progress.emit(DownloadEvent::Start {
            total_files,
            total_bytes,
        });
        if !cached_filenames.is_empty() {
            params.progress.emit(DownloadEvent::Progress {
                files: cached_filenames
                    .iter()
                    .map(|f| FileProgress {
                        filename: f.clone(),
                        bytes_completed: 0,
                        total_bytes: 0,
                        status: FileStatus::Complete,
                    })
                    .collect(),
            });
        }

        if let Some(local_dir) = &params.local_dir {
            self.download_snapshot_to_local_dir(
                &params,
                local_dir,
                &target,
                file_metas,
                xet_size_errors,
                max_workers,
            )
            .await?;
            params.progress.emit(DownloadEvent::Complete);
            return Ok(local_dir.clone());
        }

        self.download_snapshot_to_cache(&params, &target, file_metas, xet_size_errors, max_workers)
            .await?;

        if !cache::is_commit_hash(revision) {
            cache::write_ref(cache_dir, &repo_folder, revision, &commit_hash).await?;
        }

        params.progress.emit(DownloadEvent::Complete);
        Ok(cache_dir
            .join(&repo_folder)
            .join("snapshots")
            .join(&commit_hash))
    }

    async fn snapshot_download_metadata(
        &self,
        filenames: &[String],
        target: &SnapshotTarget<'_>,
        max_workers: usize,
    ) -> HFResult<(Vec<FileMetadataInfo>, HashMap<String, HFError>)> {
        let head_futs = filenames
            .iter()
            .map(|filename| {
                self.snapshot_file_metadata(target, filename.clone(), self.hf_client.auth_headers())
            })
            .collect::<Vec<_>>();
        let head_results: Vec<(FileMetadataInfo, Option<HFError>)> =
            futures::stream::iter(head_futs)
                .buffer_unordered(max_workers)
                .try_collect::<Vec<Option<(FileMetadataInfo, Option<HFError>)>>>()
                .await?
                .into_iter()
                .flatten()
                .collect();
        let mut xet_size_errors: HashMap<String, HFError> = HashMap::new();
        let mut file_metas = Vec::with_capacity(head_results.len());
        for (meta, size_error) in head_results {
            if let Some(error) = size_error {
                xet_size_errors.insert(meta.filename.clone(), error);
            }
            file_metas.push(meta);
        }
        Ok((file_metas, xet_size_errors))
    }

    async fn snapshot_file_metadata(
        &self,
        target: &SnapshotTarget<'_>,
        filename: String,
        auth: reqwest::header::HeaderMap,
    ) -> HFResult<Option<(FileMetadataInfo, Option<HFError>)>> {
        let url = self.hf_client.download_url(
            self.repo_type.url_prefix(),
            target.repo_path,
            target.commit_hash,
            &filename,
        )?;
        let resp = self
            .hf_client
            .head_with_relative_redirects(&url, &auth)
            .await?;
        // Per-file 404 resilience: write a .no_exist marker and skip
        // the file rather than aborting the entire snapshot download.
        // This matches the Python huggingface_hub library behavior.
        // Alternative: since the file list comes from list_repo_tree
        // on a pinned commit, a 404 here is unexpected and could be
        // treated as an error instead.
        if resp.status() == reqwest::StatusCode::NOT_FOUND {
            if let Some(commit) = extract_commit_hash(&resp) {
                let commit = admit_commit(&commit, target.commit_hash)?;
                let no_exist =
                    cache::no_exist_path(target.cache_dir, target.repo_folder, &commit, &filename);
                if let Some(parent) = no_exist.parent() {
                    let _ = std::fs::create_dir_all(parent);
                }
                let _ = std::fs::write(&no_exist, b"");
            }
            return Ok(None);
        } else if !resp.status().is_success() && !resp.status().is_redirection() {
            let context = Box::new(crate::error::HttpErrorContext::from_response(resp).await);
            return Err(HFError::Http { context });
        }
        let etag = extract_etag(&resp).ok_or_else(|| {
            HFError::malformed_response_at(
                format!("missing ETag header for {filename}"),
                url.clone(),
            )
        })?;
        let etag = admit_etag(&etag)?;
        let commit = extract_commit_hash(&resp).unwrap_or_else(|| target.commit_hash.to_owned());
        let commit = admit_commit(&commit, target.commit_hash)?;
        let xet_hash = extract_xet_hash(&resp);
        let (file_size, size_error) = if xet_hash.is_some() {
            match extract_xet_file_size(&resp, &filename) {
                Ok(size) => (size, None),
                Err(error) => (0, Some(error)),
            }
        } else {
            let size = extract_file_size(&resp).unwrap_or_else(|| {
                tracing::warn!(file = %filename, "missing or invalid Content-Length/X-Linked-Size header, defaulting file size to 0");
                0
            });
            (size, None)
        };
        let location = Some(resp.url().to_string());
        let meta = FileMetadataInfo {
            filename,
            etag,
            commit_hash: commit,
            xet_hash,
            file_size,
            location,
        };
        Ok(Some((meta, size_error)))
    }

    async fn download_snapshot_to_local_dir(
        &self,
        params: &SnapshotDownloadParams,
        local_dir: &Path,
        target: &SnapshotTarget<'_>,
        file_metas: Vec<FileMetadataInfo>,
        xet_size_errors: HashMap<String, HFError>,
        max_workers: usize,
    ) -> HFResult<()> {
        let force = params.force_download;
        let mut xet_metas = Vec::new();
        let mut non_xet_filenames = Vec::new();
        let mut local_cached = Vec::new();
        for meta in file_metas {
            let dest = local_dir.join(&meta.filename);
            if dest.is_file() && !force {
                local_cached.push(meta.filename);
                continue;
            }
            if meta.xet_hash.is_some() {
                xet_metas.push(meta);
            } else {
                non_xet_filenames.push(meta.filename);
            }
        }
        if !local_cached.is_empty() {
            params.progress.emit(DownloadEvent::Progress {
                files: local_cached
                    .iter()
                    .map(|f| FileProgress {
                        filename: f.clone(),
                        bytes_completed: 0,
                        total_bytes: 0,
                        status: FileStatus::Complete,
                    })
                    .collect(),
            });
        }

        let non_xet_dl_params = build_download_params(
            &non_xet_filenames,
            target.commit_hash,
            force,
            Some(local_dir.to_path_buf()),
            &params.progress,
        );
        tokio::try_join!(
            self.download_snapshot_xet_to_local_dir(
                params,
                local_dir,
                target,
                xet_metas,
                xet_size_errors
            ),
            download_concurrently(self, &non_xet_dl_params, max_workers).map_ok(drop),
        )?;
        Ok(())
    }

    async fn download_snapshot_xet_to_local_dir(
        &self,
        params: &SnapshotDownloadParams,
        local_dir: &Path,
        target: &SnapshotTarget<'_>,
        mut xet_metas: Vec<FileMetadataInfo>,
        mut xet_size_errors: HashMap<String, HFError>,
    ) -> HFResult<()> {
        if xet_metas.is_empty() {
            return Ok(());
        }
        // Multiple snapshots may share a local directory. Take destination
        // locks in the same order before starting this batch.
        xet_metas.sort_unstable_by(|a, b| a.filename.cmp(&b.filename));
        let mut batch_files = Vec::with_capacity(xet_metas.len());
        let mut downloads = Vec::with_capacity(xet_metas.len());
        for m in &xet_metas {
            if let Some(error) = xet_size_errors.remove(&m.filename) {
                return Err(error);
            }
            let hash = m.xet_hash.as_ref().unwrap();
            let url = self.hf_client.download_url(
                self.repo_type.url_prefix(),
                target.repo_path,
                target.commit_hash,
                &m.filename,
            )?;
            let download = LocalDownload::prepare(local_dir, &m.filename, &url, hash).await?;
            if download.has_completed_xet_file(m.file_size, params.force_download) {
                download.publish_staged().await?;
                params.progress.emit(DownloadEvent::Progress {
                    files: vec![FileProgress {
                        filename: m.filename.clone(),
                        bytes_completed: m.file_size,
                        total_bytes: m.file_size,
                        status: FileStatus::Complete,
                    }],
                });
                continue;
            }
            batch_files.push(crate::xet::XetBatchFile {
                hash: hash.clone(),
                file_size: m.file_size,
                path: download.staged.clone(),
                filename: m.filename.clone(),
            });
            downloads.push(download);
        }
        self.xet_download_batch(
            target.commit_hash,
            &batch_files,
            params.force_download,
            &params.progress,
        )
        .await?;
        for download in downloads {
            download.publish_staged().await?;
        }
        Ok(())
    }

    async fn download_snapshot_to_cache(
        &self,
        params: &SnapshotDownloadParams,
        target: &SnapshotTarget<'_>,
        file_metas: Vec<FileMetadataInfo>,
        xet_size_errors: HashMap<String, HFError>,
        max_workers: usize,
    ) -> HFResult<()> {
        let force = params.force_download;
        let mut xet_metas = Vec::new();
        let mut non_xet_filenames = Vec::new();
        let mut cached_progress: Vec<FileProgress> = Vec::new();
        for meta in file_metas {
            let blob = cache::blob_path(target.cache_dir, target.repo_folder, &meta.etag);
            let pointer = cache::snapshot_path(
                target.cache_dir,
                target.repo_folder,
                &meta.commit_hash,
                &meta.filename,
            );
            if pointer.exists() && !force {
                cached_progress.push(FileProgress {
                    filename: meta.filename.clone(),
                    bytes_completed: meta.file_size,
                    total_bytes: meta.file_size,
                    status: FileStatus::Complete,
                });
                continue;
            }
            if blob.exists() && !force {
                let lock =
                    cache::acquire_lock(target.cache_dir, target.repo_folder, &meta.etag).await?;
                if pointer.exists() || blob.exists() {
                    if !pointer.exists() {
                        cache::create_pointer_symlink(
                            &lock,
                            target.cache_dir,
                            target.repo_folder,
                            &meta.commit_hash,
                            &meta.filename,
                            &meta.etag,
                            false,
                        )
                        .await?;
                    }
                    cached_progress.push(FileProgress {
                        filename: meta.filename.clone(),
                        bytes_completed: meta.file_size,
                        total_bytes: meta.file_size,
                        status: FileStatus::Complete,
                    });
                    continue;
                }
            }
            if meta.xet_hash.is_some() {
                xet_metas.push(meta);
            } else {
                non_xet_filenames.push(meta.filename);
            }
        }
        if !cached_progress.is_empty() {
            params.progress.emit(DownloadEvent::Progress {
                files: cached_progress,
            });
        }

        let non_xet_dl_params = build_download_params(
            &non_xet_filenames,
            target.commit_hash,
            force,
            None,
            &params.progress,
        );
        tokio::try_join!(
            self.download_snapshot_xet_to_cache(params, target, xet_metas, xet_size_errors),
            download_concurrently(self, &non_xet_dl_params, max_workers).map_ok(drop),
        )?;
        Ok(())
    }

    async fn download_snapshot_xet_to_cache(
        &self,
        params: &SnapshotDownloadParams,
        target: &SnapshotTarget<'_>,
        xet_metas: Vec<FileMetadataInfo>,
        mut xet_size_errors: HashMap<String, HFError>,
    ) -> HFResult<()> {
        let force = params.force_download;
        if xet_metas.is_empty() {
            return Ok(());
        }

        let mut groups: HashMap<String, Vec<FileMetadataInfo>> = HashMap::new();
        for meta in xet_metas {
            groups.entry(meta.etag.clone()).or_default().push(meta);
        }

        let mut etags: Vec<String> = groups.keys().cloned().collect();
        etags.sort_unstable();
        let mut locks = HashMap::with_capacity(etags.len());
        for etag in &etags {
            locks.insert(
                etag.clone(),
                cache::acquire_lock(target.cache_dir, target.repo_folder, etag).await?,
            );
        }

        let mut batch_files = Vec::new();
        let mut pending_groups = Vec::new();
        let mut locked_cached_progress = Vec::new();
        for etag in etags {
            let metas = groups.remove(&etag).unwrap_or_default();
            let missing_metas: Vec<FileMetadataInfo> = metas
                .iter()
                .filter(|meta| {
                    let cached = !force
                        && cache::snapshot_path(
                            target.cache_dir,
                            target.repo_folder,
                            &meta.commit_hash,
                            &meta.filename,
                        )
                        .exists();
                    if cached {
                        locked_cached_progress.push(FileProgress {
                            filename: meta.filename.clone(),
                            bytes_completed: meta.file_size,
                            total_bytes: meta.file_size,
                            status: FileStatus::Complete,
                        });
                    }
                    !cached
                })
                .cloned()
                .collect();
            let Some(first_missing) = missing_metas.first() else {
                continue;
            };

            let blob = cache::blob_path(target.cache_dir, target.repo_folder, &etag);
            let lock = locks
                .get(&etag)
                .ok_or_else(|| HFError::Other(format!("missing cache lock for Xet ETag {etag}")))?;
            if blob.exists() && !force {
                for meta in missing_metas {
                    cache::create_pointer_symlink(
                        lock,
                        target.cache_dir,
                        target.repo_folder,
                        &meta.commit_hash,
                        &meta.filename,
                        &meta.etag,
                        false,
                    )
                    .await?;
                    locked_cached_progress.push(FileProgress {
                        filename: meta.filename,
                        bytes_completed: meta.file_size,
                        total_bytes: meta.file_size,
                        status: FileStatus::Complete,
                    });
                }
                continue;
            }

            let new_blob = !blob.exists();
            let metadata = select_xet_group_metadata(&metas, &mut xet_size_errors)?;
            let progress_filename = first_missing.filename.clone();
            batch_files.push(crate::xet::XetBatchFile {
                hash: metadata.xet_hash.as_ref().unwrap().clone(),
                file_size: metadata.file_size,
                path: blob,
                filename: progress_filename.clone(),
            });
            pending_groups.push((etag, new_blob, progress_filename, missing_metas));
        }

        if !locked_cached_progress.is_empty() {
            params.progress.emit(DownloadEvent::Progress {
                files: locked_cached_progress,
            });
        }
        self.xet_download_batch(
            target.commit_hash,
            &batch_files,
            params.force_download,
            &params.progress,
        )
        .await?;

        for (etag, new_blob, progress_filename, metas) in pending_groups {
            let lock = locks
                .get(&etag)
                .ok_or_else(|| HFError::Other(format!("missing cache lock for Xet ETag {etag}")))?;
            let mut blob_must_be_preserved = !new_blob;
            let last_index = metas.len().saturating_sub(1);
            for (index, meta) in metas.into_iter().enumerate() {
                let move_blob = new_blob && !blob_must_be_preserved && index == last_index;
                let result = cache::create_pointer_symlink(
                    lock,
                    target.cache_dir,
                    target.repo_folder,
                    &meta.commit_hash,
                    &meta.filename,
                    &meta.etag,
                    move_blob,
                )
                .await?;
                if result.references_blob {
                    blob_must_be_preserved = true;
                }
                if meta.filename != progress_filename {
                    params.progress.emit(DownloadEvent::Progress {
                        files: vec![FileProgress {
                            filename: meta.filename,
                            bytes_completed: meta.file_size,
                            total_bytes: meta.file_size,
                            status: FileStatus::Complete,
                        }],
                    });
                }
            }
        }
        Ok(())
    }
}

struct SnapshotTarget<'a> {
    cache_dir: &'a Path,
    repo_folder: &'a str,
    repo_path: &'a str,
    commit_hash: &'a str,
}

async fn cached_snapshot_dir(
    cache_dir: &Path,
    repo_folder: &str,
    revision: &str,
) -> HFResult<PathBuf> {
    let commit_hash = if cache::is_commit_hash(revision) {
        revision.to_string()
    } else {
        cache::read_ref(cache_dir, repo_folder, revision)
            .await?
            .ok_or_else(|| HFError::LocalEntryNotFound {
                path: format!("{}/{}", repo_folder, revision),
            })?
    };
    let snapshot_dir = cache_dir
        .join(repo_folder)
        .join("snapshots")
        .join(&commit_hash);
    if snapshot_dir.exists() {
        return Ok(snapshot_dir);
    }
    Err(HFError::LocalEntryNotFound {
        path: format!("{}/{}", repo_folder, commit_hash),
    })
}

fn select_xet_group_metadata<'a>(
    metas: &'a [FileMetadataInfo],
    size_errors: &mut HashMap<String, HFError>,
) -> HFResult<&'a FileMetadataInfo> {
    let first = metas
        .first()
        .ok_or_else(|| HFError::malformed_response("empty Xet metadata group"))?;
    let mut representative: Option<&FileMetadataInfo> = None;
    for meta in metas {
        if meta.xet_hash != first.xet_hash {
            return Err(HFError::malformed_response(format!(
                "conflicting Xet hashes for ETag {}",
                first.etag
            )));
        }
        if size_errors.contains_key(&meta.filename) {
            continue;
        }
        if representative.is_some_and(|chosen| chosen.file_size != meta.file_size) {
            return Err(HFError::malformed_response(format!(
                "conflicting Xet file sizes for ETag {}",
                first.etag
            )));
        }
        representative = Some(meta);
    }
    representative.ok_or_else(|| {
        size_errors.remove(&first.filename).unwrap_or_else(|| {
            HFError::malformed_response(format!("missing Xet size for ETag {}", first.etag))
        })
    })
}

fn build_download_params(
    filenames: &[String],
    commit_hash: &str,
    force_download: bool,
    local_dir: Option<PathBuf>,
    progress: &Option<Progress>,
) -> Vec<DownloadFileParams> {
    filenames
        .iter()
        .map(|filename| DownloadFileParams {
            filename: filename.clone(),
            local_dir: local_dir.clone(),
            revision: Some(commit_hash.to_string()),
            force_download,
            local_files_only: false,
            progress: progress.clone(),
        })
        .collect()
}

async fn download_concurrently<T: RepoType>(
    api: &HFRepository<T>,
    params: &[DownloadFileParams],
    max_workers: usize,
) -> HFResult<Vec<PathBuf>> {
    let mut download_futs = Vec::with_capacity(params.len());
    for file_params in params {
        download_futs.push(api.download_file_inner(file_params));
    }
    futures::stream::iter(download_futs)
        .buffer_unordered(max_workers)
        .try_collect()
        .await
}

#[cfg(test)]
mod tests {
    use super::*;

    const TEST_COMMIT: &str = "0123456789012345678901234567890123456789";
    const TEST_ETAG: &str = "etag-http";

    #[test]
    fn xet_group_selects_usable_size_and_rejects_conflicts() {
        let mut metas = [
            FileMetadataInfo {
                filename: "unknown.bin".to_string(),
                etag: TEST_ETAG.to_string(),
                commit_hash: TEST_COMMIT.to_string(),
                xet_hash: Some("abc123".to_string()),
                file_size: 0,
                location: None,
            },
            FileMetadataInfo {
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
            let chosen = select_xet_group_metadata(&metas, &mut errors).unwrap();
            assert_eq!(chosen.file_size, 42);
            metas.swap(0, 1);
        }
        metas[0].xet_hash = Some("different".to_string());
        assert!(matches!(
            select_xet_group_metadata(&metas, &mut errors),
            Err(HFError::MalformedResponse { what, .. }) if what.contains("conflicting Xet hashes")
        ));
        metas[0].xet_hash = metas[1].xet_hash.clone();
        errors.clear();
        assert!(matches!(
            select_xet_group_metadata(&metas, &mut errors),
            Err(HFError::MalformedResponse { what, .. }) if what.contains("conflicting Xet file sizes")
        ));
    }
}
