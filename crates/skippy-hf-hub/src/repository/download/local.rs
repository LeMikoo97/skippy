use std::path::{Component, Path, PathBuf};

use base64::{Engine, engine::general_purpose::URL_SAFE_NO_PAD};
use sha2::{Digest, Sha256};

use crate::cache::storage::{CacheLock, acquire_lock};
use crate::error::{HFError, HFResult};

const TRANSFER_DIR: &str = ".cache/huggingface";

pub(super) fn ensure_local_repo_path(filename: &str) -> Result<(), String> {
    let normalized = filename.replace('\\', "/");
    let mut parts = normalized
        .split('/')
        .filter(|part| !matches!(*part, "" | "."));
    if parts
        .next()
        .is_some_and(|p| p.eq_ignore_ascii_case(".cache"))
        && parts
            .next()
            .is_none_or(|p| p.eq_ignore_ascii_case("huggingface"))
    {
        return Err(format!(
            "file path {filename:?} overlaps the reserved {TRANSFER_DIR} directory"
        ));
    }
    Ok(())
}

pub(super) struct LocalDownload {
    destination: PathBuf,
    pub(super) staged: PathBuf,
    _lock: CacheLock,
}

impl LocalDownload {
    pub(super) async fn prepare(
        local_dir: &Path,
        filename: &str,
        url: &str,
        content_id: &str,
    ) -> HFResult<Self> {
        let state_dir = local_dir.join(TRANSFER_DIR);
        // Path components normalize redundant separators and dot segments before
        // selecting the lock for this destination.
        let relative: PathBuf = Path::new(filename)
            .components()
            .filter(|component| *component != Component::CurDir)
            .collect();
        let destination = local_dir.join(&relative);
        let path_key =
            URL_SAFE_NO_PAD.encode(Sha256::digest(relative.as_os_str().as_encoded_bytes()));
        let lock = acquire_lock(&state_dir, "download", &path_key).await?;
        let content_key = URL_SAFE_NO_PAD.encode(Sha256::digest(format!("{url}\0{content_id}")));
        let staged = state_dir.join("download").join(path_key).join(content_key);
        std::fs::create_dir_all(staged.parent().unwrap())?;
        std::fs::create_dir_all(destination.parent().unwrap())?;
        Ok(Self {
            destination,
            staged,
            _lock: lock,
        })
    }

    pub(super) async fn publish_staged(self) -> HFResult<PathBuf> {
        let staged = self.staged.clone();
        self.publish(staged).await
    }

    pub(super) async fn publish(self, staged: PathBuf) -> HFResult<PathBuf> {
        match std::fs::rename(&staged, &self.destination) {
            Ok(()) => Ok(self.destination),
            Err(error) if error.kind() == std::io::ErrorKind::CrossesDevices => {
                tokio::task::spawn_blocking(move || {
                    let Self {
                        destination, _lock, ..
                    } = self;
                    publish_by_copy(&staged, &destination)?;
                    Ok(destination)
                })
                .await
                .map_err(|error| {
                    HFError::Other(format!("local publication task failed: {error}"))
                })?
            }
            Err(error) => Err(error.into()),
        }
    }

    pub(super) fn has_completed_xet_file(&self, size: u64, force: bool) -> bool {
        !force
            && self
                .staged
                .metadata()
                .is_ok_and(|file| file.is_file() && file.len() == size)
    }
}

fn publish_by_copy(staged: &Path, destination: &Path) -> HFResult<()> {
    let mut source = std::fs::File::open(staged)?;
    let mut sibling = tempfile::NamedTempFile::new_in(destination.parent().unwrap())?;
    std::io::copy(&mut source, sibling.as_file_mut())?;
    sibling
        .as_file()
        .set_permissions(source.metadata()?.permissions())?;
    sibling.persist(destination).map_err(|error| error.error)?;
    if let Err(error) = std::fs::remove_file(staged) {
        tracing::debug!(%error, "could not remove the published transfer staging file");
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn transfer_namespace_rejects_parent_and_child_conflicts() {
        for path in [".cache", "./.cache/huggingface", ".cache/HuggingFace/file"] {
            assert!(ensure_local_repo_path(path).is_err(), "{path}");
        }
        assert!(ensure_local_repo_path(".cache/other.json").is_ok());
    }

    #[tokio::test]
    async fn leading_dot_uses_the_same_staging_path_and_lock() {
        let root = tempfile::tempdir().unwrap();
        let download = LocalDownload::prepare(root.path(), "./config.json", "url", "id")
            .await
            .unwrap();
        let first = download.staged.clone();
        drop(download);
        let second = LocalDownload::prepare(root.path(), "config.json", "url", "id")
            .await
            .unwrap();
        assert_eq!(first, second.staged);
    }

    #[test]
    fn copy_publication_replaces_an_existing_file_and_cleans_staging() {
        let root = tempfile::tempdir().unwrap();
        let destination = root.path().join("weights.bin");
        let staged = root.path().join("weights.staged");
        std::fs::write(&destination, b"previous").unwrap();
        std::fs::write(&staged, b"new").unwrap();
        publish_by_copy(&staged, &destination).unwrap();
        assert_eq!(std::fs::read(destination).unwrap(), b"new");
        assert!(!staged.exists());
    }
}
