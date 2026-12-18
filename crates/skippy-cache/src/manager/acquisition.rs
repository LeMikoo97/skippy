//! Canonical cache-root registration, owner attachment, and store acquisition.

use std::{
    collections::{BTreeMap, VecDeque},
    fs,
    path::{Path, PathBuf},
    sync::{Arc, LazyLock, Mutex, RwLock, Weak},
};

use anyhow::{Context, Result, bail};

use super::{L3Activity, L3BenefitAdmission, L3CacheManager, L3EffectiveStatus, L3ManagerInner};
use crate::{HandoffSegmentStore, L3EvictionRanker, StoreLimits};

static ROOT_MANAGERS: LazyLock<Mutex<BTreeMap<PathBuf, Weak<L3ManagerInner>>>> =
    LazyLock::new(|| Mutex::new(BTreeMap::new()));

#[derive(Clone, Copy)]
enum AcquisitionBudget {
    Fixed(StoreLimits),
    Auto { minimum_free_bytes: u64 },
}

impl AcquisitionBudget {
    fn accepts(self, limits: StoreLimits) -> bool {
        match self {
            Self::Fixed(expected) => limits == expected,
            Self::Auto { minimum_free_bytes } => limits.minimum_free_bytes == minimum_free_bytes,
        }
    }

    fn new_owner_limits(self, root: &Path) -> Result<Option<StoreLimits>> {
        match self {
            Self::Fixed(limits) => Ok(Some(limits)),
            Self::Auto { minimum_free_bytes } => {
                let budget_bytes = crate::disk_policy::auto_budget_bytes(root, minimum_free_bytes)?;
                Ok((budget_bytes > 0).then(|| StoreLimits::new(budget_bytes, minimum_free_bytes)))
            }
        }
    }
}

pub(super) fn acquire(root: &Path, limits: StoreLimits) -> Result<L3CacheManager> {
    acquire_with_ranker(root, limits, None)
}

pub(super) fn acquire_with_ranker(
    root: &Path,
    limits: StoreLimits,
    ranker: Option<Arc<dyn L3EvictionRanker>>,
) -> Result<L3CacheManager> {
    Ok(
        acquire_with_budget(root, AcquisitionBudget::Fixed(limits), ranker)?
            .expect("a fixed budget always acquires an owner or returns an error"),
    )
}

pub(super) fn acquire_auto(root: &Path, minimum_free_bytes: u64) -> Result<Option<L3CacheManager>> {
    acquire_auto_with_ranker(root, minimum_free_bytes, None)
}

pub(super) fn acquire_auto_with_ranker(
    root: &Path,
    minimum_free_bytes: u64,
    ranker: Option<Arc<dyn L3EvictionRanker>>,
) -> Result<Option<L3CacheManager>> {
    acquire_with_budget(root, AcquisitionBudget::Auto { minimum_free_bytes }, ranker)
}

/// `ranker` is for the store this call opens; a live owner of the root keeps
/// the one it was opened with.
fn acquire_with_budget(
    root: &Path,
    budget: AcquisitionBudget,
    ranker: Option<Arc<dyn L3EvictionRanker>>,
) -> Result<Option<L3CacheManager>> {
    let root = canonical_cache_root(root)?;
    let mut managers = ROOT_MANAGERS
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    // An entry whose strong count has reached zero may still be dropping its
    // physical store lock on another thread.
    let expiring_owner = managers
        .get(&root)
        .is_some_and(|manager| manager.strong_count() == 0);
    managers.retain(|_, manager| manager.strong_count() > 0);
    if let Some(inner) = managers.get(&root).and_then(Weak::upgrade) {
        if !budget.accepts(inner.store.limits()) {
            bail!(
                "cache root {} is already open with different limits",
                root.display()
            );
        }
        return Ok(Some(L3CacheManager { inner }));
    }

    // Keep the registry locked through creation so concurrent callers join
    // the same manager. Compute automatic limits under the physical root lock.
    let Some(store) = open_store_for_acquire(&root, budget, expiring_owner)? else {
        return Ok(None);
    };
    let store = match ranker {
        Some(ranker) => store.with_eviction_ranker(ranker),
        None => store,
    };
    let manager = create_manager(store)?;
    managers.insert(root, Arc::downgrade(&manager.inner));
    Ok(Some(manager))
}

fn create_manager(store: HandoffSegmentStore) -> Result<L3CacheManager> {
    let store = Arc::new(store);
    let reconciliation = store.reconcile_startup()?;
    let inner = Arc::new(L3ManagerInner {
        store,
        activity: Arc::new(L3Activity::default()),
        fill_claims: Arc::new(Mutex::new(std::collections::BTreeSet::new())),
        record_claims: Mutex::new(BTreeMap::new()),
        effective: Mutex::new(L3EffectiveStatus::default()),
        transitions: Mutex::new(VecDeque::new()),
        operations: RwLock::new(()),
        reconciliation,
        benefit_admission: Mutex::new(L3BenefitAdmission::default()),
    });
    Ok(L3CacheManager { inner })
}

/// Retry briefly while the previous in-process owner releases its root lock.
fn open_store_for_acquire(
    root: &Path,
    budget: AcquisitionBudget,
    expiring_owner: bool,
) -> Result<Option<HandoffSegmentStore>> {
    const HANDOFF_ATTEMPTS: u32 = 20;
    const HANDOFF_BACKOFF: std::time::Duration = std::time::Duration::from_millis(5);

    let attempts = if expiring_owner { HANDOFF_ATTEMPTS } else { 1 };
    let mut last = None;
    for attempt in 0..attempts {
        match HandoffSegmentStore::open_unreconciled(root, |root| budget.new_owner_limits(root)) {
            Ok(store) => return Ok(store),
            Err(error) => {
                last = Some(error);
                if attempt + 1 < attempts {
                    std::thread::sleep(HANDOFF_BACKOFF);
                }
            }
        }
    }
    Err(last.expect("at least one attempt was made"))
}

fn canonical_cache_root(root: &Path) -> Result<PathBuf> {
    if !root.is_absolute() {
        bail!("cache root must be absolute: {}", root.display());
    }
    crate::fsinfo::refuse_symlink(root)?;
    crate::fsinfo::create_dir_all_without_links(root)
        .with_context(|| format!("failed to create cache root {}", root.display()))?;
    fs::canonicalize(root)
        .with_context(|| format!("failed to resolve cache root {}", root.display()))
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::{AtomicUsize, Ordering};

    use super::*;

    fn test_root(name: &str) -> PathBuf {
        let timestamp = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        std::env::temp_dir().join(format!(
            "skippy-l3-acquisition-{name}-{}-{timestamp}",
            std::process::id()
        ))
    }

    #[test]
    fn one_live_manager_owns_each_root() {
        let root = test_root("owner");
        let limits = StoreLimits::new(1_000_000, 0);
        let first = L3CacheManager::acquire(&root, limits).expect("first manager");
        let second = L3CacheManager::acquire(&root, limits).expect("shared manager");

        assert!(first.shares_root_with(&second));
        assert_eq!(first.root(), second.root());
        assert!(
            L3CacheManager::acquire(&root, StoreLimits::new(2_000_000, 0)).is_err(),
            "one root accepted contradictory budgets"
        );
        drop(first);
        drop(second);
        fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn an_owner_ranks_eviction_through_the_ranker_it_was_opened_with() {
        #[derive(Debug)]
        struct CountingRanker(Arc<AtomicUsize>);
        impl L3EvictionRanker for CountingRanker {
            fn rank_victims(&self, _candidates: &mut [crate::L3EvictionCandidate]) {
                self.0.fetch_add(1, Ordering::SeqCst);
            }
        }

        let root = test_root("ranker");
        let limits = StoreLimits::new(1_000_000, 0);
        let calls = Arc::new(AtomicUsize::new(0));
        let owner = L3CacheManager::acquire_with_eviction_ranker(
            &root,
            limits,
            Arc::new(CountingRanker(Arc::clone(&calls))),
        )
        .expect("owner");
        {
            let store = &owner.inner.store;
            let payload = [7u8; 4096];
            let segment = store.put_segment(&payload).expect("put segment");
            let mut manifest =
                crate::l3::HandoffManifest::new("blake3:test".to_string(), "full-state".into());
            manifest.segments.push(crate::HandoffSegmentRef {
                index: 0,
                offset: 0,
                bytes: payload.len() as u64,
                digest: segment.digest.clone(),
                codec_identity: Some(crate::l3::SegmentCodecIdentity::raw(payload.len() as u64)),
                meta_json: None,
            });
            manifest.total_bytes = payload.len() as u64;
            manifest.payload_digest = crate::l3::segment_digest(&payload);
            store.commit(&manifest).expect("commit");
        }

        // A pass with something to give up asks the ranker; a second
        // acquirer joins the owner and its ranker.
        owner.prune_to(0).expect("prune");
        assert_eq!(calls.load(Ordering::SeqCst), 1);
        let joined = L3CacheManager::acquire(&root, limits).expect("joined manager");
        assert!(owner.shares_root_with(&joined));

        drop(owner);
        drop(joined);
        fs::remove_dir_all(root).unwrap();
    }

    #[cfg(unix)]
    #[test]
    fn acquisition_rejects_symlink_roots_and_parents_including_dot_aliases() {
        let directory = test_root("redirected-parent");
        let target = directory.join("target");
        let redirected = directory.join("redirected");
        fs::create_dir_all(&target).unwrap();
        std::os::unix::fs::symlink(&target, &redirected).unwrap();
        for root in [
            redirected.clone(),
            redirected.join("."),
            redirected.join("cache"),
            redirected.join("cache").join("."),
        ] {
            let error = L3CacheManager::acquire(&root, StoreLimits::new(1024, 0)).unwrap_err();
            assert!(format!("{error:#}").contains("symlink"), "{error:#}");
            assert!(!target.join("cache").exists());
        }
        fs::remove_dir_all(directory).unwrap();
    }
}
