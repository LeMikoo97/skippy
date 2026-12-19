//! Per-model caps inside one L3 root.
//!
//! A node serves several models from one cache root under one node-wide
//! budget. A model that records far more than the others would otherwise hold
//! the whole budget and evict the others' prefixes, so [`ModelLimits`] caps
//! what one model's own records may occupy and, once it exceeds the cap,
//! evicts only that model's records. The node-wide budget in
//! [`super::StoreLimits`] stays the hard cap over every model.
//!
//! A model's usage is what removing all of its manifests would free: its
//! manifest files and indexes, plus every physical object no other model
//! references. An object two models reference belongs to neither, so a model
//! is never refused for bytes it cannot free; the node-wide budget still
//! counts them.
//!
//! The figures are a ledger of the root, not a scan per write. The first
//! model-capped write parses every manifest once to seed the ledger; after
//! that a commit adds what it wrote, an eviction subtracts what it removed,
//! and an eviction pass picks its victims from the directory listing and the
//! ledger's own record of each manifest, so it parses nothing. The store's
//! eviction ranker orders them, as it does the node-wide pass, and a chain
//! leaves from its tip: a record whose descendant stays, stays itself. Only
//! a change the ledger cannot price (a clear, a quarantine, a manifest it
//! cannot read rewritten in place) drops the ledger for the next write to
//! reseed. Every read and change happens under the store's admission lock,
//! so a writer never sees a half-applied commit, an eviction beside its own
//! scan, or an in-flight pack counted both on disk and as reserved.
//!
//! A write that names no model is not subject to any cap; the node-wide
//! budget applies to it as before.

use std::{
    collections::{BTreeMap, HashMap},
    fs,
    num::{NonZeroU8, NonZeroU64},
    path::Path,
    sync::{
        Mutex, RwLock,
        atomic::{AtomicU64, Ordering},
    },
};

use anyhow::{Context, Result};

use super::{
    EVICTION_LOW_WATER_PERCENT, HandoffManifest, HandoffSegmentRef, HandoffSegmentStore,
    L3EvictionCandidate, L3EvictionRanker, WriteRefusal, evict_chains_from_their_tips,
    packed::PackedSegmentLocation,
};

/// What one model's own records may occupy in a store root, keyed by the
/// manifest's `model_identity`.
///
/// The table lives in the process that serves the model, never on disk: the
/// record format describes state, not operator policy, and a restarted server
/// registers its limits again from its settings.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ModelLimits {
    /// Byte cap on this model's own records. `None` leaves only the
    /// node-wide budget.
    pub budget_bytes: Option<NonZeroU64>,
    /// Percent of `budget_bytes` a model's records are evicted down to once
    /// it reaches its cap, so a full model does not pay the eviction pass on
    /// every write. `None` uses the store's default. Inert without a budget.
    pub low_water_percent: Option<NonZeroU8>,
}

impl ModelLimits {
    /// The level a model's records are evicted to when it reaches its cap;
    /// `None` when the model has no cap.
    pub fn low_water_bytes(self) -> Option<u64> {
        let budget = self.budget_bytes?.get();
        let percent = self
            .low_water_percent
            .map_or(EVICTION_LOW_WATER_PERCENT, |percent| {
                u64::from(percent.get())
            })
            .min(100);
        Some(budget.saturating_mul(percent) / 100)
    }
}

impl From<skippy_protocol::ModelDiskBudget> for ModelLimits {
    fn from(budget: skippy_protocol::ModelDiskBudget) -> Self {
        Self {
            budget_bytes: Some(budget.budget_bytes),
            low_water_percent: NonZeroU8::new(budget.low_water.get()),
        }
    }
}

/// Per-model bookkeeping of a [`HandoffSegmentStore`].
#[derive(Debug)]
pub(super) struct ModelBudgetState {
    /// Registered caps by model identity.
    pub limits: RwLock<BTreeMap<String, ModelLimits>>,
    ledger: Mutex<ModelLedger>,
    /// Manifest scans taken to seed the ledger. Tests read it to prove an
    /// eviction is accounted for without another scan.
    pub(super) scans: AtomicU64,
}

/// What each model occupies alone, what its uncommitted writes hold, and
/// which records and objects back those figures.
#[derive(Debug, Default)]
struct ModelLedger {
    /// Bytes only each model occupies: its manifests and indexes plus the
    /// objects it alone references. Meaningful only while `valid`.
    usage: BTreeMap<String, u64>,
    /// Bytes each model's writes hold between admission and commit, so two
    /// of its writers cannot each pass admission against the same free cap.
    inflight: BTreeMap<String, u64>,
    /// Every object a committed manifest references. `holder` is the one
    /// model whose manifests hold every reference, or `None` once a record of
    /// another model references the object too.
    objects: HashMap<String, ObjectShare>,
    /// Every committed manifest by payload digest, so an eviction pass can
    /// order victims by the directory listing and price them without parsing
    /// a manifest.
    manifests: HashMap<String, LedgerManifest>,
    /// Whether the figures above describe the root without a rescan.
    valid: bool,
}

#[derive(Debug, Clone)]
struct LedgerManifest {
    model: String,
    /// Bytes of the manifest file and of its packed index.
    own_bytes: u64,
    /// The objects its segments reference, in segment order.
    objects: Vec<String>,
    /// What an eviction ranker weighs the record by.
    payload_bytes: u64,
    token_count: u64,
    chain_depth: u16,
    /// The record its chain extends, when it is chained.
    parent: Option<String>,
}

impl LedgerManifest {
    fn new(model: &str, own_bytes: u64, objects: Vec<String>, record: &LedgerRecord<'_>) -> Self {
        Self {
            model: model.to_owned(),
            own_bytes,
            objects,
            payload_bytes: record.payload_bytes,
            token_count: record.token_count,
            chain_depth: record.chain_depth,
            parent: record.parent.map(str::to_owned),
        }
    }
}

/// What a commit or a scan tells the ledger about a record beyond what it
/// references.
pub(super) struct LedgerRecord<'a> {
    pub(super) digest: &'a str,
    pub(super) payload_bytes: u64,
    pub(super) token_count: u64,
    pub(super) chain_depth: u16,
    pub(super) parent: Option<&'a str>,
}

impl<'a> From<&'a HandoffManifest> for LedgerRecord<'a> {
    fn from(manifest: &'a HandoffManifest) -> Self {
        Self {
            digest: &manifest.payload_digest,
            payload_bytes: manifest.total_bytes,
            token_count: manifest.token_count,
            chain_depth: manifest.chain_depth(),
            parent: manifest
                .chain
                .as_ref()
                .map(|chain| chain.parent_payload_digest.as_str()),
        }
    }
}

#[derive(Debug, Clone)]
struct ObjectShare {
    bytes: u64,
    refs: usize,
    holder: Option<String>,
}

/// One reference a manifest takes to a physical object, keyed as the store
/// names objects (`pack:<digest>` or a loose segment's digest), with the
/// object's size for the case the ledger has not seen it.
pub(super) type ObjectRef = (String, u64);

/// One record an eviction plan removes, in eviction order, with what its
/// removal frees once every victim before it is gone.
pub(super) struct ModelVictim {
    pub(super) digest: String,
    freed: u64,
}

impl ModelLedger {
    fn usage_of(&self, model: &str) -> u64 {
        self.usage.get(model).copied().unwrap_or(0)
    }

    fn inflight_of(&self, model: &str) -> u64 {
        self.inflight.get(model).copied().unwrap_or(0)
    }

    fn add_usage(&mut self, model: &str, bytes: u64) {
        *self.usage.entry(model.to_owned()).or_default() += bytes;
    }

    fn subtract_usage(&mut self, model: &str, bytes: u64) {
        let entry = self.usage.entry(model.to_owned()).or_default();
        *entry = entry.saturating_sub(bytes);
    }

    fn charge_inflight(&mut self, model: &str, bytes: u64) {
        *self.inflight.entry(model.to_owned()).or_default() += bytes;
    }

    fn release_inflight(&mut self, model: &str, bytes: u64) {
        let entry = self.inflight.entry(model.to_owned()).or_default();
        *entry = entry.saturating_sub(bytes);
    }

    /// A manifest of `model` is on disk: its own growth is the model's, and
    /// each reference it takes makes a new object the model's alone or ends
    /// another model's exclusive hold on a shared one.
    fn record_commit(
        &mut self,
        model: &str,
        record: &LedgerRecord<'_>,
        own_growth: u64,
        references: &[ObjectRef],
    ) {
        self.add_usage(model, own_growth);
        self.manifests.insert(
            record.digest.to_owned(),
            LedgerManifest::new(
                model,
                own_growth,
                references
                    .iter()
                    .map(|(object, _)| object.clone())
                    .collect(),
                record,
            ),
        );
        for (object, bytes) in references {
            // The share is updated inside the map, so its borrow of the
            // object table ends before the usage figure is touched.
            let existing = self.objects.get_mut(object).map(|share| {
                share.refs += 1;
                share
                    .holder
                    .take_if(|holder| holder != model)
                    .map(|holder| (holder, share.bytes))
            });
            match existing {
                Some(Some((holder, bytes))) => self.subtract_usage(&holder, bytes),
                Some(None) => {}
                None => {
                    self.objects.insert(
                        object.clone(),
                        ObjectShare {
                            bytes: *bytes,
                            refs: 1,
                            holder: Some(model.to_owned()),
                        },
                    );
                    self.add_usage(model, *bytes);
                }
            }
        }
    }

    /// The manifest under `digest` left the root: its own bytes go, and an
    /// object leaves with its last reference, charged to the model that held
    /// all of them. `false` when the ledger holds no such record: its
    /// figures cannot be trusted and it is dropped.
    fn record_eviction(&mut self, digest: &str) -> bool {
        let Some(entry) = self.manifests.remove(digest) else {
            self.drop_figures();
            return false;
        };
        self.subtract_usage(&entry.model, entry.own_bytes);
        for object in &entry.objects {
            let Some(share) = self.objects.get_mut(object) else {
                continue;
            };
            share.refs = share.refs.saturating_sub(1);
            if share.refs > 0 {
                continue;
            }
            let bytes = share.bytes;
            let holder = share.holder.take();
            self.objects.remove(object);
            if let Some(holder) = holder {
                self.subtract_usage(&holder, bytes);
            }
        }
        true
    }

    /// The charge a write held is over: its bytes leave the model's in-flight
    /// figure, and are the model's own only when the manifest naming them
    /// landed. A committed pack no manifest referenced yet is entered as the
    /// model's alone with no references, for the manifest to take.
    fn settle_charge(
        &mut self,
        model: &str,
        bytes: u64,
        committed: bool,
        charge_objects: &[ObjectRef],
    ) {
        self.release_inflight(model, bytes);
        if !committed {
            return;
        }
        for (object, object_bytes) in charge_objects {
            if self.objects.contains_key(object) {
                // The manifest naming the pack already recorded it, in the
                // same step or while the charge was still open.
                continue;
            }
            self.objects.insert(
                object.clone(),
                ObjectShare {
                    bytes: *object_bytes,
                    refs: 0,
                    holder: Some(model.to_owned()),
                },
            );
            self.add_usage(model, *object_bytes);
        }
    }

    fn drop_figures(&mut self) {
        self.valid = false;
        self.manifests.clear();
        self.objects.clear();
    }

    /// The model's inactive records among `keys` (newest first), as many in
    /// eviction order as bring its usage to `target_bytes`, skipping the
    /// records `pinned` names. `ranker` orders the victims, LRU follows for
    /// anything it left out, and a chain leaves from its tip: a record whose
    /// descendant is not a victim stays. `None` when the ledger holds no
    /// record for a listed manifest or a record for an unlisted one: the two
    /// disagree, so the ledger is dropped for a rescan.
    fn plan_model_eviction(
        &mut self,
        model: &str,
        keys: &[String],
        target_bytes: u64,
        pinned: &dyn Fn(&str) -> bool,
        ranker: &dyn L3EvictionRanker,
    ) -> Option<(u64, Vec<ModelVictim>)> {
        if !self.valid
            || self.manifests.len() != keys.len()
            || keys.iter().any(|key| !self.manifests.contains_key(key))
        {
            self.drop_figures();
            return None;
        }
        let before = self.usage_of(model);
        if before <= target_bytes {
            return Some((before, Vec::new()));
        }
        // Which records extend which, over every record in the root.
        let children: HashMap<&str, Vec<&str>> = {
            let mut children: HashMap<&str, Vec<&str>> = HashMap::new();
            for (digest, entry) in &self.manifests {
                if let Some(parent) = &entry.parent {
                    children
                        .entry(parent.as_str())
                        .or_default()
                        .push(digest.as_str());
                }
            }
            children
        };
        // The model's records in listing order, newest first, give the
        // recency ranks; only the unpinned ones are candidates.
        let model_records: Vec<&str> = keys
            .iter()
            .map(String::as_str)
            .filter(|key| self.manifests[*key].model == model)
            .collect();
        let recency_rank: HashMap<&str, u64> = model_records
            .iter()
            .enumerate()
            .map(|(idx, digest)| (*digest, (model_records.len() - 1 - idx) as u64))
            .collect();
        let eligible: Vec<&str> = model_records
            .iter()
            .copied()
            .filter(|digest| !pinned(digest))
            .collect();
        let mut candidates: Vec<L3EvictionCandidate> = eligible
            .iter()
            .map(|digest| {
                let entry = &self.manifests[*digest];
                L3EvictionCandidate {
                    payload_digest: (*digest).to_owned(),
                    model_identity: model.to_owned(),
                    payload_bytes: entry.payload_bytes,
                    token_count: entry.token_count,
                    recency_rank: recency_rank[digest],
                    chain_depth: entry.chain_depth,
                }
            })
            .collect();
        ranker.rank_victims(&mut candidates);
        // The ranked order first, then oldest-first LRU for anything a faulty
        // ranker left out or renamed.
        let mut preference: Vec<&str> = Vec::with_capacity(eligible.len());
        for candidate in &candidates {
            let digest = candidate.payload_digest.as_str();
            if eligible.contains(&digest) && !preference.contains(&digest) {
                preference.push(digest);
            }
        }
        for digest in eligible.iter().rev() {
            if !preference.contains(digest) {
                preference.push(digest);
            }
        }
        let (order, _held) = evict_chains_from_their_tips(&preference, &|digest| {
            children
                .get(digest)
                .map(|children| children.iter().map(|child| child.to_string()).collect())
                .unwrap_or_default()
        });
        let mut freeable = before;
        // References left after every victim so far, so an object counts as
        // freed only when this model held its last one.
        let mut remaining: HashMap<&str, usize> = self
            .objects
            .iter()
            .map(|(object, share)| (object.as_str(), share.refs))
            .collect();
        let mut victims = Vec::new();
        for digest in order {
            if freeable <= target_bytes {
                break;
            }
            let entry = &self.manifests[digest];
            let mut freed = entry.own_bytes;
            for object in &entry.objects {
                if let Some(refs) = remaining.get_mut(object.as_str())
                    && *refs > 0
                {
                    *refs -= 1;
                    if *refs == 0 {
                        freed = freed.saturating_add(self.objects[object].bytes);
                    }
                }
            }
            freeable = freeable.saturating_sub(freed);
            victims.push(ModelVictim {
                digest: digest.to_owned(),
                freed,
            });
        }
        Some((before, victims))
    }
}

impl ModelBudgetState {
    pub(super) fn new() -> Self {
        Self {
            limits: RwLock::new(BTreeMap::new()),
            ledger: Mutex::new(ModelLedger {
                // Left invalid so the first model-capped write pays for one
                // authoritative scan of whatever the previous process left behind.
                valid: false,
                ..ModelLedger::default()
            }),
            scans: AtomicU64::new(0),
        }
    }

    fn with_ledger<T>(&self, read: impl FnOnce(&mut ModelLedger) -> T) -> T {
        let mut ledger = self
            .ledger
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        read(&mut ledger)
    }
}

/// Bytes a write left on disk that no committed manifest attributes to their
/// model yet.
///
/// [`HandoffSegmentStore::try_put_segments_for_model`] returns it so the
/// caller keeps the pack charged to the model between writing it and
/// committing the manifest that names it; dropped earlier, two of the model's
/// writers could each pass admission against the same free cap. The charge
/// is released when it is dropped; the bytes become the model's own only
/// through [`HandoffSegmentStore::try_commit_with_model_charge`], once the
/// manifest naming them is durable. A write that names no model carries a
/// charge that releases nothing.
#[derive(Debug)]
pub struct ModelCharge<'store> {
    store: &'store HandoffSegmentStore,
    model: Option<String>,
    bytes: u64,
    /// The packs the write published, keyed as the store names objects.
    objects: Vec<ObjectRef>,
}

impl<'store> ModelCharge<'store> {
    pub(super) fn new(
        store: &'store HandoffSegmentStore,
        model: Option<String>,
        bytes: u64,
        objects: Vec<ObjectRef>,
    ) -> Self {
        Self {
            store,
            model,
            bytes,
            objects,
        }
    }

    /// The model whose cap the charge holds bytes against, for a write that
    /// named one.
    pub fn model_identity(&self) -> Option<&str> {
        self.model.as_deref()
    }

    /// Hand the charge to the commit that settles it, emptying it so its
    /// drop releases nothing.
    pub(super) fn take(&mut self) -> Option<(String, u64, Vec<ObjectRef>)> {
        let model = self.model.take()?;
        Some((model, self.bytes, std::mem::take(&mut self.objects)))
    }
}

impl Drop for ModelCharge<'_> {
    fn drop(&mut self) {
        let Some(model) = &self.model else {
            return;
        };
        // An abandoned write leaves a pack no manifest references, which the
        // next collection removes; it is nobody's bytes until then.
        self.store
            .settle_model_charge(model, self.bytes, false, &self.objects);
    }
}

/// One scanned manifest: what it occupies on its own and the physical objects
/// it references.
struct ScannedManifest {
    manifest: HandoffManifest,
    /// `pack:<digest>` for a packed segment, else the loose segment's digest,
    /// with the object's size, in segment order.
    objects: Vec<ObjectRef>,
    /// Bytes of the manifest file and of its packed index.
    own_bytes: u64,
}

/// The store's committed manifests, newest first, and the physical objects
/// they reference. One scan seeds every figure the ledger keeps.
pub(super) struct StoreScan {
    manifests: Vec<ScannedManifest>,
    objects: HashMap<String, ObjectShare>,
}

impl StoreScan {
    /// Bytes only `model_identity` occupies; see the module docs.
    fn model_usage(&self, model_identity: &str) -> u64 {
        let own = self
            .manifests
            .iter()
            .filter(|scanned| scanned.manifest.model_identity == model_identity)
            .fold(0u64, |total, scanned| {
                total.saturating_add(scanned.own_bytes)
            });
        self.objects
            .iter()
            .filter(|(_, share)| share.holder.as_deref() == Some(model_identity))
            .fold(own, |total, (_, share)| total.saturating_add(share.bytes))
    }
}

fn file_len(path: &Path) -> u64 {
    fs::metadata(path)
        .map(|metadata| metadata.len())
        .unwrap_or(0)
}

impl HandoffSegmentStore {
    /// The cap registered for `model_identity`, if any.
    pub fn model_limits(&self, model_identity: &str) -> Option<ModelLimits> {
        self.model_budget
            .limits
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .get(model_identity)
            .copied()
    }

    /// Register or replace the cap for one model. Returns the previous
    /// limits.
    ///
    /// Admission is paused while the table changes, so a writer never sees
    /// half of the new policy. A cap below the model's current usage evicts
    /// its inactive records down to its low-water mark at once, as its next
    /// write would; pinned records stay valid and the model's later writes
    /// are refused until its usage fits. A model under its cap keeps every
    /// record, low-water mark or not: a server registers its limits at every
    /// start, before its first restore, and must not give up records that fit
    /// for want of pressure.
    pub fn update_model_limits(
        &self,
        model_identity: &str,
        limits: ModelLimits,
    ) -> Result<Option<ModelLimits>> {
        let _admission = self.lock_admission();
        let previous = self
            .model_budget
            .limits
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .insert(model_identity.to_owned(), limits);
        let Some(cap) = limits.budget_bytes.map(NonZeroU64::get) else {
            return Ok(previous);
        };
        let target = limits.low_water_bytes().unwrap_or_default().min(cap);
        // A trusted figure under the cap keeps every record. Over it, the
        // ledger's own record of the root picks the victims; only a ledger
        // that is missing or disagrees with the directory pays for a scan.
        let rescan = match self.cached_model_usage(model_identity) {
            Some(usage) if usage <= cap => false,
            Some(_) => self
                .evict_model_from_ledger(model_identity, target)?
                .is_none(),
            None => true,
        };
        if rescan {
            let scan = self.scan()?;
            self.seed_model_usage(&scan);
            if scan.model_usage(model_identity) > cap {
                self.evict_model_from_ledger(model_identity, target)?;
            }
        }
        Ok(previous)
    }

    /// Bytes only `model_identity` occupies right now, from a fresh scan of
    /// the manifests. This parses every manifest, so the write path keeps a
    /// ledger between scans instead; see [`Self::admit_model_write`].
    pub fn model_usage_bytes(&self, model_identity: &str) -> Result<u64> {
        let _admission = self.lock_admission();
        Ok(self.scan()?.model_usage(model_identity))
    }

    /// `SkippedOversize` when `growth_bytes` alone exceeds the writing
    /// model's cap, before any space is made for it. A write that names no
    /// model, or a model without a budget, is never refused here.
    pub(super) fn model_refuses_oversize(
        &self,
        model: Option<&str>,
        growth_bytes: u64,
    ) -> Option<WriteRefusal> {
        let cap = self.model_limits(model?)?.budget_bytes?.get();
        (growth_bytes > cap).then_some(WriteRefusal::SkippedOversize)
    }

    /// Per-model admission for a write that names a model with a budget.
    ///
    /// Over the cap, evict the model's own least-recently-used inactive
    /// records down to its low-water mark, or further to fit this write, and
    /// refuse rather than evict another model's records when that is not
    /// enough. The node-wide budget is checked separately by the caller.
    /// Callers hold `admission`, so the ledger is never rebuilt beside a
    /// mutation and a pack in flight counts once, as reserved, never again
    /// as a scanned object.
    pub(super) fn admit_model_write(
        &self,
        model: Option<&str>,
        growth_bytes: u64,
    ) -> Result<Result<(), WriteRefusal>> {
        let Some(model) = model else {
            return Ok(Ok(()));
        };
        let Some(limits) = self.model_limits(model) else {
            return Ok(Ok(()));
        };
        let Some(cap) = limits.budget_bytes.map(NonZeroU64::get) else {
            return Ok(Ok(()));
        };
        let inflight = self.model_inflight_bytes(model);
        let exceeds_cap =
            |used: u64| used.saturating_add(inflight).saturating_add(growth_bytes) > cap;
        let target = limits
            .low_water_bytes()
            .unwrap_or_default()
            .min(cap.saturating_sub(growth_bytes).saturating_sub(inflight));
        // A trusted figure under the cap admits at once. Over the cap, the
        // ledger's own record of the root picks the victims without parsing
        // a manifest; only a ledger that is missing or disagrees with the
        // directory is rebuilt from a scan, and the pass that may follow
        // then works from the manifests as they are.
        if let Some(used) = self.cached_model_usage(model) {
            if !exceeds_cap(used) {
                return Ok(Ok(()));
            }
            if let Some(after) = self.evict_model_from_ledger(model, target)? {
                return Ok(if exceeds_cap(after) {
                    Err(WriteRefusal::SkippedOversize)
                } else {
                    Ok(())
                });
            }
        }
        let scan = self.scan()?;
        self.seed_model_usage(&scan);
        let used = scan.model_usage(model);
        if !exceeds_cap(used) {
            return Ok(Ok(()));
        }
        let after = self.evict_model_from_ledger(model, target)?.unwrap_or(used);
        Ok(if exceeds_cap(after) {
            Err(WriteRefusal::SkippedOversize)
        } else {
            Ok(())
        })
    }

    /// Evict the model's inactive manifests until the bytes only it occupies
    /// are at or below `target_bytes`, from the ledger's record of the root:
    /// the directory listing orders the records by recency, the store's
    /// eviction ranker orders the victims and the ledger prices them, so no
    /// manifest is parsed. A chain leaves from its tip, and a record with a
    /// descendant that stays is kept. Never removes another model's manifest.
    /// Returns the model's usage afterwards, or `None` when the listing and
    /// the ledger disagree, which drops the ledger. Callers hold `admission`.
    fn evict_model_from_ledger(
        &self,
        model_identity: &str,
        target_bytes: u64,
    ) -> Result<Option<u64>> {
        let keys = self.list_manifests()?;
        let Some((before, victims)) = self.model_budget.with_ledger(|ledger| {
            ledger.plan_model_eviction(
                model_identity,
                &keys,
                target_bytes,
                &|key| self.is_pinned(key),
                self.eviction_ranker.as_ref(),
            )
        }) else {
            return Ok(None);
        };
        let mut freeable = before;
        let mut evicted = 0usize;
        for victim in &victims {
            if freeable <= target_bytes {
                break;
            }
            let key = &victim.digest;
            // A reader may have pinned the record since the plan was made.
            // The figures of the victims after it assumed its removal, and
            // any of them may extend its chain, so the pass stops here.
            if self
                .remove_manifest_if_unpinned(
                    key,
                    "failed to evict manifest for its model budget",
                    true,
                )?
                .is_none()
            {
                break;
            }
            evicted += 1;
            freeable = freeable.saturating_sub(victim.freed);
            self.record_eviction(key);
        }
        if evicted == 0 {
            return Ok(Some(freeable));
        }
        self.remove_dangling_prefix_links()?;
        self.collect_unreferenced_segments()?;
        tracing::debug!(
            model_identity,
            evicted,
            freed_bytes = before.saturating_sub(freeable),
            remaining_bytes = freeable,
            target_bytes,
            "L3 per-model budget evicted the model's own records"
        );
        Ok(Some(freeable))
    }

    /// Parse every manifest once, recording what each occupies and references.
    /// Callers hold `admission`, so the result describes the root as of one
    /// instant; `list_manifests` returns newest first.
    fn scan(&self) -> Result<StoreScan> {
        self.model_budget.scans.fetch_add(1, Ordering::Relaxed);
        let keys = self.list_manifests()?;
        let mut manifests = Vec::with_capacity(keys.len());
        let mut objects: HashMap<String, ObjectShare> = HashMap::new();
        for key in &keys {
            let manifest = self
                .load_manifest(key)
                .with_context(|| format!("failed to scan manifest {key} for the model budgets"))?;
            let locations = self
                .packed
                .load_manifest_index(key, manifest.segments.len())?;
            let own_bytes = file_len(&self.manifest_path(key))
                .saturating_add(file_len(&self.packed.index_path(key)));
            let mut references = Vec::with_capacity(manifest.segments.len());
            for (segment, location) in manifest.segments.iter().zip(&locations) {
                let reference = self.object_reference(segment, location.as_ref());
                let share = objects
                    .entry(reference.0.clone())
                    .or_insert_with(|| ObjectShare {
                        bytes: reference.1,
                        refs: 0,
                        holder: Some(manifest.model_identity.clone()),
                    });
                share.refs += 1;
                if share.holder.as_deref() != Some(manifest.model_identity.as_str()) {
                    share.holder = None;
                }
                references.push(reference);
            }
            manifests.push(ScannedManifest {
                manifest,
                objects: references,
                own_bytes,
            });
        }
        Ok(StoreScan { manifests, objects })
    }

    /// The physical object a segment lives in, and its size: the whole pack
    /// for a packed segment, else the loose segment's own bytes.
    fn object_reference(
        &self,
        segment: &HandoffSegmentRef,
        location: Option<&PackedSegmentLocation>,
    ) -> ObjectRef {
        match location {
            Some(location) => (
                pack_object(location),
                file_len(&self.packed.pack_path(&location.pack_digest)),
            ),
            None => (segment.digest.clone(), segment.bytes),
        }
    }

    /// The references a manifest takes, for its commit to record.
    pub(super) fn manifest_references(&self, manifest: &HandoffManifest) -> Vec<ObjectRef> {
        manifest
            .segments
            .iter()
            .map(|segment| {
                let location = self.packed.location(&segment.digest);
                self.object_reference(segment, location.as_ref())
            })
            .collect()
    }

    /// The ledger's figure for a model; `None` once a change has made it due
    /// for a rescan.
    fn cached_model_usage(&self, model_identity: &str) -> Option<u64> {
        self.model_budget
            .with_ledger(|ledger| ledger.valid.then(|| ledger.usage_of(model_identity)))
    }

    /// Adopt a scan's figures for every model it found. Callers hold
    /// `admission`; the in-flight figures are this process's own and stay.
    fn seed_model_usage(&self, scan: &StoreScan) {
        self.model_budget.with_ledger(|ledger| {
            let mut usage = BTreeMap::new();
            let mut manifests = HashMap::with_capacity(scan.manifests.len());
            for scanned in &scan.manifests {
                let identity = &scanned.manifest.model_identity;
                *usage.entry(identity.clone()).or_default() += scanned.own_bytes;
                manifests.insert(
                    scanned.manifest.payload_digest.clone(),
                    LedgerManifest::new(
                        identity,
                        scanned.own_bytes,
                        scanned
                            .objects
                            .iter()
                            .map(|(object, _)| object.clone())
                            .collect(),
                        &LedgerRecord::from(&scanned.manifest),
                    ),
                );
            }
            for share in scan.objects.values() {
                if let Some(holder) = &share.holder {
                    *usage.entry(holder.clone()).or_default() += share.bytes;
                }
            }
            ledger.usage = usage;
            ledger.objects = scan.objects.clone();
            ledger.manifests = manifests;
            ledger.valid = true;
        });
    }

    /// A manifest is durable under its digest: its own `growth` and the
    /// objects it references are its model's, and the charge that held its
    /// pack in flight, when the write carried one, is settled as committed in
    /// the same step, so no reader sees the pack both reserved and recorded.
    pub(super) fn record_model_commit(
        &self,
        manifest: &HandoffManifest,
        growth: u64,
        references: &[ObjectRef],
        charge: Option<(u64, &[ObjectRef])>,
    ) {
        self.model_budget.with_ledger(|ledger| {
            if !ledger.valid {
                // The ledger is due for a rescan, which prices the committed
                // pack itself; only the in-flight figure is this process's
                // own to release.
                if let Some((bytes, objects)) = charge {
                    ledger.settle_charge(&manifest.model_identity, bytes, false, objects);
                }
                return;
            }
            ledger.record_commit(
                &manifest.model_identity,
                &LedgerRecord::from(manifest),
                growth,
                references,
            );
            if let Some((bytes, objects)) = charge {
                ledger.settle_charge(&manifest.model_identity, bytes, true, objects);
            }
        });
    }

    /// The manifest under `digest` left the root, taking its references with
    /// it. Callers hold `admission`.
    pub(super) fn record_eviction(&self, digest: &str) {
        self.model_budget.with_ledger(|ledger| {
            ledger.record_eviction(digest);
        });
    }

    /// Drop the kept figures. Called wherever a model's share of the store
    /// changed in a way the ledger cannot price; the next model-capped write
    /// rescans. Commits and evictions are priced and never come through here.
    pub(super) fn invalidate_model_usage(&self) {
        self.model_budget.with_ledger(ModelLedger::drop_figures);
    }

    /// Charge bytes to a model while they are written but not committed, so
    /// two of its writers cannot each pass admission against the same free
    /// cap. Released when the reservation or charge holding them settles.
    pub(super) fn charge_model_inflight(&self, model_identity: &str, bytes: u64) {
        self.model_budget
            .with_ledger(|ledger| ledger.charge_inflight(model_identity, bytes));
    }

    pub(super) fn release_model_inflight(&self, model_identity: &str, bytes: u64) {
        self.model_budget
            .with_ledger(|ledger| ledger.release_inflight(model_identity, bytes));
    }

    /// Settle a charge: its bytes leave the model's in-flight figure, and
    /// become the model's own only when the manifest naming them committed.
    /// Callers hold `admission`.
    pub(super) fn settle_model_charge(
        &self,
        model_identity: &str,
        bytes: u64,
        committed: bool,
        charge_objects: &[ObjectRef],
    ) {
        self.model_budget.with_ledger(|ledger| {
            ledger.settle_charge(model_identity, bytes, committed, charge_objects)
        })
    }

    fn model_inflight_bytes(&self, model_identity: &str) -> u64 {
        self.model_budget
            .with_ledger(|ledger| ledger.inflight_of(model_identity))
    }

    /// The ledger's figures for a model: its usage when valid, and the bytes
    /// its uncommitted writes hold.
    #[cfg(test)]
    pub(super) fn tracked_model_usage(&self, model_identity: &str) -> Option<(u64, u64)> {
        self.model_budget.with_ledger(|ledger| {
            ledger.valid.then(|| {
                (
                    ledger.usage_of(model_identity),
                    ledger.inflight_of(model_identity),
                )
            })
        })
    }

    /// The packs a write just published that no manifest references yet.
    pub(super) fn charge_objects(
        &self,
        digests: &[String],
        fresh: &[bool],
        new_bytes: u64,
    ) -> Vec<ObjectRef> {
        let Some(pack) = digests
            .iter()
            .zip(fresh)
            .filter(|(_, fresh)| **fresh)
            .find_map(|(digest, _)| self.packed.location(digest))
        else {
            return Vec::new();
        };
        vec![(pack_object(&pack), new_bytes)]
    }
}

fn pack_object(location: &PackedSegmentLocation) -> String {
    format!("pack:{}", location.pack_digest)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::LruEvictionRanker;

    /// A record the ledger cannot weigh and that begins no chain.
    fn record(digest: &str) -> LedgerRecord<'_> {
        LedgerRecord {
            digest,
            payload_bytes: 0,
            token_count: 0,
            chain_depth: 0,
            parent: None,
        }
    }

    #[test]
    fn low_water_follows_the_cap_and_the_requested_percentage() {
        let cap = NonZeroU64::new(20_000).unwrap();
        let default = ModelLimits {
            budget_bytes: Some(cap),
            low_water_percent: None,
        };
        assert_eq!(default.low_water_bytes(), Some(15_000));
        let from_budget = ModelLimits::from(skippy_protocol::ModelDiskBudget {
            budget_bytes: cap,
            low_water: skippy_protocol::LowWaterPercent::DEFAULT,
        });
        assert_eq!(from_budget.low_water_bytes(), Some(15_000));
        let half = ModelLimits {
            budget_bytes: Some(cap),
            low_water_percent: Some(NonZeroU8::new(50).unwrap()),
        };
        assert_eq!(half.low_water_bytes(), Some(10_000));
        // A percentage above the default cannot low-water above the cap.
        let whole = ModelLimits {
            budget_bytes: Some(cap),
            low_water_percent: NonZeroU8::new(100),
        };
        assert_eq!(whole.low_water_bytes(), Some(20_000));
        let without_cap = ModelLimits {
            budget_bytes: None,
            low_water_percent: Some(NonZeroU8::new(50).unwrap()),
        };
        assert_eq!(without_cap.low_water_bytes(), None);
    }

    #[test]
    fn a_ledger_prices_commits_evictions_and_charges_without_a_rescan() {
        let mut ledger = ModelLedger {
            valid: true,
            ..ModelLedger::default()
        };
        // A is seeded with one manifest and a pack it alone references.
        ledger.record_commit("A", &record("a1"), 100, &[("pack:a".into(), 1_000)]);
        assert_eq!(ledger.usage_of("A"), 1_100);
        // A's writer holds a second pack in flight: reserved, not yet usage.
        ledger.charge_inflight("A", 500);
        assert_eq!(ledger.usage_of("A"), 1_100);
        assert_eq!(ledger.inflight_of("A"), 500);
        // The manifest naming it lands and the charge settles in one step:
        // the pack is counted once.
        ledger.record_commit("A", &record("a2"), 50, &[("pack:b".into(), 500)]);
        ledger.settle_charge("A", 500, true, &[("pack:b".into(), 500)]);
        assert_eq!(ledger.usage_of("A"), 1_650);
        assert_eq!(ledger.inflight_of("A"), 0);
        // An abandoned pack releases its reservation and adds nothing.
        ledger.charge_inflight("A", 300);
        ledger.settle_charge("A", 300, false, &[("pack:c".into(), 300)]);
        assert_eq!(ledger.usage_of("A"), 1_650);
        assert_eq!(ledger.inflight_of("A"), 0);
        assert!(!ledger.objects.contains_key("pack:c"));
        // A committed pack whose manifest has not been recorded yet waits
        // with no references.
        ledger.charge_inflight("A", 400);
        ledger.settle_charge("A", 400, true, &[("pack:d".into(), 400)]);
        assert_eq!(ledger.usage_of("A"), 2_050);
        ledger.record_commit("A", &record("a3"), 50, &[("pack:d".into(), 400)]);
        assert_eq!(ledger.usage_of("A"), 2_100);
        assert_eq!(ledger.objects["pack:d"].refs, 1);
        assert_shared_pack_eviction(&mut ledger);
    }

    fn assert_shared_pack_eviction(ledger: &mut ModelLedger) {
        // B references A's first pack: it belongs to neither alone.
        ledger.record_commit("B", &record("b1"), 80, &[("pack:a".into(), 1_000)]);
        assert_eq!(ledger.usage_of("A"), 1_100);
        assert_eq!(ledger.usage_of("B"), 80);
        // Evicting A's first manifest frees only its own bytes while B still
        // references the pack; evicting B's manifest then frees the pack.
        assert!(ledger.record_eviction("a1"));
        assert_eq!(ledger.usage_of("A"), 1_000);
        assert_eq!(ledger.objects["pack:a"].refs, 1);
        assert!(ledger.record_eviction("b1"));
        assert_eq!(ledger.usage_of("B"), 0);
        assert!(!ledger.objects.contains_key("pack:a"));
        // A record the ledger never saw cannot be priced: the figures go.
        assert!(!ledger.record_eviction("missing"));
        assert!(!ledger.valid);
        assert!(ledger.manifests.is_empty());
    }

    #[test]
    fn an_eviction_plan_walks_the_models_own_records_oldest_first() {
        let mut ledger = ModelLedger {
            valid: true,
            ..ModelLedger::default()
        };
        // Newest first, as the directory lists them: a2 and a3 share a pack
        // with b1; a1 holds a pack of its own.
        ledger.record_commit("A", &record("a3"), 30, &[("pack:shared".into(), 900)]);
        ledger.record_commit("B", &record("b1"), 10, &[("pack:shared".into(), 900)]);
        ledger.record_commit("A", &record("a2"), 20, &[("pack:a".into(), 500)]);
        ledger.record_commit("A", &record("a1"), 10, &[("pack:a".into(), 500)]);
        let keys = ["a3", "b1", "a2", "a1"].map(String::from);
        // Usage: A holds a3, a2, a1 and pack:a alone: 30 + 20 + 10 + 500 =
        // 560; the shared pack is nobody's.
        assert_eq!(ledger.usage_of("A"), 560);
        // Down to 100 from 560, oldest first: a1 frees only its own 10 while
        // a2 still references pack:a; a2 then frees 20 and, with pack:a out
        // of references, its 500. That reaches 30, so a3 and b1 stay.
        let (before, victims) = ledger
            .plan_model_eviction("A", &keys, 100, &|_| false, &LruEvictionRanker)
            .expect("the listing matches the ledger");
        assert_eq!(before, 560);
        let order: Vec<&str> = victims
            .iter()
            .map(|victim| victim.digest.as_str())
            .collect();
        assert_eq!(order, ["a1", "a2"]);
        assert_eq!(
            victims
                .iter()
                .map(|victim| victim.freed)
                .collect::<Vec<_>>(),
            [10, 520]
        );
        // A pinned oldest record is passed over and keeps pack:a charged to
        // A while it lives: a2 then frees only its own 20, a3 its 30, and the
        // pass cannot reach the target.
        let (after, victims) = ledger
            .plan_model_eviction("A", &keys, 100, &|key| key == "a1", &LruEvictionRanker)
            .expect("the listing matches the ledger");
        assert_eq!(after, 560);
        let order: Vec<&str> = victims
            .iter()
            .map(|victim| victim.digest.as_str())
            .collect();
        assert_eq!(order, ["a2", "a3"]);
        assert_eq!(
            victims
                .iter()
                .map(|victim| victim.freed)
                .collect::<Vec<_>>(),
            [20, 30]
        );
        // A manifest on disk the ledger holds no record for drops it.
        let stray = ["a3", "b1", "a2", "a1", "stray"].map(String::from);
        assert!(
            ledger
                .plan_model_eviction("A", &stray, 0, &|_| false, &LruEvictionRanker)
                .is_none()
        );
        assert!(!ledger.valid);
    }

    #[test]
    fn an_eviction_plan_follows_the_ranker_and_keeps_a_parent_while_its_tip_stays() {
        /// Largest payload first; ties go to the least recently used.
        #[derive(Debug)]
        struct LargestFirstRanker;
        impl L3EvictionRanker for LargestFirstRanker {
            fn rank_victims(&self, candidates: &mut [L3EvictionCandidate]) {
                candidates.sort_by(|left, right| {
                    right
                        .payload_bytes
                        .cmp(&left.payload_bytes)
                        .then_with(|| left.recency_rank.cmp(&right.recency_rank))
                });
            }
        }

        /// Names records the store does not hold, as a faulty ranker might.
        #[derive(Debug)]
        struct ForgettingRanker;
        impl L3EvictionRanker for ForgettingRanker {
            fn rank_victims(&self, candidates: &mut [L3EvictionCandidate]) {
                for candidate in candidates.iter_mut() {
                    candidate.payload_digest = String::new();
                }
            }
        }

        let mut ledger = ModelLedger {
            valid: true,
            ..ModelLedger::default()
        };
        // Oldest first: `root` began a chain `tip` extends, sharing its pack;
        // `big` stands alone with the largest payload.
        let root = LedgerRecord {
            digest: "root",
            payload_bytes: 1_000,
            token_count: 100,
            chain_depth: 0,
            parent: None,
        };
        let tip = LedgerRecord {
            digest: "tip",
            payload_bytes: 1_000,
            token_count: 200,
            chain_depth: 1,
            parent: Some("root"),
        };
        let big = LedgerRecord {
            digest: "big",
            payload_bytes: 4_000,
            token_count: 300,
            chain_depth: 0,
            parent: None,
        };
        ledger.record_commit("A", &root, 10, &[("pack:root".into(), 1_000)]);
        ledger.record_commit(
            "A",
            &tip,
            10,
            &[("pack:root".into(), 1_000), ("pack:tip".into(), 1_000)],
        );
        ledger.record_commit("A", &big, 20, &[("pack:big".into(), 2_000)]);
        let keys = ["big", "tip", "root"].map(String::from);
        assert_eq!(ledger.usage_of("A"), 4_040);
        let ranker = LargestFirstRanker;
        // Largest first. While the tip is pinned its parent stays, so only
        // `big` can leave.
        let (before, victims) = ledger
            .plan_model_eviction("A", &keys, 0, &|key| key == "tip", &ranker)
            .expect("the listing matches the ledger");
        assert_eq!(before, 4_040);
        assert_eq!(digests(&victims), ["big"]);
        assert_eq!(freed(&victims), [2_020]);
        // Released, the chain leaves from its tip after `big`: the tip frees
        // its own pack while `root` still references theirs, then `root`
        // frees it.
        let (_, victims) = ledger
            .plan_model_eviction("A", &keys, 0, &|_| false, &ranker)
            .expect("the listing matches the ledger");
        assert_eq!(digests(&victims), ["big", "tip", "root"]);
        assert_eq!(freed(&victims), [2_020, 1_010, 1_010]);
        // A ranker that names nothing the store holds falls back to
        // oldest-first LRU, the chain still leaving from its tip where its
        // root was preferred.
        let (_, victims) = ledger
            .plan_model_eviction("A", &keys, 0, &|_| false, &ForgettingRanker)
            .expect("the listing matches the ledger");
        assert_eq!(digests(&victims), ["tip", "root", "big"]);
        assert_eq!(freed(&victims), [1_010, 1_010, 2_020]);
    }

    fn digests(victims: &[ModelVictim]) -> Vec<&str> {
        victims
            .iter()
            .map(|victim| victim.digest.as_str())
            .collect()
    }

    fn freed(victims: &[ModelVictim]) -> Vec<u64> {
        victims.iter().map(|victim| victim.freed).collect()
    }
}
