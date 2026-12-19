//! The L3 tier under the radix cache.
//!
//! `UnifiedRadixCache` holds `ExactStatePayload` entries in RAM (L1/L2);
//! this tier gives them a durable floor: spill a payload under its prefix
//! identity when the radix cache evicts it, and fill it back from local disk
//! on a radix miss. A later peer source may supply the same manifest/segment
//! format, but it must commit through the local manager before this tier can
//! fill it. State never crosses a numerical-identity boundary: spills stamp
//! both model and exact-state identities, and fills require both.

use std::sync::atomic::Ordering;

mod chained;
mod spill_payload;
mod spill_segments;
use chained::ChainedSpill;
use chained::inherited_parent_segments;
use spill_payload::SpillPayload;

#[cfg(test)]
use crate::l3::SegmentCodecIdentity;
use anyhow::{Context, Result, bail, ensure};
use serde::Serialize;

use crate::l3::{
    HandoffManifest, HandoffSegmentRef, HandoffSegmentStore, MANIFEST_VERSION, ModelCharge,
    PayloadCodec, PayloadGeometry, StoreLimits, StoreUsage, segment_digest,
};
use crate::manager::{
    BenefitRestoreObservation, L3ActivitySnapshot, L3CacheManager, L3EffectiveStatus,
};
use crate::payload::{ExactStatePayload, ExactStatePayloadKind};
use crate::policy::{CostSample, EntryKey, SegmentId};

/// Everything the status contract needs from the tier, in one read.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct L3Status {
    pub model_identity: String,
    pub state_identity: String,
    pub effective: L3EffectiveStatus,
    pub format_version: u32,
    pub usage: StoreUsage,
    /// Manifests stamped with this tier's identity: what a restart can reuse.
    pub restorable_manifests: u64,
    pub restorable_tokens: u64,
    pub namespaces: u64,
    pub activity: L3ActivitySnapshot,
}

/// Key an L3 entry by the radix coordinates that identify it in RAM: the
/// namespace (which already binds the numerical stage identity) and the
/// exact token path.
pub fn l3_prefix_key(namespace: &str, token_ids: &[i32]) -> String {
    let mut hasher = l3_prefix_hasher(namespace);
    hash_l3_tokens(&mut hasher, token_ids);
    format!("blake3:{}", hasher.finalize().to_hex())
}

fn l3_prefix_hasher(namespace: &str) -> blake3::Hasher {
    let mut hasher = blake3::Hasher::new();
    hasher.update(b"l3-prefix-key-v1");
    hasher.update(namespace.as_bytes());
    hasher
}

fn hash_l3_tokens(hasher: &mut blake3::Hasher, token_ids: &[i32]) {
    let mut encoded = [0; 4096];
    for tokens in token_ids.chunks(encoded.len() / size_of::<i32>()) {
        for (bytes, token) in encoded.as_chunks_mut::<4>().0.iter_mut().zip(tokens) {
            *bytes = token.to_le_bytes();
        }
        hasher.update(&encoded[..size_of_val(tokens)]);
    }
}

/// The namespace's own index key.
pub fn l3_namespace_key(namespace: &str) -> String {
    let mut hasher = blake3::Hasher::new();
    hasher.update(b"l3-namespace-key-v1");
    hasher.update(namespace.as_bytes());
    format!("blake3:{}", hasher.finalize().to_hex())
}

fn benefit_entry_key(namespace: &str, token_ids: &[i32]) -> EntryKey {
    let digest = blake3::hash(l3_prefix_key(namespace, token_ids).as_bytes());
    u64::from_le_bytes(digest.as_bytes()[..8].try_into().expect("eight-byte key"))
}

fn benefit_segment_id(digest: &str) -> SegmentId {
    let digest = blake3::hash(digest.as_bytes());
    u64::from_le_bytes(
        digest.as_bytes()[..8]
            .try_into()
            .expect("eight-byte segment id"),
    )
}

/// A located entry: the cheap index-probe result, addressing exactly one
/// recorded manifest. Splitting locate from load lets callers single-flight
/// the expensive load on the entry itself (namespace + recorded length +
/// manifest key) rather than on the query's shape.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct L3Location {
    pub namespace_key: String,
    pub prefix_key: String,
    pub token_count: u64,
    /// Manifest key (payload digest) — the identity of the physical entry;
    /// the correct single-flight claim key.
    pub manifest_key: String,
    /// Format version of the located manifest: the layout its segments were
    /// cut with, which a record chained onto it must name.
    pub manifest_version: u32,
    /// Metadata copied from the located manifest so the runtime can reject an
    /// incompatible native page descriptor before reading segment bytes.
    pub kv_desc_json: Option<String>,
    pub kv_bytes: u64,
    pub native_kv_passthrough: bool,
    pub cachegen_kv: bool,
    pub kv_decoded_bytes: u64,
}

/// A successful fill from the tier.
pub struct L3Fill {
    pub payload: ExactStatePayload,
    /// How many of the query's leading tokens the filled state covers — the
    /// length the entry was recorded at, which may be shorter than the
    /// query (longest-recorded-prefix semantics, mirroring the radix).
    pub token_count: u64,
    pub kv_desc_json: Option<String>,
    pub payload_bytes: u64,
    pub cachegen_kv: bool,
    /// Whether the record was written as a delta of a durable ancestor. Its
    /// bytes are keyed by a chain digest rather than the BLAKE3 of the
    /// assembled payload, so no tier that verifies by that hash takes it.
    pub chained: bool,
    /// How many records precede this one in its delta chain; zero for a
    /// complete write. Each one is a segment set the restore reads through.
    pub chain_depth: u16,
    pub kv_decoded_bytes: u64,
}

/// The shape of a durable record a restore would read, as its manifest
/// tells: what a cost model needs to price the restore against the prefill
/// it saves, without reading a segment.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct L3RestoreShape {
    /// Bytes the restore brings into memory: the assembled payload, or for
    /// a CacheGen KV envelope the decoded KV plus the recurrent state.
    pub bytes: u64,
    /// How many records precede this one in its delta chain; zero for a
    /// complete write.
    pub chain_depth: u16,
}

impl L3RestoreShape {
    fn of(manifest: &HandoffManifest) -> Self {
        let bytes = if manifest.uses_cachegen_kv() {
            manifest
                .kv_decoded_bytes
                .saturating_add(manifest.recurrent_bytes)
        } else {
            manifest.total_bytes
        };
        Self {
            bytes,
            chain_depth: manifest.chain_depth(),
        }
    }
}

/// The durable record a delta extends, as the capture side located it.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct ChainRef {
    /// Manifest key of the parent record.
    pub parent_payload_digest: String,
    /// Tokens the parent record holds.
    pub parent_token_count: u64,
    /// Format version of the parent manifest.
    pub parent_version: u32,
}

/// A captured delta with the record it extends: what a chained spill needs
/// beyond the payload itself.
#[derive(Debug, Clone, Copy)]
pub struct ChainedDelta<'a> {
    /// Geometry of the captured bytes: the rows from the capture start to the
    /// end of the prefix and the whole recurrent tail.
    pub delta: &'a PayloadGeometry,
    /// The located ancestor, already verified to hold whole windows.
    pub parent: &'a ChainRef,
}

impl ChainRef {
    pub fn for_ancestor(location: &L3Location) -> Self {
        Self {
            parent_payload_digest: location.manifest_key.clone(),
            parent_token_count: location.token_count,
            parent_version: location.manifest_version,
        }
    }
}

/// Encoded KV component supplied by the serving worker. The calibration
/// digest binds the archive's lossy numerical representation in the manifest.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CacheGenKvPayload {
    pub archive: Vec<u8>,
    pub decoded_len: u64,
    pub calibration_digest: String,
}

struct SpillOptions<'a> {
    kv_desc_json: Option<String>,
    geometry: Option<&'a PayloadGeometry>,
    cost: Option<CostSample>,
    cachegen: Option<CacheGenKvPayload>,
    /// The record a ranged payload extends.
    chain: Option<&'a ChainRef>,
}

pub struct L3Tier {
    manager: L3CacheManager,
    model_identity: String,
    state_identity: String,
    segment_bytes: usize,
}

impl L3Tier {
    /// Open a tier capped by `budget_bytes` with no free-space reserve.
    /// Prefer [`Self::open_with_limits`].
    pub fn open(
        root: impl Into<std::path::PathBuf>,
        budget_bytes: u64,
        state_identity: String,
        segment_bytes: usize,
    ) -> Result<Self> {
        Self::open_with_limits(
            root,
            StoreLimits::new(budget_bytes, 0),
            state_identity,
            segment_bytes,
        )
    }

    pub fn open_with_limits(
        root: impl Into<std::path::PathBuf>,
        limits: StoreLimits,
        state_identity: String,
        segment_bytes: usize,
    ) -> Result<Self> {
        let manager = L3CacheManager::acquire(root.into(), limits)?;
        Ok(manager.tier(state_identity, segment_bytes))
    }

    pub fn open_with_identities(
        root: impl Into<std::path::PathBuf>,
        limits: StoreLimits,
        model_identity: String,
        state_identity: String,
        segment_bytes: usize,
    ) -> Result<Self> {
        let manager = L3CacheManager::acquire(root.into(), limits)?;
        Ok(manager.tier_for_model(model_identity, state_identity, segment_bytes))
    }

    pub(crate) fn from_manager(
        manager: L3CacheManager,
        model_identity: String,
        state_identity: String,
        segment_bytes: usize,
    ) -> Self {
        Self {
            manager,
            model_identity,
            state_identity,
            segment_bytes: segment_bytes.max(1),
        }
    }

    pub fn store(&self) -> &HandoffSegmentStore {
        self.manager.store()
    }

    pub fn manager(&self) -> &L3CacheManager {
        &self.manager
    }

    pub fn state_identity(&self) -> &str {
        &self.state_identity
    }

    pub fn model_identity(&self) -> &str {
        &self.model_identity
    }

    /// Point-in-time activity counters.
    pub fn activity(&self) -> L3ActivitySnapshot {
        self.manager.activity_snapshot()
    }

    /// Whether this prefix has an in-memory probation/admission history.
    /// Callers use this to re-export an L1 hit only when the hit can promote
    /// a probationary entry into durable storage.
    pub fn benefit_tracks_prefix(&self, namespace: &str, token_ids: &[i32]) -> bool {
        self.manager
            .benefit_tracks(benefit_entry_key(namespace, token_ids))
    }

    /// Build a comparable serving cost once this stage has observed at least
    /// one real L3 restore. Until then callers fall back to LRU write-through.
    pub fn benefit_candidate_cost(&self, cold_prefill_cost: Option<f64>) -> Option<CostSample> {
        self.manager
            .benefit_candidate_cost(&self.state_identity, cold_prefill_cost)
    }

    /// Feed an executed durable restore into both the stage restore-cost EWMA
    /// and the per-entry reuse history.
    pub fn benefit_observe_l3_restore(
        &self,
        namespace: &str,
        token_ids: &[i32],
        location: &L3Location,
        cold_prefill_cost: Option<f64>,
        restore_cost: f64,
    ) {
        let Ok(manifest) = self.store().load_manifest(&location.manifest_key) else {
            return;
        };
        let shared = manifest
            .segments
            .iter()
            .map(|segment| (benefit_segment_id(&segment.digest), segment.bytes))
            .collect();
        self.manager
            .benefit_observe_restore(BenefitRestoreObservation {
                state_identity: self.state_identity.clone(),
                key: benefit_entry_key(namespace, token_ids),
                manifest: location.manifest_key.clone(),
                exclusive_bytes: 0,
                shared,
                cold_prefill_cost,
                restore_cost,
            });
    }

    /// Record an L1 recurrence for a probationary durable candidate. `true`
    /// means the caller should enqueue its existing RAM payload for L3.
    pub fn benefit_observe_memory_hit(
        &self,
        namespace: &str,
        token_ids: &[i32],
        cold_prefill_cost: Option<f64>,
    ) -> bool {
        self.manager.benefit_observe_memory_hit(
            &self.state_identity,
            benefit_entry_key(namespace, token_ids),
            cold_prefill_cost,
        )
    }

    /// The full status snapshot. One pass over the manifests; safe to call
    /// while serving, since it takes no lock a request path holds.
    pub fn status(&self) -> Result<L3Status> {
        let (restorable_manifests, restorable_tokens, _) = self.restorable_summary()?;
        Ok(L3Status {
            model_identity: self.model_identity.clone(),
            state_identity: self.state_identity.clone(),
            effective: self.manager.effective_status(),
            format_version: MANIFEST_VERSION,
            usage: self.store().usage()?,
            restorable_manifests: restorable_manifests as u64,
            restorable_tokens,
            namespaces: self.store().namespace_count()?,
            activity: self.activity(),
        })
    }

    /// Spill a radix payload under its (namespace, token-path) coordinates.
    /// Returns the manifest key. Entries at many lengths coexist — each is a
    /// complete state for its own length, which is what longest-prefix fill
    /// leans on.
    ///
    /// Zero-byte payloads are refused: a dense family whose native KV export
    /// was unavailable would otherwise spill nothing and restore as a bare
    /// position advance over missing state.
    pub fn spill(
        &self,
        namespace: &str,
        token_ids: &[i32],
        payload: &ExactStatePayload,
        kv_desc_json: Option<String>,
        geometry: Option<&PayloadGeometry>,
    ) -> Result<String> {
        self.spill_with_cost(namespace, token_ids, payload, kv_desc_json, geometry, None)?
            .context("LRU fallback unexpectedly declined an L3 spill")
    }

    /// Offer a serving-path spill to benefit admission. A measured cost keeps
    /// a first-seen entry in RAM probation and returns `None`; recurrence can
    /// promote it. Missing measurements preserve the established LRU
    /// write-through behavior.
    pub fn spill_with_cost(
        &self,
        namespace: &str,
        token_ids: &[i32],
        payload: &ExactStatePayload,
        kv_desc_json: Option<String>,
        geometry: Option<&PayloadGeometry>,
        cost: Option<CostSample>,
    ) -> Result<Option<String>> {
        let _operation = self.manager.operation_guard();
        let result = self.spill_inner(
            namespace,
            token_ids,
            payload,
            SpillOptions {
                kv_desc_json,
                geometry,
                cost,
                cachegen: None,
                chain: None,
            },
        );
        if let Err(error) = &result {
            self.manager.activity_counters().record_error(error);
        }
        result
    }

    /// Spill a payload captured beyond the record `chain` names: only the
    /// bytes the parent does not already hold are written, and the committed
    /// manifest lists the parent's segments ahead of them under a key that
    /// chains the new ones to the parent's.
    pub fn spill_chained_with_cost(
        &self,
        namespace: &str,
        token_ids: &[i32],
        payload: &ExactStatePayload,
        kv_desc_json: String,
        chained: ChainedDelta<'_>,
        cost: Option<CostSample>,
    ) -> Result<Option<String>> {
        let _operation = self.manager.operation_guard();
        let result = self.spill_inner(
            namespace,
            token_ids,
            payload,
            SpillOptions {
                kv_desc_json: Some(kv_desc_json),
                geometry: Some(chained.delta),
                cost,
                cachegen: None,
                chain: Some(chained.parent),
            },
        );
        if let Err(error) = &result {
            self.manager.activity_counters().record_error(error);
        }
        result
    }

    /// Persist a CacheGen archive plus the payload's exact recurrent tail.
    /// The archive is already encoded on the background serving worker.
    pub fn spill_cachegen_with_cost(
        &self,
        namespace: &str,
        token_ids: &[i32],
        payload: &ExactStatePayload,
        kv_desc_json: String,
        cachegen: CacheGenKvPayload,
        cost: Option<CostSample>,
    ) -> Result<Option<String>> {
        let _operation = self.manager.operation_guard();
        let result = self.spill_inner(
            namespace,
            token_ids,
            payload,
            SpillOptions {
                kv_desc_json: Some(kv_desc_json),
                geometry: None,
                cost,
                cachegen: Some(cachegen),
                chain: None,
            },
        );
        if let Err(error) = &result {
            self.manager.activity_counters().record_error(error);
        }
        result
    }

    fn spill_inner(
        &self,
        namespace: &str,
        token_ids: &[i32],
        payload: &ExactStatePayload,
        options: SpillOptions<'_>,
    ) -> Result<Option<String>> {
        let SpillOptions {
            kv_desc_json,
            geometry,
            cost,
            mut cachegen,
            chain,
        } = options;
        // A ranged payload is a delta and is only ever written onto the
        // ancestor it was captured against; neither is meaningful alone.
        ensure!(
            chain.is_some() == payload.capture_from_token().is_some(),
            "a chained spill takes only a payload captured beyond its parent, and only a chained spill takes one"
        );
        let token_count = token_ids.len() as u64;
        let wire = SpillPayload::new(payload, cachegen.as_mut(), kv_desc_json.as_deref())?;
        let kv_decoded_bytes = wire.decoded_kv_bytes;
        let kv_bytes = wire.kv_bytes();
        let recurrent_bytes = wire.recurrent_bytes();
        let benefit_key = benefit_entry_key(namespace, token_ids);

        let mut manifest = HandoffManifest::new_for_model(
            self.model_identity.clone(),
            self.state_identity.clone(),
            payload.kind().as_str().to_string(),
        );
        manifest.total_bytes = wire.len() as u64;
        manifest.payload_digest = wire.digest();
        manifest.kv_bytes = kv_bytes;
        manifest.kv_decoded_bytes = kv_decoded_bytes;
        manifest.recurrent_bytes = recurrent_bytes;
        let cachegen_kv = cachegen.is_some();
        if cachegen_kv {
            manifest.codec = Some(PayloadCodec::cachegen_kv_envelope());
        }
        let native_kv_passthrough = !cachegen_kv
            && payload.kind() == ExactStatePayloadKind::KvRecurrent
            && kv_bytes > 0
            && kv_desc_json
                .as_deref()
                .is_some_and(|descriptor| !descriptor.trim().is_empty());
        manifest.kv_desc_json = kv_desc_json;
        manifest.token_count = token_count;
        // Cut on the payload's own geometry when the caller knows it, so a
        // longer prefix reuses the segments of the shorter one it extends. A
        // geometry that does not describe these exact bytes is ignored rather
        // than trusted: mis-cutting would still reassemble, but silently write
        // the whole payload again every turn.
        let geometry = self.usable_geometry(
            geometry,
            wire.len() as u64,
            kv_bytes,
            native_kv_passthrough,
            cachegen_kv,
        );
        // A chained spill inherits its parent's segments and writes only the
        // delta's cuts; its key is the chain digest, not the BLAKE3 of bytes
        // it does not store. The plan holds the parent pinned until this
        // spill returns.
        let (cuts, chained) = match chain {
            Some(chain) => {
                let from_token = payload
                    .capture_from_token()
                    .context("chained spill of a whole payload")?;
                let delta = geometry.filter(|_| native_kv_passthrough).context(
                    "chained spill of a payload that is not a window-cut native KV page",
                )?;
                let plan = ChainedSpill::plan(
                    self.store(),
                    chain,
                    &manifest,
                    delta,
                    from_token,
                    self.segment_bytes as u64,
                )?;
                (plan.new_cuts().to_vec(), Some(plan))
            }
            None => (
                spill_segments::SpillSegmentPlan {
                    segment_bytes: self.segment_bytes as u64,
                    kv_bytes,
                    recurrent_bytes,
                    native_kv: native_kv_passthrough,
                    cachegen: cachegen.as_ref(),
                }
                .cuts(geometry),
                None,
            ),
        };
        let segment_views = cuts
            .iter()
            .map(|cut| wire.segment(cut.offset, cut.len, self.segment_bytes.max(1)))
            .collect::<Result<Vec<_>>>()?;
        let segment_slices = segment_views
            .iter()
            .map(std::ops::Deref::deref)
            .collect::<Vec<_>>();
        let new_digests = segment_slices
            .iter()
            .map(|bytes| segment_digest(bytes))
            .collect::<Vec<_>>();
        match chained.as_ref() {
            Some(plan) => {
                plan.finish(&new_digests, &mut manifest)?;
            }
            None => {
                manifest.segments = cuts
                    .iter()
                    .zip(&new_digests)
                    .enumerate()
                    .map(|(index, (cut, digest))| HandoffSegmentRef {
                        index: index as u32,
                        offset: cut.offset,
                        bytes: cut.len,
                        digest: digest.clone(),
                        codec_identity: Some(cut.representation.identity(cut.len)),
                        meta_json: (!cut.label.is_empty()).then(|| cut.label.clone()),
                    })
                    .collect();
            }
        }
        if !self.admit_benefit(benefit_key, &manifest, cost, wire.len() as u64)? {
            return Ok(None);
        }
        // The charge stays alive until the manifest has committed, like the
        // holds below, so this model's other writers see the pack against
        // its cap in the meantime; the commit then settles it as the model's
        // own bytes, and a commit that does not land releases it.
        let (stored_segments, mut model_charge) = match self
            .store()
            .try_put_segments_for_model(&segment_slices, &self.model_identity)
        {
            Ok(Ok(split)) => split,
            Ok(Err(refusal)) => {
                self.manager.record_write_refusal(refusal);
                bail!("cannot store packed segments: {}", refusal.reason());
            }
            Err(error) => {
                self.manager.record_storage_error();
                return Err(error);
            }
        };
        let mut new_bytes = 0u64;
        // Held until after the commit below: until the manifest names them
        // these segments are unreferenced, and an eviction triggered by
        // another writer would collect them mid-build.
        let mut held = Vec::with_capacity(stored_segments.len());
        for stored in stored_segments {
            if stored.put.new {
                new_bytes = new_bytes.saturating_add(stored.put.bytes);
            }
            held.push(stored);
        }
        // The manifest stays pinned until the prefix link is published: the
        // link reservation can evict on a near-full store, and an eviction
        // that removed the just-committed manifest in that gap would leave
        // the link pointing at nothing.
        let manifest_pin = self.store().pin(&manifest.payload_digest);
        self.commit_manifest(&manifest, &mut model_charge)?;
        if let Err(error) = self.store().link_prefix(
            &l3_namespace_key(namespace),
            token_count,
            &l3_prefix_key(namespace, token_ids),
            &manifest.payload_digest,
        ) {
            self.manager.record_storage_error();
            return Err(error);
        }
        drop(manifest_pin);
        drop(held);
        drop(chained);
        self.manager
            .activity_counters()
            .writes
            .fetch_add(1, Ordering::Relaxed);
        self.manager
            .activity_counters()
            .bytes_written
            .fetch_add(new_bytes, Ordering::Relaxed);
        self.manager.record_successful_write();
        self.manager
            .benefit_record_manifest(benefit_key, manifest.payload_digest.clone());
        Ok(Some(manifest.payload_digest))
    }

    /// The caller's geometry when it describes exactly the bytes being
    /// written and, for a native KV page, agrees on where the KV ends. A
    /// geometry that does not is ignored rather than trusted: mis-cutting
    /// would still reassemble, but silently write the whole payload again
    /// every turn.
    fn usable_geometry<'a>(
        &self,
        geometry: Option<&'a PayloadGeometry>,
        payload_bytes: u64,
        kv_bytes: u64,
        native_kv_passthrough: bool,
        cachegen_kv: bool,
    ) -> Option<&'a PayloadGeometry> {
        if cachegen_kv {
            return None;
        }
        geometry.filter(|geometry| {
            let geometry_kv_bytes = geometry.total_bytes().saturating_sub(geometry.tail_bytes);
            let matches = geometry.matches(payload_bytes)
                && (!native_kv_passthrough || geometry_kv_bytes == kv_bytes);
            if !matches {
                self.manager
                    .activity_counters()
                    .geometry_rejected
                    .fetch_add(1, Ordering::Relaxed);
            }
            matches
        })
    }

    /// Whether benefit admission accepts this spill: a measured cost keeps a
    /// first-seen entry in RAM probation and declines it; recurrence can
    /// promote it. Missing measurements preserve the established write-through
    /// behaviour. `write_bytes` is what the spill stores, which for a chained
    /// record is the delta alone.
    fn admit_benefit(
        &self,
        benefit_key: EntryKey,
        manifest: &HandoffManifest,
        cost: Option<CostSample>,
        write_bytes: u64,
    ) -> Result<bool> {
        let exclusive_bytes = serde_json::to_vec(manifest)
            .map(|bytes| bytes.len() as u64)
            .unwrap_or_default();
        let shared = manifest
            .segments
            .iter()
            .map(|segment| (benefit_segment_id(&segment.digest), segment.bytes))
            .collect::<Vec<_>>();
        if !self
            .manager
            .benefit_should_persist(benefit_key, exclusive_bytes, shared, cost)
        {
            return Ok(false);
        }
        self.manager
            .benefit_prepare_write(benefit_key, write_bytes.saturating_add(exclusive_bytes))
    }

    /// Commit the manifest together with the charge for the pack it names,
    /// and record a refusal or a storage error against the manager's
    /// effective state. The caller holds the pin that keeps the manifest
    /// from being evicted while it lands and is linked. The charge is
    /// released when this returns anything but success; after a successful
    /// commit the manifest's bytes are on disk whether or not its prefix
    /// link lands, so they count as the model's.
    fn commit_manifest(
        &self,
        manifest: &HandoffManifest,
        model_charge: &mut ModelCharge<'_>,
    ) -> Result<()> {
        match self
            .store()
            .try_commit_with_model_charge(manifest, model_charge)
        {
            Ok(Ok(())) => Ok(()),
            Ok(Err(refusal)) => {
                self.manager.record_write_refusal(refusal);
                bail!(
                    "cannot commit manifest {}: {}",
                    manifest.payload_digest,
                    refusal.reason()
                );
            }
            Err(error) => {
                self.manager.record_storage_error();
                Err(error)
            }
        }
    }

    /// The window height, in tokens, this tier cuts a page to whose widest
    /// row is `widest_row_bytes`: the window size a delta captured for this
    /// tier must end on. See [`PayloadGeometry::window_tokens`].
    pub fn window_tokens(&self, widest_row_bytes: u64) -> u64 {
        PayloadGeometry::window_tokens(widest_row_bytes, self.segment_bytes as u64)
    }

    /// Where a delta extending `ancestor` may start exporting: the
    /// ancestor's token count rounded down to a `window_tokens` boundary, or
    /// `None` when the ancestor cannot be extended — a CacheGen archive, a
    /// record with fewer than `runs` runs, one that is not window-cut on
    /// this window, or one whose segments no longer tile its KV bytes. The
    /// ancestor is read, not written.
    pub fn delta_capture_start(
        &self,
        ancestor: &L3Location,
        window_tokens: u64,
        runs: usize,
    ) -> Result<Option<u64>> {
        if !ancestor.native_kv_passthrough || ancestor.cachegen_kv || window_tokens == 0 {
            return Ok(None);
        }
        let parent = self.store().load_manifest(&ancestor.manifest_key)?;
        let from_token = parent.token_count / window_tokens * window_tokens;
        if from_token == 0 {
            return Ok(None);
        }
        let extendable = inherited_parent_segments(&parent, window_tokens, Some(runs))
            .is_ok_and(|runs| !runs.is_empty());
        Ok(extendable.then_some(from_token))
    }

    /// Locate the longest recorded prefix of the query, mirroring the radix
    /// cache's longest-component-prefix semantics: probe recorded lengths
    /// for this namespace from longest to shortest (capped at `max_probes`),
    /// hashing the query's own leading tokens at each length — so a
    /// recorded entry only matches when the query genuinely starts with the
    /// tokens it was recorded for. Index probes only; the expensive load is
    /// `load`, so callers can single-flight on the returned entry.
    pub fn locate_longest(
        &self,
        namespace: &str,
        token_ids: &[i32],
        max_probes: usize,
    ) -> Result<Option<L3Location>> {
        let result = self.locate_longest_inner(namespace, token_ids, max_probes);
        match &result {
            Ok(Some(_)) => {
                self.manager
                    .activity_counters()
                    .hits
                    .fetch_add(1, Ordering::Relaxed);
            }
            Ok(None) => {
                self.manager
                    .activity_counters()
                    .misses
                    .fetch_add(1, Ordering::Relaxed);
            }
            Err(error) => self.manager.activity_counters().record_error(error),
        }
        result
    }

    fn locate_longest_inner(
        &self,
        namespace: &str,
        token_ids: &[i32],
        max_probes: usize,
    ) -> Result<Option<L3Location>> {
        let namespace_key = l3_namespace_key(namespace);
        let query_len = token_ids.len() as u64;
        let lengths = self.store().recorded_prefix_lengths(&namespace_key)?;
        let candidates: Vec<_> = lengths
            .into_iter()
            .filter(|length| *length > 0 && *length <= query_len)
            .take(max_probes.max(1))
            .collect();
        // Snapshot each selected prefix from the same token stream. Probe
        // disk in the original longest-first order.
        let mut hasher = l3_prefix_hasher(namespace);
        let mut hashed = 0;
        let digests: Vec<_> = candidates
            .iter()
            .rev()
            .map(|&length| {
                let end = length as usize;
                hash_l3_tokens(&mut hasher, &token_ids[hashed..end]);
                hashed = end;
                hasher.finalize()
            })
            .collect();
        for (length, digest) in candidates.into_iter().zip(digests.into_iter().rev()) {
            let prefix_key = format!("blake3:{}", digest.to_hex());
            let Some(manifest) =
                self.store()
                    .manifest_for_prefix(&namespace_key, length, &prefix_key)?
            else {
                continue;
            };
            if manifest.model_identity != self.model_identity
                || manifest.state_identity != self.state_identity
            {
                bail!(
                    "L3 entry for this prefix was spilled under state identity {} but the tier serves {}",
                    manifest.state_identity,
                    self.state_identity
                );
            }
            if manifest.token_count != length {
                bail!(
                    "L3 index length {length} disagrees with manifest token count {}",
                    manifest.token_count
                );
            }
            let native_kv_passthrough = manifest.uses_native_kv_passthrough();
            let cachegen_kv = manifest.uses_cachegen_kv();
            return Ok(Some(L3Location {
                namespace_key,
                prefix_key,
                token_count: length,
                manifest_key: manifest.payload_digest,
                manifest_version: manifest.version,
                kv_desc_json: manifest.kv_desc_json.clone(),
                kv_bytes: manifest.kv_bytes,
                native_kv_passthrough,
                cachegen_kv,
                kv_decoded_bytes: manifest.kv_decoded_bytes,
            }));
        }
        Ok(None)
    }

    /// Load a located entry. Memory bound: `assemble` materializes the
    /// payload once (`total_bytes`); the kv/recurrent split below reuses
    /// that allocation via `split_off`, so peak extra memory is the payload
    /// itself. Full-state fills are whole-blob by nature; kv-recurrent
    /// fills could stream per segment later.
    pub fn load(&self, location: &L3Location) -> Result<L3Fill> {
        let Some(_operation) = self.manager.try_operation_guard() else {
            bail!("disk cache lifecycle operation in progress");
        };
        // Pinned for the whole load: eviction under a concurrent spill must
        // not remove the segments this fill is assembling.
        let _pin = self.store().pin(&location.manifest_key);
        let result = self.load_inner(location);
        match &result {
            Ok(fill) => {
                self.manager
                    .activity_counters()
                    .fills
                    .fetch_add(1, Ordering::Relaxed);
                self.manager
                    .activity_counters()
                    .bytes_read
                    .fetch_add(fill.payload_bytes, Ordering::Relaxed);
            }
            Err(error) => self.manager.activity_counters().record_error(error),
        }
        result
    }

    /// The shape of the record at `location`, from its manifest alone: no
    /// segment is read, so a caller can price the restore before paying for
    /// it. As for [`Self::load`], the manifest must belong to this model and
    /// state.
    pub fn restore_shape(&self, location: &L3Location) -> Result<L3RestoreShape> {
        let manifest = self.store().load_manifest(&location.manifest_key)?;
        self.check_identity(&manifest, &location.manifest_key)?;
        Ok(L3RestoreShape::of(&manifest))
    }

    fn check_identity(&self, manifest: &HandoffManifest, manifest_key: &str) -> Result<()> {
        if manifest.model_identity != self.model_identity
            || manifest.state_identity != self.state_identity
        {
            bail!(
                "L3 manifest {} was spilled under state identity {} but the tier serves {}",
                manifest_key,
                manifest.state_identity,
                self.state_identity
            );
        }
        Ok(())
    }

    fn load_inner(&self, location: &L3Location) -> Result<L3Fill> {
        let manifest = self.store().load_manifest(&location.manifest_key)?;
        self.check_identity(&manifest, &location.manifest_key)?;
        let mut wire = self.store().assemble(&manifest)?;
        let payload_bytes = wire.len() as u64;
        let kv_bytes = usize::try_from(manifest.kv_bytes).context("kv bytes exceed usize")?;
        let payload = match manifest.payload_kind.as_str() {
            "full-state" => ExactStatePayload::full_state(wire),
            "recurrent-only" => ExactStatePayload::recurrent_only(wire),
            "kv-recurrent" => {
                // kv_bytes is an independent manifest field: a corrupt or
                // truncated one must be a recorded miss, not a panic on a
                // serving thread.
                if kv_bytes > wire.len() {
                    bail!(
                        "L3 manifest claims {kv_bytes} kv bytes but the payload holds {}",
                        wire.len()
                    );
                }
                let recurrent = wire.split_off(kv_bytes);
                ExactStatePayload::kv_recurrent(wire, recurrent)
            }
            other => bail!("L3 manifest holds unknown payload kind {other}"),
        };
        let cachegen_kv = manifest.uses_cachegen_kv();
        let chained = manifest.chain.is_some();
        let chain_depth = manifest.chain_depth();
        Ok(L3Fill {
            payload,
            token_count: manifest.token_count,
            kv_desc_json: manifest.kv_desc_json,
            payload_bytes,
            cachegen_kv,
            chained,
            chain_depth,
            kv_decoded_bytes: manifest.kv_decoded_bytes,
        })
    }

    /// Locate and load in one step.
    pub fn fill_longest(
        &self,
        namespace: &str,
        token_ids: &[i32],
        max_probes: usize,
    ) -> Result<Option<L3Fill>> {
        match self.locate_longest(namespace, token_ids, max_probes)? {
            Some(location) => Ok(Some(self.load(&location)?)),
            None => Ok(None),
        }
    }

    /// What the tier can restore right now: (manifest count, restorable
    /// token total, segment footprint bytes). Startup visibility so warm
    /// state is never invisible.
    pub fn restorable_summary(&self) -> Result<(usize, u64, u64)> {
        let keys = self.store().list_manifests()?;
        let mut tokens = 0u64;
        let mut count = 0usize;
        for key in &keys {
            if let Ok(manifest) = self.store().load_manifest(key)
                && manifest.model_identity == self.model_identity
                && manifest.state_identity == self.state_identity
            {
                tokens = tokens.saturating_add(manifest.token_count);
                count += 1;
            }
        }
        Ok((count, tokens, self.store().segment_footprint_bytes()?))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cachegen::archive::{ComponentLayout, PageLayout, ValueType, encode_page};
    use crate::l3::{
        CODEC_NATIVE_KV_PAGE, CODEC_NATIVE_KV_PAGE_VERSION, GeometryBlock, GeometryKind,
        LEGACY_PER_SEGMENT_IDENTITY_MANIFEST_VERSION,
    };

    #[test]
    fn streaming_prefix_hashes_match_the_existing_disk_keys() {
        let namespace = "model/prefix-v1";
        let tokens: Vec<i32> = (-1400..1700).collect();
        let mut hashed = 0;
        let mut stream = l3_prefix_hasher(namespace);
        for end in [1, 19, 1025, 2505, tokens.len()] {
            hash_l3_tokens(&mut stream, &tokens[hashed..end]);
            hashed = end;

            let mut original = blake3::Hasher::new();
            original.update(b"l3-prefix-key-v1");
            original.update(namespace.as_bytes());
            for token in &tokens[..end] {
                original.update(&token.to_le_bytes());
            }
            let digest = original.finalize();
            assert_eq!(stream.finalize(), digest);
            assert_eq!(
                l3_prefix_key(namespace, &tokens[..end]),
                format!("blake3:{}", digest.to_hex()),
            );
        }
    }

    fn temp_root(name: &str) -> std::path::PathBuf {
        let root = std::env::temp_dir()
            .join("skippy-l3-tier-tests")
            .join(format!("{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        root
    }

    fn tier(name: &str, identity: &str) -> L3Tier {
        L3Tier::open(temp_root(name), 0, identity.to_string(), 4096).expect("open tier")
    }

    fn tokens(len: usize) -> Vec<i32> {
        (0..len as i32).collect()
    }

    /// Mirrors the runtime's export layout: every layer's K rows, then every
    /// layer's V rows, each run holding one row per token in token order.
    fn kv_geometry(
        layers: u32,
        rows: u64,
        k_stride: u64,
        v_stride: u64,
        window: u64,
    ) -> PayloadGeometry {
        let mut blocks = Vec::new();
        for layer in 0..layers {
            blocks.push(GeometryBlock {
                stride: k_stride,
                kind: GeometryKind::Key,
                layer,
                column: 0,
            });
        }
        for layer in 0..layers {
            blocks.push(GeometryBlock {
                stride: v_stride,
                kind: GeometryKind::Value,
                layer,
                column: 0,
            });
        }
        PayloadGeometry {
            blocks,
            rows,
            window_rows: window,
            tail_bytes: 0,
        }
    }

    /// A growing prefix keeps earlier tokens' rows byte-identical, so the
    /// export for turn N+1 is turn N's runs each extended in place.
    fn kv_payload(layers: u32, rows: u64, k_stride: u64, v_stride: u64) -> ExactStatePayload {
        let mut wire = Vec::new();
        for (kind, stride) in [(0u8, k_stride), (1u8, v_stride)] {
            for layer in 0..layers {
                push_run_rows(&mut wire, kind, layer, 0, rows, stride);
            }
        }
        ExactStatePayload::kv_recurrent(wire, Vec::new())
    }

    /// The rows of one run from `from` to `to`, laid out as [`kv_payload`]
    /// stamps them, captured as a delta of a longer page.
    fn kv_payload_range(
        layers: u32,
        from: u64,
        to: u64,
        k_stride: u64,
        v_stride: u64,
    ) -> ExactStatePayload {
        let mut wire = Vec::new();
        for (kind, stride) in [(0u8, k_stride), (1u8, v_stride)] {
            for layer in 0..layers {
                push_run_rows(&mut wire, kind, layer, from, to, stride);
            }
        }
        ExactStatePayload::kv_recurrent_range(from, wire, Vec::new())
    }

    fn push_run_rows(wire: &mut Vec<u8>, kind: u8, layer: u32, from: u64, to: u64, stride: u64) {
        // Stamp kind, layer and row into every row so no two runs can hash
        // alike: content addressing would legitimately collapse them, and the
        // test would be measuring that instead of the windowing.
        for row in from..to {
            for byte in 0..stride {
                wire.push(match byte {
                    0 => kind,
                    1 => layer as u8,
                    2 => row as u8,
                    3 => (row >> 8) as u8,
                    _ => (byte as u8).wrapping_mul(7) ^ (row as u8).wrapping_mul(31),
                });
            }
        }
    }

    fn runtime_kv_desc(kv_type: u32, token_count: u64, payload_bytes: u64) -> String {
        serde_json::json!({
            "version": 1,
            "layer_start": 0,
            "layer_end": 1,
            "token_start": 0,
            "token_count": token_count,
            "layer_count": 1,
            "k_type": kv_type,
            "v_type": kv_type,
            "k_row_bytes": 16,
            "v_row_bytes": 16,
            "v_element_bytes": 2,
            "k_idx_row_bytes": 0,
            "payload_bytes": payload_bytes,
            "flags": 0,
            "codec": 0,
            "component_count": 0
        })
        .to_string()
    }

    fn assert_native_kv_identity(segment: &HandoffSegmentRef) {
        let identity = segment.codec_identity.as_ref().expect("segment identity");
        assert_eq!(identity.name, CODEC_NATIVE_KV_PAGE);
        assert_eq!(identity.version, CODEC_NATIVE_KV_PAGE_VERSION);
        assert_eq!(identity.class, crate::l3::CodecClass::Exact);
        assert_eq!(identity.decoded_len, segment.bytes);
        assert_eq!(identity.calibration_digest, None);
    }

    #[test]
    fn measured_candidates_wait_in_probation_until_reused() {
        let tier = tier("benefit-probation", "blake3:benefit");
        let seed_tokens = tokens(4);
        let seed_payload = ExactStatePayload::full_state(vec![7; 128]);
        let seed = tier
            .spill("ns", &seed_tokens, &seed_payload, None, None)
            .expect("seed LRU spill");
        let seed_location = tier
            .locate_longest("ns", &seed_tokens, 8)
            .expect("seed locate")
            .expect("seed location");
        assert_eq!(seed_location.manifest_key, seed);
        tier.benefit_observe_l3_restore("ns", &seed_tokens, &seed_location, Some(400.0), 100.0);

        let candidate_tokens = tokens(8);
        let candidate_payload = ExactStatePayload::full_state(vec![9; 256]);
        let cost = tier.benefit_candidate_cost(Some(400.0));
        assert!(
            tier.spill_with_cost(
                "ns",
                &candidate_tokens,
                &candidate_payload,
                None,
                None,
                cost,
            )
            .expect("first offer")
            .is_none()
        );
        assert!(tier.benefit_tracks_prefix("ns", &candidate_tokens));
        assert!(
            tier.spill_with_cost(
                "ns",
                &candidate_tokens,
                &candidate_payload,
                None,
                None,
                cost,
            )
            .expect("first reuse")
            .is_none()
        );
        let admitted = tier
            .spill_with_cost(
                "ns",
                &candidate_tokens,
                &candidate_payload,
                None,
                None,
                cost,
            )
            .expect("second reuse")
            .expect("candidate promoted");
        assert!(tier.store().load_manifest(&admitted).is_ok());
    }

    #[test]
    fn native_passthrough_preserves_supported_runtime_kv_representations() {
        // ggml type ids used by the runtime: F32, F16, Q8_0 and Q4_0. The
        // store treats all four as opaque native bytes and never transcodes.
        for (name, kv_type) in [("f32", 0u32), ("f16", 1), ("q8_0", 8), ("q4_0", 2)] {
            let tier = tier(&format!("native-{name}"), "blake3:native");
            let kv = vec![kv_type as u8; 5_000];
            let desc = runtime_kv_desc(kv_type, 4, kv.len() as u64);
            let digest = tier
                .spill(
                    "ns",
                    &tokens(4),
                    &ExactStatePayload::kv_recurrent(kv.clone(), Vec::new()),
                    Some(desc.clone()),
                    None,
                )
                .expect("spill native KV");
            let manifest = tier.store().load_manifest(&digest).expect("load manifest");
            assert!(manifest.uses_native_kv_passthrough());
            assert_eq!(manifest.kv_desc_json.as_deref(), Some(desc.as_str()));
            assert!(
                manifest
                    .segments
                    .iter()
                    .all(|segment| segment.offset + segment.bytes <= manifest.kv_bytes)
            );
            for segment in &manifest.segments {
                assert_native_kv_identity(segment);
            }

            let fill = tier
                .fill_longest("ns", &tokens(4), 8)
                .expect("fill")
                .expect("native entry");
            assert_eq!(
                fill.payload.kv_bytes().unwrap().unwrap().as_ref(),
                kv.as_slice(),
                "{name} bytes changed during the storage round trip"
            );
        }
    }

    #[test]
    fn restore_shape_counts_the_assembled_payload_of_a_plain_record() {
        let root = temp_root("restore-shape");
        let tier =
            L3Tier::open(root.clone(), 0, "blake3:shape".to_string(), 4096).expect("open tier");
        let payload = ExactStatePayload::kv_recurrent(vec![1u8; 64], vec![2u8; 16]);
        let bytes = payload.byte_len();
        let digest = tier
            .spill("ns", &tokens(4), &payload, None, None)
            .expect("spill");
        let location = tier
            .locate_longest("ns", &tokens(4), 8)
            .expect("locate")
            .expect("location");
        assert_eq!(location.manifest_key, digest);
        assert_eq!(
            tier.restore_shape(&location).expect("shape"),
            L3RestoreShape {
                bytes,
                chain_depth: 0
            }
        );
        // A manifest written for another state is refused as a load would be.
        let other = L3Tier::open(root, 0, "blake3:other".to_string(), 4096).expect("open tier");
        assert!(other.restore_shape(&location).is_err());
    }

    #[test]
    fn cachegen_archive_and_exact_recurrent_tail_round_trip_as_typed_envelope() {
        let tier = tier("cachegen-envelope", "blake3:cachegen");
        let rows = 4u64;
        let raw = (0..16u32)
            .flat_map(|value| (value as f32 / 11.0).to_le_bytes())
            .collect::<Vec<_>>();
        let layout = PageLayout {
            payload_bytes: raw.len() as u64,
            components: vec![ComponentLayout {
                token_count: rows,
                layer_count: 1,
                k_type: ValueType::F32,
                v_type: ValueType::F32,
                k_row_bytes: 8,
                v_row_bytes: 8,
                v_element_bytes: 4,
                k_idx_row_bytes: 0,
                payload_offset: 0,
                payload_bytes: raw.len() as u64,
                v_transposed: false,
            }],
        };
        let archive = encode_page(&layout, &raw).expect("encode CacheGen page");
        let recurrent = vec![9u8; 17];
        let desc = runtime_kv_desc(0, rows, raw.len() as u64);
        let digest = tier
            .spill_cachegen_with_cost(
                "ns",
                &tokens(rows as usize),
                &ExactStatePayload::kv_recurrent(raw.clone(), recurrent.clone()),
                desc.clone(),
                CacheGenKvPayload {
                    calibration_digest: segment_digest(&archive.bytes),
                    decoded_len: raw.len() as u64,
                    archive: archive.bytes.clone(),
                },
                None,
            )
            .expect("spill CacheGen")
            .expect("LRU write-through");
        let manifest = tier.store().load_manifest(&digest).expect("manifest");
        assert!(manifest.uses_cachegen_kv());
        assert!(!manifest.uses_native_kv_passthrough());
        assert_eq!(manifest.codec, Some(PayloadCodec::cachegen_kv_envelope()));
        assert_eq!(manifest.kv_decoded_bytes, raw.len() as u64);
        assert_eq!(manifest.kv_bytes, archive.bytes.len() as u64);

        let location = tier
            .locate_longest("ns", &tokens(rows as usize), 8)
            .expect("locate")
            .expect("location");
        assert!(location.cachegen_kv);
        let shape = tier
            .restore_shape(&location)
            .expect("shape from the manifest alone");
        assert_eq!(
            shape.bytes,
            raw.len() as u64 + recurrent.len() as u64,
            "a CacheGen envelope counts its decoded KV plus the recurrent state"
        );
        assert_eq!(shape.chain_depth, 0);
        let fill = tier.load(&location).expect("load");
        assert!(fill.cachegen_kv);
        assert_eq!(fill.kv_decoded_bytes, raw.len() as u64);
        assert_eq!(
            fill.payload.kv_bytes().unwrap().unwrap().as_ref(),
            archive.bytes.as_slice()
        );
        assert_eq!(
            fill.payload.recurrent_state_bytes().unwrap().as_ref(),
            recurrent
        );

        let mut mismatched = manifest;
        mismatched.kv_decoded_bytes += 4;
        assert!(
            tier.store().assemble(&mismatched).is_err(),
            "CacheGen identity must match the envelope's decoded KV length"
        );
    }

    #[test]
    fn cachegen_spill_rejects_a_malformed_archive_before_persisting() {
        let tier = tier("cachegen-invalid-archive", "blake3:cachegen");
        let raw = vec![0u8; 64];
        let error = tier
            .spill_cachegen_with_cost(
                "ns",
                &tokens(4),
                &ExactStatePayload::kv_recurrent(raw.clone(), Vec::new()),
                runtime_kv_desc(0, 4, raw.len() as u64),
                CacheGenKvPayload {
                    archive: vec![1, 2, 3, 4],
                    decoded_len: raw.len() as u64,
                    calibration_digest: "blake3:invalid".to_string(),
                },
                None,
            )
            .expect_err("malformed CacheGen bytes must not enter L3");
        assert!(error.to_string().contains("invalid CacheGen archive"));
        assert!(tier.store().list_manifests().unwrap().is_empty());
    }

    #[test]
    fn fixed_native_and_recurrent_segments_do_not_cross_representation_boundary() {
        let tier = tier("native-fixed-boundary", "blake3:native");
        let kv = vec![1u8; 5_000];
        let recurrent = vec![2u8; 5_000];
        let digest = tier
            .spill(
                "ns",
                &tokens(4),
                &ExactStatePayload::kv_recurrent(kv.clone(), recurrent.clone()),
                Some(runtime_kv_desc(1, 4, kv.len() as u64)),
                None,
            )
            .expect("spill mixed exact state");
        let manifest = tier.store().load_manifest(&digest).expect("load manifest");
        assert_eq!(manifest.kv_bytes, 5_000);
        assert_eq!(manifest.recurrent_bytes, 5_000);
        assert_eq!(
            manifest.segments[1].offset + manifest.segments[1].bytes,
            5_000
        );
        for segment in &manifest.segments {
            let end = segment.offset + segment.bytes;
            assert!(end <= manifest.kv_bytes || segment.offset >= manifest.kv_bytes);
            if segment.offset < manifest.kv_bytes {
                assert_native_kv_identity(segment);
            } else {
                assert_eq!(
                    segment.codec_identity,
                    Some(SegmentCodecIdentity::raw(segment.bytes))
                );
            }
        }
        let fill = tier
            .fill_longest("ns", &tokens(4), 8)
            .expect("fill")
            .expect("mixed entry");
        assert_eq!(fill.payload.kv_bytes().unwrap().unwrap().as_ref(), kv);
        assert_eq!(
            fill.payload.recurrent_state_bytes().unwrap().as_ref(),
            recurrent
        );
    }

    #[test]
    fn geometry_marks_kv_windows_native_and_recurrent_tail_raw() {
        let tier = tier("native-geometry-boundary", "blake3:native");
        let geometry = PayloadGeometry {
            tail_bytes: 50,
            ..kv_geometry(1, 8, 16, 16, 4)
        };
        let kv = vec![3u8; 256];
        let recurrent = vec![4u8; 50];
        let digest = tier
            .spill(
                "ns",
                &tokens(8),
                &ExactStatePayload::kv_recurrent(kv, recurrent),
                Some(runtime_kv_desc(1, 8, 256)),
                Some(&geometry),
            )
            .expect("spill geometry-native state");
        let manifest = tier.store().load_manifest(&digest).expect("load manifest");
        for segment in &manifest.segments {
            if segment.meta_json.as_deref() == Some("tail") {
                assert_eq!(
                    segment.codec_identity,
                    Some(SegmentCodecIdentity::raw(segment.bytes))
                );
                assert!(segment.offset >= manifest.kv_bytes);
            } else {
                assert_native_kv_identity(segment);
                assert!(segment.offset + segment.bytes <= manifest.kv_bytes);
            }
        }
    }

    #[test]
    fn geometry_cut_segments_survive_prefix_growth() {
        // The measured failure: the export is layer-major, so a fixed byte cut
        // lands in a different place every turn and nothing is reused.
        let (layers, k_stride, v_stride, window) = (4u32, 64u64, 64u64, 8u64);
        let tier = tier("geometry-growth", "blake3:geometry");

        let first = kv_payload(layers, 32, k_stride, v_stride);
        tier.spill(
            "ns",
            &tokens(32),
            &first,
            None,
            Some(&kv_geometry(layers, 32, k_stride, v_stride, window)),
        )
        .expect("spill 32");
        let after_first = tier.status().expect("status").activity.bytes_written;
        assert_eq!(
            after_first,
            first.byte_len(),
            "first spill writes everything"
        );

        // Eight more tokens: only the new rows are new bytes.
        let second = kv_payload(layers, 40, k_stride, v_stride);
        tier.spill(
            "ns",
            &tokens(40),
            &second,
            None,
            Some(&kv_geometry(layers, 40, k_stride, v_stride, window)),
        )
        .expect("spill 40");
        let status = tier.status().expect("status");
        let physical = status.activity.bytes_written - after_first;
        let ideal = second.byte_len() - first.byte_len();
        assert_eq!(status.activity.geometry_rejected, 0);
        assert_eq!(
            physical, ideal,
            "growth wrote {physical} bytes for {ideal} bytes of new state"
        );

        // And the entry still reassembles to exactly what was spilled.
        let fill = tier
            .fill_longest("ns", &tokens(40), 64)
            .expect("fill")
            .expect("entry must be loadable");
        assert_eq!(
            fill.payload
                .kv_bytes()
                .expect("kv")
                .expect("some")
                .into_owned(),
            second.kv_bytes().expect("kv").expect("some").into_owned()
        );
    }

    #[test]
    fn fixed_offset_cutting_is_what_fails_the_gate() {
        // The same growth without geometry: this is the 8x the probe measured,
        // kept as a test so the regression is visible rather than remembered.
        let (layers, k_stride, v_stride) = (4u32, 64u64, 64u64);
        let tier = tier("geometry-fixed", "blake3:geometry");
        let first = kv_payload(layers, 32, k_stride, v_stride);
        tier.spill("ns", &tokens(32), &first, None, None)
            .expect("spill 32");
        let after_first = tier.status().expect("status").activity.bytes_written;
        let second = kv_payload(layers, 40, k_stride, v_stride);
        tier.spill("ns", &tokens(40), &second, None, None)
            .expect("spill 40");
        let physical = tier.status().expect("status").activity.bytes_written - after_first;
        let ideal = second.byte_len() - first.byte_len();
        assert!(
            physical > ideal * 2,
            "fixed cutting unexpectedly deduped: {physical} vs {ideal}"
        );
    }

    #[test]
    fn a_geometry_that_does_not_describe_the_payload_is_ignored() {
        let tier = tier("geometry-mismatch", "blake3:geometry");
        let payload = kv_payload(2, 16, 32, 32);
        // Wrong row count: cutting to it would silently mis-window every turn.
        let wrong = kv_geometry(2, 15, 32, 32, 4);
        tier.spill("ns", &tokens(16), &payload, None, Some(&wrong))
            .expect("spill still succeeds");
        let status = tier.status().expect("status");
        assert_eq!(status.activity.geometry_rejected, 1);
        let fill = tier
            .fill_longest("ns", &tokens(16), 8)
            .expect("fill")
            .expect("entry must be loadable");
        assert_eq!(fill.payload.byte_len(), payload.byte_len());
    }

    #[test]
    fn status_counters_reconcile_with_what_the_tier_did() {
        let root = temp_root("status");
        let tier = L3Tier::open(&root, 0, "blake3:status".to_string(), 4096).unwrap();
        // Every 4096-byte segment distinct, so within-spill dedup does not
        // hide what the duplicate spill below is meant to show.
        let bytes: Vec<u8> = (0..10_000u32)
            .map(|value| (value / 4096) as u8 ^ value as u8)
            .collect();
        let payload = ExactStatePayload::full_state(bytes);

        tier.spill("ns", &[1, 2, 3], &payload, None, None).unwrap();
        // Identical bytes again: a write, but no new segment bytes.
        tier.spill("ns", &[1, 2, 3], &payload, None, None).unwrap();
        assert!(
            tier.locate_longest("ns", &[1, 2, 3, 4], 8)
                .unwrap()
                .is_some()
        );
        assert!(tier.locate_longest("other", &[9], 8).unwrap().is_none());
        let location = tier.locate_longest("ns", &[1, 2, 3], 8).unwrap().unwrap();
        let fill = tier.load(&location).unwrap();

        let status = tier.status().unwrap();
        assert_eq!(status.format_version, MANIFEST_VERSION);
        assert_eq!(status.restorable_manifests, 1);
        assert_eq!(status.restorable_tokens, 3);
        assert_eq!(status.namespaces, 1);
        assert_eq!(status.activity.writes, 2);
        assert_eq!(
            status.activity.bytes_written, 10_000,
            "duplicate spill re-wrote bytes"
        );
        assert_eq!(status.activity.hits, 2);
        assert_eq!(status.activity.misses, 1);
        assert_eq!(status.activity.fills, 1);
        assert_eq!(status.activity.bytes_read, fill.payload_bytes);
        assert_eq!(status.activity.evictions, 0);
        assert_eq!(status.activity.corrupt_entries, 0);
        assert_eq!(status.activity.last_error, None);
    }

    #[test]
    fn spill_and_fill_roundtrip_all_payload_kinds() {
        let tier = tier("roundtrip", "blake3:identity-a");
        let cases = vec![
            (
                "namespace-full",
                ExactStatePayload::full_state((0..50_000u32).map(|v| v as u8).collect()),
            ),
            (
                "namespace-recurrent",
                ExactStatePayload::recurrent_only(vec![9u8; 10_000]),
            ),
            (
                "namespace-kv",
                ExactStatePayload::kv_recurrent(vec![1u8; 20_000], vec![2u8; 5_000]),
            ),
        ];
        for (namespace, payload) in cases {
            let digest = tier
                .spill(
                    namespace,
                    &tokens(512),
                    &payload,
                    Some("{\"desc\":1}".to_string()),
                    None,
                )
                .expect("spill");
            let fill = tier
                .fill_longest(namespace, &tokens(512), 64)
                .expect("fill")
                .expect("tier must hold the prefix");
            assert_eq!(fill.token_count, 512);
            assert_eq!(fill.kv_desc_json.as_deref(), Some("{\"desc\":1}"));
            assert_eq!(fill.payload.kind(), payload.kind());
            let manifest = tier
                .store()
                .load_manifest(&digest)
                .expect("load roundtrip manifest");
            if payload.kind() != ExactStatePayloadKind::KvRecurrent {
                assert!(
                    manifest
                        .segments
                        .iter()
                        .all(|segment| segment.codec_identity
                            == Some(SegmentCodecIdentity::raw(segment.bytes)))
                );
            }
            match payload.kind() {
                ExactStatePayloadKind::KvRecurrent => {
                    assert_eq!(
                        fill.payload.kv_bytes().unwrap().unwrap().into_owned(),
                        payload.kv_bytes().unwrap().unwrap().into_owned()
                    );
                    assert_eq!(
                        fill.payload.recurrent_state_bytes().unwrap().into_owned(),
                        payload.recurrent_state_bytes().unwrap().into_owned()
                    );
                }
                ExactStatePayloadKind::RecurrentOnly => assert_eq!(
                    fill.payload.recurrent_state_bytes().unwrap().into_owned(),
                    payload.recurrent_state_bytes().unwrap().into_owned()
                ),
                ExactStatePayloadKind::FullState => assert_eq!(
                    fill.payload
                        .full_state_bytes_timed()
                        .unwrap()
                        .0
                        .into_owned(),
                    payload.full_state_bytes_timed().unwrap().0.into_owned()
                ),
            }
        }
    }

    /// The sacrament case: a later, longer prompt (multi-turn growth) must
    /// find the longest recorded shorter prefix, not just an exact match.
    #[test]
    fn longer_query_fills_from_longest_recorded_prefix() {
        let tier = tier("longest", "blake3:identity-a");
        tier.spill(
            "ns",
            &tokens(800),
            &ExactStatePayload::full_state(vec![1u8; 2048]),
            None,
            None,
        )
        .expect("spill 800");
        tier.spill(
            "ns",
            &tokens(1200),
            &ExactStatePayload::full_state(vec![2u8; 2048]),
            None,
            None,
        )
        .expect("spill 1200");

        // Query extends the 1200-token path: the longest entry wins.
        let fill = tier
            .fill_longest("ns", &tokens(1900), 64)
            .expect("fill")
            .expect("hit");
        assert_eq!(fill.token_count, 1200);
        assert_eq!(
            fill.payload
                .full_state_bytes_timed()
                .unwrap()
                .0
                .into_owned(),
            vec![2u8; 2048]
        );

        // Query between the two recorded lengths: the shorter entry wins.
        let fill = tier
            .fill_longest("ns", &tokens(1000), 64)
            .expect("fill")
            .expect("hit");
        assert_eq!(fill.token_count, 800);
    }

    /// A recorded length only matches when the query genuinely starts with
    /// the recorded tokens — a divergent prompt of the same length must
    /// miss, not corrupt.
    #[test]
    fn divergent_tokens_at_a_recorded_length_miss() {
        let tier = tier("divergent", "blake3:identity-a");
        tier.spill(
            "ns",
            &tokens(600),
            &ExactStatePayload::full_state(vec![3u8; 1024]),
            None,
            None,
        )
        .expect("spill");
        let mut divergent = tokens(600);
        divergent[100] = 999_999;
        assert!(
            tier.fill_longest("ns", &divergent, 64)
                .expect("fill")
                .is_none()
        );
    }

    #[test]
    fn unknown_namespace_fills_none() {
        let tier = tier("miss", "blake3:identity-a");
        assert!(
            tier.fill_longest("never-spilled", &tokens(64), 64)
                .expect("fill")
                .is_none()
        );
    }

    #[test]
    fn identity_mismatch_is_refused_not_served() {
        let root = temp_root("identity");
        let writer = L3Tier::open(&root, 0, "blake3:identity-a".to_string(), 4096).unwrap();
        writer
            .spill(
                "ns",
                &tokens(128),
                &ExactStatePayload::full_state(vec![5u8; 1024]),
                None,
                None,
            )
            .expect("spill");
        let reader = L3Tier::open(&root, 0, "blake3:identity-b".to_string(), 4096).unwrap();
        assert!(reader.fill_longest("ns", &tokens(128), 64).is_err());
    }

    #[test]
    fn model_identity_mismatch_is_refused_even_when_state_identity_matches() {
        let root = temp_root("model-identity-mismatch");
        let manager = L3CacheManager::acquire(&root, StoreLimits::new(1_000_000, 0)).unwrap();
        let writer = manager.tier_for_model(
            "blake3:model-a".to_string(),
            "blake3:state".to_string(),
            4096,
        );
        writer
            .spill(
                "ns",
                &tokens(128),
                &ExactStatePayload::full_state(vec![1u8; 2048]),
                None,
                None,
            )
            .expect("spill");
        let reader = manager.tier_for_model(
            "blake3:model-b".to_string(),
            "blake3:state".to_string(),
            4096,
        );

        assert!(reader.fill_longest("ns", &tokens(128), 64).is_err());
    }

    #[test]
    fn respilling_a_length_supersedes_the_older_entry() {
        let tier = tier("supersede", "blake3:identity-a");
        tier.spill(
            "ns",
            &tokens(100),
            &ExactStatePayload::full_state(vec![1u8; 2048]),
            None,
            None,
        )
        .expect("first spill");
        tier.spill(
            "ns",
            &tokens(100),
            &ExactStatePayload::full_state(vec![2u8; 2048]),
            None,
            None,
        )
        .expect("second spill");
        let fill = tier
            .fill_longest("ns", &tokens(100), 64)
            .expect("fill")
            .expect("present");
        assert_eq!(fill.token_count, 100);
        assert_eq!(
            fill.payload
                .full_state_bytes_timed()
                .unwrap()
                .0
                .into_owned(),
            vec![2u8; 2048]
        );
    }

    /// A dense family whose KV export was unavailable must not persist an
    /// empty entry that would later restore as position-without-state.
    #[test]
    fn empty_payloads_are_refused_at_spill() {
        let tier = tier("empty", "blake3:identity-a");
        let empty = ExactStatePayload::kv_recurrent(Vec::new(), Vec::new());
        assert!(tier.spill("ns", &tokens(128), &empty, None, None).is_err());
        assert!(
            tier.fill_longest("ns", &tokens(128), 64)
                .expect("fill")
                .is_none()
        );
    }

    #[test]
    fn kv_recurrent_payload_requires_kv_bytes() {
        let tier = tier("empty-kv", "blake3:identity-a");
        let payload = ExactStatePayload::kv_recurrent(Vec::new(), vec![1u8; 128]);
        assert!(
            tier.spill("ns", &tokens(128), &payload, None, None)
                .is_err()
        );
    }

    /// The locate/load split: locate is a cheap index probe addressing one
    /// physical entry (the single-flight claim key), and load returns the
    /// same payload fill_longest would.
    #[test]
    fn locate_addresses_one_entry_and_load_fetches_it() {
        let tier = tier("locate", "blake3:identity-a");
        tier.spill(
            "ns",
            &tokens(400),
            &ExactStatePayload::full_state(vec![7u8; 4096]),
            None,
            None,
        )
        .expect("spill");
        let location = tier
            .locate_longest("ns", &tokens(500), 64)
            .expect("locate")
            .expect("hit");
        assert_eq!(location.token_count, 400);
        // Two queries of different lengths that resolve to the same recorded
        // prefix share one claim key.
        let other = tier
            .locate_longest("ns", &tokens(450), 64)
            .expect("locate")
            .expect("hit");
        assert_eq!(location.manifest_key, other.manifest_key);
        let fill = tier.load(&location).expect("load");
        assert_eq!(fill.token_count, 400);
        assert_eq!(
            fill.payload
                .full_state_bytes_timed()
                .unwrap()
                .0
                .into_owned(),
            vec![7u8; 4096]
        );
    }

    #[test]
    fn restorable_summary_counts_matching_identity_only() {
        let root = temp_root("summary");
        let tier_a = L3Tier::open(&root, 0, "blake3:identity-a".to_string(), 4096).unwrap();
        let tier_b = L3Tier::open(&root, 0, "blake3:identity-b".to_string(), 4096).unwrap();
        tier_a
            .spill(
                "ns",
                &tokens(300),
                &ExactStatePayload::full_state(vec![1u8; 512]),
                None,
                None,
            )
            .unwrap();
        tier_b
            .spill(
                "ns",
                &tokens(700),
                &ExactStatePayload::full_state(vec![2u8; 512]),
                None,
                None,
            )
            .unwrap();
        let (count, restorable_tokens, footprint) = tier_a.restorable_summary().unwrap();
        assert_eq!(count, 1);
        assert_eq!(restorable_tokens, 300);
        assert!(footprint >= 1024);
    }

    /// Rewrite the on-disk codec identity of a committed manifest, simulating a
    /// future/remote entry this build cannot decode. The manifest layout is
    /// `<root>/manifests/<digest>.json`.
    fn corrupt_manifest_codec(store: &HandoffSegmentStore, digest: &str, name: &str, version: u32) {
        let path = store
            .root()
            .join("manifests")
            .join(format!("{digest}.json"));
        let mut value: serde_json::Value =
            serde_json::from_slice(&std::fs::read(&path).expect("read manifest"))
                .expect("parse manifest");
        value["codec"] = serde_json::json!({ "name": name, "version": version });
        std::fs::write(&path, serde_json::to_vec(&value).expect("serialize"))
            .expect("write manifest");
    }

    #[test]
    fn locate_longest_skips_unsupported_codec_and_falls_back_to_shorter() {
        let tier = tier("codec-locate-fallback", "blake3:codec");
        let short = ExactStatePayload::full_state(vec![1u8; 4096]);
        let long = ExactStatePayload::full_state(vec![2u8; 8192]);
        tier.spill("ns", &tokens(3), &short, None, None)
            .expect("spill short");
        tier.spill("ns", &tokens(6), &long, None, None)
            .expect("spill long");

        // The longer prefix is the natural longest match before tampering.
        let long_loc = tier
            .locate_longest("ns", &tokens(6), 8)
            .expect("locate")
            .expect("long entry present");
        assert_eq!(long_loc.token_count, 6);

        // Make only the longer entry's codec unsupported on disk.
        corrupt_manifest_codec(tier.store(), &long_loc.manifest_key, "zstd", 1);

        // locate_longest must skip the unsupported longer prefix (pruning its
        // link) and fall back to the shorter supported one, not error or stop.
        let fell_back = tier
            .locate_longest("ns", &tokens(6), 8)
            .expect("locate after tamper")
            .expect("shorter entry still serves");
        assert_eq!(
            fell_back.token_count, 3,
            "fell back to the supported shorter prefix"
        );

        // The bad longer link was pruned, so the shorter prefix is the answer.
        let again = tier
            .locate_longest("ns", &tokens(6), 8)
            .expect("locate again")
            .expect("shorter entry still serves");
        assert_eq!(again.token_count, 3);
    }

    #[test]
    fn window_tokens_is_the_largest_power_of_two_window_that_fits_a_segment() {
        assert_eq!(PayloadGeometry::MAX_WINDOW_ROWS, 64);
        assert_eq!(PayloadGeometry::window_tokens(16, 4096), 64);
        assert_eq!(PayloadGeometry::window_tokens(17, 4096), 64);
        assert_eq!(PayloadGeometry::window_tokens(1000, 4096), 4);
        // Three rows of 1000 bytes fit 3000 bytes, but a four-row window needs 4000:
        // the rows that fit round down to the power of two below, never up past the segment.
        assert_eq!(PayloadGeometry::window_tokens(1000, 3000), 2);
        assert_eq!(PayloadGeometry::window_tokens(1000, 2048), 2);
        assert_eq!(PayloadGeometry::window_tokens(1000, 1023), 1);
        assert_eq!(PayloadGeometry::window_tokens(1000, 1024), 1);
        assert_eq!(PayloadGeometry::window_tokens(5000, 4096), 1);
        assert_eq!(PayloadGeometry::window_tokens(0, 4096), 64);
        let tier = tier("window-tokens", "state");
        assert_eq!(tier.window_tokens(16), 64);
    }

    #[test]
    fn chained_spill_writes_only_the_delta_and_loads_like_a_full_capture() {
        let tier = tier("chained-spill", "state");
        let window = tier.window_tokens(16);
        let namespace = "blake3:state";
        let parent_key = tier
            .spill_with_cost(
                namespace,
                &tokens(100),
                &kv_payload(2, 100, 16, 16),
                Some(runtime_kv_desc(0, 100, 100 * 64)),
                Some(&kv_geometry(2, 100, 16, 16, window)),
                None,
            )
            .expect("parent spill")
            .expect("parent persisted");
        let parent = tier.store().load_manifest(&parent_key).expect("parent");
        assert!(parent.chain.is_none());
        assert_eq!(
            parent.segments.len(),
            8,
            "4 runs of a 64 and a 36 row window"
        );

        let ancestor = tier
            .locate_longest(namespace, &tokens(200), 4)
            .expect("locate")
            .expect("ancestor located");
        assert_eq!(ancestor.manifest_key, parent_key);
        assert_eq!(
            ancestor.manifest_version, LEGACY_PER_SEGMENT_IDENTITY_MANIFEST_VERSION,
            "a chain-less ancestor carries the version a rollback validates"
        );
        let from = tier
            .delta_capture_start(&ancestor, window, 4)
            .expect("probe ancestor")
            .expect("ancestor extends");
        assert_eq!(from, 64);

        let before = tier.store().segment_footprint_bytes().expect("footprint");
        let child_key = tier
            .spill_chained_with_cost(
                namespace,
                &tokens(200),
                &kv_payload_range(2, from, 200, 16, 16),
                runtime_kv_desc(0, 200, 200 * 64),
                ChainedDelta {
                    delta: &kv_geometry(2, 200 - from, 16, 16, window),
                    parent: &ChainRef::for_ancestor(&ancestor),
                },
                None,
            )
            .expect("chained spill")
            .expect("child persisted");
        let grown = tier.store().segment_footprint_bytes().expect("footprint") - before;
        let delta_bytes = (200 - from) * 16 * 4;
        assert!(
            grown >= delta_bytes && grown < 200 * 16 * 4,
            "the store grew by {grown} bytes for a {delta_bytes}-byte delta"
        );

        let child = tier.store().load_manifest(&child_key).expect("child");
        assert_child_delta_manifest(&parent, &parent_key, &child);

        let location = tier
            .locate_longest(namespace, &tokens(200), 4)
            .expect("locate")
            .expect("child located");
        assert_eq!(location.manifest_key, child_key);
        let fill = tier.load(&location).expect("load child");
        assert!(fill.chained);
        assert_eq!(fill.token_count, 200);
        let full = kv_payload(2, 200, 16, 16);
        let loaded = fill.payload.kv_bytes().unwrap().unwrap().into_owned();
        let expected = full.kv_bytes().unwrap().unwrap().into_owned();
        let first = loaded
            .iter()
            .zip(&expected)
            .position(|(left, right)| left != right);
        assert_eq!(loaded, expected, "first difference at {first:?}");

        assert_grandchild_inherits_windows(&tier, namespace, window, &location);
    }

    fn assert_child_delta_manifest(
        parent: &HandoffManifest,
        parent_key: &str,
        child: &HandoffManifest,
    ) {
        let chain = child.chain.as_ref().expect("chained");
        assert_eq!(chain.parent_payload_digest, parent_key);
        assert_eq!(chain.parent_token_count, 100);
        assert_eq!(
            chain.parent_version, LEGACY_PER_SEGMENT_IDENTITY_MANIFEST_VERSION,
            "the chain records the version-4 layout its chain-less parent stamps"
        );
        assert_eq!(chain.depth, 1);
        assert_eq!(child.token_count, 200);
        assert_eq!(child.kv_bytes, 200 * 64);
        assert_eq!(
            child.segments.len(),
            16,
            "4 runs of 4 windows over 200 rows"
        );
        assert_eq!(chain.new_segments.len(), 12);
        for run in 0..4 {
            let inherited = &child.segments[run * 4];
            assert!(inherited.index < 16);
            assert_eq!(inherited.digest, parent.segments[run * 2].digest);
            assert_eq!(inherited.bytes, 1024);
            assert_eq!(
                inherited.offset,
                run as u64 * (3 * 1024 + 128),
                "each run is three whole windows and an 8-row one"
            );
            assert!(!chain.new_segments.contains(&inherited.index));
        }
        for segment in child
            .segments
            .iter()
            .filter(|segment| chain.new_segments.contains(&segment.index))
        {
            assert!(
                segment
                    .meta_json
                    .as_deref()
                    .is_some_and(|label| !label.ends_with(":0") || segment.offset == 0),
                "delta window labels are prefix-absolute"
            );
        }
        assert_eq!(child.segments[0].meta_json.as_deref(), Some("k:0:0:0"));
        assert_eq!(child.segments[1].meta_json.as_deref(), Some("k:0:0:64"));
        assert_eq!(child.segments[3].meta_json.as_deref(), Some("k:0:0:192"));
    }

    fn assert_grandchild_inherits_windows(
        tier: &L3Tier,
        namespace: &str,
        window: u64,
        location: &L3Location,
    ) {
        // The child is an ancestor in turn: a grandchild inherits its windows
        // and chains onto its key.
        let from = tier
            .delta_capture_start(location, window, 4)
            .expect("probe child")
            .expect("child extends");
        assert_eq!(from, 192);
        let grandchild_key = tier
            .spill_chained_with_cost(
                namespace,
                &tokens(300),
                &kv_payload_range(2, from, 300, 16, 16),
                runtime_kv_desc(0, 300, 300 * 64),
                ChainedDelta {
                    delta: &kv_geometry(2, 300 - from, 16, 16, window),
                    parent: &ChainRef::for_ancestor(location),
                },
                None,
            )
            .expect("grandchild spill")
            .expect("grandchild persisted");
        let grandchild = tier
            .store()
            .load_manifest(&grandchild_key)
            .expect("grandchild");
        assert_eq!(grandchild.chain_depth(), 2);
        assert_eq!(grandchild.chain.as_ref().unwrap().new_segments.len(), 8);
        let fill = tier
            .load(
                &tier
                    .locate_longest(namespace, &tokens(300), 4)
                    .expect("locate")
                    .expect("grandchild"),
            )
            .expect("load grandchild");
        assert_eq!(fill.token_count, 300);
        assert!(fill.chained);
    }

    #[test]
    fn chained_spill_fails_closed_when_the_parent_cannot_be_extended() {
        let window = 64;
        let spill_parent = |tier: &L3Tier, namespace: &str, window: Option<u64>| {
            tier.spill_with_cost(
                namespace,
                &tokens(100),
                &kv_payload(2, 100, 16, 16),
                Some(runtime_kv_desc(0, 100, 100 * 64)),
                window
                    .as_ref()
                    .map(|window| kv_geometry(2, 100, 16, 16, *window))
                    .as_ref(),
                None,
            )
            .expect("parent spill")
            .expect("parent persisted")
        };
        let chained = |tier: &L3Tier, namespace: &str, ancestor: &L3Location| {
            tier.spill_chained_with_cost(
                namespace,
                &tokens(200),
                &kv_payload_range(2, 64, 200, 16, 16),
                runtime_kv_desc(0, 200, 200 * 64),
                ChainedDelta {
                    delta: &kv_geometry(2, 136, 16, 16, window),
                    parent: &ChainRef::for_ancestor(ancestor),
                },
                None,
            )
        };

        // A parent cut on another window is not extended, nor is a parent cut
        // on fixed-size segments that merely happen to tile like windows.
        for (name, namespace, cut) in [
            ("chained-other-window", "blake3:other-window", Some(32)),
            ("chained-fixed-cut", "blake3:fixed-cut", None),
        ] {
            let tier = tier(name, "state");
            spill_parent(&tier, namespace, cut);
            let ancestor = tier
                .locate_longest(namespace, &tokens(200), 4)
                .expect("locate")
                .expect("ancestor located");
            assert_eq!(
                tier.delta_capture_start(&ancestor, window, 4)
                    .expect("probe"),
                None,
                "a {cut:?}-cut parent is not extended"
            );
            let error = chained(&tier, namespace, &ancestor).expect_err("chained spill refused");
            assert!(error.to_string().contains("was cut on"), "{error}");
            let located = tier
                .locate_longest(namespace, &tokens(200), 4)
                .expect("locate")
                .expect("the parent is still there");
            assert_eq!(
                located.token_count, 100,
                "nothing landed at the refused length"
            );
        }

        // A parent evicted before the delta is spilled cannot be extended.
        let evicted = tier("chained-evicted-parent", "state");
        let namespace = "blake3:evicted";
        let key = spill_parent(&evicted, namespace, Some(window));
        let ancestor = evicted
            .locate_longest(namespace, &tokens(200), 4)
            .expect("locate")
            .expect("ancestor located");
        evicted
            .store()
            .evict_manifest_keys(&[key])
            .expect("evict parent");
        let error = chained(&evicted, namespace, &ancestor).expect_err("chained spill refused");
        assert!(
            error
                .to_string()
                .contains("cannot be written without its parent"),
            "{error}"
        );

        // A parent rewritten under another state identity is not extended.
        let corrupt = tier("chained-corrupt-parent", "state");
        let namespace = "blake3:corrupt";
        let key = spill_parent(&corrupt, namespace, Some(window));
        let ancestor = corrupt
            .locate_longest(namespace, &tokens(200), 4)
            .expect("locate")
            .expect("ancestor located");
        let path = corrupt
            .store()
            .root()
            .join("manifests")
            .join(format!("{key}.json"));
        let mut value: serde_json::Value =
            serde_json::from_slice(&std::fs::read(&path).expect("read parent")).unwrap();
        value["state_identity"] = serde_json::json!("blake3:other");
        std::fs::write(&path, serde_json::to_vec(&value).unwrap()).unwrap();
        let error = chained(&corrupt, namespace, &ancestor).expect_err("chained spill refused");
        assert!(
            error
                .to_string()
                .contains("must share its model, state identity and payload kind"),
            "{error}"
        );
    }

    #[test]
    fn a_ranged_payload_and_a_chain_are_only_accepted_together() {
        let tier = tier("chained-pairing", "state");
        let error = tier
            .spill_with_cost(
                "blake3:state",
                &tokens(200),
                &kv_payload_range(2, 64, 200, 16, 16),
                Some(runtime_kv_desc(0, 200, 200 * 64)),
                Some(&kv_geometry(2, 136, 16, 16, 64)),
                None,
            )
            .expect_err("a delta cannot be spilled whole");
        assert!(
            error.to_string().contains("only a chained spill takes one"),
            "{error}"
        );
        let chain = ChainRef {
            parent_payload_digest: "blake3:missing".to_string(),
            parent_token_count: 100,
            parent_version: MANIFEST_VERSION,
        };
        let error = tier
            .spill_chained_with_cost(
                "blake3:state",
                &tokens(200),
                &kv_payload(2, 200, 16, 16),
                runtime_kv_desc(0, 200, 200 * 64),
                ChainedDelta {
                    delta: &kv_geometry(2, 200, 16, 16, 64),
                    parent: &chain,
                },
                None,
            )
            .expect_err("a whole payload cannot be spilled chained");
        assert!(
            error.to_string().contains("only a chained spill takes one"),
            "{error}"
        );
    }
}
