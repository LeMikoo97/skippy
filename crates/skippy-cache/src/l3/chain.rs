//! Chained records: a manifest that lists the segments of the record it
//! extends instead of writing the prefix they already hold.
//!
//! A chained manifest names its parent and lists **every** segment of the
//! complete state: the parent's, copied in offset order, then the segments the
//! chained record contributes. Lookup, assembly, pack refcounting and
//! eviction therefore never walk the chain, and a chained record stays
//! loadable for as long as its own manifest and segments exist, whether or
//! not the parent is still stored. The parent is read while the chained record
//! is written, which is when every inherited ref is checked against it.

use anyhow::{Context, Result, bail, ensure};
use serde::{Deserialize, Serialize};

use super::{HandoffManifest, HandoffSegmentRef, HandoffSegmentStore, MANIFEST_VERSION};

/// Domain separator in front of a chained record's digest input. Everything
/// after it is fixed-width (a 32-byte parent digest, an 8-byte token count,
/// then 36 bytes per segment: position and raw digest), so no length
/// prefixes are needed.
pub const CHAIN_DIGEST_DOMAIN: &[u8] = b"skippy-l3-chain-v2";

/// How a record extends the one before it in a chain.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct HandoffChain {
    /// Manifest key of the record this one extends.
    pub parent_payload_digest: String,
    /// Tokens the parent record holds.
    pub parent_token_count: u64,
    /// Format version of the parent manifest: the layout its inherited refs
    /// were cut with.
    pub parent_version: u32,
    /// Positions in `segments` of the segments this record contributes. The
    /// record's key chains every segment ref — these and the inherited ones —
    /// so an inherited ref cannot be substituted without changing the key.
    pub new_segments: Vec<u32>,
    /// Records before this one in the chain; one for a record whose parent is
    /// a complete write. Observability only: loading a record never depends on
    /// it.
    pub depth: u16,
}

/// The key of a chained manifest: BLAKE3 of the domain, the parent's raw
/// digest, the record's token count as little-endian `u64`, and then, for
/// every segment in wire order, its position as little-endian `u32` followed
/// by the raw digest. Every ref — inherited or new — is bound to the key, so
/// the record authenticates the complete segment list without rehashing
/// inherited payload bytes: assembly can verify a chained record against its
/// key alone.
pub fn chained_payload_digest<'a>(
    parent_payload_digest: &str,
    token_count: u64,
    segment_refs: impl IntoIterator<Item = (u32, &'a str)>,
) -> Result<String> {
    let parent = blake3::Hash::from_hex(parent_payload_digest)
        .context("chained record names a parent digest that is not BLAKE3 hex")?;
    let mut hasher = blake3::Hasher::new();
    hasher.update(CHAIN_DIGEST_DOMAIN);
    hasher.update(parent.as_bytes());
    hasher.update(&token_count.to_le_bytes());
    for (index, digest) in segment_refs {
        hasher.update(&index.to_le_bytes());
        let raw = blake3::Hash::from_hex(digest)
            .with_context(|| format!("segment digest {digest} is not BLAKE3 hex"))?;
        hasher.update(raw.as_bytes());
    }
    Ok(hasher.finalize().to_hex().to_string())
}

impl HandoffManifest {
    /// How many records precede this one in its chain; zero for a complete
    /// write.
    pub fn chain_depth(&self) -> u16 {
        self.chain.as_ref().map_or(0, |chain| chain.depth)
    }

    /// Whether the segment at `index` is one this record contributed, as
    /// opposed to one inherited from its parent. Every segment of an unchained
    /// record is its own.
    pub(crate) fn is_new_segment(&self, index: u32) -> bool {
        self.chain
            .as_ref()
            .is_none_or(|chain| chain.new_segments.binary_search(&index).is_ok())
    }

    /// The segments copied from the parent, in wire order.
    pub(crate) fn inherited_segments(&self) -> impl Iterator<Item = &HandoffSegmentRef> {
        self.segments
            .iter()
            .enumerate()
            .filter(|(index, _)| !self.is_new_segment(*index as u32))
            .map(|(_, segment)| segment)
    }

    /// Check a chained manifest against itself: the version that defines
    /// chains, the bounds of its new-segment list, and that its key is the
    /// chain digest of its complete segment list — new and inherited refs
    /// alike, so a swapped inherited ref breaks the key the same way a
    /// swapped new one does. Reads nothing from the store, so every path
    /// that holds the manifest can afford it.
    pub(crate) fn validate_chain(&self) -> Result<()> {
        let Some(chain) = &self.chain else {
            return Ok(());
        };
        ensure!(
            self.version == MANIFEST_VERSION,
            "manifest {} at version {} carries a chain, which only version {MANIFEST_VERSION} defines",
            self.payload_digest,
            self.version
        );
        ensure!(
            chain.parent_token_count < self.token_count,
            "chained manifest {} holds {} tokens but extends a parent holding {}",
            self.payload_digest,
            self.token_count,
            chain.parent_token_count
        );
        ensure!(
            chain.depth > 0,
            "chained manifest {} records a chain depth of zero",
            self.payload_digest
        );
        let mut previous = None;
        for &index in &chain.new_segments {
            ensure!(
                (index as usize) < self.segments.len(),
                "chained manifest {} lists new segment {index} beyond its {} segments",
                self.payload_digest,
                self.segments.len()
            );
            if let Some(previous) = previous {
                ensure!(
                    previous < index,
                    "chained manifest {} lists new segment {index} after {previous}; new segments are strictly increasing",
                    self.payload_digest
                );
            }
            previous = Some(index);
        }
        ensure!(
            previous.is_some(),
            "chained manifest {} contributes no segments",
            self.payload_digest
        );
        let digest = chained_payload_digest(
            &chain.parent_payload_digest,
            self.token_count,
            self.segments
                .iter()
                .map(|segment| (segment.index, segment.digest.as_str())),
        )?;
        if digest != self.payload_digest {
            bail!(
                "chained manifest {} is keyed {} but its segment list chains to {digest}",
                self.payload_digest,
                self.payload_digest
            );
        }
        Ok(())
    }
}

/// Read the parent of a chained manifest and check that the chain describes
/// it: same tokens and version, same model, state and payload kind, and every
/// inherited ref held by the parent, in the parent's order. A parent that is
/// missing or unreadable is an error, never a record written on trust.
pub(crate) fn load_chain_parent(
    store: &HandoffSegmentStore,
    manifest: &HandoffManifest,
) -> Result<HandoffManifest> {
    let chain = manifest.chain.as_ref().context("manifest is not chained")?;
    let parent = store
        .load_manifest(&chain.parent_payload_digest)
        .with_context(|| {
            format!(
                "chained manifest {} cannot be written without its parent {}",
                manifest.payload_digest, chain.parent_payload_digest
            )
        })?;
    ensure!(
        parent.token_count == chain.parent_token_count && parent.version == chain.parent_version,
        "chained manifest {} extends parent {} as {} tokens at version {}, but the parent holds {} tokens at version {}",
        manifest.payload_digest,
        chain.parent_payload_digest,
        chain.parent_token_count,
        chain.parent_version,
        parent.token_count,
        parent.version
    );
    ensure!(
        parent.model_identity == manifest.model_identity
            && parent.state_identity == manifest.state_identity
            && parent.payload_kind == manifest.payload_kind,
        "chained manifest {} extends parent {} spilled under another model, state or payload kind",
        manifest.payload_digest,
        chain.parent_payload_digest
    );
    let mut remaining = parent.segments.as_slice();
    for segment in manifest.inherited_segments() {
        let position = remaining
            .iter()
            .position(|candidate| {
                candidate.digest == segment.digest
                    && candidate.bytes == segment.bytes
                    && candidate.codec_identity == segment.codec_identity
            })
            .with_context(|| {
                format!(
                    "chained manifest {} inherits segment {}, which its parent {} does not hold in that order",
                    manifest.payload_digest,
                    segment.index,
                    chain.parent_payload_digest
                )
            })?;
        remaining = &remaining[position + 1..];
    }
    Ok(parent)
}
