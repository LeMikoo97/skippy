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

use std::collections::HashMap;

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

/// Order `victims`, given in eviction preference order, so a chain leaves
/// from its tip: each record takes the descendants it has among the victims
/// with it, tip first, at the position of the member the preference ranks
/// first. A record with a descendant that is not a victim — pinned, or kept
/// for another reason — is held back rather than evicted, and so is every
/// record above it, since removing them would free little while the chain
/// they began stays. `children_of` names, for any record in the root, the
/// records whose chain extends it, whether or not they are victims.
///
/// Returns the victims to evict in order and the ones to hold back.
pub(crate) fn evict_chains_from_their_tips<'a>(
    victims: &[&'a str],
    children_of: &dyn Fn(&str) -> Vec<String>,
) -> (Vec<&'a str>, Vec<&'a str>) {
    let position: HashMap<&str, usize> = victims
        .iter()
        .enumerate()
        .map(|(index, digest)| (*digest, index))
        .collect();
    // For each victim, where each child stands, in preference order: `None`
    // when it lives on.
    let children: Vec<Vec<Option<usize>>> = victims
        .iter()
        .map(|digest| {
            let mut positions: Vec<Option<usize>> = children_of(digest)
                .iter()
                .map(|child| position.get(child.as_str()).copied())
                .collect();
            positions.sort();
            positions
        })
        .collect();
    let mut held = vec![false; victims.len()];
    loop {
        let mut changed = false;
        for index in 0..victims.len() {
            let descendant_stays = children[index]
                .iter()
                .any(|child| child.is_none_or(|child| held[child]));
            if descendant_stays && !held[index] {
                held[index] = true;
                changed = true;
            }
        }
        if !changed {
            break;
        }
    }
    // Walk each remaining chain from its most-preferred member, emitting a
    // record once every descendant of it is emitted. None of their children
    // is held by then: a held child holds its whole ancestry.
    let mut scheduled = vec![false; victims.len()];
    let mut order = Vec::with_capacity(victims.len());
    for start in 0..victims.len() {
        if held[start] || scheduled[start] {
            continue;
        }
        let mut stack = vec![(start, false)];
        while let Some((index, descendants_done)) = stack.pop() {
            if descendants_done {
                order.push(victims[index]);
                continue;
            }
            scheduled[index] = true;
            stack.push((index, true));
            for child in children[index].iter().flatten().rev() {
                if !scheduled[*child] {
                    stack.push((*child, false));
                }
            }
        }
    }
    let held = victims
        .iter()
        .enumerate()
        .filter(|(index, _)| held[*index])
        .map(|(_, digest)| *digest)
        .collect();
    (order, held)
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

#[cfg(test)]
mod tests {
    use super::*;

    fn children_of(tree: &[(&str, &[&str])]) -> impl Fn(&str) -> Vec<String> {
        let tree: HashMap<&str, Vec<String>> = tree
            .iter()
            .map(|(parent, children)| {
                (
                    *parent,
                    children
                        .iter()
                        .map(|child| child.to_string())
                        .collect::<Vec<_>>(),
                )
            })
            .collect();
        move |digest| tree.get(digest).cloned().unwrap_or_default()
    }

    #[test]
    fn a_chain_leaves_from_its_tip_where_its_root_was_preferred() {
        // Preference: root, middle of the chain, unrelated; the tip is last.
        let tree = [("root", &["middle"][..]), ("middle", &["tip"][..])];
        let (order, held) = evict_chains_from_their_tips(
            &["root", "middle", "tip", "unrelated"],
            &children_of(&tree),
        );
        assert_eq!(order, ["tip", "middle", "root", "unrelated"]);
        assert!(held.is_empty());
        // Two chains branch from a root: each leaves from its own tip, in
        // preference order, before the root they share.
        let tree = [("root", &["left", "right"][..])];
        let (order, held) =
            evict_chains_from_their_tips(&["right", "root", "left"], &children_of(&tree));
        assert_eq!(order, ["right", "left", "root"]);
        assert!(held.is_empty());
    }

    #[test]
    fn a_record_with_a_descendant_that_lives_on_is_held_with_its_ancestry() {
        // `tip` is not a victim: its parent and grandparent stay as well.
        let tree = [
            ("root", &["middle"][..]),
            ("middle", &["tip"][..]),
            ("tip", &[][..]),
        ];
        let (order, held) =
            evict_chains_from_their_tips(&["root", "middle", "unrelated"], &children_of(&tree));
        assert_eq!(order, ["unrelated"]);
        assert_eq!(held, ["root", "middle"]);
    }
}
