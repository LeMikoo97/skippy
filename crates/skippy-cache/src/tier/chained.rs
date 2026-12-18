//! Planning a chained spill: which of the parent's segments the new record
//! inherits, and where the segments it writes itself go among them.
//!
//! A record is cut on fixed token windows per run, so a longer prefix shares
//! its parent's segments up to the parent's last whole window. The record that
//! extends it keeps exactly those segments and writes the rest: the parent's
//! closing partial window is re-exported, because its rows continue into the
//! new tokens.

use anyhow::{Context, Result, ensure};

use super::ChainRef;
use super::spill_segments::{SegmentCut, SpillSegmentPlan};
use crate::MANIFEST_VERSION;
use crate::l3::{
    HandoffChain, HandoffManifest, HandoffSegmentRef, HandoffSegmentStore, ManifestPin,
    PayloadGeometry, chained_payload_digest,
};

/// Where one child segment comes from, in wire order.
#[derive(Debug, Clone, Copy)]
enum ChildSegment {
    /// The next segment of the parent, in the parent's order.
    Parent,
    /// `new_cuts[index]`.
    New(usize),
}

/// A chained spill in progress.
pub(super) struct ChainedSpill<'store> {
    parent: HandoffManifest,
    inherited: Vec<HandoffSegmentRef>,
    layout: Vec<ChildSegment>,
    new_cuts: Vec<SegmentCut>,
    kv_bytes: u64,
    /// Held until the child commits: the parent is what keeps the inherited
    /// segments referenced, so it must not be evicted under this write.
    _parent_pin: ManifestPin<'store>,
}

impl<'store> ChainedSpill<'store> {
    /// Plan the record `child` becomes as an extension of `chain`'s parent.
    /// `delta` describes the captured bytes: the rows from `from_token` to the
    /// end of the prefix and the whole recurrent tail. `segment_bytes` is the
    /// store's segment size for the tail.
    pub(super) fn plan(
        store: &'store HandoffSegmentStore,
        chain: &ChainRef,
        child: &HandoffManifest,
        delta: &PayloadGeometry,
        from_token: u64,
        segment_bytes: u64,
    ) -> Result<Self> {
        let _parent_pin = store.pin(&chain.parent_payload_digest);
        let parent = store
            .load_manifest(&chain.parent_payload_digest)
            .with_context(|| {
                format!(
                    "chained record cannot be written without its parent {}",
                    chain.parent_payload_digest
                )
            })?;
        ensure!(
            parent.token_count == chain.parent_token_count
                && parent.version == chain.parent_version,
            "chained record names parent {} as {} tokens at version {}, but the parent holds {} tokens at version {}",
            chain.parent_payload_digest,
            chain.parent_token_count,
            chain.parent_version,
            parent.token_count,
            parent.version
        );
        ensure!(
            parent.model_identity == child.model_identity
                && parent.state_identity == child.state_identity
                && parent.payload_kind == child.payload_kind,
            "a record extended from parent {} must share its model, state identity and payload kind",
            chain.parent_payload_digest
        );
        ensure!(
            parent.uses_native_kv_passthrough() && !parent.uses_cachegen_kv(),
            "parent {} is not a window-cut native KV record, so its segments cannot be extended in place",
            chain.parent_payload_digest
        );
        let window_rows = delta.window_rows;
        let inherited = inherited_parent_segments(&parent, window_rows, Some(delta.blocks.len()))?;
        ensure!(
            from_token == parent.token_count / window_rows * window_rows,
            "capture starts at token {from_token}, which is not the window boundary at or below the parent's {} tokens",
            parent.token_count
        );
        ensure!(
            from_token > 0,
            "parent {} holds less than one whole window, so there is nothing to inherit",
            chain.parent_payload_digest
        );
        let delta_rows = child
            .token_count
            .checked_sub(from_token)
            .context("chained record ends before its capture starts")?;
        ensure!(
            delta.rows == delta_rows && delta.tail_bytes == child.recurrent_bytes,
            "capture holds {} rows and {} tail bytes where {delta_rows} new tokens and {} recurrent bytes were expected",
            delta.rows,
            delta.tail_bytes,
            child.recurrent_bytes
        );
        let bytes_per_row = delta.bytes_per_row();
        ensure!(
            parent.kv_bytes == parent.token_count.saturating_mul(bytes_per_row),
            "parent {} holds {} KV bytes where {} tokens of {bytes_per_row} bytes each are expected",
            chain.parent_payload_digest,
            parent.kv_bytes,
            parent.token_count
        );
        let delta_kv_bytes = delta.total_bytes().saturating_sub(delta.tail_bytes);
        let windows = usize::try_from(delta_rows.div_ceil(window_rows))
            .context("window count exceeds usize")?;
        let mut new_cuts = SpillSegmentPlan {
            segment_bytes,
            kv_bytes: delta_kv_bytes,
            recurrent_bytes: child.recurrent_bytes,
            native_kv: true,
            cachegen: None,
        }
        .cuts(Some(delta));
        ensure!(
            new_cuts.len() >= inherited.len() * windows,
            "the capture plans {} segments for {} new windows",
            new_cuts.len(),
            inherited.len() * windows
        );
        // Window labels name token rows; keep them absolute in the child.
        for cut in new_cuts.iter_mut().take(inherited.len() * windows) {
            cut.label = window_label(&cut.label, from_token);
        }
        let runs = inherited.len();
        let mut layout =
            Vec::with_capacity(inherited.iter().map(Vec::len).sum::<usize>() + new_cuts.len());
        for (run, inherited) in inherited.iter().enumerate() {
            layout.extend((0..inherited.len()).map(|_| ChildSegment::Parent));
            layout.extend((run * windows..(run + 1) * windows).map(ChildSegment::New));
        }
        layout.extend((runs * windows..new_cuts.len()).map(ChildSegment::New));
        let kv_bytes = child.token_count.saturating_mul(bytes_per_row);
        Ok(Self {
            parent,
            inherited: inherited.into_iter().flatten().collect(),
            layout,
            new_cuts,
            kv_bytes,
            _parent_pin,
        })
    }

    /// The cuts over the captured bytes: the only segments this spill writes.
    pub(super) fn new_cuts(&self) -> &[SegmentCut] {
        &self.new_cuts
    }

    /// Complete `child` with every segment of the state, in wire order, and
    /// the chain binding it to its parent. `new_digests` are the digests of
    /// the captured segments, in `new_cuts` order. Returns the positions of
    /// the segments this record contributes.
    pub(super) fn finish(
        &self,
        new_digests: &[String],
        child: &mut HandoffManifest,
    ) -> Result<Vec<u32>> {
        let mut inherited = self.inherited.iter();
        let mut segments = Vec::with_capacity(self.layout.len());
        let mut new_segments = Vec::new();
        let mut offset = 0u64;
        for source in &self.layout {
            let mut reference = match source {
                ChildSegment::Parent => inherited
                    .next()
                    .context("chained spill ran out of inherited segments")?
                    .clone(),
                ChildSegment::New(index) => {
                    let cut = &self.new_cuts[*index];
                    new_segments.push(segments.len() as u32);
                    HandoffSegmentRef {
                        index: 0,
                        offset: 0,
                        bytes: cut.len,
                        digest: new_digests[*index].clone(),
                        codec_identity: Some(cut.representation.identity(cut.len)),
                        meta_json: (!cut.label.is_empty()).then(|| cut.label.clone()),
                    }
                }
            };
            reference.index = segments.len() as u32;
            reference.offset = offset;
            offset = offset.saturating_add(reference.bytes);
            segments.push(reference);
        }
        ensure!(
            inherited.next().is_none(),
            "chained spill did not place every inherited segment"
        );
        ensure!(
            offset == self.kv_bytes.saturating_add(child.recurrent_bytes),
            "chained record covers {offset} bytes where {} KV and {} recurrent bytes were expected",
            self.kv_bytes,
            child.recurrent_bytes
        );
        child.segments = segments;
        child.kv_bytes = self.kv_bytes;
        child.kv_decoded_bytes = self.kv_bytes;
        child.total_bytes = offset;
        child.payload_digest = chained_payload_digest(
            &self.parent.payload_digest,
            child.token_count,
            child
                .segments
                .iter()
                .map(|segment| (segment.index, segment.digest.as_str())),
        )?;
        child.chain = Some(HandoffChain {
            parent_payload_digest: self.parent.payload_digest.clone(),
            parent_token_count: self.parent.token_count,
            parent_version: self.parent.version,
            new_segments: new_segments.clone(),
            depth: self.parent.chain_depth().saturating_add(1),
        });
        // The chain is what only the chained format defines, so the child
        // stamps the current version even when its parent does not: a
        // chain-less parent is itself the version-4 layout it extends.
        child.version = MANIFEST_VERSION;
        Ok(new_segments)
    }
}

/// The segments a child cut on `window_rows`-token windows inherits from
/// `parent`: for every run, the parent's segments up to its last whole window.
/// `runs`, when the extending state's run count is known, must match the
/// parent's: a parent cut on other runs cannot be extended in place. Returned one list
/// per run, each in the parent's order.
pub(super) fn inherited_parent_segments(
    parent: &HandoffManifest,
    window_rows: u64,
    runs: Option<usize>,
) -> Result<Vec<Vec<HandoffSegmentRef>>> {
    let parent_tokens = parent.token_count;
    let kept_windows = parent_tokens / window_rows;
    ensure!(
        kept_windows > 0,
        "parent {} holds {parent_tokens} tokens, less than one {window_rows}-token window",
        parent.payload_digest
    );
    let kept_windows = usize::try_from(kept_windows).context("window count exceeds usize")?;
    let windows = usize::try_from(parent_tokens.div_ceil(window_rows))
        .context("window count exceeds usize")?;
    let kv_segments = parent
        .segments
        .iter()
        .filter(|segment| segment.offset < parent.kv_bytes)
        .collect::<Vec<_>>();
    let parent_runs = kv_segments.len() / windows;
    ensure!(
        parent_runs > 0 && kv_segments.len() == parent_runs * windows,
        "parent {} holds {} KV segments, which is not a whole number of {window_rows}-token windows per run",
        parent.payload_digest,
        kv_segments.len()
    );
    if let Some(expected) = runs {
        ensure!(
            parent_runs == expected,
            "parent {} was cut on {parent_runs} runs but the state extending it has {expected}",
            parent.payload_digest
        );
    }
    for (run, window_segments) in kv_segments.chunks(windows).enumerate() {
        // The first window of every run is whole: the parent holds at least
        // one window, so its stride is that window's bytes per row.
        let whole = window_segments[0].bytes;
        ensure!(
            whole.is_multiple_of(window_rows),
            "parent {} run {run} does not start on a whole window",
            parent.payload_digest
        );
        let stride = whole / window_rows;
        for (window, segment) in window_segments.iter().enumerate() {
            let rows = window_rows.min(parent_tokens - window as u64 * window_rows);
            ensure!(
                segment.bytes == rows.saturating_mul(stride),
                "parent {} segment {} holds {} bytes where window {window} of run {run} holds {}",
                parent.payload_digest,
                segment.index,
                segment.bytes,
                rows.saturating_mul(stride)
            );
        }
    }
    let mut per_run = Vec::with_capacity(parent_runs);
    for run in 0..parent_runs {
        let start = run * windows;
        per_run.push(
            kv_segments[start..start + kept_windows]
                .iter()
                .map(|segment| (*segment).clone())
                .collect(),
        );
    }
    Ok(per_run)
}

/// Shift a window label's row from capture-relative to prefix-absolute.
fn window_label(label: &str, from_token: u64) -> String {
    match label.rsplit_once(':') {
        Some((head, row)) => match row.parse::<u64>() {
            Ok(row) => format!("{head}:{}", row.saturating_add(from_token)),
            Err(_) => label.to_string(),
        },
        None => label.to_string(),
    }
}
