//! The client's side of the loose attention check ([`crate::attention`]):
//! the combination of a head's partials against the opened output, the
//! blocks it then picks, the proofs of the rows the node opens for them,
//! and the recomputation of those blocks' partials.

use std::collections::{BTreeMap, BTreeSet};

use anyhow::{Context, Result, bail, ensure};

use crate::attention::opening::{
    AttentionPartials, AttentionPick, BlockChallenge, BlockPick, RowOpening, RowProof, RowsOpening,
    SharedIndexerOpening, parse_hash, stored_digests,
};
use crate::attention::{
    AttentionLayout, AttentionOp, BLOCK_POSITIONS, BLOCKS_PER_PICK, ContextRow, SparseIndexer,
    block_partial_at, block_partial_masked, block_positions, blocks, context_len,
    context_positions, head_slice,
};
use crate::commitment::{
    leaf_index, mixing_leaf_from, mixing_rest, mixing_slot, prefix_leaf, root_from_path,
    slots_per_position, stored_leaf,
};
use crate::draw::DrawStream;
use crate::error_bound::{all_finite, within, worst, worst_of};
use crate::node_fault::BlameNode;
use crate::wire::{LeafOpening, MixingKind, Receipt, StageCommitment, mixing_bytes, mixing_values};

/// Relative tolerance on the Lightning Indexer score threshold `tau` when
/// verifying that selected positions score `>= tau` and unselected positions
/// score `<= tau`. Absorbs `f64 -> f32` rounding of `tau` while rejecting
/// forged sparse subsets.
pub const SPARSE_THRESHOLD_TOLERANCE: f64 = 1e-5;

/// A recomputed block's partial passes within this error, relative to the
/// partial's own scale. Both sides compute it in f64 from the same values.
pub const PARTIAL_TOLERANCE: f64 = 1e-6;
/// The least error within which the partials' combination passes against
/// the opened output, relative to the output's largest value: the tolerance
/// of a short context ([`combine_tolerance`]).
pub(crate) const COMBINE_TOLERANCE: f64 = 2e-2;
/// How the tolerance grows with the square root of the attended positions.
/// A flash-attention kernel that sums f16 values in f16 (CUDA prefill)
/// rounds each partial sum to 11 bits, and the rounding adds up like a
/// random walk over the context. Honest CUDA prefill was measured at up to
/// `0.54 * 2^-11 * sqrt(positions)` over 163 picks from 3,000 to 31,000
/// positions (`RECEIPTS_MEASUREMENTS.md`); this is `2 * 2^-11`, about 3.7
/// times that.
const COMBINE_TOLERANCE_PER_SQRT_POSITION: f64 = 1.0 / 1024.0;

/// The error within which the partials of a head that attends to `context`
/// positions pass against the opened output: [`COMBINE_TOLERANCE`] up to
/// about 420 positions, then growing with their square root (6.3e-2 at
/// 4,096 positions, 1.8e-1 at 32,768). A fixed tolerance fails honest long
/// turns: at 2e-2 a CUDA node was at 97% of it at 7,000 positions and past
/// it at 19,000.
pub(crate) fn combine_tolerance(context: usize) -> f64 {
    COMBINE_TOLERANCE.max(COMBINE_TOLERANCE_PER_SQRT_POSITION * (context as f64).sqrt())
}

/// Verified sparse Lightning Indexer state for one picked head.
#[derive(Clone, Debug)]
pub struct OpenedSparse {
    pub indexer_layer: u32,
    pub threshold: Option<f32>,
    pub masks: Vec<u64>,
    pub q: Vec<f32>,
    pub w: Vec<f32>,
}

/// One head's verified stored rows from [`verify_stored_rows`], keyed by
/// `(layer, position)` as `(ggml_type, bytes)` pairs in stored-row index order.
pub type VerifiedStoredRows = BTreeMap<(u32, u32), Vec<(i32, Vec<u8>)>>;

/// One picked head after the node opened its partials.
#[derive(Clone, Debug)]
pub struct OpenedHead {
    pub pick: AttentionPick,
    /// Layer whose stored K/V rows this head reads (same as `pick.layer` unless KV-shared).
    pub kv_layer: u32,
    pub head: u32,
    pub partials: Vec<f32>,
    /// The positions the query attends to, in order.
    pub context: Vec<u32>,
    /// Verified sparse Lightning Indexer selection, or `None` for dense attention.
    pub sparse: Option<OpenedSparse>,
    /// How far the partials combine from the opened output.
    pub combine_error: f64,
}

impl OpenedHead {
    pub fn passed(&self) -> bool {
        within(self.combine_error, self.tolerance())
    }

    /// Number of positions actively attended by this head (capped at `top_k`
    /// for sparse attention).
    pub fn attended_count(&self) -> usize {
        match &self.sparse {
            Some(sp) => sp.masks.iter().map(|m| m.count_ones() as usize).sum(),
            None => self.context.len(),
        }
    }

    /// The combine error this head passes within, for its attended positions.
    pub fn tolerance(&self) -> f64 {
        combine_tolerance(self.attended_count())
    }

    pub fn blocks(&self) -> usize {
        blocks(self.context.len())
    }
}

/// Checks that the partials the node opened for `pick` combine to the
/// output it opened at that position, `leaf`.
///
/// An error that blames the node ([`crate::node_fault::NodeFault`]) is a
/// defect of what it opened. Any other is an attention shape the check
/// does not follow, which says nothing about the node.
pub fn check_partials(
    layout: &AttentionLayout,
    pick: &AttentionPick,
    leaf: &LeafOpening,
    opened: &AttentionPartials,
) -> Result<OpenedHead> {
    check_partials_opt_receipt(None, layout, pick, leaf, opened)
}

/// [`check_partials`] with the signed `receipt`, required for sparse
/// IndexShare layers whose shared indexer opening must be verified against
/// the stage's Merkle root.
pub fn check_partials_with_receipt(
    receipt: &Receipt,
    layout: &AttentionLayout,
    pick: &AttentionPick,
    leaf: &LeafOpening,
    opened: &AttentionPartials,
) -> Result<OpenedHead> {
    check_partials_opt_receipt(Some(receipt), layout, pick, leaf, opened)
}

fn check_partials_opt_receipt(
    receipt: Option<&Receipt>,
    layout: &AttentionLayout,
    pick: &AttentionPick,
    leaf: &LeafOpening,
    opened: &AttentionPartials,
) -> Result<OpenedHead> {
    let op = &layout.op;
    op.check_shape()?;
    let head = pick.head_draw % u32::try_from(op.n_head)?;
    opened_head(receipt, layout, pick, leaf, opened, head).or_node_fault()
}

/// [`check_partials`] for the model's head `head`, once the auditor's own
/// layout is known to be one the check follows.
fn opened_head(
    receipt: Option<&Receipt>,
    layout: &AttentionLayout,
    pick: &AttentionPick,
    leaf: &LeafOpening,
    opened: &AttentionPartials,
    head: u32,
) -> Result<OpenedHead> {
    let op = &layout.op;
    ensure!(
        opened.head == head,
        "the node opened head {} for draw {}, the model's head is {head}",
        opened.head,
        pick.head_draw
    );
    // the length first: the context is as long as the position is large,
    // and only the receipt says how large that is
    let attended = context_len(op, pick.position);
    let n_blocks = attended.div_ceil(BLOCK_POSITIONS as u64);
    let partials = opened.values()?;
    let expected = n_blocks * op.partial_len() as u64;
    ensure!(
        partials.len() as u64 == expected,
        "{} partial values for {attended} attended positions",
        partials.len()
    );
    ensure!(all_finite(&partials), "a partial is not a number");
    let opened_sparse = match (&layout.sparse, &opened.sparse) {
        (None, None) => {
            check_sums(&partials, op.partial_len(), attended)?;
            None
        }
        (None, Some(_)) => {
            bail!("the node opened sparse selection masks for a dense attention layer")
        }
        (Some(_), None) => {
            bail!("the node omitted sparse selection masks for a sparse attention layer")
        }
        (Some(sp), Some(sel)) => {
            let masks = sel.block_masks()?;
            ensure!(
                masks.len() as u64 == n_blocks,
                "{} sparse block masks for {n_blocks} context blocks",
                masks.len()
            );
            let mut total_selected = 0u64;
            for (b, &mask) in masks.iter().enumerate() {
                let start = b as u64 * BLOCK_POSITIONS as u64;
                let len = attended.saturating_sub(start).min(BLOCK_POSITIONS as u64);
                let valid = if len == 64 {
                    u64::MAX
                } else {
                    (1u64 << len) - 1
                };
                ensure!(
                    mask & !valid == 0,
                    "sparse block {b} sets bits past its {len} valid positions"
                );
                total_selected += u64::from(mask.count_ones());
            }
            let expected_selected = attended.min(u64::from(sp.top_k));
            ensure!(
                total_selected == expected_selected,
                "sparse selection picked {total_selected} positions; expected {expected_selected}"
            );
            if attended <= u64::from(sp.top_k) {
                ensure!(
                    sel.threshold.is_none(),
                    "sparse selection reported a threshold when all {attended} positions fit within top_k {}",
                    sp.top_k
                );
            } else {
                let tau = sel.threshold.context(
                    "sparse selection omitted score threshold when context exceeds top_k",
                )?;
                ensure!(
                    tau.is_finite(),
                    "sparse selection threshold {tau} is not finite"
                );
            }
            check_sums_masked(&partials, op.partial_len(), &masks)?;
            let (idx_q, idx_w) =
                open_indexer_query(receipt, sp, pick, leaf, sel.shared_indexer.as_ref())?;
            Some(OpenedSparse {
                indexer_layer: sp.indexer_layer,
                threshold: sel.threshold,
                masks,
                q: idx_q,
                w: idx_w,
            })
        }
    };
    let context = context_positions(op, pick.position);
    let output = layout.output_values(&leaf.mixing)?;
    let head_index = usize::try_from(head)?;
    let output = head_slice(&output, head_index, op.head_dim_v)?;
    let mut combined = combine(op, head_index, &partials)?;
    if let Some(rotation) = &op.output_rotation {
        rotation.apply(&mut combined)?;
    }
    if let Some(gate) = layout.gate_values(&leaf.mixing)? {
        if gate.len() == op.n_head && op.head_dim_v != 1 {
            let g = f64::from(gate[head_index]);
            for value in &mut combined {
                *value *= g;
            }
        } else {
            let gate = head_slice(&gate, head_index, op.head_dim_v)?;
            for (value, &g) in combined.iter_mut().zip(gate) {
                *value *= f64::from(g);
            }
        }
    }
    Ok(OpenedHead {
        pick: pick.clone(),
        kv_layer: layout.kv_layer,
        head,
        combine_error: combine_error(&combined, output),
        partials,
        context,
        sparse: opened_sparse,
    })
}

fn open_indexer_query(
    receipt: Option<&Receipt>,
    sp: &SparseIndexer,
    pick: &AttentionPick,
    leaf: &LeafOpening,
    shared: Option<&SharedIndexerOpening>,
) -> Result<(Vec<f32>, Vec<f32>)> {
    if sp.indexer_layer == pick.layer {
        ensure!(
            shared.is_none(),
            "a full indexer layer must not attach a shared indexer opening"
        );
        return Ok((sp.q_values(&leaf.mixing)?, sp.w_values(&leaf.mixing)?));
    }
    let shared = shared.context("an IndexShare layer needs its shared indexer opening")?;
    let receipt = receipt.context("a receipt is required to verify a shared indexer opening")?;
    verify_shared_indexer(receipt, pick.position, sp.indexer_layer, shared)?;
    Ok((sp.q_values(&shared.mixing)?, sp.w_values(&shared.mixing)?))
}

fn verify_shared_indexer(
    receipt: &Receipt,
    position: u32,
    indexer_layer: u32,
    shared: &SharedIndexerOpening,
) -> Result<()> {
    ensure!(
        (receipt.position_start..receipt.position_end).contains(&position),
        "shared indexer position {position} is outside the turn"
    );
    ensure!(
        shared.mixing.iter().all(|m| m.kind != MixingKind::Stored),
        "shared indexer opening must not include stored rows"
    );
    let stage = receipt
        .stages
        .iter()
        .find(|s| (s.layer_start..s.layer_end).contains(&indexer_layer))
        .with_context(|| {
            format!("the receipt has no stage holding indexer layer {indexer_layer}")
        })?;
    let decoded = mixing_bytes(&shared.mixing)?;
    let rest_hash = mixing_rest(&crate::commitment::mixing_digests(&mixing_values(&decoded)));
    let stored_hash = parse_hash(&shared.stored)?;
    let leaf = mixing_leaf_from(position, indexer_layer, &rest_hash, &stored_hash);
    let index = leaf_index(
        position,
        mixing_slot(indexer_layer, stage.layer_start),
        receipt.position_start,
        slots_per_position(stage.layer_start, stage.layer_end),
    );
    let root = root_from_path(leaf, index, stage.leaf_count, &shared.path)?;
    ensure!(
        root == parse_hash(&stage.root)?,
        "shared indexer layer {indexer_layer} at position {position} is not in the stage tree"
    );
    Ok(())
}

/// Checks per-block partials for a sparse attention head against its bitmasks:
/// an empty block (`mask == 0`) must be all zeros, and a non-empty block of
/// `count` selected positions must sum its exponentials to `1..=count`.
fn check_sums_masked(partials: &[f32], len: usize, masks: &[u64]) -> Result<()> {
    for (b, (partial, &mask)) in partials.chunks(len).zip(masks).enumerate() {
        let count = mask.count_ones();
        if count == 0 {
            ensure!(
                partial.iter().all(|&v| v == 0.0),
                "sparse block {b} selected 0 positions but opened a non-zero partial"
            );
        } else {
            let sum = partial[1];
            ensure!(
                (1.0..=(count as f32)).contains(&sum),
                "sparse block {b}'s partial sums its exponentials to {sum}; {count} selected \
                 positions sum them to 1 to {count}"
            );
        }
    }
    Ok(())
}

/// Checks what every honest partial holds: its sum of exponentials counts
/// its largest logit once, at `exp(0) = 1`, and no more than one per
/// position of the block. The node sums them in f64 and rounds to f32,
/// which keeps both bounds exact. A partial outside them is no block's.
fn check_sums(partials: &[f32], len: usize, attended: u64) -> Result<()> {
    for (b, partial) in partials.chunks(len).enumerate() {
        let start = b as u64 * BLOCK_POSITIONS as u64;
        let positions = attended.saturating_sub(start).min(BLOCK_POSITIONS as u64) as f32;
        let sum = partial[1];
        ensure!(
            (1.0..=positions).contains(&sum),
            "block {b}'s partial sums its exponentials to {sum}; a block of {positions} \
             positions sums them to 1 to {positions}"
        );
    }
    Ok(())
}

/// The blocks the client recomputes for each opened head, drawn from
/// `seed`, which the node cannot know before it opened the partials.
pub fn block_challenge(receipt_id: &str, heads: &[OpenedHead], seed: &[u8]) -> BlockChallenge {
    let picks = heads
        .iter()
        .map(|h| BlockPick {
            position: h.pick.position,
            layer: h.pick.layer,
            blocks: draw_blocks(seed, &h.pick, &block_masses(&h.partials, h.blocks())),
        })
        .collect();
    BlockChallenge {
        receipt_id: receipt_id.to_owned(),
        picks,
        proof: None,
    }
}

/// Each block's steering weight in the combination: the larger of its
/// normalized softmax denominator share (`exp(max - largest) * sum`) and its
/// normalized weighted value-vector contribution (`exp(max - largest) * ||v||_2`).
/// Including the value-vector norm prevents a forged block with a tiny `max`
/// and a huge value vector from hiding from the weighted draw.
fn block_masses(partials: &[f32], n_blocks: usize) -> Vec<f64> {
    let len = partials.len() / n_blocks.max(1);
    if len < 2 || n_blocks == 0 {
        return vec![1.0; n_blocks];
    }
    let blocks = partials.chunks(len);
    let largest = blocks
        .clone()
        .filter(|p| p[1] > 0.0)
        .map(|p| f64::from(p[0]))
        .fold(f64::NEG_INFINITY, f64::max);
    if !largest.is_finite() {
        return vec![1.0; n_blocks];
    }
    let mut denom = Vec::with_capacity(n_blocks);
    let mut numer = Vec::with_capacity(n_blocks);
    for p in blocks {
        if p[1] <= 0.0 {
            denom.push(0.0);
            numer.push(0.0);
            continue;
        }
        let scale = (f64::from(p[0]) - largest).exp();
        let d = scale * f64::from(p[1]).max(0.0);
        let v_norm = p[2..]
            .iter()
            .map(|&x| f64::from(x).powi(2))
            .sum::<f64>()
            .sqrt();
        let n = scale * v_norm;
        denom.push(if d.is_finite() { d } else { 0.0 });
        numer.push(if n.is_finite() { n } else { 0.0 });
    }
    let denom_total: f64 = denom.iter().sum();
    let numer_total: f64 = numer.iter().sum();
    denom
        .into_iter()
        .zip(numer)
        .map(|(d, n)| {
            let d_share = if denom_total.is_finite() && denom_total > 0.0 {
                d / denom_total
            } else {
                0.0
            };
            let n_share = if numer_total.is_finite() && numer_total > 0.0 {
                n / numer_total
            } else {
                0.0
            };
            d_share.max(n_share)
        })
        .collect()
}

/// [`BLOCKS_PER_PICK`] distinct blocks of the `masses.len()` blocks, sorted;
/// every block when there are no more. The first is drawn in proportion to
/// the mass the node's partials claim for each block, so a false block that
/// steers the combination is the one most likely recomputed. The second is
/// drawn uniformly from the others, so a block the partials make small, as
/// one the node dropped, is still drawn.
pub(crate) fn draw_blocks(seed: &[u8], pick: &AttentionPick, masses: &[f64]) -> Vec<u32> {
    let n = u32::try_from(masses.len()).unwrap_or(u32::MAX);
    if masses.len() <= BLOCKS_PER_PICK {
        return (0..n).collect();
    }
    let label = format!("attention/{}/{}", pick.position, pick.layer);
    let mut picked = BTreeSet::from([weighted_block(seed, &label, masses)]);
    let mut stream = DrawStream::new(seed, &label);
    while picked.len() < BLOCKS_PER_PICK {
        picked.insert(stream.in_range(0..n));
    }
    picked.into_iter().collect()
}

/// A block drawn in proportion to `masses`; uniformly when they hold no
/// usable mass.
fn weighted_block(seed: &[u8], label: &str, masses: &[f64]) -> u32 {
    let mut stream = DrawStream::new(seed, &format!("{label}/mass"));
    let total: f64 = masses.iter().sum();
    let n = u32::try_from(masses.len()).unwrap_or(u32::MAX);
    if !(total.is_finite() && total > 0.0) {
        return stream.in_range(0..n);
    }
    let target = stream.unit() * total;
    let mut cumulative = 0.0;
    for (b, mass) in (0..n).zip(masses) {
        cumulative += mass;
        if target < cumulative {
            return b;
        }
    }
    n - 1
}

/// Checks that `opening` holds exactly the rows `blocks` asks of `heads`
/// (one head per pick of `blocks`, in order): one part per stage of the
/// receipt, in order, and every position of every picked block, once. A
/// node that left a row out, sent one twice or added one fails here, so
/// the recomputation reads the rows it asked for and no others.
///
/// An error is the node's fault.
pub fn verify_answer(
    receipt: &Receipt,
    blocks: &BlockChallenge,
    heads: &[OpenedHead],
    opening: &RowsOpening,
) -> Result<()> {
    answered_rows(receipt, blocks, heads, opening).or_node_fault()
}

fn answered_rows(
    receipt: &Receipt,
    blocks: &BlockChallenge,
    heads: &[OpenedHead],
    opening: &RowsOpening,
) -> Result<()> {
    ensure!(
        opening.receipt_id == receipt.receipt_id,
        "the rows name another receipt"
    );
    let stages: Vec<u32> = receipt.stages.iter().map(|s| s.stage_index).collect();
    let opened: Vec<u32> = opening.stages.iter().map(|s| s.stage_index).collect();
    ensure!(
        opened == stages,
        "the rows come from stages {opened:?}; the receipt's stages are {stages:?}"
    );
    ensure!(
        heads.len() == blocks.picks.len(),
        "the block challenge names {} picks; the opening has {}",
        blocks.picks.len(),
        heads.len()
    );
    let mut wanted = BTreeSet::new();
    for (head, pick) in heads.iter().zip(&blocks.picks) {
        for &block in &pick.blocks {
            wanted.extend(block_positions(&head.context, block).map(|p| (head.kv_layer, p)));
            if let Some(sparse) = &head.sparse
                && sparse.indexer_layer != head.kv_layer
            {
                wanted.extend(
                    block_positions(&head.context, block).map(|p| (sparse.indexer_layer, p)),
                );
            }
        }
    }
    let mut seen = BTreeSet::new();
    for row in opening.stages.iter().flat_map(|s| &s.rows) {
        let key = (row.layer, row.position);
        ensure!(
            wanted.contains(&key) && seen.insert(key),
            "the row at position {} of layer {} is not one the blocks ask for, once",
            row.position,
            row.layer
        );
    }
    if let Some((layer, position)) = wanted.difference(&seen).next() {
        bail!("the row at position {position} of layer {layer} is not opened");
    }
    Ok(())
}

/// Verifies the Merkle proofs and cache types of all opened rows, returning
/// their raw `(ggml_type, bytes)` rows keyed by `(layer, position)` so both
/// K/V attention and sparse Lightning Indexer checks can decode the stores
/// they read.
///
/// An error is the node's fault.
pub fn verify_stored_rows(receipt: &Receipt, opening: &RowsOpening) -> Result<VerifiedStoredRows> {
    committed_stored_rows(receipt, opening).or_node_fault()
}

fn committed_stored_rows(receipt: &Receipt, opening: &RowsOpening) -> Result<VerifiedStoredRows> {
    ensure!(
        opening.receipt_id == receipt.receipt_id,
        "the rows name another receipt"
    );
    let mut rows = BTreeMap::new();
    for stage_rows in &opening.stages {
        let stage = receipt
            .stages
            .iter()
            .find(|s| s.stage_index == stage_rows.stage_index)
            .with_context(|| format!("the receipt has no stage {}", stage_rows.stage_index))?;
        for row in &stage_rows.rows {
            ensure!(
                (stage.layer_start..stage.layer_end).contains(&row.layer),
                "stage {} opened a row of layer {}",
                stage.stage_index,
                row.layer
            );
            verify_row(receipt, stage, row)
                .with_context(|| format!("position {}, layer {}", row.position, row.layer))?;
            let mut stored = Vec::with_capacity(row.stored.len());
            for s in &row.stored {
                let name = crate::cache_types::name(s.ggml_type);
                ensure!(
                    stage.cache_types.contains(&name),
                    "position {}: a stored row is {name}, which the receipt does not name",
                    row.position
                );
                ensure!(
                    crate::cache_types::audited(s.ggml_type).is_some(),
                    "position {}: a stored row is {name}, which is not an audited cache type",
                    row.position
                );
                stored.push((s.ggml_type, s.bytes()?.context("a stored row is absent")?));
            }
            rows.insert((row.layer, row.position), stored);
        }
    }
    Ok(rows)
}

/// The K and V rows of every opened position, by (layer, position), each
/// checked against the receipt.
///
/// An error is the node's fault.
pub fn verify_rows(
    receipt: &Receipt,
    layouts: &BTreeMap<u32, AttentionLayout>,
    opening: &RowsOpening,
) -> Result<BTreeMap<(u32, u32), ContextRow>> {
    committed_rows(receipt, layouts, opening).or_node_fault()
}

fn committed_rows(
    receipt: &Receipt,
    layouts: &BTreeMap<u32, AttentionLayout>,
    opening: &RowsOpening,
) -> Result<BTreeMap<(u32, u32), ContextRow>> {
    let raw = committed_stored_rows(receipt, opening)?;
    let mut rows = BTreeMap::new();
    for ((layer, position), stored) in raw {
        let layout = layouts
            .get(&layer)
            .or_else(|| layouts.values().find(|l| l.kv_layer == layer))
            .with_context(|| format!("layer {layer} has no attention to check"))?;
        let slices: Vec<(i32, &[u8])> = stored.iter().map(|(t, b)| (*t, b.as_slice())).collect();
        rows.insert((layer, position), layout.context_row(position, &slices)?);
    }
    Ok(rows)
}

fn verify_row(receipt: &Receipt, stage: &StageCommitment, row: &RowOpening) -> Result<()> {
    let stored = stored_leaf(row.position, row.layer, &stored_digests(&row.stored)?);
    match &row.proof {
        RowProof::Turn { rest, path } => {
            ensure!(
                (receipt.position_start..receipt.position_end).contains(&row.position),
                "the turn did not compute this position"
            );
            let leaf = mixing_leaf_from(row.position, row.layer, &parse_hash(rest)?, &stored);
            let index = leaf_index(
                row.position,
                mixing_slot(row.layer, stage.layer_start),
                receipt.position_start,
                slots_per_position(stage.layer_start, stage.layer_end),
            );
            let root = root_from_path(leaf, index, stage.leaf_count, path)?;
            ensure!(
                root == parse_hash(&stage.root)?,
                "the mixing leaf is not in the stage tree"
            );
        }
        RowProof::Prefix {
            cell,
            cell_path,
            leaves,
            prefix_path,
        } => {
            let prefix = stage
                .prefix
                .as_ref()
                .context("the stage committed no prefix")?;
            ensure!(
                prefix.positions == receipt.position_start && row.position < prefix.positions,
                "the prefix does not hold one cell per position below the turn"
            );
            let digest = root_from_path(
                stored,
                u64::from(row.layer - stage.layer_start),
                u64::from(stage.layer_end - stage.layer_start),
                cell_path,
            )?;
            let root = root_from_path(
                // the leaf binds the cell's index alone, not its stream
                prefix_leaf(
                    i32::try_from(row.position)?,
                    *cell,
                    &digest,
                    &parse_hash(leaves)?,
                ),
                u64::from(row.position),
                u64::from(prefix.positions),
                prefix_path,
            )?;
            ensure!(
                root == parse_hash(&prefix.root)?,
                "the cell is not in the prefix tree"
            );
        }
    }
    Ok(())
}

/// [`check_blocks`] over raw [`VerifiedStoredRows`], verifying both the
/// attention partials and (for sparse DSA layers) every challenged block's
/// Lightning Indexer scores against the committed threshold and bitmask.
///
/// An error is the node's fault.
pub fn check_blocks_with_stored(
    layout: &AttentionLayout,
    head: &OpenedHead,
    pick: &BlockPick,
    q: &[f32],
    bias_table: Option<&[f32]>,
    stored_rows: &VerifiedStoredRows,
) -> Result<f64> {
    recomputed_blocks_with_stored(layout, head, pick, q, bias_table, stored_rows).or_node_fault()
}

fn recomputed_blocks_with_stored(
    layout: &AttentionLayout,
    head: &OpenedHead,
    pick: &BlockPick,
    q: &[f32],
    bias_table: Option<&[f32]>,
    stored_rows: &VerifiedStoredRows,
) -> Result<f64> {
    let op = &layout.op;
    let bias = match (layout.bias_table, bias_table) {
        (Some((_, extent)), Some(table)) => Some((table, extent)),
        (Some(_), None) => bail!("the attention bias table is not opened"),
        (None, _) => None,
    };
    let len = op.partial_len();
    let mut worst: f64 = 0.0;
    for &block in &pick.blocks {
        let positions: Vec<u32> = block_positions(&head.context, block).collect();
        ensure!(!positions.is_empty(), "block {block} is past the context");
        let context = positions
            .iter()
            .map(|&position| {
                let raw = stored_rows
                    .get(&(layout.kv_layer, position))
                    .with_context(|| {
                        format!(
                            "the KV row at position {position} of layer {} is not opened",
                            layout.kv_layer
                        )
                    })?;
                let slices: Vec<(i32, &[u8])> =
                    raw.iter().map(|(t, b)| (*t, b.as_slice())).collect();
                layout.context_row(position, &slices)
            })
            .collect::<Result<Vec<_>>>()?;
        let recomputed = if let (Some(sp), Some(opened_sp)) = (&layout.sparse, &head.sparse) {
            let mask = *opened_sp
                .masks
                .get(block as usize)
                .context("the sparse selection masks end before the block")?;
            if let Some(tau) = opened_sp.threshold {
                let tol = SPARSE_THRESHOLD_TOLERANCE * f64::from(tau).abs().max(1.0);
                for (i, &position) in positions.iter().enumerate() {
                    let raw = stored_rows
                        .get(&(sp.indexer_layer, position))
                        .with_context(|| {
                            format!(
                                "the indexer row at position {position} of layer {} is not opened",
                                sp.indexer_layer
                            )
                        })?;
                    let slices: Vec<(i32, &[u8])> =
                        raw.iter().map(|(t, b)| (*t, b.as_slice())).collect();
                    let k_idx = sp.key_row(&slices)?;
                    let score = sp.score(&opened_sp.q, &opened_sp.w, &k_idx);
                    if (mask >> i) & 1 != 0 {
                        ensure!(
                            score + tol >= f64::from(tau),
                            "selected position {position} of block {block} has indexer score \
                             {score:.6}, below threshold {tau:.6}"
                        );
                    } else {
                        ensure!(
                            score - tol <= f64::from(tau),
                            "unselected position {position} of block {block} has indexer score \
                             {score:.6}, above threshold {tau:.6}"
                        );
                    }
                }
            }
            block_partial_masked(
                op,
                usize::try_from(head.head)?,
                head.pick.position,
                q,
                bias,
                &context,
                mask,
            )?
        } else {
            block_partial_at(
                op,
                usize::try_from(head.head)?,
                head.pick.position,
                q,
                bias,
                &context,
            )?
        };
        let start = block as usize * len;
        let opened = head
            .partials
            .get(start..start + len)
            .context("the partials end before the block")?;
        worst = crate::error_bound::worst(worst, partial_error(opened, &recomputed));
    }
    Ok(worst)
}

/// The largest error of the picked blocks' partials, recomputed from the
/// committed q and the opened rows, against the partials the node opened.
///
/// An error is the node's fault: a row or a partial the recomputation
/// needs is missing from what it opened.
pub fn check_blocks(
    layout: &AttentionLayout,
    head: &OpenedHead,
    pick: &BlockPick,
    q: &[f32],
    bias_table: Option<&[f32]>,
    rows: &BTreeMap<(u32, u32), ContextRow>,
) -> Result<f64> {
    recomputed_blocks(layout, head, pick, q, bias_table, rows).or_node_fault()
}

fn recomputed_blocks(
    layout: &AttentionLayout,
    head: &OpenedHead,
    pick: &BlockPick,
    q: &[f32],
    bias_table: Option<&[f32]>,
    rows: &BTreeMap<(u32, u32), ContextRow>,
) -> Result<f64> {
    let op = &layout.op;
    let bias = match (layout.bias_table, bias_table) {
        (Some((_, extent)), Some(table)) => Some((table, extent)),
        (Some(_), None) => bail!("the attention bias table is not opened"),
        (None, _) => None,
    };
    let len = op.partial_len();
    let mut worst: f64 = 0.0;
    for &block in &pick.blocks {
        let context = block_positions(&head.context, block)
            .map(|position| {
                rows.get(&(layout.kv_layer, position))
                    .cloned()
                    .with_context(|| format!("the row at position {position} is not opened"))
            })
            .collect::<Result<Vec<_>>>()?;
        ensure!(!context.is_empty(), "block {block} is past the context");
        let recomputed = block_partial_at(
            op,
            usize::try_from(head.head)?,
            head.pick.position,
            q,
            bias,
            &context,
        )?;
        let start = block as usize * len;
        let opened = head
            .partials
            .get(start..start + len)
            .context("the partials end before the block")?;
        worst = crate::error_bound::worst(worst, partial_error(opened, &recomputed));
    }
    Ok(worst)
}

/// Whether a block's recomputed partial is within the tolerance of the
/// node's.
pub fn block_passed(error: f64) -> bool {
    within(error, PARTIAL_TOLERANCE)
}
/// The head's normalized output from its partials.
pub fn combine(op: &AttentionOp, head: usize, partials: &[f32]) -> Result<Vec<f64>> {
    let len = op.partial_len();
    ensure!(
        !partials.is_empty() && partials.len().is_multiple_of(len),
        "partials of {} values are not whole blocks of {len}",
        partials.len()
    );
    // `f64::max` below would drop a partial that is not a number
    ensure!(
        crate::error_bound::all_finite(partials),
        "a partial is not a number"
    );
    let sink = op
        .sinks
        .as_ref()
        .and_then(|s| s.get(head))
        .map_or(f64::NEG_INFINITY, |&s| f64::from(s));
    let max = partials
        .chunks(len)
        .filter(|p| p[1] > 0.0)
        .map(|p| f64::from(p[0]))
        .fold(sink, f64::max);
    ensure!(max.is_finite(), "no partial has a finite logit");
    let mut sum = (sink - max).exp();
    let mut out = vec![0.0; op.head_dim_v];
    for p in partials.chunks(len) {
        if p[1] <= 0.0 {
            continue;
        }
        let scale = (f64::from(p[0]) - max).exp();
        sum += scale * f64::from(p[1]);
        for (o, &x) in out.iter_mut().zip(&p[2..]) {
            *o += scale * f64::from(x);
        }
    }
    ensure!(sum > 0.0, "the partials sum to nothing");
    for o in &mut out {
        *o /= sum;
    }
    Ok(out)
}

/// How far an opened block partial is from the client's recomputation:
/// the largest of the logit's error (relative to the logit's size, at
/// least 1) and the sum's and values' errors, each relative to the
/// largest of them, which the node rounds to f32.
pub(crate) fn partial_error(opened: &[f32], recomputed: &[f64]) -> f64 {
    if opened.len() != recomputed.len() || recomputed.len() < 2 {
        return f64::INFINITY;
    }
    let max_err = (f64::from(opened[0]) - recomputed[0]).abs() / recomputed[0].abs().max(1.0);
    let scale = worst(
        f64::MIN_POSITIVE,
        worst_of(recomputed[1..].iter().map(|x| x.abs())),
    );
    let rest = worst_of(
        opened[1..]
            .iter()
            .zip(&recomputed[1..])
            .map(|(&a, &b)| (f64::from(a) - b).abs() / scale),
    );
    worst(max_err, rest)
}

/// How far the combination is from the opened output's head, relative to
/// the larger of their largest values.
pub fn combine_error(combined: &[f64], opened: &[f32]) -> f64 {
    if combined.len() != opened.len() {
        return f64::INFINITY;
    }
    let values = combined
        .iter()
        .map(|x| x.abs())
        .chain(opened.iter().map(|&x| f64::from(x).abs()));
    let scale = worst(worst_of(values), f64::MIN_POSITIVE);
    let err = worst_of(
        combined
            .iter()
            .zip(opened)
            .map(|(&a, &b)| (a - f64::from(b)).abs()),
    );
    // an infinite error over an infinite scale is not a number
    worst(err / scale, 0.0)
}

#[cfg(test)]
mod tests;
