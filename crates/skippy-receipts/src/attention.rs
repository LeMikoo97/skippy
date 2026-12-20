//! The loose attention check (`docs/design/RECEIPTS.md`,
//! Verification, step 5): the part that the node and the client share.
//!
//! An opened attention output is checked against the committed context
//! without the client reading all of it. The positions a query attends to
//! are cut into blocks of [`BLOCK_POSITIONS`]. For a head, a block's
//! flash-attention partial is its largest logit, the sum of the
//! exponentials of its logits below that, and their sum of values weighted
//! by them. The node commits every head's partials in its opening. The
//! client then draws a head and a few blocks, recomputes those blocks'
//! partials from the committed q, K and V, and checks that all the head's
//! partials combine to the opened output.
//!
//! A node that cut the context computed its output from fewer blocks. Its
//! partials either combine to that output, and then a block it dropped
//! gives a partial the client recomputes differently, or they are the
//! honest ones and do not combine to its output.
//!
//! Partials are a function of the committed values alone, so the node
//! computes them on its CPU, in f64, and the client's recomputation of a
//! block matches them closely. Only the combination is compared loosely,
//! because the node's backend computed the output with its own kernel.
//!
//! This module holds what both sides need for that: how a layer's
//! attention is laid out ([`AttentionLayout`], [`AttentionOp`]), which
//! positions a query attends to and how they are cut into blocks, the
//! partial of a block ([`block_partial`]), and what the two sides send
//! ([`opening`]). The node opens partials and rows in
//! [`crate::recorder`]. The client checks them in
//! [`crate::attention_check`].

use anyhow::{Context, Result, bail, ensure};

use crate::activation_rounding::Profile;
use crate::node_fault::{ensure_node, node_fault};
use crate::wire::{MixingKind, TensorOpening};

pub mod opening;

/// Attended positions per block.
pub const BLOCK_POSITIONS: usize = 64;

/// Which positions a query reads.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Window {
    /// Every earlier position, and its own.
    Causal,
    /// The last `n` positions up to its own.
    Sliding(u32),
    /// Earlier positions in its own chunk of `n`.
    Chunked(u32),
}

impl Window {
    pub fn attends(self, query: u32, key: u32) -> bool {
        if key > query {
            return false;
        }
        match self {
            Self::Causal => true,
            Self::Sliding(n) => query - key < n,
            Self::Chunked(n) => n > 0 && key / n == query / n,
        }
    }
}

/// Blocks of a picked head the client recomputes.
pub(crate) const BLOCKS_PER_PICK: usize = 2;

/// Sparse top-K Lightning Indexer layout for a DSA attention op.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SparseIndexer {
    /// Layer that owns `q_input`, `w_input`, and `k_store` (equals
    /// `AttentionLayout::layer` unless this layer shares an earlier layer's top-K).
    pub indexer_layer: u32,
    /// Maximum context positions selected per query (`indexer_top_k`).
    pub top_k: u32,
    /// Number of Lightning Indexer query heads.
    pub n_head: usize,
    /// Indexer key/query head dimension.
    pub head_dim: usize,
    /// Indexer query `q` among `indexer_layer`'s mixing inputs.
    pub q_input: u32,
    /// Pre-scaled indexer head weights `w` among `indexer_layer`'s mixing inputs.
    pub w_input: u32,
    /// Stored indexer keys `k` among `indexer_layer`'s stored rows.
    pub k_store: u32,
}

impl SparseIndexer {
    pub fn q_values(&self, mixing: &[TensorOpening]) -> Result<Vec<f32>> {
        let q = opened_f32(mixing, MixingKind::Input, self.q_input, "indexer q")?;
        let expected = self
            .n_head
            .checked_mul(self.head_dim)
            .context("indexer q size overflows")?;
        ensure_node!(
            q.len() == expected,
            "indexer q has {} values, expected {expected}",
            q.len()
        );
        Ok(q)
    }

    pub fn w_values(&self, mixing: &[TensorOpening]) -> Result<Vec<f32>> {
        let w = opened_f32(mixing, MixingKind::Input, self.w_input, "indexer weights")?;
        ensure_node!(
            w.len() == self.n_head,
            "indexer weights has {} values, expected {}",
            w.len(),
            self.n_head
        );
        Ok(w)
    }

    pub fn key_row(&self, stored: &[(i32, &[u8])]) -> Result<Vec<f64>> {
        let Some((ggml_type, bytes)) = stored.get(self.k_store as usize) else {
            node_fault!("indexer stored row {} is missing", self.k_store);
        };
        let row = crate::cache_types::decode_row(*ggml_type, bytes)?;
        ensure_node!(
            row.len() == self.head_dim,
            "indexer key row {} holds {} values, expected {}",
            self.k_store,
            row.len(),
            self.head_dim
        );
        Ok(row)
    }

    /// Computes the Lightning Indexer score `sum_h w[h] * max(0, q[h] . k)` in f64.
    pub fn score(&self, q: &[f32], w: &[f32], k: &[f64]) -> f64 {
        let mut total = 0.0f64;
        for (h, &weight) in w.iter().enumerate().take(self.n_head) {
            let start = h * self.head_dim;
            let dot: f64 = q[start..start + self.head_dim]
                .iter()
                .zip(k)
                .map(|(&qv, &kv)| f64::from(qv) * kv)
                .sum();
            if dot > 0.0 {
                total += dot * f64::from(weight);
            }
        }
        total
    }

    /// Selects the top-K context positions for a query and returns
    /// `(threshold, block_masks)` with one 64-position bitmask per block.
    pub fn select_blocks(
        &self,
        q: &[f32],
        w: &[f32],
        indexer_keys: &[Vec<f64>],
    ) -> (Option<f32>, Vec<u64>) {
        let n = indexer_keys.len();
        let n_blocks = blocks(n);
        let top_k = usize::try_from(self.top_k).unwrap_or(usize::MAX);
        if n <= top_k {
            let mut masks = vec![0u64; n_blocks];
            for (b, mask) in masks.iter_mut().enumerate() {
                let len = (n - b * BLOCK_POSITIONS).min(BLOCK_POSITIONS);
                *mask = if len == 64 {
                    u64::MAX
                } else {
                    (1u64 << len) - 1
                };
            }
            return (None, masks);
        }
        let mut scored: Vec<(f64, usize)> = indexer_keys
            .iter()
            .enumerate()
            .map(|(i, k)| (self.score(q, w, k), i))
            .collect();
        scored.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
        let threshold = scored[top_k - 1].0 as f32;
        let mut masks = vec![0u64; n_blocks];
        for &(_, idx) in &scored[..top_k] {
            masks[idx / BLOCK_POSITIONS] |= 1u64 << (idx % BLOCK_POSITIONS);
        }
        (Some(threshold), masks)
    }
}

/// One attention op of a layer as the graph computes it, by the indices
/// of its values among the layer's committed tensors.
#[derive(Clone, Debug, PartialEq)]
pub struct AttentionLayout {
    pub layer: u32,
    /// Layer whose stored K/V rows this attention op reads (same as `layer` unless KV-shared).
    pub kv_layer: u32,
    pub op: AttentionOp,
    /// q, among the layer's mixing inputs.
    pub q_input: u32,
    /// K and V rows, among the layer's stored rows.
    pub k_store: u32,
    pub v_store: u32,
    /// The attention output, among the layer's mixing outputs.
    pub output: u32,
    /// A gate among the layer's mixing inputs that multiplies the
    /// attention output, value by value (or one scalar per head), before it
    /// leaves the token-mixing region; the committed output is the gated one.
    pub output_gate: Option<u32>,
    /// Per-token relative-position bias table among the layer's mixing inputs,
    /// as `(mixing_input_index, bias_extent)`.
    pub bias_table: Option<(u32, u32)>,
    /// Sparse top-K Lightning Indexer descriptor, or `None` for dense attention.
    pub sparse: Option<SparseIndexer>,
}

/// An attention op of a layer, or why the check cannot follow it.
pub type AttentionDescriptor = std::result::Result<AttentionLayout, String>;

/// The attention op the check follows in a layer described by
/// `descriptors`: `None` for a layer without attention, an error for one
/// the check cannot follow.
pub fn layer_layout(descriptors: &[AttentionDescriptor]) -> Result<Option<&AttentionLayout>> {
    match descriptors {
        [] => Ok(None),
        [Ok(layout)] => Ok(Some(layout)),
        [Err(reason)] => bail!("{reason}"),
        _ => bail!("a layer with {} attention ops", descriptors.len()),
    }
}

/// The positions a query at `position` attends to, in order, when the
/// sequence holds every position from 0.
///
/// The list has an entry per attended position, and a position is as large
/// as a receipt says. A client checks what the node opened against
/// [`context_len`] before it calls this.
pub(crate) fn context_positions(op: &AttentionOp, position: u32) -> Vec<u32> {
    let first = match op.window {
        Window::Causal => 0,
        Window::Sliding(n) => position.saturating_sub(n.saturating_sub(1)),
        Window::Chunked(n) if n > 0 => position - position % n,
        Window::Chunked(_) => return Vec::new(),
    };
    (first..=position)
        .filter(|&key| op.window.attends(position, key))
        .collect()
}

/// How many positions a query at `position` attends to: the length of
/// [`context_positions`], without making the list.
pub(crate) fn context_len(op: &AttentionOp, position: u32) -> u64 {
    let upto = u64::from(position) + 1;
    match op.window {
        Window::Causal => upto,
        Window::Sliding(n) => upto.min(u64::from(n)),
        Window::Chunked(0) => 0,
        Window::Chunked(n) => u64::from(position % n) + 1,
    }
}

impl AttentionLayout {
    /// The layer's q at one position, from its opened mixing values.
    pub fn q_values(&self, mixing: &[TensorOpening]) -> Result<Vec<f32>> {
        opened_f32(mixing, MixingKind::Input, self.q_input, "q")
    }

    /// The layer's attention output at one position.
    pub(crate) fn output_values(&self, mixing: &[TensorOpening]) -> Result<Vec<f32>> {
        opened_f32(
            mixing,
            MixingKind::Output,
            self.output,
            "the attention output",
        )
    }

    /// The gate the attention output is multiplied by at one position, or
    /// `None` for an ungated output.
    pub(crate) fn gate_values(&self, mixing: &[TensorOpening]) -> Result<Option<Vec<f32>>> {
        self.output_gate
            .map(|gate| opened_f32(mixing, MixingKind::Input, gate, "the attention output gate"))
            .transpose()
    }

    /// The per-token relative-position bias table at one position, or `None`.
    pub fn bias_table_values(&self, mixing: &[TensorOpening]) -> Result<Option<Vec<f32>>> {
        self.bias_table
            .map(|(index, _)| {
                opened_f32(mixing, MixingKind::Input, index, "the attention bias table")
            })
            .transpose()
    }

    /// The K and V rows of one position from the layer's stored rows, by
    /// index, in their cache types. A row that is missing, of a type the
    /// auditor does not check, of another length than the layer's heads, or
    /// that holds a value that is not a number, is the node's fault.
    pub(crate) fn context_row(&self, position: u32, stored: &[(i32, &[u8])]) -> Result<ContextRow> {
        let op = &self.op;
        let read = |index: u32, len: usize| -> Result<Vec<f64>> {
            let Some((ggml_type, bytes)) = stored.get(index as usize) else {
                node_fault!("stored row {index} is missing");
            };
            let row = crate::cache_types::decode_row(*ggml_type, bytes)?;
            ensure_node!(
                row.len() == len,
                "stored row {index} holds {} values, the layer's heads {len}",
                row.len()
            );
            Ok(row)
        };
        let key = read(self.k_store, op.n_head_kv * op.head_dim_k)?;
        let value = if self.v_store == self.k_store {
            ensure_node!(
                op.head_dim_v <= op.head_dim_k,
                "shared K/V store value head dim {} exceeds key head dim {}",
                op.head_dim_v,
                op.head_dim_k
            );
            let mut v = Vec::with_capacity(op.n_head_kv * op.head_dim_v);
            for h in 0..op.n_head_kv {
                let start = h * op.head_dim_k;
                v.extend_from_slice(&key[start..start + op.head_dim_v]);
            }
            v
        } else {
            read(self.v_store, op.n_head_kv * op.head_dim_v)?
        };
        Ok(ContextRow {
            position,
            key,
            value,
        })
    }
}

fn opened_f32(
    mixing: &[TensorOpening],
    kind: MixingKind,
    index: u32,
    what: &str,
) -> Result<Vec<f32>> {
    mixing
        .iter()
        .find(|m| m.kind == kind && m.index == index)
        .with_context(|| format!("{what} is not opened"))?
        .f32_values()?
        .with_context(|| format!("{what} is absent or not f32"))
}

/// One layer's attention, as the client's own build of the claimed model
/// computes it.
#[derive(Clone, Debug, PartialEq)]
pub struct AttentionOp {
    pub n_head: usize,
    pub n_head_kv: usize,
    pub head_dim_k: usize,
    pub head_dim_v: usize,
    /// Multiplies q·k.
    pub scale: f64,
    /// `softcap · tanh(logit / softcap)` when nonzero.
    pub softcap: f64,
    /// A per-head logit that only adds to the softmax's denominator.
    pub sinks: Option<Vec<f32>>,
    pub window: Window,
    /// A rotation of the output before it leaves the token-mixing region.
    pub output_rotation: Option<OutputRotation>,
    /// How the kernel rounds each head of q before its dot with K, or
    /// `None`.
    pub q_rounding: Option<Profile>,
    /// Nonzero ALiBi max bias slope parameter (`-m_h * (pos_q - pos_k)`).
    pub max_bias: f64,
}

/// Values in one block of a q rounding.
const Q_ROUNDING_BLOCK: usize = 32;

/// How a kernel that rounds q to `ggml_type` rounds it. The CPU kernel
/// rounds to q8_0 as [`Profile::CpuQ8`] does. The CUDA kernel rounds the
/// scaled q to q8_1 by division, which differs from that by an ulp at most
/// for a value, well inside the combine tolerance.
pub fn q_rounding(ggml_type: u32) -> Result<Profile> {
    match ggml_type {
        crate::ggml_types::GGML_Q8_0 => Ok(Profile::CpuQ8),
        other => bail!("attention that rounds q to ggml type {other}"),
    }
}

/// A rotation of each head's attention output in chunks of `n` values:
/// value `i` of a chunk becomes `sum_k matrix[i * n + k] * value k`.
/// llama.cpp rotates V before a quantized KV cache stores it, and rotates
/// the output back.
#[derive(Clone, Debug, PartialEq)]
pub struct OutputRotation {
    pub n: usize,
    pub matrix: Vec<f32>,
}

impl OutputRotation {
    /// Rotates `values`, a whole number of chunks, in place.
    pub fn apply(&self, values: &mut [f64]) -> Result<()> {
        let n = self.n;
        ensure!(
            n > 0 && self.matrix.len() == n * n && values.len().is_multiple_of(n),
            "a rotation of {} values in chunks of {n}",
            values.len()
        );
        for chunk in values.chunks_mut(n) {
            let input = chunk.to_vec();
            for (value, row) in chunk.iter_mut().zip(self.matrix.chunks(n)) {
                *value = row
                    .iter()
                    .zip(&input)
                    .map(|(&m, &x)| f64::from(m) * x)
                    .sum();
            }
        }
        Ok(())
    }
}

impl AttentionOp {
    pub fn check_shape(&self) -> Result<()> {
        ensure!(
            self.n_head > 0
                && self.n_head_kv > 0
                && self.n_head.is_multiple_of(self.n_head_kv)
                && self.head_dim_k > 0
                && self.head_dim_v > 0,
            "attention shape {self:?} is not one the check follows"
        );
        if let Some(sinks) = &self.sinks {
            ensure!(sinks.len() == self.n_head, "one sink per head");
        }
        if let Some(rotation) = &self.output_rotation {
            ensure!(
                rotation.n > 0
                    && self.head_dim_v.is_multiple_of(rotation.n)
                    && rotation.matrix.len() == rotation.n * rotation.n,
                "an output rotation in chunks of {} across heads of {}",
                rotation.n,
                self.head_dim_v
            );
        }
        if self.q_rounding.is_some() {
            ensure!(
                self.head_dim_k.is_multiple_of(Q_ROUNDING_BLOCK),
                "q rounded in blocks of {Q_ROUNDING_BLOCK} across heads of {}",
                self.head_dim_k
            );
        }
        Ok(())
    }

    /// Head `head` of q as the kernel takes it into its dots with K.
    fn rounded_q(&self, q: &[f32], head: usize) -> Result<Vec<f64>> {
        let q = head_slice(q, head, self.head_dim_k).context("q")?;
        Ok(match self.q_rounding {
            Some(profile) => profile.apply(q),
            None => q.iter().map(|&x| f64::from(x)).collect(),
        })
    }

    /// The K and V head that query head `head` reads.
    pub(crate) fn kv_head(&self, head: usize) -> usize {
        head / (self.n_head / self.n_head_kv)
    }

    /// Values in one head's partials: per block, the largest logit, the
    /// sum and the weighted values.
    pub(crate) fn partial_len(&self) -> usize {
        self.head_dim_v + 2
    }

    fn logit(&self, q: &[f64], k: &[f64]) -> f64 {
        let dot: f64 = q.iter().zip(k).map(|(&a, &b)| a * b).sum();
        let logit = dot * self.scale;
        if self.softcap == 0.0 {
            logit
        } else {
            self.softcap * (logit / self.softcap).tanh()
        }
    }

    /// ALiBi slope `m_h` for query head `head` (matching `ggml_compute_forward_soft_max_f32`
    /// and `ggml_compute_forward_flash_attn_ext_f16_one_chunk`).
    pub(crate) fn alibi_slope(&self, head: usize) -> f64 {
        if self.max_bias <= 0.0 {
            return 1.0;
        }
        let n_head_log2 = 1u32 << (self.n_head as f64).log2().floor() as u32;
        let m0 = 2.0f64.powf(-self.max_bias / f64::from(n_head_log2));
        let m1 = 2.0f64.powf(-(self.max_bias / 2.0) / f64::from(n_head_log2));
        if (head as u32) < n_head_log2 {
            m0.powi(head as i32 + 1)
        } else {
            m1.powi(2 * (head as i32 - n_head_log2 as i32) + 1)
        }
    }
}

/// One attended position's K and V rows, all heads, dequantized from the
/// cache type.
#[derive(Clone, Debug, PartialEq)]
pub struct ContextRow {
    pub position: u32,
    pub key: Vec<f64>,
    pub value: Vec<f64>,
}

/// A block's partial for one head: the largest logit, the sum of
/// `exp(logit - max)`, and the values weighted by those exponentials.
#[cfg(test)]
pub(crate) fn block_partial(
    op: &AttentionOp,
    head: usize,
    q: &[f32],
    rows: &[ContextRow],
) -> Result<Vec<f64>> {
    let query_pos = rows.last().map_or(0, |r| r.position);
    block_partial_at(op, head, query_pos, q, None, rows)
}

/// A block's partial for one head at `query_pos`, with optional relative-position
/// `bias_table` (`(table_values, extent)`).
pub(crate) fn block_partial_at(
    op: &AttentionOp,
    head: usize,
    query_pos: u32,
    q: &[f32],
    bias_table: Option<(&[f32], u32)>,
    rows: &[ContextRow],
) -> Result<Vec<f64>> {
    let g = op.kv_head(head);
    let q = op.rounded_q(q, head)?;
    let head_bias = bias_table
        .map(|(table, extent)| {
            let bins = usize::try_from(extent)?
                .checked_add(1)
                .context("attention bias extent overflows")?;
            let slice = head_slice(table, head, bins).context("a bias table")?;
            Ok::<_, anyhow::Error>((slice, extent))
        })
        .transpose()?;
    let slope = op.alibi_slope(head);
    let mut logits = Vec::with_capacity(rows.len());
    for row in rows {
        let k = head_slice(&row.key, g, op.head_dim_k).context("a K row")?;
        let mut logit = op.logit(&q, k);
        let dist = query_pos.saturating_sub(row.position);
        let mut mask = 0.0f64;
        if op.max_bias > 0.0 {
            mask -= f64::from(dist);
        }
        if let Some((bins, extent)) = head_bias {
            let bin = dist.min(extent) as usize;
            mask += f64::from(bins[bin]);
        }
        if op.max_bias > 0.0 {
            mask *= slope;
        }
        logit += mask;
        logits.push(logit);
    }
    let max = logits.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let mut partial = vec![0.0; op.partial_len()];
    partial[0] = max;
    for (row, logit) in rows.iter().zip(logits) {
        let weight = (logit - max).exp();
        partial[1] += weight;
        let v = head_slice(&row.value, g, op.head_dim_v).context("a V row")?;
        for (out, &x) in partial[2..].iter_mut().zip(v) {
            *out += weight * x;
        }
    }
    Ok(partial)
}

/// Every block's partial for one head, block after block, over `context`
/// (the attended positions, in order).
#[cfg(test)]
pub(crate) fn head_partials(
    op: &AttentionOp,
    head: usize,
    q: &[f32],
    context: &[ContextRow],
) -> Result<Vec<f32>> {
    let query_pos = context.last().map_or(0, |r| r.position);
    head_partials_at(op, head, query_pos, q, None, context)
}

/// A block's partial for one head at `query_pos`, filtered by a 64-position
/// selection bitmask `mask`. An empty mask produces an all-zero partial.
pub(crate) fn block_partial_masked(
    op: &AttentionOp,
    head: usize,
    query_pos: u32,
    q: &[f32],
    bias_table: Option<(&[f32], u32)>,
    rows: &[ContextRow],
    mask: u64,
) -> Result<Vec<f64>> {
    if mask == 0 {
        return Ok(vec![0.0; op.partial_len()]);
    }
    let selected: Vec<ContextRow> = rows
        .iter()
        .enumerate()
        .filter(|&(i, _)| (mask >> i) & 1 != 0)
        .map(|(_, r)| r.clone())
        .collect();
    if selected.is_empty() {
        return Ok(vec![0.0; op.partial_len()]);
    }
    block_partial_at(op, head, query_pos, q, bias_table, &selected)
}

/// Every block's partial for one head at `query_pos`, with per-block sparse
/// selection bitmasks `masks` (one per 64-position block).
pub(crate) fn head_partials_masked(
    op: &AttentionOp,
    head: usize,
    query_pos: u32,
    q: &[f32],
    bias_table: Option<(&[f32], u32)>,
    context: &[ContextRow],
    masks: &[u64],
) -> Result<Vec<f32>> {
    let mut partials = Vec::with_capacity(blocks(context.len()) * op.partial_len());
    for (block, &mask) in context.chunks(BLOCK_POSITIONS).zip(masks) {
        partials.extend(
            block_partial_masked(op, head, query_pos, q, bias_table, block, mask)?
                .iter()
                .map(|&x| x as f32),
        );
    }
    Ok(partials)
}

/// Every block's partial for one head at `query_pos`, with optional
/// relative-position `bias_table` (`(table_values, extent)`).
pub(crate) fn head_partials_at(
    op: &AttentionOp,
    head: usize,
    query_pos: u32,
    q: &[f32],
    bias_table: Option<(&[f32], u32)>,
    context: &[ContextRow],
) -> Result<Vec<f32>> {
    let mut partials = Vec::with_capacity(blocks(context.len()) * op.partial_len());
    for block in context.chunks(BLOCK_POSITIONS) {
        partials.extend(
            block_partial_at(op, head, query_pos, q, bias_table, block)?
                .iter()
                .map(|&x| x as f32),
        );
    }
    Ok(partials)
}

/// Blocks over `positions` attended positions.
pub fn blocks(positions: usize) -> usize {
    positions.div_ceil(BLOCK_POSITIONS)
}

/// The positions of block `block` of a context.
pub(crate) fn block_positions(context: &[u32], block: u32) -> impl Iterator<Item = u32> + '_ {
    context
        .chunks(BLOCK_POSITIONS)
        .nth(block as usize)
        .into_iter()
        .flatten()
        .copied()
}

/// The values of head `head` in a column of heads of `dim` values each.
pub(crate) fn head_slice<T>(column: &[T], head: usize, dim: usize) -> Result<&[T]> {
    let start = head * dim;
    match column.get(start..start + dim) {
        Some(slice) => Ok(slice),
        None => bail!(
            "a column of {} values has no head {head} of {dim}",
            column.len()
        ),
    }
}

/// A small attention op and its exact attention, for tests.
#[cfg(test)]
pub(crate) mod test_op;

#[cfg(test)]
mod tests;
