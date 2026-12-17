//! Decodes independent lanes' noise blocks together using a single pre-validated plan.

use super::types::{RowIndex, SeqId};
use super::*;

#[derive(Clone, Copy, Debug)]
pub(super) struct NoiseBlock {
    pub seq_id: SeqId,
    pub position: i32,
    pub anchor: i32,
    pub max_tokens: usize,
    pub clear_from: Option<i32>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct BlockSpan {
    pub offset: usize,
    pub drafts: usize,
    pub rows: usize,
}

/// Validated multi-lane noise-block layout computed once per step before any
/// lane state is mutated.
#[derive(Debug, PartialEq, Eq)]
pub(super) struct PlannedNoiseBatch {
    pub(super) spans: Vec<BlockSpan>,
    pub(super) total_rows: usize,
}

pub(super) fn plan_blocks(
    blocks: &[NoiseBlock],
    max_drafts: usize,
    layout: BlockLayout,
    lanes: i32,
    capacity: usize,
) -> Option<PlannedNoiseBatch> {
    let mut sequences = std::collections::BTreeSet::new();
    let mut spans = Vec::with_capacity(blocks.len());
    let mut offset = 0usize;
    for block in blocks {
        if !(0..lanes).contains(&block.seq_id.get())
            || !sequences.insert(block.seq_id)
            || block.position < 0
        {
            return None;
        }
        let drafts = block.max_tokens.min(max_drafts);
        let rows = if drafts == 0 {
            0
        } else {
            drafts.checked_add(1)?;
            layout.block_tokens(drafts)
        };
        block
            .position
            .checked_add(i32::try_from(rows.saturating_sub(1)).ok()?)?;
        spans.push(BlockSpan {
            offset,
            drafts,
            rows,
        });
        offset = offset
            .checked_add(rows)
            .filter(|total| *total <= capacity)?;
    }
    Some(PlannedNoiseBatch {
        spans,
        total_rows: offset,
    })
}

impl DFlashDraft {
    pub(super) fn noise_batch_capacity(&self) -> usize {
        self.n_ubatch.min(self.n_batch)
    }

    pub(super) fn plan_noise_batch(&self, blocks: &[NoiseBlock]) -> Option<PlannedNoiseBatch> {
        #[cfg(target_os = "macos")]
        if self.ane.is_some() {
            if blocks.len() != 1
                || !self.owns_lane(blocks[0].seq_id.get())
                || blocks[0].position < 0
            {
                return None;
            }
            let drafts = blocks[0].max_tokens.min(self.info.max_draft_tokens);
            let rows = if drafts == 0 {
                0
            } else {
                self.layout.block_tokens(drafts)
            };
            return Some(PlannedNoiseBatch {
                spans: vec![BlockSpan {
                    offset: 0,
                    drafts,
                    rows,
                }],
                total_rows: rows,
            });
        }
        self.native_ctx?;
        let planned = plan_blocks(
            blocks,
            self.info.max_draft_tokens,
            self.layout,
            self.lanes,
            self.noise_batch_capacity(),
        )?;
        self.noise_batch_layout
            .permits(planned.spans.iter().map(|span| span.rows))
            .then_some(planned)
    }

    pub(super) fn propose(
        &mut self,
        seq_id: i32,
        position: i32,
        anchor: i32,
        max_tokens: usize,
        clear_from: Option<i32>,
        model_owner: Option<&crate::native::StageModelInner>,
    ) -> Result<Vec<i32>> {
        let seq_id = SeqId::new(seq_id).context("draft seq_id must be non-negative")?;
        let block = NoiseBlock {
            seq_id,
            position,
            anchor,
            max_tokens,
            clear_from,
        };
        let planned = self
            .plan_noise_batch(&[block])
            .context("draft block exceeds native capacity")?;
        let mut outputs = self.propose_planned(&[block], &planned, model_owner)?;
        Ok(outputs.remove(0))
    }

    pub(super) fn propose_planned(
        &mut self,
        blocks: &[NoiseBlock],
        planned: &PlannedNoiseBatch,
        model_owner: Option<&crate::native::StageModelInner>,
    ) -> Result<Vec<Vec<i32>>> {
        #[cfg(target_os = "macos")]
        if let Some(ane) = self.ane.as_ref() {
            let block = &blocks[0];
            let drafts = planned.spans[0].drafts;
            if drafts == 0 {
                return Ok(vec![Vec::new()]);
            }
            if let Some(clear_from) = block.clear_from {
                ane.truncate(block.seq_id.get(), clear_from);
            }
            let pending = ane
                .propose_ane_direct(
                    None,
                    block.seq_id.get(),
                    block.position,
                    block.anchor,
                    drafts,
                )?
                .context("ANE DFlash lane state changed during proposal")?;
            let tokens = super::ane::finish_pending_ane_proposal(pending, model_owner)?;
            return Ok(vec![tokens]);
        }
        #[cfg(not(target_os = "macos"))]
        let _ = model_owner;
        let ctx = self
            .native_ctx
            .context("DFlash has no native draft context")?;
        self.batch.clear();
        for (block, span) in blocks.iter().zip(&planned.spans) {
            if span.drafts == 0 {
                continue;
            }
            if let Some(clear_from) = block.clear_from {
                self.truncate(block.seq_id.get(), clear_from);
            }
            for index in 0..span.rows {
                let token = if index == 0 {
                    block.anchor
                } else {
                    self.mask_token
                };
                self.batch.push_token(
                    token,
                    block.position + index as i32,
                    block.seq_id.get(),
                    self.info.variant != DFlashVariant::DFlash2,
                );
            }
        }
        if planned.total_rows == 0 {
            return Ok(vec![Vec::new(); blocks.len()]);
        }
        let rc = unsafe { (self.api.decode)(ctx.as_ptr(), self.batch.as_raw(self.mrope)) };
        if rc != 0 {
            bail!("draft block decode failed with status {rc}");
        }
        planned
            .spans
            .iter()
            .map(|span| self.read_block_at(span.offset, span.drafts))
            .collect()
    }

    fn read_block_at(&self, offset: usize, draft_tokens: usize) -> Result<Vec<i32>> {
        if draft_tokens == 0 {
            return Ok(Vec::new());
        }
        let ctx = self
            .native_ctx
            .context("DFlash has no native draft context")?;
        if self.info.variant == DFlashVariant::DFlash2 {
            let lattice = unsafe { (self.api.get_embeddings_nextn)(ctx.as_ptr()) };
            if lattice.is_null() {
                bail!("DFlash2 selector produced no lattice");
            }
            let rows = draft_tokens + 1;
            let total_rows = offset + rows;
            let lattice = unsafe {
                std::slice::from_raw_parts(lattice.cast_const(), total_rows * self.n_embd_draft)
            };
            let draft_rows = lattice
                .chunks_exact(self.n_embd_draft)
                .skip(offset + 1)
                .take(draft_tokens);
            return Ok(walk_dflash2_lattice(
                draft_rows,
                self.info.selector_top_k,
                self.n_vocab,
            ));
        }
        let mut tokens = Vec::with_capacity(draft_tokens);
        let first = offset + self.layout.first_draft_row();
        for row in first..first + draft_tokens {
            let row_index = RowIndex::from_usize(row).context("draft row exceeds i32")?;
            if let Some(readout) = self.backend_readout.as_ref()
                && let Some(token) = readout.token(row_index, self.n_vocab)?
            {
                tokens.push(token.get());
                continue;
            }
            let logits = unsafe { (self.api.get_logits_ith)(ctx.as_ptr(), row_index.get()) };
            if logits.is_null() {
                bail!("draft produced no logits for block row {}", row_index.get());
            }
            let logits = unsafe { std::slice::from_raw_parts(logits.cast_const(), self.n_vocab) };
            tokens.push(argmax_token(logits).context("draft logits row is empty")?);
        }
        Ok(tokens)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn block(seq: i32, pos: i32, max_tokens: usize) -> NoiseBlock {
        NoiseBlock {
            seq_id: SeqId::new(seq).unwrap(),
            position: pos,
            anchor: 42,
            max_tokens,
            clear_from: None,
        }
    }

    #[test]
    fn plan_blocks_packs_ragged_blocks_and_enforces_capacity() {
        let blocks = [block(0, 10, 4), block(2, 20, 2)];
        let planned = plan_blocks(&blocks, 8, BlockLayout::BonusAnchor, 4, 8).unwrap();
        assert_eq!(planned.total_rows, 8);
        assert_eq!(
            planned.spans,
            vec![
                BlockSpan {
                    offset: 0,
                    drafts: 4,
                    rows: 5,
                },
                BlockSpan {
                    offset: 5,
                    drafts: 2,
                    rows: 3,
                },
            ]
        );
        // Exceeds capacity 7 (n_ubatch.min(n_batch)).
        assert!(plan_blocks(&blocks, 8, BlockLayout::BonusAnchor, 4, 7).is_none());
    }

    #[test]
    fn plan_blocks_rejects_duplicate_sequences_and_out_of_range_lanes() {
        assert!(
            plan_blocks(
                &[block(1, 5, 2), block(1, 6, 2)],
                8,
                BlockLayout::BonusAnchor,
                4,
                32
            )
            .is_none()
        );
        assert!(plan_blocks(&[block(4, 5, 2)], 8, BlockLayout::BonusAnchor, 4, 32).is_none());
    }
}
