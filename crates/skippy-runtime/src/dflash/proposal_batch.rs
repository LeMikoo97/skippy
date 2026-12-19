//! Shares one native draft forward across independent speculative lanes.

use super::types::SeqId;
use super::*;

/// One lane's request to propose draft tokens following `anchor`.
pub struct DFlashBatchRequest<'a> {
    pub session: &'a mut StageSession,
    pub anchor: i32,
    pub max_tokens: usize,
}

fn independent(requests: &mut [DFlashBatchRequest<'_>]) -> Result<Vec<Option<DFlashProposal>>> {
    requests
        .iter_mut()
        .map(|request| {
            request
                .session
                .dflash_propose(request.anchor, request.max_tokens)
        })
        .collect()
}

fn count_block_drafts(
    lanes: &mut [&mut DFlashDraftStats],
    submitted: &[usize],
    proposed: &Result<()>,
) {
    for stats in lanes.iter_mut() {
        stats.proposals = stats.proposals.saturating_add(1);
    }
    if proposed.is_ok() && submitted.len() > 1 {
        for &index in submitted {
            lanes[index].shared_proposals = lanes[index].shared_proposals.saturating_add(1);
        }
    }
}

/// Splits `elapsed` microseconds across `participating` lanes without inflating
/// the sum of per-lane `propose_us` by `K`.
fn split_propose_us(elapsed: u64, participating: usize) -> u64 {
    elapsed / participating.max(1) as u64
}

impl StageSession {
    /// Shares one native draft forward across independent lanes of the same
    /// attached draft. Falls back to independent proposals without mutating
    /// any lane first when the batch does not fit or mixes draft instances.
    pub fn dflash_propose_batch(
        requests: &mut [DFlashBatchRequest<'_>],
    ) -> Result<Vec<Option<DFlashProposal>>> {
        if requests.len() <= 1 {
            return independent(requests);
        }
        let mut drafts = Vec::with_capacity(requests.len());
        for request in requests.iter() {
            let Some(link) = request.session.dflash.as_ref() else {
                return independent(requests);
            };
            let Some(draft) = link.draft.upgrade() else {
                return independent(requests);
            };
            if drafts
                .first()
                .is_some_and(|first: &Arc<Mutex<DFlashDraft>>| !Arc::ptr_eq(first, &draft))
            {
                return independent(requests);
            }
            drafts.push(draft);
        }
        let mut positions = Vec::with_capacity(requests.len());
        for request in requests.iter() {
            let Ok(pos) = request
                .session
                .native_position()
                .and_then(|pos| i32::try_from(pos).context("target position exceeds i32"))
            else {
                return independent(requests);
            };
            positions.push(pos);
        }

        // Build read-only candidate block geometry and validate the plan BEFORE
        // flushing any lane's pending ingest or mutating draft context state.
        let mut order = Vec::with_capacity(requests.len());
        let mut candidate_blocks = Vec::with_capacity(requests.len());
        for (index, request) in requests.iter().enumerate() {
            let link = request
                .session
                .dflash
                .as_ref()
                .expect("checked attached draft");
            let position = positions[index] as u64;
            let can_propose_after_flush = link.context.can_propose(position)
                || link
                    .pending
                    .as_ref()
                    .is_some_and(|pending| pending.end >= position && position > 0);
            if request.max_tokens > 0 && can_propose_after_flush {
                let Some(seq_id) = SeqId::new(link.seq_id) else {
                    return independent(requests);
                };
                order.push(index);
                candidate_blocks.push(NoiseBlock {
                    seq_id,
                    position: positions[index],
                    anchor: request.anchor,
                    max_tokens: request.max_tokens,
                    clear_from: None,
                });
            }
        }
        if order.len() <= 1 {
            return independent(requests);
        }
        let planned = {
            let draft = lock_draft(&drafts[0]);
            draft.plan_noise_batch(&candidate_blocks)
        };
        let Some(planned) = planned else {
            return independent(requests);
        };

        // Plan succeeded: now flush pending ingests and compute final lazy
        // clears per participating lane.
        let mut blocks = Vec::with_capacity(order.len());
        let mut active_order = Vec::with_capacity(order.len());
        for (&index, candidate) in order.iter().zip(&candidate_blocks) {
            let link = requests[index]
                .session
                .dflash
                .as_mut()
                .expect("checked attached draft");
            let pos = positions[index] as u64;
            link.flush_pending(Some(pos));
            if link.context.can_propose(pos) {
                let clear_from = link
                    .context
                    .take_clear_for_propose(pos)
                    .map(|p| i32::try_from(p).unwrap_or(i32::MAX));
                active_order.push(index);
                blocks.push(NoiseBlock {
                    clear_from,
                    ..*candidate
                });
            }
        }

        // Re-plan only if a flush failure dropped a lane from active_order.
        let planned = if active_order.len() == order.len() {
            planned
        } else {
            let draft = lock_draft(&drafts[0]);
            match draft.plan_noise_batch(&blocks) {
                Some(replanned) => replanned,
                None => {
                    drop(draft);
                    return independent(requests);
                }
            }
        };

        for (index, request) in requests.iter_mut().enumerate() {
            if !order.contains(&index)
                && let Some(link) = request.session.dflash.as_mut()
            {
                link.flush_pending(Some(positions[index] as u64));
            }
        }

        let started = Instant::now();
        let model_owner = requests
            .first()
            .and_then(|request| request.session._model_owner.as_deref());
        let mut draft = lock_draft(&drafts[0]);
        let proposed = draft.propose_planned(&blocks, &planned, model_owner);
        if proposed.is_err() {
            for block in &blocks {
                draft.clear(block.seq_id.get());
            }
        }
        drop(draft);
        let elapsed = elapsed_us(started);
        let compute_share = split_propose_us(elapsed, active_order.len());

        let mut outputs = vec![
            Some(DFlashProposal {
                tokens: Vec::new(),
                proposal_compute_us: 0,
            });
            requests.len()
        ];
        count_block_drafts(
            &mut requests
                .iter_mut()
                .map(|request| {
                    &mut request
                        .session
                        .dflash
                        .as_mut()
                        .expect("checked attached draft")
                        .stats
                })
                .collect::<Vec<_>>(),
            &active_order,
            &proposed.as_ref().map(|_| ()).map_err(|_| anyhow!("failed")),
        );
        match proposed {
            Ok(tokens) => {
                for (index, tokens) in active_order.into_iter().zip(tokens) {
                    let link = requests[index]
                        .session
                        .dflash
                        .as_mut()
                        .expect("checked attached draft");
                    link.refresh_ane_generation();
                    link.context.truncated(positions[index] as u64);
                    if !tokens.is_empty() {
                        link.context.mark_dirty_from(positions[index] as u64);
                    }
                    link.stats.propose_us = link.stats.propose_us.saturating_add(compute_share);
                    outputs[index] = Some(DFlashProposal {
                        tokens,
                        proposal_compute_us: compute_share,
                    });
                }
            }
            Err(error) => {
                write_native_log_note(format!(
                    "dflash shared proposal failed, draft contexts cleared: {error:#}"
                ));
                for index in active_order {
                    let link = requests[index]
                        .session
                        .dflash
                        .as_mut()
                        .expect("checked attached draft");
                    link.refresh_ane_generation();
                    link.context.cleared(positions[index] as u64);
                    link.stats.propose_us = link.stats.propose_us.saturating_add(compute_share);
                }
            }
        }
        for request in requests.iter_mut() {
            if let Some(link) = request.session.dflash.as_mut() {
                link.bump_generation();
            }
        }
        Ok(outputs)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn without_draft() -> StageSession {
        StageSession {
            raw: ptr::null_mut(),
            token_count: 11,
            terminal_stage: true,
            batched_activation_exports: true,
            dflash: None,
            dflash_split: None,
            _model_owner: None,
        }
    }

    fn counted(submitted: &[usize], proposed: &Result<()>) -> Vec<(u64, u64)> {
        let mut lanes = [DFlashDraftStats::default(); 3];
        let mut stats: Vec<_> = lanes.iter_mut().collect();
        count_block_drafts(&mut stats, submitted, proposed);
        lanes
            .iter()
            .map(|lane| (lane.proposals, lane.shared_proposals))
            .collect()
    }

    #[test]
    fn a_failed_shared_forward_counts_drafts_but_shares_nothing() {
        let failed = Err(anyhow!("draft decode failed"));
        assert_eq!(counted(&[0, 2], &failed), [(1, 0), (1, 0), (1, 0)]);
    }

    #[test]
    fn only_lanes_in_a_successful_multi_block_forward_count_as_shared() {
        assert_eq!(counted(&[0, 2], &Ok(())), [(1, 1), (1, 0), (1, 1)]);
        assert_eq!(counted(&[1], &Ok(())), [(1, 0), (1, 0), (1, 0)]);
    }

    #[test]
    fn propose_us_share_does_not_inflate_sum_across_lanes() {
        let elapsed = 400u64;
        let share = split_propose_us(elapsed, 4);
        assert_eq!(share, 100);
        assert_eq!(share * 4, elapsed);
        assert_eq!(split_propose_us(elapsed, 0), elapsed);
    }

    #[test]
    fn requests_without_drafts_do_not_call_native_or_change_target_positions() {
        let mut a = without_draft();
        let mut b = without_draft();
        let outputs = StageSession::dflash_propose_batch(&mut [
            DFlashBatchRequest {
                session: &mut a,
                anchor: 1,
                max_tokens: 6,
            },
            DFlashBatchRequest {
                session: &mut b,
                anchor: 2,
                max_tokens: 3,
            },
        ])
        .unwrap();
        assert_eq!(outputs, [None, None]);
        assert_eq!((a.token_count(), b.token_count()), (11, 11));
        assert!(
            StageSession::dflash_propose_batch(&mut [])
                .unwrap()
                .is_empty()
        );
    }
}
