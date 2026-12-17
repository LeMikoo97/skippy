//! Shared draft submissions with independent target-feature contexts.
use super::*;

/// One lane's next draft. Every session must be exclusively borrowed while
/// its proposal runs, just as for [`StageSession::dflash_propose`].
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

/// Counts one block draft for every lane. Lanes whose block went into the
/// forward count as shared only when it carried more than one block and
/// returned their proposals: a failed submission shared nothing, and serving
/// reads these counters to report a shared draft.
fn count_block_drafts<T>(
    stats: &mut [&mut DFlashDraftStats],
    submitted: &[usize],
    proposed: &Result<T>,
) {
    for lane in stats.iter_mut() {
        lane.proposals += 1;
    }
    if submitted.len() > 1 && proposed.is_ok() {
        for &index in submitted {
            stats[index].shared_proposals += 1;
        }
    }
}

impl StageSession {
    /// Runs compatible noise blocks in one draft forward. Unattached drafts,
    /// different draft models, unsupported heads and excess native capacity
    /// retain independent submissions. A draft failure clears its affected
    /// draft lanes and returns empty proposals; target state is untouched.
    pub fn dflash_propose_batch(
        requests: &mut [DFlashBatchRequest<'_>],
    ) -> Result<Vec<Option<DFlashProposal>>> {
        if requests.len() < 2 {
            return independent(requests);
        }
        let drafts = requests
            .iter()
            .map(|request| {
                request
                    .session
                    .dflash
                    .as_ref()
                    .and_then(|link| link.draft.upgrade())
            })
            .collect::<Option<Vec<_>>>();
        let Some(drafts) = drafts else {
            return independent(requests);
        };
        if drafts.iter().any(|draft| !Arc::ptr_eq(draft, &drafts[0])) {
            return independent(requests);
        }
        // Validate positions before ingesting features or changing any lane.
        let positions = requests
            .iter()
            .map(|request| {
                i32::try_from(request.session.native_position()?)
                    .context("anchor position exceeds i32")
            })
            .collect::<Result<Vec<_>>>()?;
        let started = Instant::now();
        let mut blocks = Vec::new();
        let mut order = Vec::new();
        for (index, request) in requests.iter_mut().enumerate() {
            let link = request
                .session
                .dflash
                .as_mut()
                .expect("checked attached draft");
            link.flush_pending();
            if link.context.can_propose(positions[index] as u64) && request.max_tokens > 0 {
                order.push(index);
                blocks.push(NoiseBlock {
                    seq_id: link.seq_id,
                    position: positions[index],
                    anchor: request.anchor,
                    max_tokens: request.max_tokens,
                });
            } else if request.max_tokens == 0 && link.context.can_propose(positions[index] as u64) {
                link.context.truncated(positions[index] as u64);
            }
        }
        let mut draft = lock_draft(&drafts[0]);
        if !draft.blocks_fit(&blocks) {
            drop(draft);
            return independent(requests);
        }
        let proposed = draft.propose_blocks(&blocks);
        if proposed.is_err() {
            for block in &blocks {
                draft.clear(block.seq_id);
            }
        }
        drop(draft);
        let elapsed = elapsed_us(started);
        let compute_share = elapsed / blocks.len().max(1) as u64;
        let mut outputs = vec![
            Some(DFlashProposal {
                tokens: Vec::new(),
                proposal_compute_us: elapsed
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
            &order,
            &proposed,
        );
        match proposed {
            Ok(tokens) => {
                for (index, tokens) in order.into_iter().zip(tokens) {
                    let link = requests[index]
                        .session
                        .dflash
                        .as_mut()
                        .expect("checked attached draft");
                    link.context.truncated(positions[index] as u64);
                    link.stats.propose_us = link.stats.propose_us.saturating_add(elapsed);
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
                for index in order {
                    let link = requests[index]
                        .session
                        .dflash
                        .as_mut()
                        .expect("checked attached draft");
                    link.context.cleared(positions[index] as u64);
                    link.stats.propose_us = link.stats.propose_us.saturating_add(elapsed);
                }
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
