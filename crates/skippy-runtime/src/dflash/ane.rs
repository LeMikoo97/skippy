//! ANE DFlash attachment and package selection.

use std::any::{Any, TypeId};
use std::num::NonZeroUsize;
use std::path::Path;
use std::ptr;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

use anyhow::{Context, Result, anyhow, bail};
use skippy_ane::dflash::{
    AneBodyOutcome, AneCancellationToken, AneCancelledBeforeMutation, AneDraft, BatchedBodyRequest,
    LaneGeneration, PairedGguf, PendingAneOutput, PendingAneProposal,
};
use skippy_ffi::Opaque;
use skippy_ffi::llama_draft::LlamaDraftApi;

use super::off_primary::{
    AtomicSessionLinkGeneration, BackendLaneGeneration, DraftExecutionMode, DraftHiddenBatch,
    OffPrimaryDraftBackend, OffPrimaryDraftJob, OffPrimaryDraftOutput,
    OffPrimaryExecutionDisposition, OffPrimaryIngestReceipt, OffPrimaryLaneAbort,
    OffPrimaryTelemetry, PreparedOffPrimaryDraft, SessionLinkGeneration,
    UncommittedOffPrimaryDraft,
};
use super::output_head::{HiddenMatrixView, TokenId};
use super::{
    BlockLayout, DEFAULT_BLOCK_SIZE, DFlashDraft, DFlashDraftInfo, DFlashDraftOptions,
    DFlashVariant, DraftBatch, PendingIngest, RuntimeConfig, check_head_input, positive_usize,
    split,
};
use crate::native::StageModelInner;
use crate::write_native_log_note;

pub(super) fn requested(options: &DFlashDraftOptions, draft_path: &Path) -> bool {
    options.device.as_deref() == Some("ANE")
        || std::env::var_os("SKIPPY_DFLASH_ANE_MODEL").is_some()
        || super::has_mlmodelc_extension(draft_path)
}

#[allow(clippy::too_many_arguments)]
pub(super) fn open_ane_draft(
    target_ctx: *mut Opaque,
    target_model: *const Opaque,
    api: &'static LlamaDraftApi,
    draft_path: &Path,
    target_path: Option<&Path>,
    options: &DFlashDraftOptions,
    config: &RuntimeConfig,
    model_inner: &StageModelInner,
) -> Result<DFlashDraft> {
    if config.layer_start != 0 {
        bail!("ANE DFlash currently requires a single-stage target GGUF");
    }
    let target = target_path.context("ANE DFlash requires a local target GGUF")?;
    let target_layers = unsafe { (api.model_n_layer)(target_model) };
    let n_embd_target =
        positive_usize(unsafe { (api.model_n_embd)(target_model) }, "target n_embd")?;
    let target_vocab = unsafe { (api.model_get_vocab)(target_model) };
    let n_vocab = positive_usize(
        unsafe { (api.vocab_n_tokens)(target_vocab) },
        "target vocab",
    )?;
    let target_n_batch = usize::try_from(unsafe { (api.n_batch)(target_ctx) })
        .context("target n_batch exceeds usize")?;
    let lanes = usize::try_from(config.lane_count.max(1)).context("lane count exceeds usize")?;
    let lanes_i32 = i32::try_from(lanes).context("lane count exceeds i32")?;

    let ane = if super::has_mlmodelc_extension(draft_path) {
        let embeddings = std::env::var_os("SKIPPY_DFLASH_ANE_EMBEDDINGS");
        AneDraft::from_compiled(
            draft_path,
            embeddings.as_deref().map(Path::new),
            lanes,
            n_vocab,
            None,
            None,
            target,
        )?
    } else if std::env::var_os("SKIPPY_DFLASH_ANE_MODEL").is_some() {
        AneDraft::from_env(lanes, n_vocab, None, Some(draft_path), target)?
            .context("SKIPPY_DFLASH_ANE_MODEL is not set")?
    } else {
        let block_size = skippy_model::gguf_catalog::read_gguf_catalog(draft_path)
            .ok()
            .and_then(|c| c.metadata.get("dflash.block_size").and_then(|v| v.as_u64()))
            .and_then(|v| usize::try_from(v).ok())
            .unwrap_or(DEFAULT_BLOCK_SIZE);
        let rows = options
            .max_draft_tokens
            .unwrap_or(usize::MAX)
            .min(block_size.saturating_sub(1))
            + 1;
        let context = usize::try_from(config.ctx_size)?.min(512).max(rows);
        AneDraft::from_pair(
            lanes,
            n_vocab,
            None,
            PairedGguf {
                draft: draft_path,
                target,
                context,
                rows,
            },
        )?
    };

    let profile = ane.profile();
    if profile.width != n_embd_target {
        bail!(
            "draft hidden size {} does not match target hidden size {n_embd_target}",
            profile.width
        );
    }
    if profile.vocabulary != n_vocab {
        bail!(
            "draft vocabulary has {} tokens but the target has {n_vocab}",
            profile.vocabulary
        );
    }
    if profile.target_layers.is_empty() {
        bail!("draft model does not name any target layers");
    }
    for &lid in &profile.target_layers {
        if i32::try_from(lid).ok().is_none_or(|id| id > target_layers) {
            bail!("draft target layer {lid} is outside the target's {target_layers} layers");
        }
    }
    check_head_input(&profile.target_layers, target_layers, |lid| unsafe {
        (api.layer_inp_published)(target_ctx, lid)
    })?;

    let complete = config.resident_tensor_names.is_empty() && config.layer_start == 0;
    let local_end = if complete || config.layer_end == 0 {
        u32::MAX
    } else {
        config.layer_end
    };
    let head_input = u32::try_from(target_layers).unwrap_or(u32::MAX);
    let target_layer_ids = profile.target_layers.clone();
    let local_layers: Vec<bool> = target_layer_ids
        .iter()
        .map(|&lid| {
            lid == head_input
                || split::stage_captures_layer_input(lid, config.layer_start, local_end)
        })
        .collect();
    let input_layer = if complete {
        None
    } else {
        split::stage_receives_layer_input(&target_layer_ids, config.layer_start)
    };
    let block_size = profile.block_size;
    let max_draft_tokens = options
        .max_draft_tokens
        .unwrap_or(usize::MAX)
        .min(ane.max_proposals())
        .min(block_size.saturating_sub(1));
    let mask_token = i32::try_from(profile.mask_token).context("draft mask token exceeds i32")?;
    let causal = profile.causal;

    let mut head_backend = "embedded";
    let mut native_head_projection = false;
    if ane.is_body_only() {
        native_head_projection = model_inner.ensure_output_head_projector_with_ctx(target_ctx)?;
        head_backend = if native_head_projection {
            "native"
        } else {
            write_native_log_note(
                "dflash body-only ANE native output head projector unavailable; using GGUF CPU fallback",
            );
            "gguf-cpu"
        };
    }

    unsafe {
        for (&lid, &local) in target_layer_ids.iter().zip(&local_layers) {
            if local {
                (api.set_embeddings_layer_inp)(target_ctx, lid, true);
            }
        }
    }
    write_native_log_note(format!(
        "dflash draft attached variant={} head={} block_size={} max_draft_tokens={} target_layers={:?} local_layers={:?} input_layer={:?} mask_token={} causal={causal} mrope=false",
        DFlashVariant::DFlash.as_str(),
        head_backend,
        block_size,
        max_draft_tokens,
        target_layer_ids,
        local_layers,
        input_layer,
        mask_token,
    ));

    Ok(DFlashDraft {
        api,
        target_ctx,
        model: ptr::null_mut(),
        native_ctx: None,
        info: DFlashDraftInfo {
            variant: DFlashVariant::DFlash,
            block_size,
            max_draft_tokens,
            target_layer_ids,
            selector_top_k: 0,
        },
        local_layers,
        input_layer,
        lanes: lanes_i32,
        n_embd_target,
        n_embd_draft: n_embd_target,
        n_vocab,
        n_batch: 0,
        n_ubatch: 0,
        target_n_batch,
        mask_token,
        mrope: false,
        layout: BlockLayout::BonusAnchor,
        noise_batch_layout: super::heads::NoiseBatchLayout::Independent,
        batch: DraftBatch::default(),
        ane: Some(Arc::new(ane)),
        native_head_projection,
        backend_readout: None,
        device_features: None,
    })
}

impl OffPrimaryLaneAbort for AneDraft {
    fn abort_lane(&self, seq_id: i32, generation: BackendLaneGeneration) {
        self.clear_if_generation(seq_id, generation.into());
    }
}

impl OffPrimaryDraftBackend for AneDraft {
    fn execution_mode(&self) -> DraftExecutionMode {
        DraftExecutionMode::OffPrimary
    }

    fn telemetry(&self) -> OffPrimaryTelemetry {
        OffPrimaryTelemetry::with_batch_lanes(Arc::new(|| None), self.supported_batch_lanes())
    }

    fn abort_lane(&self, seq_id: i32, generation: BackendLaneGeneration) {
        self.clear_if_generation(seq_id, generation.into());
    }
}

pub(super) fn telemetry_from_arc(ane: &Arc<AneDraft>) -> OffPrimaryTelemetry {
    let weak = Arc::downgrade(ane);
    let supported_batch_lanes = ane.supported_batch_lanes();
    OffPrimaryTelemetry::with_batch_lanes(
        Arc::new(move || weak.upgrade().and_then(|draft| draft.queue_eta_snapshot())),
        supported_batch_lanes,
    )
}

fn duration_to_us(duration: Duration) -> u64 {
    u64::try_from(duration.as_micros()).unwrap_or(u64::MAX)
}

pub(super) struct PreparedAneDraft {
    pub(super) ane: Arc<AneDraft>,
    pub(super) supported_batch_lanes: Vec<usize>,
    pub(super) native_head_projection: bool,
    pub(super) link_id: u64,
    pub(super) expected_link_generation: SessionLinkGeneration,
    pub(super) live_link_generation: Arc<AtomicSessionLinkGeneration>,
    pub(super) seq_id: i32,
    pub(super) ane_lane_generation: LaneGeneration,
    pub(super) anchor: i32,
    pub(super) anchor_position: u64,
    pub(super) max_drafts: usize,
    pub(super) pending: Option<PendingIngest>,
    pub(super) pending_clear_from: Option<u64>,
    pub(super) context_can_propose: bool,
    pub(super) can_propose: bool,
    pub(super) initial_propose_clear_from: Option<u64>,
    pub(super) propose_clear_from: Option<u64>,
    pub(super) consumed_pending: bool,
    pub(super) consumed_clear: bool,
}

impl PreparedAneDraft {
    fn stale_uncommitted(self) -> UncommittedOffPrimaryDraft {
        let abort: Arc<dyn OffPrimaryLaneAbort> = self.ane;
        UncommittedOffPrimaryDraft::new_disarmed(
            self.link_id,
            self.expected_link_generation,
            self.seq_id,
            self.ane_lane_generation.into(),
            abort,
            self.anchor_position,
            OffPrimaryExecutionDisposition::StaleBeforeExecution,
        )
    }

    fn cancelled_clean_uncommitted(self) -> UncommittedOffPrimaryDraft {
        let abort: Arc<dyn OffPrimaryLaneAbort> = self.ane;
        UncommittedOffPrimaryDraft::new_disarmed(
            self.link_id,
            self.expected_link_generation,
            self.seq_id,
            self.ane_lane_generation.into(),
            abort,
            self.anchor_position,
            OffPrimaryExecutionDisposition::CancelledBeforeMutation,
        )
    }

    fn ane_outcome_to_uncommitted(
        self,
        pending_end: Option<u64>,
        raw: Result<Option<AneBodyOutcome>>,
        cancel: Option<&AtomicBool>,
    ) -> UncommittedOffPrimaryDraft {
        if let Err(ref err) = raw
            && err.downcast_ref::<AneCancelledBeforeMutation>().is_some()
        {
            return self.cancelled_clean_uncommitted();
        }
        let mut ingest_receipt = None;
        let mut compute_us = 0;
        let output = raw.and_then(|maybe_outcome| match maybe_outcome {
            Some(AneBodyOutcome {
                output: PendingAneOutput::Tokens(proposal),
                compute_elapsed,
            }) => {
                compute_us = duration_to_us(compute_elapsed);
                if let Some(next_position) = pending_end {
                    ingest_receipt = Some(OffPrimaryIngestReceipt {
                        next_position,
                        ingest_us: duration_to_us(proposal.ingest_elapsed),
                    });
                }
                Ok(Some(OffPrimaryDraftOutput::Tokens(proposal.tokens)))
            }
            Some(AneBodyOutcome {
                output: hidden @ PendingAneOutput::HiddenStates { .. },
                compute_elapsed,
            }) if !self.native_head_projection => {
                let proj_started = Instant::now();
                let proposal = self.ane.finish_pending_output(hidden, cancel)?;
                compute_us = duration_to_us(compute_elapsed.saturating_add(proj_started.elapsed()));
                if let Some(next_position) = pending_end {
                    ingest_receipt = Some(OffPrimaryIngestReceipt {
                        next_position,
                        ingest_us: duration_to_us(proposal.ingest_elapsed),
                    });
                }
                Ok(Some(OffPrimaryDraftOutput::Tokens(proposal.tokens)))
            }
            Some(AneBodyOutcome {
                output:
                    PendingAneOutput::HiddenStates {
                        rows,
                        width,
                        data,
                        vocabulary,
                        ingest_elapsed,
                    },
                compute_elapsed,
            }) => {
                compute_us = duration_to_us(compute_elapsed);
                if let Some(next_position) = pending_end {
                    ingest_receipt = Some(OffPrimaryIngestReceipt {
                        next_position,
                        ingest_us: duration_to_us(ingest_elapsed),
                    });
                }
                if rows == 0 {
                    Ok(Some(OffPrimaryDraftOutput::Tokens(Vec::new())))
                } else {
                    let rows_nz = NonZeroUsize::new(rows)
                        .context("ANE DFlash hidden rows must be non-zero")?;
                    let width_nz = NonZeroUsize::new(width)
                        .context("ANE DFlash hidden width must be non-zero")?;
                    let vocab_nz = NonZeroUsize::new(vocabulary)
                        .context("ANE DFlash vocabulary must be non-zero")?;
                    let batch = DraftHiddenBatch::new(rows_nz, width_nz, vocab_nz, data)?;
                    Ok(Some(OffPrimaryDraftOutput::Hidden(batch)))
                }
            }
            None => Ok(None),
        });
        let abort: Arc<dyn OffPrimaryLaneAbort> = self.ane;
        UncommittedOffPrimaryDraft::new(
            self.link_id,
            self.expected_link_generation,
            self.seq_id,
            self.ane_lane_generation.into(),
            abort,
            self.anchor_position,
            self.can_propose,
            self.consumed_pending,
            self.consumed_clear,
            ingest_receipt,
            output,
            compute_us,
        )
    }
}

impl PreparedOffPrimaryDraft for PreparedAneDraft {
    fn draft_row_count(&self) -> usize {
        if self.can_propose { self.max_drafts } else { 0 }
    }

    fn set_max_drafts(&mut self, max_drafts: usize) {
        self.max_drafts = max_drafts;
        if max_drafts == 0 {
            self.can_propose = false;
            self.propose_clear_from = None;
            self.consumed_clear = self.pending_clear_from.is_some();
        } else {
            self.can_propose = self.context_can_propose;
            self.propose_clear_from = if self.can_propose {
                self.initial_propose_clear_from
            } else {
                None
            };
            self.consumed_clear =
                self.pending_clear_from.is_some() || self.propose_clear_from.is_some();
        }
    }

    fn supported_batch_lanes(&self) -> &[usize] {
        &self.supported_batch_lanes
    }

    fn batch_group_id(&self) -> Option<u64> {
        Some(Arc::as_ptr(&self.ane) as usize as u64)
    }

    fn concrete_type_id(&self) -> Option<TypeId> {
        Some(TypeId::of::<Self>())
    }

    fn into_any(self: Box<Self>) -> Option<Box<dyn Any + Send>> {
        Some(self)
    }

    fn execute(self: Box<Self>, cancel: Option<&AtomicBool>) -> UncommittedOffPrimaryDraft {
        if self.live_link_generation.load(Ordering::Acquire) != self.expected_link_generation {
            return (*self).stale_uncommitted();
        }
        if cancel.is_some_and(|flag| flag.load(Ordering::Acquire)) {
            return (*self).cancelled_clean_uncommitted();
        }
        if !self.can_propose {
            let Some(pending) = self.pending.as_ref() else {
                let abort: Arc<dyn OffPrimaryLaneAbort> = self.ane;
                return UncommittedOffPrimaryDraft::new_disarmed(
                    self.link_id,
                    self.expected_link_generation,
                    self.seq_id,
                    self.ane_lane_generation.into(),
                    abort,
                    self.anchor_position,
                    OffPrimaryExecutionDisposition::Executed,
                );
            };
            let mut ingest_receipt = None;
            let mut compute_us = 0;
            let output = match self.ane.ingest_fenced(
                self.seq_id,
                self.ane_lane_generation,
                self.pending_clear_from,
                &pending.features,
                &pending.positions,
            ) {
                Ok(Some(elapsed)) => {
                    let ingest_us = duration_to_us(elapsed);
                    ingest_receipt = Some(OffPrimaryIngestReceipt {
                        next_position: pending.end,
                        ingest_us,
                    });
                    compute_us = ingest_us;
                    Ok(None)
                }
                Ok(None) => Ok(None),
                Err(error) => Err(error),
            };
            let abort: Arc<dyn OffPrimaryLaneAbort> = self.ane;
            return UncommittedOffPrimaryDraft::new(
                self.link_id,
                self.expected_link_generation,
                self.seq_id,
                self.ane_lane_generation.into(),
                abort,
                self.anchor_position,
                false,
                self.consumed_pending,
                self.consumed_clear,
                ingest_receipt,
                output,
                compute_us,
            );
        }

        let pending_end = self.pending.as_ref().map(|p| p.end);
        let pending_arg = self
            .pending
            .as_ref()
            .map(|p| (p.end, p.positions.as_ref(), p.features.as_ref()));
        let raw = self.ane.ingest_and_propose_body(
            self.seq_id,
            self.ane_lane_generation,
            self.pending_clear_from,
            pending_arg,
            self.propose_clear_from,
            self.anchor,
            self.anchor_position,
            self.max_drafts,
            cancel,
        );
        (*self).ane_outcome_to_uncommitted(pending_end, raw, cancel)
    }

    fn execute_batch(
        self: Box<Self>,
        cancel: Option<Arc<AtomicBool>>,
        rest: Vec<(OffPrimaryDraftJob, Option<Arc<AtomicBool>>)>,
    ) -> Vec<UncommittedOffPrimaryDraft> {
        struct EligibleLane {
            idx: usize,
            draft: Box<PreparedAneDraft>,
            pending_end: Option<u64>,
            cancel: Option<Arc<AtomicBool>>,
        }

        let total = rest.len().saturating_add(1);
        let mut slots: Vec<Option<UncommittedOffPrimaryDraft>> = (0..total).map(|_| None).collect();
        let ane = Arc::clone(&self.ane);
        let ane_ptr = Arc::as_ptr(&ane);

        let mut eligible: Vec<EligibleLane> = Vec::with_capacity(total);
        let mut requests: Vec<BatchedBodyRequest> = Vec::with_capacity(total);
        let mut solo_fallback: Vec<(usize, OffPrimaryDraftJob, Option<Arc<AtomicBool>>)> =
            Vec::new();

        let mut ane_lanes: Vec<(usize, Box<PreparedAneDraft>, Option<Arc<AtomicBool>>)> =
            Vec::with_capacity(total);
        ane_lanes.push((0, self, cancel));
        for (offset, (job, item_cancel)) in rest.into_iter().enumerate() {
            let idx = offset + 1;
            if job.concrete_type_id() == Some(TypeId::of::<PreparedAneDraft>()) {
                let prepared = job
                    .into_any()
                    .and_then(|any| any.downcast::<PreparedAneDraft>().ok())
                    .expect("PreparedAneDraft concrete_type_id matches downcast");
                ane_lanes.push((idx, prepared, item_cancel));
            } else {
                solo_fallback.push((idx, job, item_cancel));
            }
        }

        for (idx, mut draft, item_cancel) in ane_lanes {
            if draft.live_link_generation.load(Ordering::Acquire) != draft.expected_link_generation
            {
                slots[idx] = Some((*draft).stale_uncommitted());
                continue;
            }
            if item_cancel
                .as_deref()
                .is_some_and(|flag| flag.load(Ordering::Acquire))
            {
                slots[idx] = Some((*draft).cancelled_clean_uncommitted());
                continue;
            }
            if !draft.can_propose || !ptr::eq(Arc::as_ptr(&draft.ane), ane_ptr) {
                solo_fallback.push((idx, OffPrimaryDraftJob::new(draft), item_cancel));
                continue;
            }
            let pending_end = draft.pending.as_ref().map(|p| p.end);
            let pending_ingest = draft
                .pending
                .take()
                .map(|p| (p.end, p.positions.to_vec(), p.features.to_vec()));
            requests.push(BatchedBodyRequest {
                seq_id: draft.seq_id,
                expected_generation: draft.ane_lane_generation,
                clear_before_ingest: draft.pending_clear_from,
                pending_ingest,
                clear_before_propose: draft.propose_clear_from,
                anchor: draft.anchor,
                anchor_position: draft.anchor_position,
                max_drafts: draft.max_drafts,
                cancel: item_cancel.clone().map(AneCancellationToken::from_atomic),
            });
            eligible.push(EligibleLane {
                idx,
                draft,
                pending_end,
                cancel: item_cancel,
            });
        }

        if !requests.is_empty() {
            let mut outcomes = ane.ingest_and_propose_body_batch(requests).into_iter();
            for lane in eligible {
                let raw = outcomes
                    .next()
                    .unwrap_or_else(|| Err(anyhow!("missing ANE batch lane outcome")));
                let uncommitted = (*lane.draft).ane_outcome_to_uncommitted(
                    lane.pending_end,
                    raw,
                    lane.cancel.as_deref(),
                );
                slots[lane.idx] = Some(uncommitted);
            }
        }

        for (idx, job, item_cancel) in solo_fallback {
            slots[idx] = Some(job.execute(item_cancel.as_deref()));
        }

        slots
            .into_iter()
            .map(|slot| slot.expect("every off-primary batch lane produces an outcome"))
            .collect()
    }
}

pub(super) fn finish_pending_ane_proposal(
    pending: PendingAneProposal,
    model_owner: Option<&StageModelInner>,
) -> Result<Vec<i32>> {
    let Some(model_inner) = model_owner.filter(|m| m.has_output_head_projector()) else {
        return Ok(pending.finish()?.tokens);
    };
    match pending.into_output()? {
        PendingAneOutput::Tokens(proposal) => Ok(proposal.tokens),
        PendingAneOutput::HiddenStates {
            rows,
            width,
            data,
            vocabulary,
            ..
        } => {
            let Some(rows_nz) = NonZeroUsize::new(rows) else {
                return Ok(Vec::new());
            };
            let width_nz =
                NonZeroUsize::new(width).context("ANE DFlash hidden width must be non-zero")?;
            let vocab_nz =
                NonZeroUsize::new(vocabulary).context("ANE DFlash vocabulary must be non-zero")?;
            let view = HiddenMatrixView::new(&data, rows_nz, width_nz)?;
            let tokens = model_inner.project_output_head_batch(view)?;
            if tokens
                .iter()
                .any(|token| !token.is_valid_for_vocab(vocab_nz))
            {
                bail!("ANE DFlash output head returned a token outside the target vocabulary");
            }
            Ok(tokens.into_iter().map(TokenId::as_raw).collect())
        }
    }
}
