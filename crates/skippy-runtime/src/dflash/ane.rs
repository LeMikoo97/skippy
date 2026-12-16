//! ANE DFlash attachment and package selection.

use std::path::Path;
use std::ptr::{self, NonNull};
use std::sync::{Arc, Mutex};

use anyhow::{Context, Result, bail};
use skippy_ane::dflash::{AneDraft, OutputHeadProjector, PairedGguf};
use skippy_ffi::Opaque;
use skippy_ffi::llama_draft::LlamaDraftApi;

use super::{
    BlockLayout, DEFAULT_BLOCK_SIZE, DFlashDraft, DFlashDraftInfo, DFlashDraftOptions,
    DFlashVariant, DraftBatch, RuntimeConfig, check_head_input, positive_usize, split,
};
use crate::write_native_log_note;

pub(super) fn requested(options: &DFlashDraftOptions, draft_path: &Path) -> bool {
    options.device.as_deref() == Some("ANE")
        || std::env::var_os("SKIPPY_DFLASH_ANE_MODEL").is_some()
        || draft_path.extension().is_some_and(|e| e == "mlmodelc")
}

struct NativeOutputHeadProjector {
    raw: NonNull<skippy_ffi::OutputHeadProjector>,
    free_fn: skippy_ffi::SkippyOutputHeadProjectorFreeFn,
    argmax_fn: skippy_ffi::SkippyOutputHeadProjectorArgmaxFn,
    width: usize,
}

// SAFETY: `skippy_output_head_projector` synchronizes internal graph/backend
// state with a native `std::mutex`, and `PreparedAneDFlashPropose` /
// `StageModelInner` keep the target `llama_model` alive across proposals.
unsafe impl Send for NativeOutputHeadProjector {}
unsafe impl Sync for NativeOutputHeadProjector {}

impl NativeOutputHeadProjector {
    fn try_open(target_ctx: *mut Opaque, width: usize) -> Result<Option<Self>> {
        let (Some(create_fn), Some(free_fn), Some(argmax_fn)) = (
            skippy_ffi::skippy_output_head_projector_create_fn(),
            skippy_ffi::skippy_output_head_projector_free_fn(),
            skippy_ffi::skippy_output_head_projector_argmax_fn(),
        ) else {
            return Ok(None);
        };
        let mut raw = ptr::null_mut();
        let mut error = ptr::null_mut();
        let status = unsafe { (create_fn)(target_ctx.cast(), &mut raw, &mut error) };
        if status == skippy_ffi::Status::Unsupported {
            crate::error::free_error(error);
            return Ok(None);
        }
        crate::error::ensure_ok(status, error)?;
        let raw =
            NonNull::new(raw).context("native runtime created a null output head projector")?;
        Ok(Some(Self {
            raw,
            free_fn,
            argmax_fn,
            width,
        }))
    }
}

impl Drop for NativeOutputHeadProjector {
    fn drop(&mut self) {
        unsafe { (self.free_fn)(self.raw.as_ptr()) };
    }
}

impl OutputHeadProjector for NativeOutputHeadProjector {
    fn project_argmax(&self, hidden: &[f32], rows: usize, width: usize) -> Result<Vec<i32>> {
        if width != self.width {
            bail!("output head width {width} != target width {}", self.width);
        }
        let expected_hidden = rows
            .checked_mul(width)
            .context("output head hidden buffer overflow")?;
        if hidden.len() != expected_hidden {
            bail!(
                "output head hidden buffer length {} != {}",
                hidden.len(),
                expected_hidden
            );
        }
        if rows == 0 {
            return Ok(Vec::new());
        }
        let mut tokens = vec![0_i32; rows];
        let mut error = ptr::null_mut();
        let status = unsafe {
            (self.argmax_fn)(
                self.raw.as_ptr(),
                hidden.as_ptr(),
                rows,
                width,
                tokens.as_mut_ptr(),
                tokens.len(),
                &mut error,
            )
        };
        crate::error::ensure_ok(status, error)?;
        Ok(tokens)
    }
}

pub(super) fn open_ane_draft(
    target_ctx: *mut Opaque,
    target_model: *const Opaque,
    api: &'static LlamaDraftApi,
    draft_path: &Path,
    target_path: Option<&Path>,
    options: &DFlashDraftOptions,
    config: &RuntimeConfig,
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

    let mut ane = if draft_path.extension().is_some_and(|e| e == "mlmodelc") {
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
    if ane.is_body_only() {
        head_backend = "gguf-cpu";
        if let Some(projector) = NativeOutputHeadProjector::try_open(target_ctx, n_embd_target)? {
            ane.set_output_projector(Arc::new(projector));
            head_backend = "native";
        } else {
            write_native_log_note(
                "dflash body-only ANE native output head projector unavailable; using GGUF CPU fallback",
            );
        }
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
        n_ubatch: 0,
        target_n_batch,
        mask_token,
        mrope: false,
        layout: BlockLayout::BonusAnchor,
        batch: DraftBatch::default(),
        ane: Some(Arc::new(Mutex::new(ane))),
    })
}
