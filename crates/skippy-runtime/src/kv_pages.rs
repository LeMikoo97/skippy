use crate::native_timing::timed;

use anyhow::{Context, Result, bail, ensure};
use skippy::{CacheGenRecordKind, CacheGenRecordV1};
use skippy_cache::cachegen::archive::{
    CacheGenArchive, ComponentLayout, PageLayout, RecordKind, ValidatedArchive, ValueType,
    decode_page, encode_page, validate_archive,
};

use crate::error::stage_error;
use crate::session::StageSession;
use crate::{
    CheckpointShape, GGML_TYPE_F16, GGML_TYPE_F32, GGML_TYPE_Q4_0, GGML_TYPE_Q8_0,
    KV_PAGE_FLAG_V_TRANSPOSED,
};

/// One stage checkpoint, built to the stage's [`CheckpointShape`]: a hybrid
/// checkpoint cannot be built without both its KV page and its recurrent state.
#[derive(Debug, Clone, Copy)]
pub enum CheckpointParts<'a> {
    Attention {
        desc: &'a RuntimeKvPageDesc,
        page: &'a [u8],
    },
    Recurrent {
        state: &'a [u8],
    },
    AttentionAndRecurrent {
        desc: &'a RuntimeKvPageDesc,
        page: &'a [u8],
        state: &'a [u8],
    },
}

impl<'a> CheckpointParts<'a> {
    /// Fit exported components to a shape. A part the shape needs and the
    /// export lacks, or one it does not need, is an error, not a quieter restore.
    pub fn fit(
        shape: CheckpointShape,
        page: Option<(&'a RuntimeKvPageDesc, &'a [u8])>,
        state: &'a [u8],
    ) -> Result<Self> {
        Ok(match (shape, page, state.is_empty()) {
            (CheckpointShape::Attention, Some((desc, page)), true) => {
                Self::Attention { desc, page }
            }
            (CheckpointShape::Recurrent, None, false) => Self::Recurrent { state },
            (CheckpointShape::AttentionAndRecurrent, Some((desc, page)), false) => {
                Self::AttentionAndRecurrent { desc, page, state }
            }
            (shape, page, no_state) => bail!(
                "a {shape:?} checkpoint cannot be built from {} and {}",
                if page.is_some() {
                    "a KV page"
                } else {
                    "no KV page"
                },
                if no_state {
                    "no recurrent state"
                } else {
                    "recurrent state"
                },
            ),
        })
    }

    fn page(&self) -> Option<(&'a RuntimeKvPageDesc, &'a [u8])> {
        match *self {
            Self::Attention { desc, page } | Self::AttentionAndRecurrent { desc, page, .. } => {
                Some((desc, page))
            }
            Self::Recurrent { .. } => None,
        }
    }

    fn state(&self) -> &'a [u8] {
        match *self {
            Self::Recurrent { state } | Self::AttentionAndRecurrent { state, .. } => state,
            Self::Attention { .. } => &[],
        }
    }
}

/// Encode one complete runtime KV page into the portable CacheGen archive
/// consumed directly by the native device import ABI.
pub fn encode_cachegen_kv_page(desc: &RuntimeKvPageDesc, raw: &[u8]) -> Result<CacheGenArchive> {
    desc.validate_payload(raw.len())?;
    encode_page(&cachegen_page_layout(desc)?, raw)
}

/// Scalar oracle used by correctness tooling. Serving restores call the
/// native device importer and never materialize this decoded allocation.
pub fn decode_cachegen_kv_page(desc: &RuntimeKvPageDesc, archive: &[u8]) -> Result<Vec<u8>> {
    let raw_len = usize::try_from(desc.payload_bytes)?;
    desc.validate_payload(raw_len)?;
    decode_page(archive, raw_len)
}

fn cachegen_page_layout(desc: &RuntimeKvPageDesc) -> Result<PageLayout> {
    let components = if desc.component_count == 0 {
        vec![cachegen_component_layout(
            desc.token_count,
            desc.layer_count,
            desc.k_type,
            desc.v_type,
            desc.k_row_bytes,
            desc.v_row_bytes,
            desc.v_element_bytes,
            desc.k_idx_row_bytes,
            0,
            desc.payload_bytes,
            desc.flags,
        )?]
    } else {
        desc.components
            .iter()
            .take(desc.component_count as usize)
            .map(|component| {
                cachegen_component_layout(
                    component.token_count,
                    component.layer_count,
                    component.k_type,
                    component.v_type,
                    component.k_row_bytes,
                    component.v_row_bytes,
                    component.v_element_bytes,
                    component.k_idx_row_bytes,
                    component.payload_offset,
                    component.payload_bytes,
                    component.flags,
                )
            })
            .collect::<Result<Vec<_>>>()?
    };
    Ok(PageLayout {
        payload_bytes: desc.payload_bytes,
        components,
    })
}

#[allow(clippy::too_many_arguments)]
fn cachegen_component_layout(
    token_count: u64,
    layer_count: u32,
    k_type: u32,
    v_type: u32,
    k_row_bytes: u32,
    v_row_bytes: u32,
    v_element_bytes: u32,
    k_idx_row_bytes: u32,
    payload_offset: u64,
    payload_bytes: u64,
    flags: u64,
) -> Result<ComponentLayout> {
    Ok(ComponentLayout {
        token_count,
        layer_count,
        k_type: cachegen_value_type(k_type)?,
        v_type: cachegen_value_type(v_type)?,
        k_row_bytes,
        v_row_bytes,
        v_element_bytes,
        k_idx_row_bytes,
        payload_offset,
        payload_bytes,
        v_transposed: flags & KV_PAGE_FLAG_V_TRANSPOSED != 0,
    })
}

fn cachegen_value_type(value: u32) -> Result<ValueType> {
    match value {
        GGML_TYPE_F32 => Ok(ValueType::F32),
        GGML_TYPE_F16 => Ok(ValueType::F16),
        GGML_TYPE_Q8_0 => Ok(ValueType::Q8_0),
        GGML_TYPE_Q4_0 => Ok(ValueType::Q4_0),
        _ => anyhow::bail!("CacheGen does not support runtime K/V type {value}"),
    }
}

fn cachegen_records<'a>(validated: &'a ValidatedArchive<'a>) -> Result<Vec<CacheGenRecordV1<'a>>> {
    validated
        .records
        .iter()
        .map(|record| {
            Ok(CacheGenRecordV1 {
                abi_version: skippy::CACHEGEN_RECORD_V1_ABI_VERSION,
                kind: match record.kind {
                    RecordKind::CacheGen => CacheGenRecordKind::F16,
                    RecordKind::Exact => CacheGenRecordKind::Exact,
                    RecordKind::CacheGenTransposed => CacheGenRecordKind::F16Transposed,
                    RecordKind::CacheGenF32 => CacheGenRecordKind::F32,
                    RecordKind::CacheGenF32Transposed => CacheGenRecordKind::F32Transposed,
                    RecordKind::CacheGenQ8_0 => CacheGenRecordKind::Q8_0,
                    RecordKind::CacheGenQ4_0 => CacheGenRecordKind::Q4_0,
                },
                element_bytes: record.element_bytes as u32,
                output_offset: record.output_offset as u64,
                decoded_bytes: record.decoded_len as u64,
                token_count: record.token_count as u64,
                token_start: record.token_start as u64,
                total_tokens: record.total_tokens as u64,
                payload: record.payload,
            })
        })
        .collect()
}
use crate::{RuntimeKvPage, RuntimeKvPageDesc};

impl StageSession {
    /// Bytes [`Self::export_full_state`] would allocate, without copying state.
    pub fn full_state_size(&mut self, layer_start: i32, layer_end: i32) -> Result<u64> {
        let (ctx, seq_id) = self.borrowed_llama_context()?;
        let bytes =
            unsafe { skippy::borrowed_state_size(ctx, seq_id, layer_start, layer_end, true) }?;
        Ok(u64::try_from(bytes)?)
    }

    /// Bytes [`Self::export_recurrent_state`] would allocate, without copying state.
    pub fn recurrent_state_size(&mut self) -> Result<u64> {
        let (ctx, seq_id) = self.borrowed_llama_context()?;
        let bytes = unsafe { skippy::borrowed_recurrent_state_size(ctx, seq_id) }?;
        Ok(u64::try_from(bytes)?)
    }

    /// Bytes [`Self::export_kv_page`] would allocate, without copying state.
    pub fn kv_page_size(
        &mut self,
        layer_start: i32,
        layer_end: i32,
        token_start: u64,
        token_count: u64,
    ) -> Result<u64> {
        self.kv_page_layout(layer_start, layer_end, token_start, token_count)
            .map(|desc| desc.payload_bytes)
    }

    /// The layout [`Self::export_kv_page`] would describe, without copying
    /// state. A memory with a sliding-window cache reports
    /// [`skippy::KV_PAGE_CODEC_ISWA_COMPOSITE_V1`].
    pub fn kv_page_layout(
        &mut self,
        layer_start: i32,
        layer_end: i32,
        token_start: u64,
        token_count: u64,
    ) -> Result<RuntimeKvPageDesc> {
        let (ctx, seq_id) = self.borrowed_llama_context()?;
        let desc = unsafe {
            skippy::borrowed_kv_page_layout(
                ctx,
                seq_id,
                layer_start,
                layer_end,
                token_start,
                token_count,
            )
        }?;
        Ok(desc.into())
    }

    pub fn export_state(&mut self, layer_start: i32, layer_end: i32) -> Result<Vec<u8>> {
        let (ctx, seq_id) = self.borrowed_llama_context()?;
        let payload = timed("llama_state_seq_get_data_ext", || unsafe {
            skippy::borrowed_export_state(ctx, seq_id, layer_start, layer_end, false)
        })?;
        Ok(payload)
    }

    pub fn import_state(&mut self, layer_start: i32, layer_end: i32, input: &[u8]) -> Result<()> {
        let (ctx, seq_id) = self.borrowed_llama_context()?;
        let imported_pos = timed("llama_state_seq_set_data_ext", || unsafe {
            skippy::borrowed_import_state(ctx, seq_id, layer_start, layer_end, false, input)
        })?;
        let current_pos = self.staged()?.position().max(0);
        let next_pos = current_pos.max(i32::try_from(imported_pos).unwrap_or(i32::MAX));
        self.staged_mut()?
            .set_position(next_pos)
            .map_err(stage_error)?;
        self.signal_history.clear();
        // Imported target state has no matching draft features.
        self.clear_mtp_for_replaced_prefix(u64::try_from(next_pos).unwrap_or(0));
        self.dflash_after_replace();
        Ok(())
    }

    pub fn import_state_for_token_count(
        &mut self,
        layer_start: i32,
        layer_end: i32,
        input: &[u8],
        token_count: u64,
    ) -> Result<()> {
        self.import_state(layer_start, layer_end, input)?;
        self.set_position(token_count)
    }

    pub fn export_full_state(&mut self, layer_start: i32, layer_end: i32) -> Result<Vec<u8>> {
        let (ctx, seq_id) = self.borrowed_llama_context()?;
        let payload = timed("llama_state_seq_get_data_ext", || unsafe {
            skippy::borrowed_export_state(ctx, seq_id, layer_start, layer_end, true)
        })?;
        Ok(payload)
    }

    pub fn import_full_state(
        &mut self,
        layer_start: i32,
        layer_end: i32,
        input: &[u8],
    ) -> Result<()> {
        let (ctx, seq_id) = self.borrowed_llama_context()?;
        let imported_pos = timed("llama_state_seq_set_data_ext", || unsafe {
            skippy::borrowed_import_state(ctx, seq_id, layer_start, layer_end, true, input)
        })?;
        let current_pos = self.staged()?.position().max(0);
        let next_pos = current_pos.max(i32::try_from(imported_pos).unwrap_or(i32::MAX));
        self.staged_mut()?
            .set_position(next_pos)
            .map_err(stage_error)?;
        self.signal_history.clear();
        // Imported target state has no matching draft features.
        self.clear_mtp_for_replaced_prefix(u64::try_from(next_pos).unwrap_or(0));
        self.dflash_after_replace();
        Ok(())
    }

    pub fn import_full_state_for_token_count(
        &mut self,
        layer_start: i32,
        layer_end: i32,
        input: &[u8],
        token_count: u64,
    ) -> Result<()> {
        self.import_full_state(layer_start, layer_end, input)?;
        let native_position = self.native_position()?;
        self.token_count = native_position;
        self.truncate_histories(native_position);
        self.sync_state_position(native_position);
        validate_imported_full_state_position(token_count, native_position)?;
        Ok(())
    }

    pub fn export_kv_page(
        &mut self,
        layer_start: i32,
        layer_end: i32,
        token_start: u64,
        token_count: u64,
    ) -> Result<RuntimeKvPage> {
        let (ctx, seq_id) = self.borrowed_llama_context()?;
        let (desc, payload) = timed("llama_kv_page_export", || unsafe {
            skippy::borrowed_export_kv_page(
                ctx,
                seq_id,
                layer_start,
                layer_end,
                token_start,
                token_count,
            )
        })?;
        Ok(RuntimeKvPage {
            desc: desc.into(),
            payload,
        })
    }

    pub fn export_kv_page_into(
        &mut self,
        layer_start: i32,
        layer_end: i32,
        token_start: u64,
        token_count: u64,
        output: &mut [u8],
    ) -> Result<RuntimeKvPageDesc> {
        let (ctx, seq_id) = self.borrowed_llama_context()?;
        let (desc, written) = timed("llama_kv_page_export", || unsafe {
            skippy::borrowed_export_kv_page_into(
                ctx,
                seq_id,
                layer_start,
                layer_end,
                token_start,
                token_count,
                output,
            )
        })?;
        if written != output.len() {
            anyhow::bail!(
                "KV page export wrote {written} bytes into {} byte output buffer",
                output.len()
            );
        }
        Ok(desc.into())
    }

    pub fn import_kv_page(&mut self, desc: &RuntimeKvPageDesc, payload: &[u8]) -> Result<()> {
        desc.validate_payload(payload.len())?;
        let (ctx, seq_id) = self.borrowed_llama_context()?;
        let current_pos = self.staged()?.position();
        if desc.codec == skippy::KV_PAGE_CODEC_ISWA_COMPOSITE_V1
            && (self.token_count != 0 || current_pos != 0)
        {
            anyhow::bail!("composite ISWA KV page import requires a fresh session");
        }
        let native_desc = desc.as_skippy();
        timed("llama_kv_page_import", || unsafe {
            skippy::borrowed_import_kv_page(ctx, seq_id, current_pos, &native_desc, payload)
        })?;
        self.finish_kv_page_import(desc, current_pos)
    }

    /// Imports a raw page from borrowed chunks. Returns false when this
    /// layout or backend needs the contiguous importer.
    pub fn try_import_kv_page_chunks<'a>(
        &mut self,
        desc: &RuntimeKvPageDesc,
        chunks: impl ExactSizeIterator<Item = &'a [u8]>,
    ) -> Result<bool> {
        if chunks.len() < 2 || desc.has_sliding_window_component() {
            return Ok(false);
        }
        let mut raw_chunks = Vec::with_capacity(chunks.len());
        let mut bytes = 0usize;
        for chunk in chunks.filter(|chunk| !chunk.is_empty()) {
            bytes = bytes
                .checked_add(chunk.len())
                .ok_or_else(|| anyhow::anyhow!("KV page chunk lengths overflow"))?;
            raw_chunks.push(chunk);
        }
        desc.validate_payload(bytes)?;
        if raw_chunks.len() < 2 {
            return Ok(false);
        }
        let (ctx, seq_id) = self.borrowed_llama_context()?;
        let current_pos = self.staged()?.position();
        if desc.codec == skippy::KV_PAGE_CODEC_ISWA_COMPOSITE_V1
            && (self.token_count != 0 || current_pos != 0)
        {
            anyhow::bail!("composite ISWA KV page import requires a fresh session");
        }
        let native_desc = desc.as_skippy();
        match timed("llama_kv_page_import_chunks", || unsafe {
            skippy::borrowed_import_kv_page_chunks(
                ctx,
                seq_id,
                current_pos,
                &native_desc,
                &raw_chunks,
            )
        }) {
            Ok(()) => {}
            Err(error) if error.kind == skippy::StateErrorKind::Unsupported => return Ok(false),
            Err(error) => return Err(anyhow::Error::from(error)),
        }
        self.finish_kv_page_import(desc, current_pos)?;
        Ok(true)
    }

    fn finish_kv_page_import(&mut self, desc: &RuntimeKvPageDesc, current_pos: i32) -> Result<()> {
        let updated = self
            .token_count
            .max(desc.token_start.saturating_add(desc.token_count));
        let next_pos = current_pos
            .max(0)
            .max(i32::try_from(updated).unwrap_or(i32::MAX));
        self.staged_mut()?
            .set_position(next_pos)
            .map_err(stage_error)?;
        self.token_count = updated;
        self.truncate_histories(updated);
        self.sync_state_position(updated);
        // Imported target state has no matching draft features.
        self.clear_mtp_for_replaced_prefix(updated);
        self.dflash_after_replace();
        Ok(())
    }

    pub fn import_cachegen_kv_page(
        &mut self,
        desc: &RuntimeKvPageDesc,
        archive: &[u8],
    ) -> Result<()> {
        let raw_len = usize::try_from(desc.payload_bytes)?;
        desc.validate_payload(raw_len)?;
        let (ctx, seq_id) = self.borrowed_llama_context()?;
        let current_pos = self.staged()?.position();
        if desc.codec == skippy::KV_PAGE_CODEC_ISWA_COMPOSITE_V1
            && (self.token_count != 0 || current_pos != 0)
        {
            anyhow::bail!("composite ISWA CacheGen page import requires a fresh session");
        }
        let validated = validate_archive(archive, raw_len)?;
        let records = cachegen_records(&validated)?;
        let native_desc = desc.as_skippy();
        timed("llama_kv_page_import_cachegen_v1", || unsafe {
            skippy::borrowed_import_cachegen_kv_page(
                ctx,
                seq_id,
                current_pos,
                &native_desc,
                &records,
            )
        })?;
        self.finish_kv_page_import(desc, current_pos)
    }

    pub fn export_recurrent_state(&mut self) -> Result<Vec<u8>> {
        let (ctx, seq_id) = self.borrowed_llama_context()?;
        let payload = timed("llama_recurrent_seq_get_data", || unsafe {
            skippy::borrowed_export_recurrent_state(ctx, seq_id)
        })?;
        Ok(payload)
    }

    pub fn import_recurrent_state(&mut self, input: &[u8]) -> Result<()> {
        let (ctx, seq_id) = self.borrowed_llama_context()?;
        let result = timed("llama_recurrent_seq_set_data", || unsafe {
            skippy::borrowed_import_recurrent_state(ctx, seq_id, input)
        });
        if let Err(error) = result {
            if let Some(staged) = self.staged.as_mut()
                && apply_recurrent_import_error(error.kind, &mut self.token_count)
            {
                let _ = staged.set_position(0);
                self.clear_histories();
                self.clear_mtp_for_replaced_prefix(self.token_count);
                self.dflash_after_replace();
            }
            return Err(error.into());
        }
        self.signal_history.clear();
        // Imported target state has no matching draft features.
        self.clear_mtp_for_replaced_prefix(self.token_count);
        self.dflash_after_replace();
        Ok(())
    }

    /// Import a whole checkpoint into this fresh session. The native side
    /// checks the parts against the stage again, imports the page, the
    /// recurrent state, the position and the token history in that order, and
    /// leaves the session empty if any of them fails. Rejecting an already
    /// occupied session leaves its existing position untouched.
    pub fn import_checkpoint(
        &mut self,
        parts: &CheckpointParts<'_>,
        token_count: u64,
        tokens: &[i32],
    ) -> Result<()> {
        ensure!(
            self.token_count == 0,
            "a checkpoint is imported into a fresh session"
        );
        ensure!(
            tokens.is_empty() || tokens.len() as u64 == token_count,
            "checkpoint token history has {} tokens for position {token_count}",
            tokens.len()
        );
        let page = parts.page();
        if let Some((desc, payload)) = page {
            desc.validate_payload(payload.len())?;
        }
        let (ctx, seq_id) = self.borrowed_llama_context()?;
        let session_pos = self.staged()?.position();
        if session_pos != 0 {
            bail!("a checkpoint is imported into a fresh session");
        }
        let native_desc = page.map(|(desc, _)| desc.as_skippy());
        let native_page = match (&native_desc, page) {
            (Some(desc), Some((_, payload))) => Some((desc, payload)),
            _ => None,
        };
        let state = parts.state();
        let rollback = |session: &mut Self| {
            if let Some(staged) = session.staged.as_mut() {
                let _ = staged.reset();
                let position = session.native_position();
                sync_token_count_after_checkpoint_error(&mut session.token_count, position);
                if session.token_count == 0 {
                    session.clear_histories();
                }
            }
        };
        if let Err(error) = timed("borrowed_import_checkpoint", || unsafe {
            skippy::borrowed_import_checkpoint(
                ctx,
                seq_id,
                session_pos,
                native_page,
                state,
                token_count,
            )
        }) {
            rollback(self);
            return Err(error.into());
        }
        let next_pos = i32::try_from(token_count).context("checkpoint token count exceeds i32")?;
        if let Err(err) = self
            .staged_mut()
            .and_then(|staged| staged.set_position(next_pos).map_err(stage_error))
        {
            rollback(self);
            return Err(err);
        }
        if !tokens.is_empty() {
            let skippy_tokens = skippy::Token::from_i32_slice(tokens);
            if let Err(err) = self.staged_mut().and_then(|staged| {
                staged
                    .restore_token_history(skippy_tokens)
                    .map_err(stage_error)
            }) {
                rollback(self);
                return Err(err);
            }
        }
        self.token_count = token_count;
        self.signal_history.clear();
        self.token_history.clear();
        if !tokens.is_empty() {
            self.token_history.extend_from_slice(tokens);
            let _ = self.state.restore_prefix(tokens);
        } else {
            self.sync_state_position(token_count);
            let _ = self.state.take_token_logprobs(usize::MAX);
        }
        // Imported target state has no matching draft features.
        self.clear_mtp_for_replaced_prefix(token_count);
        self.dflash_after_replace();
        Ok(())
    }

    pub fn import_recurrent_state_for_token_count(
        &mut self,
        input: &[u8],
        token_count: u64,
    ) -> Result<()> {
        self.import_recurrent_state(input)?;
        self.set_position(token_count)
    }
}

/// Native `llama_recurrent_seq_set_data` returns `InvalidArgument` on the
/// attention/recurrent position mismatch branch after clearing the sequence,
/// so we reset `n_past` to 0 to stay in sync. Other errors (`Unsupported`,
/// `RuntimeError`) leave prior session state intact.
fn apply_recurrent_import_error(kind: skippy::StateErrorKind, token_count: &mut u64) -> bool {
    if kind == skippy::StateErrorKind::InvalidArgument {
        *token_count = 0;
        return true;
    }
    false
}

/// Synchronize Rust's cached `token_count` with the native position after a
/// failed `import_checkpoint` call: preserve an occupied session's
/// untouched position, and reset to 0 when native rollback emptied the session.
fn sync_token_count_after_checkpoint_error(token_count: &mut u64, native_position: Result<u64>) {
    if let Ok(position) = native_position {
        *token_count = position;
    }
}

fn validate_imported_full_state_position(expected: u64, actual: u64) -> Result<()> {
    ensure!(
        actual == expected,
        "full-state import restored native position {actual}, expected {expected}"
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use skippy_cache::cachegen::archive::{Record, RecordKind, ValidatedArchive};

    use super::{
        CacheGenRecordKind, CheckpointParts, apply_recurrent_import_error, cachegen_records,
        sync_token_count_after_checkpoint_error, validate_imported_full_state_position,
    };
    use crate::{CheckpointShape, RuntimeKvPageDesc};

    #[test]
    fn a_checkpoint_is_built_only_from_exactly_its_shapes_parts() {
        let desc = RuntimeKvPageDesc {
            version: 1,
            layer_start: 0,
            layer_end: 1,
            token_start: 0,
            token_count: 1,
            layer_count: 1,
            k_type: crate::GGML_TYPE_F16,
            v_type: crate::GGML_TYPE_F16,
            k_row_bytes: 1,
            v_row_bytes: 1,
            v_element_bytes: 1,
            k_idx_row_bytes: 0,
            payload_bytes: 1,
            flags: 0,
            codec: 0,
            component_count: 0,
            components: Box::new([Default::default(); 2]),
        };
        let page = Some((&desc, &[1_u8][..]));
        let state = [2_u8];
        let hybrid = CheckpointShape::AttentionAndRecurrent;
        assert!(CheckpointParts::fit(hybrid, page, &state).is_ok());
        assert!(CheckpointParts::fit(hybrid, None, &state).is_err());
        assert!(CheckpointParts::fit(hybrid, page, &[]).is_err());
        assert!(CheckpointParts::fit(CheckpointShape::Recurrent, None, &state).is_ok());
        assert!(CheckpointParts::fit(CheckpointShape::Recurrent, page, &state).is_err());
        assert!(CheckpointParts::fit(CheckpointShape::Attention, page, &[]).is_ok());
        assert!(CheckpointParts::fit(CheckpointShape::Attention, page, &state).is_err());
    }

    #[test]
    fn maps_validated_cachegen_records_to_the_native_abi() {
        let payload = [1_u8, 2, 3, 4];
        let validated = ValidatedArchive {
            raw_len: 16,
            records: vec![Record {
                kind: RecordKind::CacheGenTransposed,
                element_bytes: 2,
                output_offset: 8,
                decoded_len: 8,
                token_count: 2,
                token_start: 3,
                total_tokens: 5,
                payload: &payload,
            }],
        };

        let records = cachegen_records(&validated).expect("F16 records map to the native ABI");
        assert_eq!(records.len(), 1);
        let record = records[0];
        assert_eq!(record.abi_version, 1);
        assert_eq!(record.kind, CacheGenRecordKind::F16Transposed);
        assert_eq!(record.element_bytes, 2);
        assert_eq!(record.output_offset, 8);
        assert_eq!(record.decoded_bytes, 8);
        assert_eq!(record.token_count, 2);
        assert_eq!(record.token_start, 3);
        assert_eq!(record.total_tokens, 5);
        assert_eq!(record.payload, &payload);
    }

    #[test]
    fn maps_quantized_records_to_the_native_abi() {
        let payload = [1_u8, 2, 3, 4];
        let validated = ValidatedArchive {
            raw_len: 16,
            records: vec![Record {
                kind: RecordKind::CacheGenQ8_0,
                element_bytes: 34,
                output_offset: 0,
                decoded_len: 16,
                token_count: 1,
                token_start: 0,
                total_tokens: 0,
                payload: &payload,
            }],
        };

        let records = cachegen_records(&validated).expect("Q8_0 records map to the native ABI");
        assert_eq!(records[0].kind, CacheGenRecordKind::Q8_0);
        assert_eq!(records[0].element_bytes, 34);

        let validated = ValidatedArchive {
            raw_len: 16,
            records: vec![Record {
                kind: RecordKind::CacheGenQ4_0,
                element_bytes: 18,
                output_offset: 0,
                decoded_len: 16,
                token_count: 1,
                token_start: 0,
                total_tokens: 0,
                payload: &payload,
            }],
        };
        let records = cachegen_records(&validated).expect("Q4_0 records map to the native ABI");
        assert_eq!(records[0].kind, CacheGenRecordKind::Q4_0);
        assert_eq!(records[0].element_bytes, 18);
    }

    #[test]
    fn maps_f32_records_to_the_native_abi() {
        let payload = [1_u8, 2, 3, 4];
        let validated = ValidatedArchive {
            raw_len: 16,
            records: vec![Record {
                kind: RecordKind::CacheGenF32Transposed,
                element_bytes: 4,
                output_offset: 8,
                decoded_len: 16,
                token_count: 2,
                token_start: 3,
                total_tokens: 5,
                payload: &payload,
            }],
        };

        let records = cachegen_records(&validated).expect("F32 records map to the native ABI");
        assert_eq!(records[0].kind, CacheGenRecordKind::F32Transposed);
        assert_eq!(records[0].element_bytes, 4);
    }

    #[test]
    fn full_state_import_accepts_the_position_carried_by_native_state() {
        validate_imported_full_state_position(17, 17).unwrap();
    }

    #[test]
    fn full_state_import_rejects_lost_native_position() {
        let error = validate_imported_full_state_position(17, 0).unwrap_err();
        assert_eq!(
            error.to_string(),
            "full-state import restored native position 0, expected 17"
        );
    }

    #[test]
    fn import_checkpoint_into_occupied_session_preserves_token_count() {
        let mut session = crate::session::StageSession::detached_with(11, true, true, true);
        let parts = CheckpointParts::fit(CheckpointShape::Recurrent, None, b"state")
            .expect("valid recurrent checkpoint parts");
        let error = session
            .import_checkpoint(&parts, 4, &[1, 2, 3, 4])
            .expect_err("occupied session must reject checkpoint import");
        assert!(
            error.to_string().contains("fresh session"),
            "unexpected error: {error}"
        );
        assert_eq!(session.token_count(), 11);
    }

    #[test]
    fn checkpoint_error_sync_preserves_occupied_position_and_zeroes_on_rollback() {
        let mut token_count = 11;
        sync_token_count_after_checkpoint_error(&mut token_count, Ok(11));
        assert_eq!(token_count, 11);

        sync_token_count_after_checkpoint_error(&mut token_count, Ok(0));
        assert_eq!(token_count, 0);

        token_count = 7;
        sync_token_count_after_checkpoint_error(
            &mut token_count,
            Err(anyhow::anyhow!("unavailable")),
        );
        assert_eq!(token_count, 7);
    }

    #[test]
    fn recurrent_import_error_clears_state_only_on_mismatch_rollback() {
        let mut token_count = 64;
        assert!(!apply_recurrent_import_error(
            skippy::StateErrorKind::Unsupported,
            &mut token_count
        ));
        assert_eq!(token_count, 64);

        assert!(!apply_recurrent_import_error(
            skippy::StateErrorKind::RuntimeError,
            &mut token_count
        ));
        assert_eq!(token_count, 64);

        assert!(apply_recurrent_import_error(
            skippy::StateErrorKind::InvalidArgument,
            &mut token_count
        ));
        assert_eq!(token_count, 0);
    }
}
