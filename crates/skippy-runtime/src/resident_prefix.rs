//! Export cache-owned prefixes only at explicit cold/offload boundaries.
use crate::native_timing::timed;
use crate::{KvPageComponentRole, RuntimeKvPage, RuntimeKvPageDesc, session::StageSession};
use anyhow::{Result, ensure};
use std::ops::Range;

impl StageSession {
    pub fn resident_kv_page_desc(
        &mut self,
        sequence: i32,
        layers: (i32, i32),
        tokens: u64,
    ) -> Result<RuntimeKvPageDesc> {
        self.resident_kv_range_desc(sequence, layers, 0..tokens)
    }

    pub fn resident_kv_range_desc(
        &mut self,
        sequence: i32,
        layers: (i32, i32),
        tokens: Range<u64>,
    ) -> Result<RuntimeKvPageDesc> {
        let count = tokens
            .end
            .checked_sub(tokens.start)
            .ok_or_else(|| anyhow::anyhow!("resident KV token range is reversed"))?;
        let (ctx, _) = self.borrowed_llama_context()?;
        let query = skippy::KvPageQuery {
            layer_start: layers.0,
            layer_end: layers.1,
            token_start: tokens.start,
            token_count: count,
        };
        let model = self.resident_prefix_model()?;
        let mut cache = model.lock_resident_prefixes()?;
        let desc = timed(
            "ResidentPrefixCache::export_resident_kv_page_layout",
            || unsafe { cache.export_resident_kv_page_layout(ctx.cast(), sequence, query) },
        )?;
        Ok(desc.into())
    }

    pub fn export_resident_kv_page(
        &mut self,
        sequence: i32,
        layers: (i32, i32),
        tokens: u64,
        bytes: usize,
    ) -> Result<RuntimeKvPage> {
        self.export_resident_kv_range(sequence, layers, 0..tokens, bytes)
    }

    pub fn export_resident_kv_range(
        &mut self,
        sequence: i32,
        layers: (i32, i32),
        tokens: Range<u64>,
        bytes: usize,
    ) -> Result<RuntimeKvPage> {
        self.export_resident_attention_range(sequence, layers, tokens, bytes, None)
    }

    /// Export a saved token range either from the whole native page or from
    /// one explicitly selected sliding-window component.
    pub fn export_resident_attention_range(
        &mut self,
        sequence: i32,
        layers: (i32, i32),
        tokens: Range<u64>,
        bytes: usize,
        component: Option<KvPageComponentRole>,
    ) -> Result<RuntimeKvPage> {
        let count = tokens
            .end
            .checked_sub(tokens.start)
            .ok_or_else(|| anyhow::anyhow!("resident KV token range is reversed"))?;
        let (ctx, _) = self.borrowed_llama_context()?;
        let query = skippy::KvPageQuery {
            layer_start: layers.0,
            layer_end: layers.1,
            token_start: tokens.start,
            token_count: count,
        };
        let mut payload = vec![0; bytes];
        let model = self.resident_prefix_model()?;
        let mut cache = model.lock_resident_prefixes()?;
        let (desc, written) = match component {
            None => timed(
                "ResidentPrefixCache::export_resident_kv_page_into",
                || unsafe {
                    cache.export_resident_kv_page_into(ctx.cast(), sequence, query, &mut payload)
                },
            )?,
            Some(role) => {
                let role_id = match role {
                    KvPageComponentRole::Base => skippy::KV_PAGE_COMPONENT_BASE,
                    KvPageComponentRole::Swa => skippy::KV_PAGE_COMPONENT_SWA,
                };
                timed(
                    "ResidentPrefixCache::export_resident_kv_page_component_into",
                    || unsafe {
                        cache.export_resident_kv_page_component_into(
                            ctx.cast(),
                            sequence,
                            role_id,
                            query,
                            &mut payload,
                        )
                    },
                )?
            }
        };
        ensure!(
            written <= payload.len(),
            "resident KV export exceeded reserved bytes"
        );
        payload.truncate(written);
        Ok(RuntimeKvPage {
            desc: desc.into(),
            payload,
        })
    }

    pub fn resident_recurrent_state_bytes(&mut self, sequence: i32) -> Result<usize> {
        let (ctx, _) = self.borrowed_llama_context()?;
        let model = self.resident_prefix_model()?;
        let cache = model.lock_resident_prefixes()?;
        timed(
            "ResidentPrefixCache::resident_recurrent_state_size",
            || unsafe { cache.resident_recurrent_state_size(ctx.cast(), sequence) },
        )
        .map_err(anyhow::Error::from)
    }

    pub fn copy_resident_recurrent_range(
        &mut self,
        sequence: i32,
        offset: usize,
        output: &mut [u8],
    ) -> Result<()> {
        let (ctx, _) = self.borrowed_llama_context()?;
        let model = self.resident_prefix_model()?;
        let mut cache = model.lock_resident_prefixes()?;
        timed(
            "ResidentPrefixCache::copy_resident_recurrent_range",
            || unsafe { cache.copy_resident_recurrent_range(ctx.cast(), sequence, offset, output) },
        )
        .map_err(anyhow::Error::from)
    }

    pub fn export_resident_recurrent_state(
        &mut self,
        sequence: i32,
        bytes: usize,
    ) -> Result<Vec<u8>> {
        let (ctx, _) = self.borrowed_llama_context()?;
        let mut payload = vec![0; bytes];
        let model = self.resident_prefix_model()?;
        let mut cache = model.lock_resident_prefixes()?;
        let written = timed(
            "ResidentPrefixCache::export_resident_recurrent_state_into",
            || unsafe {
                cache.export_resident_recurrent_state_into(ctx.cast(), sequence, &mut payload)
            },
        )?;
        ensure!(
            written <= payload.len(),
            "resident recurrent export exceeded reserved bytes"
        );
        payload.truncate(written);
        Ok(payload)
    }
}
