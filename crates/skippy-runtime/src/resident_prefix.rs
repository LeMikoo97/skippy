//! Export cache-owned prefixes only at explicit cold/offload boundaries.
use crate::native_timing::timed;
use crate::{RuntimeKvPage, RuntimeKvPageDesc, session::StageSession};
use anyhow::{Result, ensure};

impl StageSession {
    pub fn resident_kv_page_desc(
        &mut self,
        sequence: i32,
        layers: (i32, i32),
        tokens: u64,
    ) -> Result<RuntimeKvPageDesc> {
        let (ctx, _) = self.borrowed_llama_context()?;
        let query = skippy::KvPageQuery {
            layer_start: layers.0,
            layer_end: layers.1,
            token_start: 0,
            token_count: tokens,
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
        let (ctx, _) = self.borrowed_llama_context()?;
        let query = skippy::KvPageQuery {
            layer_start: layers.0,
            layer_end: layers.1,
            token_start: 0,
            token_count: tokens,
        };
        let mut payload = vec![0; bytes];
        let model = self.resident_prefix_model()?;
        let mut cache = model.lock_resident_prefixes()?;
        let (desc, written) = timed(
            "ResidentPrefixCache::export_resident_kv_page_into",
            || unsafe {
                cache.export_resident_kv_page_into(ctx.cast(), sequence, query, &mut payload)
            },
        )?;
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
