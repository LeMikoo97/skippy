//! Backend greedy token readout for DFlash noise blocks.

use std::cell::Cell;
use std::ptr;

use anyhow::{Result, bail};
use skippy_ffi::llama_draft::LlamaDraftSamplingApi;

use super::types::{DraftContextPtr, RowIndex, SamplerPtr, TokenId};

pub(super) struct BackendReadout {
    api: LlamaDraftSamplingApi,
    ctx: DraftContextPtr,
    samplers: Vec<SamplerPtr>,
    token_rows: Cell<u64>,
    fallback_rows: Cell<u64>,
}

impl BackendReadout {
    pub(super) fn attach(
        api: LlamaDraftSamplingApi,
        ctx: DraftContextPtr,
        lanes: i32,
    ) -> Option<Self> {
        let count = usize::try_from(lanes).ok()?;
        let mut readout = Self {
            api,
            ctx,
            samplers: Vec::with_capacity(count),
            token_rows: Cell::new(0),
            fallback_rows: Cell::new(0),
        };
        unsafe {
            let mut params = (api.chain_default_params)();
            params.no_perf = true;
            for seq in 0..lanes {
                let chain = SamplerPtr::from_raw(api, (api.chain_init)(params))?;
                let greedy = (api.init_greedy)();
                if greedy.is_null() {
                    return None;
                }
                (api.chain_add)(chain.as_ptr(), greedy);
                let chain_ptr = chain.as_ptr();
                readout.samplers.push(chain);
                if !(api.set_sampler)(ctx.as_ptr(), seq, chain_ptr) {
                    return None;
                }
            }
        }
        Some(readout)
    }

    pub(super) fn token(&self, row: RowIndex, n_vocab: usize) -> Result<Option<TokenId>> {
        let token = unsafe { (self.api.get_token)(self.ctx.as_ptr(), row.get()) };
        if token == -1 {
            self.fallback_rows
                .set(self.fallback_rows.get().saturating_add(1));
            return Ok(None);
        }
        if usize::try_from(token)
            .ok()
            .is_none_or(|token| token >= n_vocab)
        {
            bail!(
                "draft backend returned an invalid token for row {}",
                row.get()
            );
        }
        self.token_rows.set(self.token_rows.get().saturating_add(1));
        Ok(Some(TokenId::new(token)))
    }

    pub(super) fn rows(&self) -> (u64, u64) {
        (self.token_rows.get(), self.fallback_rows.get())
    }
}

impl Drop for BackendReadout {
    fn drop(&mut self) {
        for seq in 0..self.samplers.len() {
            unsafe {
                (self.api.set_sampler)(self.ctx.as_ptr(), seq as i32, ptr::null_mut());
            }
        }
        self.samplers.clear();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use skippy_ffi::Opaque;
    use skippy_ffi::llama_draft::LlamaSamplerChainParams;

    struct Context {
        attached: Vec<*mut Opaque>,
        reject: Option<i32>,
        tokens: Vec<i32>,
    }

    struct Chain {
        greedy: *mut u8,
    }

    unsafe extern "C" fn defaults() -> LlamaSamplerChainParams {
        LlamaSamplerChainParams { no_perf: true }
    }

    unsafe extern "C" fn chain_init(_: LlamaSamplerChainParams) -> *mut Opaque {
        Box::into_raw(Box::new(Chain {
            greedy: ptr::null_mut(),
        }))
        .cast()
    }

    unsafe extern "C" fn greedy() -> *mut Opaque {
        Box::into_raw(Box::new(0u8)).cast()
    }

    unsafe extern "C" fn add(chain: *mut Opaque, greedy: *mut Opaque) {
        unsafe { (*chain.cast::<Chain>()).greedy = greedy.cast() };
    }

    unsafe extern "C" fn free(chain: *mut Opaque) {
        let chain = unsafe { Box::from_raw(chain.cast::<Chain>()) };
        if !chain.greedy.is_null() {
            drop(unsafe { Box::from_raw(chain.greedy) });
        }
    }

    unsafe extern "C" fn set(ctx: *mut Opaque, seq: i32, chain: *mut Opaque) -> bool {
        let ctx = unsafe { &mut *ctx.cast::<Context>() };
        if !chain.is_null() && ctx.reject == Some(seq) {
            return false;
        }
        ctx.attached[seq as usize] = chain;
        true
    }

    unsafe extern "C" fn token(ctx: *mut Opaque, row: i32) -> i32 {
        let ctx = unsafe { &*ctx.cast::<Context>() };
        ctx.tokens.get(row as usize).copied().unwrap_or(-1)
    }

    fn api() -> LlamaDraftSamplingApi {
        LlamaDraftSamplingApi {
            chain_default_params: defaults,
            chain_init,
            chain_add: add,
            init_greedy: greedy,
            free,
            set_sampler: set,
            get_token: token,
        }
    }

    #[test]
    fn reads_each_block_row_and_detaches_every_lane() {
        let mut ctx = Context {
            attached: vec![ptr::null_mut(); 2],
            reject: None,
            tokens: vec![5, 8, 9, -1, 10],
        };
        let ctx_ptr = DraftContextPtr::new((&raw mut ctx).cast()).unwrap();
        let readout = BackendReadout::attach(api(), ctx_ptr, 2).unwrap();
        assert!(ctx.attached.iter().all(|p| !p.is_null()));
        assert_eq!(
            readout.token(RowIndex::from_usize(1).unwrap(), 10).unwrap(),
            Some(TokenId::new(8))
        );
        assert_eq!(
            readout.token(RowIndex::from_usize(2).unwrap(), 10).unwrap(),
            Some(TokenId::new(9))
        );
        assert_eq!(
            readout.token(RowIndex::from_usize(3).unwrap(), 10).unwrap(),
            None
        );
        assert!(readout.token(RowIndex::from_usize(4).unwrap(), 10).is_err());
        assert_eq!(readout.rows(), (2, 1));
        drop(readout);
        assert!(ctx.attached.iter().all(|p| p.is_null()));
    }

    #[test]
    fn partial_backend_refusal_detaches_previously_attached_lanes() {
        let mut ctx = Context {
            attached: vec![ptr::null_mut(); 2],
            reject: Some(1),
            tokens: vec![],
        };
        let ctx_ptr = DraftContextPtr::new((&raw mut ctx).cast()).unwrap();
        assert!(BackendReadout::attach(api(), ctx_ptr, 2).is_none());
        assert!(ctx.attached.iter().all(|p| p.is_null()));
    }
}
