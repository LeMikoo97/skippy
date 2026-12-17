//! Target verification shared across independent speculative lanes.

use std::collections::BTreeSet;
use std::num::NonZeroUsize;
use std::ptr;

use anyhow::{Context, Result, bail, ensure};
use skippy_ffi::bindings::skippy::skippy_verify_request;

use crate::dflash::VerifyIngestEntry;
use crate::native_timing::native_call;
use crate::{SamplingConfig, StageSession, error::ensure_ok};

/// Non-zero verification window width shared by every lane in a batch.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct VerifyWidth(NonZeroUsize);

impl VerifyWidth {
    pub fn new(width: usize) -> Option<Self> {
        NonZeroUsize::new(width).map(Self)
    }

    pub const fn get(self) -> usize {
        self.0.get()
    }
}

/// Validated multi-lane verification batch geometry.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct VerifyBatchPlan {
    width: VerifyWidth,
    lanes: usize,
}

impl VerifyBatchPlan {
    pub fn validate(
        widths: impl IntoIterator<Item = usize>,
        session_ptrs: impl IntoIterator<Item = usize>,
    ) -> Result<Self> {
        let mut expected: Option<VerifyWidth> = None;
        let mut lanes = 0usize;
        for width in widths {
            let width =
                VerifyWidth::new(width).context("verification windows must not be empty")?;
            match expected {
                None => expected = Some(width),
                Some(first) if first == width => {}
                Some(_) => bail!("verification windows must have equal length"),
            }
            lanes += 1;
        }
        let width = expected.context("verification batch must not be empty")?;
        width
            .get()
            .checked_mul(lanes)
            .context("verification batch row count overflow")?;
        let mut seen = BTreeSet::new();
        for ptr in session_ptrs {
            if ptr != 0 && !seen.insert(ptr) {
                bail!("verification batch cannot repeat a session");
            }
        }
        Ok(Self { width, lanes })
    }

    pub const fn width(self) -> VerifyWidth {
        self.width
    }

    pub const fn lanes(self) -> usize {
        self.lanes
    }

    pub const fn total_rows(self) -> usize {
        self.width.get() * self.lanes
    }
}

/// One equal-length window on a distinct session of a complete terminal model.
pub struct VerifyBatchRequest<'a> {
    pub session: &'a mut StageSession,
    pub token_ids: &'a [i32],
    pub sampling: Option<&'a SamplingConfig>,
}

impl StageSession {
    /// Actual native capacity after backend allocation and batch clamping.
    /// The upstream context metadata functions share the optional draft API
    /// table; absent exports keep scheduler verification on its serial path.
    pub fn verification_batch_capacity(&self) -> Option<usize> {
        let api = skippy_ffi::llama_draft::llama_draft_api()?;
        let context = unsafe { skippy_ffi::skippy_session_llama_context(self.raw) }
            .cast::<skippy_ffi::Opaque>();
        if context.is_null() {
            return None;
        }
        let capacity = unsafe { (api.n_ubatch)(context).min((api.n_batch)(context)) };
        usize::try_from(capacity)
            .ok()
            .filter(|capacity| *capacity > 0)
    }

    /// Shares one target forward across compatible speculative windows.
    /// Each result stops at that lane's first rejection. The caller must trim
    /// or retire each window, as with single-session sampled verification.
    /// Only accepted rows (`counts[i]`) are ingested into DFlash in a single
    /// batched draft forward.
    pub fn verify_batch_sampled(requests: &mut [VerifyBatchRequest<'_>]) -> Result<Vec<Vec<i32>>> {
        if requests.is_empty() {
            return Ok(Vec::new());
        }
        let plan = VerifyBatchPlan::validate(
            requests.iter().map(|r| r.token_ids.len()),
            requests.iter().map(|r| r.session.raw as usize),
        )?;
        let width = plan.width().get();
        let bases: Vec<u64> = requests
            .iter()
            .map(|request| {
                ensure!(
                    request.session.terminal_stage,
                    "shared verification requires terminal sessions"
                );
                let base = request.session.token_count;
                base.checked_add(width as u64)
                    .context("session position overflow")?;
                Ok(base)
            })
            .collect::<Result<Vec<_>>>()?;
        let sampling = requests
            .iter()
            .map(|request| request.sampling.map(SamplingConfig::as_raw).transpose())
            .collect::<Result<Vec<_>>>()?;
        let mut outputs = vec![vec![0; width]; requests.len()];
        let mut counts = vec![0; requests.len()];
        let raw: Vec<_> = requests
            .iter()
            .zip(&sampling)
            .zip(outputs.iter_mut().zip(&mut counts))
            .map(
                |((request, sampling), (output, count))| skippy_verify_request {
                    session: request.session.raw,
                    token_ids: request.token_ids.as_ptr(),
                    token_count: width,
                    sampling: sampling.as_ref().map_or(ptr::null(), ptr::from_ref),
                    output_tokens: output.as_mut_ptr(),
                    output_capacity: output.len(),
                    out_token_count: count,
                },
            )
            .collect();
        let mut error = ptr::null_mut();
        let status = unsafe {
            native_call!(skippy_verify_batch_sampled(
                raw.as_ptr(),
                raw.len(),
                &mut error
            ))
        };
        ensure_ok(status, error)?;
        let mut ingest_entries = Vec::with_capacity(requests.len());
        for (index, request) in requests.iter_mut().enumerate() {
            let accepted = counts[index];
            ensure!(
                accepted > 0 && accepted <= width,
                "invalid native verification output count"
            );
            request.session.token_count = bases[index] + width as u64;
            outputs[index].truncate(accepted);
            ingest_entries.push(VerifyIngestEntry {
                session: &mut *request.session,
                base: bases[index],
                first_row: index * width,
                accepted_rows: accepted,
            });
        }
        StageSession::dflash_after_verify_batch(&mut ingest_entries);
        Ok(outputs)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn verify_batch_plan_checks_total_rows() {
        let width = 1usize << (usize::BITS - 1);
        assert!(VerifyBatchPlan::validate([width; 2], [1, 2]).is_err());
        assert_eq!(
            VerifyBatchPlan::validate([4; 2], [1, 2])
                .unwrap()
                .total_rows(),
            8
        );
    }

    #[test]
    fn verify_batch_plan_rejects_empty_zero_mismatched_and_duplicate_sessions() {
        assert!(VerifyBatchPlan::validate([], []).is_err());
        assert!(VerifyBatchPlan::validate([0], [1]).is_err());
        assert!(VerifyBatchPlan::validate([4, 3], [1, 2]).is_err());
        assert!(VerifyBatchPlan::validate([4, 4], [7, 7]).is_err());
        let plan = VerifyBatchPlan::validate([5, 5, 5], [1, 2, 3]).unwrap();
        assert_eq!(plan.width().get(), 5);
        assert_eq!(plan.lanes(), 3);
        assert_eq!(plan.total_rows(), 15);
    }
}
