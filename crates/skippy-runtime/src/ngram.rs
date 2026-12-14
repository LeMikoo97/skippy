use anyhow::{Context, Result, bail};

use crate::native_timing::timed;

/// llama.cpp's stateful N-gram cache supports match windows up to four tokens.
/// The proposal length remains independently configurable.
pub const NGRAM_CACHE_MAX_NGRAM: usize = skippy::NGRAM_CACHE_MAX_NGRAM;

/// Stateful adapter for the pure C++23 cache-based N-gram proposer (`skippy::NgramCache`).
///
/// Callers must feed only target-committed history through [`Self::reset`] or
/// [`Self::append`]. `draft_after` may include provisional tokens, but native
/// state is not mutated while producing that candidate.
pub struct Cache {
    inner: skippy::NgramCache,
}

impl Cache {
    pub fn new(ngram_min: usize, ngram_max: usize) -> Result<Self> {
        if ngram_min == 0 || ngram_min > ngram_max {
            bail!("cache N-gram proposer requires 0 < ngram_min <= ngram_max");
        }
        if ngram_max > NGRAM_CACHE_MAX_NGRAM {
            bail!(
                "cache N-gram proposer ngram_max {ngram_max} exceeds llama.cpp limit {NGRAM_CACHE_MAX_NGRAM}"
            );
        }
        let inner = timed("skippy::ngram_cache_create", || {
            skippy::NgramCache::new(ngram_min, ngram_max)
        })?;
        Ok(Self { inner })
    }

    pub fn reset(&mut self, history: &[i32]) -> Result<()> {
        timed("skippy::ngram_cache_reset", || self.inner.reset(history)).map_err(Into::into)
    }

    pub fn append(&mut self, committed_tokens: &[i32]) -> Result<()> {
        if committed_tokens.is_empty() {
            return Ok(());
        }
        timed("skippy::ngram_cache_append", || {
            self.inner.append(committed_tokens)
        })
        .map_err(Into::into)
    }

    pub fn draft_after(
        &mut self,
        continuation_prefix: &[i32],
        max_draft_tokens: usize,
    ) -> Result<Vec<i32>> {
        if max_draft_tokens == 0 {
            return Ok(Vec::new());
        }
        let max_draft_tokens = usize::from(
            u16::try_from(max_draft_tokens).context("cache N-gram draft limit exceeds limit")?,
        );
        let output_tokens = timed("skippy::ngram_cache_draft", || {
            self.inner
                .draft_after(continuation_prefix, max_draft_tokens)
        })?;
        if output_tokens.len() > max_draft_tokens {
            bail!("cache N-gram proposer exceeded its requested draft limit");
        }
        Ok(output_tokens)
    }
}

#[cfg(test)]
mod tests {
    use super::{Cache, NGRAM_CACHE_MAX_NGRAM};

    #[test]
    fn cache_drafts_from_committed_history_and_never_mutates_for_a_prefix() {
        crate::test_support::require_native_runtime();
        let mut cache = Cache::new(2, 2).unwrap();
        cache.reset(&[1, 2, 3, 1, 2, 3, 1, 2]).unwrap();

        assert_eq!(cache.draft_after(&[], 2).unwrap(), vec![3, 1]);
        assert_eq!(cache.draft_after(&[9], 2).unwrap(), Vec::<i32>::new());
        assert_eq!(cache.draft_after(&[], 2).unwrap(), vec![3, 1]);
    }

    #[test]
    fn cache_append_extends_the_committed_history() {
        crate::test_support::require_native_runtime();
        let mut cache = Cache::new(2, 2).unwrap();
        cache.reset(&[1, 9, 7, 1, 9, 7, 1]).unwrap();

        assert_eq!(cache.draft_after(&[9], 1).unwrap(), vec![7]);
        cache.append(&[9, 7, 1]).unwrap();
        assert_eq!(cache.draft_after(&[9], 1).unwrap(), vec![7]);
    }

    #[test]
    fn cache_rejects_match_windows_above_the_llama_limit() {
        let error = match Cache::new(2, NGRAM_CACHE_MAX_NGRAM + 1) {
            Ok(_) => panic!("must reject max > 4"),
            Err(error) => error,
        };

        assert!(error.to_string().contains("exceeds llama.cpp limit 4"));
    }
}
