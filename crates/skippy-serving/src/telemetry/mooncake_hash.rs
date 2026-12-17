//! Privacy-preserving prefix block hashing for Mooncake trace export.
//!
//! Each prompt is chunked into fixed-size token blocks (default 512, matching
//! Mooncake FAST'25 and NVIDIA AIPerf) including the trailing partial block so
//! `len(hash_ids) == ceil(input_length / block_size)`. Blocks are prefix-chained
//! with keyed BLAKE3 under a per-process random 32-byte key and then remapped
//! to dense 0-based integers by [`HashIdTable`], so shared prompt prefixes map
//! to identical leading `hash_ids` without leaking prompt text or allowing
//! offline dictionary attacks against system prompts.

use std::{ffi::OsStr, num::NonZeroUsize};

use ahash::AHashMap;

/// Mooncake FAST'25 and AIPerf `mooncake_trace` default block size in tokens.
pub(crate) const DEFAULT_BLOCK_SIZE: usize = 512;

/// Non-zero token block size for prefix hashing.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) struct BlockSize(NonZeroUsize);

impl BlockSize {
    pub(crate) const DEFAULT: Self = Self(NonZeroUsize::new(DEFAULT_BLOCK_SIZE).unwrap());

    pub(crate) fn new(tokens: usize) -> Option<Self> {
        NonZeroUsize::new(tokens).map(Self)
    }

    pub(crate) fn get(self) -> usize {
        self.0.get()
    }

    /// Parse a positive integer block size from an optional environment value.
    /// Empty or unset values resolve to [`Self::DEFAULT`].
    pub(crate) fn parse_env(value: Option<&OsStr>) -> Result<Self, String> {
        let Some(raw) = value.filter(|v| !v.is_empty()) else {
            return Ok(Self::DEFAULT);
        };
        let text = raw
            .to_str()
            .ok_or_else(|| format!("non-UTF-8 block size {:?}", raw))?;
        let parsed = text
            .trim()
            .parse::<usize>()
            .map_err(|_| format!("invalid block size {text:?}; expected a positive integer"))?;
        Self::new(parsed).ok_or_else(|| format!("block size must be >= 1, got {parsed}"))
    }
}

/// 128-bit prefix-chained block digest before dense integer remapping.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub(crate) struct PrefixBlockDigest([u8; 16]);

/// Keyed BLAKE3 prefix-block hasher shared across requests in one process.
#[derive(Clone)]
pub(crate) struct PrefixBlockHasher {
    key: [u8; 32],
    block_size: BlockSize,
}

impl PrefixBlockHasher {
    pub(crate) fn new(key: [u8; 32], block_size: BlockSize) -> Self {
        Self { key, block_size }
    }

    pub(crate) fn random(block_size: BlockSize) -> Self {
        let mut key = [0u8; 32];
        rand::Rng::fill_bytes(&mut rand::rng(), &mut key);
        Self::new(key, block_size)
    }

    /// Hash `tokens` into `ceil(tokens.len() / block_size)` prefix-chained
    /// digests. Empty input produces an empty vector.
    pub(crate) fn hash_tokens(&self, tokens: &[i32]) -> Vec<PrefixBlockDigest> {
        let step = self.block_size.get();
        let mut out = Vec::with_capacity(tokens.len().div_ceil(step));
        let mut chain = [0u8; 32];
        for (block_index, chunk) in tokens.chunks(step).enumerate() {
            let mut hasher = blake3::Hasher::new_keyed(&self.key);
            hasher.update(&chain);
            hasher.update(&(block_index as u64).to_le_bytes());
            hasher.update(&(chunk.len() as u64).to_le_bytes());
            for &token in chunk {
                hasher.update(&token.to_le_bytes());
            }
            let full = *hasher.finalize().as_bytes();
            chain = full;
            let mut truncated = [0u8; 16];
            truncated.copy_from_slice(&full[..16]);
            out.push(PrefixBlockDigest(truncated));
        }
        out
    }
}

/// Maps prefix-chained block digests to dense 0-based Mooncake `hash_ids`.
#[derive(Default)]
pub(crate) struct HashIdTable {
    ids: AHashMap<PrefixBlockDigest, u64>,
}

impl HashIdTable {
    pub(crate) fn map(&mut self, digests: &[PrefixBlockDigest]) -> Vec<u64> {
        digests
            .iter()
            .map(|&digest| {
                let next = self.ids.len() as u64;
                *self.ids.entry(digest).or_insert(next)
            })
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn shared_prefixes_match_and_diverging_suffixes_chain() {
        let hasher = PrefixBlockHasher::new([7u8; 32], BlockSize::new(4).unwrap());
        let a = [1, 2, 3, 4, 10, 11, 12, 13, 99, 100];
        let b = [1, 2, 3, 4, 20, 21, 22, 23, 99, 100];

        let ha = hasher.hash_tokens(&a);
        let hb = hasher.hash_tokens(&b);
        assert_eq!(ha.len(), 3);
        assert_eq!(hb.len(), 3);
        assert_eq!(ha[0], hb[0], "shared first block must match");
        assert_ne!(ha[1], hb[1], "diverging second block must differ");
        assert_ne!(
            ha[2], hb[2],
            "identical trailing tokens after a diverged prefix must still differ"
        );

        let mut table = HashIdTable::default();
        assert_eq!(table.map(&ha), vec![0, 1, 2]);
        assert_eq!(table.map(&hb), vec![0, 3, 4]);
    }

    #[test]
    fn partial_final_block_satisfies_aiperf_capacity_invariant() {
        let block_size = BlockSize::new(512).unwrap();
        let hasher = PrefixBlockHasher::new([1u8; 32], block_size);
        for len in [0usize, 1, 511, 512, 513, 1024, 1025] {
            let tokens: Vec<i32> = (0..len as i32).collect();
            let digests = hasher.hash_tokens(&tokens);
            assert_eq!(digests.len(), len.div_ceil(block_size.get()), "len={len}");
            assert!(
                digests.len() * block_size.get() >= len,
                "len={len} must satisfy len(hash_ids) * block_size >= input_length"
            );
        }
    }

    #[test]
    fn different_keys_isolate_block_digests() {
        let tokens = [10, 20, 30, 40, 50];
        let h1 = PrefixBlockHasher::new([1u8; 32], BlockSize::new(4).unwrap());
        let h2 = PrefixBlockHasher::new([2u8; 32], BlockSize::new(4).unwrap());
        assert_ne!(h1.hash_tokens(&tokens), h2.hash_tokens(&tokens));
    }

    #[test]
    fn block_size_env_parsing_accepts_default_and_rejects_zero() {
        assert_eq!(BlockSize::parse_env(None).unwrap(), BlockSize::DEFAULT);
        assert_eq!(
            BlockSize::parse_env(Some(OsStr::new(""))).unwrap(),
            BlockSize::DEFAULT
        );
        assert_eq!(
            BlockSize::parse_env(Some(OsStr::new("128"))).unwrap().get(),
            128
        );
        assert!(BlockSize::parse_env(Some(OsStr::new("0"))).is_err());
        assert!(BlockSize::parse_env(Some(OsStr::new("abc"))).is_err());
    }
}
