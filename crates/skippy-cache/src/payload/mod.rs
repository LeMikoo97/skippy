use std::{borrow::Cow, fmt};

use anyhow::{Result, anyhow};

mod blob_store;
pub(super) mod bytes;

pub use blob_store::{CacheBlobStore, CacheDedupeStats};
pub use bytes::{CacheBytes, CacheBytesReconstructStats};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ExactStatePayloadKind {
    FullState,
    RecurrentOnly,
    KvRecurrent,
}

#[derive(Debug, Clone)]
pub enum ExactStatePayload {
    FullState {
        bytes: CacheBytes,
    },
    RecurrentOnly {
        recurrent: CacheBytes,
    },
    KvRecurrent {
        kv: CacheBytes,
        recurrent: CacheBytes,
        /// First token the KV bytes hold, when they are a suffix of the page
        /// rather than the whole of it. The payload is then the delta of a
        /// record that is chained onto a durable ancestor and is never
        /// admitted to a tier that keys entries by the bytes it stores.
        capture_from: Option<u64>,
    },
}

impl ExactStatePayload {
    pub fn full_state(bytes: Vec<u8>) -> Self {
        Self::FullState {
            bytes: CacheBytes::inline(bytes),
        }
    }

    pub fn recurrent_only(recurrent: Vec<u8>) -> Self {
        Self::RecurrentOnly {
            recurrent: CacheBytes::inline(recurrent),
        }
    }

    pub fn kv_recurrent(kv: Vec<u8>, recurrent: Vec<u8>) -> Self {
        Self::KvRecurrent {
            kv: CacheBytes::inline(kv),
            recurrent: CacheBytes::inline(recurrent),
            capture_from: None,
        }
    }

    /// A kv-recurrent payload whose KV bytes are the tokens from
    /// `from_token` to the end of the page, with the whole recurrent
    /// checkpoint. Only an L3 record chained onto a durable ancestor accepts
    /// it.
    pub fn kv_recurrent_range(from_token: u64, kv: Vec<u8>, recurrent: Vec<u8>) -> Self {
        Self::KvRecurrent {
            kv: CacheBytes::inline(kv),
            recurrent: CacheBytes::inline(recurrent),
            capture_from: Some(from_token),
        }
    }

    /// The first token the KV bytes hold, or `None` when they hold the whole
    /// page.
    pub fn capture_from_token(&self) -> Option<u64> {
        match self {
            Self::KvRecurrent { capture_from, .. } => *capture_from,
            _ => None,
        }
    }

    pub fn kind(&self) -> ExactStatePayloadKind {
        match self {
            Self::FullState { .. } => ExactStatePayloadKind::FullState,
            Self::RecurrentOnly { .. } => ExactStatePayloadKind::RecurrentOnly,
            Self::KvRecurrent { .. } => ExactStatePayloadKind::KvRecurrent,
        }
    }

    pub fn byte_len(&self) -> u64 {
        match self {
            Self::FullState { bytes } => bytes.len(),
            Self::RecurrentOnly { recurrent } => recurrent.len(),
            Self::KvRecurrent { kv, recurrent, .. } => kv.len().saturating_add(recurrent.len()),
        }
    }

    pub fn recurrent_state_bytes(&self) -> Result<Cow<'_, [u8]>> {
        match self {
            Self::RecurrentOnly { recurrent } | Self::KvRecurrent { recurrent, .. } => {
                recurrent.as_cow()
            }
            _ => Err(anyhow!("cache payload has no recurrent component")),
        }
    }

    pub fn recurrent_state_bytes_timed(
        &self,
    ) -> Result<(Cow<'_, [u8]>, CacheBytesReconstructStats)> {
        match self {
            Self::RecurrentOnly { recurrent } | Self::KvRecurrent { recurrent, .. } => {
                recurrent.as_cow_timed()
            }
            _ => Err(anyhow!("cache payload has no recurrent component")),
        }
    }

    pub fn full_state_bytes_timed(&self) -> Result<(Cow<'_, [u8]>, CacheBytesReconstructStats)> {
        match self {
            Self::FullState { bytes } => bytes.as_cow_timed(),
            _ => Err(anyhow!("cache payload is not full-state")),
        }
    }

    pub fn kv_bytes(&self) -> Result<Option<Cow<'_, [u8]>>> {
        match self {
            Self::KvRecurrent { kv, .. } => Ok(Some(kv.as_cow()?)),
            _ => Ok(None),
        }
    }

    pub fn kv_bytes_timed(&self) -> Result<Option<(Cow<'_, [u8]>, CacheBytesReconstructStats)>> {
        match self {
            Self::KvRecurrent { kv, .. } => Ok(Some(kv.as_cow_timed()?)),
            _ => Ok(None),
        }
    }

    pub fn dedupe_into(self, blobs: &mut CacheBlobStore) -> (Self, CacheDedupeStats) {
        match self {
            Self::FullState { bytes } => {
                let (bytes, stats) = blobs.store_bytes(bytes);
                (Self::FullState { bytes }, stats)
            }
            Self::RecurrentOnly { recurrent } => {
                let (recurrent, stats) = blobs.store_bytes(recurrent);
                (Self::RecurrentOnly { recurrent }, stats)
            }
            Self::KvRecurrent {
                kv,
                recurrent,
                capture_from,
            } => {
                let (kv, kv_stats) = blobs.store_bytes(kv);
                let (recurrent, recurrent_stats) = blobs.store_bytes(recurrent);
                (
                    Self::KvRecurrent {
                        kv,
                        recurrent,
                        capture_from,
                    },
                    kv_stats.saturating_add(recurrent_stats),
                )
            }
        }
    }

    pub fn release_from(&self, blobs: &mut CacheBlobStore) -> Result<()> {
        match self {
            Self::FullState { bytes } => blobs.release_bytes(bytes),
            Self::RecurrentOnly { recurrent } => blobs.release_bytes(recurrent),
            Self::KvRecurrent { kv, recurrent, .. } => blobs.release_bytes_batch(&[kv, recurrent]),
        }
    }
}

impl ExactStatePayloadKind {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::FullState => "full-state",
            Self::RecurrentOnly => "recurrent-only",
            Self::KvRecurrent => "kv-recurrent",
        }
    }
}

impl fmt::Display for ExactStatePayloadKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}
