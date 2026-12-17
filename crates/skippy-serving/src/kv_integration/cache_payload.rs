//! Select a complete representation from the loaded runtime's graph admission.
use skippy_runtime::MemoryCacheCapabilities;

use super::StagePrefixCachePayload;

pub(super) fn effective_cache_payload(
    admitted: MemoryCacheCapabilities,
) -> Option<StagePrefixCachePayload> {
    if admitted.resident {
        Some(StagePrefixCachePayload::ResidentKv)
    } else if admitted.kv_recurrent {
        Some(StagePrefixCachePayload::KvRecurrent)
    } else if admitted.full_state {
        Some(StagePrefixCachePayload::FullState)
    } else {
        None
    }
}

/// Resident prefixes materialize complete components only at cold offload boundaries.
///
/// A page holds the attention cells alone, so a stage that keeps further cell tiers, such as
/// an indexer key cache, has no complete page: its durable tier stores whole state instead.
pub(super) fn durable_cache_payload(
    admitted: MemoryCacheCapabilities,
) -> Option<StagePrefixCachePayload> {
    if !admitted.resident {
        return effective_cache_payload(admitted);
    }
    if admitted.kv_recurrent {
        Some(StagePrefixCachePayload::KvRecurrent)
    } else if admitted.full_state {
        Some(StagePrefixCachePayload::FullState)
    } else {
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_admitted_complete_representations_are_selected() {
        use StagePrefixCachePayload::{FullState, KvRecurrent, ResidentKv};
        for (resident, kv_recurrent, full_state, in_process, durable) in [
            (true, true, true, Some(ResidentKv), Some(KvRecurrent)),
            (true, true, false, Some(ResidentKv), Some(KvRecurrent)),
            // a stage whose page leaves out cell tiers stays resident in VRAM and durable as whole state
            (true, false, true, Some(ResidentKv), Some(FullState)),
            (true, false, false, Some(ResidentKv), None),
            (false, true, true, Some(KvRecurrent), Some(KvRecurrent)),
            (false, true, false, Some(KvRecurrent), Some(KvRecurrent)),
            (false, false, true, Some(FullState), Some(FullState)),
            (false, false, false, None, None),
        ] {
            let admitted = MemoryCacheCapabilities {
                resident_attention: resident,
                resident_checkpoint: false,
                resident,
                kv_recurrent,
                full_state,
            };
            assert_eq!(effective_cache_payload(admitted), in_process);
            assert_eq!(durable_cache_payload(admitted), durable);
        }
    }
}
