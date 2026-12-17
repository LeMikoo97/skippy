//! Exact-state snapshot retention limits, including indivisible payloads.
use super::super::ExactStateByteLimits;

// That retention floor is not allowed to grow without bound. Once the catalog
// crosses this multiple of the soft cap it evicts again, down to the single
// entry that keeps exact prefix reuse alive for the stage. That indivisible
// entry may itself exceed the limit.
const EXACT_STATE_HARD_CAP_MULTIPLE: u64 = 8;

/// Resolves the exact-state byte budget from the stage cache cap.
///
/// `configured_max_bytes` is the attention-derived stage budget, which is used
/// as the soft cap. The hard limit defaults to a multiple of it so the working
/// set stays bounded without inheriting an estimate that structurally
/// When the catalog is the stage's only host-RAM checkpoint tier,
/// `host_ram_floor_bytes` is the budget that tier owns; the derived cap never
/// sits below it, or recurrent and indexer snapshots collapse the catalog to a
/// handful of entries. A stage budget of zero is unbounded and stays so; the
/// floor only lifts a bounded estimate. One indivisible snapshot may remain
/// above the limit. `configured_exact_max_bytes` wins over the legacy
/// environment override when provided; zero means unbounded on either surface.
pub(super) fn exact_state_byte_limits(
    configured_max_bytes: u64,
    configured_exact_max_bytes: Option<u64>,
    override_max_bytes: Option<&str>,
    host_ram_floor_bytes: Option<u64>,
) -> ExactStateByteLimits {
    let explicit = configured_exact_max_bytes
        .or_else(|| override_max_bytes.and_then(|value| value.trim().parse::<u64>().ok()));
    ExactStateByteLimits {
        soft_bytes: configured_max_bytes,
        hard_bytes: explicit.unwrap_or_else(|| {
            if configured_max_bytes == 0 {
                0
            } else {
                configured_max_bytes
                    .saturating_mul(EXACT_STATE_HARD_CAP_MULTIPLE)
                    .max(host_ram_floor_bytes.unwrap_or(0))
            }
        }),
        hard_is_explicit: explicit.is_some(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn limits(soft_bytes: u64, hard_bytes: u64) -> ExactStateByteLimits {
        ExactStateByteLimits {
            soft_bytes,
            hard_bytes,
            hard_is_explicit: false,
        }
    }
    fn explicit(soft_bytes: u64, hard_bytes: u64) -> ExactStateByteLimits {
        ExactStateByteLimits {
            hard_is_explicit: true,
            ..limits(soft_bytes, hard_bytes)
        }
    }
    const GIB: u64 = 1024 * 1024 * 1024;

    #[test]
    fn derived_hard_cap_never_sits_below_the_host_ram_checkpoint_budget() {
        for (max_bytes, host_ram_floor_bytes, hard_bytes) in [
            (1_024, None, 1_024 * EXACT_STATE_HARD_CAP_MULTIPLE),
            (0, None, 0),
            (1_024, Some(GIB), GIB),
            (0, Some(GIB), 0),
            (GIB, Some(GIB), GIB * EXACT_STATE_HARD_CAP_MULTIPLE),
        ] {
            assert_eq!(
                exact_state_byte_limits(max_bytes, None, None, host_ram_floor_bytes),
                limits(max_bytes, hard_bytes),
                "max_bytes={max_bytes} floor={host_ram_floor_bytes:?}"
            );
        }
    }

    #[test]
    fn explicit_budgets_win_over_the_host_ram_floor_and_each_other() {
        for (configured, env, hard_bytes) in [
            (None, Some(" 4096 "), 4_096),
            (None, Some("0"), 0),
            (Some(2_048), Some("4096"), 2_048),
            (Some(0), Some("4096"), 0),
        ] {
            assert_eq!(
                exact_state_byte_limits(1_024, configured, env, Some(GIB)),
                explicit(1_024, hard_bytes),
                "configured={configured:?} env={env:?}"
            );
        }
        // A malformed override must not silently disable the ceiling.
        assert_eq!(
            exact_state_byte_limits(1_024, None, Some("not-a-number"), Some(GIB)),
            limits(1_024, GIB)
        );
    }
}
