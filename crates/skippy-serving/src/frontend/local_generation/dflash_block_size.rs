//! Configuration toggle for adaptive DFlash block sizing.
//!
//! Block cost regression, per-position acceptance tracking, and concurrent
//! width alignment live in [`skippy_scheduler::SpeculativeBlockPolicy`].

/// Whether DFlash block lengths adapt instead of using the configured maximum.
/// On by default: on every machine measured, adaptive matched or beat the best
/// fixed length. `SKIPPY_DFLASH_ADAPTIVE=0` pins blocks at the maximum.
pub(super) fn adaptive_enabled() -> bool {
    adaptive_enabled_by(std::env::var("SKIPPY_DFLASH_ADAPTIVE").ok().as_deref())
}

fn adaptive_enabled_by(setting: Option<&str>) -> bool {
    setting != Some("0")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn adaptive_is_on_unless_turned_off() {
        assert!(adaptive_enabled_by(None));
        assert!(adaptive_enabled_by(Some("1")));
        assert!(!adaptive_enabled_by(Some("0")));
    }
}
