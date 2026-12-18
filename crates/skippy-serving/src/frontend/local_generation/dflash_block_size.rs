//! Configuration toggle for adaptive DFlash block sizing.
//!
//! Block cost regression, per-position acceptance tracking, and concurrent
//! width alignment live in [`skippy_scheduler::SpeculativeBlockPolicy`].

pub(super) use skippy_protocol::AdaptiveBlockMode;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn adaptive_is_on_unless_turned_off() {
        assert_eq!(
            AdaptiveBlockMode::from_env_value(None),
            AdaptiveBlockMode::Adaptive
        );
        assert_eq!(
            AdaptiveBlockMode::from_env_value(Some("1")),
            AdaptiveBlockMode::Adaptive
        );
        assert_eq!(
            AdaptiveBlockMode::from_env_value(Some("0")),
            AdaptiveBlockMode::FixedMax
        );
    }
}
