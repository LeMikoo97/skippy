//! RMS normalization used by DFlash graph construction.

use mil_spec::Block;

pub(super) fn rms(
    b: &mut Block,
    x: &str,
    weight: Option<&str>,
    shape: &[i64],
    axis: i32,
    name: &str,
    epsilon_value: f32,
) -> String {
    crate::mil_common::rms_norm(b, x, weight, shape, axis, name, epsilon_value)
}
