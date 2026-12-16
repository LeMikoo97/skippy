//! Check that Core ML places every costly draft operation on ANE.

use std::path::Path;

use anyhow::Result;

pub(super) use crate::mil_common::PlacementReport as Placement;

pub(super) fn inspect_function(
    compiled: &Path,
    function_name: Option<&str>,
    label: &str,
) -> Result<Placement> {
    crate::mil_common::inspect_function_ane_placement(compiled, function_name, label)
}
