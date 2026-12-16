//! Check that Core ML places every costly draft operation on ANE.

use std::path::Path;

use anyhow::Result;

pub(super) use crate::mil_common::PlacementReport as Placement;

pub(super) fn inspect(compiled: &Path) -> Result<Placement> {
    crate::mil_common::inspect_ane_placement(compiled, "draft")
}
