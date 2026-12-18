//! Fallback resource counter implementation for unsupported platforms.

use super::ThreadResourceSnapshot;

pub(super) fn capture() -> Option<ThreadResourceSnapshot> {
    None
}
