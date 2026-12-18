//! macOS resource snapshots via `getrusage(RUSAGE_SELF)` and
//! `proc_pid_rusage(RUSAGE_INFO_V2)`.

use std::mem::MaybeUninit;

use super::{ThreadResourceSnapshot, capture_rusage};

pub(super) fn capture() -> Option<ThreadResourceSnapshot> {
    let mut snapshot = capture_rusage(libc::RUSAGE_SELF)?;
    let mut info = MaybeUninit::<libc::rusage_info_v2>::zeroed();
    // SAFETY: `proc_pid_rusage` writes `rusage_info_v2` when `RUSAGE_INFO_V2` succeeds.
    let status = unsafe {
        libc::proc_pid_rusage(
            libc::getpid(),
            libc::RUSAGE_INFO_V2,
            info.as_mut_ptr().cast(),
        )
    };
    if status == 0 {
        // SAFETY: initialized by `proc_pid_rusage` above.
        let info = unsafe { info.assume_init() };
        snapshot.resident_bytes = info.ri_resident_size;
        snapshot.footprint_bytes = info.ri_phys_footprint;
        snapshot.pageins = info.ri_pageins;
        snapshot.disk_read_bytes = info.ri_diskio_bytesread;
    }
    Some(snapshot)
}
