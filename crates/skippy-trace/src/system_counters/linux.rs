//! Linux thread resource snapshots via `getrusage(RUSAGE_THREAD)` and `/proc/self/statm`.

use std::{fs::File, io::Read, sync::OnceLock};

use super::{ThreadResourceSnapshot, capture_rusage};

static PAGE_BYTES: OnceLock<u64> = OnceLock::new();

pub(super) fn capture() -> Option<ThreadResourceSnapshot> {
    let mut snapshot = capture_rusage(libc::RUSAGE_THREAD)?;
    let resident_bytes = read_resident_bytes();
    snapshot.resident_bytes = resident_bytes;
    snapshot.footprint_bytes = resident_bytes;
    snapshot.pageins = snapshot.major_faults;
    Some(snapshot)
}

fn page_bytes() -> u64 {
    *PAGE_BYTES.get_or_init(|| {
        // SAFETY: `sysconf(_SC_PAGESIZE)` takes no pointers.
        let size = unsafe { libc::sysconf(libc::_SC_PAGESIZE) };
        u64::try_from(size).ok().filter(|&n| n > 0).unwrap_or(4096)
    })
}

fn read_resident_bytes() -> u64 {
    let Ok(mut file) = File::open("/proc/self/statm") else {
        return 0;
    };
    let mut buf = [0_u8; 128];
    let Ok(read) = file.read(&mut buf) else {
        return 0;
    };
    let Ok(statm) = std::str::from_utf8(&buf[..read]) else {
        return 0;
    };
    statm
        .split_whitespace()
        .nth(1)
        .and_then(|pages| pages.parse::<u64>().ok())
        .map_or(0, |pages| pages.saturating_mul(page_bytes()))
}
