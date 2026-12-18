//! Windows thread CPU time (`GetThreadTimes`) and process memory counters
//! (`GetProcessMemoryInfo`).

use std::{ffi::c_void, mem::size_of};

use super::ThreadResourceSnapshot;

#[repr(C)]
#[derive(Default)]
struct FileTime {
    low_date_time: u32,
    high_date_time: u32,
}

#[allow(dead_code)]
#[repr(C)]
#[derive(Default)]
struct ProcessMemoryCounters {
    cb: u32,
    page_fault_count: u32,
    peak_working_set_size: usize,
    working_set_size: usize,
    quota_peak_paged_pool_usage: usize,
    quota_paged_pool_usage: usize,
    quota_peak_non_paged_pool_usage: usize,
    quota_non_paged_pool_usage: usize,
    pagefile_usage: usize,
    peak_pagefile_usage: usize,
}

#[link(name = "kernel32")]
unsafe extern "system" {
    fn GetCurrentThread() -> *mut c_void;
    fn GetCurrentProcess() -> *mut c_void;
    fn GetThreadTimes(
        thread: *mut c_void,
        creation_time: *mut FileTime,
        exit_time: *mut FileTime,
        kernel_time: *mut FileTime,
        user_time: *mut FileTime,
    ) -> i32;
}

#[link(name = "psapi")]
unsafe extern "system" {
    fn GetProcessMemoryInfo(
        process: *mut c_void,
        counters: *mut ProcessMemoryCounters,
        cb: u32,
    ) -> i32;
}

pub(super) fn capture() -> Option<ThreadResourceSnapshot> {
    let mut creation = FileTime::default();
    let mut exit = FileTime::default();
    let mut kernel = FileTime::default();
    let mut user = FileTime::default();
    // SAFETY: outputs point to stack `FileTime` structs for the current thread handle.
    let got_times = unsafe {
        GetThreadTimes(
            GetCurrentThread(),
            &mut creation,
            &mut exit,
            &mut kernel,
            &mut user,
        )
    } != 0;

    let mut mem = ProcessMemoryCounters {
        cb: size_of::<ProcessMemoryCounters>() as u32,
        ..ProcessMemoryCounters::default()
    };
    // SAFETY: `mem.cb` matches the size of `ProcessMemoryCounters`.
    let got_mem = unsafe { GetProcessMemoryInfo(GetCurrentProcess(), &mut mem, mem.cb) } != 0;

    if !got_times && !got_mem {
        return None;
    }

    Some(ThreadResourceSnapshot {
        user_ns: if got_times { filetime_to_ns(user) } else { 0 },
        system_ns: if got_times { filetime_to_ns(kernel) } else { 0 },
        minor_faults: if got_mem {
            u64::from(mem.page_fault_count)
        } else {
            0
        },
        resident_bytes: if got_mem {
            mem.working_set_size as u64
        } else {
            0
        },
        footprint_bytes: if got_mem {
            mem.pagefile_usage as u64
        } else {
            0
        },
        ..ThreadResourceSnapshot::default()
    })
}

fn filetime_to_ns(ft: FileTime) -> u64 {
    let ticks_100ns = (u64::from(ft.high_date_time) << 32) | u64::from(ft.low_date_time);
    ticks_100ns.saturating_mul(100)
}
