"""Wait for a Spark to be ready before judging a candidate on it.

A Spark shares one unified memory pool between the CPU and the GPU. A job
that starts while the previous job's processes are still exiting, or while
another tenant holds the GPU, can fail CUDA initialisation before the
candidate has run at all. That failure belongs to the lab, not the candidate.

Leftover page cache and fragmented memory also slow a large model by 7-12%
on an otherwise identical Spark (measured 2026-12-04 with Qwen3.8-Flash-Next:
29.5-33.2 tok/s as found, 32.6-33.3 after a reset). Qualification drops the
page cache and compacts after staging the model, before initializing CUDA.

Native execution exits with HOST_UNAVAILABLE_EXIT when the host never becomes
ready, so the controller records the leg as an infrastructure outcome and
retries it instead of reporting a regression.
"""

import re
import subprocess
import sys
import time
from pathlib import Path

# EX_TEMPFAIL: the host was unavailable; the same work may succeed later.
HOST_UNAVAILABLE_EXIT = 75
READY_BUDGET = 300
POLL = 5
# CUDA context creation failing for lack of memory happens before any model
# allocation, so a candidate cannot cause it.
CUDA_INIT_OOM = re.compile(
    r"CUDA error: out of memory(?:[ \t]*\r?\n[ \t]*current device: \d+, in function "
    r"| \(device \d+; )ggml_cuda_init at "
)


class HostUnavailable(RuntimeError):
    """The Spark was not ready for qualification; the candidate is unjudged."""


def available_memory():
    for line in Path("/proc/meminfo").read_text().splitlines():
        if line.startswith("MemAvailable:"):
            return int(line.split()[1]) * 1024
    raise ValueError("MemAvailable missing")


def gpu_processes():
    """PIDs of compute processes on the GPU, or None when nvidia-smi cannot say."""
    try:
        output = subprocess.run(
            ["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader"],
            stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=20, check=True).stdout
    except (OSError, subprocess.SubprocessError):
        return None
    return [line.strip() for line in output.splitlines() if line.strip().isdigit()]


def memory_state():
    """Free memory, page cache and free high-order blocks, for the job log."""
    fields = {}
    for line in Path("/proc/meminfo").read_text().splitlines():
        name, _, value = line.partition(":")
        if name in ("MemFree", "MemAvailable", "Cached"):
            fields[name] = int(value.split()[0]) // (1024 * 1024)
    blocks = ""
    try:
        for line in Path("/proc/buddyinfo").read_text().splitlines():
            if "Normal" in line:
                blocks = " ".join(line.split()[4:])
    except OSError:
        pass
    return (f"free {fields.get('MemFree', '?')} GiB, available {fields.get('MemAvailable', '?')} GiB, "
            f"page cache {fields.get('Cached', '?')} GiB, free blocks by order [{blocks}]")


def reset_memory():
    """Drop the page cache and compact memory; report whether it ran.

    The job account has passwordless sudo on the lab Sparks. Without it, the
    reset is skipped and qualification continues on memory as found.
    """
    print(f"Memory before reset: {memory_state()}", file=sys.stderr, flush=True)
    steps = (["sync"], ["sudo", "-n", "sh", "-c", "echo 3 > /proc/sys/vm/drop_caches"],
             ["sudo", "-n", "sh", "-c", "echo 1 > /proc/sys/vm/compact_memory"])
    for step in steps:
        try:
            subprocess.run(step, stdin=subprocess.DEVNULL, capture_output=True, timeout=120, check=True)
        except (OSError, subprocess.SubprocessError) as error:
            print(f"Memory reset skipped at {step[-1]!r}: {type(error).__name__}", file=sys.stderr, flush=True)
            return False
    time.sleep(2)
    print(f"Memory after reset: {memory_state()}", file=sys.stderr, flush=True)
    return True


def wait_until_ready(required, budget=READY_BUDGET):
    """Wait for enough free memory and an idle GPU; raise HostUnavailable otherwise."""
    deadline = time.monotonic() + budget
    while True:
        memory, processes = available_memory(), gpu_processes()
        reasons = []
        if memory < required:
            reasons.append(f"{memory / 1024**3:.1f} GiB free of {required / 1024**3:.1f} GiB required")
        if processes:
            reasons.append(f"GPU busy with {len(processes)} other process(es)")
        if not reasons:
            return
        if time.monotonic() + POLL > deadline:
            raise HostUnavailable("Spark not ready after waiting: " + "; ".join(reasons))
        print(f"Waiting for the Spark to be ready: {'; '.join(reasons)}", file=sys.stderr, flush=True)
        time.sleep(POLL)


def cuda_init_failed(log):
    """Whether a server log shows CUDA failing to initialise for lack of memory."""
    try:
        with Path(log).open("rb") as stream:
            text = stream.read(4 * 1024 * 1024).decode("utf-8", errors="replace")
    except OSError:
        return False
    return CUDA_INIT_OOM.search(text) is not None
