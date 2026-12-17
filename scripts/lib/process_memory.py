"""Sample live and peak server process memory during a benchmark point."""

import ctypes
from pathlib import Path
import sys
import threading

_PROC_STATUS_FIELDS = {
    "VmRSS": "rss_bytes",
    "VmHWM": "peak_rss_bytes",
    "RssAnon": "rss_anon_bytes",
    "RssFile": "rss_file_bytes",
    "RssShmem": "rss_shmem_bytes",
}

_RUSAGE_INFO_V4 = 4
_LIBSYSTEM = None


class _RusageInfoV4(ctypes.Structure):
    """macOS `struct rusage_info_v4` layout from `<sys/resource.h>`."""

    _fields_ = [
        ("ri_uuid", ctypes.c_uint8 * 16),
        ("ri_user_time", ctypes.c_uint64),
        ("ri_system_time", ctypes.c_uint64),
        ("ri_pkg_idle_wkups", ctypes.c_uint64),
        ("ri_interrupt_wkups", ctypes.c_uint64),
        ("ri_pageins", ctypes.c_uint64),
        ("ri_wired_size", ctypes.c_uint64),
        ("ri_resident_size", ctypes.c_uint64),
        ("ri_phys_footprint", ctypes.c_uint64),
        ("ri_proc_start_abstime", ctypes.c_uint64),
        ("ri_proc_exit_abstime", ctypes.c_uint64),
        ("ri_child_user_time", ctypes.c_uint64),
        ("ri_child_system_time", ctypes.c_uint64),
        ("ri_child_pkg_idle_wkups", ctypes.c_uint64),
        ("ri_child_interrupt_wkups", ctypes.c_uint64),
        ("ri_child_pageins", ctypes.c_uint64),
        ("ri_child_elapsed_abstime", ctypes.c_uint64),
        ("ri_diskio_bytesread", ctypes.c_uint64),
        ("ri_diskio_byteswritten", ctypes.c_uint64),
        ("ri_cpu_time_qos_default", ctypes.c_uint64),
        ("ri_cpu_time_qos_maintenance", ctypes.c_uint64),
        ("ri_cpu_time_qos_background", ctypes.c_uint64),
        ("ri_cpu_time_qos_utility", ctypes.c_uint64),
        ("ri_cpu_time_qos_legacy", ctypes.c_uint64),
        ("ri_cpu_time_qos_user_initiated", ctypes.c_uint64),
        ("ri_cpu_time_qos_user_interactive", ctypes.c_uint64),
        ("ri_billed_system_time", ctypes.c_uint64),
        ("ri_serviced_system_time", ctypes.c_uint64),
        ("ri_logical_writes", ctypes.c_uint64),
        ("ri_lifetime_max_phys_footprint", ctypes.c_uint64),
        ("ri_instructions", ctypes.c_uint64),
        ("ri_cycles", ctypes.c_uint64),
        ("ri_billed_energy", ctypes.c_uint64),
        ("ri_serviced_energy", ctypes.c_uint64),
        ("ri_interval_max_phys_footprint", ctypes.c_uint64),
        ("ri_runnable_time", ctypes.c_uint64),
    ]


def parse_proc_status(text: str) -> dict[str, int]:
    """Parse Linux `/proc/<pid>/status` memory fields (kB) into bytes."""
    values: dict[str, int] = {}
    for line in text.splitlines():
        if ":" not in line:
            continue
        raw_key, raw_value = line.split(":", 1)
        out_key = _PROC_STATUS_FIELDS.get(raw_key.strip())
        if out_key is None:
            continue
        parts = raw_value.split()
        if len(parts) != 2 or parts[1] != "kB":
            continue
        try:
            kib = int(parts[0])
        except ValueError:
            continue
        if kib >= 0:
            values[out_key] = kib * 1024
    return values


def _proc_pid_rusage():
    global _LIBSYSTEM
    if _LIBSYSTEM is None:
        lib = ctypes.CDLL("/usr/lib/libSystem.B.dylib")
        fn = lib.proc_pid_rusage
        fn.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_void_p]
        fn.restype = ctypes.c_int
        _LIBSYSTEM = fn
    return _LIBSYSTEM


def _darwin_snapshot(pid: int) -> dict[str, int] | None:
    try:
        fn = _proc_pid_rusage()
    except (OSError, AttributeError):
        return None
    info = _RusageInfoV4()
    if fn(pid, _RUSAGE_INFO_V4, ctypes.byref(info)) != 0:
        return None
    return {
        "rss_bytes": int(info.ri_resident_size),
        "footprint_bytes": int(info.ri_phys_footprint),
        "peak_footprint_bytes": int(info.ri_lifetime_max_phys_footprint),
    }


def _linux_snapshot(pid: int) -> dict[str, int] | None:
    try:
        text = Path(f"/proc/{pid}/status").read_text(encoding="utf-8")
    except OSError:
        return None
    return parse_proc_status(text) or None


def snapshot(pid: int) -> dict[str, int] | None:
    """Return a single OS memory snapshot in bytes for `pid`, or None if unavailable."""
    if not isinstance(pid, int) or isinstance(pid, bool) or pid <= 0:
        return None
    if sys.platform.startswith("linux"):
        return _linux_snapshot(pid)
    if sys.platform == "darwin":
        return _darwin_snapshot(pid)
    return None


def _max_opt(current: int | None, value: int | None) -> int | None:
    if value is None:
        return current
    return value if current is None else max(current, value)


class MemoryMonitor:
    """Context manager that polls a server process's OS memory while a point runs."""

    def __init__(self, pid, interval: float = 0.5, sampler=snapshot):
        self._pid = pid if isinstance(pid, int) and not isinstance(pid, bool) and pid > 0 else None
        self._interval = interval
        self._sampler = sampler
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._count = 0
        self._start: dict[str, int] | None = None
        self._end: dict[str, int] | None = None
        self._peak_rss: int | None = None
        self._process_peak_rss: int | None = None
        self._peak_footprint: int | None = None
        self._process_peak_footprint: int | None = None

    def _record(self) -> None:
        if self._pid is None:
            return
        sample = self._sampler(self._pid)
        if not sample:
            return
        with self._lock:
            self._count += 1
            if self._start is None:
                self._start = dict(sample)
            self._end = dict(sample)
            self._peak_rss = _max_opt(self._peak_rss, sample.get("rss_bytes"))
            self._process_peak_rss = _max_opt(self._process_peak_rss, sample.get("peak_rss_bytes"))
            self._peak_footprint = _max_opt(self._peak_footprint, sample.get("footprint_bytes"))
            self._process_peak_footprint = _max_opt(
                self._process_peak_footprint, sample.get("peak_footprint_bytes")
            )

    def _poll(self) -> None:
        while not self._stop.wait(self._interval):
            self._record()

    def __enter__(self):
        if self._pid is None:
            return self
        self._record()
        self._thread = threading.Thread(target=self._poll, daemon=True)
        self._thread.start()
        return self

    def __exit__(self, exc_type, exc, tb):
        if self._pid is None:
            return False
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=max(2.0, self._interval * 4))
        self._record()
        return False

    def summary(self) -> dict[str, int] | None:
        """Return aggregated start, peak, and end byte counts, or None if no samples succeeded."""
        with self._lock:
            if self._count == 0:
                return None
            result: dict[str, int] = {"samples": self._count}
            start = self._start or {}
            end = self._end or {}
            optional = {
                "start_rss_bytes": start.get("rss_bytes"),
                "peak_rss_bytes": self._peak_rss,
                "end_rss_bytes": end.get("rss_bytes"),
                "process_peak_rss_bytes": self._process_peak_rss,
                "start_footprint_bytes": start.get("footprint_bytes"),
                "peak_footprint_bytes": self._peak_footprint,
                "end_footprint_bytes": end.get("footprint_bytes"),
                "process_peak_footprint_bytes": self._process_peak_footprint,
                "end_rss_anon_bytes": end.get("rss_anon_bytes"),
                "end_rss_file_bytes": end.get("rss_file_bytes"),
                "end_rss_shmem_bytes": end.get("rss_shmem_bytes"),
            }
            for key, value in optional.items():
                if value is not None:
                    result[key] = int(value)
            return result
