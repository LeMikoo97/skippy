"""Best-effort, observation-only host CPU, GPU, and memory resource sampling.

All functions in this module are strictly observational: missing platform tools,
permission errors, or subprocess timeouts return None values and never raise or
delay regression execution.
"""

from datetime import datetime, timezone
import math
import os
import plistlib
import re
import shutil
import subprocess
import sys
import threading
from pathlib import Path

SUBPROCESS_TIMEOUT = 2.5
_MIB = 1024 ** 2
_GIB = 1024 ** 3
_NA_TOKENS = frozenset({"", "n/a", "[n/a]", "[not supported]", "not supported", "none", "null", "-"})


def _finite(value) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    fval = float(value)
    return fval if math.isfinite(fval) else None


def _non_neg_int(value) -> int | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    fval = float(value)
    if not math.isfinite(fval) or fval < 0:
        return None
    return int(round(fval))


def _parse_float(token: str) -> float | None:
    cleaned = token.strip()
    if cleaned.lower() in _NA_TOKENS:
        return None
    cleaned = cleaned.rstrip("%wWcC").strip()
    if cleaned.lower() in _NA_TOKENS:
        return None
    try:
        value = float(cleaned)
    except ValueError:
        return None
    return value if math.isfinite(value) else None


def _run(args: list[str], timeout: float = SUBPROCESS_TIMEOUT) -> str | None:
    try:
        result = subprocess.run(
            args,
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )
    except (OSError, subprocess.SubprocessError, ValueError):
        return None
    return result.stdout if result.returncode == 0 else None


def parse_proc_stat(text: str) -> tuple[int, int] | None:
    """Parse Linux `/proc/stat` aggregate `cpu ` jiffies into `(busy, total)`."""
    for line in text.splitlines():
        if not line.startswith("cpu "):
            continue
        parts = line.split()[1:]
        if len(parts) < 4:
            return None
        try:
            fields = [int(tok) for tok in parts]
        except ValueError:
            return None
        if any(v < 0 for v in fields):
            return None
        idle_all = fields[3] + (fields[4] if len(fields) > 4 else 0)
        total = sum(fields)
        busy = total - idle_all
        if total <= 0 or busy < 0:
            return None
        return busy, total
    return None


def cpu_util_from_proc_stat(prev: tuple[int, int] | None, curr: tuple[int, int] | None) -> float | None:
    """Compute aggregate CPU utilisation percentage between two `/proc/stat` readings."""
    if prev is None or curr is None:
        return None
    total_delta = curr[1] - prev[1]
    busy_delta = curr[0] - prev[0]
    if total_delta <= 0 or busy_delta < 0:
        return None
    pct = 100.0 * busy_delta / total_delta
    return round(min(100.0, max(0.0, pct)), 1)


def parse_ps_cpu(text: str, logical_cores: int | None) -> float | None:
    """Parse `ps -A -o %cpu=` output into a 0..100 host CPU utilisation percentage."""
    if not isinstance(logical_cores, int) or isinstance(logical_cores, bool) or logical_cores <= 0:
        return None
    total = 0.0
    found = 0
    for line in text.splitlines():
        token = line.strip()
        if not token or token.startswith("%"):
            continue
        val = _parse_float(token)
        if val is not None and val >= 0.0:
            total += val
            found += 1
    if found == 0:
        return None
    return round(min(100.0, max(0.0, total / logical_cores)), 1)


def _read_proc_stat() -> tuple[int, int] | None:
    if not sys.platform.startswith("linux"):
        return None
    try:
        return parse_proc_stat(Path("/proc/stat").read_text(encoding="utf-8"))
    except OSError:
        return None


def _sample_cpu(prev_proc_stat: tuple[int, int] | None = None) -> tuple[dict, tuple[int, int] | None]:
    cores = os.cpu_count()
    logical_cores = cores if isinstance(cores, int) and cores > 0 else None
    load_1m = load_5m = load_15m = None
    try:
        l1, l5, l15 = os.getloadavg()
        load_1m = round(l1, 2) if math.isfinite(l1) else None
        load_5m = round(l5, 2) if math.isfinite(l5) else None
        load_15m = round(l15, 2) if math.isfinite(l15) else None
    except (OSError, AttributeError):
        pass

    curr_stat = _read_proc_stat()
    util_pct = cpu_util_from_proc_stat(prev_proc_stat, curr_stat)
    if util_pct is None and logical_cores is not None:
        if sys.platform == "darwin" or sys.platform.startswith("linux"):
            ps_out = _run(["ps", "-A", "-o", "%cpu="])
            if ps_out is not None:
                util_pct = parse_ps_cpu(ps_out, logical_cores)

    return {
        "load_avg_1m": load_1m,
        "load_avg_5m": load_5m,
        "load_avg_15m": load_15m,
        "logical_cores": logical_cores,
        "util_pct": util_pct,
    }, curr_stat


def parse_proc_meminfo(text: str) -> dict[str, int | float | None]:
    """Parse Linux `/proc/meminfo` into total, available, used bytes and percentage."""
    fields: dict[str, int] = {}
    for line in text.splitlines():
        if ":" not in line:
            continue
        name, raw = line.split(":", 1)
        key = name.strip()
        if key not in ("MemTotal", "MemAvailable", "MemFree", "Buffers", "Cached"):
            continue
        parts = raw.split()
        if not parts:
            continue
        try:
            kib = int(parts[0])
        except ValueError:
            continue
        if kib >= 0:
            fields[key] = kib * 1024

    total = fields.get("MemTotal")
    available = fields.get("MemAvailable")
    if available is None and "MemFree" in fields:
        available = fields["MemFree"] + fields.get("Buffers", 0) + fields.get("Cached", 0)
    if total is not None and available is not None:
        available = min(total, available)
        used = max(0, total - available)
        used_pct = round(100.0 * used / total, 1) if total > 0 else None
    else:
        used = None
        used_pct = None
    return {
        "total_bytes": total,
        "available_bytes": available,
        "used_bytes": used,
        "used_pct": used_pct,
    }


def parse_darwin_vm_stat(text: str, total_bytes: int | None) -> dict[str, int | float | None]:
    """Parse macOS `vm_stat` output with total memory bytes into memory utilisation."""
    total = total_bytes if isinstance(total_bytes, int) and not isinstance(total_bytes, bool) and total_bytes > 0 else None
    page_match = re.search(r"page size of ([0-9]+) bytes", text)
    free_match = re.search(r"^Pages free:\s+([0-9]+)\.$", text, re.M)
    inactive_match = re.search(r"^Pages inactive:\s+([0-9]+)\.$", text, re.M)
    spec_match = re.search(r"^Pages speculative:\s+([0-9]+)\.$", text, re.M)

    available = None
    if page_match and free_match and inactive_match:
        page_size = int(page_match.group(1))
        pages = int(free_match.group(1)) + int(inactive_match.group(1))
        if spec_match:
            pages += int(spec_match.group(1))
        available = page_size * pages
        if total is not None:
            available = min(total, available)

    if total is not None and available is not None:
        used = max(0, total - available)
        used_pct = round(100.0 * used / total, 1) if total > 0 else None
    else:
        used = None
        used_pct = None
    return {
        "total_bytes": total,
        "available_bytes": available,
        "used_bytes": used,
        "used_pct": used_pct,
    }


def _sample_memory() -> dict[str, int | float | None]:
    if sys.platform.startswith("linux"):
        try:
            return parse_proc_meminfo(Path("/proc/meminfo").read_text(encoding="utf-8"))
        except OSError:
            pass
    elif sys.platform == "darwin":
        total_out = _run(["sysctl", "-n", "hw.memsize"])
        total = None
        if total_out is not None:
            try:
                parsed = int(total_out.strip())
                if parsed > 0:
                    total = parsed
            except ValueError:
                pass
        vm_out = _run(["vm_stat"])
        if vm_out is not None:
            return parse_darwin_vm_stat(vm_out, total)
        return {"total_bytes": total, "available_bytes": None, "used_bytes": None, "used_pct": None}
    return {"total_bytes": None, "available_bytes": None, "used_bytes": None, "used_pct": None}


def parse_nvidia_smi_gpu(text: str) -> dict | None:
    """Parse `nvidia-smi --query-gpu=utilization.gpu,memory.used,memory.total,temperature.gpu,power.draw`."""
    for line in text.splitlines():
        if not line.strip():
            continue
        cols = [item.strip() for item in line.split(",")]
        if len(cols) < 5:
            continue
        util = _parse_float(cols[0])
        if util is not None:
            util = round(min(100.0, max(0.0, util)), 1)
        mem_used_mib = _parse_float(cols[1])
        mem_total_mib = _parse_float(cols[2])
        temp = _parse_float(cols[3])
        power = _parse_float(cols[4])
        mem_used = int(round(mem_used_mib * _MIB)) if mem_used_mib is not None and mem_used_mib >= 0 else None
        mem_total = int(round(mem_total_mib * _MIB)) if mem_total_mib is not None and mem_total_mib > 0 else None
        return {
            "util_pct": util,
            "memory_used_bytes": mem_used,
            "memory_total_bytes": mem_total,
            "temperature_c": round(temp, 1) if temp is not None else None,
            "power_w": round(power, 1) if power is not None else None,
            "compute_process_count": None,
            "compute_pids": None,
        }
    return None


def parse_nvidia_smi_compute_apps(text: str) -> tuple[int, list[int]]:
    """Parse `nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader,nounits`."""
    pids: set[int] = set()
    for line in text.splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        first = stripped.split(",", 1)[0].strip()
        if first.isdigit():
            pid = int(first)
            if pid > 0:
                pids.add(pid)
    ordered = sorted(pids)
    return len(ordered), ordered


def _extract_darwin_perf_stats(stats: dict) -> dict | None:
    util = _finite(stats.get("Device Utilization %"))
    renderer = _finite(stats.get("Renderer Utilization %"))
    in_use = _non_neg_int(stats.get("In use system memory"))
    alloc = _non_neg_int(stats.get("Alloc system memory"))
    if util is None and renderer is None and in_use is None and alloc is None:
        return None
    if util is not None:
        util = round(min(100.0, max(0.0, util)), 1)
    if renderer is not None:
        renderer = round(min(100.0, max(0.0, renderer)), 1)
    result = {
        "util_pct": util,
        "memory_used_bytes": in_use,
        "memory_total_bytes": None,
        "temperature_c": None,
        "power_w": None,
        "compute_process_count": None,
        "compute_pids": None,
    }
    if renderer is not None:
        result["renderer_util_pct"] = renderer
    if alloc is not None:
        result["memory_alloc_bytes"] = alloc
    return result


def _iter_ioreg_perf_blocks(text: str):
    for match in re.finditer(r'"PerformanceStatistics"\s*=\s*\{', text):
        start = match.end()
        depth = 1
        in_quote = False
        escaped = False
        for idx in range(start, len(text)):
            ch = text[idx]
            if escaped:
                escaped = False
                continue
            if ch == "\\":
                escaped = True
                continue
            if ch == '"':
                in_quote = not in_quote
                continue
            if in_quote:
                continue
            if ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    yield text[start:idx]
                    break


def parse_darwin_ioreg_gpu(text: str) -> dict | None:
    """Parse `ioreg [-a] -r -d 1 -c IOAccelerator` (text or XML plist) `PerformanceStatistics`."""
    stripped = text.lstrip()
    if stripped.startswith("<?xml"):
        try:
            payload = plistlib.loads(text.encode("utf-8"))
        except Exception:
            return None
        entries = payload if isinstance(payload, list) else [payload]
        for entry in entries:
            if isinstance(entry, dict) and isinstance(entry.get("PerformanceStatistics"), dict):
                parsed = _extract_darwin_perf_stats(entry["PerformanceStatistics"])
                if parsed is not None:
                    return parsed
        return None

    for block in _iter_ioreg_perf_blocks(text):
        stats: dict[str, float | int] = {}
        for key, raw_val in re.findall(r'"([^"]+)"\s*=\s*(-?[0-9]+(?:\.[0-9]+)?)', block):
            try:
                stats[key] = float(raw_val) if "." in raw_val else int(raw_val)
            except ValueError:
                continue
        parsed = _extract_darwin_perf_stats(stats)
        if parsed is not None:
            return parsed
    return None


def parse_rocm_smi(use_text: str | None, mem_text: str | None = None) -> dict | None:
    """Best-effort parse of `rocm-smi --showuse --csv` and `--showmeminfo vram --csv`."""
    util = None
    mem_used = None
    mem_total = None

    if use_text:
        lines = [line.strip() for line in use_text.splitlines() if line.strip()]
        if len(lines) >= 2:
            headers = [h.strip().lower() for h in lines[0].split(",")]
            values = [v.strip() for v in lines[1].split(",")]
            for idx, col in enumerate(headers):
                if "use" in col and idx < len(values):
                    parsed = _parse_float(values[idx])
                    if parsed is not None:
                        util = round(min(100.0, max(0.0, parsed)), 1)
                        break

    if mem_text:
        lines = [line.strip() for line in mem_text.splitlines() if line.strip()]
        if len(lines) >= 2:
            headers = [h.strip().lower() for h in lines[0].split(",")]
            values = [v.strip() for v in lines[1].split(",")]
            for idx, col in enumerate(headers):
                if idx >= len(values):
                    continue
                if "vram" in col and "total" in col and mem_total is None:
                    val = _parse_float(values[idx])
                    if val is not None and val > 0:
                        mem_total = int(round(val))
                elif "vram" in col and "used" in col and mem_used is None:
                    val = _parse_float(values[idx])
                    if val is not None and val >= 0:
                        mem_used = int(round(val))

    if util is None and mem_used is None and mem_total is None:
        return None
    return {
        "util_pct": util,
        "memory_used_bytes": mem_used,
        "memory_total_bytes": mem_total,
        "temperature_c": None,
        "power_w": None,
        "compute_process_count": None,
        "compute_pids": None,
    }


def _sample_gpu() -> dict | None:
    if sys.platform == "darwin":
        ioreg_out = _run(["ioreg", "-a", "-r", "-d", "1", "-c", "IOAccelerator"])
        return parse_darwin_ioreg_gpu(ioreg_out) if ioreg_out else None

    if shutil.which("nvidia-smi"):
        gpu_out = _run([
            "nvidia-smi",
            "--query-gpu=utilization.gpu,memory.used,memory.total,temperature.gpu,power.draw",
            "--format=csv,noheader,nounits",
        ])
        gpu = parse_nvidia_smi_gpu(gpu_out) if gpu_out else None
        apps_out = _run([
            "nvidia-smi",
            "--query-compute-apps=pid,used_memory",
            "--format=csv,noheader,nounits",
        ])
        if apps_out is not None:
            count, pids = parse_nvidia_smi_compute_apps(apps_out)
            if gpu is None:
                gpu = {
                    "util_pct": None,
                    "memory_used_bytes": None,
                    "memory_total_bytes": None,
                    "temperature_c": None,
                    "power_w": None,
                    "compute_process_count": count,
                    "compute_pids": pids,
                }
            else:
                gpu["compute_process_count"] = count
                gpu["compute_pids"] = pids
        return gpu

    if shutil.which("rocm-smi"):
        use_out = _run(["rocm-smi", "--showuse", "--csv"])
        mem_out = _run(["rocm-smi", "--showmeminfo", "vram", "--csv"])
        return parse_rocm_smi(use_out, mem_out)

    return None


def _sample_host_resources_with_stat(prev_proc_stat: tuple[int, int] | None = None) -> tuple[dict, tuple[int, int] | None]:
    captured_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
    try:
        cpu, curr_stat = _sample_cpu(prev_proc_stat)
    except Exception:
        cpu = {"load_avg_1m": None, "load_avg_5m": None, "load_avg_15m": None, "logical_cores": None, "util_pct": None}
        curr_stat = prev_proc_stat
    try:
        memory = _sample_memory()
    except Exception:
        memory = {"total_bytes": None, "available_bytes": None, "used_bytes": None, "used_pct": None}
    try:
        gpu = _sample_gpu()
    except Exception:
        gpu = None
    return {
        "captured_at": captured_at,
        "cpu": cpu,
        "memory": memory,
        "gpu": gpu,
    }, curr_stat


def sample_host_resources() -> dict:
    """Return a single JSON-serialisable snapshot of host CPU, memory, and GPU resources."""
    snapshot, _ = _sample_host_resources_with_stat(None)
    return snapshot


def _max_opt(current, value):
    if value is None:
        return current
    return value if current is None else max(current, value)


def _min_opt(current, value):
    if value is None:
        return current
    return value if current is None else min(current, value)


def _normalize_own_pids(own_pids) -> set[int]:
    if own_pids is None:
        return {os.getpid()}
    if isinstance(own_pids, int):
        return {own_pids} if not isinstance(own_pids, bool) and own_pids > 0 else set()
    result: set[int] = set()
    try:
        for pid in own_pids:
            if isinstance(pid, int) and not isinstance(pid, bool) and pid > 0:
                result.add(pid)
    except TypeError:
        pass
    return result


class HostResourceMonitor:
    """Context manager polling host CPU, GPU, and memory utilisation while a workload runs."""

    def __init__(self, *, interval: float = 1.0, own_pids=None, sampler=None):
        self._interval = max(0.01, float(interval))
        self._own_pids = _normalize_own_pids(own_pids)
        self._custom_sampler = sampler
        self._prev_proc_stat: tuple[int, int] | None = None
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._stopped = False
        self._thread: threading.Thread | None = None

        self._count = 0
        self._during_count = 0
        self._before: dict | None = None
        self._after: dict | None = None

        self._cpu_load_1m_max: float | None = None
        self._cpu_util_max: float | None = None
        self._cpu_util_all_sum = 0.0
        self._cpu_util_all_cnt = 0
        self._cpu_util_during_sum = 0.0
        self._cpu_util_during_cnt = 0

        self._gpu_util_max: float | None = None
        self._gpu_util_all_sum = 0.0
        self._gpu_util_all_cnt = 0
        self._gpu_util_during_sum = 0.0
        self._gpu_util_during_cnt = 0
        self._gpu_mem_used_max: int | None = None

        self._mem_used_max: int | None = None
        self._mem_used_pct_max: float | None = None
        self._mem_avail_min: int | None = None
        self._foreign_gpu_pids_max: int | None = None

    def _take_sample(self) -> dict | None:
        try:
            if self._custom_sampler is not None:
                snap = self._custom_sampler()
                return snap if isinstance(snap, dict) else None
            with self._lock:
                prev_stat = self._prev_proc_stat
            snap, curr_stat = _sample_host_resources_with_stat(prev_stat)
            if curr_stat is not None:
                with self._lock:
                    if self._prev_proc_stat is None or curr_stat[1] >= self._prev_proc_stat[1]:
                        self._prev_proc_stat = curr_stat
            return snap
        except Exception:
            return None

    def _record(self, phase: str) -> None:
        sample = self._take_sample()
        if not sample:
            return
        cpu = sample.get("cpu") if isinstance(sample.get("cpu"), dict) else {}
        mem = sample.get("memory") if isinstance(sample.get("memory"), dict) else {}
        gpu = sample.get("gpu") if isinstance(sample.get("gpu"), dict) else {}

        load_1m = _finite(cpu.get("load_avg_1m"))
        cpu_util = _finite(cpu.get("util_pct"))
        gpu_util = _finite(gpu.get("util_pct"))
        gpu_mem = _non_neg_int(gpu.get("memory_used_bytes"))
        mem_used = _non_neg_int(mem.get("used_bytes"))
        mem_used_pct = _finite(mem.get("used_pct"))
        mem_avail = _non_neg_int(mem.get("available_bytes"))

        foreign_pids: int | None = None
        raw_pids = gpu.get("compute_pids")
        if isinstance(raw_pids, list):
            foreign_pids = sum(
                1 for pid in raw_pids
                if isinstance(pid, int) and not isinstance(pid, bool) and pid not in self._own_pids
            )

        with self._lock:
            self._count += 1
            if phase == "before" and self._before is None:
                self._before = sample
            elif phase == "during":
                self._during_count += 1
            self._after = sample

            self._cpu_load_1m_max = _max_opt(self._cpu_load_1m_max, load_1m)
            self._cpu_util_max = _max_opt(self._cpu_util_max, cpu_util)
            if cpu_util is not None:
                self._cpu_util_all_sum += cpu_util
                self._cpu_util_all_cnt += 1
                if phase == "during":
                    self._cpu_util_during_sum += cpu_util
                    self._cpu_util_during_cnt += 1

            self._gpu_util_max = _max_opt(self._gpu_util_max, gpu_util)
            if gpu_util is not None:
                self._gpu_util_all_sum += gpu_util
                self._gpu_util_all_cnt += 1
                if phase == "during":
                    self._gpu_util_during_sum += gpu_util
                    self._gpu_util_during_cnt += 1

            self._gpu_mem_used_max = _max_opt(self._gpu_mem_used_max, gpu_mem)
            self._mem_used_max = _max_opt(self._mem_used_max, mem_used)
            self._mem_used_pct_max = _max_opt(self._mem_used_pct_max, mem_used_pct)
            self._mem_avail_min = _min_opt(self._mem_avail_min, mem_avail)
            self._foreign_gpu_pids_max = _max_opt(self._foreign_gpu_pids_max, foreign_pids)

    def _poll(self) -> None:
        while not self._stop.wait(self._interval):
            self._record("during")

    def start(self):
        self._record("before")
        self._thread = threading.Thread(target=self._poll, daemon=True)
        self._thread.start()
        return self

    def stop(self):
        with self._lock:
            if self._stopped:
                already_stopped = True
            else:
                self._stopped = True
                already_stopped = False
        if already_stopped:
            return self.summary()
        self._stop.set()
        thread_still_alive = False
        if self._thread is not None:
            self._thread.join(timeout=min(3.0, max(1.0, self._interval * 2)))
            thread_still_alive = self._thread.is_alive()
            if not thread_still_alive:
                self._thread = None
        if not thread_still_alive:
            self._record("after")
        return self.summary()

    def __enter__(self):
        return self.start()

    def __exit__(self, exc_type, exc, tb):
        try:
            self.stop()
        except Exception:
            pass
        return False

    def summary(self) -> dict | None:
        """Return bounded resource summary (`before`, aggregate stats, `after`), or None."""
        with self._lock:
            if self._count == 0:
                return None
            cpu_mean = (
                round(self._cpu_util_during_sum / self._cpu_util_during_cnt, 1)
                if self._cpu_util_during_cnt > 0
                else (round(self._cpu_util_all_sum / self._cpu_util_all_cnt, 1) if self._cpu_util_all_cnt > 0 else None)
            )
            gpu_mean = (
                round(self._gpu_util_during_sum / self._gpu_util_during_cnt, 1)
                if self._gpu_util_during_cnt > 0
                else (round(self._gpu_util_all_sum / self._gpu_util_all_cnt, 1) if self._gpu_util_all_cnt > 0 else None)
            )
            return {
                "sample_count": self._count,
                "during_sample_count": self._during_count,
                "cpu_load_1m_max": round(self._cpu_load_1m_max, 2) if self._cpu_load_1m_max is not None else None,
                "cpu_util_pct_mean": cpu_mean,
                "cpu_util_pct_max": round(self._cpu_util_max, 1) if self._cpu_util_max is not None else None,
                "gpu_util_pct_mean": gpu_mean,
                "gpu_util_pct_max": round(self._gpu_util_max, 1) if self._gpu_util_max is not None else None,
                "gpu_memory_used_bytes_max": self._gpu_mem_used_max,
                "memory_used_bytes_max": self._mem_used_max,
                "memory_used_pct_max": round(self._mem_used_pct_max, 1) if self._mem_used_pct_max is not None else None,
                "memory_available_bytes_min": self._mem_avail_min,
                "foreign_gpu_pids_max": self._foreign_gpu_pids_max,
                "before": self._before,
                "after": self._after,
            }


def _fmt_gib(value) -> str | None:
    num = _finite(value)
    if num is None or num < 0:
        return None
    return f"{num / _GIB:.1f}"


def format_resource_line(prefix: str, snapshot_or_summary: dict | None) -> str:
    """Render a compact one-line log message for either a snapshot or a monitor summary."""
    if not isinstance(snapshot_or_summary, dict):
        return f"resources [{prefix}]: unavailable"

    # Monitor summary form
    if "sample_count" in snapshot_or_summary:
        s = snapshot_or_summary
        before = s.get("before") if isinstance(s.get("before"), dict) else {}
        after = s.get("after") if isinstance(s.get("after"), dict) else {}
        ref_cpu = (after.get("cpu") or before.get("cpu") or {})
        ref_mem = (after.get("memory") or before.get("memory") or {})
        ref_gpu = (after.get("gpu") or before.get("gpu") or {})
        cores = ref_cpu.get("logical_cores")
        mem_total = _fmt_gib(ref_mem.get("total_bytes"))
        gpu_total = _fmt_gib(ref_gpu.get("memory_total_bytes"))

        parts = [f'samples={s.get("sample_count", 0)}']

        load_max = _finite(s.get("cpu_load_1m_max"))
        cpu_mean = _finite(s.get("cpu_util_pct_mean"))
        cpu_max = _finite(s.get("cpu_util_pct_max"))
        cpu_bits = []
        if load_max is not None:
            cpu_bits.append(f"cpu_load_max={load_max:.2f}/{cores}" if cores else f"cpu_load_max={load_max:.2f}")
        util_bits = []
        if cpu_mean is not None:
            util_bits.append(f"mean={cpu_mean:.1f}%")
        if cpu_max is not None:
            util_bits.append(f"max={cpu_max:.1f}%")
        if util_bits:
            if cpu_bits:
                cpu_bits[-1] += f" (util {' '.join(util_bits)})"
            else:
                cpu_bits.append(f"cpu_util={' '.join(util_bits)}")
        if cpu_bits:
            parts.extend(cpu_bits)

        mem_max = _fmt_gib(s.get("memory_used_bytes_max"))
        avail_min = _fmt_gib(s.get("memory_available_bytes_min"))
        if mem_max is not None:
            mem_str = f"mem_max={mem_max}/{mem_total} GiB" if mem_total else f"mem_max={mem_max} GiB"
            if avail_min is not None:
                mem_str += f" (avail_min {avail_min} GiB)"
            parts.append(mem_str)
        elif avail_min is not None:
            parts.append(f"mem_avail_min={avail_min} GiB")

        gpu_mean = _finite(s.get("gpu_util_pct_mean"))
        gpu_max = _finite(s.get("gpu_util_pct_max"))
        gpu_mem_max = _fmt_gib(s.get("gpu_memory_used_bytes_max"))
        foreign_max = s.get("foreign_gpu_pids_max")
        gpu_details = []
        if gpu_mem_max is not None:
            gpu_details.append(f"vram_max {gpu_mem_max}/{gpu_total} GiB" if gpu_total else f"vram_max {gpu_mem_max} GiB")
        if isinstance(foreign_max, int) and not isinstance(foreign_max, bool):
            gpu_details.append(f"foreign_pids_max={foreign_max}")
        if gpu_mean is not None or gpu_max is not None:
            g_str = []
            if gpu_mean is not None:
                g_str.append(f"mean {gpu_mean:.0f}%")
            if gpu_max is not None:
                g_str.append(f"max {gpu_max:.0f}%")
            gpu_text = f"gpu={' '.join(g_str)}"
            if gpu_details:
                gpu_text += f" ({', '.join(gpu_details)})"
            parts.append(gpu_text)
        elif gpu_details:
            parts.append(f"gpu=({', '.join(gpu_details)})")
        else:
            parts.append("gpu=n/a")

        return f"resources [{prefix}]: " + ", ".join(parts)

    # Single snapshot form
    cpu = snapshot_or_summary.get("cpu") if isinstance(snapshot_or_summary.get("cpu"), dict) else {}
    mem = snapshot_or_summary.get("memory") if isinstance(snapshot_or_summary.get("memory"), dict) else {}
    gpu = snapshot_or_summary.get("gpu") if isinstance(snapshot_or_summary.get("gpu"), dict) else None

    parts = []
    load_1m = _finite(cpu.get("load_avg_1m"))
    cores = cpu.get("logical_cores")
    cpu_util = _finite(cpu.get("util_pct"))
    if load_1m is not None:
        text = f"cpu_load={load_1m:.2f}/{cores}" if cores else f"cpu_load={load_1m:.2f}"
        if cpu_util is not None:
            text += f" (util={cpu_util:.1f}%)"
        parts.append(text)
    elif cpu_util is not None:
        parts.append(f"cpu_util={cpu_util:.1f}%")

    mem_used = _fmt_gib(mem.get("used_bytes"))
    mem_total = _fmt_gib(mem.get("total_bytes"))
    mem_avail = _fmt_gib(mem.get("available_bytes"))
    if mem_used is not None and mem_total is not None:
        m_text = f"mem={mem_used}/{mem_total} GiB"
        if mem_avail is not None:
            m_text += f" (avail {mem_avail} GiB)"
        parts.append(m_text)
    elif mem_avail is not None:
        parts.append(f"mem_avail={mem_avail} GiB")

    if gpu is not None:
        g_util = _finite(gpu.get("util_pct"))
        g_used = _fmt_gib(gpu.get("memory_used_bytes"))
        g_total = _fmt_gib(gpu.get("memory_total_bytes"))
        g_temp = _finite(gpu.get("temperature_c"))
        g_power = _finite(gpu.get("power_w"))
        g_procs = gpu.get("compute_process_count")

        details = []
        if g_used is not None:
            details.append(f"vram {g_used}/{g_total} GiB" if g_total else f"vram {g_used} GiB")
        if g_temp is not None:
            details.append(f"temp {g_temp:.0f}C")
        if g_power is not None:
            details.append(f"power {g_power:.1f}W")
        if isinstance(g_procs, int) and not isinstance(g_procs, bool):
            details.append(f"procs={g_procs}")

        if g_util is not None:
            g_text = f"gpu={g_util:.0f}%"
            if details:
                g_text += f" ({', '.join(details)})"
            parts.append(g_text)
        elif details:
            parts.append(f"gpu=({', '.join(details)})")
        else:
            parts.append("gpu=n/a")
    else:
        parts.append("gpu=n/a")

    return f"resources [{prefix}]: " + (", ".join(parts) if parts else "unavailable")
