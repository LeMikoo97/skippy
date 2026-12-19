"""Tests for best-effort host CPU, GPU, and memory resource sampling and nightly reporting."""

import json
import subprocess
import time
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from lib import host_resources as hr
from lib import inference_parquet, performance_audit, performance_nightly, performance_publish, performance_report

GIB = 1024 ** 3
MIB = 1024 ** 2

PROC_STAT_T0 = "cpu  1000 100 400 8000 500 0 0 0 0 0\ncpu0 500 50 200 4000 250 0 0 0 0 0\n"
PROC_STAT_T1 = "cpu  1600 100 600 8200 500 0 0 0 0 0\ncpu0 800 50 300 4100 250 0 0 0 0 0\n"

PROC_MEMINFO = """MemTotal:       134217728 kB
MemFree:        10485760 kB
MemAvailable:   89128960 kB
Buffers:         1048576 kB
Cached:         73400320 kB
"""

DARWIN_VM_STAT = """Mach Virtual Memory Statistics: (page size of 16384 bytes)
Pages free:                                   524288.
Pages active:                                2000000.
Pages inactive:                              2097152.
Pages speculative:                             65536.
"""

DARWIN_IOREG_TEXT = """+-o AGXAcceleratorG16X  <class AGXAcceleratorG16X, id 0x100000412>
    {
      "PerformanceStatistics" = {"Alloc system memory"=21474836480,"Device Utilization %"=72,"In use system memory"=17179869184,"Renderer Utilization %"=68,"Tiler Utilization %"=4}
    }
"""

DARWIN_IOREG_PLIST = """<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<array>
  <dict>
    <key>PerformanceStatistics</key>
    <dict>
      <key>Device Utilization %</key>
      <integer>55</integer>
      <key>In use system memory</key>
      <integer>8589934592</integer>
    </dict>
  </dict>
</array>
</plist>
"""


class ParserTests(unittest.TestCase):
    def test_linux_proc_stat_and_meminfo(self):
        t0 = hr.parse_proc_stat(PROC_STAT_T0)
        t1 = hr.parse_proc_stat(PROC_STAT_T1)
        self.assertEqual(hr.cpu_util_from_proc_stat(t0, t1), 80.0)
        self.assertIsNone(hr.cpu_util_from_proc_stat(t1, t0))

        mem = hr.parse_proc_meminfo(PROC_MEMINFO)
        self.assertEqual(mem["total_bytes"], 128 * GIB)
        self.assertEqual(mem["available_bytes"], 85 * GIB)
        self.assertEqual(mem["used_bytes"], 43 * GIB)
        self.assertEqual(mem["used_pct"], 33.6)

        no_avail = "\n".join(line for line in PROC_MEMINFO.splitlines() if not line.startswith("MemAvailable"))
        fallback = hr.parse_proc_meminfo(no_avail)
        self.assertEqual(fallback["available_bytes"], 81 * GIB)

    def test_nvidia_smi_discrete_and_gb10_unified_na(self):
        discrete = hr.parse_nvidia_smi_gpu("64, 12697, 16384, 71, 215.4\n")
        self.assertEqual(discrete["util_pct"], 64.0)
        self.assertEqual(discrete["memory_used_bytes"], 12697 * MIB)
        self.assertEqual(discrete["memory_total_bytes"], 16384 * MIB)
        self.assertEqual(discrete["temperature_c"], 71.0)
        self.assertEqual(discrete["power_w"], 215.4)

        gb10 = hr.parse_nvidia_smi_gpu("88, [N/A], [N/A], 62, 48.2\n")
        self.assertEqual(gb10["util_pct"], 88.0)
        self.assertIsNone(gb10["memory_used_bytes"])
        self.assertIsNone(gb10["memory_total_bytes"])
        self.assertEqual(gb10["temperature_c"], 62.0)
        self.assertEqual(gb10["power_w"], 48.2)

        count, pids = hr.parse_nvidia_smi_compute_apps("1234, [N/A]\n5678, 4096\n1234, [N/A]\n")
        self.assertEqual(count, 2)
        self.assertEqual(pids, [1234, 5678])
        self.assertEqual(hr.parse_nvidia_smi_compute_apps("\n"), (0, []))

    def test_darwin_vm_stat_ioreg_and_ps_cpu(self):
        mem = hr.parse_darwin_vm_stat(DARWIN_VM_STAT, 128 * GIB)
        expected_avail = 16384 * (524288 + 2097152 + 65536)
        self.assertEqual(mem["total_bytes"], 128 * GIB)
        self.assertEqual(mem["available_bytes"], expected_avail)
        self.assertEqual(mem["used_bytes"], 128 * GIB - expected_avail)
        self.assertAlmostEqual(mem["used_pct"], round(100.0 * (128 * GIB - expected_avail) / (128 * GIB), 1))

        gpu_text = hr.parse_darwin_ioreg_gpu(DARWIN_IOREG_TEXT)
        self.assertEqual(gpu_text["util_pct"], 72.0)
        self.assertEqual(gpu_text["renderer_util_pct"], 68.0)
        self.assertEqual(gpu_text["memory_used_bytes"], 16 * GIB)
        self.assertEqual(gpu_text["memory_alloc_bytes"], 20 * GIB)
        self.assertIsNone(gpu_text["memory_total_bytes"])

        nested_ioreg = (
            '+-o AGXAccelerator <class AGXAccelerator>\n'
            '  {\n'
            '    "PerformanceStatistics" = {"Nested"={"Inner"=1},"Device Utilization %"=61,'
            '"In use system memory"=4294967296}\n'
            '  }\n'
        )
        self.assertEqual(hr.parse_darwin_ioreg_gpu(nested_ioreg)["util_pct"], 61.0)
        self.assertEqual(hr.parse_darwin_ioreg_gpu(nested_ioreg)["memory_used_bytes"], 4 * GIB)

        gpu_plist = hr.parse_darwin_ioreg_gpu(DARWIN_IOREG_PLIST)
        self.assertEqual(gpu_plist["util_pct"], 55.0)
        self.assertEqual(gpu_plist["memory_used_bytes"], 8 * GIB)

        self.assertEqual(hr.parse_ps_cpu("%CPU\n120.5\n39.5\n", 8), 20.0)
        self.assertEqual(hr.parse_ps_cpu("9999.0\n", 4), 100.0)
        self.assertIsNone(hr.parse_ps_cpu("not-a-number\n", 8))

    def test_rocm_smi_parsing(self):
        use_csv = "device,GPU use (%)\ncard0,47\n"
        mem_csv = "device,VRAM Total Memory (B),VRAM Total Used Memory (B)\ncard0,17179869184,4294967296\n"
        gpu = hr.parse_rocm_smi(use_csv, mem_csv)
        self.assertEqual(gpu["util_pct"], 47.0)
        self.assertEqual(gpu["memory_total_bytes"], 16 * GIB)
        self.assertEqual(gpu["memory_used_bytes"], 4 * GIB)


class FallbackAndMonitorTests(unittest.TestCase):
    def test_missing_tools_and_timeouts_return_none_without_raising(self):
        with (
            patch.object(hr.sys, "platform", "linux"),
            patch.object(hr.shutil, "which", return_value=None),
            patch.object(hr.Path, "read_text", side_effect=OSError("no /proc")),
            patch.object(hr.subprocess, "run", side_effect=subprocess.TimeoutExpired(["ps"], 2.5)),
            patch.object(hr.os, "getloadavg", side_effect=OSError("unsupported")),
        ):
            snap = hr.sample_host_resources()
        encoded = json.dumps(snap)
        self.assertIn("captured_at", json.loads(encoded))
        self.assertIsNone(snap["cpu"]["load_avg_1m"])
        self.assertIsNone(snap["cpu"]["util_pct"])
        self.assertIsNone(snap["memory"]["total_bytes"])
        self.assertIsNone(snap["gpu"])
        self.assertIn("gpu=n/a", hr.format_resource_line("before", snap))

    def test_monitor_aggregates_during_samples_and_foreign_gpu_pids(self):
        def make_snap(load, cpu_pct, gpu_pct, mem_used_gib, mem_avail_gib, vram_gib, pids):
            return {
                "captured_at": "2026-12-19T00:00:00+00:00",
                "cpu": {"load_avg_1m": load, "load_avg_5m": load, "load_avg_15m": load,
                        "logical_cores": 16, "util_pct": cpu_pct},
                "memory": {"total_bytes": 128 * GIB, "used_bytes": int(mem_used_gib * GIB),
                           "available_bytes": int(mem_avail_gib * GIB),
                           "used_pct": round(100.0 * mem_used_gib / 128.0, 1)},
                "gpu": {"util_pct": gpu_pct, "memory_used_bytes": int(vram_gib * GIB) if vram_gib is not None else None,
                        "memory_total_bytes": 16 * GIB if vram_gib is not None else None,
                        "temperature_c": 65.0, "power_w": 80.0,
                        "compute_process_count": len(pids), "compute_pids": pids},
            }

        seq = iter([
            make_snap(1.0, 10.0, 5.0, 30.0, 98.0, 2.0, [100]),
            make_snap(4.5, 60.0, 90.0, 48.0, 80.0, 12.0, [100, 999]),
            make_snap(3.0, 40.0, 70.0, 44.0, 84.0, 10.0, [100]),
        ])
        tail = make_snap(1.5, 15.0, 10.0, 32.0, 96.0, 2.0, [100])

        with hr.HostResourceMonitor(interval=0.01, own_pids=[100], sampler=lambda: next(seq, tail)) as monitor:
            time.sleep(0.045)
        summary = monitor.summary()
        self.assertIsNotNone(summary)
        self.assertGreaterEqual(summary["sample_count"], 3)
        self.assertGreaterEqual(summary["during_sample_count"], 1)
        self.assertEqual(summary["cpu_load_1m_max"], 4.5)
        self.assertEqual(summary["cpu_util_pct_max"], 60.0)
        self.assertEqual(summary["gpu_util_pct_max"], 90.0)
        self.assertEqual(summary["gpu_memory_used_bytes_max"], 12 * GIB)
        self.assertEqual(summary["memory_used_bytes_max"], 48 * GIB)
        self.assertEqual(summary["memory_available_bytes_min"], 80 * GIB)
        self.assertEqual(summary["foreign_gpu_pids_max"], 1)

        line = hr.format_resource_line("qwen/p1", summary)
        self.assertIn("resources [qwen/p1]:", line)
        self.assertIn("cpu_load_max=4.50/16", line)
        self.assertIn("mem_max=48.0/128.0 GiB (avail_min 80.0 GiB)", line)
        self.assertIn("foreign_pids_max=1", line)

    def test_monitor_with_failing_sampler_never_raises(self):
        with hr.HostResourceMonitor(interval=0.01, sampler=lambda: (_ for _ in ()).throw(RuntimeError("boom"))) as m:
            pass
        self.assertIsNone(m.summary())
        self.assertEqual(hr.format_resource_line("empty", None), "resources [empty]: unavailable")

        calls = []
        with hr.HostResourceMonitor(
            interval=10.0,
            sampler=lambda: (calls.append(1) or {"captured_at": "t", "cpu": {}, "memory": {}, "gpu": None}),
        ) as m2:
            m2.stop()
        self.assertEqual(len(calls), 2)


class NightlyIntegrationTests(unittest.TestCase):
    def _fixture(self):
        plan = {
            "servers": ["lanes1"],
            "models": ["qwen35-4b"],
            "rounds": 2,
            "trace": False,
            "arms": [
                {"label": "candidate", "kind": "skippy", "sha": "a" * 40},
                {"label": "baseline", "kind": "skippy", "sha": "b" * 40},
            ],
        }
        metrics = {"output_tok_s": 100.0, "ttft_ms_p50": 50.0, "itl_ms_p50": 10.0, "output_tokens_mean": 128}
        start_snap = {
            "captured_at": "2026-12-19T00:00:00+00:00",
            "cpu": {"load_avg_1m": 1.2, "load_avg_5m": 1.0, "load_avg_15m": 0.9, "logical_cores": 16, "util_pct": 12.0},
            "memory": {"total_bytes": 128 * GIB, "available_bytes": 96 * GIB, "used_bytes": 32 * GIB, "used_pct": 25.0},
            "gpu": {"util_pct": 0.0, "memory_used_bytes": None, "memory_total_bytes": None,
                    "temperature_c": 45.0, "power_w": 15.0, "compute_process_count": 0, "compute_pids": []},
        }
        samples = []
        for rnd in (1, 2):
            for arm in ("candidate", "baseline"):
                samples.append({
                    "model": "qwen35-4b", "round": rnd, "arm": arm, "server": "lanes1",
                    "point": "single-short", "applied": {}, "unsupported": [], "rejected": None,
                    "metrics": dict(metrics), "memory": {},
                    "host_resources": {
                        "sample_count": 5, "during_sample_count": 3,
                        "cpu_load_1m_max": 2.5,
                        "cpu_util_pct_mean": 24.0 if rnd == 1 else 28.0,
                        "cpu_util_pct_max": 35.0 if rnd == 1 else 42.0,
                        "gpu_util_pct_mean": 82.0 if rnd == 1 else 86.0,
                        "gpu_util_pct_max": 95.0,
                        "gpu_memory_used_bytes_max": None,
                        "memory_used_bytes_max": 48 * GIB if rnd == 1 else 52 * GIB,
                        "memory_available_bytes_min": 80 * GIB if rnd == 1 else 76 * GIB,
                        "foreign_gpu_pids_max": 0,
                    },
                })
        record = {
            "schema_version": 1, "harness": "h" * 40, "scenario_sha256": "s" * 64,
            "started_at": "2026-12-19T00:00:00Z",
            "host": {"node": "spark-1", "backend": "cuda", "gpu": "NVIDIA GB10", "host_resources_start": start_snap},
            "arms": [
                {"label": "candidate", "kind": "skippy", "sha": "a" * 40, "binary_sha256": "x" * 64},
                {"label": "baseline", "kind": "skippy", "sha": "b" * 40, "binary_sha256": "y" * 64},
            ],
            "rounds": 2,
            "models": {"qwen35-4b": {"revision": "r1", "trained_context": 32768}},
            "samples": samples,
        }
        return plan, record

    def test_audit_report_contract_and_nightly_observation_are_non_gating(self):
        plan, record = self._fixture()
        self.assertEqual(performance_audit.audit(plan, record, "spark-1", hardware="NVIDIA GB10"), [])

        # Extra host_resources never mutate contract_sha256 or Parquet schema.
        plain_record = {
            **record,
            "host": {k: v for k, v in record["host"].items() if k != "host_resources_start"},
            "samples": [{k: v for k, v in s.items() if k != "host_resources"} for s in record["samples"]],
        }
        lane = {"id": "cuda-spark", "backend": "cuda", "node": "spark-1", "model": "qwen35-4b"}
        shape = performance_nightly.scenario(plan["servers"])
        server = shape["servers"][0]
        point = server["points"][0]
        self.assertEqual(
            performance_publish.contract_sha256(lane, record, server, point, {}, 8192),
            performance_publish.contract_sha256(lane, plain_record, server, point, {}, 8192),
        )
        rows_with = list(performance_report.rows(record, shape, {}, "job_1", {}))
        rows_without = list(performance_report.rows(plain_record, shape, {}, "job_1", {}))
        self.assertEqual(rows_with, rows_without)

        # Diagnostic samples are excluded from resource_observation.
        with_diag = {**record, "samples": record["samples"] + [{
            **record["samples"][0], "diagnostic": True,
            "host_resources": {"cpu_util_pct_mean": 99.0, "cpu_util_pct_max": 99.0,
                               "gpu_util_pct_mean": 99.0, "gpu_util_pct_max": 99.0,
                               "memory_used_bytes_max": 120 * GIB, "memory_available_bytes_min": 1 * GIB,
                               "foreign_gpu_pids_max": 9},
        }]}
        obs = performance_nightly.resource_observation(with_diag)
        self.assertEqual(len(obs), 1)
        self.assertEqual(obs[0]["cpu_util_pct_median"], 26.0)
        self.assertEqual(obs[0]["cpu_util_pct_max"], 42.0)
        self.assertEqual(obs[0]["gpu_util_pct_median"], 84.0)
        self.assertEqual(obs[0]["gpu_util_pct_max"], 95.0)
        self.assertEqual(obs[0]["memory_used_bytes_median"], 50 * GIB)
        self.assertEqual(obs[0]["memory_used_bytes_max"], 52 * GIB)
        self.assertEqual(obs[0]["memory_available_bytes_min"], 76 * GIB)
        self.assertEqual(obs[0]["foreign_gpu_pids_max"], 0)

        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            plan_with_jobs = {**plan, "jobs": [{"label": "spark-1"}]}
            (root / "plan.json").write_text(json.dumps(plan_with_jobs), encoding="utf-8")
            (root / "jobs.json").write_text(json.dumps(["job_1"]), encoding="utf-8")
            (root / "spark-1-performance.json").write_text(json.dumps(record), encoding="utf-8")
            lane_rep = performance_nightly.lane_report(lane, root, "a" * 40, "b" * 40, "commits")

        report = performance_nightly.night("a" * 40, "b" * 40, "commits", [lane_rep])
        self.assertEqual((report["totals"]["regressions"], report["totals"]["unverified"]), (0, 0))
        passed, _ = performance_nightly.verdict(
            "commits",
            {"plan": "success", "measure": "success", "report": "success",
             "record": "success", "publish": "success"},
            report["totals"],
        )
        self.assertTrue(passed)
        md = performance_nightly.markdown(report)
        self.assertIn("## Host resource utilisation (Observation only — non-gating)", md)
        self.assertIn("26.0% / 42.0%", md)
        self.assertIn("84.0% / 95.0%", md)
        self.assertIn("50.0 GiB / 52.0 GiB", md)
        self.assertIn("76.0 GiB", md)
        self.assertEqual(len(inference_parquet.schema()), 17)


if __name__ == "__main__":
    unittest.main()
