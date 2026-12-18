"""Wait for a ready Spark and recognise CUDA failing before any candidate work."""

import io
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from lib import inference_host
from lib.inference_host import HostUnavailable, cuda_init_failed, reset_memory, wait_until_ready

GIB = 1024**3
# Server output from spark-000945, 2026-12-03 17:11Z: CUDA context creation
# failed 22 s after the previous job on that Spark ended.
INIT_OOM = """ggml_cuda_init: found 1 CUDA devices (Total VRAM: 124608 MiB):
  Device 0: NVIDIA GB10, compute capability 12.1, VMM: yes, VRAM: 124608 MiB
CUDA error: out of memory
  current device: 0, in function ggml_cuda_init at ggml/src/ggml-cuda/ggml-cuda.cu:497
  cudaSetDevice(physical_id)
"""
# The current llama.cpp formatter puts the source location and call on one line.
INLINE_INIT_OOM = (
    "ggml/src/ggml-cuda/ggml-cuda.cu:128: CUDA error: out of memory "
    "(device 0; ggml_cuda_init at ggml/src/ggml-cuda/ggml-cuda.cu:498; cudaSetDevice(physical_id))"
)
# A candidate allocating too much fails later, outside CUDA initialisation.
LOAD_OOM = """ggml_cuda_init: found 1 CUDA devices (Total VRAM: 124608 MiB):
load_tensors: offloading 48 repeating layers to GPU
CUDA error: out of memory
  current device: 0, in function ggml_backend_cuda_buffer_alloc at ggml/src/ggml-cuda/ggml-cuda.cu:611
"""


class ReadinessTests(unittest.TestCase):
    def setUp(self):
        self.now = 0
        self.enterContext(patch.object(inference_host.time, "monotonic", side_effect=lambda: self.now))
        self.enterContext(patch.object(inference_host.time, "sleep", side_effect=self.advance))
        self.enterContext(patch.object(inference_host.sys, "stderr", io.StringIO()))

    def advance(self, seconds):
        self.now += seconds

    def test_ready_host_starts_immediately(self):
        with patch.object(inference_host, "available_memory", return_value=100 * GIB), \
                patch.object(inference_host, "gpu_processes", return_value=[]):
            wait_until_ready(40 * GIB)
        self.assertEqual(self.now, 0)

    def test_waits_for_the_previous_job_to_release_the_spark(self):
        memory = iter([10 * GIB, 30 * GIB, 100 * GIB])
        processes = iter([["4242"], ["4242"], []])
        with patch.object(inference_host, "available_memory", side_effect=lambda: next(memory)), \
                patch.object(inference_host, "gpu_processes", side_effect=lambda: next(processes)):
            wait_until_ready(40 * GIB)
        self.assertEqual(self.now, 2 * inference_host.POLL)

    def test_a_host_that_never_frees_is_unavailable_not_a_failure(self):
        with patch.object(inference_host, "available_memory", return_value=10 * GIB), \
                patch.object(inference_host, "gpu_processes", return_value=["4242"]):
            with self.assertRaisesRegex(HostUnavailable, r"10\.0 GiB free of 40\.0 GiB required; GPU busy"):
                wait_until_ready(40 * GIB)
        self.assertLessEqual(self.now, inference_host.READY_BUDGET)

    def test_unknown_gpu_process_state_does_not_block(self):
        with patch.object(inference_host, "available_memory", return_value=100 * GIB), \
                patch.object(inference_host, "gpu_processes", return_value=None):
            wait_until_ready(40 * GIB)


class ResetTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch.object(inference_host.sys, "stderr", io.StringIO()))
        self.enterContext(patch.object(inference_host.time, "sleep"))
        self.enterContext(patch.object(inference_host, "memory_state", return_value="fixture"))

    def test_drops_the_page_cache_then_compacts(self):
        with patch.object(inference_host.subprocess, "run") as run:
            self.assertTrue(reset_memory())
        commands = [call.args[0] for call in run.call_args_list]
        self.assertEqual(commands[0], ["sync"])
        self.assertIn("echo 3 > /proc/sys/vm/drop_caches", commands[1][-1])
        self.assertIn("echo 1 > /proc/sys/vm/compact_memory", commands[2][-1])
        self.assertTrue(all(command[:2] == ["sudo", "-n"] for command in commands[1:]))

    def test_without_sudo_qualification_continues_on_memory_as_found(self):
        failure = inference_host.subprocess.CalledProcessError(1, "sudo")
        with patch.object(inference_host.subprocess, "run", side_effect=[None, failure]) as run:
            self.assertFalse(reset_memory())
        self.assertEqual(run.call_count, 2)


class CudaInitTests(unittest.TestCase):
    def test_only_cuda_initialisation_running_out_of_memory_is_the_host(self):
        with TemporaryDirectory() as tmp:
            cases = (
                (INIT_OOM, True),
                (INLINE_INIT_OOM, True),
                (LOAD_OOM, False),
                (INLINE_INIT_OOM.replace("ggml_cuda_init", "ggml_backend_cuda_buffer_alloc"), False),
                (INLINE_INIT_OOM.replace("out of memory", "invalid device ordinal"), False),
                ("", False),
            )
            for text, expected in cases:
                log = Path(tmp) / "server.log"
                log.write_text(text)
                with self.subTest(text=text):
                    self.assertEqual(cuda_init_failed(log), expected)
            self.assertFalse(cuda_init_failed(Path(tmp) / "missing.log"))


if __name__ == "__main__":
    unittest.main()
