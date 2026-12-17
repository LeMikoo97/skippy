---
name: gpu-counters
description: Use when a CUDA kernel's time needs explaining with hardware counters — running Nsight Compute (ncu) in a JY job on a DGX Spark or another lab CUDA machine, where the counters need root, and reading the profile against a timing without being misled by what the profiler changes.
---

# GPU hardware counters with Nsight Compute

A timing says a kernel is slow. Counters (cache hit rates, memory throughput,
stall reasons) say why. This covers getting them on the lab's CUDA machines,
and the ways a profile can disagree with the timing it was meant to explain.

## Counter access needs root

The NVIDIA driver restricts performance counters to administrators by default.
As the job user `ncu` stops with `ERR_NVGPUCTRPERM`, and
`grep RmProfilingAdminOnly /proc/driver/nvidia/params` prints `1`.

JY jobs on the DGX Sparks can use `sudo -n`. Build as the job user. `sudo` has
no profiler-only mode: `sudo` execs `env`, `env` execs `ncu`, and `ncu` execs
the profiled program as its child, so `ncu`, `<program>`, every library they
load from `LD_LIBRARY_PATH`, and anything `<program>` spawns run as root. On a
lab machine other jobs share, that is root for whoever wrote those files.

The recipe runs whatever it is given as root, so what it is given is the
operator's call: give it a build the repository already lets run as a native
job, a collaborator's branch or a fork PR a maintainer has approved (the
`manage-ci` skill has that boundary), with `ncu` from the system install. Code
outside it stays off this recipe: the rest of CI keeps it isolated, and this
would be the one step that runs it as root.

```sh
# The system install only: this runs as root, and PATH is the job's.
ncu=$(ls -d /usr/local/cuda/bin/ncu /usr/local/cuda-*/bin/ncu \
    /opt/nvidia/nsight-compute/*/ncu /usr/bin/ncu 2>/dev/null \
    | head -n 1 || true)
[ -n "$ncu" ] || { echo "no system ncu on this machine" >&2; exit 1; }
sudo -n true || { echo "no passwordless sudo, so no GPU counters" >&2; exit 1; }

sudo -n env "LD_LIBRARY_PATH=${LD_LIBRARY_PATH:-}" "$ncu" \
    --kernel-name regex:<kernel> --launch-skip <n> --launch-count 1 \
    --set full --force-overwrite -o "$JIANYANG_ARTIFACT_DIR/<name>" \
    <program> <the arguments that were timed>
sudo -n chown "$(id -u):$(id -g)" "$JIANYANG_ARTIFACT_DIR/<name>.ncu-rep"
"$ncu" --import "$JIANYANG_ARTIFACT_DIR/<name>.ncu-rep" --page details \
    | tee "$JIANYANG_ARTIFACT_DIR/<name>-details.txt"
```

- `sudo` clears the environment. Pass what the program needs through `env`: an
  `LD_LIBRARY_PATH` holding only the libraries of the build being profiled,
  and every `GGML_*` or `LLAMA_*` switch the run depends on. Both are read by
  a root process, so they carry the same trust as the build.
- The report is written as root. Hand it back before importing or uploading it.
- Keep both files: the `.ncu-rep` opens in the Nsight Compute UI, and the text
  is what a later reader can diff.
- One native test or tool is enough to profile. `LLAMA_STAGE_BACKEND=cuda
  LLAMA_STAGE_CUDA_ARCHITECTURES=121 LLAMA_STAGE_FULL_REPLAY=ON
  scripts/build-llama.sh --build-only --target <cmake-target>` builds it
  without the rest. 121 is a GB10; `FULL_REPLAY` turns the test targets on.

## Profile the run that was timed

`ncu` changes the run it measures. By default it runs kernels one at a time,
replays the selected kernel several times to collect all its counters, flushes
the GPU caches before every replay pass (`--cache-control all`) and locks the
GPU clocks (`--clock-control`). A default profile describes a cold kernel.

- **A warm path needs `--cache-control none`.** Decode attention reads the same
  K and V layer after layer and step after step, so its timing is a warm-cache
  number, and a default profile flushes that state before it looks. On a GB10,
  attention over a KV cache in pinned host memory timed 2x slower than over
  the same cache in device memory. The default profile showed an L2 hit rate
  of 12% for both. With `--cache-control none --clock-control none` it was
  99.8% for device memory and 16.8% for pinned host memory.
- **Same command, same shape.** Profile the configuration that was timed: rows,
  heads, depth, batch. A smaller run can fit in a cache the real one does not.
- **Compare profiles with profiles.** A kernel's `Duration` under `ncu` is not
  its time in the application. Compare it with another profile taken with the
  same flags, never with an unprofiled timing, and read the active cycles
  beside it: in that warm profile `Duration` differed by 6% where
  `SM Active Cycles` differed 3.2x.
- **Pick the launch.** `--launch-skip` should land past warm-up, in the steady
  state. One launch is one sample: profile a few before trusting a small
  difference.

## What one kernel's profile cannot show

`--kernel-name` hides everything else the call does. When a whole-call timing
moves and the kernel's counters do not, look outside the kernel before
doubting the timing:

- Profile a short run without the filter and compare the list of launches
  between the two cases. An extra copy or a second kernel shows up as a row.
- Check where the buffers live. On an integrated GPU, device and host memory
  are the same DRAM, but the GPU need not cache them the same way: NVIDIA's
  CUDA for Tegra note lists device memory as cached by the integrated GPU and
  pinned host memory as uncached, and the GB10 measurement above agrees.
  Moving a buffer can change a kernel's time without changing the kernel.

## Reporting

Give the machine, the kernel and launch profiled, the `ncu` flags, and the
unprofiled timing beside the counters. Say what was not measured. A
performance claim still needs the evidence `AGENTS.md` asks for.
