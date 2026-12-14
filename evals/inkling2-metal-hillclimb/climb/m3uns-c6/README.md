# The M3 Ultra climb (M3U-NS), round c6 - the dispatch class

One patch to `llama.cpp`, measured in one round against the kept set of `4f6d1159` (the
fourteen files of `../m3uns-c1/`, same branch). It is **not** a queue entry and no build applies
it: a job harness applies it after the queue and after the kept set (`INKLING2_PATCHES`). It is
dormant unless the process sets `GGML_METAL_C6_DISPATCH` to a non-zero value; a process without
the variable dispatches exactly as the build without the patch, which is the job's `kept` variant.

Measured (one job, `job_bqqv0nm5gjvdptf`, bundle `1f27d40bb9c0`, node `macstudio-4f19n3`): depth-0 decode,
no speculation, Inkling 2 Mini `Inkling-2-Mini-AD-IQ2_M.gguf`, context 4096, 64 greedy tokens,
six repetitions per arm, interleaved.

| arm | tok/s | ms per token |
|---|---:|---:|
| the queue only (the round-zero reference, same job) | 36.754 | 27.208 |
| the kept set added (`new-kept-d0`, the baseline arm) | 40.253 | 24.843 |
| the kept set + this patch, switch on (`new-c6-d0`) | **42.253** | 23.667 |

Paired by repetition against the kept set: **+4.972 %** (se 0.247 %,
6 of 6 pairs above zero). Against the queue-only arm of the same job
that is +14.965 %; against the climb's round-zero number (36.696 tok/s) it is
+15.143 % - the climb's target (+50 %, 55.044 tok/s) is not reached. With
speculation at depth 7 the same job read 131.940 -> 133.685 tok/s
(+1.324 %), reported and never decided on: the climb is read on the
no-speculation column.

Result file `record/results/m3uns-c6-m3ultra-1f27d40bb9c0.json`; the rule, the hypothesis and the
decision are Part A / Part B "Round 34 c6" of `record/FLEET.md` on the `inkling2-fleet-sync` branch.

## What is in here

`dspark-c6-dispatch.patch` (`MANIFEST.json` holds its sha256, the resulting source tree
`4c065d3a63d6` and the decision). The patch adds three Metal fusions behind the one
switch, for chains the kept tree dispatched node by node:

- `CONV_STORE_PLAIN`: the short convolution with the plain state store of the single-token path
  (`CONCAT + VIEW + VIEW + CPY + SSM_CONV`);
- `L2_SCALE`: the clip of `k` (`L2_NORM + SCALE`);
- `MUL_L2_SCALE`: the clip of `q` and `r` with the per-head weight (`MUL + L2_NORM + SCALE`).

It touches ten files of `ggml/src/ggml-metal` (`ggml-metal-context.m`, `-device.cpp/.h`,
`-fusion.cpp/.h`, `-impl.h`, `-ops.cpp/.h`, `kernels/norm.metal`, `kernels/ssm.metal`). The job's
proof line counted, per decode step, 3577 kernel dispatches with
336 fused groups eliding 608 of 11473 nodes
(45 command buffers); on the gate host the same count went from 4197 to 3577
dispatches per decode compute before the job (counts on an M5 Max - never tokens/s).

## Scope and open questions

- Measured on the M3 Ultra only, with the switch on. The other five measurable devices have
  **not** been measured with this patch, and the M1 Ultra is not measurable under the climb's rule
  at all; nothing here is claimed for them.
- The gain is inside the bound the round registered (+7 to +17 pct, inferred before the job from
  620 fewer dispatches per compute) but at its low end: the 608 elided nodes are
  5.3 pct of the graph, and the dispatch count is
  not the whole of the time the round aimed at (inferred, not measured).
- Like the kept set this is a bare diff; whether it becomes a queue entry is a review decision,
  deliberately left out.
- Nothing here is merged into the PR's branch.
