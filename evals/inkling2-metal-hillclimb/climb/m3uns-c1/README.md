# The M3 Ultra climb (M3U-NS), round c1 - the kept set

Fourteen patches to `llama.cpp` that were measured, one round, against the tree this repository's
patch queue produces. They are **not** queue entries and no build applies them: a job harness
applies them, in the order below, after the queue (`INKLING2_PATCHES`).

Measured (one job, `job_c7w6qrgfxf5bk3q`, bundle `e2416e016c21`, node `macstudio-4f19n3`):
depth-0 decode, no speculation, Inkling 2 Mini `Inkling-2-Mini-AD-IQ2_M.gguf`, context 4096,
64 greedy tokens, six repetitions per arm, interleaved.

| arm | tok/s | ms per token |
|---|---:|---:|
| baseline - the queue only (main + the fourteen entries of PR #404) | 36.696 | 27.251 |
| this set added | **40.432** | 24.733 |

Paired by repetition: **+10.189 %** (se 0.599 %, 6 of 6 pairs above zero). With speculation at
depth 7 the same job read 111.037 -> 132.228 tok/s (+19.085 %), reported and never decided on: the
climb is read on the no-speculation column.

Result file `record/results/m3uns-c1-m3ultra-e2416e016c21.json`; the rule, the hypothesis and the
decision are Part A / Part B "Round 34" of `record/FLEET.md` on the `inkling2-fleet-sync` branch.

## What is in here

Fourteen patches, applied in this order (`MANIFEST.json` holds the sha256 of each):

1. `dspark-opprofile.patch` - the op-profile instrumentation the rounds are read with
2. `dspark-fusionstats.patch` - fusion statistics
3. `dspark-chunking.patch` - chunked encode
4. `dspark-unfused.patch` - the unfused path
5. `dspark-classrun.patch` - the by-class runner
6. `dspark-fusion3d.patch` - three-input fusion
7. `dspark-widebin.patch` - wide binary ops
8. `dspark-ctltanh.patch` - the control tanh kernel
9. `dspark-relbias.patch` - relative bias masking
10. `dspark-mixtail.patch` - the mix tail
11. `dspark-convstore.patch` - the conv/cache store fusion
12. `dspark-iq2kernel-cgoh.patch` - the IQ2 expert GEMV with the `cg_oh` tuning
13. `dspark-iq2xxs-m1-default.patch` - the IQ2 XXS default for the M1 family
14. `dspark-iq2xxs-m2-default.patch` - the IQ2 XXS default for the M2 family

Together they modify 17 files (`ggml-metal-context.m`, `-device.cpp/.h`, `-fusion.cpp/.h`,
`-impl.h`, `-ops.cpp/.h`, `-timing.cpp`, five kernels, `src/models/inkling2.cpp`,
`tests/test-backend-ops.cpp`, `tools/server/server.cpp`). The resulting source tree was
`07e94090b239eec7285cff5b3bf5d3b8e97a3e1e`.

## Scope and open questions

- Measured on the M3 Ultra only. The other five measurable devices (M5 Pro A, M5 Pro B, M6 b,
  M1 Ultra, M2 Air) have **not** been measured with this set, and the M1 Ultra is not measurable
  under the climb's rule at all; nothing here is claimed for them.
- The patches are bare diffs, as they were measured. Turning them into numbered queue entries
  needs messages, placement and a decision about the two server-instrumentation patches and the
  recipe identity file - that is a review decision, not a mechanical step, and is deliberately
  left out.
- Nothing here is merged into the PR's branch; this branch exists so the measured set is a commit
  rather than a bundle of files.
