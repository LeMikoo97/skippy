# How we qualify Skippy inference changes

We are tightening how we test Skippy changes so real regressions get caught before they ship, without waking people up over noisy benchmark runs.

## Why we're changing this

A few things have bitten us lately:
- **False alarms on unchanged code.** Our old fixed `±1%` nightly bar fired on nearly half of identical runs, so people stopped trusting it.
- **Synthetic prompts hide real regressions.** Random token prompts distort MoE routing and attention sparsity — a kernel can win in isolation and still lose end-to-end on real conversations.
- **Dead optimisations and noisy probes.** We have shipped fusions that never actually fired on real models (passing only via fallback), and counters that accidentally changed GPU batching just by being turned on.
- **Apple Silicon chips behave differently.** M3 and M5 GPUs take different prefill and FMA paths, so testing only one hides regressions on the other.

## What runs, and when CI blocks you

Every run checks **correctness**, **kernel activation**, **performance**, and **memory** separately. Missing data, mismatched flags, or dropped rounds always mark a run **unverified** (which fails nightlies and releases) — never a pass.

| Stage | What runs | Blocks merge / release? |
|---|---|---|
| **Local dev** | Fast kernel checks (`kbench`) | No — filter only, never merge proof on its own |
| **Every inference PR** | Correctness ladder (7 configs) + a quick 20-request real-conversation trace (`Mooncake`) | **Blocks** on correctness, cache/rollback, or dead-fusion failures. **Warns** (never blocks) if speed drops `>10%` and points you to `/perf` |
| **Perf-sensitive PRs (`/perf`)** | Comment `/perf` for a controlled 3-round A/B on the same machine (`candidate` vs `main` vs `llama-server`) across synthetic stress + real multi-turn chat (`ShareGPT`) | **Required before merging** kernel, scheduler, cache, or perf PRs |
| **Nightly on `main`** | Same-host 3-round A/B across CUDA (Spark + x86) and Apple Silicon (**M1, M3 Ultra, and M5 Pro**), covering synthetic stress, `ShareGPT`, and 64K `AgentX` | **Blocks** on confirmed Skippy regressions or unverified lanes |
| **Release** | Full 12-config correctness ladder + long `AgentX` + coding-loop workloads vs previous release and `llama-server` | **Blocks** on any Skippy regression, unverified lane, or correctness failure |

## How noise, baselines, and blame work

- **Per-machine noise bars:** Instead of a flat `±1%`, each machine and metric uses a calibrated noise floor measured from A/A runs on that box (combined with its recent nightly spread). A dip inside normal machine noise won't page you.
- **No accidental baseline drift:** A single lucky night no longer ratchets the baseline up, and a first-night dip can wait for a second-night confirmation before failing. Only clean, verified runs move the baseline forward.
- **Skippy vs `llama.cpp` blame:** When `llama.cpp` bumps and `llama-server` slows down by the same amount on the same machine, the report blames `llama.cpp` instead of blaming Skippy.
- **Fusions must prove they ran:** Any claimed kernel fusion or fast path has to prove it actually fired on target models (and stayed off on fallbacks), without perturbing GPU scheduling to count it.

## Starting in observation mode (won't block yet)

- **Memory footprint:** Peak RAM / Metal footprint and graph compute memory are now logged on every nightly so we can measure normal spread before turning on hard limits.
- **Verifiable receipts:** `skippy audit-receipt` runs in observation mode on supported Metal and CUDA rows to measure pass rates and overhead before gating.

## What's changing for you right now

1. **PR checks** now include a fast real-text sanity trace and an advisory `>10%` speed warning.
2. **Comment `/perf`** on any PR touching kernels, caching, or scheduling to run a proper same-host A/B.
3. **Nightlies** now cover both **M3 Ultra** and **M5 Pro** with real-text workloads (`ShareGPT` + M5 `AgentX`) and calibrated per-machine noise bars.
4. **Old proposal PRs (`#165`, `#121`, `#252`)** are superseded by this policy.

For workflow mechanics and artifact formats, see [`INFERENCE_QUALIFICATION.md`](INFERENCE_QUALIFICATION.md) and [`INFERENCE_PERFORMANCE.md`](INFERENCE_PERFORMANCE.md).
